"""Plan loading, node selection and per-node result reading.

Only the nodes a catalog descriptor can use are selected: pristine root
materializations (for layer membership), relaxations of root, single-swap,
deep-arm and probe states, and the materializations of constrained
rumpling references (for their recorded diagnostics). Bulk, single-point,
double-swap and anchor nodes are never opened.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from presage.response_v4.guard import ResponseLedger, read_bytes_checked
from presage.response_v4.keys import KeyParseError, KeyParser

PLAN_NODE_COLUMNS = [
    "node_id",
    "hypothesis_key",
    "stage",
    "node_kind",
    "workflow_kind",
    "task_name",
    "checkpoint",
    "family",
    "subtype",
    "facet_label",
    "nominal_x_Mo",
    "materialization_recipe_json",
    "upstream_node_ids",
]

SCOPE_TIERS = ("core", "cross_facet", "depth_arm")
RELAX_KINDS = ("surface_root_relax", "surface_derived_relax", "interface_relax")
ROOT_FAMILIES = ("clean_slab", "stepped_surface")


@dataclass
class PlanTables:
    nodes: pd.DataFrame
    hypotheses: pd.DataFrame
    roots: pd.DataFrame  # one row per root slab hypothesis in scope
    manifest: dict[str, Any]


def load_plan(plan_root: Path, ledger: ResponseLedger) -> PlanTables:
    manifest = ledger.read_json(plan_root / "campaign_manifest.json", "plan_manifest")
    parquet = ledger.record(plan_root / "workflow_nodes.parquet", "plan_workflow_nodes")
    nodes = pd.read_parquet(parquet, columns=PLAN_NODE_COLUMNS)
    hyp_path = ledger.record(plan_root / "hypotheses.csv", "plan_hypotheses")
    hypotheses = pd.read_csv(hyp_path, dtype={"structural_json": "string"})
    _verify_plan_hashes(manifest, plan_root, ledger)

    is_root = hypotheses["family"].isin(ROOT_FAMILIES) & hypotheses["parent_key"].isna()
    roots = hypotheses.loc[
        is_root & hypotheses["tier"].isin(SCOPE_TIERS),
        [
            "hypothesis_key",
            "tier",
            "facet_label",
            "lattice",
            "x_Mo",
            "layout",
            "structural_json",
        ],
    ].rename(columns={"hypothesis_key": "root_key"})
    roots["layout"] = roots["layout"].astype(int)
    roots["x_Mo"] = roots["x_Mo"].astype(float).round(4)
    roots = roots.sort_values("root_key").reset_index(drop=True)
    return PlanTables(
        nodes=nodes, hypotheses=hypotheses, roots=roots, manifest=manifest
    )


def _verify_plan_hashes(
    manifest: dict[str, Any], plan_root: Path, ledger: ResponseLedger
) -> None:
    """The plan files must be byte-identical to the frozen plan manifest."""
    recorded = manifest.get("output_sha256") or {}
    by_path = {Path(r["path"]).name: r["sha256"] for r in ledger.records}
    for name in ("workflow_nodes.parquet", "hypotheses.csv"):
        expected = recorded.get(name)
        if expected is not None and by_path.get(name) != expected:
            raise ValueError(
                f"{plan_root / name} does not match the frozen plan manifest "
                f"(expected {expected}, read {by_path.get(name)})"
            )


def select_nodes(plan: PlanTables) -> pd.DataFrame:
    """Nodes in scope, with their parsed key and root metadata."""
    roots = plan.roots
    parser = KeyParser(roots["root_key"])
    nodes = plan.nodes
    in_scope_root = nodes["hypothesis_key"].str.startswith(
        ("surface/root/", "surface/deep10/")
    )
    wanted_kind = (
        nodes["node_kind"].isin(RELAX_KINDS)
        | (nodes["node_kind"] == "surface_root_materialize")
        | nodes["hypothesis_key"].str.contains("/rumpling_ref:", regex=False)
    )
    cand = nodes.loc[in_scope_root & wanted_kind].copy()

    rows: list[dict[str, Any]] = []
    for rec in cand.itertuples(index=False):
        key = str(rec.hypothesis_key)
        try:
            parsed = parser.parse_node_key(key)
        except KeyParseError as exc:
            if "has no known root" in str(exc):
                continue  # ordered anchors / out-of-scope tiers
            raise
        if parsed.ordering in ("dswap", "swap_component"):
            continue
        if parsed.step == "materialize" and not (
            rec.node_kind == "surface_root_materialize" or parsed.amplitude < 1.0
        ):
            continue
        if parsed.step not in ("relax", "materialize"):
            continue
        rows.append(
            {
                "node_id": rec.node_id,
                "node_key": key,
                "node_kind": rec.node_kind,
                "workflow_kind": rec.workflow_kind,
                "plan_task": None if pd.isna(rec.task_name) else str(rec.task_name),
                "plan_checkpoint": None
                if pd.isna(rec.checkpoint)
                else str(rec.checkpoint),
                "family": rec.family,
                "subtype": rec.subtype,
                "recipe_json": rec.materialization_recipe_json,
                "state_key": parsed.state_key,
                "step": parsed.step,
                "root_key": parsed.root_key,
                "ordering": parsed.ordering,
                "ordering_key": parsed.ordering_key,
                "state_id": parsed.state_id,
                "swap_class": parsed.swap_class,
                "representative": parsed.representative,
                "depth_shallow": parsed.depth_shallow,
                "depth_deep": parsed.depth_deep,
                "depth_direction": parsed.depth_direction,
                "context": parsed.context,
                "context_id": parsed.context_id,
                "pair_index": parsed.pair_index,
                "packing_index": parsed.packing_index,
                "site_class": parsed.site_class,
                "site_representative": parsed.site_representative,
                "amplitude": parsed.amplitude,
                "source_state_key": parsed.source_state_key,
            }
        )
    out = pd.DataFrame(rows)
    out = out.merge(
        roots[["root_key", "tier", "facet_label", "lattice", "x_Mo", "layout"]],
        on="root_key",
        how="left",
        validate="many_to_one",
        suffixes=("", "_root"),
    )
    if out["tier"].isna().any():
        bad = out.loc[out["tier"].isna(), "node_key"].head(3).tolist()
        raise ValueError(f"selected nodes without root metadata: {bad}")
    return out.sort_values("node_key").reset_index(drop=True)


# --- per-node result reading --------------------------------------------------


def _read_one(args: tuple[str, str, str, bool]) -> dict[str, Any]:
    results_root, node_id, node_kind, keep_diag = args
    base = Path(results_root) / "nodes" / node_id
    out: dict[str, Any] = {"node_id": node_id}
    path = base / "node_result.json"
    if not path.is_file():
        out.update(result_present=False, state="missing_result")
        return out
    data, sha = read_bytes_checked(path)
    payload = json.loads(data)
    if payload.get("node_id") != node_id:
        raise ValueError(f"{path}: node_id mismatch")
    produced = payload.get("produced_structure_ids") or []
    out.update(
        result_present=True,
        result_sha256=sha,
        state=payload.get("state"),
        failure_class=payload.get("failure_class"),
        failure_reason=(payload.get("failure_reason") or "")[:300],
        converged=payload.get("converged"),
        energy_eV=payload.get("energy_eV"),
        max_force_eV_per_A=payload.get("max_force_eV_per_A"),
        optimizer_steps=payload.get("optimizer_steps"),
        structure_id=produced[0] if produced else None,
        n_produced=len(produced),
        calculation_id=payload.get("resolved_calculation_id"),
    )
    if keep_diag:
        out["diagnostics_json"] = payload.get("diagnostics_json")
    calc_id = out["calculation_id"]
    if out["state"] == "success" and calc_id and node_kind in RELAX_KINDS:
        spec_path = base / "calculation" / str(calc_id) / "spec.json"
        if spec_path.is_file():
            sdata, ssha = read_bytes_checked(spec_path)
            spec = json.loads(sdata)
            out.update(
                spec_sha256=ssha,
                exec_task=spec.get("task_name"),
                exec_checkpoint=spec.get("checkpoint"),
                exec_mode=spec.get("calculation_mode"),
                exec_fmax=spec.get("fmax_eV_per_A"),
                exec_structure_id=spec.get("structure_id"),
            )
    return out


def read_node_results(
    results_root: Path,
    selected: pd.DataFrame,
    *,
    workers: int,
    chunksize: int = 256,
) -> pd.DataFrame:
    args = [
        (
            str(results_root),
            str(r.node_id),
            str(r.node_kind),
            bool(r.step == "materialize" and r.amplitude < 1.0),
        )
        for r in selected.itertuples(index=False)
    ]
    records: list[dict[str, Any]]
    if workers <= 1:
        records = [_read_one(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(_read_one, args, chunksize=chunksize))
    frame = pd.DataFrame(records)
    for col in (
        "result_sha256",
        "failure_class",
        "failure_reason",
        "converged",
        "energy_eV",
        "max_force_eV_per_A",
        "optimizer_steps",
        "structure_id",
        "n_produced",
        "calculation_id",
        "diagnostics_json",
        "spec_sha256",
        "exec_task",
        "exec_checkpoint",
        "exec_mode",
        "exec_fmax",
        "exec_structure_id",
    ):
        if col not in frame.columns:
            frame[col] = None
    frame["usable"] = (frame["state"] == "success") & (
        frame["converged"].fillna(True).astype(bool)
    )
    # Relaxations must be converged explicitly; materializations carry None.
    is_relax = (
        selected.set_index("node_id").loc[frame["node_id"], "step"].to_numpy()
        == "relax"
    )
    frame.loc[is_relax, "usable"] = (frame.loc[is_relax, "state"] == "success") & (
        frame.loc[is_relax, "converged"] == True  # noqa: E712 - explicit True only
    )
    return frame


def node_status_reason(row: Any) -> str:
    if not row.get("result_present", True):
        return "no node_result.json on disk"
    state = row.get("state")
    if state != "success":
        cls = row.get("failure_class") or state
        return f"node state {state} ({cls})"
    if row.get("step") == "relax" and row.get("converged") is not True:
        return "relaxation not converged"
    return "usable"


def bulk_entries(
    frame: pd.DataFrame, column: str, rel: Iterable[str]
) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for r, sha in zip(rel, frame[column], strict=True):
        if isinstance(sha, str):
            out.append((r, sha))
    return out


def as_float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def finite(values: Iterable[float]) -> list[float]:
    return [float(v) for v in values if v is not None and np.isfinite(v)]
