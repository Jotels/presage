"""Staged, append-only extraction of the v4 response-descriptor library.

    <out>/
      inputs/input_ledger.json               every input path + sha256
      stage01_node_index/                    selected nodes + node_result/spec fields
      stage02_structures/                    compact structures + root layers
      stage03_state_metrics/                 per-structure layer metrics
      stage04_observations/                  ordering / context / energy contrasts
      stage05_layout_values/                 one value per descriptor, variant, root
      curves/                                composition / facet / class curves
      library/                               compact candidate library (wide + long)
      catalog/                               descriptor catalog (json, csv, md)
      diagnostics/                           coverage, missingness, reproducibility,
                                             constrained-reference and v3 checks
      REPORT.md
      FROZEN_MANIFEST.json                   written LAST; completion marker

Append-only: a directory that already holds FROZEN_MANIFEST.json is never
written again. Completed stages (STAGE_COMPLETE.json with a matching
fingerprint and matching file hashes) are reused on resume; nothing outside
`<out>` is ever written, and the v4 plan/results trees are only read.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from presage.ingest.hashing import sha256_file
from presage.response_v4 import aggregate
from presage.response_v4.contract import (
    ARMS,
    LIBRARY_NAME,
    LIBRARY_VERSION,
    SHELL_FACTOR,
    all_specs,
    catalog_payload,
    catalog_sha256,
    thresholds_payload,
    validate_catalog,
)
from presage.response_v4.descriptors import layout_values
from presage.response_v4.guard import ResponseLedger, check_path
from presage.response_v4.index import (
    load_plan,
    node_status_reason,
    read_node_results,
    select_nodes,
)
from presage.response_v4.observations import (
    Inputs,
    build_observations,
    compute_state_metrics,
)
from presage.response_v4.structures import (
    LayerUnavailable,
    RootLayers,
    read_structures,
    resolve_root_layers,
    structures_from_frame,
)

MANIFEST = "FROZEN_MANIFEST.json"
STAGE_MARKER = "STAGE_COMPLETE.json"
FLOAT_FORMAT = "%.12g"


class FrozenOutputError(RuntimeError):
    """The output directory already holds a frozen library."""


def _log(msg: str) -> None:
    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {msg}", flush=True)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, float_format=FLOAT_FORMAT, lineterminator="\n")
    tmp.replace(path)


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n"
    )
    tmp.replace(path)


def write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


class Stage:
    def __init__(self, out: Path, name: str, fingerprint: str) -> None:
        self.dir = out / name
        self.name = name
        self.fingerprint = fingerprint

    def complete(self) -> dict[str, Any] | None:
        marker = self.dir / STAGE_MARKER
        if not marker.is_file():
            return None
        payload: dict[str, Any] = json.loads(marker.read_text())
        if payload.get("fingerprint") != self.fingerprint:
            return None
        for rel, sha in payload.get("files", {}).items():
            path = self.dir / rel
            if not path.is_file() or sha256_file(path) != sha:
                return None
        return payload

    def finish(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        files = {
            str(p.relative_to(self.dir)): sha256_file(p)
            for p in sorted(self.dir.rglob("*"))
            if p.is_file() and p.name != STAGE_MARKER and not p.name.endswith(".tmp")
        }
        payload = {
            "stage": self.name,
            "fingerprint": self.fingerprint,
            "files": files,
            **(extra or {}),
        }
        write_json(payload, self.dir / STAGE_MARKER)
        return payload


def _git_state(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", "-C", str(repo), *args],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except Exception:  # noqa: BLE001 - provenance only
            return ""

    status = run(
        "status",
        "--porcelain",
        "--",
        "src/presage/response_v4",
        "scripts/extract_rumpling_response_v4_descriptors.py",
    )
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "library_code_dirty": bool(status),
        "library_code_status": status,
    }


def _code_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _surface_config(
    plan_manifest: dict[str, Any], ledger: ResponseLedger, repo: Path
) -> tuple[Any, float]:
    from presage.ensemble.surface.config import load_surface_ensemble_config
    from presage.ordering.config import load_ordering_config

    config_path = Path(str(plan_manifest["config_path"]))
    if not config_path.is_absolute():
        config_path = repo / config_path
    ledger.record(config_path, "ordering_config")
    if sha256_file(config_path) != plan_manifest.get("config_sha256"):
        raise ValueError(f"{config_path} differs from the frozen plan's config")
    ordering = load_ordering_config(config_path)
    surface_path = Path(ordering.inherits.surface_ensemble_config)
    if not surface_path.is_absolute():
        surface_path = repo / surface_path
    ledger.record(surface_path, "surface_ensemble_config")
    expected = (plan_manifest.get("inherited_config_sha256") or {}).get(
        "surface_ensemble_config"
    )
    if expected and sha256_file(surface_path) != expected:
        raise ValueError(
            f"{surface_path} differs from the frozen plan's surface config"
        )
    factor = float(ordering.single_swaps.coordination_cutoff_factor)
    if abs(factor - SHELL_FACTOR) > 1e-12:
        raise ValueError(
            f"frozen coordination_cutoff_factor {factor} != "
            f"library SHELL_FACTOR {SHELL_FACTOR}"
        )
    return load_surface_ensemble_config(surface_path), factor


def run_pipeline(
    *,
    runtime_root: Path,
    out_root: Path,
    repo_root: Path,
    workers: int = 1,
    root_filter: str | None = None,
    v3_descriptor_table: Path | None = None,
    log: Callable[[str], None] = _log,
) -> dict[str, Any]:
    validate_catalog()
    check_path(out_root)
    out_root = out_root.resolve()
    runtime_root = runtime_root.resolve()
    for protected in (runtime_root, runtime_root / "plan", runtime_root / "results"):
        inside = protected != runtime_root and protected in out_root.parents
        if out_root == protected or inside:
            raise FrozenOutputError(
                f"{out_root}: output may not be the v4 runtime or live inside its "
                "plan/results trees"
            )
    if (out_root / MANIFEST).exists():
        raise FrozenOutputError(
            f"{out_root} already holds a frozen library (append-only)"
        )
    out_root.mkdir(parents=True, exist_ok=True)

    ledger = ResponseLedger()
    plan_root = runtime_root / "plan"
    results_root = runtime_root / "results"
    ledger.check(plan_root)
    ledger.check(results_root)

    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "runtime": str(runtime_root),
                "filter": root_filter,
                "catalog": catalog_sha256(),
                "code": _code_digest(),
                "version": LIBRARY_VERSION,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    log(f"library fingerprint {fingerprint[:16]}; catalog {catalog_sha256()[:16]}")

    # ---------------------------------------------------------------- stage 1
    plan = load_plan(plan_root, ledger)
    surface_config, _ = _surface_config(plan.manifest, ledger, repo_root)
    if root_filter:
        pattern = re.compile(root_filter)
        plan.roots = plan.roots[
            plan.roots["root_key"].map(lambda k: bool(pattern.search(k)))
        ]
        plan.roots = plan.roots.reset_index(drop=True)
    log(f"plan loaded: {len(plan.nodes)} nodes, {len(plan.roots)} roots in scope")

    s1 = Stage(out_root, "stage01_node_index", fingerprint)
    done = s1.complete()
    if done:
        index = pd.read_parquet(s1.dir / "node_index.parquet")
        for purpose, payload in done.get("bulk", {}).items():
            ledger.bulk[purpose] = payload
        log(f"stage01 reused: {len(index)} nodes")
    else:
        selected = select_nodes(plan)
        log(f"stage01: reading {len(selected)} node results with {workers} workers")
        results = read_node_results(results_root, selected, workers=workers)
        index = selected.merge(results, on="node_id", how="left", validate="one_to_one")
        index["status_reason"] = [
            node_status_reason(r) for r in index.to_dict("records")
        ]
        rel = [f"nodes/{n}/node_result.json" for n in index["node_id"]]
        ledger.record_bulk(
            "node_result_json",
            results_root,
            [
                (r, s)
                for r, s in zip(rel, index["result_sha256"], strict=True)
                if isinstance(s, str)
            ],
        )
        spec_rel = [
            f"nodes/{n}/calculation/{c}/spec.json"
            for n, c in zip(index["node_id"], index["calculation_id"], strict=True)
        ]
        ledger.record_bulk(
            "calculation_spec_json",
            results_root,
            [
                (r, s)
                for r, s in zip(spec_rel, index["spec_sha256"], strict=True)
                if isinstance(s, str)
            ],
        )
        write_parquet(index, s1.dir / "node_index.parquet")
        summary = (
            index.groupby(["tier", "step", "family", "context", "state"], dropna=False)
            .size()
            .rename("n")
            .reset_index()
        )
        write_csv(summary, s1.dir / "node_state_summary.csv")
        s1.finish(
            {
                "bulk": {
                    k: ledger.bulk[k]
                    for k in ("node_result_json", "calculation_spec_json")
                }
            }
        )
    log(f"stage01: {int(index['usable'].sum())} usable of {len(index)} selected nodes")

    # ---------------------------------------------------------------- stage 2
    s2 = Stage(out_root, "stage02_structures", fingerprint)
    layer_payload: dict[str, Any]
    done = s2.complete()
    if done:
        sframe = pd.read_parquet(s2.dir / "structures.parquet")
        layer_payload = json.loads((s2.dir / "root_layers.json").read_text())
        ledger.bulk["structure_json"] = done["bulk"]["structure_json"]
        log(f"stage02 reused: {len(sframe)} structures")
    else:
        need = index[index["usable"] & index["structure_id"].notna()]
        need = need[
            (need["step"] == "relax")
            | (need["node_kind"] == "surface_root_materialize")
        ]
        pairs = list(zip(need["node_id"], need["structure_id"], strict=True))
        log(f"stage02: reading {len(pairs)} structures")
        sframe = read_structures(results_root, pairs, workers=workers)
        ledger.record_bulk(
            "structure_json",
            results_root,
            [
                (f"nodes/{n}/structures/{s}.json", h)
                for n, s, h in zip(
                    sframe["node_id"],
                    sframe["structure_id"],
                    sframe["structure_sha256"],
                    strict=True,
                )
            ],
        )
        structures = structures_from_frame(sframe)
        layer_payload = {"layers": {}, "errors": {}}
        resolved: dict[str, Any] = layer_payload["layers"]
        errors: dict[str, str] = layer_payload["errors"]
        by_key = index.set_index("node_key")
        for root in plan.roots["root_key"]:
            try:
                pristine_row = (
                    by_key.loc[f"{root}/materialize"]
                    if f"{root}/materialize" in by_key.index
                    else None
                )
                relaxed_row = (
                    by_key.loc[f"{root}/relax"]
                    if f"{root}/relax" in by_key.index
                    else None
                )
                if (
                    pristine_row is None
                    or relaxed_row is None
                    or not bool(pristine_row["usable"])
                    or not bool(relaxed_row["usable"])
                ):
                    raise LayerUnavailable("root materialize/relax not usable")
                recipe = json.loads(pristine_row["recipe_json"] or "{}")
                root_layers = resolve_root_layers(
                    root_key=root,
                    recipe=recipe,
                    pristine=structures[str(pristine_row["node_id"])],
                    relaxed=structures[str(relaxed_row["node_id"])],
                    surface_config=surface_config,
                )
                resolved[root] = root_layers.payload()
            except (LayerUnavailable, KeyError) as exc:
                errors[root] = str(exc)
        write_parquet(sframe, s2.dir / "structures.parquet")
        write_json(layer_payload, s2.dir / "root_layers.json")
        s2.finish({"bulk": {"structure_json": ledger.bulk["structure_json"]}})
    structures = structures_from_frame(sframe)
    layers = {k: RootLayers.from_payload(v) for k, v in layer_payload["layers"].items()}
    log(
        f"stage02: {len(structures)} structures; layers for {len(layers)} roots, "
        f"{len(layer_payload['errors'])} unresolved"
    )

    relax = _unique_index(index[index["step"] == "relax"], "state_key")
    mats = _unique_index(
        index[(index["step"] == "materialize") & (index["amplitude"] < 1.0)],
        "state_key",
    )
    hyp = _unique_index(plan.hypotheses, "hypothesis_key")
    inputs = Inputs(
        relax=relax,
        materialize=mats,
        structures=structures,
        layers=layers,
        layer_errors=layer_payload["errors"],
        hypotheses=hyp,
    )

    # ---------------------------------------------------------------- stage 3
    s3 = Stage(out_root, "stage03_state_metrics", fingerprint)
    if s3.complete():
        smetrics = pd.read_parquet(s3.dir / "state_metrics.parquet")
        log("stage03 reused")
    else:
        smetrics = compute_state_metrics(inputs)
        write_parquet(smetrics, s3.dir / "state_metrics.parquet")
        write_csv(smetrics, s3.dir / "state_metrics.csv")
        s3.finish()
    log(
        f"stage03: {int((smetrics['status'] == 'computed').sum())} "
        "state metric rows computed"
    )

    # ---------------------------------------------------------------- stage 4
    s4 = Stage(out_root, "stage04_observations", fingerprint)
    names = ("ordering", "context", "energy", "shell_radius")
    if s4.complete():
        obs = {n: pd.read_parquet(s4.dir / f"{n}_observations.parquet") for n in names}
        log("stage04 reused")
    else:
        obs = build_observations(inputs)
        for n in names:
            write_parquet(obs[n], s4.dir / f"{n}_observations.parquet")
            write_csv(obs[n], s4.dir / f"{n}_observations.csv")
        s4.finish()
    for n in ("ordering", "context", "energy"):
        f = obs[n]
        counts = f["status"].value_counts().to_dict() if not f.empty else {}
        log(f"stage04: {n} observations {counts}")

    # ---------------------------------------------------------------- stage 5
    s5 = Stage(out_root, "stage05_layout_values", fingerprint)
    if s5.complete():
        values = pd.read_parquet(s5.dir / "layout_values.parquet")
        log("stage05 reused")
    else:
        values = layout_values(plan.roots, obs, smetrics)
        write_parquet(values, s5.dir / "layout_values.parquet")
        write_csv(values, s5.dir / "layout_values.csv")
        s5.finish()
    log(
        f"stage05: {len(values)} layout values "
        f"({int((values['status'] == 'computed').sum())} computed)"
    )

    # ---------------------------------------------------------------- products
    curves = aggregate.build_curves(values, plan.roots)
    write_csv(curves, out_root / "curves" / "curves_long.csv")
    write_parquet(curves, out_root / "curves" / "curves_long.parquet")
    class_curves = _class_curves(obs, plan.roots)
    write_csv(class_curves, out_root / "curves" / "class_resolved_curves.csv")
    lib = aggregate.library_tables(curves)
    write_csv(
        lib["wide"], out_root / "library" / "candidate_library_facet_balanced_wide.csv"
    )
    write_csv(
        lib["facet_wide"],
        out_root / "library" / "candidate_library_facet_resolved_wide.csv",
    )
    write_csv(lib["long"], out_root / "library" / "candidate_library_long.csv")
    write_csv(lib["reference_wide"], out_root / "library" / "reference_curves_wide.csv")

    write_json(catalog_payload(), out_root / "catalog" / "descriptor_catalog.json")
    write_csv(_catalog_frame(), out_root / "catalog" / "descriptor_catalog.csv")
    write_text(_catalog_markdown(), out_root / "catalog" / "descriptor_catalog.md")

    cov = aggregate.coverage(values, curves)
    write_csv(cov["coverage"], out_root / "diagnostics" / "descriptor_coverage.csv")
    write_csv(cov["reasons"], out_root / "diagnostics" / "missingness_reasons.csv")
    repro = aggregate.reproducibility(curves, values)
    write_csv(repro, out_root / "diagnostics" / "reproducibility.csv")
    write_csv(
        aggregate.library_metadata(curves, repro),
        out_root / "library" / "candidate_library_metadata.csv",
    )
    node_cov = _node_coverage(index)
    write_csv(node_cov, out_root / "diagnostics" / "node_coverage.csv")
    obs_cov = _observation_coverage(obs)
    write_csv(obs_cov, out_root / "diagnostics" / "observation_status.csv")
    ref_checks = _constrained_checks(obs["energy"])
    write_json(
        ref_checks, out_root / "diagnostics" / "constrained_reference_checks.json"
    )
    write_json(
        {"errors": layer_payload["errors"], "n_resolved": len(layers)},
        out_root / "diagnostics" / "root_layer_resolution.json",
    )
    v3 = _v3_crosscheck(
        smetrics,
        v3_descriptor_table or results_root / "descriptors_v3" / "descriptors.parquet",
        ledger,
    )
    write_json(v3, out_root / "diagnostics" / "v3_sigma_crosscheck.json")
    unavailable = _unavailable_groups(values)
    write_csv(
        unavailable, out_root / "diagnostics" / "unavailable_descriptor_groups.csv"
    )

    write_json(ledger.payload(), out_root / "inputs" / "input_ledger.json")
    report = _report(
        plan,
        index,
        obs,
        values,
        curves,
        cov["coverage"],
        repro,
        ref_checks,
        v3,
        layer_payload["errors"],
        root_filter,
    )
    write_text(report, out_root / "REPORT.md")

    outputs = {
        str(p.relative_to(out_root)): sha256_file(p)
        for p in sorted(out_root.rglob("*"))
        if p.is_file() and p.name != MANIFEST and not p.name.endswith(".tmp")
    }
    manifest = {
        "library": LIBRARY_NAME,
        "library_version": LIBRARY_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "frozen": True,
        "outcome_blind": True,
        "outcome_files_read": False,
        "experiment_tables_read": False,
        "association_or_evaluation_artifacts_read": False,
        "models_fit": False,
        "permutation_tests_run": False,
        "cross_task_energy_differences": False,
        "uma_calculations_launched": False,
        "v4_results_modified": False,
        "runtime_root": str(runtime_root),
        "plan_manifest_sha256": sha256_file(plan_root / "campaign_manifest.json"),
        "root_filter": root_filter,
        "smoke": bool(root_filter),
        "fingerprint": fingerprint,
        "catalog_sha256": catalog_sha256(),
        "code_sha256": _code_digest(),
        "thresholds": thresholds_payload(),
        "arms": {
            k: {
                "tiers": a.tiers,
                "design_layouts": a.design_layouts,
                "primary_layouts": a.primary_layouts,
                "independent_layouts": a.independent_layouts,
            }
            for k, a in ARMS.items()
        },
        "n_candidates": sum(1 for s in all_specs() if s.candidate),
        "n_reference_curves": sum(1 for s in all_specs() if not s.candidate),
        "counts": {
            "selected_nodes": len(index),
            "usable_nodes": int(index["usable"].sum()),
            "structures": len(structures),
            "roots_with_layers": len(layers),
            "layout_values": len(values),
            "layout_values_computed": int((values["status"] == "computed").sum()),
            "curve_rows": len(curves),
        },
        "git": _git_state(repo_root),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
        "input_ledger": ledger.payload(),
        "outputs_sha256": outputs,
    }
    write_json(manifest, out_root / MANIFEST)
    log(f"frozen manifest written: {out_root / MANIFEST}")
    return manifest


def _unique_index(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    out = frame.set_index(column)
    if not out.index.is_unique:
        dup = out.index[out.index.duplicated()].unique()[:3].tolist()
        raise ValueError(f"duplicate {column} values: {dup}")
    return out


# --- products helpers -------------------------------------------------------------


def _class_curves(obs: dict[str, pd.DataFrame], roots: pd.DataFrame) -> pd.DataFrame:
    """Per-class (A-H) curves of the main clean and context responses.

    Diagnostic decomposition only (not candidates): equal weight per
    representative within a layout, then per layout over the core primary
    layouts; all available layouts recorded.
    """
    rows: list[pd.DataFrame] = []
    o = obs["ordering"]
    if not o.empty:
        o = o[(o["ordering"] == "swap") & (o["status"] == "computed")]
        for metric in (
            "dsigma_top",
            "dprot_top",
            "field_rms_top",
            "response_radius_top",
            "dd12",
            "dsigma_L1",
        ):
            per_layout = (
                o.groupby(["tier", "facet_label", "x_Mo", "layout", "swap_class"])[
                    metric
                ]
                .mean()
                .reset_index()
            )
            rows.append(_collapse_layouts(per_layout, metric, "clean_ordering"))
    c = obs["context"]
    if not c.empty:
        c = c[(c["status"] == "computed") & (c["ordering"].isin(["parent", "swap"]))]
        c = c[(c["representative"].fillna(0) == 0)]
        c = c.assign(swap_class=c["swap_class"].fillna("parent"))
        for ctx in (
            "single_H",
            "single_OH",
            "volmer_initial#p0",
            "volmer_final#p0",
            "O_low",
            "O_high",
            "water_clean#k0",
        ):
            sub = c[c["context_id"] == ctx]
            per_layout = (
                sub.groupby(["tier", "facet_label", "x_Mo", "layout", "swap_class"])[
                    "dsigma_top"
                ]
                .mean()
                .reset_index()
            )
            rows.append(_collapse_layouts(per_layout, "dsigma_top", f"context:{ctx}"))
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _collapse_layouts(
    per_layout: pd.DataFrame, metric: str, family: str
) -> pd.DataFrame:
    out = []
    for set_name, layouts in (("primary", (0, 1)), ("all", (0, 1, 2, 3))):
        sub = per_layout[per_layout["layout"].isin(layouts)]
        g = sub.groupby(["tier", "facet_label", "x_Mo", "swap_class"])[metric]
        frame = (
            g.agg(["mean", "size", "std"])
            .reset_index()
            .rename(columns={"mean": "value", "size": "n_layouts", "std": "layout_sd"})
        )
        frame["metric"] = metric
        frame["family"] = family
        frame["layout_set"] = set_name
        out.append(frame)
    return pd.concat(out, ignore_index=True)


def _catalog_frame() -> pd.DataFrame:
    rows = []
    for spec in all_specs():
        p = spec.payload()
        rows.append(
            {
                "name": spec.name,
                "candidate": spec.candidate,
                "library_tier": spec.library_tier,
                "family": spec.family,
                "quantity_kind": spec.quantity_kind,
                "units": spec.units,
                "arm": spec.arm,
                "primary_layouts": " ".join(map(str, ARMS[spec.arm].primary_layouts)),
                "variants": " ".join(spec.variants),
                "recipe": spec.recipe,
                "params": json.dumps(spec.params, sort_keys=True),
                "definition": spec.definition,
                "sign_convention": spec.sign_convention,
                "rationale": spec.rationale,
                "caveats": spec.caveats,
                "x_grid": " ".join(f"{x:g}" for x in p["arm_detail"]["x_grid"]),
            }
        )
    return pd.DataFrame(rows)


def _catalog_markdown() -> str:
    lines = [
        "# PRESAGE v4 response-descriptor catalog",
        "",
        "Outcome-blind. Written from the campaign design and physical reasoning only;",
        "order is family order, not a ranking.",
        "",
        "## Analysis arms",
        "",
        "| arm | tiers | design layouts | primary (core) layouts "
        "| robustness layouts | x grid | description |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm in ARMS.values():
        lines.append(
            f"| {arm.name} | {', '.join(arm.tiers)} | {arm.design_layouts} | "
            f"{arm.primary_layouts} | {arm.independent_layouts or '-'} | "
            f"{arm.x_grid[0]:g}-{arm.x_grid[-1]:g} ({len(arm.x_grid)} pts) | "
            f"{arm.description} |"
        )
    lines += [
        "",
        "## Thresholds",
        "",
        "```json",
        json.dumps(thresholds_payload(), indent=2, sort_keys=True),
        "```",
        "",
    ]
    family = None
    for spec in all_specs():
        if spec.family != family:
            family = spec.family
            lines += [f"## {family}", ""]
        tag = "candidate" if spec.candidate else "reference (not a candidate)"
        lines += [
            f"### `{spec.name}`",
            "",
            f"- **status**: {tag}; library tier `{spec.library_tier}`",
            f"- **kind / units**: {spec.quantity_kind} / {spec.units}",
            f"- **arm**: {spec.arm}; variants: {', '.join(spec.variants)}",
            f"- **definition**: {spec.definition}",
            f"- **sign**: {spec.sign_convention}",
            f"- **rationale**: {spec.rationale}",
        ]
        if spec.caveats:
            lines.append(f"- **caveats**: {spec.caveats}")
        lines.append("")
    return "\n".join(lines)


def _node_coverage(index: pd.DataFrame) -> pd.DataFrame:
    frame = index.assign(
        constrained=index["amplitude"] < 1.0,
        not_converged=(index["state"] == "not_converged"),
        blocked=(index["state"] == "blocked"),
    )
    g = frame[frame["step"] == "relax"].groupby(
        ["tier", "family", "context", "constrained"], dropna=False
    )
    out = g.agg(
        n_planned=("node_id", "size"),
        n_usable=("usable", "sum"),
        n_not_converged=("not_converged", "sum"),
        n_blocked=("blocked", "sum"),
    )
    out = out.reset_index()
    out["usable_fraction"] = out["n_usable"] / out["n_planned"]
    return out


def _observation_coverage(obs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name in ("ordering", "context", "energy"):
        f = obs[name]
        if f.empty:
            continue
        keys = ["tier", "context_id"] if name != "ordering" else ["tier", "ordering"]
        for k, g in f.groupby(keys, dropna=False):
            vc = g["status"].value_counts()
            rows.append(
                {
                    "observation": name,
                    "group": "/".join(map(str, k)),
                    "n": len(g),
                    "computed": int(vc.get("computed", 0)),
                    "unavailable": int(vc.get("unavailable", 0)),
                    "refused": int(vc.get("refused", 0)),
                }
            )
    return pd.DataFrame(rows)


def _constrained_checks(energy: pd.DataFrame) -> dict[str, Any]:
    if energy.empty:
        return {"n": 0}
    ok = energy[energy["status"] == "computed"]
    out: dict[str, Any] = {
        "n_references": len(energy),
        "status_counts": energy["status"].value_counts().to_dict(),
        "refusal_reasons": energy.loc[energy["status"] == "refused", "reason"]
        .str.replace(r"[-+]?\d+\.\d+(e[-+]?\d+)?", "#", regex=True)
        .value_counts()
        .to_dict(),
        "unavailable_reasons": energy.loc[energy["status"] == "unavailable", "reason"]
        .str.replace(r"surface/[^ ']*", "<key>", regex=True)
        .str.replace(r"[-+]?\d+\.\d+(e[-+]?\d+)?", "#", regex=True)
        .value_counts()
        .head(30)
        .to_dict(),
    }
    if not ok.empty:
        out.update(
            {
                "tasks": ok["task"].value_counts().to_dict(),
                "checkpoints": ok["checkpoint"].value_counts().to_dict(),
                "max_constrained_z_deviation_A": float(
                    ok["max_constrained_z_deviation_A"].max()
                ),
                "max_abs_sigma_source_vs_recorded_A": float(
                    (ok["sigma_source_A"] - ok["sigma_source_recorded_A"]).abs().max()
                ),
                "max_abs_sigma_realized_vs_imposed_A": float(
                    (ok["sigma_realized_A"] - ok["sigma_imposed_recorded_A"])
                    .abs()
                    .max()
                ),
                "n_negative_f": int(ok["negative_f"].sum()),
                "negative_f_by_context_amplitude": ok[ok["negative_f"]]
                .groupby(["context_id", "amplitude"])
                .size()
                .rename("n")
                .reset_index()
                .to_dict("records"),
                "f_eV_quantiles_by_amplitude": {
                    str(a): g["f_eV"]
                    .quantile([0.05, 0.25, 0.5, 0.75, 0.95])
                    .round(6)
                    .to_dict()
                    for a, g in ok.groupby("amplitude")
                },
            }
        )
    return out


def _v3_crosscheck(
    smetrics: pd.DataFrame, table: Path, ledger: ResponseLedger
) -> dict[str, Any]:
    """Our sigma_top vs the frozen v3 extractor's value for the same state."""
    if not table.is_file():
        return {"available": False, "reason": f"{table} not found"}
    import pyarrow.parquet as pq

    ledger.record(table, "v3_descriptor_table_for_sigma_crosscheck")
    t = pq.read_table(
        table,
        columns=["descriptor_name", "hypothesis_key", "status", "value"],
        filters=[("descriptor_name", "=", "v3_top_layer_rumpling_std_A")],
    ).to_pandas()
    t = t[t["status"] == "computed"]
    ours = smetrics[(smetrics["status"] == "computed") & (smetrics["amplitude"] == 1.0)]
    m = ours.merge(t, left_on="state_key", right_on="hypothesis_key", how="inner")
    if m.empty:
        return {"available": True, "n_matched": 0}
    diff = (m["sigma_top"] - m["value"]).abs()
    return {
        "available": True,
        "n_v3_rows": len(t),
        "n_ours": len(ours),
        "n_matched": len(m),
        "max_abs_diff_A": float(diff.max()),
        "n_abs_diff_gt_1e-9": int((diff > 1e-9).sum()),
        "worst": m.loc[
            diff.nlargest(5).index, ["state_key", "sigma_top", "value"]
        ].to_dict("records"),
    }


def _unavailable_groups(values: pd.DataFrame) -> pd.DataFrame:
    prim = values[values["variant"] == "primary"]
    g = prim.groupby("descriptor")["status"].value_counts().unstack(fill_value=0)
    g["computed_fraction"] = g.get("computed", 0) / g.sum(axis=1)
    return g.reset_index().sort_values("computed_fraction")


def _fmt(v: Any, nd: int = 3) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "-" if not np.isfinite(f) else f"{f:.{nd}f}"


def _report(
    plan: Any,
    index: pd.DataFrame,
    obs: dict[str, pd.DataFrame],
    values: pd.DataFrame,
    curves: pd.DataFrame,
    cov: pd.DataFrame,
    repro: pd.DataFrame,
    ref_checks: dict[str, Any],
    v3: dict[str, Any],
    layer_errors: dict[str, str],
    root_filter: str | None,
) -> str:
    specs = {s.name: s for s in all_specs()}
    lines = [
        "# PRESAGE v4 response-descriptor library -- extraction report",
        "",
        "Outcome-blind: no historical outcome, association, evaluation or experiment",
        "table was read; no model was fit; no permutation test was run.",
        "",
    ]
    if root_filter:
        lines += [f"**SMOKE RUN** restricted to roots matching `{root_filter}`.", ""]
    lines += [
        "## Inputs",
        "",
        f"- roots in scope: {len(plan.roots)} "
        f"({plan.roots.groupby('tier').size().to_dict()})",
        f"- selected nodes: {len(index)}; usable (success and converged): "
        f"{int(index['usable'].sum())}",
        f"- root layer resolution failures: {len(layer_errors)}",
        f"- v3 sigma_top cross-check: matched {v3.get('n_matched')}, "
        f"max |diff| {_fmt(v3.get('max_abs_diff_A'), 12)} A",
        "",
        "## Observations",
        "",
        "| family | computed | unavailable | refused |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in ("ordering", "context", "energy"):
        f = obs[name]
        vc = f["status"].value_counts() if not f.empty else pd.Series(dtype=int)
        lines.append(
            f"| {name} | {int(vc.get('computed', 0))} | "
            f"{int(vc.get('unavailable', 0))} | {int(vc.get('refused', 0))} |"
        )
    lines += [
        "",
        "## Constrained-rumpling references",
        "",
        "```json",
        json.dumps(
            {
                k: ref_checks.get(k)
                for k in (
                    "n_references",
                    "status_counts",
                    "tasks",
                    "checkpoints",
                    "max_constrained_z_deviation_A",
                    "n_negative_f",
                )
            },
            indent=2,
            default=_json_default,
        ),
        "```",
        "",
    ]
    lines += [
        "## Candidate coverage and reproducibility (primary variant, core layouts)",
        "",
        "| descriptor | tier | kind | facet-balanced supported / grid "
        "| split-half r (fcc / bcc) | eta2 (fcc / bcc) |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    for spec in all_specs():
        c = cov[
            (cov["descriptor"] == spec.name) & (cov["tier"] == ARMS[spec.arm].tiers[0])
        ]
        if c.empty:
            lines.append(
                f"| {spec.name} | {spec.library_tier} | {spec.quantity_kind} "
                "| 0 / 0 | - | - |"
            )
            continue
        r0 = c.iloc[0]
        sup = r0.get("supported_points@facet_balanced", 0)
        grid = r0.get("grid_points@facet_balanced", 0)
        sh = []
        et = []
        for facet in ("fcc(111)", "bcc(110)"):
            rr = repro[
                (repro["descriptor"] == spec.name) & (repro["facet_label"] == facet)
            ]
            s = rr[rr["check"] == "split_half_layouts"]
            e = rr[rr["check"] == "composition_eta2_all_design_layouts"]
            sh.append(_fmt(s["pearson"].iloc[0], 2) if len(s) else "-")
            et.append(_fmt(e["eta2"].iloc[0], 2) if len(e) and "eta2" in e else "-")
        lines.append(
            f"| {spec.name}{'' if spec.candidate else ' (ref)'} "
            f"| {specs[spec.name].library_tier} | {spec.quantity_kind} "
            f"| {_fmt(sup, 0)} / {_fmt(grid, 0)} | {' / '.join(sh)} "
            f"| {' / '.join(et)} |"
        )
    lines.append("")
    return "\n".join(lines)
