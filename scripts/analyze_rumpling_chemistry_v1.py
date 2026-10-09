#!/usr/bin/env python3
"""Analyze the post-v4 rumpling-chemistry companion.

Scientific scope
----------------
This script reads ONLY:
  * the frozen rumpling-chemistry companion plan/results,
  * its source-state contract,
  * v4 structural descriptors/results needed to attach source-state rumpling.

It does not read historical HER outcomes or retrospective descriptor-association
tables.

The primary analysis unit is one relaxed SOURCE SURFACE STATE (parent, E, H),
not each adsorption site / NEB as an independent sample.  Raw site/pair rows
are retained, then summarized per source state.  Ordering-induced changes are
computed against each state's matched clean parent.

H attachment energies are raw parent-relative OC25 electronic energies:
    E(source + H*) - E(source)
The unknown isolated-H reference offset is therefore NOT supplied and no
absolute adsorption free energy / Delta G_H claim is made.

Volmer barriers are the recorded dry OC25 electronic-energy NEB proxies.  The
primary state summaries use only NEBs whose NodeResult is success AND whose
recorded converged flag is true.  Non-converged barriers remain in the raw
table for transparent coverage accounting.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from presage.campaign import store
from presage.campaign.status import NodeResult, read_node_result


DEFAULT_RUNTIME = Path(
    "/home/scratch12/jels/presage/runtime/rumpling_chemistry_v1"
)
DEFAULT_V4 = Path(
    "/home/scratch12/jels/presage/runtime/rumpling_response_v4"
)
DEFAULT_RESCUE = Path(
    "/home/scratch12/jels/presage/runtime/rumpling_chemistry_neb_rescue_v1"
)

H_RE = re.compile(r"/single_ads:H@(?P<site>.+):r(?P<rep>\d+)/relax$")
PAIR_RE = re.compile(r"/volmer_pair(?:#pair(?P<pair>\d+))?/neb$")


def _result(
    root: Path,
    node_id: str,
    *,
    cache: dict[tuple[str, str], NodeResult | None],
    counter: list[int],
) -> NodeResult | None:
    key = (str(root), node_id)
    if key not in cache:
        cache[key] = read_node_result(root, node_id)
        counter[0] += 1
        if counter[0] == 1 or counter[0] % 500 == 0:
            print(
                f"[presage] chemistry analysis: read {counter[0]} result markers",
                flush=True,
            )
    return cache[key]


def _source_from_h(key: str) -> str | None:
    marker = "/single_ads:H@"
    return key.split(marker, 1)[0] if marker in key else None


def _source_from_neb(key: str) -> str | None:
    marker = "/volmer_pair"
    return key.split(marker, 1)[0] if marker in key else None


def _safe_json(payload: str | None) -> dict[str, Any]:
    if not payload:
        return {}
    try:
        value = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q))


def _distribution(values: list[float], prefix: str) -> dict[str, float | int]:
    arr = np.asarray([float(v) for v in values if np.isfinite(v)], dtype=float)
    out: dict[str, float | int] = {f"n_{prefix}": int(arr.size)}
    if arr.size == 0:
        for name in ("mean", "median", "min", "max", "std", "iqr", "range", "q10", "q90"):
            out[f"{prefix}_{name}_eV"] = math.nan
        return out

    out[f"{prefix}_mean_eV"] = float(np.mean(arr))
    out[f"{prefix}_median_eV"] = float(np.median(arr))
    out[f"{prefix}_min_eV"] = float(np.min(arr))
    out[f"{prefix}_max_eV"] = float(np.max(arr))
    out[f"{prefix}_std_eV"] = (
        float(np.std(arr, ddof=1)) if arr.size >= 2 else math.nan
    )
    # Dispersion is undefined for a one-point sample.  NumPy would return
    # IQR=range=0, but that is not evidence of a homogeneous catalytic
    # landscape; it is simply no information about landscape width.
    if arr.size >= 2:
        q25 = _quantile(arr, 0.25)
        q75 = _quantile(arr, 0.75)
        out[f"{prefix}_iqr_eV"] = q75 - q25
        out[f"{prefix}_range_eV"] = float(np.max(arr) - np.min(arr))
    else:
        out[f"{prefix}_iqr_eV"] = math.nan
        out[f"{prefix}_range_eV"] = math.nan
    out[f"{prefix}_q10_eV"] = _quantile(arr, 0.10)
    out[f"{prefix}_q90_eV"] = _quantile(arr, 0.90)
    return out


def _spearman(frame: pd.DataFrame, x: str, y: str) -> tuple[int, float, float]:
    clean = frame[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 3 or clean[x].nunique() < 2 or clean[y].nunique() < 2:
        return len(clean), math.nan, math.nan
    result = spearmanr(clean[x], clean[y])
    return len(clean), float(result.statistic), float(result.pvalue)


def _partial_spearman_one_control(
    frame: pd.DataFrame,
    x: str,
    y: str,
    control: str,
) -> tuple[int, float]:
    """Partial Spearman rho for x/y after controlling one continuous axis.

    This is the ordinary partial-correlation identity applied to Spearman
    rank correlations.  It is descriptive only; no permutation procedure
    is used and no p-value is reported for this adjusted statistic.
    """
    clean = (
        frame[[x, y, control]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if (
        len(clean) < 4
        or clean[x].nunique() < 2
        or clean[y].nunique() < 2
        or clean[control].nunique() < 2
    ):
        return len(clean), math.nan
    r_xy = float(spearmanr(clean[x], clean[y]).statistic)
    r_xz = float(spearmanr(clean[x], clean[control]).statistic)
    r_yz = float(spearmanr(clean[y], clean[control]).statistic)
    denom = math.sqrt(max(0.0, (1.0 - r_xz**2) * (1.0 - r_yz**2)))
    if denom <= 0.0:
        return len(clean), math.nan
    return len(clean), (r_xy - r_xz * r_yz) / denom


def _descriptor_map(
    path: Path,
    descriptor: str,
    source_keys: set[str],
) -> dict[str, float]:
    usecols = [
        "contract_descriptor_name",
        "hypothesis_key",
        "status",
        "value",
    ]
    frame = pd.read_csv(path, usecols=usecols, low_memory=False)
    frame = frame[
        (frame["contract_descriptor_name"] == descriptor)
        & (frame["status"] == "computed")
        & (frame["hypothesis_key"].isin(source_keys))
    ]
    out: dict[str, float] = {}
    for row in frame.itertuples(index=False):
        key = str(row.hypothesis_key)
        value = float(row.value)
        if key in out and not np.isclose(out[key], value, rtol=0.0, atol=1e-12):
            raise RuntimeError(
                f"{descriptor}: conflicting computed values for {key!r}"
            )
        out[key] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--v4-runtime", type=Path, default=DEFAULT_V4)
    parser.add_argument(
        "--neb-rescue-runtime",
        type=Path,
        default=DEFAULT_RESCUE,
        help=(
            "optional append-only extended-step NEB rescue runtime; "
            "successful rescue results replace only their matching original "
            "not-converged barrier in the effective analysis"
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    runtime = args.runtime
    v4_runtime = args.v4_runtime
    rescue_runtime = args.neb_rescue_runtime
    plan_root = runtime / "plan"
    results_root = runtime / "results"
    v4_plan = v4_runtime / "plan"
    v4_results = v4_runtime / "results"
    output = args.output or (runtime / "analysis")
    output.mkdir(parents=True, exist_ok=True)

    contract = json.loads(
        (plan_root / "rumpling_chemistry_source.json").read_text()
    )
    source_states = pd.DataFrame(contract["states"]).copy()
    source_states["hypothesis_key"] = source_states["hypothesis_key"].astype(str)
    source_keys = set(source_states["hypothesis_key"])

    nodes = store.read_nodes(plan_root)
    by_id = {node.node_id: node for node in nodes}

    # v4 source-hypothesis metadata supplies the exact matched clean parent.
    hypotheses = pd.read_csv(v4_plan / "hypotheses.csv", low_memory=False)
    hypothesis_rows = {
        str(row["hypothesis_key"]): row
        for row in hypotheses.to_dict("records")
        if str(row.get("hypothesis_key")) in source_keys
    }

    parent_keys: list[str] = []
    state_roles: list[str] = []
    for row in source_states.to_dict("records"):
        key = str(row["hypothesis_key"])
        swap = row.get("swap_class")
        swap = None if pd.isna(swap) else str(swap)
        state_roles.append("parent" if not swap else swap)

        hrow = hypothesis_rows.get(key, {})
        parent = hrow.get("parent_key")
        if parent is None or pd.isna(parent) or str(parent).strip() == "":
            parent = key
        parent_keys.append(str(parent))

    source_states["state_role"] = state_roles
    source_states["matched_parent_key"] = parent_keys
    source_states["arm"] = np.where(
        source_states["layout"].fillna(-1).astype(int) == 0,
        "core",
        "validation",
    )

    desc_path = v4_results / "descriptors_v3" / "descriptors.csv"
    rumpling_std = _descriptor_map(
        desc_path, "v3_top_layer_rumpling_std_A", source_keys
    )
    rumpling_ptp = _descriptor_map(
        desc_path, "v3_top_layer_rumpling_peak_to_peak_A", source_keys
    )

    cache: dict[tuple[str, str], NodeResult | None] = {}
    read_counter = [0]

    # Optional append-only rescue of the original not-converged NEBs.
    # Mapping is original node ID -> scientifically distinct rescue node ID.
    # We never replace an original success; rescue is fallback-only.
    rescue_results_root = rescue_runtime / "results"
    rescue_contract_path = rescue_runtime / "plan" / "neb_rescue_source.json"
    rescue_by_original: dict[str, str] = {}
    if rescue_contract_path.is_file():
        rescue_contract = json.loads(rescue_contract_path.read_text())
        rescue_by_original = {
            str(row["original_node_id"]): str(row["rescue_node_id"])
            for row in rescue_contract.get("mapping", [])
        }

    source_energy: dict[str, float | None] = {}
    source_state_status: dict[str, str] = {}
    for row in source_states.to_dict("records"):
        key = str(row["hypothesis_key"])
        result = _result(
            v4_results,
            str(row["source_node_id"]),
            cache=cache,
            counter=read_counter,
        )
        source_state_status[key] = "no_result" if result is None else str(result.state)
        source_energy[key] = (
            float(result.energy_eV)
            if result is not None
            and result.state == "success"
            and result.energy_eV is not None
            else None
        )

    h_rows: list[dict[str, Any]] = []
    h_nodes = [
        node
        for node in nodes
        if node.node_kind == "interface_relax"
        and node.subtype == "H_chemistry_distribution"
    ]
    for node in h_nodes:
        source_key = _source_from_h(node.hypothesis_key)
        if source_key not in source_keys:
            continue
        match = H_RE.search(node.hypothesis_key)
        result = _result(
            results_root, node.node_id, cache=cache, counter=read_counter
        )
        state = "no_result" if result is None else str(result.state)
        energy = (
            float(result.energy_eV)
            if result is not None
            and result.state == "success"
            and result.energy_eV is not None
            else None
        )
        base = source_energy.get(source_key)
        delta = energy - base if energy is not None and base is not None else None
        h_rows.append(
            {
                "source_hypothesis_key": source_key,
                "node_id": node.node_id,
                "hypothesis_key": node.hypothesis_key,
                "site_class": match.group("site") if match else None,
                "site_representative_index": (
                    int(match.group("rep")) if match else None
                ),
                "result_state": state,
                "converged": None if result is None else result.converged,
                "energy_eV": energy,
                "source_energy_eV": base,
                "oc25_raw_H_attachment_delta_E_eV": delta,
            }
        )

    volmer_rows: list[dict[str, Any]] = []
    neb_nodes = [node for node in nodes if node.node_kind == "neb"]
    for node in neb_nodes:
        source_key = _source_from_neb(node.hypothesis_key)
        if source_key not in source_keys:
            continue
        match = PAIR_RE.search(node.hypothesis_key)
        pair_index = (
            int(match.group("pair"))
            if match is not None and match.group("pair") is not None
            else 0
        )

        original_result = _result(
            results_root, node.node_id, cache=cache, counter=read_counter
        )
        original_state = (
            "no_result" if original_result is None else str(original_result.state)
        )
        rescue_result = None
        rescue_state = None
        rescue_node_id = rescue_by_original.get(node.node_id)
        if (
            rescue_node_id is not None
            and original_result is not None
            and original_result.state != "success"
        ):
            rescue_result = _result(
                rescue_results_root,
                rescue_node_id,
                cache=cache,
                counter=read_counter,
            )
            rescue_state = (
                "no_result" if rescue_result is None else str(rescue_result.state)
            )

        effective_result = original_result
        barrier_source = "original"
        if (
            original_result is not None
            and original_result.state != "success"
            and rescue_result is not None
        ):
            effective_result = rescue_result
            barrier_source = "rescue"

        state = (
            "no_result" if effective_result is None else str(effective_result.state)
        )
        diagnostics = _safe_json(
            None if effective_result is None else effective_result.diagnostics_json
        )

        endpoint_energy: dict[str, float] = {}
        endpoint_state: dict[str, str] = {}
        for upstream_id in node.upstream_node_ids:
            upstream = by_id.get(upstream_id)
            if upstream is None or upstream.reaction_role not in (
                "volmer_initial",
                "volmer_final",
            ):
                continue
            endpoint = _result(
                results_root,
                upstream_id,
                cache=cache,
                counter=read_counter,
            )
            role = str(upstream.reaction_role)
            endpoint_state[role] = (
                "no_result" if endpoint is None else str(endpoint.state)
            )
            if (
                endpoint is not None
                and endpoint.state == "success"
                and endpoint.energy_eV is not None
            ):
                endpoint_energy[role] = float(endpoint.energy_eV)

        reaction_delta = None
        if {"volmer_initial", "volmer_final"} <= endpoint_energy.keys():
            reaction_delta = (
                endpoint_energy["volmer_final"]
                - endpoint_energy["volmer_initial"]
            )

        volmer_rows.append(
            {
                "source_hypothesis_key": source_key,
                "node_id": node.node_id,
                "hypothesis_key": node.hypothesis_key,
                "pair_index": pair_index,
                "original_result_state": original_state,
                "rescue_node_id": rescue_node_id,
                "rescue_result_state": rescue_state,
                "barrier_source": barrier_source,
                "result_state": state,
                "converged": (
                    None if effective_result is None else effective_result.converged
                ),
                "forward_barrier_eV": diagnostics.get("forward_barrier_eV"),
                "reverse_barrier_eV": diagnostics.get("reverse_barrier_eV"),
                "preclimb_steps": diagnostics.get("preclimb_steps"),
                "climbing_steps": diagnostics.get("climbing_steps"),
                "reaction_delta_E_eV": reaction_delta,
                "initial_state": endpoint_state.get("volmer_initial"),
                "final_state": endpoint_state.get("volmer_final"),
            }
        )

    h = pd.DataFrame(h_rows)
    volmer = pd.DataFrame(volmer_rows)

    h.to_csv(output / "h_site_rows.csv", index=False)
    volmer.to_csv(output / "volmer_pair_rows.csv", index=False)

    state_rows: list[dict[str, Any]] = []
    for meta in source_states.to_dict("records"):
        key = str(meta["hypothesis_key"])
        h_state = h[
            (h["source_hypothesis_key"] == key)
            & (h["result_state"] == "success")
            & h["oc25_raw_H_attachment_delta_E_eV"].notna()
        ]
        neb_state = volmer[
            (volmer["source_hypothesis_key"] == key)
            & (volmer["result_state"] == "success")
            & (volmer["converged"] == True)  # noqa: E712
            & volmer["forward_barrier_eV"].notna()
        ]

        row = {
            **meta,
            "source_state_status": source_state_status.get(key),
            "rumpling_std_A": rumpling_std.get(key, math.nan),
            "rumpling_peak_to_peak_A": rumpling_ptp.get(key, math.nan),
            "n_H_planned": int(meta.get("n_H_sites") or 0),
            "n_H_success": int(len(h_state)),
            "n_volmer_planned": int(meta.get("n_volmer_pairs") or 0),
            "n_volmer_neb_converged": int(len(neb_state)),
            "volmer_convergence_fraction": (
                float(len(neb_state)) / float(int(meta.get("n_volmer_pairs") or 0))
                if int(meta.get("n_volmer_pairs") or 0) > 0
                else math.nan
            ),
        }
        row.update(
            _distribution(
                h_state["oc25_raw_H_attachment_delta_E_eV"].astype(float).tolist(),
                "H_attach",
            )
        )
        row.update(
            _distribution(
                neb_state["forward_barrier_eV"].astype(float).tolist(),
                "volmer_forward",
            )
        )
        row.update(
            _distribution(
                neb_state["reaction_delta_E_eV"].dropna().astype(float).tolist(),
                "volmer_reaction",
            )
        )
        state_rows.append(row)

    states = pd.DataFrame(state_rows)

    by_key = states.set_index("hypothesis_key", drop=False)
    change_rows: list[dict[str, Any]] = []
    change_metrics = [
        "rumpling_std_A",
        "rumpling_peak_to_peak_A",
        "H_attach_mean_eV",
        "H_attach_median_eV",
        "H_attach_min_eV",
        "H_attach_std_eV",
        "H_attach_iqr_eV",
        "H_attach_range_eV",
        "volmer_forward_mean_eV",
        "volmer_forward_median_eV",
        "volmer_forward_min_eV",
        "volmer_forward_std_eV",
        "volmer_forward_iqr_eV",
        "volmer_forward_range_eV",
    ]

    for row in states.to_dict("records"):
        if str(row["state_role"]) == "parent":
            continue
        parent_key = str(row["matched_parent_key"])
        if parent_key not in by_key.index:
            continue
        parent = by_key.loc[parent_key]
        out = {
            "hypothesis_key": row["hypothesis_key"],
            "matched_parent_key": parent_key,
            "state_role": row["state_role"],
            "representative_index": row.get("representative_index"),
            "facet_label": row.get("facet_label"),
            "x_Mo": row.get("x_Mo"),
            "layout": row.get("layout"),
            "arm": row.get("arm"),
            "n_H_success": row.get("n_H_success"),
            "n_volmer_neb_converged": row.get("n_volmer_neb_converged"),
        }
        for metric in change_metrics:
            a = row.get(metric)
            b = parent.get(metric)
            out[f"delta_{metric}"] = (
                float(a) - float(b)
                if pd.notna(a) and pd.notna(b)
                else math.nan
            )
        change_rows.append(out)

    changes = pd.DataFrame(change_rows)
    states.to_csv(output / "state_summary.csv", index=False)
    changes.to_csv(output / "matched_changes.csv", index=False)

    h_status = Counter(h["result_state"].astype(str))
    neb_status = Counter(volmer["result_state"].astype(str))
    neb_converged = int(
        (
            (volmer["result_state"] == "success")
            & (volmer["converged"] == True)  # noqa: E712
        ).sum()
    )

    print("\nRUMPLING CHEMISTRY V1")
    print("=====================")
    print(f"source states:          {len(states)}")
    print(f"H relax rows:           {len(h)}  states={dict(h_status)}")
    print(
        f"Volmer NEB rows:        {len(volmer)}  effective_states={dict(neb_status)}  "
        f"converged={neb_converged}"
    )
    if rescue_by_original:
        rescue_used = int((volmer["barrier_source"] == "rescue").sum())
        rescue_success = int(
            (
                (volmer["barrier_source"] == "rescue")
                & (volmer["result_state"] == "success")
                & (volmer["converged"] == True)  # noqa: E712
            ).sum()
        )
        print(
            f"rescue fallback:        mapped={len(rescue_by_original)}  "
            f"used={rescue_used}  converged={rescue_success}"
        )
    print(
        "rumpling coverage:      "
        f"{states['rumpling_std_A'].notna().sum()}/{len(states)}"
    )
    print(
        "states full H coverage: "
        f"{(states['n_H_success'] == states['n_H_planned']).sum()}/{len(states)}"
    )
    print(
        "states full NEB coverage: "
        f"{(states['n_volmer_neb_converged'] == states['n_volmer_planned']).sum()}"
        f"/{len(states)}"
    )

    # Compact matched-change correlations. These are descriptive exploratory
    # Spearman associations; no permutation testing is performed.
    targets = [
        "delta_H_attach_median_eV",
        "delta_H_attach_std_eV",
        "delta_H_attach_iqr_eV",
        "delta_H_attach_range_eV",
        "delta_volmer_forward_median_eV",
        "delta_volmer_forward_min_eV",
        "delta_volmer_forward_std_eV",
        "delta_volmer_forward_iqr_eV",
    ]

    rows: list[dict[str, Any]] = []
    strata: list[tuple[str, pd.DataFrame]] = [
        ("core_all", changes[changes["arm"] == "core"]),
        ("core_E", changes[(changes["arm"] == "core") & (changes["state_role"] == "E")]),
        ("core_H", changes[(changes["arm"] == "core") & (changes["state_role"] == "H")]),
        ("validation_all", changes[changes["arm"] == "validation"]),
    ]
    for label, frame in strata:
        for target in targets:
            n, rho, p = _spearman(
                frame, "delta_rumpling_std_A", target
            )
            rows.append(
                {
                    "stratum": label,
                    "x": "delta_rumpling_std_A",
                    "y": target,
                    "n": n,
                    "spearman_rho": rho,
                    "p_value": p,
                }
            )

    correlations = pd.DataFrame(rows)
    correlations.to_csv(output / "matched_change_correlations.csv", index=False)

    print("\nMATCHED CHANGE SPEARMAN")
    print(
        correlations.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # ------------------------------------------------------------------
    # Robustness checks requested for the mechanistic interpretation.
    # ------------------------------------------------------------------
    convergence_group = (
        states.groupby(["arm", "facet_label", "state_role"], dropna=False)
        .agg(
            n_states=("hypothesis_key", "size"),
            mean_convergence_fraction=("volmer_convergence_fraction", "mean"),
            median_convergence_fraction=("volmer_convergence_fraction", "median"),
            full_coverage_states=(
                "n_volmer_neb_converged",
                lambda s: int(
                    (
                        s.to_numpy()
                        == states.loc[s.index, "n_volmer_planned"].to_numpy()
                    ).sum()
                ),
            ),
        )
        .reset_index()
    )
    convergence_group.to_csv(
        output / "neb_convergence_by_group.csv", index=False
    )

    bias_rows: list[dict[str, Any]] = []
    bias_strata: list[tuple[str, pd.DataFrame]] = [
        ("core_all", states[states["arm"] == "core"]),
        ("core_fcc111", states[(states["arm"] == "core") & (states["facet_label"] == "fcc(111)")]),
        ("core_bcc110", states[(states["arm"] == "core") & (states["facet_label"] == "bcc(110)")]),
        ("validation_all", states[states["arm"] == "validation"]),
    ]
    for label, frame in bias_strata:
        for predictor in ("rumpling_std_A", "x_Mo"):
            n, rho, p = _spearman(
                frame, predictor, "volmer_convergence_fraction"
            )
            bias_rows.append(
                {
                    "stratum": label,
                    "predictor": predictor,
                    "n": n,
                    "spearman_rho": rho,
                    "p_value": p,
                }
            )
    convergence_bias = pd.DataFrame(bias_rows)
    convergence_bias.to_csv(
        output / "neb_convergence_bias.csv", index=False
    )

    robustness_rows: list[dict[str, Any]] = []
    robustness_strata: list[tuple[str, pd.DataFrame]] = [
        (
            "core_fcc111",
            changes[
                (changes["arm"] == "core")
                & (changes["facet_label"] == "fcc(111)")
            ],
        ),
        (
            "core_bcc110",
            changes[
                (changes["arm"] == "core")
                & (changes["facet_label"] == "bcc(110)")
            ],
        ),
        (
            "validation_fcc111",
            changes[
                (changes["arm"] == "validation")
                & (changes["facet_label"] == "fcc(111)")
            ],
        ),
        (
            "validation_bcc110",
            changes[
                (changes["arm"] == "validation")
                & (changes["facet_label"] == "bcc(110)")
            ],
        ),
    ]
    for label, frame in robustness_strata:
        n, rho, p = _spearman(
            frame,
            "delta_rumpling_std_A",
            "delta_H_attach_iqr_eV",
        )
        n_adj, partial = _partial_spearman_one_control(
            frame,
            "delta_rumpling_std_A",
            "delta_H_attach_iqr_eV",
            "x_Mo",
        )
        robustness_rows.append(
            {
                "stratum": label,
                "n": n,
                "spearman_rho": rho,
                "p_value": p,
                "n_partial_xMo": n_adj,
                "partial_spearman_rho_controlling_xMo": partial,
            }
        )
    h_iqr_robustness = pd.DataFrame(robustness_rows)
    h_iqr_robustness.to_csv(
        output / "h_iqr_robustness.csv", index=False
    )

    nonconv = volmer[volmer["result_state"] == "not_converged"].copy()
    step_summary = {
        "n_not_converged": int(len(nonconv)),
        "preclimb_steps_median": (
            float(nonconv["preclimb_steps"].dropna().median())
            if nonconv["preclimb_steps"].notna().any()
            else None
        ),
        "preclimb_steps_max": (
            float(nonconv["preclimb_steps"].dropna().max())
            if nonconv["preclimb_steps"].notna().any()
            else None
        ),
        "climbing_steps_median": (
            float(nonconv["climbing_steps"].dropna().median())
            if nonconv["climbing_steps"].notna().any()
            else None
        ),
        "climbing_steps_max": (
            float(nonconv["climbing_steps"].dropna().max())
            if nonconv["climbing_steps"].notna().any()
            else None
        ),
        "n_at_climbing_300": int(
            (pd.to_numeric(nonconv["climbing_steps"], errors="coerce") >= 300).sum()
        ),
        "n_at_climbing_600": int(
            (pd.to_numeric(nonconv["climbing_steps"], errors="coerce") >= 600).sum()
        ),
    }

    print("\nH-IQR ROBUSTNESS BY FACET")
    print(
        h_iqr_robustness.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )
    print("\nNEB CONVERGENCE BIAS")
    print(
        convergence_bias.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )
    print("\nNON-CONVERGED NEB STEP USAGE")
    print(json.dumps(step_summary, indent=2, sort_keys=True))

    summary = {
        "source_states": int(len(states)),
        "h_rows": int(len(h)),
        "h_result_states": dict(h_status),
        "volmer_rows": int(len(volmer)),
        "volmer_result_states": dict(neb_status),
        "volmer_converged": neb_converged,
        "neb_rescue_runtime": (
            str(rescue_runtime) if rescue_contract_path.is_file() else None
        ),
        "neb_rescue_mapped": int(len(rescue_by_original)),
        "neb_rescue_used": (
            int((volmer["barrier_source"] == "rescue").sum())
            if "barrier_source" in volmer.columns
            else 0
        ),
        "neb_rescue_converged": (
            int(
                (
                    (volmer["barrier_source"] == "rescue")
                    & (volmer["result_state"] == "success")
                    & (volmer["converged"] == True)  # noqa: E712
                ).sum()
            )
            if "barrier_source" in volmer.columns
            else 0
        ),
        "rumpling_states_computed": int(states["rumpling_std_A"].notna().sum()),
        "states_full_H_coverage": int(
            (states["n_H_success"] == states["n_H_planned"]).sum()
        ),
        "states_full_NEB_coverage": int(
            (
                states["n_volmer_neb_converged"]
                == states["n_volmer_planned"]
            ).sum()
        ),
        "historical_outcomes_read": False,
        "absolute_delta_G_H_claimed": False,
        "permutation_tests_performed": False,
        "not_converged_step_summary": step_summary,
        "outputs": [
            "h_site_rows.csv",
            "volmer_pair_rows.csv",
            "state_summary.csv",
            "matched_changes.csv",
            "matched_change_correlations.csv",
            "neb_convergence_by_group.csv",
            "neb_convergence_bias.csv",
            "h_iqr_robustness.csv",
        ],
    }
    (output / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    print(f"\noutputs: {output}")


if __name__ == "__main__":
    main()
