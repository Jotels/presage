"""Focused tests for the outcome-blind v4 response-descriptor library.

Covers: key grammar, matched-state consistency, aggregation / replicate
weighting, missing-value behaviour, same-task energy differences,
constrained-rumpling energy semantics, independence from outcome files and
deterministic reproducibility.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from presage.response_v4 import aggregate
from presage.response_v4.contract import (
    CATALOG,
    FORBIDDEN_INPUT_FRAGMENTS,
    all_specs,
    validate_catalog,
)
from presage.response_v4.descriptors import RootView, clean_class, ordering_context
from presage.response_v4.guard import ForbiddenInputError, check_path
from presage.response_v4.keys import KeyParseError, KeyParser
from presage.response_v4.observations import Refused
from presage.response_v4.pipeline import FrozenOutputError, run_pipeline
from tests.response_v4_helpers import F0, F0_OH, F05, REPO, TOP, build_runtime

ROOT = "surface/root/fcc(111)/x0.5000/rep0/bulk_like"


def _run(tmp_path: Path, name: str = "out", **kw: Any) -> tuple[Path, dict[str, Any]]:
    fixture = build_runtime(tmp_path, **kw)
    out = tmp_path / name
    manifest = run_pipeline(
        runtime_root=fixture.runtime,
        out_root=out,
        repo_root=REPO,
        workers=1,
        log=lambda _m: None,
    )
    return out, manifest


def _csv(out: Path, rel: str) -> pd.DataFrame:
    return pd.read_csv(out / rel)


def _value(
    out: Path, name: str, root: str = ROOT, variant: str = "primary"
) -> pd.Series:
    v = _csv(out, "stage05_layout_values/layout_values.csv")
    row = v[
        (v["descriptor"] == name) & (v["root_key"] == root) & (v["variant"] == variant)
    ]
    assert len(row) == 1, (name, root, variant)
    return row.iloc[0]


# --- key grammar ----------------------------------------------------------------------


def test_key_grammar_parses_every_v4_shape_and_refuses_unknown() -> None:
    p = KeyParser([ROOT, "surface/deep10/bcc(110)/x0.1000/rep0/bulk_like"])
    k = p.parse_node_key(
        f"{ROOT}/swap:E#rep1/water:solvated_volmer_final#pack2/rumpling_ref:a0/relax"
    )
    assert (k.state_id, k.context_id, k.amplitude) == (
        "E#r1",
        "water_volmer_final#p0#k2",
        0.0,
    )
    assert k.source_state_key == f"{ROOT}/swap:E#rep1/water:solvated_volmer_final#pack2"
    k = p.parse_node_key(f"{ROOT}/volmer:volmer_initial#pair1/relax")
    assert (k.state_id, k.context_id) == ("parent", "volmer_initial#p1")
    k = p.parse_node_key(f"{ROOT}/single_ads:H@bridge_NiNi:r0/rumpling_ref:a0p5/relax")
    assert (k.context, k.site_class, k.amplitude) == ("single_H", "bridge_NiNi", 0.5)
    k = p.parse_node_key(
        "surface/deep10/bcc(110)/x0.1000/rep0/bulk_like/depthswap:d1-d3:Mo_up:r1/relax"
    )
    assert k.state_id == "depth:d1-d3:Mo_up#r1"
    with pytest.raises(KeyParseError):
        p.parse_node_key(f"{ROOT}/swap:E/swap:H/relax")
    with pytest.raises(KeyParseError):
        p.parse_node_key(f"{ROOT}/mystery:1/relax")


def test_catalog_is_valid_and_within_target_size() -> None:
    validate_catalog()
    n = sum(1 for s in CATALOG if s.candidate)
    assert 30 <= n <= 80
    assert all(s.variants[0] == "primary" for s in all_specs())


# --- matched-state consistency --------------------------------------------------------


def test_matched_contrasts_are_computed_from_the_right_states(tmp_path: Path) -> None:
    out, _ = _run(tmp_path)
    sm = _csv(out, "stage03_state_metrics/state_metrics.csv").set_index("state_key")
    o = _csv(out, "stage04_observations/ordering_observations.csv").set_index(
        "state_key"
    )
    e = f"{ROOT}/swap:E"
    assert o.loc[e, "status"] == "computed"
    assert o.loc[e, "dsigma_top"] == pytest.approx(
        sm.loc[e, "sigma_top"] - sm.loc[ROOT, "sigma_top"], abs=1e-12
    )
    c = _csv(out, "stage04_observations/context_observations.csv").set_index(
        "state_key"
    )
    oh = f"{e}/single_ads:OH@ontop_Ni:r0"
    assert c.loc[oh, "dsigma_top"] == pytest.approx(
        sm.loc[oh, "sigma_top"] - sm.loc[e, "sigma_top"], abs=1e-12
    )
    # ordered-minus-parent OH response: matched site, equal-weight E/H mean
    v = _value(out, "v4r_ads_ddsigma_OH_EH_ordering_A")
    p_r = c.loc[f"{ROOT}/single_ads:OH@ontop_Ni:r0", "dsigma_top"]
    expect = np.mean(
        [
            c.loc[f"{ROOT}/swap:{k}/single_ads:OH@ontop_Ni:r0", "dsigma_top"] - p_r
            for k in ("E", "H")
        ]
    )
    assert v["status"] == "computed" and v["value"] == pytest.approx(expect, abs=1e-12)


def test_swap_with_unrecorded_species_change_is_refused(tmp_path: Path) -> None:
    def mutate(key: str, node: Any) -> None:
        if key == f"{ROOT}/swap:E/relax":
            symbols = node.atoms.get_chemical_symbols()
            symbols[16] = "Mo"  # an extra, unrecorded top-layer change
            node.atoms.set_chemical_symbols(symbols)

    out, _ = _run(tmp_path, mutate=mutate)
    o = _csv(out, "stage04_observations/ordering_observations.csv").set_index(
        "state_key"
    )
    assert o.loc[f"{ROOT}/swap:E", "status"] == "refused"
    assert "recorded swap" in o.loc[f"{ROOT}/swap:E", "reason"]
    assert _value(out, "v4r_clean_dsigma_top_EH_mean_A")["status"] == "refused"


def test_context_with_different_inplane_cell_is_refused(tmp_path: Path) -> None:
    def mutate(key: str, node: Any) -> None:
        if key == f"{ROOT}/swap:H/single_ads:OH@ontop_Ni:r0/relax":
            cell = node.atoms.get_cell().array.copy()
            cell[0, 0] += 0.01
            node.atoms.set_cell(cell)

    out, _ = _run(tmp_path, mutate=mutate)
    c = _csv(out, "stage04_observations/context_observations.csv").set_index(
        "state_key"
    )
    assert c.loc[f"{ROOT}/swap:H/single_ads:OH@ontop_Ni:r0", "status"] == "refused"
    v = _value(out, "v4r_ads_ddsigma_OH_EH_ordering_A")
    assert v["status"] == "refused" and np.isnan(v["value"])


def test_ordered_vs_parent_requires_matching_adsorption_site() -> None:
    def row(state: str, sig: str, value: float) -> dict[str, Any]:
        return {
            "state_id": state,
            "context_id": "single_OH",
            "status": "computed",
            "reason": "",
            "dsigma_top": value,
            "state_key": f"k/{state}",
            "site_signature": sig,
            "nonmetal_formula": "1:1,8:1",
        }

    ctx = pd.DataFrame(
        [
            row("parent", "single_OH@ontop_Mo:r0", 0.1),
            row("E#r0", "single_OH@ontop_Ni:r0", 0.2),
            row("H#r0", "single_OH@ontop_Mo:r0", 0.3),
        ]
    )
    empty = pd.DataFrame(columns=["state_id", "context_id", "amplitude"])
    view = RootView(
        "k",
        state_metrics=empty,
        ordering=pd.DataFrame(columns=["state_id"]),
        context=ctx,
        energy=empty,
    )
    spec = next(s for s in CATALOG if s.name == "v4r_ads_ddsigma_OH_EH_ordering_A")
    with pytest.raises(Refused):
        ordering_context(view, spec, "primary")


# --- aggregation / replicate weighting ------------------------------------------------


def test_class_pooling_weights_classes_not_rows() -> None:
    rows = [
        {
            "state_id": f"A#r{i}",
            "ordering": "swap",
            "swap_class": "A",
            "representative": i,
            "status": "computed",
            "reason": "",
            "dsigma_top": 1.0,
            "state_key": f"k/A{i}",
        }
        for i in range(3)
    ]
    rows.append(
        {
            "state_id": "B#r0",
            "ordering": "swap",
            "swap_class": "B",
            "representative": 0,
            "status": "computed",
            "reason": "",
            "dsigma_top": 3.0,
            "state_key": "k/B0",
        }
    )
    empty = pd.DataFrame(columns=["state_id", "context_id", "amplitude"])
    view = RootView(
        "k",
        state_metrics=empty,
        ordering=pd.DataFrame(rows),
        context=empty,
        energy=empty,
    )
    spec = next(
        s for s in CATALOG if s.name == "v4r_clean_dsigma_top_enrich_minus_deplete_A"
    )
    group = dataclasses.replace(
        spec, params={"metric": "dsigma_top", "classes": ["A", "B"], "combine": "mean"}
    )
    assert clean_class(view, group, "primary").value == pytest.approx(2.0)  # not 1.5


def _values_frame(entries: list[tuple[str, int, float]], name: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "descriptor": name,
                "variant": "primary",
                "root_key": f"{f}/{lay}",
                "tier": "core",
                "facet_label": f,
                "x_Mo": 0.5,
                "layout": lay,
                "status": "computed",
                "value": v,
                "reason": "",
                "n_components": 1,
                "components": "",
            }
            for f, lay, v in entries
        ]
    )


def _roots(entries: list[tuple[str, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "root_key": f"{f}/{lay}",
                "tier": "core",
                "facet_label": f,
                "x_Mo": 0.5,
                "layout": lay,
            }
            for f, lay in entries
        ]
    )


def test_curves_use_core_layouts_equal_weights_and_facet_balance() -> None:
    name = "v4r_clean_dsigma_top_classA_A"
    vals = _values_frame(
        [
            ("fcc(111)", 0, 1.0),
            ("fcc(111)", 1, 3.0),
            ("fcc(111)", 2, 100.0),
            ("fcc(111)", 3, 100.0),
            ("bcc(110)", 0, 10.0),
            ("bcc(110)", 1, 20.0),
            ("bcc(110)", 2, 0.0),
            ("bcc(110)", 3, 0.0),
        ],
        name,
    )
    roots = _roots([(f, lay) for f in ("fcc(111)", "bcc(110)") for lay in range(4)])
    c = aggregate.build_curves(vals, roots)
    prim = c[(c["layout_set"] == "primary")].set_index("facet_label")
    assert prim.loc["fcc(111)", "value"] == pytest.approx(2.0)  # layouts 2,3 held out
    assert prim.loc["bcc(110)", "value"] == pytest.approx(15.0)
    assert prim.loc["facet_balanced", "value"] == pytest.approx(8.5)
    indep = c[(c["layout_set"] == "independent")].set_index("facet_label")
    assert indep.loc["fcc(111)", "value"] == pytest.approx(100.0)


def test_unsupported_points_are_nan_never_partial() -> None:
    name = "v4r_clean_dsigma_top_classA_A"
    vals = _values_frame(
        [("fcc(111)", 0, 1.0), ("fcc(111)", 1, 3.0), ("bcc(110)", 0, 10.0)], name
    )
    vals.loc[len(vals)] = {
        **vals.iloc[-1].to_dict(),
        "layout": 1,
        "status": "unavailable",
        "value": np.nan,
        "root_key": "bcc(110)/1",
    }
    roots = _roots([(f, lay) for f in ("fcc(111)", "bcc(110)") for lay in range(4)])
    c = aggregate.build_curves(vals, roots)
    prim = c[c["layout_set"] == "primary"].set_index("facet_label")
    assert not prim.loc["bcc(110)", "supported"] and np.isnan(
        prim.loc["bcc(110)", "value"]
    )
    assert prim.loc["bcc(110)", "value_partial"] == pytest.approx(10.0)
    assert np.isnan(prim.loc["facet_balanced", "value"])
    lib = aggregate.library_tables(c)
    assert np.isnan(lib["wide"].set_index("x_Mo").loc[0.5, name])


# --- missing values -------------------------------------------------------------------


def test_nonconverged_inputs_propagate_as_unavailable(tmp_path: Path) -> None:
    def mutate(key: str, node: Any) -> None:
        if key == f"{ROOT}/single_ads:OH@ontop_Ni:r0/relax":
            node.state, node.converged = "not_converged", False

    out, _ = _run(tmp_path, mutate=mutate)
    c = _csv(out, "stage04_observations/context_observations.csv").set_index(
        "state_key"
    )
    row = c.loc[f"{ROOT}/single_ads:OH@ontop_Ni:r0"]
    assert row["status"] == "unavailable" and "not_converged" in row["reason"]
    v = _value(out, "v4r_ads_dsigma_OH_parent_A")
    assert v["status"] == "unavailable" and np.isnan(v["value"])
    curves = _csv(out, "curves/curves_long.csv")
    pt = curves[
        (curves["descriptor"] == "v4r_ads_dsigma_OH_parent_A")
        & (curves["layout_set"] == "primary")
        & (curves["facet_label"] == "fcc(111)")
    ]
    assert not pt["supported"].iloc[0] and np.isnan(pt["value"].iloc[0])
    lib = _csv(out, "library/candidate_library_facet_balanced_wide.csv")
    assert lib["v4r_ads_dsigma_OH_parent_A"].isna().all()  # never zero-filled
    # a descriptor needing absent classes is unavailable, not a partial mean
    assert (
        _value(out, "v4r_clean_abs_dsigma_top_allclass_mean_A")["status"]
        == "unavailable"
    )


# --- energies -------------------------------------------------------------------------


def test_constrained_rumpling_energy_semantics(tmp_path: Path) -> None:
    out, _ = _run(tmp_path)
    e = _csv(out, "stage04_observations/energy_observations.csv").set_index("state_key")
    a0 = e.loc[f"{ROOT}/rumpling_ref:a0"]
    assert a0["status"] == "computed"
    assert a0["f_eV"] == pytest.approx(F0)  # E(a=0) - E(unconstrained source)
    # structure JSON stores canonical floats (~1e-8 A); contract tolerance is 1e-4 A
    assert a0["max_constrained_z_deviation_A"] < 1e-6
    assert _value(out, "v4r_E_flat_clean_parent_eV_per_top_atom")[
        "value"
    ] == pytest.approx(F0 / len(TOP))
    # harmonic in the scaled amplitude: f(0.5) = f(0)/4 -> eta = 0
    assert _value(out, "v4r_rumpling_anharmonicity_clean_parent")[
        "value"
    ] == pytest.approx(0.0, abs=1e-12)
    sigma1 = a0["sigma_source_A"]
    assert _value(out, "v4r_rumpling_stiffness_clean_parent_eV_per_A2")[
        "value"
    ] == pytest.approx(8 * F05 / (len(TOP) * sigma1**2))


@pytest.mark.parametrize(
    "field,value,needle",
    [
        ("exec_task", "omat", "cross-task"),
        ("exec_checkpoint", "uma-s-other", "checkpoints differ"),
    ],
)
def test_energy_differences_require_same_task_and_checkpoint(
    tmp_path: Path, field: str, value: str, needle: str
) -> None:
    def mutate(key: str, node: Any) -> None:
        if key == f"{ROOT}/rumpling_ref:a0/relax":
            setattr(node, field, value)

    out, _ = _run(tmp_path, mutate=mutate)
    e = _csv(out, "stage04_observations/energy_observations.csv").set_index("state_key")
    assert e.loc[f"{ROOT}/rumpling_ref:a0", "status"] == "refused"
    assert needle in e.loc[f"{ROOT}/rumpling_ref:a0", "reason"]
    assert _value(out, "v4r_E_flat_clean_parent_eV_per_top_atom")["status"] == "refused"


@pytest.mark.parametrize(
    "breaker,needle",
    [
        ("diag_layer", "root-tracked top layer"),
        ("drift", "drifted"),
        ("source", "not built from this source"),
        ("cell", "cells differ"),
    ],
)
def test_constrained_reference_contract_violations_are_refused(
    tmp_path: Path, breaker: str, needle: str
) -> None:
    def mutate(key: str, node: Any) -> None:
        if breaker == "diag_layer" and key == f"{ROOT}/rumpling_ref:a0/materialize":
            node.diagnostics = {
                **node.diagnostics,
                "top_layer_indices": [12, 13, 14, 15],
            }
        if breaker == "source" and key == f"{ROOT}/rumpling_ref:a0/materialize":
            node.diagnostics = {
                **node.diagnostics,
                "relaxed_parent_structure_id": "f" * 64,
            }
        if breaker == "drift" and key == f"{ROOT}/rumpling_ref:a0/relax":
            node.atoms.positions[TOP[0], 2] += 0.01
        if breaker == "cell" and key == f"{ROOT}/rumpling_ref:a0/relax":
            cell = node.atoms.get_cell().array.copy()
            cell[2, 2] += 1.0
            node.atoms.set_cell(cell)

    out, _ = _run(tmp_path, mutate=mutate)
    e = _csv(out, "stage04_observations/energy_observations.csv").set_index("state_key")
    assert e.loc[f"{ROOT}/rumpling_ref:a0", "status"] == "refused"
    assert needle in e.loc[f"{ROOT}/rumpling_ref:a0", "reason"]


# --- outcome independence -------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/x/data/processed/legacy_experiments.csv",
        "/x/analysis/outcomes.csv",
        "/x/descriptor_associations.csv",
        "/x/evaluation_v1/report.json",
        "/x/recipe_descriptors/experiment_descriptors.parquet",
        "/x/posthoc/winners.csv",
    ],
)
def test_forbidden_paths_are_refused(path: str) -> None:
    with pytest.raises(ForbiddenInputError):
        check_path(path)


def test_pipeline_never_opens_forbidden_inputs(tmp_path: Path) -> None:
    fixture = build_runtime(tmp_path)
    # Plant decoys next to the inputs: an outcome-blind pipeline never opens them.
    decoy = fixture.runtime / "results" / "outcomes.csv"
    decoy.write_text("experiment_id,her\n1,0.1\n")
    (fixture.runtime / "plan" / "descriptor_associations.csv").write_text("x\n")
    opened: list[str] = []
    active = {"on": True}

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if active["on"] and event == "open" and isinstance(args[0], str | Path):
            opened.append(str(args[0]))

    sys.addaudithook(hook)
    try:
        manifest = run_pipeline(
            runtime_root=fixture.runtime,
            out_root=tmp_path / "o",
            repo_root=REPO,
            workers=1,
            log=lambda _m: None,
        )
    finally:
        active["on"] = False
    assert opened
    for path in opened:
        lowered = path.lower()
        assert not any(f in lowered for f in FORBIDDEN_INPUT_FRAGMENTS), path
    assert manifest["outcome_files_read"] is False
    ledger = manifest["input_ledger"]
    for rec in ledger["files"]:
        check_path(rec["path"])
        assert rec["path"].startswith((str(fixture.runtime), str(REPO / "configs")))
    with pytest.raises(ForbiddenInputError):
        run_pipeline(
            runtime_root=fixture.runtime,
            out_root=tmp_path / "evaluation_out",
            repo_root=REPO,
            workers=1,
            log=lambda _m: None,
        )


def test_library_code_imports_nothing_outcome_adjacent() -> None:
    allowed = (
        "presage.response_v4",
        "presage.ingest.hashing",
        "presage.ensemble.surface",
        "presage.ordering.config",
        "presage.structures.model",
    )
    files = list((REPO / "src" / "presage" / "response_v4").glob("*.py"))
    files.append(REPO / "scripts" / "extract_rumpling_response_v4_descriptors.py")
    for path in files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                if name.startswith("presage"):
                    assert name.startswith(allowed), f"{path.name} imports {name}"


# --- determinism and append-only ------------------------------------------------------


def test_extraction_is_deterministic_and_append_only(tmp_path: Path) -> None:
    fixture = build_runtime(tmp_path)
    m1 = run_pipeline(
        runtime_root=fixture.runtime,
        out_root=tmp_path / "a",
        repo_root=REPO,
        workers=1,
        log=lambda _m: None,
    )
    m2 = run_pipeline(
        runtime_root=fixture.runtime,
        out_root=tmp_path / "b",
        repo_root=REPO,
        workers=1,
        log=lambda _m: None,
    )
    assert m1["outputs_sha256"] == m2["outputs_sha256"]
    assert m1["catalog_sha256"] == m2["catalog_sha256"]
    with pytest.raises(FrozenOutputError):
        run_pipeline(
            runtime_root=fixture.runtime,
            out_root=tmp_path / "a",
            repo_root=REPO,
            workers=1,
            log=lambda _m: None,
        )
    with pytest.raises(FrozenOutputError):
        run_pipeline(
            runtime_root=fixture.runtime,
            out_root=fixture.runtime / "results" / "lib",
            repo_root=REPO,
            workers=1,
            log=lambda _m: None,
        )
    frozen = json.loads((tmp_path / "a" / "FROZEN_MANIFEST.json").read_text())
    assert frozen["n_candidates"] == sum(1 for s in CATALOG if s.candidate)


def test_library_metadata_flags_but_never_drops_low_coverage() -> None:
    name = "v4r_clean_dsigma_top_classA_A"
    vals = _values_frame(
        [
            ("fcc(111)", 0, 1.0),
            ("fcc(111)", 1, 3.0),
            ("bcc(110)", 0, 10.0),
            ("bcc(110)", 1, 20.0),
        ],
        name,
    )
    roots = _roots([(f, lay) for f in ("fcc(111)", "bcc(110)") for lay in range(4)])
    curves = aggregate.build_curves(vals, roots)
    repro = aggregate.reproducibility(curves, vals)
    meta = aggregate.library_metadata(curves, repro).set_index("descriptor")
    n_candidates = sum(1 for s in CATALOG if s.candidate)
    assert len(meta) == n_candidates
    assert meta.loc[name, "supported@facet_balanced"] == 1
    assert not meta.loc[name, "coverage_ok"]  # 1 of 35 grid points
    lib = aggregate.library_tables(curves)
    assert name in lib["wide"].columns


def test_constrained_reference_with_adsorbate_site_change_is_refused(
    tmp_path: Path,
) -> None:
    oh_ref = f"{ROOT}/single_ads:OH@ontop_Ni:r0/rumpling_ref:a0"
    out, _ = _run(tmp_path, name="intact")
    e = _csv(out, "stage04_observations/energy_observations.csv").set_index("state_key")
    assert e.loc[oh_ref, "status"] == "computed"
    assert e.loc[oh_ref, "f_eV"] == pytest.approx(F0_OH)
    assert e.loc[oh_ref, "max_anchor_lateral_shift_A"] < 1e-6
    v = _value(out, "v4r_dE_flat_OH_minus_clean_parent_eV_per_top_atom")
    assert v["value"] == pytest.approx((F0_OH - F0) / len(TOP))

    def hop(key: str, node: Any) -> None:
        if key == f"{oh_ref}/relax":
            node.atoms.positions[-2:, 0] += 1.0  # O and its H hop 1 A sideways

    out2, _ = _run(tmp_path / "hop", mutate=hop)
    e2 = _csv(out2, "stage04_observations/energy_observations.csv").set_index(
        "state_key"
    )
    assert e2.loc[oh_ref, "status"] == "refused"
    assert "configuration changed" in e2.loc[oh_ref, "reason"]
    v2 = _value(out2, "v4r_dE_flat_OH_minus_clean_parent_eV_per_top_atom")
    assert v2["status"] == "refused" and np.isnan(v2["value"])
