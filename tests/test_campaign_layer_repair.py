"""The layer-repair planner: fidelity first, then a read-only repair plan.

The planner's whole value is that it tells us which production nodes the
semantics fix invalidates WITHOUT touching them. So these tests check three
things: that it refuses to classify a node whose legacy replay does not
reproduce what is recorded, that it finds the known-changed node and its
full transitive closure, and that running it leaves the results tree
byte-identical.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from ase.constraints import FixAtoms
from typer.testing import CliRunner

from presage.campaign.layer_repair import (
    REPAIR_PLAN_SCHEMA_VERSION,
    plan_layer_repair,
    write_layer_repair_plan,
)
from presage.campaign.lineage import read_structure
from presage.campaign.runner import ExecutionContext, run_materialize_node
from presage.campaign.status import read_node_result, write_node_result
from presage.cli import app
from tests.analysis_helpers import (
    SyntheticCampaign,
    fcc_like_slab,
    write_structure,
)

runner = CliRunner()

ROOT_KEY = "surface/root/test(100)/x0.4000/rep0/bulk_like"
SEG_KEY = f"{ROOT_KEY}/seg:mo_rich_subsurface"
ADS_KEY = f"{SEG_KEY}/ads:H@ontop_Ni"
PER_LAYER = 4
N_LAYERS = 5
TOP = list(range(4 * PER_LAYER, 5 * PER_LAYER))

_LAYER_SYMBOLS = [
    ["Ni"] * PER_LAYER,
    ["Ni"] * PER_LAYER,
    ["Mo"] * PER_LAYER,
    ["Ni"] * PER_LAYER,
    ["Ni"] * PER_LAYER,
]


def _tree_digest(root: Path) -> str:
    """One hash over every byte of a directory tree."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture(scope="module")
def repairable_campaign(tmp_path_factory):
    """A campaign with one genuinely mis-materialized segregation variant.

    Root -> (rumpled) relaxed root -> segregation variant -> relaxed -> an
    adsorbate state on top of it, so the transitive closure has something
    real to reach.
    """
    from presage.campaign.config import load_campaign_config
    from presage.ensemble.surface.config import load_surface_ensemble_config
    from tests.campaign_helpers import write_small_campaign_config
    from tests.surface_helpers import write_small_surface_config

    base = tmp_path_factory.mktemp("layer_repair")
    surface_config_path = write_small_surface_config(base)
    config = load_campaign_config(write_small_campaign_config(base))
    surface_config = load_surface_ensemble_config(surface_config_path)
    campaign = SyntheticCampaign(base, config)

    pristine = fcc_like_slab(n_layers=N_LAYERS, symbols_per_layer=_LAYER_SYMBOLS)
    pristine.set_constraint(FixAtoms(indices=list(range(2 * PER_LAYER))))
    relaxed = pristine.copy()
    positions = relaxed.get_positions()
    positions[TOP[-1], 2] += 1.0
    relaxed.set_positions(positions)

    root_mat = campaign.add_node(
        hypothesis_key=f"{ROOT_KEY}/materialize",
        stage="C",
        node_kind="surface_root_materialize",
        workflow_kind="materialize",
        materialization_recipe={
            "kind": "disordered_root_slab",
            "size": [2, 2, N_LAYERS],
        },
        family="clean_slab",
        facet_label="test(100)",
    )
    campaign.record(root_mat, produced={ROOT_KEY: pristine})
    root_relax = campaign.add_node(
        hypothesis_key=f"{ROOT_KEY}/relax",
        stage="C",
        node_kind="surface_root_relax",
        workflow_kind="relaxation",
        upstream=[root_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="clean_slab",
        facet_label="test(100)",
    )
    campaign.record(root_relax, produced={ROOT_KEY: relaxed})

    seg_mat = campaign.add_node(
        hypothesis_key=f"{SEG_KEY}/materialize",
        stage="D",
        node_kind="surface_derived_materialize",
        workflow_kind="materialize",
        upstream=[root_relax],
        materialization_recipe={
            "kind": "segregation_variant",
            "segregation_state": "mo_rich_subsurface",
        },
        family="segregation_variant",
        facet_label="test(100)",
    )
    seg_relax = campaign.add_node(
        hypothesis_key=f"{SEG_KEY}/relax",
        stage="D",
        node_kind="surface_derived_relax",
        workflow_kind="relaxation",
        upstream=[seg_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="segregation_variant",
        facet_label="test(100)",
    )
    ads_mat = campaign.add_node(
        hypothesis_key=f"{ADS_KEY}/materialize",
        stage="E",
        node_kind="interface_materialize",
        workflow_kind="materialize",
        upstream=[seg_relax],
        materialization_recipe={
            "kind": "adsorbate_state",
            "adsorbate": "H",
            "site_class": "ontop_Ni",
            "site_representative_index": 0,
        },
        family="adsorbate_state",
        facet_label="test(100)",
    )
    ads_relax = campaign.add_node(
        hypothesis_key=f"{ADS_KEY}/relax",
        stage="E",
        node_kind="interface_relax",
        workflow_kind="relaxation",
        upstream=[ads_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="adsorbate_state",
        facet_label="test(100)",
    )
    campaign.write(surface_config_path=surface_config_path)

    # Record the DEFECTIVE production history: the derived materializations
    # as the old semantics produced them, then their relaxations.
    plan_nodes = {node.node_id: node for node in campaign.nodes}
    context = ExecutionContext(
        results_root=campaign.results_root,
        config=config,
        surface_config=surface_config,
        force=True,
    )
    import presage.campaign.produce as produce_module

    original = produce_module.materialize_node

    def legacy_materialize(**kwargs):
        kwargs["layer_semantics"] = produce_module.LEGACY_DETECTED
        return original(**kwargs)

    produce_module.materialize_node = legacy_materialize
    try:
        for node in (seg_mat, ads_mat):
            result = run_materialize_node(
                node=node, context=context, plan_nodes=plan_nodes
            )
            assert result.state == "success", result.failure_reason
            # The relaxation that consumed it: identical geometry is enough
            # for the planner, which never looks at relaxed coordinates.
            relax = seg_relax if node is seg_mat else ads_relax
            diagnostics = json.loads(result.diagnostics_json or "{}")
            label = next(iter(diagnostics["structure_labels"]))
            atoms = read_structure(
                campaign.results_root,
                node.node_id,
                diagnostics["structure_labels"][label],
            )
            campaign.record(relax, produced={label: atoms})
            _write_recorded(campaign, relax)
    finally:
        produce_module.materialize_node = original

    return {
        "campaign": campaign,
        "config": config,
        "surface_config": surface_config,
        "surface_config_path": surface_config_path,
        "seg_mat": seg_mat,
        "seg_relax": seg_relax,
        "ads_mat": ads_mat,
        "ads_relax": ads_relax,
        "root_mat": root_mat,
        "root_relax": root_relax,
    }


def _write_recorded(campaign: SyntheticCampaign, node) -> None:
    """Flush one recorded relaxation result the fixture just appended."""
    from presage.campaign.status import NodeResult

    state, failure_class, produced = campaign.results[node.node_id]
    labels = {
        label: write_structure(campaign.results_root, node.node_id, atoms)
        for label, atoms in produced.items()
    }
    write_node_result(
        campaign.results_root,
        NodeResult(
            node_id=node.node_id,
            hypothesis_key=node.hypothesis_key,
            stage=node.stage,
            node_kind=node.node_kind,
            workflow_kind=node.workflow_kind,
            state=state,
            failure_class=failure_class,
            produced_structure_ids=sorted(set(labels.values())),
            diagnostics_json=json.dumps({"structure_labels": labels}, sort_keys=True),
            resolved_calculation_id=f"calc-{node.node_id[:8]}",
        ),
    )



def _plan(repairable_campaign):
    campaign = repairable_campaign["campaign"]
    return plan_layer_repair(
        plan_root=campaign.plan_root,
        results_root=campaign.results_root,
        config=repairable_campaign["config"],
        surface_config=repairable_campaign["surface_config"],
        surface_config_sha256="test-hash",
    )


# --- Fidelity --------------------------------------------------------------


def test_the_legacy_replay_reproduces_the_recorded_production(repairable_campaign):
    payload = _plan(repairable_campaign)
    assert payload["n_fidelity_errors"] == 0
    assert payload["examined_by_fidelity"] == {
        "legacy_replay_matches_recorded": payload["n_examined_materializations"]
    }
    for entry in payload["examined"]:
        assert entry["legacy_reproduces_recorded_geometry"] is True
        assert entry["legacy_reproduces_recorded_decisions"] is True


def test_a_node_whose_replay_disagrees_is_reported_not_classified(
    repairable_campaign, tmp_path
):
    """A replay bug must never masquerade as a scientific finding."""
    campaign = repairable_campaign["campaign"]
    seg_mat = repairable_campaign["seg_mat"]
    original = read_node_result(campaign.results_root, seg_mat.node_id)
    assert original is not None

    # Pretend production had recorded a different structure for this node.
    other = fcc_like_slab(n_layers=N_LAYERS, symbols_per_layer=_LAYER_SYMBOLS)
    other_id = write_structure(campaign.results_root, seg_mat.node_id, other)
    tampered = original.model_copy(deep=True)
    tampered.produced_structure_ids = [other_id]
    tampered.diagnostics_json = json.dumps(
        {"structure_labels": {SEG_KEY: other_id}}, sort_keys=True
    )
    write_node_result(campaign.results_root, tampered)
    try:
        payload = _plan(repairable_campaign)
        assert payload["n_fidelity_errors"] == 1
        error = payload["fidelity_errors"][0]
        assert error["node_id"] == seg_mat.node_id
        assert error["fidelity"] == "legacy_replay_does_not_match_recorded"
        # It was NOT counted as a scientific change.
        assert seg_mat.node_id not in payload["directly_changed_node_ids"]
    finally:
        write_node_result(campaign.results_root, original)
    assert _plan(repairable_campaign)["n_fidelity_errors"] == 0


def _tamper_recorded_diagnostics(campaign, node, **overrides):
    """Rewrite one node's recorded diagnostics fields, returning the original.

    Mimics production having recorded different values for the given
    decision keys while everything else -- structures, other decisions --
    stays exactly as the fixture produced it.
    """
    original = read_node_result(campaign.results_root, node.node_id)
    assert original is not None
    diagnostics = json.loads(original.diagnostics_json or "{}")
    diagnostics.update(overrides)
    tampered = original.model_copy(deep=True)
    tampered.diagnostics_json = json.dumps(diagnostics, sort_keys=True)
    write_node_result(campaign.results_root, tampered)
    return original


def test_a_site_id_only_mismatch_passes_fidelity_and_is_recorded(
    repairable_campaign,
):
    """A rounding-boundary site hash must not fail the fidelity gate.

    `production_site_id` is a hash of the parent ID, site class, and
    coordinates rounded to 6 decimals (sites.py::_site_id). Same geometry,
    same site class, different hash: this is exactly the situation the
    historical production platform produces, not a fidelity failure.
    """
    campaign = repairable_campaign["campaign"]
    ads_mat = repairable_campaign["ads_mat"]
    original = _tamper_recorded_diagnostics(
        campaign, ads_mat, production_site_id="site_deadbeef0000"
    )
    try:
        payload = _plan(repairable_campaign)
        assert payload["n_fidelity_errors"] == 0
        entry = next(
            e for e in payload["examined"] if e["node_id"] == ads_mat.node_id
        )
        assert entry["fidelity"] == "legacy_replay_matches_recorded"
        assert entry["legacy_reproduces_recorded_geometry"] is True
        assert entry["legacy_reproduces_recorded_decisions"] is True
        mismatches = entry["identity_only_decision_mismatches"]
        assert set(mismatches) == {"production_site_id"}
        assert mismatches["production_site_id"]["recorded"] == "site_deadbeef0000"
    finally:
        write_node_result(campaign.results_root, original)
    assert _plan(repairable_campaign)["n_fidelity_errors"] == 0


def test_a_different_site_class_fails_fidelity(repairable_campaign):
    """The site class is a genuine scientific decision, not a derived ID."""
    campaign = repairable_campaign["campaign"]
    ads_mat = repairable_campaign["ads_mat"]
    original = _tamper_recorded_diagnostics(
        campaign, ads_mat, production_site_class="hollow_Ni3"
    )
    try:
        payload = _plan(repairable_campaign)
        assert payload["n_fidelity_errors"] == 1
        error = payload["fidelity_errors"][0]
        assert error["node_id"] == ads_mat.node_id
        assert error["fidelity"] == "legacy_replay_does_not_match_recorded"
        assert ads_mat.node_id not in payload["directly_changed_node_ids"]
    finally:
        write_node_result(campaign.results_root, original)
    assert _plan(repairable_campaign)["n_fidelity_errors"] == 0


def test_another_scientific_decision_mismatch_fails_fidelity(repairable_campaign):
    """`relaxed_parent_structure_id` is a scientific decision, not derived."""
    campaign = repairable_campaign["campaign"]
    ads_mat = repairable_campaign["ads_mat"]
    original = _tamper_recorded_diagnostics(
        campaign, ads_mat, relaxed_parent_structure_id="struct_not_the_real_parent"
    )
    try:
        payload = _plan(repairable_campaign)
        assert payload["n_fidelity_errors"] == 1
        error = payload["fidelity_errors"][0]
        assert error["node_id"] == ads_mat.node_id
        assert error["fidelity"] == "legacy_replay_does_not_match_recorded"
        assert ads_mat.node_id not in payload["directly_changed_node_ids"]
    finally:
        write_node_result(campaign.results_root, original)
    assert _plan(repairable_campaign)["n_fidelity_errors"] == 0


# --- Detection and closure -------------------------------------------------


def test_the_known_bad_segregation_is_detected(repairable_campaign):
    payload = _plan(repairable_campaign)
    assert payload["repair_plan_schema_version"] == REPAIR_PLAN_SCHEMA_VERSION
    assert payload["n_directly_changed"] == 1
    assert payload["directly_changed_node_ids"] == [
        repairable_campaign["seg_mat"].node_id
    ]
    assert payload["directly_changed_hypothesis_keys"] == [
        f"{SEG_KEY}/materialize"
    ]
    assert payload["directly_changed_by_recipe_kind"] == {"segregation_variant": 1}


def test_the_site_based_child_is_not_a_direct_semantic_change(repairable_campaign):
    """It is swept in by its parent, not by its own layer semantics."""
    payload = _plan(repairable_campaign)
    ads_mat = repairable_campaign["ads_mat"].node_id
    assert ads_mat not in payload["directly_changed_node_ids"]
    assert payload["unchanged_by_recipe_kind"].get("adsorbate_state") == 1


def test_the_closure_contains_all_and_only_the_downstream_nodes(repairable_campaign):
    payload = _plan(repairable_campaign)
    affected = {row["node_id"] for row in payload["affected_nodes"]}
    expected = {
        repairable_campaign["seg_mat"].node_id,
        repairable_campaign["seg_relax"].node_id,
        repairable_campaign["ads_mat"].node_id,
        repairable_campaign["ads_relax"].node_id,
    }
    assert affected == expected
    # The root and its relaxation are upstream: untouched.
    assert repairable_campaign["root_mat"].node_id not in affected
    assert repairable_campaign["root_relax"].node_id not in affected

    assert payload["n_successful_relaxed_hypotheses_affected"] == 2
    assert set(payload["successful_relaxed_hypothesis_keys"]) == {
        f"{SEG_KEY}/relax",
        f"{ADS_KEY}/relax",
    }
    assert payload["affected_by_previous_state"] == {"success": 4}
    assert payload["affected_by_workflow_kind"] == {
        "materialize": 2,
        "relaxation": 2,
    }
    assert payload["affected_gpu_nodes"] == 2
    assert payload["affected_cpu_nodes"] == 2


def test_the_repair_order_is_wave_ordered(repairable_campaign):
    payload = _plan(repairable_campaign)
    waves = payload["repair_execution_order"]
    assert [entry["wave"] for entry in waves] == sorted(
        entry["wave"] for entry in waves
    )
    flattened = [node_id for entry in waves for node_id in entry["node_ids"]]
    assert sorted(flattened) == sorted(
        row["node_id"] for row in payload["affected_nodes"]
    )
    # The materialization must be repaired before its own relaxation.
    order = {node_id: i for i, node_id in enumerate(flattened)}
    assert (
        order[repairable_campaign["seg_mat"].node_id]
        < order[repairable_campaign["seg_relax"].node_id]
    )
    assert (
        order[repairable_campaign["seg_relax"].node_id]
        < order[repairable_campaign["ads_mat"].node_id]
    )


# --- Read-only and deterministic -------------------------------------------


def test_planning_never_modifies_the_results_tree(repairable_campaign):
    campaign = repairable_campaign["campaign"]
    before = _tree_digest(campaign.results_root)
    plan_before = _tree_digest(campaign.plan_root)
    _plan(repairable_campaign)
    assert _tree_digest(campaign.results_root) == before
    assert _tree_digest(campaign.plan_root) == plan_before


def test_the_plan_is_deterministic_apart_from_its_timestamp(repairable_campaign):
    first = _plan(repairable_campaign)
    second = _plan(repairable_campaign)
    first.pop("generated_at")
    second.pop("generated_at")
    assert json.dumps(first, sort_keys=True, default=str) == json.dumps(
        second, sort_keys=True, default=str
    )
    assert first["results_fingerprint_sha256"]
    assert first["read_only"] is True
    assert first["uma_calculations_performed"] is False
    assert first["experiment_table_read"] is False


def test_the_plan_and_summary_are_written(repairable_campaign, tmp_path):
    payload = _plan(repairable_campaign)
    destination = tmp_path / "repair" / "plan.json"
    written = write_layer_repair_plan(payload, destination)
    assert written["plan"].is_file()
    assert written["summary"].is_file()
    reloaded = json.loads(written["plan"].read_text())
    assert reloaded["n_directly_changed"] == 1
    summary = written["summary"].read_text()
    assert "directly changed:          1" in summary
    assert "segregation_variant" in summary


# --- CLI -------------------------------------------------------------------


def test_the_cli_plans_the_repair_without_touching_results(
    repairable_campaign, tmp_path
):
    campaign = repairable_campaign["campaign"]
    before = _tree_digest(campaign.results_root)
    destination = tmp_path / "cli" / "layer_repair_plan.json"
    result = runner.invoke(
        app,
        [
            "campaign",
            "plan-layer-repair",
            "--root",
            str(campaign.plan_root),
            "--results-root",
            str(campaign.results_root),
            "--surface-config",
            str(repairable_campaign["surface_config_path"]),
            "--output",
            str(destination),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "fidelity errors:           0" in result.output
    assert "READ-ONLY" in result.output
    assert destination.is_file()
    assert _tree_digest(campaign.results_root) == before


def test_the_cli_refuses_a_different_surface_config(repairable_campaign, tmp_path):
    campaign = repairable_campaign["campaign"]
    tampered = tmp_path / "surface_tampered.yaml"
    text = repairable_campaign["surface_config_path"].read_text()
    tampered.write_text(
        text.replace("layer_tolerance_A: 0.4", "layer_tolerance_A: 0.9")
    )
    result = runner.invoke(
        app,
        [
            "campaign",
            "plan-layer-repair",
            "--root",
            str(campaign.plan_root),
            "--results-root",
            str(campaign.results_root),
            "--surface-config",
            str(tampered),
            "--output",
            str(tmp_path / "refused.json"),
        ],
    )
    assert result.exit_code == 1
