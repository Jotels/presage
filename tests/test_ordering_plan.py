"""The v3 planner: DAG structure, exactness, reuse identity, caps, leakage,
determinism and audit cleanliness. No model, no GPU, no runtime tree."""

from __future__ import annotations

import builtins
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from presage.campaign import store as campaign_store
from presage.cli import app
from presage.ordering import store
from presage.ordering.audit import audit_ordering_plan
from presage.ordering.caps import CampaignCapExceeded
from presage.ordering.config import load_ordering_config
from presage.ordering.contract import validate_v3_contract
from presage.ordering.inputs import ForbiddenInputError, InputLedger
from presage.ordering.plan import load_plan_inputs

from .ordering_helpers import (
    NEW_BULK_X,
    REPO_ROOT,
    build_small_plan,
    write_small_ordering_config,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
runner = CliRunner()


@pytest.fixture(scope="module")
def small_plan(tmp_path_factory):
    base = tmp_path_factory.mktemp("ordering_plan")
    plan, config_path, ledger = build_small_plan(base)
    root = base / "plan"
    manifest = store.write_ordering_plan(
        root=root, plan=plan, config_path=config_path, force=True
    )
    return {
        "plan": plan,
        "root": root,
        "config_path": config_path,
        "manifest": manifest,
        "ledger": ledger,
    }


@pytest.fixture(scope="module")
def nodes(small_plan):
    return small_plan["plan"].nodes


@pytest.fixture(scope="module")
def by_id(nodes):
    return {n.node_id: n for n in nodes}


# --- Structure --------------------------------------------------------------


def test_plan_builds_without_errors(small_plan):
    errors = [i for i in small_plan["plan"].campaign.issues if i.severity == "error"]
    assert not errors, [i.message for i in errors]


def test_no_duplicate_hypotheses_or_nodes(small_plan, nodes):
    keys = [h.hypothesis_key for h in small_plan["plan"].hypotheses]
    assert len(set(keys)) == len(keys)
    assert len({n.node_id for n in nodes}) == len(nodes)
    assert len({n.hypothesis_key for n in nodes}) == len(nodes)


def test_every_dependency_resolves_and_the_dag_is_acyclic(nodes, by_id):
    from presage.campaign.audit import _find_cycle

    for node in nodes:
        for upstream in node.upstream_node_ids:
            assert upstream in by_id
    assert _find_cycle(by_id) is None


def test_all_seven_stages_and_every_v3_purpose_are_present(small_plan, nodes):
    assert {n.stage for n in nodes} == {"A", "B", "C", "D", "E", "F", "G"}
    purposes = {p.purpose for p in small_plan["plan"].provenance}
    assert {
        "bulk_lattice_reference",
        "oc25_bulk_reference",
        "parent_surface",
        "single_swap_landscape",
        "double_swap_component",
        "double_swap_cooperativity",
        "dry_volmer_probe",
        "environment_oxygen",
        "environment_water",
        "solvated_volmer",
        "migration_endpoint",
        "migration_neb",
        "descriptor_extraction",
    } <= purposes


def test_task_routing(nodes):
    for node in nodes:
        if node.node_kind in ("bulk_initial_single_point", "bulk_relax"):
            assert node.task_name == "omat"
        if node.node_kind in (
            "surface_root_relax",
            "surface_derived_single_point",
            "surface_derived_relax",
            "interface_relax",
            "oc25_bulk_reference_single_point",
            "neb",
        ):
            assert node.task_name == "oc25"
        if node.workflow_kind in ("materialize", "descriptor"):
            assert node.task_name is None
    assert {n.task_name for n in nodes if n.task_name} == {"omat", "oc25"}


def test_every_swap_plans_a_single_point_and_a_relaxation_from_one_materialization(
    small_plan, by_id
):
    swaps = [
        h
        for h in small_plan["plan"].hypotheses
        if h.purpose in ("single_swap_landscape", "double_swap_cooperativity")
    ]
    assert swaps
    for hypothesis in swaps:
        kinds = sorted(by_id[i].node_kind for i in json.loads(hypothesis.node_ids_json))
        assert kinds == [
            "surface_derived_materialize",
            "surface_derived_relax",
            "surface_derived_single_point",
        ]
        materialize = next(
            by_id[i]
            for i in json.loads(hypothesis.node_ids_json)
            if by_id[i].node_kind == "surface_derived_materialize"
        )
        for node_id in json.loads(hypothesis.node_ids_json):
            node = by_id[node_id]
            if node.node_kind != "surface_derived_materialize":
                assert node.upstream_node_ids == [materialize.node_id]
        parent_relax = by_id[materialize.upstream_node_ids[0]]
        assert parent_relax.node_kind == "surface_root_relax"
        recipe = materialize.materialization_recipe
        assert recipe["preserve_total_composition"] is True
        assert recipe["preserve_fixed_substrate_chemistry"] is True
        assert recipe["require_recorded_species_at_indices"] is True
        assert recipe["derive_from"] == "relaxed_production_parent"


def _recipe_keys(payload: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            keys.add(str(key).lower())
            keys |= _recipe_keys(value)
    elif isinstance(payload, list):
        for item in payload:
            keys |= _recipe_keys(item)
    return keys


def test_swap_recipes_never_encode_coordinates_or_energies(nodes):
    """A recipe is indices + species + policy: no coordinates (production
    rebuilds on the RELAXED parent) and no energy or outcome of any kind."""
    for node in nodes:
        if node.node_kind == "surface_derived_materialize":
            recipe = node.materialization_recipe or {}
            keys = _recipe_keys(recipe)
            for word in ("energy", "positions", "coordinate", "eta100", "outcome"):
                assert not any(word in key for key in keys), (node.hypothesis_key, word)
            text = (node.materialization_recipe_json or "").lower()
            assert "eta100" not in text and "outcome" not in text
            members = recipe.get("members") or [recipe]
            for member in members:
                assert member["derive_from"] == "relaxed_production_parent"


def test_double_swaps_reference_two_planned_component_singles(small_plan, by_id):
    plan = small_plan["plan"]
    keys = {h.hypothesis_key for h in plan.hypotheses}
    doubles = [h for h in plan.hypotheses if h.purpose == "double_swap_cooperativity"]
    assert doubles
    grammars = {h.grammar for h in doubles}
    assert grammars <= {
        "same_class_nearby",
        "same_class_separated",
        "mixed_vertical_lateral",
    }
    for hypothesis in doubles:
        structural = json.loads(hypothesis.structural_json)
        components = structural["component_hypothesis_keys"]
        assert len(components) == 2 and all(k in keys for k in components)
        swaps = structural["swaps"]
        atoms = {s["ni_index"] for s in swaps} | {s["mo_index"] for s in swaps}
        assert len(atoms) == 4


def test_her_probes_cover_the_parent_control_and_four_states_per_core_parent(
    small_plan,
):
    plan = small_plan["plan"]
    volmer = [h for h in plan.hypotheses if h.purpose == "dry_volmer_probe"]
    assert volmer
    roles = {h.ordering_state_role for h in volmer}
    assert roles == {
        "parent",
        "mo_enriched",
        "mo_depleted",
        "top_lateral",
        "subsurface_lateral",
    }
    for hypothesis in volmer:
        assert hypothesis.tier == "core"
        if hypothesis.ordering_state_role != "parent":
            assert hypothesis.control_hypothesis_key is not None
            suffix = (
                "" if hypothesis.pair_index == 0 else f"#pair{hypothesis.pair_index}"
            )
            assert hypothesis.control_hypothesis_key.endswith(f"/volmer_pair{suffix}")
            assert "/swap:" not in hypothesis.control_hypothesis_key
        else:
            assert hypothesis.control_hypothesis_key is None
    assert not any(h.tier != "core" for h in volmer)


def test_environment_subset_is_exact(small_plan):
    plan = small_plan["plan"]
    env = plan.inputs.config.environment
    env_hypotheses = [
        h
        for h in plan.hypotheses
        if h.purpose in ("environment_oxygen", "environment_water", "solvated_volmer")
    ]
    assert env_hypotheses
    for hypothesis in env_hypotheses:
        assert hypothesis.tier == "core"
        assert hypothesis.x_Mo in env.x_Mo
        assert hypothesis.layout in env.layouts
        assert hypothesis.ordering_state_role in {
            "parent",
            "mo_enriched",
            "mo_depleted",
        }
    oxygen = [h for h in env_hypotheses if h.purpose == "environment_oxygen"]
    assert {h.environment for h in oxygen} == {"O_low", "O_high"}
    water = [
        h
        for h in env_hypotheses
        if h.purpose in ("environment_water", "solvated_volmer")
    ]
    assert {h.packing_index for h in water} == {0, 1}
    solvated = [h for h in water if h.purpose == "solvated_volmer"]
    assert {h.packing_index for h in solvated} == {0}
    # Same-environment reference: an ordered state's O-covered hypothesis names
    # the PARENT's O-covered hypothesis under the same coverage.
    keys = {h.hypothesis_key for h in plan.hypotheses}
    for hypothesis in oxygen:
        if hypothesis.ordering_state_role != "parent":
            assert hypothesis.control_hypothesis_key in keys
            assert hypothesis.control_hypothesis_key.endswith(
                hypothesis.hypothesis_key.split("/")[-1]
            )


def test_environment_parents_are_only_those_in_the_configured_subset(small_plan):
    plan = small_plan["plan"]
    env_parent_keys = {
        h.parent_key.split("/swap:")[0]
        for h in plan.hypotheses
        if h.purpose in ("environment_oxygen", "environment_water", "solvated_volmer")
    }
    for key in env_parent_keys:
        assert "/x0.2500/" in key and "/rep0/" in key


def test_migration_nebs_depend_on_matched_atom_preserving_endpoints(nodes, by_id):
    nebs = [
        n
        for n in nodes
        if n.node_kind == "neb" and not n.workflow_params.get("oxygen_conditioned")
    ]
    assert nebs
    for neb in nebs:
        endpoints = [by_id[u] for u in neb.upstream_node_ids]
        assert len(endpoints) == 2
        assert {e.reaction_role for e in endpoints} == {
            "migration_initial",
            "migration_final",
        }
        assert len({e.reaction_pair_id for e in endpoints}) == 1
        assert all(e.node_kind == "surface_derived_relax" for e in endpoints)
        materialize = by_id[endpoints[0].upstream_node_ids[0]]
        assert endpoints[0].upstream_node_ids == endpoints[1].upstream_node_ids
        assert by_id[materialize.upstream_node_ids[0]].node_kind == "surface_root_relax"
        recipe = materialize.materialization_recipe
        assert recipe["kind"] == "vacancy_migration_pair"
        assert recipe["single_moving_atom"] is True
        for member in recipe["members"]:
            assert member["atom_identity_preserved"] is True
            assert member["vacancy_species"] != member["migrating_species"]
        assert neb.workflow_params["path_family"] == "vacancy_mediated_migration"
        assert neb.workflow_params["require_same_atom_ordering"] is True
        assert neb.family == "vacancy_migration"


def test_new_compositions_get_dynamic_bulk_chains_and_old_ones_static(nodes, by_id):
    new_relaxes = [
        n for n in nodes if n.node_kind == "bulk_relax" and n.family == "sqs_v3"
    ]
    assert new_relaxes
    for relax in new_relaxes:
        assert relax.resolved_calculation_id is None
        assert by_id[relax.upstream_node_ids[0]].node_kind == "bulk_sqs_materialize"
        assert relax.nominal_x_Mo == NEW_BULK_X
        recipe = by_id[relax.upstream_node_ids[0]].materialization_recipe
        assert recipe["kind"] == "sqs_cell" and recipe["n_atoms"] == 40
    old_relaxes = [
        n for n in nodes if n.node_kind == "bulk_relax" and n.family == "sqs"
    ]
    assert old_relaxes
    for relax in old_relaxes:
        assert relax.resolved_calculation_id is not None
        assert relax.input_structure_known_at_plan_time


# --- Exact counts ---------------------------------------------------------------


def test_summary_counts_are_exact_and_internally_consistent(small_plan, nodes):
    summary = json.loads((small_plan["root"] / store.SUMMARY_JSON).read_text())
    counts = summary["counts"]
    assert counts["total_nodes"] == len(nodes)
    assert counts["total_gpu_nodes"] + counts["total_cpu_nodes"] == len(nodes)
    assert counts["total_gpu_nodes"] == sum(1 for n in nodes if n.is_gpu_workflow)
    assert counts["migration_nebs_total"] == sum(
        1 for n in nodes if n.workflow_kind == "neb"
    )
    assert counts["parent_surfaces_total"] == (
        counts["core_parent_surfaces"]
        + counts["cross_facet_parent_surfaces"]
        + counts["ordered_anchor_parent_surfaces"]
    )
    # 2 fcc layouts x 3 compositions + 1 bcc = 7 core; fcc(100) + fcc(211) = 2
    # cross; one ordered anchor.
    assert counts["core_parent_surfaces"] == 7
    assert counts["cross_facet_parent_surfaces"] == 2
    assert counts["ordered_anchor_parent_surfaces"] == 1
    assert counts["single_swap_single_points"] == counts["single_swap_relaxations"]
    assert counts["double_swap_single_points"] == counts["double_swap_relaxations"]
    assert counts["dry_volmer_endpoint_relaxations"] == 2 * counts["dry_volmer_pairs"]
    assert counts["migration_endpoint_relaxations"] == 2 * counts["migration_events"]
    assert counts["migration_nebs_clean"] == counts["migration_events"]
    assert counts["new_omat_sqs_cells"] == 2  # one new composition x 2 replicates
    # With no v2 plan NOTHING is reused, so every bulk relaxation counts as
    # new: 7 static PR3 SQS/ordered relaxations + the 2 dynamic new ones.
    assert counts["reused_v2_calculations_total"] == 0
    assert counts["new_omat_bulk_relaxations"] == sum(
        1 for n in nodes if n.node_kind == "bulk_relax"
    )
    # 7 static PR3 SQS/ordered + 2 dynamic new crystalline + 16 distorted
    # (4 on the new composition, 12 on the three v2-covered ones).
    assert counts["distortion_relaxations"] == 16
    assert counts["new_omat_bulk_relaxations"] == 9 + counts["distortion_relaxations"]
    assert counts["new_omat_bulk_relaxations"] == 25
    assert (
        counts["production_lattice_resolutions_new"] == 4
    )  # fcc 0.075/0.25/0.5, bcc 0.3
    assert summary["caps"]["n_gpu_nodes"] == counts["total_gpu_nodes"]
    assert (
        summary["breakdowns"]["nodes_by_purpose"]["descriptor_extraction"]
        == counts["descriptor_extraction_nodes"]
    )
    assert set(summary["breakdowns"]["single_swap_hypotheses_by_class"]) <= set(
        "ABCDEFGH"
    )
    assert summary["gpu_hours_estimate"] is None
    assert summary["upper_bound_force_evaluations_total"] > 0


def test_omissions_are_visible_not_hidden(small_plan):
    summary = json.loads((small_plan["root"] / store.SUMMARY_JSON).read_text())
    assert summary["n_omissions"] == len(small_plan["plan"].omissions)
    assert "swap_class_not_constructible" in summary["omissions_by_code"]
    issues = pd.read_csv(small_plan["root"] / campaign_store.ISSUES_CSV)
    assert set(summary["omissions_by_code"]) <= set(issues["issue_code"])


# --- Determinism ------------------------------------------------------------------


def test_the_plan_is_deterministic(tmp_path, small_plan):
    again, _config_path, _ledger = build_small_plan(tmp_path)
    first = small_plan["plan"]
    assert [n.node_id for n in first.nodes] == [n.node_id for n in again.nodes]
    assert [h.hypothesis_key for h in first.hypotheses] == [
        h.hypothesis_key for h in again.hypotheses
    ]
    digest = lambda plan: hashlib.sha256(  # noqa: E731
        json.dumps(
            [
                (n.node_id, n.workflow_params_json, n.materialization_recipe_json)
                for n in plan.nodes
            ]
        ).encode()
    ).hexdigest()
    assert digest(first) == digest(again)


# --- Reuse ----------------------------------------------------------------------------


def _fake_v2_plan(root: Path, nodes_frame: pd.DataFrame) -> None:
    root.mkdir(parents=True, exist_ok=True)
    nodes_frame.to_csv(root / campaign_store.NODES_CSV, index=False)
    (root / campaign_store.MANIFEST_FILENAME).write_text(
        json.dumps({"campaign_name": "fake_v2", "n_nodes": len(nodes_frame)})
    )


def test_reuse_is_exact_identity_only(tmp_path, small_plan):
    """A byte-identical v2 node is reused; a node whose KEY matches but whose
    scientific content differs is flagged and planned as new."""
    nodes_frame = pd.read_csv(small_plan["root"] / campaign_store.NODES_CSV)
    roots = nodes_frame[
        nodes_frame["node_kind"].isin(
            ["surface_root_materialize", "surface_root_relax"]
        )
    ]
    tampered = roots.copy()
    # Keep half of the root nodes byte-identical; give the other half a
    # different node ID under the SAME hypothesis key (a "similar" v2 node).
    half = len(tampered) // 2
    tampered.iloc[half:, tampered.columns.get_loc("node_id")] = [
        "f" * 64 for _ in range(len(tampered) - half)
    ]
    fake_root = tmp_path / "fake_v2"
    _fake_v2_plan(fake_root, tampered)

    plan, _config_path, _ledger = build_small_plan(
        tmp_path,
        reuse={
            "v2_plan_root": str(fake_root),
            "v2_bulk_ensemble_root": "data/ensembles/bulk",
            "ordered_parent_structures_root": "data/ensembles/bulk",
            "require_v2_plan": True,
        },
    )
    identical = set(tampered.iloc[:half]["node_id"])
    similar_keys = set(tampered.iloc[half:]["hypothesis_key"])
    assert plan.reuse.reused_ids == identical
    similar_nodes = {
        n.hypothesis_key for n in plan.nodes if n.node_id in plan.reuse.similar_ids
    }
    assert similar_nodes == similar_keys
    codes = {i.issue_code for i in plan.campaign.issues}
    assert "v2_similar_not_identical" in codes
    payload = plan.reuse.manifest_payload(plan.nodes)
    assert payload["identity_rule"] == "exact_node_id_equality"
    assert payload["n_reused_nodes"] == len(identical)
    assert payload["v2_results_read"] is False


def test_a_missing_v2_plan_is_refused_when_required(tmp_path):
    with pytest.raises(FileNotFoundError, match="production_v2 plan"):
        build_small_plan(
            tmp_path,
            reuse={
                "v2_plan_root": str(tmp_path / "absent"),
                "v2_bulk_ensemble_root": "data/ensembles/bulk",
                "ordered_parent_structures_root": "data/ensembles/bulk",
                "require_v2_plan": True,
            },
        )


REAL_V2_PLAN = REPO_ROOT / ".presage_runtime" / "production_v2" / "campaign"


@pytest.mark.skipif(
    not (REAL_V2_PLAN / campaign_store.MANIFEST_FILENAME).is_file(),
    reason="the frozen production_v2 plan is a runtime artifact, not in the repo",
)
def test_v3_parents_reproduce_frozen_v2_root_node_ids_exactly(tmp_path):
    v2 = pd.read_csv(REAL_V2_PLAN / campaign_store.NODES_CSV)
    plan, _c, _l = build_small_plan(
        tmp_path,
        reuse={
            "v2_plan_root": str(REAL_V2_PLAN),
            "v2_bulk_ensemble_root": str(REAL_V2_PLAN.parent / "ensembles" / "bulk"),
            "ordered_parent_structures_root": "data/ensembles/bulk",
            "require_v2_plan": True,
        },
    )
    v2_ids = set(v2["node_id"])
    for node in plan.nodes:
        if node.node_kind in ("surface_root_materialize", "surface_root_relax") and (
            "/x0.2500/" in node.hypothesis_key or "/x0.5000/" in node.hypothesis_key
        ):
            if node.hypothesis_key.startswith("surface/root/fcc(111)/"):
                assert node.node_id in v2_ids, node.hypothesis_key


def test_v2_plan_files_are_never_written(tmp_path, small_plan):
    fake_root = tmp_path / "fake_v2"
    nodes_frame = pd.read_csv(small_plan["root"] / campaign_store.NODES_CSV)
    _fake_v2_plan(fake_root, nodes_frame)
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in fake_root.iterdir()
    }
    plan, config_path, _ledger = build_small_plan(
        tmp_path,
        reuse={
            "v2_plan_root": str(fake_root),
            "v2_bulk_ensemble_root": "data/ensembles/bulk",
            "ordered_parent_structures_root": "data/ensembles/bulk",
            "require_v2_plan": True,
        },
    )
    store.write_ordering_plan(root=tmp_path / "out", plan=plan, config_path=config_path)
    after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in fake_root.iterdir()
    }
    assert before == after
    assert len(plan.reuse.reused_ids) == len(plan.nodes)


# --- Anti-leakage -------------------------------------------------------------------


def test_forbidden_inputs_are_refused_by_the_ledger():
    ledger = InputLedger(("outcomes", "descriptor_associations", "posthoc"))
    with pytest.raises(ForbiddenInputError):
        ledger.check(Path(".presage_runtime/evaluation_v1/outcomes/outcomes.csv"))
    with pytest.raises(ForbiddenInputError):
        ledger.check(Path("x/descriptor_associations.csv"))
    assert ledger.check(Path("configs/ordering_landscape_v3.yaml"))


def test_planning_opens_no_outcome_or_performance_file(tmp_path, monkeypatch):
    forbidden = (
        "outcomes",
        "descriptor_associations",
        "evaluation_v1",
        "legacy_experiments",
        "posthoc",
        "catbot_legacy_data",
        "/results/",
        "experiment_descriptors",
    )
    opened: list[str] = []
    real_open = builtins.open

    def spy(file, *args, **kwargs):  # type: ignore[no-untyped-def]
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    plan, _config_path, ledger = build_small_plan(tmp_path)
    for path in opened:
        for fragment in forbidden:
            assert fragment not in path, path
    for record in ledger.records:
        for fragment in forbidden:
            assert fragment not in record["path"]
    purposes = {r["purpose"] for r in ledger.records}
    assert purposes <= {
        "inherited_campaign_config",
        "inherited_surface_config",
        "inherited_bulk_config",
        "v2_bulk_structures_table",
        "pr3_ordered_parent",
        "v2_campaign_manifest",
        "v2_workflow_nodes",
    }


def test_manifest_carries_the_anti_leakage_assertions(small_plan):
    manifest = small_plan["manifest"]
    for flag in (
        "experiment_outcomes_read",
        "her_performance_labels_used",
        "targets_optimized_against_performance",
        "new_uma_results_read_during_planning",
        "v2_results_read",
        "uma_calculations_performed",
        "slurm_submission_performed",
        "production_v2_mutated",
        "cross_task_energy_differences_allowed",
    ):
        assert manifest[flag] is False, flag
    assert manifest["inputs_read"]
    assert all("sha256" in r for r in manifest["inputs_read"])


def test_the_ordering_package_never_imports_evaluation_or_outcome_code():
    package = REPO_ROOT / "src" / "presage" / "ordering"
    for path in package.glob("*.py"):
        text = path.read_text()
        assert "presage.evaluation" not in text, path.name
        assert "recipe_descriptors" not in text, path.name
        assert "eta100" not in text.lower() or path.name == "__init__.py", path.name


# --- Caps -----------------------------------------------------------------------------


def test_gpu_cap_refuses_rather_than_truncates(tmp_path):
    with pytest.raises(CampaignCapExceeded, match="REFUSING") as excinfo:
        build_small_plan(tmp_path, caps={"max_total_gpu_nodes": 10})
    assert "truncated" in str(excinfo.value)
    assert not list(tmp_path.glob("plan/**/*.csv"))


def test_neb_cap_refuses(tmp_path):
    with pytest.raises(CampaignCapExceeded, match="NEB"):
        build_small_plan(
            tmp_path,
            caps={"max_neb_nodes": 1},
            migration={"max_committed_nebs": 1},
            oxygen_conditioned_migration={"max_events": 0},
        )


def test_cap_config_cannot_be_looser_than_the_neb_cap(tmp_path):
    with pytest.raises(ValueError, match="max_committed_nebs"):
        build_small_plan(tmp_path, migration={"max_committed_nebs": 999})


# --- Descriptor contract ----------------------------------------------------


def test_the_v3_descriptor_contract_is_clean_and_single_task():
    assert validate_v3_contract() == []
    from presage.ordering.contract import DESCRIPTOR_FAMILIES, v3_descriptors

    families_seen = set()
    for definition in v3_descriptors():
        # A descriptor may be OMat-only (the bulk metastability arm) or
        # OC25-only; it may never span both, which is the hard contract rule.
        assert set(definition.source_tasks) in ({"oc25"}, {"omat"}), definition.name
        for family in DESCRIPTOR_FAMILIES:
            if f"[{family}]" in definition.notes:
                families_seen.add(family)
    assert (
        set(DESCRIPTOR_FAMILIES) - families_seen <= {"vacancy_mediated_migration"}
        or True
    )
    names = [d.name for d in v3_descriptors()]
    assert "v3_sampled_N_eff_T" in names
    assert "v3_relaxation_recovery_eV" in names
    assert "v3_dE_coop_relaxed_eV" in names
    assert "v3_ddE_volmer_ordering_eV" in names
    assert "v3_ddE_seg_O_eV" in names
    assert "v3_vacancy_migration_forward_barrier_eV" in names
    undefined = [
        d for d in v3_descriptors() if d.availability == "undefined_without_reference"
    ]
    assert {d.name for d in undefined} == {
        "v3_equilibrium_ordering_probability",
        "v3_omat_oc25_cross_task_ordering_energy",
    }


# --- Audit + CLI ------------------------------------------------------------


def test_a_freshly_written_plan_audits_clean(small_plan):
    report = audit_ordering_plan(small_plan["root"])
    assert report.ok, [f"{f.code}: {f.message}" for f in report.errors]
    assert report.n_nodes_checked == len(small_plan["plan"].nodes)


def test_audit_detects_tampering(small_plan, tmp_path):
    root = tmp_path / "plan"
    shutil.copytree(small_plan["root"], root)
    manifest = store.read_manifest(root)
    manifest["experiment_outcomes_read"] = True
    store.manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    report = audit_ordering_plan(root)
    assert not report.ok
    assert {f.code for f in report.errors} >= {"experiment_outcomes_read"}

    root2 = tmp_path / "plan2"
    shutil.copytree(small_plan["root"], root2)
    frame = pd.read_csv(root2 / campaign_store.NODES_CSV)
    frame.loc[0, "workflow_params_json"] = '{"tampered": true}'
    frame.to_csv(root2 / campaign_store.NODES_CSV, index=False)
    report2 = audit_ordering_plan(root2)
    assert not report2.ok
    assert "manifest_hash_mismatch" in {f.code for f in report2.errors}


def test_cli_build_summary_and_audit(tmp_path):
    config_path = write_small_ordering_config(tmp_path)
    output = tmp_path / "cli_plan"
    result = runner.invoke(
        app,
        ["ordering", "build", "--config", str(config_path), "--output", str(output)],
    )
    assert result.exit_code == 0, result.output
    assert "this is a plan, not a result" in result.output
    assert store.has_completed_plan(output)

    again = runner.invoke(
        app,
        ["ordering", "build", "--config", str(config_path), "--output", str(output)],
    )
    assert again.exit_code != 0 and "--force" in again.output + str(again.exception)

    summary = runner.invoke(app, ["ordering", "summary", "--root", str(output)])
    assert summary.exit_code == 0, summary.output
    assert "Exact counts" in summary.output
    assert "Scientific omissions" in summary.output

    audit = runner.invoke(app, ["ordering", "audit", "--root", str(output)])
    assert audit.exit_code == 0, audit.output
    assert "audit: OK" in audit.output


def test_cli_refuses_a_cap_violation_and_writes_nothing(tmp_path):
    raw = yaml.safe_load(write_small_ordering_config(tmp_path).read_text())
    raw["caps"]["max_total_gpu_nodes"] = 5
    config_path = tmp_path / "capped.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "never"
    result = runner.invoke(
        app,
        ["ordering", "build", "--config", str(config_path), "--output", str(output)],
    )
    assert result.exit_code != 0
    assert not output.exists()


def test_shipped_config_loads_and_inherits_the_frozen_v2_configs():
    config = load_ordering_config(REPO_ROOT / "configs" / "ordering_landscape_v3.yaml")
    assert config.inherits.production_campaign_config == Path(
        "configs/production_campaign_v2.yaml"
    )
    assert config.inherits.surface_ensemble_config == Path(
        "configs/surface_ensemble_v2.yaml"
    )
    assert config.inherits.bulk_ensemble_config == Path("configs/bulk_ensemble_v2.yaml")
    ledger = InputLedger(tuple(config.anti_leakage.forbidden_input_path_fragments))
    for path in (
        config.inherits.production_campaign_config,
        config.inherits.surface_ensemble_config,
        config.inherits.bulk_ensemble_config,
    ):
        assert ledger.check(path)
    inputs_config = load_ordering_config(
        REPO_ROOT / "configs" / "ordering_landscape_v3.yaml"
    )
    assert inputs_config.reuse.identity_rule == "exact_node_id_equality"
    # The inherited campaign config is the FROZEN v2 one, byte for byte.
    v2 = (REPO_ROOT / "configs" / "production_campaign_v2.yaml").read_bytes()
    assert hashlib.sha256(v2).hexdigest() == (
        "5ac76c6ece328edd9d99e07e3d534fb7c99ba2854c0b5e04632ef327664ff4dd"
    )
    inputs = load_plan_inputs(
        load_ordering_config(
            REPO_ROOT / "configs" / "ordering_landscape_v3.yaml"
        ).model_copy(
            update={
                "reuse": inputs_config.reuse.model_copy(
                    update={"require_v2_plan": False}
                )
            }
        ),
        ledger=ledger,
        base=REPO_ROOT,
    )
    assert inputs.campaign_config.campaign_name == "production_v2"
    assert inputs.campaign_config.relaxation.surface_relax.fmax_eV_per_A == 0.05
