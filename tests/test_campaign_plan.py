"""Campaign DAG structure, task routing, and preview/production separation."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from presage.calc.spec import CalculationSpec
from presage.campaign import store
from presage.campaign.descriptors import (
    UNDEFINED_DESCRIPTORS,
    all_descriptors,
    validate_descriptor_contract,
)
from presage.campaign.nodes import STATICALLY_RESOLVABLE_KINDS
from presage.campaign.plan import build_campaign_plan

from .campaign_helpers import plan_from_ensembles, small_campaign_config


@pytest.fixture(scope="module")
def nodes(small_campaign_plan):
    return small_campaign_plan["plan"].nodes


@pytest.fixture(scope="module")
def by_id(nodes):
    return {node.node_id: node for node in nodes}


# --- Structure ------------------------------------------------------------


def test_plan_builds_without_errors(small_campaign_plan):
    errors = [i for i in small_campaign_plan["plan"].issues if i.severity == "error"]
    assert not errors, [i.message for i in errors]


def test_node_ids_and_hypothesis_keys_are_unique(nodes):
    assert len({n.node_id for n in nodes}) == len(nodes)
    assert len({n.hypothesis_key for n in nodes}) == len(nodes)


def test_every_dependency_resolves(nodes, by_id):
    for node in nodes:
        for upstream in node.upstream_node_ids:
            assert upstream in by_id, node.hypothesis_key


def test_dag_is_acyclic(by_id):
    from presage.campaign.audit import _find_cycle

    assert _find_cycle(by_id) is None


def test_missing_dependency_is_detected(by_id):
    from presage.campaign.audit import _find_cycle

    # A self-dependency is the smallest possible cycle.
    node = next(iter(by_id.values()))
    poisoned = dict(by_id)
    poisoned[node.node_id] = node.model_copy(
        update={"upstream_node_ids": [node.node_id]}
    )
    assert _find_cycle(poisoned) is not None


def test_all_expected_stages_are_present(nodes):
    assert {n.stage for n in nodes} == {"A", "B", "C", "D", "E", "F", "G"}


# --- Task routing ---------------------------------------------------------


def test_bulk_nodes_route_to_omat_only(nodes):
    for node in nodes:
        if node.node_kind in (
            "bulk_initial_single_point",
            "bulk_relax",
            "melt_pre_relax",
            "melt_quench_md",
            "melt_post_relax",
        ):
            assert node.task_name == "omat", node.hypothesis_key


def test_every_surface_and_interface_node_routes_to_oc25(nodes):
    for node in nodes:
        if node.node_kind in (
            "surface_root_relax",
            "surface_derived_relax",
            "interface_relax",
            "oc25_bulk_reference_single_point",
            "neb",
        ):
            assert node.task_name == "oc25", node.hypothesis_key


def test_no_node_routes_to_oc20_or_oc22(nodes):
    assert {n.task_name for n in nodes if n.task_name} <= {"omat", "oc25"}


def test_oc25_reference_nodes_follow_a_relaxed_omat_geometry(nodes, by_id):
    references = [n for n in nodes if n.node_kind == "oc25_bulk_reference_single_point"]
    assert references
    for node in references:
        upstream = [by_id[u] for u in node.upstream_node_ids]
        assert [u.node_kind for u in upstream] == ["bulk_relax"]
        assert upstream[0].task_name == "omat"
        # Geometry transfers between tasks; total energies do not.
        assert node.task_name == "oc25"


# --- Static vs dynamic resolution -----------------------------------------


def test_stage_a_nodes_resolve_to_a_real_calculation_spec(nodes, small_campaign_plan):
    config = small_campaign_plan["config"]
    static = [n for n in nodes if n.node_kind in STATICALLY_RESOLVABLE_KINDS]
    assert static
    for node in static:
        assert node.input_structure_known_at_plan_time
        assert node.resolved_structure_id is not None
        assert node.resolved_calculation_id is not None
        protocol = {
            "bulk_relax": config.relaxation.bulk_relax,
            "melt_pre_relax": config.relaxation.melt_pre_relax,
        }.get(node.node_kind)
        spec = CalculationSpec(
            structure_id=node.resolved_structure_id,
            checkpoint=config.uma.checkpoint,
            task_name=str(node.task_name),
            calculation_mode=protocol.calculation_mode if protocol else "single_point",
            inference_settings=config.uma.inference_settings,
            optimizer=protocol.optimizer if protocol else None,
            fmax_eV_per_A=protocol.fmax_eV_per_A if protocol else None,
            max_steps=protocol.max_steps if protocol else None,
        )
        assert spec.calculation_id == node.resolved_calculation_id


def test_downstream_nodes_have_no_calculation_id_before_hpc(nodes):
    """The whole point of PR5: these input structures do not exist yet."""
    dynamic = [n for n in nodes if n.node_kind not in STATICALLY_RESOLVABLE_KINDS]
    assert dynamic
    for node in dynamic:
        assert node.resolved_calculation_id is None, node.hypothesis_key
        assert node.resolved_structure_id is None, node.hypothesis_key


def test_a_preview_structure_is_never_a_production_structure(nodes):
    for node in nodes:
        if node.preview_surface_structure_id is None:
            continue
        assert node.resolved_structure_id != node.preview_surface_structure_id
        assert not node.input_structure_known_at_plan_time
        assert node.preview_geometry_source is True


def test_production_recipes_never_carry_a_preview_lattice_constant(nodes):
    for node in nodes:
        recipe = node.materialization_recipe
        if recipe is None:
            continue
        assert "preview_lattice_constant_A" not in json.dumps(recipe)


# --- Scientific gates -----------------------------------------------------


def test_melt_md_always_depends_on_its_pre_relaxation(nodes, by_id):
    md_nodes = [n for n in nodes if n.node_kind == "melt_quench_md"]
    assert md_nodes
    for node in md_nodes:
        kinds = {by_id[u].node_kind for u in node.upstream_node_ids}
        assert "melt_pre_relax" in kinds


def test_melt_post_relax_always_follows_the_md(nodes, by_id):
    post = [n for n in nodes if n.node_kind == "melt_post_relax"]
    assert post
    for node in post:
        kinds = {by_id[u].node_kind for u in node.upstream_node_ids}
        assert "melt_quench_md" in kinds


def test_derived_surfaces_depend_on_a_relaxed_parent(nodes, by_id):
    derived = [
        n
        for n in nodes
        if n.node_kind in ("surface_derived_materialize", "interface_materialize")
    ]
    assert derived
    for node in derived:
        kinds = {by_id[u].node_kind for u in node.upstream_node_ids}
        assert kinds & {"surface_root_relax", "surface_derived_relax"}


def test_root_surfaces_depend_on_production_bulk(nodes, by_id):
    roots = [n for n in nodes if n.node_kind == "surface_root_materialize"]
    assert roots
    for node in roots:
        kinds = {by_id[u].node_kind for u in node.upstream_node_ids}
        assert kinds & {"production_lattice_resolve", "bulk_relax"}


def test_neb_nodes_have_exactly_two_matched_relaxed_endpoints(nodes, by_id):
    neb_nodes = [n for n in nodes if n.node_kind == "neb"]
    assert neb_nodes
    for node in neb_nodes:
        endpoints = [by_id[u] for u in node.upstream_node_ids]
        assert len(endpoints) == 2
        assert {e.node_kind for e in endpoints} == {"interface_relax"}
        assert {e.reaction_role for e in endpoints} == {
            "volmer_initial",
            "volmer_final",
        }
        assert len({e.reaction_pair_id for e in endpoints}) == 1
        assert node.task_name == "oc25"


def test_solvated_pairs_do_not_get_neb_nodes(nodes, by_id):
    """Solvated NEB is disabled by default: a harder path problem."""
    for node in (n for n in nodes if n.node_kind == "neb"):
        endpoints = [by_id[u] for u in node.upstream_node_ids]
        assert all(e.family != "explicit_water_precursor" for e in endpoints), (
            node.hypothesis_key
        )


def test_volmer_pairs_share_one_materialization_node(nodes, by_id):
    pairs: dict[str, set[str]] = {}
    for node in nodes:
        if node.node_kind != "interface_relax" or not node.reaction_pair_id:
            continue
        pairs.setdefault(node.reaction_pair_id, set()).update(node.upstream_node_ids)
    assert pairs
    for pair_id, upstream in pairs.items():
        assert len(upstream) == 1, pair_id


def test_solvated_states_of_one_parent_share_one_packing_node(nodes, by_id):
    by_parent: dict[str, set[str]] = {}
    for node in nodes:
        if node.family != "explicit_water_precursor":
            continue
        if node.node_kind != "interface_relax":
            continue
        by_parent.setdefault(node.hypothesis_key.rsplit("/water:", 1)[0], set()).update(
            node.upstream_node_ids
        )
    assert by_parent
    for parent_key, upstream in by_parent.items():
        assert len(upstream) == 1, parent_key


def test_disabling_neb_removes_the_stage(small_campaign_plan, tmp_path):
    config = small_campaign_config(tmp_path, neb={"enabled": False})
    plan = plan_from_ensembles(
        bulk_root=small_campaign_plan["bulk_root"],
        surface_root=small_campaign_plan["surface_root"],
        config=config,
    )
    assert not [n for n in plan.nodes if n.node_kind == "neb"]


# --- Production lattice planning ------------------------------------------


def test_production_lattice_nodes_exist_for_every_disordered_composition(nodes):
    lattice_nodes = [n for n in nodes if n.node_kind == "production_lattice_resolve"]
    assert lattice_nodes
    for node in lattice_nodes:
        params = node.workflow_params
        assert params["source"] == "relaxed_sqs_mean_volume_per_atom"
        assert node.upstream_node_ids


def test_production_lattice_never_uses_distorted_cells(nodes, by_id):
    for node in (n for n in nodes if n.node_kind == "production_lattice_resolve"):
        for upstream in node.upstream_node_ids:
            assert by_id[upstream].family in ("sqs", "elemental_reference")


def test_zero_eligible_bulk_sources_blocks_downstream(small_campaign_plan, tmp_path):
    """No relaxed bulk source -> the plan records an error rather than
    quietly falling back to PR4's preview lattice constant."""
    config = small_campaign_config(
        tmp_path, production_lattice={"eligible_families": ["ordered"]}
    )
    bulk = pd.read_csv(small_campaign_plan["bulk_root"] / "structures.csv")
    surface = pd.read_csv(
        small_campaign_plan["surface_root"] / "surface_structures.csv"
    )
    plan = build_campaign_plan(bulk=bulk, surface=surface, config=config)
    codes = {i.issue_code for i in plan.issues}
    assert "no_bulk_source_for_production_lattice" in codes


# --- Descriptor contract ---------------------------------------------------


def test_descriptor_contract_is_internally_valid():
    assert validate_descriptor_contract() == []


def test_no_descriptor_mixes_omat_and_oc25_energies():
    for definition in all_descriptors():
        tasks = set(definition.source_tasks)
        assert not ({"omat", "oc25"} <= tasks), definition.name


def test_cross_task_descriptor_is_rejected():
    from presage.campaign.descriptors import DescriptorDefinition

    bad = DescriptorDefinition(
        name="illegal_cross_task",
        stage="F",
        formula="E_oc25_slab - E_omat_bulk",
        units="eV",
        safety_class="reference_safe",
        source_tasks=["oc25", "omat"],
        source_node_kinds=["surface_root_relax", "bulk_relax"],
        reference_class="same_composition_same_task",
        requires_same_composition=True,
        notes="deliberately invalid",
    )
    problems = validate_descriptor_contract((bad,))
    assert any("OMat" in p and "OC25" in p for p in problems)


def test_absolute_adsorption_and_che_descriptors_stay_undefined():
    names = {d.name for d in UNDEFINED_DESCRIPTORS}
    assert {"delta_G_H_eV", "delta_G_OH_eV", "delta_G_O_eV"} <= names
    for definition in UNDEFINED_DESCRIPTORS:
        assert definition.availability == "undefined_without_reference"
        assert definition.safety_class == "undefined_without_reference"
        reason = definition.unavailable_reason or ""
        assert "OMOL" in reason and "OC20" in reason


def test_raw_attachment_energy_is_marked_relative_only():
    definition = next(
        d for d in all_descriptors() if d.name == "oc25_raw_attachment_delta_E_eV"
    )
    assert definition.safety_class == "relative_only"
    assert definition.source_tasks == ["oc25"]


def test_surface_excess_proxy_is_not_called_a_surface_energy():
    definition = next(
        d
        for d in all_descriptors()
        if d.name == "oc25_elemental_reference_excess_eV_per_A2"
    )
    assert definition.safety_class == "task_consistent_proxy"
    assert "surface_energy" not in definition.name


def test_written_descriptor_contract_matches_the_code(small_campaign_plan):
    payload = json.loads(
        (small_campaign_plan["root"] / store.DESCRIPTOR_CONTRACT_JSON).read_text()
    )
    assert payload["cross_task_energy_differences_allowed"] is False
    assert {d["name"] for d in payload["descriptors"]} == {
        d.name for d in all_descriptors()
    }
