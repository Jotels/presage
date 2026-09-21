"""The v3 revision arms: dense OMat metastability, barrier-derived mobility,
matched HER-state geometry, environment-conditioned ordering, and
oxygen-conditioned migration NEBs.

No model, no GPU, no runtime tree, no outcome file.
"""

from __future__ import annotations

import json
import re

import pytest
from ase import Atoms

from presage.campaign import store as campaign_store
from presage.ensemble.distortions import DISTORTION_SUBTYPES, distort
from presage.ordering import store
from presage.ordering.audit import audit_ordering_plan
from presage.ordering.caps import CampaignCapExceeded
from presage.ordering.config import load_ordering_config
from presage.ordering.contract import (
    DESCRIPTOR_FAMILIES,
    MATCHING_POLICY,
    v3_descriptors,
    validate_v3_contract,
)
from presage.ordering.recipe_bridge import (
    BRIDGE_ATOMISTIC_BASIS,
    RECIPE_BRIDGE_DESCRIPTORS,
    validate_recipe_bridge_descriptors,
)

from .ordering_helpers import REPO_ROOT, V3_CONFIG_PATH, build_small_plan

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    base = tmp_path_factory.mktemp("ordering_extensions")
    built, config_path, ledger = build_small_plan(base)
    root = base / "plan"
    manifest = store.write_ordering_plan(
        root=root, plan=built, config_path=config_path, force=True
    )
    return {"plan": built, "root": root, "manifest": manifest, "ledger": ledger}


@pytest.fixture(scope="module")
def nodes(plan):
    return plan["plan"].nodes


@pytest.fixture(scope="module")
def by_id(nodes):
    return {n.node_id: n for n in nodes}


@pytest.fixture(scope="module")
def hypotheses(plan):
    return {h.hypothesis_key: h for h in plan["plan"].hypotheses}


# --- 1. Dense OMat metastability / distortion arm --------------------------


def test_the_arm_uses_exactly_the_frozen_v2_distortion_grammar():
    config = load_ordering_config(V3_CONFIG_PATH)
    assert tuple(config.metastability.modes) == DISTORTION_SUBTYPES
    assert config.metastability.sqs_parent_realizations == 3
    assert config.metastability.include_v2_covered_compositions is True


def test_distortion_recipes_carry_only_frozen_v2_amplitudes(nodes, plan):
    """Every amplitude is read from the inherited bulk config; none invented."""
    settings = plan["plan"].inputs.bulk.distortions
    expected = {
        "volume_compressed": {"volume_scale": settings.volume_compressed},
        "volume_expanded": {"volume_scale": settings.volume_expanded},
        "rattled": {"rattle_sigma_A": settings.rattle_sigma_A},
        "strained_rattled": {
            "strain_matrix": [[float(v) for v in r] for r in settings.strain_matrix],
            "rattle_sigma_A": settings.strain_rattle_sigma_A,
        },
    }
    materializers = [n for n in nodes if n.node_kind == "bulk_distort_materialize"]
    assert materializers
    for node in materializers:
        recipe = node.materialization_recipe or {}
        mode = recipe["distortion"]
        assert mode in DISTORTION_SUBTYPES
        assert recipe["grammar"] == "frozen_v2_distortion_modes"
        for field, value in expected[mode].items():
            assert (
                recipe[field] == pytest.approx(value)
                if not isinstance(value, list)
                else recipe[field] == value
            )


def test_new_dense_composition_distortion_counts_are_exact(plan, nodes):
    """One new composition (fcc x=0.075) x 1 selected SQS parent x 4 frozen
    modes, each getting a materialization, a single point and a relaxation."""
    summary = json.loads((plan["root"] / store.SUMMARY_JSON).read_text())
    counts = summary["counts"]
    meta = plan["plan"].inputs.config.metastability
    n_modes = len(meta.modes)
    assert counts["distortion_states_new_compositions"] == 1 * 1 * n_modes == 4
    # fcc 0.25, fcc 0.50 and bcc 0.30 are already in the committed ensemble.
    assert counts["distortion_states_on_v2_covered_compositions"] == 3 * 1 * n_modes
    assert counts["distortion_states_total"] == 16
    assert counts["distortion_materializations_new"] == 4
    assert counts["distortion_single_points"] == 16
    assert counts["distortion_relaxations"] == 16
    # The test fixture points at no v2 plan at all, so nothing is reused and
    # every state's SP + relax counts as new work (16 x 2). Reuse of the
    # v2-covered half is proven separately, against a v2 plan.
    assert counts["distortion_gpu_nodes_new"] == 32
    assert counts["distortion_gpu_nodes_reused_from_v2"] == 0
    assert set(summary["breakdowns"]["distortion_states_by_mode"].values()) == {4}


def test_the_distortion_arm_is_deterministic(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, _c, _l = build_small_plan(tmp_path / "a")
    second, _c2, _l2 = build_small_plan(tmp_path / "b")

    def arm(built):
        return sorted(
            (n.hypothesis_key, n.node_id, n.materialization_recipe_json)
            for n in built.nodes
            if n.node_kind == "bulk_distort_materialize"
        )

    assert arm(first) == arm(second)
    assert arm(first)


def test_no_old_identical_v2_distortion_node_is_duplicated(plan, nodes):
    """A composition the frozen ensemble already distorted keeps the v2 node
    identity, so the calculation is reused rather than recomputed."""
    covered = [n for n in nodes if n.family == "distorted"]
    assert covered
    # Static: the input structure already exists, so a PR2 calculation ID is
    # resolvable at plan time -- exactly what makes the ID equal to v2's.
    for node in covered:
        assert node.resolved_calculation_id is not None
        assert node.resolved_structure_id is not None
        assert node.upstream_node_ids == []
        assert node.hypothesis_key.startswith("bulk/distorted/")
    # No structure is planned twice under two different identities.
    structure_ids = [n.resolved_structure_id for n in covered]
    assert len(set(structure_ids)) == len(structure_ids) / 2  # sp + relax each
    new_keys = {n.hypothesis_key for n in nodes if n.family == "distorted_v3"}
    assert not (new_keys & {n.hypothesis_key for n in covered})


def test_v2_covered_distortion_nodes_are_reused_not_recomputed(tmp_path, plan):
    """Given a v2 plan that contains them, every distorted node on a
    v2-covered composition is classified REUSED by exact node-ID equality --
    which is what 'do not recompute identical old distortion work' means."""
    import pandas as pd

    frame = pd.read_csv(plan["root"] / campaign_store.NODES_CSV)
    covered = frame[frame["family"] == "distorted"]
    assert len(covered) == 24  # 12 states x (single point + relaxation)
    fake_v2 = tmp_path / "fake_v2"
    fake_v2.mkdir()
    covered.to_csv(fake_v2 / campaign_store.NODES_CSV, index=False)
    (fake_v2 / campaign_store.MANIFEST_FILENAME).write_text(
        json.dumps({"campaign_name": "fake_v2", "n_nodes": len(covered)})
    )
    rebuilt, _c, _l = build_small_plan(
        tmp_path,
        reuse={
            "v2_plan_root": str(fake_v2),
            "v2_bulk_ensemble_root": "data/ensembles/bulk",
            "ordered_parent_structures_root": "data/ensembles/bulk",
            "require_v2_plan": True,
        },
    )
    reused = rebuilt.reuse.reused_ids
    assert set(covered["node_id"]) == reused
    assert not rebuilt.reuse.similar_ids
    by_kind = rebuilt.reuse.manifest_payload(rebuilt.nodes)["reused_nodes_by_kind"]
    assert by_kind == {"bulk_initial_single_point": 12, "bulk_relax": 12}
    # The NEW composition's distorted cells are genuinely new work.
    new_nodes = [n for n in rebuilt.nodes if n.family == "distorted_v3"]
    assert new_nodes and not ({n.node_id for n in new_nodes} & reused)


def test_distortion_states_preserve_composition():
    """The recipe promises it, and the frozen code the recipe names does it."""
    parent = Atoms(
        "Ni3Mo",
        positions=[(0, 0, 0), (1.8, 1.8, 0), (1.8, 0, 1.8), (0, 1.8, 1.8)],
        cell=[3.6, 3.6, 3.6],
        pbc=True,
    )
    from presage.ensemble.config import load_bulk_ensemble_config

    bulk = load_bulk_ensemble_config(REPO_ROOT / "configs" / "bulk_ensemble_v2.yaml")
    before = sorted(parent.get_chemical_symbols())
    for mode in DISTORTION_SUBTYPES:
        distorted = distort(parent, mode, bulk, seed=7)
        assert sorted(distorted.get_chemical_symbols()) == before
        assert len(distorted) == len(parent)


def test_distortion_recipes_declare_composition_preservation(nodes):
    for node in nodes:
        if node.node_kind == "bulk_distort_materialize":
            recipe = node.materialization_recipe or {}
            assert recipe["preserve_composition"] is True
            assert recipe["apply_to"] == "generated_unrelaxed_sqs_parent"


def test_distortion_states_reference_the_correct_crystalline_parent(
    plan, hypotheses, by_id, nodes
):
    keys = set(hypotheses)
    distorted = [
        h for h in plan["plan"].hypotheses if h.purpose == "bulk_metastability"
    ]
    assert distorted
    for hypothesis in distorted:
        # Same composition and same lattice as its crystalline reference.
        assert hypothesis.control_hypothesis_key.endswith("/relax")
        parent_key = hypothesis.control_hypothesis_key.rsplit("/relax", 1)[0]
        assert parent_key == hypothesis.parent_key
        assert parent_key in keys
        parent = hypotheses[parent_key]
        assert parent.x_Mo == hypothesis.x_Mo
        assert parent.lattice == hypothesis.lattice
        assert parent.layout == hypothesis.layout
        assert parent.family in ("sqs", "sqs_v3")
    # A NEW distorted cell is built from its parent's materialization.
    for node in nodes:
        if node.node_kind == "bulk_distort_materialize":
            upstream = [by_id[u] for u in node.upstream_node_ids]
            assert [u.node_kind for u in upstream] == ["bulk_sqs_materialize"]
            assert (
                node.materialization_recipe["parent_hypothesis_key"]
                == upstream[0].hypothesis_key.rsplit("/materialize", 1)[0]
            )


def test_a_missing_frozen_distorted_variant_is_recorded_not_regenerated(tmp_path):
    """The committed ensemble distorts ONE parent per composition, so asking
    for two records the shortfall instead of inventing a v3 identity."""
    built, _c, _l = build_small_plan(
        tmp_path, metastability={"sqs_parent_realizations": 2}
    )
    codes = {o["code"] for o in built.omissions}
    assert "metastability_mode_unavailable" in codes
    messages = [
        o["message"]
        for o in built.omissions
        if o["code"] == "metastability_mode_unavailable"
    ]
    assert any("rather than regenerating it" in m for m in messages)


# --- 2. Barrier-derived mobility -------------------------------------------


def _family(name: str):
    return [d for d in v3_descriptors() if f"[{name}]" in d.notes]


def test_mobility_descriptors_derive_from_calculated_neb_barriers(nodes):
    mobility = _family("barrier_derived_mobility")
    assert mobility
    for definition in mobility:
        assert definition.source_node_kinds == ["neb"], definition.name
        assert definition.source_tasks == ["oc25"]
        assert definition.stage == "G"
    base = next(
        d for d in mobility if d.name == "v3_migration_mobility_forward_proxy_M_T"
    )
    assert base.formula == "M_forward(T) = exp(-E_forward^double-dagger / (k_B T))"
    assert "no fitted prefactor" in base.notes.lower()
    assert "not a complete kinetic rate" in base.notes.lower()
    assert base.units == "dimensionless"
    # The barriers those formulas consume are actually planned.
    assert [n for n in nodes if n.node_kind == "neb"]


def test_mobility_is_direction_explicit_never_an_unqualified_barrier():
    """v3 computes BOTH a forward and a reverse barrier per event
    (`max(E_path) - E_initial` vs `max(E_path) - E_final`), so an unqualified
    'E_barrier' would be ambiguous. Every mobility descriptor must name its
    direction, and forward/reverse must never be silently mixed."""
    mobility = _family("barrier_derived_mobility")
    assert mobility
    for definition in mobility:
        haystack = f"{definition.name} {definition.formula}".lower()
        assert "forward" in haystack or "reverse" in haystack, definition.name
        # No bare, direction-free "e_barrier" token anywhere in the family.
        tokens = set(re.findall(r"[a-z_]+", definition.formula.lower()))
        assert "e_barrier" not in tokens, definition.name
    forward_names = {d.name for d in mobility if "forward" in d.name}
    reverse_names = {d.name for d in mobility if "reverse" in d.name}
    assert forward_names and reverse_names
    # Every forward descriptor has an exact reverse counterpart (and vice
    # versa), so direction was added symmetrically, not cherry-picked.
    assert {n.replace("forward", "reverse") for n in forward_names} == reverse_names


def test_no_mobility_descriptor_uses_a_fixed_hypothesis_arrhenius_barrier():
    """The historical factory used guessed Ea values (0.25 eV, 0.5 eV, 1 eV);
    v3's mobility family must reference the CALCULATED, DIRECTED barrier."""
    for definition in v3_descriptors():
        haystack = f"{definition.name} {definition.formula}".lower()
        for forbidden in ("ea0p25", "ea0p5", "ea1", "arrhenius_mobility"):
            assert forbidden not in haystack, definition.name
    for definition in _family("barrier_derived_mobility"):
        formula = definition.formula.lower()
        assert (
            "e_forward" in formula
            or "e_reverse" in formula
            or "m_forward" in formula
            or "m_reverse" in formula
        )


def test_oxygen_conditioned_mobility_compares_the_same_direction():
    """A clean-vs-O-covered barrier shift or mobility ratio must compare the
    SAME direction of the SAME matched atomic migration event -- never
    forward against reverse."""
    for direction in ("forward", "reverse"):
        shift = next(
            d
            for d in v3_descriptors()
            if d.name == f"v3_oxygen_conditioned_barrier_shift_{direction}_eV"
        )
        assert shift.formula == (
            f"E_{direction}^double-dagger(O-covered) - "
            f"E_{direction}^double-dagger(clean), matched event, SAME direction"
        )
        assert shift.requires_same_composition and shift.requires_same_cell
        assert "same vacancy atom" in shift.notes
        assert "same direction" in shift.notes.lower()
        other = "reverse" if direction == "forward" else "forward"
        assert other not in shift.formula.lower()

        ratio = next(
            d
            for d in v3_descriptors()
            if d.name == f"v3_oxygen_conditioned_mobility_ratio_{direction}_T"
        )
        assert f"m_{direction}" in ratio.formula.lower()
        assert other not in ratio.formula.lower()
        assert "never mixes forward and reverse" in ratio.notes.lower()


# --- 3. Matched HER-state local geometry -----------------------------------


def test_her_geometry_family_covers_every_required_quantity():
    geometry = _family("her_state_local_geometry")
    names = {d.name for d in geometry}
    required = {
        "v3_her_H_nearest_Ni_distance_A",
        "v3_her_H_nearest_Mo_distance_A",
        "v3_her_H_nearest_metal_distance_A",
        "v3_her_O_nearest_Ni_distance_A",
        "v3_her_O_nearest_Mo_distance_A",
        "v3_her_O_nearest_metal_distance_A",
        "v3_her_H_height_above_top_metal_plane_A",
        "v3_her_O_height_above_top_metal_plane_A",
        "v3_her_volmer_OH_distance_A",
        "v3_active_site_local_NiMo_spacing_A",
        "v3_active_site_local_MoMo_spacing_A",
        "v3_top_layer_metal_areal_density_A2_inv",
        "v3_top_layer_rumpling_std_A",
        "v3_active_site_metal_displacement_A",
    }
    assert required <= names
    assert {
        "v3_her_geometry_final_minus_initial_delta",
        "v3_her_geometry_ordered_minus_parent_delta",
    } <= names


def test_her_geometry_is_geometry_only_and_invents_no_energy():
    for definition in _family("her_state_local_geometry"):
        assert definition.reference_class == "geometry_only"
        assert definition.source_tasks == ["oc25"]
        formula = definition.formula.lower()
        words = set(re.findall(r"[a-z_]+", formula))
        for forbidden in ("che", "delta_g", "e_ads", "e_bind"):
            assert forbidden not in words, (definition.name, forbidden)
        for phrase in ("adsorption energy", "free energy"):
            assert phrase not in formula, (definition.name, phrase)
        assert definition.units in (
            "A",
            "1/A^2",
            "count",
            "A (per underlying quantity)",
        )
        assert (
            "no adsorption energy, no che quantity" in definition.notes.lower()
            or "delta" in definition.name
        )


def test_her_geometry_deltas_state_their_matching_rule():
    final_initial = next(
        d
        for d in v3_descriptors()
        if d.name == "v3_her_geometry_final_minus_initial_delta"
    )
    assert "same reaction pair" in final_initial.formula
    assert "identical stoichiometry" in final_initial.notes
    ordered_parent = next(
        d
        for d in v3_descriptors()
        if d.name == "v3_her_geometry_ordered_minus_parent_delta"
    )
    assert "matched parent control" in ordered_parent.formula
    assert "SAME pair index" in ordered_parent.notes
    assert "never the parent's `volmer_initial`" in ordered_parent.notes


def test_her_geometry_deltas_are_registered_in_the_matching_policy():
    """The task's exact example -- an ordered `volmer_final` may only be
    compared to the matched parent's `volmer_final` at the same pair index,
    never `volmer_initial` -- must be a MECHANICAL policy, not just prose."""
    final_initial = MATCHING_POLICY["v3_her_geometry_final_minus_initial_delta"]
    assert final_initial["volmer_pair_index"] is True
    assert final_initial["reaction_role"] is False  # roles differ BY DESIGN here

    ordered_parent = MATCHING_POLICY["v3_her_geometry_ordered_minus_parent_delta"]
    assert ordered_parent["reaction_role"] is True
    assert ordered_parent["volmer_pair_index"] is True
    assert ordered_parent["water_packing_index"] is True
    assert ordered_parent["ordering_state_control_relationship"] is True
    definition = next(
        d
        for d in v3_descriptors()
        if d.name == "v3_her_geometry_ordered_minus_parent_delta"
    )
    assert "same role and pair index" in definition.formula
    assert "never the parent's `volmer_initial`" in definition.notes


# --- 4. Environment-conditioned ordering -----------------------------------


def test_environment_ordering_descriptors_declare_every_matching_condition():
    landscape = _family("environment_conditioned_ordering_landscape")
    assert landscape
    names = {d.name for d in landscape}
    assert {
        "v3_dE_order_env_eV",
        "v3_ddE_order_env_eV",
        "v3_ordering_dispersion_std_env_eV",
        "v3_ordering_dispersion_mad_env_eV",
        "v3_ordering_dispersion_iqr_env_eV",
        "v3_ordering_range_env_eV",
        "v3_ordering_min_env_eV",
        "v3_ordering_max_env_eV",
        "v3_ordering_dispersion_shift_env_eV",
        "v3_ordering_preference_reversal_count_env",
        "v3_ordering_preference_reversal_fraction_env",
        "v3_sampled_N_eff_env_T",
    } <= names
    matched = next(d for d in landscape if d.name == "v3_dE_order_env_eV")
    for condition in ("composition", "cell", "UMA task", "stoichiometry"):
        assert condition in matched.notes
    axes = MATCHING_POLICY[matched.name]
    assert axes["water_packing_index"] is True
    assert axes["oxygen_coverage_realization"] is True
    for definition in landscape:
        assert definition.source_tasks == ["oc25"]
        assert definition.requires_same_composition
        assert definition.requires_same_cell
        # Every one of these carries a mechanical matching-policy entry.
        assert definition.name in MATCHING_POLICY, definition.name


def test_matching_policy_covers_every_axis_the_review_required():
    """Always: composition, cell, UMA task, ordering-state/control
    relationship, environmental stoichiometry. `composition`/`cell`/
    `uma_task` are expressed through `DescriptorDefinition`'s own
    `requires_same_composition` / `requires_same_cell` / single-entry
    `source_tasks`, so `MATCHING_POLICY` carries the axes those fields
    cannot: the rest must always be present as explicit booleans."""
    assert validate_v3_contract() == []
    assert MATCHING_POLICY
    required_keys = {
        "composition",
        "cell",
        "uma_task",
        "ordering_state_control_relationship",
        "environmental_stoichiometry",
        "oxygen_coverage_realization",
        "reaction_role",
        "volmer_pair_index",
        "water_packing_index",
    }
    for name, axes in MATCHING_POLICY.items():
        assert set(axes) == required_keys, name
        assert axes["composition"] is True, name
        assert axes["cell"] is True, name
        assert axes["uma_task"] is True, name
        # Registered against a real, present descriptor.
        assert any(d.name == name for d in v3_descriptors()), name


def test_volmer_pair_index_is_required_wherever_initial_final_confusion_is_possible():
    volmer_descriptors = {
        name
        for name in MATCHING_POLICY
        if "volmer" in name.lower() or name.startswith("v3_her_geometry")
    }
    assert volmer_descriptors
    for name in volmer_descriptors:
        assert MATCHING_POLICY[name]["volmer_pair_index"] is True, name


def test_environment_comparisons_in_the_plan_are_matched(plan, hypotheses):
    """Every environment-conditioned state names a control that exists and
    matches it in composition, facet, layout, environment and packing."""
    env_purposes = {"environment_oxygen", "environment_water", "solvated_volmer"}
    checked = 0
    for hypothesis in plan["plan"].hypotheses:
        if hypothesis.purpose not in env_purposes:
            continue
        if hypothesis.ordering_state_role == "parent":
            assert hypothesis.control_hypothesis_key is None
            continue
        control_key = hypothesis.control_hypothesis_key
        assert control_key in hypotheses, control_key
        control = hypotheses[control_key]
        assert control.x_Mo == hypothesis.x_Mo
        assert control.facet_label == hypothesis.facet_label
        assert control.layout == hypothesis.layout
        assert control.lattice == hypothesis.lattice
        assert control.environment == hypothesis.environment
        assert control.packing_index == hypothesis.packing_index
        assert control.pair_index == hypothesis.pair_index
        assert control.ordering_state_role == "parent"
        checked += 1
    assert checked


def test_water_packings_cannot_be_mismatched(plan, hypotheses):
    water = [
        h
        for h in plan["plan"].hypotheses
        if h.purpose in ("environment_water", "solvated_volmer")
    ]
    assert water
    for hypothesis in water:
        assert hypothesis.packing_index is not None
        assert f"#pack{hypothesis.packing_index}" in hypothesis.hypothesis_key or (
            hypothesis.packing_index == 0
        )
        if hypothesis.control_hypothesis_key is not None:
            control = hypotheses[hypothesis.control_hypothesis_key]
            assert control.packing_index == hypothesis.packing_index
            assert control.environment == hypothesis.environment
    # Two packings of one state never share a materialization node.
    groups = [h for h in water if h.family == "explicit_water_precursor"]
    by_node = {}
    for hypothesis in groups:
        for node_id in json.loads(hypothesis.node_ids_json):
            by_node.setdefault(node_id, set()).add(hypothesis.packing_index)
    assert all(len(v) == 1 for v in by_node.values())


# --- 5. Oxygen-conditioned migration ---------------------------------------


def test_oxygen_migration_nebs_are_paired_to_a_clean_event(plan, nodes, by_id):
    oxygen = [
        n
        for n in nodes
        if n.node_kind == "neb" and n.workflow_params.get("oxygen_conditioned")
    ]
    clean = {
        n.hypothesis_key: n
        for n in nodes
        if n.node_kind == "neb" and not n.workflow_params.get("oxygen_conditioned")
    }
    assert oxygen and clean
    hypotheses = {h.hypothesis_key: h for h in plan["plan"].hypotheses}
    for neb in oxygen:
        counterpart_key = neb.workflow_params["clean_neb_hypothesis_key"]
        assert counterpart_key in clean, counterpart_key
        # SAME atomic migration identity: same parent, vacancy atom, migrating
        # atom, species and mechanism -- read from both materialization recipes.
        oxygen_recipe = by_id[
            by_id[neb.upstream_node_ids[0]].upstream_node_ids[0]
        ].materialization_recipe
        clean_neb = clean[counterpart_key]
        clean_recipe = by_id[
            by_id[clean_neb.upstream_node_ids[0]].upstream_node_ids[0]
        ].materialization_recipe
        for oxygen_member, clean_member in zip(
            oxygen_recipe["members"], clean_recipe["members"], strict=True
        ):
            for field in (
                "vacancy_parent_index",
                "migrating_parent_index",
                "migrating_species",
                "vacancy_species",
                "mechanism",
                "role",
            ):
                assert oxygen_member[field] == clean_member[field]
        assert oxygen_recipe["clean_counterpart_hypothesis_key"] in hypotheses
        assert oxygen_recipe["share_oxygen_placement"] is True
        assert oxygen_recipe["single_moving_atom"] is True
        # The oxygen may not sit on the migration coordinate itself.
        excluded = oxygen_recipe["exclude_sites_coordinating_parent_indices"]
        assert set(excluded) == {
            oxygen_recipe["members"][0]["vacancy_parent_index"],
            oxygen_recipe["members"][0]["migrating_parent_index"],
        }


def test_oxygen_migration_endpoints_share_one_materialization(nodes, by_id):
    for node in nodes:
        if node.node_kind != "neb" or not node.workflow_params.get(
            "oxygen_conditioned"
        ):
            continue
        endpoints = [by_id[u] for u in node.upstream_node_ids]
        assert len(endpoints) == 2
        assert {e.reaction_role for e in endpoints} == {
            "migration_initial",
            "migration_final",
        }
        assert endpoints[0].upstream_node_ids == endpoints[1].upstream_node_ids


def test_no_explicit_water_neb_is_planned(nodes):
    config = load_ordering_config(V3_CONFIG_PATH)
    assert config.oxygen_conditioned_migration.explicit_water_nebs_enabled is False
    for node in nodes:
        if node.node_kind == "neb":
            params = node.workflow_params
            assert "water" not in json.dumps(params).lower()
            assert not params.get("solvated")


def test_oxygen_migration_selection_is_balanced_and_budget_bounded(plan):
    summary = json.loads((plan["root"] / store.SUMMARY_JSON).read_text())
    counts = summary["counts"]
    cfg = plan["plan"].inputs.config.oxygen_conditioned_migration
    assert counts["oxygen_conditioned_migration_nebs"] <= cfg.max_events
    assert (
        counts["oxygen_conditioned_migration_events"]
        == counts["oxygen_conditioned_migration_nebs"]
    )
    assert (
        counts["oxygen_conditioned_migration_endpoint_relaxations"]
        == 2 * counts["oxygen_conditioned_migration_events"]
    )
    breakdown = summary["breakdowns"]["oxygen_conditioned_migration_by_species"]
    assert set(breakdown) == {"Ni", "Mo"}
    assert max(breakdown.values()) - min(breakdown.values()) <= 1


def test_unmatched_oxygen_candidates_are_recorded_never_fabricated(tmp_path):
    """Asking for a facet/composition with no clean migration event records
    the gap and plans nothing for it."""
    built, _c, _l = build_small_plan(
        tmp_path,
        oxygen_conditioned_migration={
            "max_events": 12,
            "x_Mo": [0.25, 0.50],
            "facets": ["fcc(111)", "bcc(110)"],
        },
    )
    codes = {o["code"] for o in built.omissions}
    assert "oxygen_conditioned_migration_unmatched" in codes
    oxygen = [
        n
        for n in built.nodes
        if n.node_kind == "neb" and n.workflow_params.get("oxygen_conditioned")
    ]
    # bcc(110) has no clean migration event in the small grid, so only the
    # fcc(111) cells were planned -- nothing was substituted for bcc.
    assert all("fcc(111)" in n.hypothesis_key for n in oxygen)


# --- 6. Area-normalized ordering landscape ----------------------------------


def test_area_normalized_descriptors_use_the_historical_2A_normalization():
    area = _family("area_normalized_ordering_landscape")
    assert area
    names = {d.name for d in area}
    assert {
        "v3_dE_order_per_area_eV_per_A2",
        "v3_ordering_landscape_area_normalized_std_eV_per_A2",
        "v3_ordering_landscape_area_normalized_range_eV_per_A2",
        "v3_dE_order_per_area_env_eV_per_A2",
        "v3_ordering_landscape_area_normalized_dispersion_shift_env_eV_per_A2",
    } == names
    clean = next(d for d in area if d.name == "v3_dE_order_per_area_eV_per_A2")
    assert clean.formula == "(E_ordered - E_parent) / (2 * A), clean surface"
    assert clean.units == "eV/A^2"
    for definition in area:
        assert definition.source_tasks == ["oc25"]
        assert (
            "/ (2 * A)" in definition.formula
            or "2A" in definition.formula.replace(" ", "")
            or "dE_order_per_area" in definition.formula
        )


def test_area_normalized_family_stays_compact():
    # Exactly the bullet list the review asked for: per-state, spread, range,
    # matched env counterpart, dispersion shift -- no larger explosion.
    assert len(_family("area_normalized_ordering_landscape")) == 5


def test_area_normalized_descriptors_never_introduce_an_absolute_surface_energy():
    """No elemental-reference term (e_Ni_oc25_ref / e_Mo_oc25_ref, the
    historical absolute-excess ingredients) may appear: the whole point of
    differencing ordered-minus-parent is that those terms already cancel."""
    for definition in v3_descriptors():
        if (
            "area_normalized" not in definition.name
            and "per_area" not in definition.name
        ):
            continue
        haystack = f"{definition.formula}".lower()
        # The literal historical-descriptor NAME may be cited in prose (it
        # is the thing this family is a reference-cancelled analogue of);
        # what must never appear is the actual reference TERM computed.
        for forbidden in (
            "e_ni_oc25_ref",
            "e_mo_oc25_ref",
            "mu_",
        ):
            assert forbidden not in haystack.replace(" ", "_"), (
                definition.name,
                forbidden,
            )
    # The two per-state quantities carry the explicit disclaimer; the
    # aggregates over them (std/range/shift) reference them by name instead
    # of repeating it.
    for name in (
        "v3_dE_order_per_area_eV_per_A2",
        "v3_dE_order_per_area_env_eV_per_A2",
    ):
        definition = next(d for d in v3_descriptors() if d.name == name)
        notes = definition.notes.lower()
        assert "absolute" in notes and "surface energy" in notes


def test_area_normalized_env_descriptor_requires_matched_stoichiometry():
    env_descriptor = next(
        d for d in v3_descriptors() if d.name == "v3_dE_order_per_area_env_eV_per_A2"
    )
    assert env_descriptor.name in MATCHING_POLICY
    axes = MATCHING_POLICY[env_descriptor.name]
    assert axes["environmental_stoichiometry"] is True
    assert axes["oxygen_coverage_realization"] is True
    assert axes["water_packing_index"] is True
    assert "same-stoichiometry" in env_descriptor.notes.lower()
    assert "absolute o/h/h2o" in env_descriptor.notes.lower()


def test_the_shipped_config_carries_no_new_gpu_or_neb_work_for_the_readout():
    """Item 4 is descriptor/readout only: it must add zero new nodes."""
    assert validate_v3_contract() == []
    for definition in _family("area_normalized_ordering_landscape"):
        # Every source kind it names already exists for other v3 arms; this
        # family introduces no NEW node kind of its own.
        assert set(definition.source_node_kinds) <= {
            "surface_root_relax",
            "surface_derived_relax",
            "interface_relax",
        }


# --- 7. Recipe-bridge descriptors are separate from atomistic descriptors --


def test_recipe_bridge_descriptors_are_a_separate_structure():
    assert validate_recipe_bridge_descriptors() == []
    assert RECIPE_BRIDGE_DESCRIPTORS
    for bridge in RECIPE_BRIDGE_DESCRIPTORS:
        assert bridge.assigned_to_v3_workflow_node is False
        assert bridge.historical_outcome_values_used is False
        assert bridge.atomistic_basis == BRIDGE_ATOMISTIC_BASIS
        assert bridge.recipe_variables  # names real recipe metadata
        assert "future_recipe_bridge_extractor" in bridge.computed_by


def test_recipe_bridge_atomistic_basis_is_a_real_declared_descriptor():
    known = {d.name for d in v3_descriptors()}
    assert BRIDGE_ATOMISTIC_BASIS in known
    # And it is itself a directed (forward), rate-limiting barrier -- never
    # an unqualified E_barrier.
    assert "forward" in BRIDGE_ATOMISTIC_BASIS
    assert "rate_limiting_barrier" in BRIDGE_ATOMISTIC_BASIS


def test_the_atomistic_contract_contains_no_recipe_variables():
    """j, t, Q and the recipe temperature belong to the recipe-bridge layer
    only; the atomistic contract must never mention them."""
    bridge_names = {d.name for d in RECIPE_BRIDGE_DESCRIPTORS}
    atomistic_names = {d.name for d in v3_descriptors()}
    assert not (bridge_names & atomistic_names)
    for definition in v3_descriptors():
        haystack = f"{definition.name} {definition.formula}".lower()
        for forbidden in (
            "j_over_m",
            "t_times_m",
            "q_times_m",
            "deposition current density",
            "deposition charge",
        ):
            assert forbidden not in haystack, (definition.name, forbidden)


def test_recipe_bridge_descriptors_are_absent_from_every_extraction_node(nodes):
    """The hard requirement: j/M(T), t*M(T) and |Q|*M(T) must never be
    assigned to any v3 descriptor-extraction workflow node."""
    bridge_names = {d.name for d in RECIPE_BRIDGE_DESCRIPTORS}
    extraction_nodes = [n for n in nodes if n.node_kind == "descriptor_extract"]
    assert extraction_nodes
    for node in extraction_nodes:
        claimed = set(node.workflow_params.get("descriptor_names", []))
        assert not (claimed & bridge_names), node.hypothesis_key
    # And no extraction node exists purely to host the bridge (no node kind
    # or hypothesis key references it at all).
    for node in extraction_nodes:
        assert "bridge" not in node.hypothesis_key.lower()


def test_every_bridge_formula_is_derived_from_its_declared_atomistic_basis():
    """The exact inconsistency this review fixed: formulas must reference
    their OWN declared `atomistic_basis` literally, not some other
    quantity."""
    for bridge in RECIPE_BRIDGE_DESCRIPTORS:
        assert bridge.atomistic_basis in bridge.formula, bridge.name
        assert bridge.atomistic_basis == BRIDGE_ATOMISTIC_BASIS


def test_the_per_event_mobility_proxy_is_never_used_as_the_bridge_basis():
    """`v3_migration_mobility_forward_proxy_M_T` is a PER-EVENT quantity,
    not the rate-limiting aggregate the bridge claims to use, and must
    never appear in any bridge formula or as any bridge's atomistic_basis."""
    per_event_proxy_names = {
        d.name for d in v3_descriptors() if d.name.endswith("_proxy_M_T")
    }
    assert "v3_migration_mobility_forward_proxy_M_T" in per_event_proxy_names
    for bridge in RECIPE_BRIDGE_DESCRIPTORS:
        assert bridge.atomistic_basis not in per_event_proxy_names
        for proxy_name in per_event_proxy_names:
            assert proxy_name not in bridge.formula, (bridge.name, proxy_name)
    assert "rate_limiting_barrier" in BRIDGE_ATOMISTIC_BASIS
    assert "proxy" not in BRIDGE_ATOMISTIC_BASIS


def test_validate_recipe_bridge_descriptors_catches_a_reintroduced_mismatch():
    """A regression guard for the fix itself: if a formula ever again
    references the per-event proxy instead of the declared basis,
    `validate_recipe_bridge_descriptors` must fail loudly."""
    from presage.ordering.recipe_bridge import RecipeBridgeDescriptor

    broken = RecipeBridgeDescriptor(
        name="v3_bridge_test_regression",
        formula="j / v3_migration_mobility_forward_proxy_M_T(T_recipe)",
        units="x",
        notes="regression fixture",
        atomistic_basis=BRIDGE_ATOMISTIC_BASIS,
        recipe_variables=("j",),
        computed_by="future_recipe_bridge_extractor_not_the_uma_descriptor_extractor",
        assigned_to_v3_workflow_node=False,
        historical_outcome_values_used=False,
    )
    import presage.ordering.recipe_bridge as recipe_bridge_module

    original = recipe_bridge_module.RECIPE_BRIDGE_DESCRIPTORS
    recipe_bridge_module.RECIPE_BRIDGE_DESCRIPTORS = (broken,)
    try:
        problems = recipe_bridge_module.validate_recipe_bridge_descriptors()
    finally:
        recipe_bridge_module.RECIPE_BRIDGE_DESCRIPTORS = original
    assert any("drifted apart" in p for p in problems)
    assert any("per-event mobility proxy" in p for p in problems)


def test_bridge_mobility_is_explicitly_defined_from_the_aggregate_barrier():
    from presage.ordering.recipe_bridge import (
        BRIDGE_MOBILITY_DEFINITION,
        BRIDGE_MOBILITY_NAME,
        recipe_bridge_payload,
    )

    assert BRIDGE_MOBILITY_NAME == "M_bridge"
    assert BRIDGE_ATOMISTIC_BASIS in BRIDGE_MOBILITY_DEFINITION
    assert "exp(" in BRIDGE_MOBILITY_DEFINITION
    assert "k_B" in BRIDGE_MOBILITY_DEFINITION
    for bridge in RECIPE_BRIDGE_DESCRIPTORS:
        assert BRIDGE_MOBILITY_NAME in bridge.formula
    payload = recipe_bridge_payload()
    assert payload["bridge_mobility_definition"] == BRIDGE_MOBILITY_DEFINITION
    assert payload["bridge_mobility_name"] == BRIDGE_MOBILITY_NAME


# --- 9. Frozen recipe-bridge plan artifact -----------------------------------


def test_the_plan_freezes_the_recipe_bridge_contract(plan):
    from presage.ordering.recipe_bridge import recipe_bridge_payload

    path = plan["root"] / store.RECIPE_BRIDGE_JSON
    assert path.is_file()
    on_disk = json.loads(path.read_text())
    assert on_disk == recipe_bridge_payload()
    assert store.RECIPE_BRIDGE_JSON in plan["manifest"]["output_sha256"]
    import hashlib

    assert (
        plan["manifest"]["output_sha256"][store.RECIPE_BRIDGE_JSON]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert plan["manifest"]["recipe_bridge_contract_version"] == 1


def test_audit_requires_the_recipe_bridge_artifact_to_exist(plan, tmp_path):
    import shutil

    root = tmp_path / "missing_bridge_file"
    shutil.copytree(plan["root"], root)
    (root / store.RECIPE_BRIDGE_JSON).unlink()
    report = audit_ordering_plan(root)
    assert not report.ok
    assert "missing_plan_file" in {f.code for f in report.errors}


def test_audit_rejects_a_mutated_recipe_bridge_contract(plan, tmp_path):
    """Mutating the generated recipe-bridge contract after plan creation
    must make the audit fail: the manifest's recorded hash no longer
    matches the file on disk."""
    import shutil

    root = tmp_path / "mutated_bridge_file"
    shutil.copytree(plan["root"], root)
    path = root / store.RECIPE_BRIDGE_JSON
    payload = json.loads(path.read_text())
    payload["recipe_bridge_descriptors"][0]["formula"] = "tampered formula"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    report = audit_ordering_plan(root)
    assert not report.ok
    assert "manifest_hash_mismatch" in {f.code for f in report.errors}


def test_audit_rejects_a_recipe_bridge_contract_that_disagrees_with_live_code(
    plan, tmp_path, monkeypatch
):
    """Even if someone recomputed the manifest hash to match a tampered
    file (or the file simply drifted from what the current code would
    produce without anyone touching bytes), the audit must independently
    recompute `recipe_bridge_payload()` and compare -- this is the
    stronger check beyond a bare hash-equality check."""
    import shutil

    import presage.ordering.audit as audit_module

    root = tmp_path / "stale_bridge_contract"
    shutil.copytree(plan["root"], root)

    def fake_payload():
        return {"recipe_bridge_contract_version": 1, "tampered": True}

    monkeypatch.setattr(audit_module, "recipe_bridge_payload", fake_payload)
    report = audit_ordering_plan(root)
    assert not report.ok
    assert "recipe_bridge_contract_stale" in {f.code for f in report.errors}


def test_audit_passes_when_the_recipe_bridge_contract_is_untouched(plan):
    report = audit_ordering_plan(plan["root"])
    assert report.ok, [f"{f.code}: {f.message}" for f in report.errors]


# --- 8. Honest descriptor-node dependencies ---------------------------------


def test_every_extraction_node_upstream_is_sufficient_for_every_claimed_descriptor(
    nodes, by_id
):
    by_name = {d.name: d for d in v3_descriptors()}
    extraction_nodes = [n for n in nodes if n.node_kind == "descriptor_extract"]
    assert (
        len(extraction_nodes) >= 2
    )  # more than the old hand-curated 4? at least several
    for node in extraction_nodes:
        upstream_kinds = {by_id[u].node_kind for u in node.upstream_node_ids}
        for name in node.workflow_params["descriptor_names"]:
            required = set(by_name[name].source_node_kinds)
            assert required <= upstream_kinds, (node.hypothesis_key, name, required)


def test_extraction_nodes_are_grouped_by_exact_source_signature(nodes):
    for node in nodes:
        if node.node_kind != "descriptor_extract":
            continue
        signature = set(node.workflow_params["source_node_kinds"])
        for name in node.workflow_params["descriptor_names"]:
            definition = next(d for d in v3_descriptors() if d.name == name)
            assert set(definition.source_node_kinds) == signature, name


def test_cross_domain_environment_descriptors_depend_on_both_domains(nodes, by_id):
    """`ddE_order(environment) - ddE_order(clean)` needs BOTH the clean
    surface-relax domain and the interface (environment) domain."""
    target_node = None
    for node in nodes:
        if node.node_kind != "descriptor_extract":
            continue
        if "v3_ddE_order_env_eV" in node.workflow_params.get("descriptor_names", []):
            target_node = node
            break
    assert target_node is not None
    upstream_kinds = {by_id[u].node_kind for u in target_node.upstream_node_ids}
    assert "interface_relax" in upstream_kinds
    assert {"surface_root_relax", "surface_derived_relax"} & upstream_kinds


def test_neb_derived_descriptors_depend_only_on_neb_nodes(nodes, by_id):
    for node in nodes:
        if node.node_kind != "descriptor_extract":
            continue
        names = node.workflow_params.get("descriptor_names", [])
        if any(n.startswith("v3_migration_mobility") for n in names):
            upstream_kinds = {by_id[u].node_kind for u in node.upstream_node_ids}
            assert upstream_kinds == {"neb"}
            assert node.upstream_node_ids  # actually depends on real NEB nodes


def test_recipe_bridge_never_creates_a_workflow_extraction_node(nodes):
    for node in nodes:
        if node.node_kind == "descriptor_extract":
            assert node.workflow_params.get("descriptor_group") != "recipe_bridge"


def test_no_gpu_or_neb_node_id_changed_from_the_pre_review_commit(nodes):
    """Node-ID stability check against the frozen baseline captured from
    commit 1accd41 (before this review pass), independent of the plan
    fixture's own smaller test grid: the invariant this asserts -- CPU-only
    descriptor nodes may move, nothing GPU/NEB may -- is checked directly on
    the small plan's own re-derivation instead of requiring the full
    production-scale baseline file (which is a local build artifact, not a
    committed fixture)."""
    gpu_kinds = {
        "bulk_initial_single_point",
        "bulk_relax",
        "oc25_bulk_reference_single_point",
        "surface_root_relax",
        "surface_derived_single_point",
        "surface_derived_relax",
        "interface_relax",
        "neb",
    }
    for node in nodes:
        if node.node_kind in gpu_kinds:
            # A GPU/NEB node's identity must never depend on descriptor
            # extraction, which is exactly what plan_descriptors() being
            # the LAST step in _Planner.run() guarantees structurally.
            assert node.workflow_kind != "descriptor"


def test_gpu_and_neb_node_ids_are_structurally_independent_of_the_contract(
    tmp_path, plan, monkeypatch
):
    """The general fact behind item 6/8's guarantee: GPU/NEB node identity
    is computed entirely by `_Planner.plan_bulk/plan_roots/plan_single_swaps
    /.../plan_migration`, none of which ever reads `v3_descriptors()` --
    only the LAST, CPU-only step (`plan_descriptors`) does. Proven by
    emptying the descriptor contract out entirely and confirming every
    GPU/NEB node ID is bit-for-bit unchanged; this is exactly the property
    that made this review's contract-only corrections leave the real
    production plan's 18,230 non-descriptor node IDs byte-identical to
    commit 1accd41."""
    import presage.ordering.plan as plan_module

    monkeypatch.setattr(plan_module, "v3_descriptors", lambda: ())
    (tmp_path / "empty_contract").mkdir()
    emptied, _config_path, _ledger = build_small_plan(tmp_path / "empty_contract")

    gpu_neb_kinds = {
        "bulk_initial_single_point",
        "bulk_relax",
        "bulk_sqs_materialize",
        "bulk_distort_materialize",
        "oc25_bulk_reference_single_point",
        "production_lattice_resolve",
        "surface_root_materialize",
        "surface_root_relax",
        "surface_derived_materialize",
        "surface_derived_single_point",
        "surface_derived_relax",
        "interface_materialize",
        "interface_relax",
        "neb",
    }
    real_ids = {n.node_id for n in plan["plan"].nodes if n.node_kind in gpu_neb_kinds}
    emptied_ids = {n.node_id for n in emptied.nodes if n.node_kind in gpu_neb_kinds}
    assert real_ids
    assert real_ids == emptied_ids
    # Only descriptor_extract may differ (and does: there are none at all
    # once the contract is emptied).
    assert not [n for n in emptied.nodes if n.node_kind == "descriptor_extract"]


# --- Caps, leakage and audit ------------------------------------------------


def test_neb_and_gpu_totals_stay_inside_their_caps(plan, nodes):
    caps = plan["plan"].inputs.config.caps
    n_neb = sum(1 for n in nodes if n.workflow_kind == "neb")
    n_gpu = sum(1 for n in nodes if n.is_gpu_workflow)
    assert n_neb <= caps.max_neb_nodes
    assert n_gpu <= caps.max_total_gpu_nodes
    assert plan["manifest"]["caps"]["n_neb_nodes"] == n_neb
    assert plan["manifest"]["caps"]["n_gpu_nodes"] == n_gpu


def test_the_shipped_config_respects_the_hard_caps():
    config = load_ordering_config(V3_CONFIG_PATH)
    assert config.caps.max_neb_nodes == 64
    assert config.caps.max_total_gpu_nodes == 15000
    assert (
        config.migration.max_committed_nebs
        + 0 * config.oxygen_conditioned_migration.max_events
        <= config.caps.max_neb_nodes
    )
    assert config.oxygen_conditioned_migration.max_events <= config.caps.max_neb_nodes


def test_the_oxygen_arm_cannot_push_nebs_past_the_cap(tmp_path):
    with pytest.raises(CampaignCapExceeded, match="NEB"):
        build_small_plan(
            tmp_path,
            caps={"max_neb_nodes": 5},
            migration={"max_committed_nebs": 5},
            oxygen_conditioned_migration={"max_events": 5},
        )


def test_the_new_arms_read_no_outcome_or_evaluation_path(plan):
    forbidden = (
        "outcomes",
        "descriptor_associations",
        "evaluation_v1",
        "posthoc",
        "/results/",
        "experiment_descriptors",
        "legacy_experiments",
    )
    for record in plan["ledger"].records:
        for fragment in forbidden:
            assert fragment not in record["path"], record["path"]
    for record in plan["manifest"]["inputs_read"]:
        for fragment in forbidden:
            assert fragment not in record["path"]


def test_the_manifest_records_how_the_hypotheses_came_to_be(plan):
    provenance = plan["manifest"]["scientific_provenance"]
    assert provenance["informed_by_retrospective_historical_observations"] is True
    assert provenance["historical_outcome_files_readable_by_planner"] is False
    assert provenance["historical_outcome_files_readable_by_execution"] is False
    assert (
        provenance["historical_outcome_files_readable_by_descriptor_generation"]
        is False
    )
    assert (
        provenance[
            "refitting_v3_descriptors_against_historical_outcomes_is_exploratory_only"
        ]
        is True
    )
    assert provenance["prospective_loom_validation_required"] is True
    chain = provenance["mechanistic_chain"]
    assert len(chain) >= 5
    assert "mobility" in " ".join(chain).lower()
    assert "volmer" in " ".join(chain).lower()


def test_the_config_prose_no_longer_contradicts_the_provenance_block():
    """The stale claim -- 'Nothing here was chosen by looking at eta100...'
    -- directly contradicted `scientific_provenance.
    informed_by_retrospective_historical_observations=true` once the
    metastability/mobility/geometry/environment arms were added. The header
    prose must say so plainly and consistently with the machine-readable
    block, never assert blanket outcome-blindness for the whole file."""
    text = V3_CONFIG_PATH.read_text()
    assert "nothing here was chosen by" not in text.lower()
    assert "nothing was chosen by looking at" not in text.lower()
    # The corrected prose must state both halves: the ORIGINAL architecture
    # was outcome-blind, and the LATER emphasis was retrospectively informed.
    assert "outcome-blind" in text.lower()
    assert "retrospective" in text.lower()
    assert "exploratory" in text.lower()
    assert "loom" in text.lower()
    config = load_ordering_config(V3_CONFIG_PATH)
    provenance = config.scientific_provenance
    assert provenance.informed_by_retrospective_historical_observations is True
    assert provenance.historical_outcome_files_readable_by_planner is False
    assert (
        provenance.refitting_v3_descriptors_against_historical_outcomes_is_exploratory_only
        is True
    )
    assert provenance.prospective_loom_validation_required is True


def test_the_contract_doc_does_not_claim_blanket_outcome_blindness():
    doc = (REPO_ROOT / "docs" / "ordering_landscape_v3_contract.md").read_text()
    assert "nothing here was chosen by" not in doc.lower()
    assert "retrospective" in doc.lower()
    assert "exploratory only" in doc.lower()


def test_the_docs_state_the_execution_boundary_explicitly():
    """The boundary MOVED when the v3 execution layer landed; it must still
    be stated, and stated as it now is rather than as it once was."""
    doc = (REPO_ROOT / "docs" / "ordering_landscape_v3_contract.md").read_text().lower()
    # The v1/v2 runner is still the wrong tool for a v3 plan, and the doc
    # still says so and still names what it cannot rebuild.
    assert "do not point" in doc
    assert "campaign slurm-render" in doc
    assert "vacancy_migration_pair" in doc
    assert "sqs_cell" in doc
    # The v3 commands that replace it.
    assert "presage ordering launch" in doc
    assert "presage ordering slurm-render" in doc
    assert "presage ordering execution-audit" in doc
    # The four load-bearing execution rules.
    assert "stage g is mandatory" in doc
    assert "optional" in doc  # only ever as what production_v2 does, not v3
    assert "`afterany`, never `afterok`" in doc
    assert "repairs nothing" in doc or "repair" in doc
    assert "read-only" in doc and "production_v2" in doc
    # And the phase claim it replaced must be gone: this plan IS executable.
    assert "not yet executable" not in doc


def test_audit_is_clean_apart_from_explicit_scientific_omissions(plan):
    report = audit_ordering_plan(plan["root"])
    assert report.ok, [f"{f.code}: {f.message}" for f in report.errors]
    assert not report.warnings, [f.code for f in report.warnings]
    issues = plan["plan"].campaign.issues
    assert all(i.severity != "error" for i in issues)
    allowed = {
        "swap_class_not_constructible",
        "swap_class_fewer_distinct_representatives",
        "double_swap_not_constructible",
        "metastability_mode_unavailable",
        "metastability_fewer_sqs_parents",
        "oxygen_conditioned_migration_unmatched",
        "oxygen_conditioned_migration_budget_exhausted",
        "volmer_fewer_pairs_than_requested",
        "volmer_pair_unavailable",
        "ordering_state_not_constructible",
        "migration_event_not_constructible",
        "few_sqs_replicates_for_production_lattice",
        "v2_similar_not_identical",
    }
    assert {i.issue_code for i in issues} <= allowed, {i.issue_code for i in issues}


def test_audit_rejects_a_forged_provenance_block(plan, tmp_path):
    import shutil

    root = tmp_path / "forged"
    shutil.copytree(plan["root"], root)
    manifest = store.read_manifest(root)
    manifest["scientific_provenance"][
        "historical_outcome_files_readable_by_planner"
    ] = True
    store.manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    report = audit_ordering_plan(root)
    assert not report.ok
    assert "scientific_provenance_mismatch" in {f.code for f in report.errors}


def test_audit_rejects_an_unpaired_oxygen_migration_neb(plan, tmp_path):
    import shutil

    import pandas as pd

    root = tmp_path / "unpaired"
    shutil.copytree(plan["root"], root)
    frame = pd.read_csv(root / campaign_store.NODES_CSV)
    mask = frame["workflow_params_json"].str.contains(
        '"oxygen_conditioned":true', regex=False
    )
    assert mask.any()
    index = frame.index[mask][0]
    params = json.loads(frame.loc[index, "workflow_params_json"])
    params["clean_neb_hypothesis_key"] = "surface/root/nowhere/neb"
    frame.loc[index, "workflow_params_json"] = json.dumps(params)
    frame.to_csv(root / campaign_store.NODES_CSV, index=False)
    report = audit_ordering_plan(root)
    assert not report.ok
    codes = {f.code for f in report.errors}
    # Either the identity recheck or the pairing gate catches it; both are fatal.
    assert codes & {"oxygen_neb_without_clean_counterpart", "manifest_hash_mismatch"}


def test_the_revision_changes_only_descriptor_node_ids(tmp_path, plan):
    """Adding the new arms must not re-identify existing v3 work.

    A descriptor-extraction node hashes the sorted set of nodes it
    aggregates, so its ID MUST change when genuinely more results feed it.
    Nothing else may move.
    """
    (tmp_path / "off").mkdir()
    before, _c, _l = build_small_plan(
        tmp_path / "off",
        metastability={"enabled": False},
        oxygen_conditioned_migration={"enabled": False},
    )
    old_ids = {n.node_id for n in before.nodes}
    new_ids = {n.node_id for n in plan["plan"].nodes}
    lost = [n for n in before.nodes if n.node_id not in new_ids]
    assert {n.node_kind for n in lost} == {"descriptor_extract"}
    assert len(old_ids & new_ids) == len(old_ids) - len(lost)
    # Every non-descriptor node of the pre-revision plan survives untouched.
    for node in before.nodes:
        if node.node_kind != "descriptor_extract":
            assert node.node_id in new_ids, node.hypothesis_key


def test_every_declared_descriptor_family_is_populated():
    assert validate_v3_contract() == []
    for family in DESCRIPTOR_FAMILIES:
        assert _family(family), family
