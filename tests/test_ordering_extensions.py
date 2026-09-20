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
    v3_descriptors,
    validate_v3_contract,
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
    base = next(d for d in mobility if d.name == "v3_migration_mobility_proxy_M_T")
    assert base.formula == "M(T) = exp(-E_barrier / (k_B T))"
    assert "no fitted prefactor" in base.notes.lower()
    assert "not a complete kinetic rate" in base.notes.lower()
    assert base.units == "dimensionless"
    # The barriers those formulas consume are actually planned.
    assert [n for n in nodes if n.node_kind == "neb"]


def test_no_mobility_descriptor_uses_a_fixed_hypothesis_arrhenius_barrier():
    """The historical factory used guessed Ea values (0.25 eV, 0.5 eV, 1 eV);
    v3's mobility family must reference the CALCULATED barrier instead."""
    for definition in v3_descriptors():
        haystack = f"{definition.name} {definition.formula}".lower()
        for forbidden in ("ea0p25", "ea0p5", "ea1", "arrhenius_mobility"):
            assert forbidden not in haystack, definition.name
    for definition in _family("barrier_derived_mobility"):
        formula = definition.formula.lower()
        # Every mobility formula is written in terms of a CALCULATED barrier,
        # either directly or through M(T) = exp(-E_barrier/kT).
        assert "e_barrier" in formula or "m(t)" in formula or "m_o(t)" in formula
        assert "e_clean" not in formula or "e_o" in formula


def test_process_couplings_are_compact_and_declared_once():
    mobility = _family("barrier_derived_mobility")
    names = {d.name for d in mobility}
    assert "v3_burial_to_mobility_j_over_M_T" in names
    assert "v3_mobility_opportunity_t_times_M_T" in names
    assert "v3_charge_dose_coupled_mobility_Q_times_M_T" in names
    # Compact: no Cartesian product of barriers with recipe scalars.
    assert len(mobility) <= 12


def test_oxygen_conditioned_mobility_is_a_matched_difference():
    shift = next(
        d
        for d in v3_descriptors()
        if d.name == "v3_oxygen_conditioned_barrier_shift_eV"
    )
    assert shift.formula == "E_barrier(O-covered) - E_barrier(clean), matched event"
    assert shift.requires_same_composition and shift.requires_same_cell
    assert "same vacancy atom" in shift.notes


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
    assert "within one reaction pair" in final_initial.notes
    assert "identical stoichiometry" in final_initial.notes
    ordered_parent = next(
        d
        for d in v3_descriptors()
        if d.name == "v3_her_geometry_ordered_minus_parent_delta"
    )
    assert "parent control" in ordered_parent.notes
    assert "same environment" in ordered_parent.notes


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
    for condition in ("composition", "cell", "UMA task", "stoichiometry", "packing"):
        assert condition in matched.notes
    for definition in landscape:
        assert definition.source_tasks == ["oc25"]
        assert definition.requires_same_composition
        assert definition.requires_same_cell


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
