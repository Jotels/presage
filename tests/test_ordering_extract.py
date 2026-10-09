"""The v3 descriptor extractor against a real, executed small campaign.

The energies come from a chemically aware FAKE potential, so no value here
is physics. What is being tested is the bookkeeping that makes the real
numbers trustworthy: that every computable declaration has an
implementation, that the frozen matching policy is applied rather than
described, that barriers come from the calculated path, that area
normalization is exactly `(E_ordered - E_parent) / (2A)`, and that a
missing or unmatched input becomes a visible row instead of a value.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from presage.ordering.extract import (
    DESCRIPTORS_DIRNAME,
    OWNED_BY_GROUP,
    BOLTZMANN_eV_per_K,
    Emitter,
    MatchContext,
    Refused,
    Unavailable,
    V3ExtractionError,
    V3Index,
    _axis_problem,
    boltzmann_weights,
    effective_state_count,
    extract_v3_descriptors,
    implemented_descriptors,
    in_plane_area_A2,
    plan_declared_groups,
    reactive_triad,
    validate_coverage,
    validate_group_assignment,
)
from presage.ordering.extract import (
    HER_GEOMETRY_COMPONENTS as HER_GEOMETRY_COMPONENT_NAMES,
)


@pytest.fixture(scope="module")
def descriptors(executed_ordering_v3):
    root = executed_ordering_v3["results_root"] / DESCRIPTORS_DIRNAME
    return pd.read_csv(root / "descriptors.csv")


@pytest.fixture(scope="module")
def extraction_manifest(executed_ordering_v3):
    root = executed_ordering_v3["results_root"] / DESCRIPTORS_DIRNAME
    return json.loads((root / "extraction_manifest.json").read_text())


@pytest.fixture(scope="module")
def index(executed_ordering_v3):
    return V3Index(
        plan_root=executed_ordering_v3["plan_root"],
        results_root=executed_ordering_v3["results_root"],
    )


# --- Scaling / lazy result loading -----------------------------------------


def test_index_does_not_open_every_result_marker_during_construction(
    tmp_path, monkeypatch
):
    """Large descriptor groups must not pay one filesystem open per plan node."""

    from presage.campaign.nodes import build_node
    from presage.ordering import extract as module
    from presage.ordering import store as ordering_store

    node = build_node(
        hypothesis_key="descriptors/unit",
        stage="F",
        node_kind="descriptor_extract",
        workflow_kind="descriptor",
        workflow_params={"descriptor_group": "unit", "descriptor_names": []},
    )
    plan_root = tmp_path / "plan"
    results_root = tmp_path / "results"
    plan_root.mkdir()
    results_root.mkdir()
    (plan_root / ordering_store.CONTRACT_JSON).write_text("{}")

    monkeypatch.setattr(module.campaign_store, "read_nodes", lambda root: [node])
    monkeypatch.setattr(module, "_read_hypotheses", lambda root: {})

    calls: list[str] = []

    def counted(root, node_id):
        calls.append(str(node_id))
        return None

    monkeypatch.setattr(module, "read_node_result", counted)

    lazy = V3Index(plan_root=plan_root, results_root=results_root)
    assert calls == []

    first = lazy.by_id[node.node_id]
    assert first.result is None
    assert calls == [node.node_id]

    # The first access is cached: repeated descriptor use does not hit disk.
    assert first.result is None
    assert calls == [node.node_id]


# --- Coverage --------------------------------------------------------------


def test_every_computable_declaration_has_an_implementation(index):
    declared = {
        str(d["name"])
        for d in index.contract["descriptors"]
        if str(d.get("availability", "computed")) == "computed"
    }
    assert len(declared) == 105
    assert implemented_descriptors() == declared
    validate_coverage(index)


def test_the_two_undefined_declarations_are_never_claimed_as_computed(
    index, descriptors
):
    undefined = {
        str(d["name"])
        for d in index.contract["descriptors"]
        if str(d.get("availability")) == "undefined_without_reference"
    }
    assert len(undefined) == 2
    assert not (undefined & implemented_descriptors())
    rows = descriptors[descriptors.contract_descriptor_name.isin(undefined)]
    assert len(rows) == 2
    assert set(rows.status) == {"unavailable"}
    assert all(isinstance(r, str) and r for r in rows.reason)


def test_an_unimplemented_declaration_stops_the_extraction_loudly(index, monkeypatch):
    from presage.ordering import extract as module

    shrunk = dict(OWNED_BY_GROUP)
    shrunk["surface_derived_relax"] = ()
    monkeypatch.setattr(module, "OWNED_BY_GROUP", shrunk)
    with pytest.raises(V3ExtractionError, match="no implementation"):
        validate_coverage(index)


def test_an_invented_descriptor_stops_the_extraction_loudly(index, monkeypatch):
    from presage.ordering import extract as module

    inflated = dict(OWNED_BY_GROUP)
    inflated["surface_derived_relax"] = (
        *OWNED_BY_GROUP["surface_derived_relax"],
        "v3_a_descriptor_nobody_declared",
    )
    monkeypatch.setattr(module, "OWNED_BY_GROUP", inflated)
    with pytest.raises(V3ExtractionError, match="does not declare"):
        validate_coverage(index)


def test_the_groups_match_the_plans_own_stage_f_nodes(index):
    declared = plan_declared_groups(index)
    assert len(declared) == 7
    assert set(declared) == set(OWNED_BY_GROUP)
    for group, names in declared.items():
        assert set(names) == set(OWNED_BY_GROUP[group])
    validate_group_assignment(index)
    assert sum(len(v) for v in declared.values()) == 105


# The frozen mobility spread formula, log10(max M) - log10(min M), is
# mathematically defined at n=1 (max == min -> 0.0 decades). A campaign
# that plans exactly one migration event per matched
# (facet, composition, species, mechanism, environment) group -- which this
# one, and the frozen 18,237-node plan, both do -- therefore still COMPUTES
# a spread for every group: 0.0 decades for a singleton, non-zero when a
# group genuinely holds two or more matched events. Widening the grouping
# to manufacture a second event would mean averaging a Ni hop with a Mo
# hop, which the contract forbids; the frozen formula needs no such thing.


def test_every_computable_descriptor_is_attempted_and_produces_rows(descriptors, index):
    computable = {
        str(d["name"])
        for d in index.contract["descriptors"]
        if str(d.get("availability", "computed")) == "computed"
    }
    attempted = set(descriptors.contract_descriptor_name)
    assert computable - attempted == set(), sorted(computable - attempted)

    computed = set(
        descriptors[descriptors.status == "computed"].contract_descriptor_name
    )
    assert computable - computed == set(), sorted(computable - computed)


def test_a_singleton_matched_group_computes_a_zero_decade_spread(descriptors):
    """n=1 is not a reason to withhold the descriptor: the formula gives 0.0."""
    spread = descriptors[
        descriptors.contract_descriptor_name.isin(
            (
                "v3_migration_mobility_forward_spread_T",
                "v3_migration_mobility_reverse_spread_T",
            )
        )
    ]
    assert not spread.empty
    assert set(spread.status) == {"computed"}
    singleton = spread[
        spread.extra_json.apply(lambda e: json.loads(e)["n_events"] == 1)
    ]
    assert not singleton.empty
    # `Series == pytest.approx(scalar)` does not broadcast reliably through
    # pandas' own `__eq__`; compare the underlying numpy array instead.
    assert np.allclose(singleton.value.to_numpy(dtype=float), 0.0, atol=1e-12)
    assert singleton.extra_json.apply(lambda e: json.loads(e)["singleton_group"]).all()


def test_this_campaign_plans_one_event_per_matched_migration_group(index):
    """Confirms the grouping stays physically correct, from the other side.

    If a group ever held two events, its spread would stop being exactly
    0.0 -- which is tested directly, against a synthetic two-event group,
    below.
    """
    from presage.ordering.extract import V3FullExtractor

    extractor = V3FullExtractor(
        index=index,
        emitter=Emitter(index),
        surface_config=None,
        coordination_cutoff_factor=1.2,
    )
    sizes: dict[tuple[str, ...], int] = {}
    for migration in extractor.migration_groups():
        key = extractor.migration_group(migration).parts
        sizes[key] = sizes.get(key, 0) + 1
    assert sizes
    assert set(sizes.values()) == {1}, {k: v for k, v in sizes.items() if v > 1}
    # The old, too-coarse key really would have pooled them.
    coarse: dict[tuple[Any, ...], int] = {}
    for migration in extractor.migration_groups():
        key = (
            migration.facet_label,
            migration.x_Mo,
            migration.environment or "clean",
        )
        coarse[key] = coarse.get(key, 0) + 1
    assert max(coarse.values()) > 1


def test_the_extraction_manifest_records_what_it_is_and_is_not(extraction_manifest):
    assert extraction_manifest["n_contract_descriptors_declared"] == 107
    assert extraction_manifest["n_contract_descriptors_implemented"] == 105
    assert extraction_manifest["cross_task_energy_differences_allowed"] is False
    assert extraction_manifest["outcome_files_read"] is False
    assert extraction_manifest["recipe_bridge_values_computed"] is False
    assert extraction_manifest["barrier_source"] == "calculated_neb_path_image_energies"
    assert (
        extraction_manifest["area_normalization"]
        == "(E_ordered - E_parent) / (2 * in-plane cell area)"
    )
    assert len(extraction_manifest["groups_extracted"]) == 7
    assert extraction_manifest["plan_manifest_sha256"]


# --- Never cross tasks -----------------------------------------------------


def test_no_descriptor_row_mixes_omat_and_oc25(descriptors, index):
    bulk = descriptors[
        descriptors.descriptor_group == "bulk_initial_single_point+bulk_relax"
    ]
    assert set(bulk[bulk.task.notna()].task) <= {"omat"}
    surface = descriptors[
        descriptors.descriptor_group != "bulk_initial_single_point+bulk_relax"
    ]
    assert set(surface[surface.task.notna()].task) <= {"oc25"}


# --- The matching policy, applied ------------------------------------------


def test_the_matching_policy_comes_from_the_plans_own_contract(index):
    assert index.matching_policy
    for name, axes in index.matching_policy.items():
        assert name in implemented_descriptors()
        assert axes["composition"] and axes["cell"] and axes["uma_task"]


def test_matched_rows_record_the_policy_they_were_checked_against(descriptors, index):
    policed = descriptors[
        descriptors.contract_descriptor_name.isin(index.matching_policy)
    ]
    assert not policed.empty
    assert policed.matching_policy_json.notna().all()
    for name, payload in (
        policed[["contract_descriptor_name", "matching_policy_json"]]
        .drop_duplicates()
        .itertuples(index=False)
    ):
        assert json.loads(payload) == index.matching_policy[name]


def test_each_matching_axis_actually_refuses_when_it_is_violated():
    a = MatchContext("a", None, "oc25")
    b = MatchContext("b", None, "omat")
    assert _axis_problem("uma_task", a, b)
    assert _axis_problem("uma_task", a, MatchContext("b", None, "oc25")) is None

    ordered = MatchContext(
        "state",
        None,
        "oc25",
        control_hypothesis_key="parent",
        ordering_state_role="mo_enriched",
    )
    parent = MatchContext("parent", None, "oc25", ordering_state_role="parent")
    assert _axis_problem("ordering_state_control_relationship", ordered, parent) is None
    other = MatchContext("somebody_else", None, "oc25", ordering_state_role="parent")
    assert _axis_problem("ordering_state_control_relationship", ordered, other)
    # A control that is itself an ordering state is refused.
    not_a_control = MatchContext(
        "parent", None, "oc25", ordering_state_role="mo_depleted"
    )
    assert _axis_problem("ordering_state_control_relationship", ordered, not_a_control)

    assert _axis_problem(
        "volmer_pair_index",
        MatchContext("a", None, "oc25", volmer_pair_index=0),
        MatchContext("b", None, "oc25", volmer_pair_index=1),
    )
    assert _axis_problem(
        "water_packing_index",
        MatchContext("a", None, "oc25", water_packing_index=0),
        MatchContext("b", None, "oc25", water_packing_index=1),
    )
    assert _axis_problem(
        "oxygen_coverage_realization",
        MatchContext("a", None, "oc25", environment="O_low"),
        MatchContext("b", None, "oc25", environment="O_high"),
    )
    assert _axis_problem(
        "reaction_role",
        MatchContext("a", None, "oc25", reaction_role="volmer_initial"),
        MatchContext("b", None, "oc25", reaction_role="volmer_final"),
    )


def test_an_unenforceable_axis_is_a_hard_error_not_a_pass():
    with pytest.raises(V3ExtractionError, match="cannot enforce"):
        _axis_problem(
            "an_axis_from_the_future",
            MatchContext("a", None, "oc25"),
            MatchContext("b", None, "oc25"),
        )


def test_an_unmatched_environment_comparison_is_refused_not_approximated(index):
    from ase import Atoms

    emitter = Emitter(index)
    name = next(iter(index.matching_policy))
    cell = np.eye(3) * 10
    left = MatchContext(
        "ordered",
        Atoms("NiMoO", positions=[[0, 0, 0], [2, 0, 0], [1, 1, 3]], cell=cell),
        "oc25",
        control_hypothesis_key="parent",
        ordering_state_role="mo_enriched",
    )
    right = MatchContext(
        "parent",
        Atoms("NiMo", positions=[[0, 0, 0], [2, 0, 0]], cell=cell),
        "oc25",
        ordering_state_role="parent",
    )
    with pytest.raises(Refused, match="matching policy"):
        emitter.enforce(name, left, right)


def test_a_descriptor_without_a_policy_entry_falls_back_to_its_declaration(index):
    """The OMat penalty is defined BETWEEN cells; a same-cell default would
    refuse the only comparison that family exists to make."""
    emitter = Emitter(index)
    name = "v3_E_distortion_penalty_eV_per_atom"
    assert name not in index.matching_policy
    definition = emitter.definition(name)
    assert definition["requires_same_composition"] is True
    assert definition.get("requires_same_cell") in (False, None)


def test_the_distortion_penalty_is_computed_across_differing_cells(descriptors):
    rows = descriptors[
        descriptors.contract_descriptor_name == "v3_E_distortion_penalty_eV_per_atom"
    ]
    assert not rows.empty
    assert (rows.status == "computed").all()


# --- Barriers come from the calculated path --------------------------------


def test_barriers_are_read_off_the_bands_own_image_energies(
    executed_ordering_v3, descriptors, index
):
    from presage.campaign.status import read_node_result

    forward = descriptors[
        descriptors.contract_descriptor_name
        == "v3_vacancy_migration_forward_barrier_eV"
    ]
    reverse = descriptors[
        descriptors.contract_descriptor_name
        == "v3_vacancy_migration_reverse_barrier_eV"
    ]
    assert len(forward) == len(reverse) >= 4
    for row in forward.itertuples():
        node = index.neb(row.hypothesis_key)
        result = read_node_result(
            executed_ordering_v3["results_root"], node.node.node_id
        )
        energies = json.loads(result.diagnostics_json)["image_energies_eV"]
        assert row.value == pytest.approx(max(energies) - energies[0])
        extra = json.loads(row.extra_json)
        assert extra["barrier_source"] == "calculated_neb_path"
        assert extra["n_images"] == len(energies)
    for row in reverse.itertuples():
        node = index.neb(row.hypothesis_key)
        result = read_node_result(
            executed_ordering_v3["results_root"], node.node.node_id
        )
        energies = json.loads(result.diagnostics_json)["image_energies_eV"]
        assert row.value == pytest.approx(max(energies) - energies[-1])


def test_a_barrier_that_disagrees_with_the_recorded_one_is_refused(index, monkeypatch):
    from presage.ordering.extract import V3FullExtractor

    extractor = V3FullExtractor(
        index=index,
        emitter=Emitter(index),
        surface_config=None,
        coordination_cutoff_factor=1.2,
    )
    rec = next(r for r in index.by_id.values() if r.node.node_kind == "neb")
    payload = json.loads(rec.result.diagnostics_json)
    payload["forward_barrier_eV"] = float(payload["forward_barrier_eV"]) + 1.0
    tampered = rec.result.model_copy(update={"diagnostics_json": json.dumps(payload)})
    from presage.ordering.extract import Rec

    with pytest.raises(Refused, match="disagrees with the value"):
        extractor.path_barriers(Rec(rec.node, tampered))


def test_mobility_is_the_arrhenius_factor_of_its_own_barrier(descriptors):
    barriers = descriptors[
        (
            descriptors.contract_descriptor_name
            == "v3_vacancy_migration_forward_barrier_eV"
        )
        & (descriptors.status == "computed")
    ].set_index("hypothesis_key")["value"]
    mobility = descriptors[
        (
            descriptors.contract_descriptor_name
            == "v3_migration_mobility_forward_proxy_M_T"
        )
        & (descriptors.status == "computed")
    ]
    assert not mobility.empty
    for row in mobility.itertuples():
        expected = np.exp(
            -barriers[row.hypothesis_key] / (BOLTZMANN_eV_per_K * row.temperature_K)
        )
        assert row.value == pytest.approx(expected)


def test_the_oxygen_conditioned_shift_is_matched_to_its_clean_counterpart(
    descriptors, index
):
    rows = descriptors[
        descriptors.contract_descriptor_name
        == "v3_oxygen_conditioned_barrier_shift_forward_eV"
    ]
    assert not rows.empty
    for row in rows[rows.status == "computed"].itertuples():
        hypothesis = index.hypotheses[row.hypothesis_key]
        assert hypothesis.family == "oxygen_conditioned_migration"
        assert row.reference_hypothesis_key == hypothesis.control_hypothesis_key
        assert json.loads(row.extra_json)["direction"] == "forward"


# --- Area normalization ----------------------------------------------------


def test_area_normalization_is_exactly_the_ordering_energy_over_two_areas(
    descriptors, index
):
    per_area = descriptors[
        (descriptors.contract_descriptor_name == "v3_dE_order_per_area_eV_per_A2")
        & (descriptors.status == "computed")
    ]
    plain = descriptors[
        (descriptors.contract_descriptor_name == "v3_dE_relaxed_eV")
        & (descriptors.status == "computed")
    ].set_index("hypothesis_key")["value"]
    assert not per_area.empty
    for row in per_area.itertuples():
        area = json.loads(row.extra_json)["in_plane_area_A2"]
        assert json.loads(row.extra_json)["surfaces_per_slab"] == 2
        assert row.value == pytest.approx(plain[row.hypothesis_key] / (2.0 * area))
        parent_atoms = index.relaxed_atoms(row.reference_hypothesis_key)
        assert area == pytest.approx(in_plane_area_A2(parent_atoms))


# --- Thermal proxies -------------------------------------------------------


def test_the_sampled_weights_are_a_normalized_boltzmann_over_sampled_states():
    energies = [0.0, 0.1, 0.25]
    weights = boltzmann_weights(energies, 300.0)
    assert weights.sum() == pytest.approx(1.0)
    assert weights[0] > weights[1] > weights[2]
    assert effective_state_count(np.array([0.5, 0.5])) == pytest.approx(2.0)
    assert effective_state_count(np.array([1.0, 0.0])) == pytest.approx(1.0)


def test_thermal_rows_carry_their_temperature_and_cover_the_frozen_grid(
    descriptors, index
):
    rows = descriptors[
        (descriptors.contract_descriptor_name == "v3_sampled_N_eff_T")
        & (descriptors.status == "computed")
    ]
    assert not rows.empty
    assert set(rows.temperature_K) == set(index.temperatures_K)
    assert (rows.value >= 1.0).all()


def test_the_depth_profile_is_emitted_per_mobile_layer(descriptors):
    rows = descriptors[
        (descriptors.contract_descriptor_name == "v3_sampled_depth_profile_T")
        & (descriptors.status == "computed")
    ]
    assert not rows.empty
    assert rows.layer_index.notna().all()
    assert rows.descriptor_name.str.contains("layer").all()
    assert (rows.value >= -1e-9).all() and (rows.value <= 1.0 + 1e-9).all()


# --- HER-state geometry ----------------------------------------------------


def test_the_reactive_triad_comes_from_the_materializers_append_last_contract():
    from ase import Atoms

    cell = np.eye(3) * 12
    slab = Atoms(
        "NiNiOHH",
        positions=[
            [0, 0, 0],
            [2, 0, 0],
            [1, 1, 3.0],
            [1.0, 1.9, 3.2],
            [1.0, 1.0, 5.0],
        ],
        cell=cell,
    )
    triad = reactive_triad(slab)
    assert triad.oxygen == 2
    assert set(triad.hydrogens) == {3, 4}
    # The transferring H is the one FARTHER from the triad oxygen.
    assert triad.transferring_hydrogen == 4
    assert triad.oh_distance_A == pytest.approx(2.0)


def test_a_state_with_no_triad_is_unavailable_not_guessed():
    from ase import Atoms

    from presage.ordering.extract import Unavailable

    slab = Atoms(
        "NiNiNi", positions=[[0, 0, 0], [2, 0, 0], [4, 0, 0]], cell=np.eye(3) * 9
    )
    with pytest.raises(Unavailable, match="reactive triad"):
        reactive_triad(slab)


def test_her_geometry_rows_exist_only_for_volmer_states(descriptors, index):
    rows = descriptors[
        (descriptors.contract_descriptor_name == "v3_her_volmer_OH_distance_A")
        & (descriptors.status == "computed")
    ]
    assert not rows.empty
    assert (rows.value > 0.5).all()
    assert rows.reaction_role.isin(
        [
            "volmer_initial",
            "volmer_final",
            "solvated_volmer_initial",
            "solvated_volmer_final",
        ]
    ).all()


def test_the_final_minus_initial_geometry_delta_is_emitted_per_quantity(descriptors):
    rows = descriptors[
        descriptors.contract_descriptor_name
        == "v3_her_geometry_final_minus_initial_delta"
    ]
    assert not rows.empty
    assert rows.component.notna().all()
    assert rows.component.nunique() == 9


# --- Missing inputs are visible --------------------------------------------


def test_a_missing_result_becomes_an_unavailable_row_with_a_reason(
    executed_ordering_v3, tmp_path
):
    report = extract_v3_descriptors(
        plan_root=executed_ordering_v3["plan_root"],
        results_root=tmp_path / "empty_results",
        groups=("surface_derived_relax+surface_root_relax",),
        surface_config=executed_ordering_v3["surface_config"],
        coordination_cutoff_factor=1.2,
    )
    assert report["n_computed"] == 0
    assert report["n_rows"] > 0
    frame = pd.read_csv(
        tmp_path / "empty_results" / DESCRIPTORS_DIRNAME / "descriptors.csv"
    )
    assert set(frame.status) == {"unavailable"}
    assert frame.reason.notna().all()


def test_extraction_is_deterministic(executed_ordering_v3, tmp_path):
    import shutil

    outputs = []
    for run in range(2):
        results_root = tmp_path / f"run{run}"
        shutil.copytree(executed_ordering_v3["results_root"], results_root)
        shutil.rmtree(results_root / DESCRIPTORS_DIRNAME, ignore_errors=True)
        extract_v3_descriptors(
            plan_root=executed_ordering_v3["plan_root"],
            results_root=results_root,
            surface_config=executed_ordering_v3["surface_config"],
            coordination_cutoff_factor=1.2,
        )
        outputs.append(
            (results_root / DESCRIPTORS_DIRNAME / "descriptors.csv").read_text()
        )
    assert outputs[0] == outputs[1]


def test_an_unknown_group_is_refused(executed_ordering_v3, tmp_path):
    with pytest.raises(V3ExtractionError, match="unknown v3 descriptor group"):
        extract_v3_descriptors(
            plan_root=executed_ordering_v3["plan_root"],
            results_root=tmp_path / "out",
            groups=("a_group_nobody_declared",),
            surface_config=None,
            coordination_cutoff_factor=1.2,
        )


def test_the_recipe_bridge_stays_declarative(executed_ordering_v3, extraction_manifest):
    """No bridge value is computed, and no bridge descriptor is a plan node."""
    from presage.ordering.recipe_bridge import recipe_bridge_payload

    assert extraction_manifest["recipe_bridge_values_computed"] is False
    bridge = {d["name"] for d in recipe_bridge_payload()["recipe_bridge_descriptors"]}
    assert bridge
    assert not (bridge & implemented_descriptors())
    planned = {
        name
        for node in executed_ordering_v3["nodes"]
        if node.node_kind == "descriptor_extract"
        for name in node.workflow_params["descriptor_names"]
    }
    assert not (bridge & planned)


# --- Mobility grouping: Ni/Mo and mechanisms must never pool ---------------


def _mobility_event(key, barrier, rec):
    return (key, barrier, rec)


def _group(
    facet="fcc(111)",
    x="x0.2500",
    species="Ni",
    mechanism="surface_lateral",
    environment="clean",
):
    from presage.ordering.extract import MigrationGroup

    return MigrationGroup(
        facet_label=facet,
        x_label=x,
        migrating_species=species,
        mechanism=mechanism,
        environment=environment,
    )


def _aggregate_rows(index, by_group, direction="forward"):
    from presage.ordering.extract import V3FullExtractor

    emitter = Emitter(index)
    extractor = V3FullExtractor(
        index=index,
        emitter=emitter,
        surface_config=None,
        coordination_cutoff_factor=1.2,
    )
    extractor._emit_mobility_aggregates(by_group, direction)
    return emitter.rows


def test_ni_and_mo_migration_are_never_pooled_into_one_mobility(index):
    """Two events that differ ONLY in migrating species, with deliberately
    far-apart barriers, must produce two aggregates and never their mean."""
    rec = next(r for r in index.by_id.values() if r.node.node_kind == "neb")
    by_group = {
        _group(species="Ni"): [("ni_event", 0.20, rec)],
        _group(species="Mo"): [("mo_event", 2.00, rec)],
    }
    rows = _aggregate_rows(index, by_group)
    limiting = [
        r
        for r in rows
        if r.contract_descriptor_name
        == "v3_migration_mobility_forward_rate_limiting_barrier_eV"
    ]
    assert len(limiting) == 2
    assert sorted(r.value for r in limiting) == [0.20, 2.00]
    # No row pools the two, and every row says so.
    assert all(r.n_states == 1 for r in limiting)
    assert not any(r.value == pytest.approx(1.10) for r in limiting)
    for row in limiting:
        extra = json.loads(row.extra_json)
        assert extra["pools_migrating_species"] is False
        assert len(extra["event_hypothesis_keys"]) == 1
    assert {json.loads(r.extra_json)["migrating_species"] for r in limiting} == {
        "Ni",
        "Mo",
    }


def test_surface_and_subsurface_mechanisms_are_never_pooled(index):
    rec = next(r for r in index.by_id.values() if r.node.node_kind == "neb")
    by_group = {
        _group(mechanism="surface_lateral"): [("lateral", 0.30, rec)],
        _group(mechanism="subsurface_to_surface"): [("subsurface", 1.70, rec)],
    }
    rows = _aggregate_rows(index, by_group)
    limiting = [
        r
        for r in rows
        if r.contract_descriptor_name
        == "v3_migration_mobility_forward_rate_limiting_barrier_eV"
    ]
    assert len(limiting) == 2
    assert sorted(r.value for r in limiting) == [0.30, 1.70]
    assert not any(r.value == pytest.approx(1.00) for r in limiting)
    assert {json.loads(r.extra_json)["mechanism"] for r in limiting} == {
        "surface_lateral",
        "subsurface_to_surface",
    }
    for row in limiting:
        assert json.loads(row.extra_json)["pools_mechanisms"] is False


def test_clean_and_oxygen_conditioned_events_are_never_pooled(index):
    rec = next(r for r in index.by_id.values() if r.node.node_kind == "neb")
    by_group = {
        _group(environment="clean"): [("clean", 0.40, rec)],
        _group(environment="O_low"): [("covered", 1.40, rec)],
    }
    rows = _aggregate_rows(index, by_group)
    limiting = [
        r
        for r in rows
        if r.contract_descriptor_name
        == "v3_migration_mobility_forward_rate_limiting_barrier_eV"
    ]
    assert len(limiting) == 2
    assert {r.environment for r in limiting} == {None, "O_low"}


def test_within_one_matched_group_events_do_aggregate(index):
    """The grouping must still pool genuinely equivalent events."""
    rec = next(r for r in index.by_id.values() if r.node.node_kind == "neb")
    one = _group()
    by_group = {one: [("a", 0.50, rec), ("b", 1.50, rec)]}
    rows = _aggregate_rows(index, by_group)
    limiting = [
        r
        for r in rows
        if r.contract_descriptor_name
        == "v3_migration_mobility_forward_rate_limiting_barrier_eV"
    ]
    assert len(limiting) == 1
    assert limiting[0].value == pytest.approx(1.50)
    assert limiting[0].n_states == 2
    spread = [
        r
        for r in rows
        if r.contract_descriptor_name == "v3_migration_mobility_forward_spread_T"
    ]
    assert spread
    assert {r.status for r in spread} == {"computed"}


def test_a_two_event_group_gives_the_expected_positive_decade_spread(index):
    """The exact numeric value, checked against the frozen formula
    independently: log10(max M) - log10(min M), evaluated in the mobility
    domain, must equal the barrier-domain shortcut the extractor uses."""
    import math

    from presage.ordering.extract import BOLTZMANN_eV_per_K

    rec = next(r for r in index.by_id.values() if r.node.node_kind == "neb")
    barrier_low, barrier_high = 0.20, 0.35
    rows = _aggregate_rows(
        index,
        {_group(): [("a", barrier_low, rec), ("b", barrier_high, rec)]},
    )
    spread = [
        r
        for r in rows
        if r.contract_descriptor_name == "v3_migration_mobility_forward_spread_T"
    ]
    assert spread
    assert {r.status for r in spread} == {"computed"}
    for row in spread:
        assert row.value is not None and row.value > 0.0
        temperature = row.temperature_K
        # Mobility-domain evaluation of the SAME frozen formula, computed
        # independently of the extractor's barrier-domain implementation.
        m_max = math.exp(-barrier_low / (BOLTZMANN_eV_per_K * temperature))
        m_min = math.exp(-barrier_high / (BOLTZMANN_eV_per_K * temperature))
        expected = math.log10(m_max) - math.log10(m_min)
        assert row.value == pytest.approx(expected, rel=1e-9)
        # And the direct barrier-domain closed form.
        expected_closed_form = (barrier_high - barrier_low) / (
            BOLTZMANN_eV_per_K * temperature * math.log(10.0)
        )
        assert row.value == pytest.approx(expected_closed_form, rel=1e-9)


def test_a_singleton_group_computes_an_exact_zero_decade_spread(index):
    """n=1: max == min, so the frozen formula gives 0.0 -- COMPUTED, not
    withheld merely because there is only one matched event."""
    rec = next(r for r in index.by_id.values() if r.node.node_kind == "neb")
    rows = _aggregate_rows(index, {_group(): [("only", 0.7, rec)]})
    spread = [
        r
        for r in rows
        if r.contract_descriptor_name == "v3_migration_mobility_forward_spread_T"
    ]
    assert spread
    assert {r.status for r in spread} == {"computed"}
    assert all(r.value == pytest.approx(0.0) for r in spread)
    for row in spread:
        extra = json.loads(row.extra_json)
        assert extra["n_events"] == 1
        assert extra["singleton_group"] is True


def test_a_high_barrier_singleton_does_not_underflow_to_a_wrong_value(index):
    """A barrier large enough that exp(-E/kT) underflows in the mobility
    domain must still report an exact 0.0 spread, not NaN or a garbage
    value from log10(0)."""
    rec = next(r for r in index.by_id.values() if r.node.node_kind == "neb")
    rows = _aggregate_rows(index, {_group(): [("only", 50.0, rec)]})
    spread = [
        r
        for r in rows
        if r.contract_descriptor_name == "v3_migration_mobility_forward_spread_T"
    ]
    assert spread
    assert {r.status for r in spread} == {"computed"}
    assert all(r.value == pytest.approx(0.0) for r in spread)
    assert all(np.isfinite(r.value) for r in spread)


def test_every_emitted_mobility_aggregate_is_one_matched_group(descriptors, index):
    """On the real executed campaign, no aggregate spans two event kinds."""
    aggregates = descriptors[
        descriptors.contract_descriptor_name.str.startswith("v3_migration_mobility_")
        & descriptors.contract_descriptor_name.str.contains(
            "median|min|spread|rate_limiting"
        )
        & (descriptors.status == "computed")
    ]
    assert not aggregates.empty
    for row in aggregates.itertuples():
        extra = json.loads(row.extra_json)
        keys = extra["event_hypothesis_keys"]
        assert keys
        signatures = set()
        for key in keys:
            hypothesis = index.hypotheses[key]
            structural = hypothesis.structural
            signatures.add(
                (
                    hypothesis.facet_label,
                    hypothesis.x_Mo,
                    hypothesis.migrating_species or structural.get("migrating_species"),
                    hypothesis.mechanism or structural.get("mechanism"),
                    hypothesis.environment,
                )
            )
        assert len(signatures) == 1, (row.descriptor_name, signatures)


def test_the_manifest_states_the_mobility_grouping_axes(extraction_manifest):
    from presage.ordering.extract import (
        MIGRATION_EVENT_IDENTITY_AXES,
        MOBILITY_GROUP_AXES,
    )

    assert extraction_manifest["mobility_group_axes"] == list(MOBILITY_GROUP_AXES)
    assert "migrating_species" in extraction_manifest["mobility_group_axes"]
    assert "mechanism" in extraction_manifest["mobility_group_axes"]
    assert extraction_manifest["mobility_pools_migrating_species"] is False
    assert extraction_manifest["mobility_pools_mechanisms"] is False
    assert extraction_manifest["migration_event_identity_axes"] == list(
        MIGRATION_EVENT_IDENTITY_AXES
    )


def test_an_oxygen_shift_against_a_different_event_is_refused(index):
    """The recorded counterpart key is a claim; the extractor checks it."""
    from presage.ordering.extract import V3FullExtractor

    covered = next(
        h
        for h in index.hypotheses.values()
        if h.family == "oxygen_conditioned_migration"
    )
    clean_key = covered.control_hypothesis_key
    assert clean_key
    extractor = V3FullExtractor(
        index=index,
        emitter=Emitter(index),
        surface_config=None,
        coordination_cutoff_factor=1.2,
    )
    # Identical events agree today.
    assert extractor.migration_event_identity(
        covered
    ) == extractor.migration_event_identity(index.hypotheses[clean_key])

    # Point the control at an event with a different migrating species.
    other = next(
        h
        for h in index.hypotheses.values()
        if h.family == "vacancy_migration"
        and h.migrating_species != covered.migrating_species
    )
    assert extractor.migration_event_identity(
        covered
    ) != extractor.migration_event_identity(other)


def test_the_accepted_judgement_calls_are_recorded(extraction_manifest):
    sampled = extraction_manifest["sampled_state_set"]
    assert "single-swap" in sampled.lower()
    assert "double" in sampled.lower()
    site = extraction_manifest["active_site_definition"]
    assert "operational" in site.lower()
    assert "not an experimentally identified catalytic" in site.lower()


# --- Reactive hydrogen: identity, never relaxed distance -------------------


def _volmer_member(index, role="volmer_final"):
    for hypothesis in index.hypotheses.values():
        if hypothesis.family != "dry_volmer_pair":
            continue
        members = index.members(hypothesis.key)
        if role in members and index.relaxed_atoms(members[role]) is not None:
            return hypothesis, members[role]
    raise AssertionError("no relaxed dry Volmer member in the fixture")


def test_the_materializer_records_the_triad_atom_identity(executed_ordering_v3):
    from presage.campaign.status import read_node_result
    from presage.ordering.materialize import REACTIVE_VOLMER_ROLES, TRIAD_ROLE_OFFSETS

    recorded = 0
    saw_non_reactive = False
    any_reactive = False
    for node in executed_ordering_v3["nodes"]:
        recipe = node.materialization_recipe or {}
        if str(recipe.get("kind", "")) not in (
            "dry_volmer_pair",
            "explicit_water_pack",
        ):
            continue
        result = read_node_result(executed_ordering_v3["results_root"], node.node_id)
        diagnostics = json.loads(result.diagnostics_json)
        assert "reactive_triad_identity_rule" in diagnostics
        member_roles = diagnostics["reactive_triad_member_roles"]
        roles = diagnostics["reactive_triad_roles"]
        reactive_members = {
            key for key, role in member_roles.items() if role in REACTIVE_VOLMER_ROLES
        }
        # A clean-only water packing has NO reaction endpoint, so an empty
        # role map is the right answer for it -- not a missing record.
        assert set(roles) == reactive_members
        for member_key, mapping in roles.items():
            # ONLY a reaction endpoint is given a triad.
            assert member_roles[member_key] in REACTIVE_VOLMER_ROLES
            assert set(mapping) == set(TRIAD_ROLE_OFFSETS)
            assert mapping["transferring_hydrogen"] > mapping["hydroxyl_hydrogen"]
            assert mapping["hydroxyl_hydrogen"] > mapping["reactive_oxygen"]
            assert member_key in diagnostics["structure_labels"]
        # ... and every non-endpoint member is recorded as having none.
        for member_key, role in member_roles.items():
            if role in REACTIVE_VOLMER_ROLES:
                continue
            saw_non_reactive = True
            assert member_key not in roles
            assert member_key in diagnostics["reactive_triad_absent"]
        any_reactive = any_reactive or bool(roles)
        # Both members of a pair name the SAME transferring atom.
        if len(roles) >= 2:
            assert (
                diagnostics["shared_transferring_hydrogen"]
                == next(iter(roles.values()))["transferring_hydrogen"]
            )
        recorded += 1
    assert recorded > 0
    assert saw_non_reactive, "the fixture must contain a solvated_clean member"
    assert any_reactive, "the fixture must contain a Volmer reaction endpoint"


def test_the_extractor_reads_the_recorded_triad_not_the_geometry(index):
    from presage.ordering.extract import StateRef, V3FullExtractor

    extractor = V3FullExtractor(
        index=index,
        emitter=Emitter(index),
        surface_config=None,
        coordination_cutoff_factor=1.2,
    )
    hypothesis, member_key = _volmer_member(index)
    ref = StateRef(
        member_key, hypothesis, "volmer_final", extractor.root_of(hypothesis.key)
    )
    roles = extractor.recorded_triad_roles(ref)
    assert roles is not None
    atoms = index.relaxed_atoms(member_key)
    triad = extractor.triad_of(ref, atoms)
    assert triad.source == "materialization_diagnostics"
    assert triad.transferring_hydrogen == roles["transferring_hydrogen"]
    assert triad.hydroxyl_hydrogen == roles["hydroxyl_hydrogen"]
    assert triad.oxygen == roles["reactive_oxygen"]


def test_relaxation_geometry_cannot_change_which_hydrogen_transfers(index):
    """Move the NON-transferring H far from O. The identity must not move."""
    from presage.ordering.extract import StateRef, V3FullExtractor

    extractor = V3FullExtractor(
        index=index,
        emitter=Emitter(index),
        surface_config=None,
        coordination_cutoff_factor=1.2,
    )
    hypothesis, member_key = _volmer_member(index)
    ref = StateRef(
        member_key, hypothesis, "volmer_final", extractor.root_of(hypothesis.key)
    )
    atoms = index.relaxed_atoms(member_key).copy()
    triad = extractor.triad_of(ref, atoms)

    positions = atoms.get_positions()
    # Drag the hydroxyl H well beyond the transferring H's separation.
    positions[triad.hydroxyl_hydrogen] = positions[triad.oxygen] + np.array(
        [0.0, 0.0, 8.0]
    )
    atoms.set_positions(positions)
    perturbed = extractor.triad_of(ref, atoms)

    assert perturbed.transferring_hydrogen == triad.transferring_hydrogen
    assert perturbed.hydroxyl_hydrogen == triad.hydroxyl_hydrogen
    # And the distance-based heuristic really would have flipped.
    from presage.ordering.geometry import minimum_image_distance

    cell = np.asarray(atoms.get_cell().array, dtype=float)
    d_hydroxyl = minimum_image_distance(
        cell,
        atoms.get_positions()[triad.oxygen],
        atoms.get_positions()[triad.hydroxyl_hydrogen],
    )
    d_transferring = minimum_image_distance(
        cell,
        atoms.get_positions()[triad.oxygen],
        atoms.get_positions()[triad.transferring_hydrogen],
    )
    assert d_hydroxyl > d_transferring


def test_a_state_whose_recorded_triad_does_not_match_its_species_is_unavailable(index):
    from ase import Atoms

    from presage.ordering.extract import Unavailable, reactive_triad

    slab = Atoms(
        "NiNiOHH",
        positions=[[0, 0, 0], [2, 0, 0], [1, 1, 3], [1, 2, 3], [1, 1, 5]],
        cell=np.eye(3) * 12,
    )
    ok = reactive_triad(
        slab,
        {"reactive_oxygen": 2, "hydroxyl_hydrogen": 3, "transferring_hydrogen": 4},
    )
    assert ok.transferring_hydrogen == 4
    assert ok.source == "materialization_diagnostics"
    with pytest.raises(Unavailable, match="not O"):
        reactive_triad(
            slab,
            {"reactive_oxygen": 0, "hydroxyl_hydrogen": 3, "transferring_hydrogen": 4},
        )
    with pytest.raises(Unavailable, match="outside this structure"):
        reactive_triad(
            slab,
            {"reactive_oxygen": 2, "hydroxyl_hydrogen": 3, "transferring_hydrogen": 99},
        )


def test_the_construction_order_fallback_never_uses_distance(index):
    from ase import Atoms

    from presage.ordering.extract import reactive_triad

    # Offsets, not distances: the LAST atom is the transferring H even when
    # it is the closer of the two to the oxygen.
    slab = Atoms(
        "NiOHH",
        positions=[[0, 0, 0], [1, 1, 3], [1, 1, 7.0], [1, 1, 3.9]],
        cell=np.eye(3) * 14,
    )
    triad = reactive_triad(slab)
    assert triad.source == "frozen_construction_order"
    assert triad.transferring_hydrogen == 3
    assert triad.hydroxyl_hydrogen == 2
    assert triad.oh_distance_A == pytest.approx(0.9)


def test_paired_her_geometry_deltas_follow_one_atom_identity(descriptors, index):
    rows = descriptors[
        (
            descriptors.contract_descriptor_name
            == "v3_her_geometry_final_minus_initial_delta"
        )
        & (descriptors.status == "computed")
    ]
    assert not rows.empty
    for row in rows.itertuples():
        extra = json.loads(row.extra_json)
        index_used = extra["transferring_hydrogen_index"]
        members = index.members(row.hypothesis_key)
        roles = (
            ("volmer_initial", "volmer_final")
            if "volmer_initial" in members
            else ("solvated_volmer_initial", "solvated_volmer_final")
        )
        materialize = index.materialize(row.hypothesis_key)
        recorded = materialize.diagnostics["reactive_triad_roles"]
        for role in roles:
            assert recorded[members[role]]["transferring_hydrogen"] == index_used, (
                row.descriptor_name
            )


def test_mismatched_transferring_atoms_are_refused(index):
    from presage.ordering.extract import Refused, Triad, _require_one_transferring_atom

    same = [
        Triad(0, 1, 2, 1.0, "materialization_diagnostics"),
        Triad(0, 1, 2, 1.2, "materialization_diagnostics"),
    ]
    _require_one_transferring_atom(same, "a/pair")
    different = [
        Triad(0, 1, 2, 1.0, "materialization_diagnostics"),
        Triad(0, 2, 1, 1.2, "materialization_diagnostics"),
    ]
    with pytest.raises(Refused, match="different transferring hydrogens"):
        _require_one_transferring_atom(different, "a/pair")


# --- solvated_clean carries no triad, in the extractor either --------------


def _state_ref(extractor, key, hypothesis, role):
    from presage.ordering.extract import StateRef

    return StateRef(key, hypothesis, role, extractor.root_of(hypothesis.key))


def _full_extractor(index):
    from presage.ordering.extract import V3FullExtractor

    return V3FullExtractor(
        index=index,
        emitter=Emitter(index),
        surface_config=None,
        coordination_cutoff_factor=1.2,
    )


def _water_group(index):
    for hypothesis in sorted(index.hypotheses.values(), key=lambda h: h.key):
        if hypothesis.family != "explicit_water_precursor":
            continue
        members = index.members(hypothesis.key)
        if (
            "solvated_clean" in members
            and index.relaxed_atoms(members["solvated_clean"]) is not None
        ):
            return hypothesis, members
    raise AssertionError("no relaxed solvated_clean member in the fixture")


def test_triad_of_refuses_solvated_clean_outright(index):
    """Role gate first: the last-three fallback is never reached for it."""
    extractor = _full_extractor(index)
    hypothesis, members = _water_group(index)
    key = members["solvated_clean"]
    atoms = index.relaxed_atoms(key)
    ref = _state_ref(extractor, key, hypothesis, "solvated_clean")

    with pytest.raises(Unavailable, match="not a Volmer reaction endpoint"):
        extractor.triad_of(ref, atoms)
    # And the materializer recorded no triad for it in the first place.
    assert extractor.recorded_triad_roles(ref) is None


def test_the_module_level_helper_is_role_gated_too(index):
    """Even called directly, a non-reactive role never gets a triad."""
    from presage.ordering.extract import reactive_triad

    _hypothesis, members = _water_group(index)
    atoms = index.relaxed_atoms(members["solvated_clean"])
    # Without a role the construction-order fallback would happily read the
    # spectator water at the end of the structure...
    assert reactive_triad(atoms).transferring_hydrogen == len(atoms) - 1
    # ... and with the role it refuses.
    with pytest.raises(Unavailable, match="not a Volmer reaction endpoint"):
        reactive_triad(atoms, member_role="solvated_clean")


def test_a_clean_ordering_state_has_no_triad_either(index):
    extractor = _full_extractor(index)
    parent = extractor.root_parents()[0]
    atoms = index.relaxed_atoms(parent.key)
    assert atoms is not None
    ref = _state_ref(extractor, parent.key, parent, None)
    with pytest.raises(Unavailable, match="not a member of a Volmer reaction pair"):
        extractor.triad_of(ref, atoms)


def test_solvated_clean_active_site_uses_the_ordering_locus_not_the_water(index):
    """The clean-state operational locality rule, not a spectator molecule."""
    extractor = _full_extractor(index)
    hypothesis, members = _water_group(index)
    key = members["solvated_clean"]
    atoms = index.relaxed_atoms(key)
    ref = _state_ref(extractor, key, hypothesis, "solvated_clean")

    locus = extractor.ordering_locus_indices(hypothesis)
    if not locus:
        # A water pack on an unperturbed PARENT has no ordering locus at
        # all, so the descriptor must be undefined rather than centred on
        # the spectator water.
        with pytest.raises(Unavailable, match="no defined active site"):
            extractor.active_site_metals(ref, atoms)
        return
    metals = extractor.active_site_metals(ref, atoms)
    symbols = atoms.get_chemical_symbols()
    # Every atom of the site is a METAL near the swap locus, never one of
    # the trailing water atoms.
    assert metals
    assert all(symbols[i] in ("Ni", "Mo") for i in metals)
    assert all(i < len(atoms) - 3 for i in metals)


def test_the_solvated_volmer_members_still_use_the_frozen_atom_identity(index):
    extractor = _full_extractor(index)
    hypothesis, members = _water_group(index)
    seen = 0
    for role in ("solvated_volmer_initial", "solvated_volmer_final"):
        key = members.get(role)
        if key is None:
            continue
        atoms = index.relaxed_atoms(key)
        if atoms is None:
            continue
        ref = _state_ref(extractor, key, hypothesis, role)
        recorded = extractor.recorded_triad_roles(ref)
        assert recorded is not None
        triad = extractor.triad_of(ref, atoms)
        assert triad.source == "materialization_diagnostics"
        assert triad.transferring_hydrogen == recorded["transferring_hydrogen"]
        assert triad.transferring_hydrogen == len(atoms) - 1
        seen += 1
    assert seen >= 1


def test_no_her_geometry_row_is_emitted_for_a_solvated_clean_state(descriptors):
    her = descriptors[
        descriptors.contract_descriptor_name.isin(HER_GEOMETRY_COMPONENT_NAMES)
        & (descriptors.status == "computed")
    ]
    assert not her.empty
    assert not her.hypothesis_key.str.contains("solvated_clean").any()
    assert not her.reaction_role.fillna("").str.contains("solvated_clean").any()


# --- Group-scoped artifacts: no shared-file race --------------------------


def _group_dir(results_root, group):
    from presage.ordering.extract import GROUPS_DIRNAME, group_slug

    return results_root / DESCRIPTORS_DIRNAME / GROUPS_DIRNAME / group_slug(group)


def _extract_group(executed_ordering_v3, results_root, group, *, aggregate=False):
    return extract_v3_descriptors(
        plan_root=executed_ordering_v3["plan_root"],
        results_root=results_root,
        groups=(group,),
        surface_config=executed_ordering_v3["surface_config"],
        coordination_cutoff_factor=1.2,
        aggregate=aggregate,
    )


def test_a_stage_f_worker_writes_only_its_own_group_directory(
    executed_ordering_v3, tmp_path
):
    """The property that makes concurrency safe: no shared-file writes."""
    results_root = tmp_path / "results"
    groups = sorted(OWNED_BY_GROUP)
    _extract_group(executed_ordering_v3, results_root, groups[0])
    shared = results_root / DESCRIPTORS_DIRNAME
    # Only this group's directory exists; no canonical table was touched.
    assert not (shared / "descriptors.csv").exists()
    assert not (shared / "extraction_manifest.json").exists()
    assert _group_dir(results_root, groups[0]).is_dir()
    assert [p.name for p in (shared / "groups").iterdir()] == [
        _group_dir(results_root, groups[0]).name
    ]

    before = _group_dir(results_root, groups[0]) / "descriptors.csv"
    original = before.read_bytes()
    _extract_group(executed_ordering_v3, results_root, groups[1])
    # A second group cannot have rewritten the first one's bytes.
    assert before.read_bytes() == original
    assert _group_dir(results_root, groups[1]).is_dir()


def test_group_execution_order_cannot_change_the_canonical_bytes(
    executed_ordering_v3, tmp_path
):
    """Equivalent to bundle_size=1: each group runs in its own pass, and
    the two runs use OPPOSITE orders. The canonical merge must not care."""
    from presage.ordering.extract import aggregate_group_artifacts

    groups = sorted(OWNED_BY_GROUP)
    canonical: list[tuple[bytes, bytes]] = []
    for index, order in enumerate((groups, list(reversed(groups)))):
        results_root = tmp_path / f"order{index}"
        for group in order:
            _extract_group(executed_ordering_v3, results_root, group)
        merged = aggregate_group_artifacts(
            plan_root=executed_ordering_v3["plan_root"], results_root=results_root
        )
        assert merged["n_groups_present"] == len(groups)
        assert merged["groups_missing"] == []
        root = results_root / DESCRIPTORS_DIRNAME
        canonical.append(
            (
                (root / "descriptors.csv").read_bytes(),
                (root / "extraction_issues.csv").read_bytes(),
            )
        )
    assert canonical[0][0] == canonical[1][0]
    assert canonical[0][1] == canonical[1][1]


def test_no_group_can_erase_another_groups_rows_or_issues(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.extract import aggregate_group_artifacts

    results_root = tmp_path / "results"
    groups = sorted(OWNED_BY_GROUP)
    per_group_rows: dict[str, int] = {}
    for group in groups:
        report = _extract_group(executed_ordering_v3, results_root, group)
        per_group_rows[group] = int(report["n_rows"])
    merged = aggregate_group_artifacts(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    # Every group's rows survive into the canonical table.
    assert merged["n_rows"] == sum(per_group_rows.values())
    frame = pd.read_csv(results_root / DESCRIPTORS_DIRNAME / "descriptors.csv")
    assert set(frame.descriptor_group) == set(groups)
    for group, count in per_group_rows.items():
        assert int((frame.descriptor_group == group).sum()) == count


def test_a_partial_set_of_groups_merges_and_reports_what_is_missing(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.extract import aggregate_group_artifacts

    results_root = tmp_path / "results"
    groups = sorted(OWNED_BY_GROUP)
    _extract_group(executed_ordering_v3, results_root, groups[0])
    merged = aggregate_group_artifacts(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    assert merged["groups_present"] == [groups[0]]
    assert set(merged["groups_missing"]) == set(groups[1:])
    assert merged["n_groups_present"] == 1


def test_a_group_artifact_from_another_plan_is_refused_not_merged(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.extract import aggregate_group_artifacts

    results_root = tmp_path / "results"
    group = sorted(OWNED_BY_GROUP)[0]
    _extract_group(executed_ordering_v3, results_root, group)
    manifest_path = _group_dir(results_root, group) / "extraction_manifest.json"
    payload = json.loads(manifest_path.read_text())
    payload["plan_manifest_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(payload))

    merged = aggregate_group_artifacts(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    assert group in merged["groups_refused"]
    assert merged["groups_present"] == []
    assert merged["n_rows"] == 0


def test_aggregation_is_idempotent(executed_ordering_v3, tmp_path):
    from presage.ordering.extract import aggregate_group_artifacts

    results_root = tmp_path / "results"
    for group in sorted(OWNED_BY_GROUP):
        _extract_group(executed_ordering_v3, results_root, group)
    root = results_root / DESCRIPTORS_DIRNAME
    aggregate_group_artifacts(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    first = (root / "descriptors.csv").read_bytes()
    aggregate_group_artifacts(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    assert (root / "descriptors.csv").read_bytes() == first


def test_a_full_manual_extraction_still_produces_the_canonical_tables(
    executed_ordering_v3, tmp_path
):
    results_root = tmp_path / "results"
    report = extract_v3_descriptors(
        plan_root=executed_ordering_v3["plan_root"],
        results_root=results_root,
        surface_config=executed_ordering_v3["surface_config"],
        coordination_cutoff_factor=1.2,
    )
    root = results_root / DESCRIPTORS_DIRNAME
    assert (root / "descriptors.csv").is_file()
    assert (root / "extraction_manifest.json").is_file()
    assert report["n_groups_present"] == len(OWNED_BY_GROUP)
    assert set(report["groups_present"]) == set(OWNED_BY_GROUP)


# --- Per-group artifact integrity ------------------------------------------
#
# A group directory is only trusted if it is internally coherent: the right
# manifest, for the right plan, for the right contract, for THIS group, with
# all three data files present and byte-identical to what the manifest
# recorded when it was written. Anything else is REFUSED, never merged and
# never counted as present, because a silently short canonical table is
# indistinguishable from a correct one.


def _merge(executed_ordering_v3, results_root):
    from presage.ordering.extract import aggregate_group_artifacts

    return aggregate_group_artifacts(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )


def _one_group(executed_ordering_v3, tmp_path):
    results_root = tmp_path / "results"
    group = sorted(OWNED_BY_GROUP)[0]
    _extract_group(executed_ordering_v3, results_root, group)
    return results_root, group, _group_dir(results_root, group)


def _rewrite_manifest(directory, **changes):
    path = directory / "extraction_manifest.json"
    payload = json.loads(path.read_text())
    payload.update(changes)
    path.write_text(json.dumps(payload))
    return payload


@pytest.mark.parametrize(
    "missing", ["descriptors.csv", "descriptors.parquet", "extraction_issues.csv"]
)
def test_a_group_missing_a_data_file_is_refused_not_present(
    executed_ordering_v3, tmp_path, missing
):
    results_root, group, directory = _one_group(executed_ordering_v3, tmp_path)
    (directory / missing).unlink()
    merged = _merge(executed_ordering_v3, results_root)
    assert group in merged["groups_refused"]
    assert missing in merged["groups_refused"][group]
    assert merged["groups_present"] == []
    assert merged["n_rows"] == 0


def test_a_group_with_no_manifest_is_refused(executed_ordering_v3, tmp_path):
    results_root, group, directory = _one_group(executed_ordering_v3, tmp_path)
    (directory / "extraction_manifest.json").unlink()
    merged = _merge(executed_ordering_v3, results_root)
    assert group in merged["groups_refused"]
    assert merged["groups_present"] == []


def test_a_group_with_an_unparseable_manifest_is_refused(
    executed_ordering_v3, tmp_path
):
    results_root, group, directory = _one_group(executed_ordering_v3, tmp_path)
    (directory / "extraction_manifest.json").write_text("{not json")
    merged = _merge(executed_ordering_v3, results_root)
    assert group in merged["groups_refused"]
    assert merged["groups_present"] == []


def test_a_group_manifest_naming_a_different_group_is_refused(
    executed_ordering_v3, tmp_path
):
    """A directory-vs-manifest disagreement means the artifact is misfiled."""
    results_root, group, directory = _one_group(executed_ordering_v3, tmp_path)
    other = sorted(OWNED_BY_GROUP)[1]
    _rewrite_manifest(directory, descriptor_group=other)
    merged = _merge(executed_ordering_v3, results_root)
    assert group in merged["groups_refused"]
    assert merged["groups_present"] == []


def test_a_group_from_a_different_contract_version_is_refused(
    executed_ordering_v3, tmp_path
):
    results_root, group, directory = _one_group(executed_ordering_v3, tmp_path)
    _rewrite_manifest(directory, descriptor_contract_version=999)
    merged = _merge(executed_ordering_v3, results_root)
    assert group in merged["groups_refused"]
    assert merged["groups_present"] == []


def test_a_group_whose_table_changed_after_writing_is_refused(
    executed_ordering_v3, tmp_path
):
    """Content hashes recorded at write time catch post-hoc edits."""
    results_root, group, directory = _one_group(executed_ordering_v3, tmp_path)
    table = directory / "descriptors.csv"
    table.write_text(table.read_text() + "\n")
    merged = _merge(executed_ordering_v3, results_root)
    assert group in merged["groups_refused"]
    assert "changed after they were written" in merged["groups_refused"][group]
    assert merged["groups_present"] == []


def test_a_group_manifest_without_recorded_hashes_is_refused(
    executed_ordering_v3, tmp_path
):
    results_root, group, directory = _one_group(executed_ordering_v3, tmp_path)
    _rewrite_manifest(directory, artifact_sha256={})
    merged = _merge(executed_ordering_v3, results_root)
    assert group in merged["groups_refused"]
    assert merged["groups_present"] == []


def test_a_group_carrying_a_foreign_groups_rows_is_refused(
    executed_ordering_v3, tmp_path
):
    """Even with consistent hashes, rows must all belong to this group."""
    from presage.ingest.hashing import sha256_file

    results_root, group, directory = _one_group(executed_ordering_v3, tmp_path)
    other = sorted(OWNED_BY_GROUP)[1]
    frame = pd.read_csv(directory / "descriptors.csv")
    frame.loc[frame.index[0], "descriptor_group"] = other
    frame.to_csv(directory / "descriptors.csv", index=False)
    frame.to_parquet(directory / "descriptors.parquet", index=False)
    payload = json.loads((directory / "extraction_manifest.json").read_text())
    payload["artifact_sha256"] = {
        name: sha256_file(directory / name) for name in payload["artifact_sha256"]
    }
    (directory / "extraction_manifest.json").write_text(json.dumps(payload))

    merged = _merge(executed_ordering_v3, results_root)
    assert group in merged["groups_refused"]
    assert other in merged["groups_refused"][group]
    assert merged["groups_present"] == []


def test_a_healthy_group_records_hashes_for_all_three_data_files(
    executed_ordering_v3, tmp_path
):
    from presage.ingest.hashing import sha256_file
    from presage.ordering.extract import ARTIFACT_DATA_FILES

    results_root, group, directory = _one_group(executed_ordering_v3, tmp_path)
    payload = json.loads((directory / "extraction_manifest.json").read_text())
    assert set(payload["artifact_sha256"]) == set(ARTIFACT_DATA_FILES)
    for name in ARTIFACT_DATA_FILES:
        assert payload["artifact_sha256"][name] == sha256_file(directory / name)
    merged = _merge(executed_ordering_v3, results_root)
    assert merged["groups_present"] == [group]
    assert merged["groups_refused"] == {}
    assert merged["group_artifact_sha256"][group] == payload["artifact_sha256"]
