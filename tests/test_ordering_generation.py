"""v3 hypothesis generation: grids, swap classes, doubles, probes, migration.

Pure structure. No model, no energy, no outcome, no runtime tree.
"""

from __future__ import annotations

import numpy as np
import pytest

from presage.ensemble.config import load_bulk_ensemble_config
from presage.ensemble.surface.config import load_surface_ensemble_config
from presage.ordering.config import (
    DoubleSwapConfig,
    FacetGridConfig,
    HERProbeConfig,
    load_ordering_config,
)
from presage.ordering.doubles import build_double_swaps, component_events
from presage.ordering.migration import (
    MigrationConstructionError,
    build_migration_endpoints,
    select_migration_event,
)
from presage.ordering.parents import build_grid_parents
from presage.ordering.probes import (
    parent_state,
    plan_volmer_pairs,
    select_ordering_states,
)
from presage.ordering.swaps import (
    SWAP_CLASS_DEFINITIONS,
    SwapConstructionError,
    apply_swap_events,
    enumerate_parent_classes,
    select_representatives,
)

from .ordering_helpers import REPO_ROOT, V3_CONFIG_PATH

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(scope="module")
def surface():
    return load_surface_ensemble_config(
        REPO_ROOT / "configs" / "surface_ensemble_v2.yaml"
    )


@pytest.fixture(scope="module")
def bulk():
    return load_bulk_ensemble_config(REPO_ROOT / "configs" / "bulk_ensemble_v2.yaml")


@pytest.fixture(scope="module")
def fcc_parents(surface, bulk):
    grid = FacetGridConfig(
        lattice="fcc", miller=(1, 1, 1), x_Mo=[0.05, 0.30], layouts=4, tier="core"
    )
    parents, issues = build_grid_parents(
        grid, surface=surface, bulk=bulk, seen_structure_ids=set()
    )
    assert not issues
    return parents


@pytest.fixture(scope="module")
def parent(fcc_parents):
    return next(p for p in fcc_parents if p.spec.x_Mo == 0.30 and p.spec.layout == 0)


@pytest.fixture(scope="module")
def enumerations(parent):
    return enumerate_parent_classes(
        parent, classes=list("ABCDEFGH"), representatives_per_class=2, cutoff_factor=1.2
    )


# --- Composition grids ------------------------------------------------------


def test_the_shipped_config_carries_the_exact_v3_grids():
    config = load_ordering_config(V3_CONFIG_PATH)
    fcc = next(g for g in config.core_grid if g.facet_label == "fcc(111)")
    bcc = next(g for g in config.core_grid if g.facet_label == "bcc(110)")
    dense_fcc = [round(0.05 + 0.025 * i, 6) for i in range(19)]
    dense_bcc = [round(0.20 + 0.025 * i, 6) for i in range(13)]
    assert fcc.x_Mo == [*dense_fcc, 0.55, 0.60, 0.70, 0.80]
    assert bcc.x_Mo == [*dense_bcc, 0.55, 0.60, 0.70, 0.80]
    assert fcc.layouts == bcc.layouts == 4
    cross = {g.facet_label: g for g in config.cross_facet_grid}
    assert set(cross) == {"fcc(100)", "fcc(110)", "bcc(100)", "fcc(211)"}
    for grid in cross.values():
        assert grid.x_Mo == [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80]
        assert grid.layouts == 2
    assert cross["fcc(211)"].stepped
    assert config.single_swaps.classes == list("ABCDEFGH")
    assert config.caps.max_total_gpu_nodes == 15000
    assert config.caps.max_neb_nodes == 64
    assert config.migration.max_committed_nebs <= 64


def test_every_grid_composition_is_exactly_representable():
    config = load_ordering_config(V3_CONFIG_PATH)
    for grid in config.grids:
        n_atoms = 60 if grid.stepped else 80
        for x in grid.x_Mo:
            assert abs(x * n_atoms - round(x * n_atoms)) < 1e-9, (grid.facet_label, x)


def test_pure_endpoints_are_rejected_by_config_validation(tmp_path):
    import yaml

    from tests.ordering_helpers import small_ordering_config_dict

    raw = small_ordering_config_dict()
    raw["core_grid"][0]["x_Mo"] = [0.0, 0.25]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="no substitutional ordering freedom"):
        load_ordering_config(path)


# --- Parents ---------------------------------------------------------------


def test_parent_layouts_are_independent_and_deterministic(surface, bulk):
    grid = FacetGridConfig(
        lattice="fcc", miller=(1, 1, 1), x_Mo=[0.30], layouts=4, tier="core"
    )
    first, _ = build_grid_parents(
        grid, surface=surface, bulk=bulk, seen_structure_ids=set()
    )
    second, _ = build_grid_parents(
        grid, surface=surface, bulk=bulk, seen_structure_ids=set()
    )
    assert [p.preview_structure_id for p in first] == [
        p.preview_structure_id for p in second
    ]
    assert len({p.preview_structure_id for p in first}) == 4
    profiles = {
        tuple(sum(1 for i in layer if p.atoms[i].symbol == "Mo") for layer in p.layers)
        for p in first
    }
    # Layouts share ONE vertical profile and differ laterally only.
    assert len(profiles) == 1
    assert first[0].root_key == "surface/root/fcc(111)/x0.3000/rep0/bulk_like"
    assert first[0].root_recipe["kind"] == "disordered_root_slab"
    assert first[0].root_recipe["lattice_parameter_source"] == "production_relaxed_bulk"
    assert "preview_lattice_constant_A" not in first[0].root_recipe


def test_layer_roles_partition_the_mobile_slab(parent):
    assert parent.fixed_layer_count == 2
    assert len(parent.layers) == 5
    assert len(parent.top) == len(parent.second) == len(parent.deeper) == 16
    fixed = set(parent.fixed_indices)
    mobile = set(parent.top) | set(parent.second) | set(parent.deeper)
    assert not (fixed & mobile)
    assert len(fixed) == 32
    assert fixed | mobile == set(range(80))
    positions = parent.atoms.get_positions()[:, 2]
    assert min(positions[i] for i in parent.top) > max(
        positions[i] for i in parent.second
    )
    assert min(positions[i] for i in parent.second) > max(
        positions[i] for i in parent.deeper
    )


# --- Single swaps -----------------------------------------------------------


def test_every_class_is_constructed_with_the_declared_layer_semantics(
    parent, enumerations
):
    for swap_class, (ni_role, mo_role, kind) in SWAP_CLASS_DEFINITIONS.items():
        enumeration = enumerations[swap_class]
        assert enumeration.omission_reason is None
        assert enumeration.events
        for event in enumeration.events:
            assert parent.layer_role(event.ni_index) == ni_role
            assert parent.layer_role(event.mo_index) == mo_role
            assert parent.atoms[event.ni_index].symbol == "Ni"
            assert parent.atoms[event.mo_index].symbol == "Mo"
            assert event.kind == kind


def test_swaps_preserve_composition_fixed_substrate_and_atom_positions(
    parent, enumerations
):
    before = sorted(parent.atoms.get_chemical_symbols())
    for enumeration in enumerations.values():
        for event in enumeration.representatives:
            swapped = apply_swap_events(
                parent.atoms, [event], fixed_indices=parent.fixed_indices
            )
            assert sorted(swapped.get_chemical_symbols()) == before
            assert np.allclose(swapped.get_positions(), parent.atoms.get_positions())
            assert sorted(swapped.constraints[0].get_indices()) == parent.fixed_indices
            for index in parent.fixed_indices:
                assert swapped[index].symbol == parent.atoms[index].symbol
            assert swapped[event.ni_index].symbol == "Mo"
            assert swapped[event.mo_index].symbol == "Ni"
            changed = [
                i
                for i in range(len(parent.atoms))
                if swapped[i].symbol != parent.atoms[i].symbol
            ]
            assert changed == sorted(event.atoms)


def test_lateral_classes_preserve_per_layer_composition(parent, enumerations):
    for swap_class in ("G", "H"):
        event = enumerations[swap_class].representatives[0]
        swapped = apply_swap_events(
            parent.atoms, [event], fixed_indices=parent.fixed_indices
        )
        for layer in parent.layers:
            before = sum(1 for i in layer if parent.atoms[i].symbol == "Mo")
            after = sum(1 for i in layer if swapped[i].symbol == "Mo")
            assert before == after


def test_vertical_classes_move_exactly_one_mo_between_layers(parent, enumerations):
    event = enumerations["A"].representatives[0]
    swapped = apply_swap_events(
        parent.atoms, [event], fixed_indices=parent.fixed_indices
    )
    top_before = sum(1 for i in parent.top if parent.atoms[i].symbol == "Mo")
    top_after = sum(1 for i in parent.top if swapped[i].symbol == "Mo")
    assert top_after == top_before + 1


def test_swap_application_fails_closed(parent, enumerations):
    event = enumerations["A"].representatives[0]
    fixed_atom = parent.fixed_indices[0]
    bad = event.__class__(**{**event.__dict__, "ni_index": fixed_atom})
    with pytest.raises(SwapConstructionError, match="frozen substrate"):
        apply_swap_events(parent.atoms, [bad], fixed_indices=parent.fixed_indices)
    wrong_species = event.__class__(
        **{**event.__dict__, "ni_index": event.mo_index, "mo_index": event.ni_index}
    )
    with pytest.raises(SwapConstructionError, match="expected \\(Ni, Mo\\)"):
        apply_swap_events(
            parent.atoms, [wrong_species], fixed_indices=parent.fixed_indices
        )
    with pytest.raises(SwapConstructionError, match="not disjoint"):
        apply_swap_events(
            parent.atoms, [event, event], fixed_indices=parent.fixed_indices
        )


def test_representative_selection_is_structural_and_deterministic(enumerations):
    for enumeration in enumerations.values():
        events = enumeration.events
        reps = select_representatives(events, 2)
        assert reps == select_representatives(list(reversed(events)), 2)
        assert reps[0] == min(events, key=lambda e: e.canonical_key)
        if len(reps) == 2:
            assert reps[0].signature != reps[1].signature
        assert len(reps) <= 2


def test_a_class_with_one_signature_yields_one_representative(enumerations):
    events = enumerations["A"].events
    same = [e for e in events if e.signature == events[0].signature]
    assert len(select_representatives(same, 2)) == 1


def test_unconstructible_classes_are_omitted_with_a_reason(fcc_parents):
    sparse = next(p for p in fcc_parents if p.spec.x_Mo == 0.05)
    enumerations = enumerate_parent_classes(
        sparse, classes=list("ABCDEFGH"), representatives_per_class=2, cutoff_factor=1.2
    )
    omitted = {
        c: e.omission_reason for c, e in enumerations.items() if e.omission_reason
    }
    assert omitted, "four Mo over five layers must leave some class unconstructible"
    for reason in omitted.values():
        assert "no Mo" in reason or "no Ni" in reason
    for enumeration in enumerations.values():
        if enumeration.omission_reason:
            assert not enumeration.events
            assert not enumeration.representatives


# --- Double swaps -------------------------------------------------------------


@pytest.fixture(scope="module")
def double_config():
    return DoubleSwapConfig(
        enabled=True,
        x_Mo=[0.30],
        layouts=[0],
        same_class_classes=["A", "C"],
        mixed_pairs=[("A", "G"), ("C", "G")],
        grammar=["same_class_nearby", "same_class_separated", "mixed_vertical_lateral"],
    )


def test_double_swap_grammar_is_compact_disjoint_and_composed_of_singles(
    parent, enumerations, double_config
):
    doubles, omissions = build_double_swaps(parent, enumerations, double_config)
    assert not omissions
    assert sorted(d.label for d in doubles) == sorted(
        [
            "same_class_nearby:A",
            "same_class_separated:A",
            "same_class_nearby:C",
            "same_class_separated:C",
            "mixed_vertical_lateral:A+G",
            "mixed_vertical_lateral:C+G",
        ]
    )
    for double in doubles:
        assert double.first.disjoint_from(double.second)
        assert double.first == enumerations[double.first.swap_class].representatives[0]
        apply_swap_events(
            parent.atoms, list(double.events), fixed_indices=parent.fixed_indices
        )
    from presage.ordering.geometry import event_separation

    nearby = next(d for d in doubles if d.label == "same_class_nearby:A")
    separated = next(d for d in doubles if d.label == "same_class_separated:A")
    assert event_separation(
        parent.atoms, nearby.first.atoms, nearby.second.atoms
    ) <= event_separation(parent.atoms, separated.first.atoms, separated.second.atoms)
    components = component_events(doubles, enumerations)
    planned = {e for en in enumerations.values() for e in en.representatives}
    assert all(c not in planned for c in components)
    for double in doubles:
        for event in double.events:
            assert event in planned or event in components


# --- HER probes --------------------------------------------------------------


def test_probe_states_are_structural_and_carry_their_matched_control(
    parent, enumerations, surface
):
    config = HERProbeConfig(
        enabled=True,
        mo_enriching_preference=["A", "B"],
        mo_depleting_preference=["C", "D"],
        top_lateral_class="G",
        subsurface_lateral_class="H",
        volmer_pairs_per_state=2,
        include_parent_control=True,
    )
    states = select_ordering_states(parent, enumerations, config)
    assert [s.role for s in states] == [
        "mo_enriched",
        "mo_depleted",
        "top_lateral",
        "subsurface_lateral",
    ]
    assert [s.swap_class for s in states] == ["A", "C", "G", "H"]
    for state in states:
        assert state.event == enumerations[state.swap_class].representatives[0]
        assert state.parent is parent
    control = parent_state(parent)
    assert control.is_parent and control.atoms is parent.atoms
    for state in [control, *states]:
        plan = plan_volmer_pairs(state, surface=surface, max_pairs=2)
        assert plan.available
        assert 1 <= len(plan.pairs) <= 2
        for water, hydrogen in plan.pairs:
            assert water.site_id != hydrogen.site_id


def test_probe_selection_falls_back_along_the_preference_order(fcc_parents):
    sparse = next(p for p in fcc_parents if p.spec.x_Mo == 0.05)
    enumerations = enumerate_parent_classes(
        sparse, classes=list("ABCDEFGH"), representatives_per_class=2, cutoff_factor=1.2
    )
    config = HERProbeConfig(
        enabled=True,
        mo_enriching_preference=["B", "A"],
        mo_depleting_preference=["D", "C"],
        top_lateral_class="G",
        subsurface_lateral_class="H",
        volmer_pairs_per_state=2,
        include_parent_control=True,
    )
    states = select_ordering_states(sparse, enumerations, config)
    enriched = next(s for s in states if s.role == "mo_enriched")
    if enumerations["B"].omission_reason:
        assert enriched.swap_class == "A"
    else:
        assert enriched.swap_class == "B"


# --- Migration ------------------------------------------------------------------


@pytest.mark.parametrize("mechanism", ["surface_lateral", "subsurface_to_surface"])
@pytest.mark.parametrize("species", ["Ni", "Mo"])
def test_migration_endpoints_preserve_atom_identity(parent, mechanism, species):
    event, reason = select_migration_event(
        parent, mechanism=mechanism, migrating_species=species, cutoff_factor=1.2
    )
    assert event is not None, reason
    assert event.vacancy_species != event.migrating_species
    assert parent.atoms[event.vacancy_index].symbol == event.vacancy_species
    assert parent.atoms[event.migrating_index].symbol == event.migrating_species
    assert event.vacancy_index in parent.top
    expected_layer = parent.top if mechanism == "surface_lateral" else parent.second
    assert event.migrating_index in expected_layer

    initial, final = build_migration_endpoints(
        parent.atoms, event, fixed_indices=parent.fixed_indices
    )
    assert len(initial) == len(final) == len(parent.atoms) - 1
    assert initial.get_chemical_symbols() == final.get_chemical_symbols()
    assert np.allclose(initial.get_cell().array, final.get_cell().array)
    assert sorted(initial.constraints[0].get_indices()) == sorted(
        final.constraints[0].get_indices()
    )
    assert len(initial.constraints[0].get_indices()) == len(parent.fixed_indices)
    moved = np.flatnonzero(
        np.linalg.norm(initial.get_positions() - final.get_positions(), axis=1) > 1e-9
    )
    assert len(moved) == 1
    m_new = event.migrating_index - (
        1 if event.migrating_index > event.vacancy_index else 0
    )
    assert moved[0] == m_new
    assert final[m_new].symbol == event.migrating_species
    assert np.allclose(
        final.get_positions()[m_new], parent.atoms.get_positions()[event.vacancy_index]
    )
    assert sorted(initial.get_chemical_symbols()) == sorted(
        s
        for i, s in enumerate(parent.atoms.get_chemical_symbols())
        if i != event.vacancy_index
    )


def test_migration_construction_fails_closed_on_wrong_species(parent):
    event, _ = select_migration_event(
        parent, mechanism="surface_lateral", migrating_species="Mo", cutoff_factor=1.2
    )
    assert event is not None
    wrong = event.__class__(**{**event.__dict__, "migrating_species": "Ni"})
    with pytest.raises(MigrationConstructionError, match="expected Ni"):
        build_migration_endpoints(
            parent.atoms, wrong, fixed_indices=parent.fixed_indices
        )
    into_fixed = event.__class__(
        **{**event.__dict__, "vacancy_index": parent.fixed_indices[0]}
    )
    with pytest.raises(MigrationConstructionError):
        build_migration_endpoints(
            parent.atoms, into_fixed, fixed_indices=parent.fixed_indices
        )
