"""Production materialization: relaxed-geometry rebuilds and refusal to
substitute.

Nothing here loads a model. Materialization is CPU-side geometry work; the
relaxed "production parent" is simulated by perturbing a PR4 structure,
which is exactly the shape of the real input.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import fcc111

from presage.campaign.materialize import (
    MaterializationBlocked,
    ProductionLattice,
    lattice_constant_from_volume,
    materialize_disordered_root,
    materialize_segregation,
    materialize_vacancy,
    resolve_production_lattice,
    select_production_site,
)
from presage.ensemble.surface.layers import (
    fixed_indices_of,
    metal_indices,
    top_layer_indices,
)
from presage.ensemble.surface.records import AdsorptionSiteRecord

from .surface_helpers import small_surface_config


def _site(site_id: str, chemistry: str) -> AdsorptionSiteRecord:
    return AdsorptionSiteRecord(
        site_id=site_id,
        parent_surface_structure_id="parent",
        geometric_site_type="ontop",
        local_chemistry_class=chemistry,
        x_A=0.0,
        y_A=0.0,
        z_A=10.0,
        frac_x=0.0,
        frac_y=0.0,
        nearby_metal_indices_json="[]",
        nearby_metal_species_json="[]",
        n_local_Ni=1,
        n_local_Mo=0,
        coordination_count=1,
        selection_priority=0,
        source_library="test",
        source_library_version="0",
    )


# --- Production lattice parameter -----------------------------------------


def test_lattice_constant_uses_the_pr3_crystallographic_formula():
    # a = (4 V_atom)^(1/3) for fcc, (2 V_atom)^(1/3) for bcc.
    assert lattice_constant_from_volume(10.903552, "fcc") == pytest.approx(
        3.52, abs=1e-6
    )
    assert lattice_constant_from_volume(15.583329, "bcc") == pytest.approx(
        3.1472, abs=1e-3
    )


def test_both_relaxed_replicates_are_averaged():
    resolved = resolve_production_lattice(
        lattice="fcc",
        x_Mo=0.25,
        successful_sources={"a": 12.0, "b": 12.4},
        min_successful_replicates=1,
        warn_below_replicates=2,
    )
    assert resolved.volume_per_atom_A3 == pytest.approx(12.2)
    assert resolved.n_successful_sources == 2
    assert resolved.volume_spread_A3 == pytest.approx(0.4)
    assert resolved.warnings == []
    assert resolved.lattice_constant_A == pytest.approx(
        lattice_constant_from_volume(12.2, "fcc")
    )


def test_a_single_successful_replicate_materializes_but_warns():
    resolved = resolve_production_lattice(
        lattice="fcc",
        x_Mo=0.25,
        successful_sources={"a": 12.0},
        min_successful_replicates=1,
        warn_below_replicates=2,
    )
    assert resolved.n_successful_sources == 1
    assert resolved.warnings
    assert "single sample" in resolved.warnings[0]


def test_zero_successful_replicates_blocks_downstream_surfaces():
    with pytest.raises(MaterializationBlocked) as excinfo:
        resolve_production_lattice(
            lattice="fcc",
            x_Mo=0.25,
            successful_sources={},
            min_successful_replicates=1,
            warn_below_replicates=2,
        )
    message = str(excinfo.value)
    assert "blocked" in message
    # Crucially: it does NOT quietly fall back to the preview constant.
    assert "preview" in message


def test_production_lattice_payload_is_serializable():
    resolved = ProductionLattice(
        lattice="bcc",
        x_Mo=0.5,
        volume_per_atom_A3=13.0,
        lattice_constant_A=3.0,
        n_successful_sources=2,
        source_structure_ids=["b", "a"],
    )
    payload = resolved.as_dict()
    assert payload["source_structure_ids"] == ["a", "b"]


# --- Root materialization --------------------------------------------------


def test_disordered_root_is_rebuilt_at_the_production_lattice_constant(tmp_path):
    config = small_surface_config(tmp_path)
    recipe = {
        "kind": "disordered_root_slab",
        "lattice": "fcc",
        "miller_index": [1, 1, 1],
        "x_Mo": 0.25,
        "size": [2, 2, 4],
        "vacuum_A": 15.0,
        "replicate": 0,
        "layout_attempt": 0,
        "fixed_layer_count": 2,
        "lattice_parameter_source": "production_relaxed_bulk",
    }
    preview = materialize_disordered_root(
        recipe=recipe, lattice_constant_A=3.52, config=config
    )
    production = materialize_disordered_root(
        recipe=recipe, lattice_constant_A=3.61, config=config
    )

    # Same hypothesis, different (relaxed) lattice parameter.
    assert preview.get_chemical_symbols() == production.get_chemical_symbols()
    assert preview.get_volume() < production.get_volume()
    assert len(production) == 16
    assert production.get_chemical_symbols().count("Mo") == 4
    assert list(production.get_pbc()) == [True, True, False]
    assert len(production.constraints) == 1


def test_root_materialization_is_deterministic(tmp_path):
    config = small_surface_config(tmp_path)
    recipe = {
        "kind": "disordered_root_slab",
        "lattice": "fcc",
        "miller_index": [1, 1, 1],
        "x_Mo": 0.25,
        "size": [2, 2, 4],
        "vacuum_A": 15.0,
        "replicate": 0,
        "layout_attempt": 0,
        "fixed_layer_count": 2,
        "lattice_parameter_source": "production_relaxed_bulk",
    }
    first = materialize_disordered_root(
        recipe=recipe, lattice_constant_A=3.58, config=config
    )
    second = materialize_disordered_root(
        recipe=recipe, lattice_constant_A=3.58, config=config
    )
    assert first.get_chemical_symbols() == second.get_chemical_symbols()
    np.testing.assert_allclose(first.get_positions(), second.get_positions())


def test_replicates_share_the_vertical_profile_in_production_too(tmp_path):
    """The PR4 replicate contract survives rematerialization."""
    config = small_surface_config(tmp_path)

    def build(replicate: int):
        return materialize_disordered_root(
            recipe={
                "kind": "disordered_root_slab",
                "lattice": "fcc",
                "miller_index": [1, 1, 1],
                "x_Mo": 0.25,
                "size": [2, 2, 4],
                "vacuum_A": 15.0,
                "replicate": replicate,
                "layout_attempt": 0,
                "fixed_layer_count": 2,
                "lattice_parameter_source": "production_relaxed_bulk",
            },
            lattice_constant_A=3.58,
            config=config,
        )

    from presage.ensemble.surface.disordered import resolve_layers

    zero, one = build(0), build(1)
    layers = resolve_layers(zero, config, n_expected=4)
    profile_zero = [
        sum(1 for i in layer if zero.get_chemical_symbols()[i] == "Mo")
        for layer in layers
    ]
    profile_one = [
        sum(1 for i in layer if one.get_chemical_symbols()[i] == "Mo")
        for layer in layers
    ]
    assert profile_zero == profile_one
    assert zero.get_chemical_symbols() != one.get_chemical_symbols()


# --- Dry derived -----------------------------------------------------------


def _relaxed_parent(tmp_path, x_Mo: float = 0.25):
    config = small_surface_config(tmp_path)
    atoms = materialize_disordered_root(
        recipe={
            "kind": "disordered_root_slab",
            "lattice": "fcc",
            "miller_index": [1, 1, 1],
            "x_Mo": x_Mo,
            "size": [2, 2, 4],
            "vacuum_A": 15.0,
            "replicate": 0,
            "layout_attempt": 0,
            "fixed_layer_count": 2,
            "lattice_parameter_source": "production_relaxed_bulk",
        },
        lattice_constant_A=3.58,
        config=config,
    )
    # Simulate relaxation: small deterministic displacements.
    positions = atoms.get_positions()
    positions[:, 2] += 0.01 * np.arange(len(atoms))
    atoms.set_positions(positions)
    return atoms, config


def test_segregation_preserves_total_composition_on_the_relaxed_parent(tmp_path):
    parent, config = _relaxed_parent(tmp_path)
    before = sorted(parent.get_chemical_symbols())
    variant = materialize_segregation(
        recipe={"kind": "segregation_variant", "segregation_state": "mo_rich_top"},
        relaxed_parent=parent,
        config=config,
        n_layers=4,
    )
    assert sorted(variant.get_chemical_symbols()) == before
    assert len(variant.constraints) == 1


def test_segregation_never_alters_the_frozen_substrate_chemistry(tmp_path):
    parent, config = _relaxed_parent(tmp_path)
    frozen = fixed_indices_of(parent)
    before = parent.get_chemical_symbols()
    variant = materialize_segregation(
        recipe={"kind": "segregation_variant", "segregation_state": "mo_rich_top"},
        relaxed_parent=parent,
        config=config,
        n_layers=4,
    )
    after = variant.get_chemical_symbols()
    for index in frozen:
        assert before[index] == after[index]


def test_vacancy_removes_the_requested_species_from_the_top_layer(tmp_path):
    parent, config = _relaxed_parent(tmp_path)
    from presage.ensemble.surface.disordered import resolve_layers

    layers = resolve_layers(parent, config, n_expected=4)
    top_species = {parent.get_chemical_symbols()[i] for i in top_layer_indices(layers)}
    species = "Mo" if "Mo" in top_species else "Ni"

    out, removed = materialize_vacancy(
        recipe={"kind": "surface_vacancy", "removed_species": species},
        relaxed_parent=parent,
        config=config,
        n_layers=4,
    )
    assert len(out) == len(parent) - 1
    assert parent.get_chemical_symbols()[removed] == species
    assert len(out.constraints) == 1


def test_vacancy_blocks_rather_than_removing_a_different_species(tmp_path):
    """A pure-Ni top layer cannot host a Mo vacancy hypothesis."""
    config = small_surface_config(tmp_path)
    atoms = fcc111("Ni", size=(2, 2, 4), a=3.52, vacuum=15.0, periodic=False)
    atoms.set_pbc([True, True, False])
    atoms.info = {}
    from presage.ensemble.surface.disordered import finalize_slab, resolve_layers

    layers = resolve_layers(atoms, config, n_expected=4)
    finalize_slab(atoms, layers=layers, fixed_layer_count=2)

    with pytest.raises(MaterializationBlocked) as excinfo:
        materialize_vacancy(
            recipe={"kind": "surface_vacancy", "removed_species": "Mo"},
            relaxed_parent=atoms,
            config=config,
            n_layers=4,
        )
    assert "different hypothesis" in str(excinfo.value)


# --- Adsorption site rematching -------------------------------------------


def test_site_rematching_picks_the_requested_chemistry_class():
    sites = [_site("s2", "ontop_Mo"), _site("s1", "ontop_Ni"), _site("s3", "ontop_Mo")]
    chosen = select_production_site(sites=sites, requested_class="ontop_Mo")
    assert chosen.site_id == "s2"  # deterministic: lowest site_id among matches


def test_site_rematching_refuses_to_substitute_a_different_class():
    sites = [_site("s1", "ontop_Ni"), _site("s2", "bridge_NiNi")]
    with pytest.raises(MaterializationBlocked) as excinfo:
        select_production_site(sites=sites, requested_class="ontop_Mo")
    message = str(excinfo.value)
    assert "ontop_Mo" in message
    assert "silently change the hypothesis" in message


def test_metal_slab_is_unchanged_by_adsorbate_placement(tmp_path):
    """Placement appends adsorbate atoms; it never moves the metal."""
    from presage.ensemble.surface import adsorbates as ads

    parent, config = _relaxed_parent(tmp_path)
    before_symbols = [parent.get_chemical_symbols()[i] for i in metal_indices(parent)]
    before_positions = parent.get_positions()[metal_indices(parent)]

    placements = ads.build_adsorbate_placements(
        adsorbate="H", site=_site("s1", "ontop_Ni"), config=config
    )
    out = ads.attach(parent, placements)
    after_metals = metal_indices(out)
    assert [out.get_chemical_symbols()[i] for i in after_metals] == before_symbols
    np.testing.assert_allclose(out.get_positions()[after_metals], before_positions)


# --- Reaction-pair integrity ----------------------------------------------


def test_pair_integrity_rejects_a_composition_mismatch(tmp_path):
    from presage.campaign.materialize import _assert_pair_integrity

    parent, _config = _relaxed_parent(tmp_path)
    initial = parent.copy()
    final = parent.copy()
    final.symbols[0] = "Mo" if final.symbols[0] == "Ni" else "Ni"
    with pytest.raises(MaterializationBlocked) as excinfo:
        _assert_pair_integrity(initial, final)
    assert "composition" in str(excinfo.value)


def test_pair_integrity_rejects_a_cell_mismatch(tmp_path):
    from presage.campaign.materialize import _assert_pair_integrity

    parent, _config = _relaxed_parent(tmp_path)
    initial = parent.copy()
    final = parent.copy()
    cell = final.get_cell().array.copy()
    cell[0][0] += 0.05
    final.set_cell(cell, scale_atoms=False)
    with pytest.raises(MaterializationBlocked) as excinfo:
        _assert_pair_integrity(initial, final)
    assert "cell" in str(excinfo.value)


def test_pair_integrity_rejects_a_moved_spectator_atom(tmp_path):
    """Everything outside the trailing reactive triad must be identical.

    The perturbed atom is deliberately one that is NOT in the frozen
    substrate -- a real spectator, which is exactly the case a
    `solvent_seed`/`n_water` comparison would miss.
    """
    from presage.campaign.materialize import _assert_pair_integrity

    parent, _config = _relaxed_parent(tmp_path)
    initial = parent.copy()
    final = parent.copy()
    free = [i for i in range(len(parent) - 3) if i not in set(fixed_indices_of(parent))]
    assert free
    positions = final.get_positions()
    positions[free[0]][0] += 0.5
    # apply_constraint=False: we are simulating a corrupted structure, not
    # performing a physically constrained move.
    final.set_positions(positions, apply_constraint=False)
    with pytest.raises(MaterializationBlocked) as excinfo:
        _assert_pair_integrity(initial, final)
    assert "outside the reactive triad" in str(excinfo.value)


def test_pair_integrity_accepts_a_genuine_pair(tmp_path):
    from presage.campaign.materialize import _assert_pair_integrity

    parent, _config = _relaxed_parent(tmp_path)
    initial = parent.copy()
    final = parent.copy()
    # Only the trailing three atoms differ -- the reactive triad.
    positions = final.get_positions()
    positions[-3:] += 0.3
    final.set_positions(positions)
    _assert_pair_integrity(initial, final)
