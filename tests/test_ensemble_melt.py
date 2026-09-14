from __future__ import annotations

import numpy as np
import pytest

from presage.ensemble.composition import interpolated_atomic_volume_A3
from presage.ensemble.melt import (
    MELT_SUBTYPE,
    PackingFailedError,
    cubic_cell_length_A,
    generate_melt_precursors,
    generate_one_precursor,
    pack_positions,
)
from presage.ensemble.validate import min_periodic_pair_distance_A
from presage.structures.model import portable_from_ase

from .ensemble_helpers import production_config


def test_precursor_has_exact_atom_count_and_composition():
    config = production_config()
    generated = generate_one_precursor(x_Mo=0.25, replicate=0, config=config)
    symbols = generated.atoms.get_chemical_symbols()
    assert len(generated.atoms) == config.melt_quench_precursor.n_atoms == 60
    assert symbols.count("Mo") == 15
    assert symbols.count("Ni") == 45


@pytest.mark.parametrize("x_Mo", [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
def test_every_production_precursor_composition_is_exact(x_Mo):
    generated = generate_one_precursor(
        x_Mo=x_Mo, replicate=0, config=production_config()
    )
    symbols = generated.atoms.get_chemical_symbols()
    assert symbols.count("Mo") == round(x_Mo * 60)
    assert symbols.count("Mo") + symbols.count("Ni") == 60


def test_precursor_is_a_cubic_periodic_cell_with_the_configured_volume():
    config = production_config()
    generated = generate_one_precursor(x_Mo=0.25, replicate=0, config=config)
    cell = generated.atoms.cell.array
    assert all(generated.atoms.get_pbc())
    assert np.allclose(cell, np.diag(np.diag(cell)))
    lengths = np.diag(cell)
    assert lengths[0] == pytest.approx(lengths[1]) == pytest.approx(lengths[2])

    expected_volume = (
        config.melt_quench_precursor.n_atoms
        * interpolated_atomic_volume_A3(0.25, config.elemental)
        * config.melt_quench_precursor.volume_scale
    )
    assert generated.atoms.get_volume() == pytest.approx(expected_volume, rel=1e-9)


def test_precursor_respects_the_minimum_periodic_separation():
    config = production_config()
    for x_Mo in (0.10, 0.25, 0.40):
        generated = generate_one_precursor(x_Mo=x_Mo, replicate=0, config=config)
        minimum = min_periodic_pair_distance_A(generated.atoms)
        assert minimum >= config.melt_quench_precursor.min_distance_A - 1e-9


def test_precursor_generation_is_deterministic_per_seed():
    config = production_config()
    first = generate_one_precursor(x_Mo=0.25, replicate=0, config=config)
    second = generate_one_precursor(x_Mo=0.25, replicate=0, config=config)
    other = generate_one_precursor(x_Mo=0.25, replicate=1, config=config)

    assert first.seed == second.seed != other.seed
    assert (
        portable_from_ase(first.atoms).structure_id
        == portable_from_ase(second.atoms).structure_id
    )
    assert (
        portable_from_ase(first.atoms).structure_id
        != portable_from_ase(other.atoms).structure_id
    )


def test_family_is_melt_quench_precursor_not_amorphous():
    generated = generate_one_precursor(
        x_Mo=0.25, replicate=0, config=production_config()
    )
    assert generated.family == "melt_quench_precursor"
    assert generated.subtype == MELT_SUBTYPE
    assert "amorphous" not in generated.family.lower()
    assert "amorphous" not in generated.subtype.lower()
    assert generated.source_metadata is not None
    assert "no molecular dynamics" in generated.source_metadata["note"]


def test_precursor_records_packing_provenance():
    config = production_config()
    generated = generate_one_precursor(x_Mo=0.25, replicate=1, config=config)
    extra = generated.extra_fields
    assert (
        extra["packing_min_distance_A"] == config.melt_quench_precursor.min_distance_A
    )
    assert extra["precursor_volume_scale"] == config.melt_quench_precursor.volume_scale
    assert extra["precursor_replicate"] == 1
    assert extra["packing_restarts_used"] >= 0


def test_generate_melt_precursors_covers_all_configured_compositions():
    config = production_config()
    structures, issues = generate_melt_precursors(config)
    expected = len(config.melt_quench_precursor.x_Mo) * (
        config.melt_quench_precursor.replicates
    )
    assert len(structures) == expected == 14
    assert issues == []


def test_impossible_packing_fails_loudly_instead_of_overlapping():
    with pytest.raises(PackingFailedError):
        pack_positions(
            n_atoms=50,
            box_length=4.0,  # far too small for 50 atoms at 2.0 A separation
            min_distance_A=2.0,
            seed=1,
            max_attempts_per_atom=50,
            max_restarts=1,
        )


def test_cubic_cell_length_matches_the_documented_volume_formula():
    config = production_config()
    length = cubic_cell_length_A(0.30, 60, 1.08, config)
    expected_volume = 60 * interpolated_atomic_volume_A3(0.30, config.elemental) * 1.08
    assert length**3 == pytest.approx(expected_volume, rel=1e-12)
