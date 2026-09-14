from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from presage.ensemble.candidate import GeneratedStructure
from presage.ensemble.distortions import (
    DISTORTION_SUBTYPES,
    distort,
    generate_distortions_for_parent,
)
from presage.structures.model import portable_from_ase

from .ensemble_helpers import production_config


def _parent() -> GeneratedStructure:
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True) * (1, 1, 1)
    atoms.symbols[0] = "Mo"  # 1 Mo of 4 atoms -> x_Mo = 0.25
    return GeneratedStructure(
        atoms=atoms,
        family="sqs",
        subtype="fcc_sqs",
        target_x_Mo=0.25,
        generator_name="test",
        generator_version="1",
        config_payload={},
        extra_fields={"lattice_family": "fcc", "sqs_replicate": 0},
    )


def test_all_four_distortion_variants_are_generated():
    parent = _parent()
    variants = generate_distortions_for_parent(
        parent=parent, parent_structure_id="parent-id", config=production_config()
    )
    assert [v.subtype for v in variants] == list(DISTORTION_SUBTYPES)
    assert len(variants) == 4


def test_distortions_preserve_exact_composition():
    parent = _parent()
    parent_symbols = sorted(parent.atoms.get_chemical_symbols())
    for variant in generate_distortions_for_parent(
        parent=parent, parent_structure_id="parent-id", config=production_config()
    ):
        assert sorted(variant.atoms.get_chemical_symbols()) == parent_symbols
        assert variant.target_x_Mo == parent.target_x_Mo


def test_distortions_retain_parent_id_and_family():
    variants = generate_distortions_for_parent(
        parent=_parent(), parent_structure_id="parent-id", config=production_config()
    )
    for variant in variants:
        assert variant.parent_structure_id == "parent-id"
        assert variant.family == "distorted"
        assert variant.seed is not None


def test_volume_variants_achieve_the_intended_total_volume_ratio():
    config = production_config()
    parent = _parent()
    parent_volume = parent.atoms.get_volume()

    compressed = distort(parent.atoms, "volume_compressed", config, seed=1)
    expanded = distort(parent.atoms, "volume_expanded", config, seed=1)

    assert compressed.get_volume() / parent_volume == pytest.approx(
        config.distortions.volume_compressed, rel=1e-12
    )
    assert expanded.get_volume() / parent_volume == pytest.approx(
        config.distortions.volume_expanded, rel=1e-12
    )
    # Volume scale, not linear-axis scale.
    linear = config.distortions.volume_compressed ** (1 / 3)
    assert np.allclose(compressed.cell.array, parent.atoms.cell.array * linear)


def test_volume_variants_scale_positions_with_the_cell():
    config = production_config()
    parent = _parent()
    scaled = distort(parent.atoms, "volume_expanded", config, seed=1)
    assert np.allclose(
        scaled.get_scaled_positions(), parent.atoms.get_scaled_positions(), atol=1e-12
    )


def test_rattle_variant_is_deterministic_and_actually_moves_atoms():
    config = production_config()
    parent = _parent()
    first = distort(parent.atoms, "rattled", config, seed=12345)
    second = distort(parent.atoms, "rattled", config, seed=12345)
    different_seed = distort(parent.atoms, "rattled", config, seed=999)

    assert np.allclose(first.get_positions(), second.get_positions())
    assert not np.allclose(first.get_positions(), parent.atoms.get_positions())
    assert not np.allclose(first.get_positions(), different_seed.get_positions())
    # Cell is untouched by a pure rattle.
    assert np.allclose(first.cell.array, parent.atoms.cell.array)


def test_rattle_magnitude_is_consistent_with_the_configured_sigma():
    config = production_config()
    big_parent = bulk("Ni", "fcc", a=3.52, cubic=True) * (4, 4, 4)
    rattled = distort(big_parent, "rattled", config, seed=7)
    displacement = rattled.get_positions() - big_parent.get_positions()
    assert displacement.std() == pytest.approx(
        config.distortions.rattle_sigma_A, rel=0.25
    )


def test_strained_rattled_applies_a_symmetric_strain_and_changes_the_cell():
    config = production_config()
    parent = _parent()
    strained = distort(parent.atoms, "strained_rattled", config, seed=3)
    assert not np.allclose(strained.cell.array, parent.atoms.cell.array)

    strain = np.asarray(config.distortions.strain_matrix)
    assert np.allclose(strain, strain.T)
    assert np.max(np.abs(strain)) == pytest.approx(0.02)
    expected_cell = parent.atoms.cell.array @ (np.eye(3) + strain)
    assert np.allclose(strained.cell.array, expected_cell)


def test_distorted_structures_carry_no_constraints_and_stay_periodic():
    variants = generate_distortions_for_parent(
        parent=_parent(), parent_structure_id="parent-id", config=production_config()
    )
    for variant in variants:
        assert list(variant.atoms.constraints) == []
        assert all(variant.atoms.get_pbc())


def test_distortion_variants_are_mutually_distinct_structures():
    variants = generate_distortions_for_parent(
        parent=_parent(), parent_structure_id="parent-id", config=production_config()
    )
    ids = {portable_from_ase(v.atoms).structure_id for v in variants}
    assert len(ids) == len(variants)


def test_unknown_distortion_subtype_raises():
    with pytest.raises(ValueError):
        distort(_parent().atoms, "not_a_distortion", production_config(), seed=1)
