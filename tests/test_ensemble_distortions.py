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


# --- Multiple independent SQS parents (v2 capability) ----------------------


def _sqs(replicate: int, x_Mo: float = 0.25, lattice: str = "fcc"):
    """One SQS parent, tagged with its replicate index."""
    parent = _parent()
    parent.extra_fields = {"lattice_family": lattice, "sqs_replicate": replicate}
    parent.target_x_Mo = x_Mo
    parent.subtype = f"{lattice}_sqs"
    return (f"sqs-{lattice}-{x_Mo}-r{replicate}", parent)


def _ordered(name: str = "Ni4Mo"):
    parent = _parent()
    parent.family = "ordered"
    parent.subtype = name
    parent.extra_fields = {"lattice_family": "fcc"}
    return (f"ordered-{name}", parent)


def _config_with_parents(tmp_path, indices, *, replicates=3):
    from .ensemble_helpers import small_config

    return small_config(
        tmp_path,
        sqs={"replicates": replicates},
        distortions={"parent_sqs_replicate_indices": indices},
    )


def test_legacy_single_index_config_selects_exactly_one_sqs_parent():
    """Frozen behaviour: `parent_sqs_replicate_index: 0` and no list."""
    from presage.ensemble.generator import _distortion_parents

    sqs = [_sqs(0), _sqs(1), _sqs(0, x_Mo=0.50), _sqs(1, x_Mo=0.50)]
    config = production_config()
    assert config.distortions.parent_sqs_replicate_indices is None

    parents = _distortion_parents(sqs, [_ordered()], config)
    assert [pid for pid, _ in parents] == [
        "sqs-fcc-0.25-r0",
        "sqs-fcc-0.5-r0",
        "ordered-Ni4Mo",
    ]


def test_multi_parent_config_selects_every_requested_sqs_replicate(tmp_path):
    from presage.ensemble.generator import _distortion_parents

    sqs = [_sqs(r, x_Mo=x) for x in (0.25, 0.50) for r in (0, 1, 2)]
    config = _config_with_parents(tmp_path, [0, 1, 2])

    parents = _distortion_parents(sqs, [], config)
    assert [pid for pid, _ in parents] == [pid for pid, _ in sqs]

    # A subset is honoured exactly, and nothing else leaks in.
    subset = _distortion_parents(sqs, [], _config_with_parents(tmp_path, [0, 2]))
    assert [pid for pid, _ in subset] == [
        "sqs-fcc-0.25-r0",
        "sqs-fcc-0.25-r2",
        "sqs-fcc-0.5-r0",
        "sqs-fcc-0.5-r2",
    ]


def test_ordered_anchors_are_included_once_not_once_per_sqs_parent(tmp_path):
    """An ordered anchor is crystallographically unique: replicating it
    would be fake independence, not coverage."""
    from presage.ensemble.generator import _distortion_parents

    sqs = [_sqs(r) for r in (0, 1, 2)]
    ordered = [_ordered("Ni4Mo"), _ordered("Ni3Mo")]
    parents = _distortion_parents(
        sqs, ordered, _config_with_parents(tmp_path, [0, 1, 2])
    )

    ids = [pid for pid, _ in parents]
    assert ids.count("ordered-Ni4Mo") == 1
    assert ids.count("ordered-Ni3Mo") == 1
    assert len(parents) == len(sqs) + len(ordered)


def test_every_selected_sqs_parent_gets_the_same_frozen_distortion_modes(tmp_path):
    from presage.ensemble.generator import _distortion_parents

    config = _config_with_parents(tmp_path, [0, 1, 2])
    parents = _distortion_parents([_sqs(r) for r in (0, 1, 2)], [], config)
    assert len(parents) == 3

    by_parent = {}
    for parent_id, parent in parents:
        variants = generate_distortions_for_parent(
            parent=parent, parent_structure_id=parent_id, config=config
        )
        # The frozen mode set, unchanged, for every parent.
        assert [v.subtype for v in variants] == list(DISTORTION_SUBTYPES)
        # Provenance points at the ACTUAL SQS parent structure.
        assert {v.parent_structure_id for v in variants} == {parent_id}
        by_parent[parent_id] = variants

    # No new mode was introduced anywhere.
    assert {v.subtype for variants in by_parent.values() for v in variants} == set(
        DISTORTION_SUBTYPES
    )

    # Independent parents get independent seeds, so nothing collapses.
    seeds = [v.seed for variants in by_parent.values() for v in variants]
    assert len(set(seeds)) == len(seeds)


def test_multi_parent_distortion_generation_is_deterministic(tmp_path):
    from presage.ensemble.generator import _distortion_parents

    config = _config_with_parents(tmp_path, [0, 1, 2])

    def run():
        parents = _distortion_parents([_sqs(r) for r in (0, 1, 2)], [], config)
        return [
            (pid, v.subtype, v.seed, portable_from_ase(v.atoms).structure_id)
            for pid, parent in parents
            for v in generate_distortions_for_parent(
                parent=parent, parent_structure_id=pid, config=config
            )
        ]

    assert run() == run()
