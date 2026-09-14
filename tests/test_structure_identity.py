from __future__ import annotations

import pytest
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms, FixBondLength

from presage.errors import UnsupportedConstraintError
from presage.structures.model import (
    portable_from_ase,
    portable_to_ase,
    recompute_structure_id,
)


def _cu() -> Atoms:
    return bulk("Cu", "fcc")


def test_same_structure_gives_same_id():
    a = _cu()
    b = _cu()
    assert portable_from_ase(a).structure_id == portable_from_ase(b).structure_id


def test_small_position_change_gives_different_id():
    a = _cu()
    b = _cu()
    b.positions[0][0] += 1e-3
    assert portable_from_ase(a).structure_id != portable_from_ase(b).structure_id


def test_below_precision_noise_does_not_change_id():
    a = _cu()
    b = _cu()
    b.positions[0][0] += 1e-10  # well below the 1e-8 A precision
    assert portable_from_ase(a).structure_id == portable_from_ase(b).structure_id


def test_cell_change_gives_different_id():
    a = _cu()
    b = _cu()
    b.set_cell(b.cell * 1.01, scale_atoms=False)
    assert portable_from_ase(a).structure_id != portable_from_ase(b).structure_id


def test_species_change_gives_different_id():
    a = bulk("Cu", "fcc")
    b = bulk("Ni", "fcc")
    assert portable_from_ase(a).structure_id != portable_from_ase(b).structure_id


def test_pbc_change_gives_different_id():
    a = _cu()
    b = _cu()
    b.set_pbc([True, True, False])
    assert portable_from_ase(a).structure_id != portable_from_ase(b).structure_id


def test_fixatoms_indices_affect_id():
    a = bulk("Cu", "fcc") * (2, 1, 1)
    b = a.copy()
    a.set_constraint(FixAtoms(indices=[0]))
    b.set_constraint(FixAtoms(indices=[1]))
    assert portable_from_ase(a).structure_id != portable_from_ase(b).structure_id


def test_fixatoms_index_order_does_not_affect_id():
    a = bulk("Cu", "fcc") * (3, 1, 1)
    b = a.copy()
    a.set_constraint(FixAtoms(indices=[0, 2]))
    b.set_constraint(FixAtoms(indices=[2, 0]))
    assert portable_from_ase(a).structure_id == portable_from_ase(b).structure_id


def test_no_constraint_differs_from_fixatoms():
    a = bulk("Cu", "fcc") * (2, 1, 1)
    b = a.copy()
    b.set_constraint(FixAtoms(indices=[0]))
    assert portable_from_ase(a).structure_id != portable_from_ase(b).structure_id


def test_unsupported_constraint_fails_explicitly():
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.set_constraint(FixBondLength(0, 1))
    with pytest.raises(UnsupportedConstraintError):
        portable_from_ase(atoms)


def test_atom_ordering_changes_id_reordering_is_not_deduplicated():
    """Documents the exact-representation policy: atom order matters, and
    reordered-but-equivalent structures are NOT required to share an ID."""
    a = bulk("Cu", "fcc") * (1, 1, 2)
    b = a.copy()
    # Reverse atom order -- same physical structure, different representation.
    b = b[::-1]
    assert portable_from_ase(a).structure_id != portable_from_ase(b).structure_id


def test_round_trip_reconstruction_preserves_structure_and_constraints():
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.set_constraint(FixAtoms(indices=[1]))
    structure = portable_from_ase(atoms)

    reconstructed = portable_to_ase(structure)
    restructured = portable_from_ase(reconstructed)

    assert restructured.structure_id == structure.structure_id
    assert len(reconstructed.constraints) == 1
    assert isinstance(reconstructed.constraints[0], FixAtoms)
    assert list(reconstructed.constraints[0].get_indices()) == [1]


def test_recompute_structure_id_matches_original():
    atoms = bulk("Cu", "fcc")
    structure = portable_from_ase(atoms)
    assert recompute_structure_id(structure) == structure.structure_id
