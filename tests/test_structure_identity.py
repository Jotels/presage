from __future__ import annotations

import pytest
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms, FixBondLength, FixCartesian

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



def test_fixcartesian_mask_affects_id():
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    a = atoms.copy()
    b = atoms.copy()
    a.set_constraint(FixCartesian([0], mask=[False, False, True]))
    b.set_constraint(FixCartesian([0], mask=[True, False, False]))
    assert portable_from_ase(a).structure_id != portable_from_ase(b).structure_id


def test_fixatoms_plus_fixcartesian_round_trip_is_exact():
    atoms = bulk("Cu", "fcc") * (3, 1, 1)
    atoms.set_constraint(
        [
            FixAtoms(indices=[0]),
            FixCartesian([1, 2], mask=[False, False, True]),
        ]
    )
    structure = portable_from_ase(atoms)
    reconstructed = portable_to_ase(structure)
    restructured = portable_from_ase(reconstructed)

    assert restructured.structure_id == structure.structure_id
    assert len(reconstructed.constraints) == 2
    assert isinstance(reconstructed.constraints[0], FixAtoms)
    assert list(reconstructed.constraints[0].get_indices()) == [0]
    assert isinstance(reconstructed.constraints[1], FixCartesian)
    assert list(reconstructed.constraints[1].get_indices()) == [1, 2]
    assert list(reconstructed.constraints[1].mask) == [False, False, True]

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


def test_valid_json_round_trip_validates_cleanly():
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.set_constraint(FixAtoms(indices=[0]))
    structure = portable_from_ase(atoms)

    from presage.structures.model import PortableStructure

    round_tripped = PortableStructure.model_validate_json(structure.model_dump_json())
    assert round_tripped.structure_id == structure.structure_id


def test_tampered_position_with_stale_structure_id_is_rejected():
    from pydantic import ValidationError

    from presage.structures.model import PortableStructure

    atoms = bulk("Cu", "fcc")
    structure = portable_from_ase(atoms)
    raw = structure.model_dump()
    raw["positions_A"][0][0] += 1.0  # tamper, leave structure_id stale

    with pytest.raises(ValidationError):
        PortableStructure.model_validate(raw)


def test_tampered_atomic_number_with_stale_structure_id_is_rejected():
    from pydantic import ValidationError

    from presage.structures.model import PortableStructure

    atoms = bulk("Cu", "fcc")
    structure = portable_from_ase(atoms)
    raw = structure.model_dump()
    raw["atomic_numbers"][0] = 79  # tamper (Cu -> Au), leave structure_id stale

    with pytest.raises(ValidationError):
        PortableStructure.model_validate(raw)


def test_fixatoms_index_out_of_range_is_rejected():
    from pydantic import ValidationError

    from presage.structures.identity import compute_structure_id
    from presage.structures.model import FixAtomsSpec, PortableStructure

    atomic_numbers = [29]
    positions_A = [[0.0, 0.0, 0.0]]
    cell_A = [[3.6, 0.0, 0.0], [0.0, 3.6, 0.0], [0.0, 0.0, 3.6]]
    pbc = [True, True, True]
    constraints = [FixAtomsSpec(indices=[5])]  # only 1 atom (index 0) exists
    structure_id = compute_structure_id(
        atomic_numbers=atomic_numbers,
        positions_A=positions_A,
        cell_A=cell_A,
        pbc=pbc,
        constraints=[c.model_dump() for c in constraints],
    )

    with pytest.raises(ValidationError):
        PortableStructure(
            structure_id=structure_id,
            atomic_numbers=atomic_numbers,
            positions_A=positions_A,
            cell_A=cell_A,
            pbc=pbc,
            constraints=constraints,
            formula="Cu",
            n_atoms=1,
        )


def test_fixatoms_negative_index_is_rejected():
    from pydantic import ValidationError

    from presage.structures.model import FixAtomsSpec

    with pytest.raises(ValidationError):
        FixAtomsSpec(indices=[-1])


def test_fixatoms_duplicate_indices_rejected():
    from pydantic import ValidationError

    from presage.structures.model import FixAtomsSpec

    with pytest.raises(ValidationError):
        FixAtomsSpec(indices=[0, 0])
