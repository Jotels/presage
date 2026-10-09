"""Typed, portable atomic structure representation.

`PortableStructure` is the authoritative, JSON-serializable representation
used to reconstruct an ASE `Atoms` object bit-for-bit (up to the fixed
structure-identity precision). EXTXYZ files written alongside it are a
human-readable/interoperable convenience artifact only -- they are never
the authoritative source for reconstruction.

Units: positions and cell in Angstrom (see docs/uma_execution_contract.md).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from pydantic import BaseModel, ConfigDict, model_validator

from presage.errors import UnsupportedConstraintError
from presage.structures.identity import canonical_float, compute_structure_id

STRUCTURE_SCHEMA_VERSION = 1


class FixAtomsSpec(BaseModel):
    """Portable representation of `ase.constraints.FixAtoms`."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["FixAtoms"] = "FixAtoms"
    indices: list[int]

    @model_validator(mode="after")
    def _check_indices(self) -> FixAtomsSpec:
        if any(i < 0 for i in self.indices):
            raise ValueError(f"FixAtoms indices must be non-negative: {self.indices}")
        if len(set(self.indices)) != len(self.indices):
            raise ValueError(
                f"FixAtoms indices must not contain duplicates: {self.indices}"
            )
        return self


class FixCartesianSpec(BaseModel):
    """Portable representation of `ase.constraints.FixCartesian`.

    `mask=(True, False, True)` means x/z are fixed while y remains free,
    exactly matching ASE's semantics.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["FixCartesian"] = "FixCartesian"
    indices: list[int]
    mask: list[bool]

    @model_validator(mode="after")
    def _check_payload(self) -> FixCartesianSpec:
        if any(i < 0 for i in self.indices):
            raise ValueError(
                f"FixCartesian indices must be non-negative: {self.indices}"
            )
        if len(set(self.indices)) != len(self.indices):
            raise ValueError(
                "FixCartesian indices must not contain duplicates: "
                f"{self.indices}"
            )
        if len(self.mask) != 3:
            raise ValueError(
                f"FixCartesian mask must have length 3, got {self.mask}"
            )
        return self


# Supported portable constraint types. Extend deliberately, not implicitly:
# an unsupported constraint must fail loudly (see `portable_from_ase`),
# never be silently dropped.
ConstraintSpec = FixAtomsSpec | FixCartesianSpec


class PortableStructure(BaseModel):
    """Authoritative, portable structure representation.

    Sufficient on its own to reconstruct an equivalent `ase.Atoms` object
    via `to_ase`.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = STRUCTURE_SCHEMA_VERSION
    structure_id: str
    atomic_numbers: list[int]
    positions_A: list[list[float]]
    cell_A: list[list[float]]
    pbc: list[bool]
    constraints: list[ConstraintSpec]
    formula: str
    n_atoms: int

    @model_validator(mode="after")
    def _check_shapes(self) -> PortableStructure:
        n = len(self.atomic_numbers)
        if self.n_atoms != n:
            raise ValueError(f"n_atoms={self.n_atoms} does not match {n} atoms")
        if len(self.positions_A) != n:
            raise ValueError("positions_A length does not match n_atoms")
        if any(len(row) != 3 for row in self.positions_A):
            raise ValueError("positions_A rows must have length 3")
        if len(self.cell_A) != 3 or any(len(row) != 3 for row in self.cell_A):
            raise ValueError("cell_A must be a 3x3 matrix")
        if len(self.pbc) != 3:
            raise ValueError("pbc must have length 3")
        for constraint in self.constraints:
            out_of_range = [i for i in constraint.indices if i >= n]
            if out_of_range:
                raise ValueError(
                    f"FixAtoms indices {out_of_range} are out of range for n_atoms={n}"
                )
        return self

    @model_validator(mode="after")
    def _check_structure_id_consistency(self) -> PortableStructure:
        """`PortableStructure` is documented as authoritative: deserializing
        JSON whose fields were tampered with (or corrupted) while leaving
        the old `structure_id` in place must be rejected, not silently
        trusted. Recompute the ID from the scientifically relevant fields
        and require it to match what is stored.

        `portable_from_ase` computes `structure_id` from the exact same
        fields before constructing this model, so normal creation always
        validates cleanly here.
        """
        recomputed = compute_structure_id(
            atomic_numbers=self.atomic_numbers,
            positions_A=self.positions_A,
            cell_A=self.cell_A,
            pbc=self.pbc,
            constraints=[c.model_dump() for c in self.constraints],
        )
        if recomputed != self.structure_id:
            raise ValueError(
                "structure_id does not match the structure's own fields "
                f"(stored={self.structure_id!r}, recomputed={recomputed!r}). "
                "This PortableStructure has been tampered with or "
                "corrupted."
            )
        return self


def _extract_constraints(atoms: Atoms) -> list[ConstraintSpec]:
    specs: list[ConstraintSpec] = []
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            specs.append(
                FixAtomsSpec(indices=[int(i) for i in constraint.get_indices()])
            )
        elif isinstance(constraint, FixCartesian):
            specs.append(
                FixCartesianSpec(
                    indices=[int(i) for i in constraint.get_indices()],
                    mask=[bool(v) for v in constraint.mask.tolist()],
                )
            )
        else:
            raise UnsupportedConstraintError(
                "Unsupported ASE constraint type "
                f"{type(constraint).__name__!r}. PRESAGE currently supports "
                "ase.constraints.FixAtoms and FixCartesian; add explicit "
                "support before using this constraint type."
            )
    return specs


def portable_from_ase(atoms: Atoms) -> PortableStructure:
    """Build a `PortableStructure` from an ASE `Atoms` object.

    Raises `UnsupportedConstraintError` if `atoms` carries a constraint
    type other than `FixAtoms` or `FixCartesian` -- constraints are never
    silently dropped.
    """
    atomic_numbers = [int(z) for z in atoms.get_atomic_numbers()]
    positions_A = [
        [canonical_float(c) for c in row] for row in atoms.get_positions().tolist()
    ]
    cell_A = [[canonical_float(c) for c in row] for row in atoms.get_cell().tolist()]
    pbc = [bool(p) for p in atoms.get_pbc().tolist()]
    constraints = _extract_constraints(atoms)

    structure_id = compute_structure_id(
        atomic_numbers=atomic_numbers,
        positions_A=positions_A,
        cell_A=cell_A,
        pbc=pbc,
        constraints=[c.model_dump() for c in constraints],
    )

    return PortableStructure(
        structure_id=structure_id,
        atomic_numbers=atomic_numbers,
        positions_A=positions_A,
        cell_A=cell_A,
        pbc=pbc,
        constraints=constraints,
        formula=atoms.get_chemical_formula(),
        n_atoms=len(atoms),
    )


def portable_to_ase(structure: PortableStructure) -> Atoms:
    """Reconstruct an ASE `Atoms` object from a `PortableStructure`."""
    atoms = Atoms(
        numbers=structure.atomic_numbers,
        positions=np.array(structure.positions_A, dtype=float),
        cell=np.array(structure.cell_A, dtype=float),
        pbc=structure.pbc,
    )
    constraints = []
    for constraint in structure.constraints:
        if isinstance(constraint, FixAtomsSpec):
            constraints.append(FixAtoms(indices=constraint.indices))
        elif isinstance(constraint, FixCartesianSpec):
            constraints.append(
                FixCartesian(constraint.indices, mask=constraint.mask)
            )
        else:  # pragma: no cover - exhaustive with current ConstraintSpec union
            raise UnsupportedConstraintError(
                f"Unsupported constraint spec type {type(constraint).__name__!r}"
            )
    if constraints:
        atoms.set_constraint(constraints)
    return atoms


def recompute_structure_id(structure: PortableStructure) -> str:
    """Recompute the structure ID from a `PortableStructure`'s fields, for
    verifying that a loaded/deserialized structure was not tampered with or
    corrupted."""
    return compute_structure_id(
        atomic_numbers=structure.atomic_numbers,
        positions_A=structure.positions_A,
        cell_A=structure.cell_A,
        pbc=structure.pbc,
        constraints=[c.model_dump() for c in structure.constraints],
    )
