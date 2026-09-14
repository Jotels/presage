"""Deterministic sanity validation for surface/interface structures.

Distances are checked PER CONTACT CLASS, never against one naive global
floor: an intended covalent O-H bond is ~1 A and must not be flagged as a
collision, while a metal-metal contact at that distance would be
pathological.

  metal-metal            : hard floor from config
  adsorbate/solvent-metal: initial-geometry floor from config
  unrelated nonbonded    : floor from config, excluding bonded O-H pairs
  water internal O-H     : validated as a molecular bond range
"""

from __future__ import annotations

import json
import math

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.layers import (
    METAL_SPECIES,
    adsorbate_indices,
    metal_indices,
    vacuum_thickness_A,
)
from presage.ensemble.surface.records import SurfaceGenerationIssue
from presage.ensemble.surface.water import water_internal_geometry_ok


def _pair_distances(atoms: Atoms, group_a: list[int], group_b: list[int]) -> float:
    """Smallest periodic (xy) distance between two index groups."""
    if not group_a or not group_b:
        return math.inf
    cell = atoms.get_cell().array
    positions = atoms.get_positions()
    best = math.inf
    for i in group_a:
        for j in group_b:
            if i == j:
                continue
            delta = positions[j] - positions[i]
            for na in (-1, 0, 1):
                for nb in (-1, 0, 1):
                    shifted = delta + na * cell[0] + nb * cell[1]
                    best = min(best, float(np.linalg.norm(shifted)))
    return best


def min_metal_metal_distance(atoms: Atoms) -> float:
    metals = metal_indices(atoms)
    return _pair_distances(atoms, metals, metals)


def min_adsorbate_metal_distance(atoms: Atoms) -> float:
    return _pair_distances(atoms, adsorbate_indices(atoms), metal_indices(atoms))


def molecule_groups(atoms: Atoms, *, bond_max_A: float) -> dict[int, int]:
    """Map each light (non-metal) atom index to a molecule group id.

    Each H is attached to its nearest O within bonding range; everything
    else is its own group. Intramolecular pairs must be excluded from
    overlap checks: a correctly built water has an INTENDED H...H distance
    of ~1.52 A, which is not a collision.
    """
    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    oxygens = [i for i, s in enumerate(symbols) if s == "O"]
    groups: dict[int, int] = {index: index for index in adsorbate_indices(atoms)}
    for index in adsorbate_indices(atoms):
        if symbols[index] != "H" or not oxygens:
            continue
        nearest = min(
            oxygens,
            key=lambda o: float(np.linalg.norm(positions[o] - positions[index])),
        )
        if float(np.linalg.norm(positions[nearest] - positions[index])) <= bond_max_A:
            groups[index] = nearest
    return groups


def min_nonbonded_distance(atoms: Atoms, *, bond_max_A: float) -> float:
    """Smallest distance between light atoms of DIFFERENT molecules.

    Intramolecular contacts (a water's own O-H bonds and its H...H
    separation) are intended geometry, not overlaps, so they are excluded.
    """
    cell = atoms.get_cell().array
    positions = atoms.get_positions()
    light = adsorbate_indices(atoms)
    groups = molecule_groups(atoms, bond_max_A=bond_max_A)
    best = math.inf
    for a_index, i in enumerate(light):
        for j in light[a_index + 1 :]:
            if groups.get(i) == groups.get(j):
                continue
            delta = positions[j] - positions[i]
            distance = math.inf
            for na in (-1, 0, 1):
                for nb in (-1, 0, 1):
                    shifted = delta + na * cell[0] + nb * cell[1]
                    distance = min(distance, float(np.linalg.norm(shifted)))
            best = min(best, distance)
    return best


def validate_surface_structure(
    *,
    atoms: Atoms,
    family: str,
    subtype: str,
    config: SurfaceEnsembleConfig,
    expect_constraint: bool = True,
    fixed_indices: list[int] | None = None,
    structure_id: str | None = None,
) -> list[SurfaceGenerationIssue]:
    """Run every sanity check; one issue per violation."""
    sanity = config.sanity
    issues: list[SurfaceGenerationIssue] = []

    def fail(code: str, message: str, **details: object) -> None:
        issues.append(
            SurfaceGenerationIssue(
                issue_code=code,
                severity="error",
                message=message,
                family=family,
                subtype=subtype,
                structure_id=structure_id,
                details_json=json.dumps(details, sort_keys=True, default=str)
                if details
                else None,
            )
        )

    if len(atoms) == 0:
        fail("empty_structure", "structure contains no atoms")
        return issues
    if len(atoms) > sanity.max_atoms_per_structure:
        fail(
            "structure_too_large",
            f"{len(atoms)} atoms exceeds the {sanity.max_atoms_per_structure} cap",
        )

    symbols = set(atoms.get_chemical_symbols())
    has_light = bool(symbols - set(METAL_SPECIES))
    allowed = set(
        sanity.allowed_interface_species if has_light else sanity.allowed_metal_species
    )
    unexpected = sorted(symbols - allowed)
    if unexpected:
        fail(
            "unexpected_species", f"structure contains {unexpected}", species=unexpected
        )

    pbc = list(bool(p) for p in atoms.get_pbc())
    if pbc != [True, True, False]:
        fail(
            "unexpected_pbc",
            f"surface structures must be periodic in xy and open along z, got {pbc}",
        )

    positions = atoms.get_positions()
    cell = atoms.get_cell().array
    if not np.all(np.isfinite(positions)):
        fail("non_finite_positions", "structure has NaN/inf positions")
    if not np.all(np.isfinite(cell)):
        fail("non_finite_cell", "structure has NaN/inf cell vectors")

    volume = float(abs(np.linalg.det(cell)))
    if not math.isfinite(volume) or volume <= 0.0:
        fail(
            "non_positive_volume", f"cell volume must be positive and finite: {volume}"
        )

    vacuum = vacuum_thickness_A(atoms)
    if vacuum < sanity.min_vacuum_A:
        fail(
            "insufficient_vacuum",
            f"only {vacuum:.2f} A of vacuum along z, need >= {sanity.min_vacuum_A}",
            vacuum_A=vacuum,
        )

    constraints = list(atoms.constraints)
    if expect_constraint:
        if len(constraints) != 1:
            fail(
                "unexpected_constraint_count",
                "surface slabs must carry exactly one consolidated FixAtoms, found "
                f"{len(constraints)}",
            )
        elif not isinstance(constraints[0], FixAtoms):
            fail(
                "unexpected_constraint_type",
                f"expected FixAtoms, found {type(constraints[0]).__name__}",
            )
        else:
            actual = sorted(int(i) for i in constraints[0].get_indices())
            light = set(adsorbate_indices(atoms))
            fixed_light = sorted(set(actual) & light)
            if fixed_light:
                fail(
                    "fixed_adsorbate_atoms",
                    f"adsorbate/water atoms must never be fixed, found {fixed_light}",
                )
            if fixed_indices is not None and actual != sorted(set(fixed_indices)):
                fail(
                    "unexpected_fixed_atoms",
                    "the FixAtoms set does not match the recorded bottom "
                    "substrate layers",
                )
    elif constraints:
        fail("unexpected_constraint", "this structure should carry no constraint")

    if math.isfinite(volume) and volume > 0 and np.all(np.isfinite(positions)):
        metal_metal = min_metal_metal_distance(atoms)
        if metal_metal < sanity.min_metal_metal_A:
            fail(
                "metal_metal_too_close",
                f"minimum metal-metal distance {metal_metal:.3f} A is below "
                f"{sanity.min_metal_metal_A} A",
                min_metal_metal_A=metal_metal,
            )
        if has_light:
            adsorbate_metal = min_adsorbate_metal_distance(atoms)
            if adsorbate_metal < sanity.min_adsorbate_metal_A:
                fail(
                    "adsorbate_metal_too_close",
                    f"minimum adsorbate/solvent-metal distance "
                    f"{adsorbate_metal:.3f} A is below "
                    f"{sanity.min_adsorbate_metal_A} A",
                    min_adsorbate_metal_A=adsorbate_metal,
                )
            nonbonded = min_nonbonded_distance(
                atoms, bond_max_A=sanity.water_OH_bond_max_A
            )
            if nonbonded < sanity.min_nonbonded_A:
                fail(
                    "nonbonded_overlap",
                    f"minimum unrelated nonbonded distance {nonbonded:.3f} A is "
                    f"below {sanity.min_nonbonded_A} A",
                    min_nonbonded_A=nonbonded,
                )
            if not water_internal_geometry_ok(
                atoms,
                bond_min_A=sanity.water_OH_bond_min_A,
                bond_max_A=sanity.water_OH_bond_max_A,
            ):
                fail(
                    "implausible_OH_bond",
                    "an O-H bond falls outside the configured molecular range",
                )

    return issues
