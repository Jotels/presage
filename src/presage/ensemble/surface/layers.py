"""Metal-layer detection, constraints, and layer composition analysis.

Layer detection is SEED-ANCHORED: a new layer starts when an atom lies
more than `tolerance` above the z of the atom that *seeded* the current
layer, not above its immediate predecessor. A chained
"gap-to-previous-atom" rule collapses finely layered ordered slabs into a
single layer (and would then fix every atom in the slab), which is why the
seeded rule is used here.

CONSTRAINT POLICY: every slab carries exactly ONE consolidated ASE
`FixAtoms`. PR2's exact structure identity does not preserve multiple
separate `FixAtoms` objects as distinct objects on round-trip, so PR4
never emits more than one.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

METAL_SPECIES = ("Ni", "Mo")


class LayerDetectionError(RuntimeError):
    """Raised when a slab's metal layering cannot be resolved as requested."""


def metal_indices(atoms: Atoms) -> list[int]:
    """Indices of metal (Ni/Mo) atoms, in ASE order."""
    return [i for i, s in enumerate(atoms.get_chemical_symbols()) if s in METAL_SPECIES]


def adsorbate_indices(atoms: Atoms) -> list[int]:
    """Indices of everything that is not a metal atom (adsorbates, water)."""
    return [
        i for i, s in enumerate(atoms.get_chemical_symbols()) if s not in METAL_SPECIES
    ]


def detect_metal_layers(atoms: Atoms, tolerance_A: float) -> list[list[int]]:
    """Metal layers ordered bottom -> top, each a list of atom indices."""
    indices = metal_indices(atoms)
    if not indices:
        raise LayerDetectionError("structure contains no metal atoms")
    z = atoms.get_positions()[:, 2]
    ordered = sorted(indices, key=lambda i: (z[i], i))

    layers: list[list[int]] = []
    current = [ordered[0]]
    seed_z = z[ordered[0]]
    for index in ordered[1:]:
        if z[index] - seed_z <= tolerance_A:
            current.append(index)
        else:
            layers.append(sorted(current))
            current = [index]
            seed_z = z[index]
    layers.append(sorted(current))
    return layers


def coalesce_layers(layers: list[list[int]], n_target: int) -> list[list[int]]:
    """Merge consecutive fine z-levels into `n_target` equal groups.

    Used for stepped surfaces (ASE `fcc211` emits no layer tags and its
    terraces split each crystallographic layer into several z-levels).
    Fails loudly rather than silently mis-grouping.
    """
    if n_target <= 0:
        raise LayerDetectionError("n_target must be positive")
    if len(layers) == n_target:
        return layers
    if len(layers) % n_target != 0:
        raise LayerDetectionError(
            f"cannot coalesce {len(layers)} detected z-levels into {n_target} "
            "layers: not divisible"
        )
    per_group = len(layers) // n_target
    return [
        sorted(
            i for layer in layers[g * per_group : (g + 1) * per_group] for i in layer
        )
        for g in range(n_target)
    ]


def bottom_layers_within_thickness(
    atoms: Atoms, layers: list[list[int]], thickness_A: float
) -> int:
    """How many bottom layers fall within `thickness_A` of the lowest metal
    atom. Always at least one layer."""
    z = atoms.get_positions()[:, 2]
    z_min = min(z[i] for layer in layers for i in layer)
    count = 0
    for layer in layers:
        if min(z[i] for i in layer) - z_min <= thickness_A:
            count += 1
        else:
            break
    return max(1, count)


def apply_single_fixatoms(atoms: Atoms, fixed_indices: list[int]) -> None:
    """Install exactly ONE consolidated `FixAtoms` constraint in place."""
    atoms.set_constraint()
    if fixed_indices:
        atoms.set_constraint(
            FixAtoms(indices=sorted(set(int(i) for i in fixed_indices)))
        )


def fixed_indices_of(atoms: Atoms) -> list[int]:
    """The single FixAtoms index set, or [] when unconstrained."""
    constraints = list(atoms.constraints)
    if not constraints:
        return []
    if len(constraints) != 1 or not isinstance(constraints[0], FixAtoms):
        raise LayerDetectionError(
            "PR4 slabs must carry exactly one consolidated FixAtoms constraint"
        )
    return sorted(int(i) for i in constraints[0].get_indices())


def x_mo_of(atoms: Atoms, indices: list[int]) -> float:
    """Mo atomic fraction over the given metal indices."""
    symbols = atoms.get_chemical_symbols()
    selected = [symbols[i] for i in indices if symbols[i] in METAL_SPECIES]
    if not selected:
        return 0.0
    return selected.count("Mo") / len(selected)


def layer_composition_summary(
    atoms: Atoms, layers: list[list[int]]
) -> list[dict[str, float | int]]:
    """Per-layer composition, ordered bottom -> top."""
    symbols = atoms.get_chemical_symbols()
    summary: list[dict[str, float | int]] = []
    for position, layer in enumerate(layers):
        species = [symbols[i] for i in layer]
        n_mo = species.count("Mo")
        summary.append(
            {
                "layer_index_from_bottom": position,
                "n_atoms": len(layer),
                "n_Ni": species.count("Ni"),
                "n_Mo": n_mo,
                "x_Mo": round(n_mo / len(layer), 8) if layer else 0.0,
            }
        )
    return summary


def surface_area_A2(atoms: Atoms) -> float:
    """In-plane (xy) cell area."""
    cell = atoms.get_cell().array
    return float(np.linalg.norm(np.cross(cell[0], cell[1])))


def vacuum_thickness_A(atoms: Atoms) -> float:
    """Free space along z between the topmost atom and the top of the cell."""
    cell = atoms.get_cell().array
    z = atoms.get_positions()[:, 2]
    return float(cell[2][2] - (z.max() - z.min()))


def top_layer_indices(layers: list[list[int]]) -> list[int]:
    return layers[-1]


def second_layer_indices(layers: list[list[int]]) -> list[int]:
    return layers[-2] if len(layers) >= 2 else []
