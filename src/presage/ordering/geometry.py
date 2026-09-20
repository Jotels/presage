"""Energy-blind structural helpers shared by the v3 generators.

Everything here is geometry and local chemistry -- distances under the
slab's in-plane periodicity, neighbour lists, Mo coordination counts. No
energy, no model, no outcome ever enters any function in this module,
which is what lets representative selection be audited as purely
structural.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

from presage.ensemble.surface.layers import metal_indices


def minimum_image_distance(cell: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """3D distance under xy periodicity (the slab normal is a vacuum axis)."""
    delta = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    best = float("inf")
    for na in (-1, 0, 1):
        for nb in (-1, 0, 1):
            shifted = delta + na * cell[0] + nb * cell[1]
            best = min(best, float(np.linalg.norm(shifted)))
    return best


def nearest_metal_distance(atoms: Atoms) -> float:
    """Shortest metal-metal distance in the slab (periodic in-plane)."""
    cell = atoms.get_cell().array
    positions = atoms.get_positions()
    metals = metal_indices(atoms)
    best = float("inf")
    for i_pos, i in enumerate(metals):
        for j in metals[i_pos + 1 :]:
            best = min(best, minimum_image_distance(cell, positions[i], positions[j]))
    return best


def neighbour_lists(
    atoms: Atoms, *, cutoff_A: float, indices: list[int] | None = None
) -> dict[int, list[int]]:
    """Metal neighbours of every metal atom within `cutoff_A`, sorted."""
    cell = atoms.get_cell().array
    positions = atoms.get_positions()
    metals = indices if indices is not None else metal_indices(atoms)
    neighbours: dict[int, list[int]] = {i: [] for i in metals}
    for i_pos, i in enumerate(metals):
        for j in metals[i_pos + 1 :]:
            if minimum_image_distance(cell, positions[i], positions[j]) <= cutoff_A:
                neighbours[i].append(j)
                neighbours[j].append(i)
    return {i: sorted(v) for i, v in neighbours.items()}


def species_neighbour_count(
    symbols: list[str], neighbours: dict[int, list[int]], index: int, species: str
) -> int:
    return sum(1 for j in neighbours.get(index, []) if symbols[j] == species)


def pair_distance(atoms: Atoms, i: int, j: int) -> float:
    positions = atoms.get_positions()
    return minimum_image_distance(atoms.get_cell().array, positions[i], positions[j])


def event_separation(
    atoms: Atoms, first: tuple[int, ...], second: tuple[int, ...]
) -> float:
    """Smallest distance between any atom of one event and any of another."""
    return min(pair_distance(atoms, i, j) for i in first for j in second)
