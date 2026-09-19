"""Periodic nearest-neighbour ORDER statistics. No chemical bond cutoff.

WHY THIS MODULE EXISTS AT ALL. The obvious way to get neighbour distances
out of an `Atoms` object -- `atoms.get_all_distances(mic=True)` -- is
conceptually wrong for a periodic crystal: it only ever compares the atoms
STORED in the cell. A one-atom fcc primitive cell has twelve nearest
neighbours, every one of them a periodic replica of the single stored
atom, and `get_all_distances` reports exactly one distance: zero. Every
quantity in this module is therefore built on ASE's periodic neighbour
list, which enumerates images.

THE SEARCH RADIUS IS NOT A BOND CUTOFF. PRESAGE has no independent
physical bond-length criterion for Ni-Mo, so none is invented. A radius is
used purely as a numerical collection window and is expanded
deterministically until the requested ORDER statistic is fully determined
(every centre has at least k neighbours of the requested class). Only the
ORDER of the collected distances is then used, never whether a distance
falls inside or outside the window -- so the answer is independent of the
radius that happened to be needed, which
`tests/test_analysis_geometry.py` pins directly.

The expansion is bounded. If the requested order cannot be established
within `search_radii()`, the caller is told so (`requirement_met=False`)
and must record an issue rather than report a truncated statistic.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

# Deterministic collection policy. 6 A is already generous for a metal
# (an fcc first shell sits near 2.5 A and the twelfth neighbour well
# inside 6 A); the expansion exists for dilute species pairs and for
# unusually large cells, not for bonding decisions.
NEIGHBOUR_INITIAL_RADIUS_A = 6.0
NEIGHBOUR_RADIUS_EXPANSION_FACTOR = 1.5
NEIGHBOUR_MAX_RADIUS_A = 30.0
NEIGHBOUR_MAX_EXPANSIONS = 4

# The neighbour orders every k-nearest statistic in this package uses.
NEIGHBOUR_ORDER_K = 12


def search_radii() -> tuple[float, ...]:
    """The fixed, deterministic sequence of collection radii (Angstrom)."""
    radii = [NEIGHBOUR_INITIAL_RADIUS_A]
    for _ in range(NEIGHBOUR_MAX_EXPANSIONS):
        nxt = min(
            radii[-1] * NEIGHBOUR_RADIUS_EXPANSION_FACTOR, NEIGHBOUR_MAX_RADIUS_A
        )
        if nxt <= radii[-1]:
            break
        radii.append(nxt)
    return tuple(radii)


@dataclass(frozen=True)
class NeighbourShells:
    """Per-centre neighbour distances, ascending, periodic images included.

    `distances_A[n]` and `neighbour_indices[n]` describe centre
    `centres[n]`; they are aligned and sorted by distance. A centre's own
    periodic replicas are legitimate neighbours and are present whenever
    the centre also belongs to the neighbour class.
    """

    centres: tuple[int, ...]
    distances_A: tuple[np.ndarray, ...]
    neighbour_indices: tuple[np.ndarray, ...]
    search_radius_A: float
    requirement_met: bool

    def __len__(self) -> int:
        return len(self.centres)

    def kth_distances(self, k: int) -> np.ndarray | None:
        """Distance to the k-th nearest neighbour of every centre (k>=1).

        `None` when any centre has fewer than `k` collected neighbours:
        a partially defined order statistic is never averaged.
        """
        if not self.centres or any(len(d) < k for d in self.distances_A):
            return None
        return np.array([d[k - 1] for d in self.distances_A], dtype=float)

    def first_k_means(self, k: int) -> np.ndarray | None:
        """Mean of each centre's k nearest neighbour distances."""
        if not self.centres or any(len(d) < k for d in self.distances_A):
            return None
        return np.array([float(np.mean(d[:k])) for d in self.distances_A], dtype=float)

    def first_k_fraction(self, k: int, member: np.ndarray) -> np.ndarray | None:
        """Fraction of each centre's k nearest neighbours satisfying `member`.

        `member` is a boolean array over ALL atoms of the parent
        structure, so the caller states the chemistry and this module
        only counts.
        """
        if not self.centres or any(len(d) < k for d in self.distances_A):
            return None
        return np.array(
            [float(np.mean(member[j[:k]])) for j in self.neighbour_indices],
            dtype=float,
        )

    def nearest_of(self, member: np.ndarray) -> np.ndarray | None:
        """Each centre's nearest neighbour that satisfies `member`.

        `None` when any centre has no such neighbour inside the collected
        window -- the caller then knows the statistic is undetermined
        rather than quietly averaging over a subset of centres.
        """
        if not self.centres:
            return None
        values: list[float] = []
        for distances, indices in zip(
            self.distances_A, self.neighbour_indices, strict=True
        ):
            selected = distances[member[indices]]
            if not selected.size:
                return None
            values.append(float(selected[0]))
        return np.array(values, dtype=float)


Requirement = Callable[[NeighbourShells], bool]


def min_neighbour_count(k: int) -> Requirement:
    """Every centre must have at least `k` collected neighbours."""

    def requirement(shells: NeighbourShells) -> bool:
        return all(len(d) >= k for d in shells.distances_A)

    return requirement


def covers_members(members: Sequence[np.ndarray]) -> Requirement:
    """Every centre must see at least one neighbour of each given class."""

    def requirement(shells: NeighbourShells) -> bool:
        for member in members:
            for indices in shells.neighbour_indices:
                if not indices.size or not bool(member[indices].any()):
                    return False
        return True

    return requirement


def all_of(*requirements: Requirement) -> Requirement:
    def requirement(shells: NeighbourShells) -> bool:
        return all(check(shells) for check in requirements)

    return requirement


def _shells_at_radius(
    atoms: Atoms,
    *,
    centres: np.ndarray,
    neighbour_mask: np.ndarray,
    radius: float,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Collect and order every centre's neighbours inside `radius`."""
    first, second, distance = neighbor_list("ijd", atoms, float(radius))
    centre_mask = np.zeros(len(atoms), dtype=bool)
    centre_mask[centres] = True
    keep = centre_mask[first] & neighbour_mask[second]
    first = first[keep]
    second = second[keep]
    distance = distance[keep]

    order = np.lexsort((second, distance, first))
    first = first[order]
    second = second[order]
    distance = distance[order]

    starts = np.searchsorted(first, centres, side="left")
    ends = np.searchsorted(first, centres, side="right")
    distances = tuple(distance[a:b].copy() for a, b in zip(starts, ends, strict=True))
    indices = tuple(second[a:b].copy() for a, b in zip(starts, ends, strict=True))
    return distances, indices


def neighbour_shells(
    atoms: Atoms,
    *,
    centres: Sequence[int],
    neighbours: Sequence[int],
    requirement: Requirement,
) -> NeighbourShells:
    """Ordered periodic neighbours of `centres` drawn from `neighbours`.

    The collection radius grows through `search_radii()` until
    `requirement` holds. The returned shells carry `requirement_met` so a
    caller can refuse to report an order statistic that was never fully
    determined.
    """
    centre_array = np.asarray(sorted(set(int(i) for i in centres)), dtype=int)
    neighbour_array = np.asarray(
        sorted(set(int(j) for j in neighbours)), dtype=int
    )
    neighbour_mask = np.zeros(len(atoms), dtype=bool)
    if neighbour_array.size:
        neighbour_mask[neighbour_array] = True

    if not centre_array.size:
        return NeighbourShells(
            centres=(),
            distances_A=(),
            neighbour_indices=(),
            search_radius_A=NEIGHBOUR_INITIAL_RADIUS_A,
            requirement_met=True,
        )

    shells = None
    for radius in search_radii():
        distances, indices = _shells_at_radius(
            atoms,
            centres=centre_array,
            neighbour_mask=neighbour_mask,
            radius=radius,
        )
        shells = NeighbourShells(
            centres=tuple(int(i) for i in centre_array),
            distances_A=distances,
            neighbour_indices=indices,
            search_radius_A=float(radius),
            requirement_met=True,
        )
        if requirement(shells):
            return shells
    assert shells is not None  # search_radii() is never empty
    return NeighbourShells(
        centres=shells.centres,
        distances_A=shells.distances_A,
        neighbour_indices=shells.neighbour_indices,
        search_radius_A=shells.search_radius_A,
        requirement_met=False,
    )


def subset_shells(shells: NeighbourShells, centres: Sequence[int]) -> NeighbourShells:
    """The same collected shells, restricted to a subset of centres.

    Used for top-layer statistics: the CENTRES are surface atoms while
    their neighbours still come from the whole metal structure, so the
    expensive collection is done once.
    """
    wanted = sorted(set(int(i) for i in centres))
    position = {centre: n for n, centre in enumerate(shells.centres)}
    missing = [i for i in wanted if i not in position]
    if missing:
        raise KeyError(f"centres {missing} were not collected in these shells")
    return NeighbourShells(
        centres=tuple(wanted),
        distances_A=tuple(shells.distances_A[position[i]] for i in wanted),
        neighbour_indices=tuple(shells.neighbour_indices[position[i]] for i in wanted),
        search_radius_A=shells.search_radius_A,
        requirement_met=shells.requirement_met,
    )
