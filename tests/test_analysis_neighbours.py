"""Periodic neighbour ORDER: the part that is easiest to get quietly wrong.

`Atoms.get_all_distances(mic=True)` only ever compares the atoms STORED in
the cell, so it reports nothing at all for a one-atom periodic crystal
whose twelve nearest neighbours are replicas of itself. These tests pin the
periodic behaviour, the radius-independence of an order statistic, and the
refusal to report a statistic that was never fully determined.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from presage.analysis import neighbours as nb

A_FCC = 3.52
FCC_D1 = A_FCC / np.sqrt(2.0)


def _all_centres(atoms: Atoms) -> list[int]:
    return list(range(len(atoms)))


def _shells(atoms: Atoms, k: int = 12) -> nb.NeighbourShells:
    centres = _all_centres(atoms)
    return nb.neighbour_shells(
        atoms,
        centres=centres,
        neighbours=centres,
        requirement=nb.min_neighbour_count(k),
    )


def test_a_one_atom_periodic_cell_has_twelve_neighbours():
    """The self-image case. A pairwise-distance implementation sees none."""
    atoms = bulk("Ni", "fcc", a=A_FCC)
    assert len(atoms) == 1
    assert np.allclose(atoms.get_all_distances(mic=True), [[0.0]])

    shells = _shells(atoms)
    assert shells.requirement_met
    d1 = shells.kth_distances(1)
    d12 = shells.kth_distances(12)
    assert d1 is not None and d12 is not None
    assert d1[0] == pytest.approx(FCC_D1, abs=1e-6)
    assert d12[0] == pytest.approx(FCC_D1, abs=1e-6)
    assert len(shells.distances_A[0]) >= 12


def test_a_one_atom_cell_reports_its_own_species_as_its_neighbours():
    atoms = bulk("Ni", "fcc", a=A_FCC)
    shells = _shells(atoms)
    is_ni = np.array([True])
    fractions = shells.first_k_fraction(12, is_ni)
    assert fractions is not None
    assert fractions[0] == pytest.approx(1.0)


def test_the_first_twelve_fcc_neighbours_are_the_first_shell():
    atoms = bulk("Ni", "fcc", a=A_FCC, cubic=True) * (2, 2, 2)
    shells = _shells(atoms)
    for k in range(1, 13):
        values = shells.kth_distances(k)
        assert values is not None
        assert np.allclose(values, FCC_D1, atol=1e-6), k
    first12 = shells.first_k_means(12)
    assert first12 is not None
    assert np.allclose(first12, FCC_D1, atol=1e-6)


def test_an_order_statistic_does_not_depend_on_the_search_radius():
    """The radius is a collection window, never a bond cutoff."""
    atoms = bulk("Ni", "fcc", a=A_FCC, cubic=True)
    centres = _all_centres(atoms)
    narrow = nb.neighbour_shells(
        atoms,
        centres=centres,
        neighbours=centres,
        requirement=nb.min_neighbour_count(12),
    )
    wide = nb.neighbour_shells(
        atoms,
        centres=centres,
        neighbours=centres,
        requirement=nb.min_neighbour_count(400),
    )
    assert wide.search_radius_A > narrow.search_radius_A
    for k in (1, 6, 12):
        assert np.allclose(narrow.kth_distances(k), wide.kth_distances(k), atol=1e-9)
    assert np.allclose(narrow.first_k_means(6), wide.first_k_means(6), atol=1e-9)


def test_binary_local_chemistry_counts_the_nearest_k_only():
    """One Mo in an fcc cell: its 12 nearest are Ni, and vice versa."""
    atoms = bulk("Ni", "fcc", a=A_FCC, cubic=True) * (2, 2, 2)
    symbols = atoms.get_chemical_symbols()
    symbols[0] = "Mo"
    atoms.set_chemical_symbols(symbols)
    shells = _shells(atoms)
    is_mo = np.array(atoms.get_chemical_symbols()) == "Mo"

    fractions6 = shells.first_k_fraction(6, is_mo)
    fractions12 = shells.first_k_fraction(12, is_mo)
    assert fractions6 is not None and fractions12 is not None
    # The lone Mo sees no Mo among its twelve nearest neighbours.
    assert fractions12[0] == pytest.approx(0.0)
    # Its twelve fcc neighbours each see exactly that one Mo.
    neighbours_of_mo = shells.neighbour_indices[0][:12]
    for index in neighbours_of_mo:
        assert fractions12[index] == pytest.approx(1.0 / 12.0)


def test_nearest_of_refuses_when_a_centre_sees_no_such_neighbour():
    """A determined-for-some-centres statistic is never partially averaged."""
    atoms = bulk("Ni", "fcc", a=A_FCC, cubic=True) * (2, 2, 2)
    shells = _shells(atoms)
    absent = np.zeros(len(atoms), dtype=bool)
    assert shells.nearest_of(absent) is None


def test_an_undetermined_order_is_reported_rather_than_truncated():
    """Twelve neighbours cannot exist among three isolated atoms."""
    atoms = Atoms(
        "Ni3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [5.0, 0.0, 0.0]],
        cell=[100.0, 100.0, 100.0],
        pbc=[False, False, False],
    )
    shells = _shells(atoms)
    assert not shells.requirement_met
    assert shells.kth_distances(12) is None
    assert shells.first_k_means(12) is None
    # What IS determined still is.
    assert shells.kth_distances(1) is not None


def test_subset_shells_keeps_the_neighbour_basis_and_narrows_the_centres():
    atoms = bulk("Ni", "fcc", a=A_FCC, cubic=True) * (2, 2, 2)
    shells = _shells(atoms)
    subset = nb.subset_shells(shells, [0, 3])
    assert subset.centres == (0, 3)
    assert np.allclose(subset.distances_A[0], shells.distances_A[0])
    with pytest.raises(KeyError):
        nb.subset_shells(shells, [len(atoms) + 5])


def test_the_search_radii_are_a_fixed_deterministic_sequence():
    radii = nb.search_radii()
    assert radii[0] == nb.NEIGHBOUR_INITIAL_RADIUS_A
    assert radii == tuple(sorted(radii))
    assert max(radii) <= nb.NEIGHBOUR_MAX_RADIUS_A
    assert nb.search_radii() == radii
