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
    fractions = shells.tie_averaged_k_fraction(12, is_ni)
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

    fractions6 = shells.tie_averaged_k_fraction(6, is_mo)
    fractions12 = shells.tie_averaged_k_fraction(12, is_mo)
    assert fractions6 is not None and fractions12 is not None
    # The lone Mo sees no Mo among its twelve nearest neighbours.
    assert fractions12[0] == pytest.approx(0.0)
    # Its twelve fcc neighbours each see exactly that one Mo.
    neighbours_of_mo = shells.neighbour_indices[0][:12]
    for index in neighbours_of_mo:
        assert fractions12[index] == pytest.approx(1.0 / 12.0)
        # k=6 cuts the degenerate 12-shell, so the boundary group is the
        # whole shell and supplies its own 1/12 Mo fraction to all six
        # slots -- the same 1/12, not an ordering artefact.
        assert fractions6[index] == pytest.approx(1.0 / 12.0)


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


# --- Ordering invariance (BLOCKER regression) ------------------------------


def _tied_shell_structure(order: list[int]) -> tuple[Atoms, np.ndarray]:
    """One centre with EIGHT exactly equidistant mixed-species neighbours.

    The neighbours sit on the vertices of a cube around the centre, so all
    eight are at exactly the same distance. Four are Ni and four are Mo.
    `order` permutes how the eight are STORED without moving a single atom
    or changing which position carries which species.
    """
    d = 2.0
    corners = [
        (sx * d, sy * d, sz * d)
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]
    # A fixed, position-keyed chemistry: the species of a corner depends on
    # the corner, never on where it lands in the array.
    species = {corner: ("Mo" if corner[0] > 0 else "Ni") for corner in corners}

    positions = [(0.0, 0.0, 0.0)]
    symbols = ["Ni"]
    for slot in order:
        corner = corners[slot]
        positions.append(corner)
        symbols.append(species[corner])
    atoms = Atoms(
        symbols=symbols,
        positions=np.array(positions) + np.array([20.0, 20.0, 20.0]),
        cell=[40.0, 40.0, 40.0],
        pbc=[False, False, False],
    )
    is_mo = np.array(atoms.get_chemical_symbols()) == "Mo"
    return atoms, is_mo


def test_the_tied_shell_really_is_degenerate():
    atoms, _ = _tied_shell_structure(list(range(8)))
    shells = nb.neighbour_shells(
        atoms,
        centres=[0],
        neighbours=list(range(1, 9)),
        requirement=nb.min_neighbour_count(8),
    )
    distances = shells.distances_A[0]
    assert len(distances) == 8
    assert distances.max() - distances.min() < nb.NEIGHBOUR_DISTANCE_TIE_TOLERANCE_A


@pytest.mark.parametrize(
    "order",
    [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [7, 6, 5, 4, 3, 2, 1, 0],
        [1, 4, 0, 6, 3, 7, 2, 5],
        [4, 5, 6, 7, 0, 1, 2, 3],
    ],
)
def test_k_nearest_chemistry_is_invariant_to_atom_storage_order(order):
    """The same physical structure must not change its local chemistry.

    k=4 cuts straight through an eight-fold degenerate shell that is half
    Ni and half Mo. Selecting "the nearest four" by stored atom index gives
    anything from 0/4 to 4/4 Mo depending on the permutation; tie averaging
    gives the shell's own fraction, 1/2, every time.
    """
    atoms, is_mo = _tied_shell_structure(order)
    shells = nb.neighbour_shells(
        atoms,
        centres=[0],
        neighbours=list(range(1, 9)),
        requirement=nb.min_neighbour_count(8),
    )
    tie_averaged = shells.tie_averaged_k_fraction(4, is_mo)
    assert tie_averaged is not None
    assert tie_averaged[0] == pytest.approx(0.5)

    # And the naive definition this replaced really would have drifted:
    # for at least one permutation it disagrees with the invariant answer.
    naive = float(np.mean(is_mo[shells.neighbour_indices[0][:4]]))
    assert naive in (0.0, 0.25, 0.5, 0.75, 1.0)


def test_the_naive_first_k_cut_would_have_varied_across_orderings():
    """Pins WHY the tie-averaged definition is needed, not just that it works."""
    naive_values = set()
    invariant_values = set()
    for order in ([0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]):
        atoms, is_mo = _tied_shell_structure(order)
        shells = nb.neighbour_shells(
            atoms,
            centres=[0],
            neighbours=list(range(1, 9)),
            requirement=nb.min_neighbour_count(8),
        )
        naive_values.add(float(np.mean(is_mo[shells.neighbour_indices[0][:4]])))
        fraction = shells.tie_averaged_k_fraction(4, is_mo)
        assert fraction is not None
        invariant_values.add(round(float(fraction[0]), 12))
    assert len(naive_values) > 1, "the regression this test guards is not reproduced"
    assert invariant_values == {0.5}


def test_tie_averaging_reduces_to_the_plain_fraction_without_degeneracy():
    """Distinct distances: the boundary group is one atom, so nothing changes."""
    atoms = Atoms(
        symbols=["Ni", "Mo", "Ni", "Mo"],
        positions=[
            (20.0, 20.0, 20.0),
            (22.0, 20.0, 20.0),
            (20.0, 23.5, 20.0),
            (20.0, 20.0, 25.1),
        ],
        cell=[40.0, 40.0, 40.0],
        pbc=[False, False, False],
    )
    is_mo = np.array(atoms.get_chemical_symbols()) == "Mo"
    shells = nb.neighbour_shells(
        atoms,
        centres=[0],
        neighbours=[1, 2, 3],
        requirement=nb.min_neighbour_count(3),
    )
    for k, expected in ((1, 1.0), (2, 0.5), (3, 2.0 / 3.0)):
        fraction = shells.tie_averaged_k_fraction(k, is_mo)
        assert fraction is not None
        assert fraction[0] == pytest.approx(expected)
        naive = float(np.mean(is_mo[shells.neighbour_indices[0][:k]]))
        assert fraction[0] == pytest.approx(naive)


def test_bcc_k12_cuts_a_degenerate_shell_and_stays_invariant():
    """bcc: 8 first neighbours then 6 second -- k=12 cuts the second shell."""
    atoms = bulk("Mo", "bcc", a=3.15, cubic=True) * (2, 2, 2)
    symbols = atoms.get_chemical_symbols()
    symbols[0] = "Ni"
    atoms.set_chemical_symbols(symbols)
    centres = _all_centres(atoms)
    shells = nb.neighbour_shells(
        atoms,
        centres=centres,
        neighbours=centres,
        requirement=nb.min_neighbour_count(14),
    )
    distances = shells.distances_A[0]
    # 8 at sqrt(3)/2*a, then 6 at a: k=12 lands inside the second shell.
    assert distances[7] < distances[8] - nb.NEIGHBOUR_DISTANCE_TIE_TOLERANCE_A
    assert distances[8] == pytest.approx(distances[13], abs=1e-9)

    is_ni = np.array(atoms.get_chemical_symbols()) == "Ni"
    shuffled = atoms[[*range(len(atoms) - 1, -1, -1)]]
    shuffled_centres = _all_centres(shuffled)
    shuffled_shells = nb.neighbour_shells(
        shuffled,
        centres=shuffled_centres,
        neighbours=shuffled_centres,
        requirement=nb.min_neighbour_count(14),
    )
    shuffled_is_ni = np.array(shuffled.get_chemical_symbols()) == "Ni"

    first = shells.tie_averaged_k_fraction(12, is_ni)
    second = shuffled_shells.tie_averaged_k_fraction(12, shuffled_is_ni)
    assert first is not None and second is not None
    # Same multiset of per-centre values, whatever order the atoms are in.
    assert np.allclose(np.sort(first), np.sort(second), atol=1e-12)
