"""Vacancy-mediated Ni/Mo migration events with atom-preserving endpoints.

A NEB between two species-swapped structures is not a physical path: the
"reaction coordinate" would have to change an atom's identity. The
ordering-kinetics event PRESAGE actually plans is the elementary step of
vacancy-mediated exchange:

    endpoint A   the parent with ONE atom removed (a vacancy), every other
                 atom exactly where the relaxed parent put it
    endpoint B   the SAME atom list; ONE neighbouring atom of the migrating
                 species has moved into the vacancy, leaving its own site
                 empty

A and B therefore share composition, cell, atom ordering, atom identities
and the fixed-substrate index set BY CONSTRUCTION, which is exactly the
compatibility gate the existing NEB machinery enforces at run time.

GRAMMAR (structural, deterministic, energy-blind):

    vacancy species  = the species OPPOSITE to the migrating one, so the
                       event changes local chemical ordering (a Mo hopping
                       into a Ni site or a Ni into a Mo site); a like-for-like
                       hop would leave the ordering unchanged
    surface_lateral        vacancy in the top layer, migrating neighbour in
                           the top layer
    subsurface_to_surface  vacancy in the top layer, migrating neighbour in
                           the second layer
    site choice            the vacancy site with the MOST neighbours of the
                           migrating species (ties: lowest index); the
                           migrating atom is its NEAREST such neighbour
                           (ties: lowest index)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms

from presage.ensemble.surface.layers import apply_single_fixatoms
from presage.ordering.config import MigrationMechanism
from presage.ordering.geometry import (
    neighbour_lists,
    pair_distance,
    species_neighbour_count,
)
from presage.ordering.parents import PreviewParent

MIGRATION_ROLES: tuple[str, str] = ("migration_initial", "migration_final")


class MigrationConstructionError(ValueError):
    """The requested event cannot be built. Never silently substituted."""


@dataclass(frozen=True)
class MigrationEvent:
    mechanism: str
    migrating_species: str
    vacancy_species: str
    vacancy_index: int  # index in the PARENT
    migrating_index: int  # index in the PARENT
    hop_distance_A: float

    @property
    def label(self) -> str:
        return (
            f"{self.mechanism}:{self.migrating_species}_into_"
            f"{self.vacancy_species}_vacancy"
        )

    def recipe(self) -> dict[str, Any]:
        return {
            "mechanism": self.mechanism,
            "migrating_species": self.migrating_species,
            "vacancy_species": self.vacancy_species,
            "vacancy_parent_index": self.vacancy_index,
            "migrating_parent_index": self.migrating_index,
            "atom_identity_preserved": True,
            "endpoints_share_atom_ordering": True,
        }


def opposite(species: str) -> str:
    return "Mo" if species == "Ni" else "Ni"


def select_migration_event(
    parent: PreviewParent,
    *,
    mechanism: MigrationMechanism,
    migrating_species: str,
    cutoff_factor: float,
) -> tuple[MigrationEvent | None, str | None]:
    from presage.ordering.geometry import nearest_metal_distance

    vacancy_species = opposite(migrating_species)
    symbols = parent.atoms.get_chemical_symbols()
    cutoff = nearest_metal_distance(parent.atoms) * cutoff_factor
    neighbours = neighbour_lists(parent.atoms, cutoff_A=cutoff)

    vacancy_pool = [i for i in parent.top if symbols[i] == vacancy_species]
    if not vacancy_pool:
        return None, f"no {vacancy_species} in the top layer to remove"
    if mechanism == "surface_lateral":
        migrating_pool = set(parent.top)
    elif mechanism == "subsurface_to_surface":
        migrating_pool = set(parent.second)
    else:  # pragma: no cover - Literal-typed
        raise ValueError(f"unknown mechanism {mechanism!r}")
    if not migrating_pool:
        return None, "no mobile layer supplies the migrating atom"

    def candidates(vacancy: int) -> list[int]:
        return [
            j
            for j in neighbours.get(vacancy, [])
            if j in migrating_pool and symbols[j] == migrating_species
        ]

    ranked = sorted(
        (
            -species_neighbour_count(symbols, neighbours, v, migrating_species),
            v,
        )
        for v in vacancy_pool
        if candidates(v)
    )
    if not ranked:
        return None, (
            f"no top-layer {vacancy_species} has a neighbouring {migrating_species} "
            f"in the {'top' if mechanism == 'surface_lateral' else 'second'} layer"
        )
    vacancy = ranked[0][1]
    migrating = min(
        candidates(vacancy),
        key=lambda j: (round(pair_distance(parent.atoms, vacancy, j), 6), j),
    )
    return (
        MigrationEvent(
            mechanism=mechanism,
            migrating_species=migrating_species,
            vacancy_species=vacancy_species,
            vacancy_index=vacancy,
            migrating_index=migrating,
            hop_distance_A=pair_distance(parent.atoms, vacancy, migrating),
        ),
        None,
    )


def build_migration_endpoints(
    parent_atoms: Atoms, event: MigrationEvent, *, fixed_indices: list[int]
) -> tuple[Atoms, Atoms]:
    """(initial, final) endpoints from a parent, failing closed on every
    identity invariant."""
    symbols = parent_atoms.get_chemical_symbols()
    v, m = event.vacancy_index, event.migrating_index
    if v == m:
        raise MigrationConstructionError("vacancy and migrating atom coincide")
    if symbols[v] != event.vacancy_species:
        raise MigrationConstructionError(
            f"expected {event.vacancy_species} at vacancy index {v}, found {symbols[v]}"
        )
    if symbols[m] != event.migrating_species:
        raise MigrationConstructionError(
            f"expected {event.migrating_species} at migrating index {m}, "
            f"found {symbols[m]}"
        )
    fixed = set(fixed_indices)
    if v in fixed or m in fixed:
        raise MigrationConstructionError("migration touches the frozen substrate")

    vacancy_position = parent_atoms.get_positions()[v].copy()
    initial: Atoms = parent_atoms.copy()
    initial.set_constraint()
    del initial[v]
    # Deleting atom v shifts every later index down by one, identically in
    # both endpoints and in the fixed-atom set.
    remapped_fixed = sorted(i if i < v else i - 1 for i in fixed)
    apply_single_fixatoms(initial, remapped_fixed)
    m_new = m if m < v else m - 1

    final: Atoms = initial.copy()
    final.set_constraint()
    positions = final.get_positions()
    positions[m_new] = vacancy_position
    final.set_positions(positions)
    apply_single_fixatoms(final, remapped_fixed)

    if initial.get_chemical_symbols() != final.get_chemical_symbols():
        raise MigrationConstructionError("endpoints differ in atom identities")
    if not np.allclose(initial.get_cell().array, final.get_cell().array):
        raise MigrationConstructionError("endpoints differ in cell")
    moved = np.flatnonzero(
        np.linalg.norm(initial.get_positions() - final.get_positions(), axis=1) > 1e-9
    )
    if list(moved) != [m_new]:
        raise MigrationConstructionError(
            f"exactly one atom must move between endpoints; moved {list(moved)}"
        )
    return initial, final
