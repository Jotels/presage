"""Deterministic sanity validation for generated bulk structures.

Every generated structure must pass these checks before it is written.
Failures produce `GenerationIssue` records and the structure is excluded --
never silently discarded, never silently kept.

The same checks run inside `presage ensemble audit-bulk`, which re-derives
them from the authoritative on-disk JSON rather than trusting the tables.
"""

from __future__ import annotations

import json
import math

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from presage.ensemble.composition import canonical_x
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.records import GenerationIssue

ALLOWED_SPECIES = ("Mo", "Ni")

_INITIAL_CUTOFF_A = 7.0
_MAX_CUTOFF_A = 60.0


def min_periodic_pair_distance_A(atoms: Atoms) -> float:
    """Smallest interatomic distance under full periodic boundary
    conditions, including an atom's own periodic images.

    Uses ASE's neighbor list (correct for skewed cells) with a cutoff that
    grows until at least one pair is found.
    """
    if len(atoms) == 0:
        return math.inf
    cutoff = _INITIAL_CUTOFF_A
    while cutoff <= _MAX_CUTOFF_A:
        distances = neighbor_list("d", atoms, cutoff)
        if len(distances) > 0:
            return float(np.min(distances))
        cutoff *= 2.0
    return math.inf


def species_counts(atoms: Atoms) -> tuple[int, int]:
    """(n_Ni, n_Mo)."""
    symbols = atoms.get_chemical_symbols()
    return symbols.count("Ni"), symbols.count("Mo")


def realized_x_Mo(atoms: Atoms) -> float:
    n_ni, n_mo = species_counts(atoms)
    total = n_ni + n_mo
    return canonical_x(n_mo / total) if total else 0.0


def family_min_distance_threshold_A(family: str, config: BulkEnsembleConfig) -> float:
    """Expected minimum pair distance for a family, including the numerical
    tolerance granted to melt-quench precursors (whose packing threshold is
    enforced exactly at generation time)."""
    sanity = config.sanity
    threshold = sanity.family_min_pair_distance_A.get(
        family, sanity.min_pair_distance_floor_A
    )
    if family == "melt_quench_precursor":
        threshold -= sanity.melt_precursor_distance_tolerance_A
    return threshold


def validate_structure(
    *,
    atoms: Atoms,
    family: str,
    subtype: str,
    target_x_Mo: float,
    config: BulkEnsembleConfig,
    structure_id: str | None = None,
) -> list[GenerationIssue]:
    """Run every sanity check; return one issue per violation."""
    issues: list[GenerationIssue] = []
    x_target = canonical_x(target_x_Mo)

    def fail(code: str, message: str, **details: object) -> None:
        issues.append(
            GenerationIssue(
                issue_code=code,
                severity="error",
                message=message,
                family=family,
                subtype=subtype,
                x_Mo=x_target,
                structure_id=structure_id,
                details_json=json.dumps(details, sort_keys=True, default=str)
                if details
                else None,
            )
        )

    if len(atoms) == 0:
        fail("empty_structure", "structure contains no atoms")
        return issues

    unexpected = sorted(set(atoms.get_chemical_symbols()) - set(ALLOWED_SPECIES))
    if unexpected:
        fail(
            "unexpected_species",
            f"structure contains non-Ni/Mo species: {unexpected}",
            species=unexpected,
        )

    if not all(bool(p) for p in atoms.get_pbc()):
        fail(
            "not_fully_periodic",
            f"bulk structure must be periodic in 3D, got pbc={list(atoms.get_pbc())}",
        )

    positions = atoms.get_positions()
    cell = atoms.get_cell().array
    if not np.all(np.isfinite(positions)):
        fail("non_finite_positions", "structure has NaN/inf atomic positions")
    if not np.all(np.isfinite(cell)):
        fail("non_finite_cell", "structure has NaN/inf cell vectors")

    volume = float(abs(np.linalg.det(cell)))
    if not math.isfinite(volume) or volume <= 0.0:
        fail(
            "non_positive_volume", f"cell volume must be positive and finite: {volume}"
        )

    if len(atoms.constraints) != 0:
        fail(
            "unexpected_constraints",
            "PR3 bulk structures must carry no ASE constraints, found "
            f"{len(atoms.constraints)}",
        )

    n_ni, n_mo = species_counts(atoms)
    if n_ni + n_mo != len(atoms):
        fail(
            "species_count_mismatch",
            f"Ni+Mo counts ({n_ni}+{n_mo}) do not sum to {len(atoms)} atoms",
        )
    else:
        realized = canonical_x(n_mo / len(atoms))
        if abs(realized - x_target) > config.sanity.composition_tolerance:
            fail(
                "composition_mismatch",
                f"realized x_Mo={realized} differs from target x_Mo={x_target}",
                realized_x_Mo=realized,
                target_x_Mo=x_target,
                n_Ni=n_ni,
                n_Mo=n_mo,
            )

    # Distance checks only make sense on a well-formed cell.
    if math.isfinite(volume) and volume > 0.0 and np.all(np.isfinite(positions)):
        min_distance = min_periodic_pair_distance_A(atoms)
        floor = config.sanity.min_pair_distance_floor_A
        threshold = family_min_distance_threshold_A(family, config)
        if min_distance < floor:
            fail(
                "min_pair_distance_below_floor",
                f"minimum periodic pair distance {min_distance:.4f} A is below the "
                f"hard floor {floor} A",
                min_pair_distance_A=min_distance,
                floor_A=floor,
            )
        elif min_distance < threshold:
            fail(
                "min_pair_distance_below_family_threshold",
                f"minimum periodic pair distance {min_distance:.4f} A is below the "
                f"{family!r} expectation {threshold} A",
                min_pair_distance_A=min_distance,
                threshold_A=threshold,
            )

    return issues
