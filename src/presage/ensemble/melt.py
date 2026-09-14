"""Melt-quench PRECURSOR structures.

These are deterministic, randomized, low-overlap starting configurations
intended for a LATER HPC workflow: a mandatory pre-relaxation / energy
minimization stage (random packing alone leaves large residual forces,
even at a physically sensible minimum separation), followed by a
high-temperature UMA molecular-dynamics melt, equilibration, a controlled
quench, and a final relaxation. The production MD protocol -- including
the pre-relaxation criteria -- is frozen in a later PR (PR5).

They are deliberately NOT called "amorphous": no melt has been run, so an
un-melted randomized packing has no claim to amorphous structure. The
family name `melt_quench_precursor` is the honest description.

Atoms are placed by deterministic random sequential packing in a cubic
periodic cell, enforcing a minimum periodic (minimum-image) separation, with
a bounded per-atom attempt budget and bounded whole-packing restarts. No
pathological overlaps are ever produced: if packing cannot satisfy the
constraint, generation reports an issue instead of emitting a bad cell.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

from presage.ensemble.candidate import GeneratedStructure
from presage.ensemble.composition import (
    canonical_x,
    derive_seed,
    exact_atom_counts,
    interpolated_atomic_volume_A3,
)
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.records import GenerationIssue

MELT_GENERATOR_NAME = "melt_quench_precursor"
MELT_GENERATOR_VERSION = "1"
MELT_SUBTYPE = "random_packed"


class PackingFailedError(RuntimeError):
    """Raised when random sequential packing cannot satisfy the configured
    minimum separation within its attempt/restart budget."""


def cubic_cell_length_A(
    x_Mo: float, n_atoms: int, volume_scale: float, config: BulkEnsembleConfig
) -> float:
    """Cubic cell edge from N * V_atom(x) * volume_scale."""
    volume = (
        n_atoms * interpolated_atomic_volume_A3(x_Mo, config.elemental) * volume_scale
    )
    return float(volume ** (1.0 / 3.0))


def _min_image_ok(
    candidate: np.ndarray, placed: np.ndarray, box_length: float, min_distance: float
) -> bool:
    if placed.size == 0:
        return True
    delta = placed - candidate
    delta -= box_length * np.round(delta / box_length)
    return bool(np.min(np.einsum("ij,ij->i", delta, delta)) >= min_distance**2)


def pack_positions(
    *,
    n_atoms: int,
    box_length: float,
    min_distance_A: float,
    seed: int,
    max_attempts_per_atom: int,
    max_restarts: int,
) -> tuple[np.ndarray, int]:
    """Deterministic random sequential packing in a cubic periodic box.

    Returns (positions, restarts_used). Raises `PackingFailedError` when the
    budget is exhausted rather than emitting overlapping atoms.
    """
    for restart in range(max_restarts + 1):
        rng = np.random.default_rng(derive_seed(seed, "packing_restart", restart))
        positions = np.empty((n_atoms, 3), dtype=float)
        placed = 0
        for index in range(n_atoms):
            for _ in range(max_attempts_per_atom):
                candidate = rng.random(3) * box_length
                if _min_image_ok(
                    candidate, positions[:placed], box_length, min_distance_A
                ):
                    positions[index] = candidate
                    placed += 1
                    break
            else:
                break
        if placed == n_atoms:
            return positions, restart
    raise PackingFailedError(
        f"could not pack {n_atoms} atoms at >= {min_distance_A} A separation in a "
        f"{box_length:.3f} A cubic box within {max_restarts + 1} restarts"
    )


def generate_one_precursor(
    *, x_Mo: float, replicate: int, config: BulkEnsembleConfig
) -> GeneratedStructure:
    """One deterministic melt-quench precursor cell."""
    settings = config.melt_quench_precursor
    x = canonical_x(x_Mo)
    n_ni, n_mo = exact_atom_counts(x, settings.n_atoms)
    box_length = cubic_cell_length_A(x, settings.n_atoms, settings.volume_scale, config)
    seed = derive_seed(config.project_seed, "melt_quench_precursor", x, replicate)

    positions, restarts_used = pack_positions(
        n_atoms=settings.n_atoms,
        box_length=box_length,
        min_distance_A=settings.min_distance_A,
        seed=seed,
        max_attempts_per_atom=settings.max_attempts_per_atom,
        max_restarts=settings.max_restarts,
    )

    # Exact species counts, deterministically shuffled over the packed sites.
    symbols = np.array(["Ni"] * n_ni + ["Mo"] * n_mo, dtype=object)
    np.random.default_rng(derive_seed(seed, "species_assignment")).shuffle(symbols)

    atoms = Atoms(
        symbols=list(symbols),
        positions=positions,
        cell=np.eye(3) * box_length,
        pbc=True,
    )
    return GeneratedStructure(
        atoms=atoms,
        family="melt_quench_precursor",
        subtype=MELT_SUBTYPE,
        target_x_Mo=x,
        generator_name=MELT_GENERATOR_NAME,
        generator_version=MELT_GENERATOR_VERSION,
        config_payload={
            "n_atoms": settings.n_atoms,
            "replicate": replicate,
            "volume_scale": settings.volume_scale,
            "min_distance_A": settings.min_distance_A,
            "cubic_cell_length_A": round(box_length, 8),
            "max_attempts_per_atom": settings.max_attempts_per_atom,
            "max_restarts": settings.max_restarts,
        },
        seed=seed,
        source_metadata={
            "note": (
                "randomized low-overlap starting configuration only; no molecular "
                "dynamics has been run"
            ),
            "intended_protocol": settings.protocol_note,
        },
        extra_fields={
            "packing_min_distance_A": settings.min_distance_A,
            "precursor_volume_scale": settings.volume_scale,
            "precursor_replicate": replicate,
            "packing_restarts_used": restarts_used,
        },
    )


def generate_melt_precursors(
    config: BulkEnsembleConfig,
) -> tuple[list[GeneratedStructure], list[GenerationIssue]]:
    structures: list[GeneratedStructure] = []
    issues: list[GenerationIssue] = []
    settings = config.melt_quench_precursor
    for x_Mo in settings.x_Mo:
        for replicate in range(settings.replicates):
            try:
                structures.append(
                    generate_one_precursor(
                        x_Mo=x_Mo, replicate=replicate, config=config
                    )
                )
            except PackingFailedError as exc:
                issues.append(
                    GenerationIssue(
                        issue_code="melt_precursor_packing_failed",
                        severity="error",
                        message=str(exc),
                        family="melt_quench_precursor",
                        subtype=MELT_SUBTYPE,
                        x_Mo=canonical_x(x_Mo),
                    )
                )
    return structures, issues
