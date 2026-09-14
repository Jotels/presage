"""Controlled nonequilibrium / distorted variants of crystalline parents.

Electrodeposited Ni-Mo films are frequently metastable, strained, and
defective rather than ideal equilibrium crystals. PR3 therefore carries
deliberately off-equilibrium STARTING structures derived from a
representative subset of crystalline parents.

These are hypothesis-space breadth, not measurements: no variant claims to
reproduce a particular experimentally observed strain state. Every variant
preserves its parent's exact chemical composition and carries no ASE
constraints.

Volume variants scale TOTAL CELL VOLUME (linear factor s^(1/3)) with atomic
positions scaled consistently, never a raw per-axis length scale.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from presage.ensemble.candidate import GeneratedStructure
from presage.ensemble.composition import derive_seed
from presage.ensemble.config import BulkEnsembleConfig

DISTORTION_GENERATOR_NAME = "distortion"
DISTORTION_GENERATOR_VERSION = "1"

# Deterministic order; never dict iteration order.
DISTORTION_SUBTYPES: tuple[str, ...] = (
    "volume_compressed",
    "volume_expanded",
    "rattled",
    "strained_rattled",
)


def _scaled_volume(atoms: Atoms, volume_scale: float) -> Atoms:
    out: Atoms = atoms.copy()
    linear = float(volume_scale) ** (1.0 / 3.0)
    out.set_cell(out.cell.array * linear, scale_atoms=True)
    return out


def _rattled(atoms: Atoms, sigma_A: float, seed: int) -> Atoms:
    """Gaussian Cartesian displacement with an explicit, version-stable RNG
    (not ASE's internal rattle) so displacements reproduce exactly."""
    out: Atoms = atoms.copy()
    rng = np.random.default_rng(seed)
    out.set_positions(
        out.get_positions() + rng.normal(0.0, sigma_A, size=(len(out), 3))
    )
    return out


def _strained(atoms: Atoms, strain_matrix: list[list[float]]) -> Atoms:
    out: Atoms = atoms.copy()
    deformation = np.eye(3) + np.asarray(strain_matrix, dtype=float)
    out.set_cell(out.cell.array @ deformation, scale_atoms=True)
    return out


def distort(
    parent_atoms: Atoms, subtype: str, config: BulkEnsembleConfig, seed: int
) -> Atoms:
    """Apply one named distortion to a parent structure."""
    settings = config.distortions
    if subtype == "volume_compressed":
        return _scaled_volume(parent_atoms, settings.volume_compressed)
    if subtype == "volume_expanded":
        return _scaled_volume(parent_atoms, settings.volume_expanded)
    if subtype == "rattled":
        return _rattled(parent_atoms, settings.rattle_sigma_A, seed)
    if subtype == "strained_rattled":
        strained = _strained(parent_atoms, settings.strain_matrix)
        return _rattled(strained, settings.strain_rattle_sigma_A, seed)
    raise ValueError(f"Unknown distortion subtype: {subtype!r}")


def _payload(subtype: str, config: BulkEnsembleConfig) -> dict[str, Any]:
    settings = config.distortions
    if subtype == "volume_compressed":
        return {"volume_scale": settings.volume_compressed}
    if subtype == "volume_expanded":
        return {"volume_scale": settings.volume_expanded}
    if subtype == "rattled":
        return {"rattle_sigma_A": settings.rattle_sigma_A}
    return {
        "strain_matrix": settings.strain_matrix,
        "rattle_sigma_A": settings.strain_rattle_sigma_A,
    }


def generate_distortions_for_parent(
    *,
    parent: GeneratedStructure,
    parent_structure_id: str,
    config: BulkEnsembleConfig,
) -> list[GeneratedStructure]:
    """All configured distorted variants of one crystalline parent."""
    variants: list[GeneratedStructure] = []
    for subtype in DISTORTION_SUBTYPES:
        seed = derive_seed(
            config.project_seed, "distortion", subtype, parent_structure_id
        )
        atoms = distort(parent.atoms, subtype, config, seed)
        payload = _payload(subtype, config)
        variants.append(
            GeneratedStructure(
                atoms=atoms,
                family="distorted",
                subtype=subtype,
                target_x_Mo=parent.target_x_Mo,
                generator_name=DISTORTION_GENERATOR_NAME,
                generator_version=DISTORTION_GENERATOR_VERSION,
                config_payload={
                    "distortion": subtype,
                    "parent_family": parent.family,
                    "parent_subtype": parent.subtype,
                    **payload,
                },
                seed=seed,
                parent_structure_id=parent_structure_id,
                source_metadata={
                    "parent_generator": parent.generator_name,
                    "note": (
                        "deliberately off-equilibrium starting structure; not a "
                        "measured strain state"
                    ),
                },
                extra_fields={
                    "lattice_family": parent.extra_fields.get("lattice_family"),
                },
            )
        )
    return variants
