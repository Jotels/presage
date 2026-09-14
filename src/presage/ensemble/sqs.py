"""Substitutionally disordered Ni-Mo solid solutions via icet SQS.

Special quasirandom structures approximate the correlation functions of an
infinite random alloy in a small periodic cell. PRESAGE generates several
independently seeded replicates per lattice/composition: an SQS is a good
finite-cell approximation to the random state, NOT a uniquely optimal or
physically preferred configuration, and PR3 never claims otherwise.

Quality metric note: icet exposes the GENERATED cluster vector through the
public `ClusterSpace.get_cluster_vector`, which PRESAGE records. The ideal
random TARGET vector is only reachable through a private icet helper
(`_get_sqs_cluster_vector`), so no scalar "SQS quality" is stored rather
than depending on a private API for reporting.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import icet
from ase.build import bulk as ase_bulk
from icet import ClusterSpace
from icet.tools.structure_generation import generate_sqs

from presage.ensemble.candidate import GeneratedStructure
from presage.ensemble.composition import (
    canonical_x,
    derive_seed,
    exact_atom_counts,
    starting_lattice_constant_A,
)
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.records import LatticeFamily

SQS_GENERATOR_NAME = "sqs_icet"
SQS_GENERATOR_VERSION = "1"

# Template species for the single-site parent lattice. The actual
# occupation comes from `chemical_symbols`; this only fixes the geometry.
_LATTICE_TEMPLATE_SPECIES: dict[str, str] = {"fcc": "Ni", "bcc": "Mo"}

# Ordered, not derived from dict iteration: fcc first, then bcc.
_LATTICE_ORDER: tuple[LatticeFamily, ...] = ("fcc", "bcc")

_CHEMICAL_SYMBOLS = ["Mo", "Ni"]


def _compositions_for(
    config: BulkEnsembleConfig, lattice: LatticeFamily
) -> list[float]:
    return config.sqs.fcc_x_Mo if lattice == "fcc" else config.sqs.bcc_x_Mo


def build_cluster_space(
    x_Mo: float, lattice: LatticeFamily, config: BulkEnsembleConfig
) -> tuple[ClusterSpace, float]:
    """Cluster space on the parent lattice at the interpolated starting
    lattice constant. Returns (cluster_space, starting_lattice_constant)."""
    a0 = starting_lattice_constant_A(x_Mo, lattice, config.elemental)
    primitive = ase_bulk(_LATTICE_TEMPLATE_SPECIES[lattice], lattice, a=a0)
    cluster_space = ClusterSpace(
        primitive,
        [config.sqs.pair_cutoff_A, config.sqs.triplet_cutoff_A],
        _CHEMICAL_SYMBOLS,
    )
    return cluster_space, a0


def generate_one_sqs(
    *,
    x_Mo: float,
    lattice: LatticeFamily,
    replicate: int,
    config: BulkEnsembleConfig,
) -> GeneratedStructure:
    """Generate a single deterministic SQS cell.

    The seed is derived with SHA256 from (project seed, "sqs", lattice,
    composition, replicate) so the same configuration always reproduces the
    same structure, in any process, on any machine.
    """
    x = canonical_x(x_Mo)
    n_atoms = config.sqs.n_atoms
    # Fail loudly if the requested composition is not exactly representable.
    exact_atom_counts(x, n_atoms)

    cluster_space, a0 = build_cluster_space(x, lattice, config)
    seed = derive_seed(config.project_seed, "sqs", lattice, x, replicate)

    target_concentrations = {"Ni": round(1.0 - x, 6), "Mo": round(x, 6)}
    started = time.monotonic()
    atoms = generate_sqs(
        cluster_space=cluster_space,
        max_size=n_atoms,
        target_concentrations=target_concentrations,
        include_smaller_cells=config.sqs.include_smaller_cells,
        n_steps=config.sqs.n_steps,
        random_seed=seed,
    )
    elapsed = time.monotonic() - started

    cluster_vector = [float(v) for v in cluster_space.get_cluster_vector(atoms)]
    config_payload: dict[str, Any] = {
        "lattice_family": lattice,
        "target_x_Mo": x,
        "n_atoms_target": n_atoms,
        "replicate": replicate,
        "pair_cutoff_A": config.sqs.pair_cutoff_A,
        "triplet_cutoff_A": config.sqs.triplet_cutoff_A,
        "n_steps": config.sqs.n_steps,
        "include_smaller_cells": config.sqs.include_smaller_cells,
        "starting_lattice_constant_A": a0,
        "target_concentrations": target_concentrations,
        "chemical_symbols": _CHEMICAL_SYMBOLS,
    }
    return GeneratedStructure(
        atoms=atoms,
        family="sqs",
        subtype=f"{lattice}_sqs",
        target_x_Mo=x,
        generator_name=SQS_GENERATOR_NAME,
        generator_version=SQS_GENERATOR_VERSION,
        config_payload=config_payload,
        seed=seed,
        source_metadata={
            "method": "icet special quasirandom structure (simulated annealing)",
            "icet_version": icet.__version__,
        },
        extra_fields={
            "lattice_family": lattice,
            "starting_lattice_constant_A": a0,
            "sqs_pair_cutoff_A": config.sqs.pair_cutoff_A,
            "sqs_triplet_cutoff_A": config.sqs.triplet_cutoff_A,
            "sqs_n_steps": config.sqs.n_steps,
            "sqs_replicate": replicate,
            "sqs_cluster_vector_json": _compact_json(cluster_vector),
            "sqs_cluster_vector_length": len(cluster_vector),
            "sqs_generation_seconds": round(elapsed, 3),
            "icet_version": icet.__version__,
        },
    )


def _compact_json(values: list[float]) -> str:
    import json

    return json.dumps([round(v, 8) for v in values], separators=(",", ":"))


def generate_sqs_ensemble(
    config: BulkEnsembleConfig,
) -> Iterator[GeneratedStructure]:
    """Yield every configured SQS cell, in deterministic order.

    This is a generator on purpose: a production SQS sweep takes tens of
    minutes, so the caller can persist and report each cell as it is
    produced instead of waiting for the whole sweep to finish.
    """
    for lattice in _LATTICE_ORDER:
        for x_Mo in _compositions_for(config, lattice):
            for replicate in range(config.sqs.replicates):
                yield generate_one_sqs(
                    x_Mo=x_Mo,
                    lattice=lattice,
                    replicate=replicate,
                    config=config,
                )
