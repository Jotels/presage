"""Elemental reference structures: fcc Ni and bcc Mo.

fcc Ni (x_Mo = 0.00) serves two roles at once: a plausible limiting
deposited-film hypothesis, and the elemental Ni energy reference. bcc Mo
(x_Mo = 1.00) is an elemental reference ONLY -- pure Mo is not a plausible
product of aqueous Ni-Mo induced codeposition and is deliberately excluded
from experiment composition support.

Lattice constants come from configuration and are starting geometries only.
"""

from __future__ import annotations

from ase.build import bulk as ase_bulk

from presage.ensemble.candidate import GeneratedStructure
from presage.ensemble.config import BulkEnsembleConfig, ElementConfig

ELEMENTAL_GENERATOR_NAME = "elemental_reference"
ELEMENTAL_GENERATOR_VERSION = "1"


def _build(element: ElementConfig, x_Mo: float, role: str) -> GeneratedStructure:
    atoms = ase_bulk(element.symbol, element.lattice, a=element.a_A)
    atoms.set_pbc(True)
    return GeneratedStructure(
        atoms=atoms,
        family="elemental_reference",
        subtype=f"{element.lattice}_{element.symbol}",
        target_x_Mo=x_Mo,
        generator_name=ELEMENTAL_GENERATOR_NAME,
        generator_version=ELEMENTAL_GENERATOR_VERSION,
        config_payload={
            "symbol": element.symbol,
            "lattice": element.lattice,
            "a_A": element.a_A,
        },
        seed=None,
        source_metadata={
            "role": role,
            "starting_lattice_constant_source": "configs/bulk_ensemble.yaml",
        },
        extra_fields={
            "lattice_family": element.lattice,
            "starting_lattice_constant_A": element.a_A,
        },
    )


def generate_elemental_references(
    config: BulkEnsembleConfig,
) -> list[GeneratedStructure]:
    """fcc Ni then bcc Mo, in deterministic order."""
    return [
        _build(
            config.elemental.ni,
            x_Mo=0.0,
            role=("elemental Ni reference and limiting deposited-film hypothesis"),
        ),
        _build(
            config.elemental.mo,
            x_Mo=1.0,
            role="elemental Mo reference endpoint only (not a deposit hypothesis)",
        ),
    ]
