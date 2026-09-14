"""Known ordered Ni-Mo intermetallic anchors from the packaged AFLOW
prototype library.

PRESAGE recovers authoritative crystallographic prototypes from the AFLOW
prototype database packaged with the locally installed pymatgen. It never
invents coordinates, never contacts the Materials Project or any network
service, and never substitutes an unrelated structure for a phase it
cannot find -- a missing phase becomes an explicit generation issue.

Where a prototype record is stored under its type-representative species
(the D0_a prototype is stored as beta-Cu3Ti), the configured
`species_map` performs the substitution while preserving the prototype's
fractional coordinates and cell shape exactly. For such substituted
records the cell may additionally be rescaled ISOTROPICALLY to the
interpolated Ni-Mo atomic volume, because the stored lattice parameters
belong to the representative compound rather than to Ni-Mo; this is
recorded in provenance and is a starting-geometry choice only.
"""

from __future__ import annotations

import json
from importlib import metadata as importlib_metadata
from typing import Any

from pymatgen.analysis.prototypes import AFLOW_PROTOTYPE_LIBRARY
from pymatgen.core.structure import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from presage.ensemble.candidate import GeneratedStructure
from presage.ensemble.composition import (
    canonical_x,
    interpolated_atomic_volume_A3,
)
from presage.ensemble.config import BulkEnsembleConfig, OrderedPhaseConfig
from presage.ensemble.records import GenerationIssue

ORDERED_GENERATOR_NAME = "aflow_prototype"
ORDERED_GENERATOR_VERSION = "1"

PROTOTYPE_SOURCE = "pymatgen packaged AFLOW Library of Crystallographic Prototypes"


def _pymatgen_version_info() -> dict[str, str]:
    """Both the full `pymatgen` distribution (which packages
    `AFLOW_PROTOTYPE_LIBRARY`) and the separate `pymatgen-core` distribution
    (which `pymatgen.core.__version__` actually reports), looked up
    explicitly via `importlib.metadata` rather than guessed from a single
    ambiguous `__version__` attribute."""
    return {
        "pymatgen_version": importlib_metadata.version("pymatgen"),
        "pymatgen_core_version": importlib_metadata.version("pymatgen-core"),
    }


def find_prototype_entry(aflow_label: str) -> dict[str, Any] | None:
    """Look up a prototype record by its AFLOW label in the packaged
    library. Returns None when the label is absent."""
    for entry in AFLOW_PROTOTYPE_LIBRARY:
        if entry["tags"].get("aflow") == aflow_label:
            found: dict[str, Any] = entry
            return found
    return None


def _mo_fraction(structure: Structure) -> float:
    amounts = structure.composition.get_el_amt_dict()
    total = sum(amounts.values())
    return canonical_x(amounts.get("Mo", 0.0) / total)


def _rescale_to_atomic_volume(
    structure: Structure, target_volume_per_atom: float
) -> None:
    """Isotropically rescale the cell to a target atomic volume, preserving
    fractional coordinates and cell shape exactly."""
    structure.scale_lattice(target_volume_per_atom * len(structure))


def recover_ordered_phase(
    phase: OrderedPhaseConfig, config: BulkEnsembleConfig
) -> tuple[GeneratedStructure | None, list[GenerationIssue]]:
    """Recover one ordered anchor, or explain why it could not be recovered."""
    issues: list[GenerationIssue] = []
    versions = _pymatgen_version_info()
    context: dict[str, Any] = {
        "family": "ordered",
        "subtype": phase.name,
        "x_Mo": phase.expected_x_Mo,
    }

    if phase.aflow_label is None:
        issues.append(
            GenerationIssue(
                issue_code="ordered_phase_prototype_unavailable",
                severity="warning",
                message=(
                    f"Ordered phase {phase.name!r} has no AFLOW prototype label "
                    "configured because it is not present in the packaged "
                    "pymatgen AFLOW prototype library. PRESAGE refuses to "
                    "invent coordinates or substitute a different structure, "
                    "so this anchor is omitted from the ensemble. "
                    f"Note: {phase.note or ''}"
                ).strip(),
                details_json=json.dumps(
                    {
                        "expected_reduced_formula": phase.expected_reduced_formula,
                        "expected_space_group_number": (
                            phase.expected_space_group_number
                        ),
                        "prototype_source": PROTOTYPE_SOURCE,
                        **versions,
                    },
                    sort_keys=True,
                ),
                **context,
            )
        )
        return None, issues

    entry = find_prototype_entry(phase.aflow_label)
    if entry is None:
        issues.append(
            GenerationIssue(
                issue_code="ordered_phase_prototype_not_found",
                severity="error",
                message=(
                    f"AFLOW prototype {phase.aflow_label!r} for phase "
                    f"{phase.name!r} was not found in the packaged pymatgen "
                    "prototype library; no fallback structure was fabricated."
                ),
                details_json=json.dumps(versions, sort_keys=True),
                **context,
            )
        )
        return None, issues

    structure: Structure = entry["snl"].structure.copy()
    tags = dict(entry["tags"])
    prototype_formula = structure.composition.reduced_formula
    spg_symbol, spg_number = structure.get_space_group_info()

    if (
        phase.expected_space_group_number is not None
        and spg_number != phase.expected_space_group_number
    ):
        issues.append(
            GenerationIssue(
                issue_code="ordered_phase_symmetry_mismatch",
                severity="error",
                message=(
                    f"Prototype {phase.aflow_label!r} for {phase.name!r} has "
                    f"space group {spg_number} ({spg_symbol}), expected "
                    f"{phase.expected_space_group_number}; anchor omitted "
                    "rather than accepted unverified."
                ),
                **context,
            )
        )
        return None, issues

    if phase.species_map:
        species_map: dict[Any, Any] = dict(phase.species_map)
        structure.replace_species(species_map)

    if structure.composition.reduced_formula != phase.expected_reduced_formula:
        issues.append(
            GenerationIssue(
                issue_code="ordered_phase_composition_mismatch",
                severity="error",
                message=(
                    f"Prototype {phase.aflow_label!r} for {phase.name!r} reduces "
                    f"to {structure.composition.reduced_formula} after species "
                    f"substitution, expected {phase.expected_reduced_formula}; "
                    "anchor omitted."
                ),
                **context,
            )
        )
        return None, issues

    realized_x = _mo_fraction(structure)
    if abs(realized_x - canonical_x(phase.expected_x_Mo)) > 1e-9:
        issues.append(
            GenerationIssue(
                issue_code="ordered_phase_composition_mismatch",
                severity="error",
                message=(
                    f"Prototype {phase.name!r} has x_Mo={realized_x}, expected "
                    f"{phase.expected_x_Mo}; anchor omitted."
                ),
                **context,
            )
        )
        return None, issues

    volume_per_atom_before = structure.volume / len(structure)
    if phase.rescale_to_interpolated_volume:
        _rescale_to_atomic_volume(
            structure, interpolated_atomic_volume_A3(realized_x, config.elemental)
        )
    volume_per_atom_after = structure.volume / len(structure)

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.set_pbc(True)

    source_metadata = {
        "prototype_source": PROTOTYPE_SOURCE,
        "aflow_label": phase.aflow_label,
        "aflow_tags": tags,
        "prototype_reduced_formula_as_stored": prototype_formula,
        "prototype_space_group_symbol": spg_symbol,
        "prototype_space_group_number": spg_number,
        "species_substitution": dict(phase.species_map),
        "volume_per_atom_A3_before_rescale": round(volume_per_atom_before, 6),
        "volume_per_atom_A3_after_rescale": round(volume_per_atom_after, 6),
        **versions,
        "note": phase.note,
    }

    generated = GeneratedStructure(
        atoms=atoms,
        family="ordered",
        subtype=phase.name,
        target_x_Mo=realized_x,
        generator_name=ORDERED_GENERATOR_NAME,
        generator_version=ORDERED_GENERATOR_VERSION,
        config_payload={
            "phase_name": phase.name,
            "aflow_label": phase.aflow_label,
            "species_map": dict(phase.species_map),
            "rescale_to_interpolated_volume": phase.rescale_to_interpolated_volume,
        },
        seed=None,
        source_metadata=source_metadata,
        extra_fields={
            "ordered_phase_name": phase.name,
            "aflow_label": phase.aflow_label,
            "strukturbericht": tags.get("strukturbericht") or phase.strukturbericht,
            "space_group_number": spg_number,
            "space_group_symbol": spg_symbol,
            "prototype_source": PROTOTYPE_SOURCE,
            **versions,
            "species_substitution_json": json.dumps(
                dict(phase.species_map), sort_keys=True
            ),
            "prototype_volume_rescaled": phase.rescale_to_interpolated_volume,
        },
    )
    return generated, issues


def recover_ordered_phases(
    config: BulkEnsembleConfig,
) -> tuple[list[GeneratedStructure], list[GenerationIssue]]:
    structures: list[GeneratedStructure] = []
    issues: list[GenerationIssue] = []
    for phase in config.ordered_phases:
        generated, phase_issues = recover_ordered_phase(phase, config)
        issues.extend(phase_issues)
        if generated is not None:
            structures.append(generated)
    return structures, issues
