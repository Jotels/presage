"""Ordered Ni3Mo / Ni4Mo surfaces from the exact PR3 ordered parents.

PRESAGE never reconstructs these phases from literature and never invents
coordinates: each slab is cut from the exact PR3 ordered parent
`PortableStructure` (itself recovered from the packaged AFLOW prototype
library). Production rematerializes the same recipe from the RELAXED
ordered parent in PR5.

Only STOICHIOMETRIC terminations are accepted. A facet with no
constructible stoichiometric termination becomes an explicit generation
warning and is omitted, never silently replaced by a nonstoichiometric
slab.

No delta-NiMo surface is generated: PR3 contains no authoritative
delta-NiMo parent, and that remains an explicit known missing phase.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pymatgen.core
from pymatgen.core.structure import Structure
from pymatgen.core.surface import SlabGenerator
from pymatgen.io.ase import AseAtomsAdaptor

from presage.ensemble.surface.candidate import SurfaceCandidate
from presage.ensemble.surface.config import (
    OrderedPhaseSurfaceConfig,
    SurfaceEnsembleConfig,
)
from presage.ensemble.surface.disordered import facet_label
from presage.ensemble.surface.layers import (
    apply_single_fixatoms,
    bottom_layers_within_thickness,
    detect_metal_layers,
)
from presage.ensemble.surface.records import SurfaceGenerationIssue

SLAB_BUILDER = "pymatgen.core.surface.SlabGenerator"
SLAB_BUILDER_VERSION = pymatgen.core.__version__


def _lateral_repeats(slab: Any, min_length_A: float) -> tuple[int, int]:
    a, b = slab.lattice.abc[0], slab.lattice.abc[1]
    return (
        max(1, math.ceil(min_length_A / a - 1e-9)),
        max(1, math.ceil(min_length_A / b - 1e-9)),
    )


def generate_terminations(
    *,
    parent: Structure,
    miller: tuple[int, int, int],
    phase: OrderedPhaseSurfaceConfig,
    config: SurfaceEnsembleConfig,
) -> tuple[list[dict[str, Any]], list[SurfaceGenerationIssue]]:
    """Stoichiometric terminations for one facet, deterministically ordered.

    Returns (terminations, issues). Each termination carries its ASE atoms,
    termination index, and pymatgen shift metadata.
    """
    ordered_config = config.ordered
    label = f"{phase.name}({facet_label(miller)})"
    issues: list[SurfaceGenerationIssue] = []

    generator = SlabGenerator(
        parent,
        miller_index=miller,
        min_slab_size=ordered_config.min_slab_size_A,
        min_vacuum_size=ordered_config.min_vacuum_size_A,
        center_slab=ordered_config.center_slab,
        primitive=True,
        lll_reduce=True,
    )
    slabs = generator.get_slabs(symmetrize=False)

    stoichiometric = [
        slab
        for slab in slabs
        if slab.composition.reduced_formula == phase.expected_reduced_formula
    ]
    if not stoichiometric:
        issues.append(
            SurfaceGenerationIssue(
                issue_code="ordered_facet_no_stoichiometric_termination",
                severity="warning",
                message=(
                    f"{label}: no stoichiometric termination could be constructed "
                    f"(expected reduced formula {phase.expected_reduced_formula}); "
                    "facet omitted rather than silently switching to a "
                    "nonstoichiometric slab."
                ),
                family="clean_slab",
                subtype=phase.name,
                facet_label=label,
            )
        )
        return [], issues

    # Deterministic ordering by shift, then formula, for stable selection.
    stoichiometric.sort(key=lambda s: (round(float(s.shift), 6), s.composition.formula))

    terminations: list[dict[str, Any]] = []
    for index, slab in enumerate(stoichiometric):
        if len(terminations) >= ordered_config.max_terminations_per_facet:
            break
        orthogonal = slab.get_orthogonal_c_slab()
        repeat_a, repeat_b = _lateral_repeats(
            orthogonal, ordered_config.min_in_plane_length_A
        )
        supercell = orthogonal.copy()
        supercell.make_supercell([[repeat_a, 0, 0], [0, repeat_b, 0], [0, 0, 1]])

        if len(supercell) > ordered_config.max_clean_slab_atoms:
            issues.append(
                SurfaceGenerationIssue(
                    issue_code="ordered_termination_too_large",
                    severity="warning",
                    message=(
                        f"{label} termination {index} needs {len(supercell)} atoms "
                        f"after a ({repeat_a},{repeat_b}) lateral repeat, exceeding "
                        f"the {ordered_config.max_clean_slab_atoms}-atom preview cap; "
                        "termination skipped."
                    ),
                    family="clean_slab",
                    subtype=phase.name,
                    facet_label=label,
                )
            )
            continue
        if supercell.composition.reduced_formula != phase.expected_reduced_formula:
            issues.append(
                SurfaceGenerationIssue(
                    issue_code="ordered_termination_not_stoichiometric",
                    severity="warning",
                    message=(
                        f"{label} termination {index} lost stoichiometry after "
                        "lateral repeat; termination skipped."
                    ),
                    family="clean_slab",
                    subtype=phase.name,
                    facet_label=label,
                )
            )
            continue

        atoms = AseAtomsAdaptor.get_atoms(supercell)
        atoms.set_pbc([True, True, False])
        terminations.append(
            {
                "atoms": atoms,
                "termination_index": len(terminations),
                "shift": round(float(slab.shift), 6),
                "repeat": (repeat_a, repeat_b),
                "base_atoms": len(orthogonal),
                "n_stoichiometric_candidates": len(stoichiometric),
            }
        )
    return terminations, issues


def finalize_ordered_slab(
    atoms: Any, config: SurfaceEnsembleConfig
) -> tuple[list[list[int]], int]:
    """Detect layers and fix the bottom substrate by THICKNESS.

    Ordered pymatgen slabs have far finer z-layering than the 5-layer ASE
    slabs, so a literal "bottom two z-levels" would fix only ~10% of the
    slab. The fixed region is instead a configured thickness (about two
    close-packed interlayer spacings) and the equivalent detected layer
    count is recorded.
    """
    layers = detect_metal_layers(atoms, config.constraints.layer_tolerance_A)
    fixed_count = bottom_layers_within_thickness(
        atoms, layers, config.constraints.ordered_fixed_thickness_A
    )
    fixed = [i for layer in layers[:fixed_count] for i in layer]
    apply_single_fixatoms(atoms, fixed)
    return layers, fixed_count


def build_ordered_candidate(
    *,
    phase: OrderedPhaseSurfaceConfig,
    miller: tuple[int, int, int],
    termination: dict[str, Any],
    parent_bulk_structure_id: str,
    config: SurfaceEnsembleConfig,
) -> SurfaceCandidate:
    """One clean ordered-phase slab."""
    atoms = termination["atoms"].copy()
    _layers, fixed_count = finalize_ordered_slab(atoms, config)
    label = f"{phase.name}({facet_label(miller)})"
    return SurfaceCandidate(
        atoms=atoms,
        family="clean_slab",
        subtype=phase.name,
        seed=None,
        parent_bulk_structure_id=parent_bulk_structure_id,
        config_payload={
            "phase": phase.name,
            "miller_index": list(miller),
            "termination_index": termination["termination_index"],
            "shift": termination["shift"],
            "lateral_repeat": list(termination["repeat"]),
            "min_slab_size_A": config.ordered.min_slab_size_A,
            "min_vacuum_size_A": config.ordered.min_vacuum_size_A,
            "builder": SLAB_BUILDER,
        },
        extra_fields={
            "lattice_family": "ordered",
            "bulk_lattice_family": "ordered",
            "miller_index": facet_label(miller),
            "facet_label": label,
            "termination_index": termination["termination_index"],
            "termination_shift": termination["shift"],
            "slab_builder": SLAB_BUILDER,
            "slab_builder_version": SLAB_BUILDER_VERSION,
            "segregation_state": "native_termination",
            "fixed_layer_count": fixed_count,
            "ordered_phase": phase.name,
        },
    )


def apply_ordered_swap(
    atoms: Any, *, state: str, config: SurfaceEnsembleConfig
) -> tuple[Any | None, list[dict[str, Any]]]:
    """A deterministic top-vs-interior Ni/Mo swap on an ordered slab.

    Split out from `build_ordered_swap_candidate` so the PR5 production
    campaign can reapply exactly this operation to a RELAXED production
    parent. Global stoichiometry is preserved exactly and the bottom fixed
    layers are never altered. Returns (None, []) when the swap is not
    chemically possible (e.g. no Mo available to promote), which callers
    record rather than force.
    """
    out = atoms.copy()
    layers = detect_metal_layers(out, config.constraints.layer_tolerance_A)
    fixed_count = bottom_layers_within_thickness(
        out, layers, config.constraints.ordered_fixed_thickness_A
    )
    mobile = layers[fixed_count:]
    if len(mobile) < 2:
        return None, []

    symbols = list(out.get_chemical_symbols())
    top = mobile[-1]
    interior = [i for layer in mobile[:-1] for i in layer]
    swaps: list[dict[str, Any]] = []

    if state == "mo_surface_enriched_swap":
        sources = [i for i in sorted(interior) if symbols[i] == "Mo"]
        targets = [i for i in sorted(top) if symbols[i] == "Ni"]
    elif state == "ni_surface_enriched_swap":
        sources = [i for i in sorted(interior) if symbols[i] == "Ni"]
        targets = [i for i in sorted(top) if symbols[i] == "Mo"]
    else:
        raise ValueError(f"unknown ordered swap state: {state!r}")

    if not sources or not targets:
        return None, []

    for target, source in zip(targets, sources, strict=False):
        symbols[target], symbols[source] = symbols[source], symbols[target]
        swaps.append(
            {
                "top_index": target,
                "interior_index": source,
                "new_species_on_top": symbols[target],
            }
        )

    out.set_chemical_symbols(symbols)
    finalize_ordered_slab(out, config)
    return out, swaps


def build_ordered_swap_candidate(
    *,
    parent: SurfaceCandidate,
    state: str,
    config: SurfaceEnsembleConfig,
) -> tuple[SurfaceCandidate | None, list[dict[str, Any]]]:
    """A deterministic top-vs-interior Ni/Mo swap variant of an ordered slab.

    Global stoichiometry is preserved exactly and the bottom fixed layers
    are never altered. Returns (None, []) when the swap is not chemically
    possible (e.g. no Mo available to promote).
    """
    atoms, swaps = apply_ordered_swap(parent.atoms, state=state, config=config)
    if atoms is None:
        return None, []
    _layers, fixed_count = finalize_ordered_slab(atoms, config)

    extra = dict(parent.extra_fields)
    extra["segregation_state"] = state
    extra["fixed_layer_count"] = fixed_count
    return (
        SurfaceCandidate(
            atoms=atoms,
            family="segregation_variant",
            subtype=state,
            seed=None,
            parent_bulk_structure_id=parent.parent_bulk_structure_id,
            config_payload={**parent.config_payload, "swap_state": state},
            extra_fields=extra,
        ),
        swaps,
    )


def load_ordered_parent(structure_json_path: Any) -> tuple[Structure, Any]:
    """Load a PR3 ordered parent as (pymatgen Structure, ase Atoms)."""
    from presage.ensemble.surface.io import read_bulk_structure

    portable, atoms = read_bulk_structure(structure_json_path)
    del portable
    return AseAtomsAdaptor.get_structure(atoms), atoms


def swap_variant_targets(config: SurfaceEnsembleConfig) -> set[tuple[str, str]]:
    """(phase, facet label) pairs designated for surface swap variants."""
    return {
        (target.phase, facet_label(target.miller))
        for target in config.ordered.swap_variant_facets
    }


def serialize_swaps(swaps: list[dict[str, Any]]) -> str:
    return json.dumps(swaps, sort_keys=True)
