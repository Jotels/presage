"""Orchestration of the PRESAGE surface/interface ensemble generation (PR4).

PR4's only scientific inputs are the PR3 bulk ensemble and the two
configuration files. It never opens the curated experiment table, so no
retrospective HER performance label can reach the surface hypotheses.

Writes the PR4 output contract under a caller-supplied root:

    surface_structures.{csv,parquet}
    adsorption_sites.{csv,parquet}
    generation_issues.csv
    structures/<structure_id>.{json,extxyz}
    generation_manifest.json        # written LAST, completion marker
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms

from presage.calc.io import assert_safe_output_root
from presage.ensemble.composition import canonical_x, derive_seed
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.store import STRUCTURES_DIRNAME, structures_dir, write_structure
from presage.ensemble.surface import adsorbates as ads
from presage.ensemble.surface import water as solvent
from presage.ensemble.surface.candidate import SurfaceCandidate
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.disordered import (
    build_disordered_candidate,
    build_segregation_candidate,
    build_stepped_candidate,
    facet_label,
    resolve_layers,
)
from presage.ensemble.surface.io import (
    find_ordered_parent,
    load_bulk_structures_table,
    load_composition_hypotheses,
)
from presage.ensemble.surface.layers import (
    detect_metal_layers,
    fixed_indices_of,
    metal_indices,
    second_layer_indices,
    surface_area_A2,
    top_layer_indices,
    vacuum_thickness_A,
    x_mo_of,
)
from presage.ensemble.surface.ordered import (
    build_ordered_candidate,
    build_ordered_swap_candidate,
    generate_terminations,
    load_ordered_parent,
)
from presage.ensemble.surface.records import (
    SURFACE_GENERATION_SCHEMA_VERSION,
    AdsorptionSiteRecord,
    SurfaceGenerationIssue,
    SurfaceStructureRecord,
    realization_suffix,
)
from presage.ensemble.surface.sites import (
    build_site_catalog,
    enumerate_site_candidates,
)
from presage.ensemble.surface.validate import (
    min_metal_metal_distance,
    min_nonbonded_distance,
    validate_surface_structure,
)
from presage.ingest.hashing import sha256_file

MANIFEST_FILENAME = "generation_manifest.json"

# Deterministic retry budget for re-seeding a disordered lateral layout that
# collides with an already-generated replicate. Not a scientific parameter:
# it only bounds how hard the generator tries before recording a duplicate.
MAX_LAYOUT_ATTEMPTS = 8

_TABLE_FILES = (
    "surface_structures.csv",
    "surface_structures.parquet",
    "adsorption_sites.csv",
    "adsorption_sites.parquet",
    "generation_issues.csv",
)

_BULK_SOURCE_FILES = ("generation_manifest.json", "structures.csv")


class SurfaceEnsembleExistsError(RuntimeError):
    """Raised when a completed ensemble already exists and force is unset."""


@dataclass
class SurfaceEnsembleResult:
    structures: list[SurfaceStructureRecord] = field(default_factory=list)
    sites: list[AdsorptionSiteRecord] = field(default_factory=list)
    issues: list[SurfaceGenerationIssue] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)


def _group_id(prefix: str, payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"{prefix}_" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]


def _package_versions() -> dict[str, str]:
    from importlib import metadata as importlib_metadata

    versions: dict[str, str] = {"python": platform.python_version()}
    for distribution in (
        "presage",
        "ase",
        "pymatgen",
        "pymatgen-core",
        "numpy",
        "pandas",
        # The adsorption-site catalog is symmetry-reduced through
        # pymatgen's AdsorbateSiteFinder, which reaches spglib for the
        # surface symmetry and scipy for the neighbour/Delaunay work.
        # Which representatives survive is therefore sensitive to these
        # two, and auditing a site catalog is impossible without knowing
        # which versions produced it.
        "scipy",
        "spglib",
    ):
        try:
            versions[distribution] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:  # pragma: no cover
            versions[distribution] = "unknown"
    return versions


@dataclass
class RegisteredSurface:
    """A written surface, reusable as a parent for derived states."""

    structure_id: str
    candidate: SurfaceCandidate
    atoms: Atoms
    layers: list[list[int]]
    composition_hypothesis_id: str | None
    miller: tuple[int, int, int]
    sites: list[AdsorptionSiteRecord] = field(default_factory=list)


class _Collector:
    """Validates, writes, and records generated surface structures."""

    def __init__(
        self,
        *,
        root: Path,
        config: SurfaceEnsembleConfig,
        created_at: datetime,
    ) -> None:
        self.root = root
        self.config = config
        self.created_at = created_at
        self.records: list[SurfaceStructureRecord] = []
        self.sites: list[AdsorptionSiteRecord] = []
        self.issues: list[SurfaceGenerationIssue] = []
        self._seen: set[str] = set()

    def is_duplicate(self, candidate: SurfaceCandidate) -> bool:
        """Whether this candidate is byte-identical to one already kept.

        Lets a caller re-seed and retry before committing, instead of only
        learning about a collision after the duplicate has been dropped.
        """
        from presage.structures.model import portable_from_ase

        return portable_from_ase(candidate.atoms).structure_id in self._seen

    def add(
        self,
        candidate: SurfaceCandidate,
        *,
        composition_hypothesis_id: str | None = None,
        expect_constraint: bool = True,
    ) -> str | None:
        """Validate and persist one structure; returns its ID or None."""
        from presage.structures.model import portable_from_ase

        atoms = candidate.atoms
        try:
            fixed = fixed_indices_of(atoms)
        except Exception as exc:  # noqa: BLE001 - reported, never raised onward
            self.issues.append(
                SurfaceGenerationIssue(
                    issue_code="invalid_constraint",
                    severity="error",
                    message=str(exc),
                    family=candidate.family,
                    subtype=candidate.subtype,
                )
            )
            return None

        structure_id = portable_from_ase(atoms).structure_id
        issues = validate_surface_structure(
            atoms=atoms,
            family=candidate.family,
            subtype=candidate.subtype,
            config=self.config,
            expect_constraint=expect_constraint,
            fixed_indices=fixed,
            structure_id=structure_id,
        )
        if issues:
            self.issues.extend(issues)
            return None

        if structure_id in self._seen:
            self.issues.append(
                SurfaceGenerationIssue(
                    issue_code="duplicate_structure_id",
                    severity="warning",
                    message=(
                        "generation produced an exact duplicate of an existing "
                        "surface structure; the duplicate was dropped"
                    ),
                    family=candidate.family,
                    subtype=candidate.subtype,
                    structure_id=structure_id,
                )
            )
            return None

        record = self._build_record(
            candidate=candidate,
            composition_hypothesis_id=composition_hypothesis_id,
            fixed=fixed,
        )
        self._seen.add(structure_id)
        self.records.append(record)
        return record.structure_id

    def _build_record(
        self,
        *,
        candidate: SurfaceCandidate,
        composition_hypothesis_id: str | None,
        fixed: list[int],
    ) -> SurfaceStructureRecord:
        atoms = candidate.atoms
        portable, json_rel, extxyz_rel, json_sha, extxyz_sha = write_structure(
            self.root, atoms
        )
        extra = dict(candidate.extra_fields)
        # `crystallographic_layers` is set by builders whose surface splits
        # each real layer across several z-levels (fcc(211) terraces). The
        # record must describe crystallographic layers, not raw z-levels,
        # or `top_layer_indices_json` would hold a sliver of the real top
        # layer and the fixed set would not match `fixed_layer_count`.
        expected_layers = extra.pop("crystallographic_layers", None)
        layers = resolve_layers(
            atoms,
            self.config,
            n_expected=int(expected_layers) if expected_layers else None,
        )
        metals = metal_indices(atoms)
        symbols = atoms.get_chemical_symbols()
        metal_symbols = [symbols[i] for i in metals]
        top = top_layer_indices(layers)
        second = second_layer_indices(layers)
        has_light = bool(set(symbols) - {"Ni", "Mo"})

        production = self.config.production
        routing = self.config.task_routing
        policy = (
            production.ordered_parent_policy
            if extra.get("lattice_family") == "ordered"
            else production.disordered_parent_policy
        )

        return SurfaceStructureRecord(
            structure_id=portable.structure_id,
            family=candidate.family,
            subtype=candidate.subtype,
            parent_surface_structure_id=candidate.parent_surface_structure_id,
            parent_bulk_structure_id=candidate.parent_bulk_structure_id,
            composition_hypothesis_id=composition_hypothesis_id,
            preview_geometry=True,
            production_parent_policy=policy,
            production_materialization_stage=production.production_materialization_stage,
            bulk_lattice_family=extra.get("bulk_lattice_family", "fcc"),
            nominal_parent_x_Mo=extra.get("nominal_parent_x_Mo"),
            preview_lattice_source=production.preview_lattice_source,
            preview_lattice_constant_A=extra.get("preview_lattice_constant_A"),
            sqs_hypothesis_family=extra.get("sqs_hypothesis_family"),
            recommended_task=routing.primary_surface_task,
            task_reason=routing.task_reason,
            reference_group_id=extra.get("reference_group_id"),
            reaction_pair_id=extra.get("reaction_pair_id"),
            reaction_role=extra.get("reaction_role"),
            miller_index=extra.get("miller_index"),
            facet_label=extra.get("facet_label"),
            lattice_family=extra.get("lattice_family", "fcc"),
            termination_index=extra.get("termination_index"),
            termination_shift=extra.get("termination_shift"),
            slab_builder=extra.get("slab_builder", "ase.build"),
            slab_builder_version=extra.get("slab_builder_version", ""),
            surface_area_A2=surface_area_A2(atoms),
            vacuum_A=vacuum_thickness_A(atoms),
            n_atoms=len(atoms),
            n_metal_atoms=len(metals),
            n_Ni=metal_symbols.count("Ni"),
            n_Mo=metal_symbols.count("Mo"),
            n_layers=len(layers),
            fixed_layer_count=int(extra.get("fixed_layer_count", 0) or 0),
            fixed_atom_indices_json=json.dumps(fixed),
            top_layer_indices_json=json.dumps(top),
            second_layer_indices_json=json.dumps(second),
            top_layer_x_Mo=x_mo_of(atoms, top) if top else None,
            second_layer_x_Mo=x_mo_of(atoms, second) if second else None,
            total_metal_x_Mo=x_mo_of(atoms, metals),
            layer_compositions_json=extra.get("layer_compositions_json"),
            segregation_state=extra.get("segregation_state"),
            segregation_swaps_json=extra.get("segregation_swaps_json"),
            defect_type=extra.get("defect_type"),
            removed_species=extra.get("removed_species"),
            removed_parent_index=extra.get("removed_parent_index"),
            realized_x_Mo=x_mo_of(atoms, metals),
            adsorbate_state=extra.get("adsorbate_state"),
            adsorption_site_id=extra.get("adsorption_site_id"),
            adsorbate_counts_json=extra.get("adsorbate_counts_json"),
            realized_coverage_ML=extra.get("realized_coverage_ML"),
            site_representative_index=extra.get("site_representative_index"),
            reaction_pair_index=extra.get("reaction_pair_index"),
            water_packing_index=extra.get("water_packing_index"),
            n_water=extra.get("n_water"),
            solvent_seed=extra.get("solvent_seed"),
            target_water_density_g_cm3=extra.get("target_water_density_g_cm3"),
            realized_nominal_water_density_g_cm3=extra.get(
                "realized_nominal_water_density_g_cm3"
            ),
            solvent_region_bounds_json=extra.get("solvent_region_bounds_json"),
            min_metal_metal_distance_A=min_metal_metal_distance(atoms),
            min_nonbonded_distance_A=(
                min_nonbonded_distance(
                    atoms, bond_max_A=self.config.sanity.water_OH_bond_max_A
                )
                if has_light
                else None
            ),
            cell_volume_A3=float(abs(np.linalg.det(atoms.get_cell().array))),
            pbc_json=json.dumps([bool(p) for p in atoms.get_pbc()]),
            structure_json_relative_path=json_rel,
            extxyz_relative_path=extxyz_rel,
            structure_json_sha256=json_sha,
            extxyz_sha256=extxyz_sha,
            created_at=self.created_at,
            generator_config_json=json.dumps(
                candidate.config_payload, sort_keys=True, default=str
            ),
            seed=candidate.seed,
        )


def _layer_payload(atoms: Atoms, layers: list[list[int]]) -> str:
    from presage.ensemble.surface.layers import layer_composition_summary

    return json.dumps(layer_composition_summary(atoms, layers), sort_keys=True)


def _segregation_group(
    *,
    lattice: str,
    facet: str,
    x_Mo: float,
    n_atoms: int,
    lattice_constant: float | None,
) -> str:
    return _group_id(
        "seg",
        {
            "lattice": lattice,
            "facet": facet,
            "x_Mo": round(float(x_Mo), 6),
            "n_atoms": n_atoms,
            "preview_lattice_constant_A": round(float(lattice_constant), 6)
            if lattice_constant is not None
            else None,
        },
    )


def generate_surface_ensemble(
    *,
    bulk_root: Path,
    output_root: Path,
    config: SurfaceEnsembleConfig,
    bulk_config: BulkEnsembleConfig,
    config_path: Path | None = None,
    bulk_config_path: Path | None = None,
    force: bool = False,
    progress: Any | None = None,
) -> SurfaceEnsembleResult:
    """Generate the full surface/interface ensemble and write the contract."""
    assert_safe_output_root(output_root)
    _prepare_output_root(output_root, force=force)

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    created_at = datetime.now(UTC)
    bulk_structures = load_bulk_structures_table(bulk_root)
    composition_ids = load_composition_hypotheses(bulk_root)
    collector = _Collector(root=output_root, config=config, created_at=created_at)

    registry: dict[tuple[Any, ...], RegisteredSurface] = {}

    report("disordered fcc/bcc backbones")
    _generate_disordered(
        collector=collector,
        registry=registry,
        config=config,
        bulk_config=bulk_config,
        composition_ids=composition_ids,
    )

    report("stepped fcc(211) surfaces")
    _generate_stepped(
        collector=collector,
        registry=registry,
        config=config,
        bulk_config=bulk_config,
        composition_ids=composition_ids,
    )

    report("ordered Ni3Mo / Ni4Mo surfaces")
    _generate_ordered(
        collector=collector,
        registry=registry,
        config=config,
        bulk_root=bulk_root,
        bulk_structures=bulk_structures,
        composition_ids=composition_ids,
    )

    report("surface vacancies")
    _generate_vacancies(collector=collector, registry=registry, config=config)

    report("adsorption-site catalog and adsorbate states")
    _generate_catalytic_states(collector=collector, registry=registry, config=config)

    report("oxygen-covered surfaces")
    _generate_oxygen_states(collector=collector, registry=registry, config=config)

    report("explicit-water interfaces")
    _generate_water_states(collector=collector, registry=registry, config=config)

    result = SurfaceEnsembleResult(
        structures=collector.records,
        sites=collector.sites,
        issues=collector.issues,
    )

    report("writing tables and manifest")
    result.manifest = _write_outputs(
        result=result,
        output_root=output_root,
        bulk_root=bulk_root,
        config=config,
        config_path=config_path,
        bulk_config_path=bulk_config_path,
        created_at=created_at,
    )
    return result


# --- Backbone --------------------------------------------------------------


def _register(
    registry: dict[tuple[Any, ...], RegisteredSurface],
    key: tuple[Any, ...],
    surface: RegisteredSurface,
) -> None:
    registry[key] = surface


def _generate_disordered(
    *,
    collector: _Collector,
    registry: dict[tuple[Any, ...], RegisteredSurface],
    config: SurfaceEnsembleConfig,
    bulk_config: BulkEnsembleConfig,
    composition_ids: dict[float, str],
) -> None:
    for lattice, surface_config in (
        ("fcc", config.disordered_fcc),
        ("bcc", config.disordered_bcc),
    ):
        n_layers = surface_config.size[2]
        for miller in surface_config.facets:
            for x_Mo in surface_config.x_Mo:
                x = canonical_x(x_Mo)
                parents: dict[int, SurfaceCandidate] = {}
                # A pure-element slab has no substitutional freedom, so a
                # second "replicate" would be an exact duplicate by
                # construction rather than an independent layout.
                is_pure = x in (0.0, 1.0)
                n_replicates = 1 if is_pure else surface_config.replicates
                if is_pure and surface_config.replicates > 1:
                    collector.issues.append(
                        SurfaceGenerationIssue(
                            issue_code="single_replicate_pure_composition",
                            severity="info",
                            message=(
                                f"{lattice}({facet_label(miller)}) x_Mo={x}: pure "
                                "composition has no substitutional freedom, so only "
                                "one replicate was generated."
                            ),
                            family="clean_slab",
                            subtype="bulk_like",
                            facet_label=f"{lattice}({facet_label(miller)})",
                            x_Mo=x,
                        )
                    )
                for replicate in range(n_replicates):
                    candidate = None
                    build_error: Exception | None = None
                    for attempt in range(MAX_LAYOUT_ATTEMPTS):
                        try:
                            candidate = build_disordered_candidate(
                                lattice=lattice,
                                miller=miller,
                                x_Mo=x,
                                replicate=replicate,
                                config=config,
                                bulk_config=bulk_config,
                                surface_config=surface_config,
                                layout_attempt=attempt,
                            )
                        except Exception as exc:  # noqa: BLE001
                            build_error = exc
                            candidate = None
                            break
                        if not collector.is_duplicate(candidate):
                            break
                    if build_error is not None:
                        collector.issues.append(
                            SurfaceGenerationIssue(
                                issue_code="disordered_slab_build_failed",
                                severity="error",
                                message=f"{lattice}{miller} x_Mo={x}: {build_error}",
                                family="clean_slab",
                                subtype="bulk_like",
                                facet_label=f"{lattice}({facet_label(miller)})",
                                x_Mo=x,
                            )
                        )
                        continue
                    assert candidate is not None

                    layers = resolve_layers(
                        candidate.atoms, config, n_expected=n_layers
                    )
                    candidate.extra_fields["crystallographic_layers"] = n_layers
                    candidate.extra_fields["fixed_layer_count"] = (
                        config.constraints.disordered_fixed_layer_count
                    )
                    candidate.extra_fields["layer_compositions_json"] = _layer_payload(
                        candidate.atoms, layers
                    )
                    candidate.extra_fields["reference_group_id"] = _segregation_group(
                        lattice=lattice,
                        facet=facet_label(miller),
                        x_Mo=x,
                        n_atoms=len(candidate.atoms),
                        lattice_constant=candidate.extra_fields.get(
                            "preview_lattice_constant_A"
                        ),
                    )
                    structure_id = collector.add(
                        candidate, composition_hypothesis_id=composition_ids.get(x)
                    )
                    if structure_id is None:
                        continue
                    parents[replicate] = candidate
                    _register(
                        registry,
                        (lattice, facet_label(miller), x, "bulk_like", replicate),
                        RegisteredSurface(
                            structure_id=structure_id,
                            candidate=candidate,
                            atoms=candidate.atoms,
                            layers=layers,
                            composition_hypothesis_id=composition_ids.get(x),
                            miller=miller,
                        ),
                    )

                if miller != surface_config.segregation_facet:
                    continue
                minimum = surface_config.segregation_min_x_Mo
                maximum = surface_config.segregation_max_x_Mo
                if minimum is not None and x < minimum:
                    continue
                if maximum is not None and x > maximum:
                    continue

                # Which clean layouts feed segregation is its OWN config
                # axis, not "whatever the clean-slab stage happened to
                # produce": raising `replicates` for clean-surface coverage
                # must not silently multiply the segregation output. Each
                # selected parent is then attempted independently, because
                # a state that no suitable swap pair exists for on one
                # layout is not thereby impossible on another, so failures
                # stay local.
                selected_parents = (
                    surface_config.resolved_segregation_parent_replicate_indices
                )
                for replicate in selected_parents:
                    if replicate not in parents:
                        # Config selected this layout, but the clean-slab
                        # stage did not produce it (build failure, an
                        # exact-duplicate rejection, or a pure composition
                        # that collapses to a single layout). Record the
                        # gap rather than quietly segregating a DIFFERENT
                        # parent than the one that was asked for.
                        collector.issues.append(
                            SurfaceGenerationIssue(
                                issue_code="segregation_parent_layout_unavailable",
                                severity="warning",
                                message=(
                                    f"{lattice}({facet_label(miller)}) x_Mo={x}: "
                                    f"clean parent replicate {replicate} was "
                                    "selected as a segregation parent but was not "
                                    "generated, so no segregation variant was "
                                    "built from it and no other layout was "
                                    "substituted for it."
                                ),
                                family="segregation_variant",
                                subtype="parent_layout",
                                facet_label=f"{lattice}({facet_label(miller)})",
                                x_Mo=x,
                            )
                        )
                        continue
                    for state in surface_config.segregation_states:
                        variant, swaps = build_segregation_candidate(
                            parent=parents[replicate],
                            state=state,
                            config=config,
                            n_layers=n_layers,
                        )
                        if not swaps:
                            # No chemically meaningful swap on THIS layout.
                            # The unchanged clean slab is never re-emitted
                            # under a segregation label to reach a count.
                            collector.issues.append(
                                SurfaceGenerationIssue(
                                    issue_code="segregation_state_not_realizable",
                                    severity="warning",
                                    message=(
                                        f"{lattice}({facet_label(miller)}) "
                                        f"x_Mo={x} replicate={replicate}: {state} "
                                        "required no swap on this parent layout "
                                        "(no suitable Ni/Mo pair), so the variant "
                                        "was omitted rather than emitting the "
                                        "unchanged clean slab under a segregation "
                                        "label. Another parent layout may still "
                                        "realize this state."
                                    ),
                                    family="segregation_variant",
                                    subtype=state,
                                    facet_label=f"{lattice}({facet_label(miller)})",
                                    x_Mo=x,
                                )
                            )
                            continue
                        layers = resolve_layers(
                            variant.atoms, config, n_expected=n_layers
                        )
                        variant.extra_fields["crystallographic_layers"] = n_layers
                        variant.extra_fields["fixed_layer_count"] = (
                            config.constraints.disordered_fixed_layer_count
                        )
                        variant.extra_fields["layer_compositions_json"] = (
                            _layer_payload(variant.atoms, layers)
                        )
                        variant.extra_fields["segregation_swaps_json"] = json.dumps(
                            swaps, sort_keys=True
                        )
                        variant.parent_surface_structure_id = registry[
                            (lattice, facet_label(miller), x, "bulk_like", replicate)
                        ].structure_id
                        structure_id = collector.add(
                            variant, composition_hypothesis_id=composition_ids.get(x)
                        )
                        if structure_id is None:
                            continue
                        _register(
                            registry,
                            (lattice, facet_label(miller), x, state, replicate),
                            RegisteredSurface(
                                structure_id=structure_id,
                                candidate=variant,
                                atoms=variant.atoms,
                                layers=layers,
                                composition_hypothesis_id=composition_ids.get(x),
                                miller=miller,
                            ),
                        )


def _generate_stepped(
    *,
    collector: _Collector,
    registry: dict[tuple[Any, ...], RegisteredSurface],
    config: SurfaceEnsembleConfig,
    bulk_config: BulkEnsembleConfig,
    composition_ids: dict[float, str],
) -> None:
    stepped = config.stepped
    n_layers = stepped.size[2]
    for x_Mo in stepped.x_Mo:
        x = canonical_x(x_Mo)
        # A pure-element stepped slab has no substitutional freedom, so a
        # second "layout" would be an exact duplicate by construction.
        is_pure = x in (0.0, 1.0)
        n_replicates = 1 if is_pure else stepped.replicates
        if is_pure and stepped.replicates > 1:
            collector.issues.append(
                SurfaceGenerationIssue(
                    issue_code="single_replicate_pure_composition",
                    severity="info",
                    message=(
                        f"fcc({facet_label(stepped.facet)}) x_Mo={x}: pure "
                        "composition has no substitutional freedom, so only one "
                        "stepped layout was generated."
                    ),
                    family="stepped_surface",
                    subtype="bulk_like",
                    facet_label=f"fcc({facet_label(stepped.facet)})",
                    x_Mo=x,
                )
            )
        for state in stepped.states:
            for replicate in range(n_replicates):
                candidate = None
                build_error: Exception | None = None
                # Small, highly symmetric terrace cells have few distinct
                # farthest-point outcomes, so a later replicate can collide
                # with an earlier one; re-seed deterministically instead of
                # shipping the same layout twice as independent coverage.
                for attempt in range(MAX_LAYOUT_ATTEMPTS):
                    try:
                        candidate = build_stepped_candidate(
                            x_Mo=x,
                            state=state,
                            config=config,
                            bulk_config=bulk_config,
                            replicate=replicate,
                            layout_attempt=attempt,
                        )
                    except Exception as exc:  # noqa: BLE001
                        build_error = exc
                        candidate = None
                        break
                    if not collector.is_duplicate(candidate):
                        break
                if build_error is not None:
                    collector.issues.append(
                        SurfaceGenerationIssue(
                            issue_code="stepped_slab_build_failed",
                            severity="error",
                            message=f"fcc211 x_Mo={x} {state}: {build_error}",
                            family="stepped_surface",
                            subtype=state,
                            x_Mo=x,
                        )
                    )
                    break
                assert candidate is not None

                layers = resolve_layers(candidate.atoms, config, n_expected=n_layers)
                swaps = candidate.extra_fields.pop("segregation_swaps", [])
                candidate.extra_fields["segregation_swaps_json"] = json.dumps(
                    swaps, sort_keys=True
                )
                candidate.extra_fields["crystallographic_layers"] = n_layers
                candidate.extra_fields["fixed_layer_count"] = (
                    config.constraints.disordered_fixed_layer_count
                )
                candidate.extra_fields["layer_compositions_json"] = _layer_payload(
                    candidate.atoms, layers
                )
                candidate.extra_fields["reference_group_id"] = _segregation_group(
                    lattice="fcc",
                    facet=facet_label(stepped.facet),
                    x_Mo=x,
                    n_atoms=len(candidate.atoms),
                    lattice_constant=candidate.extra_fields.get(
                        "preview_lattice_constant_A"
                    ),
                )
                structure_id = collector.add(
                    candidate, composition_hypothesis_id=composition_ids.get(x)
                )
                if structure_id is not None:
                    _register(
                        registry,
                        ("fcc", facet_label(stepped.facet), x, state, replicate),
                        RegisteredSurface(
                            structure_id=structure_id,
                            candidate=candidate,
                            atoms=candidate.atoms,
                            layers=layers,
                            composition_hypothesis_id=composition_ids.get(x),
                            miller=stepped.facet,
                        ),
                    )


def _generate_ordered(
    *,
    collector: _Collector,
    registry: dict[tuple[Any, ...], RegisteredSurface],
    config: SurfaceEnsembleConfig,
    bulk_root: Path,
    bulk_structures: pd.DataFrame,
    composition_ids: dict[float, str],
) -> None:
    swap_targets = {
        (target.phase, facet_label(target.miller))
        for target in config.ordered.swap_variant_facets
    }
    for phase in config.ordered.phases:
        try:
            parent_id, relative_path = find_ordered_parent(bulk_structures, phase.name)
            parent_structure, _atoms = load_ordered_parent(bulk_root / relative_path)
        except Exception as exc:  # noqa: BLE001
            collector.issues.append(
                SurfaceGenerationIssue(
                    issue_code="ordered_parent_unavailable",
                    severity="error",
                    message=f"{phase.name}: {exc}",
                    family="clean_slab",
                    subtype=phase.name,
                )
            )
            continue

        for miller in phase.facets:
            label = facet_label(miller)
            try:
                terminations, issues = generate_terminations(
                    parent=parent_structure,
                    miller=miller,
                    phase=phase,
                    config=config,
                )
            except Exception as exc:  # noqa: BLE001
                collector.issues.append(
                    SurfaceGenerationIssue(
                        issue_code="ordered_slab_build_failed",
                        severity="error",
                        message=f"{phase.name}({label}): {exc}",
                        family="clean_slab",
                        subtype=phase.name,
                        facet_label=f"{phase.name}({label})",
                    )
                )
                continue
            collector.issues.extend(issues)

            for termination in terminations:
                candidate = build_ordered_candidate(
                    phase=phase,
                    miller=miller,
                    termination=termination,
                    parent_bulk_structure_id=parent_id,
                    config=config,
                )
                layers = detect_metal_layers(
                    candidate.atoms, config.constraints.layer_tolerance_A
                )
                x_total = x_mo_of(candidate.atoms, metal_indices(candidate.atoms))
                candidate.extra_fields["nominal_parent_x_Mo"] = round(x_total, 6)
                candidate.extra_fields["layer_compositions_json"] = _layer_payload(
                    candidate.atoms, layers
                )
                candidate.extra_fields["reference_group_id"] = _group_id(
                    "ord",
                    {
                        "phase": phase.name,
                        "facet": label,
                        "n_atoms": len(candidate.atoms),
                    },
                )
                composition_id = composition_ids.get(canonical_x(x_total))
                structure_id = collector.add(
                    candidate, composition_hypothesis_id=composition_id
                )
                if structure_id is None:
                    continue
                key = (
                    "ordered",
                    phase.name,
                    label,
                    termination["termination_index"],
                )
                _register(
                    registry,
                    key,
                    RegisteredSurface(
                        structure_id=structure_id,
                        candidate=candidate,
                        atoms=candidate.atoms,
                        layers=layers,
                        composition_hypothesis_id=composition_id,
                        miller=miller,
                    ),
                )

                if (
                    termination["termination_index"] != 0
                    or (phase.name, label) not in swap_targets
                ):
                    continue
                for state in config.ordered.swap_variant_states:
                    variant, swaps = build_ordered_swap_candidate(
                        parent=candidate, state=state, config=config
                    )
                    if variant is None:
                        collector.issues.append(
                            SurfaceGenerationIssue(
                                issue_code="ordered_swap_not_possible",
                                severity="warning",
                                message=(
                                    f"{phase.name}({label}): {state} is not "
                                    "chemically possible on this termination "
                                    "(no suitable Ni/Mo pair available); variant "
                                    "omitted."
                                ),
                                family="segregation_variant",
                                subtype=state,
                                facet_label=f"{phase.name}({label})",
                            )
                        )
                        continue
                    variant.parent_surface_structure_id = structure_id
                    variant_layers = detect_metal_layers(
                        variant.atoms, config.constraints.layer_tolerance_A
                    )
                    variant.extra_fields["segregation_swaps_json"] = json.dumps(
                        swaps, sort_keys=True
                    )
                    variant.extra_fields["layer_compositions_json"] = _layer_payload(
                        variant.atoms, variant_layers
                    )
                    variant_id = collector.add(
                        variant, composition_hypothesis_id=composition_id
                    )
                    if variant_id is not None:
                        _register(
                            registry,
                            ("ordered", phase.name, label, f"swap_{state}"),
                            RegisteredSurface(
                                structure_id=variant_id,
                                candidate=variant,
                                atoms=variant.atoms,
                                layers=variant_layers,
                                composition_hypothesis_id=composition_id,
                                miller=miller,
                            ),
                        )


# --- Derived states --------------------------------------------------------


def _disordered_key(reference: Any) -> tuple[Any, ...]:
    return (
        reference.lattice,
        facet_label(reference.miller),
        canonical_x(reference.x_Mo),
        reference.state,
        reference.replicate,
    )


def _ordered_key(reference: Any) -> tuple[Any, ...]:
    return ("ordered", reference.phase, facet_label(reference.miller), 0)


def _resolve_parents(
    *,
    registry: dict[tuple[Any, ...], RegisteredSurface],
    disordered: list[Any],
    ordered: list[Any],
    collector: _Collector,
    context: str,
) -> list[RegisteredSurface]:
    """Look up configured parents, recording an issue for any that are
    missing rather than silently skipping them."""
    resolved: list[RegisteredSurface] = []
    for reference in disordered:
        key = _disordered_key(reference)
        surface = registry.get(key)
        if surface is None:
            collector.issues.append(
                SurfaceGenerationIssue(
                    issue_code="parent_surface_unavailable",
                    severity="warning",
                    message=f"{context}: no generated surface for {key}",
                )
            )
            continue
        resolved.append(surface)
    for reference in ordered:
        key = _ordered_key(reference)
        surface = registry.get(key)
        if surface is None:
            collector.issues.append(
                SurfaceGenerationIssue(
                    issue_code="parent_surface_unavailable",
                    severity="warning",
                    message=(
                        f"{context}: no generated ordered surface for "
                        f"{reference.phase}({facet_label(reference.miller)})"
                    ),
                )
            )
            continue
        resolved.append(surface)
    return resolved


def _generate_vacancies(
    *,
    collector: _Collector,
    registry: dict[tuple[Any, ...], RegisteredSurface],
    config: SurfaceEnsembleConfig,
) -> None:
    parents = _resolve_parents(
        registry=registry,
        disordered=config.defects.disordered_parents,
        ordered=config.defects.ordered_parents,
        collector=collector,
        context="surface vacancy",
    )
    for parent in parents:
        symbols = parent.atoms.get_chemical_symbols()
        top = top_layer_indices(parent.layers)
        for species in ("Ni", "Mo"):
            state = f"surface_vacancy_{species}"
            candidates = sorted(i for i in top if symbols[i] == species)
            if not candidates:
                collector.issues.append(
                    SurfaceGenerationIssue(
                        issue_code="vacancy_species_absent",
                        severity="info",
                        message=(
                            f"{parent.candidate.extra_fields.get('facet_label')}: no "
                            f"{species} in the top layer, so {state} was not "
                            "generated for this parent."
                        ),
                        family="surface_vacancy",
                        subtype=state,
                        structure_id=parent.structure_id,
                    )
                )
                continue

            removed = candidates[0]
            atoms = parent.atoms.copy()
            fixed = fixed_indices_of(parent.atoms)
            del atoms[removed]
            # Re-index the constraint after removing an atom.
            remapped = [i if i < removed else i - 1 for i in fixed if i != removed]
            from presage.ensemble.surface.layers import apply_single_fixatoms

            apply_single_fixatoms(atoms, remapped)

            extra = dict(parent.candidate.extra_fields)
            extra.update(
                {
                    "defect_type": "surface_vacancy",
                    "removed_species": species,
                    "removed_parent_index": removed,
                    "reference_group_id": _group_id(
                        "vac", {"parent": parent.structure_id}
                    ),
                }
            )
            extra.pop("segregation_swaps_json", None)
            candidate = SurfaceCandidate(
                atoms=atoms,
                family="surface_vacancy",
                subtype=state,
                parent_surface_structure_id=parent.structure_id,
                parent_bulk_structure_id=parent.candidate.parent_bulk_structure_id,
                config_payload={
                    **parent.candidate.config_payload,
                    "defect": state,
                    "removed_parent_index": removed,
                },
                extra_fields=extra,
            )
            # A vacancy changes the realized metal composition, so it is NOT
            # assigned the parent's exact PR3 composition hypothesis.
            collector.add(candidate, composition_hypothesis_id=None)


def _catalytic_parents(
    *,
    registry: dict[tuple[Any, ...], RegisteredSurface],
    config: SurfaceEnsembleConfig,
    collector: _Collector,
) -> list[RegisteredSurface]:
    disordered_refs = []
    for group in config.catalytic_core.disordered:
        for x_Mo in group.x_Mo:
            disordered_refs.append(
                type(
                    "Ref",
                    (),
                    {
                        "lattice": group.lattice,
                        "miller": group.miller,
                        "x_Mo": x_Mo,
                        "state": group.state,
                        "replicate": group.replicate,
                    },
                )()
            )
    return _resolve_parents(
        registry=registry,
        disordered=disordered_refs,
        ordered=config.catalytic_core.ordered,
        collector=collector,
        context="catalytic core",
    )


def _generate_catalytic_states(
    *,
    collector: _Collector,
    registry: dict[tuple[Any, ...], RegisteredSurface],
    config: SurfaceEnsembleConfig,
) -> None:
    parents = _catalytic_parents(registry=registry, config=config, collector=collector)
    for parent in parents:
        try:
            sites = build_site_catalog(
                atoms=parent.atoms,
                parent_structure_id=parent.structure_id,
                miller=parent.miller,
                layers=parent.layers,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001
            collector.issues.append(
                SurfaceGenerationIssue(
                    issue_code="site_catalog_failed",
                    severity="warning",
                    message=f"{parent.structure_id}: {exc}",
                    structure_id=parent.structure_id,
                )
            )
            continue
        parent.sites = sites
        collector.sites.extend(sites)

        adsorbate_group = _group_id("ads", {"parent": parent.structure_id})
        for adsorbate in ("H", "OH", "O"):
            for site in ads.select_sites_for_adsorbate(adsorbate, sites, config):
                placements = ads.build_adsorbate_placements(
                    adsorbate=adsorbate, site=site, config=config
                )
                atoms = ads.attach(parent.atoms, placements)
                counts = Counter(symbol for symbol, _ in placements)
                extra = dict(parent.candidate.extra_fields)
                extra.update(
                    {
                        "adsorbate_state": adsorbate,
                        "adsorption_site_id": site.site_id,
                        "site_representative_index": site.representative_index,
                        "adsorbate_counts_json": json.dumps(
                            dict(sorted(counts.items()))
                        ),
                        "reference_group_id": adsorbate_group,
                        "realized_coverage_ML": round(
                            1.0 / len(top_layer_indices(parent.layers)), 8
                        ),
                    }
                )
                extra.pop("segregation_swaps_json", None)
                collector.add(
                    SurfaceCandidate(
                        atoms=atoms,
                        family="adsorbate_state",
                        subtype=(
                            f"{adsorbate}_{site.local_chemistry_class}"
                            + realization_suffix(
                                representative_index=site.representative_index
                            )
                        ),
                        parent_surface_structure_id=parent.structure_id,
                        parent_bulk_structure_id=(
                            parent.candidate.parent_bulk_structure_id
                        ),
                        config_payload={
                            **parent.candidate.config_payload,
                            "adsorbate": adsorbate,
                            "site_class": site.local_chemistry_class,
                            # The SITE CLASS is unchanged by this axis: the
                            # representative index selects a distinct member
                            # of that same class, never a new class.
                            "site_representative_index": site.representative_index,
                        },
                        extra_fields=extra,
                    ),
                    composition_hypothesis_id=parent.composition_hypothesis_id,
                )

        _generate_volmer_pair(
            collector=collector, parent=parent, sites=sites, config=config
        )


def _volmer_failure_issue(
    *,
    issue_code: str,
    parent: RegisteredSurface,
    selection: ads.VolmerSelectionFailure,
) -> SurfaceGenerationIssue:
    return SurfaceGenerationIssue(
        issue_code=issue_code,
        severity="warning",
        message=f"{parent.structure_id}: {selection.message}",
        structure_id=parent.structure_id,
        details_json=json.dumps(
            {
                "reason_code": selection.reason_code,
                "n_retained_sites": selection.n_sites,
                "retained_site_classes": selection.site_classes,
            },
            sort_keys=True,
        ),
    )


def _generate_volmer_pair(
    *,
    collector: _Collector,
    parent: RegisteredSurface,
    sites: list[AdsorptionSiteRecord],
    config: SurfaceEnsembleConfig,
) -> None:
    """Seed up to `volmer.pairs_per_parent` distinct dry Volmer pairs.

    Each selected pair produces its OWN initial and final endpoint, its own
    `reaction_pair_id` and its own reference group, so two pairs on one
    parent are never confusable. The count is an upper bound: a parent that
    offers only one geometrically valid pair emits one.
    """
    selection = ads.select_volmer_pairs_with_geometry(
        parent.atoms, sites, config, max_pairs=config.volmer.pairs_per_parent
    )
    if isinstance(selection, ads.VolmerSelectionFailure):
        collector.issues.append(
            _volmer_failure_issue(
                issue_code="volmer_pair_unavailable",
                parent=parent,
                selection=selection,
            )
        )
        return

    for pair_index, (water_site, h_site) in enumerate(selection):
        initial, final = ads.volmer_placements(
            water_site=water_site, h_site=h_site, config=config
        )
        pair_id = ads.reaction_pair_id(
            parent.structure_id, "dry_volmer", pair_index=pair_index
        )
        suffix = realization_suffix(pair_index=pair_index)

        for role, placements in (("volmer_initial", initial), ("volmer_final", final)):
            counts = Counter(symbol for symbol, _ in placements)
            extra = dict(parent.candidate.extra_fields)
            extra.update(
                {
                    "adsorbate_state": role,
                    "adsorption_site_id": water_site.site_id,
                    "adsorbate_counts_json": json.dumps(dict(sorted(counts.items()))),
                    "reaction_pair_id": pair_id,
                    "reaction_pair_index": pair_index,
                    "reaction_role": role,
                    "reference_group_id": _group_id("rxn", {"pair": pair_id}),
                }
            )
            extra.pop("segregation_swaps_json", None)
            collector.add(
                SurfaceCandidate(
                    atoms=ads.attach(parent.atoms, placements),
                    family="adsorbate_state",
                    subtype=f"{role}{suffix}",
                    parent_surface_structure_id=parent.structure_id,
                    parent_bulk_structure_id=parent.candidate.parent_bulk_structure_id,
                    config_payload={
                        **parent.candidate.config_payload,
                        "volmer_water_site": water_site.local_chemistry_class,
                        "volmer_h_site": h_site.local_chemistry_class,
                        # The CLASS alone no longer identifies a site once a
                        # class can hold several representatives, so the
                        # representative index travels with it.
                        "volmer_water_site_representative_index": (
                            water_site.representative_index
                        ),
                        "volmer_h_site_representative_index": (
                            h_site.representative_index
                        ),
                        "volmer_pair_index": pair_index,
                    },
                    extra_fields=extra,
                ),
                composition_hypothesis_id=parent.composition_hypothesis_id,
            )


def _generate_oxygen_states(
    *,
    collector: _Collector,
    registry: dict[tuple[Any, ...], RegisteredSurface],
    config: SurfaceEnsembleConfig,
) -> None:
    oxygen = config.oxygen_coverage
    parents = _resolve_parents(
        registry=registry,
        disordered=oxygen.parents.disordered,
        ordered=oxygen.parents.ordered,
        collector=collector,
        context="oxygen coverage",
    )
    for parent in parents:
        # Oxygen coverage draws on the FULL classified candidate pool, not
        # the per-class catalog, so multiple O atoms can be spread properly.
        sites = enumerate_site_candidates(
            atoms=parent.atoms,
            parent_structure_id=parent.structure_id,
            miller=parent.miller,
            layers=parent.layers,
            config=config,
        )
        if not sites:
            collector.issues.append(
                SurfaceGenerationIssue(
                    issue_code="oxygen_sites_unavailable",
                    severity="warning",
                    message=(
                        f"{parent.structure_id}: no catalogued sites for O coverage"
                    ),
                    structure_id=parent.structure_id,
                )
            )
            continue

        n_top = len(top_layer_indices(parent.layers))
        group = _group_id("oxy", {"parent": parent.structure_id})
        for state_name, target_fraction in sorted(oxygen.states.items()):
            count = ads.oxygen_atom_count(
                target_fraction, n_top, oxygen.min_oxygen_atoms
            )
            chosen = ads.greedy_spaced_sites(
                parent.atoms,
                sites,
                count=count,
                min_separation_A=oxygen.greedy_min_separation_A,
            )
            if not chosen:
                continue
            placements: list[tuple[str, np.ndarray]] = []
            for site in chosen:
                placements.extend(
                    ads.build_adsorbate_placements(
                        adsorbate="O", site=site, config=config
                    )
                )
            realized = len(chosen) / n_top
            extra = dict(parent.candidate.extra_fields)
            extra.update(
                {
                    "adsorbate_state": f"O_{state_name}_coverage",
                    "adsorbate_counts_json": json.dumps({"O": len(chosen)}),
                    "realized_coverage_ML": round(realized, 8),
                    "adsorption_site_id": ",".join(site.site_id for site in chosen),
                    "reference_group_id": group,
                }
            )
            extra.pop("segregation_swaps_json", None)
            collector.add(
                SurfaceCandidate(
                    atoms=ads.attach(parent.atoms, placements),
                    family="oxygen_covered",
                    subtype=f"O_{state_name}_coverage",
                    parent_surface_structure_id=parent.structure_id,
                    parent_bulk_structure_id=parent.candidate.parent_bulk_structure_id,
                    config_payload={
                        **parent.candidate.config_payload,
                        "oxygen_state": state_name,
                        "target_coverage_ML": target_fraction,
                        "n_oxygen": len(chosen),
                        "n_top_sites": n_top,
                    },
                    extra_fields=extra,
                ),
                composition_hypothesis_id=parent.composition_hypothesis_id,
            )


def _generate_water_states(
    *,
    collector: _Collector,
    registry: dict[tuple[Any, ...], RegisteredSurface],
    config: SurfaceEnsembleConfig,
) -> None:
    """Explicit-water precursors over TWO independent multiplicity axes.

    * `explicit_water.packings_per_parent_state` -- independent solvent
      realizations of one parent/state, under the entirely unchanged
      density / thickness / minimum-distance policy;
    * `explicit_water.volmer_pairs_per_parent` -- distinct reaction site
      pairs the solvated endpoints are seeded on.

    The axes are kept strictly separate and neither is allowed to multiply
    the other by accident. A solvated ENDPOINT PAIR exists per (reaction
    pair, packing); `solvated_clean` is not a reaction endpoint, so it
    carries the packing axis alone and is emitted once per packing, from
    the SAME solvent build as that packing's first pair -- which is exactly
    what v1 did with its single build.

    PAIR INTEGRITY: within one (pair, packing) the initial and final
    endpoints are assembled from ONE solvent build and one designated
    reactive molecule, so their spectator water is byte-identical by
    construction. The two endpoints never sample solvent independently.
    """
    settings = config.explicit_water
    parents = _resolve_parents(
        registry=registry,
        disordered=settings.parents.disordered,
        ordered=settings.parents.ordered,
        collector=collector,
        context="explicit water",
    )
    for parent in parents:
        sites = parent.sites or build_site_catalog(
            atoms=parent.atoms,
            parent_structure_id=parent.structure_id,
            miller=parent.miller,
            layers=parent.layers,
            config=config,
        )
        selection = ads.select_volmer_pairs_with_geometry(
            parent.atoms,
            sites,
            config,
            max_pairs=settings.volmer_pairs_per_parent,
        )
        if isinstance(selection, ads.VolmerSelectionFailure):
            collector.issues.append(
                _volmer_failure_issue(
                    issue_code="solvated_volmer_unavailable",
                    parent=parent,
                    selection=selection,
                )
            )
            continue

        base_seed = derive_seed(config.project_seed, "solvent", parent.structure_id)
        group = _group_id("sol", {"parent": parent.structure_id})

        for packing_index in range(settings.packings_per_parent_state):
            seed = solvent.packing_seed(base_seed, packing_index)
            for pair_index, (water_site, h_site) in enumerate(selection):
                # Reserve the active site BEFORE packing: the reactive
                # molecule is later replaced by an adsorbed H2O / OH + H,
                # and a spectator packed above that site would overlap it.
                initial, final = ads.volmer_placements(
                    water_site=water_site, h_site=h_site, config=config
                )
                reserved = [position for _symbol, position in (*initial, *final)]
                try:
                    solvent_seed = solvent.build_solvent_seed(
                        atoms=parent.atoms,
                        config=config,
                        seed=seed,
                        keep_out_positions=reserved,
                    )
                except Exception as exc:  # noqa: BLE001
                    collector.issues.append(
                        SurfaceGenerationIssue(
                            issue_code="water_packing_failed",
                            severity="warning",
                            message=(
                                f"{parent.structure_id} (pair {pair_index}, "
                                f"packing {packing_index}): {exc}"
                            ),
                            structure_id=parent.structure_id,
                        )
                    )
                    continue

                active_point = np.array(
                    [water_site.x_A, water_site.y_A, water_site.z_A]
                )
                reactive_index = solvent.choose_reactive_molecule(
                    solvent_seed, active_point
                )
                pair_id = ads.reaction_pair_id(
                    parent.structure_id,
                    "solvated_volmer",
                    pair_index=pair_index,
                    packing_index=packing_index,
                )
                bounds = json.dumps(
                    solvent.solvent_bounds_payload(solvent_seed), sort_keys=True
                )
                suffix = realization_suffix(
                    pair_index=pair_index, packing_index=packing_index
                )

                states: list[tuple[str, int | None, Any, str | None]] = []
                if pair_index == 0:
                    # `solvated_clean` belongs to the PACKING, not to a
                    # reaction pair, so it is emitted once per packing.
                    states.append(("solvated_clean", None, None, None))
                states.extend(
                    [
                        ("solvated_volmer_initial", reactive_index, initial, pair_id),
                        ("solvated_volmer_final", reactive_index, final, pair_id),
                    ]
                )

                for state, replaced, placements, reaction in states:
                    atoms = solvent.assemble_solvated(
                        solvent_seed,
                        reactive_index=replaced,
                        reactive_placements=placements,
                    )
                    # A clean state has no pair identity; its subtype and
                    # provenance carry the packing axis only.
                    state_suffix = (
                        suffix
                        if reaction
                        else realization_suffix(packing_index=packing_index)
                    )
                    extra = dict(parent.candidate.extra_fields)
                    extra.update(
                        {
                            "adsorbate_state": state,
                            "n_water": solvent_seed["n_water"],
                            "solvent_seed": seed,
                            "water_packing_index": packing_index,
                            "reaction_pair_index": pair_index if reaction else None,
                            "target_water_density_g_cm3": settings.target_density_g_cm3,
                            "realized_nominal_water_density_g_cm3": round(
                                float(solvent_seed["realized_density_g_cm3"]), 8
                            ),
                            "solvent_region_bounds_json": bounds,
                            "reference_group_id": (
                                _group_id("rxn", {"pair": reaction})
                                if reaction
                                else _group_id(
                                    "sol",
                                    {
                                        "parent": parent.structure_id,
                                        "packing_index": packing_index,
                                    },
                                )
                                if packing_index
                                else group
                            ),
                            "reaction_pair_id": reaction,
                            "reaction_role": state if reaction else None,
                            "adsorption_site_id": (
                                water_site.site_id if reaction else None
                            ),
                        }
                    )
                    extra.pop("segregation_swaps_json", None)
                    collector.add(
                        SurfaceCandidate(
                            atoms=atoms,
                            family="explicit_water_precursor",
                            subtype=f"{state}{state_suffix}",
                            parent_surface_structure_id=parent.structure_id,
                            parent_bulk_structure_id=(
                                parent.candidate.parent_bulk_structure_id
                            ),
                            seed=seed,
                            config_payload={
                                **parent.candidate.config_payload,
                                "solvent_state": state,
                                "n_water": solvent_seed["n_water"],
                                "target_density_g_cm3": settings.target_density_g_cm3,
                                "solvent_thickness_A": settings.solvent_thickness_A,
                                "packing_restarts": solvent_seed["restarts"],
                                "water_packing_index": packing_index,
                                **(
                                    {
                                        "volmer_pair_index": pair_index,
                                        "volmer_water_site": (
                                            water_site.local_chemistry_class
                                        ),
                                        "volmer_h_site": h_site.local_chemistry_class,
                                        "volmer_water_site_representative_index": (
                                            water_site.representative_index
                                        ),
                                        "volmer_h_site_representative_index": (
                                            h_site.representative_index
                                        ),
                                    }
                                    if reaction
                                    else {}
                                ),
                            },
                            extra_fields=extra,
                        ),
                        composition_hypothesis_id=parent.composition_hypothesis_id,
                    )


# --- Output ----------------------------------------------------------------


def manifest_path(root: Path) -> Path:
    return root / MANIFEST_FILENAME


def _prepare_output_root(root: Path, *, force: bool) -> None:
    if manifest_path(root).is_file() and not force:
        raise SurfaceEnsembleExistsError(
            f"a completed surface ensemble already exists at {root} "
            "(generation_manifest.json present). Pass --force to regenerate."
        )
    if root.exists():
        if structures_dir(root).exists():
            shutil.rmtree(structures_dir(root))
        for name in (*_TABLE_FILES, MANIFEST_FILENAME):
            target = root / name
            if target.is_file():
                target.unlink()
    root.mkdir(parents=True, exist_ok=True)


def _portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _frame(records: list[Any], model: type[Any]) -> pd.DataFrame:
    columns = list(model.model_fields)
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([r.model_dump() for r in records], columns=columns)


def _write_outputs(
    *,
    result: SurfaceEnsembleResult,
    output_root: Path,
    bulk_root: Path,
    config: SurfaceEnsembleConfig,
    config_path: Path | None,
    bulk_config_path: Path | None,
    created_at: datetime,
) -> dict[str, Any]:
    structures_frame = _frame(result.structures, SurfaceStructureRecord)
    sites_frame = _frame(result.sites, AdsorptionSiteRecord)
    issues_frame = _frame(result.issues, SurfaceGenerationIssue)

    structures_frame.to_csv(output_root / "surface_structures.csv", index=False)
    structures_frame.to_parquet(output_root / "surface_structures.parquet", index=False)
    sites_frame.to_csv(output_root / "adsorption_sites.csv", index=False)
    sites_frame.to_parquet(output_root / "adsorption_sites.parquet", index=False)
    issues_frame.to_csv(output_root / "generation_issues.csv", index=False)

    families = Counter(r.family for r in result.structures)
    subtypes = Counter(r.subtype for r in result.structures)
    facets = Counter(r.facet_label or "unknown" for r in result.structures)
    compositions = Counter(
        f"{r.nominal_parent_x_Mo:.2f}" if r.nominal_parent_x_Mo is not None else "n/a"
        for r in result.structures
    )
    segregation = Counter(r.segregation_state or "n/a" for r in result.structures)
    site_classes = Counter(s.local_chemistry_class for s in result.sites)
    tasks = Counter(r.recommended_task for r in result.structures)
    reaction_pairs = {
        r.reaction_pair_id for r in result.structures if r.reaction_pair_id
    }
    issue_codes = Counter(i.issue_code for i in result.issues)
    issue_severities = Counter(i.severity for i in result.issues)

    manifest: dict[str, Any] = {
        "generation_schema_version": SURFACE_GENERATION_SCHEMA_VERSION,
        "generated_at": created_at.isoformat(),
        "project_seed": config.project_seed,
        "config_path": _portable_path(config_path) if config_path else None,
        "config_sha256": sha256_file(config_path) if config_path else None,
        "config_schema_version": config.schema_version,
        "bulk_ensemble_root": _portable_path(bulk_root),
        "bulk_config_path": _portable_path(bulk_config_path)
        if bulk_config_path
        else None,
        "bulk_config_sha256": sha256_file(bulk_config_path)
        if bulk_config_path
        else None,
        "bulk_source_sha256": {
            name: sha256_file(bulk_root / name)
            for name in _BULK_SOURCE_FILES
            if (bulk_root / name).is_file()
        },
        "n_structures": len(result.structures),
        "n_adsorption_sites": len(result.sites),
        "n_reaction_pairs": len(reaction_pairs),
        "n_explicit_water_states": families.get("explicit_water_precursor", 0),
        "structures_by_family": dict(sorted(families.items())),
        "structures_by_subtype": dict(sorted(subtypes.items())),
        "structures_by_facet": dict(sorted(facets.items())),
        "structures_by_nominal_x_Mo": dict(sorted(compositions.items())),
        "structures_by_segregation_state": dict(sorted(segregation.items())),
        "adsorption_sites_by_class": dict(sorted(site_classes.items())),
        "recommended_task_counts": dict(sorted(tasks.items())),
        "n_issues": len(result.issues),
        "issues_by_code": dict(sorted(issue_codes.items())),
        "issues_by_severity": dict(sorted(issue_severities.items())),
        "package_versions": _package_versions(),
        "no_her_performance_labels_used": True,
        "experiment_table_read": False,
        "primary_surface_task": config.task_routing.primary_surface_task,
        "omat_oc25_cross_task_energy_differences_allowed": False,
        "preview_geometry": True,
        "uma_calculations_performed": False,
        "structures_dir": STRUCTURES_DIRNAME,
    }
    manifest["output_sha256"] = {
        name: sha256_file(output_root / name)
        for name in _TABLE_FILES
        if (output_root / name).is_file()
    }

    manifest_path(output_root).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    return manifest
