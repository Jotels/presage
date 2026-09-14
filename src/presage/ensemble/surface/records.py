"""Typed records for the PRESAGE surface/interface ensemble (PR4).

Two tables are produced:

* `SurfaceStructureRecord` -- one row per generated surface/interface
  hypothesis. `structure_id` is the PR2 `PortableStructure`
  exact-representation ID; PR4 introduces no competing serialization.
* `AdsorptionSiteRecord` -- the deterministic adsorption-site catalog for
  the curated catalytic-core surfaces.

`SurfaceGenerationIssue` records anything that could not be generated or
that failed validation; nothing is silently discarded.

TASK ROUTING: every PR4 record carries `recommended_task = "oc25"`. OMat
(PR3 bulk) and OC25 (PR4 interfaces) are different levels of theory and
their energies must never be subtracted from one another.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

SURFACE_GENERATION_SCHEMA_VERSION = 1

RecommendedTask = Literal["oc25"]

SurfaceFamily = Literal[
    "clean_slab",
    "segregation_variant",
    "stepped_surface",
    "surface_vacancy",
    "adsorbate_state",
    "oxygen_covered",
    "explicit_water_precursor",
]

LatticeFamilyName = Literal["fcc", "bcc", "ordered"]

IssueSeverity = Literal["error", "warning", "info"]


class SurfaceStructureRecord(BaseModel):
    """One generated surface/interface hypothesis."""

    model_config = ConfigDict(extra="forbid")

    # --- Identity ---
    structure_id: str
    family: SurfaceFamily
    subtype: str
    generator_schema_version: int = SURFACE_GENERATION_SCHEMA_VERSION
    parent_surface_structure_id: str | None = None
    parent_bulk_structure_id: str | None = None
    composition_hypothesis_id: str | None = None

    # --- Production materialization (preview vs production) ---
    preview_geometry: bool = True
    production_parent_policy: str
    production_materialization_stage: str
    bulk_lattice_family: LatticeFamilyName
    nominal_parent_x_Mo: float | None = None
    preview_lattice_source: str
    preview_lattice_constant_A: float | None = None
    sqs_hypothesis_family: str | None = None

    # --- Task routing ---
    recommended_task: RecommendedTask = "oc25"
    task_reason: str
    reference_group_id: str | None = None
    reaction_pair_id: str | None = None
    reaction_role: str | None = None

    # --- Surface geometry ---
    miller_index: str | None = None
    facet_label: str | None = None
    lattice_family: LatticeFamilyName
    termination_index: int | None = None
    termination_shift: float | None = None
    slab_builder: str
    slab_builder_version: str
    surface_area_A2: float
    vacuum_A: float
    n_atoms: int
    n_metal_atoms: int
    n_Ni: int
    n_Mo: int
    n_layers: int
    fixed_layer_count: int
    fixed_atom_indices_json: str
    top_layer_indices_json: str
    second_layer_indices_json: str
    top_layer_x_Mo: float | None = None
    second_layer_x_Mo: float | None = None
    total_metal_x_Mo: float
    layer_compositions_json: str | None = None
    segregation_state: str | None = None
    segregation_swaps_json: str | None = None

    # --- Defect ---
    defect_type: str | None = None
    removed_species: str | None = None
    removed_parent_index: int | None = None
    realized_x_Mo: float | None = None

    # --- Adsorption ---
    adsorbate_state: str | None = None
    adsorption_site_id: str | None = None
    adsorbate_counts_json: str | None = None
    realized_coverage_ML: float | None = None

    # --- Solvent ---
    n_water: int | None = None
    solvent_seed: int | None = None
    target_water_density_g_cm3: float | None = None
    realized_nominal_water_density_g_cm3: float | None = None
    solvent_region_bounds_json: str | None = None

    # --- Structure summary ---
    min_metal_metal_distance_A: float | None = None
    min_nonbonded_distance_A: float | None = None
    cell_volume_A3: float
    pbc_json: str

    # --- Files / provenance ---
    structure_json_relative_path: str
    extxyz_relative_path: str
    structure_json_sha256: str
    extxyz_sha256: str
    created_at: datetime
    generator_config_json: str
    seed: int | None = None


class AdsorptionSiteRecord(BaseModel):
    """One retained representative adsorption site on a catalytic-core
    surface. PR4 never claims a retained site is the lowest-energy site."""

    model_config = ConfigDict(extra="forbid")

    site_id: str
    parent_surface_structure_id: str
    geometric_site_type: str
    local_chemistry_class: str
    x_A: float
    y_A: float
    z_A: float
    frac_x: float
    frac_y: float
    nearby_metal_indices_json: str
    nearby_metal_species_json: str
    n_local_Ni: int
    n_local_Mo: int
    coordination_count: int
    selection_priority: int
    source_library: str
    source_library_version: str


class SurfaceGenerationIssue(BaseModel):
    """A machine-readable generation/validation issue."""

    model_config = ConfigDict(extra="forbid")

    issue_code: str
    severity: IssueSeverity
    message: str
    family: str | None = None
    subtype: str | None = None
    facet_label: str | None = None
    x_Mo: float | None = None
    structure_id: str | None = None
    details_json: str | None = None
