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

# Surface/interface generation OUTPUT schema.
#
# 2 -- adds the three v2 interface multiplicity columns
#      (`site_representative_index`, `reaction_pair_index`,
#      `water_packing_index` on `SurfaceStructureRecord`, and
#      `representative_index` on `AdsorptionSiteRecord`).
# 1 -- the frozen v1 production ensemble.
#
# The bump is BACKWARD COMPATIBLE and describes only the persisted record
# layout: every new field has a default that reproduces the v1 single
# realization, so a schema-1 row that lacks all of them still loads. The
# frozen v1 `generation_manifest.json` is NOT rewritten -- it keeps
# recording the schema it was actually generated under. This is
# deliberately NOT the scientific config schema, which is unchanged.
SURFACE_GENERATION_SCHEMA_VERSION = 2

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


def realization_suffix(
    *,
    representative_index: int | None = None,
    pair_index: int | None = None,
    packing_index: int | None = None,
) -> str:
    """Identity suffix for a non-canonical realization of a v2 axis.

    ONE definition, used by the generator for record subtypes AND by the
    campaign for hypothesis keys, so a suffix can never mean two different
    things on the two sides of the campaign.

    Index 0 (or absent) contributes NOTHING, so every frozen v1 subtype and
    hypothesis key is byte-identical to what it was before these axes
    existed. The axes are appended in a fixed order and stay separately
    readable -- `#pair1#pack2` is pair 1 of packing 2, never a single
    combined counter.
    """
    parts = []
    for label, index in (
        ("rep", representative_index),
        ("pair", pair_index),
        ("pack", packing_index),
    ):
        if index:
            parts.append(f"#{label}{int(index)}")
    return "".join(parts)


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
    # Which representative of its local chemistry class the state sits on.
    # Absent (None) on everything that is not a single-site adsorbate
    # state; 0 is the representative a frozen v1 catalog retained.
    site_representative_index: int | None = None

    # --- Reaction / solvent multiplicity ---
    # The three interface multiplicity axes are recorded SEPARATELY and are
    # never folded into one another: a hypothesis can carry a reaction-pair
    # index, a water-packing index, both, or neither. Absent means the
    # frozen v1 single realization.
    reaction_pair_index: int | None = None
    water_packing_index: int | None = None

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
    surface. PR4 never claims a retained site is the lowest-energy site.

    `selection_priority` ranks the CLASS; `representative_index` ranks the
    representative WITHIN its class, 0 being the canonical one a
    single-representative (frozen v1) catalog retains. The two together are
    the stable identity of a site independently of its coordinates.
    """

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
    representative_index: int = 0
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
