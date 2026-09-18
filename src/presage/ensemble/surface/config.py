"""Typed configuration for the PRESAGE surface/interface ensemble (PR4).

Every scientific choice (task routing, facets, slab dimensions, segregation
states, ordered terminations, adsorbate geometries, oxygen coverages,
explicit-water packing, sanity thresholds) lives in
`configs/surface_ensemble.yaml` rather than in code, so the hypothesis
space is reviewable as data.

Loading this config never imports ASE, pymatgen, torch, or UMA.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

SURFACE_CONFIG_SCHEMA_VERSION = 1

MillerIndex = tuple[int, int, int]
LatticeFamily = Literal["fcc", "bcc"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskRoutingConfig(_Base):
    """OMat (PR3 bulk) and OC25 (PR4 interfaces) are different levels of
    theory; no energy difference may cross them."""

    primary_surface_task: Literal["oc25"]
    task_reason: str
    cross_task_energy_differences_allowed: Literal[False]
    bulk_reference_policy: str


class ProductionConfig(_Base):
    preview_geometry: Literal[True]
    preview_lattice_source: str
    production_materialization_stage: str
    disordered_parent_policy: str
    ordered_parent_policy: str


class DisorderedSurfaceConfig(_Base):
    """Flat disordered slabs on one lattice family.

    Two INDEPENDENT axes live here and must not be conflated:

    - `replicates` is how many independent clean substitutional layouts are
      built per (facet, composition) stratum;
    - `segregation_parent_replicate_indices` is which of those clean
      layouts segregation variants are then built from.

    They are separate policy decisions: v2 wants more clean-surface
    coverage than segregation-parent coverage. Absent the second field it
    resolves to `[0]`, which is exactly the frozen v1 behaviour -- v1
    generated segregation only from parent replicate 0 even though
    `replicates` was already 2 -- so raising `replicates` alone never
    silently multiplies the segregation output.
    """

    x_Mo: list[float]
    facets: list[MillerIndex]
    size: tuple[int, int, int]
    vacuum_A: float
    replicates: int
    expected_metal_atoms: int
    segregation_facet: MillerIndex
    segregation_states: list[str]
    segregation_min_x_Mo: float | None = None
    segregation_max_x_Mo: float | None = None
    segregation_parent_replicate_indices: list[int] | None = None

    @property
    def resolved_segregation_parent_replicate_indices(self) -> list[int]:
        """The clean parent layouts segregation variants are built from.

        Absent the optional field this is `[0]` -- exactly the v1 parent
        set, independently of `replicates`.
        """
        if self.segregation_parent_replicate_indices is None:
            return [0]
        return list(self.segregation_parent_replicate_indices)

    @model_validator(mode="after")
    def _check(self) -> DisorderedSurfaceConfig:
        if self.segregation_facet not in self.facets:
            raise ValueError("segregation_facet must be one of the configured facets")
        if self.replicates <= 0:
            raise ValueError("replicates must be positive")
        explicit = self.segregation_parent_replicate_indices
        if explicit is not None:
            if not explicit:
                raise ValueError(
                    "segregation_parent_replicate_indices must not be empty; "
                    "omit the field to fall back to the frozen v1 parent [0]"
                )
            if any(index < 0 for index in explicit):
                raise ValueError(
                    "segregation_parent_replicate_indices must be non-negative"
                )
            if len(set(explicit)) != len(explicit):
                raise ValueError(
                    "segregation_parent_replicate_indices must not contain "
                    "duplicates: segregating one clean layout twice would be an "
                    "exact duplicate, not an independent parent layout"
                )
        requested = self.resolved_segregation_parent_replicate_indices
        out_of_range = [index for index in requested if index >= self.replicates]
        if out_of_range:
            raise ValueError(
                "segregation_parent_replicate_indices requests clean parent "
                f"replicate indices {out_of_range} but replicates="
                f"{self.replicates} generates only indices "
                f"0..{self.replicates - 1}"
            )
        return self


class SteppedConfig(_Base):
    """Stepped fcc(211) surfaces.

    `replicates` is an INDEPENDENT-LAYOUT axis, exactly like the flat
    disordered slabs': every replicate shares one vertical Mo-per-layer
    profile and differs only in the lateral substitutional arrangement. It
    defaults to 1 so a frozen v1 config, which has no `replicates` key,
    still produces exactly one stepped layout per composition/state.
    """

    facet: MillerIndex
    lattice_family: LatticeFamily
    x_Mo: list[float]
    size: tuple[int, int, int]
    vacuum_A: float
    expected_metal_atoms: int
    states: list[str]
    replicates: int = 1

    @model_validator(mode="after")
    def _check(self) -> SteppedConfig:
        # ASE fcc211 requires the first size dimension divisible by 3.
        if self.size[0] % 3 != 0:
            raise ValueError("stepped.size[0] must be divisible by 3 for fcc211")
        if self.replicates <= 0:
            raise ValueError("stepped.replicates must be positive")
        return self


class OrderedPhaseSurfaceConfig(_Base):
    name: str
    expected_reduced_formula: str
    facets: list[MillerIndex]


class OrderedSwapTarget(_Base):
    phase: str
    miller: MillerIndex


class OrderedSurfaceConfig(_Base):
    min_slab_size_A: float
    min_vacuum_size_A: float
    center_slab: bool
    min_in_plane_length_A: float
    max_clean_slab_atoms: int
    max_terminations_per_facet: int
    require_stoichiometric: bool
    phases: list[OrderedPhaseSurfaceConfig]
    swap_variant_facets: list[OrderedSwapTarget]
    swap_variant_states: list[str]


class ConstraintConfig(_Base):
    disordered_fixed_layer_count: int
    ordered_fixed_thickness_A: float
    layer_tolerance_A: float


class SubstitutionConfig(_Base):
    layer_balance: str
    within_layer_rule: str
    replicate_offset_rule: str


class DisorderedParentRef(_Base):
    lattice: LatticeFamily
    miller: MillerIndex
    x_Mo: float
    state: str
    replicate: int


class OrderedParentRef(_Base):
    phase: str
    miller: MillerIndex


class DefectConfig(_Base):
    states: list[str]
    disordered_parents: list[DisorderedParentRef]
    ordered_parents: list[OrderedParentRef]


class CatalyticDisorderedGroup(_Base):
    lattice: LatticeFamily
    miller: MillerIndex
    state: str
    replicate: int
    x_Mo: list[float]


class CatalyticCoreConfig(_Base):
    disordered: list[CatalyticDisorderedGroup]
    ordered: list[OrderedParentRef]


class AdsorptionSiteConfig(_Base):
    """Adsorption-site enumeration, classification and per-class thinning.

    `representatives_per_site_class` is an UPPER BOUND, not a quota. The
    site-class DEFINITION is untouched by it: the classes are still derived
    from the actual coordinating ensemble, and no class is ever split or
    invented to reach a count. It only says how many genuinely distinct
    members of an EXISTING class the catalog may retain. It defaults to 1,
    which is exactly the frozen v1 catalog, and where a class physically
    contains only one distinct member exactly one is emitted.

    `representative_min_separation_A` is the floor that makes "distinct"
    mean something: two representatives of one class must be at least this
    far apart in-plane under the periodic minimum image. It is deliberately
    NOT reused from `sanity.min_nonbonded_A` (1.60 A): the canonical pair
    of genuinely different same-class sites, the fcc and hcp hollows of a
    close-packed (111) surface, are only ~1.44 A apart on Ni, so that floor
    would reject the very case this axis exists for. 1.0 A sits below every
    physically distinct site separation on a close-packed metal and far
    above any numerical/PBC image duplicate.
    """

    finder_distance_A: float
    site_positions: list[str]
    symm_reduce: float
    near_reduce: float
    no_obtuse_hollow: bool
    neighbour_radius_A: float
    surface_z_window_A: float
    max_classes_per_surface: int
    class_priority: list[str]
    representatives_per_site_class: int = 1
    representative_min_separation_A: float = 1.0

    @model_validator(mode="after")
    def _check(self) -> AdsorptionSiteConfig:
        if self.representatives_per_site_class <= 0:
            raise ValueError(
                "adsorption_sites.representatives_per_site_class must be "
                "positive; omit the field to keep the frozen v1 catalog of "
                "one representative per local chemistry class"
            )
        if self.representative_min_separation_A <= 0:
            raise ValueError(
                "adsorption_sites.representative_min_separation_A must be "
                "positive: without a separation floor two representatives of "
                "one class could be the same site twice"
            )
        return self


class AdsorbateConfig(_Base):
    anchor_height_A: dict[str, float]
    oh_bond_length_A: float
    oh_tilt_deg: float
    water_oh_bond_length_A: float
    water_hoh_angle_deg: float
    water_tilt_deg: float
    site_plan: dict[str, list[str]]
    max_H_sites: int
    max_OH_sites: int
    max_O_sites: int


class VolmerConfig(_Base):
    """Dry Volmer (water dissociation) endpoint pairs.

    `pairs_per_parent` is an UPPER BOUND on how many DISTINCT, individually
    valid (water site, H-partner site) pairs are seeded on one catalytic
    parent. It defaults to 1 -- the single frozen v1 pair -- and where only
    one valid pair exists exactly one is emitted. No geometric or chemical
    gate is relaxed to reach the count.
    """

    states: list[str]
    prefer_mo_site_for_water: bool
    h_partner_min_separation_A: float
    h_partner_max_separation_A: float
    pairs_per_parent: int = 1

    @model_validator(mode="after")
    def _check(self) -> VolmerConfig:
        if self.pairs_per_parent <= 0:
            raise ValueError(
                "volmer.pairs_per_parent must be positive; omit the field to "
                "keep the frozen v1 single pair per parent"
            )
        return self


class OxygenParentsConfig(_Base):
    disordered: list[DisorderedParentRef]
    ordered: list[OrderedParentRef]


class OxygenCoverageConfig(_Base):
    states: dict[str, float]
    min_oxygen_atoms: int
    greedy_min_separation_A: float
    parents: OxygenParentsConfig


class ExplicitWaterParentsConfig(_Base):
    disordered: list[DisorderedParentRef]
    ordered: list[OrderedParentRef]


class ExplicitWaterConfig(_Base):
    """Explicit-water precursor interfaces.

    Two INDEPENDENT multiplicity axes live here and must not be conflated:

    - `packings_per_parent_state` is how many deterministic independent
      solvent realizations are packed per parent/state, under the entirely
      unchanged density / thickness / minimum-distance policy;
    - `volmer_pairs_per_parent` is how many distinct reaction site-pairs
      the SOLVATED endpoints are seeded on.

    They multiply only where the science says so: a solvated endpoint pair
    exists per (reaction pair, packing), while `solvated_clean` is not a
    reaction endpoint and carries the packing axis alone. Both default to
    1, which is exactly frozen v1, so neither can silently multiply the
    other. The solvated pair count is deliberately separate from
    `volmer.pairs_per_parent`: the dry and solvated families are different
    hypotheses with different costs and different v2 targets.
    """

    target_density_g_cm3: float
    solvent_thickness_A: float
    lower_offset_above_metal_A: float
    min_vacuum_above_solvent_A: float
    min_water_oxygen_separation_A: float
    min_water_metal_separation_A: float
    max_attempts_per_molecule: int
    max_restarts: int
    states: list[str]
    parents: ExplicitWaterParentsConfig
    packings_per_parent_state: int = 1
    volmer_pairs_per_parent: int = 1

    @model_validator(mode="after")
    def _check(self) -> ExplicitWaterConfig:
        if self.packings_per_parent_state <= 0:
            raise ValueError(
                "explicit_water.packings_per_parent_state must be positive; "
                "omit the field to keep the frozen v1 single packing"
            )
        if self.volmer_pairs_per_parent <= 0:
            raise ValueError(
                "explicit_water.volmer_pairs_per_parent must be positive; "
                "omit the field to keep the frozen v1 single solvated pair"
            )
        return self


class SurfaceSanityConfig(_Base):
    min_metal_metal_A: float
    min_adsorbate_metal_A: float
    min_nonbonded_A: float
    water_OH_bond_min_A: float
    water_OH_bond_max_A: float
    min_vacuum_A: float
    max_atoms_per_structure: int
    allowed_metal_species: list[str]
    allowed_interface_species: list[str]


class SurfaceEnsembleConfig(_Base):
    schema_version: int
    project_seed: int
    task_routing: TaskRoutingConfig
    production: ProductionConfig
    disordered_fcc: DisorderedSurfaceConfig
    disordered_bcc: DisorderedSurfaceConfig
    stepped: SteppedConfig
    ordered: OrderedSurfaceConfig
    constraints: ConstraintConfig
    substitution: SubstitutionConfig
    defects: DefectConfig
    catalytic_core: CatalyticCoreConfig
    adsorption_sites: AdsorptionSiteConfig
    adsorbates: AdsorbateConfig
    volmer: VolmerConfig
    oxygen_coverage: OxygenCoverageConfig
    explicit_water: ExplicitWaterConfig
    sanity: SurfaceSanityConfig


def _bundled_default_config_path() -> Path:
    with resources.as_file(
        resources.files("presage").joinpath("default_surface_ensemble.yaml")
    ) as path:
        return path


def resolve_default_surface_config_path() -> Path:
    """Find configs/surface_ensemble.yaml, searching upward from the CWD,
    falling back to the copy bundled inside the installed package."""
    here = Path.cwd()
    for candidate_dir in (here, *here.parents):
        candidate = candidate_dir / "configs" / "surface_ensemble.yaml"
        if candidate.is_file():
            return candidate
    return _bundled_default_config_path()


def load_surface_ensemble_config(path: Path | None = None) -> SurfaceEnsembleConfig:
    config_path = path or resolve_default_surface_config_path()
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text())
    return SurfaceEnsembleConfig.model_validate(raw)
