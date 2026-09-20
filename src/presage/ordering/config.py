"""Typed configuration for the v3 ordering-landscape campaign.

Every scientific choice of v3 -- the composition/facet grid, the swap-class
grammar, the double-swap grammar, which ordering states receive HER probes,
the environment subset, the migration grammar, the hard caps, and the
thermal-accessibility proxy temperatures -- lives in
`configs/ordering_landscape_v3.yaml` so it is reviewable as data BEFORE a
single new UMA result exists.

Protocols (checkpoint, tasks, fmax, max_steps, lattice policy, NEB protocol,
resource classes, work units) are NOT redefined here: v3 inherits them from
the frozen production_v2 campaign config byte for byte, which is what makes
identity-level reuse of v2 calculations possible at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from presage.ensemble.composition import canonical_x

ORDERING_CONFIG_SCHEMA_VERSION = 1

SwapClass = Literal["A", "B", "C", "D", "E", "F", "G", "H"]
MillerIndex = tuple[int, int, int]
Lattice = Literal["fcc", "bcc"]
GridTier = Literal["core", "cross_facet"]
DoubleGrammar = Literal[
    "same_class_nearby", "same_class_separated", "mixed_vertical_lateral"
]
OrderingStateRole = Literal["parent", "mo_enriched", "mo_depleted"]
MigrationMechanism = Literal["surface_lateral", "subsurface_to_surface"]
Species = Literal["Ni", "Mo"]
# The FROZEN v2 distortion grammar. These four names are the complete set
# `presage.ensemble.distortions.DISTORTION_SUBTYPES` implements, and v3
# neither adds a mode nor changes an amplitude -- every amplitude is read
# from the inherited `configs/bulk_ensemble_v2.yaml` at plan time.
DistortionMode = Literal[
    "volume_compressed", "volume_expanded", "rattled", "strained_rattled"
]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_x_grid(values: list[float], *, label: str) -> list[float]:
    canonical = [canonical_x(x) for x in values]
    if not canonical:
        raise ValueError(f"{label}: composition list must not be empty")
    if sorted(canonical) != canonical:
        raise ValueError(f"{label}: compositions must be sorted ascending")
    if len(set(canonical)) != len(canonical):
        raise ValueError(f"{label}: compositions must not repeat")
    if any(not (0.0 < x < 1.0) for x in canonical):
        raise ValueError(
            f"{label}: pure endpoints have no substitutional ordering freedom "
            "and are not part of the ordering landscape"
        )
    return canonical


class AntiLeakageConfig(_Base):
    """Machine-readable promises the planner makes, each Literal[False] so a
    config that tried to flip one is rejected at load time."""

    experiment_outcomes_read: Literal[False]
    her_performance_labels_used: Literal[False]
    targets_optimized_against_performance: Literal[False]
    new_uma_results_read_during_planning: Literal[False]
    # Any input path containing one of these fragments is refused outright.
    forbidden_input_path_fragments: list[str]

    @field_validator("forbidden_input_path_fragments")
    @classmethod
    def _non_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("forbidden_input_path_fragments must not be empty")
        return value


class InheritedConfigs(_Base):
    production_campaign_config: Path
    surface_ensemble_config: Path
    bulk_ensemble_config: Path


class ReuseConfig(_Base):
    """Where the frozen production_v2 PLAN lives. Only its plan tables and
    its bulk ensemble TABLE are read -- never a result energy."""

    v2_plan_root: Path
    v2_bulk_ensemble_root: Path
    # PR3 structure files for the ordered parents (identity-checked by
    # PortableStructure against the structure ID the v2 bulk table names).
    ordered_parent_structures_root: Path
    identity_rule: Literal["exact_node_id_equality"]
    # When the v2 plan is absent (tests, a fresh machine) the planner may
    # proceed with zero reuse instead of refusing, if this is False.
    require_v2_plan: bool = True


class FacetGridConfig(_Base):
    lattice: Lattice
    miller: MillerIndex
    x_Mo: list[float]
    layouts: int = Field(ge=1)
    stepped: bool = False
    tier: GridTier

    @field_validator("x_Mo")
    @classmethod
    def _grid(cls, value: list[float]) -> list[float]:
        return _check_x_grid(value, label="facet grid x_Mo")

    @model_validator(mode="after")
    def _check(self) -> FacetGridConfig:
        if self.stepped and (self.lattice != "fcc" or self.miller != (2, 1, 1)):
            raise ValueError("the only stepped surface builder is fcc(211)")
        return self

    @property
    def facet_label(self) -> str:
        return f"{self.lattice}({''.join(str(i) for i in self.miller)})"


class OrderedAnchorConfig(_Base):
    phase: str
    miller: MillerIndex
    termination_index: int = Field(ge=0, default=0)


class NewBulkConfig(_Base):
    """SQS realizations for compositions the frozen PR3 ensemble lacks."""

    sqs_replicates: int = Field(ge=1)


class SingleSwapConfig(_Base):
    classes: list[SwapClass]
    core_representatives_per_class: int = Field(ge=1)
    cross_facet_representatives_per_class: int = Field(ge=1)
    ordered_anchor_representatives_per_class: int = Field(ge=1)
    # Local coordination is counted inside this multiple of the shortest
    # metal-metal distance of the parent slab.
    coordination_cutoff_factor: float = Field(gt=1.0, lt=2.0)
    representative_selection: Literal["structural_energy_blind_v3"]
    plan_single_point_on_unrelaxed: Literal[True]
    plan_positions_only_relaxation: Literal[True]

    @field_validator("classes")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("single_swaps.classes must not repeat")
        return value


class DoubleSwapConfig(_Base):
    enabled: bool
    x_Mo: list[float]
    layouts: list[int]
    same_class_classes: list[SwapClass]
    mixed_pairs: list[tuple[SwapClass, SwapClass]]
    grammar: list[DoubleGrammar]

    @field_validator("x_Mo")
    @classmethod
    def _grid(cls, value: list[float]) -> list[float]:
        return _check_x_grid(value, label="double_swaps.x_Mo")


class HERProbeConfig(_Base):
    enabled: bool
    # Structural PREFERENCE order, never an energy: the first class that is
    # constructible on a parent defines the state; none means omitted.
    mo_enriching_preference: list[SwapClass]
    mo_depleting_preference: list[SwapClass]
    top_lateral_class: SwapClass
    subsurface_lateral_class: SwapClass
    volmer_pairs_per_state: int = Field(ge=1)
    include_parent_control: Literal[True]


class EnvironmentConfig(_Base):
    enabled: bool
    x_Mo: list[float]
    layouts: list[int]
    ordering_states: list[OrderingStateRole]
    oxygen_states: list[str]
    water_packings: int = Field(ge=1)
    solvated_volmer_pairs_per_state: int = Field(ge=0)
    solvated_volmer_packings: list[int]

    @field_validator("x_Mo")
    @classmethod
    def _grid(cls, value: list[float]) -> list[float]:
        return _check_x_grid(value, label="environment.x_Mo")

    @model_validator(mode="after")
    def _check(self) -> EnvironmentConfig:
        bad = [p for p in self.solvated_volmer_packings if p >= self.water_packings]
        if bad:
            raise ValueError(
                f"solvated_volmer_packings {bad} exceed water_packings="
                f"{self.water_packings}"
            )
        return self


class MigrationConfig(_Base):
    enabled: bool
    x_Mo: list[float]
    layouts: list[int]
    migrating_species: list[Species]
    vacancy_species_rule: Literal["opposite_of_migrating"]
    mechanisms: list[MigrationMechanism]
    max_committed_nebs: int = Field(ge=0)

    @field_validator("x_Mo")
    @classmethod
    def _grid(cls, value: list[float]) -> list[float]:
        return _check_x_grid(value, label="migration.x_Mo")


class MetastabilityConfig(_Base):
    """The dense OMat metastability / distortion arm.

    v3 adds COVERAGE, never new physics: the modes below are the frozen v2
    grammar and every amplitude (volume scales, rattle sigmas, strain
    tensor) is read from the inherited bulk config. `sqs_parent_realizations`
    matches the v2 philosophy of applying the same frozen modes to several
    independent SQS parents so the penalty/recoverability descriptors carry
    layout spread.

    `include_v2_covered_compositions` keeps the arm uniform across the whole
    dense v3 grid: on a composition v2 already distorted, the v2 nodes are
    emitted at their EXACT v2 identity and therefore reused, never recomputed.
    """

    enabled: bool
    sqs_parent_realizations: int = Field(ge=1)
    include_v2_covered_compositions: bool
    modes: list[DistortionMode]

    @field_validator("modes")
    @classmethod
    def _modes(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("metastability.modes must not be empty")
        if len(set(value)) != len(value):
            raise ValueError("metastability.modes must not repeat")
        return value


class OxygenConditionedMigrationConfig(_Base):
    """Matched O-covered counterparts of already-planned clean migrations.

    Every event here is PAIRED to a clean migration event with the identical
    atomic migration identity (same parent, same vacancy atom, same migrating
    atom, same mechanism), so the scientific quantity is a difference of two
    barriers and not a barrier on its own.

    Explicit-water NEBs are deliberately refused in this revision: solvent
    rearrangement along the path would confound the migration coordinate.
    """

    enabled: bool
    max_events: int = Field(ge=0)
    x_Mo: list[float]
    facets: list[str]
    mechanisms: list[MigrationMechanism]
    migrating_species: list[Species]
    oxygen_state: str
    selection: Literal["balanced_round_robin_structural_v3"]
    explicit_water_nebs_enabled: Literal[False]

    @field_validator("x_Mo")
    @classmethod
    def _grid(cls, value: list[float]) -> list[float]:
        return _check_x_grid(value, label="oxygen_conditioned_migration.x_Mo")


class ScientificProvenanceConfig(_Base):
    """How v3's hypotheses came to be, asserted machine-readably.

    v3's emphasis WAS informed by retrospective analysis of the historical
    CatBot outcomes. That is hypothesis generation, not validation, and it
    is recorded here so no reader can mistake one for the other. The planner,
    the execution layer and descriptor generation remain unable to read any
    outcome file at all -- which is enforced by the forbidden-path ledger,
    not merely asserted here.
    """

    informed_by_retrospective_historical_observations: Literal[True]
    historical_outcome_files_readable_by_planner: Literal[False]
    historical_outcome_files_readable_by_execution: Literal[False]
    historical_outcome_files_readable_by_descriptor_generation: Literal[False]
    refitting_v3_descriptors_against_historical_outcomes_is_exploratory_only: Literal[
        True
    ]
    prospective_loom_validation_required: Literal[True]
    mechanistic_chain: list[str]

    @field_validator("mechanistic_chain")
    @classmethod
    def _chain(cls, value: list[str]) -> list[str]:
        if len(value) < 2:
            raise ValueError("mechanistic_chain must name at least two stages")
        return value


class CapsConfig(_Base):
    """Hard safeguards. The planner REFUSES when exceeded; it never trims."""

    max_total_gpu_nodes: int = Field(gt=0)
    max_neb_nodes: int = Field(ge=0)
    max_generated_hypotheses: int | None = Field(default=None, gt=0)
    max_relaxations: int | None = Field(default=None, gt=0)


class ThermalAccessibilityConfig(_Base):
    temperatures_K: list[float]
    label: Literal["sampled_accessibility_proxy"]
    same_composition_only: Literal[True]

    @field_validator("temperatures_K")
    @classmethod
    def _positive(cls, value: list[float]) -> list[float]:
        if not value or any(t <= 0 for t in value):
            raise ValueError("temperatures_K must be non-empty and positive")
        return value


class OrderingLandscapeConfig(_Base):
    schema_version: int
    campaign_name: str
    motivation: str
    anti_leakage: AntiLeakageConfig
    inherits: InheritedConfigs
    reuse: ReuseConfig
    core_grid: list[FacetGridConfig]
    cross_facet_grid: list[FacetGridConfig]
    ordered_anchors: list[OrderedAnchorConfig]
    new_bulk: NewBulkConfig
    single_swaps: SingleSwapConfig
    double_swaps: DoubleSwapConfig
    her_probes: HERProbeConfig
    environment: EnvironmentConfig
    migration: MigrationConfig
    oxygen_conditioned_migration: OxygenConditionedMigrationConfig
    metastability: MetastabilityConfig
    caps: CapsConfig
    thermal_accessibility: ThermalAccessibilityConfig
    scientific_provenance: ScientificProvenanceConfig

    @field_validator("schema_version")
    @classmethod
    def _known_schema(cls, value: int) -> int:
        if value != ORDERING_CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported ordering-landscape config schema_version={value}; "
                f"this build understands {ORDERING_CONFIG_SCHEMA_VERSION}"
            )
        return value

    @model_validator(mode="after")
    def _check(self) -> OrderingLandscapeConfig:
        if any(g.tier != "core" for g in self.core_grid):
            raise ValueError("core_grid entries must carry tier: core")
        if any(g.tier != "cross_facet" for g in self.cross_facet_grid):
            raise ValueError("cross_facet_grid entries must carry tier: cross_facet")
        labels = [g.facet_label for g in (*self.core_grid, *self.cross_facet_grid)]
        if len(set(labels)) != len(labels):
            raise ValueError("a facet may appear in only one grid tier")
        if self.migration.max_committed_nebs > self.caps.max_neb_nodes:
            raise ValueError(
                "migration.max_committed_nebs may not exceed caps.max_neb_nodes"
            )
        if self.oxygen_conditioned_migration.max_events > self.caps.max_neb_nodes:
            raise ValueError(
                "oxygen_conditioned_migration.max_events may not exceed "
                "caps.max_neb_nodes"
            )
        known = {g.facet_label for g in self.grids}
        unknown = [
            f for f in self.oxygen_conditioned_migration.facets if f not in known
        ]
        if unknown:
            raise ValueError(
                f"oxygen_conditioned_migration.facets {unknown} are not in any grid"
            )
        for pair in self.double_swaps.mixed_pairs:
            if pair[0] == pair[1]:
                raise ValueError(f"mixed_pairs entry {pair} is not mixed")
        return self

    @property
    def grids(self) -> list[FacetGridConfig]:
        return [*self.core_grid, *self.cross_facet_grid]


def load_ordering_config(path: Path) -> OrderingLandscapeConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    return OrderingLandscapeConfig.model_validate(raw)
