"""Typed production-campaign configuration (PR5).

Two configuration files, deliberately kept apart:

`configs/production_campaign.yaml` holds SCIENTIFIC workflow settings, and
its values enter workflow node identity wherever they change what is
actually calculated.

`configs/slurm.example.yaml` (copied to `configs/slurm.local.yaml`) holds
EXECUTION settings -- partition, account, GPU model, walltime, bundle size,
module names, log paths. None of it may ever reach a node ID. `SlurmProfile`
therefore lives in `presage.campaign.slurm`, not here, so the separation is
visible in the import graph as well as in the docs.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from presage.literals import InferenceSettingName, OptimizerName

CAMPAIGN_CONFIG_SCHEMA_VERSION = 1

BulkTaskName = Literal["omat"]
InterfaceTaskName = Literal["oc25"]
WandbMode = Literal["disabled", "offline", "online"]


class UMACampaignConfig(BaseModel):
    """Checkpoint/task routing for the whole campaign.

    `bulk_task` and `interface_task` are Literal-typed so a config that
    tried to route surfaces to OMat (or bulk to OC25) is rejected at load
    time rather than at first calculation.
    """

    model_config = ConfigDict(extra="forbid")

    checkpoint: str
    inference_settings: InferenceSettingName
    bulk_task: BulkTaskName
    interface_task: InterfaceTaskName
    production_device: str
    cross_task_energy_differences_allowed: Literal[False]

    @field_validator("inference_settings")
    @classmethod
    def _no_turbo(cls, value: str) -> str:
        # PR5 explicitly does not enable turbo/TF32 for production.
        if value == "turbo":
            raise ValueError(
                "inference_settings='turbo' is not used for the PRESAGE "
                "production campaign; use 'batch'."
            )
        return value


class RelaxationProtocol(BaseModel):
    """One frozen relaxation protocol. Every field here enters node
    identity: a different fmax is a different scientific calculation."""

    model_config = ConfigDict(extra="forbid")

    calculation_mode: Literal["single_point", "relax_positions", "relax_cell"]
    optimizer: OptimizerName
    fmax_eV_per_A: float = Field(gt=0.0)
    max_steps: int = Field(gt=0)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "calculation_mode": self.calculation_mode,
            "optimizer": self.optimizer,
            "fmax_eV_per_A": round(self.fmax_eV_per_A, 8),
            "max_steps": self.max_steps,
        }


class RelaxationConfigs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bulk_relax: RelaxationProtocol
    melt_pre_relax: RelaxationProtocol
    melt_post_relax: RelaxationProtocol
    surface_relax: RelaxationProtocol

    @field_validator("melt_pre_relax")
    @classmethod
    def _pre_relax_fixes_the_cell(cls, value: RelaxationProtocol) -> RelaxationProtocol:
        if value.calculation_mode != "relax_positions":
            raise ValueError(
                "melt_pre_relax must use calculation_mode='relax_positions': "
                "the precursor cell is deliberately held fixed so a randomized "
                "box cannot collapse before the melt."
            )
        return value

    @field_validator("surface_relax")
    @classmethod
    def _surfaces_never_relax_the_cell(
        cls, value: RelaxationProtocol
    ) -> RelaxationProtocol:
        if value.calculation_mode != "relax_positions":
            raise ValueError(
                "surface_relax must use calculation_mode='relax_positions': the "
                "in-plane cell comes from the production bulk materialization "
                "and the slab normal is a vacuum direction."
            )
        return value


class MeltQuenchConfig(BaseModel):
    """Frozen melt/quench MD protocol (Stage B)."""

    model_config = ConfigDict(extra="forbid")

    task: BulkTaskName
    timestep_fs: float = Field(gt=0.0)
    melt_temperature_K: float = Field(gt=0.0)
    melt_duration_ps: float = Field(gt=0.0)
    quench_start_K: float = Field(gt=0.0)
    quench_end_K: float = Field(gt=0.0)
    quench_duration_ps: float = Field(gt=0.0)
    final_hold_temperature_K: float = Field(gt=0.0)
    final_hold_duration_ps: float = Field(ge=0.0)
    thermostat: Literal["Langevin"]
    friction_per_fs: float = Field(gt=0.0)
    trajectory_stride_steps: int = Field(gt=0)
    checkpoint_interval_steps: int = Field(gt=0)
    velocity_seed_label: str
    zero_center_of_mass_at_start: bool
    fix_center_of_mass_during_md: bool

    @field_validator("fix_center_of_mass_during_md")
    @classmethod
    def _no_deprecated_fixcm(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "fix_center_of_mass_during_md=True relies on deprecated ASE "
                "Langevin fixcm behaviour. PRESAGE zeroes the centre of mass "
                "explicitly at initialization and runs with fixcm=False."
            )
        return value

    def steps_for(self, duration_ps: float) -> int:
        """Integration steps for a duration, at the configured timestep."""
        return int(round(duration_ps * 1000.0 / self.timestep_fs))

    @property
    def melt_steps(self) -> int:
        return self.steps_for(self.melt_duration_ps)

    @property
    def quench_steps(self) -> int:
        return self.steps_for(self.quench_duration_ps)

    @property
    def hold_steps(self) -> int:
        return self.steps_for(self.final_hold_duration_ps)

    @property
    def total_steps(self) -> int:
        return self.melt_steps + self.quench_steps + self.hold_steps

    def canonical_dict(self) -> dict[str, Any]:
        """Exactly the protocol fields that define the MD scientifically."""
        return {
            "task": self.task,
            "timestep_fs": round(self.timestep_fs, 8),
            "melt_temperature_K": round(self.melt_temperature_K, 8),
            "melt_duration_ps": round(self.melt_duration_ps, 8),
            "quench_start_K": round(self.quench_start_K, 8),
            "quench_end_K": round(self.quench_end_K, 8),
            "quench_duration_ps": round(self.quench_duration_ps, 8),
            "final_hold_temperature_K": round(self.final_hold_temperature_K, 8),
            "final_hold_duration_ps": round(self.final_hold_duration_ps, 8),
            "thermostat": self.thermostat,
            "friction_per_fs": round(self.friction_per_fs, 8),
            "velocity_seed_label": self.velocity_seed_label,
            "zero_center_of_mass_at_start": self.zero_center_of_mass_at_start,
            "fix_center_of_mass_during_md": self.fix_center_of_mass_during_md,
        }


class ProductionLatticeConfig(BaseModel):
    """How a production disordered lattice parameter is derived from
    relaxed bulk results."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["relaxed_sqs_mean_volume_per_atom"]
    eligible_families: list[str]
    pure_endpoint_families: list[str]
    min_successful_replicates: int = Field(ge=1)
    warn_below_replicates: int = Field(ge=1)
    aggregation: Literal["arithmetic_mean_volume_per_atom"]

    @field_validator("eligible_families")
    @classmethod
    def _never_use_distorted(cls, value: list[str]) -> list[str]:
        if "distorted" in value:
            raise ValueError(
                "Relaxed distorted cells are nonequilibrium hypotheses and must "
                "never define the production lattice parameter."
            )
        return value


class SurfaceMaterializationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preserve_preview_structure_id_as_provenance: bool
    substitution_policy: Literal["never_substitute"]
    derive_from_relaxed_parent: Literal[True]
    rematch_adsorption_site_class: bool
    require_exact_site_class_match: Literal[True]
    repack_explicit_water: bool
    explicit_water_remains_precursor: Literal[True]


class OC25ReferenceTrackConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    label: str
    source_families: list[str]


class NEBStageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fmax_eV_per_A: float = Field(gt=0.0)
    max_steps: int = Field(gt=0)
    enabled: bool = True

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "fmax_eV_per_A": round(self.fmax_eV_per_A, 8),
            "max_steps": self.max_steps,
        }


class NEBConfig(BaseModel):
    """Gated dry-Volmer NEB follow-up stage (Stage G)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool
    gated: bool
    task: InterfaceTaskName
    dry_pairs_enabled: bool
    solvated_pairs_enabled: bool
    n_images_total: int = Field(ge=3)
    interpolation: Literal["idpp", "linear"]
    spring_constant_eV_per_A2: float = Field(gt=0.0)
    optimizer: OptimizerName
    preclimb: NEBStageConfig
    climbing: NEBStageConfig
    require_same_composition: Literal[True]
    require_same_cell: Literal[True]
    require_same_fixed_atoms: Literal[True]
    require_same_atom_ordering: Literal[True]

    @property
    def n_moving_images(self) -> int:
        """Intermediate images; the two endpoints stay fixed."""
        return self.n_images_total - 2

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "n_images_total": self.n_images_total,
            "interpolation": self.interpolation,
            "spring_constant_eV_per_A2": round(self.spring_constant_eV_per_A2, 8),
            "optimizer": self.optimizer,
            "preclimb": self.preclimb.canonical_dict(),
            "climbing": self.climbing.canonical_dict(),
        }


class ResourceClassRule(BaseModel):
    """Planning-side resource grouping. Never part of node identity."""

    model_config = ConfigDict(extra="forbid")

    name: str
    gpu: bool
    task: str | None = None
    max_atoms: int | None = None
    workflow_kinds: list[str] | None = None


class ResourcesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classes: list[ResourceClassRule]
    default_class: str


class WorkUnitsConfig(BaseModel):
    """Deterministic force-evaluation upper-bound model. Not GPU-hours."""

    model_config = ConfigDict(extra="forbid")

    single_point_evaluations: int = Field(ge=1)
    relaxation_evaluations_per_step: int = Field(ge=1)
    md_evaluations_per_step: int = Field(ge=1)
    neb_evaluations_per_image_step: int = Field(ge=1)
    neb_moving_images: int = Field(ge=1)


class BenchmarkTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    task: str
    family: str
    target_atoms: int = Field(gt=0)


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    single_point_repeats: int = Field(ge=1)
    relaxation_steps: int = Field(ge=1)
    md_steps: int = Field(ge=1)
    neb_steps: int = Field(ge=1)
    targets: list[BenchmarkTarget]


class WandbConfig(BaseModel):
    """Telemetry only. Never authoritative, never identity-affecting."""

    model_config = ConfigDict(extra="forbid")

    mode: WandbMode = "disabled"
    project: str = "presage"
    entity: str | None = None
    group: str | None = None
    directory: str | None = None


class TelemetryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wandb: WandbConfig


class RetryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_attempts_transient: int = Field(ge=0)
    max_attempts_not_converged: int = Field(ge=0)
    terminal_states: list[str]
    transient_reasons: list[str]


class ProductionCampaignConfig(BaseModel):
    """The complete scientific campaign definition."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    campaign_name: str
    uma: UMACampaignConfig
    relaxation: RelaxationConfigs
    melt_quench: MeltQuenchConfig
    production_lattice: ProductionLatticeConfig
    surface_materialization: SurfaceMaterializationConfig
    oc25_reference_track: OC25ReferenceTrackConfig
    neb: NEBConfig
    resources: ResourcesConfig
    work_units: WorkUnitsConfig
    benchmark: BenchmarkConfig
    telemetry: TelemetryConfig
    retry: RetryConfig

    @field_validator("schema_version")
    @classmethod
    def _known_schema(cls, value: int) -> int:
        if value != CAMPAIGN_CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported production-campaign config schema_version={value}; "
                f"this build understands {CAMPAIGN_CONFIG_SCHEMA_VERSION}."
            )
        return value


def resolve_default_campaign_config_path() -> Path:
    """Path to the bundled default campaign config."""
    with resources.as_file(
        resources.files("presage").joinpath("default_production_campaign.yaml")
    ) as path:
        return Path(path)


def load_campaign_config(path: Path | None = None) -> ProductionCampaignConfig:
    """Load and validate a production-campaign config."""
    resolved = path if path is not None else resolve_default_campaign_config_path()
    raw = yaml.safe_load(resolved.read_text())
    return ProductionCampaignConfig.model_validate(raw)
