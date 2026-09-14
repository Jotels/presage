"""Typed multi-phase workflow specifications: melt/quench MD and NEB.

PR2's `CalculationSpec` describes exactly three modes -- `single_point`,
`relax_positions`, `relax_cell` -- and its `calculation_id` is a frozen
contract. Molecular dynamics and nudged elastic band are neither of those:
they have phases, thermostats, image counts and two-stage optimizer
schedules that have no meaning in a `CalculationSpec`.

Rather than bolt MD/NEB fields onto `CalculationSpec` (which would change
the canonical identity of every existing PR2 calculation), PR5 introduces
SEPARATE typed specs with their own SHA256 identities. `CalculationSpec`
is untouched, and ordinary single-point/relaxation campaign nodes still
resolve to a perfectly ordinary `CalculationSpec` once their real input
structure exists.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from presage.campaign.config import MeltQuenchConfig, NEBConfig
from presage.campaign.nodes import canonical_json
from presage.literals import InferenceSettingName, OptimizerName

WORKFLOW_SCHEMA_VERSION = 1

MeltQuenchPhase = Literal["pre_relax", "melt", "quench", "hold", "post_relax"]

# The MD phases this workflow actually integrates, in order. `pre_relax`
# and `post_relax` are ordinary PR2 relaxations scheduled as their own
# campaign nodes, not MD phases.
MD_PHASES: tuple[MeltQuenchPhase, ...] = ("melt", "quench", "hold")


class MeltQuenchSpec(BaseModel):
    """A deterministic melt -> quench -> hold MD workflow.

    `input_structure_id` is the PRE-RELAXED structure, never the raw PR3
    precursor: the campaign DAG makes the mandatory fixed-cell
    pre-relaxation a separate upstream node, and the audit refuses any plan
    in which MD could start from an unrelaxed precursor.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = WORKFLOW_SCHEMA_VERSION
    input_structure_id: str
    checkpoint: str
    task_name: str
    inference_settings: InferenceSettingName

    timestep_fs: float = Field(gt=0.0)
    melt_temperature_K: float = Field(gt=0.0)
    melt_steps: int = Field(ge=0)
    quench_start_K: float = Field(gt=0.0)
    quench_end_K: float = Field(gt=0.0)
    quench_steps: int = Field(ge=0)
    hold_temperature_K: float = Field(gt=0.0)
    hold_steps: int = Field(ge=0)
    thermostat: Literal["Langevin"]
    friction_per_fs: float = Field(gt=0.0)
    # SHA256-derived, never Python hash(), never a global RNG.
    velocity_seed: int
    zero_center_of_mass_at_start: bool
    fix_center_of_mass_during_md: bool
    trajectory_stride_steps: int = Field(gt=0)
    checkpoint_interval_steps: int = Field(gt=0)

    @property
    def total_steps(self) -> int:
        return self.melt_steps + self.quench_steps + self.hold_steps

    def phase_at_step(self, step: int) -> MeltQuenchPhase:
        """Which MD phase integration step `step` (0-based) belongs to."""
        if step < self.melt_steps:
            return "melt"
        if step < self.melt_steps + self.quench_steps:
            return "quench"
        return "hold"

    def target_temperature_K(self, step: int) -> float:
        """Thermostat set point at a given step.

        Melt and hold are isothermal; the quench ramps linearly from
        `quench_start_K` to `quench_end_K` across its steps.
        """
        phase = self.phase_at_step(step)
        if phase == "melt":
            return self.melt_temperature_K
        if phase == "hold":
            return self.hold_temperature_K
        if self.quench_steps <= 1:
            return self.quench_end_K
        progress = (step - self.melt_steps) / (self.quench_steps - 1)
        progress = min(max(progress, 0.0), 1.0)
        span = self.quench_end_K - self.quench_start_K
        return self.quench_start_K + progress * span

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "input_structure_id": self.input_structure_id,
            "checkpoint": self.checkpoint,
            "task_name": self.task_name,
            "inference_settings": self.inference_settings,
            "timestep_fs": round(self.timestep_fs, 8),
            "melt_temperature_K": round(self.melt_temperature_K, 8),
            "melt_steps": self.melt_steps,
            "quench_start_K": round(self.quench_start_K, 8),
            "quench_end_K": round(self.quench_end_K, 8),
            "quench_steps": self.quench_steps,
            "hold_temperature_K": round(self.hold_temperature_K, 8),
            "hold_steps": self.hold_steps,
            "thermostat": self.thermostat,
            "friction_per_fs": round(self.friction_per_fs, 8),
            "velocity_seed": self.velocity_seed,
            "zero_center_of_mass_at_start": self.zero_center_of_mass_at_start,
            "fix_center_of_mass_during_md": self.fix_center_of_mass_during_md,
        }

    @property
    def workflow_id(self) -> str:
        """SHA256 identity over scientific MD inputs only.

        Trajectory stride and checkpoint interval are deliberately excluded:
        how often we write a frame or a restart file does not change the
        physics being integrated.
        """
        encoded = canonical_json(self.canonical_dict())
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def melt_quench_spec_from_config(
    *,
    config: MeltQuenchConfig,
    input_structure_id: str,
    checkpoint: str,
    inference_settings: InferenceSettingName,
    velocity_seed: int,
) -> MeltQuenchSpec:
    """Build the MD spec for one pre-relaxed precursor."""
    return MeltQuenchSpec(
        input_structure_id=input_structure_id,
        checkpoint=checkpoint,
        task_name=config.task,
        inference_settings=inference_settings,
        timestep_fs=config.timestep_fs,
        melt_temperature_K=config.melt_temperature_K,
        melt_steps=config.melt_steps,
        quench_start_K=config.quench_start_K,
        quench_end_K=config.quench_end_K,
        quench_steps=config.quench_steps,
        hold_temperature_K=config.final_hold_temperature_K,
        hold_steps=config.hold_steps,
        thermostat=config.thermostat,
        friction_per_fs=config.friction_per_fs,
        velocity_seed=velocity_seed,
        zero_center_of_mass_at_start=config.zero_center_of_mass_at_start,
        fix_center_of_mass_during_md=config.fix_center_of_mass_during_md,
        trajectory_stride_steps=config.trajectory_stride_steps,
        checkpoint_interval_steps=config.checkpoint_interval_steps,
    )


class NEBSpec(BaseModel):
    """A deterministic two-stage (pre-climb, then climbing-image) NEB.

    Both endpoints are RELAXED PRODUCTION structures on the same task, with
    identical composition, cell, atom ordering and fixed-atom set. The
    campaign never creates a NEB node until those gates pass.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = WORKFLOW_SCHEMA_VERSION
    initial_structure_id: str
    final_structure_id: str
    checkpoint: str
    task_name: str
    inference_settings: InferenceSettingName

    n_images_total: int = Field(ge=3)
    interpolation: Literal["idpp", "linear"]
    spring_constant_eV_per_A2: float = Field(gt=0.0)
    optimizer: OptimizerName
    preclimb_fmax_eV_per_A: float = Field(gt=0.0)
    preclimb_max_steps: int = Field(gt=0)
    climbing_enabled: bool
    climbing_fmax_eV_per_A: float = Field(gt=0.0)
    climbing_max_steps: int = Field(gt=0)

    @property
    def n_moving_images(self) -> int:
        return self.n_images_total - 2

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "initial_structure_id": self.initial_structure_id,
            "final_structure_id": self.final_structure_id,
            "checkpoint": self.checkpoint,
            "task_name": self.task_name,
            "inference_settings": self.inference_settings,
            "n_images_total": self.n_images_total,
            "interpolation": self.interpolation,
            "spring_constant_eV_per_A2": round(self.spring_constant_eV_per_A2, 8),
            "optimizer": self.optimizer,
            "preclimb_fmax_eV_per_A": round(self.preclimb_fmax_eV_per_A, 8),
            "preclimb_max_steps": self.preclimb_max_steps,
            "climbing_enabled": self.climbing_enabled,
            "climbing_fmax_eV_per_A": round(self.climbing_fmax_eV_per_A, 8),
            "climbing_max_steps": self.climbing_max_steps,
        }

    @property
    def workflow_id(self) -> str:
        encoded = canonical_json(self.canonical_dict())
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def neb_spec_from_config(
    *,
    config: NEBConfig,
    initial_structure_id: str,
    final_structure_id: str,
    checkpoint: str,
    inference_settings: InferenceSettingName,
) -> NEBSpec:
    return NEBSpec(
        initial_structure_id=initial_structure_id,
        final_structure_id=final_structure_id,
        checkpoint=checkpoint,
        task_name=config.task,
        inference_settings=inference_settings,
        n_images_total=config.n_images_total,
        interpolation=config.interpolation,
        spring_constant_eV_per_A2=config.spring_constant_eV_per_A2,
        optimizer=config.optimizer,
        preclimb_fmax_eV_per_A=config.preclimb.fmax_eV_per_A,
        preclimb_max_steps=config.preclimb.max_steps,
        climbing_enabled=config.climbing.enabled,
        climbing_fmax_eV_per_A=config.climbing.fmax_eV_per_A,
        climbing_max_steps=config.climbing.max_steps,
    )
