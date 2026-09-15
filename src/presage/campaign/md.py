"""Resumable melt / quench / hold molecular dynamics (Stage B).

PROTOCOL. A PR3 `melt_quench_precursor` is a 60-atom RANDOMIZED box, not an
amorphous structure. The full workflow is

    precursor
      -> mandatory fixed-cell pre-relaxation   (separate Stage-A node)
      -> high-temperature NVT melt
      -> controlled NVT quench                 (this module)
      -> short low-temperature hold
      -> final zero-temperature cell relaxation (separate Stage-B node)

Only when every one of those phases has succeeded may the output be called
a `melt_quenched_candidate`. It is never called amorphous: PRESAGE has not
demonstrated experimental amorphicity, only that a randomized cell was
melted and quenched under one model.

DETERMINISM. Velocities and thermostat noise come from a SHA256-derived
seed carried in the `MeltQuenchSpec`, realized as an explicit
`numpy.random.Generator`. No global RNG is touched and Python's salted
`hash()` is never used. The centre of mass is zeroed once at
initialization (ASE `Stationary`) and the thermostat then runs with
`fixcm=False`, rather than relying on deprecated per-step `fixcm`
behaviour.

RESUME. A checkpoint carries everything needed to continue: step index,
phase, target temperature, positions, cell, velocities and the exact RNG
bit-generator state. Checkpoints are written atomically at a configured
interval and on a termination signal; the completion record is written
LAST, so an interrupted run is always distinguishable from a finished one.
A checkpoint whose spec/schema does not match is a loud failure, never a
silent "resume" of the wrong physics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, thermalize_momenta

from presage.campaign.workflows import MeltQuenchPhase, MeltQuenchSpec
from presage.structures.model import portable_from_ase, portable_to_ase

MD_CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_FILENAME = "md_checkpoint.json"
TRAJECTORY_FILENAME = "md_trajectory.extxyz"
COMPLETION_FILENAME = "md_complete.json"


class MDCheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be trusted to continue this run.

    Deliberately loud: silently restarting (or silently continuing with
    mismatched physics) would corrupt a campaign result.
    """


class MDInterrupted(RuntimeError):
    """Raised after a clean checkpoint when a termination signal arrived."""


@dataclass
class MDCheckpoint:
    """Everything needed to continue one MD workflow bit-for-bit."""

    schema_version: int
    workflow_id: str
    input_structure_id: str
    step: int
    phase: str
    target_temperature_K: float
    positions: list[list[float]]
    cell: list[list[float]]
    velocities: list[list[float]]
    rng_state: dict[str, Any]
    trajectory_frames_written: int = 0

    def to_json(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> MDCheckpoint:
        return cls(**json.loads(payload))


def _rng_from_state(state: dict[str, Any]) -> np.random.Generator:
    generator = np.random.default_rng()
    generator.bit_generator.state = state
    return generator


def write_checkpoint(directory: Path, checkpoint: MDCheckpoint) -> Path:
    """Atomic checkpoint write: temp file, then rename."""
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / CHECKPOINT_FILENAME
    staging = directory / f".{CHECKPOINT_FILENAME}.tmp"
    staging.write_text(checkpoint.to_json())
    staging.replace(final)
    return final


def read_checkpoint(directory: Path) -> MDCheckpoint | None:
    path = directory / CHECKPOINT_FILENAME
    if not path.is_file():
        return None
    try:
        return MDCheckpoint.from_json(path.read_text())
    except Exception as exc:  # noqa: BLE001 - a corrupt checkpoint is fatal
        raise MDCheckpointError(
            f"MD checkpoint at {path} is unreadable ({type(exc).__name__}: {exc}). "
            "Refusing to guess: delete it to restart this workflow from the "
            "beginning, or investigate the interrupted run."
        ) from exc


def has_completed_md(directory: Path) -> bool:
    """`md_complete.json` is written last; its presence means finished."""
    return (directory / COMPLETION_FILENAME).is_file()


def validate_checkpoint(checkpoint: MDCheckpoint, spec: MeltQuenchSpec) -> None:
    if checkpoint.schema_version != MD_CHECKPOINT_SCHEMA_VERSION:
        raise MDCheckpointError(
            f"MD checkpoint schema {checkpoint.schema_version} is not this "
            f"build's {MD_CHECKPOINT_SCHEMA_VERSION}; refusing to resume."
        )
    if checkpoint.workflow_id != spec.workflow_id:
        raise MDCheckpointError(
            "MD checkpoint belongs to a different workflow "
            f"({checkpoint.workflow_id} != {spec.workflow_id}); the protocol or "
            "input structure changed, so this checkpoint cannot be resumed."
        )
    if checkpoint.input_structure_id != spec.input_structure_id:
        raise MDCheckpointError(
            "MD checkpoint input structure does not match the spec; refusing "
            "to resume onto a different structure."
        )
    if not 0 <= checkpoint.step <= spec.total_steps:
        raise MDCheckpointError(
            f"MD checkpoint step {checkpoint.step} is outside the planned "
            f"0..{spec.total_steps} range."
        )


def initial_velocities(
    atoms: Atoms, spec: MeltQuenchSpec
) -> tuple[Atoms, np.random.Generator]:
    """Deterministically seed velocities at the melt temperature.

    `Stationary` removes the net centre-of-mass drift once, here, which is
    why the thermostat can then honestly run with `fixcm=False`.
    """
    generator = np.random.default_rng(spec.velocity_seed)
    working = atoms.copy()
    # ASE 3.29's current API; MaxwellBoltzmannDistribution is deprecated.
    thermalize_momenta(working, temperature_K=spec.melt_temperature_K, rng=generator)
    if spec.zero_center_of_mass_at_start:
        Stationary(working)
    return working, generator


@dataclass
class MDOutcome:
    """Result of running (or resuming) one melt/quench workflow."""

    final_atoms: Atoms
    completed: bool
    steps_run: int
    total_steps: int
    frames_written: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


def structural_diagnostics(atoms: Atoms) -> dict[str, Any]:
    """Cheap, robust structural summary of a quenched cell.

    Deliberately minimal: PR5 is a campaign PR, not a structural-analysis
    research project. Volume per atom, mass density, the shortest periodic
    contact and a coarse coordination summary are enough to spot a cell
    that collapsed or evaporated.
    """
    n_atoms = len(atoms)
    volume = float(atoms.get_volume())
    masses = float(sum(atoms.get_masses()))
    # amu/A^3 -> g/cm^3
    density = masses / volume * 1.66053906660 if volume > 0 else 0.0

    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    min_distance = float(distances.min()) if n_atoms > 1 else 0.0
    cutoff = 3.2  # A: first-shell cutoff for Ni-Mo metallic contacts
    coordination = (distances < cutoff).sum(axis=1)
    return {
        "n_atoms": n_atoms,
        "volume_A3": round(volume, 6),
        "volume_per_atom_A3": round(volume / n_atoms, 6) if n_atoms else 0.0,
        "density_g_cm3": round(density, 6),
        "min_periodic_distance_A": round(min_distance, 6),
        "mean_coordination_within_3.2A": round(float(coordination.mean()), 4)
        if n_atoms
        else 0.0,
        "min_coordination_within_3.2A": int(coordination.min()) if n_atoms else 0,
        "max_coordination_within_3.2A": int(coordination.max()) if n_atoms else 0,
    }


def run_melt_quench(
    *,
    atoms: Atoms,
    spec: MeltQuenchSpec,
    calculator: Calculator,
    directory: Path,
    should_stop: Any = None,
    max_steps_this_run: int | None = None,
) -> MDOutcome:
    """Run or resume one melt/quench/hold workflow.

    `should_stop` is an optional zero-argument predicate polled between
    checkpoint intervals; when it returns True the run checkpoints and
    raises `MDInterrupted`, leaving NO completion marker behind so a Slurm
    requeue resumes cleanly.

    `max_steps_this_run` bounds a single invocation (used by tests and by
    the benchmark plan) without changing the workflow's total step count.
    """
    from ase.io import write as ase_write

    directory.mkdir(parents=True, exist_ok=True)
    trajectory_path = directory / TRAJECTORY_FILENAME

    checkpoint = read_checkpoint(directory)
    if checkpoint is not None:
        validate_checkpoint(checkpoint, spec)
        working = atoms.copy()
        working.set_positions(np.array(checkpoint.positions, dtype=float))
        working.set_cell(np.array(checkpoint.cell, dtype=float))
        working.set_velocities(np.array(checkpoint.velocities, dtype=float))
        generator = _rng_from_state(checkpoint.rng_state)
        start_step = checkpoint.step
        frames_written = checkpoint.trajectory_frames_written
    else:
        if portable_from_ase(atoms).structure_id != spec.input_structure_id:
            raise MDCheckpointError(
                "MeltQuenchSpec.input_structure_id does not describe the atoms "
                "being integrated; refusing to run MD under the wrong identity."
            )
        working, generator = initial_velocities(atoms, spec)
        start_step = 0
        frames_written = 0

    working.calc = calculator
    dynamics = Langevin(
        working,
        timestep=spec.timestep_fs * units.fs,
        temperature_K=spec.target_temperature_K(min(start_step, spec.total_steps - 1)),
        friction=spec.friction_per_fs / units.fs,
        fixcm=spec.fix_center_of_mass_during_md,
        rng=generator,
        logfile=None,
    )

    def snapshot(step: int) -> MDCheckpoint:
        return MDCheckpoint(
            schema_version=MD_CHECKPOINT_SCHEMA_VERSION,
            workflow_id=spec.workflow_id,
            input_structure_id=spec.input_structure_id,
            step=step,
            phase=spec.phase_at_step(min(step, spec.total_steps - 1)),
            target_temperature_K=spec.target_temperature_K(
                min(step, spec.total_steps - 1)
            ),
            positions=[[float(v) for v in row] for row in working.get_positions()],
            cell=[[float(v) for v in row] for row in working.get_cell()],
            velocities=[[float(v) for v in row] for row in working.get_velocities()],
            rng_state=dict(generator.bit_generator.state),
            trajectory_frames_written=frames_written,
        )

    budget = spec.total_steps - start_step
    if max_steps_this_run is not None:
        budget = min(budget, max_steps_this_run)

    step = start_step
    for _ in range(budget):
        # The thermostat set point is updated every step so the quench ramp
        # is a genuine linear ramp rather than a staircase.
        dynamics.set_temperature(temperature_K=spec.target_temperature_K(step))
        dynamics.run(1)
        step += 1

        if step % spec.trajectory_stride_steps == 0:
            frame = working.copy()
            frame.info["md_step"] = step
            frame.info["md_phase"] = spec.phase_at_step(min(step, spec.total_steps - 1))
            ase_write(trajectory_path, frame, format="extxyz", append=True)
            frames_written += 1
        if step % spec.checkpoint_interval_steps == 0:
            write_checkpoint(directory, snapshot(step))
        if should_stop is not None and should_stop():
            write_checkpoint(directory, snapshot(step))
            raise MDInterrupted(
                f"melt/quench interrupted at step {step}/{spec.total_steps}; "
                "checkpoint written, no completion marker created"
            )

    write_checkpoint(directory, snapshot(step))
    completed = step >= spec.total_steps
    final = working.copy()
    final.calc = None

    diagnostics = structural_diagnostics(final)
    diagnostics["phases_completed"] = list(_phases_completed(spec, step))
    diagnostics["steps_completed"] = step

    if completed:
        # Completion marker LAST, after the trajectory and checkpoint are
        # both safely on disk.
        (directory / COMPLETION_FILENAME).write_text(
            json.dumps(
                {
                    "workflow_id": spec.workflow_id,
                    "input_structure_id": spec.input_structure_id,
                    "final_structure_id": portable_from_ase(final).structure_id,
                    "total_steps": spec.total_steps,
                    "frames_written": frames_written,
                    "diagnostics": diagnostics,
                    "label": "melt_quench_md_complete",
                    "note": (
                        "MD phases complete. The structure becomes a "
                        "melt_quenched_candidate only after the final "
                        "zero-temperature relaxation also succeeds; it is "
                        "never described as amorphous."
                    ),
                },
                indent=2,
                sort_keys=True,
            )
        )
    return MDOutcome(
        final_atoms=final,
        completed=completed,
        steps_run=step - start_step,
        total_steps=spec.total_steps,
        frames_written=frames_written,
        diagnostics=diagnostics,
    )


def _phases_completed(spec: MeltQuenchSpec, step: int) -> tuple[MeltQuenchPhase, ...]:
    done: list[MeltQuenchPhase] = []
    if step >= spec.melt_steps > 0:
        done.append("melt")
    if step >= spec.melt_steps + spec.quench_steps and spec.quench_steps > 0:
        done.append("quench")
    if step >= spec.total_steps and spec.hold_steps > 0:
        done.append("hold")
    return tuple(done)


def load_checkpoint_atoms(directory: Path, template: Atoms) -> Atoms | None:
    """Rebuild the checkpointed configuration (for inspection/tests)."""
    checkpoint = read_checkpoint(directory)
    if checkpoint is None:
        return None
    atoms: Atoms = template.copy()
    atoms.set_positions(np.array(checkpoint.positions, dtype=float))
    atoms.set_cell(np.array(checkpoint.cell, dtype=float))
    atoms.set_velocities(np.array(checkpoint.velocities, dtype=float))
    return atoms


def portable_round_trip(atoms: Atoms) -> Atoms:
    """Normalize through the PR2 representation (identity-preserving)."""
    return portable_to_ase(portable_from_ase(atoms))
