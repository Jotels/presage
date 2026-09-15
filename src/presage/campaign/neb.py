"""Gated dry-Volmer nudged elastic band (Stage G).

NEB is a FOLLOW-UP stage: the main relaxation campaign completes without
it, and nothing downstream of Stage F waits on it. Only DRY matched Volmer
pairs are supported by default. Solvated NEB is disabled because explicit
solvent rearrangement turns a clean two-endpoint path problem into a
substantially harder one, and pretending otherwise would produce confident
nonsense.

ENDPOINT GATE. A NEB node is only ever executed when both production
endpoints relaxed successfully and are genuinely comparable: same task,
identical elemental composition, identical cell to structure precision,
compatible atom ordering, and identical fixed-atom sets. `check_endpoints`
returns every violation rather than the first, and a violation blocks the
node instead of quietly interpolating between incompatible structures.

BARRIERS ARE PROXIES. `forward_barrier_eV = max(E_path) - E_initial` is an
OC25 ELECTRONIC-ENERGY barrier along a model path. It is not an
experimental activation free energy: no zero-point energy, no entropy, no
tunnelling and no potential dependence. A failed or non-converged NEB is a
first-class recorded result, never silently discarded.

RESUME IS GEOMETRY-LEVEL. A checkpoint carries the image geometries, the
phase (`preclimb` / `climbing`) and the accumulated step counts. On resume
the band is rebuilt from those geometries and the OPTIMIZER IS RESTARTED
around them -- PRESAGE does not claim bitwise FIRE/LBFGS internal-state
restoration, because it does not do it. Restarting a converging band from
its own last geometries is scientifically honest; pretending to restore
optimizer momentum would not be. The completion marker is still written
LAST, so an interrupted band is always distinguishable from a finished one,
and a checkpoint whose workflow/spec/atoms do not match fails loudly.

Uses ASE's public `ase.mep` API and the standard consolidated FixAtoms
substrate constraint, which is applied identically to every image.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.mep import NEB
from ase.optimize import FIRE, LBFGS

from presage.campaign.workflows import NEBSpec
from presage.structures.identity import STRUCTURE_ID_PRECISION_A
from presage.structures.model import portable_from_ase

NEB_RESULT_SCHEMA_VERSION = 1
NEB_CHECKPOINT_SCHEMA_VERSION = 1
NEB_IMAGES_FILENAME = "neb_images.extxyz"
NEB_COMPLETION_FILENAME = "neb_complete.json"
NEB_CHECKPOINT_FILENAME = "neb_checkpoint.json"

_OPTIMIZERS = {"FIRE": FIRE, "LBFGS": LBFGS}

# ASE's recommended tangent estimate. Set explicitly rather than inherited:
# the legacy 'aseneb' default is an unpublished scheme ASE itself warns
# frequently produces poor bands.
_NEB_METHOD = "improvedtangent"


class NEBEndpointError(ValueError):
    """Raised when two endpoints are not a legitimate NEB pair."""


class NEBCheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be trusted to continue this band.

    Deliberately loud: silently restarting, or silently continuing with a
    different band, would corrupt a campaign result.
    """


class NEBInterrupted(RuntimeError):
    """Raised after a clean checkpoint when a termination signal arrived."""


class _StopOptimization(Exception):
    """Internal: unwinds an ASE optimizer loop from an observer callback."""


@dataclass
class NEBCheckpoint:
    """Everything needed to continue one band at GEOMETRY level.

    Deliberately does NOT carry FIRE/LBFGS internal state: PRESAGE resumes
    from checkpointed image geometries and restarts the optimizer, and says
    so rather than claiming a bitwise optimizer resume it does not do.
    """

    schema_version: int
    workflow_id: str
    initial_structure_id: str
    final_structure_id: str
    task_name: str
    phase: str
    preclimb_steps: int
    climbing_steps: int
    image_positions: list[list[list[float]]]
    cell: list[list[float]]
    atomic_numbers: list[int]
    fixed_indices: list[int]

    def to_json(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> NEBCheckpoint:
        return cls(**json.loads(payload))


def _fixed_indices(atoms: Atoms) -> list[int]:
    constraints = list(atoms.constraints)
    if not constraints:
        return []
    if len(constraints) != 1 or not isinstance(constraints[0], FixAtoms):
        raise NEBEndpointError(
            "NEB endpoints must carry exactly one consolidated FixAtoms "
            "constraint, as every PRESAGE surface structure does."
        )
    return sorted(int(i) for i in constraints[0].get_indices())


def check_endpoints(initial: Atoms, final: Atoms, spec: NEBSpec) -> list[str]:
    """Every reason these two structures cannot be NEB endpoints."""
    problems: list[str] = []

    if len(initial) != len(final):
        problems.append(
            f"atom counts differ ({len(initial)} vs {len(final)}); NEB requires "
            "a one-to-one atom correspondence"
        )
        return problems

    initial_numbers = list(initial.get_atomic_numbers())
    final_numbers = list(final.get_atomic_numbers())
    if sorted(initial_numbers) != sorted(final_numbers):
        problems.append(
            "endpoints have different elemental compositions; a reaction path "
            "must conserve atoms"
        )
    if initial_numbers != final_numbers:
        problems.append(
            "endpoint atom ORDERING differs; NEB interpolates index-by-index, "
            "so a permuted ordering would interpolate between unrelated atoms"
        )
    if not np.allclose(
        initial.get_cell().array,
        final.get_cell().array,
        atol=STRUCTURE_ID_PRECISION_A,
        rtol=0.0,
    ):
        problems.append(
            "endpoint cells differ by more than the PR2 structure precision; "
            "NEB assumes a common cell"
        )
    try:
        if _fixed_indices(initial) != _fixed_indices(final):
            problems.append(
                "endpoint fixed-atom sets differ; the frozen substrate must be "
                "identical along the whole path"
            )
    except NEBEndpointError as exc:
        problems.append(str(exc))

    if portable_from_ase(initial).structure_id == portable_from_ase(final).structure_id:
        problems.append("endpoints are the same structure; there is no path to find")
    return problems


@dataclass
class NEBOutcome:
    """Result of one NEB workflow. Non-convergence is a real result."""

    converged: bool
    images: list[Atoms]
    image_energies_eV: list[float]
    forward_barrier_eV: float | None
    reverse_barrier_eV: float | None
    preclimb_steps: int
    climbing_steps: int
    failure_reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def build_band(
    *,
    initial: Atoms,
    final: Atoms,
    spec: NEBSpec,
    calculator_factory: Callable[[], Calculator],
) -> list[Atoms]:
    """Interpolate the band and give every image its OWN calculator object.

    ASE refuses to optimize a band whose images share one `Calculator`
    instance, so `calculator_factory` is called once per image. For the
    real UMA path each call wraps the SAME already-loaded predictor in a
    fresh lightweight task calculator: the ~1 GB checkpoint is still loaded
    exactly once, images are still evaluated sequentially inside one
    process, and no predictor is ever shared between threads.
    """
    images = [initial.copy()]
    images += [initial.copy() for _ in range(spec.n_moving_images)]
    images += [final.copy()]

    constraint = list(initial.constraints)
    for image in images:
        if constraint:
            image.set_constraint(constraint[0])
        image.calc = calculator_factory()

    band = NEB(images, k=spec.spring_constant_eV_per_A2, method=_NEB_METHOD)
    band.interpolate(method=spec.interpolation)
    return images


def write_neb_checkpoint(directory: Path, checkpoint: NEBCheckpoint) -> Path:
    """Atomic checkpoint write: temp file, then rename."""
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / NEB_CHECKPOINT_FILENAME
    staging = directory / f".{NEB_CHECKPOINT_FILENAME}.tmp"
    staging.write_text(checkpoint.to_json())
    staging.replace(final)
    return final


def read_neb_checkpoint(directory: Path) -> NEBCheckpoint | None:
    path = directory / NEB_CHECKPOINT_FILENAME
    if not path.is_file():
        return None
    try:
        return NEBCheckpoint.from_json(path.read_text())
    except Exception as exc:  # noqa: BLE001 - a corrupt checkpoint is fatal
        raise NEBCheckpointError(
            f"NEB checkpoint at {path} is unreadable ({type(exc).__name__}: "
            f"{exc}). Refusing to guess: delete it to restart this band from "
            "the beginning, or investigate the interrupted run."
        ) from exc


def validate_neb_checkpoint(
    checkpoint: NEBCheckpoint, spec: NEBSpec, images: list[Atoms]
) -> None:
    """Refuse a checkpoint that does not describe THIS band."""
    if checkpoint.schema_version != NEB_CHECKPOINT_SCHEMA_VERSION:
        raise NEBCheckpointError(
            f"NEB checkpoint schema {checkpoint.schema_version} is not this "
            f"build's {NEB_CHECKPOINT_SCHEMA_VERSION}; refusing to resume."
        )
    if checkpoint.workflow_id != spec.workflow_id:
        raise NEBCheckpointError(
            "NEB checkpoint belongs to a different workflow "
            f"({checkpoint.workflow_id} != {spec.workflow_id}); the protocol or "
            "the endpoints changed, so this checkpoint cannot be resumed."
        )
    if checkpoint.phase not in ("preclimb", "climbing"):
        raise NEBCheckpointError(
            f"NEB checkpoint phase {checkpoint.phase!r} is not a known phase."
        )
    if len(checkpoint.image_positions) != len(images):
        raise NEBCheckpointError(
            f"NEB checkpoint holds {len(checkpoint.image_positions)} images but "
            f"this band has {len(images)}; refusing to resume."
        )
    if checkpoint.atomic_numbers != [int(z) for z in images[0].get_atomic_numbers()]:
        raise NEBCheckpointError(
            "NEB checkpoint atom ordering/species do not match this band; "
            "refusing to resume onto different atoms."
        )
    if not np.allclose(
        np.array(checkpoint.cell, dtype=float),
        images[0].get_cell().array,
        atol=STRUCTURE_ID_PRECISION_A,
        rtol=0.0,
    ):
        raise NEBCheckpointError(
            "NEB checkpoint cell does not match this band; refusing to resume."
        )
    if checkpoint.fixed_indices != _fixed_indices(images[0]):
        raise NEBCheckpointError(
            "NEB checkpoint fixed-atom set does not match this band; refusing "
            "to resume with a different frozen substrate."
        )


def _snapshot(
    *,
    spec: NEBSpec,
    images: list[Atoms],
    phase: str,
    preclimb_steps: int,
    climbing_steps: int,
) -> NEBCheckpoint:
    return NEBCheckpoint(
        schema_version=NEB_CHECKPOINT_SCHEMA_VERSION,
        workflow_id=spec.workflow_id,
        initial_structure_id=spec.initial_structure_id,
        final_structure_id=spec.final_structure_id,
        task_name=spec.task_name,
        phase=phase,
        preclimb_steps=preclimb_steps,
        climbing_steps=climbing_steps,
        image_positions=[
            [[float(v) for v in row] for row in image.get_positions()]
            for image in images
        ],
        cell=[[float(v) for v in row] for row in images[0].get_cell()],
        atomic_numbers=[int(z) for z in images[0].get_atomic_numbers()],
        fixed_indices=_fixed_indices(images[0]),
    )


def _run_phase(
    *,
    images: list[Atoms],
    spec: NEBSpec,
    phase: str,
    fmax: float,
    remaining_steps: int,
    steps_already_done: int,
    directory: Path,
    checkpoint_interval: int,
    should_stop: Any,
    other_phase_steps: int,
) -> tuple[int, bool]:
    """Run one NEB phase, checkpointing as it goes.

    Returns (steps done in this phase overall, converged). Raises
    `NEBInterrupted` -- after writing a checkpoint -- when `should_stop`
    fires, so a Slurm USR1 leaves a resumable band and NO completion
    marker.
    """
    band = NEB(
        images,
        k=spec.spring_constant_eV_per_A2,
        climb=(phase == "climbing"),
        method=_NEB_METHOD,
    )
    optimizer = _OPTIMIZERS[spec.optimizer](band, logfile=None)
    done = steps_already_done
    interrupted = False

    def observe() -> None:
        nonlocal done, interrupted
        done = steps_already_done + int(optimizer.get_number_of_steps())
        if done % max(1, checkpoint_interval) == 0:
            write_neb_checkpoint(
                directory,
                _snapshot(
                    spec=spec,
                    images=images,
                    phase=phase,
                    preclimb_steps=done if phase == "preclimb" else other_phase_steps,
                    climbing_steps=done if phase == "climbing" else other_phase_steps,
                ),
            )
        if should_stop is not None and should_stop():
            interrupted = True
            raise _StopOptimization

    optimizer.attach(observe, interval=1)
    converged = False
    try:
        converged = bool(optimizer.run(fmax=fmax, steps=max(0, remaining_steps)))
    except _StopOptimization:
        pass
    done = steps_already_done + int(optimizer.get_number_of_steps())

    write_neb_checkpoint(
        directory,
        _snapshot(
            spec=spec,
            images=images,
            phase=phase,
            preclimb_steps=done if phase == "preclimb" else other_phase_steps,
            climbing_steps=done if phase == "climbing" else other_phase_steps,
        ),
    )
    if interrupted:
        raise NEBInterrupted(
            f"NEB interrupted during the {phase} phase at step {done}; "
            "checkpoint written, no completion marker created"
        )
    return done, converged


def run_neb(
    *,
    initial: Atoms,
    final: Atoms,
    spec: NEBSpec,
    calculator_factory: Callable[[], Calculator],
    directory: Path,
    max_steps_override: int | None = None,
    should_stop: Any = None,
    checkpoint_interval_steps: int = 10,
) -> NEBOutcome:
    """Run (or RESUME) one two-stage NEB: relax the band, then climb.

    RESUME IS GEOMETRY-LEVEL. A checkpoint carries the image geometries,
    the phase, and the accumulated step counts; on resume the band is
    rebuilt from those geometries and the optimizer is STARTED AFRESH
    around them. PRESAGE does not claim bitwise FIRE/LBFGS internal-state
    restoration -- restarting the optimizer from checkpointed geometries is
    scientifically honest and is what the docs say happens.
    """
    from ase.io import write as ase_write

    directory.mkdir(parents=True, exist_ok=True)
    problems = check_endpoints(initial, final, spec)
    if problems:
        raise NEBEndpointError("; ".join(problems))

    images = build_band(
        initial=initial,
        final=final,
        spec=spec,
        calculator_factory=calculator_factory,
    )

    # Resume: replace the freshly interpolated geometries with the
    # checkpointed ones, and pick up the phase where it stopped. Fresh
    # calculators are attached around the SAME loaded predictor by
    # `build_band` above.
    checkpoint = read_neb_checkpoint(directory)
    preclimb_done = 0
    climbing_done = 0
    start_phase = "preclimb"
    if checkpoint is not None:
        validate_neb_checkpoint(checkpoint, spec, images)
        for image, positions in zip(images, checkpoint.image_positions, strict=True):
            image.set_positions(np.array(positions, dtype=float))
        preclimb_done = checkpoint.preclimb_steps
        climbing_done = checkpoint.climbing_steps
        start_phase = checkpoint.phase

    preclimb_budget = (
        max_steps_override
        if max_steps_override is not None
        else spec.preclimb_max_steps
    )
    climbing_budget = (
        max_steps_override
        if max_steps_override is not None
        else spec.climbing_max_steps
    )

    converged = False
    if start_phase == "preclimb":
        preclimb_done, converged = _run_phase(
            images=images,
            spec=spec,
            phase="preclimb",
            fmax=spec.preclimb_fmax_eV_per_A,
            remaining_steps=preclimb_budget - preclimb_done,
            steps_already_done=preclimb_done,
            directory=directory,
            checkpoint_interval=checkpoint_interval_steps,
            should_stop=should_stop,
            other_phase_steps=climbing_done,
        )

    if spec.climbing_enabled:
        climbing_done, converged = _run_phase(
            images=images,
            spec=spec,
            phase="climbing",
            fmax=spec.climbing_fmax_eV_per_A,
            remaining_steps=climbing_budget - climbing_done,
            steps_already_done=climbing_done,
            directory=directory,
            checkpoint_interval=checkpoint_interval_steps,
            should_stop=should_stop,
            other_phase_steps=preclimb_done,
        )
    preclimb_used = preclimb_done
    climbing_used = climbing_done

    energies = [float(image.get_potential_energy()) for image in images]
    peak = max(energies)
    outcome = NEBOutcome(
        converged=converged,
        images=images,
        image_energies_eV=energies,
        forward_barrier_eV=peak - energies[0],
        reverse_barrier_eV=peak - energies[-1],
        preclimb_steps=preclimb_used,
        climbing_steps=climbing_used,
        failure_reason=None if converged else "neb_not_converged",
        diagnostics={
            "n_images_total": len(images),
            "peak_image_index": int(np.argmax(energies)),
            "barrier_kind": "oc25_electronic_energy_proxy",
            "barrier_note": (
                "Electronic-energy barrier along a model path. NOT an "
                "experimental activation free energy: no zero-point energy, "
                "no entropy, no tunnelling, no potential dependence."
            ),
        },
    )

    for image in images:
        image.calc = None
    ase_write(directory / NEB_IMAGES_FILENAME, images, format="extxyz")

    # Completion marker LAST. A non-converged band still produces one: a
    # failed NEB is a first-class result, not a missing one.
    (directory / NEB_COMPLETION_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": NEB_RESULT_SCHEMA_VERSION,
                "workflow_id": spec.workflow_id,
                "initial_structure_id": spec.initial_structure_id,
                "final_structure_id": spec.final_structure_id,
                "task_name": spec.task_name,
                "converged": converged,
                "image_energies_eV": energies,
                "forward_barrier_eV": outcome.forward_barrier_eV,
                "reverse_barrier_eV": outcome.reverse_barrier_eV,
                "preclimb_steps": preclimb_used,
                "climbing_steps": climbing_used,
                "diagnostics": outcome.diagnostics,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return outcome


def has_completed_neb(directory: Path) -> bool:
    return (directory / NEB_COMPLETION_FILENAME).is_file()
