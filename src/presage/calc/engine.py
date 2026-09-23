"""Calculation execution engine.

Contains no CatBot-specific or otherwise domain-specific scientific logic:
it runs a `CalculationSpec` against an injected ASE `Calculator` and an ASE
`Atoms` object, producing a typed `CalculationResult` plus the final
structure and (for relaxations) a trajectory of intermediate structures.

The calculator is dependency-injected so unit tests never need the real
UMA/FAIRChem model: any ASE `Calculator` (a lightweight built-in one, or a
small fake) works here identically to `FAIRChemCalculator`.
"""

from __future__ import annotations

import platform
import socket
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata

import ase
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError
from ase.constraints import FixAtoms, FixCartesian
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE, LBFGS

from presage.calc.result import CalculationResult, CalculationStatus
from presage.calc.spec import CalculationSpec
from presage.errors import CalculationIntegrityError
from presage.structures.model import portable_from_ase

_OPTIMIZER_CLASSES = {"LBFGS": LBFGS, "FIRE": FIRE}


class CalculationInterrupted(RuntimeError):
    """A genuine termination signal (Slurm preemption), not a scientific
    failure -- `run_calculation` re-raises this rather than folding it into
    a `status="failed"` result.

    NO optimizer state is preserved: PRESAGE does not serialize FIRE/LBFGS
    internal state or claim step-level resume for ordinary calculations.
    The caller writes no completion marker, so the next run of this
    calculation restarts from its ORIGINAL INPUT structure -- the same
    restart-from-input contract PRESAGE has always documented for ordinary
    relaxations, now reachable safely mid-run instead of only between
    calculations.
    """


class _StopOptimization(Exception):
    """Internal: unwinds the ASE optimizer loop from an observer callback."""


@dataclass
class ExecutionOutcome:
    """Everything a single calculation run produced, for the caller (CLI or
    tests) to inspect or serialize."""

    result: CalculationResult
    final_atoms: Atoms | None
    trajectory: list[Atoms] | None


def _package_version(distribution_name: str) -> str:
    try:
        return importlib_metadata.version(distribution_name)
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


def _hostname() -> str | None:
    try:
        return socket.gethostname()
    except OSError:
        return None


def _stress_voigt(atoms: Atoms) -> list[float] | None:
    try:
        stress = atoms.get_stress(voigt=True)
    except PropertyNotImplementedError:
        return None
    return [float(v) for v in np.asarray(stress).ravel()]


def run_calculation(
    *,
    atoms: Atoms,
    spec: CalculationSpec,
    calculator: Calculator,
    requested_device: str,
    resolved_device: str,
    should_stop: Callable[[], bool] | None = None,
) -> ExecutionOutcome:
    """Execute `spec` against `atoms` using `calculator`.

    Never raises for scientific/execution failures: those are captured as
    `status="failed"` results so a single failed calculation cannot corrupt
    unrelated calculations or crash a batch driver.

    DOES raise `CalculationIntegrityError`, before touching the calculator
    or optimizer at all, if `spec.structure_id` does not match the actual
    structure ID of `atoms`. That mismatch means the caller is about to
    execute a calculation under an ID that does not describe the structure
    actually being run -- a provenance/programming integrity error, not a
    scientific model failure, so it is never downgraded into a misleading
    `status="failed"` result under the wrong `calculation_id`.

    DOES raise `CalculationInterrupted` when `should_stop` fires: a
    genuine termination signal, never conflated with a scientific failure,
    so the caller can leave no completion marker rather than record a
    misleading `status="failed"`. `should_stop` is optional and defaults
    to `None`, so every existing caller that omits it is unaffected --
    identical behavior to before this parameter existed.
    """
    started_at = datetime.now(UTC)
    input_structure = portable_from_ase(atoms)

    if input_structure.structure_id != spec.structure_id:
        raise CalculationIntegrityError(
            "CalculationSpec.structure_id does not match the actual "
            "structure being executed: "
            f"spec.structure_id={spec.structure_id!r} vs. "
            f"portable_from_ase(atoms).structure_id="
            f"{input_structure.structure_id!r}. Refusing to run a "
            "calculation under a calculation_id that does not describe "
            "the structure actually being calculated."
        )

    calculation_id = spec.calculation_id
    input_structure_id = input_structure.structure_id
    checkpoint = spec.checkpoint
    task_name = spec.task_name
    calculation_mode = spec.calculation_mode
    hostname = _hostname()
    python_version = platform.python_version()
    ase_version = ase.__version__
    fairchem_core_version = _package_version("fairchem-core")
    torch_version = _package_version("torch")
    numpy_version = _package_version("numpy")

    try:
        working_atoms = atoms.copy()
        working_atoms.calc = calculator
        # ase.Atoms.copy() does not carry over constraints assigned outside
        # __init__ in every ASE version; be explicit.
        if atoms.constraints and not working_atoms.constraints:
            working_atoms.set_constraint(
                [c.copy() if hasattr(c, "copy") else c for c in atoms.constraints]
            )

        final_atoms, converged, optimizer_steps, trajectory = _execute(
            working_atoms, spec, should_stop
        )

        energy = float(final_atoms.get_potential_energy())
        forces = final_atoms.get_forces()
        forces_list = [[float(c) for c in row] for row in np.asarray(forces)]
        max_force = float(np.max(np.linalg.norm(np.asarray(forces), axis=1)))
        stress = _stress_voigt(final_atoms)
        volume = float(final_atoms.get_volume()) if final_atoms.pbc.any() else None

        final_structure = portable_from_ase(final_atoms)
        status: CalculationStatus = (
            "success" if converged is None or converged else "not_converged"
        )

        completed_at = datetime.now(UTC)
        result = CalculationResult(
            calculation_id=calculation_id,
            input_structure_id=input_structure_id,
            final_structure_id=final_structure.structure_id,
            checkpoint=checkpoint,
            task_name=task_name,
            calculation_mode=calculation_mode,
            status=status,
            converged=converged,
            optimizer_steps=optimizer_steps,
            energy_eV=energy,
            forces_eV_per_A=forces_list,
            max_force_eV_per_A=max_force,
            stress_voigt_eV_per_A3=stress,
            volume_A3=volume,
            started_at=started_at,
            completed_at=completed_at,
            wall_time_s=(completed_at - started_at).total_seconds(),
            requested_device=requested_device,
            resolved_device=resolved_device,
            hostname=hostname,
            python_version=python_version,
            ase_version=ase_version,
            fairchem_core_version=fairchem_core_version,
            torch_version=torch_version,
            numpy_version=numpy_version,
        )
        return ExecutionOutcome(
            result=result, final_atoms=final_atoms, trajectory=trajectory
        )
    except CalculationInterrupted:
        # A termination signal, not a scientific failure: never folded into
        # a status="failed" result, which the generic handler below would
        # otherwise do.
        raise
    except Exception as exc:  # noqa: BLE001 - failures are first-class results
        completed_at = datetime.now(UTC)
        result = CalculationResult(
            calculation_id=calculation_id,
            input_structure_id=input_structure_id,
            checkpoint=checkpoint,
            task_name=task_name,
            calculation_mode=calculation_mode,
            status="failed",
            error_type=type(exc).__name__,
            error_message=str(exc),
            started_at=started_at,
            completed_at=completed_at,
            wall_time_s=(completed_at - started_at).total_seconds(),
            requested_device=requested_device,
            resolved_device=resolved_device,
            hostname=hostname,
            python_version=python_version,
            ase_version=ase_version,
            fairchem_core_version=fairchem_core_version,
            torch_version=torch_version,
            numpy_version=numpy_version,
        )
        return ExecutionOutcome(result=result, final_atoms=None, trajectory=None)


def _execute(
    atoms: Atoms,
    spec: CalculationSpec,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[Atoms, bool | None, int | None, list[Atoms] | None]:
    if spec.calculation_mode == "single_point":
        # A model evaluation already running is never forcibly interrupted
        # inside CUDA -- check before it starts, and again once it returns.
        if should_stop is not None and should_stop():
            raise CalculationInterrupted(
                "interrupted before the single-point model evaluation "
                "started; no result was computed"
            )
        # Trigger calculation so results are cached on `atoms.calc`.
        atoms.get_potential_energy()
        atoms.get_forces()
        if should_stop is not None and should_stop():
            raise CalculationInterrupted(
                "interrupted after the single-point model evaluation "
                "returned; the result was computed but not recorded"
            )
        return atoms, None, None, None

    assert spec.optimizer is not None
    assert spec.fmax_eV_per_A is not None
    assert spec.max_steps is not None

    optimizer_cls = _OPTIMIZER_CLASSES[spec.optimizer]
    target = (
        FrechetCellFilter(atoms) if spec.calculation_mode == "relax_cell" else atoms
    )

    trajectory: list[Atoms] = [_snapshot(atoms)]
    interrupted = False

    def _observe() -> None:
        nonlocal interrupted
        trajectory.append(_snapshot(atoms))
        if should_stop is not None and should_stop():
            interrupted = True
            raise _StopOptimization

    optimizer = optimizer_cls(target, logfile=None)
    optimizer.attach(_observe, interval=1)
    try:
        converged = bool(optimizer.run(fmax=spec.fmax_eV_per_A, steps=spec.max_steps))
    except _StopOptimization:
        converged = False  # unused: CalculationInterrupted is raised below
    if interrupted:
        # NO optimizer state is preserved (see `CalculationInterrupted`):
        # the next run of this calculation restarts from the ORIGINAL
        # INPUT structure, not from this partial geometry.
        raise CalculationInterrupted(
            f"interrupted after {int(optimizer.nsteps)} optimizer step(s); "
            "no optimizer state is preserved -- the next run restarts "
            "from the original input structure"
        )
    return atoms, converged, int(optimizer.nsteps), trajectory


def _snapshot(atoms: Atoms) -> Atoms:
    """A structure-only copy for the trajectory (no attached calculator).

    Preserve every constraint type that PRESAGE can serialize.  Trajectory
    frames are convenience artifacts, but silently dropping a z-only
    FixCartesian here would make them describe different physics from the
    authoritative final structure.
    """
    snap: Atoms = atoms.copy()
    constraints = []
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            constraints.append(FixAtoms(indices=constraint.get_indices()))
        elif isinstance(constraint, FixCartesian):
            constraints.append(
                FixCartesian(
                    constraint.get_indices(),
                    mask=np.asarray(constraint.mask, dtype=bool).tolist(),
                )
            )
    if constraints:
        snap.set_constraint(constraints)
    return snap
