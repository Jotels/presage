"""`presage uma ...` subcommands: check, single-point, relax, smoke.

Real UMA model loading always goes through `presage.uma.provider.get_provider`,
imported into this module's namespace so tests can monkeypatch
`presage.uma.cli.get_provider` to inject a fake provider/calculator instead
of downloading and running the real gated model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import ase
import typer
from ase import Atoms
from ase.io import read as ase_read

from presage.calc.engine import ExecutionOutcome, run_calculation
from presage.calc.io import write_calculation_outputs
from presage.calc.spec import CalculationMode, CalculationSpec, InferenceSettingName
from presage.config import PresageConfig, load_config
from presage.errors import CalculationAlreadyExistsError, UnsafeOutputRootError
from presage.structures.model import portable_from_ase
from presage.uma.provider import DeviceRequest, get_provider
from presage.uma.smoke import bcc_molybdenum, fcc_nickel, perturbed_fcc_nickel

uma_app = typer.Typer(
    name="uma", help="Local UMA execution: checks, single points, relaxations."
)

_MODE_MAP: dict[str, CalculationMode] = {
    "positions": "relax_positions",
    "cell": "relax_cell",
}


def _resolve_settings(
    config: Path | None,
    *,
    checkpoint: str | None,
    task: str | None,
    device: str,
    inference_settings: str | None,
) -> tuple[PresageConfig, str, str, str]:
    cfg = load_config(config)
    resolved_checkpoint = checkpoint or cfg.uma.checkpoint
    resolved_task = task or cfg.uma.bulk_task
    resolved_inference = inference_settings or cfg.uma.inference_settings
    return cfg, resolved_checkpoint, resolved_task, resolved_inference


def _run_and_write(
    *,
    atoms: Atoms,
    checkpoint: str,
    task_name: str,
    calculation_mode: CalculationMode,
    inference_settings: InferenceSettingName,
    device: DeviceRequest,
    output: Path,
    force: bool,
    optimizer: str | None = None,
    fmax_eV_per_A: float | None = None,
    max_steps: int | None = None,
) -> tuple[CalculationSpec, ExecutionOutcome, Path]:
    structure = portable_from_ase(atoms)
    spec = CalculationSpec(
        structure_id=structure.structure_id,
        checkpoint=checkpoint,
        task_name=task_name,
        calculation_mode=calculation_mode,
        inference_settings=inference_settings,
        optimizer=optimizer,  # type: ignore[arg-type]
        fmax_eV_per_A=fmax_eV_per_A,
        max_steps=max_steps,
    )
    calculator, resolved_device = get_provider(checkpoint).get_calculator(
        task_name=task_name, device=device, inference_settings=inference_settings
    )
    outcome = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=calculator,
        requested_device=device,
        resolved_device=resolved_device,
    )
    try:
        out_dir = write_calculation_outputs(
            output_root=output,
            spec=spec,
            input_atoms_structure=structure,
            outcome=outcome,
            force=force,
        )
    except (CalculationAlreadyExistsError, UnsafeOutputRootError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    return spec, outcome, out_dir


def _print_result_summary(
    spec: CalculationSpec, outcome: ExecutionOutcome, out_dir: Path
) -> None:
    result = outcome.result
    typer.echo(f"calculation_id: {result.calculation_id}")
    typer.echo(f"status: {result.status}")
    if result.status == "failed":
        typer.echo(f"error: {result.error_type}: {result.error_message}")
    else:
        typer.echo(f"energy_eV: {result.energy_eV}")
        typer.echo(f"max_force_eV_per_A: {result.max_force_eV_per_A}")
        typer.echo(f"stress_returned: {result.stress_voigt_eV_per_A3 is not None}")
        if result.converged is not None:
            typer.echo(f"converged: {result.converged}")
    typer.echo(f"output: {out_dir}")


@uma_app.command("check")
def check(
    device: Annotated[str, typer.Option(help="cpu, cuda, or auto.")] = "cpu",
    checkpoint: Annotated[str | None, typer.Option(help="Override checkpoint.")] = None,
    task: Annotated[
        str | None, typer.Option(help="Task to load a calculator for.")
    ] = None,
    inference_settings: Annotated[str | None, typer.Option()] = None,
    config: Annotated[Path | None, typer.Option("--config")] = None,
) -> None:
    """Resolve config/device, load the UMA predictor, and build a
    calculator, reporting success and non-secret environment info."""
    _cfg, resolved_checkpoint, resolved_task, resolved_inference = _resolve_settings(
        config,
        checkpoint=checkpoint,
        task=task,
        device=device,
        inference_settings=inference_settings,
    )
    try:
        _calculator, resolved_device = get_provider(resolved_checkpoint).get_calculator(
            task_name=resolved_task,
            device=device,  # type: ignore[arg-type]
            inference_settings=resolved_inference,
        )
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"UMA check failed: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("UMA check: OK")
    typer.echo(f"checkpoint: {resolved_checkpoint}")
    typer.echo(f"task: {resolved_task}")
    typer.echo(f"inference_settings: {resolved_inference}")
    typer.echo(f"requested_device: {device}")
    typer.echo(f"resolved_device: {resolved_device}")
    typer.echo(f"ase_version: {ase.__version__}")


@uma_app.command("single-point")
def single_point(
    input_file: Annotated[Path, typer.Argument(help="Structure file readable by ASE.")],
    task: Annotated[str | None, typer.Option()] = None,
    device: Annotated[str, typer.Option()] = "cpu",
    output: Annotated[Path, typer.Option("--output")] = Path("data/uma/single_point"),
    checkpoint: Annotated[str | None, typer.Option()] = None,
    inference_settings: Annotated[str | None, typer.Option()] = None,
    force: Annotated[bool, typer.Option("--force")] = False,
    config: Annotated[Path | None, typer.Option("--config")] = None,
) -> None:
    """Run a single-point UMA calculation (energy, forces, stress)."""
    _cfg, resolved_checkpoint, resolved_task, resolved_inference = _resolve_settings(
        config,
        checkpoint=checkpoint,
        task=task,
        device=device,
        inference_settings=inference_settings,
    )
    atoms = ase_read(input_file)
    assert isinstance(atoms, Atoms)
    spec, outcome, out_dir = _run_and_write(
        atoms=atoms,
        checkpoint=resolved_checkpoint,
        task_name=resolved_task,
        calculation_mode="single_point",
        inference_settings=resolved_inference,  # type: ignore[arg-type]
        device=device,  # type: ignore[arg-type]
        output=output,
        force=force,
    )
    _print_result_summary(spec, outcome, out_dir)


@uma_app.command("relax")
def relax(
    input_file: Annotated[Path, typer.Argument(help="Structure file readable by ASE.")],
    task: Annotated[str | None, typer.Option()] = None,
    mode: Annotated[str, typer.Option(help="positions or cell.")] = "positions",
    device: Annotated[str, typer.Option()] = "cpu",
    output: Annotated[Path, typer.Option("--output")] = Path("data/uma/relax"),
    checkpoint: Annotated[str | None, typer.Option()] = None,
    inference_settings: Annotated[str | None, typer.Option()] = None,
    fmax: Annotated[float | None, typer.Option("--fmax")] = None,
    max_steps: Annotated[int | None, typer.Option("--max-steps")] = None,
    force: Annotated[bool, typer.Option("--force")] = False,
    config: Annotated[Path | None, typer.Option("--config")] = None,
) -> None:
    """Run a UMA structure relaxation (fixed cell or cell+positions)."""
    if mode not in _MODE_MAP:
        typer.echo(
            f"Invalid --mode {mode!r}; expected one of {list(_MODE_MAP)}", err=True
        )
        raise typer.Exit(code=1)

    cfg, resolved_checkpoint, resolved_task, resolved_inference = _resolve_settings(
        config,
        checkpoint=checkpoint,
        task=task,
        device=device,
        inference_settings=inference_settings,
    )
    atoms = ase_read(input_file)
    assert isinstance(atoms, Atoms)
    spec, outcome, out_dir = _run_and_write(
        atoms=atoms,
        checkpoint=resolved_checkpoint,
        task_name=resolved_task,
        calculation_mode=_MODE_MAP[mode],
        inference_settings=resolved_inference,  # type: ignore[arg-type]
        device=device,  # type: ignore[arg-type]
        output=output,
        force=force,
        optimizer=cfg.uma.relaxation.optimizer,
        fmax_eV_per_A=fmax if fmax is not None else cfg.uma.relaxation.fmax_eV_per_A,
        max_steps=max_steps if max_steps is not None else cfg.uma.relaxation.max_steps,
    )
    _print_result_summary(spec, outcome, out_dir)


@uma_app.command("smoke")
def smoke(
    device: Annotated[str, typer.Option()] = "cpu",
    output: Annotated[Path, typer.Option("--output")] = Path("data/smoke/uma"),
    checkpoint: Annotated[str | None, typer.Option()] = None,
    task: Annotated[str | None, typer.Option()] = None,
    inference_settings: Annotated[str | None, typer.Option()] = None,
    with_relax: Annotated[bool, typer.Option("--with-relax")] = False,
    max_steps: Annotated[int, typer.Option("--max-steps")] = 3,
    force: Annotated[bool, typer.Option("--force")] = False,
    config: Annotated[Path | None, typer.Option("--config")] = None,
) -> None:
    """Deterministic built-in smoke test: OMat single points on tiny fcc Ni
    / bcc Mo cells, optionally plus a tiny (not-necessarily-converged)
    cell relaxation smoke test."""
    cfg, resolved_checkpoint, resolved_task, resolved_inference = _resolve_settings(
        config,
        checkpoint=checkpoint,
        task=task,
        device=device,
        inference_settings=inference_settings,
    )

    for name, atoms in [("fcc-Ni", fcc_nickel()), ("bcc-Mo", bcc_molybdenum())]:
        spec, outcome, out_dir = _run_and_write(
            atoms=atoms,
            checkpoint=resolved_checkpoint,
            task_name=resolved_task,
            calculation_mode="single_point",
            inference_settings=resolved_inference,  # type: ignore[arg-type]
            device=device,  # type: ignore[arg-type]
            output=output,
            force=force,
        )
        typer.echo(f"--- {name} ({atoms.get_chemical_formula()}) ---")
        typer.echo(f"structure_id: {spec.structure_id}")
        _print_result_summary(spec, outcome, out_dir)

    if with_relax:
        atoms = perturbed_fcc_nickel()
        spec, outcome, out_dir = _run_and_write(
            atoms=atoms,
            checkpoint=resolved_checkpoint,
            task_name=resolved_task,
            calculation_mode="relax_cell",
            inference_settings=resolved_inference,  # type: ignore[arg-type]
            device=device,  # type: ignore[arg-type]
            output=output,
            force=force,
            optimizer=cfg.uma.relaxation.optimizer,
            fmax_eV_per_A=cfg.uma.relaxation.fmax_eV_per_A,
            max_steps=max_steps,
        )
        typer.echo("--- perturbed fcc-Ni cell relaxation smoke test ---")
        typer.echo(f"structure_id: {spec.structure_id}")
        typer.echo(
            f"max_steps_requested: {max_steps} "
            "(a not_converged result is expected/acceptable)"
        )
        _print_result_summary(spec, outcome, out_dir)
