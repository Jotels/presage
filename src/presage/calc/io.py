"""Filesystem serialization for calculations.

Output directory contract:

    <output_root>/<calculation_id>/
        spec.json
        input_structure.json
        input.extxyz
        result.json
        final_structure.json   # present when a final structure exists
        final.extxyz           # present when a final structure exists
        trajectory.extxyz      # relaxations only

`spec.json` / `input_structure.json` / `result.json` / `final_structure.json`
are the authoritative, typed records. The `.extxyz` files are a portable,
human-readable convenience -- never the sole source of truth.
"""

from __future__ import annotations

from pathlib import Path

from ase.io import write as ase_write

from presage.calc.engine import ExecutionOutcome
from presage.calc.result import CalculationResult
from presage.calc.spec import CalculationSpec
from presage.errors import CalculationAlreadyExistsError, UnsafeOutputRootError
from presage.structures.model import (
    PortableStructure,
    portable_from_ase,
    portable_to_ase,
)

# Paths that must never be written into. Resolved against the CWD at call
# time so this works regardless of where PRESAGE is invoked from.
_PROTECTED_DIR_NAMES = ("catbot_legacy_data",)


def assert_safe_output_root(output_root: Path) -> None:
    """Refuse to write anywhere inside the read-only legacy data tree."""
    resolved = output_root.resolve()
    for part in resolved.parts:
        if part in _PROTECTED_DIR_NAMES:
            raise UnsafeOutputRootError(
                f"Refusing to write calculation outputs under a protected "
                f"read-only directory: {resolved}"
            )


def calculation_dir(output_root: Path, calculation_id: str) -> Path:
    return output_root / calculation_id


def has_completed_result(calc_dir: Path) -> bool:
    return (calc_dir / "result.json").is_file()


def write_calculation_outputs(
    *,
    output_root: Path,
    spec: CalculationSpec,
    input_atoms_structure: PortableStructure,
    outcome: ExecutionOutcome,
    force: bool = False,
) -> Path:
    """Write the full output-directory contract for one calculation.

    Raises `CalculationAlreadyExistsError` if a completed result already
    exists for this calculation ID and `force` is not set.
    Raises `UnsafeOutputRootError` if `output_root` resolves into the
    read-only legacy data tree.
    """
    assert_safe_output_root(output_root)
    calc_id = spec.calculation_id
    out_dir = calculation_dir(output_root, calc_id)

    if has_completed_result(out_dir) and not force:
        raise CalculationAlreadyExistsError(
            f"A completed result already exists for calculation_id="
            f"{calc_id!r} at {out_dir}. Pass force=True to replace it."
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "spec.json").write_text(spec.model_dump_json(indent=2))
    (out_dir / "input_structure.json").write_text(
        input_atoms_structure.model_dump_json(indent=2)
    )
    ase_write(out_dir / "input.extxyz", portable_to_ase(input_atoms_structure))

    (out_dir / "result.json").write_text(outcome.result.model_dump_json(indent=2))

    if outcome.final_atoms is not None:
        final_structure = portable_from_ase(outcome.final_atoms)
        (out_dir / "final_structure.json").write_text(
            final_structure.model_dump_json(indent=2)
        )
        ase_write(out_dir / "final.extxyz", outcome.final_atoms)

    if outcome.trajectory:
        ase_write(out_dir / "trajectory.extxyz", outcome.trajectory)

    return out_dir


def read_result(calc_dir: Path) -> CalculationResult:
    return CalculationResult.model_validate_json((calc_dir / "result.json").read_text())


def read_spec(calc_dir: Path) -> CalculationSpec:
    return CalculationSpec.model_validate_json((calc_dir / "spec.json").read_text())


def read_structure(path: Path) -> PortableStructure:
    return PortableStructure.model_validate_json(path.read_text())
