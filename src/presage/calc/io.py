"""Filesystem serialization for calculations.

Output directory contract:

    <output_root>/<calculation_id>/
        spec.json
        input_structure.json
        input.extxyz
        final_structure.json   # present when a final structure exists
        final.extxyz           # present when a final structure exists
        trajectory.extxyz      # relaxations only
        result.json             # written LAST -- see below

`spec.json` / `input_structure.json` / `result.json` / `final_structure.json`
are the authoritative, typed records. The `.extxyz` files are a portable,
human-readable convenience -- never the sole source of truth.

COMPLETION MARKER: `result.json` is written last, after every other file.
A directory that exists but has no `result.json` is therefore, by
definition, an incomplete/partial write (crashed, killed, or interrupted
mid-run) and is always safe to clear and retry. `has_completed_result`
is exactly this check.

RESUME/FORCE SAFETY: if a calculation directory already has a completed
result, `write_calculation_outputs` refuses to touch it unless
`force=True`. When proceeding (either because the directory is genuinely
incomplete, or because the caller explicitly forced a replacement), any
pre-existing directory content is removed in full before writing begins,
so a forced re-run can never leave stale artifacts (e.g. a previous
successful relaxation's `final_structure.json` / `trajectory.extxyz`)
sitting next to a new, unrelated result.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ase.io import write as ase_write

from presage.calc.engine import ExecutionOutcome
from presage.calc.result import CalculationResult
from presage.calc.spec import CalculationSpec
from presage.errors import (
    CalculationAlreadyExistsError,
    CalculationIntegrityError,
    UnsafeOutputRootError,
)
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
    """`result.json` is the completion marker (see module docstring): its
    presence, and only its presence, means a previous write reached the
    end of `write_calculation_outputs` successfully."""
    return (calc_dir / "result.json").is_file()


def _check_cross_object_integrity(
    *,
    spec: CalculationSpec,
    input_atoms_structure: PortableStructure,
    outcome: ExecutionOutcome,
) -> None:
    """Verify that `spec`, `input_atoms_structure`, and `outcome.result`
    all actually describe the same calculation before anything is written.
    Raises `CalculationIntegrityError` on any mismatch; writes nothing."""
    result = outcome.result

    if spec.structure_id != input_atoms_structure.structure_id:
        raise CalculationIntegrityError(
            "spec.structure_id does not match input_atoms_structure."
            f"structure_id: {spec.structure_id!r} != "
            f"{input_atoms_structure.structure_id!r}."
        )
    if spec.structure_id != result.input_structure_id:
        raise CalculationIntegrityError(
            "spec.structure_id does not match "
            f"outcome.result.input_structure_id: {spec.structure_id!r} != "
            f"{result.input_structure_id!r}."
        )
    if spec.calculation_id != result.calculation_id:
        raise CalculationIntegrityError(
            "spec.calculation_id does not match outcome.result."
            f"calculation_id: {spec.calculation_id!r} != "
            f"{result.calculation_id!r}."
        )
    if result.final_structure_id is not None and outcome.final_atoms is not None:
        recomputed_final_id = portable_from_ase(outcome.final_atoms).structure_id
        if recomputed_final_id != result.final_structure_id:
            raise CalculationIntegrityError(
                "outcome.result.final_structure_id does not match the "
                "structure ID recomputed from outcome.final_atoms: "
                f"{result.final_structure_id!r} != {recomputed_final_id!r}."
            )


def write_calculation_outputs(
    *,
    output_root: Path,
    spec: CalculationSpec,
    input_atoms_structure: PortableStructure,
    outcome: ExecutionOutcome,
    force: bool = False,
) -> Path:
    """Write the full output-directory contract for one calculation.

    Raises `CalculationIntegrityError` (without writing anything) if
    `spec`, `input_atoms_structure`, and `outcome.result` do not all agree
    on structure/calculation identity.
    Raises `CalculationAlreadyExistsError` if a completed result already
    exists for this calculation ID and `force` is not set.
    Raises `UnsafeOutputRootError` if `output_root` resolves into the
    read-only legacy data tree.
    """
    _check_cross_object_integrity(
        spec=spec, input_atoms_structure=input_atoms_structure, outcome=outcome
    )
    assert_safe_output_root(output_root)
    calc_id = spec.calculation_id
    out_dir = calculation_dir(output_root, calc_id)

    if has_completed_result(out_dir) and not force:
        raise CalculationAlreadyExistsError(
            f"A completed result already exists for calculation_id="
            f"{calc_id!r} at {out_dir}. Pass force=True to replace it."
        )

    # Whether we're forcing a replacement of a completed result, or
    # retrying an incomplete/partial directory, start from a clean slate
    # so no artifact from a previous run can survive alongside the new
    # one (e.g. a stale final_structure.json/trajectory.extxyz from an
    # earlier successful relaxation next to a new failed result).
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    (out_dir / "spec.json").write_text(spec.model_dump_json(indent=2))
    (out_dir / "input_structure.json").write_text(
        input_atoms_structure.model_dump_json(indent=2)
    )
    ase_write(out_dir / "input.extxyz", portable_to_ase(input_atoms_structure))

    if outcome.final_atoms is not None:
        final_structure = portable_from_ase(outcome.final_atoms)
        (out_dir / "final_structure.json").write_text(
            final_structure.model_dump_json(indent=2)
        )
        ase_write(out_dir / "final.extxyz", outcome.final_atoms)

    if outcome.trajectory:
        ase_write(out_dir / "trajectory.extxyz", outcome.trajectory)

    # Completion marker: written last, and only after everything else
    # succeeded. See module docstring.
    (out_dir / "result.json").write_text(outcome.result.model_dump_json(indent=2))

    return out_dir


def read_result(calc_dir: Path) -> CalculationResult:
    return CalculationResult.model_validate_json((calc_dir / "result.json").read_text())


def read_spec(calc_dir: Path) -> CalculationSpec:
    return CalculationSpec.model_validate_json((calc_dir / "spec.json").read_text())


def read_structure(path: Path) -> PortableStructure:
    return PortableStructure.model_validate_json(path.read_text())
