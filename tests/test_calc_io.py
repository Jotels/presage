from __future__ import annotations

import pytest
from ase.build import bulk
from ase.constraints import FixAtoms

from presage.calc.engine import run_calculation
from presage.calc.io import (
    assert_safe_output_root,
    has_completed_result,
    read_result,
    read_spec,
    read_structure,
    write_calculation_outputs,
)
from presage.calc.spec import CalculationSpec
from presage.errors import CalculationAlreadyExistsError, UnsafeOutputRootError
from presage.structures.model import portable_from_ase, portable_to_ase

from .calc_helpers import FailingCalculator, FakeHarmonicCalculator


def _single_point_outcome(atoms):
    structure = portable_from_ase(atoms)
    spec = CalculationSpec(
        structure_id=structure.structure_id,
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="single_point",
        inference_settings="batch",
    )
    outcome = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(),
        requested_device="cpu",
        resolved_device="cpu",
    )
    return structure, spec, outcome


def test_output_files_are_written_and_reconstruct_the_structure(tmp_path):
    atoms = bulk("Cu", "fcc")
    structure, spec, outcome = _single_point_outcome(atoms)

    out_dir = write_calculation_outputs(
        output_root=tmp_path,
        spec=spec,
        input_atoms_structure=structure,
        outcome=outcome,
    )

    assert out_dir == tmp_path / spec.calculation_id
    for name in ("spec.json", "input_structure.json", "input.extxyz", "result.json"):
        assert (out_dir / name).is_file()
    assert (out_dir / "final_structure.json").is_file()
    assert (out_dir / "final.extxyz").is_file()

    loaded_spec = read_spec(out_dir)
    loaded_result = read_result(out_dir)
    loaded_structure = read_structure(out_dir / "final_structure.json")

    assert loaded_spec.calculation_id == spec.calculation_id
    assert loaded_result.status == "success"
    reconstructed = portable_to_ase(loaded_structure)
    assert (
        portable_from_ase(reconstructed).structure_id == loaded_structure.structure_id
    )


def test_completed_output_is_not_silently_overwritten(tmp_path):
    atoms = bulk("Cu", "fcc")
    structure, spec, outcome = _single_point_outcome(atoms)

    write_calculation_outputs(
        output_root=tmp_path,
        spec=spec,
        input_atoms_structure=structure,
        outcome=outcome,
    )
    assert has_completed_result(tmp_path / spec.calculation_id)

    with pytest.raises(CalculationAlreadyExistsError):
        write_calculation_outputs(
            output_root=tmp_path,
            spec=spec,
            input_atoms_structure=structure,
            outcome=outcome,
        )


def test_force_replaces_existing_output(tmp_path):
    atoms = bulk("Cu", "fcc")
    structure, spec, outcome = _single_point_outcome(atoms)

    write_calculation_outputs(
        output_root=tmp_path,
        spec=spec,
        input_atoms_structure=structure,
        outcome=outcome,
    )
    out_dir = write_calculation_outputs(
        output_root=tmp_path,
        spec=spec,
        input_atoms_structure=structure,
        outcome=outcome,
        force=True,
    )
    assert out_dir.is_dir()


def test_failed_result_is_still_written(tmp_path):
    atoms = bulk("Cu", "fcc")
    structure = portable_from_ase(atoms)
    spec = CalculationSpec(
        structure_id=structure.structure_id,
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="single_point",
        inference_settings="batch",
    )
    outcome = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=FailingCalculator(),
        requested_device="cpu",
        resolved_device="cpu",
    )

    out_dir = write_calculation_outputs(
        output_root=tmp_path,
        spec=spec,
        input_atoms_structure=structure,
        outcome=outcome,
    )
    result = read_result(out_dir)
    assert result.status == "failed"
    assert not (out_dir / "final_structure.json").exists()


def test_trajectory_is_produced_for_relaxation(tmp_path):
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.rattle(stdev=0.05, seed=5)
    atoms.set_constraint(FixAtoms(indices=[0]))
    structure = portable_from_ase(atoms)
    spec = CalculationSpec(
        structure_id=structure.structure_id,
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="relax_positions",
        inference_settings="batch",
        optimizer="LBFGS",
        fmax_eV_per_A=1e-3,
        max_steps=200,
    )
    outcome = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(),
        requested_device="cpu",
        resolved_device="cpu",
    )

    out_dir = write_calculation_outputs(
        output_root=tmp_path,
        spec=spec,
        input_atoms_structure=structure,
        outcome=outcome,
    )
    assert (out_dir / "trajectory.extxyz").is_file()


def test_refuses_to_write_under_catbot_legacy_data(tmp_path):
    protected = tmp_path / "catbot_legacy_data" / "uma_output"
    with pytest.raises(UnsafeOutputRootError):
        assert_safe_output_root(protected)
