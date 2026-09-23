from __future__ import annotations

import math

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms, FixCartesian

from presage.calc.engine import run_calculation
from presage.calc.spec import CalculationSpec
from presage.structures.model import portable_from_ase

from .calc_helpers import FailingCalculator, FakeHarmonicCalculator


def _structure_id(atoms) -> str:
    return portable_from_ase(atoms).structure_id


def test_successful_single_point_records_energy_and_full_forces():
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.rattle(stdev=0.02, seed=3)
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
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
    result = outcome.result

    assert result.status == "success"
    assert result.converged is None
    assert result.energy_eV is not None
    assert result.forces_eV_per_A is not None
    assert len(result.forces_eV_per_A) == len(atoms)
    assert all(len(row) == 3 for row in result.forces_eV_per_A)

    forces = np.array(result.forces_eV_per_A)
    expected_max = float(np.max(np.linalg.norm(forces, axis=1)))
    assert math.isclose(result.max_force_eV_per_A, expected_max, rel_tol=1e-9)


def test_stress_is_6_component_voigt_when_available():
    atoms = bulk("Cu", "fcc")
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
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
    stress = outcome.result.stress_voigt_eV_per_A3
    assert stress is not None
    assert len(stress) == 6


def test_fixed_cell_relaxation_converges_and_honors_fixatoms():
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.rattle(stdev=0.05, seed=7)
    atoms.set_constraint(FixAtoms(indices=[0]))
    original_position_0 = atoms.positions[0].copy()
    original_cell = atoms.cell.array.copy()

    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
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
    result = outcome.result

    assert result.status == "success"
    assert result.converged is True
    assert outcome.final_atoms is not None
    assert np.allclose(outcome.final_atoms.positions[0], original_position_0)
    assert np.allclose(outcome.final_atoms.cell.array, original_cell)
    assert result.final_structure_id is not None
    assert outcome.trajectory is not None
    assert len(outcome.trajectory) >= 2


def test_relaxation_honors_and_snapshots_fixcartesian():
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.rattle(stdev=0.05, seed=17)
    z0 = float(atoms.positions[0, 2])
    atoms.set_constraint(
        [
            FixAtoms(indices=[1]),
            FixCartesian([0], mask=[False, False, True]),
        ]
    )

    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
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

    assert outcome.result.status == "success"
    assert outcome.final_atoms is not None
    assert np.isclose(outcome.final_atoms.positions[0, 2], z0)
    assert outcome.trajectory is not None
    for frame in outcome.trajectory:
        carts = [c for c in frame.constraints if isinstance(c, FixCartesian)]
        assert len(carts) == 1
        assert list(carts[0].get_indices()) == [0]
        assert list(carts[0].mask) == [False, False, True]


def test_cell_relaxation_changes_cell_and_is_reported():
    # EMT (a standard, lightweight ASE calculator) has a physically
    # meaningful volume dependence, unlike the purely position-harmonic
    # fake calculator, so cell relaxation is a well-posed problem here.
    atoms = bulk("Cu", "fcc")
    atoms.set_cell(atoms.cell * 1.2, scale_atoms=True)
    original_cell = atoms.cell.array.copy()

    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="relax_cell",
        inference_settings="batch",
        optimizer="LBFGS",
        fmax_eV_per_A=1e-3,
        max_steps=200,
    )

    outcome = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=EMT(),
        requested_device="cpu",
        resolved_device="cpu",
    )

    assert outcome.result.status == "success"
    assert not np.allclose(outcome.final_atoms.cell.array, original_cell)


def test_not_converged_when_max_steps_too_small():
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.rattle(stdev=0.2, seed=11)

    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="relax_positions",
        inference_settings="batch",
        optimizer="LBFGS",
        fmax_eV_per_A=1e-8,
        max_steps=1,
    )

    outcome = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(),
        requested_device="cpu",
        resolved_device="cpu",
    )

    assert outcome.result.status == "not_converged"
    assert outcome.result.converged is False
    assert outcome.result.optimizer_steps == 1


def test_failed_calculator_produces_failed_result_not_exception():
    atoms = bulk("Cu", "fcc")
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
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

    assert outcome.result.status == "failed"
    assert outcome.result.error_type == "RuntimeError"
    assert outcome.result.energy_eV is None
    assert outcome.result.forces_eV_per_A is None
    assert outcome.final_atoms is None
    assert outcome.trajectory is None


def test_one_failed_calculation_does_not_affect_a_subsequent_one():
    atoms = bulk("Cu", "fcc")
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="single_point",
        inference_settings="batch",
    )

    failed = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=FailingCalculator(),
        requested_device="cpu",
        resolved_device="cpu",
    )
    ok = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(),
        requested_device="cpu",
        resolved_device="cpu",
    )

    assert failed.result.status == "failed"
    assert ok.result.status == "success"


def test_matching_spec_and_atoms_run_successfully():
    atoms = bulk("Cu", "fcc")
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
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
    assert outcome.result.status == "success"


def test_mismatched_spec_structure_id_is_rejected_before_calculator_runs():
    from presage.errors import CalculationIntegrityError

    atoms = bulk("Cu", "fcc")
    other_atoms = bulk("Ni", "fcc")
    spec = CalculationSpec(
        structure_id=_structure_id(other_atoms),  # deliberately wrong
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="single_point",
        inference_settings="batch",
    )

    class _ExplodingCalculator(FakeHarmonicCalculator):
        def calculate(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise AssertionError(
                "calculator must never be invoked on a structure/spec mismatch"
            )

    with pytest.raises(CalculationIntegrityError):
        run_calculation(
            atoms=atoms,
            spec=spec,
            calculator=_ExplodingCalculator(),
            requested_device="cpu",
            resolved_device="cpu",
        )


# --- Cooperative interruption (`should_stop`) ------------------------------


def test_calling_without_should_stop_is_unaffected():
    """Every existing caller omits `should_stop`; behavior must be
    byte-for-byte identical to before the parameter existed."""
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.rattle(stdev=0.05, seed=7)
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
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
    assert outcome.result.status == "success"
    assert outcome.result.converged is True


def test_should_stop_returning_false_never_interrupts():
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.rattle(stdev=0.05, seed=7)
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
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
        should_stop=lambda: False,
    )
    assert outcome.result.status == "success"


def test_a_relaxation_stopped_mid_run_raises_calculation_interrupted():
    from presage.calc.engine import CalculationInterrupted

    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.rattle(stdev=0.05, seed=7)
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="relax_positions",
        inference_settings="batch",
        optimizer="LBFGS",
        fmax_eV_per_A=1e-9,  # never converges in a handful of steps
        max_steps=200,
    )
    calls = {"n": 0}

    def should_stop() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2  # let at least one optimizer step complete

    with pytest.raises(CalculationInterrupted):
        run_calculation(
            atoms=atoms,
            spec=spec,
            calculator=FakeHarmonicCalculator(),
            requested_device="cpu",
            resolved_device="cpu",
            should_stop=should_stop,
        )


def test_a_single_point_stopped_before_it_starts_raises_calculation_interrupted():
    from presage.calc.engine import CalculationInterrupted

    atoms = bulk("Cu", "fcc")
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="single_point",
        inference_settings="batch",
    )

    class _ExplodingCalculator(FakeHarmonicCalculator):
        def calculate(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise AssertionError(
                "a stop requested before evaluation must prevent it entirely"
            )

    with pytest.raises(CalculationInterrupted):
        run_calculation(
            atoms=atoms,
            spec=spec,
            calculator=_ExplodingCalculator(),
            requested_device="cpu",
            resolved_device="cpu",
            should_stop=lambda: True,
        )


def test_calculation_interrupted_is_never_folded_into_a_failed_result():
    """The generic exception handler must not swallow an interruption into
    a misleading status="failed" result."""
    from presage.calc.engine import CalculationInterrupted

    atoms = bulk("Cu", "fcc")
    spec = CalculationSpec(
        structure_id=_structure_id(atoms),
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="single_point",
        inference_settings="batch",
    )
    try:
        run_calculation(
            atoms=atoms,
            spec=spec,
            calculator=FakeHarmonicCalculator(),
            requested_device="cpu",
            resolved_device="cpu",
            should_stop=lambda: True,
        )
    except CalculationInterrupted:
        pass
    else:
        pytest.fail("expected CalculationInterrupted, got a normal return")
