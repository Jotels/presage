"""Melt/quench MD and gated NEB: determinism, checkpoints, resume, gates.

Uses a tiny deterministic fake calculator and a handful of MD steps. The
production 2500 K / 16 ps protocol and the production NEB are never run
here.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.constraints import FixAtoms

from presage.campaign import md as md_module
from presage.campaign import neb as neb_module
from presage.campaign.md import (
    CHECKPOINT_FILENAME,
    COMPLETION_FILENAME,
    MDCheckpointError,
    MDInterrupted,
    has_completed_md,
    initial_velocities,
    read_checkpoint,
    run_melt_quench,
    structural_diagnostics,
)
from presage.campaign.neb import NEBEndpointError, check_endpoints, run_neb
from presage.campaign.workflows import MeltQuenchSpec, NEBSpec
from presage.structures.model import portable_from_ase

from .calc_helpers import FakeHarmonicCalculator


def _atoms():
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True) * (2, 1, 1)
    atoms.set_pbc([True, True, True])
    return atoms


def _spec(atoms, **overrides):
    payload = dict(
        input_structure_id=portable_from_ase(atoms).structure_id,
        checkpoint="uma-s-1p2p1",
        task_name="omat",
        inference_settings="batch",
        timestep_fs=1.0,
        melt_temperature_K=2500.0,
        melt_steps=4,
        quench_start_K=2500.0,
        quench_end_K=300.0,
        quench_steps=4,
        hold_temperature_K=300.0,
        hold_steps=2,
        thermostat="Langevin",
        friction_per_fs=0.01,
        velocity_seed=12345,
        zero_center_of_mass_at_start=True,
        fix_center_of_mass_during_md=False,
        trajectory_stride_steps=2,
        checkpoint_interval_steps=2,
    )
    payload.update(overrides)
    return MeltQuenchSpec(**payload)


# --- MD determinism --------------------------------------------------------


def test_initial_velocities_are_deterministic_from_the_seed():
    atoms = _atoms()
    spec = _spec(atoms)
    first, _rng = initial_velocities(atoms, spec)
    second, _rng2 = initial_velocities(atoms, spec)
    np.testing.assert_allclose(first.get_velocities(), second.get_velocities())


def test_a_different_seed_gives_different_velocities():
    atoms = _atoms()
    first, _ = initial_velocities(atoms, _spec(atoms, velocity_seed=1))
    second, _ = initial_velocities(atoms, _spec(atoms, velocity_seed=2))
    assert not np.allclose(first.get_velocities(), second.get_velocities())


def test_centre_of_mass_is_zeroed_explicitly_at_start():
    """Explicit Stationary() instead of deprecated per-step fixcm."""
    atoms = _atoms()
    prepared, _ = initial_velocities(atoms, _spec(atoms))
    momentum = prepared.get_momenta().sum(axis=0)
    np.testing.assert_allclose(momentum, np.zeros(3), atol=1e-8)


def test_md_run_is_reproducible(tmp_path):
    atoms = _atoms()
    spec = _spec(atoms)

    def run(directory):
        return run_melt_quench(
            atoms=atoms,
            spec=spec,
            calculator=FakeHarmonicCalculator(k=0.5),
            directory=directory,
        )

    first = run(tmp_path / "a")
    second = run(tmp_path / "b")
    np.testing.assert_allclose(
        first.final_atoms.get_positions(), second.final_atoms.get_positions()
    )


# --- Checkpoint / completion semantics -------------------------------------


def test_completion_marker_is_written_only_when_the_md_finishes(tmp_path):
    atoms = _atoms()
    spec = _spec(atoms)
    directory = tmp_path / "md"

    partial = run_melt_quench(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=directory,
        max_steps_this_run=4,
    )
    assert not partial.completed
    assert not has_completed_md(directory)
    assert not (directory / COMPLETION_FILENAME).is_file()
    assert (directory / CHECKPOINT_FILENAME).is_file()

    finished = run_melt_quench(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=directory,
    )
    assert finished.completed
    assert has_completed_md(directory)


def test_md_resumes_from_its_checkpoint(tmp_path):
    atoms = _atoms()
    spec = _spec(atoms)

    whole = run_melt_quench(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=tmp_path / "whole",
    )
    resumed_dir = tmp_path / "resumed"
    run_melt_quench(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=resumed_dir,
        max_steps_this_run=4,
    )
    checkpoint = read_checkpoint(resumed_dir)
    assert checkpoint is not None
    assert checkpoint.step == 4
    assert checkpoint.phase in ("melt", "quench", "hold")
    assert checkpoint.rng_state["bit_generator"]

    resumed = run_melt_quench(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=resumed_dir,
    )
    assert resumed.completed
    # Resuming reproduces the uninterrupted trajectory bit-for-bit.
    np.testing.assert_allclose(
        whole.final_atoms.get_positions(),
        resumed.final_atoms.get_positions(),
        atol=1e-10,
    )


def test_checkpoint_serializes_everything_needed_to_continue(tmp_path):
    atoms = _atoms()
    spec = _spec(atoms)
    directory = tmp_path / "md"
    run_melt_quench(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=directory,
        max_steps_this_run=2,
    )
    payload = json.loads((directory / CHECKPOINT_FILENAME).read_text())
    for key in (
        "step",
        "phase",
        "target_temperature_K",
        "positions",
        "cell",
        "velocities",
        "rng_state",
        "workflow_id",
        "input_structure_id",
    ):
        assert key in payload


def test_a_checkpoint_from_another_protocol_fails_loudly(tmp_path):
    atoms = _atoms()
    directory = tmp_path / "md"
    run_melt_quench(
        atoms=atoms,
        spec=_spec(atoms),
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=directory,
        max_steps_this_run=2,
    )
    hotter = _spec(atoms, melt_temperature_K=3000.0)
    with pytest.raises(MDCheckpointError) as excinfo:
        run_melt_quench(
            atoms=atoms,
            spec=hotter,
            calculator=FakeHarmonicCalculator(k=0.5),
            directory=directory,
        )
    assert "different workflow" in str(excinfo.value)


def test_a_corrupt_checkpoint_fails_loudly_rather_than_silently_restarting(tmp_path):
    directory = tmp_path / "md"
    directory.mkdir(parents=True)
    (directory / CHECKPOINT_FILENAME).write_text("{not valid json")
    with pytest.raises(MDCheckpointError) as excinfo:
        read_checkpoint(directory)
    assert "Refusing to guess" in str(excinfo.value)


def test_md_refuses_to_run_under_the_wrong_structure_identity(tmp_path):
    atoms = _atoms()
    spec = _spec(atoms, input_structure_id="0" * 64)
    with pytest.raises(MDCheckpointError):
        run_melt_quench(
            atoms=atoms,
            spec=spec,
            calculator=FakeHarmonicCalculator(k=0.5),
            directory=tmp_path / "md",
        )


def test_a_termination_signal_checkpoints_and_leaves_no_completion_marker(tmp_path):
    atoms = _atoms()
    spec = _spec(atoms)
    directory = tmp_path / "md"

    calls = {"n": 0}

    def should_stop() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    with pytest.raises(MDInterrupted):
        run_melt_quench(
            atoms=atoms,
            spec=spec,
            calculator=FakeHarmonicCalculator(k=0.5),
            directory=directory,
            should_stop=should_stop,
        )
    assert (directory / CHECKPOINT_FILENAME).is_file()
    assert not has_completed_md(directory)


def test_md_diagnostics_are_cheap_and_physical():
    diagnostics = structural_diagnostics(_atoms())
    assert diagnostics["n_atoms"] == 8
    assert diagnostics["volume_per_atom_A3"] > 0
    assert diagnostics["density_g_cm3"] > 0
    assert diagnostics["min_periodic_distance_A"] > 0


def test_completion_record_never_claims_amorphous(tmp_path):
    atoms = _atoms()
    directory = tmp_path / "md"
    run_melt_quench(
        atoms=atoms,
        spec=_spec(atoms),
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=directory,
    )
    payload = json.loads((directory / COMPLETION_FILENAME).read_text())
    assert "amorphous" not in payload["label"]
    assert "never described as amorphous" in payload["note"]
    assert payload["label"] == "melt_quench_md_complete"


# --- NEB gating ------------------------------------------------------------


def _slab(symbol: str = "Ni"):
    atoms = fcc111(symbol, size=(2, 2, 3), a=3.52, vacuum=10.0, periodic=False)
    atoms.set_pbc([True, True, False])
    atoms.info = {}
    atoms.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    return atoms


def _neb_spec(initial, final, **overrides):
    payload = dict(
        initial_structure_id=portable_from_ase(initial).structure_id,
        final_structure_id=portable_from_ase(final).structure_id,
        checkpoint="uma-s-1p2p1",
        task_name="oc25",
        inference_settings="batch",
        n_images_total=3,
        interpolation="linear",
        spring_constant_eV_per_A2=0.1,
        optimizer="FIRE",
        preclimb_fmax_eV_per_A=0.5,
        preclimb_max_steps=2,
        climbing_enabled=True,
        climbing_fmax_eV_per_A=0.4,
        climbing_max_steps=2,
    )
    payload.update(overrides)
    return NEBSpec(**payload)


def _moved(atoms, delta=0.3):
    out = atoms.copy()
    positions = out.get_positions()
    positions[-1][0] += delta
    out.set_positions(positions)
    return out


def test_endpoint_gate_accepts_a_genuine_pair():
    initial = _slab()
    final = _moved(initial)
    assert check_endpoints(initial, final, _neb_spec(initial, final)) == []


def test_endpoint_gate_rejects_different_compositions():
    initial = _slab()
    final = _moved(initial)
    final.symbols[-1] = "Mo"
    problems = check_endpoints(initial, final, _neb_spec(initial, final))
    assert any("composition" in p for p in problems)


def test_endpoint_gate_rejects_different_cells():
    initial = _slab()
    final = _moved(initial)
    cell = final.get_cell().array.copy()
    cell[0][0] += 0.1
    final.set_cell(cell, scale_atoms=False)
    problems = check_endpoints(initial, final, _neb_spec(initial, final))
    assert any("cell" in p for p in problems)


def test_endpoint_gate_rejects_permuted_atom_ordering():
    initial = _slab()
    final = _moved(initial)
    final.symbols[0] = "Mo"
    final.symbols[-1] = "Mo"
    initial.symbols[-1] = "Mo"
    initial.symbols[1] = "Mo"
    problems = check_endpoints(initial, final, _neb_spec(initial, final))
    assert any("ORDERING" in p for p in problems)


def test_endpoint_gate_rejects_mismatched_fixed_atoms():
    initial = _slab()
    final = _moved(initial)
    final.set_constraint(FixAtoms(indices=[0, 1]))
    problems = check_endpoints(initial, final, _neb_spec(initial, final))
    assert any("fixed-atom" in p for p in problems)


def test_endpoint_gate_rejects_identical_endpoints():
    initial = _slab()
    problems = check_endpoints(initial, initial.copy(), _neb_spec(initial, initial))
    assert any("no path to find" in p for p in problems)


def test_neb_refuses_to_run_on_incompatible_endpoints(tmp_path):
    initial = _slab()
    final = _moved(initial)
    final.symbols[-1] = "Mo"
    with pytest.raises(NEBEndpointError):
        run_neb(
            initial=initial,
            final=final,
            spec=_neb_spec(initial, final),
            calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
            directory=tmp_path / "neb",
        )


def test_neb_produces_barrier_proxies_and_a_completion_record(tmp_path):
    initial = _slab()
    final = _moved(initial, delta=0.5)
    directory = tmp_path / "neb"
    outcome = run_neb(
        initial=initial,
        final=final,
        spec=_neb_spec(initial, final),
        calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
        directory=directory,
        max_steps_override=1,
    )
    assert len(outcome.image_energies_eV) == 3
    assert outcome.forward_barrier_eV is not None
    assert outcome.reverse_barrier_eV is not None
    assert neb_module.has_completed_neb(directory)

    payload = json.loads((directory / neb_module.NEB_COMPLETION_FILENAME).read_text())
    assert payload["task_name"] == "oc25"
    assert payload["diagnostics"]["barrier_kind"] == "oc25_electronic_energy_proxy"
    assert "activation free energy" in payload["diagnostics"]["barrier_note"]


def test_a_non_converged_neb_is_still_a_recorded_result(tmp_path):
    initial = _slab()
    final = _moved(initial, delta=1.5)
    directory = tmp_path / "neb"
    outcome = run_neb(
        initial=initial,
        final=final,
        spec=_neb_spec(
            initial,
            final,
            preclimb_fmax_eV_per_A=1e-9,
            climbing_fmax_eV_per_A=1e-9,
            preclimb_max_steps=1,
            climbing_max_steps=1,
        ),
        calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
        directory=directory,
        max_steps_override=1,
    )
    assert not outcome.converged
    assert outcome.failure_reason == "neb_not_converged"
    # Recorded, not discarded.
    assert neb_module.has_completed_neb(directory)


def test_neb_images_keep_the_endpoint_constraint(tmp_path):
    initial = _slab()
    final = _moved(initial)
    images = neb_module.build_band(
        initial=initial,
        final=final,
        spec=_neb_spec(initial, final),
        calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
    )
    for image in images:
        assert len(image.constraints) == 1
        assert sorted(image.constraints[0].get_indices()) == [0, 1, 2, 3]


def test_md_module_never_touches_a_global_rng(tmp_path):
    """Two runs separated by global RNG churn must be identical."""
    atoms = _atoms()
    spec = _spec(atoms)
    first = run_melt_quench(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=tmp_path / "a",
    )
    np.random.seed(999)
    np.random.random(1000)
    second = run_melt_quench(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(k=0.5),
        directory=tmp_path / "b",
    )
    np.testing.assert_allclose(
        first.final_atoms.get_positions(), second.final_atoms.get_positions()
    )
    assert md_module.MD_CHECKPOINT_SCHEMA_VERSION == 1


# --- NEB checkpoint / resume ----------------------------------------------


def test_neb_writes_a_checkpoint_as_it_goes(tmp_path):
    initial = _slab()
    final = _moved(initial, delta=0.5)
    directory = tmp_path / "neb"
    run_neb(
        initial=initial,
        final=final,
        spec=_neb_spec(initial, final),
        calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
        directory=directory,
        checkpoint_interval_steps=1,
    )
    checkpoint = neb_module.read_neb_checkpoint(directory)
    assert checkpoint is not None
    assert checkpoint.phase in ("preclimb", "climbing")
    assert len(checkpoint.image_positions) == 3
    assert checkpoint.atomic_numbers
    assert checkpoint.fixed_indices == [0, 1, 2, 3]


def test_an_interrupted_preclimb_checkpoints_and_leaves_no_completion_marker(
    tmp_path,
):
    initial = _slab()
    final = _moved(initial, delta=0.5)
    directory = tmp_path / "neb"
    calls = {"n": 0}

    def should_stop() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    with pytest.raises(neb_module.NEBInterrupted) as excinfo:
        run_neb(
            initial=initial,
            final=final,
            spec=_neb_spec(
                initial, final, preclimb_fmax_eV_per_A=1e-9, preclimb_max_steps=8
            ),
            calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
            directory=directory,
            should_stop=should_stop,
            checkpoint_interval_steps=1,
        )
    assert "preclimb" in str(excinfo.value)
    checkpoint = neb_module.read_neb_checkpoint(directory)
    assert checkpoint is not None
    assert checkpoint.phase == "preclimb"
    assert not neb_module.has_completed_neb(directory)


def test_an_interrupted_preclimb_resumes_from_its_geometries(tmp_path):
    initial = _slab()
    final = _moved(initial, delta=0.5)
    directory = tmp_path / "neb"
    spec = _neb_spec(
        initial,
        final,
        preclimb_fmax_eV_per_A=1e-9,
        preclimb_max_steps=6,
        climbing_fmax_eV_per_A=1e-9,
        climbing_max_steps=4,
    )
    calls = {"n": 0}

    with pytest.raises(neb_module.NEBInterrupted):
        run_neb(
            initial=initial,
            final=final,
            spec=spec,
            calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
            directory=directory,
            should_stop=lambda: (
                calls.__setitem__("n", calls["n"] + 1) or calls["n"] >= 2
            ),
            checkpoint_interval_steps=1,
        )
    interrupted = neb_module.read_neb_checkpoint(directory)
    assert 0 < interrupted.preclimb_steps < spec.preclimb_max_steps

    outcome = run_neb(
        initial=initial,
        final=final,
        spec=spec,
        calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
        directory=directory,
        checkpoint_interval_steps=1,
    )
    # It continued rather than starting the budget over.
    assert outcome.preclimb_steps >= interrupted.preclimb_steps
    assert outcome.preclimb_steps <= spec.preclimb_max_steps
    assert neb_module.has_completed_neb(directory)


def test_an_interrupted_climbing_phase_resumes_in_the_climbing_phase(tmp_path):
    initial = _slab()
    final = _moved(initial, delta=0.5)
    directory = tmp_path / "neb"
    spec = _neb_spec(
        initial,
        final,
        preclimb_fmax_eV_per_A=1e9,  # converges instantly -> straight to climbing
        preclimb_max_steps=2,
        climbing_fmax_eV_per_A=1e-9,
        climbing_max_steps=6,
    )
    calls = {"n": 0}

    def should_stop() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    with pytest.raises(neb_module.NEBInterrupted) as excinfo:
        run_neb(
            initial=initial,
            final=final,
            spec=spec,
            calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
            directory=directory,
            should_stop=should_stop,
            checkpoint_interval_steps=1,
        )
    assert "climbing" in str(excinfo.value)
    checkpoint = neb_module.read_neb_checkpoint(directory)
    assert checkpoint.phase == "climbing"
    assert not neb_module.has_completed_neb(directory)

    outcome = run_neb(
        initial=initial,
        final=final,
        spec=spec,
        calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
        directory=directory,
        checkpoint_interval_steps=1,
    )
    assert outcome.climbing_steps >= checkpoint.climbing_steps
    assert neb_module.has_completed_neb(directory)


def test_a_neb_checkpoint_from_another_workflow_fails_loudly(tmp_path):
    initial = _slab()
    final = _moved(initial, delta=0.5)
    directory = tmp_path / "neb"
    run_neb(
        initial=initial,
        final=final,
        spec=_neb_spec(initial, final),
        calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
        directory=directory,
        max_steps_override=1,
    )
    other = _neb_spec(initial, final, spring_constant_eV_per_A2=0.5)
    with pytest.raises(neb_module.NEBCheckpointError) as excinfo:
        run_neb(
            initial=initial,
            final=final,
            spec=other,
            calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
            directory=directory,
        )
    assert "different workflow" in str(excinfo.value)


def test_a_corrupt_neb_checkpoint_fails_loudly(tmp_path):
    directory = tmp_path / "neb"
    directory.mkdir(parents=True)
    (directory / neb_module.NEB_CHECKPOINT_FILENAME).write_text("{not json")
    with pytest.raises(neb_module.NEBCheckpointError) as excinfo:
        neb_module.read_neb_checkpoint(directory)
    assert "Refusing to guess" in str(excinfo.value)


def test_a_neb_checkpoint_for_different_atoms_is_rejected(tmp_path):
    initial = _slab()
    final = _moved(initial, delta=0.5)
    directory = tmp_path / "neb"
    spec = _neb_spec(initial, final)
    run_neb(
        initial=initial,
        final=final,
        spec=spec,
        calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
        directory=directory,
        max_steps_override=1,
    )
    checkpoint = neb_module.read_neb_checkpoint(directory)
    checkpoint.atomic_numbers = [42] * len(checkpoint.atomic_numbers)
    neb_module.write_neb_checkpoint(directory, checkpoint)
    with pytest.raises(neb_module.NEBCheckpointError) as excinfo:
        run_neb(
            initial=initial,
            final=final,
            spec=spec,
            calculator_factory=lambda: FakeHarmonicCalculator(k=0.2),
            directory=directory,
        )
    assert "atom ordering/species" in str(excinfo.value)


def test_neb_resume_is_documented_as_geometry_level():
    """The docstring must not claim a bitwise optimizer resume."""
    assert "GEOMETRY-LEVEL" in neb_module.__doc__
    assert "OPTIMIZER IS RESTARTED" in neb_module.__doc__
    assert "bitwise" in neb_module.__doc__
    assert "optimizer state" not in str(neb_module.NEBCheckpoint.__doc__).replace(
        "does NOT carry FIRE/LBFGS internal state", ""
    )
