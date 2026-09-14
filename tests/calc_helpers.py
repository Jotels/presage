"""Deterministic fake ASE calculator + provider for calc/UMA tests. Never
touches the network or the real UMA model."""

from __future__ import annotations

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.fd import calculate_numerical_stress


class FakeHarmonicCalculator(Calculator):
    """A trivial deterministic calculator: energy is a harmonic function of
    positions around the origin plus a harmonic function of cell volume
    around a reference per-atom volume, so both position and cell
    relaxations have a real, well-posed minimum to find. Stress is computed
    by ASE's own numerical-strain helper, so it stays exactly consistent
    with the energy landscape (required for FrechetCellFilter to behave)."""

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self, k: float = 1.0, kv: float = 0.05, v0_per_atom: float = 12.0
    ) -> None:
        super().__init__()
        self.k = k
        self.kv = kv
        self.v0_per_atom = v0_per_atom

    def _energy(self, atoms) -> float:  # noqa: ANN001
        positions = atoms.get_positions()
        centered = positions - positions.mean(axis=0)
        energy = 0.5 * self.k * float(np.sum(centered**2))
        if atoms.pbc.any():
            volume = atoms.get_volume()
            target = self.v0_per_atom * len(atoms)
            energy += 0.5 * self.kv * (volume - target) ** 2
        return energy

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        positions = self.atoms.get_positions()
        centered = positions - positions.mean(axis=0)
        energy = self._energy(self.atoms)
        forces = -self.k * centered
        self.results = {"energy": energy, "forces": forces}
        if self.atoms.pbc.any() and (properties is None or "stress" in properties):
            probe = self.atoms.copy()
            probe.calc = FakeHarmonicCalculator(
                k=self.k, kv=self.kv, v0_per_atom=self.v0_per_atom
            )
            self.results["stress"] = calculate_numerical_stress(
                probe, force_consistent=False
            )


class FailingCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        raise RuntimeError("synthetic calculator failure")


class FakeProvider:
    """Drop-in replacement for `presage.uma.provider.UMAProvider` used to
    test the CLI without loading the real UMA model."""

    def __init__(self, checkpoint: str, k: float = 1.0) -> None:
        self.checkpoint = checkpoint
        self.k = k
        self.calls: list[tuple[str, str, str]] = []

    def get_calculator(self, *, task_name: str, device: str, inference_settings: str):
        self.calls.append((task_name, device, inference_settings))
        resolved = "cpu" if device in ("cpu", "auto") else device
        return FakeHarmonicCalculator(k=self.k), resolved
