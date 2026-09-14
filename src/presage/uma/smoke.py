"""Tiny, deterministic structures used by `presage uma smoke`.

Not a materials-generation system: these are minimal, hardcoded sanity
structures used only to exercise the execution engine end-to-end against
the real UMA model. Structure generation for actual science (SQS, ordered
phases, amorphous, surfaces, ...) is out of scope for PR2.
"""

from __future__ import annotations

from ase import Atoms
from ase.build import bulk


def fcc_nickel() -> Atoms:
    return bulk("Ni", "fcc")


def bcc_molybdenum() -> Atoms:
    return bulk("Mo", "bcc")


def perturbed_fcc_nickel(expansion: float = 1.08) -> Atoms:
    """A deliberately off-equilibrium fcc Ni cell (isotropically expanded)
    for the `--with-relax` smoke test -- there should be real relaxation
    work to do, even in just a few optimizer steps."""
    atoms = bulk("Ni", "fcc")
    atoms.set_cell(atoms.cell * expansion, scale_atoms=True)
    return atoms
