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
NEB_IMAGES_FILENAME = "neb_images.extxyz"
NEB_COMPLETION_FILENAME = "neb_complete.json"
NEB_CHECKPOINT_FILENAME = "neb_checkpoint.extxyz"

_OPTIMIZERS = {"FIRE": FIRE, "LBFGS": LBFGS}

# ASE's recommended tangent estimate. Set explicitly rather than inherited:
# the legacy 'aseneb' default is an unpublished scheme ASE itself warns
# frequently produces poor bands.
_NEB_METHOD = "improvedtangent"


class NEBEndpointError(ValueError):
    """Raised when two endpoints are not a legitimate NEB pair."""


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


def run_neb(
    *,
    initial: Atoms,
    final: Atoms,
    spec: NEBSpec,
    calculator_factory: Callable[[], Calculator],
    directory: Path,
    max_steps_override: int | None = None,
) -> NEBOutcome:
    """Run one two-stage NEB: relax the band, then climb to the saddle."""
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
    optimizer_class = _OPTIMIZERS[spec.optimizer]

    preclimb_band = NEB(
        images, k=spec.spring_constant_eV_per_A2, climb=False, method=_NEB_METHOD
    )
    preclimb_steps = (
        max_steps_override
        if max_steps_override is not None
        else spec.preclimb_max_steps
    )
    preclimb = optimizer_class(preclimb_band, logfile=None)
    preclimb.run(fmax=spec.preclimb_fmax_eV_per_A, steps=preclimb_steps)
    preclimb_used = int(preclimb.get_number_of_steps())

    climbing_used = 0
    converged = bool(preclimb.converged())
    if spec.climbing_enabled:
        climbing_band = NEB(
            images, k=spec.spring_constant_eV_per_A2, climb=True, method=_NEB_METHOD
        )
        climbing_steps = (
            max_steps_override
            if max_steps_override is not None
            else spec.climbing_max_steps
        )
        climbing = optimizer_class(climbing_band, logfile=None)
        climbing.run(fmax=spec.climbing_fmax_eV_per_A, steps=climbing_steps)
        climbing_used = int(climbing.get_number_of_steps())
        converged = bool(climbing.converged())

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
