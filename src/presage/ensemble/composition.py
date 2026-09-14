"""Composition support, atomic-volume interpolation, and deterministic seeds.

SCIENTIFIC PRINCIPLE -- the deposited solid composition of every CatBot
experiment is LATENT. No experiment carries a measured deposited Ni/Mo
solid composition, and Ni-Mo is an induced-codeposition system, so the
bath molar ratio is NOT a usable proxy for the deposited solid. PRESAGE
therefore never maps bath chemistry to a single solid composition. It
instead defines one global SUPPORT over plausible Mo atomic fractions that
every experiment shares identically and without weights.

The atomic-volume interpolation below is a NEUTRAL GEOMETRY-INITIALIZATION
HEURISTIC for building starting cells. It is not a physical prediction of
Ni-Mo alloy lattice parameters; UMA relaxation determines real geometry.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from presage.ensemble.config import BulkEnsembleConfig, ElementalConfig
from presage.ensemble.records import (
    GENERATION_SCHEMA_VERSION,
    CompositionHypothesis,
    ExperimentCompositionSupport,
    LatticeFamily,
    SupportTier,
)

_X_PRECISION = 6
"""Mo atomic fractions are canonicalized to this many decimals before
hashing/comparison, so 0.15000000000000002 and 0.15 are one support point."""

# Atoms per conventional cubic cell, used for atomic-volume conversions.
_ATOMS_PER_CUBIC_CELL: dict[str, int] = {"fcc": 4, "bcc": 2}

_SEED_MODULUS = 2**31 - 1


def canonical_x(x: float) -> float:
    """Canonicalize a Mo atomic fraction to the support-grid precision."""
    return round(float(x), _X_PRECISION)


def _canonical_x_str(x: float) -> str:
    return f"{canonical_x(x):.{_X_PRECISION}f}"


def derive_seed(project_seed: int, *parts: Any) -> int:
    """Deterministic SHA256-derived sub-seed.

    Never uses Python's process-randomized `hash()`: a PRESAGE ensemble
    must reproduce bit-for-bit across processes and machines.
    """
    payload = json.dumps(
        [int(project_seed), *[_seed_part(p) for p in parts]],
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % _SEED_MODULUS


def _seed_part(part: Any) -> Any:
    if isinstance(part, float):
        return _canonical_x_str(part)
    if isinstance(part, (int, str, bool)) or part is None:
        return part
    return str(part)


# --- Atomic volumes and starting lattice constants -------------------------


def atomic_volume_A3(a_A: float, lattice: LatticeFamily) -> float:
    """Atomic volume of an elemental cubic lattice: a^3 / 4 (fcc), a^3 / 2 (bcc)."""
    return float(a_A) ** 3 / _ATOMS_PER_CUBIC_CELL[lattice]


def elemental_atomic_volumes_A3(elemental: ElementalConfig) -> tuple[float, float]:
    """(V_Ni, V_Mo) atomic volumes in Angstrom^3."""
    return (
        atomic_volume_A3(elemental.ni.a_A, elemental.ni.lattice),
        atomic_volume_A3(elemental.mo.a_A, elemental.mo.lattice),
    )


def interpolated_atomic_volume_A3(x_Mo: float, elemental: ElementalConfig) -> float:
    """V_atom(x) = (1 - x) * V_Ni + x * V_Mo.

    Neutral geometry initialization only -- interpolating ATOMIC VOLUME
    (not lattice constant), which is the physically better-behaved
    quantity across differing parent lattices.
    """
    v_ni, v_mo = elemental_atomic_volumes_A3(elemental)
    x = float(x_Mo)
    return (1.0 - x) * v_ni + x * v_mo


def starting_lattice_constant_A(
    x_Mo: float, lattice: LatticeFamily, elemental: ElementalConfig
) -> float:
    """Cubic starting lattice constant for an alloy cell at composition x.

    a_fcc(x) = (4 V_atom(x))^(1/3); a_bcc(x) = (2 V_atom(x))^(1/3).
    """
    v_atom = interpolated_atomic_volume_A3(x_Mo, elemental)
    return float((_ATOMS_PER_CUBIC_CELL[lattice] * v_atom) ** (1.0 / 3.0))


def exact_atom_counts(x_Mo: float, n_atoms: int) -> tuple[int, int]:
    """Exact (n_Ni, n_Mo) for a composition that must be exactly
    representable in `n_atoms`. Raises if it is not."""
    exact = canonical_x(x_Mo) * n_atoms
    n_mo = int(round(exact))
    if abs(exact - n_mo) > 1e-9:
        raise ValueError(
            f"x_Mo={x_Mo!r} is not exactly representable in {n_atoms} atoms "
            f"(needs {exact} Mo atoms)"
        )
    return n_atoms - n_mo, n_mo


# --- Composition support ---------------------------------------------------


def composition_hypothesis_id(
    *,
    x_Mo: float,
    support_tier: SupportTier,
    is_deposit_candidate: bool,
    is_elemental_reference: bool,
    schema_version: int = GENERATION_SCHEMA_VERSION,
) -> str:
    """Deterministic ID derived from the hypothesis's canonical scientific
    content. Carries no probability and no experiment identity."""
    canonical = {
        "schema_version": schema_version,
        "x_Mo": _canonical_x_str(x_Mo),
        "support_tier": support_tier,
        "is_deposit_candidate": is_deposit_candidate,
        "is_elemental_reference": is_elemental_reference,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return "comp_" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]


def _tier_for(x_Mo: float, config: BulkEnsembleConfig) -> SupportTier:
    support = config.composition_support
    x = canonical_x(x_Mo)
    if x <= canonical_x(support.primary_max_x_Mo):
        return "primary"
    if x <= canonical_x(support.deposit_candidate_max_x_Mo):
        return "extended"
    return "elemental_reference"


def build_composition_support(
    config: BulkEnsembleConfig,
) -> list[CompositionHypothesis]:
    """Build the global composition support.

    Deposited-film candidates come from `x_mo_grid`; pure-element endpoints
    listed in `elemental_reference_x_Mo` are flagged as references. x_Mo =
    0.00 is both a limiting deposited-film hypothesis and the elemental Ni
    reference; x_Mo = 1.00 is a reference only.
    """
    support = config.composition_support
    grid = [canonical_x(x) for x in support.x_mo_grid]
    references = {canonical_x(x) for x in support.elemental_reference_x_Mo}
    all_x = sorted(set(grid) | references)

    hypotheses: list[CompositionHypothesis] = []
    for x in all_x:
        is_candidate = x in set(grid) and x <= canonical_x(
            support.deposit_candidate_max_x_Mo
        )
        is_reference = x in references
        tier = _tier_for(x, config)
        if not is_candidate:
            tier = "elemental_reference"
        if is_reference and is_candidate:
            rationale = (
                "limiting deposited-film hypothesis and elemental reference endpoint"
            )
        elif is_reference:
            rationale = (
                "elemental reference endpoint for later energy references; "
                "not a deposited-film hypothesis for aqueous Ni-Mo "
                "induced codeposition"
            )
        else:
            rationale = support.rationale
        hypotheses.append(
            CompositionHypothesis(
                composition_hypothesis_id=composition_hypothesis_id(
                    x_Mo=x,
                    support_tier=tier,
                    is_deposit_candidate=is_candidate,
                    is_elemental_reference=is_reference,
                ),
                x_Mo=x,
                x_Ni=canonical_x(1.0 - x),
                support_tier=tier,
                is_deposit_candidate=is_candidate,
                is_elemental_reference=is_reference,
                rationale=rationale,
            )
        )
    return hypotheses


def deposit_candidates(
    hypotheses: list[CompositionHypothesis],
) -> list[CompositionHypothesis]:
    return [h for h in hypotheses if h.is_deposit_candidate]


def hypothesis_by_x(
    hypotheses: list[CompositionHypothesis],
) -> dict[float, CompositionHypothesis]:
    """Index hypotheses by canonical x_Mo.

    Deposited-film candidates win over pure reference entries at the same
    x_Mo so structures at x = 0.00 link to the dual-role hypothesis.
    """
    index: dict[float, CompositionHypothesis] = {}
    for h in hypotheses:
        x = canonical_x(h.x_Mo)
        if x not in index or h.is_deposit_candidate:
            index[x] = h
    return index


def build_experiment_support(
    experiment_ids: list[str],
    hypotheses: list[CompositionHypothesis],
    config: BulkEnsembleConfig,
) -> list[ExperimentCompositionSupport]:
    """Link EVERY experiment to EVERY deposited-film candidate composition.

    Identical for all experiments by construction: PR3 has no measured
    deposited solid composition to condition on, and deliberately does not
    invent one from bath chemistry. Pure Mo (x_Mo = 1.00) is a reference
    endpoint only and is never linked to an experiment.
    """
    candidates = deposit_candidates(hypotheses)
    rationale = config.composition_support.rationale
    links: list[ExperimentCompositionSupport] = []
    for experiment_id in sorted(experiment_ids):
        for hypothesis in candidates:
            links.append(
                ExperimentCompositionSupport(
                    presage_experiment_id=experiment_id,
                    composition_hypothesis_id=hypothesis.composition_hypothesis_id,
                    x_Mo=hypothesis.x_Mo,
                    support_tier=hypothesis.support_tier,
                    weighting_status="unweighted",
                    rationale=rationale,
                )
            )
    return links
