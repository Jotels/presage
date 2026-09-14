"""Deterministic selection of representative surface structures for the
local OC25 UMA validation smoke command.

This is a LOCAL VALIDATION path -- a handful of sequential OC25 single
points proving the generated surface/interface ensemble flows through the
PR2 execution contract. It is not a production campaign, and the energies
it prints are not to be compared against PR3 OMat energies.

The five default targets are chosen to touch every major PR4 structural
category in one smoke run: a clean disordered slab, an adsorbed H state, an
oxygen-covered Mo-rich surface, a dry Volmer reaction-pair state on an
ordered intermetallic, and a solvated Volmer state. Each carries an
optional deterministic FALLBACK target used only when its exact criteria
are unsatisfiable in the generated ensemble (e.g. a small test ensemble, or
a facet whose termination did not materialize); a fallback is never
substituted silently -- the selection records that it happened, and the
CLI reports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SurfaceSmokeTarget:
    label: str
    family: str
    subtype: str | None = None
    subtype_prefix: str | None = None
    facet_label: str | None = None
    nominal_x_Mo: float | None = None
    segregation_state: str | None = None
    lattice_family: str | None = None
    # A deterministic, explicitly documented fallback tried only when this
    # target's exact criteria match nothing in the ensemble.
    fallback: SurfaceSmokeTarget | None = None
    fallback_reason: str | None = None


# --- Fallback targets, tried only when the primary target above them is
# unsatisfiable. Each progressively relaxes ONE criterion at a time so the
# relaxation is legible rather than an arbitrary "give me anything". Built
# leaf-first (deepest fallback has no `fallback` of its own) so each
# `fallback=` reference above it is already defined.

_H_ADSORBED_ANY_FACET = SurfaceSmokeTarget(
    "adsorbed H state (any facet, nearest x_Mo=0.20)",
    "adsorbate_state",
    subtype_prefix="H_",
)

_O_ANY_COVERAGE_ANY_FACET = SurfaceSmokeTarget(
    "any O-covered state (any coverage level, any facet)",
    "oxygen_covered",
)
_O_HIGH_COVERAGE_ANY_FACET = SurfaceSmokeTarget(
    "O_high_coverage (any facet, any segregation state, nearest x_Mo=0.20)",
    "oxygen_covered",
    subtype="O_high_coverage",
    nominal_x_Mo=0.20,
    fallback=_O_ANY_COVERAGE_ANY_FACET,
    fallback_reason=(
        "no O_high_coverage state exists at all in this ensemble; fell back to "
        "any oxygen-covered state"
    ),
)
_O_HIGH_COVERAGE_ANY_SEGREGATION = SurfaceSmokeTarget(
    "O_high_coverage on fcc(111) (any segregation state, nearest x_Mo=0.20)",
    "oxygen_covered",
    subtype="O_high_coverage",
    facet_label="fcc(111)",
    nominal_x_Mo=0.20,
    fallback=_O_HIGH_COVERAGE_ANY_FACET,
    fallback_reason=(
        "no O_high_coverage state exists on fcc(111) in this ensemble; fell back "
        "to O_high_coverage on any facet"
    ),
)

_VOLMER_FINAL_ANY_FACET = SurfaceSmokeTarget(
    "dry volmer_final on any facet",
    "adsorbate_state",
    subtype="volmer_final",
)
_VOLMER_FINAL_ANY_ORDERED_FACET = SurfaceSmokeTarget(
    "dry volmer_final on any ordered-phase facet",
    "adsorbate_state",
    subtype="volmer_final",
    lattice_family="ordered",
    fallback=_VOLMER_FINAL_ANY_FACET,
    fallback_reason=(
        "no dry volmer_final state exists on an ordered-phase facet in this "
        "ensemble; fell back to volmer_final on any facet"
    ),
)

_SOLVATED_VOLMER_INITIAL_ANY = SurfaceSmokeTarget(
    "any solvated_volmer_initial state",
    "explicit_water_precursor",
    subtype="solvated_volmer_initial",
)


# Deliberately explicit and ordered; never derived from dict iteration.
DEFAULT_SURFACE_SMOKE_TARGETS: tuple[SurfaceSmokeTarget, ...] = (
    SurfaceSmokeTarget(
        "clean fcc(111) bulk_like slab, nominal x_Mo=0.20",
        "clean_slab",
        subtype="bulk_like",
        facet_label="fcc(111)",
        nominal_x_Mo=0.20,
    ),
    SurfaceSmokeTarget(
        "H-adsorbed fcc(111) state, nominal x_Mo=0.20",
        "adsorbate_state",
        subtype_prefix="H_",
        facet_label="fcc(111)",
        nominal_x_Mo=0.20,
        fallback=_H_ADSORBED_ANY_FACET,
        fallback_reason=(
            "no H-adsorbed state exists on fcc(111) at x_Mo=0.20 in this "
            "ensemble; fell back to the nearest H-adsorbed state on any facet"
        ),
    ),
    SurfaceSmokeTarget(
        "O_high_coverage on an fcc(111) mo_rich_top parent, nominal x_Mo=0.20",
        "oxygen_covered",
        subtype="O_high_coverage",
        facet_label="fcc(111)",
        segregation_state="mo_rich_top",
        nominal_x_Mo=0.20,
        fallback=_O_HIGH_COVERAGE_ANY_SEGREGATION,
        fallback_reason=(
            "no O_high_coverage state exists on an fcc(111) mo_rich_top parent "
            "at x_Mo=0.20 in this ensemble; fell back to O_high_coverage on "
            "fcc(111) regardless of segregation state"
        ),
    ),
    SurfaceSmokeTarget(
        "dry volmer_final on the Ni3Mo(101) catalytic parent",
        "adsorbate_state",
        subtype="volmer_final",
        facet_label="Ni3Mo(101)",
        fallback=_VOLMER_FINAL_ANY_ORDERED_FACET,
        fallback_reason=(
            "no dry volmer_final state exists on Ni3Mo(101) in this ensemble "
            "(the site-selection heuristic may have found no compatible Volmer "
            "pair there); fell back to volmer_final on any ordered-phase facet"
        ),
    ),
    SurfaceSmokeTarget(
        "solvated_volmer_initial explicit-water state",
        "explicit_water_precursor",
        subtype="solvated_volmer_initial",
        fallback=_SOLVATED_VOLMER_INITIAL_ANY,
        fallback_reason=(
            "no solvated_volmer_initial state exists in this ensemble; fell "
            "back to any solvated_volmer_initial state (criteria already "
            "unrestricted, so this fallback only widens deduplication)"
        ),
    ),
)


@dataclass(frozen=True)
class SurfaceSmokeSelection:
    label: str
    structure_id: str
    family: str
    subtype: str
    facet_label: str
    n_atoms: int
    recommended_task: str
    structure_json_relative_path: str
    used_fallback: bool = False
    fallback_reason: str | None = None


def _value(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    return "" if value is None or pd.isna(value) else str(value)


def _match_rows(
    structures: pd.DataFrame, target: SurfaceSmokeTarget, chosen: set[str]
) -> list[dict[str, Any]]:
    candidates = structures[structures["family"] == target.family]
    if target.subtype is not None:
        candidates = candidates[candidates["subtype"] == target.subtype]
    if target.subtype_prefix is not None:
        candidates = candidates[
            candidates["subtype"].astype(str).str.startswith(target.subtype_prefix)
        ]
    if target.facet_label is not None:
        candidates = candidates[candidates["facet_label"] == target.facet_label]
    if target.segregation_state is not None:
        if "segregation_state" not in candidates.columns:
            return []
        candidates = candidates[
            candidates["segregation_state"] == target.segregation_state
        ]
    if target.lattice_family is not None:
        if "lattice_family" not in candidates.columns:
            return []
        candidates = candidates[candidates["lattice_family"] == target.lattice_family]
    return [
        row
        for row in candidates.to_dict("records")
        if str(row["structure_id"]) not in chosen
    ]


def _best_row(rows: list[dict[str, Any]], target: SurfaceSmokeTarget) -> dict[str, Any]:
    def sort_key(row: dict[str, Any]) -> tuple[float, int, str]:
        x_mo = row.get("nominal_parent_x_Mo")
        if target.nominal_x_Mo is None or x_mo is None or pd.isna(x_mo):
            distance = 0.0
        else:
            distance = abs(float(x_mo) - target.nominal_x_Mo)
        return (distance, int(row["n_atoms"]), str(row["structure_id"]))

    return min(rows, key=sort_key)


def select_surface_smoke_structures(
    structures: pd.DataFrame,
    targets: tuple[SurfaceSmokeTarget, ...] = DEFAULT_SURFACE_SMOKE_TARGETS,
) -> tuple[list[SurfaceSmokeSelection], list[str]]:
    """Pick one representative structure per target, deterministically.

    Filters on family (and subtype/facet/segregation state where the target
    names them), then prefers the closest nominal x_Mo, then the smallest
    structure (cheapest single point), then the lexicographically smallest
    structure ID -- so the same ensemble always yields the same
    representatives.

    When a target's exact criteria match nothing, its documented `fallback`
    target (a single, explicitly relaxed criterion) is tried instead, and
    the resulting `SurfaceSmokeSelection.used_fallback` /
    `.fallback_reason` record that this happened -- selection never
    silently substitutes a structure without saying so. Only when the
    fallback chain is exhausted does the target's label appear in the
    second return value.

    Returns (selections, labels that could not be satisfied at all).
    """
    selections: list[SurfaceSmokeSelection] = []
    missing: list[str] = []
    chosen: set[str] = set()

    for target in targets:
        current: SurfaceSmokeTarget | None = target
        used_fallback = False
        fallback_reason: str | None = None
        rows: list[dict[str, Any]] = []

        while current is not None:
            rows = _match_rows(structures, current, chosen)
            if rows:
                break
            if current.fallback is None:
                break
            used_fallback = True
            fallback_reason = current.fallback_reason
            current = current.fallback

        if not rows or current is None:
            missing.append(target.label)
            continue

        best = _best_row(rows, current)
        chosen.add(str(best["structure_id"]))
        selections.append(
            SurfaceSmokeSelection(
                label=target.label,
                structure_id=str(best["structure_id"]),
                family=str(best["family"]),
                subtype=str(best["subtype"]),
                facet_label=_value(best, "facet_label") or "n/a",
                n_atoms=int(best["n_atoms"]),
                recommended_task=str(best["recommended_task"]),
                structure_json_relative_path=str(best["structure_json_relative_path"]),
                used_fallback=used_fallback,
                fallback_reason=fallback_reason,
            )
        )
    return selections, missing
