"""Deterministic selection of representative bulk structures for the local
UMA validation smoke command.

This is a LOCAL VALIDATION path -- a handful of sequential OMat single
points to prove the generated ensemble flows through the PR2 execution
contract. It is not a production calculation campaign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SmokeTarget:
    label: str
    family: str
    subtype: str | None
    target_x_Mo: float | None


# Deliberately explicit and ordered; never derived from dict iteration.
DEFAULT_SMOKE_TARGETS: tuple[SmokeTarget, ...] = (
    SmokeTarget("fcc SQS near x_Mo=0.20", "sqs", "fcc_sqs", 0.20),
    SmokeTarget("bcc SQS near x_Mo=0.30", "sqs", "bcc_sqs", 0.30),
    SmokeTarget("Ni4Mo ordered anchor", "ordered", "Ni4Mo", None),
    SmokeTarget(
        "melt-quench precursor near x_Mo=0.25",
        "melt_quench_precursor",
        None,
        0.25,
    ),
)


@dataclass(frozen=True)
class SmokeSelection:
    label: str
    structure_id: str
    family: str
    subtype: str
    target_x_Mo: float
    structure_json_relative_path: str


def select_smoke_structures(
    structures: pd.DataFrame,
    targets: tuple[SmokeTarget, ...] = DEFAULT_SMOKE_TARGETS,
) -> tuple[list[SmokeSelection], list[str]]:
    """Pick one representative structure per target, deterministically.

    Selection minimizes |x_Mo - target|, then prefers the lowest SQS
    replicate, then the lexicographically smallest structure ID -- so the
    same ensemble always yields the same representatives. Returns
    (selections, labels that could not be satisfied).
    """
    selections: list[SmokeSelection] = []
    missing: list[str] = []

    for target in targets:
        candidates = structures[structures["family"] == target.family]
        if target.subtype is not None:
            candidates = candidates[candidates["subtype"] == target.subtype]
        if candidates.empty:
            missing.append(target.label)
            continue

        rows: list[dict[str, Any]] = candidates.to_dict("records")

        def sort_key(
            row: dict[str, Any], target: SmokeTarget = target
        ) -> tuple[float, float, str]:
            distance = (
                abs(float(row["target_x_Mo"]) - target.target_x_Mo)
                if target.target_x_Mo is not None
                else 0.0
            )
            replicate = row.get("sqs_replicate")
            try:
                replicate_key = (
                    float(replicate) if replicate is not None else float("inf")
                )
            except (TypeError, ValueError):  # pragma: no cover - defensive
                replicate_key = float("inf")
            if replicate_key != replicate_key:  # NaN
                replicate_key = float("inf")
            return (round(distance, 9), replicate_key, str(row["structure_id"]))

        best = sorted(rows, key=sort_key)[0]
        selections.append(
            SmokeSelection(
                label=target.label,
                structure_id=str(best["structure_id"]),
                family=str(best["family"]),
                subtype=str(best["subtype"]),
                target_x_Mo=float(best["target_x_Mo"]),
                structure_json_relative_path=str(best["structure_json_relative_path"]),
            )
        )
    return selections, missing
