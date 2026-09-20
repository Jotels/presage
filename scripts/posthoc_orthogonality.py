"""POST-HOC exploratory orthogonality analysis -- NOT confirmatory.

Runs strictly AFTER the frozen preregistered evaluation
(`presage evaluation run`) has already produced
`descriptor_associations.csv`. This script:

  * does NOT modify the frozen descriptor factory,
  * does NOT modify preregistered evaluation code or config,
  * does NOT rerun the confirmatory permutation test,
  * does NOT fit any predictive model,
  * does NOT recompute or replace the frozen eta100 <-> descriptor
    association values -- `descriptor_associations.csv` remains the sole
    authoritative source for `spearman_rho`/`abs_spearman_rho`/`paired_n`
    against eta100.

The only new statistic computed here is Spearman rho between the frozen
primary winner and every other primary-eligible descriptor (pairwise
finite rows), which the confirmatory pipeline never computed because it
is not part of the preregistered contract -- it is purely descriptive
redundancy/orthogonality characterization.

Usage:
    python scripts/posthoc_orthogonality.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from presage.evaluation.statistics import spearman  # noqa: E402

WINNER = "atom__oc25_segregation_energy__spread__k_a1_s0p05__x_abs_charge_C"

DESCRIPTORS_PATH = (
    REPO_ROOT
    / ".presage_runtime/production_v2/analysis/recipe_descriptors"
    / "experiment_descriptors.csv"
)
ASSOCIATIONS_PATH = (
    REPO_ROOT / ".presage_runtime/evaluation_v1/evaluation/descriptor_associations.csv"
)
OUTCOMES_PATH = REPO_ROOT / ".presage_runtime/evaluation_v1/outcomes/outcomes.csv"

OUTPUT_DIR = REPO_ROOT / ".presage_runtime/evaluation_v1/posthoc_orthogonality"

THRESHOLDS = [0.2, 0.4, 0.6, 0.8]
TOP_PARETO_N = 20


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    descriptors = pd.read_csv(DESCRIPTORS_PATH)
    associations = pd.read_csv(ASSOCIATIONS_PATH)
    outcomes = pd.read_csv(OUTCOMES_PATH)
    return descriptors, associations, outcomes


def _eligible_associations(associations: pd.DataFrame) -> pd.DataFrame:
    eligible = associations[associations["primary_eligible"]].copy()
    if WINNER not in set(eligible["column_name"]):
        raise SystemExit(
            f"frozen winner {WINNER!r} is not present among primary-eligible "
            "descriptors in descriptor_associations.csv -- refusing to proceed"
        )
    return eligible


def _is_pareto_optimal(points: np.ndarray) -> np.ndarray:
    """points: columns [abs_rho_eta100 (maximize), abs_rho_winner (minimize)].

    A point is on the frontier if no other point weakly dominates it in both
    objectives with at least one strict improvement.
    """
    n = points.shape[0]
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        a_i, b_i = points[i]
        weakly_better = (points[:, 0] >= a_i) & (points[:, 1] <= b_i)
        strictly_better = (points[:, 0] > a_i) | (points[:, 1] < b_i)
        if np.any(weakly_better & strictly_better):
            dominated[i] = True
    return ~dominated


def main() -> None:
    descriptors, associations, outcomes = _load_inputs()

    if WINNER not in descriptors.columns:
        raise SystemExit(f"winner column {WINNER!r} not found in descriptor matrix")

    merged = descriptors.merge(
        outcomes[["experiment_id", "eta100_mV"]],
        on="experiment_id",
        how="inner",
        validate="one_to_one",
    )

    winner_x = merged[WINNER].to_numpy(dtype=float)

    eligible = _eligible_associations(associations)

    rows = []
    for _, arow in eligible.sort_values("column_name").iterrows():
        name = arow["column_name"]
        if name not in merged.columns:
            raise SystemExit(
                f"primary-eligible descriptor {name!r} missing from the "
                "descriptor matrix -- refusing to silently skip it"
            )
        x = merged[name].to_numpy(dtype=float)
        rho_winner, n_winner = spearman(x, winner_x)
        rows.append(
            {
                "descriptor_name": name,
                "family": arow["descriptor_family"],
                "rho_eta100": float(arow["spearman_rho"]),
                "abs_rho_eta100": float(arow["abs_spearman_rho"]),
                "paired_n_eta100": int(arow["paired_n"]),
                "rho_winner": rho_winner,
                "abs_rho_winner": abs(rho_winner) if np.isfinite(rho_winner) else float("nan"),
                "paired_n_winner": n_winner,
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(
        ["descriptor_name"]
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "posthoc_orthogonality.csv"
    out.to_csv(csv_path, index=False)

    finite = out[np.isfinite(out["abs_rho_winner"])].copy()

    winner_row = out[out["descriptor_name"] == WINNER].iloc[0]

    # Strongest outcome-associated descriptor below each orthogonality
    # threshold, excluding the winner itself. Deterministic tie-break:
    # highest abs_rho_eta100, then lexicographic descriptor_name.
    non_winner = finite[finite["descriptor_name"] != WINNER]

    def _strongest_below(threshold: float) -> pd.Series | None:
        candidates = non_winner[non_winner["abs_rho_winner"] < threshold]
        if candidates.empty:
            return None
        candidates = candidates.sort_values(
            ["abs_rho_eta100", "descriptor_name"], ascending=[False, True]
        )
        return candidates.iloc[0]

    strongest_by_threshold = {t: _strongest_below(t) for t in THRESHOLDS}

    # Pareto frontier: maximize abs_rho_eta100, minimize abs_rho_winner.
    pareto_pool = non_winner.reset_index(drop=True)
    points = pareto_pool[["abs_rho_eta100", "abs_rho_winner"]].to_numpy(dtype=float)
    on_frontier = _is_pareto_optimal(points)
    frontier = pareto_pool[on_frontier].copy()
    frontier = frontier.sort_values(
        ["abs_rho_eta100", "abs_rho_winner", "descriptor_name"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    top_pareto = frontier.head(TOP_PARETO_N)

    family_breakdown = (
        frontier["family"].value_counts().sort_index()
    )

    def _fmt_row(row: pd.Series | None) -> str:
        if row is None:
            return "(none -- no primary-eligible descriptor falls below this threshold)"
        return (
            f"`{row['descriptor_name']}` (family={row['family']}, "
            f"rho_eta100={row['rho_eta100']:+.4f}, abs_rho_eta100={row['abs_rho_eta100']:.4f}, "
            f"rho_winner={row['rho_winner']:+.4f}, abs_rho_winner={row['abs_rho_winner']:.4f}, "
            f"paired_n_winner={int(row['paired_n_winner'])})"
        )

    lines: list[str] = []
    lines.append("# Post-hoc orthogonality analysis")
    lines.append("")
    lines.append(
        "**Status: exploratory, non-confirmatory.** Computed strictly after the "
        "frozen preregistered evaluation. No descriptor factory, evaluation "
        "code/config, or permutation test was touched or rerun. No model was "
        "fit. eta100 associations below are taken verbatim from "
        "`descriptor_associations.csv`; the only new statistic is descriptor-"
        "vs-winner Spearman rho (pairwise finite rows)."
    )
    lines.append("")
    lines.append(f"Primary-eligible descriptors analyzed: **{len(out)}**")
    lines.append("")
    lines.append("## Winner")
    lines.append("")
    lines.append(
        f"`{WINNER}`\n"
        f"- family: {winner_row['family']}\n"
        f"- rho_eta100: {winner_row['rho_eta100']:+.4f} "
        f"(abs {winner_row['abs_rho_eta100']:.4f}, paired_n={int(winner_row['paired_n_eta100'])})\n"
        f"- rho_winner: {winner_row['rho_winner']:+.4f} (trivially 1.0 with itself, "
        f"n={int(winner_row['paired_n_winner'])})"
    )
    lines.append("")
    lines.append("## Strongest outcome-associated descriptor, by orthogonality bound")
    lines.append("")
    for t in THRESHOLDS:
        lines.append(f"- abs(rho_with_winner) < {t}: {_fmt_row(strongest_by_threshold[t])}")
    lines.append("")
    lines.append("## Family breakdown of the Pareto frontier")
    lines.append("")
    lines.append(f"Frontier size: {len(frontier)} descriptors")
    lines.append("")
    for family, count in family_breakdown.items():
        lines.append(f"- {family}: {count}")
    lines.append("")
    lines.append(f"## Top {TOP_PARETO_N} Pareto-frontier descriptors")
    lines.append("")
    lines.append(
        "Maximize abs(rho_with_eta100), minimize abs(rho_with_winner). "
        "Tie-break: descriptor_name (lexicographic)."
    )
    lines.append("")
    lines.append(
        "| rank | descriptor_name | family | rho_eta100 | abs_rho_eta100 | "
        "paired_n_eta100 | rho_winner | abs_rho_winner | paired_n_winner |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for i, (_, row) in enumerate(top_pareto.iterrows(), start=1):
        lines.append(
            f"| {i} | `{row['descriptor_name']}` | {row['family']} | "
            f"{row['rho_eta100']:+.4f} | {row['abs_rho_eta100']:.4f} | "
            f"{int(row['paired_n_eta100'])} | {row['rho_winner']:+.4f} | "
            f"{row['abs_rho_winner']:.4f} | {int(row['paired_n_winner'])} |"
        )
    lines.append("")

    md_path = OUTPUT_DIR / "posthoc_orthogonality_summary.md"
    md_path.write_text("\n".join(lines))

    print(f"wrote {csv_path} ({len(out)} rows)")
    print(f"wrote {md_path}")
    print()
    print(f"Pareto frontier size: {len(frontier)} of {len(non_winner)} non-winner descriptors")
    print()
    print("Top Pareto candidates:")
    for i, (_, row) in enumerate(top_pareto.head(10).iterrows(), start=1):
        print(
            f"  {i:2d}. {row['descriptor_name']}  "
            f"rho_eta100={row['rho_eta100']:+.4f}  rho_winner={row['rho_winner']:+.4f}"
        )


if __name__ == "__main__":
    main()
