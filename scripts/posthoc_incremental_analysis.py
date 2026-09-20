"""POST-HOC exploratory incremental / partial-rank analysis -- NOT confirmatory.

Runs strictly after the frozen preregistered evaluation AND after
`scripts/posthoc_orthogonality.py`. This script:

  * does NOT modify descriptor construction,
  * does NOT modify the evaluation_v1 config or evaluation code,
  * does NOT rerun the confirmatory permutation test,
  * does NOT overwrite any confirmatory or posthoc_orthogonality artifact
    (it only reads them),
  * does NOT construct or fit a combined predictive model,
  * attaches no confirmatory p-values to anything computed here.

Part 1 makes a descriptive scatter of the frozen winner against eta100.
Part 2 computes, for every other primary-eligible descriptor, its Spearman
partial correlation with eta100 given the winner -- via direct residualization
on each candidate's own common finite subset (never the three-correlation
algebraic shortcut, which would mix mismatched subsets).

Usage:
    PYTHONPATH=src uv run --frozen python scripts/posthoc_incremental_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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
ORTHOGONALITY_PATH = (
    REPO_ROOT / ".presage_runtime/evaluation_v1/posthoc_orthogonality/posthoc_orthogonality.csv"
)

OUTPUT_DIR = REPO_ROOT / ".presage_runtime/evaluation_v1/posthoc_incremental"

ORTHOGONALITY_THRESHOLDS = [0.2, 0.4, 0.6, 0.8]
TOP_PARTIAL_N = 20

NAMED_ORTHOGONAL_CANDIDATES = [
    "atom__geom_all_atom_rms_displacement_A_is__max__k_a4_s0p1__x_arrhenius_mobility_Ea0p25",
    "atom__geom_top_layer_x_Mo_is__max__k_a1_s0p2__x_arrhenius_mobility_Ea1",
    "atom__oc25_dry_volmer_thermoneutral_closeness_tau1p00__max__k_a1_s0p1__x_current_density_mA_cm2",
]
RECIPE_MOBILITY_PROXY = "recipe__charge_weighted_mobility_proxy_Ea0p5"


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged -- identical convention to the confirmatory code."""
    return np.asarray(stats.rankdata(values, method="average"), dtype=float)


def partial_spearman_given_control(
    y: np.ndarray, w: np.ndarray, d: np.ndarray
) -> tuple[float, int]:
    """Spearman-style partial correlation of d with y, controlling for w.

    Restricts to the common finite subset of (y, w, d), rank-transforms each
    (average ranks for ties), residualizes Y and D on [intercept, W] via
    ordinary least squares, and returns the Pearson correlation of the two
    residual vectors -- the exact (not algebraic-shortcut) partial rank
    correlation for this specific candidate's own subset.
    """
    mask = np.isfinite(y) & np.isfinite(w) & np.isfinite(d)
    n = int(mask.sum())
    if n < 4:
        return float("nan"), n

    ry = average_ranks(y[mask])
    rw = average_ranks(w[mask])
    rd = average_ranks(d[mask])

    design = np.column_stack([np.ones(n), rw])

    coef_y, *_ = np.linalg.lstsq(design, ry, rcond=None)
    coef_d, *_ = np.linalg.lstsq(design, rd, rcond=None)
    resid_y = ry - design @ coef_y
    resid_d = rd - design @ coef_d

    std_y = resid_y.std()
    std_d = resid_d.std()
    if std_y == 0.0 or std_d == 0.0:
        return float("nan"), n

    rho = float(np.corrcoef(resid_y, resid_d)[0, 1])
    return rho, n


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    descriptors = pd.read_csv(DESCRIPTORS_PATH)
    associations = pd.read_csv(ASSOCIATIONS_PATH)
    outcomes = pd.read_csv(OUTCOMES_PATH)
    orthogonality = pd.read_csv(ORTHOGONALITY_PATH)
    return descriptors, associations, outcomes, orthogonality


def _refuse_if_exists(*paths: Path) -> None:
    existing = [p for p in paths if p.exists()]
    if existing:
        raise SystemExit(
            "refusing to overwrite existing post-hoc output(s): "
            + ", ".join(str(p) for p in existing)
        )


def _make_scatter(merged: pd.DataFrame, rho: float, n: int, out_dir: Path) -> None:
    campaigns = sorted(merged["campaign"].unique())
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    colors = plt.get_cmap("tab10").colors

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=200)
    for i, campaign in enumerate(campaigns):
        sub = merged[merged["campaign"] == campaign]
        ax.scatter(
            sub[WINNER],
            sub["eta100_mV"],
            label=str(campaign),
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            s=28,
            alpha=0.75,
            edgecolors="none",
        )

    order = np.argsort(merged[WINNER].to_numpy())
    x_sorted = merged[WINNER].to_numpy()[order]
    y_sorted = merged["eta100_mV"].to_numpy()[order]
    frac = 0.4
    smoothed = _lowess(x_sorted, y_sorted, frac=frac)
    ax.plot(
        x_sorted,
        smoothed,
        color="black",
        linewidth=1.4,
        linestyle="--",
        alpha=0.6,
        label="descriptive LOWESS trend (not a fit)",
    )

    ax.set_xlabel(WINNER, fontsize=8)
    ax.set_ylabel("eta100 (mV)", fontsize=10)
    ax.set_title(
        "Frozen primary winner vs eta100 (post-hoc descriptive plot)", fontsize=10
    )
    ax.annotate(
        f"Spearman rho = {rho:+.4f}\npaired n = {n}",
        xy=(0.02, 0.02),
        xycoords="axes fraction",
        fontsize=9,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "gray"},
    )
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()

    fig.savefig(out_dir / "winner_vs_eta100.png")
    fig.savefig(out_dir / "winner_vs_eta100.pdf")
    plt.close(fig)


def _lowess(x: np.ndarray, y: np.ndarray, frac: float) -> np.ndarray:
    """Minimal locally-weighted (tricube) linear smoother, purely for a
    visual, explicitly-labeled descriptive trend line -- not a fit used in
    any statistic reported elsewhere in this script."""
    n = len(x)
    k = max(2, int(np.ceil(frac * n)))
    out = np.empty(n)
    for i in range(n):
        dist = np.abs(x - x[i])
        idx = np.argsort(dist)[:k]
        d = dist[idx]
        h = d.max() if d.max() > 0 else 1.0
        w = (1 - (d / h) ** 3) ** 3
        w = np.clip(w, 0, None)
        xw = x[idx]
        yw = y[idx]
        design = np.column_stack([np.ones(k), xw])
        wmat = np.diag(w)
        try:
            beta = np.linalg.solve(design.T @ wmat @ design, design.T @ wmat @ yw)
            out[i] = beta[0] + beta[1] * x[i]
        except np.linalg.LinAlgError:
            out[i] = np.average(yw, weights=w)
    return out


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scatter_png = OUTPUT_DIR / "winner_vs_eta100.png"
    scatter_pdf = OUTPUT_DIR / "winner_vs_eta100.pdf"
    points_csv = OUTPUT_DIR / "winner_vs_eta100_points.csv"
    partial_csv = OUTPUT_DIR / "posthoc_partial_rank.csv"
    summary_md = OUTPUT_DIR / "posthoc_incremental_summary.md"
    _refuse_if_exists(scatter_png, scatter_pdf, points_csv, partial_csv, summary_md)
    # Also refuse to touch anything upstream, even though we only read it.
    for p in (DESCRIPTORS_PATH, ASSOCIATIONS_PATH, OUTCOMES_PATH, ORTHOGONALITY_PATH):
        if not p.is_file():
            raise SystemExit(f"required input missing: {p}")

    descriptors, associations, outcomes, orthogonality = _load_inputs()

    if WINNER not in descriptors.columns:
        raise SystemExit(f"winner column {WINNER!r} not found in descriptor matrix")

    merged_full = descriptors.merge(
        outcomes[["experiment_id", "eta100_mV"]],
        on="experiment_id",
        how="inner",
        validate="one_to_one",
    )

    # --- Part 1: winner vs eta100 plot ------------------------------------
    pair_mask = np.isfinite(merged_full[WINNER]) & np.isfinite(merged_full["eta100_mV"])
    plot_df = merged_full.loc[pair_mask, ["experiment_id", "campaign", WINNER, "eta100_mV"]]
    plot_df = plot_df.rename(columns={WINNER: "winner_value"})
    plot_df = plot_df.sort_values("experiment_id").reset_index(drop=True)
    plot_df.to_csv(points_csv, index=False)

    winner_x = merged_full[WINNER].to_numpy(dtype=float)
    eta = merged_full["eta100_mV"].to_numpy(dtype=float)
    rho_plot, n_plot = spearman(winner_x, eta)

    _make_scatter(
        merged_full.loc[pair_mask].assign(**{WINNER: merged_full.loc[pair_mask, WINNER]}),
        rho_plot,
        n_plot,
        OUTPUT_DIR,
    )

    # --- Part 2: exact partial-rank association ---------------------------
    eligible = associations[associations["primary_eligible"]].copy()
    orth_by_name = orthogonality.set_index("descriptor_name")

    candidates = eligible[eligible["column_name"] != WINNER].sort_values("column_name")

    rows = []
    for _, arow in candidates.iterrows():
        name = arow["column_name"]
        if name not in merged_full.columns:
            raise SystemExit(f"primary-eligible descriptor {name!r} missing from matrix")
        d = merged_full[name].to_numpy(dtype=float)
        partial_rho, common_n = partial_spearman_given_control(eta, winner_x, d)

        orth_row = orth_by_name.loc[name] if name in orth_by_name.index else None
        rho_winner = float(orth_row["rho_winner"]) if orth_row is not None else float("nan")
        paired_n_winner = (
            int(orth_row["paired_n_winner"]) if orth_row is not None else -1
        )

        rows.append(
            {
                "descriptor": name,
                "family": arow["descriptor_family"],
                "rho_eta100": float(arow["spearman_rho"]),
                "paired_n_eta100": int(arow["paired_n"]),
                "rho_with_winner": rho_winner,
                "paired_n_with_winner": paired_n_winner,
                "common_n": common_n,
                "partial_rho_given_winner": partial_rho,
                "abs_partial_rho_given_winner": (
                    abs(partial_rho) if np.isfinite(partial_rho) else float("nan")
                ),
            }
        )

    partial_df = pd.DataFrame(rows).sort_values("descriptor").reset_index(drop=True)
    partial_df.to_csv(partial_csv, index=False)

    # --- Part 3: summaries --------------------------------------------------
    finite_partial = partial_df[np.isfinite(partial_df["abs_partial_rho_given_winner"])]

    top20 = finite_partial.sort_values(
        ["abs_partial_rho_given_winner", "descriptor"], ascending=[False, True]
    ).head(TOP_PARTIAL_N)

    strongest_per_family = (
        finite_partial.sort_values(
            ["family", "abs_partial_rho_given_winner", "descriptor"],
            ascending=[True, False, True],
        )
        .groupby("family", as_index=False)
        .first()
        .sort_values("family")
    )

    def _strongest_frozen_below(threshold: float) -> pd.Series | None:
        below = finite_partial[finite_partial["rho_with_winner"].abs() < threshold]
        if below.empty:
            return None
        below = below.assign(_abs_rho_eta100=below["rho_eta100"].abs())
        below = below.sort_values(["_abs_rho_eta100", "descriptor"], ascending=[False, True])
        return below.iloc[0]

    threshold_rows = {t: _strongest_frozen_below(t) for t in ORTHOGONALITY_THRESHOLDS}

    named_rows = {}
    for name in NAMED_ORTHOGONAL_CANDIDATES:
        match = partial_df[partial_df["descriptor"] == name]
        named_rows[name] = match.iloc[0] if not match.empty else None

    recipe_match = partial_df[partial_df["descriptor"] == RECIPE_MOBILITY_PROXY]
    recipe_row = recipe_match.iloc[0] if not recipe_match.empty else None

    lines: list[str] = []
    lines.append("# Post-hoc incremental / partial-rank analysis")
    lines.append("")
    lines.append(
        "**Status: exploratory, non-confirmatory.** Computed strictly after the "
        "frozen preregistered evaluation and after the post-hoc orthogonality "
        "analysis. No descriptor factory, evaluation config/code, or "
        "permutation test was touched or rerun. No combined predictive model "
        "was fit. Partial correlations below carry no confirmatory p-value "
        "and are not independent validation of anything."
    )
    lines.append("")
    lines.append("## Part 1 -- winner vs eta100")
    lines.append("")
    lines.append(f"Spearman rho = {rho_plot:+.4f}, paired n = {n_plot}")
    lines.append(f"Plot: `{scatter_png.relative_to(REPO_ROOT)}` / `.pdf`")
    lines.append(f"Points table: `{points_csv.relative_to(REPO_ROOT)}`")
    lines.append("")
    lines.append("## Part 2/3.A -- top 20 descriptors by abs(partial_rho_given_winner)")
    lines.append("")
    lines.append(
        "| rank | descriptor | family | rho_eta100 | rho_with_winner | common_n | partial_rho_given_winner |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for i, (_, row) in enumerate(top20.iterrows(), start=1):
        lines.append(
            f"| {i} | `{row['descriptor']}` | {row['family']} | {row['rho_eta100']:+.4f} | "
            f"{row['rho_with_winner']:+.4f} | {int(row['common_n'])} | "
            f"{row['partial_rho_given_winner']:+.4f} |"
        )
    lines.append("")
    lines.append("## Part 3.B -- strongest partial-rank descriptor within each family")
    lines.append("")
    lines.append("| family | descriptor | partial_rho_given_winner | common_n |")
    lines.append("|---|---|---|---|")
    for _, row in strongest_per_family.iterrows():
        lines.append(
            f"| {row['family']} | `{row['descriptor']}` | "
            f"{row['partial_rho_given_winner']:+.4f} | {int(row['common_n'])} |"
        )
    lines.append("")
    lines.append("## Part 3.C -- strongest frozen rho_eta100 candidate by orthogonality bound")
    lines.append("")
    for t in ORTHOGONALITY_THRESHOLDS:
        row = threshold_rows[t]
        if row is None:
            lines.append(f"- abs(rho_with_winner) < {t}: (none)")
        else:
            lines.append(
                f"- abs(rho_with_winner) < {t}: `{row['descriptor']}` "
                f"(rho_eta100={row['rho_eta100']:+.4f}, "
                f"partial_rho_given_winner={row['partial_rho_given_winner']:+.4f}, "
                f"common_n={int(row['common_n'])})"
            )
    lines.append("")
    lines.append("## Part 3.D -- named orthogonal candidates, exact partial-rank results")
    lines.append("")
    for name in NAMED_ORTHOGONAL_CANDIDATES:
        row = named_rows[name]
        if row is None:
            lines.append(f"- `{name}`: NOT FOUND among primary-eligible descriptors")
        else:
            lines.append(
                f"- `{name}`: rho_eta100={row['rho_eta100']:+.4f}, "
                f"rho_with_winner={row['rho_with_winner']:+.4f}, "
                f"common_n={int(row['common_n'])}, "
                f"partial_rho_given_winner={row['partial_rho_given_winner']:+.4f}"
            )
    lines.append("")
    lines.append("## Part 3.E -- recipe-only mobility proxy")
    lines.append("")
    if recipe_row is None:
        lines.append(f"`{RECIPE_MOBILITY_PROXY}`: NOT FOUND among primary-eligible descriptors")
    else:
        lines.append(
            f"`{RECIPE_MOBILITY_PROXY}`: rho_with_winner={recipe_row['rho_with_winner']:+.4f}, "
            f"common_n={int(recipe_row['common_n'])}, "
            f"partial_rho_given_winner={recipe_row['partial_rho_given_winner']:+.4f}"
        )
    lines.append("")

    summary_md.write_text("\n".join(lines))

    print(f"wrote {scatter_png}")
    print(f"wrote {scatter_pdf}")
    print(f"wrote {points_csv} ({len(plot_df)} rows)")
    print(f"wrote {partial_csv} ({len(partial_df)} rows)")
    print(f"wrote {summary_md}")
    print()
    print(f"winner vs eta100: rho={rho_plot:+.4f}, paired_n={n_plot}")
    print()
    print("Top 10 partial-rank descriptors:")
    for i, (_, row) in enumerate(top20.head(10).iterrows(), start=1):
        print(
            f"  {i:2d}. {row['descriptor']}  "
            f"partial_rho={row['partial_rho_given_winner']:+.4f}  common_n={int(row['common_n'])}"
        )
    print()
    print("Named orthogonal candidates:")
    for name in NAMED_ORTHOGONAL_CANDIDATES:
        row = named_rows[name]
        if row is not None:
            print(f"  {name}: partial_rho={row['partial_rho_given_winner']:+.4f} common_n={int(row['common_n'])}")
    if recipe_row is not None:
        print(
            f"  {RECIPE_MOBILITY_PROXY}: rho_with_winner={recipe_row['rho_with_winner']:+.4f} "
            f"partial_rho={recipe_row['partial_rho_given_winner']:+.4f} common_n={int(recipe_row['common_n'])}"
        )


if __name__ == "__main__":
    main()
