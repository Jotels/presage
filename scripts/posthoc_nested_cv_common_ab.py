"""POST-HOC exploratory nested cross-validation -- NOT confirmatory.

Tests, out of sample, whether a training-only-selected SECOND descriptor
improves held-out rank-agreement with eta100 beyond a single
training-only-selected descriptor. Runs strictly after the frozen
preregistered evaluation and after the earlier post-hoc scripts. This
script:

  * does NOT modify descriptor construction, the evaluation_v1 config, or
    any confirmatory or previous post-hoc output (it only reads them),
  * does NOT rerun the confirmatory permutation test,
  * does NOT use the globally-selected full-data winner, or the full-data
    `posthoc_partial_rank.csv` / `posthoc_orthogonality.csv` rankings, as a
    fixed feature or as a candidate-restriction anywhere in selection --
    every outer training fold reselects from the frozen primary-eligible
    candidate universe from scratch,
  * attaches no confirmatory p-value to anything computed here. This is
    retrospective nested cross-validation, not prospective validation.

Usage:
    PYTHONPATH=src uv run --frozen python scripts/posthoc_nested_cv.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from presage.evaluation.statistics import spearman  # noqa: E402

DESCRIPTORS_PATH = (
    REPO_ROOT
    / ".presage_runtime/production_v2/analysis/recipe_descriptors"
    / "experiment_descriptors.csv"
)
ASSOCIATIONS_PATH = (
    REPO_ROOT / ".presage_runtime/evaluation_v1/evaluation/descriptor_associations.csv"
)
OUTCOMES_PATH = REPO_ROOT / ".presage_runtime/evaluation_v1/outcomes/outcomes.csv"

OUTPUT_DIR = REPO_ROOT / ".presage_runtime/evaluation_v1/posthoc_nested_cv"
OUTPUT_DIR = OUTPUT_DIR.parent / "posthoc_nested_cv_common_ab"

N_SPLITS = 5
REPEAT_SEEDS = list(range(20260922, 20260932))  # 10 seeds
SUPPORT_FRACTION = 0.75
RECIPE_FAMILY = "recipe_scalar"


# --------------------------------------------------------------------------
# Training-only rank machinery
# --------------------------------------------------------------------------


def average_ranks(values: np.ndarray) -> np.ndarray:
    return np.asarray(stats.rankdata(values, method="average"), dtype=float)


def ecdf_transform(train_values: np.ndarray):
    """A rank/percentile transform derived ONLY from `train_values`.

    Returns a callable that maps any array of raw feature values (training
    or held-out) to a fractional-rank score in [0, 1], defined purely from a
    frozen, private snapshot of the training values -- never from whatever
    it is later applied to. NaN inputs map to NaN.
    """
    sorted_train = np.sort(np.asarray(train_values, dtype=float))
    n = sorted_train.size

    def transform(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        out = np.full(values.shape, np.nan)
        finite = np.isfinite(values)
        v = values[finite]
        idx_less = np.searchsorted(sorted_train, v, side="left")
        idx_leq = np.searchsorted(sorted_train, v, side="right")
        out[finite] = ((idx_less + idx_leq) / 2.0) / n
        return out

    return transform


def partial_spearman_given_control(
    y: np.ndarray, w: np.ndarray, d: np.ndarray
) -> tuple[float, int]:
    """Exact Spearman-style partial correlation of d with y given w, on the
    common finite subset of the three -- residualize-then-Pearson-on-ranks,
    never the algebraic three-correlation shortcut."""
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
    if resid_y.std() == 0.0 or resid_d.std() == 0.0:
        return float("nan"), n
    return float(np.corrcoef(resid_y, resid_d)[0, 1]), n


def support_floor(n_train: int) -> int:
    return math.ceil(SUPPORT_FRACTION * n_train)


# --------------------------------------------------------------------------
# Fold assignment -- deterministic, campaign-stratified, no sklearn
# dependency (scikit-learn is only a transitive dependency of this project;
# a hard import here would be fragile).
# --------------------------------------------------------------------------


def campaign_stratified_folds(
    campaigns: np.ndarray, n_splits: int, seed: int
) -> np.ndarray:
    """Assigns every row to exactly one of `n_splits` folds, independently
    permuting and round-robin-distributing each campaign's rows so every
    fold gets a proportional share of every campaign."""
    rng = np.random.default_rng(seed)
    fold_of = np.full(campaigns.shape[0], -1, dtype=int)
    for campaign in sorted(set(campaigns.tolist())):
        idx = np.flatnonzero(campaigns == campaign)
        idx = rng.permutation(idx)
        for position, row in enumerate(idx):
            fold_of[row] = position % n_splits
    assert (fold_of >= 0).all()
    return fold_of


# --------------------------------------------------------------------------
# Training-only descriptor selection
# --------------------------------------------------------------------------


def select_best_single(
    frame: pd.DataFrame, y_train: np.ndarray, candidates: list[str], floor: int
) -> tuple[str, float, int] | None:
    """Best abs(training Spearman rho) candidate meeting the support floor.
    Deterministic lexicographic tie-break by descriptor name."""
    results = []
    for name in candidates:
        x = frame[name].to_numpy(dtype=float)
        rho, n = spearman(x, y_train)
        if n >= floor and np.isfinite(rho):
            results.append((name, rho, n))
    if not results:
        return None
    results.sort(key=lambda r: (-abs(r[1]), r[0]))
    return results[0]


def select_best_second(
    frame: pd.DataFrame,
    y_train: np.ndarray,
    feature1_values: np.ndarray,
    candidates: list[str],
    floor: int,
) -> tuple[str, float, int] | None:
    """Best abs(partial Spearman rho | feature1) candidate meeting the
    support floor. Deterministic lexicographic tie-break by name."""
    results = []
    for name in candidates:
        d = frame[name].to_numpy(dtype=float)
        rho, n = partial_spearman_given_control(y_train, feature1_values, d)
        if n >= floor and np.isfinite(rho):
            results.append((name, rho, n))
    if not results:
        return None
    results.sort(key=lambda r: (-abs(r[1]), r[0]))
    return results[0]


# --------------------------------------------------------------------------
# Rank-linear model: fit on training-only ECDF ranks, predict on test
# --------------------------------------------------------------------------


def fit_rank_linear(y_train: np.ndarray, feature_arrays_train: list[np.ndarray]) -> dict | None:
    mask = np.isfinite(y_train)
    for f in feature_arrays_train:
        mask &= np.isfinite(f)
    n = int(mask.sum())
    if n < 4:
        return None
    y_sub = y_train[mask]
    transforms = []
    ranked_features = []
    for f in feature_arrays_train:
        f_sub = f[mask]
        transform = ecdf_transform(f_sub)
        transforms.append(transform)
        ranked_features.append(transform(f_sub))
    rank_y = ecdf_transform(y_sub)(y_sub)
    design = np.column_stack([np.ones(n), *ranked_features])
    coef, *_ = np.linalg.lstsq(design, rank_y, rcond=None)
    return {"coef": coef, "transforms": transforms, "n_fit": n}


def predict_rank_linear(fit: dict, feature_arrays_test: list[np.ndarray]) -> np.ndarray:
    n = feature_arrays_test[0].shape[0]
    transformed = [
        transform(f) for transform, f in zip(fit["transforms"], feature_arrays_test)
    ]
    design = np.column_stack([np.ones(n), *transformed])
    return design @ fit["coef"]


# --------------------------------------------------------------------------
# One fold: select A/B/C, fit, predict
# --------------------------------------------------------------------------


def run_fold(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    y_train: np.ndarray,
    recipe_candidates: list[str],
    all_candidates: list[str],
) -> dict:
    n_train = len(train_frame)
    floor = support_floor(n_train)

    sel_a = select_best_single(train_frame, y_train, recipe_candidates, floor)
    sel_b = select_best_single(train_frame, y_train, all_candidates, floor)
    if sel_a is None or sel_b is None:
        raise RuntimeError("no candidate met the training support floor -- cannot select")

    feature1_name = sel_b[0]
    feature1_train = train_frame[feature1_name].to_numpy(dtype=float)
    remaining = [c for c in all_candidates if c != feature1_name]
    sel_c2 = select_best_second(train_frame, y_train, feature1_train, remaining, floor)
    if sel_c2 is None:
        raise RuntimeError("no second-feature candidate met the training support floor")
    feature2_name = sel_c2[0]

    fit_a = fit_rank_linear(y_train, [train_frame[sel_a[0]].to_numpy(dtype=float)])
    fit_b = fit_rank_linear(y_train, [feature1_train])
    fit_c = fit_rank_linear(
        y_train, [feature1_train, train_frame[feature2_name].to_numpy(dtype=float)]
    )
    if fit_a is None or fit_b is None or fit_c is None:
        raise RuntimeError("insufficient finite training rows to fit a selected model")

    pred_a = predict_rank_linear(fit_a, [test_frame[sel_a[0]].to_numpy(dtype=float)])
    pred_b = predict_rank_linear(fit_b, [test_frame[feature1_name].to_numpy(dtype=float)])
    pred_c = predict_rank_linear(
        fit_c,
        [
            test_frame[feature1_name].to_numpy(dtype=float),
            test_frame[feature2_name].to_numpy(dtype=float),
        ],
    )

    return {
        "n_train": n_train,
        "floor": floor,
        "model_a_descriptor": sel_a[0],
        "model_a_train_rho": sel_a[1],
        "model_a_train_n": sel_a[2],
        "model_b_descriptor": feature1_name,
        "model_b_train_rho": sel_b[1],
        "model_b_train_n": sel_b[2],
        "model_c_descriptor2": feature2_name,
        "model_c_partial_rho": sel_c2[1],
        "model_c_common_n": sel_c2[2],
        "fit_a": fit_a,
        "fit_b": fit_b,
        "fit_c": fit_c,
        "pred_a": pred_a,
        "pred_b": pred_b,
        "pred_c": pred_c,
    }


# --------------------------------------------------------------------------
# One repeat: 5 folds, full out-of-fold coverage
# --------------------------------------------------------------------------


def run_repeat(
    valid_df: pd.DataFrame,
    y_all: np.ndarray,
    campaigns: np.ndarray,
    recipe_candidates: list[str],
    all_candidates: list[str],
    seed: int,
) -> dict:
    n = len(valid_df)
    fold_of = campaign_stratified_folds(campaigns, N_SPLITS, seed)

    oof_a = np.full(n, np.nan)
    oof_b = np.full(n, np.nan)
    oof_c = np.full(n, np.nan)
    fold_records = []

    for fold_id in range(N_SPLITS):
        test_idx = np.flatnonzero(fold_of == fold_id)
        train_idx = np.flatnonzero(fold_of != fold_id)
        train_frame = valid_df.iloc[train_idx]
        test_frame = valid_df.iloc[test_idx]
        y_train = y_all[train_idx]

        result = run_fold(train_frame, test_frame, y_train, recipe_candidates, all_candidates)
        oof_a[test_idx] = result["pred_a"]
        oof_b[test_idx] = result["pred_b"]
        oof_c[test_idx] = result["pred_c"]

        fold_records.append(
            {
                "seed": seed,
                "fold_id": fold_id,
                "n_train": result["n_train"],
                "n_test": len(test_idx),
                "floor": result["floor"],
                "model_a_descriptor": result["model_a_descriptor"],
                "model_a_train_rho": result["model_a_train_rho"],
                "model_b_descriptor": result["model_b_descriptor"],
                "model_b_train_rho": result["model_b_train_rho"],
                "model_c_descriptor2": result["model_c_descriptor2"],
                "model_c_partial_rho": result["model_c_partial_rho"],
                "model_c_common_n": result["model_c_common_n"],
                "fit_a_intercept": result["fit_a"]["coef"][0],
                "fit_a_slope": result["fit_a"]["coef"][1],
                "fit_b_intercept": result["fit_b"]["coef"][0],
                "fit_b_slope": result["fit_b"]["coef"][1],
                "fit_c_intercept": result["fit_c"]["coef"][0],
                "fit_c_slope1": result["fit_c"]["coef"][1],
                "fit_c_slope2": result["fit_c"]["coef"][2],
            }
        )

    rho_a, n_a = spearman(oof_a, y_all)
    rho_b, n_b = spearman(oof_b, y_all)
    rho_c, n_c = spearman(oof_c, y_all)

    common_mask = np.isfinite(oof_b) & np.isfinite(oof_c)
    rho_b_common, n_common = spearman(oof_b[common_mask], y_all[common_mask])
    rho_c_common, n_common_c = spearman(oof_c[common_mask], y_all[common_mask])
    assert n_common == n_common_c

    common_mask_ab = np.isfinite(oof_a) & np.isfinite(oof_b)
    rho_a_common_ab, n_common_ab = spearman(
        oof_a[common_mask_ab], y_all[common_mask_ab]
    )
    rho_b_common_ab, n_common_ab_b = spearman(
        oof_b[common_mask_ab], y_all[common_mask_ab]
    )
    assert n_common_ab == n_common_ab_b

    return {
        "seed": seed,
        "rho_a": rho_a,
        "n_a": n_a,
        "rho_b": rho_b,
        "n_b": n_b,
        "rho_c": rho_c,
        "n_c": n_c,
        "rho_b_common": rho_b_common,
        "rho_c_common": rho_c_common,
        "n_common": n_common,
        "rho_a_common_ab": rho_a_common_ab,
        "rho_b_common_ab": rho_b_common_ab,
        "n_common_ab": n_common_ab,
        "delta_b_minus_a_common": (
            rho_b_common_ab - rho_a_common_ab
            if np.isfinite(rho_b_common_ab) and np.isfinite(rho_a_common_ab)
            else float("nan")
        ),
        "delta_b_c_common": (
            rho_c_common - rho_b_common
            if np.isfinite(rho_c_common) and np.isfinite(rho_b_common)
            else float("nan")
        ),
        "delta_a_b": rho_b - rho_a if np.isfinite(rho_b) and np.isfinite(rho_a) else float("nan"),
        "fold_records": fold_records,
        "oof_a": oof_a,
        "oof_b": oof_b,
        "oof_c": oof_c,
    }


# --------------------------------------------------------------------------
# Leave-one-campaign-out diagnostic
# --------------------------------------------------------------------------


def run_loco(
    valid_df: pd.DataFrame,
    y_all: np.ndarray,
    campaigns: np.ndarray,
    recipe_candidates: list[str],
    all_candidates: list[str],
) -> list[dict]:
    results = []
    for campaign in sorted(set(campaigns.tolist())):
        test_mask = campaigns == campaign
        train_mask = ~test_mask
        train_frame = valid_df.iloc[np.flatnonzero(train_mask)]
        test_frame = valid_df.iloc[np.flatnonzero(test_mask)]
        y_train = y_all[train_mask]
        y_test = y_all[test_mask]

        fold = run_fold(train_frame, test_frame, y_train, recipe_candidates, all_candidates)

        rho_a, n_a = spearman(fold["pred_a"], y_test)
        rho_b, n_b = spearman(fold["pred_b"], y_test)
        rho_c, n_c = spearman(fold["pred_c"], y_test)

        results.append(
            {
                "held_out_campaign": campaign,
                "n_train": fold["n_train"],
                "n_test": len(test_frame),
                "model_a_descriptor": fold["model_a_descriptor"],
                "model_b_descriptor": fold["model_b_descriptor"],
                "model_c_descriptor2": fold["model_c_descriptor2"],
                "rho_a": rho_a,
                "n_a": n_a,
                "rho_b": rho_b,
                "n_b": n_b,
                "rho_c": rho_c,
                "n_c": n_c,
            }
        )
    return results


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def _refuse_if_exists(*paths: Path) -> None:
    existing = [p for p in paths if p.exists()]
    if existing:
        raise SystemExit(
            "refusing to overwrite existing post-hoc output(s): "
            + ", ".join(str(p) for p in existing)
        )


def _family_lookup(associations: pd.DataFrame) -> dict[str, str]:
    return dict(zip(associations["column_name"], associations["descriptor_family"]))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_csv = OUTPUT_DIR / "nested_cv_fold_selections.csv"
    repeat_csv = OUTPUT_DIR / "nested_cv_repeat_summary.csv"
    loco_csv = OUTPUT_DIR / "nested_cv_loco.csv"
    stability_csv = OUTPUT_DIR / "nested_cv_selection_stability.csv"
    summary_md = OUTPUT_DIR / "nested_cv_summary.md"
    _refuse_if_exists(fold_csv, repeat_csv, loco_csv, stability_csv, summary_md)

    for p in (DESCRIPTORS_PATH, ASSOCIATIONS_PATH, OUTCOMES_PATH):
        if not p.is_file():
            raise SystemExit(f"required input missing: {p}")

    descriptors = pd.read_csv(DESCRIPTORS_PATH)
    associations = pd.read_csv(ASSOCIATIONS_PATH)
    outcomes = pd.read_csv(OUTCOMES_PATH)

    merged = descriptors.merge(
        outcomes[["experiment_id", "eta100_mV"]],
        on="experiment_id",
        how="inner",
        validate="one_to_one",
    )
    valid_df = merged[np.isfinite(merged["eta100_mV"])].reset_index(drop=True)

    y_all = valid_df["eta100_mV"].to_numpy(dtype=float)
    campaigns = valid_df["campaign"].to_numpy()

    eligible_rows = associations[associations["primary_eligible"]]
    all_candidates = sorted(eligible_rows["column_name"].tolist())
    recipe_candidates = sorted(
        eligible_rows[eligible_rows["descriptor_family"] == RECIPE_FAMILY][
            "column_name"
        ].tolist()
    )
    family_of = _family_lookup(associations)

    if not recipe_candidates:
        raise SystemExit("no primary-eligible recipe_scalar descriptors found")

    print(f"valid-outcome experiments: {len(valid_df)}")
    print(f"primary-eligible candidates: {len(all_candidates)} (recipe_scalar: {len(recipe_candidates)})")

    # --- Outer nested CV, 10 repeats x 5 folds ---------------------------
    repeat_results = []
    all_fold_records = []
    for seed in REPEAT_SEEDS:
        result = run_repeat(valid_df, y_all, campaigns, recipe_candidates, all_candidates, seed)
        repeat_results.append(result)
        all_fold_records.extend(result["fold_records"])
        print(
            f"repeat seed={seed}: rho_A={result['rho_a']:+.4f} rho_B={result['rho_b']:+.4f} "
            f"rho_C={result['rho_c']:+.4f} (common delta B->C={result['delta_b_c_common']:+.4f})"
        )

    fold_df = pd.DataFrame(all_fold_records)
    fold_df.to_csv(fold_csv, index=False)

    repeat_summary_rows = [
        {
            "seed": r["seed"],
            "rho_a": r["rho_a"],
            "n_a": r["n_a"],
            "rho_b": r["rho_b"],
            "n_b": r["n_b"],
            "rho_c": r["rho_c"],
            "n_c": r["n_c"],
            "rho_b_common": r["rho_b_common"],
            "rho_c_common": r["rho_c_common"],
            "n_common": r["n_common"],
            "rho_a_common_ab": r["rho_a_common_ab"],
            "rho_b_common_ab": r["rho_b_common_ab"],
            "n_common_ab": r["n_common_ab"],
            "delta_b_minus_a_common": r["delta_b_minus_a_common"],
            "delta_b_c_common": r["delta_b_c_common"],
            "delta_a_b": r["delta_a_b"],
        }
        for r in repeat_results
    ]
    repeat_df = pd.DataFrame(repeat_summary_rows)
    repeat_df.to_csv(repeat_csv, index=False)

    # --- Selection stability ----------------------------------------------
    first_counts = fold_df["model_b_descriptor"].value_counts()
    second_counts = fold_df["model_c_descriptor2"].value_counts()
    n_folds_total = len(fold_df)

    stability_rows = []
    for name, count in first_counts.items():
        stability_rows.append(
            {
                "role": "first_descriptor",
                "descriptor": name,
                "family": family_of.get(name, "unknown"),
                "count": int(count),
                "fraction_of_folds": count / n_folds_total,
            }
        )
    for name, count in second_counts.items():
        stability_rows.append(
            {
                "role": "second_descriptor",
                "descriptor": name,
                "family": family_of.get(name, "unknown"),
                "count": int(count),
                "fraction_of_folds": count / n_folds_total,
            }
        )
    stability_df = pd.DataFrame(stability_rows).sort_values(
        ["role", "count", "descriptor"], ascending=[True, False, True]
    )
    stability_df.to_csv(stability_csv, index=False)

    first_family_counts = (
        fold_df["model_b_descriptor"].map(family_of).value_counts()
    )
    second_family_counts = (
        fold_df["model_c_descriptor2"].map(family_of).value_counts()
    )

    # --- Leave-one-campaign-out diagnostic ----------------------------------
    loco_results = run_loco(valid_df, y_all, campaigns, recipe_candidates, all_candidates)
    loco_df = pd.DataFrame(loco_results)
    loco_df.to_csv(loco_csv, index=False)

    # --- Aggregate headline numbers -----------------------------------------
    rho_a_vals = repeat_df["rho_a"].to_numpy(dtype=float)
    rho_b_vals = repeat_df["rho_b"].to_numpy(dtype=float)
    rho_c_vals = repeat_df["rho_c"].to_numpy(dtype=float)
    delta_bc_vals = repeat_df["delta_b_c_common"].to_numpy(dtype=float)
    delta_ab_vals = repeat_df["delta_a_b"].to_numpy(dtype=float)

    n_repeats_c_gt_b = int(np.sum(delta_bc_vals > 0))

    coverage_a = repeat_df["n_a"].mean() / len(valid_df)
    coverage_b = repeat_df["n_b"].mean() / len(valid_df)
    coverage_c = repeat_df["n_c"].mean() / len(valid_df)
    coverage_common = repeat_df["n_common"].mean() / len(valid_df)

    def _median_range(values: np.ndarray) -> tuple[float, float, float]:
        finite = values[np.isfinite(values)]
        return float(np.median(finite)), float(finite.min()), float(finite.max())

    med_a, min_a, max_a = _median_range(rho_a_vals)
    med_b, min_b, max_b = _median_range(rho_b_vals)
    med_c, min_c, max_c = _median_range(rho_c_vals)
    med_delta_bc, _, _ = _median_range(delta_bc_vals)
    med_delta_ab, _, _ = _median_range(delta_ab_vals)

    coef_a_intercept = fold_df["fit_a_intercept"].to_numpy(dtype=float)
    coef_a_slope = fold_df["fit_a_slope"].to_numpy(dtype=float)
    coef_b_intercept = fold_df["fit_b_intercept"].to_numpy(dtype=float)
    coef_b_slope = fold_df["fit_b_slope"].to_numpy(dtype=float)
    coef_c_intercept = fold_df["fit_c_intercept"].to_numpy(dtype=float)
    coef_c_slope1 = fold_df["fit_c_slope1"].to_numpy(dtype=float)
    coef_c_slope2 = fold_df["fit_c_slope2"].to_numpy(dtype=float)

    def _summ(values: np.ndarray) -> str:
        return f"median={np.median(values):+.4f}, range=[{values.min():+.4f}, {values.max():+.4f}]"

    lines: list[str] = []
    lines.append("# Post-hoc nested cross-validation: does a second descriptor help?")
    lines.append("")
    lines.append(
        "**Status: exploratory, non-confirmatory retrospective nested "
        "cross-validation.** No descriptor factory, evaluation config/code, "
        "or the confirmatory permutation test was touched or rerun. The "
        "globally-selected full-data winner and the full-data "
        "`posthoc_partial_rank.csv` / `posthoc_orthogonality.csv` rankings "
        "were never used as a fixed feature or to restrict candidates -- "
        "every outer training fold reselects Model A, B, and C's features "
        "from the frozen primary-eligible candidate universe from scratch, "
        "using only that fold's training rows. No test-fold eta100 value "
        "enters selection, rank transforms, or fitting. No classical "
        "p-value is attached to any of the 50 dependent outer-fold results."
    )
    lines.append("")
    lines.append(f"Valid-outcome experiments: {len(valid_df)}")
    lines.append(
        f"Primary-eligible candidates: {len(all_candidates)} "
        f"(recipe_scalar: {len(recipe_candidates)})"
    )
    lines.append(f"Outer design: {N_SPLITS}-fold x {len(REPEAT_SEEDS)} repeats = "
                 f"{N_SPLITS * len(REPEAT_SEEDS)} outer folds")
    lines.append(f"Repeat seeds: {REPEAT_SEEDS}")
    lines.append("")
    lines.append("## Pooled out-of-fold Spearman rho, by repeat (10 repeats)")
    lines.append("")
    lines.append(f"- Model A (recipe-only single descriptor): {_summ(rho_a_vals)}")
    lines.append(f"- Model B (unrestricted single descriptor): {_summ(rho_b_vals)}")
    lines.append(f"- Model C (unrestricted + partial-rank second descriptor): {_summ(rho_c_vals)}")
    lines.append("")
    lines.append("## B -> C (common held-out rows only, per repeat)")
    lines.append("")
    lines.append(f"- median delta = {med_delta_bc:+.4f}")
    lines.append(f"- repeats with C > B: {n_repeats_c_gt_b} / {len(REPEAT_SEEDS)}")
    lines.append("")
    lines.append("## A -> B")
    lines.append("")
    lines.append(f"- median delta = {med_delta_ab:+.4f}")
    lines.append("")
    lines.append("## Prediction coverage (mean fraction of valid-outcome rows predicted)")
    lines.append("")
    lines.append(f"- Model A: {coverage_a:.4f}")
    lines.append(f"- Model B: {coverage_b:.4f}")
    lines.append(f"- Model C: {coverage_c:.4f}")
    lines.append(f"- B/C common rows: {coverage_common:.4f}")
    lines.append("")
    lines.append("## Selection stability across the 50 outer folds")
    lines.append("")
    lines.append("Most frequently selected FIRST descriptor (Model B / Model C feature 1):")
    lines.append("")
    for name, count in first_counts.head(10).items():
        lines.append(f"- `{name}` ({family_of.get(name, 'unknown')}): {int(count)}/{n_folds_total}")
    lines.append("")
    lines.append("First-descriptor family frequency:")
    lines.append("")
    for family, count in first_family_counts.items():
        lines.append(f"- {family}: {int(count)}/{n_folds_total}")
    lines.append("")
    lines.append("Most frequently selected SECOND descriptor (Model C feature 2):")
    lines.append("")
    for name, count in second_counts.head(10).items():
        lines.append(f"- `{name}` ({family_of.get(name, 'unknown')}): {int(count)}/{n_folds_total}")
    lines.append("")
    lines.append("Second-descriptor family frequency:")
    lines.append("")
    for family, count in second_family_counts.items():
        lines.append(f"- {family}: {int(count)}/{n_folds_total}")
    lines.append("")
    lines.append("## Coefficient summaries across the 50 outer folds")
    lines.append("")
    lines.append(f"- Model A intercept: {_summ(coef_a_intercept)}")
    lines.append(f"- Model A slope: {_summ(coef_a_slope)}")
    lines.append(f"- Model B intercept: {_summ(coef_b_intercept)}")
    lines.append(f"- Model B slope: {_summ(coef_b_slope)}")
    lines.append(f"- Model C intercept: {_summ(coef_c_intercept)}")
    lines.append(f"- Model C slope (feature 1): {_summ(coef_c_slope1)}")
    lines.append(f"- Model C slope (feature 2): {_summ(coef_c_slope2)}")
    lines.append("")
    lines.append(
        "## Leave-one-campaign-out diagnostic (low-N distribution-shift "
        "diagnostic, NOT confirmatory evidence)"
    )
    lines.append("")
    lines.append(
        "| held-out campaign | n_train | n_test | model A | model B | model C feature 2 | "
        "rho_A (n) | rho_B (n) | rho_C (n) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in loco_results:
        lines.append(
            f"| {row['held_out_campaign']} | {row['n_train']} | {row['n_test']} | "
            f"`{row['model_a_descriptor']}` | `{row['model_b_descriptor']}` | "
            f"`{row['model_c_descriptor2']}` | "
            f"{row['rho_a']:+.4f} ({row['n_a']}) | {row['rho_b']:+.4f} ({row['n_b']}) | "
            f"{row['rho_c']:+.4f} ({row['n_c']}) |"
        )
    lines.append("")

    summary_md.write_text("\n".join(lines))

    print()
    print(f"wrote {fold_csv} ({len(fold_df)} rows)")
    print(f"wrote {repeat_csv} ({len(repeat_df)} rows)")
    print(f"wrote {loco_csv} ({len(loco_df)} rows)")
    print(f"wrote {stability_csv} ({len(stability_df)} rows)")
    print(f"wrote {summary_md}")
    print()
    print(f"Model A: {_summ(rho_a_vals)}")
    print(f"Model B: {_summ(rho_b_vals)}")
    print(f"Model C: {_summ(rho_c_vals)}")
    print(f"B->C common-row median delta: {med_delta_bc:+.4f} ({n_repeats_c_gt_b}/{len(REPEAT_SEEDS)} repeats improved)")
    print(f"A->B median delta: {med_delta_ab:+.4f}")


if __name__ == "__main__":
    main()
