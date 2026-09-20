"""Focused sanity tests for the POST-HOC nested cross-validation pipeline.

Kept separate from the confirmatory evaluation test modules: this exercises
exploratory, non-confirmatory code in `scripts/posthoc_nested_cv.py`, not
anything in `presage.evaluation`.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_MODULE_PATH = Path(__file__).resolve().parent.parent / "scripts" / "posthoc_nested_cv.py"
_spec = importlib.util.spec_from_file_location("posthoc_nested_cv", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
ncv = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ncv
_spec.loader.exec_module(ncv)


def _make_synthetic_frame(n, n_junk, seed, campaigns=None):
    rng = np.random.default_rng(seed)
    if campaigns is None:
        campaigns = np.array(["camp_a", "camp_b", "camp_c"])[rng.integers(0, 3, size=n)]

    signal1 = rng.normal(size=n)
    signal2 = rng.normal(size=n)
    y = signal1 + signal2 + 0.05 * rng.normal(size=n)

    feature1 = signal1 + 0.05 * rng.normal(size=n)  # near-perfect proxy for signal1
    feature2 = signal2 + 0.05 * rng.normal(size=n)  # near-perfect proxy for signal2, independent of feature1
    redundant2 = feature1 + 0.01 * rng.normal(size=n)  # redundant with feature1, no new info

    data = {"experiment_id": np.arange(n), "campaign": campaigns, "eta100_mV": y}
    data["feature1"] = feature1
    data["feature2"] = feature2
    data["redundant2"] = redundant2
    for j in range(n_junk):
        data[f"junk_{j}"] = rng.normal(size=n)
    return pd.DataFrame(data)


def test_outer_test_outcomes_cannot_change_selection_or_coefficients():
    frame = _make_synthetic_frame(n=80, n_junk=5, seed=0)
    candidates = ["feature1", "feature2", "redundant2"] + [f"junk_{j}" for j in range(5)]
    recipe_candidates = ["feature1"]

    train_idx = np.arange(0, 60)
    test_idx = np.arange(60, 80)
    train_frame = frame.iloc[train_idx]
    y_train = frame["eta100_mV"].to_numpy(dtype=float)[train_idx]

    test_frame_a = frame.iloc[test_idx].copy()
    result_a = ncv.run_fold(train_frame, test_frame_a, y_train, recipe_candidates, candidates)

    test_frame_b = frame.iloc[test_idx].copy()
    rng = np.random.default_rng(999)
    test_frame_b["eta100_mV"] = rng.normal(size=len(test_frame_b)) * 1000
    for col in candidates:
        test_frame_b[col] = rng.normal(size=len(test_frame_b)) * 1000
    result_b = ncv.run_fold(train_frame, test_frame_b, y_train, recipe_candidates, candidates)

    assert result_a["model_a_descriptor"] == result_b["model_a_descriptor"]
    assert result_a["model_b_descriptor"] == result_b["model_b_descriptor"]
    assert result_a["model_c_descriptor2"] == result_b["model_c_descriptor2"]
    assert np.array_equal(result_a["fit_a"]["coef"], result_b["fit_a"]["coef"])
    assert np.array_equal(result_a["fit_b"]["coef"], result_b["fit_b"]["coef"])
    assert np.array_equal(result_a["fit_c"]["coef"], result_b["fit_c"]["coef"])


def test_second_independent_feature_improves_held_out_performance():
    frame = _make_synthetic_frame(n=200, n_junk=3, seed=1)
    candidates = ["feature1", "feature2"] + [f"junk_{j}" for j in range(3)]
    recipe_candidates = ["feature1"]

    train_frame = frame.iloc[:150]
    test_frame = frame.iloc[150:]
    y_train = frame["eta100_mV"].to_numpy(dtype=float)[:150]
    y_test = frame["eta100_mV"].to_numpy(dtype=float)[150:]

    result = ncv.run_fold(train_frame, test_frame, y_train, recipe_candidates, candidates)
    assert result["model_c_descriptor2"] == "feature2"

    rho_b, _ = ncv.spearman(result["pred_b"], y_test)
    rho_c, _ = ncv.spearman(result["pred_c"], y_test)
    assert rho_c > rho_b + 0.1


def test_redundant_second_feature_gives_no_artificial_improvement():
    frame = _make_synthetic_frame(n=200, n_junk=3, seed=2)
    # Only feature1 and its redundant copy are candidates for feature 2 --
    # forces Model C to pick the redundant descriptor.
    candidates = ["feature1", "redundant2"]
    recipe_candidates = ["feature1"]

    train_frame = frame.iloc[:150]
    test_frame = frame.iloc[150:]
    y_train = frame["eta100_mV"].to_numpy(dtype=float)[:150]
    y_test = frame["eta100_mV"].to_numpy(dtype=float)[150:]

    result = ncv.run_fold(train_frame, test_frame, y_train, recipe_candidates, candidates)
    assert result["model_c_descriptor2"] == "redundant2"

    rho_b, _ = ncv.spearman(result["pred_b"], y_test)
    rho_c, _ = ncv.spearman(result["pred_c"], y_test)
    assert abs(rho_c - rho_b) < 0.05


def test_ecdf_transform_depends_only_on_training_snapshot():
    train_values = np.array([1.0, 3.0, 2.0, 2.0, 5.0])
    transform = ncv.ecdf_transform(train_values)

    baseline = transform(np.array([2.0, 4.0, 0.5]))

    train_values[:] = -999.0  # mutate the original array after transform is built
    mutated_call = transform(np.array([2.0, 4.0, 0.5]))
    assert np.allclose(baseline, mutated_call)

    # A value equal to a training point should land at its ECDF midpoint:
    # 1 value < 2.0, 2 values == 2.0, out of 5 -> (1 + 3)/2/5 = 0.4
    assert np.isclose(transform(np.array([2.0]))[0], 0.4)

    # NaN in, NaN out.
    assert np.isnan(transform(np.array([np.nan]))[0])


def test_b_and_c_common_row_comparison_uses_identical_held_out_rows():
    n = 40
    rng = np.random.default_rng(3)
    oof_b = rng.normal(size=n)
    oof_c = rng.normal(size=n)
    y = rng.normal(size=n)

    # Model B missing rows 0-4, Model C missing rows 3-9 -- deliberately
    # different missingness patterns.
    oof_b[:5] = np.nan
    oof_c[3:10] = np.nan

    common_mask = np.isfinite(oof_b) & np.isfinite(oof_c)
    expected_common_idx = set(range(10, n))
    assert set(np.flatnonzero(common_mask).tolist()) == expected_common_idx

    rho_b_common, n_b_common = ncv.spearman(oof_b[common_mask], y[common_mask])
    rho_c_common, n_c_common = ncv.spearman(oof_c[common_mask], y[common_mask])
    assert n_b_common == n_c_common == len(expected_common_idx)

    # Sanity: computing on the full (non-common) arrays gives a different n.
    rho_b_full, n_b_full = ncv.spearman(oof_b, y)
    assert n_b_full != n_b_common


def test_selection_respects_training_only_support_floor():
    n_train = 40
    floor = ncv.support_floor(n_train)
    assert floor == 30  # ceil(0.75 * 40)

    rng = np.random.default_rng(4)
    y = rng.normal(size=n_train)

    # `strong_but_sparse` has a near-perfect correlation with y but only 20
    # finite rows (< floor); `weak_but_supported` has a weaker correlation
    # but full support. The floor must reject the sparse one.
    strong_but_sparse = y + 0.01 * rng.normal(size=n_train)
    strong_but_sparse[20:] = np.nan

    weak_but_supported = 0.3 * y + rng.normal(size=n_train)

    frame = pd.DataFrame(
        {"strong_but_sparse": strong_but_sparse, "weak_but_supported": weak_but_supported}
    )
    candidates = ["strong_but_sparse", "weak_but_supported"]

    selected = ncv.select_best_single(frame, y, candidates, floor)
    assert selected is not None
    assert selected[0] == "weak_but_supported"
    assert selected[2] >= floor

    # Without the floor, the sparse-but-strong descriptor would win instead.
    selected_no_floor = ncv.select_best_single(frame, y, candidates, floor=0)
    assert selected_no_floor[0] == "strong_but_sparse"


def test_ties_are_handled_with_average_ranks_in_partial_correlation():
    n = 100
    rng = np.random.default_rng(5)
    w = rng.integers(0, 4, size=n).astype(float)  # heavy ties
    y = w + 0.01 * rng.normal(size=n)
    d = w + 0.01 * rng.normal(size=n)  # redundant with w -> partial rho near 0

    rho, common_n = ncv.partial_spearman_given_control(y, w, d)
    assert common_n == n
    assert abs(rho) < 0.2


def test_deterministic_seeds_reproduce_identical_outputs():
    frame = _make_synthetic_frame(n=90, n_junk=4, seed=6)
    candidates = ["feature1", "feature2", "redundant2"] + [f"junk_{j}" for j in range(4)]
    recipe_candidates = ["feature1"]
    y_all = frame["eta100_mV"].to_numpy(dtype=float)
    campaigns = frame["campaign"].to_numpy()

    result_1 = ncv.run_repeat(frame, y_all, campaigns, recipe_candidates, candidates, seed=42)
    result_2 = ncv.run_repeat(frame, y_all, campaigns, recipe_candidates, candidates, seed=42)

    assert np.array_equal(result_1["oof_a"], result_2["oof_a"], equal_nan=True)
    assert np.array_equal(result_1["oof_b"], result_2["oof_b"], equal_nan=True)
    assert np.array_equal(result_1["oof_c"], result_2["oof_c"], equal_nan=True)
    assert result_1["rho_a"] == result_2["rho_a"]
    assert result_1["rho_b"] == result_2["rho_b"]
    assert result_1["rho_c"] == result_2["rho_c"]
    for rec_1, rec_2 in zip(result_1["fold_records"], result_2["fold_records"]):
        assert rec_1["model_a_descriptor"] == rec_2["model_a_descriptor"]
        assert rec_1["model_b_descriptor"] == rec_2["model_b_descriptor"]
        assert rec_1["model_c_descriptor2"] == rec_2["model_c_descriptor2"]

    # A different seed must (for this well-separated synthetic case) still
    # be deterministic in itself, and fold assignment differs from seed 42.
    result_3 = ncv.run_repeat(frame, y_all, campaigns, recipe_candidates, candidates, seed=43)
    fold_of_42 = ncv.campaign_stratified_folds(campaigns, ncv.N_SPLITS, seed=42)
    fold_of_43 = ncv.campaign_stratified_folds(campaigns, ncv.N_SPLITS, seed=43)
    assert not np.array_equal(fold_of_42, fold_of_43)
    assert result_3 is not None  # exercised without error
