"""The selection-aware search: exact values, determinism, and the null.

Everything here is synthetic. The point of the primary test is that the
null distribution belongs to the WHOLE search, so these tests check the
arithmetic of the statistic, that permutation respects campaign structure,
and that a library of pure noise does not look significant.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from presage.evaluation import statistics as st


def test_spearman_matches_scipy_on_a_tiny_dataset():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 1.0, 4.0, 3.0, 5.0])
    rho, n = st.spearman(x, y)
    assert n == 5
    assert rho == pytest.approx(stats.spearmanr(x, y).statistic)
    # Hand-computable: d = [1,-1,1,-1,0] -> sum d^2 = 4, rho = 1 - 6*4/120.
    assert rho == pytest.approx(1 - 6 * 4 / (5 * (25 - 1)))


def test_spearman_is_perfect_under_a_monotone_transform():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert st.spearman(x, np.exp(x))[0] == pytest.approx(1.0)
    assert st.spearman(x, -np.exp(x))[0] == pytest.approx(-1.0)


def test_spearman_uses_only_pairwise_finite_observations():
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    y = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
    rho, n = st.spearman(x, y)
    assert n == 3
    assert rho == pytest.approx(1.0)


def test_kendall_tau_b_matches_scipy():
    rng = np.random.default_rng(3)
    x = rng.normal(size=30)
    y = rng.normal(size=30)
    tau, n = st.kendall_tau_b(x, y)
    assert n == 30
    assert tau == pytest.approx(stats.kendalltau(x, y, variant="b").statistic)


def test_the_fast_search_agrees_with_brute_force():
    rng = np.random.default_rng(11)
    values = rng.normal(size=(60, 25))
    values[np.unravel_index(rng.choice(60 * 25, 90, replace=False), values.shape)] = (
        np.nan
    )
    y = rng.normal(size=60)
    y[[4, 17]] = np.nan
    space = st.build_search_space(
        values, [f"d{i}" for i in range(25)], np.isfinite(y)
    )
    np.testing.assert_allclose(
        space.evaluate(y), st.brute_force_rho(values, y), rtol=0, atol=1e-12
    )


def test_batched_evaluation_matches_single_evaluation():
    rng = np.random.default_rng(5)
    values = rng.normal(size=(40, 12))
    ys = rng.normal(size=(40, 7))
    space = st.build_search_space(
        values, [f"d{i}" for i in range(12)], np.ones(40, dtype=bool)
    )
    batch = space.evaluate_many(ys)
    for column in range(ys.shape[1]):
        np.testing.assert_allclose(
            batch[:, column], space.evaluate(ys[:, column]), atol=1e-12
        )


# --- Permutation structure -------------------------------------------------


def test_permutation_never_moves_a_value_across_campaigns():
    y = np.array([1.0, 2.0, 3.0, 10.0, 20.0, np.nan])
    campaigns = np.array(["A", "A", "A", "B", "B", "B"])
    blocks = st.campaign_blocks(campaigns, np.isfinite(y))
    rng = np.random.default_rng(0)
    for _ in range(50):
        permuted = st.permute_within_campaigns(y, blocks, rng)
        assert sorted(permuted[:3]) == [1.0, 2.0, 3.0]
        assert sorted(permuted[3:5]) == [10.0, 20.0]
        assert np.isnan(permuted[5])


def test_permutation_is_deterministic_under_a_fixed_seed():
    y = np.arange(12, dtype=float)
    campaigns = np.array(["A"] * 6 + ["B"] * 6)
    blocks = st.campaign_blocks(campaigns, np.isfinite(y))
    first = st.permute_within_campaigns(y, blocks, np.random.default_rng(7))
    second = st.permute_within_campaigns(y, blocks, np.random.default_rng(7))
    np.testing.assert_array_equal(first, second)


def test_missing_outcomes_stay_missing_and_are_never_imputed():
    y = np.array([1.0, np.nan, 3.0, np.nan])
    campaigns = np.array(["A", "A", "A", "A"])
    blocks = st.campaign_blocks(campaigns, np.isfinite(y))
    permuted = st.permute_within_campaigns(y, blocks, np.random.default_rng(1))
    assert np.isnan(permuted[[1, 3]]).all()
    assert sorted(permuted[[0, 2]]) == [1.0, 3.0]


# --- The primary test -------------------------------------------------------


def _primary(values, y, campaigns, **kwargs):
    options = {
        "min_paired_n": 3,
        "n_permutations": 200,
        "seed": 20260920,
    }
    options.update(kwargs)
    return st.run_primary_test(
        values=values,
        descriptor_ids=[f"d{i:03d}" for i in range(values.shape[1])],
        y=y,
        campaigns=campaigns,
        **options,
    )


def test_the_paired_n_floor_removes_sparse_descriptors():
    rng = np.random.default_rng(2)
    values = rng.normal(size=(40, 4))
    values[5:, 1] = np.nan  # only 5 paired observations
    y = rng.normal(size=40)
    campaigns = np.array(["A"] * 40)
    result = _primary(values, y, campaigns, min_paired_n=30)
    assert result.paired_n[1] == 5
    assert not result.eligible[1]
    assert result.eligible[[0, 2, 3]].all()
    assert result.best_index != 1


def test_the_maximum_is_over_absolute_rho_with_a_lexicographic_tie_break():
    # Two descriptors with exactly opposite, perfect association.
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    values = np.column_stack([y, -y, np.array([1.0, 1, 2, 2, 3, 3])])
    campaigns = np.array(["A"] * 6)
    result = _primary(values, y, campaigns, n_permutations=50)
    assert result.t_obs == pytest.approx(1.0)
    # d000 (+1) and d001 (-1) tie on |rho|; the smaller id wins.
    assert result.best_index == 0
    assert result.rho[0] == pytest.approx(1.0)
    assert result.rho[1] == pytest.approx(-1.0)


def test_the_global_p_value_uses_the_plus_one_correction():
    rng = np.random.default_rng(9)
    values = rng.normal(size=(30, 5))
    y = rng.normal(size=30)
    campaigns = np.array(["A"] * 15 + ["B"] * 15)
    result = _primary(values, y, campaigns, n_permutations=100)
    expected = (1 + int((result.null >= result.t_obs).sum())) / 101
    assert result.p_global == pytest.approx(expected)
    assert result.p_global >= 1 / 101


def test_fwer_p_values_use_the_same_max_statistic_null():
    rng = np.random.default_rng(13)
    values = rng.normal(size=(40, 8))
    y = rng.normal(size=40)
    campaigns = np.array(["A"] * 20 + ["B"] * 20)
    result = _primary(values, y, campaigns, n_permutations=150)
    for index in range(8):
        if not result.eligible[index]:
            continue
        expected = (
            1 + int((result.null >= abs(result.rho[index])).sum())
        ) / 151
        assert result.p_fwer[index] == pytest.approx(expected)
    # The winner's FWER p equals the global p by construction.
    assert result.p_fwer[result.best_index] == pytest.approx(result.p_global)


def test_a_strong_planted_descriptor_is_detected():
    rng = np.random.default_rng(21)
    n = 90
    y = rng.normal(size=n)
    values = rng.normal(size=(n, 40))
    values[:, 17] = y + 0.05 * rng.normal(size=n)  # nearly perfect
    campaigns = np.array(["A"] * 45 + ["B"] * 45)
    result = _primary(values, y, campaigns, n_permutations=400, min_paired_n=10)
    assert result.best_index == 17
    assert result.t_obs > 0.9
    assert result.p_global == pytest.approx(1 / 401)


def test_a_library_of_pure_noise_is_not_systematically_significant():
    """The whole point of the max-statistic null."""
    significant = 0
    trials = 12
    for trial in range(trials):
        rng = np.random.default_rng(1000 + trial)
        n = 60
        y = rng.normal(size=n)
        values = rng.normal(size=(n, 120))
        campaigns = np.array(["A"] * 30 + ["B"] * 30)
        result = _primary(
            values, y, campaigns, n_permutations=200, min_paired_n=10
        )
        # Every descriptor is noise, yet max|rho| is always large...
        assert result.t_obs > 0.2
        # ...and the selection-aware p-value knows it.
        if result.p_global <= 0.05:
            significant += 1
    assert significant <= 2, f"{significant}/{trials} false positives"


def test_the_whole_primary_test_is_reproducible():
    rng = np.random.default_rng(31)
    values = rng.normal(size=(50, 10))
    y = rng.normal(size=50)
    campaigns = np.array(["A"] * 25 + ["B"] * 25)
    first = _primary(values, y, campaigns, n_permutations=120)
    second = _primary(values, y, campaigns, n_permutations=120)
    np.testing.assert_array_equal(first.null, second.null)
    assert first.p_global == second.p_global
    assert first.best_index == second.best_index


def test_batching_does_not_change_the_null():
    rng = np.random.default_rng(41)
    values = rng.normal(size=(30, 6))
    y = rng.normal(size=30)
    campaigns = np.array(["A"] * 30)
    small = st.run_primary_test(
        values=values, descriptor_ids=[f"d{i}" for i in range(6)], y=y,
        campaigns=campaigns, min_paired_n=3, n_permutations=60,
        seed=20260920, batch_size=1,
    )
    large = st.run_primary_test(
        values=values, descriptor_ids=[f"d{i}" for i in range(6)], y=y,
        campaigns=campaigns, min_paired_n=3, n_permutations=60,
        seed=20260920, batch_size=60,
    )
    np.testing.assert_allclose(small.null, large.null, atol=1e-12)


# --- Secondary --------------------------------------------------------------


def test_stratified_bootstrap_preserves_campaign_sample_sizes(monkeypatch):
    campaigns = np.array(["A"] * 10 + ["B"] * 5)
    seen: list[np.ndarray] = []
    real_spearman = st.spearman

    def spy(x, y):
        seen.append(x.copy())
        return real_spearman(x, y)

    monkeypatch.setattr(st, "spearman", spy)
    rng = np.random.default_rng(0)
    st.stratified_bootstrap_ci(
        x=rng.normal(size=15), y=rng.normal(size=15), campaigns=campaigns,
        n_replicates=20, seed=20260921,
    )
    assert seen
    assert all(sample.size == 15 for sample in seen)


def test_bootstrap_is_deterministic_and_brackets_a_strong_association():
    rng = np.random.default_rng(6)
    n = 60
    y = rng.normal(size=n)
    x = y + 0.1 * rng.normal(size=n)
    campaigns = np.array(["A"] * 30 + ["B"] * 30)
    first = st.stratified_bootstrap_ci(
        x=x, y=y, campaigns=campaigns, n_replicates=300, seed=20260921
    )
    second = st.stratified_bootstrap_ci(
        x=x, y=y, campaigns=campaigns, n_replicates=300, seed=20260921
    )
    assert first == second
    low, high, used = first
    assert used == 300
    assert 0.5 < low < high <= 1.0


def test_bootstrap_pool_is_sized_by_valid_outcomes_not_total_rows(monkeypatch):
    """The per-campaign resampling pool must be sized by the count of
    FINITE-y rows in that campaign, not by its total row count."""
    campaigns = np.array(["A"] * 15)
    y = np.concatenate(
        [np.full(5, np.nan), np.random.default_rng(0).normal(size=10)]
    )
    x = np.random.default_rng(1).normal(size=15)
    seen: list[np.ndarray] = []
    real_spearman = st.spearman

    def spy(x_arg, y_arg):
        seen.append(x_arg.copy())
        return real_spearman(x_arg, y_arg)

    monkeypatch.setattr(st, "spearman", spy)
    st.stratified_bootstrap_ci(x=x, y=y, campaigns=campaigns, n_replicates=10, seed=1)
    assert seen
    # 10 of the 15 rows have a finite y; every replicate must draw exactly
    # that many, never the full 15-row campaign.
    assert all(sample.size == 10 for sample in seen)


def test_bootstrap_ignores_appended_missing_outcome_experiments():
    """Appending experiments with y=NaN must not change the CI or the
    effective per-campaign sample sizes the bootstrap draws from -- a
    missing-outcome experiment must never enter a replicate."""
    rng = np.random.default_rng(50)
    n_core = 40
    campaigns_core = np.array(["A"] * 20 + ["B"] * 20)
    y_core = rng.normal(size=n_core)
    x_core = y_core + 0.05 * rng.normal(size=n_core)

    baseline = st.stratified_bootstrap_ci(
        x=x_core,
        y=y_core,
        campaigns=campaigns_core,
        n_replicates=300,
        seed=20260921,
    )

    # 15 more experiments with NO valid outcome and arbitrary (even
    # extreme) x values, split across both campaigns.
    rng_extra = np.random.default_rng(51)
    x_extra = rng_extra.normal(size=15) * 100.0
    y_extra = np.full(15, np.nan)
    campaigns_extra = np.array(["A"] * 8 + ["B"] * 7)

    x_full = np.concatenate([x_core, x_extra])
    y_full = np.concatenate([y_core, y_extra])
    campaigns_full = np.concatenate([campaigns_core, campaigns_extra])

    extended = st.stratified_bootstrap_ci(
        x=x_full,
        y=y_full,
        campaigns=campaigns_full,
        n_replicates=300,
        seed=20260921,
    )
    assert extended == baseline


def test_the_top_tail_is_exactly_the_lowest_twenty_percent():
    y = np.arange(20, dtype=float)  # 20 finite values
    mask = st.top_tail_mask(y, 0.20)
    assert int(mask.sum()) == 4
    assert set(np.flatnonzero(mask)) == {0, 1, 2, 3}


def test_the_top_tail_ignores_missing_outcomes_when_sizing_itself():
    y = np.array([0.0, 1.0, np.nan, 2.0, 3.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    mask = st.top_tail_mask(y, 0.20)  # 10 finite -> 2 selected
    assert int(mask.sum()) == 2
    assert set(np.flatnonzero(mask)) == {0, 1}
    assert not mask[[2, 5]].any()


def test_roc_auc_is_one_for_a_perfect_separator_and_half_for_noise():
    scores = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    positive = np.array([True, True, False, False, False])
    auc, n_pos, n_neg = st.roc_auc(scores, positive)
    assert (n_pos, n_neg) == (2, 3)
    assert auc == pytest.approx(1.0)
    tied = st.roc_auc(np.ones(5), positive)[0]
    assert tied == pytest.approx(0.5)
