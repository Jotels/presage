"""Focused sanity tests for the POST-HOC partial-rank implementation.

Kept deliberately separate from the confirmatory evaluation test modules
(`tests/test_evaluation_*.py`): this exercises exploratory, non-confirmatory
code in `scripts/posthoc_incremental_analysis.py`, not anything in
`presage.evaluation`.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

_MODULE_PATH = Path(__file__).resolve().parent.parent / "scripts" / "posthoc_incremental_analysis.py"
_spec = importlib.util.spec_from_file_location("posthoc_incremental_analysis", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
posthoc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = posthoc
_spec.loader.exec_module(posthoc)

partial_spearman_given_control = posthoc.partial_spearman_given_control
average_ranks = posthoc.average_ranks


def test_candidate_redundant_with_winner_has_near_zero_partial_rho():
    rng = np.random.default_rng(0)
    n = 300
    w = rng.normal(size=n)
    y = w + 0.1 * rng.normal(size=n)
    d = w + 0.1 * rng.normal(size=n)  # candidate carries no info beyond w

    rho, common_n = partial_spearman_given_control(y, w, d)

    assert common_n == n
    assert abs(rho) < 0.1


def test_candidate_with_independent_signal_stays_clearly_nonzero():
    rng = np.random.default_rng(1)
    n = 300
    w = rng.normal(size=n)
    independent = rng.normal(size=n)
    y = w + independent + 0.05 * rng.normal(size=n)
    d = independent + 0.05 * rng.normal(size=n)  # shares independent signal with y, not w

    rho, common_n = partial_spearman_given_control(y, w, d)

    assert common_n == n
    assert abs(rho) > 0.5


def test_uses_candidate_specific_common_finite_subset():
    n = 50
    rng = np.random.default_rng(2)
    w = rng.normal(size=n)
    y = w + rng.normal(size=n) * 0.1

    d_all_finite = rng.normal(size=n)
    rho_full, n_full = partial_spearman_given_control(y, w, d_all_finite)
    assert n_full == n

    d_with_nan = d_all_finite.copy()
    nan_idx = np.array([3, 10, 25, 41, 47])
    d_with_nan[nan_idx] = np.nan
    rho_partial, n_partial = partial_spearman_given_control(y, w, d_with_nan)
    assert n_partial == n - len(nan_idx)

    mask = np.ones(n, dtype=bool)
    mask[nan_idx] = False
    rho_expected, n_expected = partial_spearman_given_control(
        y[mask], w[mask], d_all_finite[mask]
    )
    assert n_partial == n_expected
    assert rho_partial == rho_expected
    assert rho_partial != rho_full  # dropping rows must actually change the subset used

    # Also confirm a NaN in y or w drops that row from the common subset.
    y_with_nan = y.copy()
    y_with_nan[0] = np.nan
    _, n_y_nan = partial_spearman_given_control(y_with_nan, w, d_all_finite)
    assert n_y_nan == n - 1

    w_with_nan = w.copy()
    w_with_nan[0] = np.nan
    _, n_w_nan = partial_spearman_given_control(y, w_with_nan, d_all_finite)
    assert n_w_nan == n - 1


def test_ties_are_handled_with_average_ranks():
    values = np.array([1.0, 2.0, 2.0, 2.0, 5.0])
    ranks = average_ranks(values)
    # positions 1,2,3 (0-indexed) are tied for ranks 2,3,4 -> average 3.0
    assert np.allclose(ranks, [1.0, 3.0, 3.0, 3.0, 5.0])

    # A partial correlation computed on heavily-tied integer-valued data
    # must not crash and must still respect the redundant-candidate case.
    rng = np.random.default_rng(3)
    n = 200
    w = rng.integers(0, 5, size=n).astype(float)  # many ties
    y = w + rng.normal(scale=0.01, size=n)
    d = w + rng.normal(scale=0.01, size=n)

    rho, common_n = partial_spearman_given_control(y, w, d)
    assert common_n == n
    assert abs(rho) < 0.2
