"""Rank statistics and the selection-aware permutation null.

THE QUESTION THIS ANSWERS. Not "is descriptor j associated with eta100" --
with thousands of frozen descriptors, something will always look associated.
The question is whether the BEST association found by searching the whole
frozen library is larger than searching that same library would produce by
chance. So the null distribution is built for the entire search procedure:
every permutation re-runs the complete search and keeps only its maximum.

WHY PERMUTATION IS WITHIN CAMPAIGN. The three campaigns are sequential
optimization runs with their own recipe and outcome distributions. Shuffling
globally would break that structure too, and a descriptor that merely tracks
"which campaign" would then look significant. Permuting inside each campaign
destroys exactly the experiment-level descriptor/outcome link under test and
nothing else.

NOTHING HERE IS FITTED. No coefficient, no model, no descriptor selected by
its relation to the outcome. Eligibility is decided on coverage alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged, as Spearman requires."""
    return np.asarray(stats.rankdata(values, method="average"), dtype=float)


def _standardize(ranks: np.ndarray) -> np.ndarray | None:
    """Centre and scale so a Pearson correlation becomes a dot product."""
    centred = ranks - ranks.mean()
    norm = float(np.sqrt((centred**2).sum()))
    if norm == 0.0:
        return None  # every value tied: no correlation is defined
    return np.asarray(centred / norm, dtype=float)


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Spearman rho over the pairwise-finite observations, and that count."""
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3:
        return float("nan"), n
    zx = _standardize(average_ranks(x[mask]))
    zy = _standardize(average_ranks(y[mask]))
    if zx is None or zy is None:
        return float("nan"), n
    return float(np.dot(zx, zy)), n


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Kendall tau-b over the pairwise-finite observations."""
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3:
        return float("nan"), n
    tau = stats.kendalltau(x[mask], y[mask], variant="b")
    return float(tau.statistic), n


def roc_auc(scores: np.ndarray, positive: np.ndarray) -> tuple[float, int, int]:
    """Rank-based AUC: P(score of a positive > score of a negative).

    Ties contribute 0.5, via the Mann-Whitney identity. Returns
    `(auc, n_positive, n_negative)`.
    """
    mask = np.isfinite(scores)
    scores = scores[mask]
    positive = positive[mask]
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), n_pos, n_neg
    ranks = average_ranks(scores)
    rank_sum = float(ranks[positive].sum())
    u = rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg)), n_pos, n_neg


# --- The search, vectorized over descriptors -------------------------------


@dataclass(frozen=True)
class _MaskGroup:
    """Descriptors sharing one finite-value pattern.

    Grouping matters because descriptor ranks never change under permutation
    -- only the outcome does -- so each group's standardized descriptor ranks
    are computed ONCE and every permutation is then a matrix product.
    """

    rows: np.ndarray  # indices of experiments finite for this group
    columns: np.ndarray  # indices into the descriptor list
    standardized: np.ndarray  # (n_rows, n_columns)


@dataclass
class SearchSpace:
    """Precomputed descriptor ranks for one fixed outcome-missingness pattern.

    `evaluate` turns any outcome vector into the full vector of Spearman rho,
    which is all the primary test needs.
    """

    descriptor_ids: list[str]
    paired_n: np.ndarray
    groups: list[_MaskGroup]
    n_experiments: int

    def evaluate(self, y: np.ndarray) -> np.ndarray:
        """Spearman rho of every descriptor against `y`."""
        return self.evaluate_many(y[:, None])[:, 0]

    def evaluate_many(self, ys: np.ndarray) -> np.ndarray:
        """Spearman rho for a BATCH of outcome vectors, shape (n_desc, n_y)."""
        out = np.full((len(self.descriptor_ids), ys.shape[1]), np.nan)
        for group in self.groups:
            subset = ys[group.rows, :]
            standardized = np.empty_like(subset, dtype=float)
            usable = np.ones(subset.shape[1], dtype=bool)
            for column in range(subset.shape[1]):
                zy = _standardize(average_ranks(subset[:, column]))
                if zy is None:
                    usable[column] = False
                    standardized[:, column] = 0.0
                else:
                    standardized[:, column] = zy
            rho = group.standardized.T @ standardized
            rho[:, ~usable] = np.nan
            out[np.ix_(group.columns, np.arange(ys.shape[1]))] = rho
        return out


def build_search_space(
    values: np.ndarray, descriptor_ids: list[str], outcome_finite: np.ndarray
) -> SearchSpace:
    """Prepare the descriptor side of the search.

    `outcome_finite` fixes which experiments can ever contribute. It depends
    only on WHICH outcomes exist, never on their values, and permutation
    never changes it -- so the pairwise-finite masks, and therefore the
    descriptor ranks, are identical across every permutation.
    """
    n_experiments, n_descriptors = values.shape
    finite = np.isfinite(values) & outcome_finite[:, None]
    paired_n = finite.sum(axis=0).astype(int)

    by_pattern: dict[bytes, list[int]] = {}
    for column in range(n_descriptors):
        by_pattern.setdefault(finite[:, column].tobytes(), []).append(column)

    groups: list[_MaskGroup] = []
    for key, columns in sorted(by_pattern.items()):
        mask = np.frombuffer(key, dtype=bool)
        rows = np.flatnonzero(mask)
        if rows.size < 3:
            continue
        block = np.empty((rows.size, len(columns)))
        keep: list[int] = []
        for column in columns:
            zx = _standardize(average_ranks(values[rows, column]))
            if zx is None:
                continue  # constant on its own support: rho undefined
            block[:, len(keep)] = zx
            keep.append(column)
        if not keep:
            continue
        groups.append(
            _MaskGroup(
                rows=rows,
                columns=np.asarray(keep, dtype=int),
                standardized=block[:, : len(keep)],
            )
        )
    return SearchSpace(
        descriptor_ids=descriptor_ids,
        paired_n=paired_n,
        groups=groups,
        n_experiments=n_experiments,
    )


# --- Within-campaign permutation -------------------------------------------


def campaign_blocks(campaigns: np.ndarray, finite: np.ndarray) -> list[np.ndarray]:
    """Row indices with a finite outcome, grouped by campaign, sorted."""
    blocks = []
    for campaign in sorted(set(campaigns.tolist())):
        rows = np.flatnonzero((campaigns == campaign) & finite)
        if rows.size:
            blocks.append(rows)
    return blocks


def permute_within_campaigns(
    y: np.ndarray, blocks: list[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Shuffle the finite outcomes inside each campaign, nowhere else."""
    out = y.copy()
    for rows in blocks:
        out[rows] = y[rng.permutation(rows)]
    return out


@dataclass
class PrimaryResult:
    rho: np.ndarray
    paired_n: np.ndarray
    eligible: np.ndarray
    t_obs: float
    best_index: int
    null: np.ndarray
    p_global: float
    p_fwer: np.ndarray


def run_primary_test(
    *,
    values: np.ndarray,
    descriptor_ids: list[str],
    y: np.ndarray,
    campaigns: np.ndarray,
    min_paired_n: int,
    n_permutations: int,
    seed: int,
    batch_size: int = 250,
) -> PrimaryResult:
    """The preregistered max-|Spearman| test with its selection-aware null."""
    outcome_finite = np.isfinite(y)
    space = build_search_space(values, descriptor_ids, outcome_finite)
    rho = space.evaluate(y)
    eligible = (space.paired_n >= min_paired_n) & np.isfinite(rho)
    if not eligible.any():
        raise ValueError(
            "no descriptor met the preregistered paired-n floor; the primary "
            "test cannot be run"
        )

    absolute = np.where(eligible, np.abs(rho), -np.inf)
    t_obs = float(absolute.max())
    # Deterministic tie-break: lexicographically smallest descriptor_id.
    tied = np.flatnonzero(absolute == t_obs)
    best_index = int(min(tied, key=lambda i: descriptor_ids[i]))

    blocks = campaign_blocks(campaigns, outcome_finite)
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)
    done = 0
    while done < n_permutations:
        size = min(batch_size, n_permutations - done)
        batch = np.column_stack(
            [permute_within_campaigns(y, blocks, rng) for _ in range(size)]
        )
        perm_rho = space.evaluate_many(batch)
        perm_abs = np.where(eligible[:, None], np.abs(perm_rho), np.nan)
        with np.errstate(invalid="ignore"):
            null[done : done + size] = np.nanmax(perm_abs, axis=0)
        done += size

    p_global = float((1 + int((null >= t_obs).sum())) / (n_permutations + 1))
    # The SAME max-statistic null gives every descriptor its FWER-adjusted
    # p-value: that is what makes them comparable across the whole search.
    order = np.sort(null)
    counts = len(order) - np.searchsorted(order, np.abs(rho), side="left")
    p_fwer = (1 + counts) / (n_permutations + 1)
    p_fwer = np.where(eligible, p_fwer, np.nan)

    return PrimaryResult(
        rho=rho,
        paired_n=space.paired_n,
        eligible=eligible,
        t_obs=t_obs,
        best_index=best_index,
        null=null,
        p_global=p_global,
        p_fwer=p_fwer,
    )


def brute_force_rho(values: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Reference implementation. Slow, obvious, used only to test the fast one."""
    out = np.full(values.shape[1], np.nan)
    for column in range(values.shape[1]):
        out[column] = spearman(values[:, column], y)[0]
    return out


# --- Secondary, descriptive ------------------------------------------------


def stratified_bootstrap_ci(
    *,
    x: np.ndarray,
    y: np.ndarray,
    campaigns: np.ndarray,
    n_replicates: int,
    seed: int,
) -> tuple[float, float, int]:
    """Percentile 95% CI for one descriptor's Spearman rho.

    Resamples, WITH REPLACEMENT, only experiments with a FINITE eta100,
    independently within each campaign -- so every replicate keeps each
    campaign's number of VALID outcomes, never its total row count. An
    experiment with no outcome must never enter a replicate at all: drawing
    from the full campaign (including rows with no eta100) would let
    missing outcomes dominate individual replicates, understating the
    effective sample the interval is actually built on. Descriptor `x` may
    still be missing within the resampled set and is handled pairwise
    inside `spearman`, exactly as in the primary search.

    Descriptive only: the descriptor was chosen by the search, so this
    interval is not selection-corrected and must not be read as one.
    """
    finite_y = np.isfinite(y)
    pool = [
        np.flatnonzero((campaigns == c) & finite_y)
        for c in sorted(set(campaigns.tolist()))
    ]
    pool = [rows for rows in pool if rows.size]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_replicates):
        rows = np.concatenate(
            [rng.choice(block, size=block.size, replace=True) for block in pool]
        )
        value, _n = spearman(x[rows], y[rows])
        if np.isfinite(value):
            estimates.append(value)
    if not estimates:
        return float("nan"), float("nan"), 0
    array = np.asarray(estimates)
    return (
        float(np.percentile(array, 2.5)),
        float(np.percentile(array, 97.5)),
        len(estimates),
    )


def top_tail_mask(y: np.ndarray, fraction: float) -> np.ndarray:
    """The best-performing experiments: the LOWEST `fraction` of finite eta100.

    Lower overpotential is better, so the high-performing tail is the low
    numeric tail. Uses a rank cutoff so ties at the boundary are handled
    deterministically.
    """
    finite = np.isfinite(y)
    n_finite = int(finite.sum())
    if n_finite == 0:
        return np.zeros(finite.shape, dtype=bool)
    k = int(np.floor(fraction * n_finite))
    out = np.zeros_like(finite)
    if k <= 0:
        return np.asarray(out, dtype=bool)
    order = np.argsort(y[finite], kind="stable")
    chosen = np.flatnonzero(finite)[order[:k]]
    out[chosen] = True
    return np.asarray(out, dtype=bool)


def association_frame(
    *,
    descriptor_ids: list[str],
    result: PrimaryResult,
) -> pd.DataFrame:
    """One row per descriptor: signed rho, |rho|, paired n, FWER p."""
    return pd.DataFrame(
        {
            "descriptor_id": descriptor_ids,
            "spearman_rho": result.rho,
            "abs_spearman_rho": np.abs(result.rho),
            "paired_n": result.paired_n,
            "primary_eligible": result.eligible,
            "p_fwer_max_stat": result.p_fwer,
        }
    )
