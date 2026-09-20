"""The frozen-input gate, descriptor eligibility, and the evaluation report.

ORDER MATTERS. `run_evaluation` verifies every frozen hash and every
structural precondition BEFORE a single outcome value is read. If the
descriptor matrix is not bit-for-bit the one that was frozen while the
project was still outcome-blind, the preregistered p-value means nothing,
so the run aborts rather than producing a number with a caveat attached.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from presage.evaluation import statistics as stat
from presage.ingest.hashing import sha256_file

EVALUATION_SCHEMA_VERSION = 1
IDENTITY_COLUMNS = ("experiment_id", "campaign")


class FrozenInputError(RuntimeError):
    """The evaluation inputs are not the ones that were frozen."""


@dataclass(frozen=True)
class EvaluationConfig:
    """The preregistered contract, loaded from `configs/evaluation_v1.yaml`."""

    payload: dict[str, Any]

    @property
    def frozen(self) -> dict[str, Any]:
        return dict(self.payload["frozen_inputs"])

    @property
    def eligibility(self) -> dict[str, Any]:
        return dict(self.payload["eligibility"])

    @property
    def primary(self) -> dict[str, Any]:
        return dict(self.payload["primary"])

    @property
    def secondary(self) -> dict[str, Any]:
        return dict(self.payload["secondary"])

    @property
    def families(self) -> list[str]:
        return list(self.payload["report_families"])


def load_evaluation_config(path: Path) -> EvaluationConfig:
    import yaml

    return EvaluationConfig(payload=yaml.safe_load(path.read_text()))


# --- The gate --------------------------------------------------------------


def verify_frozen_inputs(
    *,
    config: EvaluationConfig,
    matrix_path: Path,
    registry_path: Path,
    descriptor_manifest_path: Path,
    matrix: pd.DataFrame,
) -> dict[str, Any]:
    """Refuse anything that is not the frozen, non-provisional library."""
    expected = config.frozen
    observed = {
        "experiment_descriptors_sha256": sha256_file(matrix_path),
        "descriptor_registry_sha256": sha256_file(registry_path),
        "recipe_descriptor_manifest_sha256": sha256_file(descriptor_manifest_path),
    }
    for key, value in observed.items():
        if expected.get(key) and value != expected[key]:
            raise FrozenInputError(
                f"{key} is {value} but the preregistered contract froze "
                f"{expected[key]}. The descriptor library this evaluation was "
                "registered against is not the one on disk; refusing to "
                "produce a selection-aware p-value for a different library."
            )

    manifest = json.loads(descriptor_manifest_path.read_text())
    for key in (
        "stage_f_descriptors_sha256",
        "stage_f_manifest_sha256",
        "geometry_features_sha256",
        "geometry_manifest_sha256",
    ):
        if expected.get(key) and manifest.get(key) != expected[key]:
            raise FrozenInputError(
                f"the descriptor manifest records {key}={manifest.get(key)!r} "
                f"but the contract froze {expected[key]!r}: the matrix was "
                "built from different atomistic inputs than registered."
            )
    if expected.get("require_non_provisional") and manifest.get(
        "provisional_due_to_pending_layer_repair"
    ):
        raise FrozenInputError(
            "the descriptor manifest is marked provisional "
            "(provisional_due_to_pending_layer_repair=true). The final "
            "evaluation may only run on a non-provisional matrix."
        )
    for flag in (
        "experiment_outcomes_read",
        "her_performance_labels_used",
        "descriptor_selection_used_outcomes",
        "models_fitted",
    ):
        if manifest.get(flag):
            raise FrozenInputError(
                f"the descriptor manifest reports {flag}=true; the library was "
                "not built outcome-blind and cannot be evaluated this way."
            )

    for column in IDENTITY_COLUMNS:
        if column not in matrix.columns:
            raise FrozenInputError(f"the matrix has no {column!r} column")
    ids = matrix["experiment_id"].astype(str)
    if ids.duplicated().any():
        duplicates = sorted(ids[ids.duplicated()].unique())
        raise FrozenInputError(f"duplicate experiment IDs in the matrix: {duplicates}")

    n_experiments = len(matrix)
    n_descriptors = len([c for c in matrix.columns if c not in IDENTITY_COLUMNS])
    if expected.get("expected_n_experiments") not in (None, n_experiments):
        raise FrozenInputError(
            f"the matrix has {n_experiments} experiments; the contract froze "
            f"{expected['expected_n_experiments']}"
        )
    if expected.get("expected_n_descriptors") not in (None, n_descriptors):
        raise FrozenInputError(
            f"the matrix has {n_descriptors} descriptors; the contract froze "
            f"{expected['expected_n_descriptors']}"
        )
    return {
        "observed": observed,
        "n_experiments": n_experiments,
        "n_descriptors": n_descriptors,
        "descriptor_manifest": {
            key: manifest.get(key)
            for key in (
                "recipe_descriptor_schema_version",
                "provisional_due_to_pending_layer_repair",
                "n_descriptors_after_dedup",
                "n_proportional_groups",
            )
        },
    }


# --- The outcome provenance chain -------------------------------------------


def verify_outcome_provenance(
    *,
    config: EvaluationConfig,
    outcomes_path: Path,
    outcome_manifest_path: Path,
    matrix: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify `outcomes.csv` is exactly what the audited extractor wrote,
    then align it 1:1 to the frozen matrix's experiment order.

    This does NOT mean eta100 was frozen before being observed -- outcomes
    are, definitionally, read after the descriptor library. It means the
    evaluation consumes exactly the extractor's own output and cannot
    silently consume a hand-edited substitute: the outcome table's own hash,
    the experiment table it was built from, and its extraction semantics are
    all checked against `outcome_manifest.json` before a single eta100 value
    is trusted.
    """
    expected = config.frozen
    outcome_manifest = json.loads(outcome_manifest_path.read_text())

    observed_outcomes_hash = sha256_file(outcomes_path)
    recorded_outcomes_hash = (outcome_manifest.get("output_sha256") or {}).get(
        "outcomes.csv"
    )
    if recorded_outcomes_hash != observed_outcomes_hash:
        raise FrozenInputError(
            f"outcomes.csv sha256 is {observed_outcomes_hash} but the outcome "
            f"manifest recorded {recorded_outcomes_hash!r} for it; the outcome "
            "table on disk is not exactly what the audited extractor wrote."
        )

    expected_experiment_table_hash = expected.get("legacy_experiments_sha256")
    observed_experiment_table_hash = outcome_manifest.get("experiment_table_sha256")
    if (
        expected_experiment_table_hash
        and observed_experiment_table_hash != expected_experiment_table_hash
    ):
        raise FrozenInputError(
            "the outcome manifest was built from experiment table sha256 "
            f"{observed_experiment_table_hash!r}, but the contract froze "
            f"{expected_experiment_table_hash!r}: eta100 was extracted from a "
            "different (or edited) canonical experiment table."
        )

    if not outcome_manifest.get("eta100_semantics_established"):
        raise FrozenInputError(
            "the outcome manifest reports eta100_semantics_established=false; "
            "eta100 was not extracted under the preregistered definition."
        )

    expected_schema = expected.get("expected_outcome_schema_version")
    observed_schema = outcome_manifest.get("outcome_schema_version")
    if expected_schema is not None and observed_schema != expected_schema:
        raise FrozenInputError(
            f"the outcome manifest reports outcome_schema_version="
            f"{observed_schema!r}, but the contract expects "
            f"{expected_schema!r}."
        )

    outcomes = pd.read_csv(outcomes_path)
    for column in ("experiment_id", "campaign", "eta100_mV", "status"):
        if column not in outcomes.columns:
            raise FrozenInputError(f"the outcome table has no {column!r} column")
    outcomes = outcomes.copy()
    outcomes["experiment_id"] = outcomes["experiment_id"].astype(str)

    if outcomes["experiment_id"].duplicated().any():
        duplicates = sorted(
            outcomes.loc[outcomes["experiment_id"].duplicated(), "experiment_id"]
        )
        raise FrozenInputError(
            f"duplicate experiment IDs in the outcome table: {duplicates}"
        )

    matrix_ids = matrix["experiment_id"].astype(str)
    matrix_id_set = set(matrix_ids)
    outcome_id_set = set(outcomes["experiment_id"])
    if matrix_id_set != outcome_id_set:
        missing = sorted(matrix_id_set - outcome_id_set)
        extra = sorted(outcome_id_set - matrix_id_set)
        raise FrozenInputError(
            "the outcome table's experiment IDs do not exactly match the "
            f"frozen matrix's: missing={missing}, extra={extra}"
        )

    status_ok = outcomes["status"] == "ok"
    eta_finite = np.isfinite(outcomes["eta100_mV"].to_numpy(dtype=float))
    if bool((status_ok & ~eta_finite).any()):
        bad = sorted(outcomes.loc[status_ok & ~eta_finite, "experiment_id"])
        raise FrozenInputError(
            f"experiments {bad} report extraction status 'ok' but a "
            "non-finite eta100"
        )
    if bool((~status_ok & eta_finite).any()):
        bad = sorted(outcomes.loc[~status_ok & eta_finite, "experiment_id"])
        raise FrozenInputError(
            f"experiments {bad} report a finite eta100 despite a non-'ok' "
            "extraction status; a refused extraction must never carry a value"
        )

    # A validated one-to-one join: both sides are already proven unique and
    # identically keyed above, so this can never silently expand rows.
    identity = pd.DataFrame(
        {"experiment_id": matrix_ids, "campaign": matrix["campaign"].astype(str)}
    )
    aligned = identity.merge(
        outcomes[["experiment_id", "campaign", "eta100_mV"]],
        on="experiment_id",
        how="left",
        suffixes=("", "_outcome"),
        validate="one_to_one",
    )
    mismatched_campaign = aligned["campaign"] != aligned["campaign_outcome"]
    if mismatched_campaign.any():
        bad = sorted(aligned.loc[mismatched_campaign, "experiment_id"])
        raise FrozenInputError(
            f"experiments {bad} record a different campaign in the outcome "
            "table than in the descriptor matrix"
        )

    y = aligned["eta100_mV"].to_numpy(dtype=float)
    provenance = {
        "outcome_manifest_sha256": sha256_file(outcome_manifest_path),
        "outcomes_csv_sha256": observed_outcomes_hash,
        "experiment_table_sha256": observed_experiment_table_hash,
        "eta100_semantics_established": outcome_manifest.get(
            "eta100_semantics_established"
        ),
        "outcome_schema_version": observed_schema,
        "n_outcome_rows": int(len(outcomes)),
        "n_matrix_rows": int(len(matrix)),
    }
    return y, provenance


# --- The paired-support floor: resolved from outcome AVAILABILITY only ----


def resolve_min_paired_n(config: EvaluationConfig, n_valid_eta100: int) -> int:
    """The paired-support QC floor, resolved from how many experiments
    actually have a finite eta100 -- never a hard-coded row count, and
    never a function of any outcome's VALUE.

    AMENDED 2026-09-20, before any descriptor/outcome association was
    computed: the original preregistration fixed `min_paired_n = 139`
    against the PLANNED 185 experiments. The first real extraction found
    only 138 valid eta100 values, which would have made that floor
    impossible for every descriptor in the library. The fixed 0.75 fraction
    itself is unchanged; only the row count it is fixed against was wrong.
    See `docs/evaluation_amendment_2026-09-20.md`.
    """
    eligibility = config.eligibility
    fraction = float(eligibility["min_paired_fraction_of_valid_outcomes"])
    rounding = str(eligibility.get("paired_n_rounding", "ceil"))
    if rounding != "ceil":
        raise FrozenInputError(
            f"unsupported paired_n_rounding {rounding!r}; only 'ceil' is "
            "implemented"
        )
    return math.ceil(fraction * n_valid_eta100)


# --- Eligibility, decided without outcome values ---------------------------


@dataclass
class Eligibility:
    columns: list[str]
    coverage: pd.Series
    excluded: dict[str, list[str]]


def descriptor_eligibility(
    matrix: pd.DataFrame, *, min_coverage: float
) -> Eligibility:
    """Coverage/constancy screening. Never looks at an outcome.

    Note this depends only on the descriptor matrix, so it produces the same
    answer whether or not any outcome exists -- which is what makes the
    permutation null a null for the whole procedure.
    """
    candidates = [c for c in matrix.columns if c not in IDENTITY_COLUMNS]
    values = matrix[candidates].to_numpy(dtype=float)
    finite = np.isfinite(values)
    coverage = finite.mean(axis=0)

    all_null: list[str] = []
    constant: list[str] = []
    low_coverage: list[str] = []
    keep: list[str] = []
    for index, column in enumerate(candidates):
        good = values[finite[:, index], index]
        if good.size == 0:
            all_null.append(column)
        elif float(good.max() - good.min()) == 0.0:
            constant.append(column)
        elif coverage[index] < min_coverage:
            low_coverage.append(column)
        else:
            keep.append(column)
    return Eligibility(
        columns=keep,
        coverage=pd.Series(coverage, index=candidates),
        excluded={
            "all_null": all_null,
            "constant": constant,
            "below_min_coverage": low_coverage,
        },
    )


# --- Orchestration ---------------------------------------------------------


@dataclass
class EvaluationResult:
    associations: pd.DataFrame
    top: pd.DataFrame
    null: np.ndarray
    manifest: dict[str, Any]
    report: str


def run_evaluation(
    *,
    config: EvaluationConfig,
    matrix_path: Path,
    registry_path: Path,
    descriptor_manifest_path: Path,
    outcomes_path: Path,
    outcome_manifest_path: Path,
) -> EvaluationResult:
    """The preregistered evaluation, gate first, outcome values last."""
    matrix = pd.read_csv(matrix_path)
    registry = pd.read_csv(registry_path)
    gate = verify_frozen_inputs(
        config=config,
        matrix_path=matrix_path,
        registry_path=registry_path,
        descriptor_manifest_path=descriptor_manifest_path,
        matrix=matrix,
    )

    eligibility = descriptor_eligibility(
        matrix, min_coverage=float(config.eligibility["min_finite_coverage"])
    )

    # --- only now is an outcome value read ---------------------------
    y, outcome_provenance = verify_outcome_provenance(
        config=config,
        outcomes_path=outcomes_path,
        outcome_manifest_path=outcome_manifest_path,
        matrix=matrix,
    )
    campaigns = matrix["campaign"].astype(str).to_numpy()
    n_valid = int(np.isfinite(y).sum())
    if n_valid == 0:
        raise FrozenInputError(
            "no experiment has a finite eta100; there is nothing to evaluate. "
            "If outcome extraction refused because the eta100 semantics are "
            "undetermined, that must be resolved first."
        )
    # Resolved from outcome AVAILABILITY (n_valid), never from any outcome
    # VALUE, and only after the outcome-finite mask above is fixed -- the
    # SAME mask `run_primary_test` uses for every permutation below.
    resolved_min_paired_n = resolve_min_paired_n(config, n_valid)

    values = matrix[eligibility.columns].to_numpy(dtype=float)
    primary = stat.run_primary_test(
        values=values,
        descriptor_ids=eligibility.columns,
        y=y,
        campaigns=campaigns,
        min_paired_n=resolved_min_paired_n,
        n_permutations=int(config.primary["permutation"]["n_permutations"]),
        seed=int(config.primary["permutation"]["seed"]),
    )

    associations = stat.association_frame(
        descriptor_ids=eligibility.columns, result=primary
    ).rename(columns={"descriptor_id": "column_name"})
    associations = associations.merge(registry, on="column_name", how="left")
    associations = associations.sort_values(
        ["abs_spearman_rho", "column_name"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)

    shortlist = associations[associations["primary_eligible"]].head(
        int(config.secondary["shortlist_top_n"])
    )
    top = _secondary_analyses(
        shortlist=shortlist,
        matrix=matrix,
        y=y,
        campaigns=campaigns,
        config=config,
    )

    manifest = _manifest(
        config=config,
        gate=gate,
        eligibility=eligibility,
        primary=primary,
        associations=associations,
        n_valid=n_valid,
        resolved_min_paired_n=resolved_min_paired_n,
        matrix=matrix,
        y=y,
        campaigns=campaigns,
        outcome_provenance=outcome_provenance,
    )
    report = _render_report(
        config=config,
        manifest=manifest,
        associations=associations,
        top=top,
    )
    return EvaluationResult(
        associations=associations,
        top=top,
        null=primary.null,
        manifest=manifest,
        report=report,
    )


def _secondary_analyses(
    *,
    shortlist: pd.DataFrame,
    matrix: pd.DataFrame,
    y: np.ndarray,
    campaigns: np.ndarray,
    config: EvaluationConfig,
) -> pd.DataFrame:
    """Kendall, stratified bootstrap and top-tail AUC for the shortlist.

    Descriptive only. These descriptors were chosen by the search, so none of
    this is a second confirmatory test and the intervals are not
    selection-corrected.
    """
    bootstrap = config.secondary["bootstrap"]
    fraction = float(config.secondary["top_tail"]["fraction"])
    # `top_tail_mask` already puts False everywhere eta100 is missing, but
    # `roc_auc`'s negative class is "everything not flagged True" -- so an
    # experiment with NO real outcome would otherwise be silently counted as
    # a negative whenever its descriptor value happens to be finite. Both
    # classes are therefore restricted to experiments with a real, finite
    # eta100 BEFORE roc_auc ever sees them; the descriptor's own non-finite
    # values are still pairwise excluded within that restricted set by
    # roc_auc itself.
    outcome_finite = np.isfinite(y)
    best = stat.top_tail_mask(y, fraction)[outcome_finite]
    rows = []
    for record in shortlist.to_dict("records"):
        column = str(record["column_name"])
        x = matrix[column].to_numpy(dtype=float)
        tau, tau_n = stat.kendall_tau_b(x, y)
        low, high, n_ok = stat.stratified_bootstrap_ci(
            x=x,
            y=y,
            campaigns=campaigns,
            n_replicates=int(bootstrap["n_replicates"]),
            seed=int(bootstrap["seed"]),
        )
        # Orient by the OBSERVED Spearman sign, for description only: the
        # direction was not predeclared, so this is presentation, not a test.
        sign = -1.0 if float(record["spearman_rho"]) > 0 else 1.0
        auc, n_pos, n_neg = stat.roc_auc(sign * x[outcome_finite], best)
        rows.append(
            {
                **record,
                "kendall_tau_b": tau,
                "kendall_paired_n": tau_n,
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "bootstrap_replicates_used": n_ok,
                "top_tail_auc_oriented": auc,
                "top_tail_n_best": n_pos,
                "top_tail_n_rest": n_neg,
                "orientation_sign_applied": sign,
            }
        )
    return pd.DataFrame(rows)


def _family_summary(associations: pd.DataFrame, families: list[str]) -> dict[str, Any]:
    eligible = associations[associations["primary_eligible"]]
    summary: dict[str, Any] = {}
    for family in families:
        subset = eligible[eligible["descriptor_family"] == family]
        if subset.empty:
            summary[family] = {"n": 0}
            continue
        best = subset.iloc[0]
        summary[family] = {
            "n": int(len(subset)),
            "best_column": str(best["column_name"]),
            "best_abs_rho": float(best["abs_spearman_rho"]),
            "best_signed_rho": float(best["spearman_rho"]),
            "best_p_fwer": float(best["p_fwer_max_stat"]),
        }
    return summary


def _controls(associations: pd.DataFrame) -> dict[str, Any]:
    eligible = associations[associations["primary_eligible"]]

    def best_of(subset: pd.DataFrame) -> dict[str, Any] | None:
        if subset.empty:
            return None
        row = subset.iloc[0]
        return {
            "column": str(row["column_name"]),
            "abs_rho": float(row["abs_spearman_rho"]),
            "signed_rho": float(row["spearman_rho"]),
            "p_fwer": float(row["p_fwer_max_stat"]),
        }

    recipe_only = eligible[eligible["descriptor_family"] == "recipe_scalar"]
    atomistic = eligible[eligible["atomistic_base_feature"].notna()]
    uniform = eligible[eligible["composition_kernel"] == "uniform"]
    return {
        "best_recipe_only_scalar": best_of(recipe_only),
        "best_atomistic_containing": best_of(atomistic),
        "best_uniform_kernel_control": best_of(uniform),
        "comparison_caveat": (
            "Comparing the best atomistic-containing descriptor to the best "
            "recipe-only scalar is a DIAGNOSTIC, not a conditional or "
            "incremental-information test and not a causal claim. Neither "
            "descriptor was fitted, and no model controls one for the other."
        ),
    }


def _manifest(
    *,
    config: EvaluationConfig,
    gate: dict[str, Any],
    eligibility: Eligibility,
    primary: stat.PrimaryResult,
    associations: pd.DataFrame,
    n_valid: int,
    resolved_min_paired_n: int,
    matrix: pd.DataFrame,
    y: np.ndarray,
    campaigns: np.ndarray,
    outcome_provenance: dict[str, Any],
) -> dict[str, Any]:
    finite = np.isfinite(y)
    by_campaign = {
        campaign: int(((campaigns == campaign) & finite).sum())
        for campaign in sorted(set(campaigns.tolist()))
    }
    # The winner MUST come from primary-eligible descriptors: `associations`
    # is sorted by |rho| across ALL coverage-eligible descriptors (including
    # ones that fail the paired-n floor), so its first row is not
    # necessarily T_obs's descriptor. `primary.best_index` is the index
    # `run_primary_test` itself selected the maximum from -- always
    # eligible, by construction -- so the winner is looked up by that exact
    # descriptor id rather than recomputed from a sorted, mixed-eligibility
    # table.
    best_column = eligibility.columns[primary.best_index]
    best_rows = associations.loc[associations["column_name"] == best_column]
    if best_rows.empty:  # pragma: no cover - defensive, cannot happen
        raise RuntimeError(
            f"the primary winner column {best_column!r} is missing from the "
            "association table"
        )
    best = best_rows.iloc[0]
    if not bool(best["primary_eligible"]):  # pragma: no cover - defensive
        raise RuntimeError(
            f"the primary winner {best_column!r} is not marked "
            "primary_eligible; run_primary_test's own invariant was violated"
        )
    return {
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "models_fitted": False,
        "descriptors_selected_using_outcomes": False,
        "descriptor_library_frozen_before_outcomes": True,
        "frozen_input_check": gate,
        "preregistered_contract": {
            "eligibility": config.eligibility,
            "primary": config.primary,
            "secondary": config.secondary,
        },
        "n_experiments": int(len(matrix)),
        "n_valid_eta100": n_valid,
        "valid_eta100_by_campaign": by_campaign,
        # AMENDED 2026-09-20, before any descriptor/outcome association was
        # computed -- see docs/evaluation_amendment_2026-09-20.md. The floor
        # is a fixed FRACTION of outcome AVAILABILITY, resolved here from
        # n_valid_eta100; it never depends on any outcome's VALUE.
        "paired_n_resolution": {
            "min_paired_fraction_of_valid_outcomes": float(
                config.eligibility["min_paired_fraction_of_valid_outcomes"]
            ),
            "paired_n_rounding": str(
                config.eligibility.get("paired_n_rounding", "ceil")
            ),
            "n_valid_eta100": n_valid,
            "resolved_min_paired_n": resolved_min_paired_n,
            "amendment_note": (
                "the 0.75 fraction was preregistered before any outcome was "
                "read; n_valid_eta100 came only from the audited extractor's "
                "own availability/QC counts, never from an outcome VALUE, "
                "and this resolution happened before any descriptor/outcome "
                "association was computed. See "
                "docs/evaluation_amendment_2026-09-20.md."
            ),
        },
        "n_candidate_descriptors": int(len(eligibility.coverage)),
        "n_coverage_eligible": int(len(eligibility.columns)),
        "n_excluded_all_null": len(eligibility.excluded["all_null"]),
        "n_excluded_constant": len(eligibility.excluded["constant"]),
        "n_excluded_low_coverage": len(eligibility.excluded["below_min_coverage"]),
        "n_primary_eligible": int(primary.eligible.sum()),
        "primary": {
            "statistic": "max_absolute_spearman",
            "t_obs": primary.t_obs,
            "best_column": str(best["column_name"]),
            "best_signed_rho": float(best["spearman_rho"]),
            "best_paired_n": int(best["paired_n"]),
            "p_global_max_stat": primary.p_global,
            "n_permutations": int(config.primary["permutation"]["n_permutations"]),
            "permutation_seed": int(config.primary["permutation"]["seed"]),
            "permutation_scheme": "within_campaign",
            "null_quantiles": {
                q: float(np.quantile(primary.null, q))
                for q in (0.5, 0.9, 0.95, 0.99)
            },
        },
        "family_summary": _family_summary(associations, config.families),
        "controls": _controls(associations),
        "outcome_provenance": outcome_provenance,
        "interpretation": (
            "Retrospective rank association on 185 historical experiments. "
            "Association is not causation; no descriptor was fitted, and "
            "beating zero correlation is not evidence of usefulness."
        ),
    }


def _render_report(
    *,
    config: EvaluationConfig,
    manifest: dict[str, Any],
    associations: pd.DataFrame,
    top: pd.DataFrame,
) -> str:
    primary = manifest["primary"]
    lines = [
        "# PRESAGE retrospective evaluation",
        "",
        "The descriptor library was defined, computed and HASH-FROZEN before "
        "any outcome was read. No model was trained; no descriptor was "
        "selected using eta100. Everything below is rank association.",
        "",
        "## Outcomes",
        f"experiments in the frozen matrix: {manifest['n_experiments']}",
        f"with a valid eta100:              {manifest['n_valid_eta100']}",
        "by campaign: "
        + ", ".join(
            f"{k}={v}" for k, v in manifest["valid_eta100_by_campaign"].items()
        ),
        "",
        "## Descriptor eligibility (decided without outcome values)",
        f"candidates:            {manifest['n_candidate_descriptors']}",
        f"excluded all-null:     {manifest['n_excluded_all_null']}",
        f"excluded constant:     {manifest['n_excluded_constant']}",
        f"excluded low coverage: {manifest['n_excluded_low_coverage']}",
        f"coverage-eligible:     {manifest['n_coverage_eligible']}",
        "",
        "### Paired-support floor (amended pre-association; see "
        "docs/evaluation_amendment_2026-09-20.md)",
        f"n_valid_eta100 (outcome AVAILABILITY only):  "
        f"{manifest['paired_n_resolution']['n_valid_eta100']}",
        f"min_paired_fraction_of_valid_outcomes:       "
        f"{manifest['paired_n_resolution']['min_paired_fraction_of_valid_outcomes']}",
        f"resolved min_paired_n (ceil):                "
        f"{manifest['paired_n_resolution']['resolved_min_paired_n']}",
        f"primary-eligible (paired n floor): {manifest['n_primary_eligible']}",
        "",
        "## Primary confirmatory test",
        "statistic: max |Spearman rho| over every primary-eligible descriptor",
        f"T_obs = {primary['t_obs']:.4f}  ({primary['best_column']})",
        f"signed rho = {primary['best_signed_rho']:+.4f}, "
        f"paired n = {primary['best_paired_n']}",
        "",
        f"selection-aware permutation p (global) = {primary['p_global_max_stat']:.5f}",
        f"  {primary['n_permutations']} within-campaign permutations, "
        f"seed {primary['permutation_seed']}",
        "  null quantiles of the max statistic: "
        + ", ".join(f"{q}={v:.4f}" for q, v in primary["null_quantiles"].items()),
        "",
        "This p-value is for the WHOLE SEARCH: every permutation re-ran the "
        "complete eligible-descriptor search and kept only its maximum.",
        "",
        "## Top descriptors (primary-eligible only, FWER-adjusted against "
        "the same max-stat null)",
        "",
        "| column | family | rho | paired n | p_FWER |",
        "| --- | --- | --- | --- | --- |",
    ]
    primary_eligible_rows = associations[associations["primary_eligible"]]
    for record in primary_eligible_rows.head(20).to_dict("records"):
        lines.append(
            f"| `{record['column_name']}` | {record.get('descriptor_family')} | "
            f"{record['spearman_rho']:+.4f} | {int(record['paired_n'])} | "
            f"{record['p_fwer_max_stat']:.5f} |"
        )
    lines += ["", "## Families", ""]
    for family, summary in manifest["family_summary"].items():
        if summary.get("n"):
            lines.append(
                f"- **{family}** ({summary['n']}): best |rho| = "
                f"{summary['best_abs_rho']:.4f} "
                f"(`{summary['best_column']}`, p_FWER = {summary['best_p_fwer']:.5f})"
            )
        else:
            lines.append(f"- **{family}**: no primary-eligible descriptor")
    controls = manifest["controls"]
    lines += ["", "## Controls", ""]
    for label, key in (
        ("best recipe-only scalar", "best_recipe_only_scalar"),
        ("best atomistic-containing", "best_atomistic_containing"),
        ("best uniform-kernel control", "best_uniform_kernel_control"),
    ):
        entry = controls[key]
        if entry is None:
            lines.append(f"- {label}: none eligible")
        else:
            lines.append(
                f"- {label}: |rho| = {entry['abs_rho']:.4f} "
                f"(`{entry['column']}`, p_FWER = {entry['p_fwer']:.5f})"
            )
    lines += ["", controls["comparison_caveat"], ""]
    lines += [
        "## Secondary robustness (descriptive, NOT confirmatory)",
        "",
        "The shortlist below was chosen BY the primary search, so its "
        "intervals are not selection-corrected and its AUCs are oriented "
        "using each descriptor's own observed sign. Read them as description "
        "of the winners, not as independent evidence.",
        "",
        "| column | tau-b | bootstrap 95% CI | top-tail AUC |",
        "| --- | --- | --- | --- |",
    ]
    for record in top.to_dict("records"):
        lines.append(
            f"| `{record['column_name']}` | {record['kendall_tau_b']:+.4f} | "
            f"[{record['bootstrap_ci_low']:+.4f}, "
            f"{record['bootstrap_ci_high']:+.4f}] | "
            f"{record['top_tail_auc_oriented']:.4f} |"
        )
    lines += [
        "",
        "## What this does and does not show",
        "",
        "- No model was trained. No coefficient was fitted to eta100.",
        "- Descriptor definitions and values were frozen, and their hashes "
        "recorded, before any outcome was opened.",
        "- Exact-duplicate descriptors were already collapsed by the factory; "
        "exact scalar multiples (including sign reversals) remain but cannot "
        "inflate a maximum of |rho|.",
        "- This is retrospective association on 185 experiments, not "
        "causation, and not a prospective validation.",
        "",
    ]
    return "\n".join(lines) + "\n"


def write_evaluation(result: EvaluationResult, output_root: Path) -> dict[str, Any]:
    """Write the artifacts; the manifest is the completion marker, so last."""
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "evaluation_manifest.json").unlink(missing_ok=True)
    result.associations.to_csv(output_root / "descriptor_associations.csv", index=False)
    result.top.to_csv(output_root / "top20.csv", index=False)
    np.savez_compressed(output_root / "permutation_null.npz", null=result.null)
    (output_root / "report.md").write_text(result.report)
    manifest = dict(result.manifest)
    manifest["output_sha256"] = {
        name: sha256_file(output_root / name)
        for name in (
            "descriptor_associations.csv",
            "top20.csv",
            "permutation_null.npz",
            "report.md",
        )
    }
    (output_root / "evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str)
    )
    return manifest
