"""The frozen-input gate and the end-to-end evaluation, on synthetic data.

The gate is the load-bearing part: a selection-aware p-value is only
meaningful for the exact library it was registered against, so anything
that is not that library must abort BEFORE an outcome value is read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from presage.cli import app
from presage.evaluation.outcomes import OUTCOME_SCHEMA_VERSION
from presage.evaluation.report import (
    FrozenInputError,
    descriptor_eligibility,
    load_evaluation_config,
    run_evaluation,
    verify_frozen_inputs,
    verify_outcome_provenance,
    write_evaluation,
)
from presage.ingest.hashing import sha256_file

runner = CliRunner()

N = 60
# A dummy experiment-table hash shared between the synthetic config's
# `legacy_experiments_sha256` and the synthetic outcome manifest's
# `experiment_table_sha256`, standing in for the real frozen value.
EXPERIMENT_TABLE_SHA256 = "ee" * 32


def _matrix(tmp_path: Path, *, planted: bool = True) -> tuple[Path, pd.DataFrame]:
    rng = np.random.default_rng(4)
    signal = rng.normal(size=N)
    frame = pd.DataFrame(
        {
            "experiment_id": [f"E{i:03d}" for i in range(N)],
            "campaign": ["C1"] * 30 + ["C2"] * 30,
        }
    )
    for i in range(12):
        frame[f"atom__d{i:02d}__k_uniform"] = rng.normal(size=N)
    frame["recipe__deposition_time_s"] = rng.normal(size=N)
    frame["atom__planted__k_a1_s0p1"] = (
        signal + 0.05 * rng.normal(size=N) if planted else rng.normal(size=N)
    )
    frame["atom__constant__k_uniform"] = 1.0
    frame["atom__allnull__k_uniform"] = np.nan
    sparse = rng.normal(size=N)
    sparse[: int(0.5 * N)] = np.nan  # 50% coverage, below the 0.80 floor
    frame["atom__sparse__k_uniform"] = sparse
    path = tmp_path / "experiment_descriptors.csv"
    frame.to_csv(path, index=False)
    return path, frame, signal


def _registry(tmp_path: Path, matrix: pd.DataFrame) -> Path:
    rows = []
    for column in matrix.columns:
        if column in ("experiment_id", "campaign"):
            continue
        family = (
            "recipe_scalar"
            if column.startswith("recipe__")
            else "composition_weighted_atomistic"
        )
        rows.append(
            {
                "column_name": column,
                "descriptor_family": family,
                "atomistic_base_feature": None if family == "recipe_scalar" else "b",
                "composition_kernel": "uniform" if "uniform" in column else "a1_s0p1",
                "safety_class": "reference_safe",
            }
        )
    path = tmp_path / "descriptor_registry.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _descriptor_manifest(tmp_path: Path, **overrides: object) -> Path:
    payload = {
        "recipe_descriptor_schema_version": 1,
        "provisional_due_to_pending_layer_repair": False,
        "experiment_outcomes_read": False,
        "her_performance_labels_used": False,
        "descriptor_selection_used_outcomes": False,
        "models_fitted": False,
        "n_descriptors_after_dedup": 17,
        "n_proportional_groups": 0,
        "stage_f_descriptors_sha256": "aa",
        "stage_f_manifest_sha256": "bb",
        "geometry_features_sha256": "cc",
        "geometry_manifest_sha256": "dd",
    }
    payload.update(overrides)
    path = tmp_path / "recipe_descriptor_manifest.json"
    path.write_text(json.dumps(payload))
    return path


def _config(tmp_path: Path, matrix_path: Path, registry_path: Path,
            manifest_path: Path, **overrides: object) -> Path:
    base = yaml.safe_load(Path("configs/evaluation_v1.yaml").read_text())
    base["frozen_inputs"] = {
        "stage_f_descriptors_sha256": "aa",
        "stage_f_manifest_sha256": "bb",
        "geometry_features_sha256": "cc",
        "geometry_manifest_sha256": "dd",
        "experiment_descriptors_sha256": sha256_file(matrix_path),
        "descriptor_registry_sha256": sha256_file(registry_path),
        "recipe_descriptor_manifest_sha256": sha256_file(manifest_path),
        "expected_n_experiments": N,
        "expected_n_descriptors": 17,
        "require_non_provisional": True,
    }
    base["frozen_inputs"]["legacy_experiments_sha256"] = EXPERIMENT_TABLE_SHA256
    base["frozen_inputs"]["expected_outcome_schema_version"] = OUTCOME_SCHEMA_VERSION
    # eligibility.min_paired_fraction_of_valid_outcomes / paired_n_rounding
    # are inherited from the real config: the paired-n floor is resolved
    # dynamically at evaluation time from N_valid_eta100, never hard-coded.
    base["primary"]["permutation"]["n_permutations"] = 200
    base["secondary"]["shortlist_top_n"] = 5
    base["secondary"]["bootstrap"]["n_replicates"] = 100
    base.update(overrides)
    path = tmp_path / "evaluation.yaml"
    path.write_text(yaml.safe_dump(base, sort_keys=False))
    return path


def _outcomes(tmp_path: Path, matrix: pd.DataFrame, signal: np.ndarray) -> Path:
    rng = np.random.default_rng(99)
    eta = 300.0 + 40.0 * signal + 5.0 * rng.normal(size=N)
    eta[[2, 40]] = np.nan
    status = np.where(np.isfinite(eta), "ok", "no_target_current_bracket")
    path = tmp_path / "outcomes.csv"
    pd.DataFrame(
        {
            "experiment_id": matrix["experiment_id"],
            "campaign": matrix["campaign"],
            "eta100_mV": eta,
            "status": status,
        }
    ).to_csv(path, index=False)
    return path


def _outcome_manifest(
    tmp_path: Path,
    outcomes_path: Path,
    *,
    name: str = "outcome_manifest.json",
    experiment_table_sha256: str = EXPERIMENT_TABLE_SHA256,
    eta100_semantics_established: bool = True,
    outcome_schema_version: int = OUTCOME_SCHEMA_VERSION,
) -> Path:
    """A synthetic `outcome_manifest.json`, as `write_outcomes` would write."""
    payload = {
        "outcome_schema_version": outcome_schema_version,
        "experiment_table_sha256": experiment_table_sha256,
        "eta100_semantics_established": eta100_semantics_established,
        "output_sha256": {"outcomes.csv": sha256_file(outcomes_path)},
    }
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return path


@pytest.fixture
def scenario(tmp_path):
    matrix_path, matrix, signal = _matrix(tmp_path)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(tmp_path)
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    outcomes_path = _outcomes(tmp_path, matrix, signal)
    outcome_manifest_path = _outcome_manifest(tmp_path, outcomes_path)
    return {
        "matrix_path": matrix_path,
        "matrix": matrix,
        "registry_path": registry_path,
        "manifest_path": manifest_path,
        "config_path": config_path,
        "outcomes_path": outcomes_path,
        "outcome_manifest_path": outcome_manifest_path,
        "tmp": tmp_path,
    }


def _run(scenario):
    return run_evaluation(
        config=load_evaluation_config(scenario["config_path"]),
        matrix_path=scenario["matrix_path"],
        registry_path=scenario["registry_path"],
        descriptor_manifest_path=scenario["manifest_path"],
        outcomes_path=scenario["outcomes_path"],
        outcome_manifest_path=scenario["outcome_manifest_path"],
    )


# --- The gate --------------------------------------------------------------


def test_a_matrix_hash_mismatch_aborts(scenario):
    matrix = pd.read_csv(scenario["matrix_path"])
    matrix.loc[0, "recipe__deposition_time_s"] = 12345.0
    matrix.to_csv(scenario["matrix_path"], index=False)
    with pytest.raises(FrozenInputError, match="experiment_descriptors_sha256"):
        _run(scenario)


def test_a_registry_hash_mismatch_aborts(scenario):
    registry = pd.read_csv(scenario["registry_path"])
    registry.loc[0, "descriptor_family"] = "tampered"
    registry.to_csv(scenario["registry_path"], index=False)
    with pytest.raises(FrozenInputError, match="descriptor_registry_sha256"):
        _run(scenario)


def test_a_descriptor_manifest_hash_mismatch_aborts(scenario):
    payload = json.loads(scenario["manifest_path"].read_text())
    payload["n_proportional_groups"] = 99
    scenario["manifest_path"].write_text(json.dumps(payload))
    with pytest.raises(FrozenInputError, match="recipe_descriptor_manifest_sha256"):
        _run(scenario)


def test_a_provisional_manifest_aborts(tmp_path):
    matrix_path, matrix, signal = _matrix(tmp_path)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(
        tmp_path, provisional_due_to_pending_layer_repair=True
    )
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    outcomes_path = _outcomes(tmp_path, matrix, signal)
    outcome_manifest_path = _outcome_manifest(tmp_path, outcomes_path)
    with pytest.raises(FrozenInputError, match="provisional"):
        run_evaluation(
            config=load_evaluation_config(config_path),
            matrix_path=matrix_path,
            registry_path=registry_path,
            descriptor_manifest_path=manifest_path,
            outcomes_path=outcomes_path,
            outcome_manifest_path=outcome_manifest_path,
        )


def test_a_manifest_admitting_outcome_use_aborts(tmp_path):
    matrix_path, matrix, signal = _matrix(tmp_path)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(tmp_path, models_fitted=True)
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    outcomes_path = _outcomes(tmp_path, matrix, signal)
    outcome_manifest_path = _outcome_manifest(tmp_path, outcomes_path)
    with pytest.raises(FrozenInputError, match="models_fitted"):
        run_evaluation(
            config=load_evaluation_config(config_path),
            matrix_path=matrix_path,
            registry_path=registry_path,
            descriptor_manifest_path=manifest_path,
            outcomes_path=outcomes_path,
            outcome_manifest_path=outcome_manifest_path,
        )


def test_mismatched_upstream_atomistic_hashes_abort(tmp_path):
    matrix_path, matrix, signal = _matrix(tmp_path)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(tmp_path, geometry_features_sha256="WRONG")
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    outcomes_path = _outcomes(tmp_path, matrix, signal)
    outcome_manifest_path = _outcome_manifest(tmp_path, outcomes_path)
    with pytest.raises(FrozenInputError, match="geometry_features_sha256"):
        run_evaluation(
            config=load_evaluation_config(config_path),
            matrix_path=matrix_path,
            registry_path=registry_path,
            descriptor_manifest_path=manifest_path,
            outcomes_path=outcomes_path,
            outcome_manifest_path=outcome_manifest_path,
        )


def test_duplicate_experiment_ids_abort(tmp_path):
    matrix_path, matrix, _signal = _matrix(tmp_path)
    matrix.loc[1, "experiment_id"] = matrix.loc[0, "experiment_id"]
    matrix.to_csv(matrix_path, index=False)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(tmp_path)
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    with pytest.raises(FrozenInputError, match="duplicate experiment IDs"):
        verify_frozen_inputs(
            config=load_evaluation_config(config_path),
            matrix_path=matrix_path,
            registry_path=registry_path,
            descriptor_manifest_path=manifest_path,
            matrix=pd.read_csv(matrix_path),
        )


def test_an_unexpected_experiment_count_aborts(scenario):
    config = yaml.safe_load(scenario["config_path"].read_text())
    config["frozen_inputs"]["expected_n_experiments"] = 185
    scenario["config_path"].write_text(yaml.safe_dump(config))
    with pytest.raises(FrozenInputError, match="experiments"):
        _run(scenario)


# --- Eligibility, outcome-independent --------------------------------------


def test_eligibility_excludes_constant_all_null_and_low_coverage(scenario):
    eligibility = descriptor_eligibility(scenario["matrix"], min_coverage=0.80)
    assert "atom__constant__k_uniform" in eligibility.excluded["constant"]
    assert "atom__allnull__k_uniform" in eligibility.excluded["all_null"]
    assert "atom__sparse__k_uniform" in eligibility.excluded["below_min_coverage"]
    assert "atom__planted__k_a1_s0p1" in eligibility.columns
    assert "experiment_id" not in eligibility.columns


def test_eligibility_does_not_depend_on_the_outcome(scenario):
    """Shuffling or deleting eta100 cannot change which descriptors qualify."""
    first = descriptor_eligibility(scenario["matrix"], min_coverage=0.80)
    second = descriptor_eligibility(scenario["matrix"].copy(), min_coverage=0.80)
    assert first.columns == second.columns
    # The function's signature cannot even accept an outcome.
    import inspect

    assert "y" not in inspect.signature(descriptor_eligibility).parameters
    assert "outcome" not in inspect.signature(descriptor_eligibility).parameters


# --- End to end -------------------------------------------------------------


def test_the_planted_descriptor_wins_and_the_global_test_rejects(scenario):
    result = _run(scenario)
    primary = result.manifest["primary"]
    assert primary["best_column"] == "atom__planted__k_a1_s0p1"
    assert primary["t_obs"] > 0.8
    assert primary["p_global_max_stat"] == pytest.approx(1 / 201)
    assert result.manifest["models_fitted"] is False
    assert result.manifest["descriptors_selected_using_outcomes"] is False


def test_a_library_of_noise_does_not_reject(tmp_path):
    matrix_path, matrix, signal = _matrix(tmp_path, planted=False)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(tmp_path)
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    outcomes_path = _outcomes(tmp_path, matrix, signal)
    outcome_manifest_path = _outcome_manifest(tmp_path, outcomes_path)
    result = run_evaluation(
        config=load_evaluation_config(config_path),
        matrix_path=matrix_path,
        registry_path=registry_path,
        descriptor_manifest_path=manifest_path,
        outcomes_path=outcomes_path,
        outcome_manifest_path=outcome_manifest_path,
    )
    assert result.manifest["primary"]["p_global_max_stat"] > 0.05


def test_missing_outcomes_reduce_paired_n_without_imputation(scenario):
    result = _run(scenario)
    assert result.manifest["n_valid_eta100"] == N - 2
    assert set(result.manifest["valid_eta100_by_campaign"]) == {"C1", "C2"}
    assert (result.associations["paired_n"] <= N - 2).all()


def test_the_report_and_artifacts_are_written(scenario, tmp_path):
    result = _run(scenario)
    output = tmp_path / "evaluation"
    manifest = write_evaluation(result, output)
    for name in (
        "descriptor_associations.csv",
        "top20.csv",
        "permutation_null.npz",
        "report.md",
        "evaluation_manifest.json",
    ):
        assert (output / name).is_file(), name
    null = np.load(output / "permutation_null.npz")["null"]
    assert null.size == 200
    report = (output / "report.md").read_text()
    assert "No model was trained" in report
    assert "not causation" in report
    assert "selection-aware permutation p" in report
    assert manifest["output_sha256"]


def test_secondary_analyses_are_attached_to_the_shortlist(scenario):
    result = _run(scenario)
    assert len(result.top) == 5
    for column in (
        "kendall_tau_b",
        "bootstrap_ci_low",
        "bootstrap_ci_high",
        "top_tail_auc_oriented",
    ):
        assert column in result.top.columns
        assert result.top[column].notna().any()


def test_family_and_control_summaries_are_present(scenario):
    manifest = _run(scenario).manifest
    assert manifest["family_summary"]["recipe_scalar"]["n"] >= 1
    controls = manifest["controls"]
    assert controls["best_recipe_only_scalar"] is not None
    assert controls["best_atomistic_containing"] is not None
    assert controls["best_uniform_kernel_control"] is not None
    assert "DIAGNOSTIC" in controls["comparison_caveat"]


def test_the_evaluation_is_reproducible(scenario):
    first = _run(scenario)
    second = _run(scenario)
    pd.testing.assert_frame_equal(first.associations, second.associations)
    np.testing.assert_array_equal(first.null, second.null)
    assert first.manifest["primary"] == second.manifest["primary"]


# --- CLI ---------------------------------------------------------------------


def test_the_cli_runs_and_prints_a_compact_summary(scenario, tmp_path):
    output = tmp_path / "cli"
    result = runner.invoke(
        app,
        [
            "evaluation", "run",
            "--matrix", str(scenario["matrix_path"]),
            "--registry", str(scenario["registry_path"]),
            "--descriptor-manifest", str(scenario["manifest_path"]),
            "--outcomes", str(scenario["outcomes_path"]),
            "--outcome-manifest", str(scenario["outcome_manifest_path"]),
            "--output", str(output),
            "--config", str(scenario["config_path"]),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "global p (max-stat)" in result.output
    assert "No model was trained" in result.output
    assert (output / "report.md").is_file()


def test_the_cli_refuses_a_tampered_matrix(scenario, tmp_path):
    matrix = pd.read_csv(scenario["matrix_path"])
    matrix.loc[0, "recipe__deposition_time_s"] = 999.0
    matrix.to_csv(scenario["matrix_path"], index=False)
    result = runner.invoke(
        app,
        [
            "evaluation", "run",
            "--matrix", str(scenario["matrix_path"]),
            "--registry", str(scenario["registry_path"]),
            "--descriptor-manifest", str(scenario["manifest_path"]),
            "--outcomes", str(scenario["outcomes_path"]),
            "--outcome-manifest", str(scenario["outcome_manifest_path"]),
            "--output", str(tmp_path / "refused"),
            "--config", str(scenario["config_path"]),
        ],
    )
    assert result.exit_code == 1


def test_the_shipped_config_freezes_the_preregistered_contract():
    config = load_evaluation_config(Path("configs/evaluation_v1.yaml"))
    assert config.eligibility["min_finite_coverage"] == 0.80
    assert config.eligibility["min_paired_fraction_of_valid_outcomes"] == 0.75
    assert config.eligibility["paired_n_rounding"] == "ceil"
    # The floor is resolved dynamically from outcome AVAILABILITY, never
    # hard-coded; see docs/evaluation_amendment_2026-09-20.md. The first
    # real extraction found N_valid_eta100=138, resolving to 104.
    from presage.evaluation.report import resolve_min_paired_n

    assert resolve_min_paired_n(config, 138) == 104
    assert resolve_min_paired_n(config, 185) == 139  # the original literal
    assert config.primary["statistic"] == "max_absolute_spearman"
    assert config.primary["permutation"]["n_permutations"] == 10000
    assert config.primary["permutation"]["seed"] == 20260920
    assert config.primary["permutation"]["scheme"] == "within_campaign"
    assert config.secondary["shortlist_top_n"] == 20
    assert config.secondary["bootstrap"]["n_replicates"] == 2000
    assert config.secondary["bootstrap"]["seed"] == 20260921
    assert config.secondary["top_tail"]["fraction"] == 0.20
    frozen = config.frozen
    assert frozen["expected_n_experiments"] == 185
    assert frozen["expected_n_descriptors"] == 5361
    assert frozen["require_non_provisional"] is True
    assert (
        frozen["experiment_descriptors_sha256"]
        == "ed809928c2bca58bbe55a33111d52bb13fe526d71cc9ee0ba691b4aa0ba7cea0"
    )
    assert (
        frozen["legacy_experiments_sha256"]
        == "11289ddf604921a4e9e2e074d47f2f262c348b849dfb1bb06a007f6edae108ce"
    )
    assert frozen["expected_outcome_schema_version"] == OUTCOME_SCHEMA_VERSION
    # eta100's definition is established and must match the implementation.
    from presage.evaluation.outcomes import Eta100Semantics

    semantics = Eta100Semantics.from_config(config.payload["eta100_semantics"])
    assert semantics.established is True
    assert semantics.electrode_area_cm2 == 0.975
    assert semantics.which_linear_sweep == "first_pre_stability"
    assert semantics.disagreements() == []
    semantics.require_implemented()


# --- Regression: the primary winner must be primary-eligible only ----------


def _matrix_with_ineligible_winner(tmp_path: Path) -> tuple[Path, pd.DataFrame, float]:
    """A matrix where the descriptor with the LARGEST |rho| is coverage-
    eligible but fails the DYNAMICALLY RESOLVED paired-n floor -- it must
    never be reported as the primary winner, and it must never appear in
    the "Top descriptors" report table.

    N=60. 20 experiments lack an outcome, so N_valid_eta100=40 and the
    floor resolves to ceil(0.75*40)=30 (see `resolve_min_paired_n`). The
    properly eligible descriptor has full coverage, so its paired_n is 40
    (comfortably >= 30). The bogus descriptor is finite for exactly
    48/60 = 0.80 experiments (clears the COVERAGE floor) but overlaps only
    28 of the 40 valid-outcome experiments (paired_n=28 < 30) -- and on
    exactly those 28 pairs it tracks the outcome almost perfectly, giving it
    the largest |rho| in the whole matrix despite being primary-ineligible.
    """
    rng = np.random.default_rng(17)
    y_full = 300.0 + 40.0 * rng.normal(size=N)
    y = y_full.copy()
    missing_outcome = np.zeros(N, dtype=bool)
    missing_outcome[:20] = True  # 20 experiments with no outcome at all
    y[missing_outcome] = np.nan
    valid_outcome = np.flatnonzero(~missing_outcome)  # 40 experiments

    frame = pd.DataFrame(
        {
            "experiment_id": [f"E{i:03d}" for i in range(N)],
            "campaign": ["C1"] * 30 + ["C2"] * 30,
        }
    )
    # A properly eligible descriptor: full coverage, real but modest signal.
    frame["atom__eligible__k_a1_s0p1"] = y_full + 60.0 * rng.normal(size=N)
    for i in range(8):
        frame[f"atom__noise{i:02d}__k_uniform"] = rng.normal(size=N)
    frame["recipe__deposition_time_s"] = rng.normal(size=N)

    # The ineligible descriptor: exactly 48/60 = 0.80 coverage (clears the
    # coverage floor), but paired with y on only 28 < 30 experiments.
    bogus = np.full(N, np.nan)
    bogus[missing_outcome] = rng.normal(size=int(missing_outcome.sum()))  # 20
    overlap = valid_outcome[:28]
    bogus[overlap] = y[overlap] + 1e-6 * rng.normal(size=overlap.size)
    assert np.isfinite(bogus).sum() == 48
    frame["atom__ineligible_but_huge__k_uniform"] = bogus

    path = tmp_path / "experiment_descriptors.csv"
    frame.to_csv(path, index=False)
    return path, frame, y


@pytest.fixture
def ineligible_winner_scenario(tmp_path):
    matrix_path, matrix, y = _matrix_with_ineligible_winner(tmp_path)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(
        tmp_path,
        n_descriptors_after_dedup=len(matrix.columns) - 2,
    )
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    n_descriptors = len(matrix.columns) - 2
    config_payload = yaml.safe_load(config_path.read_text())
    config_payload["frozen_inputs"]["expected_n_descriptors"] = n_descriptors
    config_path.write_text(yaml.safe_dump(config_payload, sort_keys=False))
    status = np.where(np.isfinite(y), "ok", "no_target_current_bracket")
    outcomes_path = tmp_path / "outcomes.csv"
    pd.DataFrame(
        {
            "experiment_id": matrix["experiment_id"],
            "campaign": matrix["campaign"],
            "eta100_mV": y,
            "status": status,
        }
    ).to_csv(outcomes_path, index=False)
    outcome_manifest_path = _outcome_manifest(tmp_path, outcomes_path)
    return {
        "matrix_path": matrix_path,
        "matrix": matrix,
        "registry_path": registry_path,
        "manifest_path": manifest_path,
        "config_path": config_path,
        "outcomes_path": outcomes_path,
        "outcome_manifest_path": outcome_manifest_path,
    }


def test_the_ineligible_descriptor_really_does_have_the_largest_rho(
    ineligible_winner_scenario,
):
    """Confirms the fixture actually exercises the bug: without the fix,
    the ineligible descriptor's raw |rho| exceeds every eligible one."""
    result = _run(ineligible_winner_scenario)
    bogus = result.associations.loc[
        result.associations["column_name"] == "atom__ineligible_but_huge__k_uniform"
    ].iloc[0]
    assert bogus["primary_eligible"] == False  # noqa: E712 - readability
    resolved = result.manifest["paired_n_resolution"]["resolved_min_paired_n"]
    assert resolved == 30  # ceil(0.75 * 40), see the fixture's docstring
    assert bogus["paired_n"] == 28
    assert bogus["paired_n"] < resolved
    eligible = result.associations[result.associations["primary_eligible"]]
    assert bogus["abs_spearman_rho"] > eligible["abs_spearman_rho"].max()


def test_the_primary_winner_is_never_an_ineligible_descriptor(
    ineligible_winner_scenario,
):
    result = _run(ineligible_winner_scenario)
    primary = result.manifest["primary"]
    assert primary["best_column"] != "atom__ineligible_but_huge__k_uniform"
    assert primary["best_column"] == "atom__eligible__k_a1_s0p1"
    assert primary["t_obs"] == pytest.approx(result.manifest["primary"]["t_obs"])
    # T_obs must equal the eligible winner's OWN |rho|, not the bogus one's.
    winner_row = result.associations.loc[
        result.associations["column_name"] == primary["best_column"]
    ].iloc[0]
    assert primary["t_obs"] == pytest.approx(winner_row["abs_spearman_rho"])


def test_the_report_never_lists_the_ineligible_descriptor_as_a_top_result(
    ineligible_winner_scenario, tmp_path
):
    result = _run(ineligible_winner_scenario)
    output = tmp_path / "eval_out"
    write_evaluation(result, output)
    report = (output / "report.md").read_text()
    top_section = report.split("## Top descriptors")[1].split("## Families")[0]
    assert "atom__ineligible_but_huge__k_uniform" not in top_section
    assert "atom__eligible__k_a1_s0p1" in top_section


# --- Regression: top-tail AUC must exclude missing-eta100 experiments ------


def test_top_tail_auc_ignores_experiments_with_no_outcome(tmp_path):
    """Inserting rows with missing eta100 must not change the AUC or the
    negative-class count, even when the inserted descriptor values are
    finite and would otherwise look like negatives."""
    rng = np.random.default_rng(23)
    n_core = 40
    campaigns = np.array(["C1"] * 20 + ["C2"] * 20)
    y_core = rng.normal(size=n_core)
    x_core = -y_core + 0.01 * rng.normal(size=n_core)  # strong, clean signal

    matrix_core = pd.DataFrame(
        {
            "experiment_id": [f"E{i:03d}" for i in range(n_core)],
            "campaign": campaigns,
            "atom__probe__k_uniform": x_core,
            "recipe__deposition_time_s": rng.normal(size=n_core),
        }
    )
    baseline_auc, baseline_pos, baseline_neg = _shortlist_auc(
        matrix_core, y_core, campaigns, "atom__probe__k_uniform"
    )

    # Now append 10 more experiments with NO valid outcome, but with FINITE,
    # even strongly "core-like" descriptor values -- exactly what would be
    # miscounted as negatives under the bug.
    n_extra = 10
    extra = pd.DataFrame(
        {
            "experiment_id": [f"X{i:03d}" for i in range(n_extra)],
            "campaign": ["C1"] * n_extra,
            "atom__probe__k_uniform": rng.normal(size=n_extra) * 5.0,
            "recipe__deposition_time_s": rng.normal(size=n_extra),
        }
    )
    matrix_full = pd.concat([matrix_core, extra], ignore_index=True)
    y_full = np.concatenate([y_core, np.full(n_extra, np.nan)])
    campaigns_full = np.concatenate([campaigns, np.array(["C1"] * n_extra)])

    full_auc, full_pos, full_neg = _shortlist_auc(
        matrix_full, y_full, campaigns_full, "atom__probe__k_uniform"
    )
    assert full_pos == baseline_pos
    assert full_neg == baseline_neg
    assert full_auc == pytest.approx(baseline_auc)


def _shortlist_auc(matrix, y, campaigns, column):
    """Directly exercise `_secondary_analyses` for one descriptor."""
    from presage.evaluation import report as report_module
    from presage.evaluation.statistics import spearman

    rho, _n = spearman(matrix[column].to_numpy(dtype=float), y)
    shortlist = pd.DataFrame(
        [{"column_name": column, "spearman_rho": rho}]
    )
    config = load_evaluation_config(Path("configs/evaluation_v1.yaml"))
    top = report_module._secondary_analyses(
        shortlist=shortlist,
        matrix=matrix,
        y=y,
        campaigns=campaigns,
        config=config,
    )
    row = top.iloc[0]
    return (
        row["top_tail_auc_oriented"],
        row["top_tail_n_best"],
        row["top_tail_n_rest"],
    )


# --- Regression: the outcome provenance chain -------------------------------


def test_verify_outcome_provenance_accepts_the_scenario_fixture(scenario):
    """Sanity: the fixture itself passes the checks under test below."""
    y, provenance = verify_outcome_provenance(
        config=load_evaluation_config(scenario["config_path"]),
        outcomes_path=scenario["outcomes_path"],
        outcome_manifest_path=scenario["outcome_manifest_path"],
        matrix=scenario["matrix"],
    )
    assert np.isfinite(y).sum() == N - 2
    assert provenance["n_matrix_rows"] == N
    assert provenance["n_outcome_rows"] == N
    assert provenance["eta100_semantics_established"] is True


def test_a_hand_edited_outcomes_csv_is_refused(scenario):
    """The outcome manifest's own output hash must match the file on disk."""
    frame = pd.read_csv(scenario["outcomes_path"])
    frame.loc[0, "eta100_mV"] = 12345.0
    frame.to_csv(scenario["outcomes_path"], index=False)
    with pytest.raises(FrozenInputError, match="outcomes.csv sha256"):
        _run(scenario)


def test_a_different_experiment_table_hash_in_the_outcome_manifest_is_refused(
    scenario,
):
    payload = json.loads(scenario["outcome_manifest_path"].read_text())
    payload["experiment_table_sha256"] = "wrong" * 12
    scenario["outcome_manifest_path"].write_text(json.dumps(payload))
    with pytest.raises(FrozenInputError, match="experiment table sha256"):
        _run(scenario)


def test_eta100_semantics_not_established_is_refused(scenario):
    payload = json.loads(scenario["outcome_manifest_path"].read_text())
    payload["eta100_semantics_established"] = False
    scenario["outcome_manifest_path"].write_text(json.dumps(payload))
    with pytest.raises(FrozenInputError, match="eta100_semantics_established"):
        _run(scenario)


def test_an_unexpected_outcome_schema_version_is_refused(scenario):
    payload = json.loads(scenario["outcome_manifest_path"].read_text())
    payload["outcome_schema_version"] = 999
    scenario["outcome_manifest_path"].write_text(json.dumps(payload))
    with pytest.raises(FrozenInputError, match="outcome_schema_version"):
        _run(scenario)


def test_a_missing_outcome_row_is_refused(scenario):
    """Exactly one row per frozen experiment -- fewer is refused."""
    frame = pd.read_csv(scenario["outcomes_path"])
    frame = frame.iloc[1:].reset_index(drop=True)
    frame.to_csv(scenario["outcomes_path"], index=False)
    outcome_manifest_path = _outcome_manifest(
        scenario["outcomes_path"].parent,
        scenario["outcomes_path"],
        name="regenerated_outcome_manifest.json",
    )
    with pytest.raises(FrozenInputError, match="do not exactly match"):
        run_evaluation(
            config=load_evaluation_config(scenario["config_path"]),
            matrix_path=scenario["matrix_path"],
            registry_path=scenario["registry_path"],
            descriptor_manifest_path=scenario["manifest_path"],
            outcomes_path=scenario["outcomes_path"],
            outcome_manifest_path=outcome_manifest_path,
        )


def test_an_extra_outcome_row_is_refused(scenario):
    """More rows than the frozen matrix has experiments is also refused."""
    frame = pd.read_csv(scenario["outcomes_path"])
    extra = frame.iloc[[0]].copy()
    extra["experiment_id"] = "NOT_IN_MATRIX"
    frame = pd.concat([frame, extra], ignore_index=True)
    frame.to_csv(scenario["outcomes_path"], index=False)
    outcome_manifest_path = _outcome_manifest(
        scenario["outcomes_path"].parent,
        scenario["outcomes_path"],
        name="regenerated_outcome_manifest.json",
    )
    with pytest.raises(FrozenInputError, match="do not exactly match"):
        run_evaluation(
            config=load_evaluation_config(scenario["config_path"]),
            matrix_path=scenario["matrix_path"],
            registry_path=scenario["registry_path"],
            descriptor_manifest_path=scenario["manifest_path"],
            outcomes_path=scenario["outcomes_path"],
            outcome_manifest_path=outcome_manifest_path,
        )


def test_a_duplicate_outcome_experiment_id_is_refused(scenario):
    frame = pd.read_csv(scenario["outcomes_path"])
    duplicate = frame.iloc[[0]].copy()
    frame = pd.concat([frame, duplicate], ignore_index=True)
    frame.to_csv(scenario["outcomes_path"], index=False)
    outcome_manifest_path = _outcome_manifest(
        scenario["outcomes_path"].parent,
        scenario["outcomes_path"],
        name="regenerated_outcome_manifest.json",
    )
    with pytest.raises(FrozenInputError, match="duplicate experiment IDs"):
        run_evaluation(
            config=load_evaluation_config(scenario["config_path"]),
            matrix_path=scenario["matrix_path"],
            registry_path=scenario["registry_path"],
            descriptor_manifest_path=scenario["manifest_path"],
            outcomes_path=scenario["outcomes_path"],
            outcome_manifest_path=outcome_manifest_path,
        )


def test_a_campaign_mismatch_between_outcomes_and_matrix_is_refused(scenario):
    frame = pd.read_csv(scenario["outcomes_path"])
    frame.loc[0, "campaign"] = "WRONG_CAMPAIGN"
    frame.to_csv(scenario["outcomes_path"], index=False)
    outcome_manifest_path = _outcome_manifest(
        scenario["outcomes_path"].parent,
        scenario["outcomes_path"],
        name="regenerated_outcome_manifest.json",
    )
    with pytest.raises(FrozenInputError, match="different campaign"):
        run_evaluation(
            config=load_evaluation_config(scenario["config_path"]),
            matrix_path=scenario["matrix_path"],
            registry_path=scenario["registry_path"],
            descriptor_manifest_path=scenario["manifest_path"],
            outcomes_path=scenario["outcomes_path"],
            outcome_manifest_path=outcome_manifest_path,
        )


def test_a_finite_eta100_on_a_non_ok_status_row_is_refused(scenario):
    frame = pd.read_csv(scenario["outcomes_path"])
    non_ok = frame.index[frame["status"] != "ok"][0]
    frame.loc[non_ok, "eta100_mV"] = 250.0
    frame.to_csv(scenario["outcomes_path"], index=False)
    outcome_manifest_path = _outcome_manifest(
        scenario["outcomes_path"].parent,
        scenario["outcomes_path"],
        name="regenerated_outcome_manifest.json",
    )
    with pytest.raises(FrozenInputError, match="non-'ok'"):
        run_evaluation(
            config=load_evaluation_config(scenario["config_path"]),
            matrix_path=scenario["matrix_path"],
            registry_path=scenario["registry_path"],
            descriptor_manifest_path=scenario["manifest_path"],
            outcomes_path=scenario["outcomes_path"],
            outcome_manifest_path=outcome_manifest_path,
        )


def test_a_missing_eta100_on_an_ok_status_row_is_refused(scenario):
    frame = pd.read_csv(scenario["outcomes_path"])
    ok = frame.index[frame["status"] == "ok"][0]
    frame.loc[ok, "eta100_mV"] = np.nan
    frame.to_csv(scenario["outcomes_path"], index=False)
    outcome_manifest_path = _outcome_manifest(
        scenario["outcomes_path"].parent,
        scenario["outcomes_path"],
        name="regenerated_outcome_manifest.json",
    )
    with pytest.raises(FrozenInputError, match="status 'ok'"):
        run_evaluation(
            config=load_evaluation_config(scenario["config_path"]),
            matrix_path=scenario["matrix_path"],
            registry_path=scenario["registry_path"],
            descriptor_manifest_path=scenario["manifest_path"],
            outcomes_path=scenario["outcomes_path"],
            outcome_manifest_path=outcome_manifest_path,
        )


def test_the_cli_requires_the_outcome_manifest_flag(scenario, tmp_path):
    result = runner.invoke(
        app,
        [
            "evaluation", "run",
            "--matrix", str(scenario["matrix_path"]),
            "--registry", str(scenario["registry_path"]),
            "--descriptor-manifest", str(scenario["manifest_path"]),
            "--outcomes", str(scenario["outcomes_path"]),
            "--output", str(tmp_path / "no_manifest_flag"),
            "--config", str(scenario["config_path"]),
        ],
    )
    assert result.exit_code != 0
    assert "outcome-manifest" in result.output.lower()


def test_the_evaluation_manifest_records_verified_outcome_provenance(scenario):
    manifest = _run(scenario).manifest
    provenance = manifest["outcome_provenance"]
    assert provenance["outcome_manifest_sha256"]
    assert provenance["outcomes_csv_sha256"]
    assert provenance["experiment_table_sha256"] == EXPERIMENT_TABLE_SHA256
    assert provenance["eta100_semantics_established"] is True
