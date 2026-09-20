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
from presage.evaluation.report import (
    FrozenInputError,
    descriptor_eligibility,
    load_evaluation_config,
    run_evaluation,
    verify_frozen_inputs,
    write_evaluation,
)
from presage.ingest.hashing import sha256_file

runner = CliRunner()

N = 60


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
    base["eligibility"]["min_paired_n"] = int(0.75 * N)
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
    path = tmp_path / "outcomes.csv"
    pd.DataFrame(
        {
            "experiment_id": matrix["experiment_id"],
            "campaign": matrix["campaign"],
            "eta100_mV": eta,
        }
    ).to_csv(path, index=False)
    return path


@pytest.fixture
def scenario(tmp_path):
    matrix_path, matrix, signal = _matrix(tmp_path)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(tmp_path)
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    outcomes_path = _outcomes(tmp_path, matrix, signal)
    return {
        "matrix_path": matrix_path,
        "matrix": matrix,
        "registry_path": registry_path,
        "manifest_path": manifest_path,
        "config_path": config_path,
        "outcomes_path": outcomes_path,
        "tmp": tmp_path,
    }


def _run(scenario):
    return run_evaluation(
        config=load_evaluation_config(scenario["config_path"]),
        matrix_path=scenario["matrix_path"],
        registry_path=scenario["registry_path"],
        descriptor_manifest_path=scenario["manifest_path"],
        outcomes_path=scenario["outcomes_path"],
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
    with pytest.raises(FrozenInputError, match="provisional"):
        run_evaluation(
            config=load_evaluation_config(config_path),
            matrix_path=matrix_path,
            registry_path=registry_path,
            descriptor_manifest_path=manifest_path,
            outcomes_path=outcomes_path,
        )


def test_a_manifest_admitting_outcome_use_aborts(tmp_path):
    matrix_path, matrix, signal = _matrix(tmp_path)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(tmp_path, models_fitted=True)
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    outcomes_path = _outcomes(tmp_path, matrix, signal)
    with pytest.raises(FrozenInputError, match="models_fitted"):
        run_evaluation(
            config=load_evaluation_config(config_path),
            matrix_path=matrix_path,
            registry_path=registry_path,
            descriptor_manifest_path=manifest_path,
            outcomes_path=outcomes_path,
        )


def test_mismatched_upstream_atomistic_hashes_abort(tmp_path):
    matrix_path, matrix, signal = _matrix(tmp_path)
    registry_path = _registry(tmp_path, matrix)
    manifest_path = _descriptor_manifest(tmp_path, geometry_features_sha256="WRONG")
    config_path = _config(tmp_path, matrix_path, registry_path, manifest_path)
    outcomes_path = _outcomes(tmp_path, matrix, signal)
    with pytest.raises(FrozenInputError, match="geometry_features_sha256"):
        run_evaluation(
            config=load_evaluation_config(config_path),
            matrix_path=matrix_path,
            registry_path=registry_path,
            descriptor_manifest_path=manifest_path,
            outcomes_path=outcomes_path,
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
    result = run_evaluation(
        config=load_evaluation_config(config_path),
        matrix_path=matrix_path,
        registry_path=registry_path,
        descriptor_manifest_path=manifest_path,
        outcomes_path=outcomes_path,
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
            "--output", str(tmp_path / "refused"),
            "--config", str(scenario["config_path"]),
        ],
    )
    assert result.exit_code == 1


def test_the_shipped_config_freezes_the_preregistered_contract():
    config = load_evaluation_config(Path("configs/evaluation_v1.yaml"))
    assert config.eligibility["min_finite_coverage"] == 0.80
    assert config.eligibility["min_paired_n"] == 139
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
    # eta100's definition is established and must match the implementation.
    from presage.evaluation.outcomes import Eta100Semantics

    semantics = Eta100Semantics.from_config(config.payload["eta100_semantics"])
    assert semantics.established is True
    assert semantics.electrode_area_cm2 == 0.975
    assert semantics.which_linear_sweep == "first_pre_stability"
    assert semantics.disagreements() == []
    semantics.require_implemented()
