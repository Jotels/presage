from __future__ import annotations

import json

import pandas as pd

from presage.ingest.pipeline import (
    run_legacy_ingest,
    write_manifest,
    write_outputs,
)
from tests.conftest import build_full_experiment, make_parameter_dict


def _campaign_dir(root, name="Strategy_1_UCB_beta_1"):
    outer = root / name
    outer.mkdir(parents=True)
    inner = outer / name
    inner.mkdir()
    return inner


def test_malformed_experiment_does_not_stop_campaign_ingestion(legacy_root_factory):
    root = legacy_root_factory()
    inner = _campaign_dir(root)
    build_full_experiment(inner, "01_01_2025_00_00__exp_1")
    build_full_experiment(inner, "01_01_2025_01_00__exp_2", malformed_parameters=True)
    build_full_experiment(inner, "01_01_2025_02_00__exp_3")

    result = run_legacy_ingest(root)

    assert len(result.records) == 3
    issue_codes = {i.issue_code for i in result.issues}
    assert "malformed_parameter_file" in issue_codes


def test_unexpected_deposition_duration_issue_raised_when_materially_off(
    legacy_root_factory,
):
    root = legacy_root_factory()
    inner = _campaign_dir(root)
    # nominal 600s -> expected ~1200s raw; give it only ~600s raw (way off).
    build_full_experiment(
        inner,
        "01_01_2025_00_00__exp_1",
        deposition_time_s=600.0,
        n_cc_rows=301,
        dt_s=2.0,  # duration = 600s, expected 1200s -> 50% off
    )

    result = run_legacy_ingest(root)

    issue_codes = {i.issue_code for i in result.issues}
    assert "unexpected_deposition_duration" in issue_codes


def test_expected_2x_duration_raises_no_issue(legacy_root_factory):
    root = legacy_root_factory()
    inner = _campaign_dir(root)
    build_full_experiment(
        inner,
        "01_01_2025_00_00__exp_1",
        deposition_time_s=600.0,
        n_cc_rows=601,
        dt_s=2.0,  # duration = 1200s, exactly expected
    )

    result = run_legacy_ingest(root)

    issue_codes = {i.issue_code for i in result.issues}
    assert "unexpected_deposition_duration" not in issue_codes
    record = result.records[0]
    assert record.deposition_duration_ratio_raw_to_nominal == 2.0


def test_measured_solid_composition_always_null_and_bath_not_solid(
    legacy_root_factory,
):
    root = legacy_root_factory()
    inner = _campaign_dir(root)
    build_full_experiment(inner, "01_01_2025_00_00__exp_1")

    result = run_legacy_ingest(root)

    record = result.records[0]
    assert record.measured_solid_composition_json is None
    assert record.measured_solid_composition_source is None
    bath = json.loads(record.bath_concentrations_raw_json)
    assert "NiSO4" in bath
    # No Ni/Mo atomic fraction key derived from bath chemistry.
    assert record.bath_NiSO4_mol_L == 0.042
    issue_codes = {i.issue_code for i in result.issues}
    assert "missing_measured_solid_composition" in issue_codes


def test_legacy_realized_start_temperature_kept_distinct_from_full_interval_stats(
    legacy_root_factory,
):
    root = legacy_root_factory()
    inner = _campaign_dir(root)
    exp_dir = inner / "01_01_2025_00_00__exp_1"
    exp_dir.mkdir(parents=True)

    param_dict = make_parameter_dict()
    wrapper_key, inner_dict = next(iter(param_dict.items()))
    inner_dict["Realized deposition temperature C"] = 40.0
    (exp_dir / "Exp_1_parameter_dict.json").write_text(json.dumps(param_dict))

    from tests.conftest import write_deposition_csv, write_temperature_json

    write_deposition_csv(
        exp_dir / "Ni_Mo_optdep_data_exp1.csv", n_cc_rows=101, dt_s=2.0
    )
    write_temperature_json(exp_dir / "temperature_data.json", n_points=200, dt_s=2.0)

    result = run_legacy_ingest(root)
    record = result.records[0]

    assert record.legacy_realized_deposition_start_temperature_c == 40.0
    # The full-interval mean is computed independently and need not match.
    assert record.temp_electrolyte_c_mean is not None
    assert (
        record.temp_electrolyte_c_mean
        != record.legacy_realized_deposition_start_temperature_c
    )


def test_source_file_inventory_generation(legacy_root_factory):
    root = legacy_root_factory()
    inner = _campaign_dir(root)
    build_full_experiment(inner, "01_01_2025_00_00__exp_1")

    result = run_legacy_ingest(root)

    categories = {row.category for row in result.file_inventory}
    assert "parameters" in categories
    assert "deposition" in categories
    assert "testing" in categories
    assert "temperature" in categories
    for row in result.file_inventory:
        assert row.sha256 is not None
        assert row.size_bytes > 0


def test_output_generation(tmp_path, legacy_root_factory):
    root = legacy_root_factory()
    inner = _campaign_dir(root)
    build_full_experiment(inner, "01_01_2025_00_00__exp_1")

    result = run_legacy_ingest(root)
    output_dir = tmp_path / "processed"
    paths = write_outputs(result, output_dir)
    manifest_path = write_manifest(
        result, root, output_dir, tmp_path / "docs" / "legacy_data_manifest.md"
    )

    for path in paths.values():
        assert path.exists()
    assert manifest_path.exists()

    df = pd.read_csv(paths["experiments_csv"])
    assert len(df) == 1
    assert "presage_experiment_id" in df.columns
    assert "eta_100" not in df.columns


def test_no_duplicate_experiment_ids_across_campaigns(legacy_root_factory):
    root = legacy_root_factory()
    for name in ["Strategy_1_UCB_beta_1", "Strategy_2_UCB_beta_5"]:
        inner = _campaign_dir(root, name)
        build_full_experiment(inner, "01_01_2025_00_00__exp_1")

    result = run_legacy_ingest(root)

    assert len(result.records) == 2
    assert result.duplicate_id_count == 0
    ids = [r.presage_experiment_id for r in result.records]
    assert len(ids) == len(set(ids))
