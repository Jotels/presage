from __future__ import annotations

import math

from presage.ingest.deposition import find_deposition_csv, parse_deposition_csv
from tests.conftest import write_deposition_csv


def test_raw_constant_current_duration_matches_expected_2x_nominal(tmp_path):
    # nominal deposition_time_s = 600 -> expect ~1200s of raw Constant Current.
    csv_path = tmp_path / "Ni_Mo_optdep_data_test.csv"
    write_deposition_csv(csv_path, n_cc_rows=601, dt_s=2.0)

    result = parse_deposition_csv(csv_path)

    assert result.fields["deposition_time_raw_constant_current_s"] == 1200.0


def test_find_deposition_csv_matches_optdep_pattern(tmp_path):
    write_deposition_csv(tmp_path / "Ni_Mo_optdep_data_exp1.csv", n_cc_rows=10)
    (tmp_path / "Testing_data_exp1.csv").write_text("Step name\n")

    found = find_deposition_csv(tmp_path)

    assert found is not None
    assert "optdep" in found.name.lower()


def test_current_and_voltage_summaries(tmp_path):
    csv_path = tmp_path / "Ni_Mo_optdep_data_test.csv"
    write_deposition_csv(
        csv_path,
        n_cc_rows=101,
        dt_s=1.0,
        current_a=-0.5,
        voltage_start=0.3,
        voltage_end=0.7,
    )

    result = parse_deposition_csv(csv_path)

    assert result.fields["raw_current_A_mean"] == -0.5
    assert result.fields["raw_current_A_min"] == -0.5
    assert result.fields["raw_current_A_max"] == -0.5
    # Sign is preserved, not converted to a magnitude.
    assert result.fields["raw_current_A_mean"] < 0

    assert math.isclose(
        result.fields["raw_working_electrode_voltage_V_min"], 0.3, abs_tol=1e-9
    )
    assert math.isclose(
        result.fields["raw_working_electrode_voltage_V_max"], 0.7, abs_tol=1e-9
    )


def test_initial_and_final_10pct_voltage_medians(tmp_path):
    csv_path = tmp_path / "Ni_Mo_optdep_data_test.csv"
    write_deposition_csv(
        csv_path, n_cc_rows=100, dt_s=1.0, voltage_start=0.0, voltage_end=0.99
    )

    result = parse_deposition_csv(csv_path)

    initial = result.fields["raw_working_electrode_voltage_V_initial_10pct_median"]
    final = result.fields["raw_working_electrode_voltage_V_final_10pct_median"]
    assert initial < 0.2
    assert final > 0.8
    assert initial < final


def test_charge_integration_of_constant_current(tmp_path):
    csv_path = tmp_path / "Ni_Mo_optdep_data_test.csv"
    write_deposition_csv(csv_path, n_cc_rows=101, dt_s=1.0, current_a=-0.5)

    result = parse_deposition_csv(csv_path)

    duration = result.fields["deposition_time_raw_constant_current_s"]
    expected_charge = -0.5 * duration
    assert math.isclose(
        result.fields["raw_applied_charge_C"], expected_charge, rel_tol=1e-6
    )


def test_malformed_deposition_csv_reports_issue(tmp_path):
    csv_path = tmp_path / "Ni_Mo_optdep_data_bad.csv"
    csv_path.write_text("not,a,valid,deposition,csv\n1,2,3,4,5\n")

    result = parse_deposition_csv(csv_path)

    issue_codes = {i.issue_code for i in result.issues}
    assert "malformed_deposition_csv" in issue_codes
