from __future__ import annotations

import datetime as dt

from presage.ingest.temperature import parse_temperature_json
from tests.conftest import write_temperature_json


def test_deposition_interval_alignment_and_temp_electrolyte_summary(tmp_path):
    start_abs = "25_05_2025 22:54:28"
    path = tmp_path / "temperature_data.json"
    write_temperature_json(path, start_abs=start_abs, n_points=200, dt_s=2.0)

    start_dt = dt.datetime.strptime(start_abs, "%d_%m_%Y %H:%M:%S")
    window = (start_dt, start_dt + dt.timedelta(seconds=100))

    result = parse_temperature_json(path, deposition_window=window, testing_window=None)

    assert result.fields["temp_electrolyte_c_mean"] is not None
    assert result.fields["temp_electrolyte_c_min"] is not None
    assert result.fields["temp_electrolyte_c_max"] is not None
    assert result.fields["temp_electrolyte_c_p05"] is not None
    assert result.fields["temp_copper_holder_dep_c_mean"] is not None
    assert result.fields["heating_power_dep_mean"] == 255.0
    assert not result.issues


def test_alignment_failure_when_window_outside_range(tmp_path):
    start_abs = "25_05_2025 22:54:28"
    path = tmp_path / "temperature_data.json"
    write_temperature_json(path, start_abs=start_abs, n_points=50, dt_s=2.0)

    far_future = dt.datetime(2030, 1, 1)
    window = (far_future, far_future + dt.timedelta(seconds=10))

    result = parse_temperature_json(path, deposition_window=window, testing_window=None)

    assert result.fields.get("temp_electrolyte_c_mean") is None
    issue_codes = {i.issue_code for i in result.issues}
    assert "temperature_alignment_failed" in issue_codes


def test_malformed_temperature_file_reports_issue(tmp_path):
    path = tmp_path / "temperature_data.json"
    path.write_bytes(b"\x00" * 100)

    result = parse_temperature_json(path, deposition_window=None, testing_window=None)

    issue_codes = {i.issue_code for i in result.issues}
    assert "malformed_temperature_file" in issue_codes
