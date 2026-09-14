from __future__ import annotations

import json
from pathlib import Path

from presage.ingest.parameters import parse_parameter_file
from tests.conftest import make_parameter_dict


def _write_param_file(tmp_path: Path, param_dict: dict) -> Path:
    p = tmp_path / "Exp_1_parameter_dict.json"
    p.write_text(json.dumps(param_dict))
    return p


def test_deposition_and_testing_temperature_keys_are_celsius(tmp_path):
    param_dict = make_parameter_dict(deposition_t_k=56.0, testing_t_k=80.0)
    path = _write_param_file(tmp_path, param_dict)

    result = parse_parameter_file(path, "some_folder__exp_9")

    assert result.fields["deposition_temperature_target_c"] == 56.0
    assert result.fields["testing_temperature_target_c"] == 80.0
    assert result.fields["legacy_temperature_field_name_deposition"] == "Deposition_T_K"
    assert result.fields["legacy_temperature_field_name_testing"] == "Testing_T_K"
    # No 273.15 subtraction, and no per-experiment ambiguity issue raised.
    issue_codes = {i.issue_code for i in result.issues}
    assert "unrecognized_legacy_schema" not in issue_codes


def test_folder_number_and_cycle_number_stored_independently_no_mismatch_issue(
    tmp_path,
):
    param_dict = make_parameter_dict(experiment_cycle_number=21)
    path = _write_param_file(tmp_path, param_dict)

    result = parse_parameter_file(path, "some_folder__exp_27")

    assert result.fields["legacy_folder_experiment_number"] == 27
    assert result.fields["experiment_cycle_number"] == 21
    issue_codes = {i.issue_code for i in result.issues}
    assert "folder_number_cycle_number_mismatch" not in issue_codes


def test_bath_composition_is_not_mapped_to_solid_composition(tmp_path):
    param_dict = make_parameter_dict()
    path = _write_param_file(tmp_path, param_dict)

    result = parse_parameter_file(path, "folder__exp_1")

    assert result.fields["measured_solid_composition_json"] is None
    assert result.fields["measured_solid_composition_source"] is None
    bath_canonical = json.loads(result.fields["bath_concentrations_canonical_json"])
    assert "Na2MoO4" in bath_canonical
    assert result.fields["bath_NiSO4_mol_L"] == 0.042
    issue_codes = {i.issue_code for i in result.issues}
    assert "missing_measured_solid_composition" in issue_codes


def test_roll_while_depositing_parsed_as_bool(tmp_path):
    param_dict = make_parameter_dict(roll_while_depositing="True")
    path = _write_param_file(tmp_path, param_dict)

    result = parse_parameter_file(path, "folder__exp_1")

    assert result.fields["roll_while_depositing"] is True


def test_malformed_parameter_file_reports_issue_not_raises(tmp_path):
    path = tmp_path / "Exp_1_parameter_dict.json"
    path.write_text("{not valid json")

    result = parse_parameter_file(path, "folder__exp_1")

    assert result.raw_inner is None
    issue_codes = {i.issue_code for i in result.issues}
    assert "malformed_parameter_file" in issue_codes


def test_unrecognized_schema_issue_when_core_keys_missing(tmp_path):
    param_dict = make_parameter_dict(include_core_keys=False)
    path = _write_param_file(tmp_path, param_dict)

    result = parse_parameter_file(path, "folder__exp_1")

    issue_codes = {i.issue_code for i in result.issues}
    assert "unrecognized_legacy_schema" in issue_codes
