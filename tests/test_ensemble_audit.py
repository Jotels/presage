from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from presage.ensemble.audit import audit_bulk_ensemble
from presage.ensemble.generator import manifest_path


def _copy(small_bulk_ensemble, tmp_path):
    destination = tmp_path / "bulk"
    shutil.copytree(small_bulk_ensemble["root"], destination)
    return destination, small_bulk_ensemble["config"]


def test_clean_ensemble_passes_audit(small_bulk_ensemble):
    """The small fixture inherits production's ordered-phase config, which
    genuinely cannot recover delta-NiMo from the packaged AFLOW library --
    so a clean ensemble still ships exactly the recorded
    `ordered_phase_prototype_unavailable` warning. A clean audit means zero
    *errors*, not zero findings: the audit must not hide a real, recorded
    generation warning."""
    report = audit_bulk_ensemble(
        small_bulk_ensemble["root"], small_bulk_ensemble["config"]
    )
    assert report.ok, [f.message for f in report.errors]
    assert report.errors == []
    warnings = [f for f in report.findings if f.severity == "warning"]
    # The tiny test SQS settings can also deterministically produce an
    # exact-duplicate warning; only the ordered-phase warning is required.
    assert "ordered_phase_prototype_unavailable" in {f.code for f in warnings}
    assert report.n_structures_checked == len(
        pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    )
    assert report.n_experiments == 3
    assert report.n_links == 33


def test_committed_generation_warning_surfaces_as_audit_warning(small_bulk_ensemble):
    """The generated ensemble's generation_issues.csv is part of the
    authoritative contract: any recorded issue must appear in the audit
    with its recorded severity preserved, not be silently swallowed."""
    issues = pd.read_csv(small_bulk_ensemble["root"] / "generation_issues.csv")
    matching_rows = issues[
        issues["issue_code"] == "ordered_phase_prototype_unavailable"
    ]
    assert len(matching_rows) == 1
    assert matching_rows.iloc[0]["severity"] == "warning"

    report = audit_bulk_ensemble(
        small_bulk_ensemble["root"], small_bulk_ensemble["config"]
    )
    matching = [
        f for f in report.findings if f.code == "ordered_phase_prototype_unavailable"
    ]
    assert len(matching) == 1
    assert matching[0].severity == "warning"
    assert report.ok  # a warning alone must not fail the audit


def test_generation_error_causes_audit_failure(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    issues = pd.read_csv(root / "generation_issues.csv")
    error_row = {
        "issue_code": "synthetic_test_error",
        "severity": "error",
        "message": "synthetic error injected for testing",
        "family": None,
        "subtype": None,
        "x_Mo": None,
        "structure_id": None,
        "details_json": None,
    }
    issues = pd.concat([issues, pd.DataFrame([error_row])], ignore_index=True)
    issues.to_csv(root / "generation_issues.csv", index=False)
    # Isolate this check from the (now-mismatched) manifest counts.
    manifest = json.loads(manifest_path(root).read_text())
    manifest.pop("n_issues", None)
    manifest.pop("issues_by_code", None)
    manifest_path(root).write_text(json.dumps(manifest))

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "synthetic_test_error" in {f.code for f in report.errors}


def test_n_issues_mismatch_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    manifest = json.loads(manifest_path(root).read_text())
    manifest["n_issues"] = manifest["n_issues"] + 5
    manifest_path(root).write_text(json.dumps(manifest))

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "manifest_count_mismatch" in {f.code for f in report.errors}


def test_issues_by_code_mismatch_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    manifest = json.loads(manifest_path(root).read_text())
    manifest["issues_by_code"] = {"some_other_code": 1}
    manifest_path(root).write_text(json.dumps(manifest))

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "manifest_issues_by_code_mismatch" in {f.code for f in report.errors}


def test_malformed_generation_issues_table_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    pd.DataFrame({"issue_code": ["x"], "message": ["missing severity column"]}).to_csv(
        root / "generation_issues.csv", index=False
    )

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "malformed_generation_issues_table" in {f.code for f in report.errors}


def test_invalid_severity_in_generation_issues_fails_audit(
    small_bulk_ensemble, tmp_path
):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    issues = pd.read_csv(root / "generation_issues.csv")
    issues.loc[0, "severity"] = "not_a_real_severity"
    issues.to_csv(root / "generation_issues.csv", index=False)
    manifest = json.loads(manifest_path(root).read_text())
    manifest.pop("issues_by_code", None)
    manifest_path(root).write_text(json.dumps(manifest))

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "malformed_generation_issue_row" in {f.code for f in report.errors}


def test_config_hash_mismatch_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    manifest = json.loads(manifest_path(root).read_text())
    config_path = manifest["config_path"]
    assert config_path is not None
    original = Path(config_path).read_text()
    Path(config_path).write_text(original + "\n# tampered after generation\n")
    try:
        report = audit_bulk_ensemble(root, config)
    finally:
        Path(config_path).write_text(original)

    assert not report.ok
    assert "source_file_hash_mismatch" in {f.code for f in report.errors}


def test_experiments_input_hash_mismatch_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    manifest = json.loads(manifest_path(root).read_text())
    experiments_path = Path(manifest["experiments_input_path"])
    assert experiments_path.is_file()
    original = experiments_path.read_text()
    experiments_path.write_text(original + "extra_experiment_id\n")
    try:
        report = audit_bulk_ensemble(root, config)
    finally:
        experiments_path.write_text(original)

    assert not report.ok
    assert "source_file_hash_mismatch" in {f.code for f in report.errors}


def test_unavailable_source_file_yields_warning_not_failure(
    small_bulk_ensemble, tmp_path
):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    manifest = json.loads(manifest_path(root).read_text())
    manifest["config_path"] = str(tmp_path / "this_file_does_not_exist.yaml")
    manifest["experiments_input_path"] = str(
        tmp_path / "this_experiments_file_does_not_exist.parquet"
    )
    manifest_path(root).write_text(json.dumps(manifest))

    report = audit_bulk_ensemble(root, config)
    codes = {f.code for f in report.findings}
    assert "source_file_unavailable_for_hash_check" in codes
    unavailable = [
        f for f in report.findings if f.code == "source_file_unavailable_for_hash_check"
    ]
    assert all(f.severity == "warning" for f in unavailable)
    assert len(unavailable) == 2
    # Missing SOURCE files must not make the (unrelated) ensemble structurally invalid.
    assert report.ok


def test_unexpected_experiments_input_columns_read_fails_audit(
    small_bulk_ensemble, tmp_path
):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    manifest = json.loads(manifest_path(root).read_text())
    manifest["experiments_input_columns_read"] = [
        "presage_experiment_id",
        "eta_100_mV",
    ]
    manifest_path(root).write_text(json.dumps(manifest))

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "unexpected_experiments_input_columns_read" in {
        f.code for f in report.errors
    }


def test_missing_structure_file_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    sorted((root / "structures").glob("*.json"))[0].unlink()

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "missing_structure_file" in {f.code for f in report.errors}


def test_tampered_structure_json_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    target = sorted((root / "structures").glob("*.json"))[0]
    payload = json.loads(target.read_text())
    payload["positions_A"][0][0] += 0.5  # stale structure_id left in place
    target.write_text(json.dumps(payload))

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    codes = {f.code for f in report.errors}
    assert "structure_file_hash_mismatch" in codes
    # PortableStructure self-validation rejects the tampered content too.
    assert "structure_json_invalid" in codes


def test_tampered_manifest_hash_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    manifest = json.loads(manifest_path(root).read_text())
    manifest["output_sha256"]["structures.csv"] = "0" * 64
    manifest_path(root).write_text(json.dumps(manifest))

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "manifest_hash_mismatch" in {f.code for f in report.errors}


def test_manifest_count_mismatch_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    manifest = json.loads(manifest_path(root).read_text())
    manifest["n_structures"] = 99999
    manifest.pop("output_sha256", None)  # isolate the count check
    manifest_path(root).write_text(json.dumps(manifest))

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "manifest_count_mismatch" in {f.code for f in report.errors}


def test_incomplete_experiment_support_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    support = pd.read_csv(root / "experiment_composition_support.csv")
    support = support.iloc[1:]  # drop one link
    support.to_csv(root / "experiment_composition_support.csv", index=False)

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    codes = {f.code for f in report.errors}
    assert codes & {
        "incomplete_experiment_support",
        "experiment_support_count_mismatch",
    }


def test_weighted_support_fails_audit(small_bulk_ensemble, tmp_path):
    """PR3 must not ship weighted composition support."""
    root, config = _copy(small_bulk_ensemble, tmp_path)
    support = pd.read_csv(root / "experiment_composition_support.csv")
    support.loc[0, "weighting_status"] = "recipe_conditioned"
    support.to_csv(root / "experiment_composition_support.csv", index=False)

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "unexpected_weighting_status" in {f.code for f in report.errors}


def test_duplicate_structure_rows_fail_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    structures = pd.read_csv(root / "structures.csv")
    pd.concat([structures, structures.iloc[[0]]]).to_csv(
        root / "structures.csv", index=False
    )

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "duplicate_structure_id" in {f.code for f in report.errors}


def test_tampered_composition_hypothesis_id_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    hypotheses = pd.read_csv(root / "composition_hypotheses.csv")
    hypotheses.loc[0, "x_Mo"] = 0.123  # ID no longer matches its content
    hypotheses.to_csv(root / "composition_hypotheses.csv", index=False)

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "composition_hypothesis_id_mismatch" in {f.code for f in report.errors}


def test_missing_output_file_fails_audit(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    (root / "structures.csv").unlink()

    report = audit_bulk_ensemble(root, config)
    assert not report.ok
    assert "missing_output_file" in {f.code for f in report.errors}


def test_orphan_structure_file_is_a_warning_not_an_error(small_bulk_ensemble, tmp_path):
    root, config = _copy(small_bulk_ensemble, tmp_path)
    (root / "structures" / "orphan.json").write_text("{}")

    report = audit_bulk_ensemble(root, config)
    assert report.ok
    assert "orphan_structure_file" in {f.code for f in report.findings}
