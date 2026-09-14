from __future__ import annotations

import json
import shutil

import pandas as pd

from presage.ensemble.audit import audit_bulk_ensemble
from presage.ensemble.generator import manifest_path


def _copy(small_bulk_ensemble, tmp_path):
    destination = tmp_path / "bulk"
    shutil.copytree(small_bulk_ensemble["root"], destination)
    return destination, small_bulk_ensemble["config"]


def test_clean_ensemble_passes_audit(small_bulk_ensemble):
    report = audit_bulk_ensemble(
        small_bulk_ensemble["root"], small_bulk_ensemble["config"]
    )
    assert report.ok, [f.message for f in report.errors]
    assert report.findings == []
    assert report.n_structures_checked == len(
        pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    )
    assert report.n_experiments == 3
    assert report.n_links == 33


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
