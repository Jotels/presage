from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from presage.cli import app
from presage.ensemble import cli as ensemble_cli
from presage.ensemble.smoke import select_smoke_structures

from .calc_helpers import FakeProvider
from .coverage_helpers import (
    V2_PLAN_CONFIG_PATH,
    write_synthetic_bulk_config,
    write_synthetic_case,
    write_synthetic_surface_config,
)
from .ensemble_helpers import write_experiments_csv, write_small_config

runner = CliRunner()


def _patch_provider(monkeypatch) -> FakeProvider:
    provider = FakeProvider("uma-s-1p2p1")
    monkeypatch.setattr(ensemble_cli, "get_provider", lambda checkpoint: provider)
    return provider


def test_ensemble_subcommands_exist():
    result = runner.invoke(app, ["ensemble", "--help"])
    assert result.exit_code == 0
    for name in ("generate-bulk", "audit-bulk", "summary-bulk", "uma-smoke-bulk"):
        assert name in result.stdout


def test_generate_bulk_then_audit_and_summary(tmp_path):
    config_path = write_small_config(tmp_path)
    experiments = write_experiments_csv(tmp_path, ["exp_1", "exp_2"])
    root = tmp_path / "bulk"

    generated = runner.invoke(
        app,
        [
            "ensemble",
            "generate-bulk",
            "--experiments",
            str(experiments),
            "--output",
            str(root),
            "--config",
            str(config_path),
            "--docs-dir",
            str(tmp_path / "docs"),
            "--quiet",
        ],
    )
    assert generated.exit_code == 0, generated.stdout
    assert "PRESAGE bulk ensemble generation" in generated.stdout
    assert (root / "generation_manifest.json").is_file()
    assert (tmp_path / "docs" / "bulk_ensemble_manifest.md").is_file()

    audited = runner.invoke(
        app,
        ["ensemble", "audit-bulk", "--root", str(root), "--config", str(config_path)],
    )
    assert audited.exit_code == 0, audited.stdout
    assert "audit: OK" in audited.stdout

    summary = runner.invoke(app, ["ensemble", "summary-bulk", "--root", str(root)])
    assert summary.exit_code == 0, summary.stdout
    assert "PRESAGE bulk Ni-Mo ensemble summary" in summary.stdout
    assert "No UMA production calculation has been performed" in summary.stdout


def test_generate_bulk_refuses_to_overwrite_without_force(tmp_path):
    config_path = write_small_config(tmp_path)
    experiments = write_experiments_csv(tmp_path, ["exp_1"])
    root = tmp_path / "bulk"
    args = [
        "ensemble",
        "generate-bulk",
        "--experiments",
        str(experiments),
        "--output",
        str(root),
        "--config",
        str(config_path),
        "--quiet",
        "--docs-dir",
        str(tmp_path / "docs"),
    ]
    assert runner.invoke(app, args).exit_code == 0
    assert runner.invoke(app, args).exit_code != 0
    assert runner.invoke(app, [*args, "--force"]).exit_code == 0


def test_generate_bulk_fails_cleanly_on_missing_experiments(tmp_path):
    result = runner.invoke(
        app,
        [
            "ensemble",
            "generate-bulk",
            "--experiments",
            str(tmp_path / "nope.parquet"),
            "--output",
            str(tmp_path / "bulk"),
        ],
    )
    assert result.exit_code != 0


def test_audit_bulk_exits_non_zero_on_integrity_failure(small_bulk_ensemble, tmp_path):
    import shutil

    root = tmp_path / "bulk"
    shutil.copytree(small_bulk_ensemble["root"], root)
    sorted((root / "structures").glob("*.json"))[0].unlink()

    result = runner.invoke(app, ["ensemble", "audit-bulk", "--root", str(root)])
    assert result.exit_code == 1
    assert "missing_structure_file" in result.stdout


def test_audit_bulk_fails_cleanly_on_missing_root(tmp_path):
    result = runner.invoke(
        app, ["ensemble", "audit-bulk", "--root", str(tmp_path / "nope")]
    )
    assert result.exit_code != 0


# --- UMA smoke (never loads the real model) --------------------------------


def test_uma_smoke_bulk_runs_with_an_injected_fake_provider(
    small_bulk_ensemble, tmp_path, monkeypatch
):
    provider = _patch_provider(monkeypatch)
    output = tmp_path / "smoke"

    result = runner.invoke(
        app,
        [
            "ensemble",
            "uma-smoke-bulk",
            "--root",
            str(small_bulk_ensemble["root"]),
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "PRESAGE PR3 bulk UMA smoke" in result.stdout
    assert "structure_id:" in result.stdout
    assert "energy_eV:" in result.stdout

    # The predictor is loaded exactly once for the whole smoke run.
    assert len(provider.calls) == 1

    written = list(output.iterdir())
    assert len(written) >= 1
    for calculation_dir in written:
        assert (calculation_dir / "result.json").is_file()
        result_payload = json.loads((calculation_dir / "result.json").read_text())
        assert result_payload["task_name"] == "omat"
        assert result_payload["status"] == "success"


def test_uma_smoke_bulk_rejects_an_invalid_device(small_bulk_ensemble, tmp_path):
    result = runner.invoke(
        app,
        [
            "ensemble",
            "uma-smoke-bulk",
            "--root",
            str(small_bulk_ensemble["root"]),
            "--device",
            "mps",
            "--output",
            str(tmp_path / "smoke"),
        ],
    )
    assert result.exit_code != 0


def test_uma_smoke_bulk_requires_a_generated_ensemble(tmp_path, monkeypatch):
    _patch_provider(monkeypatch)
    result = runner.invoke(
        app,
        [
            "ensemble",
            "uma-smoke-bulk",
            "--root",
            str(tmp_path / "empty"),
            "--output",
            str(tmp_path / "smoke"),
        ],
    )
    assert result.exit_code != 0


def test_smoke_representative_selection_is_deterministic(small_bulk_ensemble):
    structures = pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    first, missing_first = select_smoke_structures(structures)
    second, missing_second = select_smoke_structures(structures)

    assert first == second
    assert missing_first == missing_second
    families = [s.family for s in first]
    assert "sqs" in families
    assert "melt_quench_precursor" in families
    # Ordered anchor Ni4Mo is available in this ensemble.
    assert any(s.subtype == "Ni4Mo" for s in first)


def test_smoke_selection_prefers_the_nearest_composition():
    structures = pd.DataFrame(
        [
            {
                "structure_id": "b_far",
                "family": "sqs",
                "subtype": "fcc_sqs",
                "target_x_Mo": 0.45,
                "sqs_replicate": 0,
                "structure_json_relative_path": "structures/b_far.json",
            },
            {
                "structure_id": "a_near",
                "family": "sqs",
                "subtype": "fcc_sqs",
                "target_x_Mo": 0.20,
                "sqs_replicate": 1,
                "structure_json_relative_path": "structures/a_near.json",
            },
        ]
    )
    selections, missing = select_smoke_structures(structures)
    fcc = [s for s in selections if s.subtype == "fcc_sqs"]
    assert fcc[0].structure_id == "a_near"
    assert "bcc SQS near x_Mo=0.30" in missing


# --- v1 coverage audit / v2 expansion planner ------------------------------


def _coverage_cli_args(case, tmp_path, output):
    return [
        "--bulk-root",
        str(case["bulk_root"]),
        "--surface-root",
        str(case["surface_root"]),
        "--campaign-root",
        str(case["campaign_root"]),
        "--results-root",
        str(case["results_root"]),
        "--descriptors",
        str(case["descriptor_table"]),
        "--output",
        str(output),
    ]


def test_coverage_and_plan_subcommands_exist():
    result = runner.invoke(app, ["ensemble", "--help"])
    assert result.exit_code == 0
    assert "coverage-report" in result.stdout
    assert "plan-v2" in result.stdout


def test_coverage_report_command_writes_all_artifacts(tmp_path):
    case = write_synthetic_case(tmp_path)
    output = tmp_path / "reports" / "coverage"

    result = runner.invoke(
        app,
        ["ensemble", "coverage-report", *_coverage_cli_args(case, tmp_path, output)],
    )
    assert result.exit_code == 0, result.stdout
    assert "PRESAGE v1 ensemble coverage audit" in result.stdout
    assert "source  success  descriptor" in result.stdout

    payload = json.loads((output / "coverage_report.json").read_text())
    assert payload["totals"]["bulk"]["n_source_hypotheses"] == case["n_bulk_source"]
    assert (output / "coverage_summary.md").is_file()
    assert (output / "coverage_strata.csv").is_file()


def test_plan_v2_command_reports_deficits_and_no_capability_gaps(tmp_path):
    case = write_synthetic_case(tmp_path)
    output = tmp_path / "reports" / "plan"

    result = runner.invoke(
        app,
        [
            "ensemble",
            "plan-v2",
            *_coverage_cli_args(case, tmp_path, output),
            "--policy",
            str(V2_PLAN_CONFIG_PATH),
            "--bulk-config",
            str(write_synthetic_bulk_config(tmp_path)),
            "--surface-config",
            str(write_synthetic_surface_config(tmp_path)),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "projected total v2 structural hypotheses" in result.stdout
    assert "reference-only (x_Mo=1.00 pure Mo)" in result.stdout
    # Every generator multiplicity dimension the policy asks for exists,
    # so the command has no missing-capability section to print.
    assert "generator capabilities that do not exist yet" not in result.stdout
    assert (
        "deficit truly blocked on a generator that does not exist yet: 0"
        in result.stdout
    )

    payload = json.loads((output / "ensemble_v2_plan.json").read_text())
    assert payload["invariants"]["her_performance_labels_used"] is False
    assert payload["neb_followup"]["v2_committed_nebs"] == 0
    assert (output / "ensemble_v2_plan.md").is_file()


def test_coverage_report_refuses_to_write_into_the_frozen_plan(tmp_path, monkeypatch):
    case = write_synthetic_case(tmp_path)
    repo = tmp_path / "repo"
    (repo / "data" / "campaigns" / "production_v1").mkdir(parents=True)
    monkeypatch.chdir(repo)

    result = runner.invoke(
        app,
        [
            "ensemble",
            "coverage-report",
            *_coverage_cli_args(
                case, tmp_path, Path("data/campaigns/production_v1/reports")
            ),
        ],
    )
    assert result.exit_code == 1
    assert "production_v1 is frozen" in result.stderr
