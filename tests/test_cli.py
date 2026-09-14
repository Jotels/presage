from __future__ import annotations

from typer.testing import CliRunner

from presage.cli import app
from tests.conftest import build_full_experiment

runner = CliRunner()


def test_config_show_displays_validated_config():
    result = runner.invoke(app, ["config-show"])

    assert result.exit_code == 0
    assert "checkpoint: uma-s-1p2p1" in result.stdout
    assert "seed: 42" in result.stdout


def test_ingest_legacy_on_synthetic_data(tmp_path, legacy_root_factory, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "catbot_legacy_data"
    root.mkdir()
    campaign_outer = root / "Strategy_1_UCB_beta_1"
    campaign_outer.mkdir()
    campaign_inner = campaign_outer / "Strategy_1_UCB_beta_1"
    campaign_inner.mkdir()
    build_full_experiment(campaign_inner, "01_01_2025_00_00__exp_1")

    output_dir = tmp_path / "data" / "processed"
    result = runner.invoke(
        app,
        [
            "ingest-legacy",
            "--root",
            str(root),
            "--output",
            str(output_dir),
            "--docs-dir",
            str(tmp_path / "docs"),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "Strategy_1_UCB_beta_1: 1 experiments" in result.stdout
    assert (output_dir / "legacy_experiments.csv").exists()
    assert (output_dir / "legacy_experiments.parquet").exists()
    assert (output_dir / "legacy_ingest_issues.csv").exists()
    assert (output_dir / "legacy_file_inventory.csv").exists()
    assert (tmp_path / "docs" / "legacy_data_manifest.md").exists()


def test_ingest_legacy_missing_root_fails_cleanly(tmp_path):
    result = runner.invoke(
        app, ["ingest-legacy", "--root", str(tmp_path / "does_not_exist")]
    )

    assert result.exit_code != 0
