from __future__ import annotations

from ase.build import bulk
from ase.io import write as ase_write
from typer.testing import CliRunner

from presage.cli import app
from presage.uma import cli as uma_cli_module

from .calc_helpers import FakeProvider

runner = CliRunner()


def _patch_provider(monkeypatch, k: float = 1.0) -> FakeProvider:
    provider = FakeProvider("uma-s-1p2p1", k=k)
    monkeypatch.setattr(uma_cli_module, "get_provider", lambda checkpoint: provider)
    return provider


def test_uma_subcommands_exist():
    result = runner.invoke(app, ["uma", "--help"])
    assert result.exit_code == 0
    for name in ("check", "single-point", "relax", "smoke"):
        assert name in result.stdout


def test_uma_check_reports_success_without_real_uma(monkeypatch):
    _patch_provider(monkeypatch)
    result = runner.invoke(app, ["uma", "check", "--device", "cpu"])
    assert result.exit_code == 0, result.stdout
    assert "UMA check: OK" in result.stdout
    assert "resolved_device: cpu" in result.stdout


def test_uma_single_point_writes_outputs(tmp_path, monkeypatch):
    _patch_provider(monkeypatch)
    input_file = tmp_path / "cu.extxyz"
    ase_write(input_file, bulk("Cu", "fcc"))
    output = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "uma",
            "single-point",
            str(input_file),
            "--task",
            "omat",
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "status: success" in result.stdout
    dirs = list(output.iterdir())
    assert len(dirs) == 1
    assert (dirs[0] / "result.json").is_file()


def test_uma_single_point_refuses_overwrite_without_force(tmp_path, monkeypatch):
    _patch_provider(monkeypatch)
    input_file = tmp_path / "cu.extxyz"
    ase_write(input_file, bulk("Cu", "fcc"))
    output = tmp_path / "out"

    args = [
        "uma",
        "single-point",
        str(input_file),
        "--device",
        "cpu",
        "--output",
        str(output),
    ]
    first = runner.invoke(app, args)
    assert first.exit_code == 0

    second = runner.invoke(app, args)
    assert second.exit_code != 0

    forced = runner.invoke(app, [*args, "--force"])
    assert forced.exit_code == 0


def test_uma_relax_positions_mode(tmp_path, monkeypatch):
    _patch_provider(monkeypatch)
    atoms = bulk("Cu", "fcc") * (2, 1, 1)
    atoms.rattle(stdev=0.05, seed=1)
    input_file = tmp_path / "cu2.extxyz"
    ase_write(input_file, atoms)
    output = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "uma",
            "relax",
            str(input_file),
            "--mode",
            "positions",
            "--device",
            "cpu",
            "--output",
            str(output),
            "--fmax",
            "0.01",
            "--max-steps",
            "100",
        ],
    )

    assert result.exit_code == 0, result.stdout
    out_dir = next(output.iterdir())
    assert (out_dir / "trajectory.extxyz").is_file()


def test_uma_relax_invalid_mode_fails_cleanly(tmp_path, monkeypatch):
    _patch_provider(monkeypatch)
    input_file = tmp_path / "cu.extxyz"
    ase_write(input_file, bulk("Cu", "fcc"))

    result = runner.invoke(app, ["uma", "relax", str(input_file), "--mode", "bogus"])
    assert result.exit_code != 0


def test_uma_smoke_runs_without_real_uma(tmp_path, monkeypatch):
    _patch_provider(monkeypatch)
    output = tmp_path / "smoke"

    result = runner.invoke(
        app, ["uma", "smoke", "--device", "cpu", "--output", str(output)]
    )

    assert result.exit_code == 0, result.stdout
    assert "fcc-Ni" in result.stdout
    assert "bcc-Mo" in result.stdout
    assert len(list(output.iterdir())) == 2


def test_uma_smoke_with_relax_runs_tiny_relaxation(tmp_path, monkeypatch):
    _patch_provider(monkeypatch)
    output = tmp_path / "smoke"

    result = runner.invoke(
        app,
        [
            "uma",
            "smoke",
            "--device",
            "cpu",
            "--output",
            str(output),
            "--with-relax",
            "--max-steps",
            "3",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "cell relaxation smoke test" in result.stdout
    assert len(list(output.iterdir())) == 3


def test_uma_check_rejects_mps_device(monkeypatch):
    _patch_provider(monkeypatch)
    result = runner.invoke(app, ["uma", "check", "--device", "mps"])
    assert result.exit_code != 0
    assert "mps" in result.stdout.lower() or "mps" in (result.stderr or "").lower()


def test_uma_check_rejects_arbitrary_device(monkeypatch):
    _patch_provider(monkeypatch)
    result = runner.invoke(app, ["uma", "check", "--device", "banana"])
    assert result.exit_code != 0


def test_uma_single_point_rejects_invalid_inference_settings(tmp_path, monkeypatch):
    _patch_provider(monkeypatch)
    input_file = tmp_path / "cu.extxyz"
    ase_write(input_file, bulk("Cu", "fcc"))

    result = runner.invoke(
        app,
        [
            "uma",
            "single-point",
            str(input_file),
            "--device",
            "cpu",
            "--inference-settings",
            "not-a-real-setting",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code != 0
