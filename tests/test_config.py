from __future__ import annotations

from pathlib import Path

from presage.config import load_config

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_external_and_bundled_default_configs_are_identical():
    external = _REPO_ROOT / "configs" / "default.yaml"
    bundled = _REPO_ROOT / "src" / "presage" / "default_config.yaml"
    assert external.read_text() == bundled.read_text()


def test_default_config_loads_with_uma_execution_fields():
    cfg = load_config(_REPO_ROOT / "configs" / "default.yaml")

    assert cfg.uma.checkpoint == "uma-s-1p2p1"
    assert cfg.uma.bulk_task == "omat"
    assert cfg.uma.interface_task == "oc25"
    assert cfg.uma.device == "cpu"
    assert cfg.uma.inference_settings == "batch"
    assert cfg.uma.relaxation.optimizer == "LBFGS"
    assert cfg.uma.relaxation.fmax_eV_per_A == 0.05
    assert cfg.uma.relaxation.max_steps == 200
