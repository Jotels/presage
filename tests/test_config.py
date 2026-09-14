from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from presage.config import PresageConfig, load_config

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _base_config_dict() -> dict:
    cfg = load_config(_REPO_ROOT / "configs" / "default.yaml")
    return cfg.model_dump(mode="python")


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


def test_config_rejects_mps_device():
    raw = _base_config_dict()
    raw["uma"]["device"] = "mps"
    with pytest.raises(ValidationError):
        PresageConfig.model_validate(raw)


def test_config_rejects_arbitrary_device_string():
    raw = _base_config_dict()
    raw["uma"]["device"] = "banana"
    with pytest.raises(ValidationError):
        PresageConfig.model_validate(raw)


def test_config_rejects_invalid_inference_settings():
    raw = _base_config_dict()
    raw["uma"]["inference_settings"] = "not-a-real-setting"
    with pytest.raises(ValidationError):
        PresageConfig.model_validate(raw)


def test_config_rejects_unsupported_optimizer():
    raw = _base_config_dict()
    raw["uma"]["relaxation"]["optimizer"] = "ADAM"
    with pytest.raises(ValidationError):
        PresageConfig.model_validate(raw)


def test_config_accepts_valid_device_and_inference_settings_and_optimizer():
    raw = _base_config_dict()
    for device in ("cpu", "cuda", "auto"):
        raw["uma"]["device"] = device
        PresageConfig.model_validate(raw)
    for setting in ("default", "batch", "turbo"):
        raw["uma"]["inference_settings"] = setting
        PresageConfig.model_validate(raw)
    for optimizer in ("LBFGS", "FIRE"):
        raw["uma"]["relaxation"]["optimizer"] = optimizer
        PresageConfig.model_validate(raw)
