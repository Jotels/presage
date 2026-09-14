from __future__ import annotations

import pytest
from pydantic import ValidationError

from presage.calc.spec import CalculationSpec

_STRUCTURE_ID = "a" * 64


def _spec(**overrides: object) -> CalculationSpec:
    defaults: dict[str, object] = {
        "structure_id": _STRUCTURE_ID,
        "checkpoint": "uma-s-1p2p1",
        "task_name": "omat",
        "calculation_mode": "single_point",
        "inference_settings": "batch",
    }
    defaults.update(overrides)
    return CalculationSpec(**defaults)  # type: ignore[arg-type]


def _relax_spec(**overrides: object) -> CalculationSpec:
    defaults: dict[str, object] = {
        "calculation_mode": "relax_positions",
        "optimizer": "LBFGS",
        "fmax_eV_per_A": 0.05,
        "max_steps": 200,
    }
    defaults.update(overrides)
    return _spec(**defaults)


def test_same_spec_gives_same_calculation_id():
    assert _spec().calculation_id == _spec().calculation_id


def test_checkpoint_change_gives_different_id():
    assert _spec().calculation_id != _spec(checkpoint="uma-s-1p2").calculation_id


def test_task_change_gives_different_id():
    assert _spec().calculation_id != _spec(task_name="oc25").calculation_id


def test_mode_change_gives_different_id():
    assert _spec().calculation_id != _relax_spec().calculation_id


def test_fmax_change_gives_different_id():
    a = _relax_spec(fmax_eV_per_A=0.05)
    b = _relax_spec(fmax_eV_per_A=0.03)
    assert a.calculation_id != b.calculation_id


def test_inference_settings_change_gives_different_id():
    a = _spec(inference_settings="batch")
    b = _spec(inference_settings="turbo")
    assert a.calculation_id != b.calculation_id


def test_optimizer_change_gives_different_id():
    a = _relax_spec(optimizer="LBFGS")
    b = _relax_spec(optimizer="FIRE")
    assert a.calculation_id != b.calculation_id


def test_max_steps_change_gives_different_id():
    a = _relax_spec(max_steps=200)
    b = _relax_spec(max_steps=50)
    assert a.calculation_id != b.calculation_id


def test_structure_change_gives_different_id():
    a = _spec(structure_id=_STRUCTURE_ID)
    b = _spec(structure_id="b" * 64)
    assert a.calculation_id != b.calculation_id


def test_calculation_id_has_no_device_field():
    # Device is not part of CalculationSpec at all -- it cannot influence
    # calculation_id no matter what value it takes, by construction.
    assert "device" not in _spec().canonical_dict()


def test_single_point_forbids_relaxation_fields():
    with pytest.raises(ValidationError):
        _spec(optimizer="LBFGS")
    with pytest.raises(ValidationError):
        _spec(fmax_eV_per_A=0.05)
    with pytest.raises(ValidationError):
        _spec(max_steps=10)


def test_relax_requires_relaxation_fields():
    with pytest.raises(ValidationError):
        _spec(calculation_mode="relax_positions")
