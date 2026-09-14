from __future__ import annotations

import pytest

from presage.errors import DeviceUnavailableError
from presage.uma import provider as provider_module
from presage.uma.provider import UMAProvider, resolve_device


def test_auto_resolves_to_cuda_when_available(monkeypatch):
    monkeypatch.setattr(provider_module.torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"


def test_auto_resolves_to_cpu_when_unavailable(monkeypatch):
    monkeypatch.setattr(provider_module.torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"


def test_explicit_cpu_always_resolves_to_cpu(monkeypatch):
    monkeypatch.setattr(provider_module.torch.cuda, "is_available", lambda: True)
    assert resolve_device("cpu") == "cpu"


def test_explicit_cuda_requested_when_unavailable_fails_clearly(monkeypatch):
    monkeypatch.setattr(provider_module.torch.cuda, "is_available", lambda: False)
    with pytest.raises(DeviceUnavailableError):
        resolve_device("cuda")


def test_explicit_cuda_requested_when_available_succeeds(monkeypatch):
    monkeypatch.setattr(provider_module.torch.cuda, "is_available", lambda: True)
    assert resolve_device("cuda") == "cuda"


class _FakePredictor:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeCalculator:
    def __init__(self, predictor, task_name=None):  # noqa: ANN001
        self.predictor = predictor
        self.task_name = task_name


def _patch_fairchem(monkeypatch, get_predict_unit_calls: list, calculator_calls: list):
    def fake_get_predict_unit(model_name, inference_settings, device):  # noqa: ANN001
        get_predict_unit_calls.append((model_name, inference_settings, device))
        return _FakePredictor(f"{model_name}:{device}:{inference_settings}")

    def fake_calculator(predictor, task_name=None):  # noqa: ANN001
        calculator_calls.append((predictor, task_name))
        return _FakeCalculator(predictor, task_name)

    monkeypatch.setattr(
        provider_module.pretrained_mlip, "get_predict_unit", fake_get_predict_unit
    )
    monkeypatch.setattr(provider_module, "FAIRChemCalculator", fake_calculator)


def test_predictor_is_cached_and_not_reloaded_per_call(monkeypatch):
    calls: list = []
    calc_calls: list = []
    _patch_fairchem(monkeypatch, calls, calc_calls)

    p = UMAProvider("uma-s-1p2p1")
    p.get_calculator(task_name="omat", device="cpu", inference_settings="batch")
    p.get_calculator(task_name="oc25", device="cpu", inference_settings="batch")
    p.get_calculator(task_name="omat", device="cpu", inference_settings="batch")

    assert len(calls) == 1  # predictor loaded exactly once for this key
    assert len(calc_calls) == 2  # one calculator per distinct task


def test_different_inference_settings_reload_predictor(monkeypatch):
    calls: list = []
    calc_calls: list = []
    _patch_fairchem(monkeypatch, calls, calc_calls)

    p = UMAProvider("uma-s-1p2p1")
    p.get_calculator(task_name="omat", device="cpu", inference_settings="batch")
    p.get_calculator(task_name="omat", device="cpu", inference_settings="turbo")

    assert len(calls) == 2


def test_calculator_receives_requested_task_name(monkeypatch):
    calls: list = []
    calc_calls: list = []
    _patch_fairchem(monkeypatch, calls, calc_calls)

    p = UMAProvider("uma-s-1p2p1")
    calculator, resolved_device = p.get_calculator(
        task_name="oc25", device="cpu", inference_settings="batch"
    )

    assert calculator.task_name == "oc25"
    assert resolved_device == "cpu"


def test_provider_cache_key_isolated_per_checkpoint(monkeypatch):
    calls: list = []
    calc_calls: list = []
    _patch_fairchem(monkeypatch, calls, calc_calls)

    p1 = UMAProvider("uma-s-1p2p1")
    p2 = UMAProvider("uma-s-1p2")
    p1.get_calculator(task_name="omat", device="cpu", inference_settings="batch")
    p2.get_calculator(task_name="omat", device="cpu", inference_settings="batch")

    assert len(calls) == 2
    assert calls[0][0] == "uma-s-1p2p1"
    assert calls[1][0] == "uma-s-1p2"


def test_hf_token_never_appears_in_written_outputs(tmp_path, monkeypatch):
    """PRESAGE never reads or forwards an HF token itself; guard against a
    future regression that might accidentally capture env/secrets into a
    written artifact."""
    from ase.build import bulk

    from presage.calc.engine import run_calculation
    from presage.calc.io import write_calculation_outputs
    from presage.calc.spec import CalculationSpec
    from presage.structures.model import portable_from_ase

    from .calc_helpers import FakeHarmonicCalculator

    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_dummy_value_do_not_leak")

    atoms = bulk("Cu", "fcc")
    structure = portable_from_ase(atoms)
    spec = CalculationSpec(
        structure_id=structure.structure_id,
        checkpoint="uma-s-1p2p1",
        task_name="omat",
        calculation_mode="single_point",
        inference_settings="batch",
    )
    outcome = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(),
        requested_device="cpu",
        resolved_device="cpu",
    )
    out_dir = write_calculation_outputs(
        output_root=tmp_path,
        spec=spec,
        input_atoms_structure=structure,
        outcome=outcome,
    )

    for path in out_dir.iterdir():
        assert "hf_super_secret_dummy_value_do_not_leak" not in path.read_text()


def test_mps_is_rejected_at_runtime():
    from presage.errors import InvalidDeviceError

    with pytest.raises(InvalidDeviceError):
        resolve_device("mps")


def test_metal_is_rejected_at_runtime():
    from presage.errors import InvalidDeviceError

    with pytest.raises(InvalidDeviceError):
        resolve_device("metal")


def test_arbitrary_device_string_is_rejected_at_runtime():
    from presage.errors import InvalidDeviceError

    with pytest.raises(InvalidDeviceError):
        resolve_device("banana")


def test_invalid_inference_settings_rejected_at_runtime():
    from presage.errors import InvalidInferenceSettingsError
    from presage.uma.provider import resolve_inference_settings

    with pytest.raises(InvalidInferenceSettingsError):
        resolve_inference_settings("banana")


def test_valid_inference_settings_pass_through():
    from presage.uma.provider import resolve_inference_settings

    for name in ("default", "batch", "turbo"):
        assert resolve_inference_settings(name) == name


def test_provider_get_calculator_rejects_mps_before_touching_fairchem(monkeypatch):
    from presage.errors import InvalidDeviceError

    calls: list = []
    calc_calls: list = []
    _patch_fairchem(monkeypatch, calls, calc_calls)

    p = UMAProvider("uma-s-1p2p1")
    with pytest.raises(InvalidDeviceError):
        p.get_calculator(task_name="omat", device="mps", inference_settings="batch")
    assert calls == []


def test_provider_get_calculator_rejects_invalid_inference_settings(monkeypatch):
    from presage.errors import InvalidInferenceSettingsError

    calls: list = []
    calc_calls: list = []
    _patch_fairchem(monkeypatch, calls, calc_calls)

    p = UMAProvider("uma-s-1p2p1")
    with pytest.raises(InvalidInferenceSettingsError):
        p.get_calculator(task_name="omat", device="cpu", inference_settings="banana")
    assert calls == []
