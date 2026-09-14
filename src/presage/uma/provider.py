"""UMA model/provider loading.

Responsible for resolving the execution device, loading a cached
`MLIPPredictUnit` via `fairchem.core.pretrained_mlip.get_predict_unit`, and
wrapping it in a `FAIRChemCalculator` per task. Predictors and calculators
are cached per-process so the (potentially large) UMA checkpoint is loaded
at most once per (checkpoint, device, inference_settings) combination,
never once per structure.

DEVICE POLICY: PRESAGE supports "cpu" (local Mac execution), "cuda" (future
HPC execution), and "auto" (CUDA if available, else CPU). Apple MPS/Metal
is intentionally not supported or advertised.

This module never reads, logs, or serializes a Hugging Face token -- model
downloads are authenticated entirely by the user's own `hf auth login`
session (see README.md), which PRESAGE never touches directly.
"""

from __future__ import annotations

import torch
from fairchem.core import FAIRChemCalculator, pretrained_mlip

from presage.errors import (
    DeviceUnavailableError,
    InvalidDeviceError,
    InvalidInferenceSettingsError,
)
from presage.literals import DeviceRequest, InferenceSettingName, ResolvedDevice

_VALID_DEVICE_REQUESTS = frozenset(("cpu", "cuda", "auto"))
_VALID_INFERENCE_SETTINGS = frozenset(("default", "batch", "turbo"))


def validate_device_request(requested: str) -> DeviceRequest:
    """Validate (without resolving "auto") a device request string at
    runtime against exactly {"cpu", "cuda", "auto"}. Raises
    `InvalidDeviceError` for anything else, including "mps"/"metal".

    Unlike `resolve_device`, this does not pick a concrete device for
    "auto" -- it is for callers (like the CLI) that want to validate early
    but still need to preserve the original request (e.g. for
    `CalculationResult.requested_device` provenance).
    """
    if requested not in _VALID_DEVICE_REQUESTS:
        raise InvalidDeviceError(
            f"Invalid device request {requested!r}. PRESAGE supports only "
            f"{sorted(_VALID_DEVICE_REQUESTS)} -- Apple MPS/Metal is not "
            "supported."
        )
    return requested  # type: ignore[return-value]  # narrowed by the membership check above


def resolve_device(requested: str) -> ResolvedDevice:
    """Resolve a device request to a concrete device.

    `requested` is validated at runtime against exactly {"cpu", "cuda",
    "auto"} -- the `DeviceRequest` Literal type hint alone does not enforce
    this against values coming from outside typed Python (CLI strings,
    config files, etc.). "mps"/"metal"/any other value raises
    `InvalidDeviceError`; PRESAGE never passes MPS to FAIR.

    "auto" picks CUDA if `torch.cuda.is_available()`, else CPU. An explicit
    "cuda" request raises `DeviceUnavailableError` if CUDA is not available
    -- it never silently falls back.
    """
    validate_device_request(requested)
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise DeviceUnavailableError(
            "CUDA was explicitly requested but torch.cuda.is_available() "
            "is False on this machine. PRESAGE does not support Apple "
            "MPS/Metal; use --device cpu for local execution."
        )
    return requested  # type: ignore[return-value]  # narrowed by the membership check above


def resolve_inference_settings(requested: str) -> InferenceSettingName:
    """Validate an inference-settings name at runtime against FAIR's named
    presets ("default", "batch", "turbo"). Raises
    `InvalidInferenceSettingsError` for anything else."""
    if requested not in _VALID_INFERENCE_SETTINGS:
        raise InvalidInferenceSettingsError(
            f"Invalid inference_settings {requested!r}. PRESAGE supports "
            f"only FAIR's named presets: {sorted(_VALID_INFERENCE_SETTINGS)}."
        )
    return requested  # type: ignore[return-value]  # narrowed by the membership check above


class UMAProvider:
    """Caches loaded UMA predictors and per-task calculators for one
    checkpoint within the current Python process."""

    def __init__(self, checkpoint: str) -> None:
        self.checkpoint = checkpoint
        self._predictors: dict[tuple[str, str, str], object] = {}
        self._calculators: dict[tuple[str, str, str, str], FAIRChemCalculator] = {}

    def _predictor_key(
        self, resolved_device: ResolvedDevice, inference_settings: str
    ) -> tuple[str, str, str]:
        return (self.checkpoint, resolved_device, inference_settings)

    def get_predictor(
        self, *, device: str, inference_settings: str
    ) -> tuple[object, ResolvedDevice]:
        resolved = resolve_device(device)
        validated_inference = resolve_inference_settings(inference_settings)
        key = self._predictor_key(resolved, validated_inference)
        if key not in self._predictors:
            self._predictors[key] = pretrained_mlip.get_predict_unit(
                self.checkpoint,
                inference_settings=validated_inference,
                device=resolved,
            )
        return self._predictors[key], resolved

    def get_calculator(
        self, *, task_name: str, device: str, inference_settings: str
    ) -> tuple[FAIRChemCalculator, ResolvedDevice]:
        """Return a (possibly cached) `FAIRChemCalculator` for `task_name`,
        reusing an already-loaded predictor across tasks when possible."""
        predictor, resolved = self.get_predictor(
            device=device, inference_settings=inference_settings
        )
        validated_inference = resolve_inference_settings(inference_settings)
        calc_key = (*self._predictor_key(resolved, validated_inference), task_name)
        if calc_key not in self._calculators:
            self._calculators[calc_key] = FAIRChemCalculator(
                predictor,
                task_name=task_name,
            )
        return self._calculators[calc_key], resolved


_provider_cache: dict[str, UMAProvider] = {}


def get_provider(checkpoint: str) -> UMAProvider:
    """Process-level provider cache, keyed by checkpoint name."""
    if checkpoint not in _provider_cache:
        _provider_cache[checkpoint] = UMAProvider(checkpoint)
    return _provider_cache[checkpoint]
