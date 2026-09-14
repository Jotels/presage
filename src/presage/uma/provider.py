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

from typing import Literal

import torch
from fairchem.core import FAIRChemCalculator, pretrained_mlip

from presage.errors import DeviceUnavailableError

DeviceRequest = Literal["cpu", "cuda", "auto"]
ResolvedDevice = Literal["cpu", "cuda"]


def resolve_device(requested: DeviceRequest) -> ResolvedDevice:
    """Resolve a device request to a concrete device.

    "auto" picks CUDA if `torch.cuda.is_available()`, else CPU. An explicit
    "cuda" request raises `DeviceUnavailableError` if CUDA is not available
    -- it never silently falls back. MPS is never selected.
    """
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise DeviceUnavailableError(
            "CUDA was explicitly requested but torch.cuda.is_available() "
            "is False on this machine. PRESAGE does not support Apple "
            "MPS/Metal; use --device cpu for local execution."
        )
    return requested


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
        self, *, device: DeviceRequest, inference_settings: str
    ) -> tuple[object, ResolvedDevice]:
        resolved = resolve_device(device)
        key = self._predictor_key(resolved, inference_settings)
        if key not in self._predictors:
            self._predictors[key] = pretrained_mlip.get_predict_unit(
                self.checkpoint,
                inference_settings=inference_settings,
                device=resolved,
            )
        return self._predictors[key], resolved

    def get_calculator(
        self, *, task_name: str, device: DeviceRequest, inference_settings: str
    ) -> tuple[FAIRChemCalculator, ResolvedDevice]:
        """Return a (possibly cached) `FAIRChemCalculator` for `task_name`,
        reusing an already-loaded predictor across tasks when possible."""
        predictor, resolved = self.get_predictor(
            device=device, inference_settings=inference_settings
        )
        calc_key = (*self._predictor_key(resolved, inference_settings), task_name)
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
