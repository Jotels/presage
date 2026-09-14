"""Typed calculation specification and its deterministic identity.

A `CalculationSpec` captures exactly the scientifically relevant settings
needed to reproduce a UMA calculation. Its `calculation_id` is a SHA256
digest of a canonical JSON serialization of those settings.

DEVICE POLICY: execution device (CPU vs CUDA) is deliberately NOT part of
`CalculationSpec` and therefore never affects `calculation_id`. Running the
same scientific calculation on CPU or CUDA is the same scientific
calculation; only genuine numerical differences (if any) would distinguish
the results, and those are captured in `CalculationResult` provenance, not
identity. Output directory, timestamps, and hostname are likewise excluded
from identity for the same reason: they are not scientific inputs.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from presage.literals import InferenceSettingName, OptimizerName

CALCULATION_SCHEMA_VERSION = 1

CalculationMode = Literal["single_point", "relax_positions", "relax_cell"]

# Re-exported for backwards compatibility with existing imports.
__all__ = [
    "CALCULATION_SCHEMA_VERSION",
    "CalculationMode",
    "CalculationSpec",
    "InferenceSettingName",
    "OptimizerName",
]

_RELAX_MODES = {"relax_positions", "relax_cell"}


class CalculationSpec(BaseModel):
    """Deterministic, typed scientific calculation specification."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = CALCULATION_SCHEMA_VERSION
    structure_id: str
    checkpoint: str
    task_name: str
    calculation_mode: CalculationMode
    inference_settings: InferenceSettingName
    optimizer: OptimizerName | None = None
    fmax_eV_per_A: float | None = None
    max_steps: int | None = None

    @model_validator(mode="after")
    def _check_mode_parameters(self) -> CalculationSpec:
        is_relax = self.calculation_mode in _RELAX_MODES
        relax_fields = (self.optimizer, self.fmax_eV_per_A, self.max_steps)
        if is_relax and any(f is None for f in relax_fields):
            raise ValueError(
                f"calculation_mode={self.calculation_mode!r} requires "
                "optimizer, fmax_eV_per_A, and max_steps to be set."
            )
        if not is_relax and any(f is not None for f in relax_fields):
            raise ValueError(
                "optimizer/fmax_eV_per_A/max_steps must be None for "
                "calculation_mode='single_point'."
            )
        return self

    def canonical_dict(self) -> dict[str, object]:
        """The exact dict that is hashed to produce `calculation_id`."""
        fmax = self.fmax_eV_per_A
        return {
            "schema_version": self.schema_version,
            "structure_id": self.structure_id,
            "checkpoint": self.checkpoint,
            "task_name": self.task_name,
            "calculation_mode": self.calculation_mode,
            "inference_settings": self.inference_settings,
            "optimizer": self.optimizer,
            "fmax_eV_per_A": round(fmax, 8) if fmax is not None else None,
            "max_steps": self.max_steps,
        }

    @property
    def calculation_id(self) -> str:
        encoded = json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
