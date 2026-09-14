"""Typed calculation result / provenance.

Units (see docs/uma_execution_contract.md):
    positions/cell: Angstrom
    energy:         eV
    forces:         eV/Angstrom
    stress:         eV/Angstrom^3, ASE's conventional 6-component Voigt
                    ordering: (xx, yy, zz, yz, xz, xy)
    volume:         Angstrom^3
    time:           seconds
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

RESULT_SCHEMA_VERSION = 1

CalculationStatus = Literal["success", "not_converged", "failed"]


class CalculationResult(BaseModel):
    """Typed, portable calculation result. Failures are first-class: a
    failed calculation still produces a `CalculationResult` (status=
    "failed") rather than an exception that discards provenance."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = RESULT_SCHEMA_VERSION

    # --- Identity ---
    calculation_id: str
    input_structure_id: str
    final_structure_id: str | None = None
    checkpoint: str
    task_name: str
    calculation_mode: str

    # --- Status ---
    status: CalculationStatus
    converged: bool | None = None
    optimizer_steps: int | None = None
    error_type: str | None = None
    error_message: str | None = None

    # --- Primary outputs ---
    energy_eV: float | None = None
    forces_eV_per_A: list[list[float]] | None = None
    max_force_eV_per_A: float | None = None
    stress_voigt_eV_per_A3: list[float] | None = None
    volume_A3: float | None = None

    # --- Timing / execution provenance ---
    started_at: datetime
    completed_at: datetime
    wall_time_s: float
    requested_device: str
    resolved_device: str
    hostname: str | None = None
    python_version: str
    ase_version: str
    fairchem_core_version: str
    torch_version: str
    numpy_version: str
