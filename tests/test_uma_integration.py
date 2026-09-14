"""Opt-in integration test against the real, gated UMA checkpoint.

Skipped by default. Enable with:

    PRESAGE_RUN_UMA_INTEGRATION=1 uv run pytest tests/test_uma_integration.py \
        -m uma_integration

Requires prior Hugging Face authentication with access to the gated UMA
checkpoint (`uv run hf auth login`). Never run as part of ordinary
`uv run pytest`.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from ase.build import bulk

pytestmark = pytest.mark.uma_integration

_ENABLED = os.environ.get("PRESAGE_RUN_UMA_INTEGRATION") == "1"


@pytest.mark.skipif(
    not _ENABLED, reason="Set PRESAGE_RUN_UMA_INTEGRATION=1 to run against real UMA."
)
def test_real_uma_single_point_fcc_nickel_is_physically_sane():
    from presage.calc.engine import run_calculation
    from presage.calc.spec import CalculationSpec
    from presage.structures.model import portable_from_ase
    from presage.uma.provider import get_provider

    atoms = bulk("Ni", "fcc")
    structure = portable_from_ase(atoms)
    spec = CalculationSpec(
        structure_id=structure.structure_id,
        checkpoint="uma-s-1p2p1",
        task_name="omat",
        calculation_mode="single_point",
        inference_settings="batch",
    )

    calculator, resolved_device = get_provider("uma-s-1p2p1").get_calculator(
        task_name="omat", device="cpu", inference_settings="batch"
    )

    outcome = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=calculator,
        requested_device="cpu",
        resolved_device=resolved_device,
    )
    result = outcome.result

    assert result.status == "success"
    assert result.energy_eV is not None
    assert math.isfinite(result.energy_eV)

    forces = np.array(result.forces_eV_per_A)
    assert forces.shape == (len(atoms), 3)
    assert np.all(np.isfinite(forces))

    if result.stress_voigt_eV_per_A3 is not None:
        stress = np.array(result.stress_voigt_eV_per_A3)
        assert stress.shape == (6,)
        assert np.all(np.isfinite(stress))
