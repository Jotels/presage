"""Helpers for bulk-ensemble tests.

Tests must never generate the production 40-atom / 30000-step ensemble, so
everything here uses deliberately tiny, fast SQS and precursor settings.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from presage.ensemble.config import BulkEnsembleConfig, load_bulk_ensemble_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_CONFIG_PATH = REPO_ROOT / "configs" / "bulk_ensemble.yaml"

# icet logs SQS annealing progress at INFO; keep test output readable.
logging.getLogger("icet").setLevel(logging.WARNING)


def production_config() -> BulkEnsembleConfig:
    return load_bulk_ensemble_config(PRODUCTION_CONFIG_PATH)


def small_config_dict(**overrides: Any) -> dict[str, Any]:
    """Production config shrunk to test size."""
    raw = yaml.safe_load(PRODUCTION_CONFIG_PATH.read_text())
    raw["sqs"].update(
        {
            # Both compositions the small surface fixture builds slabs at,
            # so a campaign plan over these ensembles has a relaxed bulk
            # source for every production lattice parameter it needs.
            "fcc_x_Mo": [0.25, 0.50],
            "bcc_x_Mo": [0.25, 0.50],
            "n_atoms": 8,
            "replicates": 2,
            "n_steps": 20,
        }
    )
    raw["melt_quench_precursor"].update(
        {"x_Mo": [0.25], "n_atoms": 20, "replicates": 1}
    )
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key].update(value)
        else:
            raw[key] = value
    return raw


def write_small_config(tmp_path: Path, **overrides: Any) -> Path:
    path = tmp_path / "bulk_ensemble_small.yaml"
    path.write_text(yaml.safe_dump(small_config_dict(**overrides), sort_keys=False))
    return path


def small_config(tmp_path: Path, **overrides: Any) -> BulkEnsembleConfig:
    return load_bulk_ensemble_config(write_small_config(tmp_path, **overrides))


def write_experiments_csv(tmp_path: Path, experiment_ids: list[str]) -> Path:
    path = tmp_path / "experiments.csv"
    pd.DataFrame({"presage_experiment_id": experiment_ids}).to_csv(path, index=False)
    return path
