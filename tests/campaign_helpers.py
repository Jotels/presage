"""Helpers for PR5 production-campaign tests.

Tests never touch the network, never load the real UMA checkpoint, never
submit a Slurm job, never run the production 2500 K MD protocol, and never
run a production NEB. Everything here shrinks the campaign to a size that
runs in seconds while keeping every structural feature represented.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from presage.campaign.config import (
    ProductionCampaignConfig,
    load_campaign_config,
)
from presage.campaign.plan import CampaignPlan, build_campaign_plan

REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_CONFIG_PATH = REPO_ROOT / "configs" / "production_campaign.yaml"
BUNDLED_CONFIG_PATH = REPO_ROOT / "src" / "presage" / "default_production_campaign.yaml"
SLURM_EXAMPLE_PATH = REPO_ROOT / "configs" / "slurm.example.yaml"


def production_campaign_config() -> ProductionCampaignConfig:
    return load_campaign_config(PRODUCTION_CONFIG_PATH)


def small_campaign_config_dict(**overrides: Any) -> dict[str, Any]:
    """The production config shrunk so MD/NEB are seconds, not hours."""
    raw = yaml.safe_load(PRODUCTION_CONFIG_PATH.read_text())
    raw["relaxation"]["bulk_relax"]["max_steps"] = 5
    raw["relaxation"]["melt_pre_relax"]["max_steps"] = 5
    raw["relaxation"]["melt_post_relax"]["max_steps"] = 5
    raw["relaxation"]["surface_relax"]["max_steps"] = 5
    # 8 fs of MD in total, not 16 ps.
    raw["melt_quench"].update(
        {
            "melt_duration_ps": 0.004,
            "quench_duration_ps": 0.003,
            "final_hold_duration_ps": 0.001,
            "trajectory_stride_steps": 2,
            "checkpoint_interval_steps": 2,
        }
    )
    raw["neb"].update({"n_images_total": 3})
    raw["neb"]["preclimb"]["max_steps"] = 2
    raw["neb"]["climbing"]["max_steps"] = 2
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key].update(value)
        else:
            raw[key] = value
    return raw


def write_small_campaign_config(tmp_path: Path, **overrides: Any) -> Path:
    path = tmp_path / "production_campaign_small.yaml"
    path.write_text(
        yaml.safe_dump(small_campaign_config_dict(**overrides), sort_keys=False)
    )
    return path


def small_campaign_config(tmp_path: Path, **overrides: Any) -> ProductionCampaignConfig:
    return load_campaign_config(write_small_campaign_config(tmp_path, **overrides))


def plan_from_ensembles(
    *, bulk_root: Path, surface_root: Path, config: ProductionCampaignConfig
) -> CampaignPlan:
    bulk = pd.read_csv(bulk_root / "structures.csv")
    surface = pd.read_csv(surface_root / "surface_structures.csv")
    return build_campaign_plan(bulk=bulk, surface=surface, config=config)


def slurm_profile_dict(**overrides: Any) -> dict[str, Any]:
    """The example profile with the required cluster fields filled in."""
    raw = yaml.safe_load(SLURM_EXAMPLE_PATH.read_text())
    raw["cluster"]["partition"] = "testgpu"
    raw["cluster"]["account"] = "test-account"
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key].update(value)
        else:
            raw[key] = value
    return raw


def write_slurm_profile(tmp_path: Path, **overrides: Any) -> Path:
    path = tmp_path / "slurm_test_profile.yaml"
    path.write_text(yaml.safe_dump(slurm_profile_dict(**overrides), sort_keys=False))
    return path
