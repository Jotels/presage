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


def execution_campaign_config_dict(**overrides: Any) -> dict[str, Any]:
    """Small config tuned so a FAKE calculator actually converges.

    The fake harmonic calculator has real (small) forces, so production
    fmax values would leave every relaxation `not_converged` and nothing
    downstream would ever get a successful parent. A loose fmax converges at
    step 0, which is what these tests need: they exercise the DAG plumbing
    and the materialization chain, not optimizer quality.
    """
    raw = small_campaign_config_dict(**overrides)
    for protocol in raw["relaxation"].values():
        protocol["fmax_eV_per_A"] = 1000.0
        protocol["max_steps"] = 3
    return raw


def write_execution_campaign_config(tmp_path: Path, **overrides: Any) -> Path:
    path = tmp_path / "production_campaign_execution.yaml"
    path.write_text(
        yaml.safe_dump(execution_campaign_config_dict(**overrides), sort_keys=False)
    )
    return path


def fake_pool(k: float = 0.5) -> Any:
    """A `CalculatorPool` backed by deterministic fakes. No model, no GPU."""
    from presage.campaign.runner import CalculatorPool

    from .calc_helpers import FakeHarmonicCalculator

    return CalculatorPool(
        lambda task_name: FakeHarmonicCalculator(k=k, kv=0.01),
        resolved_device="cpu",
        checkpoint="fake-checkpoint",
    )


def run_all_waves(
    *, nodes: Any, context: Any, pool: Any, plan_root: Path
) -> list[dict[str, Any]]:
    """Execute every node in topological wave order, like a real campaign."""
    from presage.campaign.runner import execute_bundle
    from presage.campaign.slurm import execution_waves

    waves = execution_waves(nodes)
    grouped: dict[int, list[Any]] = {}
    for node in nodes:
        grouped.setdefault(waves[node.node_id], []).append(node)
    return [
        execute_bundle(
            nodes=grouped[wave], context=context, pool=pool, plan_root=plan_root
        )
        for wave in sorted(grouped)
    ]
