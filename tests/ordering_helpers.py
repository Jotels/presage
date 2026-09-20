"""Helpers for v3 ordering-landscape tests.

Tests never read `.presage_runtime`, never load a model, never submit a
job, and never open any HER outcome. The v3 config is shrunk to a handful
of parents so a full plan builds in seconds while every structural feature
-- both core facets, a cross facet, a stepped facet, an ordered anchor,
all eight swap classes, doubles, probes, environment, migration -- is
represented at least once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from presage.ordering.config import OrderingLandscapeConfig, load_ordering_config
from presage.ordering.inputs import InputLedger
from presage.ordering.plan import OrderingPlan, build_ordering_plan, load_plan_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]
V3_CONFIG_PATH = REPO_ROOT / "configs" / "ordering_landscape_v3.yaml"

# x_Mo values exactly representable both in the 80-atom slab (2 atoms per
# 0.025) and in the 40-atom PR3 SQS cell (1 atom per 0.025).
SMALL_CORE_FCC_X = [0.25, 0.50]
SMALL_CORE_BCC_X = [0.30]
SMALL_CROSS_X = [0.25]
# A composition the committed v1 bulk ensemble (data/ensembles/bulk) does
# NOT contain, so the new-SQS bulk path is exercised.
NEW_BULK_X = 0.075


def small_ordering_config_dict(**overrides: Any) -> dict[str, Any]:
    raw = yaml.safe_load(V3_CONFIG_PATH.read_text())
    raw["campaign_name"] = "ordering_landscape_v3_small"
    raw["core_grid"] = [
        {
            "lattice": "fcc",
            "miller": [1, 1, 1],
            "tier": "core",
            "layouts": 2,
            "x_Mo": [NEW_BULK_X, *SMALL_CORE_FCC_X],
        },
        {
            "lattice": "bcc",
            "miller": [1, 1, 0],
            "tier": "core",
            "layouts": 1,
            "x_Mo": SMALL_CORE_BCC_X,
        },
    ]
    raw["cross_facet_grid"] = [
        {
            "lattice": "fcc",
            "miller": [1, 0, 0],
            "tier": "cross_facet",
            "layouts": 1,
            "x_Mo": SMALL_CROSS_X,
        },
        {
            "lattice": "fcc",
            "miller": [2, 1, 1],
            "tier": "cross_facet",
            "layouts": 1,
            "stepped": True,
            "x_Mo": SMALL_CROSS_X,
        },
    ]
    raw["ordered_anchors"] = [
        {"phase": "Ni3Mo", "miller": [1, 1, 1], "termination_index": 0}
    ]
    raw["new_bulk"]["sqs_replicates"] = 2
    raw["double_swaps"].update({"x_Mo": [0.25, 0.50], "layouts": [0]})
    raw["environment"].update({"x_Mo": [0.25], "layouts": [0]})
    raw["migration"].update(
        {"x_Mo": [0.25, 0.50], "layouts": [0], "max_committed_nebs": 16}
    )
    raw["caps"].update({"max_neb_nodes": 16})
    # The committed v1 bulk ensemble distorts ONE SQS parent per composition,
    # so one realization keeps the v2-covered path exact; the shortfall path
    # is exercised separately by overriding this to 2.
    raw["metastability"].update({"sqs_parent_realizations": 1})
    raw["oxygen_conditioned_migration"].update(
        {"max_events": 4, "x_Mo": [0.25, 0.50], "facets": ["fcc(111)"]}
    )
    # Reuse points at the COMMITTED v1 bulk ensemble table (structure IDs
    # and compositions only) and at no v2 plan: tests must not depend on a
    # runtime tree, and zero reuse is a legitimate planning outcome.
    raw["reuse"].update(
        {
            "v2_plan_root": "tests/_no_such_v2_plan",
            "v2_bulk_ensemble_root": "data/ensembles/bulk",
            "ordered_parent_structures_root": "data/ensembles/bulk",
            "require_v2_plan": False,
        }
    )
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key].update(value)
        else:
            raw[key] = value
    return raw


def write_small_ordering_config(tmp_path: Path, **overrides: Any) -> Path:
    path = tmp_path / "ordering_landscape_v3_small.yaml"
    path.write_text(
        yaml.safe_dump(small_ordering_config_dict(**overrides), sort_keys=False)
    )
    return path


def small_ordering_config(tmp_path: Path, **overrides: Any) -> OrderingLandscapeConfig:
    return load_ordering_config(write_small_ordering_config(tmp_path, **overrides))


def build_small_plan(
    tmp_path: Path, **overrides: Any
) -> tuple[OrderingPlan, Path, InputLedger]:
    config_path = write_small_ordering_config(tmp_path, **overrides)
    config = load_ordering_config(config_path)
    ledger = InputLedger(tuple(config.anti_leakage.forbidden_input_path_fragments))
    inputs = load_plan_inputs(config, ledger=ledger, base=REPO_ROOT)
    return build_ordering_plan(inputs, ledger=ledger), config_path, ledger
