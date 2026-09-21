"""On-disk contract for a v3 ordering-landscape plan.

    <plan_root>/
        workflow_nodes.csv / .parquet     the DAG (same schema as production)
        dependencies.csv
        generation_issues.csv
        hypotheses.csv                    one row per scientific hypothesis
        node_provenance.csv               tier / purpose / reuse flag per node
        descriptor_contract_v3.json       the predeclared v3 contract
        recipe_bridge_contract_v3.json    the predeclared recipe-bridge contract
        resource_summary.json             classes + force-evaluation bounds
        reuse_manifest.json               exact-identity reuse record
        plan_summary.json / .md           exact counts and omissions
        campaign_manifest.json            written LAST -- completion marker

Written only when every cap is satisfied; a cap violation raises before
any file is touched.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from presage.calc.io import assert_safe_output_root
from presage.campaign import store as campaign_store
from presage.campaign.nodes import (
    CAMPAIGN_SCHEMA_VERSION,
    CampaignGenerationIssue,
    NodeDependency,
    WorkflowNodeSpec,
)
from presage.ingest.hashing import sha256_file
from presage.ordering.config import ORDERING_CONFIG_SCHEMA_VERSION
from presage.ordering.contract import (
    V3_DESCRIPTOR_CONTRACT_VERSION,
    v3_contract_payload,
)
from presage.ordering.plan import OrderingPlan
from presage.ordering.recipe_bridge import (
    RECIPE_BRIDGE_CONTRACT_VERSION,
    recipe_bridge_payload,
)
from presage.ordering.summary import plan_summary_payload, render_summary_markdown

MANIFEST_FILENAME = "campaign_manifest.json"
HYPOTHESES_CSV = "hypotheses.csv"
PROVENANCE_CSV = "node_provenance.csv"
CONTRACT_JSON = "descriptor_contract_v3.json"
RECIPE_BRIDGE_JSON = "recipe_bridge_contract_v3.json"
REUSE_JSON = "reuse_manifest.json"
SUMMARY_JSON = "plan_summary.json"
SUMMARY_MD = "plan_summary.md"

_PLAN_FILES: tuple[str, ...] = (
    campaign_store.NODES_CSV,
    campaign_store.NODES_PARQUET,
    campaign_store.DEPENDENCIES_CSV,
    campaign_store.ISSUES_CSV,
    campaign_store.RESOURCE_SUMMARY_JSON,
    HYPOTHESES_CSV,
    PROVENANCE_CSV,
    CONTRACT_JSON,
    RECIPE_BRIDGE_JSON,
    REUSE_JSON,
    SUMMARY_JSON,
    SUMMARY_MD,
)


class OrderingPlanExistsError(RuntimeError):
    """A completed v3 plan exists and `force` was not given."""


def manifest_path(root: Path) -> Path:
    return root / MANIFEST_FILENAME


def has_completed_plan(root: Path) -> bool:
    return manifest_path(root).is_file()


def _frame(records: list[Any], model: type[Any]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=list(model.model_fields))
    rows = []
    for record in records:
        payload = record.model_dump(mode="json")
        for key, value in payload.items():
            if isinstance(value, list):
                payload[key] = json.dumps(value, separators=(",", ":"))
        rows.append(payload)
    return pd.DataFrame(rows)


def write_ordering_plan(
    *,
    root: Path,
    plan: OrderingPlan,
    config_path: Path,
    force: bool = False,
) -> dict[str, Any]:
    assert_safe_output_root(root)
    if has_completed_plan(root) and not force:
        raise OrderingPlanExistsError(
            f"a completed v3 plan already exists at {root}; pass --force to regenerate"
        )
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    campaign = plan.campaign
    nodes_frame = _frame(campaign.nodes, WorkflowNodeSpec)
    nodes_frame.to_csv(root / campaign_store.NODES_CSV, index=False)
    nodes_frame.to_parquet(root / campaign_store.NODES_PARQUET, index=False)
    _frame(campaign.dependencies, NodeDependency).to_csv(
        root / campaign_store.DEPENDENCIES_CSV, index=False
    )
    _frame(campaign.issues, CampaignGenerationIssue).to_csv(
        root / campaign_store.ISSUES_CSV, index=False
    )
    pd.DataFrame([asdict(h) for h in plan.hypotheses]).to_csv(
        root / HYPOTHESES_CSV, index=False
    )
    pd.DataFrame([asdict(p) for p in plan.provenance]).to_csv(
        root / PROVENANCE_CSV, index=False
    )
    (root / CONTRACT_JSON).write_text(
        json.dumps(
            v3_contract_payload(
                plan.inputs.config.thermal_accessibility.temperatures_K
            ),
            indent=2,
            sort_keys=True,
        )
    )
    # The label-blind recipe-bridge contract (presage.ordering.recipe_bridge)
    # is scientific/predeclared contract state, exactly like the descriptor
    # contract above -- not an execution output -- so it is frozen into the
    # plan the same way: written here, listed in `_PLAN_FILES`, and therefore
    # hashed into `campaign_manifest.json["output_sha256"]`.
    (root / RECIPE_BRIDGE_JSON).write_text(
        json.dumps(recipe_bridge_payload(), indent=2, sort_keys=True)
    )
    (root / campaign_store.RESOURCE_SUMMARY_JSON).write_text(
        json.dumps(
            campaign_store.resource_summary_payload(
                campaign, plan.inputs.campaign_config
            ),
            indent=2,
            sort_keys=True,
        )
    )
    (root / REUSE_JSON).write_text(
        json.dumps(
            plan.reuse.manifest_payload(campaign.nodes), indent=2, sort_keys=True
        )
    )
    summary = plan_summary_payload(plan)
    (root / SUMMARY_JSON).write_text(json.dumps(summary, indent=2, sort_keys=True))
    (root / SUMMARY_MD).write_text(render_summary_markdown(summary))

    config = plan.inputs.config
    campaign_config = plan.inputs.campaign_config
    severities = Counter(i.severity for i in campaign.issues)
    manifest: dict[str, Any] = {
        "campaign_schema_version": CAMPAIGN_SCHEMA_VERSION,
        "ordering_config_schema_version": ORDERING_CONFIG_SCHEMA_VERSION,
        "campaign_name": config.campaign_name,
        "campaign_kind": "ordering_landscape_v3",
        "generated_at": datetime.now(UTC).isoformat(),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "inherited_config_sha256": {
            name: sha256_file(path)
            for name, path in plan.inputs.paths.items()
            if name.endswith("_config") and path.is_file()
        },
        "inputs_read": plan.ledger.manifest_payload(),
        "forbidden_input_path_fragments": list(
            config.anti_leakage.forbidden_input_path_fragments
        ),
        # --- How these hypotheses came to be (generation, not validation) ---
        "scientific_provenance": config.scientific_provenance.model_dump(mode="json"),
        # --- Load-bearing anti-leakage assertions ---
        "experiment_outcomes_read": False,
        "experiment_table_read": False,
        "her_performance_labels_used": False,
        "targets_optimized_against_performance": False,
        "new_uma_results_read_during_planning": False,
        "v2_results_read": False,
        "cross_task_energy_differences_allowed": False,
        "uma_calculations_performed": False,
        "slurm_submission_performed": False,
        "production_v2_mutated": False,
        # --- Protocol provenance ---
        "checkpoint": campaign_config.uma.checkpoint,
        "inference_settings": campaign_config.uma.inference_settings,
        "bulk_task": campaign_config.uma.bulk_task,
        "interface_task": campaign_config.uma.interface_task,
        "production_device": campaign_config.uma.production_device,
        # --- Scale ---
        "n_nodes": len(campaign.nodes),
        "n_dependencies": len(campaign.dependencies),
        "n_hypotheses": len(plan.hypotheses),
        "n_static_resolved_nodes": sum(
            1 for n in campaign.nodes if n.resolved_calculation_id is not None
        ),
        "n_dynamic_nodes": sum(
            1 for n in campaign.nodes if n.resolved_calculation_id is None
        ),
        "nodes_by_stage": dict(
            sorted(Counter(n.stage for n in campaign.nodes).items())
        ),
        "nodes_by_kind": dict(
            sorted(Counter(n.node_kind for n in campaign.nodes).items())
        ),
        "nodes_by_task": dict(
            sorted(
                Counter(str(n.task_name) for n in campaign.nodes if n.task_name).items()
            )
        ),
        "n_issues": len(campaign.issues),
        "issues_by_severity": dict(sorted(severities.items())),
        "issues_by_code": dict(
            sorted(Counter(i.issue_code for i in campaign.issues).items())
        ),
        "caps": plan.caps.payload(),
        "reuse": {
            "identity_rule": "exact_node_id_equality",
            "n_reused_nodes": len(plan.reuse.reused_ids),
            "n_similar_not_identical_nodes": len(plan.reuse.similar_ids),
        },
        "counts": summary["counts"],
        "descriptor_contract_version": V3_DESCRIPTOR_CONTRACT_VERSION,
        "recipe_bridge_contract_version": RECIPE_BRIDGE_CONTRACT_VERSION,
        "package_versions": campaign_store.package_versions(),
    }
    manifest["output_sha256"] = {
        name: sha256_file(root / name)
        for name in _PLAN_FILES
        if (root / name).is_file()
    }
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def manifest_sha256(root: Path) -> str:
    """Hash of the written plan's completion marker.

    Recorded by every runtime artifact that claims to belong to this exact
    frozen plan, so a report can never be read as describing another one.
    """
    return sha256_file(manifest_path(root))


def read_manifest(root: Path) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(manifest_path(root).read_text())
    return payload


def read_summary(root: Path) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads((root / SUMMARY_JSON).read_text())
    return payload
