"""Identity-level reuse of frozen production_v2 calculations.

THE RULE IS NODE-ID EQUALITY. A v2 calculation is reused by a v3 node if
and only if the v3 node's `node_id` -- the SHA256 over hypothesis key,
stage, node kind, workflow kind, sorted upstream node IDs, workflow
parameters, checkpoint, task and materialization recipe -- is byte-identical
to a node ID in the frozen v2 plan. Nothing weaker counts: a node whose
hypothesis KEY matches a v2 key but whose ID does not is flagged
`similar_not_identical` and planned as NEW work, with a recorded warning,
never silently treated as the same calculation.

Only the v2 PLAN tables are read. No v2 result energy, no node state, no
descriptor value enters planning (`new_uma_results_read_during_planning`
stays false).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from presage.campaign.nodes import WorkflowNodeSpec
from presage.ordering.inputs import InputLedger


@dataclass
class V2Reference:
    plan_root: Path
    manifest: dict[str, Any]
    node_kind_by_id: dict[str, str]
    node_id_by_key: dict[str, str]
    manifest_sha256: str
    nodes_sha256: str

    @property
    def n_nodes(self) -> int:
        return len(self.node_kind_by_id)


@dataclass
class ReuseDecision:
    node_id: str
    reused: bool
    similar_not_identical: bool
    v2_node_kind: str | None = None


@dataclass
class ReuseReport:
    reference: V2Reference | None
    decisions: dict[str, ReuseDecision] = field(default_factory=dict)

    @property
    def reused_ids(self) -> set[str]:
        return {d.node_id for d in self.decisions.values() if d.reused}

    @property
    def similar_ids(self) -> set[str]:
        return {d.node_id for d in self.decisions.values() if d.similar_not_identical}

    def is_reused(self, node_id: str) -> bool:
        decision = self.decisions.get(node_id)
        return bool(decision and decision.reused)

    def manifest_payload(self, nodes: list[WorkflowNodeSpec]) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for node in nodes:
            if self.is_reused(node.node_id):
                by_kind[node.node_kind] = by_kind.get(node.node_kind, 0) + 1
        return {
            "identity_rule": "exact_node_id_equality",
            "v2_plan_root": str(self.reference.plan_root) if self.reference else None,
            "v2_campaign_name": (
                self.reference.manifest.get("campaign_name") if self.reference else None
            ),
            "v2_manifest_sha256": (
                self.reference.manifest_sha256 if self.reference else None
            ),
            "v2_workflow_nodes_sha256": (
                self.reference.nodes_sha256 if self.reference else None
            ),
            "v2_n_nodes": self.reference.n_nodes if self.reference else 0,
            "n_reused_nodes": len(self.reused_ids),
            "n_similar_not_identical_nodes": len(self.similar_ids),
            "reused_nodes_by_kind": dict(sorted(by_kind.items())),
            "reused_node_ids": sorted(self.reused_ids),
            "similar_not_identical_node_ids": sorted(self.similar_ids),
            "v2_results_read": False,
        }


def load_v2_reference(root: Path, ledger: InputLedger) -> V2Reference:
    from presage.campaign import store

    manifest = ledger.read_json(store.manifest_path(root), "v2_campaign_manifest")
    frame = ledger.read_csv(root / store.NODES_CSV, "v2_workflow_nodes")
    node_kind_by_id = {
        str(row["node_id"]): str(row["node_kind"]) for row in frame.to_dict("records")
    }
    node_id_by_key = {
        str(row["hypothesis_key"]): str(row["node_id"])
        for row in frame.to_dict("records")
    }
    records = {r["path"]: r["sha256"] for r in ledger.records}
    return V2Reference(
        plan_root=root,
        manifest=manifest,
        node_kind_by_id=node_kind_by_id,
        node_id_by_key=node_id_by_key,
        manifest_sha256=records[str(store.manifest_path(root))],
        nodes_sha256=records[str(root / store.NODES_CSV)],
    )


def classify_reuse(
    nodes: list[WorkflowNodeSpec], reference: V2Reference | None
) -> ReuseReport:
    report = ReuseReport(reference=reference)
    for node in nodes:
        if reference is None:
            report.decisions[node.node_id] = ReuseDecision(node.node_id, False, False)
            continue
        v2_kind = reference.node_kind_by_id.get(node.node_id)
        if v2_kind is not None:
            report.decisions[node.node_id] = ReuseDecision(
                node.node_id, True, False, v2_kind
            )
            continue
        similar = reference.node_id_by_key.get(node.hypothesis_key) is not None
        report.decisions[node.node_id] = ReuseDecision(node.node_id, False, similar)
    return report
