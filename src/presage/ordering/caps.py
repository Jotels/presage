"""Hard campaign caps. Exceeding one is a REFUSAL, never a silent trim."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from presage.campaign.nodes import WorkflowNodeSpec
from presage.ordering.config import CapsConfig


class CampaignCapExceeded(RuntimeError):
    """The generated plan is larger than a configured hard cap.

    The planner writes NOTHING when this is raised: a plan that had to be
    truncated to fit is a different scientific plan and must be
    re-specified in config, not quietly cut.
    """


@dataclass
class CapReport:
    n_gpu_nodes: int
    n_neb_nodes: int
    n_relaxations: int
    n_hypotheses: int
    limits: dict[str, int | None]

    def payload(self) -> dict[str, Any]:
        return {
            "n_gpu_nodes": self.n_gpu_nodes,
            "n_neb_nodes": self.n_neb_nodes,
            "n_relaxations": self.n_relaxations,
            "n_hypotheses": self.n_hypotheses,
            "limits": dict(self.limits),
            "gpu_node_headroom": (self.limits["max_total_gpu_nodes"] or 0)
            - self.n_gpu_nodes,
            "neb_headroom": (self.limits["max_neb_nodes"] or 0) - self.n_neb_nodes,
            "policy": "refuse_when_exceeded_never_truncate",
        }


def enforce_caps(
    nodes: list[WorkflowNodeSpec], *, n_hypotheses: int, caps: CapsConfig
) -> CapReport:
    report = CapReport(
        n_gpu_nodes=sum(1 for n in nodes if n.is_gpu_workflow),
        n_neb_nodes=sum(1 for n in nodes if n.workflow_kind == "neb"),
        n_relaxations=sum(1 for n in nodes if n.workflow_kind == "relaxation"),
        n_hypotheses=n_hypotheses,
        limits={
            "max_total_gpu_nodes": caps.max_total_gpu_nodes,
            "max_neb_nodes": caps.max_neb_nodes,
            "max_generated_hypotheses": caps.max_generated_hypotheses,
            "max_relaxations": caps.max_relaxations,
        },
    )
    violations: list[str] = []
    if report.n_gpu_nodes > caps.max_total_gpu_nodes:
        violations.append(
            f"{report.n_gpu_nodes} GPU nodes exceed max_total_gpu_nodes="
            f"{caps.max_total_gpu_nodes}"
        )
    if report.n_neb_nodes > caps.max_neb_nodes:
        violations.append(
            f"{report.n_neb_nodes} NEB nodes exceed max_neb_nodes={caps.max_neb_nodes}"
        )
    if (
        caps.max_generated_hypotheses is not None
        and n_hypotheses > caps.max_generated_hypotheses
    ):
        violations.append(
            f"{n_hypotheses} hypotheses exceed max_generated_hypotheses="
            f"{caps.max_generated_hypotheses}"
        )
    if caps.max_relaxations is not None and report.n_relaxations > caps.max_relaxations:
        violations.append(
            f"{report.n_relaxations} relaxations exceed max_relaxations="
            f"{caps.max_relaxations}"
        )
    if violations:
        raise CampaignCapExceeded(
            "REFUSING to emit the v3 plan: " + "; ".join(violations) + ". Nothing "
            "was truncated; reduce the scientific grid in config and replan."
        )
    return report
