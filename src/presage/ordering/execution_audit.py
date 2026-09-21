"""The terminal v3 execution audit: what the campaign ACTUALLY did.

This is the last job of a launch and the first thing a human should read.
It is deliberately the narrowest kind of program:

    it READS the frozen plan and the results tree
    it WRITES execution_report.json and execution_report.md
    it REPAIRS NOTHING

No retry, no resubmission, no re-materialization, no "fixing" of a blocked
node. Repair is a scientific decision that belongs to a person who has
read this report, and an automatic retry loop would make the report a
description of something that had already changed underneath it.

It may exit nonzero -- an incomplete campaign should be loud -- but only
after the report is on disk. A nonzero exit that leaves no report is a
strictly worse outcome than a nonzero exit that explains itself.

It also carries the EXECUTION-PLAN CONSISTENCY check: every node of the
frozen plan must be accounted for exactly once, as reused from
production_v2, already complete, or scheduled. A node that is in none of
those buckets, or in two, is a bookkeeping failure and is reported as an
error rather than rounded away.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from presage.campaign import store as campaign_store
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.status import NodeResult, read_node_result
from presage.ordering import store
from presage.ordering.extract import DESCRIPTORS_DIRNAME, aggregate_group_artifacts
from presage.ordering.runtime_reuse import RUNTIME_REUSE_MANIFEST
from presage.ordering.slurm import SUBMISSION_MANIFEST, classify_nodes

EXECUTION_REPORT_JSON = "execution_report.json"
EXECUTION_REPORT_MD = "execution_report.md"
EXECUTION_AUDIT_SCHEMA_VERSION = 1

# How many individual failures of one kind the report names before it
# summarizes. The counts are always complete; only the examples are capped.
MAX_EXAMPLES = 25


@dataclass
class Finding:
    code: str
    severity: str  # error | warning | info
    message: str

    def payload(self) -> dict[str, str]:
        return {"code": self.code, "severity": self.severity, "message": self.message}


@dataclass
class ExecutionReport:
    payload: dict[str, Any] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def complete(self) -> bool:
        return not self.errors


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload: dict[str, Any] = json.loads(path.read_text())
    return payload


def audit_execution(
    *, plan_root: Path, results_root: Path, slurm_root: Path | None = None
) -> ExecutionReport:
    """Describe the campaign. Change nothing."""
    report = ExecutionReport()
    findings = report.findings

    def add(code: str, severity: str, message: str) -> None:
        findings.append(Finding(code, severity, message))

    manifest = store.read_manifest(plan_root)
    nodes: list[WorkflowNodeSpec] = campaign_store.read_nodes(plan_root)
    by_id = {node.node_id: node for node in nodes}
    results: dict[str, NodeResult | None] = {
        node.node_id: read_node_result(results_root, node.node_id) for node in nodes
    }

    # --- What the plan says it is ------------------------------------------
    report.payload["plan"] = {
        "root": str(plan_root),
        "campaign_kind": manifest.get("campaign_kind"),
        "campaign_name": manifest.get("campaign_name"),
        "manifest_sha256": store.manifest_sha256(plan_root),
        "n_nodes": len(nodes),
        "n_nodes_recorded": manifest.get("n_nodes"),
        "descriptor_contract_version": manifest.get("descriptor_contract_version"),
        "recipe_bridge_contract_version": manifest.get(
            "recipe_bridge_contract_version"
        ),
        "caps": manifest.get("caps"),
    }
    if manifest.get("campaign_kind") != "ordering_landscape_v3":
        add(
            "not_a_v3_campaign",
            "error",
            f"the plan at {plan_root} declares campaign_kind "
            f"{manifest.get('campaign_kind')!r}",
        )
    if manifest.get("n_nodes") != len(nodes):
        add(
            "node_count_drift",
            "error",
            f"the manifest records {manifest.get('n_nodes')} nodes but "
            f"workflow_nodes.csv holds {len(nodes)}",
        )

    # --- Execution-plan consistency ----------------------------------------
    disposition = classify_nodes(nodes=nodes, results_root=results_root)
    buckets = {
        "reused_from_production_v2": set(disposition.reused),
        "already_complete": set(disposition.already_complete),
        "scheduled": set(disposition.scheduled),
    }
    counted: Counter[str] = Counter()
    for members in buckets.values():
        counted.update(members)
    duplicated = sorted(n for n, c in counted.items() if c > 1)
    unaccounted = sorted(set(by_id) - set(counted))
    report.payload["execution_plan_consistency"] = {
        "n_nodes": len(nodes),
        "counts": disposition.counts,
        "sum_of_buckets": disposition.total(),
        "every_node_accounted_for_exactly_once": (
            not duplicated and not unaccounted and disposition.total() == len(nodes)
        ),
        "n_duplicated": len(duplicated),
        "n_unaccounted": len(unaccounted),
        "duplicated_node_ids": duplicated[:MAX_EXAMPLES],
        "unaccounted_node_ids": unaccounted[:MAX_EXAMPLES],
    }
    if duplicated or unaccounted or disposition.total() != len(nodes):
        add(
            "execution_plan_inconsistent",
            "error",
            f"{len(duplicated)} node(s) appear in more than one disposition "
            f"bucket and {len(unaccounted)} in none; the three buckets must "
            "partition the frozen plan exactly",
        )

    # --- What actually happened --------------------------------------------
    by_state: Counter[str] = Counter()
    by_failure: Counter[str] = Counter()
    by_kind_state: dict[str, Counter[str]] = defaultdict(Counter)
    by_stage_state: dict[str, Counter[str]] = defaultdict(Counter)
    missing: list[str] = []
    blocked: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []
    not_converged: list[dict[str, str]] = []

    for node in nodes:
        result = results[node.node_id]
        state = result.state if result is not None else "no_result"
        by_state[state] += 1
        by_kind_state[str(node.node_kind)][state] += 1
        by_stage_state[str(node.stage)][state] += 1
        if result is None:
            missing.append(node.node_id)
            continue
        if result.failure_class != "none":
            by_failure[result.failure_class] += 1
        record = {
            "node_id": node.node_id,
            "hypothesis_key": node.hypothesis_key,
            "node_kind": str(node.node_kind),
            "failure_class": result.failure_class,
            "reason": result.failure_reason or "",
        }
        if result.state == "blocked":
            blocked.append(record)
        elif result.state == "failed":
            failed.append(record)
        elif result.state == "not_converged":
            not_converged.append(record)

    report.payload["node_outcomes"] = {
        "by_state": dict(sorted(by_state.items())),
        "by_failure_class": dict(sorted(by_failure.items())),
        "by_node_kind": {
            kind: dict(sorted(counts.items()))
            for kind, counts in sorted(by_kind_state.items())
        },
        "by_stage": {
            stage: dict(sorted(counts.items()))
            for stage, counts in sorted(by_stage_state.items())
        },
        "n_missing_results": len(missing),
        "missing_result_node_ids": sorted(missing)[:MAX_EXAMPLES],
        "n_blocked": len(blocked),
        "n_failed": len(failed),
        "n_not_converged": len(not_converged),
        "blocked_examples": blocked[:MAX_EXAMPLES],
        "failed_examples": failed[:MAX_EXAMPLES],
        "not_converged_examples": not_converged[:MAX_EXAMPLES],
    }
    n_success = by_state.get("success", 0)
    if n_success != len(nodes):
        add(
            "campaign_incomplete",
            "error",
            f"{len(nodes) - n_success} of {len(nodes)} frozen nodes have no "
            f"successful result ({len(missing)} never ran, {len(blocked)} "
            f"blocked, {len(failed)} failed, {len(not_converged)} not converged)",
        )

    # --- The kinetics arm, which is mandatory in v3 -------------------------
    neb_nodes = [n for n in nodes if n.node_kind == "neb"]
    neb_success = sum(
        1
        for n in neb_nodes
        if (neb_result := results[n.node_id]) is not None
        and neb_result.state == "success"
    )
    report.payload["migration_nebs"] = {
        "n_planned": len(neb_nodes),
        "n_success": neb_success,
        "mandatory": True,
        "by_family": dict(sorted(Counter(str(n.family) for n in neb_nodes).items())),
    }
    if neb_nodes and neb_success < len(neb_nodes):
        add(
            "migration_nebs_incomplete",
            "warning",
            f"{len(neb_nodes) - neb_success} of {len(neb_nodes)} mandatory "
            "migration NEBs have no successful band; every barrier-derived "
            "mobility descriptor over them is correspondingly unavailable",
        )

    # --- Descriptor extraction ---------------------------------------------
    #
    # ASSEMBLY, NOT REPAIR. Each Stage-F node wrote an immutable per-group
    # artifact so concurrent groups could not lose each other's rows. The
    # audit runs after every scientific wave, so it is the right place to
    # merge those artifacts into the canonical tables deterministically.
    # It computes no descriptor and re-runs nothing: a group that never
    # produced an artifact stays missing and is reported as such.
    declared_groups = sorted(
        {
            str(n.workflow_params.get("descriptor_group"))
            for n in nodes
            if n.node_kind == "descriptor_extract"
        }
    )
    aggregation_error: str | None = None
    try:
        extraction: dict[str, Any] | None = aggregate_group_artifacts(
            plan_root=plan_root, results_root=results_root
        )
    except Exception as exc:  # noqa: BLE001 - reported, never fatal to the report
        aggregation_error = f"{type(exc).__name__}: {exc}"
        extraction = _read_json(
            results_root / DESCRIPTORS_DIRNAME / "extraction_manifest.json"
        )
    present = list((extraction or {}).get("groups_present") or [])
    missing = [g for g in declared_groups if g not in present]
    report.payload["descriptor_extraction"] = {
        "declared_groups": declared_groups,
        "manifest_present": extraction is not None,
        "aggregated_by_this_audit": aggregation_error is None,
        "aggregation_is_assembly_not_repair": True,
        "aggregation_error": aggregation_error,
        "groups_present": present,
        "groups_missing": missing,
        "groups_refused": (extraction or {}).get("groups_refused") or {},
        "groups_extracted": (extraction or {}).get("groups_extracted"),
        "n_rows": (extraction or {}).get("n_rows"),
        "n_computed": (extraction or {}).get("n_computed"),
        "n_unavailable": (extraction or {}).get("n_unavailable"),
        "n_refused": (extraction or {}).get("n_refused"),
        "n_issues": (extraction or {}).get("n_issues"),
        "n_contract_descriptors_implemented": (extraction or {}).get(
            "n_contract_descriptors_implemented"
        ),
        "outcome_files_read": (extraction or {}).get("outcome_files_read", False),
        "recipe_bridge_values_computed": (extraction or {}).get(
            "recipe_bridge_values_computed", False
        ),
    }
    # THE SEVEN DESCRIPTOR GROUPS ARE MANDATORY EXECUTION OUTPUTS.
    #
    # A campaign that computed every structure but could not assemble its
    # descriptor product is NOT complete, and must not report itself as
    # such. This is about producing the declared group ARTIFACT, not about
    # the scientific status of individual rows: a `computed`, `unavailable`
    # or `refused` descriptor VALUE is a legitimate result and never makes
    # the campaign incomplete. A group that never wrote its artifact, or
    # wrote one that cannot be trusted, is a hole in the deliverable.
    if aggregation_error is not None:
        add(
            "descriptor_aggregation_failed",
            "error",
            "the canonical descriptor tables could not be assembled from the "
            f"per-group artifacts: {aggregation_error}. The campaign has no "
            "usable descriptor product until this is resolved.",
        )
    if declared_groups and extraction is None:
        add(
            "no_descriptor_extraction",
            "error",
            f"the frozen plan declares {len(declared_groups)} descriptor "
            "group(s) but no group artifact was found at all; the descriptor "
            "tables were never written",
        )
    elif missing:
        add(
            "descriptor_groups_missing",
            "error",
            f"{len(missing)} of {len(declared_groups)} MANDATORY descriptor "
            f"group(s) produced no artifact and are absent from the canonical "
            f"table: {missing}",
        )
    if (extraction or {}).get("groups_refused"):
        add(
            "descriptor_group_artifact_refused",
            "error",
            "one or more descriptor group artifacts failed their integrity "
            "checks and were refused rather than merged: "
            f"{(extraction or {}).get('groups_refused')}",
        )

    # --- Runtime reuse ------------------------------------------------------
    reuse = _read_json(results_root / RUNTIME_REUSE_MANIFEST)
    report.payload["runtime_reuse"] = (
        {
            "manifest_present": True,
            "identity_rule": reuse.get("identity_rule"),
            "v2_results_root": reuse.get("v2_results_root"),
            "v2_results_mutated": reuse.get("v2_results_mutated", False),
            "n_planned_candidates": reuse.get("n_planned_candidates"),
            "n_verified": reuse.get("n_verified"),
            "n_locally_recomputed": reuse.get("n_locally_recomputed"),
            "refusals_by_reason": reuse.get("refusals_by_reason"),
        }
        if reuse is not None
        else {
            "manifest_present": False,
            "note": (
                "no runtime reuse was prepared; every exact-reuse candidate was "
                "computed locally"
            ),
        }
    )
    if reuse is not None and reuse.get("v2_results_mutated"):
        add(
            "production_v2_mutated",
            "error",
            "the runtime reuse manifest records a mutation of the frozen "
            "production_v2 result tree",
        )

    # --- Submission ---------------------------------------------------------
    submission = _read_json(results_root / SUBMISSION_MANIFEST)
    if submission is None and slurm_root is not None:
        submission = _read_json(slurm_root / SUBMISSION_MANIFEST)
    report.payload["submission"] = (
        {
            "manifest_present": True,
            "submitted_at": submission.get("submitted_at"),
            "dependency_type": submission.get("dependency_type"),
            "final_audit_job_id": submission.get("final_audit_job_id"),
            "n_jobs": len(submission.get("jobs", [])),
            "complete": submission.get("complete"),
        }
        if submission is not None
        else {"manifest_present": False}
    )

    report.payload["audit"] = {
        "execution_audit_schema_version": EXECUTION_AUDIT_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "results_root": str(results_root),
        "repairs_performed": False,
        "retries_performed": False,
        "policy": (
            "This audit describes; it does not repair. Repair and retry are a "
            "separate, human decision taken after reading this report."
        ),
        "n_errors": len(report.errors),
        "n_warnings": len(report.warnings),
        "complete": report.complete,
        "findings": [f.payload() for f in findings],
    }
    return report


def render_markdown(report: ExecutionReport) -> str:
    payload = report.payload
    plan = payload["plan"]
    outcomes = payload["node_outcomes"]
    consistency = payload["execution_plan_consistency"]
    lines = [
        "# PRESAGE v3 execution report",
        "",
        f"- campaign: `{plan['campaign_name']}` ({plan['campaign_kind']})",
        f"- plan: `{plan['root']}`",
        f"- plan manifest sha256: `{plan['manifest_sha256']}`",
        f"- results: `{payload['audit']['results_root']}`",
        f"- generated: {payload['audit']['generated_at']}",
        "",
        "This report describes what the campaign did. **It repairs nothing.**",
        "",
        "## Node accounting",
        "",
        f"- frozen nodes: **{plan['n_nodes']}**",
        "- reused from production_v2: "
        f"{consistency['counts']['reused_from_production_v2']}",
        f"- already complete: {consistency['counts']['already_complete']}",
        f"- scheduled: {consistency['counts']['scheduled']}",
        f"- every node accounted for exactly once: "
        f"**{consistency['every_node_accounted_for_exactly_once']}**",
        "",
        "## Outcomes",
        "",
        "| state | nodes |",
        "| --- | ---: |",
    ]
    for state, count in outcomes["by_state"].items():
        lines.append(f"| {state} | {count} |")
    failures = outcomes["by_failure_class"]
    lines.extend(["", "### By failure class", ""])
    if failures:
        lines.extend(["| failure class | nodes |", "| --- | ---: |"])
        for failure, count in failures.items():
            lines.append(f"| {failure} | {count} |")
    else:
        lines.append("No failure class was recorded on any node.")

    nebs = payload["migration_nebs"]
    lines.extend(
        [
            "",
            "## Migration NEBs (mandatory in v3)",
            "",
            f"- planned: {nebs['n_planned']}",
            f"- successful: {nebs['n_success']}",
            "",
            "## Descriptor extraction",
            "",
        ]
    )
    extraction = payload["descriptor_extraction"]
    lines.extend(
        [
            f"- groups declared by the plan: {len(extraction['declared_groups'])}",
            f"- extraction manifest present: {extraction['manifest_present']}",
            f"- rows: {extraction['n_rows']} "
            f"(computed {extraction['n_computed']}, "
            f"unavailable {extraction['n_unavailable']}, "
            f"refused {extraction['n_refused']})",
            f"- outcome files read: {extraction['outcome_files_read']}",
            f"- recipe-bridge values computed: "
            f"{extraction['recipe_bridge_values_computed']}",
            "",
            "## Runtime reuse",
            "",
        ]
    )
    reuse = payload["runtime_reuse"]
    if reuse.get("manifest_present"):
        lines.extend(
            [
                f"- identity rule: `{reuse['identity_rule']}`",
                f"- planned candidates: {reuse['n_planned_candidates']}",
                f"- verified and reused: {reuse['n_verified']}",
                f"- recomputed locally: {reuse['n_locally_recomputed']}",
                f"- production_v2 mutated: {reuse['v2_results_mutated']}",
            ]
        )
    else:
        lines.append(f"- {reuse.get('note')}")

    lines.extend(["", "## Findings", ""])
    if not report.findings:
        lines.append("No findings: every frozen node has a successful result.")
    for finding in report.findings:
        marker = {"error": "**ERROR**", "warning": "warning"}.get(
            finding.severity, "info"
        )
        lines.append(f"- {marker} `{finding.code}`: {finding.message}")

    if outcomes["blocked_examples"]:
        lines.extend(
            [
                "",
                "### Blocked nodes (first few, with their recorded reason)",
                "",
            ]
        )
        for record in outcomes["blocked_examples"]:
            lines.append(
                f"- `{record['hypothesis_key']}` "
                f"({record['failure_class']}): {record['reason']}"
            )
    lines.extend(
        [
            "",
            "---",
            "",
            "Repair and retry are deliberately NOT part of this audit. Decide "
            "what to re-run after reading the reasons above.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_report(report: ExecutionReport, output_root: Path) -> dict[str, Path]:
    """Write the report FIRST; the caller decides its exit code after."""
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / EXECUTION_REPORT_JSON
    md_path = output_root / EXECUTION_REPORT_MD
    json_path.write_text(json.dumps(report.payload, indent=2, sort_keys=True))
    md_path.write_text(render_markdown(report))
    return {"json": json_path, "markdown": md_path}
