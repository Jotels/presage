"""One-launch Slurm orchestration for the frozen v3 ordering campaign.

WHAT IS DIFFERENT FROM production_v2, AND WHY.

REAL WAVES, NOT STAGE LETTERS. Jobs are grouped by the longest-path depth
of the FROZEN DAG (`presage.campaign.slurm.execution_waves`) computed over
EVERY node, Stage G included. A stage letter is a human label; the wave is
the dependency.

STAGE G IS MANDATORY. production_v2 treats its dry-Volmer NEBs as an
optional, terminal follow-up and renders them outside the chain. v3's 64
migration NEBs are the point of the campaign's kinetics arm, so they are
ordinary nodes of their own wave and the final audit waits for them.

`afterany`, NOT `afterok`. A wave must start even when part of the wave
before it failed: an unrelated branch of an 18,237-node DAG has no reason
to stop because one relaxation did not converge. Each node then decides
for ITSELF whether its own prerequisites permit execution
(`presage.ordering.execution.upstream_gate`), and records `blocked` with a
precise reason when they do not. `afterok` would have turned one failure
into a campaign-wide halt.

A FINAL AUDIT ALWAYS RUNS. The last job is a CPU-only
`presage ordering execution-audit`, submitted with `afterany` on the last
scheduled wave, which writes `execution_report.json` / `.md` describing
exactly what happened. It REPAIRS NOTHING. It may exit nonzero, but only
after the report is on disk.

Everything else is production_v2's, unchanged and reused: the profile
schema, the `#SBATCH` directives, the preemption trap and explicit
requeue, one array task per worker process, one loaded predictor per
worker, strictly sequential execution inside a bundle, one workflow per
task for NEB, and the array concurrency cap.

NOTHING HERE REACHES SCIENTIFIC IDENTITY. Partition, walltime, bundle
size, results root, scratch path, job IDs and reuse paths are execution
policy; no node ID, CalculationSpec or recipe depends on any of them.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from presage.calc.io import assert_safe_output_root
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.resources import ExecutionBundle, bundle_nodes
from presage.campaign.slurm import (
    SlurmProfile,
    execution_waves,
    requeue_lines,
    sbatch_directives,
    shell_quote,
)
from presage.campaign.status import read_node_result
from presage.ingest.hashing import sha256_file
from presage.ordering import store
from presage.ordering.runtime_reuse import RUNTIME_REUSE_MANIFEST

SUBMISSION_MANIFEST = "submission_manifest.json"
# A transient, exclusively-created claim held for the duration of a real
# launch. See `acquire_launch_claim`.
LAUNCH_CLAIM = ".launch_claim.json"
RENDER_SUMMARY = "render_summary.json"
# A human-readable description of the wave/dependency plan. It is an
# inspection artifact only: `presage ordering launch --submit` is the one
# supported submission route, so this file emits no runnable sbatch.
SUBMISSION_PLAN = "submission_plan.txt"
EXECUTION_REPORT_JSON = "execution_report.json"

# The audit job is CPU-only work and is charged to the CPU materialization
# class, which every v3 profile already declares.
AUDIT_RESOURCE_CLASS = "cpu_materialize"
AUDIT_STAGE = "Z"

V3_CAMPAIGN_KIND = "ordering_landscape_v3"


class SubmissionRefused(RuntimeError):
    """A safety gate refused to launch. Nothing was submitted."""


# --- Node classification ----------------------------------------------------


@dataclass
class NodeDisposition:
    """Every frozen node, accounted for EXACTLY ONCE."""

    reused: list[str] = field(default_factory=list)
    already_complete: list[str] = field(default_factory=list)
    scheduled: list[str] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        return {
            "reused_from_production_v2": len(self.reused),
            "already_complete": len(self.already_complete),
            "scheduled": len(self.scheduled),
        }

    def total(self) -> int:
        return len(self.reused) + len(self.already_complete) + len(self.scheduled)


def classify_nodes(
    *, nodes: list[WorkflowNodeSpec], results_root: Path
) -> NodeDisposition:
    """Split the frozen plan into reused / already complete / to schedule.

    A node counted as reused is one the runtime reuse manifest VERIFIED
    against the frozen production_v2 result tree; a node counted as already
    complete succeeded in this campaign's own results root. Everything else
    is scheduled. The three sets are disjoint and exhaustive, which is what
    the execution-plan consistency audit checks.
    """
    verified: set[str] = set()
    manifest = results_root / RUNTIME_REUSE_MANIFEST
    if manifest.is_file():
        payload = json.loads(manifest.read_text())
        verified = {str(n) for n in payload.get("verified_node_ids", [])}

    disposition = NodeDisposition()
    for node in nodes:
        result = read_node_result(results_root, node.node_id)
        succeeded = result is not None and result.state == "success"
        if node.node_id in verified and succeeded:
            disposition.reused.append(node.node_id)
        elif succeeded:
            disposition.already_complete.append(node.node_id)
        else:
            disposition.scheduled.append(node.node_id)
    return disposition


# --- Wave planning ----------------------------------------------------------


@dataclass
class WaveJob:
    """One array job: one wave, one stage, one resource class."""

    wave: int
    stage: str
    resource_class: str
    bundles: list[ExecutionBundle]
    script_name: str
    manifest_name: str
    manifest_path: str
    node_kinds: list[str]

    @property
    def n_array_tasks(self) -> int:
        return len(self.bundles)

    @property
    def n_nodes(self) -> int:
        return sum(b.size for b in self.bundles)

    def payload(self) -> dict[str, Any]:
        return {
            "wave": self.wave,
            "stage": self.stage,
            "resource_class": self.resource_class,
            "script": self.script_name,
            "bundle_manifest": self.manifest_name,
            "bundle_manifest_path": self.manifest_path,
            "n_array_tasks": self.n_array_tasks,
            "n_nodes": self.n_nodes,
            "node_kinds": self.node_kinds,
        }


def plan_waves(
    *,
    nodes: list[WorkflowNodeSpec],
    scheduled: set[str],
    profile: SlurmProfile,
) -> dict[int, list[tuple[str, list[ExecutionBundle]]]]:
    """Scheduled nodes grouped into `(wave -> [(stage, bundles)])`.

    Waves come from the REAL DAG over EVERY node -- including the nodes
    that are reused or already complete, so a scheduled node's wave index
    still reflects its true depth -- and a wave with nothing left to do
    simply produces no jobs.
    """
    depth = execution_waves(nodes)
    one_per_task = frozenset(profile.arrays.one_workflow_per_task)
    grouped: dict[tuple[int, str], list[WorkflowNodeSpec]] = {}
    for node in nodes:
        if node.node_id not in scheduled:
            continue
        grouped.setdefault((depth[node.node_id], node.stage), []).append(node)

    waves: dict[int, list[tuple[str, list[ExecutionBundle]]]] = {}
    for wave, stage in sorted(grouped):
        # Bundling happens strictly INSIDE one (wave, stage): a bundle can
        # never span two waves, so an array task never holds a node whose
        # input another node of the same task is still producing.
        bundles = bundle_nodes(
            grouped[(wave, stage)],
            bundle_sizes=profile.arrays.bundle_size,
            one_workflow_per_task=one_per_task,
        )
        waves.setdefault(wave, []).append((stage, bundles))
    return waves


# --- Script rendering -------------------------------------------------------


def render_worker_script(
    *,
    profile: SlurmProfile,
    plan_root: Path,
    job: WaveJob,
    device: str,
    results_root: Path,
) -> str:
    """One array script for one (wave, stage, resource class).

    Identical in shape to production_v2's -- same directives, same
    preemption trap, same explicit requeue -- but it calls the v3 worker
    and says, in the file itself, that its dependency is `afterany`.
    """
    request = profile.resource_classes.get(job.resource_class)
    gpu = bool(request and request.gpu)
    header = sbatch_directives(
        profile=profile,
        job_name=f"v3-w{job.wave:02d}-{job.stage.lower()}-{job.resource_class}",
        resource_class=job.resource_class,
        stage=job.stage,
        n_tasks=job.n_array_tasks,
        wave=job.wave,
    )
    telemetry_mode = profile.telemetry.wandb.mode if profile.telemetry else "disabled"
    telemetry_dir = profile.telemetry.wandb.directory if profile.telemetry else None

    body: list[str] = [
        "#!/bin/bash",
        *header,
        "",
        "# Generated by `presage ordering slurm-render`. Do not edit by hand.",
        "# Nothing in this file affects scientific identity: node IDs and",
        "# calculation IDs are unchanged by partition, GPU model, walltime or",
        "# bundle size.",
        f"# Execution wave {job.wave} (stage {job.stage}) of the FROZEN v3 DAG.",
        "# Submitted with an `afterany` dependency on every job of the",
        "# preceding SCHEDULED wave: this wave starts even if part of that one",
        "# failed, and each node decides for itself whether its own",
        "# prerequisites permit execution.",
        *(
            [
                "# CPU-ONLY: materialization / descriptor work. This task must",
                "# never load the UMA checkpoint.",
            ]
            if not gpu
            else [
                "# One array task == one worker process == ONE loaded UMA",
                "# predictor, reused sequentially across this bundle's nodes.",
            ]
        ),
        "set -euo pipefail",
        "",
        f'mkdir -p "{profile.logs.directory}"',
    ]
    if profile.environment.working_directory:
        body.append(f'cd "{profile.environment.working_directory}"')
    body.extend(
        [
            "",
            "# --- Cluster environment ---",
            *[f'module load "{name}"' for name in profile.environment.modules],
            *[
                f'export {key}="{value}"'
                for key, value in sorted(profile.environment.env.items())
                if value is not None
            ],
            *profile.environment.pre_commands,
            "",
            "# --- Preemption handling ---",
            'WORKER_PID=""',
            "STOP_REQUESTED=0",
            "forward_signal() {",
            '  echo "[presage] received termination signal; forwarding to worker"',
            "  STOP_REQUESTED=1",
            '  if [[ -n "${WORKER_PID}" ]]; then',
            '    kill -"' + profile.preemption.signal + '" "${WORKER_PID}" || true',
            '    wait "${WORKER_PID}" || true',
            "  fi",
            "}",
            f"trap forward_signal {profile.preemption.signal}",
            "",
            "# --- Bundle selection ---",
            "BUNDLE_MANIFEST=" + shell_quote(job.manifest_path),
            'TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"',
            f'STAGE="{job.stage}"',
            f'RESOURCE_CLASS="{job.resource_class}"',
            "",
            f"{profile.environment.presage_command} ordering run-bundle \\",
            f'  --root "{plan_root}" \\',
            '  --bundle-manifest "${BUNDLE_MANIFEST}" \\',
            '  --stage "${STAGE}" \\',
            '  --resource-class "${RESOURCE_CLASS}" \\',
            '  --task-index "${TASK_ID}" \\',
            f'  --results-root "{results_root}" \\',
            f'  --device "{device if gpu else "cpu"}" \\',
            "  --execute \\",
            f'  --telemetry-mode "{telemetry_mode}"'
            + (f' \\\n  --telemetry-dir "{telemetry_dir}"' if telemetry_dir else "")
            + " &",
            "WORKER_PID=$!",
            "set +e",
            'wait "${WORKER_PID}"',
            "WORKER_EXIT=$?",
            "set -e",
            "",
            *requeue_lines(profile),
            "",
            'exit "${WORKER_EXIT}"',
        ]
    )
    return "\n".join(body) + "\n"


def render_audit_script(
    *,
    profile: SlurmProfile,
    plan_root: Path,
    report_root: Path,
    results_root: Path,
    slurm_root: Path,
) -> str:
    """The terminal, CPU-only execution audit. It repairs NOTHING.

    It runs with `afterany`, so it runs whatever happened upstream, and it
    writes its report BEFORE it decides its own exit code: a nonzero exit
    must never be the reason a reviewer has no report to read.
    """
    header = sbatch_directives(
        profile=profile,
        job_name="v3-final-execution-audit",
        resource_class=AUDIT_RESOURCE_CLASS,
        stage=AUDIT_STAGE,
        n_tasks=1,
        wave=99,
    )
    return (
        "\n".join(
            [
                "#!/bin/bash",
                *header,
                "",
                "# FINAL EXECUTION AUDIT -- generated by `presage ordering",
                "# slurm-render`. Submitted with `afterany` on every job of the",
                "# last scheduled wave, so it runs whatever happened upstream.",
                "#",
                "# It REPAIRS NOTHING. It describes what the campaign actually",
                "# did -- what succeeded, what failed, what was blocked and why,",
                "# what was reused and what is still missing -- writes",
                f"# {EXECUTION_REPORT_JSON} and its Markdown companion, and only",
                "# then exits nonzero if the campaign is incomplete. Repair and",
                "# retry are a separate, human decision taken AFTER reading it.",
                "set -uo pipefail",
                "",
                f'mkdir -p "{profile.logs.directory}"',
                *(
                    [f'cd "{profile.environment.working_directory}"']
                    if profile.environment.working_directory
                    else []
                ),
                "",
                *[f'module load "{name}"' for name in profile.environment.modules],
                *[
                    f'export {key}="{value}"'
                    for key, value in sorted(profile.environment.env.items())
                    if value is not None
                ],
                *profile.environment.pre_commands,
                "",
                f"{profile.environment.presage_command} ordering execution-audit \\",
                f'  --root "{plan_root}" \\',
                f'  --results-root "{results_root}" \\',
                f'  --slurm-root "{slurm_root}" \\',
                f'  --output "{report_root}"',
                "AUDIT_EXIT=$?",
                f'echo "[presage] execution report written under {report_root}"',
                'exit "${AUDIT_EXIT}"',
            ]
        )
        + "\n"
    )


# --- Rendering --------------------------------------------------------------


def render(
    *,
    plan_root: Path,
    nodes: list[WorkflowNodeSpec],
    profile: SlurmProfile,
    output_root: Path,
    results_root: Path,
    device: str = "cuda",
    report_root: Path | None = None,
    reuse: dict[str, Any] | None = None,
    claim_id: str | None = None,
) -> dict[str, Any]:
    """Write every wave script, bundle manifest, the audit job and a plan.

    Submits nothing. `sbatch_invoked` is recorded false so a dry run can be
    proven to have been a dry run.

    REFUSES once the output root has been submitted. Queued array tasks
    read their bundle manifest from this directory at RUN time, so
    re-rendering after a real submission would silently change the
    workload of jobs already sitting in Slurm -- a task could wake up and
    execute a different set of nodes than the one it was queued for. This
    guard lives here, in the one function that writes those files, so a
    dry-run launch and a standalone `slurm-render` are covered by the same
    rule as a second `launch --submit`.

    REFUSES equally while another launch holds the output root's claim.
    That window -- claim taken, manifest not yet written -- is exactly
    when a live launcher is rendering what it is about to submit.
    `claim_id` is the internal ownership capability that `launch` passes
    to its OWN render; it is never a CLI flag and never a bypass.

    `results_root` is the ONE results tree: it is what the node disposition
    is computed against AND what every rendered script writes to. Letting
    the caller classify against one path while the jobs wrote to the
    profile's would silently schedule work that was already done, or skip
    work that was not.
    """
    # Every gate here is read-only and runs BEFORE the first mkdir: a
    # refused render must leave the output root exactly as it found it.
    assert_safe_output_root(output_root)
    _refuse_rendering_over_a_submitted_campaign(output_root)
    _refuse_rendering_under_a_foreign_claim(output_root, claim_id)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_root = output_root.resolve()
    reports = report_root or (results_root / "execution_report")

    disposition = classify_nodes(nodes=nodes, results_root=results_root)
    scheduled = set(disposition.scheduled)
    waves = plan_waves(nodes=nodes, scheduled=scheduled, profile=profile)
    by_id = {node.node_id: node for node in nodes}

    jobs: list[WaveJob] = []
    for wave in sorted(waves):
        for stage, bundles in sorted(waves[wave], key=lambda item: item[0]):
            by_class: dict[str, list[ExecutionBundle]] = {}
            for bundle in bundles:
                by_class.setdefault(bundle.resource_class, []).append(bundle)
            for resource_class, class_bundles in sorted(by_class.items()):
                slug = f"v3_wave{wave:02d}_{stage.lower()}_{resource_class}"
                manifest_name = f"bundles_{slug}.json"
                manifest_path = manifest_root / manifest_name
                node_ids = [n for b in class_bundles for n in b.node_ids]
                node_kinds = sorted({str(by_id[n].node_kind) for n in node_ids})
                manifest_path.write_text(
                    json.dumps(
                        {
                            "campaign_kind": V3_CAMPAIGN_KIND,
                            "wave": wave,
                            "stage": stage,
                            "resource_class": resource_class,
                            "node_kinds": node_kinds,
                            "n_array_tasks": len(class_bundles),
                            "note": (
                                "Bundling is execution policy only and never "
                                "spans a wave boundary. The WAVE index comes "
                                "from the real frozen DAG and determines the "
                                "Slurm dependency order."
                            ),
                            "bundles": [
                                {
                                    "task_index": index,
                                    "bundle_id": bundle.bundle_id,
                                    "node_ids": bundle.node_ids,
                                }
                                for index, bundle in enumerate(class_bundles)
                            ],
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
                job = WaveJob(
                    wave=wave,
                    stage=stage,
                    resource_class=resource_class,
                    bundles=class_bundles,
                    script_name=f"{slug}.sbatch",
                    manifest_name=manifest_name,
                    manifest_path=str(manifest_path),
                    node_kinds=node_kinds,
                )
                script = render_worker_script(
                    profile=profile,
                    plan_root=plan_root,
                    job=job,
                    device=device,
                    results_root=results_root,
                )
                _write_script(output_root / job.script_name, script)
                jobs.append(job)

    audit_script_name = "v3_final_execution_audit.sbatch"
    _write_script(
        output_root / audit_script_name,
        render_audit_script(
            profile=profile,
            plan_root=plan_root,
            report_root=reports,
            results_root=results_root,
            slurm_root=output_root,
        ),
    )

    summary: dict[str, Any] = {
        "campaign_kind": V3_CAMPAIGN_KIND,
        "profile_name": profile.profile_name,
        "plan_root": str(plan_root),
        "plan_manifest_sha256": store.manifest_sha256(plan_root),
        "output_root": str(output_root),
        "results_root": str(results_root),
        "report_root": str(reports),
        "n_nodes_total": len(nodes),
        "node_disposition": disposition.counts,
        "n_waves_scheduled": len({job.wave for job in jobs}),
        "scheduled_waves": sorted({job.wave for job in jobs}),
        "n_jobs": len(jobs),
        "n_array_tasks": sum(job.n_array_tasks for job in jobs),
        "n_nodes_bundled": sum(job.n_nodes for job in jobs),
        "dependency_type": "afterany",
        "stage_g_is_mandatory": True,
        "final_audit_script": audit_script_name,
        "final_audit_always_submitted": True,
        "final_audit_repairs": False,
        "jobs": [job.payload() for job in jobs],
        "nodes_by_wave": dict(sorted(Counter(job.wave for job in jobs).items())),
        "missing_profile_fields": profile.missing_required_fields(),
        "runtime_reuse": reuse
        or {
            "attempted": False,
            "note": "rendered without a reuse step (see `ordering launch`)",
        },
        "sbatch_invoked": False,
    }
    (output_root / RENDER_SUMMARY).write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    (output_root / SUBMISSION_PLAN).write_text(
        _submission_plan_text(jobs, audit_script_name, disposition)
    )
    return {
        **summary,
        "_jobs": jobs,
        "_audit_script": audit_script_name,
        "_disposition": disposition,
    }


def _write_script(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _submission_plan_text(
    jobs: list[WaveJob], audit_script: str, disposition: NodeDisposition
) -> str:
    """A human-readable description of what `launch --submit` will submit.

    This is deliberately NOT a script and deliberately emits no `sbatch`
    commands. There is exactly one supported submission route, and it is
    `presage ordering launch --submit`: it holds the exclusive launch claim,
    journals every job ID to `submission_manifest.json` before and during
    submission, and refuses to submit twice into the same output root. A
    copy-pastable shell equivalent would bypass all three protections, so
    this file describes the plan instead of offering a second way to run it.
    """
    lines = [
        "PRESAGE v3 ordering-landscape submission plan",
        "=============================================",
        "",
        "This file describes the submission that `presage ordering launch",
        "--submit` will perform. It is an inspection artifact, not a script:",
        "it is not a supported way to submit this campaign by hand.",
        "",
        "Real submission goes through exactly one command:",
        "",
        "    presage ordering launch --submit",
        "",
        "Only that command takes the exclusive launch claim, journals every",
        "job ID to submission_manifest.json before and during submission, and",
        "refuses to submit a second time into this output root. Submitting",
        "the .sbatch scripts by hand bypasses all three protections and can",
        "queue this campaign twice.",
        "",
        "Node disposition",
        "----------------",
        f"  reused from production_v2: {len(disposition.reused)}",
        f"  already complete:          {len(disposition.already_complete)}",
        f"  scheduled:                 {len(disposition.scheduled)}",
        "",
        "Wave plan",
        "---------",
        "Every dependency is `afterany`, deliberately: a wave starts even",
        "when part of the wave before it failed, and each node then decides",
        "for itself whether its own prerequisites permit execution.",
        "",
    ]
    previous: list[str] = []
    for wave in sorted({job.wave for job in jobs}):
        wave_jobs = [job for job in jobs if job.wave == wave]
        lines.append(
            f"wave {wave:02d}: {len(wave_jobs)} job(s), "
            f"{sum(j.n_array_tasks for j in wave_jobs)} array task(s), "
            f"{sum(j.n_nodes for j in wave_jobs)} node(s)"
        )
        depends = (
            "starts immediately" if not previous else "afterany: " + ", ".join(previous)
        )
        lines.append(f"  waits on: {depends}")
        for job in wave_jobs:
            lines.append(
                f"  {job.script_name}  "
                f"[{job.stage} / {job.resource_class}] "
                f"{job.n_array_tasks} array task(s), {job.n_nodes} node(s)"
            )
        previous = [job.script_name for job in wave_jobs]
        lines.append("")
    lines.extend(
        [
            "Final execution audit",
            "---------------------",
            f"  {audit_script}",
            "  waits on: "
            + ("afterany: " + ", ".join(previous) if previous else "nothing"),
            "It is ALWAYS submitted, it repairs nothing, it writes",
            "execution_report.json and execution_report.md, and only then",
            "exits nonzero if the campaign is incomplete.",
        ]
    )
    return "\n".join(lines) + "\n"


# --- Submission safety ------------------------------------------------------


@dataclass
class SafetyReport:
    checks: dict[str, bool] = field(default_factory=dict)
    refusals: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.refusals

    def require(self, name: str, passed: bool, reason: str) -> None:
        self.checks[name] = bool(passed)
        if not passed:
            self.refusals.append(f"{name}: {reason}")


def preflight(
    *,
    plan_root: Path,
    nodes: list[WorkflowNodeSpec],
    profile: SlurmProfile,
    profile_path: Path,
    output_root: Path,
    results_root: Path,
    scheduled: set[str] | None = None,
) -> SafetyReport:
    """Everything that must hold before a single `sbatch` is allowed.

    Submission is the one irreversible step in this layer, so every gate is
    checked here, together, and a failure names itself.

    `scheduled` is optional because `launch` runs these gates FIRST, before
    it prepares reuse or renders anything: a plan that fails its own audit
    should not get as far as linking results into a tree. The node-identity
    gate is added afterwards by `verify_accounting`, once the render has
    decided what is actually being scheduled.
    """
    from presage.ordering.audit import audit_ordering_plan

    report = SafetyReport()

    manifest = store.read_manifest(plan_root)
    report.require(
        "campaign_kind",
        manifest.get("campaign_kind") == V3_CAMPAIGN_KIND,
        f"plan declares campaign_kind={manifest.get('campaign_kind')!r}, not "
        f"{V3_CAMPAIGN_KIND!r}",
    )

    audit = audit_ordering_plan(plan_root)
    report.require(
        "plan_audit",
        audit.ok,
        f"the frozen plan audit reports {len(audit.errors)} error(s): "
        + "; ".join(f"{f.code}: {f.message}" for f in audit.errors[:5]),
    )

    recorded = manifest.get("output_sha256") or {}
    drifted = [
        name
        for name, digest in sorted(recorded.items())
        if not (plan_root / name).is_file() or sha256_file(plan_root / name) != digest
    ]
    report.require(
        "plan_output_hashes",
        not drifted,
        f"these plan files no longer match their recorded SHA256: {drifted}",
    )

    report.require(
        "descriptor_contract_frozen",
        (plan_root / store.CONTRACT_JSON).is_file(),
        "the frozen descriptor contract is missing from the plan",
    )
    report.require(
        "recipe_bridge_contract_frozen",
        (plan_root / store.RECIPE_BRIDGE_JSON).is_file(),
        "the frozen recipe-bridge contract is missing from the plan",
    )

    missing_fields = profile.missing_required_fields()
    report.require(
        "profile_complete",
        not missing_fields,
        f"the cluster profile still leaves {missing_fields} unset",
    )
    required_classes = sorted({n.resource_class for n in nodes if n.resource_class})
    absent = [
        c
        for c in [*required_classes, AUDIT_RESOURCE_CLASS]
        if c not in profile.resource_classes
    ]
    report.require(
        "profile_resource_classes",
        not absent,
        f"the cluster profile declares no resource_classes entry for {absent}",
    )

    for label, root in (("output_root", output_root), ("results_root", results_root)):
        try:
            assert_safe_output_root(root)
            report.require(f"safe_{label}", True, "")
        except Exception as exc:  # noqa: BLE001 - reported as a refusal
            report.require(f"safe_{label}", False, str(exc))

    if scheduled is not None:
        _require_exact_identities(report, nodes=nodes, scheduled=scheduled)

    _require_no_prior_submission(report, output_root=output_root)
    return report


def _refuse_rendering_over_a_submitted_campaign(output_root: Path) -> None:
    """Refuse to rewrite the rendered artifacts of a submitted campaign.

    A dry run leaves no submission manifest, so it never trips this; only
    an output root that has really been submitted into is frozen.
    """
    previous = prior_submission(output_root)
    if previous is None:
        return
    job_ids = [j for j in (previous.get("slurm_job_ids") or []) if j]
    raise SubmissionRefused(
        f"{output_root} has already been submitted "
        f"(state={str(previous.get('state', 'unknown'))!r}, {len(job_ids)} "
        "Slurm job id(s)), so its rendered scripts and bundle manifests are "
        "IMMUTABLE. Queued array tasks read those bundle manifests at run "
        "time: rewriting them would change the workload of jobs that are "
        "already in the queue. Render into a different --output directory, "
        "or cancel the recorded jobs and move this one aside deliberately."
    )


def execution_report_root(results_root: Path, report_root: Path | None) -> Path:
    """The one place the report root default is decided."""
    return report_root or (results_root / "execution_report")


def _require_no_v2_overlap(
    *,
    v2_results_root: Path | None,
    results_root: Path,
    output_root: Path,
    report_root: Path,
) -> None:
    """READ-ONLY: every writable root must lie outside the frozen v2 tree.

    Pure path resolution, so it can and must run before anything at all is
    created -- including the launch claim, which is itself a file written
    into `output_root`.
    """
    if v2_results_root is None:
        return
    from presage.ordering.runtime_reuse import RuntimeReuseError, assert_no_v2_overlap

    try:
        assert_no_v2_overlap(
            v2_results_root=v2_results_root,
            writable={
                "results_root": results_root,
                "output_root": output_root,
                "report_root": report_root,
            },
        )
    except RuntimeReuseError as exc:
        raise SubmissionRefused(str(exc)) from exc


def _refuse_rendering_under_a_foreign_claim(
    output_root: Path, claim_id: str | None
) -> None:
    """Only the launcher HOLDING the claim may rewrite the output root.

    The submission manifest freezes the directory from the first `sbatch`
    onwards, but a real launch starts preparing long before that: it
    verifies reuse, links results and renders every script and bundle
    manifest first. During that window another process running
    `slurm-render`, or `launch --no-submit`, would see no manifest and
    happily rewrite the very files the live launcher is about to submit.

    So an active claim freezes the directory too, for everyone except the
    holder of its `claim_id`. That identity is generated at acquisition,
    lives in the claim file and in the acquiring process, and is passed
    inward by `launch` alone -- it is deliberately not a CLI flag, because
    it is proof of ownership rather than permission to override.
    """
    existing = read_launch_claim(output_root)
    if existing is None:
        return
    if claim_id is not None and claim_id == existing.get("claim_id"):
        return
    raise SubmissionRefused(
        f"a launch currently holds the claim on {output_root} "
        f"({LAUNCH_CLAIM}: host={existing.get('hostname')}, "
        f"pid={existing.get('pid')}, claimed_at={existing.get('claimed_at')}), "
        "so its rendered scripts and bundle manifests are IMMUTABLE to every "
        "other process. That launch is preparing or submitting this campaign "
        "right now, and re-rendering underneath it would change the workload "
        "it is about to queue. Nothing was written. Render into a different "
        "--output directory, or wait for that launch to finish; if it died, "
        f"check `squeue` and remove {LAUNCH_CLAIM} deliberately."
    )


@dataclass(frozen=True)
class LaunchClaim:
    """An acquired claim, and the capability to render under it.

    `claim_id` is unguessable and exists only in the acquiring process and
    in the claim file. Holding it is what distinguishes the launcher that
    owns this output root from every other renderer, which is why it is
    never surfaced as a CLI flag: it is a capability, not an override.
    """

    path: Path
    claim_id: str

    def is_file(self) -> bool:
        return self.path.is_file()

    def read_text(self) -> str:
        return self.path.read_text()


def read_launch_claim(output_root: Path) -> dict[str, Any] | None:
    """The ACTIVE launch claim in this output root, if one is held."""
    path = output_root / LAUNCH_CLAIM
    if not path.is_file():
        return None
    try:
        payload: dict[str, Any] = json.loads(path.read_text())
    except (OSError, ValueError):  # pragma: no cover - a corrupt claim
        return {"claim_id": None, "state": "unreadable"}
    return payload


def acquire_launch_claim(
    output_root: Path, *, plan_root: Path, profile_path: Path
) -> LaunchClaim:
    """Take an EXCLUSIVE claim on this output root, atomically.

    The submission manifest is the DURABLE duplicate guard, but it only
    exists from just before the first `sbatch`. Between "no manifest yet"
    and "manifest written" two launchers could each look, each see
    nothing, and each submit the whole campaign -- 12,310 GPU nodes twice.
    `O_CREAT | O_EXCL` closes that window: the filesystem decides which
    process wins, and the loser never reaches any mutable preparation.

    This CREATES the output root and writes a file, so every read-only
    gate that could reject the claim's own location -- a forbidden output
    root, an output/results/report path inside the frozen production_v2
    tree, a prior submission -- must already have passed. See `launch`.

    A claim left behind by a launcher that DIED is deliberately not
    cleaned up automatically. Blocking the next launch and making a human
    check `squeue` is the safe failure; guessing that the previous attempt
    submitted nothing is not.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / LAUNCH_CLAIM
    claim_id = uuid.uuid4().hex
    payload = {
        "claim_id": claim_id,
        "purpose": "exclusive claim held while a real v3 launch prepares and submits",
        "state": "claimed",
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "claimed_at": datetime.now(UTC).isoformat(),
        "plan_manifest_sha256": store.manifest_sha256(plan_root),
        "profile_sha256": sha256_file(profile_path),
        "note": (
            "If this file is present and no launch is running, a previous "
            "launcher died. Check the recorded plan/profile and `squeue` "
            "before removing it: PRESAGE will not delete it for you."
        ),
    }
    try:
        handle = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        existing: dict[str, Any] = {}
        try:
            existing = json.loads(path.read_text())
        except (OSError, ValueError):  # pragma: no cover - unreadable claim
            pass
        submitted = prior_submission(output_root)
        raise SubmissionRefused(
            f"another launch already holds the claim on {output_root} "
            f"({path.name}: host={existing.get('hostname')}, "
            f"pid={existing.get('pid')}, claimed_at={existing.get('claimed_at')})."
            + (
                " A submission manifest is also present, so that launch "
                "reached the point of submitting."
                if submitted is not None
                else " No submission manifest exists yet, so that launch "
                "either is still preparing or died before submitting."
            )
            + " Nothing was submitted by this invocation. Check `squeue` and "
            "remove the claim deliberately if it is stale."
        ) from exc
    with os.fdopen(handle, "w") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    return LaunchClaim(path=path, claim_id=claim_id)


def release_launch_claim(output_root: Path) -> None:
    """Drop the transient claim. Only ever called when it is safe to."""
    path = output_root / LAUNCH_CLAIM
    try:
        path.unlink()
    except FileNotFoundError:  # pragma: no cover - already gone
        pass


def _finish_launch_claim(output_root: Path, *, started_journaling: bool) -> None:
    """Release the claim once something durable has taken over, or nothing has.

    Two safe cases: the submission manifest exists, so it is now the
    duplicate guard; or journaling never began, so this invocation
    submitted nothing and left nothing in flight. Anything else keeps the
    claim.
    """
    if (output_root / SUBMISSION_MANIFEST).is_file() or not started_journaling:
        release_launch_claim(output_root)


def prior_submission(output_root: Path) -> dict[str, Any] | None:
    """A previous REAL submission recorded in this output root, if any.

    A dry run never writes `submission_manifest.json`, so its presence is
    itself the record that `sbatch` was called here.
    """
    path = output_root / SUBMISSION_MANIFEST
    if not path.is_file():
        return None
    try:
        payload: dict[str, Any] = json.loads(path.read_text())
    except (OSError, ValueError):  # pragma: no cover - a corrupt manifest
        return {"state": "unreadable", "slurm_job_ids": []}
    return payload


def _require_no_prior_submission(report: SafetyReport, *, output_root: Path) -> None:
    """Refuse a SECOND real submission into the same output root.

    THERE IS NO RESUME. Matching plan and profile hashes used to be taken
    as permission to launch again, which meant that running the same
    command twice submitted the whole campaign twice -- 42 more array jobs
    against a campaign that was already running. Those duplicate jobs
    would race each other over the same results tree.

    So ANY manifest recording a real submission attempt refuses: complete,
    partial, or still submitting; and with one job ID or with all of them.
    `--force` has been removed from real submission semantics entirely
    rather than left as an override nobody should reach for. A future
    explicit `resume` command can reconcile a partial campaign against
    live Slurm state; faking that here would be worse than refusing.
    """
    previous = prior_submission(output_root)
    if previous is None:
        report.checks["no_prior_submission"] = True
        return
    job_ids = [j for j in (previous.get("slurm_job_ids") or []) if j]
    state = str(previous.get("state", "unknown"))
    report.require(
        "no_prior_submission",
        False,
        (
            f"{output_root / SUBMISSION_MANIFEST} already records a real "
            f"submission (state={state!r}, {len(job_ids)} Slurm job id(s)"
            + (f", first={job_ids[0]}" if job_ids else "")
            + "). Launching again would submit the whole campaign a SECOND "
            "time alongside the first. There is no resume command yet: check "
            "the recorded job ids with `squeue`/`sacct`, cancel them if the "
            "campaign is to be restarted, and move or delete that manifest "
            "deliberately. There is no flag that overrides this."
        ),
    )


def _require_exact_identities(
    report: SafetyReport, *, nodes: list[WorkflowNodeSpec], scheduled: set[str]
) -> None:
    known = {node.node_id for node in nodes}
    unknown = sorted(scheduled - known)
    report.require(
        "exact_node_identities",
        not unknown,
        f"{len(unknown)} scheduled node id(s) are not in the frozen plan",
    )


def verify_accounting(
    report: SafetyReport,
    *,
    nodes: list[WorkflowNodeSpec],
    disposition: NodeDisposition,
    scheduled: set[str],
) -> None:
    """Every frozen node must be accounted for EXACTLY ONCE before launch.

    Reused, already complete, or scheduled -- one bucket each, no node in
    two and no node in none. A launch that silently dropped a node would
    produce a campaign that looks finished while a hypothesis was never
    asked; one that double-counted would submit the same work twice.
    """
    _require_exact_identities(report, nodes=nodes, scheduled=scheduled)
    counted: Counter[str] = Counter()
    for bucket in (
        disposition.reused,
        disposition.already_complete,
        disposition.scheduled,
    ):
        counted.update(bucket)
    duplicated = sorted(n for n, c in counted.items() if c > 1)
    unaccounted = sorted({node.node_id for node in nodes} - set(counted))
    report.require(
        "every_node_accounted_for_exactly_once",
        not duplicated and not unaccounted and disposition.total() == len(nodes),
        f"{len(duplicated)} node(s) fall in more than one disposition bucket and "
        f"{len(unaccounted)} in none; the three buckets must partition the "
        f"frozen plan's {len(nodes)} nodes exactly",
    )


# --- Submission -------------------------------------------------------------


def _sbatch(
    *, script: Path, dependency: list[str], cwd: Path | None = None
) -> tuple[str, str]:
    """Submit one job with `--parsable`; returns (job id, raw stdout)."""
    command = ["sbatch", "--parsable"]
    if dependency:
        command.append(f"--dependency=afterany:{':'.join(dependency)}")
    command.append(str(script))
    completed = subprocess.run(  # noqa: S603 - fixed argv, no shell
        command,
        capture_output=True,
        text=True,
        check=False,
        cwd=str(cwd) if cwd else None,
    )
    if completed.returncode != 0:
        raise SubmissionRefused(
            f"sbatch failed for {script.name} (exit {completed.returncode}): "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    job_id = completed.stdout.strip().split(";")[0].strip()
    if not job_id:
        raise SubmissionRefused(
            f"sbatch returned no job id for {script.name}: {completed.stdout!r}"
        )
    return job_id, completed.stdout.strip()


def launch(
    *,
    plan_root: Path,
    nodes: list[WorkflowNodeSpec],
    profile: SlurmProfile,
    profile_path: Path,
    output_root: Path,
    results_root: Path,
    device: str = "cuda",
    report_root: Path | None = None,
    v2_results_root: Path | None = None,
    reuse_mode: str = "symlink",
    submit: bool = False,
) -> dict[str, Any]:
    """THE launch: everything from the plan audit to the last job ID.

    This is deliberately one call rather than a sequence the operator has
    to remember, in this order:

      1. audit the frozen plan;
      2. validate the profile, the output/results/report roots and the
         prior-submission guard -- all of it READ-ONLY;
      2b. for a real launch, take the exclusive launch claim, which is the
         first thing that writes anything;
      3. prepare and verify exact-identity production_v2 reuse, if a v2
         results root was supplied;
      4. classify every frozen node as reused / already complete /
         scheduled;
      5. render the full execution DAG;
      6. verify every frozen node is accounted for exactly once;
      7. write the pre-submission artifacts;
      8. submit every scheduled wave with `afterany`;
      9. submit the terminal execution audit with `afterany`;
     10. persist every returned job ID.

    `prepare-reuse` and `slurm-render` remain available for inspection but
    are NOT prerequisites: steps 3 and 5 happen here. Steps 1-2 run before
    step 2b on purpose, and they read without writing: the claim is a file
    inside `output_root`, so a plan that fails its own audit, a protected
    output root, an output/results/report path inside the frozen
    production_v2 tree or an already-submitted campaign must all be
    refused BEFORE anything -- the claim included -- is created. Step 2b
    then runs before step 3 so no reuse symlink, no rendered script and no
    `sbatch` can happen without the claim in hand.

    Omitting `v2_results_root` is not an error: those reuse candidates are
    simply scheduled as ordinary local work.

    A partial `sbatch` failure stops immediately and still writes the
    manifest describing exactly which jobs did get submitted -- a
    half-launched campaign that nobody can see is far worse than one that
    is recorded.
    """
    # --- 0: READ-ONLY validation, then the exclusive claim.
    #
    # NOTHING is created or written until every gate that could reject
    # this location has passed -- because the claim itself is a file
    # inside `output_root`. Writing it first would mean an operator who
    # pointed `--output` into the frozen production_v2 tree got a claim
    # written INTO v2 before PRESAGE noticed the path was forbidden.
    #
    # The order is: the frozen plan and the profile; the output and
    # results roots; the durable prior-submission guard (all of which
    # `preflight` covers, and all of which only read); then the v2
    # path-containment gate over every writable root, which is pure path
    # resolution. Only then may the claim be created.
    reports_to = execution_report_root(results_root, report_root)
    safety = preflight(
        plan_root=plan_root,
        nodes=nodes,
        profile=profile,
        profile_path=profile_path,
        output_root=output_root,
        results_root=results_root,
    )
    if submit and not safety.ok:
        raise SubmissionRefused(
            "refusing to submit the v3 campaign:\n  - " + "\n  - ".join(safety.refusals)
        )
    # Unconditional, dry run included: a render writes scripts and bundle
    # manifests, so an output root inside the frozen v2 tree would mutate
    # it even without `--submit`.
    _require_no_v2_overlap(
        v2_results_root=v2_results_root,
        results_root=results_root,
        output_root=output_root,
        report_root=reports_to,
    )

    claim: LaunchClaim | None = None
    if submit:
        # Before any mutable preparation, so two launchers racing the
        # window between "no submission manifest yet" and "manifest
        # written" cannot both proceed.
        claim = acquire_launch_claim(
            output_root, plan_root=plan_root, profile_path=profile_path
        )
    else:
        # A dry run takes no claim, so it must not race one: re-rendering
        # underneath a live launcher would change what that launcher is
        # about to queue.
        _refuse_rendering_under_a_foreign_claim(output_root, None)

    state = _LaunchState()
    try:
        result = _run_launch(
            plan_root=plan_root,
            nodes=nodes,
            profile=profile,
            profile_path=profile_path,
            output_root=output_root,
            results_root=results_root,
            device=device,
            report_root=report_root,
            reports_to=reports_to,
            v2_results_root=v2_results_root,
            reuse_mode=reuse_mode,
            submit=submit,
            safety=safety,
            claim=claim,
            state=state,
        )
    except Exception:
        # An ORDINARY failure: validation, an unusable reuse source, a
        # refused render, a partial submission. Whether the claim may go
        # depends only on whether something durable now exists.
        if submit:
            _finish_launch_claim(
                output_root, started_journaling=state.started_journaling
            )
        raise
    # A BaseException (KeyboardInterrupt, SystemExit) deliberately does NOT
    # release the claim: we no longer know what is in flight, and a claim
    # that blocks the next launch is the safe answer.
    if submit:
        _finish_launch_claim(output_root, started_journaling=state.started_journaling)
    return result


@dataclass
class _LaunchState:
    """Whether this launch got far enough to write a submission manifest."""

    started_journaling: bool = False


def _run_launch(
    *,
    plan_root: Path,
    nodes: list[WorkflowNodeSpec],
    profile: SlurmProfile,
    profile_path: Path,
    output_root: Path,
    results_root: Path,
    device: str,
    report_root: Path | None,
    reports_to: Path,
    v2_results_root: Path | None,
    reuse_mode: str,
    submit: bool,
    safety: SafetyReport,
    claim: LaunchClaim | None,
    state: _LaunchState,
) -> dict[str, Any]:
    """Steps 3-10: everything that WRITES.

    Steps 1 and 2 -- the frozen plan, the profile, the safe roots, the
    prior-submission guard and the v2 path-containment gate -- already ran
    in `launch`, read-only, before the claim was taken. `safety` is that
    report, carried forward so the render summary reports one set of
    checks and nothing is audited twice.
    """
    from presage.ordering.runtime_reuse import RuntimeReuseError

    # --- 3: exact-identity runtime reuse, idempotently.
    reuse_summary: dict[str, Any] = {
        "attempted": v2_results_root is not None,
        "v2_results_root": str(v2_results_root) if v2_results_root else None,
    }
    if v2_results_root is not None:
        from presage.ordering.runtime_reuse import prepare_reuse

        try:
            payload = prepare_reuse(
                plan_root=plan_root,
                results_root=results_root,
                v2_results_root=v2_results_root,
                mode=reuse_mode,
                # Every path this launch is about to write goes through the
                # same overlap gate, before anything is written at all.
                also_writable={
                    "output_root": output_root,
                    "report_root": reports_to,
                },
            )
        except RuntimeReuseError as exc:
            # The reuse SOURCE is untrustworthy. That is a refusal when
            # submitting, because the operator asked for it by name.
            safety.require("runtime_reuse_source", False, str(exc))
            if submit:
                raise SubmissionRefused(
                    f"refusing to submit the v3 campaign: runtime reuse was "
                    f"requested but could not be verified: {exc}"
                ) from exc
            payload = {}
        reuse_summary.update(
            {
                "n_planned_candidates": payload.get("n_planned_candidates"),
                "n_verified": payload.get("n_verified"),
                "n_locally_recomputed": payload.get("n_locally_recomputed"),
                "refusals_by_reason": payload.get("refusals_by_reason"),
                "v2_results_mutated": payload.get("v2_results_mutated", False),
                "reuse_mode": payload.get("reuse_mode", reuse_mode),
            }
        )
    else:
        reuse_summary["note"] = (
            "no v2 results root was supplied; every exact-reuse candidate is "
            "scheduled as ordinary local work"
        )

    # --- 4 + 5 + 7: classify, render, write the pre-submission artifacts.
    rendered = render(
        plan_root=plan_root,
        nodes=nodes,
        profile=profile,
        output_root=output_root,
        results_root=results_root,
        device=device,
        report_root=report_root,
        reuse=reuse_summary,
        # Proof that THIS process holds the claim. Every other renderer
        # sees the claim and refuses.
        claim_id=claim.claim_id if claim is not None else None,
    )
    jobs: list[WaveJob] = rendered.pop("_jobs")
    audit_script: str = rendered.pop("_audit_script")
    disposition: NodeDisposition = rendered.pop("_disposition")
    scheduled = {n for job in jobs for b in job.bundles for n in b.node_ids}

    # --- 6: nothing dropped, nothing counted twice.
    verify_accounting(safety, nodes=nodes, disposition=disposition, scheduled=scheduled)
    rendered["runtime_reuse"] = reuse_summary
    rendered["safety_checks"] = dict(sorted(safety.checks.items()))
    rendered["safety_refusals"] = list(safety.refusals)
    if not submit:
        rendered["sbatch_invoked"] = False
        return rendered
    if not safety.ok:
        raise SubmissionRefused(
            "refusing to submit the v3 campaign:\n  - " + "\n  - ".join(safety.refusals)
        )

    submitted: list[dict[str, Any]] = []
    previous: list[str] = []
    partial: str | None = None
    audit_job_id: str | None = None

    def journal(state: str, *, failure: str | None = None) -> dict[str, Any]:
        """Persist submission state ATOMICALLY, before and after each job.

        A launch that died between a successful `sbatch` and a final write
        used to lose the job IDs entirely: the jobs were queued, nothing on
        disk said so, and the next launch had no record to refuse against.
        So the manifest is written BEFORE the first submission and
        rewritten after EVERY one, each time through a temp file and
        `os.replace`, so a crash leaves a complete older manifest rather
        than a truncated one.
        """
        payload = _submission_manifest(
            plan_root=plan_root,
            profile=profile,
            profile_path=profile_path,
            output_root=output_root,
            results_root=results_root,
            rendered=rendered,
            submitted=submitted,
            audit_job_id=audit_job_id,
            partial_failure=failure,
            safety=safety,
            jobs=jobs,
            audit_script=audit_script,
            state=state,
        )
        _write_submission_manifest(output_root, payload)
        return payload

    # Written BEFORE the first sbatch: from this instant on, a crash still
    # leaves evidence that this output root attempted a real submission.
    state.started_journaling = True
    journal("submitting")
    try:
        for wave in sorted({job.wave for job in jobs}):
            wave_ids: list[str] = []
            for job in [j for j in jobs if j.wave == wave]:
                job_id, raw = _sbatch(
                    script=output_root / job.script_name, dependency=previous
                )
                wave_ids.append(job_id)
                submitted.append(
                    {
                        **job.payload(),
                        "slurm_job_id": job_id,
                        "dependency": (
                            f"afterany:{':'.join(previous)}" if previous else None
                        ),
                        "sbatch_output": raw,
                    }
                )
                journal("submitting")
            previous = wave_ids
        audit_job_id, audit_raw = _sbatch(
            script=output_root / audit_script, dependency=previous
        )
        submitted.append(
            {
                "wave": None,
                "stage": AUDIT_STAGE,
                "resource_class": AUDIT_RESOURCE_CLASS,
                "script": audit_script,
                "role": "final_execution_audit",
                "n_array_tasks": 1,
                "slurm_job_id": audit_job_id,
                "dependency": (f"afterany:{':'.join(previous)}" if previous else None),
                "sbatch_output": audit_raw,
            }
        )
        journal("submitting")
    except SubmissionRefused as exc:
        partial = str(exc)

    journal("partial" if partial else "submitted", failure=partial)
    if partial is not None:
        raise SubmissionRefused(
            f"{partial}\nPARTIAL SUBMISSION: {len(submitted)} job(s) were already "
            f"submitted and are recorded in {output_root / SUBMISSION_MANIFEST}. "
            "Nothing further was submitted. Cancel them or resume deliberately; "
            "PRESAGE will not guess."
        )
    rendered["sbatch_invoked"] = True
    rendered["submission_manifest"] = str(output_root / SUBMISSION_MANIFEST)
    rendered["final_audit_job_id"] = audit_job_id
    rendered["submitted_jobs"] = submitted
    return rendered


def _write_submission_manifest(output_root: Path, payload: dict[str, Any]) -> Path:
    """Atomic temp-file + `os.replace`, with an fsync of the data.

    The manifest is the only durable record that jobs were submitted, so a
    reader must never find it half-written and a crash must never leave it
    truncated.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / SUBMISSION_MANIFEST
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    try:
        directory = os.open(str(output_root), os.O_RDONLY)
    except OSError:  # pragma: no cover - not every filesystem allows this
        return path
    try:
        os.fsync(directory)
    except OSError:  # pragma: no cover - best effort
        pass
    finally:
        os.close(directory)
    return path


def _submission_manifest(
    *,
    plan_root: Path,
    profile: SlurmProfile,
    profile_path: Path,
    output_root: Path,
    results_root: Path,
    rendered: dict[str, Any],
    submitted: list[dict[str, Any]],
    audit_job_id: str | None,
    partial_failure: str | None,
    safety: SafetyReport,
    jobs: list[WaveJob],
    audit_script: str,
    state: str = "submitted",
) -> dict[str, Any]:
    import socket

    scripts = {
        job.script_name: sha256_file(output_root / job.script_name) for job in jobs
    }
    scripts[audit_script] = sha256_file(output_root / audit_script)
    return {
        "submission_schema_version": 1,
        "campaign_kind": V3_CAMPAIGN_KIND,
        # `submitting` is written BEFORE the first sbatch and rewritten
        # after each one; `submitted` or `partial` is the terminal state.
        # Any of them means a real submission was attempted here.
        "state": state,
        "submitted_at": datetime.now(UTC).isoformat(),
        "hostname": socket.gethostname(),
        "plan_root": str(plan_root),
        "plan_manifest_sha256": store.manifest_sha256(plan_root),
        "plan_output_sha256": (store.read_manifest(plan_root).get("output_sha256")),
        "profile_name": profile.profile_name,
        "profile_path": str(profile_path),
        "profile_sha256": sha256_file(profile_path),
        "output_root": str(output_root),
        "results_root": str(results_root),
        "dependency_type": "afterany",
        "stage_g_is_mandatory": True,
        "node_disposition": rendered["node_disposition"],
        "runtime_reuse": rendered.get("runtime_reuse"),
        "every_node_accounted_for_exactly_once": bool(
            safety.checks.get("every_node_accounted_for_exactly_once")
        ),
        "n_nodes_total": rendered["n_nodes_total"],
        "scheduled_waves": rendered["scheduled_waves"],
        "wave_structure": [
            {
                "wave": wave,
                "jobs": [j.payload() for j in jobs if j.wave == wave],
            }
            for wave in sorted({j.wave for j in jobs})
        ],
        "script_sha256": dict(sorted(scripts.items())),
        "jobs": submitted,
        "slurm_job_ids": [
            j["slurm_job_id"] for j in submitted if j.get("slurm_job_id")
        ],
        "final_audit_job_id": audit_job_id,
        "final_audit_script": audit_script,
        "final_audit_repairs": False,
        "safety_checks": dict(sorted(safety.checks.items())),
        "partial_submission_failure": partial_failure,
        "n_jobs_submitted": len(submitted),
        "complete": state == "submitted" and partial_failure is None,
    }
