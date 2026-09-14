"""Slurm profile model and batch-script renderer.

EXECUTION ONLY. Everything in this module -- partition, account, QoS, GPU
model, walltime, bundle size, module names, log paths, requeue policy --
is scheduling. None of it reaches a workflow node ID or a CalculationSpec
ID, and the campaign audit proves that by perturbation rather than
assertion.

DESIGN DECISIONS

Job arrays, one GPU worker per array task. Within a task, a small bundle of
compatible ordinary calculations runs SEQUENTIALLY so the ~1 GB UMA
checkpoint is loaded once and reused. PRESAGE never evaluates one predictor
from several threads and never shares a predictor between processes. MD and
NEB get one workflow per array element.

Staged submission, not one giant array. Downstream production structures
genuinely do not exist until upstream relaxations finish, so the stages are
separate submissions chained with ordinary `afterok` dependencies. The
chain is printed, never hidden.

Preemption-safe. `--signal=B:USR1@<N>` reaches the batch shell, which
forwards it to the worker; the worker checkpoints MD/NEB, exits cleanly and
leaves NO completion marker. With `--requeue`, Slurm restarts the script
from the top and the campaign resume logic skips completed nodes and
continues resumable workflows.

PRESAGE NEVER CALLS `sbatch`. Rendering produces scripts and a runbook; a
human submits.
"""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from presage.campaign.config import WandbConfig
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.resources import ExecutionBundle, bundle_nodes

SLURM_PROFILE_SCHEMA_VERSION = 1

# Stage order and a one-line description for the runbook.
STAGE_SEQUENCE: tuple[tuple[str, str], ...] = (
    ("A", "crystalline bulk OMat single points, relaxations, melt pre-relaxations"),
    ("B", "melt/quench MD, post-relaxation, production lattice + OC25 references"),
    ("C", "production root-surface materialization and OC25 root relaxation"),
    ("D", "dry derived (segregation, vacancy) materialization and relaxation"),
    ("E", "adsorbate / oxygen / explicit-water materialization and relaxation"),
    ("F", "descriptor extraction"),
    ("G", "gated dry-Volmer NEB (optional follow-up)"),
)


class ClusterSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    partition: str | None = None
    account: str | None = None
    qos: str | None = None
    constraint: str | None = None
    reservation: str | None = None
    gres: str = "gpu:1"
    extra_sbatch_lines: list[str] = []


class EnvironmentSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modules: list[str] = []
    pre_commands: list[str] = []
    env: dict[str, str | None] = {}
    working_directory: str | None = None
    presage_command: str = "uv run presage"


class ArraysSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_concurrent_tasks: int | None = None
    bundle_size: dict[str, int] = {}
    one_workflow_per_task: list[str] = []


class ResourceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu: bool
    cpus_per_task: int = Field(ge=1)
    memory: str
    walltime: str


class PreemptionSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requeue: bool = True
    signal: str = "USR1"
    signal_seconds_before_end: int = Field(ge=0, default=180)
    forward_signal_to_worker: bool = True


class LogsSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: str = "slurm_logs"
    stdout_pattern: str = "{stage}_{resource_class}_%A_%a.out"
    stderr_pattern: str = "{stage}_{resource_class}_%A_%a.err"


class RuntimeSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    results_root: str
    scratch_root: str | None = None


class ProfileTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wandb: WandbConfig


class SlurmProfile(BaseModel):
    """A cluster execution profile. Never scientific identity."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    profile_name: str
    cluster: ClusterSection
    environment: EnvironmentSection
    arrays: ArraysSection
    resource_classes: dict[str, ResourceRequest]
    preemption: PreemptionSection
    logs: LogsSection
    runtime: RuntimeSection
    telemetry: ProfileTelemetry | None = None

    def missing_required_fields(self) -> list[str]:
        """Cluster fields the example template leaves deliberately unset."""
        missing: list[str] = []
        if not self.cluster.partition:
            missing.append("cluster.partition")
        if self.cluster.account is None:
            missing.append('cluster.account (set to "" to omit --account)')
        return missing


def load_slurm_profile(path: Path) -> SlurmProfile:
    return SlurmProfile.model_validate(yaml.safe_load(path.read_text()))


def _sbatch_lines(
    *,
    profile: SlurmProfile,
    job_name: str,
    resource_class: str,
    stage: str,
    n_tasks: int,
) -> list[str]:
    request = profile.resource_classes.get(resource_class)
    if request is None:
        raise ValueError(
            f"Slurm profile has no resource_classes entry for {resource_class!r}"
        )
    cluster = profile.cluster
    logs = profile.logs
    array_spec = f"0-{n_tasks - 1}"
    if profile.arrays.max_concurrent_tasks:
        # Slurm's %N mechanism caps how many array tasks run at once.
        array_spec += f"%{profile.arrays.max_concurrent_tasks}"

    lines = [
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --array={array_spec}",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={request.cpus_per_task}",
        f"#SBATCH --mem={request.memory}",
        f"#SBATCH --time={request.walltime}",
    ]
    if cluster.partition:
        lines.append(f"#SBATCH --partition={cluster.partition}")
    if cluster.account:
        lines.append(f"#SBATCH --account={cluster.account}")
    if cluster.qos:
        lines.append(f"#SBATCH --qos={cluster.qos}")
    if cluster.constraint:
        lines.append(f"#SBATCH --constraint={cluster.constraint}")
    if cluster.reservation:
        lines.append(f"#SBATCH --reservation={cluster.reservation}")
    if request.gpu and cluster.gres:
        # One GPU per array task: one worker process, one predictor.
        lines.append(f"#SBATCH --gres={cluster.gres}")
    stdout = logs.stdout_pattern.format(stage=stage, resource_class=resource_class)
    stderr = logs.stderr_pattern.format(stage=stage, resource_class=resource_class)
    lines.append(f"#SBATCH --output={logs.directory}/{stdout}")
    lines.append(f"#SBATCH --error={logs.directory}/{stderr}")
    if profile.preemption.requeue:
        lines.append("#SBATCH --requeue")
    if profile.preemption.signal_seconds_before_end > 0:
        # B: sends the signal to the batch shell, which forwards it below.
        lines.append(
            f"#SBATCH --signal=B:{profile.preemption.signal}"
            f"@{profile.preemption.signal_seconds_before_end}"
        )
    lines.extend(cluster.extra_sbatch_lines)
    return lines


def render_stage_script(
    *,
    profile: SlurmProfile,
    campaign_root: Path,
    stage: str,
    resource_class: str,
    bundles: list[ExecutionBundle],
    bundle_manifest_relative: str,
) -> str:
    """Render one array script for one (stage, resource class)."""
    job_name = f"presage-{stage.lower()}-{resource_class}"
    header = _sbatch_lines(
        profile=profile,
        job_name=job_name,
        resource_class=resource_class,
        stage=stage,
        n_tasks=len(bundles),
    )

    env_exports = [
        f'export {key}="{value}"'
        for key, value in sorted(profile.environment.env.items())
        if value is not None
    ]
    modules = [f'module load "{name}"' for name in profile.environment.modules]
    pre_commands = list(profile.environment.pre_commands)

    telemetry_mode = profile.telemetry.wandb.mode if profile.telemetry else "disabled"
    telemetry_dir = profile.telemetry.wandb.directory if profile.telemetry else None

    body = [
        "#!/bin/bash",
        *header,
        "",
        "# Generated by `presage campaign slurm-render`. Do not edit by hand:",
        "# re-render after changing the cluster profile. Nothing in this file",
        "# affects scientific identity -- node IDs and calculation IDs are",
        "# unchanged by partition, GPU model, walltime or bundle size.",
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
            *modules,
            *env_exports,
            *pre_commands,
            "",
            "# --- Preemption handling ---",
            "# Slurm sends the signal to THIS shell (the B: prefix); forward it",
            "# to the worker so MD/NEB checkpoint and no completion marker is",
            "# left behind. Slurm then requeues and the campaign resumes.",
            'WORKER_PID=""',
            "forward_signal() {",
            '  echo "[presage] received termination signal; forwarding to worker"',
            '  if [[ -n "${WORKER_PID}" ]]; then',
            '    kill -"' + profile.preemption.signal + '" "${WORKER_PID}" || true',
            '    wait "${WORKER_PID}" || true',
            "  fi",
            "}",
            f"trap forward_signal {profile.preemption.signal}",
            "",
            "# --- Bundle selection ---",
            f'BUNDLE_MANIFEST="{bundle_manifest_relative}"',
            'TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"',
            f'STAGE="{stage}"',
            f'RESOURCE_CLASS="{resource_class}"',
            "",
            "# One array task == one GPU worker process == one UMA predictor,",
            "# reused sequentially across this bundle's nodes. No threads, no",
            "# concurrent inference, no predictor shared between processes.",
            f"{profile.environment.presage_command} campaign run-bundle \\",
            f'  --root "{campaign_root}" \\',
            '  --bundle-manifest "${BUNDLE_MANIFEST}" \\',
            '  --stage "${STAGE}" \\',
            '  --resource-class "${RESOURCE_CLASS}" \\',
            '  --task-index "${TASK_ID}" \\',
            f'  --results-root "{profile.runtime.results_root}" \\',
            f'  --telemetry-mode "{telemetry_mode}"'
            + (f' \\\n  --telemetry-dir "{telemetry_dir}"' if telemetry_dir else "")
            + " &",
            "WORKER_PID=$!",
            'wait "${WORKER_PID}"',
        ]
    )
    return "\n".join(body) + "\n"


def render_campaign(
    *,
    nodes: list[WorkflowNodeSpec],
    profile: SlurmProfile,
    campaign_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Render every stage script, the bundle manifests and the runbook.

    Returns a summary; writes nothing outside `output_root`. Never submits.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    one_per_task = frozenset(profile.arrays.one_workflow_per_task)

    stage_jobs: list[dict[str, Any]] = []
    all_bundles: list[ExecutionBundle] = []

    for stage, _description in STAGE_SEQUENCE:
        stage_nodes = [node for node in nodes if node.stage == stage]
        if not stage_nodes:
            continue
        bundles = bundle_nodes(
            stage_nodes,
            bundle_sizes=profile.arrays.bundle_size,
            one_workflow_per_task=one_per_task,
        )
        all_bundles.extend(bundles)
        by_class: dict[str, list[ExecutionBundle]] = {}
        for bundle in bundles:
            by_class.setdefault(bundle.resource_class, []).append(bundle)

        for resource_class, class_bundles in sorted(by_class.items()):
            manifest_name = f"bundles_stage_{stage.lower()}_{resource_class}.json"
            (output_root / manifest_name).write_text(
                json.dumps(
                    {
                        "stage": stage,
                        "resource_class": resource_class,
                        "n_array_tasks": len(class_bundles),
                        "note": (
                            "Bundling is execution policy only: changing it "
                            "cannot change a workflow node ID or any "
                            "scientific result."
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
            script_name = f"stage_{stage.lower()}_{resource_class}.sbatch"
            script = render_stage_script(
                profile=profile,
                campaign_root=campaign_root,
                stage=stage,
                resource_class=resource_class,
                bundles=class_bundles,
                bundle_manifest_relative=manifest_name,
            )
            script_path = output_root / script_name
            script_path.write_text(script)
            script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)
            stage_jobs.append(
                {
                    "stage": stage,
                    "resource_class": resource_class,
                    "script": script_name,
                    "bundle_manifest": manifest_name,
                    "n_array_tasks": len(class_bundles),
                    "n_nodes": sum(b.size for b in class_bundles),
                }
            )

    plan_text = _submission_plan(stage_jobs, profile)
    (output_root / "submission_plan.txt").write_text(plan_text)
    summary = {
        "profile_name": profile.profile_name,
        "campaign_root": str(campaign_root),
        "output_root": str(output_root),
        "n_scripts": len(stage_jobs),
        "n_bundles": len(all_bundles),
        "n_nodes_bundled": sum(b.size for b in all_bundles),
        "stage_jobs": stage_jobs,
        "missing_profile_fields": profile.missing_required_fields(),
        "sbatch_invoked": False,
    }
    (output_root / "render_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    return summary


def _submission_plan(stage_jobs: list[dict[str, Any]], profile: SlurmProfile) -> str:
    """A human runbook. PRESAGE never runs these commands itself."""
    lines = [
        "PRESAGE production campaign -- submission plan",
        "=============================================",
        "",
        f"profile: {profile.profile_name}",
        "",
        "PRESAGE does NOT submit anything. Review these scripts, then submit",
        "them yourself, stage by stage. Later stages genuinely depend on",
        "earlier RESULTS (a production slab cannot be built before its bulk",
        "cell has relaxed), so the dependency chain below is real, not",
        "cosmetic.",
        "",
    ]
    missing = profile.missing_required_fields()
    if missing:
        lines += [
            "!! THIS PROFILE IS INCOMPLETE. Fill in and re-render:",
            *[f"     {name}" for name in missing],
            "",
        ]

    by_stage: dict[str, list[dict[str, Any]]] = {}
    for job in stage_jobs:
        by_stage.setdefault(str(job["stage"]), []).append(job)

    previous_vars: list[str] = []
    for stage, description in STAGE_SEQUENCE:
        jobs = by_stage.get(stage)
        if not jobs:
            continue
        lines += [f"--- Stage {stage}: {description} ---", ""]
        current_vars: list[str] = []
        for index, job in enumerate(jobs):
            var = f"JOB_{stage}_{index}"
            dependency = (
                f" --dependency=afterok:${{{previous_vars[0]}}}"
                if previous_vars
                else ""
            )
            lines.append(f"{var}=$(sbatch --parsable{dependency} {job['script']})")
            lines.append(
                f"#   {job['n_array_tasks']} array task(s), "
                f"{job['n_nodes']} node(s), resource class "
                f"{job['resource_class']}"
            )
            current_vars.append(var)
        lines.append("")
        previous_vars = current_vars

    lines += [
        "Notes",
        "-----",
        "* Stage G (NEB) is a GATED follow-up. The campaign is complete and",
        "  descriptor extraction is valid without it.",
        "* Submit a stage only after the previous stage's results have been",
        "  inspected with `presage campaign status`.",
        "* After a preemption, re-submit the same script: completed nodes are",
        "  skipped and interrupted MD/NEB workflows resume from checkpoint.",
        "* `presage campaign retry-manifest` lists exactly which failed nodes",
        "  are eligible for an automatic retry, and which are terminal.",
        "",
    ]
    return "\n".join(lines)
