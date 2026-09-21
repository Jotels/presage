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

Preemption-safe, with an EXPLICIT requeue. `--signal=B:USR1@<N>` reaches the
batch shell, which forwards it to the worker; the worker checkpoints
MD/NEB, exits cleanly and leaves NO completion marker. `--requeue` alone
only makes a job *eligible* for Slurm to restart -- it does not guarantee a
worker that exits cleanly gets resubmitted. So the script itself, having
observed the actual termination signal (never merely a nonzero exit code,
which an ordinary completed run never produces), calls
`scontrol requeue <job[_task]>` after the worker has finished checkpointing.
When `preemption.requeue` is disabled the script does NOT call `scontrol
requeue`, and says so in its own output: presage never claims an automatic
resume it does not perform.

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
    # OPTIONAL per-resource-class partition override. Some clusters keep
    # CPU-only and GPU nodes in separate partitions, so a single global
    # `cluster.partition` cannot serve both the CPU materialization /
    # descriptor classes and the GPU UMA classes. `None` means "inherit
    # cluster.partition", which is what every existing profile does.
    # Scheduling only: it never reaches a node ID or a calculation ID.
    partition: str | None = None


class PreemptionSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # When true, `#SBATCH --requeue` is set AND the script explicitly calls
    # `scontrol requeue` on itself after the worker checkpoints and exits
    # for a genuine termination signal. When false, neither happens: the
    # worker still checkpoints safely, but the script says so and expects a
    # human (or retry tooling) to resubmit.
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


def sbatch_directives(
    *,
    profile: SlurmProfile,
    job_name: str,
    resource_class: str,
    stage: str,
    n_tasks: int,
    wave: int = 0,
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
    # A resource class may override the cluster-wide partition (CPU-only
    # classes on a CPU partition, GPU classes on a GPU partition). Unset
    # means inherit, so profiles without overrides render exactly as before.
    partition = (
        request.partition if request.partition is not None else cluster.partition
    )
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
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
    # `wave` is available to the pattern so two waves that share a stage and
    # a resource class (e.g. two CPU materialization waves in stage D) cannot
    # overwrite each other's logs.
    stdout = logs.stdout_pattern.format(
        stage=stage, resource_class=resource_class, wave=f"{wave:02d}"
    )
    stderr = logs.stderr_pattern.format(
        stage=stage, resource_class=resource_class, wave=f"{wave:02d}"
    )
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


def shell_quote(value: str) -> str:
    """Quote `value` as a double-quoted shell string literal.

    Paths reach the generated scripts from a cluster profile and from
    `output_root`, so they may legitimately contain spaces. Double quotes
    already handle those; the escapes below additionally neutralise the
    four characters bash still expands inside double quotes, so a manifest
    path can never turn into a command substitution or a variable
    expansion. Execution-only: quoting cannot reach a node ID.
    """
    escaped = value
    for char in ("\\", '"', "$", "`"):
        escaped = escaped.replace(char, "\\" + char)
    return f'"{escaped}"'


def render_stage_script(
    *,
    profile: SlurmProfile,
    campaign_root: Path,
    stage: str,
    resource_class: str,
    bundles: list[ExecutionBundle],
    bundle_manifest_path: str,
    wave: int = 0,
    gates_on_mandatory_wave: int | None = None,
) -> str:
    """Render one array script for one (wave, stage, resource class).

    `bundle_manifest_path` is written into the script verbatim and must NOT
    depend on the job's current working directory. `render_campaign` passes
    an absolute path derived from `output_root`, so the Slurm output
    directory can live outside the repository while
    `environment.working_directory` points at the repository root -- which
    is what the frozen manifest's repo-relative config and ensemble paths
    are resolved against at runtime.

    `gates_on_mandatory_wave` marks this as an OPTIONAL Stage-G follow-up
    script: it names the mandatory wave it depends on rather than a wave of
    its own, and the header comment says so instead of claiming this job is
    part of the sequential A-F chain.
    """
    is_stage_g = gates_on_mandatory_wave is not None
    if is_stage_g:
        job_name = f"presage-g-after-w{gates_on_mandatory_wave:02d}-{resource_class}"
    else:
        job_name = f"presage-w{wave:02d}-{stage.lower()}-{resource_class}"
    header = sbatch_directives(
        profile=profile,
        job_name=job_name,
        resource_class=resource_class,
        stage=stage,
        n_tasks=len(bundles),
        wave=gates_on_mandatory_wave if gates_on_mandatory_wave is not None else wave,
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
        *(
            [
                "# Stage G (OPTIONAL dry-Volmer NEB follow-up): depends only on",
                f"# mandatory wave {gates_on_mandatory_wave} (the wave that produced",
                "# both endpoint relaxations). Nothing in the mandatory A-F chain",
                "# depends on this job -- it may be skipped entirely (see",
                "# submission_plan.txt).",
            ]
            if is_stage_g
            else [
                f"# Execution wave {wave}, stage {stage}: submit only with an afterok",
                "# dependency on EVERY job of the preceding wave (see",
                "# submission_plan.txt).",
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
            *modules,
            *env_exports,
            *pre_commands,
            "",
            "# --- Preemption handling ---",
            "# Slurm sends the signal to THIS shell (the B: prefix); forward it",
            "# to the worker so MD/NEB checkpoint and no completion marker is",
            "# left behind. STOP_REQUESTED distinguishes a genuine preemption",
            "# from an ordinary completed run, which never sets it -- so the",
            "# requeue below can never fire for a job that simply finished.",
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
            "# Absolute, so this never depends on the directory the job",
            "# happens to start in: the working directory above is the",
            "# REPOSITORY ROOT (repo-relative frozen config / ensemble paths",
            "# must resolve there), while the manifest lives beside the",
            "# rendered scripts, which may be out of tree.",
            "BUNDLE_MANIFEST=" + shell_quote(bundle_manifest_path),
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
            "  --execute \\",
            f'  --telemetry-mode "{telemetry_mode}"'
            + (f' \\\n  --telemetry-dir "{telemetry_dir}"' if telemetry_dir else "")
            + " &",
            "WORKER_PID=$!",
            "# Disable errexit around the wait: we need this script's own exit",
            "# code, not bash's default fatal reaction to a nonzero one.",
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


def requeue_lines(profile: SlurmProfile) -> list[str]:
    """The explicit, honest requeue policy (see the module docstring).

    Fires ONLY when this script's own signal handler actually ran
    (STOP_REQUESTED=1) -- never for an ordinary completed job, which is the
    accidental-requeue-loop this deliberately avoids.
    """
    stop_check = 'if [ "${STOP_REQUESTED}" -eq 1 ]; then'
    if profile.preemption.requeue:
        return [
            "# --- Explicit requeue (preemption.requeue: true) ---",
            stop_check,
            '  echo "[presage] worker checkpointed and stopped for '
            'preemption; requeuing this task"',
            '  if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then',
            '    REQUEUE_TARGET="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_'
            '${SLURM_ARRAY_TASK_ID}"',
            "  else",
            '    REQUEUE_TARGET="${SLURM_JOB_ID}"',
            "  fi",
            '  if scontrol requeue "${REQUEUE_TARGET}"; then',
            "    WORKER_EXIT=0",
            "  else",
            '    echo "[presage] scontrol requeue failed for '
            '${REQUEUE_TARGET}; resubmit this task manually" >&2',
            "  fi",
            "fi",
        ]
    return [
        "# --- No automatic requeue (preemption.requeue: false) ---",
        stop_check,
        '  echo "[presage] worker checkpointed and stopped for '
        "preemption. This profile has preemption.requeue: false, so "
        "PRESAGE will NOT resubmit this task -- resubmit it yourself "
        'when ready."',
        "fi",
    ]


def execution_waves(nodes: list[WorkflowNodeSpec]) -> dict[str, int]:
    """Assign every node its longest-path depth in the DAG.

    THIS IS THE ORDERING THAT MATTERS. Coarse stage letters are a human
    label, not a dependency: inside Stage B a melt post-relaxation must
    follow its MD, and inside Stage D a vacancy carved out of a segregation
    variant must follow THAT variant's relaxation, not merely "stage C".
    Depth is computed from the real edges, so a node's wave is always
    strictly greater than every node it depends on, however the stages
    happen to be labelled.

    Wave N can then depend on wave N-1 as a barrier, and transitivity
    covers everything earlier. That over-serializes slightly -- a deliberate
    trade for never launching a job whose input does not exist yet.
    """
    by_id = {node.node_id: node for node in nodes}
    depth: dict[str, int] = {}

    def resolve(node_id: str, seen: frozenset[str]) -> int:
        if node_id in depth:
            return depth[node_id]
        if node_id in seen:  # pragma: no cover - the audit rejects cycles
            raise ValueError(f"dependency cycle through {node_id}")
        node = by_id[node_id]
        upstream = [u for u in node.upstream_node_ids if u in by_id]
        value = (
            0
            if not upstream
            else 1 + max(resolve(u, seen | {node_id}) for u in upstream)
        )
        depth[node_id] = value
        return value

    # Iterative outer loop with a bounded recursive resolve: the campaign
    # DAG is ~10 deep, far inside Python's recursion limit.
    for node_id in by_id:
        resolve(node_id, frozenset())
    return depth


def render_campaign(
    *,
    nodes: list[WorkflowNodeSpec],
    profile: SlurmProfile,
    campaign_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Render every wave script, the bundle manifests and the runbook.

    Jobs are grouped into topological EXECUTION WAVES derived from the real
    DAG, not from the coarse stage letter. Returns a summary; writes nothing
    outside `output_root`. Never submits.

    Stage G (the gated dry-Volmer NEB follow-up) is OPTIONAL and TERMINAL. It
    is excluded from the mandatory-wave computation entirely and rendered
    separately below, gated only on the mandatory wave that produced its two
    required endpoint relaxations. This guarantees the required invariant:
    no non-Stage-G job ever depends, directly or through a shared wave
    barrier, on a Stage-G job -- the mandatory A-F chain is submit-able and
    completable without submitting a single Stage-G job.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    # The generated scripts name their bundle manifest by ABSOLUTE path.
    # `environment.working_directory` is expected to be the REPOSITORY ROOT
    # (the frozen manifest records scientific inputs by repo-relative path,
    # and `resolve_runtime_configs` refuses to execute if they are not there),
    # while `output_root` may be an out-of-tree scratch directory. A manifest
    # named only by its basename would therefore be looked for in the wrong
    # place -- so it is anchored here, to output_root, and never to whatever
    # directory the job happens to run in.
    manifest_root = output_root.resolve()
    one_per_task = frozenset(profile.arrays.one_workflow_per_task)

    mandatory_nodes = [n for n in nodes if n.stage != "G"]
    stage_g_nodes = [n for n in nodes if n.stage == "G"]
    depth = execution_waves(mandatory_nodes)

    stage_jobs: list[dict[str, Any]] = []
    all_bundles: list[ExecutionBundle] = []

    grouped: dict[tuple[int, str], list[WorkflowNodeSpec]] = {}
    for node in mandatory_nodes:
        grouped.setdefault((depth[node.node_id], node.stage), []).append(node)

    for wave, stage in sorted(grouped):
        wave_nodes = grouped[(wave, stage)]
        bundles = bundle_nodes(
            wave_nodes,
            bundle_sizes=profile.arrays.bundle_size,
            one_workflow_per_task=one_per_task,
        )
        all_bundles.extend(bundles)
        by_class: dict[str, list[ExecutionBundle]] = {}
        for bundle in bundles:
            by_class.setdefault(bundle.resource_class, []).append(bundle)

        for resource_class, class_bundles in sorted(by_class.items()):
            slug = f"wave{wave:02d}_{stage.lower()}_{resource_class}"
            manifest_name = f"bundles_{slug}.json"
            node_kinds = sorted({n.node_kind for n in wave_nodes})
            manifest_path = manifest_root / manifest_name
            manifest_path.write_text(
                json.dumps(
                    {
                        "wave": wave,
                        "stage": stage,
                        "resource_class": resource_class,
                        "node_kinds": node_kinds,
                        "n_array_tasks": len(class_bundles),
                        "note": (
                            "Bundling is execution policy only: changing it "
                            "cannot change a workflow node ID or any "
                            "scientific result. The WAVE index, by contrast, "
                            "is derived from the real DAG and determines the "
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
            script_name = f"{slug}.sbatch"
            script = render_stage_script(
                profile=profile,
                campaign_root=campaign_root,
                stage=stage,
                resource_class=resource_class,
                bundles=class_bundles,
                bundle_manifest_path=str(manifest_path),
                wave=wave,
            )
            script_path = output_root / script_name
            script_path.write_text(script)
            script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)
            stage_jobs.append(
                {
                    "wave": wave,
                    "stage": stage,
                    "resource_class": resource_class,
                    "node_kinds": node_kinds,
                    "script": script_name,
                    "bundle_manifest": manifest_name,
                    "bundle_manifest_path": str(manifest_path),
                    "n_array_tasks": len(class_bundles),
                    "n_nodes": sum(b.size for b in class_bundles),
                }
            )

    # --- Stage G: rendered separately, gated on a mandatory wave only ------
    #
    # A Stage-G node's upstream is always the two dry-Volmer endpoint
    # relaxations, which are mandatory (Stage C/D/E) nodes. We gate each
    # Stage-G job conservatively on the LATEST mandatory wave among its
    # required upstream, rather than tracking individual node-level Slurm
    # job IDs across a bundle boundary -- simpler and still safe: it may
    # wait slightly longer than strictly necessary, never less.
    stage_g_jobs: list[dict[str, Any]] = []
    if stage_g_nodes:
        gate_wave: dict[str, int] = {}
        for node in stage_g_nodes:
            upstream_waves = [depth[u] for u in node.upstream_node_ids if u in depth]
            if not upstream_waves:
                raise ValueError(
                    f"Stage G node {node.node_id} has no mandatory upstream to "
                    "gate on; refusing to render an unconstrained NEB job"
                )
            gate_wave[node.node_id] = max(upstream_waves)

        g_grouped: dict[int, list[WorkflowNodeSpec]] = {}
        for node in stage_g_nodes:
            g_grouped.setdefault(gate_wave[node.node_id], []).append(node)

        for gate in sorted(g_grouped):
            gate_nodes = g_grouped[gate]
            bundles = bundle_nodes(
                gate_nodes,
                bundle_sizes=profile.arrays.bundle_size,
                one_workflow_per_task=one_per_task,
            )
            all_bundles.extend(bundles)
            g_by_class: dict[str, list[ExecutionBundle]] = {}
            for bundle in bundles:
                g_by_class.setdefault(bundle.resource_class, []).append(bundle)

            for resource_class, class_bundles in sorted(g_by_class.items()):
                slug = f"stageg_after_wave{gate:02d}_{resource_class}"
                manifest_name = f"bundles_{slug}.json"
                node_kinds = sorted({n.node_kind for n in gate_nodes})
                manifest_path = manifest_root / manifest_name
                manifest_path.write_text(
                    json.dumps(
                        {
                            "wave": None,
                            "stage": "G",
                            "gates_on_mandatory_wave": gate,
                            "resource_class": resource_class,
                            "node_kinds": node_kinds,
                            "n_array_tasks": len(class_bundles),
                            "note": (
                                "Stage G is an OPTIONAL, TERMINAL follow-up. "
                                "It depends only on the mandatory wave that "
                                "produced its two endpoint relaxations, and "
                                "nothing in the mandatory A-F chain ever "
                                "depends on it."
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
                script_name = f"{slug}.sbatch"
                script = render_stage_script(
                    profile=profile,
                    campaign_root=campaign_root,
                    stage="G",
                    resource_class=resource_class,
                    bundles=class_bundles,
                    bundle_manifest_path=str(manifest_path),
                    gates_on_mandatory_wave=gate,
                )
                script_path = output_root / script_name
                script_path.write_text(script)
                script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)
                stage_g_jobs.append(
                    {
                        "gates_on_mandatory_wave": gate,
                        "stage": "G",
                        "resource_class": resource_class,
                        "node_kinds": node_kinds,
                        "script": script_name,
                        "bundle_manifest": manifest_name,
                        "bundle_manifest_path": str(manifest_path),
                        "n_array_tasks": len(class_bundles),
                        "n_nodes": sum(b.size for b in class_bundles),
                    }
                )

    plan_text, vars_by_wave = _mandatory_submission_plan(stage_jobs, profile)
    plan_text += _stage_g_submission_plan(stage_g_jobs, vars_by_wave)
    (output_root / "submission_plan.txt").write_text(plan_text)
    summary = {
        "profile_name": profile.profile_name,
        "campaign_root": str(campaign_root),
        "output_root": str(output_root),
        "n_scripts": len(stage_jobs) + len(stage_g_jobs),
        "n_waves": len({job["wave"] for job in stage_jobs}),
        "n_bundles": len(all_bundles),
        "n_nodes_bundled": sum(b.size for b in all_bundles),
        "stage_jobs": stage_jobs,
        "stage_g_jobs": stage_g_jobs,
        "missing_profile_fields": profile.missing_required_fields(),
        "sbatch_invoked": False,
    }
    (output_root / "render_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    return summary


def _mandatory_submission_plan(
    stage_jobs: list[dict[str, Any]], profile: SlurmProfile
) -> tuple[str, dict[int, list[str]]]:
    """A human runbook with the REAL dependency waves for the MANDATORY A-F
    campaign only.

    Each wave depends with `afterok` on EVERY job of the preceding wave --
    colon-separated, never just the first. Depending on one job of a
    multi-job barrier is exactly the bug this replaced: it would launch a
    relaxation whose materialization had not finished.

    Stage G is deliberately absent from `stage_jobs` here (see
    `render_campaign`): this chain is complete and self-contained through
    Stage F without it. Returns the runbook text and, per wave, the Slurm
    job-ID variable names it defined -- so the separate Stage-G section can
    gate on a specific mandatory wave without being woven into this chain.
    """
    stage_descriptions = dict(STAGE_SEQUENCE)
    lines = [
        "PRESAGE production campaign -- submission plan",
        "=============================================",
        "",
        f"profile: {profile.profile_name}",
        "",
        "PRESAGE does NOT submit anything. Review these scripts, then submit",
        "them yourself, wave by wave.",
        "",
        "Slurm must be able to OPEN each job's --output/--error file before",
        "its script body runs, so the log directory is created here, before",
        "any `sbatch` call below -- `mkdir -p` inside a script body is too",
        "late for that script's own log files.",
        "",
        f'mkdir -p "{profile.logs.directory}"',
        "",
        "WAVES, NOT STAGES. Jobs are grouped into topological waves derived",
        "from the real workflow DAG. A stage letter is a human label; a wave",
        "is a dependency barrier. Wave N is submitted with",
        "",
        "    --dependency=afterok:${JOB_A}:${JOB_B}:...",
        "",
        "naming EVERY job of wave N-1, so nothing can start before all of its",
        "inputs actually exist. Melt post-relaxation cannot precede its MD; a",
        "surface relaxation cannot precede its materialization; a vacancy cut",
        "from a segregation variant cannot precede that variant's relaxation.",
        "",
        "This chain covers Stages A-F ONLY and is COMPLETE and",
        "SELF-CONTAINED without Stage G: no command below references a",
        "Stage-G job. Stage G (the optional dry-Volmer NEB follow-up) is",
        "rendered in its own section further down.",
        "",
    ]
    missing = profile.missing_required_fields()
    if missing:
        lines += [
            "!! THIS PROFILE IS INCOMPLETE. Fill in and re-render:",
            *[f"     {name}" for name in missing],
            "",
        ]

    by_wave: dict[int, list[dict[str, Any]]] = {}
    for job in stage_jobs:
        by_wave.setdefault(int(job["wave"]), []).append(job)

    previous_vars: list[str] = []
    vars_by_wave: dict[int, list[str]] = {}
    for wave in sorted(by_wave):
        jobs = by_wave[wave]
        stages = sorted({str(job["stage"]) for job in jobs})
        kinds = sorted({k for job in jobs for k in job.get("node_kinds", [])})
        summary = ", ".join(stage_descriptions.get(s, s) for s in stages)
        lines += [
            f"--- Wave {wave} (stage {'/'.join(stages)}): {summary} ---",
            f"#   node kinds: {', '.join(kinds)}",
            "",
        ]
        dependency = ""
        if previous_vars:
            joined = ":".join(f"${{{var}}}" for var in previous_vars)
            dependency = f" --dependency=afterok:{joined}"
        current_vars: list[str] = []
        for index, job in enumerate(jobs):
            var = f"W{wave:02d}_{index}"
            lines.append(f"{var}=$(sbatch --parsable{dependency} {job['script']})")
            lines.append(
                f"#   {job['n_array_tasks']} array task(s), "
                f"{job['n_nodes']} node(s), resource class "
                f"{job['resource_class']}"
            )
            current_vars.append(var)
        lines.append("")
        vars_by_wave[wave] = current_vars
        previous_vars = current_vars

    lines += [
        "Notes",
        "-----",
        "* This A-F chain is complete on its own: descriptor extraction",
        "  (Stage F) does not read anything Stage G produces.",
        "* Inspect a wave's results with `presage campaign status` before",
        "  relying on the next one; `afterok` already refuses to start a wave",
        "  whose predecessor failed outright.",
        "* After a preemption, re-submit the same script: completed nodes are",
        "  skipped and interrupted MD/NEB workflows resume from checkpoint.",
        "* `presage campaign retry-manifest` lists exactly which failed nodes",
        "  are eligible for an automatic retry, and which are terminal.",
        "",
    ]
    return "\n".join(lines), vars_by_wave


def _stage_g_submission_plan(
    stage_g_jobs: list[dict[str, Any]], vars_by_wave: dict[int, list[str]]
) -> str:
    """The OPTIONAL, TERMINAL Stage-G (dry-Volmer NEB) follow-up section.

    Every Stage-G job depends only on the specific mandatory wave that
    produced its two required endpoint relaxations -- never on another
    Stage-G job, and never referenced by anything above. Omitting every
    command in this section leaves the mandatory A-F chain untouched.
    """
    lines = [
        "",
        "Stage G -- optional dry-Volmer NEB follow-up",
        "==============================================",
        "",
        "Stage G is a TERMINAL, OPTIONAL follow-up. NOTHING above this",
        "section depends on it, and no command below references another",
        "Stage-G job -- only mandatory job variables already defined above.",
        "You may submit some, all, or none of the jobs below; the mandatory",
        "campaign and its descriptors are already complete without them.",
        "",
    ]
    if not stage_g_jobs:
        lines += ["(this campaign has no Stage G / NEB nodes)", ""]
        return "\n".join(lines)

    by_gate: dict[int, list[dict[str, Any]]] = {}
    for job in stage_g_jobs:
        by_gate.setdefault(int(job["gates_on_mandatory_wave"]), []).append(job)

    for gate in sorted(by_gate):
        jobs = by_gate[gate]
        deps = vars_by_wave.get(gate, [])
        dependency = ""
        if deps:
            joined = ":".join(f"${{{var}}}" for var in deps)
            dependency = f" --dependency=afterok:{joined}"
        kinds = sorted({k for job in jobs for k in job.get("node_kinds", [])})
        lines += [
            f"--- Stage G jobs gated on mandatory wave {gate} ---",
            f"#   node kinds: {', '.join(kinds)}",
            f"#   requires: both dry-Volmer endpoint relaxations (wave {gate})",
            "",
        ]
        for index, job in enumerate(jobs):
            var = f"G{gate:02d}_{index}"
            lines.append(f"{var}=$(sbatch --parsable{dependency} {job['script']})")
            lines.append(
                f"#   {job['n_array_tasks']} array task(s), "
                f"{job['n_nodes']} node(s), resource class "
                f"{job['resource_class']}"
            )
        lines.append("")

    lines += [
        "Every Stage-G job above may be omitted without editing any other",
        "command in this file: nothing depends on a Stage-G job variable.",
        "",
    ]
    return "\n".join(lines)
