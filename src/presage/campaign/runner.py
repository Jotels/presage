"""The GPU worker: executes one bundle of campaign nodes, sequentially.

ONE ARRAY TASK -> ONE PROCESS -> ONE PREDICTOR. A bundle's nodes run
strictly one after another inside a single process so the ~1 GB UMA
checkpoint is loaded once and reused. PRESAGE never evaluates one predictor
from multiple threads, never shares a predictor between processes, and
never enables turbo/TF32.

RESUME SEMANTICS. A node with a `node_result.json` completion marker is
skipped unless `force` is set. MD and NEB resume from their own
checkpoints. Ordinary single-point/relaxation calculations restart from
their ORIGINAL INPUT structure -- PRESAGE deliberately does NOT claim
optimizer step-level resume, because implementing exact ASE optimizer
state restoration would complicate the PR2 contract for little gain. That
limitation is documented rather than papered over.

SIGNAL HANDLING. On SIGUSR1 (sent by Slurm shortly before the walltime
kill, forwarded by the batch script) the worker sets a stop flag. MD and
NEB checkpoint and exit; an ordinary relaxation checks the same flag after
every optimizer step (a single point checks it before and after its one
model evaluation) and raises `CalculationInterrupted` instead of running
to convergence/max_steps -- so a long relaxation near walltime no longer
blocks the worker from reaching `scontrol requeue` in time. In every case
the current node is recorded as interrupted with NO completion marker, so
a requeued job resumes it correctly (from a checkpoint for MD/NEB, from
the original input for an ordinary calculation).

TELEMETRY is best-effort and non-authoritative: a W&B failure can never
change a node's state, its retry classification, or any ID.
"""

from __future__ import annotations

import json
import os
import signal
import socket
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any

from ase import Atoms
from ase.calculators.calculator import Calculator

from presage.calc.engine import CalculationInterrupted, run_calculation
from presage.calc.io import write_calculation_outputs
from presage.calc.spec import CalculationSpec
from presage.campaign import md as md_module
from presage.campaign import neb as neb_module
from presage.campaign.config import ProductionCampaignConfig, WandbConfig
from presage.campaign.environment import environment_manifest
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.status import (
    NodeResult,
    has_completed_node,
    node_dir,
    read_node_result,
    write_node_result,
)
from presage.campaign.telemetry import TelemetryRun, node_telemetry_payload
from presage.campaign.workflows import (
    melt_quench_spec_from_config,
    neb_spec_from_config,
)
from presage.structures.model import (
    PortableStructure,
    portable_from_ase,
    portable_to_ase,
)

STRUCTURES_DIRNAME = "structures"


class StopRequested:
    """A cooperative stop flag set by the termination signal handler."""

    def __init__(self) -> None:
        self._requested = False

    def request(self) -> None:
        self._requested = True

    def __call__(self) -> bool:
        return self._requested

    @property
    def requested(self) -> bool:
        return self._requested


def install_signal_handlers(stop: StopRequested) -> None:
    """Translate SIGUSR1/SIGTERM into a cooperative stop.

    Never kills the process outright: MD and NEB must be given the chance
    to checkpoint, and a half-written completion marker is worse than none.
    """

    def handler(signum: int, frame: FrameType | None) -> None:
        del frame
        stop.request()

    for signal_name in ("SIGUSR1", "SIGTERM"):
        sig = getattr(signal, signal_name, None)
        if sig is not None:
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):  # pragma: no cover - non-main thread
                pass


@dataclass
class ExecutionContext:
    """Everything a worker needs that is NOT scientific identity."""

    results_root: Path
    config: ProductionCampaignConfig
    surface_config: Any = None
    # Stage-A inputs are PR3 structures that already exist on disk; every
    # other input is produced by an upstream node.
    bulk_root: Path | None = None
    bundle_id: str | None = None
    resource_class: str | None = None
    slurm_job_id: str | None = None
    slurm_array_task_id: str | None = None
    requested_device: str = "cpu"
    resolved_device: str = "cpu"
    force: bool = False
    stop: StopRequested = field(default_factory=StopRequested)
    telemetry: TelemetryRun | None = None
    campaign_manifest_sha256: str | None = None
    git_commit: str | None = None
    # Captured ONCE at worker startup (Python patch, torch, CUDA runtime,
    # CUDA availability, GPU model) and reused for every node, rather than
    # re-probing the hardware per node. Pure execution provenance: none of
    # it enters a workflow node ID or a CalculationSpec ID.
    environment: dict[str, Any] | None = None

    def environment_provenance(self) -> dict[str, Any]:
        """The worker's captured environment manifest, captured on demand."""
        if self.environment is None:
            self.environment = environment_manifest()
        return self.environment

    @classmethod
    def from_environment(
        cls, *, results_root: Path, config: ProductionCampaignConfig, **kwargs: Any
    ) -> ExecutionContext:
        return cls(
            results_root=results_root,
            config=config,
            slurm_job_id=os.environ.get("SLURM_ARRAY_JOB_ID")
            or os.environ.get("SLURM_JOB_ID"),
            slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
            **kwargs,
        )


def structures_dir(results_root: Path, node_id: str) -> Path:
    return node_dir(results_root, node_id) / STRUCTURES_DIRNAME


def write_produced_structure(
    results_root: Path, node_id: str, atoms: Atoms
) -> PortableStructure:
    """Persist one produced production structure under its own node."""
    portable = portable_from_ase(atoms)
    directory = structures_dir(results_root, node_id)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{portable.structure_id}.json").write_text(portable.model_dump_json())
    return portable


def read_produced_structure(
    results_root: Path, node_id: str, structure_id: str
) -> Atoms:
    path = structures_dir(results_root, node_id) / f"{structure_id}.json"
    portable = PortableStructure.model_validate_json(path.read_text())
    return portable_to_ase(portable)


def _structure_labels(result: NodeResult) -> dict[str, str]:
    if not result.diagnostics_json:
        return {}
    payload = json.loads(result.diagnostics_json)
    labels = payload.get("structure_labels") or {}
    return {str(k): str(v) for k, v in labels.items()}


class UpstreamUnavailable(RuntimeError):
    """Raised when a node's upstream input is not (yet) available."""


def resolve_node_input(
    *, node: WorkflowNodeSpec, results_root: Path, bulk_root: Path | None = None
) -> tuple[Atoms, str]:
    """Find the production input structure this node must consume.

    Stage-A nodes name an existing PR3 structure directly. Everything else
    reads the output of an upstream node, selected by HYPOTHESIS KEY rather
    than by position, so a joint materialization (a Volmer pair, a solvent
    packing) hands each downstream relaxation exactly its own member.
    """
    if node.input_structure_known_at_plan_time and node.resolved_structure_id:
        static_id = node.resolved_structure_id
        if bulk_root is None:
            raise UpstreamUnavailable(
                f"{node.hypothesis_key} reads the PR3 structure {static_id}, "
                "but the worker was given no bulk ensemble root"
            )
        path = bulk_root / "structures" / f"{static_id}.json"
        if not path.is_file():
            raise UpstreamUnavailable(f"PR3 structure {static_id} not found at {path}")
        portable = PortableStructure.model_validate_json(path.read_text())
        return portable_to_ase(portable), static_id

    for upstream_id in node.upstream_node_ids:
        upstream = read_node_result(results_root, upstream_id)
        if upstream is None or upstream.state != "success":
            continue
        labels = _structure_labels(upstream)
        wanted_key = node.hypothesis_key.rsplit("/", 1)[0]
        structure_id: str | None = labels.get(wanted_key)
        if structure_id is None and len(upstream.produced_structure_ids) == 1:
            structure_id = upstream.produced_structure_ids[0]
        if structure_id is None:
            continue
        return (
            read_produced_structure(results_root, upstream_id, structure_id),
            structure_id,
        )
    raise UpstreamUnavailable(
        f"no successful upstream node provides an input structure for "
        f"{node.hypothesis_key}"
    )


def _relax_protocol(node: WorkflowNodeSpec, config: ProductionCampaignConfig) -> Any:
    mapping = {
        "bulk_relax": config.relaxation.bulk_relax,
        "melt_pre_relax": config.relaxation.melt_pre_relax,
        "melt_post_relax": config.relaxation.melt_post_relax,
        "surface_root_relax": config.relaxation.surface_relax,
        "surface_derived_relax": config.relaxation.surface_relax,
        "interface_relax": config.relaxation.surface_relax,
    }
    return mapping.get(node.node_kind)


def build_calculation_spec(
    *, node: WorkflowNodeSpec, structure_id: str, config: ProductionCampaignConfig
) -> CalculationSpec:
    """An ordinary PR2 CalculationSpec, formed once the input exists."""
    protocol = _relax_protocol(node, config)
    if protocol is None:
        return CalculationSpec(
            structure_id=structure_id,
            checkpoint=config.uma.checkpoint,
            task_name=str(node.task_name),
            calculation_mode="single_point",
            inference_settings=config.uma.inference_settings,
        )
    return CalculationSpec(
        structure_id=structure_id,
        checkpoint=config.uma.checkpoint,
        task_name=str(node.task_name),
        calculation_mode=protocol.calculation_mode,
        inference_settings=config.uma.inference_settings,
        optimizer=protocol.optimizer,
        fmax_eV_per_A=protocol.fmax_eV_per_A,
        max_steps=protocol.max_steps,
    )


def _base_result(node: WorkflowNodeSpec, context: ExecutionContext) -> NodeResult:
    previous = read_node_result(context.results_root, node.node_id)
    return NodeResult(
        node_id=node.node_id,
        hypothesis_key=node.hypothesis_key,
        stage=node.stage,
        node_kind=node.node_kind,
        workflow_kind=node.workflow_kind,
        state="running",
        attempt=(previous.attempt + 1) if previous is not None else 1,
        bundle_id=context.bundle_id,
        resource_class=node.resource_class or context.resource_class,
        slurm_job_id=context.slurm_job_id,
        slurm_array_task_id=context.slurm_array_task_id,
        hostname=_hostname(),
        started_at=datetime.now(UTC),
    )


def _hostname() -> str | None:
    try:
        return socket.gethostname()
    except OSError:  # pragma: no cover
        return None


def _finish(
    result: NodeResult, context: ExecutionContext, node: WorkflowNodeSpec
) -> NodeResult:
    result.completed_at = datetime.now(UTC)
    if result.started_at is not None:
        result.wall_time_s = (result.completed_at - result.started_at).total_seconds()
    provenance = context.environment_provenance()
    result.environment_json = json.dumps(provenance, sort_keys=True)
    if context.telemetry is not None:
        context.telemetry.log(
            node_telemetry_payload(
                campaign_name=context.config.campaign_name,
                manifest_sha256=context.campaign_manifest_sha256,
                git_commit=context.git_commit or provenance.get("git_commit_sha"),
                node=node,
                status=result.state,
                # The node's own `resolved_calculation_id` is null for every
                # dynamic node; the ACTUAL id is the one this run produced.
                resolved_calculation_id=result.resolved_calculation_id,
                execution={
                    "slurm_job_id": result.slurm_job_id,
                    "slurm_array_task_id": result.slurm_array_task_id,
                    "bundle_id": result.bundle_id,
                    "resource_class": result.resource_class,
                    "hostname": result.hostname,
                    "wall_time_s": result.wall_time_s,
                    "python_version": provenance.get("python_version"),
                    "torch_version": provenance.get("torch_version"),
                    "cuda_available": provenance.get("cuda_available"),
                    "cuda_runtime_version": provenance.get("cuda_runtime_version"),
                    "gpu_name": provenance.get("gpu_name"),
                },
                metrics={
                    "energy_eV": result.energy_eV,
                    "max_force_eV_per_A": result.max_force_eV_per_A,
                    "converged": result.converged,
                    "optimizer_steps": result.optimizer_steps,
                },
            )
        )
        result.telemetry_status = (
            "logged" if context.telemetry.active else "unavailable"
        )
    write_node_result(context.results_root, result)
    return result


def run_calculation_node(
    *,
    node: WorkflowNodeSpec,
    atoms: Atoms,
    structure_id: str,
    calculator: Calculator,
    context: ExecutionContext,
) -> NodeResult:
    """Execute an ordinary single-point / relaxation node via PR2."""
    result = _base_result(node, context)
    spec = build_calculation_spec(
        node=node, structure_id=structure_id, config=context.config
    )
    result.resolved_structure_id = structure_id
    result.resolved_calculation_id = spec.calculation_id

    try:
        outcome = run_calculation(
            atoms=atoms,
            spec=spec,
            calculator=calculator,
            requested_device=context.requested_device,
            resolved_device=context.resolved_device,
            should_stop=context.stop,
        )
    except CalculationInterrupted as exc:
        # No optimizer state is preserved. No completion marker is written
        # here either: the next run of this node restarts from the SAME
        # original input structure, exactly as an ordinary relaxation
        # between calculations has always restarted after a preemption --
        # this just makes that restart reachable mid-run too.
        result.state = "running"
        result.failure_class = "signal_interrupt"
        result.failure_reason = str(exc)
        result.completed_at = datetime.now(UTC)
        return result

    calculation_root = node_dir(context.results_root, node.node_id) / "calculation"
    write_calculation_outputs(
        output_root=calculation_root,
        spec=spec,
        input_atoms_structure=portable_from_ase(atoms),
        outcome=outcome,
        force=True,
    )

    calc_result = outcome.result
    result.energy_eV = calc_result.energy_eV
    result.max_force_eV_per_A = calc_result.max_force_eV_per_A
    result.converged = calc_result.converged
    result.optimizer_steps = calc_result.optimizer_steps

    if calc_result.status == "success":
        final = outcome.final_atoms if outcome.final_atoms is not None else atoms
        portable = write_produced_structure(context.results_root, node.node_id, final)
        result.produced_structure_ids = [portable.structure_id]
        result.state = "success"
        result.diagnostics_json = json.dumps(
            {
                "structure_labels": {
                    node.hypothesis_key.rsplit("/", 1)[0]: portable.structure_id
                }
            },
            sort_keys=True,
        )
    elif calc_result.status == "not_converged":
        # Scientific non-convergence: a real, inspectable outcome. The
        # partially relaxed structure is still written so it can be
        # examined or used as a restart point by a human.
        final = outcome.final_atoms if outcome.final_atoms is not None else atoms
        portable = write_produced_structure(context.results_root, node.node_id, final)
        result.produced_structure_ids = [portable.structure_id]
        result.state = "not_converged"
        result.failure_class = "not_converged"
        result.failure_reason = (
            f"relaxation did not reach fmax={spec.fmax_eV_per_A} within "
            f"{spec.max_steps} steps"
        )
    else:
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = f"{calc_result.error_type}: {calc_result.error_message}"
    return _finish(result, context, node)


def run_melt_quench_node(
    *,
    node: WorkflowNodeSpec,
    atoms: Atoms,
    structure_id: str,
    calculator: Calculator,
    context: ExecutionContext,
    max_steps_this_run: int | None = None,
) -> NodeResult:
    """Run or resume the melt/quench MD workflow for one precursor."""
    from presage.campaign.plan import melt_velocity_seed

    result = _base_result(node, context)
    config = context.config
    spec = melt_quench_spec_from_config(
        config=config.melt_quench,
        input_structure_id=structure_id,
        checkpoint=config.uma.checkpoint,
        inference_settings=config.uma.inference_settings,
        velocity_seed=melt_velocity_seed(
            project_seed=_project_seed(context),
            structure_id=structure_id,
            label=config.melt_quench.velocity_seed_label,
        ),
    )
    result.resolved_structure_id = structure_id
    result.workflow_id = spec.workflow_id
    directory = node_dir(context.results_root, node.node_id) / "md"

    try:
        outcome = md_module.run_melt_quench(
            atoms=atoms,
            spec=spec,
            calculator=calculator,
            directory=directory,
            should_stop=context.stop,
            max_steps_this_run=max_steps_this_run,
        )
    except md_module.MDInterrupted as exc:
        # Checkpointed and stopped cleanly. No completion marker: a
        # requeued job resumes exactly here.
        result.state = "running"
        result.failure_class = "signal_interrupt"
        result.failure_reason = str(exc)
        result.completed_at = datetime.now(UTC)
        return result
    except md_module.MDCheckpointError as exc:
        result.state = "failed"
        result.failure_class = "incompatible_checkpoint"
        result.failure_reason = str(exc)
        return _finish(result, context, node)
    except Exception as exc:  # noqa: BLE001 - execution failures are results
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = f"{type(exc).__name__}: {exc}"
        return _finish(result, context, node)

    portable = write_produced_structure(
        context.results_root, node.node_id, outcome.final_atoms
    )
    result.produced_structure_ids = [portable.structure_id]
    result.diagnostics_json = json.dumps(
        {
            "structure_labels": {
                node.hypothesis_key.rsplit("/", 1)[0]: portable.structure_id
            },
            "md": outcome.diagnostics,
            "frames_written": outcome.frames_written,
            "label": "melt_quench_md_phases_complete",
            "not_amorphous_note": (
                "MD phases finished. The structure is a melt_quenched "
                "candidate only after the final relaxation succeeds, and is "
                "never described as experimentally amorphous."
            ),
        },
        sort_keys=True,
    )
    result.state = "success" if outcome.completed else "running"
    if not outcome.completed:
        result.failure_class = "signal_interrupt"
        result.failure_reason = (
            f"MD stopped after {outcome.steps_run} of {outcome.total_steps} steps"
        )
        result.completed_at = datetime.now(UTC)
        return result
    return _finish(result, context, node)


def run_neb_node(
    *,
    node: WorkflowNodeSpec,
    initial: Atoms,
    final: Atoms,
    calculator_factory: Callable[[], Calculator],
    context: ExecutionContext,
    max_steps_override: int | None = None,
) -> NodeResult:
    """Run one gated dry-Volmer NEB.

    `calculator_factory` produces one calculator object per band image
    (ASE requires distinct instances). On the real UMA path every call
    wraps the SAME loaded predictor, so the checkpoint is still loaded once
    per worker process and images are still evaluated sequentially.
    """
    result = _base_result(node, context)
    config = context.config
    spec = neb_spec_from_config(
        config=config.neb,
        initial_structure_id=portable_from_ase(initial).structure_id,
        final_structure_id=portable_from_ase(final).structure_id,
        checkpoint=config.uma.checkpoint,
        inference_settings=config.uma.inference_settings,
    )
    result.workflow_id = spec.workflow_id
    directory = node_dir(context.results_root, node.node_id) / "neb"

    problems = neb_module.check_endpoints(initial, final, spec)
    if problems:
        # A scientifically incompatible pair is BLOCKED, not retried.
        result.state = "blocked"
        result.failure_class = "invalid_materialization"
        result.failure_reason = "; ".join(problems)
        return _finish(result, context, node)

    try:
        outcome = neb_module.run_neb(
            initial=initial,
            final=final,
            spec=spec,
            calculator_factory=calculator_factory,
            directory=directory,
            max_steps_override=max_steps_override,
            should_stop=context.stop,
        )
    except neb_module.NEBInterrupted as exc:
        # Checkpointed and stopped cleanly. No completion marker: a
        # requeued job resumes exactly here, mirroring MD's contract.
        result.state = "running"
        result.failure_class = "signal_interrupt"
        result.failure_reason = str(exc)
        result.completed_at = datetime.now(UTC)
        return result
    except neb_module.NEBCheckpointError as exc:
        result.state = "failed"
        result.failure_class = "incompatible_checkpoint"
        result.failure_reason = str(exc)
        return _finish(result, context, node)
    except Exception as exc:  # noqa: BLE001 - execution failures are results
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = f"{type(exc).__name__}: {exc}"
        return _finish(result, context, node)

    result.diagnostics_json = json.dumps(
        {
            "image_energies_eV": outcome.image_energies_eV,
            "forward_barrier_eV": outcome.forward_barrier_eV,
            "reverse_barrier_eV": outcome.reverse_barrier_eV,
            "preclimb_steps": outcome.preclimb_steps,
            "climbing_steps": outcome.climbing_steps,
            **outcome.diagnostics,
        },
        sort_keys=True,
    )
    # A non-converged band is a first-class recorded result, not a discard.
    result.state = "success" if outcome.converged else "not_converged"
    result.converged = outcome.converged
    if not outcome.converged:
        result.failure_class = "not_converged"
        result.failure_reason = "NEB did not reach the climbing-image fmax"
    return _finish(result, context, node)


def record_blocked(
    *, node: WorkflowNodeSpec, context: ExecutionContext, reason: str
) -> NodeResult:
    """Record a scientifically impossible node. Never auto-retried."""
    result = _base_result(node, context)
    result.state = "blocked"
    result.failure_class = "invalid_materialization"
    result.failure_reason = reason
    return _finish(result, context, node)


def record_missing_upstream(
    *, node: WorkflowNodeSpec, context: ExecutionContext, reason: str
) -> NodeResult:
    result = _base_result(node, context)
    result.state = "waiting"
    result.failure_class = "missing_upstream"
    result.failure_reason = reason
    return _finish(result, context, node)


def should_skip(node: WorkflowNodeSpec, context: ExecutionContext) -> bool:
    """A completed node is skipped safely unless force is explicit."""
    if context.force:
        return False
    if not has_completed_node(context.results_root, node.node_id):
        return False
    result = read_node_result(context.results_root, node.node_id)
    return result is not None and result.state == "success"


def _project_seed(context: ExecutionContext) -> int:
    surface_config = context.surface_config
    if surface_config is not None:
        return int(surface_config.project_seed)
    return 42


# --- The predictor pool ----------------------------------------------------


class CalculatorPool:
    """ONE loaded UMA predictor, many cheap per-task calculator wrappers.

    Wraps PR2's `presage.uma.provider` -- PRESAGE does not introduce a
    second checkpoint-loading abstraction. `get()` returns a calculator
    cached per task for the ordinary sequential path; `new()` returns a
    FRESH wrapper around the same predictor, which NEB needs because ASE
    refuses a band whose images share one `Calculator` instance.

    `make` is injected so tests can supply fake calculators without the
    gated checkpoint, a network, or a GPU.
    """

    def __init__(
        self,
        make: Callable[[str], Calculator],
        *,
        resolved_device: str = "cpu",
        checkpoint: str | None = None,
    ) -> None:
        self._make = make
        self.resolved_device = resolved_device
        self.checkpoint = checkpoint
        self._cache: dict[str, Calculator] = {}
        # Cheap per-task / per-image wrappers created around the ONE loaded
        # predictor -- not predictor loads, of which there is exactly one
        # per worker process (see `uma_calculator_pool`).
        self.calculators_created = 0

    def get(self, task_name: str) -> Calculator:
        """The calculator for one task, created at most once per worker."""
        if task_name not in self._cache:
            self._cache[task_name] = self.new(task_name)
        return self._cache[task_name]

    def new(self, task_name: str) -> Calculator:
        """A fresh calculator object around the SAME loaded predictor."""
        self.calculators_created += 1
        return self._make(task_name)

    def factory(self, task_name: str) -> Callable[[], Calculator]:
        return lambda: self.new(task_name)


def uma_calculator_pool(
    *, checkpoint: str, device: str, inference_settings: str
) -> CalculatorPool:
    """Load the real UMA predictor ONCE and hand out task calculators.

    Uses PR2's cached `UMAProvider.get_predictor`, so the ~1 GB checkpoint
    is loaded at most once per process even though each call here builds a
    new lightweight `FAIRChemCalculator` wrapper. No threads, no second
    predictor, no turbo.
    """
    from fairchem.core import FAIRChemCalculator

    from presage.uma.provider import get_provider

    provider = get_provider(checkpoint)
    predictor, resolved = provider.get_predictor(
        device=device, inference_settings=inference_settings
    )

    def make(task_name: str) -> Calculator:
        calculator: Calculator = FAIRChemCalculator(predictor, task_name=task_name)
        return calculator

    return CalculatorPool(make, resolved_device=resolved, checkpoint=checkpoint)


# --- Node dispatch ---------------------------------------------------------


def plan_node_index(plan_root: Path) -> dict[str, WorkflowNodeSpec]:
    """`node_id -> WorkflowNodeSpec` for the frozen plan at `plan_root`.

    Derived materialization needs the DAG to trace a parent surface's
    as-built crystallographic layers back to its pristine root slab. Reading
    ~2500 self-validating node rows once per BUNDLE rather than once per
    node keeps that essentially free.
    """
    from presage.campaign import store

    return {node.node_id: node for node in store.read_nodes(plan_root)}


def run_materialize_node(
    *,
    node: WorkflowNodeSpec,
    context: ExecutionContext,
    plan_nodes: dict[str, WorkflowNodeSpec] | None = None,
) -> NodeResult:
    """Execute one CPU-side production materialization node.

    Actually writes production `PortableStructure`s (or, for a production
    lattice node, the resolved lattice parameter) so downstream GPU nodes
    have something real to consume.
    """
    from presage.campaign import produce
    from presage.campaign.materialize import MaterializationBlocked

    result = _base_result(node, context)
    if context.surface_config is None:
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = (
            "materialization requires the PR4 surface ensemble config; none "
            "was supplied to the worker"
        )
        return _finish(result, context, node)

    try:
        if node.node_kind == "production_lattice_resolve":
            lattice = produce.resolve_lattice_node(
                node=node,
                results_root=context.results_root,
                config=context.config,
                read_structure=read_produced_structure,
            )
            result.state = "success"
            result.diagnostics_json = json.dumps(
                {
                    "production_lattice": lattice.as_dict(),
                    "structure_labels": {},
                    "warnings": lattice.warnings,
                },
                sort_keys=True,
            )
            return _finish(result, context, node)

        produced, diagnostics = produce.materialize_node(
            node=node,
            results_root=context.results_root,
            config=context.config,
            surface_config=context.surface_config,
            read_structure=read_produced_structure,
            plan_nodes=plan_nodes,
        )
    except MaterializationBlocked as exc:
        # Scientifically impossible: blocked, never substituted, never
        # retried in a loop.
        result.state = "blocked"
        result.failure_class = "invalid_materialization"
        result.failure_reason = str(exc)
        return _finish(result, context, node)
    except Exception as exc:  # noqa: BLE001 - execution failures are results
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = f"{type(exc).__name__}: {exc}"
        return _finish(result, context, node)

    labels: dict[str, str] = {}
    for hypothesis_key, atoms in sorted(produced.items()):
        portable = write_produced_structure(context.results_root, node.node_id, atoms)
        labels[hypothesis_key] = portable.structure_id
    result.produced_structure_ids = sorted(set(labels.values()))
    result.state = "success"
    result.diagnostics_json = json.dumps(
        {"structure_labels": labels, **diagnostics}, sort_keys=True
    )
    return _finish(result, context, node)


def run_descriptor_node(
    *, node: WorkflowNodeSpec, context: ExecutionContext, plan_root: Path | None
) -> NodeResult:
    """Execute one Stage-F descriptor-extraction node.

    Actually extracts the frozen descriptors this group owns from the
    completed production results and writes the authoritative descriptor
    tables.
    """
    from presage.campaign.extract import extract_descriptors

    result = _base_result(node, context)
    if plan_root is None:
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = "descriptor extraction needs the campaign plan root"
        return _finish(result, context, node)

    group = str(node.workflow_params.get("descriptor_group", ""))
    try:
        report = extract_descriptors(
            plan_root=plan_root,
            results_root=context.results_root,
            config=context.config,
            groups=(group,) if group else None,
        )
    except Exception as exc:  # noqa: BLE001 - execution failures are results
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = f"{type(exc).__name__}: {exc}"
        return _finish(result, context, node)

    result.state = "success"
    result.diagnostics_json = json.dumps(
        {
            "structure_labels": {},
            "descriptor_group": group,
            "n_rows": report["n_rows"],
            "n_computed": report["n_computed"],
            "n_unavailable": report["n_unavailable"],
            "n_refused": report["n_refused"],
            "output_root": str(report["output_root"]),
        },
        sort_keys=True,
    )
    return _finish(result, context, node)


def dispatch_node(
    *,
    node: WorkflowNodeSpec,
    context: ExecutionContext,
    pool: CalculatorPool,
    plan_root: Path | None = None,
    plan_nodes: dict[str, WorkflowNodeSpec] | None = None,
) -> NodeResult | None:
    """Execute ONE campaign node, whatever kind it is.

    Returns the recorded result, or None when the node was skipped because
    it had already completed successfully.
    """
    if should_skip(node, context):
        return None

    if node.workflow_kind == "materialize":
        if plan_nodes is None and plan_root is not None:
            plan_nodes = plan_node_index(plan_root)
        return run_materialize_node(
            node=node, context=context, plan_nodes=plan_nodes
        )
    if node.workflow_kind == "descriptor":
        return run_descriptor_node(node=node, context=context, plan_root=plan_root)

    if node.workflow_kind == "neb":
        return _dispatch_neb(node=node, context=context, pool=pool)

    # Ordinary single point / relaxation / MD: all need one input structure.
    try:
        atoms, structure_id = resolve_node_input(
            node=node,
            results_root=context.results_root,
            bulk_root=context.bulk_root,
        )
    except UpstreamUnavailable as exc:
        return record_missing_upstream(node=node, context=context, reason=str(exc))
    except FileNotFoundError as exc:  # pragma: no cover - defensive
        return record_missing_upstream(
            node=node, context=context, reason=f"upstream structure missing: {exc}"
        )

    calculator = pool.get(str(node.task_name))
    if node.workflow_kind == "melt_quench_md":
        return run_melt_quench_node(
            node=node,
            atoms=atoms,
            structure_id=structure_id,
            calculator=calculator,
            context=context,
        )
    return run_calculation_node(
        node=node,
        atoms=atoms,
        structure_id=structure_id,
        calculator=calculator,
        context=context,
    )


def _dispatch_neb(
    *, node: WorkflowNodeSpec, context: ExecutionContext, pool: CalculatorPool
) -> NodeResult:
    """Resolve both relaxed endpoints, then run the gated band."""
    endpoints: dict[str, Atoms] = {}
    for upstream_id in node.upstream_node_ids:
        upstream = read_node_result(context.results_root, upstream_id)
        if upstream is None or upstream.state != "success":
            continue
        if not upstream.produced_structure_ids:
            continue
        # ".../volmer:volmer_initial/relax" -> "volmer_initial".
        # Multi-pair chemistry keys append "#pairN" to the endpoint role
        # (e.g. "volmer_initial#pair2"); that suffix identifies the pair,
        # not a distinct reaction ROLE, and must not enter the NEB gate.
        role = upstream.hypothesis_key.rsplit("/volmer:", 1)[-1].split("/", 1)[0]
        role = role.split("#", 1)[0]
        endpoints[role] = read_produced_structure(
            context.results_root, upstream_id, upstream.produced_structure_ids[0]
        )
    if {"volmer_initial", "volmer_final"} - set(endpoints):
        return record_missing_upstream(
            node=node,
            context=context,
            reason=(
                "a NEB node requires BOTH endpoint relaxations to have "
                f"succeeded; available: {sorted(endpoints)}"
            ),
        )
    return run_neb_node(
        node=node,
        initial=endpoints["volmer_initial"],
        final=endpoints["volmer_final"],
        calculator_factory=pool.factory(str(node.task_name)),
        context=context,
    )


def execute_bundle(
    *,
    nodes: list[WorkflowNodeSpec],
    context: ExecutionContext,
    pool: CalculatorPool,
    plan_root: Path | None = None,
) -> dict[str, Any]:
    """Run one bundle's nodes SEQUENTIALLY in this process.

    Sequential is load-bearing: one process owns one predictor and
    evaluates it one structure at a time. A stop request (Slurm USR1)
    finishes the current node's checkpointing and then stops cleanly rather
    than starting another node.
    """
    executed: list[str] = []
    skipped: list[str] = []
    by_state: dict[str, int] = {}
    stopped_early = False

    # Read the frozen DAG ONCE for the whole bundle: every derived
    # materialization in it needs the same node lookup to trace its parent
    # surface's as-built layers.
    plan_nodes: dict[str, WorkflowNodeSpec] | None = None
    if plan_root is not None and any(n.workflow_kind == "materialize" for n in nodes):
        plan_nodes = plan_node_index(plan_root)

    for node in nodes:
        if context.stop.requested:
            stopped_early = True
            break
        result = dispatch_node(
            node=node,
            context=context,
            pool=pool,
            plan_root=plan_root,
            plan_nodes=plan_nodes,
        )
        if result is None:
            skipped.append(node.node_id)
            continue
        executed.append(node.node_id)
        by_state[result.state] = by_state.get(result.state, 0) + 1

    return {
        "n_nodes": len(nodes),
        "n_executed": len(executed),
        "n_skipped": len(skipped),
        "by_state": dict(sorted(by_state.items())),
        "stopped_early": stopped_early,
        "calculators_created": pool.calculators_created,
        "resolved_device": pool.resolved_device,
    }


def load_bundle(manifest_path: Path, *, task_index: int) -> tuple[str, list[str]]:
    """Read one array task's node list from a rendered bundle manifest."""
    payload = json.loads(manifest_path.read_text())
    bundles = payload.get("bundles", [])
    for bundle in bundles:
        if int(bundle["task_index"]) == task_index:
            return str(bundle["bundle_id"]), [str(n) for n in bundle["node_ids"]]
    raise KeyError(
        f"bundle manifest {manifest_path} has no array task index {task_index}"
    )


def telemetry_from(
    wandb_config: WandbConfig, *, run_name: str, tags: list[str]
) -> TelemetryRun:
    return TelemetryRun(wandb_config, run_name=run_name, tags=tags)
