"""Compute estimation, with an explicit refusal to invent GPU-hours.

PRESAGE reports a deterministic UPPER BOUND on force evaluations -- node
counts, optimizer-step budgets, MD steps, NEB image-steps -- because those
follow from the frozen protocol and can be checked by hand.

It does NOT convert that into GPU-hours unless a real benchmark has been
run on the target cluster. A GPU-hour number fabricated from no measurement
is worse than no number at all: it would be quoted in a proposal, planned
against, and wrong. `gpu_hours_estimate` is therefore `None` with a stated
reason until `--benchmark-root` supplies measured wall times, and even then
the result is explicitly labelled an extrapolation with its calibration
recorded.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from presage.campaign.config import ProductionCampaignConfig
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.resources import atom_count_bins

GPU_HOURS_UNAVAILABLE = (
    "unavailable_without_benchmark_calibration: work units are a deterministic "
    "force-evaluation upper bound, not wall time. Run `presage campaign "
    "benchmark-build`, execute the benchmark on the target cluster, then "
    "re-run `presage campaign estimate --benchmark-root <dir>`."
)


def estimate_campaign(
    *,
    nodes: list[WorkflowNodeSpec],
    config: ProductionCampaignConfig,
    benchmark: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the full compute estimate."""
    gpu_nodes = [n for n in nodes if n.is_gpu_workflow]
    atoms = [n.estimated_atoms for n in gpu_nodes if n.estimated_atoms is not None]

    evaluations_by_kind: Counter[str] = Counter()
    for node in nodes:
        evaluations_by_kind[node.workflow_kind] += node.estimated_force_evaluations or 0

    md_nodes = [n for n in nodes if n.workflow_kind == "melt_quench_md"]
    neb_nodes = [n for n in nodes if n.workflow_kind == "neb"]

    estimate: dict[str, Any] = {
        "n_nodes": len(nodes),
        "n_gpu_nodes": len(gpu_nodes),
        "n_cpu_nodes": len(nodes) - len(gpu_nodes),
        "nodes_by_stage": dict(sorted(Counter(n.stage for n in nodes).items())),
        "nodes_by_kind": dict(sorted(Counter(n.node_kind for n in nodes).items())),
        "nodes_by_workflow_kind": dict(
            sorted(Counter(n.workflow_kind for n in nodes).items())
        ),
        "nodes_by_task": dict(
            sorted(Counter(str(n.task_name) for n in nodes if n.task_name).items())
        ),
        "nodes_by_resource_class": dict(
            sorted(Counter(str(n.resource_class) for n in nodes).items())
        ),
        "atom_count_bins": atom_count_bins(atoms),
        "max_atoms": max(atoms) if atoms else 0,
        "upper_bound_optimizer_steps": sum(
            int(n.workflow_params.get("max_steps", 0))
            for n in nodes
            if n.workflow_kind == "relaxation"
        ),
        "total_md_force_evaluations": sum(
            n.estimated_force_evaluations or 0 for n in md_nodes
        ),
        "upper_bound_neb_image_force_evaluations": sum(
            n.estimated_force_evaluations or 0 for n in neb_nodes
        ),
        "upper_bound_force_evaluations_by_workflow_kind": dict(
            sorted(evaluations_by_kind.items())
        ),
        "upper_bound_force_evaluations_total": sum(evaluations_by_kind.values()),
        "work_unit_model": config.work_units.model_dump(),
        "work_unit_note": (
            "Relaxations are charged their FULL max_steps budget. A converged "
            "relaxation costs less; an upper bound is the only defensible "
            "number to plan a first campaign against."
        ),
    }

    if benchmark is None:
        estimate["gpu_hours_estimate"] = None
        estimate["gpu_hours_estimate_status"] = GPU_HOURS_UNAVAILABLE
        estimate["calibration"] = None
        return estimate

    estimate.update(_calibrated_gpu_hours(nodes, benchmark))
    return estimate


def _calibrated_gpu_hours(
    nodes: list[WorkflowNodeSpec], benchmark: dict[str, Any]
) -> dict[str, Any]:
    """Extrapolate measured seconds-per-force-evaluation onto the plan.

    The model is deliberately the simplest defensible one: a measured
    cost per force evaluation per (task, atom bin), applied to the
    deterministic upper-bound evaluation counts. Every assumption is
    recorded so the number can be argued with.
    """
    measurements = benchmark.get("measurements") or []
    if not measurements:
        return {
            "gpu_hours_estimate": None,
            "gpu_hours_estimate_status": (
                "benchmark_root_contained_no_measurements: run the rendered "
                "benchmark on the cluster first"
            ),
            "calibration": None,
        }

    # seconds per force evaluation, per task, averaged over that task's
    # measurements and scaled linearly in atom count.
    per_task: dict[str, list[float]] = {}
    for measurement in measurements:
        task = str(measurement.get("task"))
        evaluations = float(measurement.get("force_evaluations", 0))
        seconds = float(measurement.get("wall_time_s", 0.0))
        atoms = float(measurement.get("n_atoms", 0)) or 1.0
        if evaluations <= 0 or seconds <= 0:
            continue
        per_task.setdefault(task, []).append(seconds / evaluations / atoms)

    if not per_task:
        return {
            "gpu_hours_estimate": None,
            "gpu_hours_estimate_status": (
                "benchmark_measurements_unusable: no measurement carried both "
                "a positive wall time and a positive force-evaluation count"
            ),
            "calibration": None,
        }

    cost_per_eval_per_atom = {
        task: sum(values) / len(values) for task, values in per_task.items()
    }
    fallback = sum(cost_per_eval_per_atom.values()) / len(cost_per_eval_per_atom)

    total_seconds = 0.0
    by_stage: dict[str, float] = {}
    for node in nodes:
        evaluations = node.estimated_force_evaluations or 0
        if not evaluations:
            continue
        rate = cost_per_eval_per_atom.get(str(node.task_name), fallback)
        seconds = evaluations * rate * float(node.estimated_atoms or 1)
        total_seconds += seconds
        by_stage[node.stage] = by_stage.get(node.stage, 0.0) + seconds

    return {
        "gpu_hours_estimate": round(total_seconds / 3600.0, 2),
        "gpu_hours_estimate_status": (
            "approximate_extrapolation_from_benchmark: an upper bound built by "
            "applying a measured seconds-per-force-evaluation-per-atom rate to "
            "the deterministic upper-bound evaluation counts. Linear in atom "
            "count and blind to batching, I/O and queueing. NOT exact."
        ),
        "gpu_hours_by_stage": {
            stage: round(seconds / 3600.0, 2)
            for stage, seconds in sorted(by_stage.items())
        },
        "calibration": {
            "seconds_per_force_evaluation_per_atom": {
                task: float(f"{rate:.6g}")
                for task, rate in sorted(cost_per_eval_per_atom.items())
            },
            "fallback_rate_used_for_unmeasured_tasks": float(f"{fallback:.6g}"),
            "n_measurements": len(measurements),
            "benchmark_root": benchmark.get("benchmark_root"),
            "assumptions": [
                "cost scales linearly with atom count",
                "cost scales linearly with force-evaluation count",
                "relaxations run to their full max_steps budget",
                "no batching speed-up across bundled nodes",
                "queue wait time excluded",
            ],
        },
    }


def load_benchmark_results(benchmark_root: Path) -> dict[str, Any] | None:
    """Read measured benchmark timings, if the benchmark has been run."""
    results = benchmark_root / "benchmark_results.json"
    if not results.is_file():
        return None
    payload: dict[str, Any] = json.loads(results.read_text())
    payload.setdefault("benchmark_root", str(benchmark_root))
    return payload
