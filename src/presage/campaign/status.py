"""Runtime node state: completion semantics, status and retry manifests.

The runtime tree lives OUTSIDE the source-controlled plan directory:

    <results_root>/nodes/<node_id>/
        node_result.json     # written LAST -- completion marker
        materialized/        # production PortableStructures, if any
        calculation/         # a PR2 calculation output directory
        md/                  # MD checkpoints + trajectory (Stage B)
        neb/                 # NEB images + per-image energies (Stage G)
        environment.json

PR2's `result.json` remains the authoritative completion marker for an
ordinary calculation. For campaign workflows, `node_result.json` plays the
same role at the node level and is likewise written last: a node directory
without it is, by definition, incomplete and safe to resume or clear.

FAILURE TAXONOMY. Scientific non-convergence, an execution exception, a
missing upstream dependency, an impossible materialization and a Slurm
interruption are five different things and are never collapsed into one
"error". Only the transient classes are retried, and only up to a
configured limit: PRESAGE does not retry scientific invalidity forever.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from presage.campaign.nodes import NodeState

NODE_RESULT_SCHEMA_VERSION = 1
NODE_RESULT_FILENAME = "node_result.json"

FailureClass = Literal[
    "none",
    "not_converged",  # ran fine, did not reach fmax: scientific, terminal-ish
    "execution_error",  # an exception during execution: transient-ish
    "missing_upstream",  # a dependency has not succeeded
    "invalid_materialization",  # scientifically impossible to build
    "signal_interrupt",  # USR1/preemption: checkpointed, resumable
    "slurm_preemption",
    "incompatible_checkpoint",
]

# Failure classes that may be retried automatically. Everything else is
# terminal until a human looks at it.
TRANSIENT_FAILURE_CLASSES: frozenset[str] = frozenset(
    {"execution_error", "signal_interrupt", "slurm_preemption"}
)
TERMINAL_FAILURE_CLASSES: frozenset[str] = frozenset(
    {"invalid_materialization", "incompatible_checkpoint"}
)


class NodeResult(BaseModel):
    """Typed per-node outcome. Failures are first-class records."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = NODE_RESULT_SCHEMA_VERSION
    node_id: str
    hypothesis_key: str
    stage: str
    node_kind: str
    workflow_kind: str
    state: NodeState
    failure_class: FailureClass = "none"
    failure_reason: str | None = None
    attempt: int = 1

    # --- Scientific outputs ---
    resolved_structure_id: str | None = None
    resolved_calculation_id: str | None = None
    produced_structure_ids: list[str] = []
    energy_eV: float | None = None
    max_force_eV_per_A: float | None = None
    converged: bool | None = None
    optimizer_steps: int | None = None
    workflow_id: str | None = None
    diagnostics_json: str | None = None

    # --- Execution provenance (never scientific identity) ---
    started_at: datetime | None = None
    completed_at: datetime | None = None
    wall_time_s: float | None = None
    hostname: str | None = None
    slurm_job_id: str | None = None
    slurm_array_task_id: str | None = None
    bundle_id: str | None = None
    resource_class: str | None = None
    environment_json: str | None = None
    telemetry_status: str | None = None


def node_dir(results_root: Path, node_id: str) -> Path:
    return results_root / "nodes" / node_id


def node_result_path(results_root: Path, node_id: str) -> Path:
    return node_dir(results_root, node_id) / NODE_RESULT_FILENAME


def has_completed_node(results_root: Path, node_id: str) -> bool:
    """The completion marker, and only the marker, means 'done'."""
    return node_result_path(results_root, node_id).is_file()


def read_node_result(results_root: Path, node_id: str) -> NodeResult | None:
    path = node_result_path(results_root, node_id)
    if not path.is_file():
        return None
    return NodeResult.model_validate_json(path.read_text())


def write_node_result(results_root: Path, result: NodeResult) -> Path:
    """Write the node completion marker LAST, atomically.

    A partially written marker would be worse than none at all, so the JSON
    goes to a temporary file in the same directory and is then renamed --
    an atomic operation on POSIX filesystems.
    """
    directory = node_dir(results_root, result.node_id)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / NODE_RESULT_FILENAME
    staging = directory / f".{NODE_RESULT_FILENAME}.tmp"
    staging.write_text(result.model_dump_json(indent=2))
    staging.replace(final)
    return final


def is_success(result: NodeResult | None) -> bool:
    return result is not None and result.state == "success"


def classify_retryable(
    result: NodeResult,
    *,
    max_attempts_transient: int,
    max_attempts_not_converged: int,
) -> tuple[bool, str]:
    """Decide whether a failed node may be retried, and say why.

    Conservative on purpose: an unrecognised failure class is treated as
    terminal rather than retried in a loop.
    """
    if result.state == "success":
        return False, "already succeeded"
    if result.failure_class in TERMINAL_FAILURE_CLASSES:
        return False, f"terminal failure class {result.failure_class!r}"
    if result.state == "blocked":
        return False, "node is blocked for a scientific reason"
    if result.failure_class == "not_converged":
        if result.attempt >= max_attempts_not_converged:
            return False, "non-convergence retry budget exhausted"
        return True, "non-convergence may be retried once with a fresh start"
    if result.failure_class in TRANSIENT_FAILURE_CLASSES:
        if result.attempt >= max_attempts_transient:
            return False, "transient retry budget exhausted"
        return True, f"transient failure class {result.failure_class!r}"
    if result.failure_class == "missing_upstream":
        return True, "upstream may succeed later"
    return False, f"unclassified failure {result.failure_class!r} treated as terminal"


def campaign_status(*, nodes: list[Any], results_root: Path) -> dict[str, Any]:
    """Aggregate on-disk node states for `presage campaign status`."""
    by_state: dict[str, int] = {}
    by_stage: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []

    for node in nodes:
        result = read_node_result(results_root, node.node_id)
        state = result.state if result is not None else "planned"
        by_state[state] = by_state.get(state, 0) + 1
        by_stage.setdefault(node.stage, {})
        by_stage[node.stage][state] = by_stage[node.stage].get(state, 0) + 1
        if result is not None and result.state in (
            "failed",
            "not_converged",
            "blocked",
        ):
            failures.append(
                {
                    "node_id": node.node_id,
                    "stage": node.stage,
                    "node_kind": node.node_kind,
                    "hypothesis_key": node.hypothesis_key,
                    "state": result.state,
                    "failure_class": result.failure_class,
                    "failure_reason": result.failure_reason,
                    "attempt": result.attempt,
                }
            )
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "results_root": str(results_root),
        "n_nodes": len(nodes),
        "by_state": dict(sorted(by_state.items())),
        "by_stage": {k: dict(sorted(v.items())) for k, v in sorted(by_stage.items())},
        "failures": failures,
    }


def build_retry_manifest(
    *,
    nodes: list[Any],
    results_root: Path,
    max_attempts_transient: int,
    max_attempts_not_converged: int,
) -> dict[str, Any]:
    """List the nodes a re-submission should actually re-run."""
    retryable: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for node in nodes:
        result = read_node_result(results_root, node.node_id)
        if result is None or result.state == "success":
            continue
        allowed, reason = classify_retryable(
            result,
            max_attempts_transient=max_attempts_transient,
            max_attempts_not_converged=max_attempts_not_converged,
        )
        entry = {
            "node_id": node.node_id,
            "stage": node.stage,
            "node_kind": node.node_kind,
            "resource_class": node.resource_class,
            "state": result.state,
            "failure_class": result.failure_class,
            "attempt": result.attempt,
            "reason": reason,
        }
        (retryable if allowed else skipped).append(entry)

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "results_root": str(results_root),
        "max_attempts_transient": max_attempts_transient,
        "max_attempts_not_converged": max_attempts_not_converged,
        "n_retryable": len(retryable),
        "n_skipped": len(skipped),
        "retryable_nodes": retryable,
        "skipped_nodes": skipped,
    }


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return path
