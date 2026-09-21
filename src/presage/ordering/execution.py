"""The v3 ordering-landscape execution worker.

REUSE, NOT REPLACEMENT. Loading the UMA checkpoint once per process,
relaxations, single points, NEB bands, result serialization, preemption
and requeue, structure IO and telemetry are all
`presage.campaign.runner`'s, unchanged. This module supplies only the
three things v3 genuinely does differently:

1. MATERIALIZATION dispatches through `presage.ordering.materialize`,
   which implements the six v3 recipe kinds and delegates every frozen
   v1/v2 kind back to the proven production materializer.

2. NEB ENDPOINT ROLES are resolved from the FROZEN NODE METADATA --
   `reaction_role`, `reaction_pair_id` and the declared `path_family` --
   never by parsing a substring out of a hypothesis key. The old
   `.../volmer:volmer_initial/relax` heuristic cannot see v3's
   `migration_initial` / `migration_final` roles at all, and a heuristic
   that silently matches nothing is exactly the failure mode that must not
   be able to produce a band between the wrong two structures.

3. UPSTREAM FAILURE SEMANTICS are explicit. Slurm chains waves with
   `afterany`, so a worker routinely starts with some upstream missing.
   Each node then decides for ITSELF whether its own prerequisites permit
   execution. The default is to record `blocked` (or `waiting`) with a
   precise reason naming the offending upstream, with two declared
   aggregate exceptions: a production lattice may resolve from a configured
   minimum number of successful SQS replicates, and descriptor extraction
   runs over whatever its source domain actually produced.

Nothing here alters scientific identity: no node ID, no CalculationSpec,
no recipe, no contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ase import Atoms

from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.runner import (
    CalculatorPool,
    ExecutionContext,
    UpstreamUnavailable,
    _base_result,
    _finish,
    read_produced_structure,
    record_blocked,
    record_missing_upstream,
    resolve_node_input,
    run_calculation_node,
    run_neb_node,
    should_skip,
    write_produced_structure,
)
from presage.campaign.status import NodeResult, read_node_result

# Role pairs, keyed by the `path_family` the frozen NEB node declares.
# v3 plans only `vacancy_mediated_migration`; the dry-Volmer family is kept
# because the same resolver must serve a v1/v2-shaped band if one is ever
# planned into a v3 campaign, and because naming both makes the refusal for
# an unknown family meaningful.
PATH_FAMILY_ROLES: dict[str, tuple[str, str]] = {
    "vacancy_mediated_migration": ("migration_initial", "migration_final"),
    "dry_volmer": ("volmer_initial", "volmer_final"),
    "volmer": ("volmer_initial", "volmer_final"),
}

# Node kinds whose prerequisites are AGGREGATE: a partial upstream domain is
# a legitimate, declared input rather than a reason to refuse.
_AGGREGATE_KINDS: frozenset[str] = frozenset(
    {"production_lattice_resolve", "descriptor_extract"}
)


class EndpointResolutionError(RuntimeError):
    """The two endpoints of a reaction path cannot be identified.

    Always a scientific refusal: a band between the wrong two structures
    would be a barrier for a reaction nobody planned.
    """


class EndpointsUnavailable(RuntimeError):
    """The endpoints are correctly identified but have not (yet) succeeded."""

    def __init__(self, message: str, *, terminal: bool) -> None:
        super().__init__(message)
        self.terminal = terminal


# --- Upstream gating --------------------------------------------------------


@dataclass(frozen=True)
class UpstreamGate:
    """This node's own verdict on its own prerequisites."""

    state: str  # "blocked" | "waiting"
    reason: str


def _describe(
    node_id: str, spec: WorkflowNodeSpec | None, result: NodeResult | None
) -> str:
    key = spec.hypothesis_key if spec is not None else "<not in plan>"
    if result is None:
        return f"{node_id[:12]} ({key}) has no result on disk"
    detail = f"state={result.state}"
    if result.failure_class != "none":
        detail += f", failure={result.failure_class}"
    if result.failure_reason:
        detail += f": {result.failure_reason}"
    return f"{node_id[:12]} ({key}) {detail}"


def upstream_gate(
    *,
    node: WorkflowNodeSpec,
    results_root: Path,
    plan_nodes: dict[str, WorkflowNodeSpec] | None = None,
) -> UpstreamGate | None:
    """None when this node may run; otherwise why it may not.

    `afterany` means a wave starts whatever happened in the wave before it,
    so this is where a node refuses on its own behalf -- with a reason that
    names the upstream, not a generic "missing input".

    THE DECLARED EXCEPTIONS. A `production_lattice_resolve` node aggregates
    its SQS replicates and carries its own `min_successful_replicates`
    policy, which `resolve_production_lattice` enforces; gating it on every
    replicate would override that policy with a stricter one the plan never
    declared. A `descriptor_extract` node is a REDUCTION over whatever its
    source domain produced: a failed member is an unavailable entry in the
    output table, never a reason to skip extraction for the rest.
    """
    if node.node_kind in _AGGREGATE_KINDS or node.workflow_kind == "descriptor":
        return None
    if not node.upstream_node_ids:
        return None

    blocked: list[str] = []
    waiting: list[str] = []
    for upstream_id in node.upstream_node_ids:
        result = read_node_result(results_root, upstream_id)
        spec = (plan_nodes or {}).get(upstream_id)
        if result is None:
            waiting.append(_describe(upstream_id, spec, None))
        elif result.state == "success":
            continue
        elif result.state in ("running", "planned", "waiting", "materialized"):
            waiting.append(_describe(upstream_id, spec, result))
        else:
            blocked.append(_describe(upstream_id, spec, result))
    if blocked:
        return UpstreamGate(
            "blocked",
            f"{len(blocked)} prerequisite(s) of {node.hypothesis_key!r} reached a "
            f"terminal non-success state: " + "; ".join(sorted(blocked)),
        )
    if waiting:
        return UpstreamGate(
            "waiting",
            f"{len(waiting)} prerequisite(s) of {node.hypothesis_key!r} have not "
            f"succeeded: " + "; ".join(sorted(waiting)),
        )
    return None


# --- NEB endpoint role resolution -------------------------------------------


@dataclass(frozen=True)
class ResolvedEndpoints:
    initial: Atoms
    final: Atoms
    initial_node_id: str
    final_node_id: str
    reaction_pair_id: str
    path_family: str
    roles: tuple[str, str]


def expected_roles(node: WorkflowNodeSpec) -> tuple[str, str]:
    family = str(node.workflow_params.get("path_family", ""))
    if family not in PATH_FAMILY_ROLES:
        raise EndpointResolutionError(
            f"NEB node {node.hypothesis_key!r} declares path_family "
            f"{family!r}, which this executor has no endpoint role contract "
            f"for (known: {sorted(PATH_FAMILY_ROLES)}); refusing to guess "
            "which two structures are the endpoints"
        )
    return PATH_FAMILY_ROLES[family]


def resolve_endpoint_specs(
    *, node: WorkflowNodeSpec, plan_nodes: dict[str, WorkflowNodeSpec]
) -> dict[str, WorkflowNodeSpec]:
    """`role -> upstream node spec`, from the FROZEN plan metadata alone.

    Reads `reaction_role` and `reaction_pair_id`, which the planner writes
    on every endpoint relaxation and on the band itself. No hypothesis-key
    string is parsed: a key is a human-readable name, not a schema, and a
    parse that quietly matches nothing is how a band ends up between two
    structures that were never a reaction pair.
    """
    initial_role, final_role = expected_roles(node)
    pair_id = node.reaction_pair_id
    if not pair_id:
        raise EndpointResolutionError(
            f"NEB node {node.hypothesis_key!r} carries no reaction_pair_id; "
            "its endpoints cannot be identified from frozen metadata"
        )

    by_role: dict[str, list[WorkflowNodeSpec]] = {}
    unknown: list[str] = []
    mismatched: list[str] = []
    for upstream_id in node.upstream_node_ids:
        spec = plan_nodes.get(upstream_id)
        if spec is None:
            unknown.append(upstream_id)
            continue
        if spec.reaction_pair_id != pair_id:
            mismatched.append(
                f"{upstream_id[:12]} ({spec.hypothesis_key}) belongs to pair "
                f"{spec.reaction_pair_id!r}, not {pair_id!r}"
            )
            continue
        role = spec.reaction_role
        if role is None:
            mismatched.append(
                f"{upstream_id[:12]} ({spec.hypothesis_key}) declares no reaction_role"
            )
            continue
        by_role.setdefault(str(role), []).append(spec)

    if unknown:
        raise EndpointResolutionError(
            f"NEB node {node.hypothesis_key!r} names {len(unknown)} upstream "
            f"node(s) absent from the frozen plan: {sorted(unknown)}"
        )
    if mismatched:
        raise EndpointResolutionError(
            f"NEB node {node.hypothesis_key!r} (pair {pair_id}) has upstream "
            "nodes that are not its own matched endpoints: "
            + "; ".join(sorted(mismatched))
        )
    resolved: dict[str, WorkflowNodeSpec] = {}
    for role in (initial_role, final_role):
        found = by_role.get(role, [])
        if len(found) != 1:
            raise EndpointResolutionError(
                f"NEB node {node.hypothesis_key!r} (pair {pair_id}) requires "
                f"exactly one upstream with reaction_role {role!r}; found "
                f"{len(found)}"
                + (
                    " (" + ", ".join(sorted(s.hypothesis_key for s in found)) + ")"
                    if found
                    else ""
                )
            )
        resolved[role] = found[0]
    extra = sorted(set(by_role) - {initial_role, final_role})
    if extra:
        raise EndpointResolutionError(
            f"NEB node {node.hypothesis_key!r} (pair {pair_id}) also depends on "
            f"unexpected reaction role(s) {extra}; a two-endpoint band must "
            "depend on exactly its two endpoints"
        )
    return resolved


def _endpoint_structure(
    *, results_root: Path, spec: WorkflowNodeSpec, role: str
) -> Atoms:
    result = read_node_result(results_root, spec.node_id)
    if result is None:
        raise EndpointsUnavailable(
            f"the {role} endpoint {spec.hypothesis_key!r} has no result on disk",
            terminal=False,
        )
    if result.state != "success":
        raise EndpointsUnavailable(
            f"the {role} endpoint {spec.hypothesis_key!r} did not succeed "
            f"(state={result.state}, failure={result.failure_class})",
            terminal=result.state not in ("running", "planned", "waiting"),
        )
    if not result.produced_structure_ids:
        raise EndpointsUnavailable(
            f"the {role} endpoint {spec.hypothesis_key!r} succeeded but produced "
            "no structure",
            terminal=True,
        )
    if len(result.produced_structure_ids) != 1:
        raise EndpointResolutionError(
            f"the {role} endpoint {spec.hypothesis_key!r} produced "
            f"{len(result.produced_structure_ids)} structures; a relaxed "
            "endpoint must be exactly one structure"
        )
    return read_produced_structure(
        results_root, spec.node_id, result.produced_structure_ids[0]
    )


def _adsorbate_counts(atoms: Atoms) -> dict[str, int]:
    from presage.ensemble.surface.layers import METAL_SPECIES

    counts: dict[str, int] = {}
    for symbol in atoms.get_chemical_symbols():
        if symbol not in METAL_SPECIES:
            counts[symbol] = counts.get(symbol, 0) + 1
    return dict(sorted(counts.items()))


def _identity_problems(initial: Atoms, final: Atoms) -> list[str]:
    """Role-aware identity checks, ahead of the physical NEB gate.

    `presage.campaign.neb.check_endpoints` remains the FINAL gate and is
    still run inside `run_neb_node`. These duplicate a few of its checks on
    purpose: refusing here names the two ROLES and the reaction pair, which
    is what a reviewer needs to see when a pair is mismatched, and it
    refuses before a calculator is ever asked for.
    """
    import numpy as np

    from presage.ensemble.surface.layers import fixed_indices_of

    problems: list[str] = []
    if len(initial) != len(final):
        return [f"atom counts differ ({len(initial)} vs {len(final)})"]
    initial_numbers = list(initial.get_atomic_numbers())
    final_numbers = list(final.get_atomic_numbers())
    if sorted(initial_numbers) != sorted(final_numbers):
        problems.append("endpoint compositions differ")
    if initial_numbers != final_numbers:
        problems.append("endpoint atom ORDERING differs")
    if not np.allclose(initial.get_cell().array, final.get_cell().array, atol=1e-6):
        problems.append("endpoint cells differ")
    try:
        if fixed_indices_of(initial) != fixed_indices_of(final):
            problems.append("endpoint fixed-substrate index sets differ")
    except Exception as exc:  # noqa: BLE001 - reported as an incompatibility
        problems.append(f"endpoint fixed-atom constraints are unusable: {exc}")
    if _adsorbate_counts(initial) != _adsorbate_counts(final):
        problems.append(
            "endpoint environmental stoichiometry differs "
            f"({_adsorbate_counts(initial)} vs {_adsorbate_counts(final)})"
        )
    return problems


def resolve_reaction_endpoints(
    *,
    node: WorkflowNodeSpec,
    results_root: Path,
    plan_nodes: dict[str, WorkflowNodeSpec],
) -> ResolvedEndpoints:
    """Both relaxed endpoints of one band, identified by frozen metadata."""
    initial_role, final_role = expected_roles(node)
    specs = resolve_endpoint_specs(node=node, plan_nodes=plan_nodes)
    initial = _endpoint_structure(
        results_root=results_root, spec=specs[initial_role], role=initial_role
    )
    final = _endpoint_structure(
        results_root=results_root, spec=specs[final_role], role=final_role
    )
    problems = _identity_problems(initial, final)
    if problems:
        raise EndpointResolutionError(
            f"the {initial_role}/{final_role} endpoints of reaction pair "
            f"{node.reaction_pair_id} are not a compatible pair: " + "; ".join(problems)
        )
    return ResolvedEndpoints(
        initial=initial,
        final=final,
        initial_node_id=specs[initial_role].node_id,
        final_node_id=specs[final_role].node_id,
        reaction_pair_id=str(node.reaction_pair_id),
        path_family=str(node.workflow_params.get("path_family", "")),
        roles=(initial_role, final_role),
    )


# --- Node runners -----------------------------------------------------------


def run_v3_materialize_node(
    *,
    node: WorkflowNodeSpec,
    context: ExecutionContext,
    bulk_config: Any,
    plan_nodes: dict[str, WorkflowNodeSpec] | None = None,
) -> NodeResult:
    """One CPU-side v3 materialization node. Loads no model."""
    from presage.campaign import produce
    from presage.campaign.materialize import MaterializationBlocked
    from presage.ordering.materialize import materialize_v3_node

    result = _base_result(node, context)
    if context.surface_config is None:
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = (
            "v3 materialization requires the inherited PR4 surface ensemble "
            "config; none was supplied to the worker"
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
                    "aggregate_policy": "min_successful_replicates",
                },
                sort_keys=True,
            )
            return _finish(result, context, node)

        produced, diagnostics = materialize_v3_node(
            node=node,
            results_root=context.results_root,
            config=context.config,
            surface_config=context.surface_config,
            bulk_config=bulk_config,
            read_structure=read_produced_structure,
            plan_nodes=plan_nodes,
        )
    except MaterializationBlocked as exc:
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


def run_v3_descriptor_node(
    *, node: WorkflowNodeSpec, context: ExecutionContext, plan_root: Path | None
) -> NodeResult:
    """One Stage-F v3 descriptor-extraction node.

    Runs over whatever its source domain actually produced: a failed member
    becomes an `unavailable` row, never a reason to skip the group.
    """
    from presage.ordering.extract import extract_v3_descriptors

    result = _base_result(node, context)
    if plan_root is None:
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = "v3 descriptor extraction needs the frozen plan root"
        return _finish(result, context, node)

    group = str(node.workflow_params.get("descriptor_group", ""))
    try:
        report = extract_v3_descriptors(
            plan_root=plan_root,
            results_root=context.results_root,
            groups=(group,) if group else None,
            # A Stage-F worker writes ONLY its own group's immutable
            # artifact. Several descriptor groups share an execution wave,
            # and whether they also share an array task is bundle size --
            # execution policy. Merging into shared tables here would make
            # the descriptor output depend on how the scheduler happened to
            # bundle them. The canonical tables are assembled afterwards by
            # the terminal execution audit.
            aggregate=False,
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
            "group_artifact_root": str(report["output_root"]),
            "aggregated_shared_tables": False,
            "n_rows": report["n_rows"],
            "n_computed": report["n_computed"],
            "n_unavailable": report["n_unavailable"],
            "n_refused": report["n_refused"],
            "output_root": str(report["output_root"]),
        },
        sort_keys=True,
    )
    return _finish(result, context, node)


def run_v3_neb_node(
    *,
    node: WorkflowNodeSpec,
    context: ExecutionContext,
    pool: CalculatorPool,
    plan_nodes: dict[str, WorkflowNodeSpec],
) -> NodeResult:
    """Resolve both endpoints by ROLE, then run the gated band."""
    try:
        endpoints = resolve_reaction_endpoints(
            node=node, results_root=context.results_root, plan_nodes=plan_nodes
        )
    except EndpointResolutionError as exc:
        return record_blocked(node=node, context=context, reason=str(exc))
    except EndpointsUnavailable as exc:
        if exc.terminal:
            return record_blocked(node=node, context=context, reason=str(exc))
        return record_missing_upstream(node=node, context=context, reason=str(exc))

    result = run_neb_node(
        node=node,
        initial=endpoints.initial,
        final=endpoints.final,
        calculator_factory=pool.factory(str(node.task_name)),
        context=context,
    )
    _annotate_endpoints(context=context, result=result, endpoints=endpoints)
    return result


def _annotate_endpoints(
    *,
    context: ExecutionContext,
    result: NodeResult,
    endpoints: ResolvedEndpoints,
) -> None:
    """Record WHICH structures the band was actually run between."""
    from presage.campaign.status import write_node_result

    payload = json.loads(result.diagnostics_json) if result.diagnostics_json else {}
    payload.update(
        {
            "endpoint_role_resolution": "frozen_node_metadata",
            "reaction_pair_id": endpoints.reaction_pair_id,
            "path_family": endpoints.path_family,
            "initial_role": endpoints.roles[0],
            "final_role": endpoints.roles[1],
            "initial_endpoint_node_id": endpoints.initial_node_id,
            "final_endpoint_node_id": endpoints.final_node_id,
        }
    )
    result.diagnostics_json = json.dumps(payload, sort_keys=True)
    write_node_result(context.results_root, result)


# --- Dispatch ---------------------------------------------------------------


def dispatch_v3_node(
    *,
    node: WorkflowNodeSpec,
    context: ExecutionContext,
    pool: CalculatorPool,
    plan_root: Path | None = None,
    plan_nodes: dict[str, WorkflowNodeSpec] | None = None,
    bulk_config: Any = None,
) -> NodeResult | None:
    """Execute ONE v3 node. Returns None when it was already successful."""
    if should_skip(node, context):
        return None

    gate = upstream_gate(
        node=node, results_root=context.results_root, plan_nodes=plan_nodes
    )
    if gate is not None:
        if gate.state == "blocked":
            return record_blocked(node=node, context=context, reason=gate.reason)
        return record_missing_upstream(node=node, context=context, reason=gate.reason)

    try:
        if node.workflow_kind == "materialize":
            return run_v3_materialize_node(
                node=node,
                context=context,
                bulk_config=bulk_config,
                plan_nodes=plan_nodes,
            )
        if node.workflow_kind == "descriptor":
            return run_v3_descriptor_node(
                node=node, context=context, plan_root=plan_root
            )
        if node.workflow_kind == "neb":
            if plan_nodes is None:
                return record_blocked(
                    node=node,
                    context=context,
                    reason=(
                        "a v3 NEB resolves its endpoints from frozen node "
                        "metadata and cannot run without the plan"
                    ),
                )
            return run_v3_neb_node(
                node=node, context=context, pool=pool, plan_nodes=plan_nodes
            )

        if node.workflow_kind not in ("single_point", "relaxation"):
            # The frozen v3 plan contains no MD, and running an unknown
            # workflow kind as an ordinary single point would quietly
            # produce a number for a calculation nobody planned.
            return record_blocked(
                node=node,
                context=context,
                reason=(
                    f"the v3 executor has no handler for workflow kind "
                    f"{node.workflow_kind!r}; refusing to run it as something else"
                ),
            )

        try:
            atoms, structure_id = resolve_node_input(
                node=node,
                results_root=context.results_root,
                bulk_root=context.bulk_root,
            )
        except (UpstreamUnavailable, FileNotFoundError) as exc:
            return record_missing_upstream(node=node, context=context, reason=str(exc))

        return run_calculation_node(
            node=node,
            atoms=atoms,
            structure_id=structure_id,
            calculator=pool.get(str(node.task_name)),
            context=context,
        )
    except Exception as exc:  # noqa: BLE001 - one node never kills a bundle
        result = _base_result(node, context)
        result.state = "failed"
        result.failure_class = "execution_error"
        result.failure_reason = f"{type(exc).__name__}: {exc}"
        return _finish(result, context, node)


def execute_v3_bundle(
    *,
    nodes: list[WorkflowNodeSpec],
    context: ExecutionContext,
    pool: CalculatorPool,
    plan_root: Path | None = None,
    plan_nodes: dict[str, WorkflowNodeSpec] | None = None,
    bulk_config: Any = None,
) -> dict[str, Any]:
    """Run one bundle's nodes SEQUENTIALLY in this process.

    Sequential is load-bearing: one worker process owns exactly one UMA
    predictor and evaluates it one structure at a time. A stop request
    (Slurm USR1) lets the current node finish checkpointing and then stops
    cleanly rather than starting another.
    """
    from presage.campaign.runner import plan_node_index

    if plan_nodes is None and plan_root is not None:
        plan_nodes = plan_node_index(plan_root)

    executed: list[str] = []
    skipped: list[str] = []
    by_state: dict[str, int] = {}
    stopped_early = False

    for node in nodes:
        if context.stop.requested:
            stopped_early = True
            break
        result = dispatch_v3_node(
            node=node,
            context=context,
            pool=pool,
            plan_root=plan_root,
            plan_nodes=plan_nodes,
            bulk_config=bulk_config,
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


# --- Worker-side configuration ---------------------------------------------


def cpu_only_pool() -> CalculatorPool:
    """A pool for CPU-only bundles: NO model is loaded at all.

    v3 materialization and descriptor extraction never evaluate a
    potential, and 5,927 of the plan's 18,237 nodes are exactly that. A
    CPU-only array task must neither pay for nor require the ~1 GB gated
    checkpoint, and asking it for a calculator is a bug, not a fallback.
    """

    def refuse(task_name: str) -> Any:
        raise RuntimeError(
            f"a CPU-only v3 bundle asked for a {task_name!r} calculator; this "
            "array task was classed as materialization/descriptor work and "
            "must never load UMA"
        )

    return CalculatorPool(refuse, resolved_device="cpu")


@dataclass(frozen=True)
class RuntimeConfigs:
    campaign_config: Any
    surface_config: Any
    bulk_config: Any
    bulk_ensemble_root: Path | None
    paths: dict[str, Path]


class RuntimeConfigMismatchError(RuntimeError):
    """The worker's configs are not the ones the frozen plan was built from."""


def resolve_v3_runtime(
    *, plan_root: Path, base: Path, bulk_root_override: Path | None = None
) -> RuntimeConfigs:
    """Load exactly the configs the frozen v3 plan was built from.

    LOAD-BEARING, and checked BEFORE any model is loaded: the manifest
    records each inherited config's SHA256, so a worker running a drifted
    checkout is refused rather than quietly producing structures under
    frozen hypothesis keys.
    """
    from presage.campaign.config import load_campaign_config
    from presage.ensemble.config import load_bulk_ensemble_config
    from presage.ensemble.surface.config import load_surface_ensemble_config
    from presage.ingest.hashing import sha256_file
    from presage.ordering import store
    from presage.ordering.config import load_ordering_config

    manifest = store.read_manifest(plan_root)
    config_path = Path(str(manifest["config_path"]))
    if not config_path.is_absolute():
        config_path = base / config_path
    if not config_path.is_file():
        raise RuntimeConfigMismatchError(
            f"the v3 config the plan was built from is not at {config_path}"
        )
    recorded = str(manifest.get("config_sha256", ""))
    actual = sha256_file(config_path)
    if recorded and actual != recorded:
        raise RuntimeConfigMismatchError(
            f"{config_path} has changed since the plan was built "
            f"(sha256 {actual} != recorded {recorded})"
        )
    ordering_config = load_ordering_config(config_path)

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else base / path

    inherits = ordering_config.inherits
    paths = {
        "production_campaign_config": resolve(inherits.production_campaign_config),
        "surface_ensemble_config": resolve(inherits.surface_ensemble_config),
        "bulk_ensemble_config": resolve(inherits.bulk_ensemble_config),
        "v2_bulk_ensemble_root": resolve(ordering_config.reuse.v2_bulk_ensemble_root),
        "v2_plan_root": resolve(ordering_config.reuse.v2_plan_root),
    }
    expected = manifest.get("inherited_config_sha256") or {}
    for name in (
        "production_campaign_config",
        "surface_ensemble_config",
        "bulk_ensemble_config",
    ):
        path = paths[name]
        if not path.is_file():
            raise RuntimeConfigMismatchError(
                f"the inherited {name} the plan was built from is not at {path}"
            )
        want = str(expected.get(name, ""))
        have = sha256_file(path)
        if want and have != want:
            raise RuntimeConfigMismatchError(
                f"{path} has changed since the plan was built "
                f"(sha256 {have} != recorded {want})"
            )

    bulk_ensemble_root = (
        bulk_root_override
        if bulk_root_override is not None
        else paths["v2_bulk_ensemble_root"]
    )
    return RuntimeConfigs(
        campaign_config=load_campaign_config(paths["production_campaign_config"]),
        surface_config=load_surface_ensemble_config(paths["surface_ensemble_config"]),
        bulk_config=load_bulk_ensemble_config(paths["bulk_ensemble_config"]),
        bulk_ensemble_root=(
            bulk_ensemble_root if bulk_ensemble_root.is_dir() else None
        ),
        paths=paths,
    )
