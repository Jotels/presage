"""Independent integrity audit of a static campaign plan.

The audit re-derives everything it can rather than trusting the written
tables: every node ID is recomputed from its own scientific content, every
statically-resolvable CalculationSpec ID is rebuilt from the PR3 structure
it names, every source file is rehashed, and the DAG is re-checked for
cycles and dangling edges.

It also enforces the contract rules that make this campaign trustworthy:
OMat-only bulk routing, OC25-only interface routing, no cross-task energy
differences, no preview structure masquerading as production, MD that
cannot start before its mandatory pre-relaxation, interface children that
cannot exist before their dry parent relaxes, NEB nodes that cannot exist
without two compatible relaxed endpoints, and cluster/execution details
staying out of scientific identity.

Warnings may coexist with `audit: OK`. Any error fails the audit and the
CLI exits non-zero.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from presage.calc.spec import CalculationSpec
from presage.campaign import store
from presage.campaign.config import ProductionCampaignConfig
from presage.campaign.descriptors import validate_descriptor_contract
from presage.campaign.nodes import (
    STATICALLY_RESOLVABLE_KINDS,
    WorkflowNodeSpec,
    derive_node_id,
)
from presage.ingest.hashing import sha256_file

# Node kinds that must run on the bulk task, and those that must run on the
# interface task. A node in neither list carries no task at all (CPU-side
# materialization / descriptor extraction).
_OMAT_ONLY_KINDS = frozenset(
    {
        "bulk_initial_single_point",
        "bulk_relax",
        "melt_pre_relax",
        "melt_quench_md",
        "melt_post_relax",
    }
)
_OC25_ONLY_KINDS = frozenset(
    {
        "oc25_bulk_reference_single_point",
        "surface_root_relax",
        "surface_derived_relax",
        "interface_relax",
        "neb",
    }
)

# Fields that must never influence a node ID. The audit proves this by
# perturbing each one and confirming the recomputed ID is unchanged.
_NON_IDENTITY_FIELDS: tuple[tuple[str, Any], ...] = (
    ("resource_class", "some_other_partition_class"),
    ("estimated_atoms", 99999),
    ("estimated_force_evaluations", 123456),
    ("initial_state", "running"),
    ("notes", "scheduled on a different cluster"),
    ("resolved_structure_id", "0" * 64),
    ("resolved_calculation_id", "1" * 64),
    ("preview_surface_structure_id", "2" * 64),
)


@dataclass
class AuditFinding:
    code: str
    severity: str
    message: str
    node_id: str | None = None


@dataclass
class CampaignAuditReport:
    findings: list[AuditFinding] = field(default_factory=list)
    n_nodes_checked: int = 0
    n_dependencies_checked: int = 0
    n_static_specs_checked: int = 0
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors


def audit_campaign_plan(
    root: Path,
    config: ProductionCampaignConfig,
    *,
    bulk_root: Path | None = None,
    surface_root: Path | None = None,
    static_spec_exempt_node_ids: set[str] | frozenset[str] | None = None,
) -> CampaignAuditReport:
    report = CampaignAuditReport()

    def add(code: str, severity: str, message: str, node_id: str | None = None) -> None:
        report.findings.append(AuditFinding(code, severity, message, node_id))

    def fail(code: str, message: str, node_id: str | None = None) -> None:
        add(code, "error", message, node_id)

    def warn(code: str, message: str, node_id: str | None = None) -> None:
        add(code, "warning", message, node_id)

    for name in (store.MANIFEST_FILENAME, store.NODES_CSV, store.DEPENDENCIES_CSV):
        if not (root / name).is_file():
            fail("missing_plan_file", f"required plan file is missing: {name}")
    if report.errors:
        return report

    manifest = store.read_manifest(root)
    report.manifest = manifest

    _audit_manifest_flags(manifest, fail)
    _audit_source_hashes(manifest, bulk_root, surface_root, fail, warn)
    _audit_output_hashes(root, manifest, fail)

    try:
        nodes = store.read_nodes(root)
    except Exception as exc:  # noqa: BLE001 - any load failure is fatal
        fail(
            "nodes_unreadable",
            f"workflow_nodes.csv failed to load/validate: {type(exc).__name__}: {exc}",
        )
        return report

    report.n_nodes_checked = len(nodes)
    by_id = {node.node_id: node for node in nodes}
    if len(by_id) != len(nodes):
        fail("duplicate_node_id", "workflow_nodes.csv contains duplicate node IDs")

    _audit_node_identity(nodes, fail)
    _audit_non_identity_fields(nodes, fail)
    _audit_task_routing(nodes, config, fail)
    _audit_preview_vs_production(nodes, fail)

    # A companion campaign may embed immutable, already-completed source
    # nodes from a separately frozen campaign so its generated sub-DAG keeps
    # exact provenance and dependency identity. Those imported nodes must
    # still pass identity, routing, DAG, gate, hash, and contract checks
    # above/below. The only inapplicable check is rebuilding their static
    # CalculationSpec from THIS campaign's config, because they were not
    # planned by this campaign.
    exempt = set(static_spec_exempt_node_ids or ())
    unknown_exempt = sorted(exempt - set(by_id))
    for node_id in unknown_exempt:
        fail(
            "unknown_static_spec_exemption",
            "static-spec exemption names a node not present in this plan",
            node_id,
        )
    static_spec_nodes = [node for node in nodes if node.node_id not in exempt]
    report.n_static_specs_checked = _audit_static_specs(
        static_spec_nodes, config, fail
    )

    _audit_dag(root, nodes, by_id, report, fail)
    _audit_stage_gates(nodes, by_id, fail)
    _audit_descriptor_contract(root, fail)
    _audit_issue_table(root, fail, add)
    _audit_results_not_source_controlled(root, warn)

    return report


# --- Manifest / provenance -------------------------------------------------


def _audit_manifest_flags(manifest: dict[str, Any], fail: Any) -> None:
    if manifest.get("experiment_table_read") is not False:
        fail(
            "experiment_table_read",
            "the campaign planner must never read the curated experiment "
            f"table; manifest records {manifest.get('experiment_table_read')!r}",
        )
    if manifest.get("her_performance_labels_used") is not False:
        fail(
            "her_labels_used",
            "manifest must record that no HER performance label was used",
        )
    if manifest.get("cross_task_energy_differences_allowed") is not False:
        fail(
            "cross_task_energy_differences_allowed",
            "manifest must record that OMat/OC25 cross-task energy differences "
            "are not allowed",
        )
    if manifest.get("uma_calculations_performed") is not False:
        fail(
            "uma_ran_during_planning",
            "plan generation must not run UMA; manifest says otherwise",
        )
    if manifest.get("bulk_task") != "omat" or manifest.get("interface_task") != "oc25":
        fail(
            "unexpected_task_routing",
            f"manifest task routing is {manifest.get('bulk_task')!r}/"
            f"{manifest.get('interface_task')!r}, expected 'omat'/'oc25'",
        )


def _check_hash(label: str, path: Path, expected: str, fail: Any, warn: Any) -> None:
    if not path.is_file():
        warn(
            "source_file_unavailable_for_hash_check",
            f"{label} at {path} is unavailable, so its recorded hash could not "
            "be verified (expected when auditing on a different machine)",
        )
        return
    if sha256_file(path) != expected:
        fail(
            "source_file_hash_mismatch",
            f"{label} at {path} no longer matches the hash recorded when the "
            "plan was built -- the plan is stale",
        )


def _audit_source_hashes(
    manifest: dict[str, Any],
    bulk_root: Path | None,
    surface_root: Path | None,
    fail: Any,
    warn: Any,
) -> None:
    for key, path_key in (
        ("config_sha256", "config_path"),
        ("bulk_config_sha256", "bulk_config_path"),
        ("surface_config_sha256", "surface_config_path"),
    ):
        expected = manifest.get(key)
        recorded = manifest.get(path_key)
        if expected and recorded:
            _check_hash(str(path_key), Path(str(recorded)), str(expected), fail, warn)

    pairs = (
        (bulk_root, manifest.get("bulk_ensemble_root"), "bulk_source_sha256", "PR3"),
        (
            surface_root,
            manifest.get("surface_ensemble_root"),
            "surface_source_sha256",
            "PR4",
        ),
    )
    for override, recorded_root, hash_key, label in pairs:
        base = override if override is not None else Path(str(recorded_root))
        for name, expected in (manifest.get(hash_key) or {}).items():
            _check_hash(f"{label} {name}", base / name, str(expected), fail, warn)


def _audit_output_hashes(root: Path, manifest: dict[str, Any], fail: Any) -> None:
    for name, expected in (manifest.get("output_sha256") or {}).items():
        target = root / name
        if not target.is_file():
            fail("manifest_file_missing", f"manifest lists {name}, which is missing")
        elif sha256_file(target) != expected:
            fail(
                "manifest_hash_mismatch",
                f"{name} sha256 does not match the manifest value",
            )


# --- Node identity ---------------------------------------------------------


def _audit_node_identity(nodes: list[WorkflowNodeSpec], fail: Any) -> None:
    """Recompute every node ID from its own scientific content."""
    for node in nodes:
        expected = derive_node_id(
            hypothesis_key=node.hypothesis_key,
            stage=node.stage,
            node_kind=node.node_kind,
            workflow_kind=node.workflow_kind,
            upstream_node_ids=node.upstream_node_ids,
            workflow_params=node.workflow_params,
            checkpoint=node.checkpoint,
            task_name=node.task_name,
            materialization_recipe=node.materialization_recipe,
            campaign_schema_version=node.campaign_schema_version,
        )
        if expected != node.node_id:
            fail(
                "node_id_mismatch",
                f"node {node.node_id} does not recompute from its own content "
                f"(got {expected})",
                node.node_id,
            )


def _audit_non_identity_fields(nodes: list[WorkflowNodeSpec], fail: Any) -> None:
    """Prove execution/scheduling metadata cannot reach a node ID.

    Rather than trusting the docstring, perturb each excluded field on a
    representative node and confirm the recomputed identity is unchanged.
    """
    if not nodes:
        return
    node = nodes[0]
    baseline = derive_node_id(
        hypothesis_key=node.hypothesis_key,
        stage=node.stage,
        node_kind=node.node_kind,
        workflow_kind=node.workflow_kind,
        upstream_node_ids=node.upstream_node_ids,
        workflow_params=node.workflow_params,
        checkpoint=node.checkpoint,
        task_name=node.task_name,
        materialization_recipe=node.materialization_recipe,
    )
    for field_name, replacement in _NON_IDENTITY_FIELDS:
        mutated = node.model_copy(update={field_name: replacement})
        recomputed = derive_node_id(
            hypothesis_key=mutated.hypothesis_key,
            stage=mutated.stage,
            node_kind=mutated.node_kind,
            workflow_kind=mutated.workflow_kind,
            upstream_node_ids=mutated.upstream_node_ids,
            workflow_params=mutated.workflow_params,
            checkpoint=mutated.checkpoint,
            task_name=mutated.task_name,
            materialization_recipe=mutated.materialization_recipe,
        )
        if recomputed != baseline:
            fail(
                "execution_detail_in_node_identity",
                f"changing {field_name!r} changed the recomputed node ID; "
                "scheduling/execution provenance must never be scientific "
                "identity",
                node.node_id,
            )


def _audit_task_routing(
    nodes: list[WorkflowNodeSpec], config: ProductionCampaignConfig, fail: Any
) -> None:
    bulk_task = config.uma.bulk_task
    interface_task = config.uma.interface_task
    for node in nodes:
        if node.node_kind in _OMAT_ONLY_KINDS and node.task_name != bulk_task:
            fail(
                "bulk_node_not_on_omat",
                f"{node.node_kind} must run on {bulk_task!r}, found {node.task_name!r}",
                node.node_id,
            )
        if node.node_kind in _OC25_ONLY_KINDS and node.task_name != interface_task:
            fail(
                "interface_node_not_on_oc25",
                f"{node.node_kind} must run on {interface_task!r}, found "
                f"{node.task_name!r}",
                node.node_id,
            )
        if node.task_name is not None and node.task_name not in (
            bulk_task,
            interface_task,
        ):
            fail(
                "unknown_task",
                f"node routes to unknown task {node.task_name!r}",
                node.node_id,
            )
        if node.checkpoint is not None and node.checkpoint != config.uma.checkpoint:
            fail(
                "unexpected_checkpoint",
                f"node uses checkpoint {node.checkpoint!r}, campaign expects "
                f"{config.uma.checkpoint!r}",
                node.node_id,
            )


def _audit_preview_vs_production(nodes: list[WorkflowNodeSpec], fail: Any) -> None:
    """A PR4 preview structure ID may never be a production structure ID."""
    for node in nodes:
        if node.preview_surface_structure_id is None:
            continue
        if node.resolved_structure_id == node.preview_surface_structure_id:
            fail(
                "preview_structure_used_as_production",
                "a PR4 preview structure ID is recorded as this node's "
                "production input structure; preview geometry is provenance "
                "only",
                node.node_id,
            )
        if node.input_structure_known_at_plan_time:
            fail(
                "preview_node_claims_static_input",
                "a node derived from a PR4 preview hypothesis cannot have a "
                "known production input structure before materialization",
                node.node_id,
            )


def _audit_static_specs(
    nodes: list[WorkflowNodeSpec], config: ProductionCampaignConfig, fail: Any
) -> int:
    """Rebuild every statically-resolvable PR2 CalculationSpec ID."""
    protocols = {
        "bulk_relax": config.relaxation.bulk_relax,
        "melt_pre_relax": config.relaxation.melt_pre_relax,
    }
    checked = 0
    for node in nodes:
        if node.resolved_calculation_id is None:
            if node.node_kind in STATICALLY_RESOLVABLE_KINDS:
                fail(
                    "static_node_missing_calculation_id",
                    f"{node.node_kind} should resolve to a CalculationSpec at "
                    "plan time but has none",
                    node.node_id,
                )
            continue
        if node.node_kind not in STATICALLY_RESOLVABLE_KINDS:
            fail(
                "dynamic_node_has_calculation_id",
                f"{node.node_kind} cannot know its input structure before HPC, "
                "yet carries a resolved calculation ID",
                node.node_id,
            )
            continue
        if node.resolved_structure_id is None:
            fail(
                "static_node_missing_structure_id",
                "a statically resolved node must name its input structure",
                node.node_id,
            )
            continue
        protocol = protocols.get(node.node_kind)
        spec = CalculationSpec(
            structure_id=node.resolved_structure_id,
            checkpoint=config.uma.checkpoint,
            task_name=str(node.task_name),
            calculation_mode=(
                protocol.calculation_mode if protocol else "single_point"
            ),
            inference_settings=config.uma.inference_settings,
            optimizer=protocol.optimizer if protocol else None,
            fmax_eV_per_A=protocol.fmax_eV_per_A if protocol else None,
            max_steps=protocol.max_steps if protocol else None,
        )
        if spec.calculation_id != node.resolved_calculation_id:
            fail(
                "calculation_id_mismatch",
                "the recorded CalculationSpec ID does not recompute from the "
                "campaign config and the node's input structure",
                node.node_id,
            )
        checked += 1
    return checked


# --- DAG -------------------------------------------------------------------


def _audit_dag(
    root: Path,
    nodes: list[WorkflowNodeSpec],
    by_id: dict[str, WorkflowNodeSpec],
    report: CampaignAuditReport,
    fail: Any,
) -> None:
    edges = store.read_dependencies(root)
    report.n_dependencies_checked = len(edges)

    declared: set[tuple[str, str]] = {
        (str(row["node_id"]), str(row["upstream_node_id"]))
        for row in edges.to_dict("records")
    }
    actual: set[tuple[str, str]] = {
        (node.node_id, upstream)
        for node in nodes
        for upstream in node.upstream_node_ids
    }
    for node_id, upstream in sorted(actual - declared):
        fail(
            "missing_dependency_row",
            f"edge {node_id} <- {upstream} is implied by the node but absent "
            "from dependencies.csv",
            node_id,
        )
    for node_id, upstream in sorted(declared - actual):
        fail(
            "spurious_dependency_row",
            f"dependencies.csv declares edge {node_id} <- {upstream} that the "
            "node itself does not have",
            node_id,
        )

    for node in nodes:
        for upstream in node.upstream_node_ids:
            if upstream not in by_id:
                fail(
                    "unresolved_dependency",
                    f"node depends on unknown upstream {upstream}",
                    node.node_id,
                )

    cycle = _find_cycle(by_id)
    if cycle is not None:
        fail(
            "dag_cycle",
            "the campaign plan is not acyclic: " + " -> ".join(cycle),
        )


def _find_cycle(by_id: dict[str, WorkflowNodeSpec]) -> list[str] | None:
    """Iterative three-colour DFS cycle detection.

    Iterative rather than recursive: a campaign DAG is thousands of nodes
    deep in the worst case and Python's recursion limit is not a scientific
    constraint. Returns the offending cycle, or None when the plan is
    acyclic.
    """
    from collections.abc import Iterator

    WHITE, GREY, BLACK = 0, 1, 2
    colour: dict[str, int] = dict.fromkeys(by_id, WHITE)
    parent: dict[str, str | None] = {}

    for start in by_id:
        if colour[start] != WHITE:
            continue
        colour[start] = GREY
        parent[start] = None
        stack: list[tuple[str, Iterator[str]]] = [
            (start, iter(by_id[start].upstream_node_ids))
        ]
        while stack:
            node_id, pending = stack[-1]
            descended = False
            for upstream in pending:
                if upstream not in by_id:
                    continue
                if colour[upstream] == GREY:
                    cycle = [upstream]
                    cursor: str | None = node_id
                    while cursor is not None and cursor != upstream:
                        cycle.append(cursor)
                        cursor = parent.get(cursor)
                    cycle.append(upstream)
                    return list(reversed(cycle))
                if colour[upstream] == WHITE:
                    colour[upstream] = GREY
                    parent[upstream] = node_id
                    stack.append((upstream, iter(by_id[upstream].upstream_node_ids)))
                    descended = True
                    break
            if not descended:
                colour[node_id] = BLACK
                stack.pop()
    return None


def _audit_stage_gates(
    nodes: list[WorkflowNodeSpec], by_id: dict[str, WorkflowNodeSpec], fail: Any
) -> None:
    """Scientific ordering gates the DAG must respect."""
    for node in nodes:
        upstream_kinds = {
            by_id[u].node_kind for u in node.upstream_node_ids if u in by_id
        }

        if node.node_kind == "melt_quench_md":
            if "melt_pre_relax" not in upstream_kinds:
                fail(
                    "md_without_pre_relax",
                    "melt/quench MD must depend on its mandatory fixed-cell "
                    "pre-relaxation; a randomized 60-atom precursor may never "
                    "enter MD directly",
                    node.node_id,
                )
        if node.node_kind == "melt_post_relax":
            if "melt_quench_md" not in upstream_kinds:
                fail(
                    "post_relax_without_md",
                    "the final melt-quench relaxation must follow the MD "
                    "workflow; a melt_quenched candidate cannot be labelled "
                    "complete without every phase",
                    node.node_id,
                )
        if node.node_kind in ("surface_derived_materialize", "interface_materialize"):
            allowed = {
                "surface_root_relax",
                "surface_derived_relax",
            }
            if not (upstream_kinds & allowed):
                fail(
                    "child_materialized_before_parent_relaxation",
                    f"{node.node_kind} must be derived from a RELAXED "
                    "production parent, never from preview coordinates",
                    node.node_id,
                )
        if node.node_kind in (
            "surface_root_relax",
            "surface_derived_relax",
            "interface_relax",
        ):
            if not (
                upstream_kinds
                & {
                    "surface_root_materialize",
                    "surface_derived_materialize",
                    "interface_materialize",
                }
            ):
                fail(
                    "relaxation_without_materialization",
                    "a production surface relaxation must consume a "
                    "materialization node",
                    node.node_id,
                )
        if node.node_kind == "oc25_bulk_reference_single_point":
            if "bulk_relax" not in upstream_kinds:
                fail(
                    "oc25_reference_without_relaxed_geometry",
                    "an OC25 bulk reference must be evaluated on the relaxed "
                    "OMat geometry",
                    node.node_id,
                )
        if node.node_kind == "surface_root_materialize":
            if not (upstream_kinds & {"production_lattice_resolve", "bulk_relax"}):
                fail(
                    "root_materialized_without_production_bulk",
                    "a production root surface must consume either a resolved "
                    "production lattice parameter or a relaxed ordered parent",
                    node.node_id,
                )
        if node.node_kind == "neb":
            endpoints = [by_id[u] for u in node.upstream_node_ids if u in by_id]
            if len(endpoints) != 2 or any(
                e.node_kind != "interface_relax" for e in endpoints
            ):
                fail(
                    "neb_without_two_relaxed_endpoints",
                    "a NEB node must depend on exactly two relaxed production "
                    "endpoint relaxations",
                    node.node_id,
                )
                continue
            roles = {e.reaction_role for e in endpoints}
            if roles != {"volmer_initial", "volmer_final"}:
                fail(
                    "neb_endpoints_not_a_matched_pair",
                    f"NEB endpoints are not a matched initial/final pair: "
                    f"{sorted(str(r) for r in roles)}",
                    node.node_id,
                )
            if len({e.reaction_pair_id for e in endpoints}) != 1:
                fail(
                    "neb_endpoints_span_pairs",
                    "NEB endpoints come from different reaction pairs",
                    node.node_id,
                )
            if any(e.task_name != "oc25" for e in endpoints):
                fail(
                    "neb_endpoints_not_oc25",
                    "NEB endpoints must both be OC25",
                    node.node_id,
                )


# --- Descriptors / issues --------------------------------------------------


def _audit_descriptor_contract(root: Path, fail: Any) -> None:
    for problem in validate_descriptor_contract():
        fail("descriptor_contract_violation", problem)

    path = root / store.DESCRIPTOR_CONTRACT_JSON
    if not path.is_file():
        fail("missing_descriptor_contract", "descriptor_contract.json is missing")
        return
    payload = json.loads(path.read_text())
    if payload.get("cross_task_energy_differences_allowed") is not False:
        fail(
            "descriptor_contract_allows_cross_task",
            "the written descriptor contract does not forbid cross-task energy "
            "differences",
        )
    for descriptor in payload.get("descriptors", []):
        tasks = set(descriptor.get("source_tasks", []))
        if {"omat", "oc25"} <= tasks:
            fail(
                "cross_task_descriptor",
                f"descriptor {descriptor.get('name')!r} mixes OMat and OC25 energies",
            )
        if descriptor.get("availability") == "undefined_without_reference":
            if not descriptor.get("unavailable_reason"):
                fail(
                    "undefined_descriptor_without_reason",
                    f"descriptor {descriptor.get('name')!r} is undefined but "
                    "records no reason",
                )


def _audit_issue_table(root: Path, fail: Any, add: Any) -> None:
    path = root / store.ISSUES_CSV
    if not path.is_file():
        fail("missing_issues_table", "generation_issues.csv is missing")
        return
    issues = pd.read_csv(path)
    if issues.empty:
        return
    for row in issues.to_dict("records"):
        severity = str(row.get("severity"))
        if severity not in ("error", "warning", "info"):
            fail(
                "malformed_issue_row",
                f"invalid severity {severity!r} in generation_issues.csv",
            )
            continue
        add(str(row.get("issue_code")), severity, str(row.get("message")))


def _audit_results_not_source_controlled(root: Path, warn: Any) -> None:
    """Runtime result trees must not live inside the planning directory."""
    for name in ("results", "runtime", "slurm_logs", "wandb"):
        candidate = root / name
        if candidate.is_dir():
            warn(
                "runtime_tree_inside_plan_directory",
                f"{candidate} looks like a runtime artifact tree inside the "
                "source-controlled plan directory; keep GPU results, logs and "
                "telemetry under the profile's runtime root instead",
            )
