"""Independent audit of a written v3 ordering-landscape plan.

Reuses the production audit's identity, DAG and hash machinery unchanged
-- every node ID is recomputed from its own content, execution fields are
proven not to reach identity, every edge is cross-checked, cycles are
rejected -- and adds the v3-specific gates: the anti-leakage assertions,
the caps, OC25-only routing of the new node kinds, migration NEBs that
depend on exactly two matched atom-preserving endpoints, and the
descriptor contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from presage.campaign import store as campaign_store
from presage.campaign.audit import (
    AuditFinding,
    CampaignAuditReport,
    _audit_dag,
    _audit_node_identity,
    _audit_non_identity_fields,
    _audit_output_hashes,
)
from presage.campaign.nodes import WorkflowNodeSpec
from presage.ordering import store
from presage.ordering.contract import validate_v3_contract
from presage.ordering.recipe_bridge import (
    recipe_bridge_payload,
    validate_recipe_bridge_descriptors,
)

_REQUIRED_FALSE: tuple[str, ...] = (
    "experiment_outcomes_read",
    "experiment_table_read",
    "her_performance_labels_used",
    "targets_optimized_against_performance",
    "new_uma_results_read_during_planning",
    "v2_results_read",
    "cross_task_energy_differences_allowed",
    "uma_calculations_performed",
    "slurm_submission_performed",
    "production_v2_mutated",
)

# Machine-readable provenance the manifest must carry, with the value each
# field is required to hold. v3's emphasis WAS informed by retrospective
# analysis; what must stay false is any ability to READ an outcome.
_REQUIRED_PROVENANCE: dict[str, bool] = {
    "informed_by_retrospective_historical_observations": True,
    "historical_outcome_files_readable_by_planner": False,
    "historical_outcome_files_readable_by_execution": False,
    "historical_outcome_files_readable_by_descriptor_generation": False,
    "refitting_v3_descriptors_against_historical_outcomes_is_exploratory_only": True,
    "prospective_loom_validation_required": True,
}

_OMAT_ONLY = frozenset({"bulk_initial_single_point", "bulk_relax"})
_OC25_ONLY = frozenset(
    {
        "oc25_bulk_reference_single_point",
        "surface_root_relax",
        "surface_derived_single_point",
        "surface_derived_relax",
        "interface_relax",
        "neb",
    }
)


def audit_ordering_plan(root: Path) -> CampaignAuditReport:
    report = CampaignAuditReport()

    def add(code: str, severity: str, message: str, node_id: str | None = None) -> None:
        report.findings.append(AuditFinding(code, severity, message, node_id))

    def fail(code: str, message: str, node_id: str | None = None) -> None:
        add(code, "error", message, node_id)

    for name in (
        store.MANIFEST_FILENAME,
        campaign_store.NODES_CSV,
        campaign_store.DEPENDENCIES_CSV,
        store.SUMMARY_JSON,
        store.REUSE_JSON,
        store.RECIPE_BRIDGE_JSON,
    ):
        if not (root / name).is_file():
            fail("missing_plan_file", f"required plan file is missing: {name}")
    if report.errors:
        return report

    manifest = store.read_manifest(root)
    report.manifest = manifest
    for flag in _REQUIRED_FALSE:
        if manifest.get(flag) is not False:
            fail(
                flag, f"manifest must record {flag}=false; found {manifest.get(flag)!r}"
            )
    if manifest.get("bulk_task") != "omat" or manifest.get("interface_task") != "oc25":
        fail("unexpected_task_routing", "manifest task routing is not omat/oc25")

    provenance = manifest.get("scientific_provenance") or {}
    if not provenance:
        fail(
            "missing_scientific_provenance",
            "the manifest must record how v3's hypotheses came to be",
        )
    for field, expected in _REQUIRED_PROVENANCE.items():
        if provenance.get(field) is not expected:
            fail(
                "scientific_provenance_mismatch",
                f"scientific_provenance.{field} must be {expected}; found "
                f"{provenance.get(field)!r}",
            )
    if len(provenance.get("mechanistic_chain") or []) < 2:
        fail(
            "missing_mechanistic_chain",
            "the manifest must name the mechanistic chain v3 interrogates",
        )

    forbidden = [str(f) for f in manifest.get("forbidden_input_path_fragments") or []]
    for record in manifest.get("inputs_read") or []:
        path = str(record.get("path", ""))
        for fragment in forbidden:
            if fragment in path:
                fail(
                    "forbidden_input_recorded",
                    f"manifest records reading {path}, which matches {fragment!r}",
                )

    _audit_output_hashes(root, manifest, fail)
    _audit_recipe_bridge_contract(root, manifest, fail)

    try:
        nodes = campaign_store.read_nodes(root)
    except Exception as exc:  # noqa: BLE001 - any load failure is fatal
        fail("nodes_unreadable", f"workflow_nodes.csv failed to load: {exc}")
        return report
    report.n_nodes_checked = len(nodes)
    by_id = {node.node_id: node for node in nodes}
    if len(by_id) != len(nodes):
        fail("duplicate_node_id", "workflow_nodes.csv contains duplicate node IDs")

    _audit_node_identity(nodes, fail)
    _audit_non_identity_fields(nodes, fail)
    _audit_routing(nodes, fail)
    _audit_dag(root, nodes, by_id, report, fail)
    _audit_gates(nodes, by_id, fail)
    _audit_caps(manifest, nodes, fail)
    for problem in validate_v3_contract():
        fail("descriptor_contract_violation", problem)
    for problem in validate_recipe_bridge_descriptors():
        fail("recipe_bridge_contract_violation", problem)
    if manifest.get("recipe_bridge_contract_version") is None:
        fail(
            "missing_recipe_bridge_contract_version",
            "the manifest must record recipe_bridge_contract_version",
        )
    if int(manifest.get("n_nodes", -1)) != len(nodes):
        fail(
            "manifest_node_count_mismatch", "manifest n_nodes disagrees with the table"
        )
    return report


def _audit_recipe_bridge_contract(
    root: Path, manifest: dict[str, Any], fail: Any
) -> None:
    """The frozen `recipe_bridge_contract_v3.json` must be BOTH byte-identical
    to what `output_sha256` recorded (already checked by
    `_audit_output_hashes`) AND, independently, equal to what
    `recipe_bridge_payload()` produces from the code running THIS audit.
    The hash check alone only proves the file has not changed since it was
    written; this proves the frozen artifact still agrees with the current
    declared recipe-bridge contract, so a code change that silently altered
    the contract without regenerating the plan is caught here rather than
    only at the next `build`.
    """
    path = root / store.RECIPE_BRIDGE_JSON
    if not path.is_file():
        return  # already reported by the missing-plan-file / hash checks
    try:
        on_disk = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        fail("recipe_bridge_contract_unreadable", f"{store.RECIPE_BRIDGE_JSON}: {exc}")
        return
    live = recipe_bridge_payload()
    if on_disk != live:
        fail(
            "recipe_bridge_contract_stale",
            f"{store.RECIPE_BRIDGE_JSON} does not match "
            "presage.ordering.recipe_bridge.recipe_bridge_payload() computed from "
            "the current code -- the frozen recipe-bridge contract has drifted "
            "from its declaration; regenerate the plan",
        )
    recorded_version = manifest.get("recipe_bridge_contract_version")
    on_disk_version = on_disk.get("recipe_bridge_contract_version")
    if recorded_version is not None and recorded_version != on_disk_version:
        fail(
            "recipe_bridge_contract_version_mismatch",
            f"manifest records recipe_bridge_contract_version={recorded_version!r} "
            f"but {store.RECIPE_BRIDGE_JSON} records {on_disk_version!r}",
        )


def _audit_routing(nodes: list[WorkflowNodeSpec], fail: Any) -> None:
    for node in nodes:
        if node.node_kind in _OMAT_ONLY and node.task_name != "omat":
            fail(
                "bulk_not_omat",
                f"{node.node_kind} routed to {node.task_name}",
                node.node_id,
            )
        if node.node_kind in _OC25_ONLY and node.task_name != "oc25":
            fail(
                "interface_not_oc25",
                f"{node.node_kind} routed to {node.task_name}",
                node.node_id,
            )
        if node.workflow_kind in ("materialize", "descriptor") and node.task_name:
            fail(
                "cpu_node_with_task",
                "a CPU node must not carry a UMA task",
                node.node_id,
            )
        if node.preview_geometry_source and node.resolved_structure_id is not None:
            fail(
                "preview_labelled_production",
                "a preview-derived node claims a resolved production structure",
                node.node_id,
            )


def _audit_gates(
    nodes: list[WorkflowNodeSpec], by_id: dict[str, WorkflowNodeSpec], fail: Any
) -> None:
    clean_neb_keys = {
        node.hypothesis_key
        for node in nodes
        if node.node_kind == "neb"
        and not node.workflow_params.get("oxygen_conditioned")
    }
    for node in nodes:
        upstream = [by_id[u] for u in node.upstream_node_ids if u in by_id]
        kinds = {u.node_kind for u in upstream}
        if node.node_kind == "surface_root_materialize" and not (
            kinds & {"production_lattice_resolve", "bulk_relax"}
        ):
            fail(
                "root_without_production_bulk",
                "root lacks a production bulk",
                node.node_id,
            )
        if node.node_kind in ("surface_derived_materialize", "interface_materialize"):
            allowed_parents = {"surface_root_relax", "surface_derived_relax"}
            if (
                (node.materialization_recipe or {}).get("kind")
                == "rumpling_amplitude_reference"
            ):
                # Targeted v4 constrained references may derive directly
                # from an already-relaxed interface state (Volmer, O-covered,
                # or explicit-water) so that exactly the same chemistry is
                # retained while only the top-metal z amplitude is changed.
                allowed_parents.add("interface_relax")
            if not (kinds & allowed_parents):
                fail(
                    "child_before_parent_relaxation",
                    f"{node.node_kind} must derive from a RELAXED parent",
                    node.node_id,
                )
        if node.node_kind in (
            "surface_root_relax",
            "surface_derived_relax",
            "surface_derived_single_point",
            "interface_relax",
        ):
            if not (
                kinds
                & {
                    "surface_root_materialize",
                    "surface_derived_materialize",
                    "interface_materialize",
                }
            ):
                fail(
                    "calculation_without_materialization",
                    "a surface calculation must consume a materialization node",
                    node.node_id,
                )
        if node.node_kind in ("bulk_initial_single_point", "bulk_relax"):
            if node.resolved_calculation_id is None and not (
                kinds & {"bulk_sqs_materialize", "bulk_distort_materialize"}
            ):
                fail(
                    "dynamic_bulk_without_materialization",
                    "a dynamic bulk node must consume an SQS or distortion "
                    "materialization",
                    node.node_id,
                )
        if node.node_kind == "bulk_distort_materialize":
            if "bulk_sqs_materialize" not in kinds:
                fail(
                    "distortion_without_crystalline_parent",
                    "a distorted cell must be built from its crystalline SQS "
                    "parent's materialization",
                    node.node_id,
                )
            recipe = node.materialization_recipe or {}
            if recipe.get("apply_to") != "generated_unrelaxed_sqs_parent":
                fail(
                    "distortion_applied_to_wrong_parent_state",
                    "the frozen distortion grammar applies to the GENERATED "
                    "parent, not a relaxed one",
                    node.node_id,
                )
            if recipe.get("preserve_composition") is not True:
                fail(
                    "distortion_does_not_preserve_composition",
                    "a distorted cell must preserve its parent's composition",
                    node.node_id,
                )
        if (
            node.node_kind == "oc25_bulk_reference_single_point"
            and "bulk_relax" not in kinds
        ):
            fail(
                "oc25_reference_without_relaxed_geometry",
                "needs a bulk relax",
                node.node_id,
            )
        if node.node_kind == "neb":
            if len(upstream) != 2 or any(
                u.node_kind != "surface_derived_relax" for u in upstream
            ):
                fail(
                    "neb_without_two_relaxed_endpoints",
                    "a migration NEB must depend on exactly two relaxed endpoints",
                    node.node_id,
                )
                continue
            roles = {u.reaction_role for u in upstream}
            if roles != {"migration_initial", "migration_final"}:
                fail(
                    "neb_endpoints_not_matched",
                    f"roles {sorted(map(str, roles))}",
                    node.node_id,
                )
            if len({u.reaction_pair_id for u in upstream}) != 1:
                fail(
                    "neb_endpoints_span_pairs",
                    "endpoints from different events",
                    node.node_id,
                )
            if node.workflow_params.get("path_family") != "vacancy_mediated_migration":
                fail(
                    "neb_not_migration_family",
                    "v3 NEBs are migration paths",
                    node.node_id,
                )
            if node.workflow_params.get("oxygen_conditioned"):
                counterpart = node.workflow_params.get("clean_neb_hypothesis_key")
                if counterpart not in clean_neb_keys:
                    fail(
                        "oxygen_neb_without_clean_counterpart",
                        "an oxygen-conditioned migration NEB must name a planned "
                        f"CLEAN migration NEB to difference against; got "
                        f"{counterpart!r}",
                        node.node_id,
                    )


def _audit_caps(
    manifest: dict[str, Any], nodes: list[WorkflowNodeSpec], fail: Any
) -> None:
    caps = manifest.get("caps") or {}
    limits = caps.get("limits") or {}
    n_gpu = sum(1 for n in nodes if n.is_gpu_workflow)
    n_neb = sum(1 for n in nodes if n.workflow_kind == "neb")
    if int(caps.get("n_gpu_nodes", -1)) != n_gpu:
        fail(
            "cap_count_mismatch",
            f"manifest GPU count {caps.get('n_gpu_nodes')} != {n_gpu}",
        )
    if limits.get("max_total_gpu_nodes") is not None and n_gpu > int(
        limits["max_total_gpu_nodes"]
    ):
        fail("gpu_cap_exceeded", f"{n_gpu} GPU nodes exceed the recorded cap")
    if limits.get("max_neb_nodes") is not None and n_neb > int(limits["max_neb_nodes"]):
        fail("neb_cap_exceeded", f"{n_neb} NEB nodes exceed the recorded cap")
