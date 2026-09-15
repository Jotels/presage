"""Campaign-plan audit: tamper detection and contract enforcement."""

from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

from presage.campaign import store
from presage.campaign.audit import audit_campaign_plan


@pytest.fixture
def plan_copy(small_campaign_plan, tmp_path):
    """A writable copy, so tampering never mutates the shared fixture."""
    root = tmp_path / "campaign"
    shutil.copytree(small_campaign_plan["root"], root)
    return {
        "root": root,
        "config": small_campaign_plan["config"],
        "bulk_root": small_campaign_plan["bulk_root"],
        "surface_root": small_campaign_plan["surface_root"],
    }


def _audit(plan):
    return audit_campaign_plan(
        plan["root"],
        plan["config"],
        bulk_root=plan["bulk_root"],
        surface_root=plan["surface_root"],
    )


def _codes(report):
    return {finding.code for finding in report.errors}


def _rewrite_nodes(root, frame):
    frame.to_csv(root / store.NODES_CSV, index=False)
    manifest = store.read_manifest(root)
    from presage.ingest.hashing import sha256_file

    manifest["output_sha256"][store.NODES_CSV] = sha256_file(root / store.NODES_CSV)
    store.manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))


# --- Clean plan -----------------------------------------------------------


def test_a_freshly_built_plan_passes(plan_copy):
    report = _audit(plan_copy)
    assert report.ok, [f"{f.code}: {f.message}" for f in report.errors]
    assert report.n_nodes_checked > 0
    assert report.n_static_specs_checked > 0
    assert report.n_dependencies_checked > 0


def test_audit_recomputes_every_node_id(plan_copy):
    report = _audit(plan_copy)
    assert "node_id_mismatch" not in _codes(report)


def test_audit_without_the_ensembles_warns_rather_than_failing(
    small_campaign_plan, tmp_path
):
    root = tmp_path / "campaign"
    shutil.copytree(small_campaign_plan["root"], root)
    report = audit_campaign_plan(
        root, small_campaign_plan["config"], bulk_root=None, surface_root=None
    )
    assert report.ok


# --- Tampering ------------------------------------------------------------


def test_missing_plan_file_is_fatal(plan_copy):
    (plan_copy["root"] / store.NODES_CSV).unlink()
    report = _audit(plan_copy)
    assert "missing_plan_file" in _codes(report)


def test_a_tampered_node_id_is_detected(plan_copy):
    frame = pd.read_csv(plan_copy["root"] / store.NODES_CSV)
    frame.loc[0, "node_id"] = "0" * 64
    _rewrite_nodes(plan_copy["root"], frame)
    report = _audit(plan_copy)
    assert "nodes_unreadable" in _codes(report) or "node_id_mismatch" in _codes(report)


def test_a_tampered_workflow_parameter_is_detected(plan_copy):
    frame = pd.read_csv(plan_copy["root"] / store.NODES_CSV)
    index = frame.index[frame["workflow_kind"] == "relaxation"][0]
    frame.loc[index, "workflow_params_json"] = json.dumps({"max_steps": 1})
    _rewrite_nodes(plan_copy["root"], frame)
    report = _audit(plan_copy)
    assert _codes(report)


def test_a_tampered_source_hash_is_detected(plan_copy):
    manifest = store.read_manifest(plan_copy["root"])
    manifest["bulk_source_sha256"]["structures.csv"] = "0" * 64
    store.manifest_path(plan_copy["root"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    report = _audit(plan_copy)
    assert "source_file_hash_mismatch" in _codes(report)


def test_a_tampered_output_hash_is_detected(plan_copy):
    manifest = store.read_manifest(plan_copy["root"])
    manifest["output_sha256"][store.DEPENDENCIES_CSV] = "0" * 64
    store.manifest_path(plan_copy["root"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    report = _audit(plan_copy)
    assert "manifest_hash_mismatch" in _codes(report)


def test_a_manifest_claiming_the_experiment_table_was_read_is_fatal(plan_copy):
    manifest = store.read_manifest(plan_copy["root"])
    manifest["experiment_table_read"] = True
    store.manifest_path(plan_copy["root"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    report = _audit(plan_copy)
    assert "experiment_table_read" in _codes(report)


def test_a_manifest_allowing_cross_task_differences_is_fatal(plan_copy):
    manifest = store.read_manifest(plan_copy["root"])
    manifest["cross_task_energy_differences_allowed"] = True
    store.manifest_path(plan_copy["root"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    report = _audit(plan_copy)
    assert "cross_task_energy_differences_allowed" in _codes(report)


def test_routing_a_bulk_node_to_oc25_is_fatal(plan_copy):
    """Task is part of node identity, so re-routing a bulk node to OC25 is
    caught by the self-validating node model before the routing check even
    runs -- either way it is fatal."""
    frame = pd.read_csv(plan_copy["root"] / store.NODES_CSV)
    index = frame.index[frame["node_kind"] == "bulk_relax"][0]
    frame.loc[index, "task_name"] = "oc25"
    _rewrite_nodes(plan_copy["root"], frame)
    report = _audit(plan_copy)
    assert not report.ok
    assert _codes(report) & {
        "bulk_node_not_on_omat",
        "node_id_mismatch",
        "nodes_unreadable",
    }


def test_task_routing_check_catches_a_self_consistent_bad_route(
    small_campaign_plan, tmp_path
):
    """A node that is internally consistent but routes bulk physics to OC25
    is still rejected by the task-routing audit."""
    from presage.campaign.audit import _audit_task_routing
    from presage.campaign.nodes import build_node

    smuggled = build_node(
        hypothesis_key="bulk/sqs/deadbeef/relax",
        stage="A",
        node_kind="bulk_relax",
        workflow_kind="relaxation",
        workflow_params={"max_steps": 5},
        checkpoint="uma-s-1p2p1",
        task_name="oc25",
    )
    failures: list[str] = []
    _audit_task_routing(
        [smuggled],
        small_campaign_plan["config"],
        lambda code, message, node_id=None: failures.append(code),
    )
    assert "bulk_node_not_on_omat" in failures


def test_a_preview_structure_labelled_as_production_is_fatal(plan_copy):
    frame = pd.read_csv(plan_copy["root"] / store.NODES_CSV)
    candidates = frame.index[frame["preview_surface_structure_id"].notna()]
    index = candidates[0]
    frame.loc[index, "resolved_structure_id"] = frame.loc[
        index, "preview_surface_structure_id"
    ]
    _rewrite_nodes(plan_copy["root"], frame)
    report = _audit(plan_copy)
    assert "preview_structure_used_as_production" in _codes(report)


def test_a_dynamic_node_claiming_a_calculation_id_is_fatal(plan_copy):
    frame = pd.read_csv(plan_copy["root"] / store.NODES_CSV)
    index = frame.index[frame["node_kind"] == "interface_relax"][0]
    frame.loc[index, "resolved_calculation_id"] = "a" * 64
    _rewrite_nodes(plan_copy["root"], frame)
    report = _audit(plan_copy)
    assert "dynamic_node_has_calculation_id" in _codes(report)


def test_a_wrong_static_calculation_id_is_fatal(plan_copy):
    frame = pd.read_csv(plan_copy["root"] / store.NODES_CSV)
    index = frame.index[frame["node_kind"] == "bulk_relax"][0]
    frame.loc[index, "resolved_calculation_id"] = "b" * 64
    _rewrite_nodes(plan_copy["root"], frame)
    report = _audit(plan_copy)
    assert "calculation_id_mismatch" in _codes(report)


def test_a_spurious_dependency_row_is_detected(plan_copy):
    edges = pd.read_csv(plan_copy["root"] / store.DEPENDENCIES_CSV)
    extra = edges.iloc[[0]].copy()
    extra["upstream_node_id"] = "c" * 64
    edges = pd.concat([edges, extra], ignore_index=True)
    edges.to_csv(plan_copy["root"] / store.DEPENDENCIES_CSV, index=False)
    manifest = store.read_manifest(plan_copy["root"])
    from presage.ingest.hashing import sha256_file

    manifest["output_sha256"][store.DEPENDENCIES_CSV] = sha256_file(
        plan_copy["root"] / store.DEPENDENCIES_CSV
    )
    store.manifest_path(plan_copy["root"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    report = _audit(plan_copy)
    assert "spurious_dependency_row" in _codes(report)


def test_a_cross_task_descriptor_in_the_written_contract_is_fatal(plan_copy):
    path = plan_copy["root"] / store.DESCRIPTOR_CONTRACT_JSON
    payload = json.loads(path.read_text())
    payload["descriptors"].append(
        {
            "name": "illegal_cross_task",
            "stage": "F",
            "formula": "E_oc25 - E_omat",
            "units": "eV",
            "safety_class": "reference_safe",
            "availability": "computed",
            "source_tasks": ["oc25", "omat"],
            "source_node_kinds": [],
            "reference_class": "bogus",
            "requires_same_composition": False,
            "requires_same_cell": False,
            "unavailable_reason": None,
            "notes": "deliberately invalid",
        }
    )
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    manifest = store.read_manifest(plan_copy["root"])
    from presage.ingest.hashing import sha256_file

    manifest["output_sha256"][store.DESCRIPTOR_CONTRACT_JSON] = sha256_file(path)
    store.manifest_path(plan_copy["root"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    report = _audit(plan_copy)
    assert "cross_task_descriptor" in _codes(report)


def test_a_runtime_results_tree_inside_the_plan_directory_warns(plan_copy):
    (plan_copy["root"] / "results").mkdir()
    report = _audit(plan_copy)
    assert report.ok
    assert any(f.code == "runtime_tree_inside_plan_directory" for f in report.warnings)
