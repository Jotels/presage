"""The v3 execution layer must not move the frozen scientific plan.

Two levels of proof.

FAST, ALWAYS-ON: the small-plan invariants -- node identity, contract
payloads, the descriptor group assignment and a clean audit -- which catch
any accidental change to the planner or to the shared production machinery
the execution layer now reuses.

PRODUCTION-SCALE: the frozen 18,237-node plan itself. It lives in
`.presage_runtime`, which is a runtime artifact and not in the repository,
so those checks skip when it is absent, exactly as the existing
production_v2 reuse test does. Set PRESAGE_RUN_V3_FULL_REBUILD=1 to also
rebuild the production plan from the shipped config and compare it file by
file against the frozen one (a few minutes).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from presage.campaign import store as campaign_store
from presage.ingest.hashing import sha256_file
from presage.ordering import store
from presage.ordering.audit import audit_ordering_plan
from presage.ordering.contract import (
    MATCHING_POLICY,
    V3_DESCRIPTOR_CONTRACT_VERSION,
    v3_contract_payload,
    v3_descriptors,
    validate_v3_contract,
)
from presage.ordering.extract import OWNED_BY_GROUP, implemented_descriptors
from presage.ordering.recipe_bridge import (
    RECIPE_BRIDGE_CONTRACT_VERSION,
    recipe_bridge_payload,
    validate_recipe_bridge_descriptors,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_V3_PLAN = REPO_ROOT / ".presage_runtime" / "ordering_landscape_v3" / "plan"

# The frozen production-scale numbers. These are the campaign; if any of
# them moves, the execution layer has changed the science and the change is
# a defect until a human says otherwise.
FROZEN_N_NODES = 18237
FROZEN_N_GPU_NODES = 12310
FROZEN_N_NEB_NODES = 64
FROZEN_N_HYPOTHESES = 6547
FROZEN_N_REUSE_CANDIDATES = 1037
FROZEN_N_DECLARED_DESCRIPTORS = 107
FROZEN_N_COMPUTABLE_DESCRIPTORS = 105

frozen_plan_only = pytest.mark.skipif(
    not (FROZEN_V3_PLAN / store.MANIFEST_FILENAME).is_file(),
    reason="the frozen v3 plan is a runtime artifact, not in the repository",
)


# --- Contract invariants (always on) ---------------------------------------


def test_the_descriptor_contract_is_unchanged_and_fully_implemented():
    assert validate_v3_contract() == []
    assert V3_DESCRIPTOR_CONTRACT_VERSION == 1
    declarations = v3_descriptors()
    assert len(declarations) == FROZEN_N_DECLARED_DESCRIPTORS
    computable = [d for d in declarations if d.availability == "computed"]
    assert len(computable) == FROZEN_N_COMPUTABLE_DESCRIPTORS
    assert implemented_descriptors() == {d.name for d in computable}
    assert sum(len(v) for v in OWNED_BY_GROUP.values()) == (
        FROZEN_N_COMPUTABLE_DESCRIPTORS
    )


def test_the_recipe_bridge_contract_is_unchanged_and_still_declarative():
    assert validate_recipe_bridge_descriptors() == []
    assert RECIPE_BRIDGE_CONTRACT_VERSION == 1
    bridge = {d["name"] for d in recipe_bridge_payload()["recipe_bridge_descriptors"]}
    assert len(bridge) == 3
    assert not (bridge & implemented_descriptors())


def test_the_matching_policy_is_unchanged_and_enforceable():
    from presage.ordering.extract import MatchContext, _axis_problem

    assert MATCHING_POLICY
    axes = {axis for policy in MATCHING_POLICY.values() for axis in policy}
    for axis in sorted(axes):
        # Every declared axis has a real check; an unknown one raises.
        _axis_problem(
            axis,
            MatchContext("a", None, "oc25"),
            MatchContext("b", None, "oc25"),
        )


def test_the_small_plan_still_audits_clean_and_keeps_its_node_ids(tmp_path):
    """The shared refactors must not move even a small plan's identities."""
    from presage.ordering.store import write_ordering_plan
    from tests.ordering_helpers import build_small_plan

    (tmp_path / "a").mkdir(parents=True, exist_ok=True)
    (tmp_path / "b").mkdir(parents=True, exist_ok=True)
    first, config_path, _ledger = build_small_plan(tmp_path / "a")
    second, _c, _l = build_small_plan(tmp_path / "b")
    assert [n.node_id for n in first.nodes] == [n.node_id for n in second.nodes]

    root = tmp_path / "plan"
    write_ordering_plan(root=root, plan=first, config_path=config_path, force=True)
    report = audit_ordering_plan(root)
    assert report.ok, [f.message for f in report.errors]
    assert not report.warnings


# --- The frozen production plan --------------------------------------------


@frozen_plan_only
def test_the_frozen_plan_still_has_its_exact_production_counts():
    manifest = store.read_manifest(FROZEN_V3_PLAN)
    assert manifest["campaign_kind"] == "ordering_landscape_v3"
    assert manifest["n_nodes"] == FROZEN_N_NODES
    assert manifest["n_hypotheses"] == FROZEN_N_HYPOTHESES
    assert manifest["caps"]["n_gpu_nodes"] == FROZEN_N_GPU_NODES
    assert manifest["caps"]["n_neb_nodes"] == FROZEN_N_NEB_NODES
    assert manifest["reuse"]["n_reused_nodes"] == FROZEN_N_REUSE_CANDIDATES
    assert manifest["descriptor_contract_version"] == V3_DESCRIPTOR_CONTRACT_VERSION
    assert manifest["recipe_bridge_contract_version"] == RECIPE_BRIDGE_CONTRACT_VERSION

    nodes = pd.read_csv(FROZEN_V3_PLAN / campaign_store.NODES_CSV)
    assert len(nodes) == FROZEN_N_NODES
    assert len(set(nodes["node_id"])) == FROZEN_N_NODES
    assert int((nodes["node_kind"] == "neb").sum()) == FROZEN_N_NEB_NODES


@frozen_plan_only
def test_the_frozen_plan_files_still_match_their_recorded_hashes():
    manifest = store.read_manifest(FROZEN_V3_PLAN)
    for name, digest in sorted(manifest["output_sha256"].items()):
        path = FROZEN_V3_PLAN / name
        assert path.is_file(), name
        assert sha256_file(path) == digest, name


@frozen_plan_only
def test_the_frozen_plan_still_audits_clean():
    report = audit_ordering_plan(FROZEN_V3_PLAN)
    assert not report.errors, [f.message for f in report.errors]
    assert not report.warnings, [f.message for f in report.warnings]
    assert report.n_nodes_checked == FROZEN_N_NODES


@frozen_plan_only
def test_the_frozen_contract_payloads_still_agree_with_the_declarations():
    frozen = json.loads((FROZEN_V3_PLAN / store.CONTRACT_JSON).read_text())
    current = v3_contract_payload(frozen["thermal_accessibility"]["temperatures_K"])
    assert frozen == current
    bridge = json.loads((FROZEN_V3_PLAN / store.RECIPE_BRIDGE_JSON).read_text())
    assert bridge == recipe_bridge_payload()


@frozen_plan_only
def test_the_frozen_plan_declares_exactly_the_groups_this_extractor_owns():
    from presage.ordering.extract import V3Index, validate_group_assignment

    index = V3Index(
        plan_root=FROZEN_V3_PLAN, results_root=Path("/nonexistent-results-root")
    )
    validate_group_assignment(index)
    assert len(index.contract["descriptors"]) == FROZEN_N_DECLARED_DESCRIPTORS


@frozen_plan_only
def test_the_whole_frozen_plan_renders_and_schedules_every_node_exactly_once(
    tmp_path,
):
    """A real local render of the production DAG. Submits nothing."""
    from presage.campaign.slurm import load_slurm_profile
    from presage.ordering.slurm import render
    from tests.ordering_execution_helpers import slurm_profile_for_v3

    nodes = campaign_store.read_nodes(FROZEN_V3_PLAN)
    assert len(nodes) == FROZEN_N_NODES
    summary = render(
        plan_root=FROZEN_V3_PLAN,
        nodes=nodes,
        profile=load_slurm_profile(slurm_profile_for_v3(tmp_path)),
        output_root=tmp_path / "slurm",
        results_root=tmp_path / "results",
    )
    assert summary["sbatch_invoked"] is False
    assert summary["n_nodes_total"] == FROZEN_N_NODES
    assert summary["n_nodes_bundled"] == FROZEN_N_NODES
    assert summary["node_disposition"]["scheduled"] == FROZEN_N_NODES
    assert summary["dependency_type"] == "afterany"
    assert summary["stage_g_is_mandatory"] is True

    scheduled: list[str] = []
    neb_tasks = 0
    for job in summary["jobs"]:
        manifest = json.loads(Path(job["bundle_manifest_path"]).read_text())
        for bundle in manifest["bundles"]:
            scheduled.extend(bundle["node_ids"])
        if job["resource_class"] == "oc25_neb":
            neb_tasks += job["n_array_tasks"]
    assert len(scheduled) == len(set(scheduled)) == FROZEN_N_NODES
    assert neb_tasks == FROZEN_N_NEB_NODES


@pytest.mark.skipif(
    os.environ.get("PRESAGE_RUN_V3_FULL_REBUILD") != "1",
    reason="set PRESAGE_RUN_V3_FULL_REBUILD=1 to rebuild the production plan",
)
@frozen_plan_only
def test_rebuilding_the_production_plan_reproduces_the_frozen_one_byte_for_byte(
    tmp_path,
):
    from presage.ordering.config import load_ordering_config
    from presage.ordering.inputs import InputLedger
    from presage.ordering.plan import build_ordering_plan, load_plan_inputs
    from presage.ordering.store import write_ordering_plan

    config_path = REPO_ROOT / "configs" / "ordering_landscape_v3.yaml"
    config = load_ordering_config(config_path)
    ledger = InputLedger(tuple(config.anti_leakage.forbidden_input_path_fragments))
    inputs = load_plan_inputs(config, ledger=ledger, base=REPO_ROOT)
    plan = build_ordering_plan(inputs, ledger=ledger)
    rebuilt = tmp_path / "rebuilt"
    manifest = write_ordering_plan(
        root=rebuilt, plan=plan, config_path=config_path, force=True
    )
    frozen = store.read_manifest(FROZEN_V3_PLAN)
    assert manifest["n_nodes"] == frozen["n_nodes"] == FROZEN_N_NODES
    assert manifest["output_sha256"] == frozen["output_sha256"]
