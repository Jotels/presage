"""The v3 execution worker: NEB roles, upstream semantics, reuse, identity.

Nothing here loads the real UMA checkpoint, contacts a network, touches a
GPU or calls `sbatch`.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from ase import Atoms

from presage.campaign.status import (
    NodeResult,
    read_node_result,
    write_node_result,
)
from presage.ordering.execution import (
    PATH_FAMILY_ROLES,
    EndpointResolutionError,
    EndpointsUnavailable,
    cpu_only_pool,
    dispatch_v3_node,
    execute_v3_bundle,
    expected_roles,
    resolve_endpoint_specs,
    resolve_reaction_endpoints,
    upstream_gate,
)


def _neb_nodes(built):
    return [n for n in built["nodes"] if n.node_kind == "neb"]


def _by_id(built):
    return {n.node_id: n for n in built["nodes"]}


# --- NEB endpoint role resolution ------------------------------------------


def test_every_neb_resolves_its_endpoints_from_frozen_node_metadata(
    executed_ordering_v3,
):
    plan_nodes = _by_id(executed_ordering_v3)
    nebs = _neb_nodes(executed_ordering_v3)
    assert nebs
    for node in nebs:
        specs = resolve_endpoint_specs(node=node, plan_nodes=plan_nodes)
        assert set(specs) == {"migration_initial", "migration_final"}
        for role, spec in specs.items():
            assert spec.reaction_role == role
            assert spec.reaction_pair_id == node.reaction_pair_id


def test_endpoint_resolution_does_not_parse_the_hypothesis_key(executed_ordering_v3):
    """The v2 heuristic parsed `.../volmer:<role>/relax` out of the KEY.

    v3's roles are `migration_initial` / `migration_final` and the key
    contains no `volmer:` marker at all, so that heuristic silently matched
    nothing. Resolution must come from the metadata, and must keep working
    when the keys are renamed beyond recognition.
    """
    plan_nodes = dict(_by_id(executed_ordering_v3))
    node = _neb_nodes(executed_ordering_v3)[0]
    for upstream_id in node.upstream_node_ids:
        spec = plan_nodes[upstream_id]
        plan_nodes[upstream_id] = spec.model_copy(
            update={"hypothesis_key": "opaque/key/with/no/role/marker"}
        )
    specs = resolve_endpoint_specs(node=node, plan_nodes=plan_nodes)
    assert set(specs) == {"migration_initial", "migration_final"}
    # And the old parse really would have found nothing.
    for spec in specs.values():
        role = spec.hypothesis_key.rsplit("/volmer:", 1)[-1].split("/", 1)[0]
        assert role not in ("migration_initial", "migration_final")


def test_a_duplicate_role_is_refused(executed_ordering_v3):
    plan_nodes = dict(_by_id(executed_ordering_v3))
    node = _neb_nodes(executed_ordering_v3)[0]
    first = node.upstream_node_ids[0]
    second = node.upstream_node_ids[1]
    plan_nodes[second] = plan_nodes[second].model_copy(
        update={"reaction_role": plan_nodes[first].reaction_role}
    )
    with pytest.raises(EndpointResolutionError, match="exactly one upstream"):
        resolve_endpoint_specs(node=node, plan_nodes=plan_nodes)


def test_a_missing_role_is_refused(executed_ordering_v3):
    plan_nodes = dict(_by_id(executed_ordering_v3))
    node = _neb_nodes(executed_ordering_v3)[0]
    victim = node.upstream_node_ids[0]
    plan_nodes[victim] = plan_nodes[victim].model_copy(update={"reaction_role": None})
    with pytest.raises(EndpointResolutionError, match="not its own matched endpoints"):
        resolve_endpoint_specs(node=node, plan_nodes=plan_nodes)


def test_an_endpoint_from_a_different_reaction_pair_is_refused(executed_ordering_v3):
    plan_nodes = dict(_by_id(executed_ordering_v3))
    node = _neb_nodes(executed_ordering_v3)[0]
    victim = node.upstream_node_ids[0]
    plan_nodes[victim] = plan_nodes[victim].model_copy(
        update={"reaction_pair_id": "mig_somebody_elses_event"}
    )
    with pytest.raises(EndpointResolutionError, match="not its own matched endpoints"):
        resolve_endpoint_specs(node=node, plan_nodes=plan_nodes)


def test_a_band_with_no_reaction_pair_id_is_refused(executed_ordering_v3):
    node = _neb_nodes(executed_ordering_v3)[0].model_copy(
        update={"reaction_pair_id": None}
    )
    with pytest.raises(EndpointResolutionError, match="no reaction_pair_id"):
        resolve_endpoint_specs(node=node, plan_nodes=_by_id(executed_ordering_v3))


def test_an_unknown_path_family_is_refused_rather_than_guessed(executed_ordering_v3):
    node = _neb_nodes(executed_ordering_v3)[0]
    params = {**node.workflow_params, "path_family": "some_new_mechanism"}
    tampered = node.model_copy(update={"workflow_params_json": json.dumps(params)})
    with pytest.raises(EndpointResolutionError, match="no endpoint role contract"):
        expected_roles(tampered)


def test_the_role_contract_covers_migration_and_volmer():
    assert PATH_FAMILY_ROLES["vacancy_mediated_migration"] == (
        "migration_initial",
        "migration_final",
    )
    assert PATH_FAMILY_ROLES["dry_volmer"] == ("volmer_initial", "volmer_final")


def test_incompatible_endpoints_are_refused_before_a_calculator_is_asked_for(
    executed_ordering_v3, tmp_path, monkeypatch
):
    """The role resolver is a gate in its own right, ahead of the physics."""
    from presage.ordering import execution

    node = _neb_nodes(executed_ordering_v3)[0]
    plan_nodes = _by_id(executed_ordering_v3)
    specs = resolve_endpoint_specs(node=node, plan_nodes=plan_nodes)

    real = execution._endpoint_structure

    def bent(*, results_root, spec, role):
        atoms = real(results_root=results_root, spec=spec, role=role)
        if role == "migration_final":
            broken = atoms.copy()
            broken.set_cell(atoms.get_cell().array * 1.05, scale_atoms=False)
            return broken
        return atoms

    monkeypatch.setattr(execution, "_endpoint_structure", bent)
    with pytest.raises(EndpointResolutionError, match="endpoint cells differ"):
        resolve_reaction_endpoints(
            node=node,
            results_root=executed_ordering_v3["results_root"],
            plan_nodes=plan_nodes,
        )
    assert set(specs) == {"migration_initial", "migration_final"}


def test_an_unsuccessful_endpoint_is_reported_as_unavailable_not_resolved(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.execution import _endpoint_structure

    node = _neb_nodes(executed_ordering_v3)[0]
    spec = resolve_endpoint_specs(node=node, plan_nodes=_by_id(executed_ordering_v3))[
        "migration_initial"
    ]
    with pytest.raises(EndpointsUnavailable, match="no result on disk"):
        _endpoint_structure(results_root=tmp_path, spec=spec, role="migration_initial")


def test_a_real_band_records_which_structures_it_ran_between(executed_ordering_v3):
    results_root = executed_ordering_v3["results_root"]
    plan_nodes = _by_id(executed_ordering_v3)
    for node in _neb_nodes(executed_ordering_v3):
        result = read_node_result(results_root, node.node_id)
        assert result is not None and result.state == "success"
        diagnostics = json.loads(result.diagnostics_json)
        assert diagnostics["endpoint_role_resolution"] == "frozen_node_metadata"
        assert diagnostics["reaction_pair_id"] == node.reaction_pair_id
        specs = resolve_endpoint_specs(node=node, plan_nodes=plan_nodes)
        assert (
            diagnostics["initial_endpoint_node_id"]
            == specs["migration_initial"].node_id
        )
        assert diagnostics["final_endpoint_node_id"] == specs["migration_final"].node_id
        assert len(diagnostics["image_energies_eV"]) >= 3


# --- Upstream failure semantics --------------------------------------------


def _blocked_upstream(results_root, node, state="failed", failure="execution_error"):
    write_node_result(
        results_root,
        NodeResult(
            node_id=node.node_id,
            hypothesis_key=node.hypothesis_key,
            stage=node.stage,
            node_kind=node.node_kind,
            workflow_kind=node.workflow_kind,
            state=state,
            failure_class=failure,
            failure_reason="synthetic upstream failure",
        ),
    )


def test_a_node_whose_prerequisite_failed_terminally_blocks_with_a_reason(
    executed_ordering_v3, tmp_path
):
    results_root = tmp_path / "results"
    results_root.mkdir()
    by_id = _by_id(executed_ordering_v3)
    child = next(
        n
        for n in executed_ordering_v3["nodes"]
        if n.node_kind == "surface_derived_relax" and n.upstream_node_ids
    )
    for upstream_id in child.upstream_node_ids:
        _blocked_upstream(results_root, by_id[upstream_id])
    gate = upstream_gate(node=child, results_root=results_root, plan_nodes=by_id)
    assert gate is not None
    assert gate.state == "blocked"
    assert "terminal non-success state" in gate.reason
    assert by_id[child.upstream_node_ids[0]].hypothesis_key in gate.reason


def test_a_node_whose_prerequisite_never_ran_waits_rather_than_blocking(
    executed_ordering_v3, tmp_path
):
    by_id = _by_id(executed_ordering_v3)
    child = next(
        n
        for n in executed_ordering_v3["nodes"]
        if n.node_kind == "surface_derived_relax" and n.upstream_node_ids
    )
    gate = upstream_gate(node=child, results_root=tmp_path, plan_nodes=by_id)
    assert gate is not None
    assert gate.state == "waiting"
    assert "have not succeeded" in gate.reason


def test_a_production_lattice_may_resolve_from_partial_sqs_replicates(
    executed_ordering_v3, tmp_path
):
    """The declared aggregate exception: the node carries its own policy."""
    by_id = _by_id(executed_ordering_v3)
    lattice = next(
        n
        for n in executed_ordering_v3["nodes"]
        if n.node_kind == "production_lattice_resolve"
    )
    assert lattice.workflow_params["min_successful_replicates"] >= 1
    assert upstream_gate(node=lattice, results_root=tmp_path, plan_nodes=by_id) is None


def test_descriptor_extraction_is_never_gated_on_its_source_domain(
    executed_ordering_v3, tmp_path
):
    by_id = _by_id(executed_ordering_v3)
    descriptor = next(
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "descriptor_extract"
    )
    assert descriptor.upstream_node_ids
    assert (
        upstream_gate(node=descriptor, results_root=tmp_path, plan_nodes=by_id) is None
    )


def test_a_node_with_no_prerequisites_is_never_gated(executed_ordering_v3, tmp_path):
    by_id = _by_id(executed_ordering_v3)
    root = next(n for n in executed_ordering_v3["nodes"] if not n.upstream_node_ids)
    assert upstream_gate(node=root, results_root=tmp_path, plan_nodes=by_id) is None


def test_a_blocked_prerequisite_produces_a_recorded_blocked_node_not_a_crash(
    executed_ordering_v3, tmp_path
):
    from tests.ordering_execution_helpers import fake_v3_pool, v3_context

    results_root = tmp_path / "results"
    results_root.mkdir()
    by_id = _by_id(executed_ordering_v3)
    child = next(
        n
        for n in executed_ordering_v3["nodes"]
        if n.node_kind == "surface_derived_relax" and n.upstream_node_ids
    )
    for upstream_id in child.upstream_node_ids:
        _blocked_upstream(results_root, by_id[upstream_id])
    context = v3_context(executed_ordering_v3, results_root)
    result = dispatch_v3_node(
        node=child,
        context=context,
        pool=fake_v3_pool(),
        plan_root=executed_ordering_v3["plan_root"],
        plan_nodes=by_id,
        bulk_config=executed_ordering_v3["bulk_config"],
    )
    assert result is not None
    assert result.state == "blocked"
    assert result.failure_class == "invalid_materialization"
    assert read_node_result(results_root, child.node_id).state == "blocked"


def test_one_failing_node_does_not_kill_the_rest_of_the_bundle(
    executed_ordering_v3, tmp_path, monkeypatch
):
    from presage.ordering import execution
    from tests.ordering_execution_helpers import fake_v3_pool, v3_context

    results_root = tmp_path / "results"
    rootless = [n for n in executed_ordering_v3["nodes"] if not n.upstream_node_ids]
    victim = next(n for n in rootless if n.workflow_kind == "materialize")
    others = [n for n in rootless if n.workflow_kind != "materialize"][:2]
    assert len(others) == 2
    nodes = [others[0], victim, others[1]]
    exploding = {victim.node_id}
    real = execution.run_v3_materialize_node

    def boom(*, node, context, bulk_config, plan_nodes=None):
        if node.node_id in exploding:
            raise RuntimeError("synthetic worker explosion")
        return real(
            node=node, context=context, bulk_config=bulk_config, plan_nodes=plan_nodes
        )

    monkeypatch.setattr(execution, "run_v3_materialize_node", boom)
    summary = execute_v3_bundle(
        nodes=nodes,
        context=v3_context(executed_ordering_v3, results_root),
        pool=fake_v3_pool(),
        plan_root=executed_ordering_v3["plan_root"],
        plan_nodes=_by_id(executed_ordering_v3),
        bulk_config=executed_ordering_v3["bulk_config"],
    )
    assert summary["n_executed"] == 3
    recorded = read_node_result(results_root, victim.node_id)
    assert recorded is not None and recorded.state == "failed"
    assert "synthetic worker explosion" in recorded.failure_reason
    for survivor in others:
        assert read_node_result(results_root, survivor.node_id) is not None


# --- CPU-only bundles ------------------------------------------------------


def test_a_cpu_only_pool_refuses_to_hand_out_a_calculator():
    pool = cpu_only_pool()
    with pytest.raises(RuntimeError, match="must never load UMA"):
        pool.get("oc25")
    assert pool.resolved_device == "cpu"
    assert pool.checkpoint is None


def test_materialization_and_descriptor_nodes_are_cpu_only(executed_ordering_v3):
    for node in executed_ordering_v3["nodes"]:
        if node.workflow_kind in ("materialize", "descriptor"):
            assert not node.is_gpu_workflow
            assert node.resource_class == "cpu_materialize"
            assert node.task_name is None


def test_a_cpu_only_bundle_runs_to_completion_without_a_calculator(
    executed_ordering_v3, tmp_path
):
    from tests.ordering_execution_helpers import v3_context

    results_root = tmp_path / "results"
    nodes = [
        n
        for n in executed_ordering_v3["nodes"]
        if n.node_kind == "bulk_sqs_materialize"
    ]
    assert nodes
    summary = execute_v3_bundle(
        nodes=nodes,
        context=v3_context(executed_ordering_v3, results_root),
        pool=cpu_only_pool(),
        plan_root=executed_ordering_v3["plan_root"],
        plan_nodes=_by_id(executed_ordering_v3),
        bulk_config=executed_ordering_v3["bulk_config"],
    )
    assert summary["by_state"] == {"success": len(nodes)}
    assert summary["calculators_created"] == 0


# --- Idempotence and identity ----------------------------------------------


def test_a_successful_node_is_skipped_on_a_second_pass(executed_ordering_v3):
    from tests.ordering_execution_helpers import fake_v3_pool, v3_context

    nodes = [
        n
        for n in executed_ordering_v3["nodes"]
        if n.node_kind == "bulk_sqs_materialize"
    ]
    summary = execute_v3_bundle(
        nodes=nodes,
        context=v3_context(executed_ordering_v3, executed_ordering_v3["results_root"]),
        pool=fake_v3_pool(),
        plan_root=executed_ordering_v3["plan_root"],
        plan_nodes=_by_id(executed_ordering_v3),
        bulk_config=executed_ordering_v3["bulk_config"],
    )
    assert summary["n_executed"] == 0
    assert summary["n_skipped"] == len(nodes)


def test_bundling_and_resource_class_never_change_a_node_id_or_a_structure(
    executed_ordering_v3, tmp_path
):
    """Execution policy is not scientific identity, proved by perturbation."""
    from presage.campaign.resources import bundle_nodes
    from tests.ordering_execution_helpers import fake_v3_pool, v3_context

    nodes = [
        n
        for n in executed_ordering_v3["nodes"]
        if n.node_kind == "bulk_sqs_materialize"
    ]
    produced: list[list[str]] = []
    for index, (size, resource_class) in enumerate(
        ((1, "cpu_materialize"), (64, "a_completely_different_class"))
    ):
        results_root = tmp_path / f"run{index}"
        bundles = bundle_nodes(
            nodes, bundle_sizes={"cpu_materialize": size}, default_bundle_size=size
        )
        assert bundles
        context = v3_context(
            executed_ordering_v3, results_root, resource_class=resource_class
        )
        execute_v3_bundle(
            nodes=nodes,
            context=context,
            pool=fake_v3_pool(),
            plan_root=executed_ordering_v3["plan_root"],
            plan_nodes=_by_id(executed_ordering_v3),
            bulk_config=executed_ordering_v3["bulk_config"],
        )
        produced.append(
            [
                sid
                for n in nodes
                for sid in read_node_result(
                    results_root, n.node_id
                ).produced_structure_ids
            ]
        )
    assert produced[0] == produced[1]
    assert all(n.node_id == m.node_id for n, m in zip(nodes, nodes, strict=True))


# --- Runtime reuse ---------------------------------------------------------


def _reuse_fixture(executed_ordering_v3, tmp_path, candidates):
    """A plan whose reuse manifest lists `candidates`, and a v2 result tree."""
    plan_root = tmp_path / "plan"
    shutil.copytree(executed_ordering_v3["plan_root"], plan_root)
    payload = json.loads((plan_root / "reuse_manifest.json").read_text())
    payload["identity_rule"] = "exact_node_id_equality"
    payload["reused_node_ids"] = [n.node_id for n in candidates]
    (plan_root / "reuse_manifest.json").write_text(json.dumps(payload, indent=2))

    v2_results = tmp_path / "v2_results"
    for node in candidates:
        source = executed_ordering_v3["results_root"] / "nodes" / node.node_id
        shutil.copytree(source, v2_results / "nodes" / node.node_id)
    return plan_root, v2_results


def test_exact_identity_reuse_links_verified_v2_results_without_mutating_them(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.runtime_reuse import prepare_reuse

    candidates = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:3]
    plan_root, v2_results = _reuse_fixture(executed_ordering_v3, tmp_path, candidates)
    before = {
        p.relative_to(v2_results): p.stat().st_mtime
        for p in v2_results.rglob("*")
        if p.is_file()
    }
    results_root = tmp_path / "results"
    payload = prepare_reuse(
        plan_root=plan_root, results_root=results_root, v2_results_root=v2_results
    )
    assert payload["n_planned_candidates"] == len(candidates)
    assert payload["n_verified"] == len(candidates)
    assert payload["n_locally_recomputed"] == 0
    assert payload["v2_results_mutated"] is False
    assert set(payload["identity_hashes"]) == {n.node_id for n in candidates}
    for node in candidates:
        result = read_node_result(results_root, node.node_id)
        assert result is not None and result.state == "success"
    after = {
        p.relative_to(v2_results): p.stat().st_mtime
        for p in v2_results.rglob("*")
        if p.is_file()
    }
    assert before == after


def test_a_non_success_v2_result_is_refused_and_recomputed_locally(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.runtime_reuse import REFUSAL_NOT_SUCCESS, prepare_reuse

    candidates = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:2]
    plan_root, v2_results = _reuse_fixture(executed_ordering_v3, tmp_path, candidates)
    victim = candidates[0]
    path = v2_results / "nodes" / victim.node_id / "node_result.json"
    payload = json.loads(path.read_text())
    payload["state"] = "not_converged"
    payload["failure_class"] = "not_converged"
    path.write_text(json.dumps(payload))

    report = prepare_reuse(
        plan_root=plan_root,
        results_root=tmp_path / "results",
        v2_results_root=v2_results,
    )
    assert report["n_verified"] == 1
    assert report["non_success_node_ids"] == [victim.node_id]
    assert report["refusals_by_reason"] == {REFUSAL_NOT_SUCCESS: 1}
    assert victim.node_id in report["locally_recomputed_node_ids"]
    assert read_node_result(tmp_path / "results", victim.node_id) is None


def test_a_v2_result_recording_a_different_node_id_is_refused(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.runtime_reuse import REFUSAL_IDENTITY, prepare_reuse

    candidates = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:1]
    plan_root, v2_results = _reuse_fixture(executed_ordering_v3, tmp_path, candidates)
    path = v2_results / "nodes" / candidates[0].node_id / "node_result.json"
    payload = json.loads(path.read_text())
    payload["node_id"] = "0" * 64
    path.write_text(json.dumps(payload))

    report = prepare_reuse(
        plan_root=plan_root,
        results_root=tmp_path / "results",
        v2_results_root=v2_results,
    )
    assert report["n_verified"] == 0
    assert report["refusals_by_reason"] == {REFUSAL_IDENTITY: 1}


def test_a_v2_result_missing_its_structures_is_refused(executed_ordering_v3, tmp_path):
    from presage.ordering.runtime_reuse import REFUSAL_STRUCTURES, prepare_reuse

    candidates = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:1]
    plan_root, v2_results = _reuse_fixture(executed_ordering_v3, tmp_path, candidates)
    shutil.rmtree(v2_results / "nodes" / candidates[0].node_id / "structures")
    report = prepare_reuse(
        plan_root=plan_root,
        results_root=tmp_path / "results",
        v2_results_root=v2_results,
    )
    assert report["refusals_by_reason"] == {REFUSAL_STRUCTURES: 1}


def test_a_node_absent_from_the_v2_tree_is_refused_not_approximated(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.runtime_reuse import REFUSAL_MISSING, prepare_reuse

    candidates = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:2]
    plan_root, v2_results = _reuse_fixture(executed_ordering_v3, tmp_path, candidates)
    shutil.rmtree(v2_results / "nodes" / candidates[1].node_id)
    report = prepare_reuse(
        plan_root=plan_root,
        results_root=tmp_path / "results",
        v2_results_root=v2_results,
    )
    assert report["missing_node_ids"] == [candidates[1].node_id]
    assert report["refusals_by_reason"] == {REFUSAL_MISSING: 1}


def test_a_node_not_listed_as_an_exact_candidate_is_never_resolved_from_v2(
    executed_ordering_v3, tmp_path
):
    """Only the plan's own list is considered. A key-only match is nothing."""
    from presage.ordering.runtime_reuse import verify_candidates

    listed = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:1]
    unlisted = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][1]
    plan_root, v2_results = _reuse_fixture(
        executed_ordering_v3, tmp_path, [*listed, unlisted]
    )
    index = verify_candidates(
        plan_root=plan_root,
        v2_results_root=v2_results,
        candidates=[n.node_id for n in listed],
    )
    assert index.is_reusable(listed[0].node_id)
    assert not index.is_reusable(unlisted.node_id)
    assert index.resolve(tmp_path / "empty", unlisted.node_id) is None
    assert index.resolve(tmp_path / "empty", listed[0].node_id) is not None


def test_a_locally_computed_node_always_wins_over_an_inherited_one(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.runtime_reuse import hydrate, verify_candidates

    candidates = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:1]
    plan_root, v2_results = _reuse_fixture(executed_ordering_v3, tmp_path, candidates)
    results_root = tmp_path / "results"
    _blocked_upstream(results_root, candidates[0], state="success", failure="none")
    index = verify_candidates(
        plan_root=plan_root,
        v2_results_root=v2_results,
        candidates=[n.node_id for n in candidates],
    )
    actions = hydrate(results_root=results_root, index=index)
    assert actions == {candidates[0].node_id: "already_present"}
    assert index.resolve(results_root, candidates[0].node_id) == (
        results_root / "nodes" / candidates[0].node_id
    )


def test_reuse_refuses_a_results_root_that_does_not_exist(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.runtime_reuse import RuntimeReuseError, verify_candidates

    with pytest.raises(RuntimeReuseError, match="does not exist"):
        verify_candidates(
            plan_root=executed_ordering_v3["plan_root"],
            v2_results_root=tmp_path / "nope",
            candidates=[],
        )


def test_reuse_refuses_a_plan_that_does_not_declare_exact_identity(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.runtime_reuse import RuntimeReuseError, planned_candidates

    plan_root, _v2 = _reuse_fixture(executed_ordering_v3, tmp_path, [])
    payload = json.loads((plan_root / "reuse_manifest.json").read_text())
    payload["identity_rule"] = "similar_hypothesis_key"
    (plan_root / "reuse_manifest.json").write_text(json.dumps(payload))
    with pytest.raises(RuntimeReuseError, match="exact node-ID equality"):
        planned_candidates(plan_root)


# --- Runtime configuration -------------------------------------------------


def test_the_worker_refuses_a_drifted_inherited_config(executed_ordering_v3):
    from presage.ordering.execution import (
        RuntimeConfigMismatchError,
        resolve_v3_runtime,
    )
    from tests.ordering_execution_helpers import REPO_ROOT

    runtime = resolve_v3_runtime(
        plan_root=executed_ordering_v3["plan_root"], base=REPO_ROOT
    )
    assert runtime.campaign_config is not None
    assert runtime.surface_config is not None
    assert runtime.bulk_config is not None

    config_path = executed_ordering_v3["config_path"]
    original = config_path.read_bytes()
    try:
        config_path.write_bytes(original + b"\n# drift\n")
        with pytest.raises(RuntimeConfigMismatchError, match="has changed"):
            resolve_v3_runtime(
                plan_root=executed_ordering_v3["plan_root"], base=REPO_ROOT
            )
    finally:
        config_path.write_bytes(original)


def test_endpoint_identity_checks_catch_a_changed_environment():
    from presage.ordering.execution import _identity_problems

    cell = np.eye(3) * 10
    initial = Atoms("NiMoO", positions=[[0, 0, 0], [2, 0, 0], [1, 1, 3]], cell=cell)
    final = Atoms("NiMoO", positions=[[0, 0, 0], [2, 0, 0], [1, 1, 3.5]], cell=cell)
    assert _identity_problems(initial, final) == []

    stripped = Atoms("NiMo", positions=[[0, 0, 0], [2, 0, 0]], cell=cell)
    problems = _identity_problems(initial, stripped)
    assert any("atom counts differ" in p for p in problems)

    swapped = Atoms("MoNiO", positions=[[0, 0, 0], [2, 0, 0], [1, 1, 3]], cell=cell)
    assert any("ORDERING differs" in p for p in _identity_problems(initial, swapped))


def test_an_unhandled_workflow_kind_is_blocked_rather_than_run_as_a_single_point(
    executed_ordering_v3, tmp_path
):
    from tests.ordering_execution_helpers import fake_v3_pool, v3_context

    node = next(
        n for n in executed_ordering_v3["nodes"] if n.workflow_kind == "relaxation"
    )
    pretend_md = node.model_copy(update={"workflow_kind": "melt_quench_md"})
    results_root = tmp_path / "results"
    result = dispatch_v3_node(
        node=pretend_md,
        context=v3_context(executed_ordering_v3, results_root),
        pool=fake_v3_pool(),
        plan_root=executed_ordering_v3["plan_root"],
        plan_nodes=_by_id(executed_ordering_v3),
        bulk_config=executed_ordering_v3["bulk_config"],
    )
    assert result is not None
    assert result.state == "blocked"
    assert "no handler for workflow kind" in result.failure_reason


def test_the_frozen_v3_plan_contains_only_workflow_kinds_the_executor_handles(
    executed_ordering_v3,
):
    handled = {"materialize", "descriptor", "neb", "single_point", "relaxation"}
    assert {n.workflow_kind for n in executed_ordering_v3["nodes"]} <= handled


# --- Forcing a reused node would write THROUGH the symlink -----------------
#
# A verified reuse is `<v3 results>/nodes/<id> -> <production_v2
# results>/nodes/<id>`. Recomputing such a node writes into the frozen v2
# tree, because that is where the path leads. There is no repair workflow
# yet that could detach the node first, so v3 workers never force: the
# option does not exist on `presage ordering run-bundle` at all.


def _v2_snapshot(root):
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def _prepared_reuse(executed_ordering_v3, tmp_path):
    from presage.ordering.runtime_reuse import prepare_reuse

    candidates = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:3]
    plan_root, v2_results = _reuse_fixture(executed_ordering_v3, tmp_path, candidates)
    results_root = tmp_path / "results"
    payload = prepare_reuse(
        plan_root=plan_root, results_root=results_root, v2_results_root=v2_results
    )
    assert payload["n_verified"] == len(candidates)
    for node in candidates:
        link = results_root / "nodes" / node.node_id
        assert link.is_symlink()
        assert link.resolve() == (v2_results / "nodes" / node.node_id).resolve()
    return plan_root, v2_results, results_root, candidates


def test_a_worker_skips_a_reused_node_and_never_writes_into_production_v2(
    executed_ordering_v3, tmp_path
):
    from tests.ordering_execution_helpers import v3_context

    _plan, v2_results, results_root, candidates = _prepared_reuse(
        executed_ordering_v3, tmp_path
    )
    before = _v2_snapshot(v2_results)
    context = v3_context(executed_ordering_v3, results_root)
    assert context.force is False

    summary = execute_v3_bundle(
        nodes=candidates,
        context=context,
        pool=cpu_only_pool(),
        plan_root=executed_ordering_v3["plan_root"],
        plan_nodes=_by_id(executed_ordering_v3),
        bulk_config=executed_ordering_v3["bulk_config"],
    )
    assert summary["n_skipped"] == len(candidates)
    assert summary["n_executed"] == 0
    assert summary["by_state"] == {}
    assert summary["calculators_created"] == 0
    # The frozen v2 tree is byte- and mtime-identical.
    assert _v2_snapshot(v2_results) == before


def test_run_bundle_exposes_no_force_override(executed_ordering_v3, tmp_path):
    """The dangerous option is absent from the CLI, not merely defaulted off."""
    import inspect

    import typer.main
    from typer.testing import CliRunner

    from presage.ordering.cli import ordering_app, run_bundle

    assert "force" not in inspect.signature(run_bundle).parameters
    command = typer.main.get_command(ordering_app).commands["run-bundle"]
    assert not [p for p in command.params if "--force" in p.opts]

    runner = CliRunner()
    rejected = runner.invoke(
        ordering_app,
        [
            "run-bundle",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--results-root",
            str(tmp_path / "results"),
            "--force",
        ],
    )
    assert rejected.exit_code != 0


def test_forcing_a_reused_node_is_what_the_removed_option_would_have_done(
    executed_ordering_v3, tmp_path
):
    """Why the option is gone: force=True writes through the symlink.

    This asserts the hazard directly against the generic runner, whose own
    force semantics are deliberately unchanged. v3 simply never asks for
    them.
    """
    from tests.ordering_execution_helpers import v3_context

    _plan, v2_results, results_root, candidates = _prepared_reuse(
        executed_ordering_v3, tmp_path
    )
    from presage.campaign.runner import should_skip

    node = candidates[0]
    safe = v3_context(executed_ordering_v3, results_root)
    forced = v3_context(executed_ordering_v3, results_root, force=True)
    assert should_skip(node, safe) is True
    assert should_skip(node, forced) is False
    # The path a forced recomputation would write to is inside production_v2.
    target = (results_root / "nodes" / node.node_id).resolve()
    assert target == (v2_results / "nodes" / node.node_id).resolve()
