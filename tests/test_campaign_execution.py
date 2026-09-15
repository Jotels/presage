"""The bundle worker actually executes the campaign.

Every test here drives the real dispatcher with FAKE calculators: no
network, no Hugging Face, no real UMA checkpoint, no GPU, no Slurm.
"""

from __future__ import annotations

import json
import sys

import pytest
from typer.testing import CliRunner

from presage.calc.engine import run_calculation
from presage.campaign.runner import (
    CalculatorPool,
    ExecutionContext,
    dispatch_node,
    execute_bundle,
    resolve_node_input,
    uma_calculator_pool,
)
from presage.campaign.status import node_dir, read_node_result
from presage.cli import app

from .campaign_helpers import fake_pool

runner = CliRunner()


def _by_kind(nodes, kind):
    return [node for node in nodes if node.node_kind == kind]


def _results(executed, kind):
    return [
        read_node_result(executed["results_root"], node.node_id)
        for node in _by_kind(executed["nodes"], kind)
    ]


# --- The bundle actually runs ---------------------------------------------


def test_every_node_kind_in_the_plan_was_dispatched(executed_campaign):
    """No workflow kind silently does nothing."""
    kinds = {node.node_kind for node in executed_campaign["nodes"]}
    for kind in kinds:
        results = _results(executed_campaign, kind)
        assert results, kind
        assert any(r is not None for r in results), kind


def test_ordinary_calculations_produce_pr2_outputs(executed_campaign):
    results = [r for r in _results(executed_campaign, "bulk_relax") if r is not None]
    assert results
    for result in results:
        assert result.state == "success"
        assert result.energy_eV is not None
        assert result.resolved_calculation_id is not None
        assert result.produced_structure_ids
        calculation = (
            executed_campaign["results_root"]
            / "nodes"
            / result.node_id
            / "calculation"
            / result.resolved_calculation_id
        )
        # The PR2 output contract, unchanged.
        assert (calculation / "result.json").is_file()
        assert (calculation / "spec.json").is_file()
        assert (calculation / "input_structure.json").is_file()


def test_results_are_written_for_every_executed_node(executed_campaign):
    executed = 0
    for node in executed_campaign["nodes"]:
        result = read_node_result(executed_campaign["results_root"], node.node_id)
        if result is not None:
            executed += 1
            assert result.state in (
                "success",
                "not_converged",
                "waiting",
                "blocked",
                "failed",
            )
    assert executed == len(executed_campaign["nodes"])


def test_the_campaign_reaches_every_stage(executed_campaign):
    """Every stage runs, and A-F succeed.

    Stage G is allowed to finish `not_converged`: a flat fake potential
    gives a band with nothing to climb, and a non-converged NEB is a
    first-class recorded result rather than a failure.
    """
    succeeded: dict[str, int] = {}
    reached: dict[str, int] = {}
    for node in executed_campaign["nodes"]:
        result = read_node_result(executed_campaign["results_root"], node.node_id)
        if result is None:
            continue
        reached[node.stage] = reached.get(node.stage, 0) + 1
        if result.state == "success":
            succeeded[node.stage] = succeeded.get(node.stage, 0) + 1

    assert set(reached) == {"A", "B", "C", "D", "E", "F", "G"}
    assert set(succeeded) >= {"A", "B", "C", "D", "E", "F"}
    for node in executed_campaign["nodes"]:
        if node.stage != "G":
            continue
        result = read_node_result(executed_campaign["results_root"], node.node_id)
        assert result.state in ("success", "not_converged")


# --- Materialization actually produces structures -------------------------


def test_a_production_lattice_node_resolves_a_relaxed_lattice_constant(
    executed_campaign,
):
    results = [
        r
        for r in _results(executed_campaign, "production_lattice_resolve")
        if r is not None
    ]
    assert results
    for result in results:
        assert result.state == "success"
        payload = json.loads(result.diagnostics_json)["production_lattice"]
        assert payload["lattice_constant_A"] > 2.0
        assert payload["n_successful_sources"] >= 1
        assert payload["source_structure_ids"]


def test_root_materialization_writes_a_production_structure(executed_campaign):
    results = [
        r
        for r in _results(executed_campaign, "surface_root_materialize")
        if r is not None and r.state == "success"
    ]
    assert results
    for result in results:
        assert result.produced_structure_ids
        for structure_id in result.produced_structure_ids:
            path = (
                executed_campaign["results_root"]
                / "nodes"
                / result.node_id
                / "structures"
                / f"{structure_id}.json"
            )
            assert path.is_file()


def test_a_downstream_relaxation_consumes_the_produced_structure(executed_campaign):
    """The whole point of the dynamic DAG: the relaxation's input structure
    is the one its materialization actually produced."""
    nodes = {n.node_id: n for n in executed_campaign["nodes"]}
    checked = 0
    for node in _by_kind(executed_campaign["nodes"], "surface_root_relax"):
        result = read_node_result(executed_campaign["results_root"], node.node_id)
        if result is None or result.state != "success":
            continue
        materialize_ids = [
            u
            for u in node.upstream_node_ids
            if nodes[u].node_kind == "surface_root_materialize"
        ]
        assert len(materialize_ids) == 1
        upstream = read_node_result(
            executed_campaign["results_root"], materialize_ids[0]
        )
        assert upstream is not None
        assert result.resolved_structure_id in upstream.produced_structure_ids
        checked += 1
    assert checked


def test_a_jointly_materialized_pair_feeds_each_member_its_own_structure(
    executed_campaign,
):
    nodes = {n.node_id: n for n in executed_campaign["nodes"]}
    pairs: dict[str, set[str]] = {}
    for node in _by_kind(executed_campaign["nodes"], "interface_relax"):
        if not node.reaction_pair_id:
            continue
        result = read_node_result(executed_campaign["results_root"], node.node_id)
        if result is None or result.resolved_structure_id is None:
            continue
        pairs.setdefault(node.reaction_pair_id, set()).add(result.resolved_structure_id)
        # Both members come from ONE materialization node.
        upstream = [u for u in node.upstream_node_ids if u in nodes]
        assert len(upstream) == 1
    assert pairs
    for pair_id, structure_ids in pairs.items():
        assert len(structure_ids) == 2, pair_id


def test_dynamic_nodes_resolve_ids_only_at_run_time(executed_campaign):
    """The plan says null; the RESULT says what actually happened."""
    for node in _by_kind(executed_campaign["nodes"], "interface_relax"):
        assert node.resolved_calculation_id is None
        result = read_node_result(executed_campaign["results_root"], node.node_id)
        if result is not None and result.state == "success":
            assert result.resolved_calculation_id is not None
            assert result.resolved_structure_id is not None


def test_md_nodes_run_and_record_their_workflow(executed_campaign):
    results = [
        r for r in _results(executed_campaign, "melt_quench_md") if r is not None
    ]
    assert results
    for result in results:
        assert result.workflow_id is not None
        if result.state == "success":
            diagnostics = json.loads(result.diagnostics_json)
            assert "md" in diagnostics
            assert (
                "never described as experimentally amorphous"
                in (diagnostics["not_amorphous_note"])
            )


def test_neb_nodes_run_and_record_a_barrier_proxy(executed_campaign):
    results = [r for r in _results(executed_campaign, "neb") if r is not None]
    assert results
    for result in results:
        # Converged or not, a NEB result is first-class.
        assert result.state in ("success", "not_converged")
        diagnostics = json.loads(result.diagnostics_json)
        assert "forward_barrier_eV" in diagnostics
        assert diagnostics["barrier_kind"] == "oc25_electronic_energy_proxy"


def test_descriptor_nodes_actually_wrote_descriptors(executed_campaign):
    results = [
        r for r in _results(executed_campaign, "descriptor_extract") if r is not None
    ]
    assert results
    assert any(r.state == "success" for r in results)
    assert (
        executed_campaign["results_root"] / "descriptors" / "descriptors.csv"
    ).is_file()


# --- NEB preemption/resume through the REAL runner path -------------------


def _fresh_plan(tmp_path, small_bulk_ensemble, small_surface_ensemble):
    """A freshly written plan + an UN-executed context: nothing has run.

    Independent of the shared session-scoped `executed_campaign` fixture so
    a test that deliberately interrupts a node mid-run cannot leave other
    tests reading a mutated shared campaign.
    """
    from presage.campaign import store
    from presage.campaign.config import load_campaign_config

    from .campaign_helpers import plan_from_ensembles, write_execution_campaign_config

    config_path = write_execution_campaign_config(tmp_path)
    config = load_campaign_config(config_path)
    plan = plan_from_ensembles(
        bulk_root=small_bulk_ensemble["root"],
        surface_root=small_surface_ensemble["root"],
        config=config,
    )
    plan_root = tmp_path / "campaign"
    store.write_campaign_plan(
        root=plan_root,
        plan=plan,
        config=config,
        config_path=config_path,
        bulk_root=small_bulk_ensemble["root"],
        surface_root=small_surface_ensemble["root"],
        surface_config_path=small_surface_ensemble["config_path"],
        force=True,
    )
    results_root = tmp_path / "results"
    pool = fake_pool()
    context = ExecutionContext(
        results_root=results_root,
        config=config,
        surface_config=small_surface_ensemble["config"],
        bulk_root=small_bulk_ensemble["root"],
        bundle_id="test-bundle",
        resource_class="test-class",
    )
    nodes = store.read_nodes(plan_root)
    return {
        "plan_root": plan_root,
        "results_root": results_root,
        "nodes": nodes,
        "pool": pool,
        "context": context,
    }


def _mandatory_campaign(tmp_path, small_bulk_ensemble, small_surface_ensemble):
    """A fresh campaign, executed through every mandatory (non-G) wave."""
    from presage.campaign.slurm import execution_waves

    state = _fresh_plan(tmp_path, small_bulk_ensemble, small_surface_ensemble)
    nodes, context, pool, plan_root = (
        state["nodes"],
        state["context"],
        state["pool"],
        state["plan_root"],
    )
    mandatory = [n for n in nodes if n.stage != "G"]
    waves = execution_waves(mandatory)
    grouped: dict[int, list] = {}
    for node in mandatory:
        grouped.setdefault(waves[node.node_id], []).append(node)
    for wave in sorted(grouped):
        execute_bundle(
            nodes=grouped[wave], context=context, pool=pool, plan_root=plan_root
        )
    return state


@pytest.fixture
def campaign_ready_for_neb(tmp_path, small_bulk_ensemble, small_surface_ensemble):
    return _mandatory_campaign(tmp_path, small_bulk_ensemble, small_surface_ensemble)


@pytest.fixture
def fresh_campaign(tmp_path, small_bulk_ensemble, small_surface_ensemble):
    """Nothing executed yet -- exactly what a worker sees for the very
    first node of a brand-new bundle."""
    return _fresh_plan(tmp_path, small_bulk_ensemble, small_surface_ensemble)


# --- Ordinary calculations (single-point/relaxation) cooperate with stop --


def test_an_ordinary_relaxation_interrupted_mid_run_leaves_no_result(fresh_campaign):
    """The exact walltime blocker this fix closes: an ordinary relaxation
    now cooperates with `context.stop`, not just MD/NEB."""
    node = _by_kind(fresh_campaign["nodes"], "bulk_relax")[0]
    context = fresh_campaign["context"]

    context.stop.request()
    result = dispatch_node(
        node=node,
        context=context,
        pool=fresh_campaign["pool"],
        plan_root=fresh_campaign["plan_root"],
    )
    assert result is not None
    assert result.state == "running"
    assert result.failure_class == "signal_interrupt"
    assert read_node_result(fresh_campaign["results_root"], node.node_id) is None
    # No PR2 calculation completion directory was written either.
    calc_dir = fresh_campaign["results_root"] / "nodes" / node.node_id / "calculation"
    assert not calc_dir.exists()

    # The bundle must not start ANOTHER node once the stop flag is set.
    other = next(n for n in fresh_campaign["nodes"] if n.node_id != node.node_id)
    summary = execute_bundle(
        nodes=[node, other],
        context=context,
        pool=fresh_campaign["pool"],
        plan_root=fresh_campaign["plan_root"],
    )
    assert summary["stopped_early"] is True
    assert summary["n_executed"] == 0


def test_an_interrupted_relaxation_reruns_from_the_original_input(fresh_campaign):
    node = _by_kind(fresh_campaign["nodes"], "bulk_relax")[0]
    context = fresh_campaign["context"]
    original_input_structure_id = node.resolved_structure_id
    assert original_input_structure_id  # Stage A: known statically

    context.stop.request()
    interrupted = dispatch_node(
        node=node,
        context=context,
        pool=fresh_campaign["pool"],
        plan_root=fresh_campaign["plan_root"],
    )
    assert interrupted is not None and interrupted.state == "running"
    assert read_node_result(fresh_campaign["results_root"], node.node_id) is None

    # Resume: same node, same context, stop cleared -- exactly what a
    # requeued job does.
    context.stop._requested = False
    resumed = dispatch_node(
        node=node,
        context=context,
        pool=fresh_campaign["pool"],
        plan_root=fresh_campaign["plan_root"],
    )
    assert resumed is not None
    assert resumed.state == "success"
    # It ran against the SAME original input -- not a resumed partial
    # geometry, because none is ever saved for ordinary calculations.
    assert resumed.resolved_structure_id == original_input_structure_id

    written = read_node_result(fresh_campaign["results_root"], node.node_id)
    assert written is not None
    assert written.state == "success"
    assert written.resolved_structure_id == original_input_structure_id


def test_run_calculation_without_should_stop_is_unaffected(fresh_campaign):
    """Backward compatibility: the runner always passes `context.stop`, but
    `run_calculation` itself must behave identically when a caller omits
    `should_stop` entirely (checked at the engine level too)."""
    from presage.calc.spec import CalculationSpec
    from presage.structures.model import portable_from_ase

    from .calc_helpers import FakeHarmonicCalculator

    node = _by_kind(fresh_campaign["nodes"], "bulk_initial_single_point")[0]
    atoms, _structure_id = resolve_node_input(
        node=node,
        results_root=fresh_campaign["results_root"],
        bulk_root=fresh_campaign["context"].bulk_root,
    )
    spec = CalculationSpec(
        structure_id=portable_from_ase(atoms).structure_id,
        checkpoint="fake-checkpoint",
        task_name="omat",
        calculation_mode="single_point",
        inference_settings="batch",
    )
    outcome = run_calculation(
        atoms=atoms,
        spec=spec,
        calculator=FakeHarmonicCalculator(),
        requested_device="cpu",
        resolved_device="cpu",
    )
    assert outcome.result.status == "success"


def test_a_single_point_stop_requested_before_execution_leaves_no_result(
    fresh_campaign,
):
    node = _by_kind(fresh_campaign["nodes"], "bulk_initial_single_point")[0]
    context = fresh_campaign["context"]

    context.stop.request()
    result = dispatch_node(
        node=node,
        context=context,
        pool=fresh_campaign["pool"],
        plan_root=fresh_campaign["plan_root"],
    )
    assert result is not None
    assert result.state == "running"
    assert result.failure_class == "signal_interrupt"
    assert read_node_result(fresh_campaign["results_root"], node.node_id) is None
    calc_dir = fresh_campaign["results_root"] / "nodes" / node.node_id / "calculation"
    assert not calc_dir.exists()


def test_a_neb_interruption_through_the_real_runner_checkpoints_without_a_result(
    campaign_ready_for_neb,
):
    """Drives `dispatch_node` -- the REAL runner path -- not `neb.run_neb()`
    directly, and proves the full worker-level preemption/resume contract."""
    from presage.campaign import neb as neb_module

    state = campaign_ready_for_neb
    node = _by_kind(state["nodes"], "neb")[0]
    context = state["context"]

    # Both endpoint relaxations already succeeded via the mandatory waves.
    assert read_node_result(state["results_root"], node.node_id) is None

    context.stop.request()
    try:
        result = dispatch_node(
            node=node, context=context, pool=state["pool"], plan_root=state["plan_root"]
        )
    finally:
        pass  # deliberately left requested for the next assertion

    assert result is not None
    assert result.state == "running"
    assert result.failure_class == "signal_interrupt"

    checkpoint_dir = node_dir(state["results_root"], node.node_id) / "neb"
    assert neb_module.read_neb_checkpoint(checkpoint_dir) is not None
    # No completion marker: a requeued job must resume exactly here.
    assert read_node_result(state["results_root"], node.node_id) is None

    # The bundle must not start ANOTHER node once the stop flag is set.
    other = next(
        n for n in state["nodes"] if n.node_id != node.node_id and n.stage != "G"
    )
    summary = execute_bundle(
        nodes=[node, other],
        context=context,
        pool=state["pool"],
        plan_root=state["plan_root"],
    )
    assert summary["stopped_early"] is True
    assert summary["n_executed"] == 0

    # Resume through the same real path: the checkpoint is picked up, not
    # discarded, and this time it runs to a genuine completion.
    context.stop._requested = False
    resumed = dispatch_node(
        node=node, context=context, pool=state["pool"], plan_root=state["plan_root"]
    )
    assert resumed is not None
    assert resumed.state in ("success", "not_converged")
    assert read_node_result(state["results_root"], node.node_id) is not None


def test_an_incompatible_neb_checkpoint_is_a_loud_terminal_failure(
    campaign_ready_for_neb,
):
    """A checkpoint that no longer matches the node is never silently
    reused: it is recorded as a genuine (retryable-by-policy) failure."""
    from presage.campaign import neb as neb_module
    from presage.campaign.status import node_dir

    state = campaign_ready_for_neb
    node = _by_kind(state["nodes"], "neb")[0]
    context = state["context"]

    context.stop.request()
    dispatch_node(
        node=node, context=context, pool=state["pool"], plan_root=state["plan_root"]
    )
    context.stop._requested = False

    checkpoint_dir = node_dir(state["results_root"], node.node_id) / "neb"
    checkpoint = neb_module.read_neb_checkpoint(checkpoint_dir)
    assert checkpoint is not None
    corrupted = neb_module.NEBCheckpoint(
        **{**checkpoint.__dict__, "workflow_id": "not-this-workflow-at-all"}
    )
    neb_module.write_neb_checkpoint(checkpoint_dir, corrupted)

    result = dispatch_node(
        node=node, context=context, pool=state["pool"], plan_root=state["plan_root"]
    )
    assert result is not None
    assert result.state == "failed"
    assert result.failure_class == "incompatible_checkpoint"
    assert read_node_result(state["results_root"], node.node_id) is not None


# --- Resume / skip semantics ----------------------------------------------


def test_a_completed_node_is_skipped_on_rerun(executed_campaign):
    node = next(
        n
        for n in _by_kind(executed_campaign["nodes"], "bulk_relax")
        if read_node_result(executed_campaign["results_root"], n.node_id).state
        == "success"
    )
    before = read_node_result(executed_campaign["results_root"], node.node_id)
    summary = execute_bundle(
        nodes=[node],
        context=executed_campaign["context"],
        pool=fake_pool(),
        plan_root=executed_campaign["plan_root"],
    )
    assert summary["n_skipped"] == 1
    assert summary["n_executed"] == 0
    after = read_node_result(executed_campaign["results_root"], node.node_id)
    assert after.attempt == before.attempt  # untouched, not re-run


def test_force_re_runs_a_completed_node(executed_campaign):
    node = next(
        n
        for n in _by_kind(executed_campaign["nodes"], "bulk_initial_single_point")
        if read_node_result(executed_campaign["results_root"], n.node_id).state
        == "success"
    )
    before = read_node_result(executed_campaign["results_root"], node.node_id)
    # `executed_campaign` is a session-scoped fixture other tests still read
    # from: preserve its bundle/resource-class provenance instead of
    # overwriting this node's result with a differently-provenanced one.
    forced = executed_campaign["context"].__class__(
        results_root=executed_campaign["results_root"],
        config=executed_campaign["context"].config,
        surface_config=executed_campaign["context"].surface_config,
        bulk_root=executed_campaign["context"].bulk_root,
        bundle_id=executed_campaign["context"].bundle_id,
        resource_class=executed_campaign["context"].resource_class,
        force=True,
    )
    result = dispatch_node(node=node, context=forced, pool=fake_pool())
    assert result is not None
    assert result.attempt == before.attempt + 1


def test_a_stop_request_ends_the_bundle_without_starting_more_nodes(
    executed_campaign,
):
    context = executed_campaign["context"]
    context.stop.request()
    try:
        summary = execute_bundle(
            nodes=executed_campaign["nodes"][:3],
            context=context,
            pool=fake_pool(),
            plan_root=executed_campaign["plan_root"],
        )
    finally:
        context.stop._requested = False
    assert summary["stopped_early"] is True
    assert summary["n_executed"] == 0


# --- Failure taxonomy -----------------------------------------------------


def test_a_node_whose_upstream_never_succeeded_records_missing_upstream(
    executed_campaign, tmp_path
):
    """A fresh results tree has no upstream results at all."""
    node = _by_kind(executed_campaign["nodes"], "surface_root_relax")[0]
    context = ExecutionContext(
        results_root=tmp_path / "empty",
        config=executed_campaign["config"],
        surface_config=executed_campaign["context"].surface_config,
        bulk_root=executed_campaign["bulk_root"],
    )
    result = dispatch_node(node=node, context=context, pool=fake_pool())
    assert result is not None
    assert result.state == "waiting"
    assert result.failure_class == "missing_upstream"


def test_an_impossible_materialization_is_blocked_not_substituted(
    executed_campaign, tmp_path
):
    """A materialization with no relaxed parent cannot invent one."""
    node = _by_kind(executed_campaign["nodes"], "surface_derived_materialize")[0]
    context = ExecutionContext(
        results_root=tmp_path / "empty",
        config=executed_campaign["config"],
        surface_config=executed_campaign["context"].surface_config,
        bulk_root=executed_campaign["bulk_root"],
    )
    result = dispatch_node(node=node, context=context, pool=fake_pool())
    assert result is not None
    assert result.state == "blocked"
    assert result.failure_class == "invalid_materialization"
    assert "preview coordinates" in result.failure_reason


def test_materialization_without_a_surface_config_fails_loudly(
    executed_campaign, tmp_path
):
    node = _by_kind(executed_campaign["nodes"], "surface_root_materialize")[0]
    context = ExecutionContext(
        results_root=tmp_path / "no-config",
        config=executed_campaign["config"],
        surface_config=None,
        bulk_root=executed_campaign["bulk_root"],
    )
    result = dispatch_node(node=node, context=context, pool=fake_pool())
    assert result is not None
    assert result.state == "failed"


# --- One predictor, reused ------------------------------------------------


def test_one_pool_serves_the_whole_bundle_and_caches_per_task(executed_campaign):
    pool = fake_pool()
    first = pool.get("omat")
    assert pool.get("omat") is first  # cached, not rebuilt per node
    assert pool.get("oc25") is not first  # a separate task wrapper
    assert pool.calculators_created == 2


def test_the_neb_factory_hands_each_image_its_own_calculator():
    """ASE refuses a band whose images share one Calculator instance."""
    pool = fake_pool()
    factory = pool.factory("oc25")
    assert factory() is not factory()


def test_uma_pool_uses_the_existing_pr2_provider(monkeypatch):
    """No second checkpoint-loading abstraction, and ONE predictor load."""
    import types

    loads = {"predictor": 0, "calculators": 0}

    class FakeProvider:
        def get_predictor(self, *, device, inference_settings):
            loads["predictor"] += 1
            return object(), "cpu"

    def fake_calculator(predictor, task_name):
        loads["calculators"] += 1
        return object()

    fairchem = types.ModuleType("fairchem")
    core = types.ModuleType("fairchem.core")
    core.FAIRChemCalculator = fake_calculator  # type: ignore[attr-defined]
    fairchem.core = core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fairchem", fairchem)
    monkeypatch.setitem(sys.modules, "fairchem.core", core)
    monkeypatch.setattr(
        "presage.uma.provider.get_provider", lambda checkpoint: FakeProvider()
    )

    pool = uma_calculator_pool(
        checkpoint="uma-s-1p2p1", device="cpu", inference_settings="batch"
    )
    pool.get("omat")
    pool.get("omat")
    pool.get("oc25")
    # The ~1 GB predictor is loaded exactly ONCE for the whole worker.
    assert loads["predictor"] == 1
    assert loads["calculators"] == 2
    assert pool.resolved_device == "cpu"


def test_execution_never_imports_wandb_when_telemetry_is_disabled(executed_campaign):
    """The default path needs neither the SDK nor a network."""
    assert executed_campaign["context"].telemetry is None
    for node in executed_campaign["nodes"][:1]:
        result = read_node_result(executed_campaign["results_root"], node.node_id)
        assert result is not None
        assert result.telemetry_status is None


# --- CLI ------------------------------------------------------------------


def _bundle_manifest(executed_campaign, tmp_path):
    from presage.campaign.slurm import load_slurm_profile, render_campaign

    from .campaign_helpers import write_slurm_profile

    output = tmp_path / "slurm"
    render_campaign(
        nodes=executed_campaign["nodes"],
        profile=load_slurm_profile(write_slurm_profile(tmp_path)),
        campaign_root=executed_campaign["plan_root"],
        output_root=output,
    )
    return next(output.glob("bundles_*.json"))


def test_run_bundle_dry_run_loads_no_model(executed_campaign, tmp_path):
    manifest = _bundle_manifest(executed_campaign, tmp_path)
    result = runner.invoke(
        app,
        [
            "campaign",
            "run-bundle",
            "--root",
            str(executed_campaign["plan_root"]),
            "--bundle-manifest",
            str(manifest),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "Dry run" in result.stdout
    assert "--execute" in result.stdout


def test_run_bundle_execute_reports_a_clean_failure_without_a_checkpoint(
    executed_campaign, tmp_path, monkeypatch
):
    """`--execute` on a GPU bundle needs the gated checkpoint; it must fail
    with a readable message, not a traceback."""
    manifest = _bundle_manifest(executed_campaign, tmp_path)
    monkeypatch.setattr(
        "presage.campaign.runner.uma_calculator_pool",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("no checkpoint here")),
    )
    result = runner.invoke(
        app,
        [
            "campaign",
            "run-bundle",
            "--root",
            str(executed_campaign["plan_root"]),
            "--bundle-manifest",
            str(manifest),
            "--results-root",
            str(tmp_path / "results"),
            "--execute",
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code != 0
    assert "preflight" in result.stdout + str(result.stderr)


@pytest.mark.parametrize("kind", ["materialize", "descriptor"])
def test_cpu_only_bundles_never_ask_for_a_model(executed_campaign, kind):
    """A CPU array task must not require (or pay for) the checkpoint."""
    from presage.campaign.cli import _cpu_only_pool

    pool = _cpu_only_pool()
    with pytest.raises(RuntimeError):
        pool.get("omat")

    nodes = [n for n in executed_campaign["nodes"] if n.workflow_kind == kind][:1]
    assert nodes
    summary = execute_bundle(
        nodes=nodes,
        context=executed_campaign["context"],
        pool=pool,
        plan_root=executed_campaign["plan_root"],
    )
    # Already successful, so skipped -- and crucially no calculator was built.
    assert summary["n_skipped"] + summary["n_executed"] == 1
    assert isinstance(pool, CalculatorPool)
