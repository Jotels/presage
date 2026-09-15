"""Campaign CLI, compute estimation, benchmark separation, status/retry.

No network, no Hugging Face, no real UMA, no Slurm submission.
"""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from presage.campaign import store
from presage.campaign.benchmark import (
    BENCHMARK_WARNING,
    build_benchmark_plan,
    is_benchmark_tree,
    write_benchmark_plan,
)
from presage.campaign.environment import (
    PRODUCTION_PYTHON_SERIES,
    check_environment_consistency,
    environment_manifest,
)
from presage.campaign.estimate import GPU_HOURS_UNAVAILABLE, estimate_campaign
from presage.campaign.status import (
    NodeResult,
    build_retry_manifest,
    campaign_status,
    classify_retryable,
    has_completed_node,
    read_node_result,
    write_node_result,
)
from presage.cli import app

from .campaign_helpers import REPO_ROOT

runner = CliRunner()


# --- CLI wiring -----------------------------------------------------------


def test_campaign_subcommands_exist():
    result = runner.invoke(app, ["campaign", "--help"])
    assert result.exit_code == 0
    for name in (
        "build",
        "audit",
        "summary",
        "estimate",
        "benchmark-build",
        "slurm-render",
        "status",
        "retry-manifest",
        "materialize-stage",
        "run-bundle",
        "extract-descriptors",
        "build-neb-stage",
    ):
        assert name in result.stdout


def test_audit_passes_on_a_built_plan(small_campaign_plan):
    result = runner.invoke(
        app,
        [
            "campaign",
            "audit",
            "--root",
            str(small_campaign_plan["root"]),
            "--config",
            str(small_campaign_plan["config_path"]),
            "--bulk-root",
            str(small_campaign_plan["bulk_root"]),
            "--surface-root",
            str(small_campaign_plan["surface_root"]),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "audit: OK" in result.stdout


def test_audit_exits_non_zero_on_a_tampered_plan(small_campaign_plan, tmp_path):
    import shutil

    root = tmp_path / "campaign"
    shutil.copytree(small_campaign_plan["root"], root)
    manifest = store.read_manifest(root)
    manifest["experiment_table_read"] = True
    store.manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))

    result = runner.invoke(
        app,
        [
            "campaign",
            "audit",
            "--root",
            str(root),
            "--config",
            str(small_campaign_plan["config_path"]),
        ],
    )
    assert result.exit_code != 0
    assert "experiment_table_read" in result.stdout


def test_summary_reports_the_plan_and_its_caveats(small_campaign_plan):
    result = runner.invoke(
        app, ["campaign", "summary", "--root", str(small_campaign_plan["root"])]
    )
    assert result.exit_code == 0, result.stdout
    assert "statically resolved" in result.stdout
    assert "never differenced against each other" in result.stdout
    assert "No UMA calculation has been performed" in result.stdout


def test_summary_requires_a_built_plan(tmp_path):
    result = runner.invoke(app, ["campaign", "summary", "--root", str(tmp_path)])
    assert result.exit_code != 0


def test_extract_descriptors_reports_undefined_entries(small_campaign_plan):
    """`--contract-only` prints the contract; extraction proper needs results."""
    result = runner.invoke(
        app,
        [
            "campaign",
            "extract-descriptors",
            "--root",
            str(small_campaign_plan["root"]),
            "--contract-only",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "delta_G_H_eV" in result.stdout
    assert "UNAVAILABLE" in result.stdout
    assert "oc25_raw_attachment_delta_E_eV" in result.stdout


def test_build_neb_stage_describes_the_gate(small_campaign_plan):
    result = runner.invoke(
        app, ["campaign", "build-neb-stage", "--root", str(small_campaign_plan["root"])]
    )
    assert result.exit_code == 0, result.stdout
    assert "Solvated NEB is disabled by default" in result.stdout
    assert "not activation free energies" in result.stdout


def test_run_bundle_defaults_to_a_dry_run(small_campaign_plan, tmp_path):
    """The destructive path requires the gated checkpoint and is opt-in."""
    from presage.campaign.slurm import load_slurm_profile, render_campaign

    from .campaign_helpers import write_slurm_profile

    output = tmp_path / "slurm"
    render_campaign(
        nodes=store.read_nodes(small_campaign_plan["root"]),
        profile=load_slurm_profile(write_slurm_profile(tmp_path)),
        campaign_root=small_campaign_plan["root"],
        output_root=output,
    )
    manifest = next(output.glob("bundles_*.json"))
    result = runner.invoke(
        app,
        [
            "campaign",
            "run-bundle",
            "--root",
            str(small_campaign_plan["root"]),
            "--bundle-manifest",
            str(manifest),
            "--task-index",
            "0",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "Dry run" in result.stdout
    assert "SEQUENTIALLY in one process" in result.stdout


# --- Estimation -----------------------------------------------------------


def test_estimate_refuses_to_invent_gpu_hours(small_campaign_plan):
    nodes = store.read_nodes(small_campaign_plan["root"])
    report = estimate_campaign(nodes=nodes, config=small_campaign_plan["config"])
    assert report["gpu_hours_estimate"] is None
    assert report["gpu_hours_estimate_status"] == GPU_HOURS_UNAVAILABLE
    assert report["upper_bound_force_evaluations_total"] > 0


def test_estimate_cli_says_gpu_hours_are_unavailable(small_campaign_plan):
    result = runner.invoke(
        app,
        [
            "campaign",
            "estimate",
            "--root",
            str(small_campaign_plan["root"]),
            "--config",
            str(small_campaign_plan["config_path"]),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "UNAVAILABLE" in result.stdout
    assert "will not fabricate a GPU-hour number" in result.stdout


def test_estimate_reports_deterministic_upper_bounds(small_campaign_plan):
    nodes = store.read_nodes(small_campaign_plan["root"])
    report = estimate_campaign(nodes=nodes, config=small_campaign_plan["config"])
    assert report["upper_bound_optimizer_steps"] > 0
    assert report["total_md_force_evaluations"] > 0
    assert report["n_gpu_nodes"] + report["n_cpu_nodes"] == report["n_nodes"]
    assert set(report["nodes_by_task"]) <= {"omat", "oc25"}


def test_estimate_with_a_benchmark_produces_a_labelled_extrapolation(
    small_campaign_plan,
):
    nodes = store.read_nodes(small_campaign_plan["root"])
    benchmark = {
        "benchmark_root": "/tmp/benchmark",
        "measurements": [
            {
                "label": "omat_crystalline_small",
                "task": "omat",
                "workflow": "relaxation",
                "n_atoms": 40,
                "force_evaluations": 5,
                "wall_time_s": 2.0,
            },
            {
                "label": "oc25_slab",
                "task": "oc25",
                "workflow": "relaxation",
                "n_atoms": 80,
                "force_evaluations": 5,
                "wall_time_s": 6.0,
            },
        ],
    }
    report = estimate_campaign(
        nodes=nodes, config=small_campaign_plan["config"], benchmark=benchmark
    )
    assert report["gpu_hours_estimate"] is not None
    assert report["gpu_hours_estimate"] > 0
    assert "NOT exact" in report["gpu_hours_estimate_status"]
    calibration = report["calibration"]
    assert calibration["n_measurements"] == 2
    assert "queue wait time excluded" in calibration["assumptions"]


def test_estimate_refuses_calibration_from_empty_measurements(small_campaign_plan):
    nodes = store.read_nodes(small_campaign_plan["root"])
    report = estimate_campaign(
        nodes=nodes,
        config=small_campaign_plan["config"],
        benchmark={"measurements": []},
    )
    assert report["gpu_hours_estimate"] is None


# --- Benchmark separation -------------------------------------------------


def test_benchmark_plan_is_clearly_not_production(small_campaign_plan, tmp_path):
    import pandas as pd

    bulk = pd.read_csv(small_campaign_plan["bulk_root"] / "structures.csv")
    surface = pd.read_csv(
        small_campaign_plan["surface_root"] / "surface_structures.csv"
    )
    plan = build_benchmark_plan(
        config=small_campaign_plan["config"],
        bulk=bulk,
        surface=surface,
        bulk_root=small_campaign_plan["bulk_root"],
        surface_root=small_campaign_plan["surface_root"],
    )
    assert plan["is_benchmark"] is True
    assert plan["warning"] == BENCHMARK_WARNING
    assert all(selection["is_benchmark"] for selection in plan["selections"])
    # Truncated relative to production.
    assert plan["protocol"]["relaxation_steps"] < (
        small_campaign_plan["config"].relaxation.bulk_relax.max_steps + 1
    )

    output = tmp_path / "benchmark"
    write_benchmark_plan(output, plan)
    assert is_benchmark_tree(output)
    assert not is_benchmark_tree(small_campaign_plan["root"])
    assert BENCHMARK_WARNING in (output / "README.txt").read_text()


def test_benchmark_cli_writes_its_own_tree(small_campaign_plan, tmp_path):
    result = runner.invoke(
        app,
        [
            "campaign",
            "benchmark-build",
            "--root",
            str(small_campaign_plan["root"]),
            "--output",
            str(tmp_path / "bench"),
            "--config",
            str(small_campaign_plan["config_path"]),
            "--bulk-root",
            str(small_campaign_plan["bulk_root"]),
            "--surface-root",
            str(small_campaign_plan["surface_root"]),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "BENCHMARK ONLY" in result.stdout
    assert is_benchmark_tree(tmp_path / "bench")


# --- Node state / retry ---------------------------------------------------


def _result(node_id: str, **overrides) -> NodeResult:
    payload = dict(
        node_id=node_id,
        hypothesis_key=f"key/{node_id}",
        stage="A",
        node_kind="bulk_relax",
        workflow_kind="relaxation",
        state="failed",
    )
    payload.update(overrides)
    return NodeResult(**payload)


def test_completion_marker_is_the_only_definition_of_done(tmp_path):
    node_id = "a" * 64
    assert not has_completed_node(tmp_path, node_id)
    write_node_result(tmp_path, _result(node_id, state="success"))
    assert has_completed_node(tmp_path, node_id)
    assert read_node_result(tmp_path, node_id).state == "success"


def test_failure_classes_are_not_conflated():
    transient = _result("a", failure_class="execution_error", attempt=1)
    allowed, reason = classify_retryable(
        transient, max_attempts_transient=3, max_attempts_not_converged=1
    )
    assert allowed and "transient" in reason

    blocked = _result("b", state="blocked", failure_class="invalid_materialization")
    allowed, reason = classify_retryable(
        blocked, max_attempts_transient=3, max_attempts_not_converged=1
    )
    assert not allowed and "terminal" in reason

    not_converged = _result("c", state="not_converged", failure_class="not_converged")
    allowed, _ = classify_retryable(
        not_converged, max_attempts_transient=3, max_attempts_not_converged=1
    )
    assert not allowed  # budget of 1 already used by this attempt


def test_transient_retries_are_bounded():
    exhausted = _result("a", failure_class="execution_error", attempt=3)
    allowed, reason = classify_retryable(
        exhausted, max_attempts_transient=3, max_attempts_not_converged=1
    )
    assert not allowed and "budget exhausted" in reason


def test_an_unclassified_failure_is_treated_as_terminal():
    weird = _result("a", failure_class="incompatible_checkpoint")
    allowed, _ = classify_retryable(
        weird, max_attempts_transient=99, max_attempts_not_converged=99
    )
    assert not allowed


def test_status_and_retry_manifest_report_on_disk_state(small_campaign_plan, tmp_path):
    nodes = store.read_nodes(small_campaign_plan["root"])[:5]
    results_root = tmp_path / "results"
    write_node_result(results_root, _result(nodes[0].node_id, state="success"))
    write_node_result(
        results_root,
        _result(nodes[1].node_id, state="failed", failure_class="execution_error"),
    )
    write_node_result(
        results_root,
        _result(
            nodes[2].node_id, state="blocked", failure_class="invalid_materialization"
        ),
    )

    status = campaign_status(nodes=nodes, results_root=results_root)
    assert status["by_state"]["success"] == 1
    assert status["by_state"]["planned"] == 2
    assert len(status["failures"]) == 2

    manifest = build_retry_manifest(
        nodes=nodes,
        results_root=results_root,
        max_attempts_transient=3,
        max_attempts_not_converged=1,
    )
    assert manifest["n_retryable"] == 1
    assert manifest["n_skipped"] == 1


# --- Environment ----------------------------------------------------------


def test_environment_manifest_records_what_a_result_needs(tmp_path):
    manifest = environment_manifest(include_torch=False)
    assert manifest["required_python_series"] == PRODUCTION_PYTHON_SERIES
    # The actual interpreter patch release is recorded as provenance,
    # distinct from the (major.minor-only) requirement.
    assert manifest["python_version"].startswith(PRODUCTION_PYTHON_SERIES)
    for package in ("presage", "fairchem-core", "torch", "ase", "numpy", "pymatgen"):
        assert package in manifest["packages"]


def test_environment_consistency_accepts_any_matching_patch_release():
    """Any 3.11.x patch is acceptable; the cluster need not match a laptop's
    exact patch version."""
    manifest = environment_manifest(include_torch=False)
    manifest["python_version"] = "3.11.2"  # a different patch than local
    assert check_environment_consistency(manifest) == []


def test_environment_consistency_flags_a_wrong_python_series():
    manifest = environment_manifest(include_torch=False)
    manifest["python_version"] = "3.99.0"
    problems = check_environment_consistency(manifest)
    assert any("not in the required 3.11.x series" in p for p in problems)


def test_environment_consistency_requires_cuda_when_asked():
    manifest = environment_manifest(include_torch=False)
    manifest["cuda_available"] = False
    problems = check_environment_consistency(manifest, require_cuda=True)
    assert any("CUDA is not available" in p for p in problems)


def test_python_version_file_is_local_dev_convenience_not_an_hpc_pin():
    """`.python-version` pins the local dev series for convenience; it is
    not itself interpreted as the HPC scientific requirement."""
    pinned = (REPO_ROOT / ".python-version").read_text().strip()
    assert pinned == PRODUCTION_PYTHON_SERIES


def test_preflight_structure_runs_without_loading_a_model(
    tmp_path, small_campaign_plan
):
    """`load_model=False` exercises everything except the gated download."""
    from presage.campaign.preflight import cache_environment, run_preflight

    report = run_preflight(
        config=small_campaign_plan["config"],
        mode="offline",
        device="cpu",
        results_root=tmp_path / "results",
        load_model=False,
    )
    names = {check.name for check in report.checks}
    assert "results_filesystem_writable" in names
    assert "checkpoint_and_calculators" in names
    assert all("TOKEN" not in key.upper() for key in cache_environment())


@pytest.mark.parametrize("command", ["status", "retry-manifest"])
def test_runtime_commands_need_a_built_plan(command, tmp_path):
    result = runner.invoke(app, ["campaign", command, "--root", str(tmp_path)])
    assert result.exit_code != 0


# --- The benchmark is executable ------------------------------------------


@pytest.fixture
def benchmark_tree(small_campaign_plan, tmp_path):
    import pandas as pd

    from presage.campaign.benchmark import build_benchmark_plan, write_benchmark_plan

    bulk = pd.read_csv(small_campaign_plan["bulk_root"] / "structures.csv")
    surface = pd.read_csv(
        small_campaign_plan["surface_root"] / "surface_structures.csv"
    )
    plan = build_benchmark_plan(
        config=small_campaign_plan["config"],
        bulk=bulk,
        surface=surface,
        bulk_root=small_campaign_plan["bulk_root"],
        surface_root=small_campaign_plan["surface_root"],
    )
    root = tmp_path / "benchmark"
    write_benchmark_plan(root, plan)
    return root


def test_benchmark_run_measures_and_writes_results(benchmark_tree, small_campaign_plan):
    """A fake pool drives the real benchmark path: no model, no network."""
    from presage.campaign.benchmark import BENCHMARK_RESULTS_FILENAME, run_benchmark

    from .campaign_helpers import fake_pool

    results = run_benchmark(
        benchmark_root=benchmark_tree,
        output_root=benchmark_tree,
        config=small_campaign_plan["config"],
        pool=fake_pool(),
    )
    assert results["measurements"]
    for measurement in results["measurements"]:
        assert measurement["wall_time_s"] >= 0.0
        assert measurement["force_evaluations"] >= 1
        assert measurement["n_atoms"] > 0
        assert measurement["task"] in ("omat", "oc25")
        assert measurement["workflow"] in (
            "single_point",
            "relaxation",
            "melt_quench_md",
        )
        assert measurement["is_benchmark"] is True
    assert (benchmark_tree / BENCHMARK_RESULTS_FILENAME).is_file()


def test_benchmark_results_feed_the_estimate_without_manual_editing(
    benchmark_tree, small_campaign_plan
):
    from presage.campaign.benchmark import run_benchmark
    from presage.campaign.estimate import load_benchmark_results

    from .campaign_helpers import fake_pool

    run_benchmark(
        benchmark_root=benchmark_tree,
        output_root=benchmark_tree,
        config=small_campaign_plan["config"],
        pool=fake_pool(),
    )
    loaded = load_benchmark_results(benchmark_tree)
    assert loaded is not None
    report = estimate_campaign(
        nodes=store.read_nodes(small_campaign_plan["root"]),
        config=small_campaign_plan["config"],
        benchmark=loaded,
    )
    assert report["gpu_hours_estimate"] is not None
    assert "NOT exact" in report["gpu_hours_estimate_status"]
    assert report["calibration"]["n_measurements"] >= 1


def test_benchmark_output_cannot_be_mistaken_for_production(
    benchmark_tree, small_campaign_plan
):
    from presage.campaign.benchmark import (
        BENCHMARK_RESULTS_FILENAME,
        is_benchmark_tree,
        run_benchmark,
    )

    from .campaign_helpers import fake_pool

    run_benchmark(
        benchmark_root=benchmark_tree,
        output_root=benchmark_tree,
        config=small_campaign_plan["config"],
        pool=fake_pool(),
    )
    payload = json.loads((benchmark_tree / BENCHMARK_RESULTS_FILENAME).read_text())
    assert payload["is_benchmark"] is True
    assert "BENCHMARK ONLY" in payload["warning"]
    assert is_benchmark_tree(benchmark_tree)
    # Nothing was written into a production node results tree.
    assert not (benchmark_tree / "nodes").exists()


def test_benchmark_run_needs_a_plan(tmp_path, small_campaign_plan):
    from presage.campaign.benchmark import run_benchmark

    from .campaign_helpers import fake_pool

    with pytest.raises(FileNotFoundError):
        run_benchmark(
            benchmark_root=tmp_path / "nothing",
            output_root=tmp_path / "out",
            config=small_campaign_plan["config"],
            pool=fake_pool(),
        )


# --- W&B is genuinely available and honestly logged -----------------------


def test_wandb_is_a_locked_project_dependency():
    """The example profile defaults to offline mode, so `uv sync --frozen`
    must actually provide the SDK."""
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    dependencies = pyproject["project"]["dependencies"]
    assert any(spec.startswith("wandb") for spec in dependencies), dependencies


def test_wandb_is_importable_in_this_environment():
    import wandb

    assert wandb.__version__


def test_requirements_hpc_exports_wandb():
    """The non-uv fallback must install it too."""
    text = (REPO_ROOT / "requirements-hpc.txt").read_text()
    assert "\nwandb==" in text
    assert "uv export" in text  # still generated, never hand-maintained


def test_telemetry_logs_the_actual_resolved_calculation_id():
    """A dynamic node's own field is null; the RESULT knows the real ID."""
    from presage.campaign.nodes import build_node
    from presage.campaign.telemetry import node_telemetry_payload

    node = build_node(
        hypothesis_key="surface/root/fcc(111)/x0.2000/rep0/bulk_like/relax",
        stage="C",
        node_kind="surface_root_relax",
        workflow_kind="relaxation",
        workflow_params={"max_steps": 5},
        checkpoint="uma-s-1p2p1",
        task_name="oc25",
    )
    assert node.resolved_calculation_id is None
    payload = node_telemetry_payload(
        campaign_name="production_v1",
        manifest_sha256=None,
        git_commit=None,
        node=node,
        status="success",
        resolved_calculation_id="c" * 64,
    )
    assert payload["resolved_calculation_id"] == "c" * 64


def test_worker_environment_provenance_is_captured_once(executed_campaign):
    """Hardware is probed once per worker, not once per node."""
    context = executed_campaign["context"]
    first = context.environment_provenance()
    assert first is context.environment_provenance()
    for key in ("python_version", "torch_version", "packages"):
        assert key in first


def test_node_results_record_execution_provenance(executed_campaign):
    from presage.campaign.status import read_node_result

    node = executed_campaign["nodes"][0]
    result = read_node_result(executed_campaign["results_root"], node.node_id)
    assert result is not None
    provenance = json.loads(result.environment_json)
    assert provenance["python_version"].startswith("3.11")
    assert "torch_version" in provenance
    assert "cuda_available" in provenance
    assert result.bundle_id == "test-bundle"
