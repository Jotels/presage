"""`presage campaign ...` subcommands.

    build              plan the production DAG from the PR3/PR4 ensembles
    audit              independently re-verify a written plan
    summary            human-readable overview of the plan
    estimate           deterministic work units (+ GPU-hours IF calibrated)
    benchmark-build    select representative structures for calibration
    slurm-render       render staged job-array scripts and a runbook
    status             on-disk node states from a results tree
    retry-manifest     which failed nodes may legitimately be retried
    materialize-stage  CPU-side production materialization for one stage
    run-bundle         the GPU worker: execute one array task's bundle
    extract-descriptors  apply the frozen descriptor contract to results
    plan-layer-repair    which nodes the surface-layer fix invalidates
    build-neb-stage    gate and emit the dry-Volmer NEB follow-up
    preflight          verify a cluster environment (loads the real model)

`slurm-render` writes scripts; it NEVER calls `sbatch`. `preflight` is the
only command that loads the gated checkpoint, and it is never run by the
test suite.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Any

import typer

from presage.calc.io import assert_safe_output_root
from presage.campaign import store
from presage.campaign.audit import audit_campaign_plan
from presage.campaign.benchmark import (
    build_benchmark_plan,
    write_benchmark_plan,
)
from presage.campaign.config import (
    ProductionCampaignConfig,
    WandbConfig,
    load_campaign_config,
    resolve_default_campaign_config_path,
)
from presage.campaign.descriptors import all_descriptors
from presage.campaign.estimate import estimate_campaign, load_benchmark_results
from presage.campaign.plan import build_campaign_plan, load_plan_inputs
from presage.campaign.slurm import load_slurm_profile, render_campaign
from presage.campaign.status import (
    build_retry_manifest,
    campaign_status,
    write_json,
)
from presage.errors import UnsafeOutputRootError
from presage.ingest.hashing import sha256_file

campaign_app = typer.Typer(
    name="campaign",
    help="Production UMA calculation campaign: planning, audit and execution.",
)


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(code=1)


def _config(path: Path | None) -> ProductionCampaignConfig:
    return load_campaign_config(path or resolve_default_campaign_config_path())


def _surface_config(path: Path | None) -> Any:
    """The PR4 surface config, needed to rematerialize production slabs."""
    from presage.ensemble.surface.config import (
        load_surface_ensemble_config,
        resolve_default_surface_config_path,
    )

    return load_surface_ensemble_config(path or resolve_default_surface_config_path())


def _telemetry_config(
    config: ProductionCampaignConfig, mode: str, directory: str | None
) -> WandbConfig:
    """The campaign's telemetry settings with the profile's overrides.

    Telemetry is never authoritative, so an unrecognised mode degrades to
    `disabled` rather than failing a production bundle.
    """
    payload = config.telemetry.wandb.model_dump()
    if mode in ("disabled", "offline", "online"):
        payload["mode"] = mode
    else:
        payload["mode"] = "disabled"
    if directory:
        payload["directory"] = directory
    return WandbConfig.model_validate(payload)


def _cpu_only_pool() -> Any:
    """A pool for CPU-only bundles: no model is loaded at all.

    Materialization and descriptor extraction never evaluate a potential,
    so a materialization array task must not pay for (or require) the
    checkpoint.
    """
    from presage.campaign.runner import CalculatorPool

    def refuse(task_name: str) -> Any:
        raise RuntimeError(
            f"a CPU-only bundle asked for a {task_name!r} calculator; this "
            "array task was classed as materialization/descriptor work"
        )

    return CalculatorPool(refuse, resolved_device="cpu")


@campaign_app.command("build")
def build(
    config: Annotated[
        Path | None, typer.Option("--config", help="Production campaign config YAML.")
    ] = None,
    bulk_root: Annotated[
        Path, typer.Option("--bulk-root", help="Generated PR3 bulk ensemble.")
    ] = Path("data/ensembles/bulk"),
    surface_root: Annotated[
        Path, typer.Option("--surface-root", help="Generated PR4 surface ensemble.")
    ] = Path("data/ensembles/surface"),
    output: Annotated[
        Path, typer.Option("--output", help="Campaign plan output root.")
    ] = Path("data/campaigns/production_v1"),
    bulk_config: Annotated[Path, typer.Option("--bulk-config")] = Path(
        "configs/bulk_ensemble.yaml"
    ),
    surface_config: Annotated[Path, typer.Option("--surface-config")] = Path(
        "configs/surface_ensemble.yaml"
    ),
    force: Annotated[bool, typer.Option("--force")] = False,
) -> None:
    """Build the static pre-HPC campaign plan. Loads no model, runs no GPU."""
    if not (bulk_root / "structures.csv").is_file():
        raise _fail(f"no structures.csv under {bulk_root}; run generate-bulk first")
    if not (surface_root / "surface_structures.csv").is_file():
        raise _fail(
            f"no surface_structures.csv under {surface_root}; run "
            "generate-surface first"
        )

    config_path = config or resolve_default_campaign_config_path()
    campaign_config = load_campaign_config(config_path)
    bulk, surface = load_plan_inputs(bulk_root=bulk_root, surface_root=surface_root)
    plan = build_campaign_plan(bulk=bulk, surface=surface, config=campaign_config)

    try:
        manifest = store.write_campaign_plan(
            root=output,
            plan=plan,
            config=campaign_config,
            config_path=config_path,
            bulk_root=bulk_root,
            surface_root=surface_root,
            bulk_config_path=bulk_config if bulk_config.is_file() else None,
            surface_config_path=surface_config if surface_config.is_file() else None,
            force=force,
        )
    except (store.CampaignPlanExistsError, UnsafeOutputRootError) as exc:
        raise _fail(str(exc)) from exc

    typer.echo("PRESAGE production campaign plan")
    typer.echo("===============================")
    typer.echo(f"campaign:            {manifest['campaign_name']}")
    typer.echo(f"nodes:               {manifest['n_nodes']}")
    typer.echo(f"dependencies:        {manifest['n_dependencies']}")
    typer.echo(
        f"statically resolved: {manifest['n_static_resolved_nodes']} "
        "(input structure already exists)"
    )
    typer.echo(
        f"dynamic:             {manifest['n_dynamic_nodes']} "
        "(input structure does not exist until upstream runs)"
    )
    typer.echo("\nby stage:")
    for stage, count in manifest["nodes_by_stage"].items():
        typer.echo(f"  {stage}: {count}")
    typer.echo("\nby node kind:")
    for kind, count in manifest["nodes_by_kind"].items():
        typer.echo(f"  {kind:<36} {count:>5}")
    typer.echo(f"\ntask routing:  {manifest['nodes_by_task']}")
    typer.echo(f"issues:        {manifest['n_issues']}")
    for code, count in manifest.get("issues_by_code", {}).items():
        typer.echo(f"  {code}: {count}")
    typer.echo(f"\noutput root:   {output}")
    typer.echo(f"manifest:      {store.manifest_path(output)}")
    typer.echo(
        "\nNo UMA model was loaded and no calculation was run: this is a plan, "
        "not a result."
    )


@campaign_app.command("audit")
def audit(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    config: Annotated[Path | None, typer.Option("--config")] = None,
    bulk_root: Annotated[Path, typer.Option("--bulk-root")] = Path(
        "data/ensembles/bulk"
    ),
    surface_root: Annotated[Path, typer.Option("--surface-root")] = Path(
        "data/ensembles/surface"
    ),
) -> None:
    """Independently re-verify a written campaign plan."""
    if not root.is_dir():
        raise _fail(f"campaign plan root not found: {root}")
    report = audit_campaign_plan(
        root,
        _config(config),
        bulk_root=bulk_root if bulk_root.is_dir() else None,
        surface_root=surface_root if surface_root.is_dir() else None,
    )

    typer.echo("PRESAGE campaign plan audit")
    typer.echo("===========================")
    typer.echo(f"root:                  {root}")
    typer.echo(f"nodes checked:         {report.n_nodes_checked}")
    typer.echo(f"dependencies checked:  {report.n_dependencies_checked}")
    typer.echo(f"static specs checked:  {report.n_static_specs_checked}")
    errors = report.errors
    warnings = report.warnings
    infos = [f for f in report.findings if f.severity == "info"]
    typer.echo(f"errors:                {len(errors)}")
    typer.echo(f"warnings:              {len(warnings)}")
    typer.echo(f"info:                  {len(infos)}")
    for finding in report.findings:
        marker = {"error": "ERROR", "warning": "warn ", "info": "info "}.get(
            finding.severity, "info "
        )
        suffix = f" [{finding.node_id[:12]}]" if finding.node_id else ""
        typer.echo(f"  {marker} {finding.code}: {finding.message}{suffix}")
    if not report.ok:
        raise typer.Exit(code=1)
    typer.echo("audit: OK")


@campaign_app.command("summary")
def summary(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
) -> None:
    """Print a compact scientific summary of the campaign plan."""
    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    manifest = store.read_manifest(root)
    nodes = store.read_nodes(root)
    resources = json.loads((root / store.RESOURCE_SUMMARY_JSON).read_text())

    typer.echo("PRESAGE production campaign summary")
    typer.echo("===================================")
    typer.echo(f"campaign:      {manifest['campaign_name']}")
    typer.echo(f"generated_at:  {manifest['generated_at']}")
    typer.echo(f"config_sha256: {manifest['config_sha256']}")
    typer.echo(f"checkpoint:    {manifest['checkpoint']}")
    typer.echo(
        f"tasks:         bulk={manifest['bulk_task']}, "
        f"interface={manifest['interface_task']} "
        "(never differenced against each other)"
    )
    typer.echo(f"nodes:         {manifest['n_nodes']}")
    typer.echo(
        f"  statically resolved: {manifest['n_static_resolved_nodes']}  "
        f"dynamic: {manifest['n_dynamic_nodes']}"
    )

    typer.echo("\nby stage:")
    stage_names = {
        "A": "crystalline bulk OMat SP + relax, melt pre-relax",
        "B": "melt/quench MD + post-relax, production lattice, OC25 refs",
        "C": "production root surfaces (materialize + OC25 relax)",
        "D": "dry derived: segregation, vacancies",
        "E": "adsorbates, oxygen coverage, explicit water",
        "F": "descriptor extraction",
        "G": "gated dry-Volmer NEB",
    }
    for stage, count in manifest["nodes_by_stage"].items():
        typer.echo(f"  {stage}  {count:>5}   {stage_names.get(stage, '')}")

    typer.echo("\nby node kind:")
    for kind, count in manifest["nodes_by_kind"].items():
        typer.echo(f"  {kind:<38} {count:>5}")

    typer.echo("\nby resource class:")
    for name, payload in resources["resource_classes"].items():
        typer.echo(
            f"  {name:<24} nodes={payload['node_count']:>5}  "
            f"gpu={payload['gpu']}  upper-bound evaluations="
            f"{payload['upper_bound_force_evaluations']:,}"
        )

    families = Counter(str(n.family) for n in nodes if n.family)
    typer.echo("\nhypothesis families covered:")
    for family, count in sorted(families.items()):
        typer.echo(f"  {family:<28} {count:>5}")

    typer.echo("\ndescriptor contract:")
    for definition in all_descriptors():
        typer.echo(f"  [{definition.safety_class:<28}] {definition.name}")

    typer.echo(f"\nissues: {manifest['n_issues']}")
    typer.echo(
        "\nEvery downstream structure here is a PLAN, not a result: production "
        "geometry does not exist until the upstream GPU work has run. No UMA "
        "calculation has been performed, no experiment table was read, and no "
        "OMat energy may ever be subtracted from an OC25 energy."
    )


@campaign_app.command("estimate")
def estimate(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    config: Annotated[Path | None, typer.Option("--config")] = None,
    benchmark_root: Annotated[
        Path | None,
        typer.Option(
            "--benchmark-root",
            help="Directory with measured benchmark_results.json, for GPU-hours.",
        ),
    ] = None,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Report deterministic work units, and GPU-hours only if calibrated."""
    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    nodes = store.read_nodes(root)
    benchmark = load_benchmark_results(benchmark_root) if benchmark_root else None
    report = estimate_campaign(nodes=nodes, config=_config(config), benchmark=benchmark)

    typer.echo("PRESAGE campaign compute estimate")
    typer.echo("=================================")
    typer.echo(f"nodes:              {report['n_nodes']}")
    typer.echo(
        f"  gpu: {report['n_gpu_nodes']}   cpu (materialize/descriptor): "
        f"{report['n_cpu_nodes']}"
    )
    typer.echo("\nnodes by stage:")
    for stage, count in report["nodes_by_stage"].items():
        typer.echo(f"  {stage}: {count}")
    typer.echo("\nnodes by workflow kind:")
    for kind, count in report["nodes_by_workflow_kind"].items():
        typer.echo(f"  {kind:<20} {count:>5}")
    typer.echo("\nnodes by task:")
    for task, count in report["nodes_by_task"].items():
        typer.echo(f"  {task:<8} {count:>5}")
    typer.echo("\nGPU-node atom-count bins:")
    for label, count in report["atom_count_bins"].items():
        typer.echo(f"  {label:<10} {count:>5}")

    typer.echo("\ndeterministic upper bounds:")
    typer.echo(
        f"  optimizer steps (all relaxations): "
        f"{report['upper_bound_optimizer_steps']:,}"
    )
    typer.echo(
        f"  MD force evaluations:              {report['total_md_force_evaluations']:,}"
    )
    typer.echo(
        f"  NEB image force evaluations:       "
        f"{report['upper_bound_neb_image_force_evaluations']:,}"
    )
    typer.echo(
        f"  TOTAL force evaluations:           "
        f"{report['upper_bound_force_evaluations_total']:,}"
    )
    typer.echo(f"\n  {report['work_unit_note']}")

    typer.echo("\nGPU-hours:")
    if report.get("gpu_hours_estimate") is None:
        typer.echo("  UNAVAILABLE -- no benchmark calibration.")
        typer.echo(f"  {report['gpu_hours_estimate_status']}")
        typer.echo(
            "  PRESAGE will not fabricate a GPU-hour number from an unmeasured machine."
        )
    else:
        typer.echo(f"  approximately {report['gpu_hours_estimate']:,} GPU-hours")
        typer.echo(f"  {report['gpu_hours_estimate_status']}")
        for stage, hours in report.get("gpu_hours_by_stage", {}).items():
            typer.echo(f"    stage {stage}: {hours:,}")

    if output is not None:
        write_json(output, report)
        typer.echo(f"\nwritten: {output}")


@campaign_app.command("benchmark-build")
def benchmark_build(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    output: Annotated[Path | None, typer.Option("--output")] = None,
    config: Annotated[Path | None, typer.Option("--config")] = None,
    bulk_root: Annotated[Path, typer.Option("--bulk-root")] = Path(
        "data/ensembles/bulk"
    ),
    surface_root: Annotated[Path, typer.Option("--surface-root")] = Path(
        "data/ensembles/surface"
    ),
) -> None:
    """Select representative structures for a small calibration benchmark."""
    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    destination = output or (root / "benchmark")
    try:
        assert_safe_output_root(destination)
    except UnsafeOutputRootError as exc:
        raise _fail(str(exc)) from exc

    campaign_config = _config(config)
    bulk, surface = load_plan_inputs(bulk_root=bulk_root, surface_root=surface_root)
    plan = build_benchmark_plan(
        config=campaign_config,
        bulk=bulk,
        surface=surface,
        bulk_root=bulk_root,
        surface_root=surface_root,
    )
    path = write_benchmark_plan(destination, plan)

    typer.echo("PRESAGE benchmark plan")
    typer.echo("======================")
    typer.echo(f"selected:  {plan['n_selected']} representative structure(s)")
    for selection in plan["selections"]:
        typer.echo(
            f"  {selection['label']:<28} task={selection['task']:<5} "
            f"atoms={selection['n_atoms']:<5} "
            f"workflows={','.join(selection['workflows'])}"
        )
    if plan["missing_targets"]:
        typer.echo(f"missing targets: {plan['missing_targets']}")
    typer.echo(f"\nplan: {path}")
    typer.echo(f"\n{plan['warning']}")
    typer.echo(
        "\nRun this on the cluster, write benchmark_results.json, then:\n"
        f"  uv run presage campaign estimate --root {root} "
        f"--benchmark-root {destination}"
    )


@campaign_app.command("slurm-render")
def slurm_render(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    profile: Annotated[Path, typer.Option("--profile")] = Path(
        "configs/slurm.example.yaml"
    ),
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Render staged Slurm job-array scripts. NEVER submits anything."""
    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    if not profile.is_file():
        raise _fail(f"Slurm profile not found: {profile}")

    destination = output or (root / "slurm")
    cluster_profile = load_slurm_profile(profile)
    nodes = store.read_nodes(root)
    summary_payload = render_campaign(
        nodes=nodes,
        profile=cluster_profile,
        campaign_root=root,
        output_root=destination,
    )

    typer.echo("PRESAGE Slurm render")
    typer.echo("====================")
    typer.echo(f"profile:      {summary_payload['profile_name']}")
    typer.echo(f"scripts:      {summary_payload['n_scripts']}")
    typer.echo(f"array tasks:  {summary_payload['n_bundles']}")
    typer.echo(f"nodes bundled:{summary_payload['n_nodes_bundled']}")
    for job in summary_payload["stage_jobs"]:
        typer.echo(
            f"  stage {job['stage']}  {job['script']:<44} "
            f"tasks={job['n_array_tasks']:<5} nodes={job['n_nodes']}"
        )
    missing = summary_payload["missing_profile_fields"]
    if missing:
        typer.echo(
            "\nPROFILE INCOMPLETE -- fill these in and re-render: " + ", ".join(missing)
        )
    typer.echo(f"\noutput:   {destination}")
    typer.echo(f"runbook:  {destination / 'submission_plan.txt'}")
    typer.echo(
        "\nPRESAGE did NOT call sbatch. Review the scripts, then submit them "
        "yourself in stage order."
    )


@campaign_app.command("status")
def status(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    results_root: Annotated[Path, typer.Option("--results-root")] = Path(
        "runtime/production_v1/results"
    ),
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Report on-disk node states from a results tree."""
    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    nodes = store.read_nodes(root)
    payload = campaign_status(nodes=nodes, results_root=results_root)

    typer.echo("PRESAGE campaign status")
    typer.echo("=======================")
    typer.echo(f"results root: {results_root}")
    typer.echo(f"nodes:        {payload['n_nodes']}")
    typer.echo("\nby state:")
    for state, count in payload["by_state"].items():
        typer.echo(f"  {state:<16} {count:>5}")
    typer.echo("\nby stage:")
    for stage, states in payload["by_stage"].items():
        rendered = ", ".join(f"{k}={v}" for k, v in states.items())
        typer.echo(f"  {stage}: {rendered}")
    if payload["failures"]:
        typer.echo(f"\nfailures ({len(payload['failures'])}):")
        for failure in payload["failures"][:40]:
            typer.echo(
                f"  [{failure['state']}/{failure['failure_class']}] "
                f"{failure['hypothesis_key']}: {failure['failure_reason']}"
            )
    if output is not None:
        write_json(output, payload)
        typer.echo(f"\nwritten: {output}")


@campaign_app.command("retry-manifest")
def retry_manifest(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    results_root: Annotated[Path, typer.Option("--results-root")] = Path(
        "runtime/production_v1/results"
    ),
    config: Annotated[Path | None, typer.Option("--config")] = None,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """List which failed nodes may legitimately be retried."""
    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    campaign_config = _config(config)
    nodes = store.read_nodes(root)
    payload = build_retry_manifest(
        nodes=nodes,
        results_root=results_root,
        max_attempts_transient=campaign_config.retry.max_attempts_transient,
        max_attempts_not_converged=campaign_config.retry.max_attempts_not_converged,
    )

    typer.echo("PRESAGE campaign retry manifest")
    typer.echo("===============================")
    typer.echo(f"retryable: {payload['n_retryable']}")
    typer.echo(f"skipped:   {payload['n_skipped']}")
    for entry in payload["retryable_nodes"][:40]:
        typer.echo(
            f"  RETRY  {entry['stage']} {entry['node_kind']:<30} "
            f"{entry['failure_class']:<22} {entry['reason']}"
        )
    for entry in payload["skipped_nodes"][:40]:
        typer.echo(
            f"  SKIP   {entry['stage']} {entry['node_kind']:<30} "
            f"{entry['failure_class']:<22} {entry['reason']}"
        )
    typer.echo(
        "\nScientific invalidity is never retried in a loop: blocked and "
        "terminal failures stay skipped until a human intervenes."
    )
    destination = output or (results_root / "retry_manifest.json")
    write_json(destination, payload)
    typer.echo(f"\nwritten: {destination}")


@campaign_app.command("preflight")
def preflight(
    config: Annotated[Path | None, typer.Option("--config")] = None,
    mode: Annotated[str, typer.Option("--mode", help="login | gpu | offline")] = "gpu",
    device: Annotated[str, typer.Option("--device")] = "cuda",
    results_root: Annotated[Path, typer.Option("--results-root")] = Path(
        "runtime/production_v1/results"
    ),
    skip_model: Annotated[
        bool,
        typer.Option("--skip-model", help="Check everything except the checkpoint."),
    ] = False,
) -> None:
    """Verify a cluster environment. LOADS THE REAL GATED CHECKPOINT.

    Run `--mode login` on a login node first to populate the shared cache,
    then `--mode gpu` on an interactive GPU node.
    """
    from presage.campaign.preflight import run_preflight

    if mode not in ("login", "gpu", "offline"):
        raise _fail(f"unknown preflight mode {mode!r}; use login|gpu|offline")

    report = run_preflight(
        config=_config(config),
        mode=mode,  # type: ignore[arg-type]
        device=device,
        results_root=results_root,
        load_model=not skip_model,
    )
    typer.echo("PRESAGE cluster preflight")
    typer.echo("=========================")
    typer.echo(f"mode: {mode}   device: {device}")
    for check in report.checks:
        marker = "ok  " if check.passed else "FAIL"
        typer.echo(f"  [{marker}] {check.name}: {check.detail}")
    typer.echo("\ncache paths (never tokens):")
    for name, value in report.environment.get("cache_paths", {}).items():
        typer.echo(f"  {name}={value}")
    if not report.ok:
        raise typer.Exit(code=1)
    typer.echo("\npreflight: OK")


@campaign_app.command("extract-descriptors")
def extract_descriptors_command(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    results_root: Annotated[Path, typer.Option("--results-root")] = Path(
        "runtime/production_v1/results"
    ),
    config: Annotated[Path | None, typer.Option("--config")] = None,
    bulk_root: Annotated[Path | None, typer.Option("--bulk-root")] = None,
    group: Annotated[
        str | None,
        typer.Option("--group", help="bulk | oc25_reference | surface | neb"),
    ] = None,
    contract_only: Annotated[
        bool,
        typer.Option("--contract-only", help="Print the contract without extracting."),
    ] = False,
) -> None:
    """Extract the frozen descriptors from completed production results.

    Reads the plan, every `node_result.json`, the PR2 calculation outputs
    and the produced structures, and writes the authoritative descriptor
    tables. Incompatible inputs are REFUSED with a recorded reason; nothing
    is fabricated.
    """
    from presage.campaign.extract import DESCRIPTOR_GROUPS, extract_descriptors

    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")

    if contract_only:
        payload = json.loads((root / store.DESCRIPTOR_CONTRACT_JSON).read_text())
        typer.echo("PRESAGE descriptor contract")
        typer.echo("===========================")
        typer.echo(f"version: {payload['descriptor_contract_version']}")
        typer.echo(f"policy:  {payload['policy']}\n")
        for definition in payload["descriptors"]:
            typer.echo(f"{definition['name']}")
            typer.echo(f"  safety class: {definition['safety_class']}")
            typer.echo(f"  formula:      {definition['formula']}")
            typer.echo(f"  units:        {definition['units']}")
            typer.echo(f"  source tasks: {definition['source_tasks']}")
            if definition.get("unavailable_reason"):
                typer.echo(f"  UNAVAILABLE:  {definition['unavailable_reason']}")
            typer.echo("")
        return

    if group is not None and group not in DESCRIPTOR_GROUPS:
        raise _fail(f"unknown descriptor group {group!r}; use {DESCRIPTOR_GROUPS}")
    if not results_root.is_dir():
        raise _fail(
            f"no results tree at {results_root}; run the campaign first "
            "(descriptors are extracted FROM results, never invented)"
        )

    report = extract_descriptors(
        plan_root=root,
        results_root=results_root,
        config=_config(config),
        groups=(group,) if group else None,
        bulk_root=bulk_root,
    )

    typer.echo("PRESAGE descriptor extraction")
    typer.echo("=============================")
    typer.echo(f"groups:      {report['groups_extracted']}")
    typer.echo(f"rows:        {report['n_rows']}")
    typer.echo(f"  computed:    {report['n_computed']}")
    typer.echo(f"  unavailable: {report['n_unavailable']}")
    typer.echo(f"  refused:     {report['n_refused']}")
    typer.echo(f"\noutput: {report['output_root']}")
    typer.echo(f"\n{report['policy']}")


@campaign_app.command("benchmark-run")
def benchmark_run(
    plan: Annotated[Path, typer.Option("--plan")] = Path(
        "data/campaigns/production_v1/benchmark"
    ),
    output: Annotated[Path | None, typer.Option("--output")] = None,
    config: Annotated[Path | None, typer.Option("--config")] = None,
    device: Annotated[str, typer.Option("--device")] = "cuda",
) -> None:
    """Run the truncated calibration benchmark and write its timings.

    Uses the SAME UMAProvider and task calculators as production, but only
    the deliberately truncated benchmark protocols. Output stays in the
    benchmark tree, stamped `is_benchmark`, and is never a production
    scientific result.
    """
    from presage.campaign.benchmark import run_benchmark
    from presage.campaign.runner import uma_calculator_pool

    benchmark_root = plan if plan.is_dir() else plan.parent
    campaign_config = _config(config)
    try:
        pool = uma_calculator_pool(
            checkpoint=campaign_config.uma.checkpoint,
            device=device,
            inference_settings=campaign_config.uma.inference_settings,
        )
    except Exception as exc:  # noqa: BLE001 - reported, never a traceback dump
        raise _fail(
            f"could not load the UMA predictor ({type(exc).__name__}: {exc}). "
            "Run `presage campaign preflight --mode gpu` first."
        ) from exc

    try:
        results = run_benchmark(
            benchmark_root=benchmark_root,
            output_root=output or benchmark_root,
            config=campaign_config,
            pool=pool,
        )
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc

    typer.echo("PRESAGE benchmark run")
    typer.echo("=====================")
    typer.echo(f"measurements: {len(results['measurements'])}")
    for measurement in results["measurements"]:
        typer.echo(
            f"  {measurement['label']:<28} {measurement['workflow']:<16} "
            f"atoms={measurement['n_atoms']:<5} "
            f"evals={measurement['force_evaluations']:<5} "
            f"{measurement['wall_time_s']:.3f} s"
        )
    typer.echo(f"\nwritten: {results['results_path']}")
    typer.echo(f"\n{results['warning']}")
    typer.echo(
        "\nCalibrate the estimate with:\n"
        f"  uv run presage campaign estimate --benchmark-root {benchmark_root}"
    )


@campaign_app.command("run-bundle")
def run_bundle(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    bundle_manifest: Annotated[Path | None, typer.Option("--bundle-manifest")] = None,
    task_index: Annotated[int, typer.Option("--task-index")] = 0,
    stage: Annotated[str | None, typer.Option("--stage")] = None,
    resource_class: Annotated[str | None, typer.Option("--resource-class")] = None,
    results_root: Annotated[Path, typer.Option("--results-root")] = Path(
        "runtime/production_v1/results"
    ),
    bulk_root: Annotated[
        Path | None,
        typer.Option(
            "--bulk-root",
            help=(
                "Defaults to the bulk ensemble root recorded in the "
                "campaign manifest -- the one the plan was actually built "
                "from. An explicit value is verified against the plan's "
                "recorded source hashes before execution."
            ),
        ),
    ] = None,
    config: Annotated[Path | None, typer.Option("--config")] = None,
    surface_config: Annotated[Path | None, typer.Option("--surface-config")] = None,
    device: Annotated[str, typer.Option("--device")] = "cuda",
    telemetry_mode: Annotated[str, typer.Option("--telemetry-mode")] = "disabled",
    telemetry_dir: Annotated[str | None, typer.Option("--telemetry-dir")] = None,
    execute: Annotated[
        bool,
        typer.Option(
            "--execute/--dry-run",
            help="Actually run the bundle (loads the real UMA checkpoint).",
        ),
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Re-run nodes that already succeeded.")
    ] = False,
) -> None:
    """Execute one array task's bundle of nodes, sequentially, on one GPU.

    The rendered Slurm scripts pass `--execute`. Without it this is an
    inspection-only listing, which is what you want when checking a plan on
    a laptop: `--execute` loads the real gated checkpoint.
    """
    from presage.campaign.runner import (
        ExecutionContext,
        StopRequested,
        execute_bundle,
        install_signal_handlers,
        load_bundle,
        telemetry_from,
        uma_calculator_pool,
    )

    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    if bundle_manifest is None:
        raise _fail("--bundle-manifest is required (rendered by slurm-render)")
    manifest_file = (
        bundle_manifest
        if bundle_manifest.is_file()
        else (root / "slurm" / bundle_manifest.name)
    )
    if not manifest_file.is_file():
        raise _fail(f"bundle manifest not found: {bundle_manifest}")

    try:
        bundle_id, node_ids = load_bundle(manifest_file, task_index=task_index)
    except KeyError as exc:
        raise _fail(str(exc)) from exc

    by_id = {node.node_id: node for node in store.read_nodes(root)}
    missing = [node_id for node_id in node_ids if node_id not in by_id]
    if missing:
        raise _fail(f"bundle names {len(missing)} node(s) absent from the plan")
    bundle_nodes = [by_id[node_id] for node_id in node_ids]

    typer.echo(f"bundle {bundle_id}: {len(bundle_nodes)} node(s)")
    typer.echo(f"stage={stage} resource_class={resource_class}")
    typer.echo(f"results root: {results_root}")
    typer.echo(f"telemetry: mode={telemetry_mode} dir={telemetry_dir}")
    for node in bundle_nodes:
        typer.echo(f"  {node.node_kind:<34} {node.hypothesis_key}")

    if not execute:
        typer.echo(
            "\nDry run: no model loaded, nothing executed. Pass --execute (as "
            "the rendered Slurm scripts do) to run these nodes SEQUENTIALLY in "
            "one process, reusing a single UMA predictor; bundling never "
            "changes a node ID or a result."
        )
        return

    # LOAD-BEARING: the runtime worker executes exactly the config the plan
    # was built from, never merely whatever default exists in this checkout.
    # This is verified BEFORE any model is loaded.
    try:
        resolved_config_path, resolved_surface_config_path, resolved_bulk_root = (
            store.resolve_runtime_configs(
                root=root,
                config_override=config,
                surface_config_override=surface_config,
                bulk_root_override=bulk_root,
            )
        )
    except store.RuntimeConfigMismatchError as exc:
        raise _fail(str(exc)) from exc

    campaign_config = _config(resolved_config_path)
    surface = _surface_config(resolved_surface_config_path)
    bulk_root = resolved_bulk_root
    needs_gpu = any(node.is_gpu_workflow for node in bundle_nodes)

    stop = StopRequested()
    install_signal_handlers(stop)

    telemetry = telemetry_from(
        _telemetry_config(campaign_config, telemetry_mode, telemetry_dir),
        run_name=f"{campaign_config.campaign_name}-{bundle_id}",
        tags=[str(stage or ""), str(resource_class or "")],
    )
    telemetry.start()

    try:
        pool = (
            uma_calculator_pool(
                checkpoint=campaign_config.uma.checkpoint,
                device=device,
                inference_settings=campaign_config.uma.inference_settings,
            )
            if needs_gpu
            else _cpu_only_pool()
        )
    except Exception as exc:  # noqa: BLE001 - reported, never a traceback dump
        telemetry.finish()
        raise _fail(
            f"could not load the UMA predictor ({type(exc).__name__}: {exc}). "
            "Run `presage campaign preflight --mode gpu` first."
        ) from exc

    context = ExecutionContext.from_environment(
        results_root=results_root,
        config=campaign_config,
        surface_config=surface,
        bulk_root=bulk_root,
        bundle_id=bundle_id,
        resource_class=resource_class,
        requested_device=device,
        resolved_device=pool.resolved_device,
        force=force,
        stop=stop,
        telemetry=telemetry,
        campaign_manifest_sha256=store.manifest_sha256(root),
    )
    try:
        summary_payload = execute_bundle(
            nodes=bundle_nodes, context=context, pool=pool, plan_root=root
        )
    finally:
        telemetry.finish()

    typer.echo("\n--- bundle complete ---")
    typer.echo(f"executed: {summary_payload['n_executed']}")
    typer.echo(f"skipped (already successful): {summary_payload['n_skipped']}")
    typer.echo(f"by state: {summary_payload['by_state']}")
    typer.echo(f"device:   {summary_payload['resolved_device']}")
    if summary_payload["stopped_early"]:
        typer.echo(
            "stopped early on a termination signal; no false completion marker "
            "was written and a requeue will resume cleanly"
        )


@campaign_app.command("materialize-stage")
def materialize_stage(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    stage: Annotated[str, typer.Option("--stage")] = "C",
    results_root: Annotated[Path, typer.Option("--results-root")] = Path(
        "runtime/production_v1/results"
    ),
) -> None:
    """Report the CPU-side materialization nodes for one stage."""
    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    nodes = [
        node
        for node in store.read_nodes(root)
        if node.stage == stage and node.workflow_kind == "materialize"
    ]
    typer.echo(f"stage {stage}: {len(nodes)} materialization node(s)")
    for node in nodes[:40]:
        typer.echo(f"  {node.node_kind:<34} {node.hypothesis_key}")
    typer.echo(
        "\nMaterialization is CPU-side and requests no GPU. Each node rebuilds "
        "its frozen PR4 recipe on the RELAXED production parent; a hypothesis "
        "that cannot be rebuilt is recorded as blocked, never substituted."
    )
    typer.echo(f"results root: {results_root}")


@campaign_app.command("plan-layer-repair")
def plan_layer_repair_command(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v2"
    ),
    results_root: Annotated[Path, typer.Option("--results-root")] = Path(
        "runtime/production_v2/results"
    ),
    surface_config: Annotated[
        Path | None,
        typer.Option(
            "--surface-config",
            help=(
                "Surface ensemble config. Must be byte-identical to the one "
                "the campaign was built with; defaults to the recorded path."
            ),
        ),
    ] = None,
    config: Annotated[Path | None, typer.Option("--config")] = None,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Identify exactly which nodes the surface-layer fix invalidates.

    READ-ONLY. Replays every successfully materialized parent-surface node
    twice -- once with the layer semantics production-v2 actually ran, once
    with the corrected as-built membership traced from the pristine root
    slab -- proves the legacy replay reproduces what is on disk, and then
    reports the changed nodes plus their full transitive downstream closure.

    It writes a plan and nothing else: no node result is deleted or
    overwritten, no plan file is touched, and no model is ever loaded.
    """
    from presage.campaign.layer_repair import (
        plan_layer_repair,
        write_layer_repair_plan,
    )

    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    if not (results_root / "nodes").is_dir():
        raise _fail(f"no results tree at {results_root}")

    manifest = store.read_manifest(root)
    recorded_hash = manifest.get("surface_config_sha256")
    surface_config_path = surface_config or (
        Path(str(manifest["surface_config_path"]))
        if manifest.get("surface_config_path")
        else None
    )
    if surface_config_path is None or not surface_config_path.is_file():
        raise _fail(
            "the surface ensemble config could not be resolved; pass "
            "--surface-config explicitly"
        )
    actual_hash = sha256_file(surface_config_path)
    if recorded_hash and actual_hash != recorded_hash:
        raise _fail(
            f"the given surface ensemble config ({surface_config_path}) has "
            f"sha256={actual_hash}, but this campaign was materialized with "
            f"sha256={recorded_hash}. Layer membership depends on that "
            "config's layer_tolerance_A; refusing to replay under different "
            "settings than production ran."
        )

    destination = output or (results_root / "analysis" / "layer_repair_plan.json")
    if results_root.resolve() in destination.resolve().parents and (
        "analysis" not in destination.parts
    ):
        raise _fail(
            "refusing to write the repair plan into the production results "
            "tree; choose an analysis directory"
        )

    payload = plan_layer_repair(
        plan_root=root,
        results_root=results_root,
        config=_config(config),
        surface_config=_surface_config(surface_config_path),
        surface_config_sha256=actual_hash,
    )
    written = write_layer_repair_plan(payload, destination)

    typer.echo("PRESAGE surface-layer repair plan")
    typer.echo("=================================")
    typer.echo(f"materializations examined: {payload['n_examined_materializations']}")
    typer.echo(f"fidelity errors:           {payload['n_fidelity_errors']}")
    typer.echo(f"directly changed:          {payload['n_directly_changed']}")
    for kind, count in payload["directly_changed_by_recipe_kind"].items():
        typer.echo(f"    {kind:26s} {count}")
    typer.echo(f"affected nodes (closure):  {payload['n_affected_nodes']}")
    typer.echo(
        f"  successful relaxed:      "
        f"{payload['n_successful_relaxed_hypotheses_affected']}"
    )
    typer.echo(f"  descriptor nodes:        {payload['n_descriptor_nodes_affected']}")
    typer.echo(f"  not-ready descendants:   {payload['n_not_ready_descendants']}")
    typer.echo("")
    typer.echo(f"plan:    {written['plan']}")
    typer.echo(f"summary: {written['summary']}")
    typer.echo("")
    typer.echo(
        "READ-ONLY: nothing was deleted, overwritten or recomputed. Execute "
        "the repair separately, after review."
    )


@campaign_app.command("build-neb-stage")
def build_neb_stage(
    root: Annotated[Path, typer.Option("--root")] = Path(
        "data/campaigns/production_v1"
    ),
    results_root: Annotated[Path, typer.Option("--results-root")] = Path(
        "runtime/production_v1/results"
    ),
) -> None:
    """Report the gated dry-Volmer NEB nodes and their endpoint gate."""
    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    nodes = [node for node in store.read_nodes(root) if node.node_kind == "neb"]
    typer.echo("PRESAGE gated dry-Volmer NEB stage")
    typer.echo("==================================")
    typer.echo(f"candidate NEB nodes: {len(nodes)}")
    for node in nodes:
        typer.echo(
            f"  {node.facet_label or 'n/a':<14} pair={node.reaction_pair_id} "
            f"atoms={node.estimated_atoms}"
        )
    typer.echo(
        "\nA NEB node only executes once BOTH production endpoints have "
        "relaxed successfully and pass the composition / cell / atom-ordering "
        "/ fixed-atom gates. Solvated NEB is disabled by default. Barriers are "
        "OC25 electronic-energy proxies, not activation free energies."
    )
    typer.echo(f"results root: {results_root}")
