"""`presage ordering ...` -- the v3 ordering-landscape campaign.

PLANNING (loads no model, runs nothing, submits nothing):

    build             generate hypotheses and the DAG, enforce caps, write it
    summary           print the exact-count summary of a written plan
    audit             independently re-verify a written plan

EXECUTION -- ONE command submits the campaign:

    launch            audit, prepare reuse, render, check, submit. ALL of it.

    status            what the results tree currently holds
    execution-audit   the terminal report. Describes; never repairs.

OPTIONAL inspection, never prerequisites of `launch`:

    prepare-reuse     verify and link frozen production_v2 results (READ only)
    slurm-render      render every wave script and the final audit. DRY RUN.

INTERNAL, invoked by the rendered Slurm scripts:

    run-bundle        the worker: execute one array task's bundle
    extract-descriptors  apply the frozen v3 contract to the results

`slurm-render` NEVER calls `sbatch`. `launch` does so only with `--submit`,
and only after every safety gate passes. `run-bundle` loads the real gated
checkpoint only with `--execute`, and never at all for a CPU-only bundle.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

if TYPE_CHECKING:  # pragma: no cover - typing only
    from presage.campaign.config import WandbConfig
    from presage.campaign.nodes import WorkflowNodeSpec
    from presage.campaign.slurm import SlurmProfile

ordering_app = typer.Typer(
    name="ordering",
    help="v3 surface chemical-ordering landscape: plan, audit, launch, execute.",
)

_DEFAULT_CONFIG = Path("configs/ordering_landscape_v3.yaml")
_DEFAULT_OUTPUT = Path(".presage_runtime/ordering_landscape_v3/plan")
_DEFAULT_RESULTS = Path(".presage_runtime/ordering_landscape_v3/results")
_DEFAULT_SLURM = Path(".presage_runtime/ordering_landscape_v3/slurm")


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(code=1)


@ordering_app.command("build")
def build(
    config: Annotated[Path, typer.Option("--config")] = _DEFAULT_CONFIG,
    output: Annotated[Path, typer.Option("--output")] = _DEFAULT_OUTPUT,
    force: Annotated[bool, typer.Option("--force")] = False,
) -> None:
    """Plan the v3 campaign. Loads no model, runs nothing, submits nothing."""
    from presage.ordering.caps import CampaignCapExceeded
    from presage.ordering.config import load_ordering_config
    from presage.ordering.inputs import ForbiddenInputError, InputLedger
    from presage.ordering.plan import build_ordering_plan, load_plan_inputs
    from presage.ordering.store import OrderingPlanExistsError, write_ordering_plan

    if not config.is_file():
        raise _fail(f"config not found: {config}")
    ordering_config = load_ordering_config(config)
    ledger = InputLedger(
        tuple(ordering_config.anti_leakage.forbidden_input_path_fragments)
    )
    try:
        inputs = load_plan_inputs(ordering_config, ledger=ledger, base=Path.cwd())
        plan = build_ordering_plan(inputs, ledger=ledger)
    except (CampaignCapExceeded, ForbiddenInputError, FileNotFoundError) as exc:
        raise _fail(f"v3 planning refused: {exc}") from exc
    try:
        manifest = write_ordering_plan(
            root=output, plan=plan, config_path=config, force=force
        )
    except OrderingPlanExistsError as exc:
        raise _fail(str(exc)) from exc

    counts = manifest["counts"]
    caps = manifest["caps"]
    typer.echo("PRESAGE v3 ordering-landscape plan")
    typer.echo("==================================")
    typer.echo(f"campaign:              {manifest['campaign_name']}")
    typer.echo(f"nodes:                 {manifest['n_nodes']}")
    typer.echo(f"hypotheses:            {manifest['n_hypotheses']}")
    typer.echo(
        f"GPU nodes:             {caps['n_gpu_nodes']} / "
        f"{caps['limits']['max_total_gpu_nodes']} cap"
    )
    typer.echo(
        f"NEB nodes:             {caps['n_neb_nodes']} / "
        f"{caps['limits']['max_neb_nodes']} cap"
    )
    typer.echo(f"reused v2 nodes:       {manifest['reuse']['n_reused_nodes']}")
    typer.echo(f"new GPU nodes:         {counts['total_gpu_nodes_new']}")
    typer.echo(f"issues:                {manifest['n_issues']}")
    for code, count in manifest["issues_by_code"].items():
        typer.echo(f"  {code}: {count}")
    typer.echo(f"\noutput root:           {output}")
    typer.echo(
        "\nNo UMA model was loaded, no calculation ran, nothing was submitted, "
        "and no HER outcome was read: this is a plan, not a result."
    )


@ordering_app.command("summary")
def summary(
    root: Annotated[Path, typer.Option("--root")] = _DEFAULT_OUTPUT,
) -> None:
    """Print the exact-count summary of a written v3 plan."""
    from presage.ordering import store

    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    typer.echo((root / store.SUMMARY_MD).read_text())


@ordering_app.command("audit")
def audit(
    root: Annotated[Path, typer.Option("--root")] = _DEFAULT_OUTPUT,
) -> None:
    """Independently re-verify a written v3 plan."""
    from presage.ordering.audit import audit_ordering_plan

    if not root.is_dir():
        raise _fail(f"plan root not found: {root}")
    report = audit_ordering_plan(root)
    typer.echo("PRESAGE v3 ordering plan audit")
    typer.echo("==============================")
    typer.echo(f"nodes checked:         {report.n_nodes_checked}")
    typer.echo(f"dependencies checked:  {report.n_dependencies_checked}")
    typer.echo(f"errors:                {len(report.errors)}")
    typer.echo(f"warnings:              {len(report.warnings)}")
    for finding in report.findings:
        marker = {"error": "ERROR", "warning": "warn "}.get(finding.severity, "info ")
        suffix = f" [{finding.node_id[:12]}]" if finding.node_id else ""
        typer.echo(f"  {marker} {finding.code}: {finding.message}{suffix}")
    if not report.ok:
        raise typer.Exit(code=1)
    typer.echo("audit: OK")


# --- Execution -------------------------------------------------------------


def _load_plan(root: Path) -> list[WorkflowNodeSpec]:
    from presage.campaign import store as campaign_store
    from presage.ordering import store

    if not store.has_completed_plan(root):
        raise _fail(f"no campaign_manifest.json under {root}")
    return campaign_store.read_nodes(root)


def _load_profile(path: Path) -> SlurmProfile:
    from presage.campaign.slurm import load_slurm_profile

    if not path.is_file():
        raise _fail(f"Slurm profile not found: {path}")
    return load_slurm_profile(path)


def _results_root(override: Path | None, profile: SlurmProfile) -> Path:
    """The ONE results tree a render and its jobs both use.

    Defaults to the profile's own `runtime.results_root`, because that is
    what the rendered scripts would otherwise write to. Classifying against
    one tree while the jobs wrote to another would silently reschedule
    finished work, or skip work that never ran.
    """
    return override if override is not None else Path(profile.runtime.results_root)


@ordering_app.command("prepare-reuse")
def prepare_reuse(
    root: Annotated[Path, typer.Option("--root")] = _DEFAULT_OUTPUT,
    results_root: Annotated[
        Path | None,
        typer.Option(
            "--results-root",
            help=(
                "Where reuse is linked. Defaults to the profile's "
                "runtime.results_root when --profile is given, so reuse can "
                "never be hydrated into a different tree from the one the "
                "jobs will write to."
            ),
        ),
    ] = None,
    profile: Annotated[Path | None, typer.Option("--profile")] = None,
    v2_results_root: Annotated[
        Path | None,
        typer.Option(
            "--v2-results-root",
            help=(
                "The frozen production_v2 RESULT tree. Read only, never "
                "written to. Supplied here and never in the plan: a "
                "filesystem path is execution policy, not scientific identity."
            ),
        ),
    ] = None,
    mode: Annotated[str, typer.Option("--mode")] = "symlink",
) -> None:
    """Verify and link exact-identity production_v2 results into the v3 tree.

    OPTIONAL. `ordering launch --v2-results-root ...` does this itself;
    this command exists to inspect or rehearse the reuse decision alone.
    """
    from presage.ordering.runtime_reuse import RuntimeReuseError, prepare_reuse

    _load_plan(root)
    if v2_results_root is None:
        raise _fail("--v2-results-root is required")
    if results_root is None:
        results_root = (
            _results_root(None, _load_profile(profile))
            if profile is not None
            else _DEFAULT_RESULTS
        )
    try:
        payload = prepare_reuse(
            plan_root=root,
            results_root=results_root,
            v2_results_root=v2_results_root,
            mode=mode,
        )
    except RuntimeReuseError as exc:
        raise _fail(f"runtime reuse refused: {exc}") from exc

    typer.echo("PRESAGE v3 runtime reuse")
    typer.echo("========================")
    typer.echo(f"identity rule:        {payload['identity_rule']}")
    typer.echo(f"v2 results root:      {payload['v2_results_root']}")
    typer.echo(f"planned candidates:   {payload['n_planned_candidates']}")
    typer.echo(f"verified and reused:  {payload['n_verified']}")
    typer.echo(f"recomputed locally:   {payload['n_locally_recomputed']}")
    for reason, count in (payload["refusals_by_reason"] or {}).items():
        typer.echo(f"  refused ({reason}): {count}")
    typer.echo(f"actions:              {payload['action_counts']}")
    typer.echo(f"results root:         {results_root}")
    typer.echo(
        "\nThe production_v2 tree was READ and never written to. Only nodes "
        "whose v3 node_id is byte-identical to a v2 node_id were considered, "
        "and only those whose v2 result records that same id, succeeded, and "
        "still has its structures were accepted."
    )


@ordering_app.command("slurm-render")
def slurm_render(
    root: Annotated[Path, typer.Option("--root")] = _DEFAULT_OUTPUT,
    profile: Annotated[Path, typer.Option("--profile")] = Path(
        "configs/slurm_ordering_v3.example.yaml"
    ),
    output: Annotated[Path, typer.Option("--output")] = _DEFAULT_SLURM,
    results_root: Annotated[
        Path | None,
        typer.Option(
            "--results-root",
            help="Defaults to the profile's own runtime.results_root.",
        ),
    ] = None,
    device: Annotated[str, typer.Option("--device")] = "cuda",
) -> None:
    """Render every wave script and the final audit. NEVER calls sbatch.

    OPTIONAL. `ordering launch` renders internally; this command exists to
    read the scripts and the submission plan before committing to them.
    """
    from presage.ordering import slurm as v3_slurm

    nodes = _load_plan(root)
    loaded = _load_profile(profile)
    try:
        summary = v3_slurm.render(
            plan_root=root,
            nodes=nodes,
            profile=loaded,
            output_root=output,
            results_root=_results_root(results_root, loaded),
            device=device,
        )
    except v3_slurm.SubmissionRefused as exc:
        # An output root that has really been submitted into is frozen:
        # queued tasks read these bundle manifests when they start.
        raise _fail(f"RENDER REFUSED\n{exc}") from exc
    for private in ("_jobs", "_audit_script", "_disposition"):
        summary.pop(private, None)
    _echo_plan_summary(summary, output)
    typer.echo(
        "\nDRY RUN: nothing was submitted (sbatch_invoked=false). Review "
        f"{output / v3_slurm.SUBMISSION_PLAN} and then run `presage ordering "
        "launch --submit`."
    )


def _echo_plan_summary(summary: dict[str, Any], output: Path) -> None:
    from presage.ordering import slurm as v3_slurm

    disposition = summary["node_disposition"]
    typer.echo("PRESAGE v3 ordering-landscape execution plan")
    typer.echo("===========================================")
    typer.echo(f"plan nodes (frozen):       {summary['n_nodes_total']}")
    typer.echo(f"  reused from v2:          {disposition['reused_from_production_v2']}")
    typer.echo(f"  already complete:        {disposition['already_complete']}")
    typer.echo(f"  scheduled now:           {disposition['scheduled']}")
    typer.echo(f"scheduled waves:           {summary['n_waves_scheduled']}")
    typer.echo(f"array jobs:                {summary['n_jobs']}")
    typer.echo(f"array tasks:               {summary['n_array_tasks']}")
    typer.echo(f"dependency:                {summary['dependency_type']}")
    typer.echo(f"Stage G mandatory:         {summary['stage_g_is_mandatory']}")
    typer.echo(f"final audit script:        {summary['final_audit_script']}")
    for wave in summary["scheduled_waves"]:
        jobs = [j for j in summary["jobs"] if j["wave"] == wave]
        tasks = sum(j["n_array_tasks"] for j in jobs)
        count = sum(j["n_nodes"] for j in jobs)
        classes = ",".join(sorted({j["resource_class"] for j in jobs}))
        typer.echo(
            f"  wave {wave:>2}: {len(jobs)} job(s), {tasks:>5} task(s), "
            f"{count:>6} node(s)  [{classes}]"
        )
    if summary["missing_profile_fields"]:
        typer.echo(
            f"\nprofile still unset: {summary['missing_profile_fields']}",
        )
    typer.echo(f"\noutput root:               {output}")
    typer.echo(f"submission plan:           {output / v3_slurm.SUBMISSION_PLAN}")


@ordering_app.command("launch")
def launch(
    root: Annotated[Path, typer.Option("--root")] = _DEFAULT_OUTPUT,
    profile: Annotated[Path, typer.Option("--profile")] = Path(
        "configs/slurm_ordering_v3.example.yaml"
    ),
    output: Annotated[Path, typer.Option("--output")] = _DEFAULT_SLURM,
    results_root: Annotated[
        Path | None,
        typer.Option(
            "--results-root",
            help="Defaults to the profile's own runtime.results_root.",
        ),
    ] = None,
    device: Annotated[str, typer.Option("--device")] = "cuda",
    v2_results_root: Annotated[
        Path | None,
        typer.Option(
            "--v2-results-root",
            help=(
                "The frozen production_v2 RESULT tree, READ only. Launch "
                "verifies and links exact-identity reuse itself; running "
                "`prepare-reuse` first is optional. Omitting this is not an "
                "error -- those candidates are simply scheduled as local work."
            ),
        ),
    ] = None,
    reuse_mode: Annotated[str, typer.Option("--reuse-mode")] = "symlink",
    submit: Annotated[
        bool,
        typer.Option(
            "--submit/--no-submit",
            help="Actually call sbatch. Without it this is a checked dry run.",
        ),
    ] = False,
) -> None:
    """THE launch command: audit, reuse, render, check, submit the whole DAG.

    One command. It does not require `prepare-reuse` or `slurm-render` to
    have been run first; both remain available for inspection.
    """
    from presage.ordering import slurm as v3_slurm

    nodes = _load_plan(root)
    loaded = _load_profile(profile)
    try:
        summary = v3_slurm.launch(
            plan_root=root,
            nodes=nodes,
            profile=loaded,
            profile_path=profile,
            output_root=output,
            results_root=_results_root(results_root, loaded),
            device=device,
            v2_results_root=v2_results_root,
            reuse_mode=reuse_mode,
            submit=submit,
        )
    except v3_slurm.SubmissionRefused as exc:
        raise _fail(f"LAUNCH REFUSED\n{exc}") from exc

    _echo_plan_summary(summary, output)
    reuse = summary.get("runtime_reuse") or {}
    typer.echo("\nruntime reuse:")
    if reuse.get("attempted"):
        typer.echo(f"  v2 results root:         {reuse.get('v2_results_root')}")
        typer.echo(f"  planned candidates:      {reuse.get('n_planned_candidates')}")
        typer.echo(f"  verified and reused:     {reuse.get('n_verified')}")
        typer.echo(f"  recomputed locally:      {reuse.get('n_locally_recomputed')}")
        typer.echo(f"  production_v2 mutated:   {reuse.get('v2_results_mutated')}")
    else:
        typer.echo(f"  {reuse.get('note', 'not attempted')}")
    failed = [name for name, ok in summary["safety_checks"].items() if not ok]
    typer.echo(
        f"\nsafety checks passed:      {len(summary['safety_checks']) - len(failed)}"
    )
    typer.echo(
        "every node accounted for exactly once: "
        f"{summary['safety_checks'].get('every_node_accounted_for_exactly_once')}"
    )
    for refusal in summary["safety_refusals"]:
        typer.echo(f"  REFUSAL {refusal}")
    if not submit:
        typer.echo("\nDry run: nothing was submitted. Re-run with --submit to launch.")
        return
    typer.echo(f"\nSUBMITTED {len(summary['submitted_jobs'])} job(s).")
    typer.echo(f"final audit job id:        {summary['final_audit_job_id']}")
    typer.echo(f"submission manifest:       {summary['submission_manifest']}")
    typer.echo(
        "\nEvery dependency is `afterany`: a wave starts even if part of the "
        "wave before it failed, and each node decides for itself whether its "
        "own prerequisites permit execution. The final audit ALWAYS runs and "
        "repairs nothing."
    )


@ordering_app.command("run-bundle")
def run_bundle(
    root: Annotated[Path, typer.Option("--root")] = _DEFAULT_OUTPUT,
    bundle_manifest: Annotated[Path | None, typer.Option("--bundle-manifest")] = None,
    task_index: Annotated[int, typer.Option("--task-index")] = 0,
    stage: Annotated[str | None, typer.Option("--stage")] = None,
    resource_class: Annotated[str | None, typer.Option("--resource-class")] = None,
    results_root: Annotated[Path, typer.Option("--results-root")] = _DEFAULT_RESULTS,
    device: Annotated[str, typer.Option("--device")] = "cuda",
    telemetry_mode: Annotated[str, typer.Option("--telemetry-mode")] = "disabled",
    telemetry_dir: Annotated[str | None, typer.Option("--telemetry-dir")] = None,
    execute: Annotated[bool, typer.Option("--execute/--dry-run")] = False,
) -> None:
    """Execute one array task's bundle of v3 nodes, sequentially, in one process.

    There is deliberately no `--force`. A v3 node that exactly matches a
    production_v2 node is reused as a read-only symlink into the frozen v2
    results tree, so recomputing an already-successful node would write
    *through* that symlink and mutate production_v2. Workers therefore always
    run with ``force=False`` and skip nodes that already succeeded. A future
    explicit repair workflow would first have to detach such a node into a
    local v3 directory; until then, refusing to recompute is the only safe
    rule.
    """
    from presage.campaign.runner import (
        ExecutionContext,
        StopRequested,
        install_signal_handlers,
        load_bundle,
        plan_node_index,
        telemetry_from,
        uma_calculator_pool,
    )
    from presage.ordering import store
    from presage.ordering.execution import (
        RuntimeConfigMismatchError,
        cpu_only_pool,
        execute_v3_bundle,
        resolve_v3_runtime,
    )

    nodes = _load_plan(root)
    if bundle_manifest is None:
        raise _fail("--bundle-manifest is required (rendered by slurm-render)")
    if not bundle_manifest.is_file():
        raise _fail(f"bundle manifest not found: {bundle_manifest}")
    try:
        bundle_id, node_ids = load_bundle(bundle_manifest, task_index=task_index)
    except KeyError as exc:
        raise _fail(str(exc)) from exc

    by_id = {node.node_id: node for node in nodes}
    missing = [node_id for node_id in node_ids if node_id not in by_id]
    if missing:
        raise _fail(f"bundle names {len(missing)} node(s) absent from the frozen plan")
    bundle_nodes = [by_id[node_id] for node_id in node_ids]
    needs_gpu = any(node.is_gpu_workflow for node in bundle_nodes)

    typer.echo(f"bundle {bundle_id}: {len(bundle_nodes)} node(s)")
    typer.echo(f"stage={stage} resource_class={resource_class} gpu={needs_gpu}")
    typer.echo(f"results root: {results_root}")
    for node in bundle_nodes[:40]:
        typer.echo(f"  {node.node_kind:<34} {node.hypothesis_key}")

    if not execute:
        typer.echo(
            "\nDry run: no model loaded, nothing executed. Pass --execute (as "
            "the rendered Slurm scripts do) to run these nodes SEQUENTIALLY in "
            "one process, reusing a single UMA predictor; bundling never "
            "changes a node ID or a result."
        )
        return

    try:
        runtime = resolve_v3_runtime(plan_root=root, base=Path.cwd())
    except RuntimeConfigMismatchError as exc:
        raise _fail(str(exc)) from exc

    stop = StopRequested()
    install_signal_handlers(stop)
    telemetry = telemetry_from(
        _telemetry_config(runtime.campaign_config, telemetry_mode, telemetry_dir),
        run_name=f"ordering_landscape_v3-{bundle_id}",
        tags=[str(stage or ""), str(resource_class or "")],
    )
    telemetry.start()
    try:
        pool = (
            uma_calculator_pool(
                checkpoint=runtime.campaign_config.uma.checkpoint,
                device=device,
                inference_settings=runtime.campaign_config.uma.inference_settings,
            )
            if needs_gpu
            else cpu_only_pool()
        )
    except Exception as exc:  # noqa: BLE001 - reported, never a traceback dump
        telemetry.finish()
        raise _fail(
            f"could not load the UMA predictor ({type(exc).__name__}: {exc}). "
            "Run `presage campaign preflight --mode gpu` first."
        ) from exc

    context = ExecutionContext.from_environment(
        results_root=results_root,
        config=runtime.campaign_config,
        surface_config=runtime.surface_config,
        bulk_root=runtime.bulk_ensemble_root,
        bundle_id=bundle_id,
        resource_class=resource_class,
        requested_device=device,
        resolved_device=pool.resolved_device,
        # Never force: see the command docstring. Re-running a successful node
        # that is a symlink into production_v2 would write into the frozen
        # v2 tree.
        force=False,
        stop=stop,
        telemetry=telemetry,
        campaign_manifest_sha256=store.manifest_sha256(root),
    )
    try:
        summary = execute_v3_bundle(
            nodes=bundle_nodes,
            context=context,
            pool=pool,
            plan_root=root,
            plan_nodes=plan_node_index(root),
            bulk_config=runtime.bulk_config,
        )
    finally:
        telemetry.finish()

    typer.echo("\n--- bundle complete ---")
    typer.echo(f"executed: {summary['n_executed']}")
    typer.echo(f"skipped (already successful or reused): {summary['n_skipped']}")
    typer.echo(f"by state: {summary['by_state']}")
    typer.echo(f"device:   {summary['resolved_device']}")
    if summary["stopped_early"]:
        typer.echo(
            "stopped early on a termination signal; no false completion marker "
            "was written and a requeue will resume cleanly"
        )


def _telemetry_config(config: Any, mode: str, directory: str | None) -> WandbConfig:
    from presage.campaign.config import WandbConfig

    payload = config.telemetry.wandb.model_dump()
    payload["mode"] = mode if mode in ("disabled", "offline", "online") else "disabled"
    if directory:
        payload["directory"] = directory
    return WandbConfig.model_validate(payload)


@ordering_app.command("extract-descriptors")
def extract_descriptors(
    root: Annotated[Path, typer.Option("--root")] = _DEFAULT_OUTPUT,
    results_root: Annotated[Path, typer.Option("--results-root")] = _DEFAULT_RESULTS,
    group: Annotated[
        str | None,
        typer.Option("--group", help="One descriptor group; default is all seven."),
    ] = None,
) -> None:
    """Apply the FROZEN v3 descriptor contract to the results. CPU only."""
    from presage.ordering.extract import V3ExtractionError, extract_v3_descriptors

    _load_plan(root)
    try:
        report = extract_v3_descriptors(
            plan_root=root,
            results_root=results_root,
            groups=(group,) if group else None,
            base=Path.cwd(),
        )
    except V3ExtractionError as exc:
        raise _fail(f"v3 descriptor extraction refused: {exc}") from exc

    typer.echo("PRESAGE v3 descriptor extraction")
    typer.echo("================================")
    typer.echo(f"groups:        {report['groups_extracted']}")
    typer.echo(f"rows:          {report['n_rows']}")
    typer.echo(f"computed:      {report['n_computed']}")
    typer.echo(f"unavailable:   {report['n_unavailable']}")
    typer.echo(f"refused:       {report['n_refused']}")
    typer.echo(
        f"contract:      {report['n_contract_descriptors_implemented']} of "
        f"{report['n_contract_descriptors_declared']} declarations implemented"
    )
    typer.echo(f"output root:   {report['output_root']}")
    typer.echo(
        "\nNo HER outcome, evaluation artifact or post-hoc result was read, "
        "and no recipe-bridge value was computed: the bridge layer stays "
        "declarative."
    )


@ordering_app.command("status")
def status(
    root: Annotated[Path, typer.Option("--root")] = _DEFAULT_OUTPUT,
    results_root: Annotated[Path, typer.Option("--results-root")] = _DEFAULT_RESULTS,
) -> None:
    """What the v3 results tree currently holds. Reads only."""
    from collections import Counter

    from presage.campaign.status import read_node_result
    from presage.ordering.slurm import classify_nodes

    nodes = _load_plan(root)
    disposition = classify_nodes(nodes=nodes, results_root=results_root)
    states = Counter(
        (read_node_result(results_root, n.node_id) or _NO_RESULT).state for n in nodes
    )
    typer.echo("PRESAGE v3 campaign status")
    typer.echo("==========================")
    typer.echo(f"plan nodes:            {len(nodes)}")
    for label, count in disposition.counts.items():
        typer.echo(f"  {label:<26} {count}")
    typer.echo("\nby recorded state:")
    for state, count in sorted(states.items()):
        typer.echo(f"  {state:<26} {count}")
    typer.echo(f"\nresults root:          {results_root}")


class _NoResult:
    state = "no_result"


_NO_RESULT = _NoResult()


@ordering_app.command("execution-audit")
def execution_audit(
    root: Annotated[Path, typer.Option("--root")] = _DEFAULT_OUTPUT,
    results_root: Annotated[Path, typer.Option("--results-root")] = _DEFAULT_RESULTS,
    output: Annotated[Path | None, typer.Option("--output")] = None,
    slurm_root: Annotated[Path | None, typer.Option("--slurm-root")] = None,
) -> None:
    """The terminal execution report. Describes the campaign; repairs nothing."""
    from presage.ordering.execution_audit import (
        audit_execution,
        write_report,
    )

    _load_plan(root)
    report = audit_execution(
        plan_root=root, results_root=results_root, slurm_root=slurm_root
    )
    # The report goes to disk BEFORE any exit-code decision: a nonzero exit
    # that leaves nothing to read would be strictly worse than none at all.
    paths = write_report(report, output or (results_root / "execution_report"))

    typer.echo("PRESAGE v3 execution audit")
    typer.echo("==========================")
    outcomes = report.payload["node_outcomes"]
    consistency = report.payload["execution_plan_consistency"]
    typer.echo(f"frozen nodes:          {report.payload['plan']['n_nodes']}")
    for label, count in consistency["counts"].items():
        typer.echo(f"  {label:<26} {count}")
    typer.echo(
        "every node accounted for exactly once: "
        f"{consistency['every_node_accounted_for_exactly_once']}"
    )
    typer.echo("\nby recorded state:")
    for state, count in outcomes["by_state"].items():
        typer.echo(f"  {state:<26} {count}")
    typer.echo(f"\nerrors:                {len(report.errors)}")
    typer.echo(f"warnings:              {len(report.warnings)}")
    for finding in report.findings:
        marker = {"error": "ERROR", "warning": "warn "}.get(finding.severity, "info ")
        typer.echo(f"  {marker} {finding.code}: {finding.message}")
    typer.echo(f"\nreport: {paths['json']}")
    typer.echo(f"        {paths['markdown']}")
    typer.echo(
        "\nThis audit repaired nothing and retried nothing. Decide what to "
        "re-run after reading it."
    )
    if not report.complete:
        raise typer.Exit(code=1)
