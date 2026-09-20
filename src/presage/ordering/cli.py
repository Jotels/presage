"""`presage ordering ...` -- the v3 ordering-landscape planner.

    build     generate hypotheses and the DAG, enforce caps, write the plan
    summary   print the exact-count summary of a written plan
    audit     independently re-verify a written plan

No command here loads UMA, runs a calculation, or submits a Slurm job.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

ordering_app = typer.Typer(
    name="ordering",
    help="v3 surface chemical-ordering landscape: planning and audit only.",
)

_DEFAULT_CONFIG = Path("configs/ordering_landscape_v3.yaml")
_DEFAULT_OUTPUT = Path(".presage_runtime/ordering_landscape_v3/plan")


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
