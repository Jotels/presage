"""PRESAGE command-line interface."""

from __future__ import annotations

from pathlib import Path

import typer
import yaml

from presage.analysis.cli import analysis_app
from presage.campaign.cli import campaign_app
from presage.config import PresageConfig, load_config
from presage.ensemble.cli import ensemble_app
from presage.evaluation.cli import evaluation_app
from presage.ingest.pipeline import run_legacy_ingest, write_manifest, write_outputs
from presage.ordering.cli import ordering_app
from presage.uma.cli import uma_app

app = typer.Typer(
    name="presage",
    help=(
        "PRESAGE: physics-informed atomistic prior for autonomous "
        "materials optimization."
    ),
    add_completion=False,
)
app.add_typer(uma_app, name="uma")
app.add_typer(ensemble_app, name="ensemble")
app.add_typer(campaign_app, name="campaign")
app.add_typer(analysis_app, name="analysis")
app.add_typer(evaluation_app, name="evaluation")
app.add_typer(ordering_app, name="ordering")


@app.command("config-show")
def config_show(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Path to a config YAML file."
    ),
) -> None:
    """Load and display the validated PRESAGE configuration."""
    cfg: PresageConfig = load_config(config)
    typer.echo(yaml.dump(cfg.model_dump(mode="json"), sort_keys=False))


@app.command("ingest-legacy")
def ingest_legacy(
    root: Path = typer.Option(
        Path("catbot_legacy_data"),
        "--root",
        help="Legacy CatBot raw-data root (read-only).",
    ),
    output: Path = typer.Option(
        Path("data/processed"), "--output", help="Directory for processed outputs."
    ),
    docs_dir: Path = typer.Option(
        Path("docs"), "--docs-dir", help="Directory for generated documentation."
    ),
) -> None:
    """Ingest the legacy CatBot campaigns into an authoritative experiment table."""
    if not root.is_dir():
        typer.echo(f"Legacy data root not found: {root}", err=True)
        raise typer.Exit(code=1)

    result = run_legacy_ingest(root)
    output_paths = write_outputs(result, output)
    manifest_path = write_manifest(
        result, root, output, docs_dir / "legacy_data_manifest.md"
    )

    typer.echo("PRESAGE legacy ingestion summary")
    typer.echo("=================================")
    for campaign, count in sorted(result.experiment_count_by_campaign.items()):
        typer.echo(f"  {campaign}: {count} experiments")
    typer.echo(f"Total experiments: {len(result.records)}")
    typer.echo(f"Duplicate experiment IDs: {result.duplicate_id_count}")
    typer.echo(f"Total issues: {len(result.issues)}")
    typer.echo("Outputs written:")
    for path in [*output_paths.values(), manifest_path]:
        typer.echo(f"  {path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
