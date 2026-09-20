"""`presage evaluation ...` subcommands.

    extract-outcomes  resolve, hash-verify and (when defined) extract eta100
    run               the preregistered selection-aware association test

`run` verifies every frozen descriptor hash BEFORE it opens the outcome
table. There is no flag to skip that check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

evaluation_app = typer.Typer(
    name="evaluation",
    help="Retrospective evaluation of the frozen descriptor library.",
)

_DEFAULT_CONFIG = Path("configs/evaluation_v1.yaml")


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(code=1)


@evaluation_app.command("extract-outcomes")
def extract_outcomes_command(
    output: Annotated[Path, typer.Option("--output")],
    experiments: Annotated[Path, typer.Option("--experiments")] = Path(
        "data/processed/legacy_experiments.csv"
    ),
    legacy_root: Annotated[Path, typer.Option("--legacy-root")] = Path(
        "catbot_legacy_data"
    ),
    config: Annotated[Path, typer.Option("--config")] = _DEFAULT_CONFIG,
) -> None:
    """Resolve and hash-verify each testing trace, then extract eta100.

    eta100 itself is produced only when the evaluation config establishes
    all four extraction semantics. While they are undetermined every
    experiment is recorded with an explicit
    `eta100_semantics_undetermined` issue rather than a fabricated number.
    """
    import yaml

    from presage.evaluation.outcomes import (
        Eta100Semantics,
        extract_outcomes,
        write_outcomes,
    )

    for label, path in (("experiment table", experiments), ("config", config)):
        if not path.is_file():
            raise _fail(f"{label} not found: {path}")
    if not legacy_root.is_dir():
        raise _fail(f"legacy data root not found: {legacy_root}")

    payload = yaml.safe_load(config.read_text())
    semantics = Eta100Semantics.from_config(payload.get("eta100_semantics"))
    extraction = extract_outcomes(
        experiments_path=experiments,
        legacy_root=legacy_root,
        semantics=semantics,
    )
    manifest = write_outcomes(extraction, output)

    typer.echo("PRESAGE outcome extraction")
    typer.echo("==========================")
    typer.echo(f"experiments:        {manifest['n_experiments']}")
    typer.echo(f"valid eta100:       {manifest['n_valid_eta100']}")
    for status, count in manifest["status_counts"].items():
        typer.echo(f"    {status:34s} {count}")
    typer.echo(f"issues:             {len(extraction.issues)}")
    typer.echo(f"\noutput: {output}")
    # Schema v2's manifest records `eta100_semantics_established`, not a
    # stale `eta100_semantics_undetermined` list -- `semantics` (built from
    # the same config just above) already knows exactly which decisions, if
    # any, are unimplemented.
    if not manifest["eta100_semantics_established"]:
        typer.echo("")
        typer.echo(
            "eta100 was NOT computed. Undetermined/mismatched semantics: "
            + ", ".join(semantics.disagreements())
            + ". See docs/evaluation_contract.md."
        )


@evaluation_app.command("run")
def run_command(
    matrix: Annotated[Path, typer.Option("--matrix")],
    registry: Annotated[Path, typer.Option("--registry")],
    descriptor_manifest: Annotated[Path, typer.Option("--descriptor-manifest")],
    outcomes: Annotated[Path, typer.Option("--outcomes")],
    outcome_manifest: Annotated[
        Path,
        typer.Option(
            "--outcome-manifest",
            help="The outcome_manifest.json written by `extract-outcomes`. "
            "Required: `run` verifies outcomes.csv against it before "
            "trusting a single eta100 value.",
        ),
    ],
    output: Annotated[Path, typer.Option("--output")],
    config: Annotated[Path, typer.Option("--config")] = _DEFAULT_CONFIG,
) -> None:
    """Run the preregistered max-|Spearman| test with its permutation null.

    Aborts before reading any outcome value if the descriptor matrix,
    registry or manifest is not the frozen, non-provisional library the
    contract was registered against, and again before trusting an eta100
    value if `outcomes.csv` is not exactly what `outcome_manifest.json`
    says the audited extractor wrote.
    """
    from presage.evaluation.report import (
        FrozenInputError,
        load_evaluation_config,
        run_evaluation,
        write_evaluation,
    )

    for label, path in (
        ("descriptor matrix", matrix),
        ("descriptor registry", registry),
        ("descriptor manifest", descriptor_manifest),
        ("outcome table", outcomes),
        ("outcome manifest", outcome_manifest),
        ("config", config),
    ):
        if not path.is_file():
            raise _fail(f"{label} not found: {path}")

    try:
        result = run_evaluation(
            config=load_evaluation_config(config),
            matrix_path=matrix,
            registry_path=registry,
            descriptor_manifest_path=descriptor_manifest,
            outcomes_path=outcomes,
            outcome_manifest_path=outcome_manifest,
        )
    except FrozenInputError as exc:
        raise _fail(f"frozen-input check failed: {exc}") from exc

    manifest = write_evaluation(result, output)
    primary = manifest["primary"]
    typer.echo("PRESAGE retrospective evaluation")
    typer.echo("================================")
    typer.echo(f"valid eta100:        {manifest['n_valid_eta100']}")
    typer.echo(f"primary-eligible:    {manifest['n_primary_eligible']}")
    typer.echo(f"T_obs (max |rho|):   {primary['t_obs']:.4f}")
    typer.echo(f"  best descriptor:   {primary['best_column']}")
    typer.echo(f"  signed rho:        {primary['best_signed_rho']:+.4f}")
    typer.echo(f"global p (max-stat): {primary['p_global_max_stat']:.5f}")
    typer.echo(f"\noutput: {output}")
    typer.echo(
        "\nNo model was trained and no descriptor was selected using eta100."
    )
