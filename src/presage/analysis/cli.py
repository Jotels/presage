"""`presage analysis ...` subcommands.

    extract-geometry         measure the relaxed production structures
    geometry-contract        print what each geometry feature measures
    build-recipe-descriptors freeze the label-blind recipe-physics matrix

Both are CPU-only. Neither loads the UMA checkpoint, uses a campaign
energy value, touches a synthesis recipe variable, or opens the curated
experiment table.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from presage.calc.io import assert_safe_output_root
from presage.campaign import store
from presage.errors import UnsafeOutputRootError

analysis_app = typer.Typer(
    name="analysis",
    help="Post-UMA analysis of completed production-campaign results.",
)


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(code=1)


@analysis_app.command("extract-geometry")
def extract_geometry(
    plan_root: Annotated[
        Path,
        typer.Option("--plan-root", help="Campaign plan directory (the DAG)."),
    ],
    results_root: Annotated[
        Path,
        typer.Option("--results-root", help="Campaign results tree."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", help="Directory for the geometry feature basis."),
    ],
    surface_config: Annotated[
        Path | None,
        typer.Option(
            "--surface-config",
            help=(
                "Surface ensemble config. Must be byte-identical to the one "
                "the campaign was planned with; defaults to the path the plan "
                "recorded."
            ),
        ),
    ] = None,
    bulk_root: Annotated[
        Path | None,
        typer.Option(
            "--bulk-root",
            help=(
                "PR3 bulk ensemble root. Optional: supplies the STARTING "
                "geometries of Stage-A bulk relaxations, which live outside "
                "the results tree."
            ),
        ),
    ] = None,
) -> None:
    """Extract the frozen geometry feature basis from relaxed structures.

    Reads the plan, every `node_result.json` and the produced production
    structures, and writes a wide one-row-per-relaxed-hypothesis table. No
    model is loaded, no GPU is used, and no energy value enters a feature.
    """
    from presage.analysis.geometry import (
        SurfaceConfigMismatchError,
        extract_geometry_features,
    )

    if not store.has_completed_plan(plan_root):
        raise _fail(f"no campaign_manifest.json under {plan_root}")
    if not (results_root / "nodes").is_dir():
        raise _fail(
            f"no results tree at {results_root}; geometry features are "
            "measured FROM completed results, never invented"
        )
    try:
        assert_safe_output_root(output)
    except UnsafeOutputRootError as exc:
        raise _fail(str(exc)) from exc

    try:
        report = extract_geometry_features(
            plan_root=plan_root,
            results_root=results_root,
            output_root=output,
            surface_config_path=surface_config,
            bulk_root=bulk_root,
        )
    except SurfaceConfigMismatchError as exc:
        raise _fail(str(exc)) from exc

    by_class = report["rows_by_structure_class"]
    typer.echo("PRESAGE geometry feature basis")
    typer.echo("==============================")
    typer.echo(f"nodes considered:      {report['n_nodes_considered']}")
    typer.echo(f"rows emitted:          {report['n_rows_emitted']}")
    typer.echo(f"  bulk:                {by_class.get('bulk', 0)}")
    typer.echo(f"  surface:             {by_class.get('surface', 0)}")
    typer.echo(f"  interface:           {by_class.get('interface', 0)}")
    typer.echo(f"nodes excluded:        {report['n_nodes_excluded']}")
    typer.echo(f"issues:                {report['n_issues']}")
    typer.echo(f"feature columns:       {report['n_feature_columns']}")
    typer.echo(
        f"diagnostic columns:    {len(report['diagnostic_columns'])} "
        "(not part of the feature basis)"
    )
    typer.echo(f"\noutput: {report['output_root']}")


@analysis_app.command("geometry-contract")
def geometry_contract() -> None:
    """Print what every geometry feature measures, and where it applies."""
    from presage.analysis.features import feature_contract_payload

    payload = feature_contract_payload()
    typer.echo("PRESAGE geometry feature contract")
    typer.echo("=================================")
    typer.echo(f"version: {payload['geometry_contract_version']}")
    typer.echo(f"policy:  {payload['policy']}\n")
    features = payload["features"]
    assert isinstance(features, list)
    for feature in features:
        typer.echo(f"{feature['name']}  [{feature['group']}]")
        typer.echo(f"  units:      {feature['units']}")
        typer.echo(f"  measures:   {feature['definition']}")
        typer.echo(f"  applies to: {', '.join(feature['applies_to'])}")
        typer.echo(f"  rule:       {feature['applicability_rule']}")
        typer.echo("")
    typer.echo(json.dumps({"n_features": len(features)}))

@analysis_app.command("build-recipe-descriptors")
def build_recipe_descriptors_command(
    descriptors: Annotated[
        Path,
        typer.Option("--descriptors", help="Frozen Stage-F descriptors.csv."),
    ],
    geometry: Annotated[
        Path,
        typer.Option("--geometry", help="Frozen geometry_features.csv."),
    ],
    composition_support: Annotated[
        Path,
        typer.Option(
            "--composition-support",
            help="PR3 composition_hypotheses.csv: the authoritative candidate "
            "deposited-film support.",
        ),
    ],
    output: Annotated[
        Path, typer.Option("--output", help="Directory for the frozen matrix.")
    ],
    experiments: Annotated[
        Path,
        typer.Option(
            "--experiments",
            help="Canonical experiment table. ONLY allowlisted recipe columns "
            "are read; an outcome-like column anywhere in it aborts the run.",
        ),
    ] = Path("data/processed/legacy_experiments.csv"),
    provisional_pending_layer_repair: Annotated[
        bool,
        typer.Option(
            "--provisional-pending-layer-repair",
            help="Mark the output provisional because the surface-layer "
            "repair has not been applied to the atomistic inputs yet.",
        ),
    ] = False,
) -> None:
    """Freeze the label-blind recipe-physics descriptor matrix.

    Combines the frozen atomistic bases with historical deposition recipes
    under a declared family of composition-accessibility kernels. No model
    is fitted, no descriptor is selected, no correlation is computed, and no
    experimental outcome is read -- the matrix is frozen BEFORE `eta_100` is
    unsealed, which is the only thing that makes the later evaluation
    meaningful.
    """
    from presage.analysis.recipe_descriptors import (
        DescriptorContractError,
        build_recipe_descriptors,
        write_recipe_descriptors,
    )
    from presage.analysis.recipe_inputs import OutcomeLeakageError

    for label, path in (
        ("experiment table", experiments),
        ("Stage-F descriptors", descriptors),
        ("geometry features", geometry),
        ("composition support", composition_support),
    ):
        if not path.is_file():
            raise _fail(f"{label} not found: {path}")
    try:
        assert_safe_output_root(output)
    except UnsafeOutputRootError as exc:
        raise _fail(str(exc)) from exc

    try:
        result = build_recipe_descriptors(
            experiments_path=experiments,
            descriptors_path=descriptors,
            geometry_path=geometry,
            composition_support_path=composition_support,
            provisional_pending_layer_repair=provisional_pending_layer_repair,
            stage_f_manifest_path=descriptors.with_name("extraction_manifest.json"),
            geometry_manifest_path=geometry.with_name("geometry_manifest.json"),
        )
    except (OutcomeLeakageError, DescriptorContractError) as exc:
        raise _fail(str(exc)) from exc

    manifest = write_recipe_descriptors(result, output)
    typer.echo("PRESAGE recipe-physics descriptor factory")
    typer.echo("=========================================")
    typer.echo(f"experiments:               {manifest['n_experiments']}")
    typer.echo(
        f"recipe columns read:       {manifest['n_source_columns_read']}"
        f" of {manifest['n_source_columns_available']}"
    )
    typer.echo(
        f"descriptors before dedup:  {manifest['n_descriptors_before_dedup']}"
    )
    typer.echo(
        f"descriptors after dedup:   {manifest['n_descriptors_after_dedup']}"
    )
    for family, count in manifest["descriptors_by_family"].items():
        typer.echo(f"    {family:34s} {count}")
    typer.echo(
        f"exact aliases collapsed:   "
        f"{manifest['n_exact_duplicate_aliases_collapsed']}"
    )
    typer.echo(f"constant / all-null:       "
               f"{manifest['n_constant_descriptors']} / "
               f"{manifest['n_all_null_descriptors']}")
    typer.echo(
        f"median missing fraction:   {manifest['median_missing_fraction']:.4f}"
    )
    typer.echo(f"issues:                    {len(result.issues)}")
    typer.echo(
        f"provisional:               "
        f"{manifest['provisional_due_to_pending_layer_repair']}"
    )
    typer.echo("")
    typer.echo(f"output: {output}")
    typer.echo("")
    typer.echo(
        "No outcome was read: experiment_outcomes_read=false, "
        "models_fitted=false, descriptor_selection_used_outcomes=false."
    )
