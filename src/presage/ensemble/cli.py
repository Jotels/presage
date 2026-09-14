"""`presage ensemble ...` subcommands: generate-bulk, audit-bulk,
summary-bulk, uma-smoke-bulk, and their PR4 surface/interface
counterparts generate-surface, audit-surface, summary-surface,
uma-smoke-surface.

Real UMA loading goes through `presage.uma.provider.get_provider`, imported
into this module's namespace so tests can monkeypatch
`presage.ensemble.cli.get_provider` and exercise the smoke path without the
gated model.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from presage.calc.engine import run_calculation
from presage.calc.io import write_calculation_outputs
from presage.calc.spec import CalculationSpec
from presage.config import load_config
from presage.ensemble.audit import audit_bulk_ensemble
from presage.ensemble.config import load_bulk_ensemble_config
from presage.ensemble.docs import write_bulk_ensemble_manifest_doc
from presage.ensemble.generator import (
    BulkEnsembleExistsError,
    generate_bulk_ensemble,
    manifest_path,
)
from presage.ensemble.smoke import select_smoke_structures
from presage.ensemble.store import read_structure_json
from presage.ensemble.surface.audit import audit_surface_ensemble
from presage.ensemble.surface.config import (
    load_surface_ensemble_config,
    resolve_default_surface_config_path,
)
from presage.ensemble.surface.docs import write_surface_ensemble_manifest_doc
from presage.ensemble.surface.generator import (
    SurfaceEnsembleExistsError,
    generate_surface_ensemble,
)
from presage.ensemble.surface.generator import manifest_path as surface_manifest_path
from presage.ensemble.surface.smoke import select_surface_smoke_structures
from presage.errors import (
    CalculationAlreadyExistsError,
    DeviceUnavailableError,
    InvalidDeviceError,
    InvalidInferenceSettingsError,
    UnsafeOutputRootError,
)
from presage.structures.model import portable_to_ase
from presage.uma.provider import get_provider, validate_device_request

ensemble_app = typer.Typer(
    name="ensemble",
    help="Composition-hypothesis and structure-ensemble generation.",
)


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(code=1)


@ensemble_app.command("generate-bulk")
def generate_bulk(
    experiments: Annotated[
        Path, typer.Option("--experiments", help="Curated PR1 experiment table.")
    ] = Path("data/processed/legacy_experiments.parquet"),
    output: Annotated[
        Path, typer.Option("--output", help="Bulk ensemble output root.")
    ] = Path("data/ensembles/bulk"),
    config: Annotated[
        Path | None, typer.Option("--config", help="Bulk ensemble config YAML.")
    ] = None,
    docs_dir: Annotated[
        Path, typer.Option("--docs-dir", help="Directory for the generated manifest.")
    ] = Path("docs"),
    force: Annotated[bool, typer.Option("--force")] = False,
    quiet: Annotated[bool, typer.Option("--quiet")] = False,
) -> None:
    """Generate the bulk Ni-Mo composition support and structure ensemble."""
    if not experiments.is_file():
        raise _fail(f"experiments table not found: {experiments}")

    config_path = config or _default_bulk_config_path()
    bulk_config = load_bulk_ensemble_config(config_path)

    # icet logs SQS annealing progress at INFO; keep the CLI output readable.
    logging.getLogger("icet").setLevel(logging.WARNING)

    def progress(message: str) -> None:
        if not quiet:
            typer.echo(f"  {message}")

    try:
        result = generate_bulk_ensemble(
            experiments_path=experiments,
            output_root=output,
            config=bulk_config,
            config_path=config_path,
            force=force,
            progress=progress,
        )
    except BulkEnsembleExistsError as exc:
        raise _fail(str(exc)) from exc
    except UnsafeOutputRootError as exc:
        raise _fail(str(exc)) from exc

    doc_path = write_bulk_ensemble_manifest_doc(
        root=output, docs_path=docs_dir / "bulk_ensemble_manifest.md"
    )

    typer.echo("PRESAGE bulk ensemble generation")
    typer.echo("=================================")
    typer.echo(f"experiments:            {result.manifest['n_experiments']}")
    typer.echo(
        f"composition hypotheses: {result.manifest['n_composition_hypotheses']} "
        f"({result.manifest['n_deposit_candidate_compositions']} deposit candidates)"
    )
    typer.echo(
        f"experiment links:       {result.manifest['n_experiment_composition_links']}"
    )
    typer.echo(f"structures:             {result.manifest['n_structures']}")
    for family, count in result.manifest["structures_by_family"].items():
        typer.echo(f"  {family}: {count}")
    typer.echo(f"issues:                 {result.manifest['n_issues']}")
    for code, count in result.manifest["issues_by_code"].items():
        typer.echo(f"  {code}: {count}")
    typer.echo(f"output root:            {output}")
    typer.echo(f"manifest:               {manifest_path(output)}")
    typer.echo(f"docs:                   {doc_path}")


@ensemble_app.command("audit-bulk")
def audit_bulk(
    root: Annotated[
        Path, typer.Option("--root", help="Bulk ensemble root to audit.")
    ] = Path("data/ensembles/bulk"),
    config: Annotated[Path | None, typer.Option("--config")] = None,
) -> None:
    """Independently re-verify a generated bulk ensemble on disk."""
    if not root.is_dir():
        raise _fail(f"bulk ensemble root not found: {root}")
    bulk_config = load_bulk_ensemble_config(config or _default_bulk_config_path())
    report = audit_bulk_ensemble(root, bulk_config)

    typer.echo("PRESAGE bulk ensemble audit")
    typer.echo("===========================")
    typer.echo(f"root:                {root}")
    typer.echo(f"structures checked:  {report.n_structures_checked}")
    typer.echo(f"experiments linked:  {report.n_experiments}")
    typer.echo(f"support links:       {report.n_links}")
    errors = report.errors
    warnings = [f for f in report.findings if f.severity == "warning"]
    typer.echo(f"errors:              {len(errors)}")
    typer.echo(f"warnings:            {len(warnings)}")
    for finding in report.findings:
        marker = "ERROR" if finding.severity == "error" else "warn "
        suffix = f" [{finding.structure_id}]" if finding.structure_id else ""
        typer.echo(f"  {marker} {finding.code}: {finding.message}{suffix}")
    if not report.ok:
        raise typer.Exit(code=1)
    typer.echo("audit: OK")


@ensemble_app.command("summary-bulk")
def summary_bulk(
    root: Annotated[Path, typer.Option("--root")] = Path("data/ensembles/bulk"),
) -> None:
    """Print a compact scientific summary of a generated bulk ensemble."""
    if not manifest_path(root).is_file():
        raise _fail(f"no generation_manifest.json under {root}")
    manifest = json.loads(manifest_path(root).read_text())
    structures = pd.read_csv(root / "structures.csv")
    hypotheses = pd.read_csv(root / "composition_hypotheses.csv")
    issues = pd.read_csv(root / "generation_issues.csv")

    typer.echo("PRESAGE bulk Ni-Mo ensemble summary")
    typer.echo("===================================")
    typer.echo(f"generated_at:  {manifest.get('generated_at')}")
    typer.echo(f"project_seed:  {manifest.get('project_seed')}")
    typer.echo(f"config_sha256: {manifest.get('config_sha256')}")
    typer.echo(
        f"experiments:   {manifest.get('n_experiments')} "
        f"(all sharing the same unweighted composition support)"
    )
    typer.echo(
        f"compositions:  {len(hypotheses)} hypotheses, "
        f"{int(hypotheses['is_deposit_candidate'].astype(bool).sum())} deposit "
        "candidates"
    )
    typer.echo(f"structures:    {len(structures)}")

    typer.echo("\nby family:")
    for family, count in sorted(Counter(structures["family"]).items()):
        subset = structures[structures["family"] == family]
        typer.echo(
            f"  {family:<24} {count:>4}  "
            f"atoms {int(subset['n_atoms'].min())}-{int(subset['n_atoms'].max())}  "
            f"min-pair {subset['min_periodic_pair_distance_A'].min():.3f}-"
            f"{subset['min_periodic_pair_distance_A'].max():.3f} A"
        )

    typer.echo("\nby target x_Mo:")
    for x_mo, count in sorted(Counter(structures["target_x_Mo"]).items()):
        typer.echo(f"  x_Mo={float(x_mo):.2f}  {count:>4}")

    ordered = structures[structures["family"] == "ordered"]
    typer.echo("\nordered anchors recovered:")
    if ordered.empty:
        typer.echo("  (none)")
    for row in ordered.to_dict("records"):
        typer.echo(
            f"  {row['ordered_phase_name']}  aflow={row['aflow_label']}  "
            f"sg={int(row['space_group_number'])} ({row['space_group_symbol']})  "
            f"x_Mo={float(row['target_x_Mo']):.2f}"
        )

    typer.echo(f"\nissues: {len(issues)}")
    if not issues.empty:
        for row in issues.to_dict("records"):
            typer.echo(f"  [{row['severity']}] {row['issue_code']}: {row['message']}")
    typer.echo(
        "\nNo UMA production calculation has been performed for this ensemble, and "
        "no HER performance outcome informed its construction."
    )


@ensemble_app.command("uma-smoke-bulk")
def uma_smoke_bulk(
    root: Annotated[Path, typer.Option("--root")] = Path("data/ensembles/bulk"),
    device: Annotated[str, typer.Option("--device")] = "cpu",
    output: Annotated[Path, typer.Option("--output")] = Path("data/smoke/pr3-bulk"),
    config: Annotated[Path | None, typer.Option("--config")] = None,
    force: Annotated[bool, typer.Option("--force")] = False,
) -> None:
    """Run representative OMat single points through the PR2 UMA engine.

    Local validation only: a few sequential single points on deterministically
    chosen representative structures, not a production campaign.
    """
    if not (root / "structures.csv").is_file():
        raise _fail(f"no structures.csv under {root}; generate the ensemble first")

    presage_config = load_config(config)
    try:
        requested_device = validate_device_request(device)
    except InvalidDeviceError as exc:
        raise _fail(str(exc)) from exc

    structures = pd.read_csv(root / "structures.csv")
    selections, missing = select_smoke_structures(structures)
    for label in missing:
        typer.echo(f"note: no structure available for target: {label}")
    if not selections:
        raise _fail("no representative structures could be selected")

    checkpoint = presage_config.uma.checkpoint
    task_name = presage_config.uma.bulk_task
    inference_settings = presage_config.uma.inference_settings

    # Load the predictor exactly once for the whole smoke run.
    try:
        calculator, resolved_device = get_provider(checkpoint).get_calculator(
            task_name=task_name,
            device=requested_device,
            inference_settings=inference_settings,
        )
    except (
        InvalidDeviceError,
        InvalidInferenceSettingsError,
        DeviceUnavailableError,
    ) as exc:
        raise _fail(str(exc)) from exc

    typer.echo("PRESAGE PR3 bulk UMA smoke")
    typer.echo("==========================")
    typer.echo(
        f"checkpoint: {checkpoint} | task: {task_name} | device: {resolved_device}"
    )

    for selection in selections:
        portable = read_structure_json(root / selection.structure_json_relative_path)
        atoms = portable_to_ase(portable)
        spec = CalculationSpec(
            structure_id=portable.structure_id,
            checkpoint=checkpoint,
            task_name=task_name,
            calculation_mode="single_point",
            inference_settings=inference_settings,
        )
        outcome = run_calculation(
            atoms=atoms,
            spec=spec,
            calculator=calculator,
            requested_device=requested_device,
            resolved_device=resolved_device,
        )
        try:
            out_dir = write_calculation_outputs(
                output_root=output,
                spec=spec,
                input_atoms_structure=portable,
                outcome=outcome,
                force=force,
            )
        except (CalculationAlreadyExistsError, UnsafeOutputRootError) as exc:
            raise _fail(str(exc)) from exc

        result = outcome.result
        typer.echo(f"\n--- {selection.label} ---")
        typer.echo(f"family:        {selection.family} / {selection.subtype}")
        typer.echo(f"x_Mo:          {selection.target_x_Mo:.2f}")
        typer.echo(f"structure_id:  {selection.structure_id}")
        typer.echo(f"calculation_id:{result.calculation_id}")
        typer.echo(f"status:        {result.status}")
        typer.echo(f"energy_eV:     {result.energy_eV}")
        typer.echo(f"max_force:     {result.max_force_eV_per_A}")
        typer.echo(f"stress:        {result.stress_voigt_eV_per_A3 is not None}")
        typer.echo(f"output:        {out_dir}")


@ensemble_app.command("generate-surface")
def generate_surface(
    bulk_root: Annotated[
        Path, typer.Option("--bulk-root", help="Generated PR3 bulk ensemble root.")
    ] = Path("data/ensembles/bulk"),
    output: Annotated[
        Path, typer.Option("--output", help="Surface ensemble output root.")
    ] = Path("data/ensembles/surface"),
    config: Annotated[
        Path | None, typer.Option("--config", help="Surface ensemble config YAML.")
    ] = None,
    bulk_config: Annotated[
        Path | None, typer.Option("--bulk-config", help="Bulk ensemble config YAML.")
    ] = None,
    docs_dir: Annotated[
        Path, typer.Option("--docs-dir", help="Directory for the generated manifest.")
    ] = Path("docs"),
    force: Annotated[bool, typer.Option("--force")] = False,
    quiet: Annotated[bool, typer.Option("--quiet")] = False,
) -> None:
    """Generate the Ni-Mo surface, segregation, defect, adsorbate and
    explicit-water interface hypothesis ensemble.

    Every structure produced here is a HYPOTHESIS routed to the OC25 task.
    No HER performance outcome and no experiment table is read.
    """
    if not (bulk_root / "structures.csv").is_file():
        raise _fail(f"no structures.csv under {bulk_root}; run generate-bulk first")

    config_path = config or resolve_default_surface_config_path()
    surface_config = load_surface_ensemble_config(config_path)
    bulk_config_path = bulk_config or _default_bulk_config_path()
    bulk_ensemble_config = load_bulk_ensemble_config(bulk_config_path)

    def progress(message: str) -> None:
        if not quiet:
            typer.echo(f"  {message}")

    try:
        result = generate_surface_ensemble(
            bulk_root=bulk_root,
            output_root=output,
            config=surface_config,
            bulk_config=bulk_ensemble_config,
            config_path=config_path,
            bulk_config_path=bulk_config_path,
            force=force,
            progress=progress,
        )
    except (SurfaceEnsembleExistsError, UnsafeOutputRootError) as exc:
        raise _fail(str(exc)) from exc

    doc_path = write_surface_ensemble_manifest_doc(
        root=output, docs_path=docs_dir / "surface_interface_manifest.md"
    )

    manifest = result.manifest
    typer.echo("PRESAGE surface/interface ensemble generation")
    typer.echo("============================================")
    typer.echo(f"structures:        {manifest['n_structures']}")
    for family, count in manifest["structures_by_family"].items():
        typer.echo(f"  {family}: {count}")
    typer.echo(f"adsorption sites:  {manifest['n_adsorption_sites']}")
    typer.echo(f"reaction pairs:    {manifest['n_reaction_pairs']}")
    typer.echo(f"water precursors:  {manifest['n_explicit_water_states']}")
    typer.echo(f"task routing:      {manifest['recommended_task_counts']}")
    typer.echo(f"issues:            {manifest['n_issues']}")
    for code, count in manifest["issues_by_code"].items():
        typer.echo(f"  {code}: {count}")
    typer.echo(f"output root:       {output}")
    typer.echo(f"manifest:          {surface_manifest_path(output)}")
    typer.echo(f"docs:              {doc_path}")


@ensemble_app.command("audit-surface")
def audit_surface(
    root: Annotated[
        Path, typer.Option("--root", help="Surface ensemble root to audit.")
    ] = Path("data/ensembles/surface"),
    bulk_root: Annotated[
        Path, typer.Option("--bulk-root", help="PR3 bulk ensemble for cross-checks.")
    ] = Path("data/ensembles/bulk"),
    config: Annotated[Path | None, typer.Option("--config")] = None,
) -> None:
    """Independently re-verify a generated surface ensemble on disk."""
    if not root.is_dir():
        raise _fail(f"surface ensemble root not found: {root}")
    surface_config = load_surface_ensemble_config(
        config or resolve_default_surface_config_path()
    )
    report = audit_surface_ensemble(
        root, surface_config, bulk_root=bulk_root if bulk_root.is_dir() else None
    )

    typer.echo("PRESAGE surface/interface ensemble audit")
    typer.echo("=======================================")
    typer.echo(f"root:                {root}")
    typer.echo(f"structures checked:  {report.n_structures_checked}")
    typer.echo(f"adsorption sites:    {report.n_sites}")
    typer.echo(f"reaction pairs:      {report.n_reaction_pairs}")
    errors = report.errors
    warnings = [f for f in report.findings if f.severity == "warning"]
    infos = [f for f in report.findings if f.severity == "info"]
    typer.echo(f"errors:              {len(errors)}")
    typer.echo(f"warnings:            {len(warnings)}")
    typer.echo(f"info:                {len(infos)}")
    for finding in report.findings:
        marker = {"error": "ERROR", "warning": "warn ", "info": "info "}[
            finding.severity
        ]
        suffix = f" [{finding.structure_id}]" if finding.structure_id else ""
        typer.echo(f"  {marker} {finding.code}: {finding.message}{suffix}")
    if not report.ok:
        raise typer.Exit(code=1)
    typer.echo("audit: OK")


@ensemble_app.command("summary-surface")
def summary_surface(
    root: Annotated[Path, typer.Option("--root")] = Path("data/ensembles/surface"),
) -> None:
    """Print a compact scientific summary of the surface ensemble."""
    if not surface_manifest_path(root).is_file():
        raise _fail(f"no generation_manifest.json under {root}")
    manifest = json.loads(surface_manifest_path(root).read_text())
    structures = pd.read_csv(root / "surface_structures.csv")
    sites = pd.read_csv(root / "adsorption_sites.csv")
    issues = pd.read_csv(root / "generation_issues.csv")

    typer.echo("PRESAGE Ni-Mo surface/interface hypothesis ensemble summary")
    typer.echo("==========================================================")
    typer.echo(f"generated_at:  {manifest.get('generated_at')}")
    typer.echo(f"project_seed:  {manifest.get('project_seed')}")
    typer.echo(f"config_sha256: {manifest.get('config_sha256')}")
    typer.echo(f"bulk root:     {manifest.get('bulk_ensemble_root')}")
    typer.echo(
        f"geometry:      preview_geometry={manifest.get('preview_geometry')} "
        "(PR3 cells are unrelaxed; production geometry comes later)"
    )
    typer.echo(f"task routing:  {manifest.get('recommended_task_counts')}")
    typer.echo(f"structures:    {len(structures)}")

    typer.echo("\nby family:")
    for family, count in sorted(Counter(structures["family"]).items()):
        subset = structures[structures["family"] == family]
        metal_min = subset["min_metal_metal_distance_A"].dropna()
        shortest = f"{metal_min.min():.3f} A" if not metal_min.empty else "n/a"
        typer.echo(
            f"  {family:<26} {count:>4}  "
            f"atoms {int(subset['n_atoms'].min())}-{int(subset['n_atoms'].max())}  "
            f"min metal-metal {shortest}"
        )

    typer.echo("\nby facet:")
    facets = structures[structures["facet_label"].notna()]
    for facet, count in sorted(Counter(facets["facet_label"]).items()):
        typer.echo(f"  {facet:<26} {count:>4}")

    typer.echo("\nby nominal parent x_Mo:")
    nominal = structures["nominal_parent_x_Mo"].dropna()
    for x_mo, count in sorted(Counter(nominal).items()):
        typer.echo(f"  x_Mo={float(x_mo):.2f}  {count:>4}")

    typer.echo("\nsegregation states:")
    segregated = structures[structures["segregation_state"].notna()]
    if segregated.empty:
        typer.echo("  (none)")
    for state, count in sorted(Counter(segregated["segregation_state"]).items()):
        typer.echo(f"  {state:<26} {count:>4}")

    typer.echo(f"\nadsorption sites: {len(sites)}")
    if not sites.empty:
        for label, count in sorted(Counter(sites["local_chemistry_class"]).items()):
            typer.echo(f"  {label:<26} {count:>4}")

    typer.echo(
        f"\nreaction (Volmer) pairs: "
        f"{structures['reaction_pair_id'].dropna().nunique()} "
        "(each pair shares one parent and one elemental composition)"
    )
    water = structures[structures["family"] == "explicit_water_precursor"]
    typer.echo(f"explicit-water precursor states: {len(water)}")
    if not water.empty:
        typer.echo(
            f"  water molecules per interface: {int(water['n_water'].min())}-"
            f"{int(water['n_water'].max())}  "
            f"realized nominal density "
            f"{water['realized_nominal_water_density_g_cm3'].min():.3f}-"
            f"{water['realized_nominal_water_density_g_cm3'].max():.3f} g/cm^3"
        )

    typer.echo(f"\nissues: {len(issues)}")
    if not issues.empty:
        for row in issues.to_dict("records"):
            typer.echo(f"  [{row['severity']}] {row['issue_code']}: {row['message']}")

    typer.echo(
        "\nEvery structure above is a HYPOTHESIS, not the real electrodeposited "
        "Ni-Mo catalyst. No UMA production calculation has been performed for "
        "this ensemble, no HER performance outcome informed its construction, "
        "and no energy here may be differenced against a PR3 OMat energy."
    )


@ensemble_app.command("uma-smoke-surface")
def uma_smoke_surface(
    root: Annotated[Path, typer.Option("--root")] = Path("data/ensembles/surface"),
    device: Annotated[str, typer.Option("--device")] = "cpu",
    output: Annotated[Path, typer.Option("--output")] = Path("data/smoke/pr4-surface"),
    config: Annotated[Path | None, typer.Option("--config")] = None,
    force: Annotated[bool, typer.Option("--force")] = False,
    allow_high_forces: Annotated[
        bool,
        typer.Option(
            "--allow-high-forces",
            help="Report forces above the sanity ceiling as a warning, not a failure.",
        ),
    ] = False,
) -> None:
    """Run representative OC25 single points through the PR2 UMA engine.

    Local validation only: a few sequential single points on
    deterministically chosen representative surfaces. These energies are
    OC25 energies and must never be differenced against PR3 OMat energies.
    """
    if not (root / "surface_structures.csv").is_file():
        raise _fail(
            f"no surface_structures.csv under {root}; generate the ensemble first"
        )

    presage_config = load_config(config)
    try:
        requested_device = validate_device_request(device)
    except InvalidDeviceError as exc:
        raise _fail(str(exc)) from exc

    structures = pd.read_csv(root / "surface_structures.csv")
    selections, missing = select_surface_smoke_structures(structures)
    for label in missing:
        typer.echo(f"note: no structure available for target: {label}")
    for selection in selections:
        if selection.used_fallback:
            typer.echo(
                f"note: fallback used for target: {selection.label}\n"
                f"      reason: {selection.fallback_reason}"
            )
    if not selections:
        raise _fail("no representative structures could be selected")

    tasks = {selection.recommended_task for selection in selections}
    if tasks != {"oc25"}:
        raise _fail(
            f"every PR4 surface structure must route to oc25; found {sorted(tasks)}"
        )

    checkpoint = presage_config.uma.checkpoint
    task_name = presage_config.uma.interface_task
    if task_name != "oc25":
        raise _fail(
            f"uma.interface_task must be oc25 for PR4 surfaces, got {task_name!r}"
        )
    inference_settings = presage_config.uma.inference_settings

    # Load the predictor exactly once for the whole smoke run.
    try:
        calculator, resolved_device = get_provider(checkpoint).get_calculator(
            task_name=task_name,
            device=requested_device,
            inference_settings=inference_settings,
        )
    except (
        InvalidDeviceError,
        InvalidInferenceSettingsError,
        DeviceUnavailableError,
    ) as exc:
        raise _fail(str(exc)) from exc

    typer.echo("PRESAGE PR4 surface/interface UMA smoke")
    typer.echo("======================================")
    typer.echo(
        f"checkpoint: {checkpoint} | task: {task_name} | device: {resolved_device}"
    )
    typer.echo(
        "These are OC25 energies for unrelaxed PREVIEW geometry; do not "
        "difference them against PR3 OMat energies."
    )

    high_force_ceiling = 30.0
    for selection in selections:
        portable = read_structure_json(root / selection.structure_json_relative_path)
        atoms = portable_to_ase(portable)
        spec = CalculationSpec(
            structure_id=portable.structure_id,
            checkpoint=checkpoint,
            task_name=task_name,
            calculation_mode="single_point",
            inference_settings=inference_settings,
        )
        outcome = run_calculation(
            atoms=atoms,
            spec=spec,
            calculator=calculator,
            requested_device=requested_device,
            resolved_device=resolved_device,
        )
        try:
            out_dir = write_calculation_outputs(
                output_root=output,
                spec=spec,
                input_atoms_structure=portable,
                outcome=outcome,
                force=force,
            )
        except (CalculationAlreadyExistsError, UnsafeOutputRootError) as exc:
            raise _fail(str(exc)) from exc

        result = outcome.result
        typer.echo(f"\n--- {selection.label} ---")
        if selection.used_fallback:
            typer.echo(f"fallback used: {selection.fallback_reason}")
        typer.echo(f"family:        {selection.family} / {selection.subtype}")
        typer.echo(f"facet:         {selection.facet_label}")
        typer.echo(f"n_atoms:       {selection.n_atoms}")
        typer.echo(f"structure_id:  {selection.structure_id}")
        typer.echo(f"calculation_id:{result.calculation_id}")
        typer.echo(f"status:        {result.status}")
        typer.echo(f"energy_eV:     {result.energy_eV}")
        typer.echo(f"max_force:     {result.max_force_eV_per_A}")
        typer.echo(f"output:        {out_dir}")

        max_force = result.max_force_eV_per_A
        if max_force is not None and max_force > high_force_ceiling:
            message = (
                f"max force {max_force:.1f} eV/A exceeds {high_force_ceiling:.0f} "
                "eV/A; expected for unrelaxed preview geometry"
            )
            if allow_high_forces:
                typer.echo(f"warning:       {message}")
            else:
                raise _fail(
                    f"{message}. Re-run with --allow-high-forces to accept this."
                )


def _default_bulk_config_path() -> Path:
    from presage.ensemble.config import resolve_default_bulk_config_path

    return resolve_default_bulk_config_path()
