"""Generation of `docs/bulk_ensemble_manifest.md` from actual outputs.

The manifest document is derived from the generated tables on disk, never
hand-maintained, so it always describes the ensemble that actually exists.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from presage.ensemble.generator import manifest_path


def _family_rows(structures: pd.DataFrame) -> list[str]:
    lines = [
        "| family | count | atoms (min-max) | cell volume A^3 (min-max) "
        "| min pair distance A (min-max) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for family in sorted(set(structures["family"])):
        subset = structures[structures["family"] == family]
        lines.append(
            f"| {family} | {len(subset)} | "
            f"{int(subset['n_atoms'].min())}-{int(subset['n_atoms'].max())} | "
            f"{subset['cell_volume_A3'].min():.1f}-"
            f"{subset['cell_volume_A3'].max():.1f} | "
            f"{subset['min_periodic_pair_distance_A'].min():.3f}-"
            f"{subset['min_periodic_pair_distance_A'].max():.3f} |"
        )
    return lines


def _composition_rows(hypotheses: pd.DataFrame) -> list[str]:
    lines = [
        "| x_Mo | tier | deposit candidate | elemental reference "
        "| composition_hypothesis_id |",
        "| ---: | --- | --- | --- | --- |",
    ]
    for row in hypotheses.sort_values("x_Mo").to_dict("records"):
        lines.append(
            f"| {float(row['x_Mo']):.2f} | {row['support_tier']} | "
            f"{'yes' if bool(row['is_deposit_candidate']) else 'no'} | "
            f"{'yes' if bool(row['is_elemental_reference']) else 'no'} | "
            f"`{row['composition_hypothesis_id']}` |"
        )
    return lines


def _structures_by_x(structures: pd.DataFrame) -> list[str]:
    counts = Counter(float(x) for x in structures["target_x_Mo"])
    lines = ["| x_Mo | structures |", "| ---: | ---: |"]
    for x_mo in sorted(counts):
        lines.append(f"| {x_mo:.2f} | {counts[x_mo]} |")
    return lines


def _ordered_rows(structures: pd.DataFrame) -> list[str]:
    ordered = structures[structures["family"] == "ordered"]
    if ordered.empty:
        return ["_No ordered anchor was recovered._"]
    lines = [
        "| phase | AFLOW label | Strukturbericht | space group | x_Mo | atoms "
        "| volume rescaled |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for row in ordered.sort_values("ordered_phase_name").to_dict("records"):
        lines.append(
            f"| {row['ordered_phase_name']} | `{row['aflow_label']}` | "
            f"{row['strukturbericht']} | {int(row['space_group_number'])} "
            f"({row['space_group_symbol']}) | {float(row['target_x_Mo']):.2f} | "
            f"{int(row['n_atoms'])} | {row['prototype_volume_rescaled']} |"
        )
    return lines


def _issue_rows(issues: pd.DataFrame) -> list[str]:
    if issues.empty:
        return ["_No generation issues._"]
    lines = ["| severity | code | subtype | message |", "| --- | --- | --- | --- |"]
    for row in issues.to_dict("records"):
        message = str(row["message"]).replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {row['severity']} | `{row['issue_code']}` | {row.get('subtype')} | "
            f"{message} |"
        )
    return lines


def write_bulk_ensemble_manifest_doc(*, root: Path, docs_path: Path) -> Path:
    """Render `docs/bulk_ensemble_manifest.md` from the generated outputs."""
    manifest = json.loads(manifest_path(root).read_text())
    hypotheses = pd.read_csv(root / "composition_hypotheses.csv")
    support = pd.read_csv(root / "experiment_composition_support.csv")
    structures = pd.read_csv(root / "structures.csv")
    issues = pd.read_csv(root / "generation_issues.csv")

    sqs = structures[structures["family"] == "sqs"]
    distorted = structures[structures["family"] == "distorted"]
    melt = structures[structures["family"] == "melt_quench_precursor"]
    duplicate_issues = (
        0
        if issues.empty
        else int((issues["issue_code"] == "duplicate_structure_id").sum())
    )

    lines: list[str] = [
        "# PRESAGE Bulk Ni-Mo Ensemble Manifest",
        "",
        f"Generated from the actual contents of `{root}` -- do not edit by hand.",
        "",
        f"- Generated at: {manifest.get('generated_at')}",
        f"- Generation schema version: {manifest.get('generation_schema_version')}",
        f"- Project seed: {manifest.get('project_seed')}",
        f"- Config: `{manifest.get('config_path')}`",
        f"- Config SHA256: `{manifest.get('config_sha256')}`",
        f"- Input experiments: `{manifest.get('experiments_input_path')}`",
        f"- Input SHA256: `{manifest.get('experiments_input_sha256')}`",
        "- Columns read from the curated experiment table: "
        f"`{manifest.get('experiments_input_columns_read')}` "
        "(no HER performance outcome, and no bath chemistry, is read here)",
        "",
        "## Regeneration",
        "",
        "```bash",
        "uv run presage ensemble generate-bulk \\",
        f"    --experiments {manifest.get('experiments_input_path')} \\",
        f"    --output {root} --force",
        f"uv run presage ensemble audit-bulk --root {root}",
        "```",
        "",
        "## Composition support",
        "",
        "These are SUPPORT POINTS over a latent quantity, not probabilities "
        "and not measurements. No CatBot experiment has a measured deposited "
        "solid composition.",
        "",
        *_composition_rows(hypotheses),
        "",
        f"- Experiments: **{manifest.get('n_experiments')}**",
        f"- Deposit-candidate compositions: "
        f"**{manifest.get('n_deposit_candidate_compositions')}**",
        f"- Experiment-composition links: "
        f"**{manifest.get('n_experiment_composition_links')}**",
        f"- Distinct experiments in the support table: "
        f"**{support['presage_experiment_id'].nunique()}**",
        "- Weighting status: **"
        f"{sorted(set(support['weighting_status'])) if not support.empty else []}** "
        "(PR3 assigns no recipe-conditioned weights)",
        "",
        "## Structures",
        "",
        f"Total: **{len(structures)}**",
        "",
        *_family_rows(structures),
        "",
        "### Structure count by target x_Mo",
        "",
        *_structures_by_x(structures),
        "",
        "### SQS settings",
        "",
    ]

    if sqs.empty:
        lines.append("_No SQS cells were generated._")
    else:
        first = sqs.to_dict("records")[0]
        lines += [
            f"- Cells: **{len(sqs)}** "
            f"({len(sqs[sqs['subtype'] == 'fcc_sqs'])} fcc, "
            f"{len(sqs[sqs['subtype'] == 'bcc_sqs'])} bcc)",
            f"- Atoms per cell: {int(sqs['n_atoms'].min())}"
            f"-{int(sqs['n_atoms'].max())}",
            f"- Pair cutoff: {first['sqs_pair_cutoff_A']} A; "
            f"triplet cutoff: {first['sqs_triplet_cutoff_A']} A",
            f"- Monte Carlo steps: {int(first['sqs_n_steps'])}",
            f"- Replicates per lattice/composition: "
            f"{int(sqs['sqs_replicate'].max()) + 1}",
            f"- Cluster-vector components: {int(first['sqs_cluster_vector_length'])}",
            f"- icet version: {first['icet_version']}",
            "- Quality scalar: not stored; the ideal random target cluster "
            "vector is only available through a private icet API, so PRESAGE "
            "records the generated cluster vector instead.",
        ]

    lines += [
        "",
        "### Ordered intermetallic anchors",
        "",
        *_ordered_rows(structures),
        "",
        "### Distorted / nonequilibrium variants",
        "",
        f"- Count: **{len(distorted)}**",
    ]
    if not distorted.empty:
        for subtype, count in sorted(Counter(distorted["subtype"]).items()):
            lines.append(f"  - `{subtype}`: {count}")

    lines += [
        "",
        "### Melt-quench precursors",
        "",
        f"- Count: **{len(melt)}**",
    ]
    if not melt.empty:
        melt_first = melt.to_dict("records")[0]
        lines += [
            f"- Atoms per cell: {int(melt['n_atoms'].min())}",
            f"- Packing minimum distance: {melt_first['packing_min_distance_A']} A",
            f"- Volume scale: {melt_first['precursor_volume_scale']}",
            f"- Realized minimum pair distance: "
            f"{melt['min_periodic_pair_distance_A'].min():.4f}-"
            f"{melt['min_periodic_pair_distance_A'].max():.4f} A",
            "- These are randomized low-overlap STARTING configurations. No "
            "molecular dynamics has been run; they are not amorphous structures.",
        ]

    lines += [
        "",
        "## Integrity",
        "",
        f"- Exact duplicate structure IDs dropped during generation: "
        f"**{duplicate_issues}**",
        f"- Distinct structure IDs in the table: "
        f"**{structures['structure_id'].nunique()}** of {len(structures)} rows",
        "",
        "## Generation issues",
        "",
        *_issue_rows(issues),
        "",
        "## Status",
        "",
        "**No UMA production calculation has been performed for this ensemble.** "
        "PR3 generates hypotheses only; UMA energies, relaxations, descriptors, "
        "and any scoring belong to later PRs.",
        "",
        "**No HER performance outcome was read, derived, or used** in "
        "constructing this ensemble. See `docs/bulk_ensemble_contract.md`.",
        "",
    ]

    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text("\n".join(lines))
    return docs_path
