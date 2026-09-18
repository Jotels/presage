"""Generation of `docs/surface_interface_manifest.md` from actual outputs.

The manifest document is derived from the generated tables on disk, never
hand-maintained, so it always describes the ensemble that actually exists.
The scientific reasoning lives in the hand-written
`docs/surface_interface_contract.md`; this file is the inventory.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from presage.ensemble.surface.generator import manifest_path


def _counts_table(
    counts: dict[str, int], *, key_header: str, key_format: str = "{}"
) -> list[str]:
    lines = [f"| {key_header} | count |", "| --- | ---: |"]
    for key, value in counts.items():
        lines.append(f"| {key_format.format(key)} | {value} |")
    return lines


def _family_rows(structures: pd.DataFrame) -> list[str]:
    lines = [
        "| family | count | subtypes | atoms (min-max) | min metal-metal A (min) |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for family in sorted(set(structures["family"])):
        subset = structures[structures["family"] == family]
        subtypes = ", ".join(sorted({str(s) for s in subset["subtype"]}))
        metal_min = subset["min_metal_metal_distance_A"].dropna()
        shortest = f"{metal_min.min():.3f}" if not metal_min.empty else "n/a"
        lines.append(
            f"| {family} | {len(subset)} | {subtypes} | "
            f"{int(subset['n_atoms'].min())}-{int(subset['n_atoms'].max())} | "
            f"{shortest} |"
        )
    return lines


def _facet_rows(structures: pd.DataFrame) -> list[str]:
    lines = ["| facet | count | lattice family |", "| --- | ---: | --- |"]
    frame = structures[structures["facet_label"].notna()]
    for facet in sorted({str(f) for f in frame["facet_label"]}):
        subset = frame[frame["facet_label"] == facet]
        families = ", ".join(sorted({str(f) for f in subset["lattice_family"]}))
        lines.append(f"| {facet} | {len(subset)} | {families} |")
    return lines


def _segregation_rows(structures: pd.DataFrame) -> list[str]:
    frame = structures[structures["segregation_state"].notna()]
    lines = [
        "| segregation state | count | total x_Mo (min-max) | "
        "top-layer x_Mo (min-max) |",
        "| --- | ---: | ---: | ---: |",
    ]
    if frame.empty:
        return ["_No segregation variants were generated._"]
    for state in sorted({str(s) for s in frame["segregation_state"]}):
        subset = frame[frame["segregation_state"] == state]
        top = subset["top_layer_x_Mo"].dropna()
        lines.append(
            f"| {state} | {len(subset)} | "
            f"{subset['total_metal_x_Mo'].min():.3f}-"
            f"{subset['total_metal_x_Mo'].max():.3f} | "
            + (f"{top.min():.3f}-{top.max():.3f} |" if not top.empty else "n/a |")
        )
    return lines


def _ordered_rows(structures: pd.DataFrame) -> list[str]:
    frame = structures[
        (structures["lattice_family"] == "ordered")
        & structures["termination_index"].notna()
        & structures["family"].isin(["clean_slab", "segregation_variant"])
    ]
    if frame.empty:
        return ["_No ordered-phase slabs were generated._"]
    lines = [
        "| phase | facet | termination | shift | atoms | x_Mo | subtype |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in frame.sort_values(
        ["facet_label", "termination_index", "subtype"]
    ).to_dict("records"):
        facet = str(row["facet_label"])
        phase = facet.split("(")[0]
        shift = row["termination_shift"]
        lines.append(
            f"| {phase} | {facet} | {int(row['termination_index'])} | "
            f"{float(shift):.4f} | {int(row['n_atoms'])} | "
            f"{float(row['total_metal_x_Mo']):.3f} | {row['subtype']} |"
        )
    return lines


def _defect_rows(structures: pd.DataFrame) -> list[str]:
    frame = structures[structures["defect_type"].notna()]
    if frame.empty:
        return ["_No defect structures were generated._"]
    lines = [
        "| defect | removed species | count | nominal parent x_Mo | realized x_Mo |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in frame.sort_values(["defect_type", "removed_species"]).to_dict("records"):
        nominal = row["nominal_parent_x_Mo"]
        lines.append(
            f"| {row['defect_type']} | {row['removed_species']} | 1 | "
            + (f"{float(nominal):.3f} | " if pd.notna(nominal) else "n/a | ")
            + f"{float(row['realized_x_Mo']):.4f} |"
        )
    return lines


def _water_rows(structures: pd.DataFrame) -> list[str]:
    frame = structures[structures["family"] == "explicit_water_precursor"]
    if frame.empty:
        return ["_No explicit-water precursors were generated._"]
    lines = [
        "| parent surface | subtype | n_water | realized nominal density g/cm^3 "
        "| atoms |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in frame.sort_values(["parent_surface_structure_id", "subtype"]).to_dict(
        "records"
    ):
        lines.append(
            f"| `{str(row['parent_surface_structure_id'])[:12]}` | {row['subtype']} | "
            f"{int(row['n_water'])} | "
            f"{float(row['realized_nominal_water_density_g_cm3']):.3f} | "
            f"{int(row['n_atoms'])} |"
        )
    return lines


def _max_representatives(sites: pd.DataFrame) -> int:
    """How many representatives of one class the catalog actually holds.

    Read off the data rather than restated from the config, so the manifest
    cannot claim a cap the ensemble does not have. A frozen v1 catalog has
    no `representative_index` column at all and reports 1.
    """
    if sites.empty or "representative_index" not in sites.columns:
        return 1
    return int(sites["representative_index"].max()) + 1


def _site_class_rows(sites: pd.DataFrame) -> list[str]:
    if sites.empty:
        return ["_No adsorption sites were catalogued._"]
    lines = [
        "| local chemistry class | count | geometric types |",
        "| --- | ---: | --- |",
    ]
    for label, count in sorted(Counter(sites["local_chemistry_class"]).items()):
        subset = sites[sites["local_chemistry_class"] == label]
        geometry = ", ".join(sorted({str(g) for g in subset["geometric_site_type"]}))
        lines.append(f"| {label} | {count} | {geometry} |")
    return lines


def _issue_rows(issues: pd.DataFrame) -> list[str]:
    if issues.empty:
        return ["_No generation issues were recorded._"]
    lines = ["| severity | issue_code | count |", "| --- | --- | ---: |"]
    grouped = Counter(
        (str(row["severity"]), str(row["issue_code"]))
        for row in issues.to_dict("records")
    )
    for (severity, code), count in sorted(grouped.items()):
        lines.append(f"| {severity} | {code} | {count} |")
    return lines


def write_surface_ensemble_manifest_doc(*, root: Path, docs_path: Path) -> Path:
    """Render `docs/surface_interface_manifest.md` from the generated outputs."""
    manifest = json.loads(manifest_path(root).read_text())
    structures = pd.read_csv(root / "surface_structures.csv")
    sites = pd.read_csv(root / "adsorption_sites.csv")
    issues = pd.read_csv(root / "generation_issues.csv")

    pairs = structures["reaction_pair_id"].dropna().nunique()
    metal_min = structures["min_metal_metal_distance_A"].dropna()

    lines: list[str] = [
        "# PRESAGE Surface / Interface Hypothesis Manifest",
        "",
        f"Generated from the actual contents of `{root}` -- do not edit by hand.",
        "The scientific reasoning behind these choices is in "
        "[`surface_interface_contract.md`](surface_interface_contract.md).",
        "",
        "**Every structure in this ensemble is a HYPOTHESIS.** None of them is "
        "claimed to be the real electrodeposited Ni-Mo catalyst surface, and no "
        "HER performance outcome informed their construction.",
        "",
        f"- Generated at: {manifest.get('generated_at')}",
        f"- Generation schema version: {manifest.get('generation_schema_version')}",
        f"- Project seed: {manifest.get('project_seed')}",
        f"- Config: `{manifest.get('config_path')}`",
        f"- Config SHA256: `{manifest.get('config_sha256')}`",
        f"- PR3 bulk ensemble root: `{manifest.get('bulk_ensemble_root')}`",
        f"- Preview geometry: **{manifest.get('preview_geometry')}**",
        f"- Primary task for every structure here: "
        f"**{manifest.get('primary_surface_task')}**",
        "- OMat/OC25 cross-task energy differences allowed: "
        f"**{manifest.get('omat_oc25_cross_task_energy_differences_allowed')}**",
        f"- Experiment table read: **{manifest.get('experiment_table_read')}**",
        "- HER performance labels used: "
        f"**{manifest.get('no_her_performance_labels_used') is not True}**",
        f"- UMA calculations performed: "
        f"**{manifest.get('uma_calculations_performed')}**",
        "",
        "## Regeneration",
        "",
        "```bash",
        "uv run presage ensemble generate-surface \\",
        f"    --bulk-root {manifest.get('bulk_ensemble_root')} \\",
        f"    --output {root} --force",
        f"uv run presage ensemble audit-surface --root {root}",
        f"uv run presage ensemble summary-surface --root {root}",
        "```",
        "",
        "## Totals",
        "",
        f"- Structures: **{len(structures)}**",
        f"- Adsorption sites catalogued: **{len(sites)}**",
        f"- Reaction (Volmer) pairs: **{pairs}**",
        f"- Explicit-water precursor states: "
        f"**{manifest.get('n_explicit_water_states')}**",
        f"- Atom-count range: **{int(structures['n_atoms'].min())}-"
        f"{int(structures['n_atoms'].max())}**",
        "- Minimum metal-metal distance across the ensemble: "
        + (f"**{metal_min.min():.3f} A**" if not metal_min.empty else "n/a"),
        f"- Generation issues: **{len(issues)}**",
        "",
        "## Structures by family",
        "",
        *_family_rows(structures),
        "",
        "## Structures by facet",
        "",
        *_facet_rows(structures),
        "",
        "## Structures by nominal parent x_Mo",
        "",
        *_counts_table(
            {
                str(k): int(v)
                for k, v in (manifest.get("structures_by_nominal_x_Mo") or {}).items()
            },
            key_header="nominal parent x_Mo",
        ),
        "",
        "The nominal parent x_Mo is the composition HYPOTHESIS the slab was "
        "built from. For defect structures it differs from the realized "
        "composition after atom removal; both are recorded separately.",
        "",
        "## Segregation variants",
        "",
        "Segregation variants preserve the total metal composition exactly -- "
        "they are internal swaps, not re-compositions -- and never touch the "
        "two chemically frozen bottom layers.",
        "",
        *_segregation_rows(structures),
        "",
        "## Ordered-phase terminations",
        "",
        *_ordered_rows(structures),
        "",
        "## Defects",
        "",
        *_defect_rows(structures),
        "",
        "## Adsorption site catalog",
        "",
        "Sites are classified by their ACTUAL local coordinating ensemble, "
        f"capped at {_max_representatives(sites)} representative(s) per "
        "local-chemistry class -- an upper bound, so a class with only one "
        "physically distinct member keeps one. A retained site is never "
        "claimed to be the lowest-energy site.",
        "",
        *_site_class_rows(sites),
        "",
        "## Adsorbate states",
        "",
        *_counts_table(
            {
                str(k): int(v)
                for k, v in (manifest.get("structures_by_subtype") or {}).items()
            },
            key_header="subtype",
        ),
        "",
        "## Explicit-water interface precursors",
        "",
        "Water counts are DERIVED per surface from area x thickness x number "
        "density, not hardcoded. These are unequilibrated precursors: no "
        "molecular dynamics has been run, and no K+, OH-, counterion, applied "
        "field, surface charge, or electrode potential is present.",
        "",
        *_water_rows(structures),
        "",
        "## Generation issues",
        "",
        *_issue_rows(issues),
        "",
        "## Package versions",
        "",
    ]
    for name, version in sorted((manifest.get("package_versions") or {}).items()):
        lines.append(f"- {name}: `{version}`")
    lines += [
        "",
        "## Output file hashes",
        "",
    ]
    for name, digest in sorted((manifest.get("output_sha256") or {}).items()):
        lines.append(f"- `{name}`: `{digest}`")
    lines.append("")

    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text("\n".join(lines))
    return docs_path
