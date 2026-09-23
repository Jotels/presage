#!/usr/bin/env python3
"""Build the rumpling-chemistry v1 companion from completed v4 structures.

This is intentionally POST-v4.  It reads relaxed UMA structures/energies from
rumpling-response v4, but never reads historical electrochemistry, outcome
tables, or descriptor-association files.

The scientific target is the missing mechanistic link:
    ordering / rumpling response
        -> distribution of H* attachment energetics
        -> distribution of dry Volmer water-dissociation barriers.

Absolute H adsorption free energies are NOT invented.  For H*, the campaign
uses same-species parent-relative OC25 energy differences after execution;
their unknown H reference offset is common across sites, so widths/rankings
are meaningful while an absolute Delta G_H claim is not.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from presage.campaign import keys as campaign_keys
from presage.campaign import store as campaign_store
from presage.campaign.config import load_campaign_config
from presage.campaign.layer_lineage import resolve_parent_layer_membership
from presage.campaign.lineage import read_structure
from presage.campaign.nodes import build_node
from presage.campaign.plan import CampaignPlan, PlanBuilder, relax_params
from presage.campaign.slurm import execution_waves
from presage.campaign.status import read_node_result
from presage.ensemble.surface import adsorbates as ads
from presage.ensemble.surface.config import load_surface_ensemble_config
from presage.ensemble.surface.sites import build_site_catalog
from presage.ordering import keys as ordering_keys
from presage.ordering.probes import volmer_pair_payload
from presage.ingest.hashing import sha256_file


def _load_scope(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict) or int(payload.get("schema_version", -1)) != 1:
        raise ValueError("rumpling chemistry scope must be a schema_version: 1 mapping")
    return payload


def _opt_int(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return int(value)


def _opt_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return float(value)


def _select_parent_rows(
    frame: pd.DataFrame,
    section: dict[str, Any],
) -> list[dict[str, Any]]:
    facets = {str(v) for v in section.get("facets", [])}
    xs = {round(float(v), 8) for v in section.get("x_Mo", [])}
    layouts = {int(v) for v in section.get("layouts", [])}
    rows: list[dict[str, Any]] = []
    for row in frame.to_dict("records"):
        if str(row.get("purpose")) != "parent_surface":
            continue
        if str(row.get("tier")) != "core":
            continue
        if str(row.get("facet_label")) not in facets:
            continue
        x = _opt_float(row.get("x_Mo"))
        layout = _opt_int(row.get("layout"))
        if x is None or layout is None:
            continue
        if round(x, 8) not in xs or layout not in layouts:
            continue
        rows.append(row)
    return rows


def _state_rows_for_parent(
    frame: pd.DataFrame,
    parent: dict[str, Any],
    state_spec: dict[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    parent_key = str(parent["hypothesis_key"])

    if "parent" in state_spec:
        out.append(parent)

    for swap_class in ("E", "H"):
        wanted = {int(v) for v in state_spec.get(swap_class, [])}
        if not wanted:
            continue
        for row in frame.to_dict("records"):
            if str(row.get("purpose")) != "single_swap_landscape":
                continue
            if str(row.get("parent_key")) != parent_key:
                continue
            if str(row.get("swap_class")) != swap_class:
                continue
            rep = _opt_int(row.get("representative_index"))
            if rep in wanted:
                out.append(row)
    return out


def _selected_states(
    frame: pd.DataFrame,
    scope: dict[str, Any],
) -> list[dict[str, Any]]:
    chosen: dict[str, dict[str, Any]] = {}
    for section_name in ("selection", "validation"):
        section = dict(scope.get(section_name) or {})
        if section_name == "validation" and not section.get("enabled", False):
            continue
        for parent in _select_parent_rows(frame, section):
            for state in _state_rows_for_parent(
                frame,
                parent,
                dict(section.get("states") or {}),
            ):
                chosen[str(state["hypothesis_key"])] = state
    return [chosen[key] for key in sorted(chosen)]


def _source_relax(
    key: str,
    by_hypothesis: dict[str, Any],
) -> Any:
    node = by_hypothesis.get(f"{key}/relax")
    if node is None:
        raise ValueError(f"v4 source state {key!r} has no relaxation node")
    return node


def _ancestor_closure(
    roots: list[str],
    by_id: dict[str, Any],
) -> set[str]:
    wanted: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in wanted:
            return
        node = by_id.get(node_id)
        if node is None:
            raise ValueError(f"source v4 ancestor {node_id} is absent from plan")
        for upstream in node.upstream_node_ids:
            visit(upstream)
        wanted.add(node_id)

    for root in roots:
        visit(root)
    return wanted


def _round_robin_h_sites(
    sites: list[Any],
    surface: Any,
    max_sites: int,
) -> list[Any]:
    classes = ads.select_site_classes_for_adsorbate("H", sites, surface)
    by_class: dict[str, list[Any]] = defaultdict(list)
    for site in sites:
        if site.local_chemistry_class in classes:
            by_class[site.local_chemistry_class].append(site)
    for members in by_class.values():
        members.sort(key=lambda s: (s.representative_index, s.site_id))

    chosen: list[Any] = []
    rep = 0
    while len(chosen) < max_sites:
        added = False
        for class_name in classes:
            members = by_class.get(class_name, [])
            hit = next(
                (site for site in members if int(site.representative_index) == rep),
                None,
            )
            if hit is not None:
                chosen.append(hit)
                added = True
                if len(chosen) >= max_sites:
                    break
        if not added:
            break
        rep += 1
    return chosen


def _common(node: Any, *, family: str, subtype: str, atoms: int) -> dict[str, Any]:
    return {
        "family": family,
        "subtype": subtype,
        "facet_label": node.facet_label,
        "nominal_x_Mo": node.nominal_x_Mo,
        "estimated_atoms": atoms,
    }


def _add_h_states(
    builder: PlanBuilder,
    *,
    source_node: Any,
    source_key: str,
    atoms: Any,
    sites: list[Any],
    config: Any,
    max_sites: int,
) -> int:
    selected = _round_robin_h_sites(sites, config, max_sites)
    protocol = builder.config.relaxation.surface_relax
    count = 0
    for site in selected:
        rep = int(site.representative_index)
        key = (
            f"{source_key}/single_ads:H@"
            f"{site.local_chemistry_class}:r{rep}"
        )
        recipe = {
            "kind": "adsorbate_state",
            "adsorbate": "H",
            "site_class": site.local_chemistry_class,
            "site_representative_index": rep,
            "require_exact_site_class_match": True,
            "derive_from": "relaxed_production_parent",
        }
        common = _common(
            source_node,
            family="adsorbate_state",
            subtype="H_chemistry_distribution",
            atoms=len(atoms) + 1,
        )
        mat = builder.add(
            build_node(
                hypothesis_key=f"{key}/materialize",
                stage="E",
                node_kind="interface_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[source_node.node_id],
                workflow_params={
                    "substitution_policy": (
                        builder.config.surface_materialization.substitution_policy
                    ),
                    "require_exact_site_class_match": True,
                },
                materialization_recipe=recipe,
                notes=(
                    "multi-site H* chemistry companion; absolute H reference "
                    "is deliberately undefined"
                ),
                **common,
            )
        )
        builder.add(
            build_node(
                hypothesis_key=f"{key}/relax",
                stage="E",
                node_kind="interface_relax",
                workflow_kind="relaxation",
                upstream_node_ids=[mat.node_id],
                workflow_params=relax_params(protocol),
                checkpoint=builder.config.uma.checkpoint,
                task_name=builder.config.uma.interface_task,
                **common,
            )
        )
        count += 1
    return count


def _neb_params(config: Any) -> dict[str, Any]:
    neb = config.neb
    return {
        **neb.canonical_dict(),
        "dry_pairs_enabled": True,
        "solvated_pairs_enabled": False,
        "gated": True,
        "require_same_composition": True,
        "require_same_cell": True,
        "require_same_fixed_atoms": True,
        "require_same_atom_ordering": True,
    }


def _add_volmer_pairs(
    builder: PlanBuilder,
    *,
    source_node: Any,
    source_key: str,
    source_structure_id: str,
    atoms: Any,
    sites: list[Any],
    surface: Any,
    max_pairs: int,
) -> tuple[int, int]:
    selection = ads.select_volmer_pairs_with_geometry(
        atoms,
        sites,
        surface,
        max_pairs=max_pairs,
    )
    if isinstance(selection, ads.VolmerSelectionFailure):
        builder.issue(
            "chemistry_volmer_unavailable",
            "warning",
            f"{source_key}: {selection.message}",
            hypothesis_key=source_key,
        )
        return 0, 0

    protocol = builder.config.relaxation.surface_relax
    pairs = list(selection)
    n_neb = 0
    for pair_index, (water_site, h_site) in enumerate(pairs):
        payload = volmer_pair_payload(
            water_site,
            h_site,
            pair_index=pair_index,
        )
        group_key = ordering_keys.volmer_group_key(
            source_key,
            pair_index=pair_index,
        )
        members: list[tuple[str, str, dict[str, Any]]] = []
        for role in ("volmer_initial", "volmer_final"):
            member_key, member_recipe = ordering_keys.volmer_member(
                source_key,
                role=role,
                pair_payload=payload,
                pair_index=pair_index,
            )
            members.append((role, member_key, member_recipe))

        recipe = ordering_keys.joint_recipe(
            "dry_volmer_pair",
            [{"hypothesis_key": k, **r} for _role, k, r in members],
            water=False,
        )
        pair_id = ads.reaction_pair_id(
            source_structure_id,
            "dry_volmer",
            pair_index=pair_index,
        )
        common = _common(
            source_node,
            family="adsorbate_state",
            subtype="dry_volmer_chemistry_distribution",
            atoms=len(atoms) + 3,
        )
        mat = builder.add(
            build_node(
                hypothesis_key=f"{group_key}/materialize",
                stage="E",
                node_kind="interface_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[source_node.node_id],
                workflow_params={
                    "substitution_policy": (
                        builder.config.surface_materialization.substitution_policy
                    ),
                    "joint_group": "volmer",
                },
                materialization_recipe=recipe,
                reaction_pair_id=pair_id,
                notes=(
                    "multi-site dry Volmer pair for rumpling-chemistry "
                    "distribution analysis"
                ),
                **common,
            )
        )
        endpoint_ids: dict[str, str] = {}
        for role, member_key, _member_recipe in members:
            relax = builder.add(
                build_node(
                    hypothesis_key=f"{member_key}/relax",
                    stage="E",
                    node_kind="interface_relax",
                    workflow_kind="relaxation",
                    upstream_node_ids=[mat.node_id],
                    workflow_params=relax_params(protocol),
                    checkpoint=builder.config.uma.checkpoint,
                    task_name=builder.config.uma.interface_task,
                    reaction_pair_id=pair_id,
                    reaction_role=role,
                    **{**common, "subtype": role},
                )
            )
            endpoint_ids[role] = relax.node_id

        initial = next(
            node
            for node in builder.nodes
            if node.node_id == endpoint_ids["volmer_initial"]
        )
        neb_key = f"{group_key}/neb"
        builder.add(
            build_node(
                hypothesis_key=neb_key,
                stage="G",
                node_kind="neb",
                workflow_kind="neb",
                upstream_node_ids=[
                    endpoint_ids["volmer_initial"],
                    endpoint_ids["volmer_final"],
                ],
                workflow_params=_neb_params(builder.config),
                checkpoint=builder.config.uma.checkpoint,
                task_name=builder.config.neb.task,
                reaction_pair_id=pair_id,
                family="dry_volmer_neb",
                subtype="chemistry_distribution_neb",
                facet_label=initial.facet_label,
                nominal_x_Mo=initial.nominal_x_Mo,
                estimated_atoms=initial.estimated_atoms,
                notes=(
                    "gated OC25 electronic-energy barrier proxy; no ZPE, "
                    "entropy, tunnelling or potential dependence"
                ),
            )
        )
        n_neb += 1
    return len(pairs), n_neb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scope",
        type=Path,
        default=Path("configs/rumpling_chemistry_v1.yaml"),
    )
    parser.add_argument(
        "--campaign-config",
        type=Path,
        default=Path("configs/rumpling_chemistry_v1_campaign.yaml"),
    )
    parser.add_argument(
        "--surface-config",
        type=Path,
        default=Path("configs/surface_ensemble_rumpling_chemistry_v1.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    scope = _load_scope(args.scope)
    campaign_config = load_campaign_config(args.campaign_config)
    surface = load_surface_ensemble_config(args.surface_config)

    source_plan = Path(scope["source_v4"]["plan_root"])
    source_results = Path(scope["source_v4"]["results_root"])
    if not campaign_store.has_completed_plan(source_plan):
        raise SystemExit(f"source v4 plan is missing: {source_plan}")

    source_nodes = campaign_store.read_nodes(source_plan)
    source_by_id = {node.node_id: node for node in source_nodes}
    source_by_hypothesis = {node.hypothesis_key: node for node in source_nodes}
    hypotheses_path = source_plan / "hypotheses.csv"
    if not hypotheses_path.is_file():
        raise SystemExit(f"source v4 hypotheses missing: {hypotheses_path}")
    hypotheses = pd.read_csv(hypotheses_path)

    states = _selected_states(hypotheses, scope)
    if not states:
        raise SystemExit("scope selected zero v4 source states")

    source_relaxes = [
        _source_relax(str(row["hypothesis_key"]), source_by_hypothesis)
        for row in states
    ]
    closure = _ancestor_closure(
        [node.node_id for node in source_relaxes],
        source_by_id,
    )

    builder = PlanBuilder(campaign_config)
    depth = execution_waves(source_nodes)
    for node in sorted(
        (source_by_id[node_id] for node_id in closure),
        key=lambda n: (depth[n.node_id], n.stage, n.hypothesis_key),
    ):
        builder.add(node.model_copy(deep=True))

    max_h = int(scope["hydrogen_site_distribution"]["max_sites_per_state"])
    max_pairs = int(scope["dry_volmer_distribution"]["max_pairs_per_state"])
    required_success = bool(
        scope["source_v4"].get("require_successful_source_states", True)
    )

    source_ids: list[str] = []
    source_state_manifest: list[dict[str, Any]] = []
    n_h = 0
    n_pairs = 0
    n_neb = 0

    for row in states:
        state_key = str(row["hypothesis_key"])
        source_node = _source_relax(state_key, source_by_hypothesis)
        source_ids.append(source_node.node_id)
        result = read_node_result(source_results, source_node.node_id)
        if result is None or result.state != "success":
            message = (
                f"source v4 state {state_key} is not successful "
                f"({None if result is None else result.state})"
            )
            if required_success:
                raise SystemExit(message)
            builder.issue(
                "source_state_not_successful",
                "warning",
                message,
                node=source_node,
            )
            continue
        if len(result.produced_structure_ids) != 1:
            raise SystemExit(
                f"{state_key}: expected one relaxed source structure, got "
                f"{len(result.produced_structure_ids)}"
            )
        structure_id = result.produced_structure_ids[0]
        atoms = read_structure(
            source_results,
            source_node.node_id,
            structure_id,
        )

        membership = resolve_parent_layer_membership(
            parent_relax=source_node,
            parent_structure_id=structure_id,
            nodes_by_id=source_by_id,
            results_root=source_results,
            surface_config=surface,
        )
        if membership.layers is None:
            raise SystemExit(
                f"{state_key}: exact crystallographic layer membership "
                "unavailable; refusing chemistry planning"
            )

        from presage.campaign.produce import parse_facet

        miller = parse_facet(source_node.facet_label)
        sites = build_site_catalog(
            atoms=atoms,
            parent_structure_id=structure_id,
            miller=miller,
            layers=membership.layers,
            config=surface,
        )
        if not sites:
            raise SystemExit(f"{state_key}: no adsorption sites on relaxed v4 state")

        h_count = _add_h_states(
            builder,
            source_node=source_node,
            source_key=state_key,
            atoms=atoms,
            sites=sites,
            config=surface,
            max_sites=max_h,
        )
        pair_count, neb_count = _add_volmer_pairs(
            builder,
            source_node=source_node,
            source_key=state_key,
            source_structure_id=structure_id,
            atoms=atoms,
            sites=sites,
            surface=surface,
            max_pairs=max_pairs,
        )
        n_h += h_count
        n_pairs += pair_count
        n_neb += neb_count
        source_state_manifest.append(
            {
                "hypothesis_key": state_key,
                "source_node_id": source_node.node_id,
                "source_structure_id": structure_id,
                "facet_label": source_node.facet_label,
                "x_Mo": source_node.nominal_x_Mo,
                "layout": _opt_int(row.get("layout")),
                "swap_class": (
                    None
                    if pd.isna(row.get("swap_class"))
                    else str(row.get("swap_class"))
                ),
                "representative_index": _opt_int(row.get("representative_index")),
                "n_H_sites": h_count,
                "n_volmer_pairs": pair_count,
            }
        )

    plan = CampaignPlan(
        nodes=builder.nodes,
        dependencies=builder.dependencies,
        issues=builder.issues,
    )

    # The companion never needs to execute a bulk node; this existing v4 bulk
    # source is recorded only because the generic campaign runtime requires a
    # stable bulk-root provenance field.
    bulk_root = Path(".presage_runtime/production_v2/ensembles/bulk")
    if not bulk_root.exists():
        bulk_root = Path("data/ensembles/bulk")
    surface_root = Path(".presage_runtime/production_v2/ensembles/surface")
    if not surface_root.exists():
        surface_root = Path("data/ensembles/surface")

    manifest = campaign_store.write_campaign_plan(
        root=args.output,
        plan=plan,
        config=campaign_config,
        config_path=args.campaign_config,
        bulk_root=bulk_root,
        surface_root=surface_root,
        bulk_config_path=Path("configs/bulk_ensemble_v2.yaml"),
        surface_config_path=args.surface_config,
        force=args.force,
    )

    # Freeze the companion-specific source contract alongside the generic
    # campaign manifest.
    scope_copy = args.output / "rumpling_chemistry_scope.yaml"
    shutil.copyfile(args.scope, scope_copy)
    source_payload = {
        "source_v4_plan_root": str(source_plan),
        "source_v4_results_root": str(source_results),
        "source_v4_manifest_sha256": sha256_file(
            source_plan / "campaign_manifest.json"
        ),
        "source_node_ids": sorted(closure),
        "generated_node_ids": sorted(
            node.node_id for node in plan.nodes if node.node_id not in closure
        ),
        "target_source_relax_node_ids": sorted(set(source_ids)),
        "states": source_state_manifest,
        "historical_outcomes_read": False,
        "absolute_delta_G_H_claimed": False,
        "scope_sha256": sha256_file(scope_copy),
    }
    (args.output / "rumpling_chemistry_source.json").write_text(
        json.dumps(source_payload, indent=2, sort_keys=True)
    )

    # Add transparent companion provenance to the manifest.
    manifest_path = args.output / "campaign_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["companion_kind"] = "rumpling_chemistry_v1"
    manifest["source_v4_manifest_sha256"] = source_payload[
        "source_v4_manifest_sha256"
    ]
    manifest["scope_sha256"] = source_payload["scope_sha256"]
    manifest["historical_outcomes_read"] = False
    manifest["source_v4_results_read"] = True
    manifest["absolute_delta_G_H_claimed"] = False
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    print("PRESAGE rumpling chemistry v1 plan")
    print("==================================")
    print(f"source states:          {len(source_state_manifest)}")
    print(f"source closure nodes:   {len(closure)}")
    print(f"H* site relaxations:    {n_h}")
    print(f"dry Volmer pairs:       {n_pairs}")
    print(f"dry Volmer NEBs:        {n_neb}")
    print(f"total plan nodes:       {len(plan.nodes)}")
    print(f"plan issues:            {len(plan.issues)}")
    print(f"output root:            {args.output}")
    print()
    print(
        "This plan read completed v4 structures/energies but no historical "
        "electrochemistry. H* energies are relative-only across equal H "
        "stoichiometry; no absolute Delta G_H is claimed."
    )


if __name__ == "__main__":
    main()
