"""Exact work-count reporting for the v3 plan, human- and machine-readable.

Every number here is a COUNT of planned nodes or hypotheses, derived from
the plan tables. Scientific omissions (classes that were not constructible,
states without a valid Volmer pair, fewer distinct representatives than
requested) are listed, not hidden, so the plan's coverage can be read as
honestly as its size.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from presage.campaign.estimate import estimate_campaign
from presage.ordering.plan import PURPOSES, OrderingPlan


def _count(items: list[Any], key: Any) -> dict[str, int]:
    counter: Counter[str] = Counter(str(key(item)) for item in items)
    return dict(sorted(counter.items()))


def plan_summary_payload(plan: OrderingPlan) -> dict[str, Any]:
    nodes = plan.nodes
    provenance = plan.provenance
    hypotheses = plan.hypotheses
    reused = plan.reuse.reused_ids
    by_id = {node.node_id: node for node in nodes}

    def nodes_where(**criteria: Any) -> list[Any]:
        out = []
        for p in provenance:
            if all(getattr(p, k) == v for k, v in criteria.items()):
                out.append(by_id[p.node_id])
        return out

    def n_kind(kind: str, *, purpose: str | None = None, new_only: bool = False) -> int:
        count = 0
        for p in provenance:
            node = by_id[p.node_id]
            if node.node_kind != kind:
                continue
            if purpose is not None and p.purpose != purpose:
                continue
            if new_only and node.node_id in reused:
                continue
            count += 1
        return count

    gpu = [n for n in nodes if n.is_gpu_workflow]
    cpu = [n for n in nodes if not n.is_gpu_workflow]
    new_gpu = [n for n in gpu if n.node_id not in reused]
    reused_gpu = [n for n in gpu if n.node_id in reused]

    parents = [h for h in hypotheses if h.purpose == "parent_surface"]
    singles = [h for h in hypotheses if h.purpose == "single_swap_landscape"]
    components = [h for h in hypotheses if h.purpose == "double_swap_component"]
    doubles = [h for h in hypotheses if h.purpose == "double_swap_cooperativity"]
    volmer = [h for h in hypotheses if h.purpose == "dry_volmer_probe"]
    oxygen = [h for h in hypotheses if h.purpose == "environment_oxygen"]
    water = [h for h in hypotheses if h.purpose == "environment_water"]
    solvated = [h for h in hypotheses if h.purpose == "solvated_volmer"]
    migration = [h for h in hypotheses if h.purpose == "migration_endpoint"]
    nebs = [n for n in nodes if n.workflow_kind == "neb"]
    metastability = [h for h in hypotheses if h.purpose == "bulk_metastability"]
    oxygen_migration = [
        h for h in hypotheses if h.purpose == "oxygen_conditioned_migration_endpoint"
    ]
    oxygen_nebs = [
        n
        for n in nodes
        if n.workflow_kind == "neb" and n.workflow_params.get("oxygen_conditioned")
    ]
    metastability_new = [h for h in metastability if h.family == "distorted_v3"]
    metastability_reused = [h for h in metastability if h.family == "distorted"]

    counts: dict[str, Any] = {
        "reused_v2_calculations_total": len(reused),
        "reused_v2_gpu_calculations": len(reused_gpu),
        "reused_v2_parent_root_relaxations": sum(
            1
            for n in nodes_where(purpose="parent_surface")
            if n.node_kind == "surface_root_relax" and n.node_id in reused
        ),
        "reused_v2_bulk_relaxations": sum(
            1
            for n in nodes_where(purpose="bulk_lattice_reference")
            if n.node_kind == "bulk_relax" and n.node_id in reused
        ),
        "new_omat_sqs_cells": n_kind("bulk_sqs_materialize"),
        "new_omat_bulk_single_points": n_kind(
            "bulk_initial_single_point", new_only=True
        ),
        "new_omat_bulk_relaxations": n_kind("bulk_relax", new_only=True),
        "new_oc25_bulk_reference_single_points": n_kind(
            "oc25_bulk_reference_single_point", new_only=True
        ),
        "production_lattice_resolutions_total": n_kind("production_lattice_resolve"),
        "production_lattice_resolutions_new": n_kind(
            "production_lattice_resolve", new_only=True
        ),
        "parent_surfaces_total": len(parents),
        "core_parent_surfaces": sum(1 for h in parents if h.tier == "core"),
        "cross_facet_parent_surfaces": sum(
            1 for h in parents if h.tier == "cross_facet"
        ),
        "ordered_anchor_parent_surfaces": sum(
            1 for h in parents if h.tier == "ordered_anchor"
        ),
        "new_root_oc25_surface_relaxations": n_kind(
            "surface_root_relax", purpose="parent_surface", new_only=True
        ),
        "reused_root_oc25_surface_relaxations": len(parents)
        - n_kind("surface_root_relax", purpose="parent_surface", new_only=True),
        "single_swap_hypotheses": len(singles),
        "double_swap_component_single_hypotheses": len(components),
        "single_swap_single_points": n_kind(
            "surface_derived_single_point", purpose="single_swap_landscape"
        )
        + n_kind("surface_derived_single_point", purpose="double_swap_component"),
        "single_swap_relaxations": n_kind(
            "surface_derived_relax", purpose="single_swap_landscape"
        )
        + n_kind("surface_derived_relax", purpose="double_swap_component"),
        "double_swap_hypotheses": len(doubles),
        "double_swap_single_points": n_kind(
            "surface_derived_single_point", purpose="double_swap_cooperativity"
        ),
        "double_swap_relaxations": n_kind(
            "surface_derived_relax", purpose="double_swap_cooperativity"
        ),
        "dry_volmer_pairs": len(volmer),
        "dry_volmer_pairs_on_parent_controls": sum(
            1 for h in volmer if h.ordering_state_role == "parent"
        ),
        "dry_volmer_pairs_on_ordering_states": sum(
            1 for h in volmer if h.ordering_state_role != "parent"
        ),
        "dry_volmer_endpoint_relaxations": n_kind(
            "interface_relax", purpose="dry_volmer_probe"
        ),
        "oxygen_covered_hypotheses": len(oxygen),
        "oxygen_covered_relaxations": n_kind(
            "interface_relax", purpose="environment_oxygen"
        ),
        "explicit_water_packings": len(water) + len(solvated),
        "explicit_water_clean_relaxations": n_kind(
            "interface_relax", purpose="environment_water"
        ),
        "solvated_volmer_pairs": len(solvated),
        "solvated_volmer_endpoint_relaxations": n_kind(
            "interface_relax", purpose="solvated_volmer"
        ),
        "distortion_states_total": len(metastability),
        "distortion_states_new_compositions": len(metastability_new),
        "distortion_states_on_v2_covered_compositions": len(metastability_reused),
        "distortion_materializations_new": n_kind(
            "bulk_distort_materialize", purpose="bulk_metastability"
        ),
        "distortion_single_points": n_kind(
            "bulk_initial_single_point", purpose="bulk_metastability"
        ),
        "distortion_relaxations": n_kind("bulk_relax", purpose="bulk_metastability"),
        "distortion_gpu_nodes_new": n_kind(
            "bulk_initial_single_point", purpose="bulk_metastability", new_only=True
        )
        + n_kind("bulk_relax", purpose="bulk_metastability", new_only=True),
        "distortion_gpu_nodes_reused_from_v2": n_kind(
            "bulk_initial_single_point", purpose="bulk_metastability"
        )
        + n_kind("bulk_relax", purpose="bulk_metastability")
        - (
            n_kind(
                "bulk_initial_single_point",
                purpose="bulk_metastability",
                new_only=True,
            )
            + n_kind("bulk_relax", purpose="bulk_metastability", new_only=True)
        ),
        "migration_events": len(migration),
        "migration_endpoint_relaxations": n_kind(
            "surface_derived_relax", purpose="migration_endpoint"
        ),
        "migration_nebs_total": len(nebs),
        "migration_nebs_clean": len(nebs) - len(oxygen_nebs),
        "oxygen_conditioned_migration_events": len(oxygen_migration),
        "oxygen_conditioned_migration_nebs": len(oxygen_nebs),
        "oxygen_conditioned_migration_endpoint_relaxations": n_kind(
            "surface_derived_relax", purpose="oxygen_conditioned_migration_endpoint"
        ),
        "descriptor_extraction_nodes": n_kind("descriptor_extract"),
        "total_nodes": len(nodes),
        "total_cpu_nodes": len(cpu),
        "total_gpu_nodes": len(gpu),
        "total_gpu_nodes_new": len(new_gpu),
        "total_gpu_nodes_reused_from_v2": len(reused_gpu),
        "total_relaxations": sum(1 for n in nodes if n.workflow_kind == "relaxation"),
        "total_single_points": sum(
            1 for n in nodes if n.workflow_kind == "single_point"
        ),
        "total_hypotheses": len(hypotheses),
    }

    breakdowns = {
        "nodes_by_composition": _count(
            [p for p in provenance if p.x_Mo is not None], lambda p: f"{p.x_Mo:.4f}"
        ),
        "gpu_nodes_by_composition": _count(
            [
                p
                for p in provenance
                if p.x_Mo is not None and by_id[p.node_id].is_gpu_workflow
            ],
            lambda p: f"{p.x_Mo:.4f}",
        ),
        "nodes_by_facet": _count(
            [p for p in provenance if p.facet_label], lambda p: p.facet_label
        ),
        "gpu_nodes_by_facet": _count(
            [
                p
                for p in provenance
                if p.facet_label and by_id[p.node_id].is_gpu_workflow
            ],
            lambda p: p.facet_label,
        ),
        "nodes_by_lattice": _count(
            [p for p in provenance if p.lattice], lambda p: p.lattice
        ),
        "single_swap_hypotheses_by_class": _count(singles, lambda h: h.swap_class),
        "single_swap_hypotheses_by_class_and_tier": _count(
            singles, lambda h: f"{h.tier}:{h.swap_class}"
        ),
        "double_swap_hypotheses_by_grammar": _count(doubles, lambda h: h.grammar),
        "dry_volmer_pairs_by_state_role": _count(
            volmer, lambda h: h.ordering_state_role
        ),
        "migration_events_by_mechanism_and_species": _count(
            migration, lambda h: f"{h.mechanism}:{h.migrating_species}"
        ),
        "distortion_states_by_lattice": _count(metastability, lambda h: h.lattice),
        "distortion_states_by_mode": _count(metastability, lambda h: h.distortion_mode),
        "distortion_states_by_composition": _count(
            metastability, lambda h: f"{h.x_Mo:.4f}"
        ),
        "distortion_states_by_lattice_and_mode": _count(
            metastability, lambda h: f"{h.lattice}:{h.distortion_mode}"
        ),
        "distortion_states_new_by_lattice": _count(
            metastability_new, lambda h: h.lattice
        ),
        "oxygen_conditioned_migration_by_facet": _count(
            oxygen_migration, lambda h: h.facet_label
        ),
        "oxygen_conditioned_migration_by_species": _count(
            oxygen_migration, lambda h: h.migrating_species
        ),
        "oxygen_conditioned_migration_by_mechanism": _count(
            oxygen_migration, lambda h: h.mechanism
        ),
        "oxygen_conditioned_migration_by_composition": _count(
            oxygen_migration, lambda h: f"{h.x_Mo:.4f}"
        ),
        "oxygen_conditioned_migration_by_facet_species_mechanism": _count(
            oxygen_migration,
            lambda h: f"{h.facet_label}:{h.migrating_species}:{h.mechanism}",
        ),
        "nodes_by_tier": _count(provenance, lambda p: p.tier),
        "gpu_nodes_by_tier": _count(
            [p for p in provenance if by_id[p.node_id].is_gpu_workflow],
            lambda p: p.tier,
        ),
        "nodes_by_purpose": {
            purpose: sum(1 for p in provenance if p.purpose == purpose)
            for purpose in PURPOSES
        },
        "gpu_nodes_by_purpose": {
            purpose: sum(
                1
                for p in provenance
                if p.purpose == purpose and by_id[p.node_id].is_gpu_workflow
            )
            for purpose in PURPOSES
        },
        "new_gpu_nodes_by_purpose": {
            purpose: sum(
                1
                for p in provenance
                if p.purpose == purpose
                and by_id[p.node_id].is_gpu_workflow
                and p.node_id not in reused
            )
            for purpose in PURPOSES
        },
        "nodes_by_stage": _count(nodes, lambda n: n.stage),
        "nodes_by_kind": _count(nodes, lambda n: n.node_kind),
    }

    omissions_by_code: dict[str, int] = dict(
        sorted(Counter(str(o["code"]) for o in plan.omissions).items())
    )
    omission_examples: dict[str, list[str]] = defaultdict(list)
    for omission in plan.omissions:
        code = str(omission["code"])
        if len(omission_examples[code]) < 5:
            omission_examples[code].append(str(omission["message"]))

    estimate = estimate_campaign(nodes=nodes, config=plan.inputs.campaign_config)
    by_class: dict[str, int] = defaultdict(int)
    for node in nodes:
        by_class[str(node.resource_class)] += node.estimated_force_evaluations or 0

    return {
        "campaign_name": plan.inputs.config.campaign_name,
        "counts": counts,
        "breakdowns": breakdowns,
        "caps": plan.caps.payload(),
        "omissions_by_code": omissions_by_code,
        "omission_examples": dict(omission_examples),
        "n_omissions": len(plan.omissions),
        "upper_bound_force_evaluations_by_resource_class": dict(
            sorted(by_class.items())
        ),
        "upper_bound_force_evaluations_total": estimate[
            "upper_bound_force_evaluations_total"
        ],
        "upper_bound_force_evaluations_by_workflow_kind": estimate[
            "upper_bound_force_evaluations_by_workflow_kind"
        ],
        "gpu_hours_estimate": None,
        "gpu_hours_estimate_status": estimate["gpu_hours_estimate_status"],
        "swap_class_definitions": _class_definitions(),
        "dependency_policy": {
            "per_node_prerequisites_only": True,
            "unrelated_branches_continue_on_failure": True,
            "downstream_marks_itself_blocked_on_failed_prerequisite": True,
            "intended_slurm_dependency_mode": "stage_bundles_with_afterany",
            "global_afterok_chain_required": False,
        },
    }


def _class_definitions() -> dict[str, str]:
    from presage.ordering.swaps import SWAP_CLASS_DESCRIPTIONS

    return dict(SWAP_CLASS_DESCRIPTIONS)


def render_summary_markdown(payload: dict[str, Any]) -> str:
    counts = payload["counts"]
    caps = payload["caps"]
    lines = [
        f"# {payload['campaign_name']} -- v3 ordering-landscape plan summary",
        "",
        "A PLAN, not a result. No UMA calculation was run, nothing was submitted,",
        "no HER outcome or performance label was read. Reuse of production_v2 is",
        "by exact node-ID identity only.",
        "",
        "## Caps",
        "",
        f"- GPU nodes: {caps['n_gpu_nodes']} / {caps['limits']['max_total_gpu_nodes']}"
        f" (headroom {caps['gpu_node_headroom']})",
        f"- NEB nodes: {caps['n_neb_nodes']} / {caps['limits']['max_neb_nodes']}"
        f" (headroom {caps['neb_headroom']})",
        f"- policy: {caps['policy']}",
        "",
        "## Exact counts",
        "",
        "| quantity | count |",
        "|---|---:|",
    ]
    for name, value in counts.items():
        lines.append(f"| {name} | {value} |")
    lines += ["", "## Breakdowns", ""]
    for name, table in payload["breakdowns"].items():
        lines += [f"### {name}", "", "| key | count |", "|---|---:|"]
        for key, value in table.items():
            lines.append(f"| {key} | {value} |")
        lines.append("")
    lines += [
        "## Force-evaluation upper bound by resource class",
        "",
        "| resource class | upper-bound force evaluations |",
        "|---|---:|",
    ]
    for name, value in payload[
        "upper_bound_force_evaluations_by_resource_class"
    ].items():
        lines.append(f"| {name} | {value:,} |")
    lines += [
        "",
        f"total: {payload['upper_bound_force_evaluations_total']:,}",
        "",
        f"GPU-hours: {payload['gpu_hours_estimate_status']}",
        "",
        f"## Scientific omissions ({payload['n_omissions']} recorded, none hidden)",
        "",
        "| code | count | examples |",
        "|---|---:|---|",
    ]
    for code, count in payload["omissions_by_code"].items():
        examples = "<br>".join(payload["omission_examples"].get(code, [])[:3])
        lines.append(f"| {code} | {count} | {examples} |")
    lines += ["", "## Swap classes", ""]
    for name, description in payload["swap_class_definitions"].items():
        lines.append(f"- {name}: {description}")
    lines.append("")
    return "\n".join(lines)
