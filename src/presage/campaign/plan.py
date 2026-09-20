"""Static pre-HPC campaign plan construction.

Builds the complete production DAG from the frozen PR3 bulk ensemble and
PR4 surface/interface ensemble. No UMA is loaded, no GPU is touched, and
the curated experiment table is never opened: the planner's only inputs are
the two ensemble directories and the campaign config.

WHAT IS STATIC AND WHAT IS DYNAMIC

Stage A operates on PR3 structures that already exist on disk, so those
nodes resolve to a real PR2 `CalculationSpec` at plan time and their
`resolved_calculation_id` is filled in immediately.

Everything downstream consumes a structure that does not exist yet -- a
relaxed bulk cell, a slab materialized on top of it, an adsorbate placed on
the relaxed slab. Those nodes carry

    resolved_structure_id   = null
    resolved_calculation_id = null

until materialization. The campaign deliberately does not pretend it can
know those IDs before the GPU work has run, and it never substitutes a PR4
preview structure ID in their place.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from presage.calc.spec import CalculationSpec
from presage.campaign import keys
from presage.campaign.config import ProductionCampaignConfig, RelaxationProtocol
from presage.campaign.nodes import (
    CampaignGenerationIssue,
    NodeDependency,
    WorkflowNodeSpec,
    build_node,
)
from presage.campaign.resources import assign_resource_class, estimate_force_evaluations
from presage.ensemble.composition import canonical_x, derive_seed

# PR3 bulk families that receive the ordinary crystalline Stage-A treatment.
CRYSTALLINE_BULK_FAMILIES: tuple[str, ...] = (
    "elemental_reference",
    "sqs",
    "ordered",
    "distorted",
)
MELT_FAMILY = "melt_quench_precursor"

ROOT_SURFACE_FAMILIES: tuple[str, ...] = ("clean_slab", "stepped_surface")
DRY_DERIVED_FAMILIES: tuple[str, ...] = ("segregation_variant", "surface_vacancy")
INTERFACE_FAMILIES: tuple[str, ...] = (
    "adsorbate_state",
    "oxygen_covered",
    "explicit_water_precursor",
)


@dataclass
class CampaignPlan:
    """The static plan: nodes, edges and the issues raised building them."""

    nodes: list[WorkflowNodeSpec] = field(default_factory=list)
    dependencies: list[NodeDependency] = field(default_factory=list)
    issues: list[CampaignGenerationIssue] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)

    def by_id(self) -> dict[str, WorkflowNodeSpec]:
        return {node.node_id: node for node in self.nodes}


class _Builder:
    """Accumulates nodes/edges while keeping every invariant local."""

    def __init__(self, config: ProductionCampaignConfig) -> None:
        self.config = config
        self.nodes: list[WorkflowNodeSpec] = []
        self.dependencies: list[NodeDependency] = []
        self.issues: list[CampaignGenerationIssue] = []
        self._by_id: dict[str, WorkflowNodeSpec] = {}
        self._keys_seen: set[str] = set()

    def add(self, node: WorkflowNodeSpec) -> WorkflowNodeSpec:
        if node.node_id in self._by_id:
            self.issue(
                "duplicate_node_id",
                "error",
                f"node {node.node_id} was generated twice "
                f"(hypothesis_key={node.hypothesis_key!r})",
                node=node,
            )
            return self._by_id[node.node_id]

        node.resource_class = assign_resource_class(node, self.config)
        node.estimated_force_evaluations = estimate_force_evaluations(node, self.config)
        self._by_id[node.node_id] = node
        self.nodes.append(node)

        for upstream_id in node.upstream_node_ids:
            upstream = self._by_id.get(upstream_id)
            if upstream is None:
                self.issue(
                    "unresolved_dependency",
                    "error",
                    f"node {node.node_id} depends on unknown upstream {upstream_id}",
                    node=node,
                )
                continue
            self.dependencies.append(
                NodeDependency(
                    node_id=node.node_id,
                    upstream_node_id=upstream_id,
                    stage=node.stage,
                    upstream_stage=upstream.stage,
                    node_kind=node.node_kind,
                    upstream_node_kind=upstream.node_kind,
                )
            )
        return node

    def issue(
        self,
        code: str,
        severity: str,
        message: str,
        *,
        node: WorkflowNodeSpec | None = None,
        hypothesis_key: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.issues.append(
            CampaignGenerationIssue(
                issue_code=code,
                severity=severity,  # type: ignore[arg-type]
                message=message,
                stage=node.stage if node else None,
                node_kind=node.node_kind if node else None,
                hypothesis_key=hypothesis_key
                or (node.hypothesis_key if node else None),
                node_id=node.node_id if node else None,
                details_json=json.dumps(details, sort_keys=True) if details else None,
            )
        )


# Public names for the accumulator and the protocol canonicalization, so a
# sibling planner (the v3 ordering landscape) extends THIS machinery rather
# than growing a parallel copy of it.
PlanBuilder = _Builder


def _relax_params(protocol: RelaxationProtocol) -> dict[str, Any]:
    return protocol.canonical_dict()


def relax_params(protocol: RelaxationProtocol) -> dict[str, Any]:
    return _relax_params(protocol)


def spec_for(
    *,
    structure_id: str,
    config: ProductionCampaignConfig,
    task: str,
    protocol: RelaxationProtocol | None,
) -> CalculationSpec:
    return _spec_for(
        structure_id=structure_id, config=config, task=task, protocol=protocol
    )


def _spec_for(
    *,
    structure_id: str,
    config: ProductionCampaignConfig,
    task: str,
    protocol: RelaxationProtocol | None,
) -> CalculationSpec:
    """A perfectly ordinary PR2 CalculationSpec -- unchanged contract."""
    if protocol is None:
        return CalculationSpec(
            structure_id=structure_id,
            checkpoint=config.uma.checkpoint,
            task_name=task,
            calculation_mode="single_point",
            inference_settings=config.uma.inference_settings,
        )
    return CalculationSpec(
        structure_id=structure_id,
        checkpoint=config.uma.checkpoint,
        task_name=task,
        calculation_mode=protocol.calculation_mode,
        inference_settings=config.uma.inference_settings,
        optimizer=protocol.optimizer,
        fmax_eV_per_A=protocol.fmax_eV_per_A,
        max_steps=protocol.max_steps,
    )


# --- Stage A ---------------------------------------------------------------


def _build_stage_a(
    builder: _Builder, bulk: pd.DataFrame
) -> tuple[dict[str, str], dict[str, str]]:
    """Crystalline bulk single points + relaxations, and melt pre-relaxes.

    Returns (bulk structure_id -> relax node id, melt structure_id ->
    pre-relax node id).
    """
    config = builder.config
    task = config.uma.bulk_task
    relax_nodes: dict[str, str] = {}
    prerelax_nodes: dict[str, str] = {}

    crystalline = bulk[bulk["family"].isin(CRYSTALLINE_BULK_FAMILIES)]
    for row in crystalline.sort_values("structure_id").to_dict("records"):
        structure_id = str(row["structure_id"])
        family = str(row["family"])
        key = keys.bulk_hypothesis_key(family=family, structure_id=structure_id)

        common: dict[str, Any] = {
            "source_bulk_structure_id": structure_id,
            "family": family,
            "subtype": str(row["subtype"]) if pd.notna(row["subtype"]) else None,
            "nominal_x_Mo": float(row["target_x_Mo"]),
            "estimated_atoms": int(row["n_atoms"]),
            "resolved_structure_id": structure_id,
            "input_structure_known_at_plan_time": True,
        }

        # A: initial-geometry single point. Paired with the relaxation below
        # it gives a same-task, same-composition relaxation-energy release.
        sp_spec = _spec_for(
            structure_id=structure_id, config=config, task=task, protocol=None
        )
        builder.add(
            build_node(
                hypothesis_key=f"{key}/initial_sp",
                stage="A",
                node_kind="bulk_initial_single_point",
                workflow_kind="single_point",
                workflow_params={"calculation_mode": "single_point"},
                checkpoint=config.uma.checkpoint,
                task_name=task,
                resolved_calculation_id=sp_spec.calculation_id,
                **common,
            )
        )

        # B: full cell + position relaxation, from the SAME PR3 geometry
        # (not from the single point -- they are siblings, not a chain).
        protocol = config.relaxation.bulk_relax
        relax_spec = _spec_for(
            structure_id=structure_id, config=config, task=task, protocol=protocol
        )
        relax = builder.add(
            build_node(
                hypothesis_key=f"{key}/relax",
                stage="A",
                node_kind="bulk_relax",
                workflow_kind="relaxation",
                workflow_params=_relax_params(protocol),
                checkpoint=config.uma.checkpoint,
                task_name=task,
                resolved_calculation_id=relax_spec.calculation_id,
                **common,
            )
        )
        relax_nodes[structure_id] = relax.node_id

    # Melt precursors get ONLY the mandatory fixed-cell pre-relaxation in
    # Stage A. A 60-atom randomized box carries pathological forces
    # (~19.4 eV/A on a representative precursor); starting MD from that
    # would be meaningless, so the DAG makes pre-relaxation a hard
    # prerequisite rather than an optional courtesy.
    melts = bulk[bulk["family"] == MELT_FAMILY]
    protocol = config.relaxation.melt_pre_relax
    for row in melts.sort_values("structure_id").to_dict("records"):
        structure_id = str(row["structure_id"])
        key = keys.melt_quench_hypothesis_key(structure_id)
        spec = _spec_for(
            structure_id=structure_id, config=config, task=task, protocol=protocol
        )
        node = builder.add(
            build_node(
                hypothesis_key=f"{key}/pre_relax",
                stage="A",
                node_kind="melt_pre_relax",
                workflow_kind="relaxation",
                workflow_params=_relax_params(protocol),
                checkpoint=config.uma.checkpoint,
                task_name=task,
                source_bulk_structure_id=structure_id,
                family=MELT_FAMILY,
                nominal_x_Mo=float(row["target_x_Mo"]),
                estimated_atoms=int(row["n_atoms"]),
                resolved_structure_id=structure_id,
                resolved_calculation_id=spec.calculation_id,
                input_structure_known_at_plan_time=True,
            )
        )
        prerelax_nodes[structure_id] = node.node_id
    return relax_nodes, prerelax_nodes


# --- Stage B ---------------------------------------------------------------


def _build_melt_workflows(
    builder: _Builder, bulk: pd.DataFrame, prerelax_nodes: dict[str, str]
) -> None:
    config = builder.config
    melt = config.melt_quench
    post = config.relaxation.melt_post_relax
    melts = bulk[bulk["family"] == MELT_FAMILY]

    md_params = {
        **melt.canonical_dict(),
        "melt_steps": melt.melt_steps,
        "quench_steps": melt.quench_steps,
        "hold_steps": melt.hold_steps,
        "total_md_steps": melt.total_steps,
    }

    for row in melts.sort_values("structure_id").to_dict("records"):
        structure_id = str(row["structure_id"])
        key = keys.melt_quench_hypothesis_key(structure_id)
        upstream = prerelax_nodes.get(structure_id)
        if upstream is None:  # pragma: no cover - Stage A always creates it
            builder.issue(
                "missing_pre_relax",
                "error",
                f"melt precursor {structure_id} has no pre-relaxation node",
                hypothesis_key=key,
            )
            continue

        common: dict[str, Any] = {
            "source_bulk_structure_id": structure_id,
            "family": MELT_FAMILY,
            "nominal_x_Mo": float(row["target_x_Mo"]),
            "estimated_atoms": int(row["n_atoms"]),
        }
        md = builder.add(
            build_node(
                hypothesis_key=f"{key}/md",
                stage="B",
                node_kind="melt_quench_md",
                workflow_kind="melt_quench_md",
                upstream_node_ids=[upstream],
                workflow_params=md_params,
                checkpoint=config.uma.checkpoint,
                task_name=melt.task,
                notes=(
                    "melt -> quench -> hold NVT MD from the PRE-RELAXED "
                    "precursor; output is a melt_quenched candidate only "
                    "after the post-relaxation also succeeds"
                ),
                **common,
            )
        )
        builder.add(
            build_node(
                hypothesis_key=f"{key}/post_relax",
                stage="B",
                node_kind="melt_post_relax",
                workflow_kind="relaxation",
                upstream_node_ids=[md.node_id],
                workflow_params=_relax_params(post),
                checkpoint=config.uma.checkpoint,
                task_name=config.uma.bulk_task,
                notes=(
                    "final zero-temperature cell+position relaxation; only "
                    "after this succeeds may the result be labelled "
                    "melt_quenched_candidate -- never 'amorphous'"
                ),
                **common,
            )
        )


def _build_production_lattice_nodes(
    builder: _Builder,
    bulk: pd.DataFrame,
    surface: pd.DataFrame,
    relax_nodes: dict[str, str],
) -> dict[tuple[str, float], str]:
    """One node per (lattice family, exact x_Mo) the surfaces actually need.

    Aggregates relaxed SQS replicate volumes into the production lattice
    parameter. Pure endpoints use the relaxed elemental structure instead.
    Relaxed DISTORTED cells are never eligible: they are nonequilibrium
    hypotheses, not a lattice measurement.
    """
    config = builder.config
    lattice_cfg = config.production_lattice
    needed: set[tuple[str, float]] = set()

    disordered = surface[
        surface["family"].isin(ROOT_SURFACE_FAMILIES)
        & surface["lattice_family"].isin(["fcc", "bcc"])
    ]
    for row in disordered.to_dict("records"):
        payload = json.loads(str(row["generator_config_json"]))
        needed.add((str(payload["lattice"]), canonical_x(float(payload["x_Mo"]))))

    nodes: dict[tuple[str, float], str] = {}
    for lattice, x_Mo in sorted(needed):
        key = keys.production_lattice_key(lattice=lattice, x_Mo=x_Mo)
        is_pure = x_Mo in (0.0, 1.0)
        families = (
            lattice_cfg.pure_endpoint_families
            if is_pure
            else lattice_cfg.eligible_families
        )
        sources = bulk[
            bulk["family"].isin(families)
            & (bulk["lattice_family"] == lattice)
            & (bulk["target_x_Mo"].round(8) == round(x_Mo, 8))
        ]
        upstream = sorted(
            relax_nodes[str(sid)]
            for sid in sources["structure_id"]
            if str(sid) in relax_nodes
        )
        if not upstream:
            builder.issue(
                "no_bulk_source_for_production_lattice",
                "error",
                f"no eligible relaxed bulk hypothesis for {lattice} x_Mo={x_Mo}; "
                "downstream production surfaces cannot be materialized",
                hypothesis_key=key,
            )
            continue
        if not is_pure and len(upstream) < lattice_cfg.warn_below_replicates:
            builder.issue(
                "few_sqs_replicates_for_production_lattice",
                "warning",
                f"{lattice} x_Mo={x_Mo}: only {len(upstream)} eligible SQS "
                "replicate(s) planned; materialization will warn if fewer than "
                f"{lattice_cfg.warn_below_replicates} actually converge",
                hypothesis_key=key,
            )
        node = builder.add(
            build_node(
                hypothesis_key=key,
                stage="B",
                node_kind="production_lattice_resolve",
                workflow_kind="materialize",
                upstream_node_ids=upstream,
                workflow_params={
                    "source": lattice_cfg.source,
                    "aggregation": lattice_cfg.aggregation,
                    "min_successful_replicates": lattice_cfg.min_successful_replicates,
                    "warn_below_replicates": lattice_cfg.warn_below_replicates,
                    "lattice": lattice,
                    "x_Mo": x_Mo,
                    "pure_endpoint": is_pure,
                },
                nominal_x_Mo=x_Mo,
                notes=(
                    "mean relaxed volume-per-atom over successful replicates, "
                    "converted to the parent cubic lattice constant with the "
                    "same crystallographic formula PR3 uses"
                ),
            )
        )
        nodes[(lattice, x_Mo)] = node.node_id
    return nodes


def _build_oc25_reference_track(
    builder: _Builder, bulk: pd.DataFrame, relax_nodes: dict[str, str]
) -> None:
    """OC25 single points on the OMat-relaxed crystalline geometries."""
    config = builder.config
    track = config.oc25_reference_track
    if not track.enabled:
        return
    eligible = bulk[bulk["family"].isin(track.source_families)]
    for row in eligible.sort_values("structure_id").to_dict("records"):
        structure_id = str(row["structure_id"])
        upstream = relax_nodes.get(structure_id)
        if upstream is None:
            continue
        builder.add(
            build_node(
                hypothesis_key=keys.oc25_reference_key(structure_id),
                stage="B",
                node_kind="oc25_bulk_reference_single_point",
                workflow_kind="single_point",
                upstream_node_ids=[upstream],
                workflow_params={
                    "calculation_mode": "single_point",
                    "reference_label": track.label,
                },
                checkpoint=config.uma.checkpoint,
                task_name=config.uma.interface_task,
                source_bulk_structure_id=structure_id,
                family=str(row["family"]),
                subtype=str(row["subtype"]) if pd.notna(row["subtype"]) else None,
                nominal_x_Mo=float(row["target_x_Mo"]),
                estimated_atoms=int(row["n_atoms"]),
                notes=(
                    "task-consistent OC25 reference proxy on the exact "
                    "OMat-relaxed geometry; never differenced against an "
                    "OMat energy and never overwrites an OMat bulk descriptor"
                ),
            )
        )


# --- Stages C/D/E ----------------------------------------------------------


def _surface_common(row: dict[str, Any]) -> dict[str, Any]:
    """Provenance fields carried on every surface-derived node."""
    return {
        "preview_surface_structure_id": str(row["structure_id"]),
        "preview_geometry_source": True,
        "family": str(row["family"]),
        "subtype": str(row["subtype"]),
        "facet_label": (
            str(row["facet_label"]) if pd.notna(row["facet_label"]) else None
        ),
        "nominal_x_Mo": (
            float(row["nominal_parent_x_Mo"])
            if pd.notna(row["nominal_parent_x_Mo"])
            else None
        ),
        "estimated_atoms": int(row["n_atoms"]),
    }


def _build_root_surfaces(
    builder: _Builder,
    surface: pd.DataFrame,
    lattice_nodes: dict[tuple[str, float], str],
    relax_nodes: dict[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Stage C: production root materialization + OC25 dry relaxation.

    Returns (preview structure_id -> relax node id, preview structure_id ->
    hypothesis key).
    """
    config = builder.config
    protocol = config.relaxation.surface_relax
    roots = surface[
        surface["family"].isin(ROOT_SURFACE_FAMILIES)
        & surface["parent_surface_structure_id"].isna()
    ]
    relax_by_preview: dict[str, str] = {}
    key_by_preview: dict[str, str] = {}

    for row in roots.sort_values("structure_id").to_dict("records"):
        preview_id = str(row["structure_id"])
        key = keys.surface_root_key(row)
        recipe = keys.root_materialization_recipe(row)
        key_by_preview[preview_id] = key

        if recipe["kind"] == "ordered_root_slab":
            parent_bulk = str(row["parent_bulk_structure_id"])
            upstream_id = relax_nodes.get(parent_bulk)
            if upstream_id is None:
                builder.issue(
                    "missing_ordered_parent_relaxation",
                    "error",
                    f"ordered root {key} needs relaxed PR3 parent {parent_bulk}, "
                    "which has no Stage-A relaxation node",
                    hypothesis_key=key,
                )
                continue
            upstream = [upstream_id]
        else:
            lattice_key = (str(recipe["lattice"]), canonical_x(float(recipe["x_Mo"])))
            upstream_id = lattice_nodes.get(lattice_key)
            if upstream_id is None:
                builder.issue(
                    "missing_production_lattice",
                    "error",
                    f"root {key} needs a production lattice parameter for "
                    f"{lattice_key} that could not be planned",
                    hypothesis_key=key,
                )
                continue
            upstream = [upstream_id]

        common = _surface_common(row)
        materialize = builder.add(
            build_node(
                hypothesis_key=f"{key}/materialize",
                stage="C",
                node_kind="surface_root_materialize",
                workflow_kind="materialize",
                upstream_node_ids=upstream,
                workflow_params={
                    "substitution_policy": (
                        config.surface_materialization.substitution_policy
                    )
                },
                materialization_recipe=recipe,
                source_bulk_structure_id=(
                    str(row["parent_bulk_structure_id"])
                    if pd.notna(row["parent_bulk_structure_id"])
                    else None
                ),
                notes=(
                    "rebuilds the frozen PR4 recipe on relaxed production "
                    "geometry; PR4 preview coordinates are never copied "
                    "forward"
                ),
                **common,
            )
        )
        relax = builder.add(
            build_node(
                hypothesis_key=f"{key}/relax",
                stage="C",
                node_kind="surface_root_relax",
                workflow_kind="relaxation",
                upstream_node_ids=[materialize.node_id],
                workflow_params=_relax_params(protocol),
                checkpoint=config.uma.checkpoint,
                task_name=config.uma.interface_task,
                notes=(
                    "positions only: the in-plane cell comes from the "
                    "production bulk materialization and stays fixed, and the "
                    "consolidated bottom-substrate FixAtoms is retained"
                ),
                **common,
            )
        )
        relax_by_preview[preview_id] = relax.node_id
    return relax_by_preview, key_by_preview


def _build_dry_derived(
    builder: _Builder,
    surface: pd.DataFrame,
    relax_by_preview: dict[str, str],
    key_by_preview: dict[str, str],
) -> None:
    """Stage D: segregation variants and surface vacancies, derived from
    the RELAXED production parent (never from preview coordinates)."""
    config = builder.config
    protocol = config.relaxation.surface_relax
    derived = surface[surface["family"].isin(DRY_DERIVED_FAMILIES)]

    # Vacancies may hang off a segregation variant, so resolve in an order
    # that guarantees the parent's relax node already exists.
    order = {"segregation_variant": 0, "surface_vacancy": 1}
    rows = sorted(
        derived.to_dict("records"),
        key=lambda r: (order[str(r["family"])], str(r["structure_id"])),
    )

    for row in rows:
        preview_id = str(row["structure_id"])
        parent_preview = str(row["parent_surface_structure_id"])
        parent_relax = relax_by_preview.get(parent_preview)
        parent_key = key_by_preview.get(parent_preview)
        if parent_relax is None or parent_key is None:
            builder.issue(
                "missing_dry_parent",
                "error",
                f"derived hypothesis {preview_id} has no planned production "
                f"parent ({parent_preview})",
            )
            continue

        key = keys.surface_child_key(parent_key=parent_key, row=row)
        recipe = keys.child_materialization_recipe(row)
        key_by_preview[preview_id] = key
        common = _surface_common(row)

        materialize = builder.add(
            build_node(
                hypothesis_key=f"{key}/materialize",
                stage="D",
                node_kind="surface_derived_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[parent_relax],
                workflow_params={
                    "substitution_policy": (
                        config.surface_materialization.substitution_policy
                    )
                },
                materialization_recipe=recipe,
                notes=(
                    "reapplies the deterministic PR4 operation to the RELAXED "
                    "production parent, preserving total composition and the "
                    "frozen substrate chemistry"
                ),
                **common,
            )
        )
        relax = builder.add(
            build_node(
                hypothesis_key=f"{key}/relax",
                stage="D",
                node_kind="surface_derived_relax",
                workflow_kind="relaxation",
                upstream_node_ids=[materialize.node_id],
                workflow_params=_relax_params(protocol),
                checkpoint=config.uma.checkpoint,
                task_name=config.uma.interface_task,
                **common,
            )
        )
        relax_by_preview[preview_id] = relax.node_id


def _build_interfaces(
    builder: _Builder,
    surface: pd.DataFrame,
    relax_by_preview: dict[str, str],
    key_by_preview: dict[str, str],
) -> dict[str, tuple[str, str]]:
    """Stage E: adsorbates, oxygen coverage and explicit water.

    Reaction pairs and one solvent packing share ONE materialization node
    so their common substrate, cell and (for solvated pairs) spectator
    water coordinates are identical by construction rather than by luck.

    Returns dry reaction_pair_id -> (initial relax node, final relax node).
    """
    config = builder.config
    protocol = config.relaxation.surface_relax
    interfaces = surface[surface["family"].isin(INTERFACE_FAMILIES)]

    # Group the rows that must be materialized jointly.
    joint: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    solo: list[dict[str, Any]] = []
    for row in sorted(
        interfaces.to_dict("records"), key=lambda r: str(r["structure_id"])
    ):
        family = str(row["family"])
        if family == "explicit_water_precursor":
            # One solvent packing is one materialization. Two packings of
            # one parent are two different solvent boxes and must NOT share
            # a materialization node, so the group is keyed by the parent
            # AND the realization axes. `solvated_clean` has no pair of its
            # own and joins pair 0 of its packing -- exactly the grouping
            # v1 had, where there was only ever one packing and one pair.
            joint[
                (
                    "water",
                    f"{row['parent_surface_structure_id']}"
                    f"{keys.water_group_discriminator(row)}",
                )
            ].append(row)
        elif pd.notna(row["reaction_pair_id"]):
            joint[("volmer", str(row["reaction_pair_id"]))].append(row)
        else:
            solo.append(row)

    dry_pairs: dict[str, tuple[str, str]] = {}

    def _relax_for(
        row: dict[str, Any], key: str, materialize_id: str
    ) -> WorkflowNodeSpec:
        return builder.add(
            build_node(
                hypothesis_key=f"{key}/relax",
                stage="E",
                node_kind="interface_relax",
                workflow_kind="relaxation",
                upstream_node_ids=[materialize_id],
                workflow_params=_relax_params(protocol),
                checkpoint=config.uma.checkpoint,
                task_name=config.uma.interface_task,
                reaction_pair_id=(
                    str(row["reaction_pair_id"])
                    if pd.notna(row["reaction_pair_id"])
                    else None
                ),
                reaction_role=(
                    str(row["reaction_role"])
                    if pd.notna(row["reaction_role"])
                    else None
                ),
                **_surface_common(row),
            )
        )

    for row in solo:
        preview_id = str(row["structure_id"])
        parent_preview = str(row["parent_surface_structure_id"])
        parent_relax = relax_by_preview.get(parent_preview)
        parent_key = key_by_preview.get(parent_preview)
        if parent_relax is None or parent_key is None:
            builder.issue(
                "missing_interface_parent",
                "error",
                f"interface hypothesis {preview_id} has no planned production "
                f"parent ({parent_preview})",
            )
            continue
        key = keys.surface_child_key(parent_key=parent_key, row=row)
        key_by_preview[preview_id] = key
        materialize = builder.add(
            build_node(
                hypothesis_key=f"{key}/materialize",
                stage="E",
                node_kind="interface_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[parent_relax],
                workflow_params={
                    "substitution_policy": (
                        config.surface_materialization.substitution_policy
                    ),
                    "require_exact_site_class_match": (
                        config.surface_materialization.require_exact_site_class_match
                    ),
                },
                materialization_recipe=keys.child_materialization_recipe(row),
                **_surface_common(row),
            )
        )
        relax = _relax_for(row, key, materialize.node_id)
        relax_by_preview[preview_id] = relax.node_id

    for (group_kind, group_value), members in sorted(joint.items()):
        parent_previews = {str(r["parent_surface_structure_id"]) for r in members}
        if len(parent_previews) != 1:
            builder.issue(
                "joint_group_spans_parents",
                "error",
                f"{group_kind} group {group_value} spans multiple parents "
                f"{sorted(parent_previews)}; it cannot be materialized jointly",
            )
            continue
        parent_preview = parent_previews.pop()
        parent_relax = relax_by_preview.get(parent_preview)
        parent_key = key_by_preview.get(parent_preview)
        if parent_relax is None or parent_key is None:
            builder.issue(
                "missing_interface_parent",
                "error",
                f"{group_kind} group {group_value} has no planned production "
                f"parent ({parent_preview})",
            )
            continue

        member_recipes = []
        for member in members:
            member_recipes.append(
                {
                    "hypothesis_key": keys.surface_child_key(
                        parent_key=parent_key, row=member
                    ),
                    **keys.child_materialization_recipe(member),
                }
            )
        # The group key must distinguish two pairs or two packings of one
        # parent, or two materialization nodes would claim one hypothesis
        # key. Realization 0 keeps the unsuffixed frozen v1 key.
        group_suffix = keys.joint_group_suffix(members)
        group_key = (
            f"{parent_key}/volmer_pair{group_suffix}"
            if group_kind == "volmer"
            else f"{parent_key}/water_pack{group_suffix}"
        )
        recipe = {
            "kind": (
                "dry_volmer_pair" if group_kind == "volmer" else "explicit_water_pack"
            ),
            "members": sorted(member_recipes, key=lambda r: str(r["hypothesis_key"])),
            "materialize_jointly": True,
            "share_common_cell": True,
            "share_nonreactive_substrate_ordering": True,
            "share_spectator_water": group_kind == "water",
        }
        representative = members[0]
        materialize = builder.add(
            build_node(
                hypothesis_key=f"{group_key}/materialize",
                stage="E",
                node_kind="interface_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[parent_relax],
                workflow_params={
                    "substitution_policy": (
                        config.surface_materialization.substitution_policy
                    ),
                    "joint_group": group_kind,
                },
                materialization_recipe=recipe,
                reaction_pair_id=(group_value if group_kind == "volmer" else None),
                notes=(
                    "one materialization for the whole group: identical cell, "
                    "identical non-reactive substrate ordering, and (for "
                    "solvated states) identical spectator water coordinates"
                ),
                **{
                    **_surface_common(representative),
                    "preview_surface_structure_id": None,
                    "subtype": (
                        "dry_volmer_pair"
                        if group_kind == "volmer"
                        else "explicit_water_pack"
                    ),
                    "estimated_atoms": max(int(r["n_atoms"]) for r in members),
                },
            )
        )

        roles: dict[str, str] = {}
        for member in sorted(members, key=lambda r: str(r["structure_id"])):
            member_key = keys.surface_child_key(parent_key=parent_key, row=member)
            key_by_preview[str(member["structure_id"])] = member_key
            relax = _relax_for(member, member_key, materialize.node_id)
            relax_by_preview[str(member["structure_id"])] = relax.node_id
            if pd.notna(member["reaction_role"]):
                roles[str(member["reaction_role"])] = relax.node_id

        if group_kind == "volmer" and {"volmer_initial", "volmer_final"} <= set(roles):
            dry_pairs[group_value] = (
                roles["volmer_initial"],
                roles["volmer_final"],
            )
    return dry_pairs


# --- Stages F/G ------------------------------------------------------------


def _build_descriptor_nodes(builder: _Builder) -> None:
    """Stage F: CPU-side descriptor extraction over completed results."""
    from presage.campaign.descriptors import (
        BULK_DESCRIPTORS,
        REFERENCE_DESCRIPTORS,
        SURFACE_DESCRIPTORS,
    )

    groups = (
        (
            "bulk",
            BULK_DESCRIPTORS,
            ("bulk_initial_single_point", "bulk_relax", "melt_post_relax"),
        ),
        (
            "oc25_reference",
            REFERENCE_DESCRIPTORS,
            ("oc25_bulk_reference_single_point",),
        ),
        (
            "surface",
            SURFACE_DESCRIPTORS,
            ("surface_root_relax", "surface_derived_relax", "interface_relax"),
        ),
    )
    for label, definitions, upstream_kinds in groups:
        upstream = sorted(
            node.node_id for node in builder.nodes if node.node_kind in upstream_kinds
        )
        builder.add(
            build_node(
                hypothesis_key=f"descriptors/{label}",
                stage="F",
                node_kind="descriptor_extract",
                workflow_kind="descriptor",
                upstream_node_ids=upstream,
                workflow_params={
                    "descriptor_group": label,
                    "descriptor_names": [d.name for d in definitions],
                },
                notes=(
                    "aggregates whatever upstream nodes actually succeeded; "
                    "missing inputs produce a recorded unavailable descriptor, "
                    "never a silently substituted value"
                ),
            )
        )


def _build_neb_nodes(builder: _Builder, dry_pairs: dict[str, tuple[str, str]]) -> None:
    """Stage G: the gated dry-Volmer NEB follow-up."""
    config = builder.config
    neb = config.neb
    if not (neb.enabled and neb.dry_pairs_enabled):
        return

    params = {
        **neb.canonical_dict(),
        "gated": neb.gated,
        "require_same_composition": neb.require_same_composition,
        "require_same_cell": neb.require_same_cell,
        "require_same_fixed_atoms": neb.require_same_fixed_atoms,
        "require_same_atom_ordering": neb.require_same_atom_ordering,
    }
    by_id = {node.node_id: node for node in builder.nodes}
    for pair_id, (initial_node, final_node) in sorted(dry_pairs.items()):
        initial = by_id[initial_node]
        key = f"{initial.hypothesis_key.rsplit('/volmer:', 1)[0]}/neb"
        builder.add(
            build_node(
                hypothesis_key=key,
                stage="G",
                node_kind="neb",
                workflow_kind="neb",
                upstream_node_ids=[initial_node, final_node],
                workflow_params=params,
                checkpoint=config.uma.checkpoint,
                task_name=neb.task,
                reaction_pair_id=pair_id,
                family="dry_volmer_neb",
                subtype="neb",
                facet_label=initial.facet_label,
                nominal_x_Mo=initial.nominal_x_Mo,
                estimated_atoms=initial.estimated_atoms,
                notes=(
                    "created only if BOTH production endpoints relax "
                    "successfully and pass the composition/cell/ordering/"
                    "fixed-atom gates at run time; barriers are OC25 "
                    "electronic-energy proxies, not activation free energies"
                ),
            )
        )


def build_campaign_plan(
    *,
    bulk: pd.DataFrame,
    surface: pd.DataFrame,
    config: ProductionCampaignConfig,
) -> CampaignPlan:
    """Build the complete static campaign DAG."""
    builder = _Builder(config)

    relax_nodes, prerelax_nodes = _build_stage_a(builder, bulk)
    _build_melt_workflows(builder, bulk, prerelax_nodes)
    lattice_nodes = _build_production_lattice_nodes(builder, bulk, surface, relax_nodes)
    _build_oc25_reference_track(builder, bulk, relax_nodes)

    relax_by_preview, key_by_preview = _build_root_surfaces(
        builder, surface, lattice_nodes, relax_nodes
    )
    _build_dry_derived(builder, surface, relax_by_preview, key_by_preview)
    dry_pairs = _build_interfaces(builder, surface, relax_by_preview, key_by_preview)
    _build_descriptor_nodes(builder)
    _build_neb_nodes(builder, dry_pairs)

    return CampaignPlan(
        nodes=builder.nodes,
        dependencies=builder.dependencies,
        issues=builder.issues,
    )


def melt_velocity_seed(*, project_seed: int, structure_id: str, label: str) -> int:
    """Deterministic SHA256-derived MD velocity seed (never `hash()`)."""
    return derive_seed(project_seed, label, structure_id)


def load_plan_inputs(
    *, bulk_root: Path, surface_root: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the PR3/PR4 tables the planner is allowed to read.

    Deliberately narrow: the curated experiment table is never opened by
    any code path in this module.
    """
    bulk = pd.read_csv(bulk_root / "structures.csv")
    surface = pd.read_csv(surface_root / "surface_structures.csv")
    return bulk, surface
