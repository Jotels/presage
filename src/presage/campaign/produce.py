"""Executing a materialization node: turning a frozen recipe into structures.

`presage.campaign.materialize` holds the SCIENCE of rebuilding a PR4
hypothesis on relaxed production geometry. This module is the RUNTIME
around it: it reads the relevant upstream node results off disk, picks the
right materializer for the recipe, and hands back the produced structures
labelled by hypothesis key so each downstream relaxation can find exactly
its own member.

CPU-side only: no model, no GPU. A hypothesis that cannot be rebuilt raises
`MaterializationBlocked`, which the worker records as a `blocked` node with
a reason -- never a silent substitution.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ase import Atoms

from presage.campaign import layer_lineage
from presage.campaign import materialize as mat
from presage.campaign.config import ProductionCampaignConfig
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.status import NodeResult, read_node_result
from presage.ensemble.surface.config import SurfaceEnsembleConfig

_FACET_PATTERN = re.compile(r"\((\d)(\d)(\d)\)\s*$")

# Recipe kinds that consume a relaxed dry PARENT SURFACE rather than bulk.
_PARENT_SURFACE_KINDS = frozenset(
    {
        "segregation_variant",
        "surface_vacancy",
        "adsorbate_state",
        "oxygen_coverage",
        "dry_volmer_pair",
        "explicit_water_pack",
    }
)


def parse_facet(facet_label: str | None) -> tuple[int, int, int]:
    """Miller index from a facet label like `fcc(111)` or `Ni3Mo(101)`.

    Needed because site enumeration on a relaxed production parent has to
    know the surface orientation, and derived recipes carry the semantic
    hypothesis rather than a repeated Miller index.
    """
    match = _FACET_PATTERN.search(str(facet_label or ""))
    if match is None:
        raise mat.MaterializationBlocked(
            f"cannot recover a Miller index from facet label {facet_label!r}; "
            "refusing to guess a surface orientation"
        )
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _successful_upstream(
    node: WorkflowNodeSpec, results_root: Path
) -> list[tuple[str, NodeResult]]:
    found: list[tuple[str, NodeResult]] = []
    for upstream_id in node.upstream_node_ids:
        result = read_node_result(results_root, upstream_id)
        if result is not None and result.state == "success":
            found.append((upstream_id, result))
    return found


def _upstream_diagnostics(result: NodeResult) -> dict[str, Any]:
    if not result.diagnostics_json:
        return {}
    payload: dict[str, Any] = json.loads(result.diagnostics_json)
    return payload


def resolve_lattice_node(
    *,
    node: WorkflowNodeSpec,
    results_root: Path,
    config: ProductionCampaignConfig,
    read_structure: Any,
) -> mat.ProductionLattice:
    """Execute a `production_lattice_resolve` node.

    Reads the relaxed volume per atom of every successfully relaxed
    upstream bulk source and aggregates them. Zero successes blocks; one
    success materializes with a warning.
    """
    params = node.workflow_params
    successful: dict[str, float] = {}
    for upstream_id, result in _successful_upstream(node, results_root):
        for structure_id in result.produced_structure_ids:
            atoms = read_structure(results_root, upstream_id, structure_id)
            if len(atoms) == 0:  # pragma: no cover - defensive
                continue
            successful[structure_id] = float(atoms.get_volume()) / len(atoms)
    settings = config.production_lattice
    return mat.resolve_production_lattice(
        lattice=str(params["lattice"]),
        x_Mo=float(params["x_Mo"]),
        successful_sources=successful,
        min_successful_replicates=settings.min_successful_replicates,
        warn_below_replicates=settings.warn_below_replicates,
    )


def _find_upstream_lattice(
    node: WorkflowNodeSpec, results_root: Path
) -> dict[str, Any]:
    for _upstream_id, result in _successful_upstream(node, results_root):
        payload = _upstream_diagnostics(result).get("production_lattice")
        if payload:
            return dict(payload)
    raise mat.MaterializationBlocked(
        "no successful upstream production-lattice node supplies a relaxed "
        "lattice parameter; refusing to fall back to the PR4 preview constant"
    )


def _find_parent_surface(
    node: WorkflowNodeSpec, results_root: Path, read_structure: Any
) -> tuple[Atoms, str, str]:
    """The relaxed production parent surface this recipe builds on.

    Returns `(atoms, structure_id, producing node id)`. The node ID is what
    lets the layer lineage prove the tracked membership belongs to exactly
    this parent.
    """
    for upstream_id, result in _successful_upstream(node, results_root):
        if not result.produced_structure_ids:
            continue
        structure_id = result.produced_structure_ids[0]
        return (
            read_structure(results_root, upstream_id, structure_id),
            structure_id,
            upstream_id,
        )
    raise mat.MaterializationBlocked(
        "no successful upstream relaxation supplies a relaxed production "
        "parent; derived hypotheses are never built on preview coordinates"
    )


def _n_layers(recipe: dict[str, Any]) -> int | None:
    size = recipe.get("size")
    if isinstance(size, list) and len(size) == 3:
        return int(size[2])
    return None


# How a derived materializer is told what the parent surface's layers are.
#
# ROOT_TRACKED is production: the as-built crystallographic membership,
# resolved on the pristine root slab and carried forward by a verified atom
# map (see `presage.campaign.layer_lineage`).
#
# LEGACY_DETECTED re-detects the layers on the already-relaxed parent. That
# is the DEFECT that corrupted part of the production-v2 dry derived branch,
# and it exists here for exactly one reason: the repair planner has to be
# able to replay what production-v2 actually ran and prove its replay
# reproduces the recorded structures before it classifies anything. Never
# pass it from a production execution path.
ROOT_TRACKED = "root_tracked"
LEGACY_DETECTED = "legacy_detected_on_relaxed_parent"


def _parent_layer_membership(
    *,
    node: WorkflowNodeSpec,
    parent_node_id: str,
    parent_structure_id: str,
    plan_nodes: Mapping[str, WorkflowNodeSpec] | None,
    results_root: Path,
    surface_config: SurfaceEnsembleConfig,
    layer_semantics: str,
) -> layer_lineage.ParentLayerMembership:
    """Which layer partition this derived materialization must build on."""
    if layer_semantics == LEGACY_DETECTED:
        return layer_lineage.ParentLayerMembership(
            layers=None,
            status=LEGACY_DETECTED,
            root_materialization_node_id=None,
            intended_layer_count=None,
        )
    if plan_nodes is None:
        raise mat.MaterializationBlocked(
            "a derived surface hypothesis cannot be materialized without the "
            "frozen campaign plan: its crystallographic layer membership is "
            "defined on the PRISTINE ROOT SLAB and has to be traced through "
            "the DAG. Re-detecting layers on an already-relaxed parent is "
            "the defect this refuses to repeat."
        )
    parent = plan_nodes.get(parent_node_id)
    if parent is None:
        raise mat.MaterializationBlocked(
            f"the relaxed parent node {parent_node_id} is not in the frozen "
            "campaign plan supplied to this worker"
        )
    try:
        return layer_lineage.resolve_parent_layer_membership(
            parent_relax=parent,
            parent_structure_id=parent_structure_id,
            nodes_by_id=plan_nodes,
            results_root=results_root,
            surface_config=surface_config,
        )
    except layer_lineage.LayerLineageUnavailable as exc:
        raise mat.MaterializationBlocked(
            f"the as-built crystallographic layer membership of "
            f"{node.hypothesis_key!r} could not be verified: {exc}. Blocking "
            "rather than falling back to re-detecting layers on a relaxed, "
            "rumpled parent."
        ) from exc


def materialize_node(
    *,
    node: WorkflowNodeSpec,
    results_root: Path,
    config: ProductionCampaignConfig,
    surface_config: SurfaceEnsembleConfig,
    read_structure: Any,
    plan_nodes: Mapping[str, WorkflowNodeSpec] | None = None,
    layer_semantics: str = ROOT_TRACKED,
) -> tuple[dict[str, Atoms], dict[str, Any]]:
    """Produce the structures for one materialization node.

    Returns (label -> atoms, diagnostics). Labels are hypothesis keys, so a
    jointly materialized Volmer pair or solvent packing hands each member
    to its own downstream relaxation unambiguously.

    `plan_nodes` is the frozen DAG, needed by every DERIVED recipe: the
    crystallographic layer membership of the relaxed parent is defined on
    the pristine root slab and traced forward, never re-detected. Root slab
    recipes build their own layers from `size` and need none of it.

    `layer_semantics` exists only for the repair planner's fidelity replay;
    production always uses the default.
    """
    recipe = node.materialization_recipe
    if recipe is None:
        raise mat.MaterializationBlocked(
            f"{node.node_kind} carries no materialization recipe"
        )
    kind = str(recipe["kind"])
    # A derived node's own key is its `<key>/materialize` hypothesis key
    # minus the trailing segment.
    own_key = node.hypothesis_key.rsplit("/", 1)[0]
    diagnostics: dict[str, Any] = {"recipe_kind": kind}

    if kind in ("disordered_root_slab", "stepped_root_slab"):
        lattice_payload = _find_upstream_lattice(node, results_root)
        constant = float(lattice_payload["lattice_constant_A"])
        diagnostics["production_lattice_used"] = lattice_payload
        if kind == "disordered_root_slab":
            atoms = mat.materialize_disordered_root(
                recipe=recipe, lattice_constant_A=constant, config=surface_config
            )
        else:
            atoms = mat.materialize_stepped_root(
                recipe=recipe, lattice_constant_A=constant, config=surface_config
            )
        return {own_key: atoms}, diagnostics

    if kind == "ordered_root_slab":
        from pymatgen.io.ase import AseAtomsAdaptor

        parent_atoms, parent_structure_id, _parent_node_id = _find_parent_surface(
            node, results_root, read_structure
        )
        diagnostics["relaxed_ordered_parent_structure_id"] = parent_structure_id
        structure = AseAtomsAdaptor.get_structure(parent_atoms)
        atoms = mat.materialize_ordered_root(
            recipe=recipe, relaxed_parent=structure, config=surface_config
        )
        return {own_key: atoms}, diagnostics

    if kind not in _PARENT_SURFACE_KINDS:
        raise mat.MaterializationBlocked(f"unsupported recipe kind {kind!r}")

    parent, parent_structure_id, parent_node_id = _find_parent_surface(
        node, results_root, read_structure
    )
    diagnostics["relaxed_parent_structure_id"] = parent_structure_id

    membership = _parent_layer_membership(
        node=node,
        parent_node_id=parent_node_id,
        parent_structure_id=parent_structure_id,
        plan_nodes=plan_nodes,
        results_root=results_root,
        surface_config=surface_config,
        layer_semantics=layer_semantics,
    )
    diagnostics.update(membership.diagnostics())
    # Explicit as-built membership when the root declared one; otherwise the
    # recipe's own count, which for a derived recipe is None -- exactly the
    # pre-existing behaviour, preserved for ordered roots that never declared
    # a crystallographic layer count.
    tracked_layers = membership.layers
    fallback_count = None if tracked_layers is not None else _n_layers(recipe)
    miller = parse_facet(node.facet_label)

    if kind == "segregation_variant":
        atoms = mat.materialize_segregation(
            recipe=recipe,
            relaxed_parent=parent,
            config=surface_config,
            layers=tracked_layers,
            n_layers=fallback_count,
        )
        return {own_key: atoms}, diagnostics

    if kind == "surface_vacancy":
        atoms, removed_index = mat.materialize_vacancy(
            recipe=recipe,
            relaxed_parent=parent,
            config=surface_config,
            layers=tracked_layers,
            n_layers=fallback_count,
        )
        diagnostics["removed_parent_index"] = removed_index
        return {own_key: atoms}, diagnostics

    if kind == "adsorbate_state":
        atoms, site = mat.materialize_adsorbate(
            recipe=recipe,
            relaxed_parent=parent,
            parent_structure_id=parent_structure_id,
            miller=miller,
            config=surface_config,
            layers=tracked_layers,
            n_layers=fallback_count,
        )
        diagnostics["production_site_id"] = site.site_id
        diagnostics["production_site_class"] = site.local_chemistry_class
        return {own_key: atoms}, diagnostics

    if kind == "oxygen_coverage":
        atoms, sites = mat.materialize_oxygen_coverage(
            recipe=recipe,
            relaxed_parent=parent,
            parent_structure_id=parent_structure_id,
            miller=miller,
            config=surface_config,
            layers=tracked_layers,
            n_layers=fallback_count,
        )
        diagnostics["production_site_ids"] = [s.site_id for s in sites]
        diagnostics["n_oxygen"] = len(sites)
        return {own_key: atoms}, diagnostics

    # --- Joint groups: one materialization, several labelled members ---
    members = {str(m["hypothesis_key"]): m for m in recipe.get("members", [])}

    if kind == "dry_volmer_pair":
        states = mat.materialize_dry_volmer_pair(
            recipe=recipe,
            relaxed_parent=parent,
            parent_structure_id=parent_structure_id,
            miller=miller,
            config=surface_config,
            layers=tracked_layers,
            n_layers=fallback_count,
        )
        produced = _label_members(states, members, role_key="role")
        diagnostics["jointly_materialized"] = sorted(produced)
        diagnostics["reaction_pair_index"] = _group_index(recipe, "pair_index")
        return produced, diagnostics

    # The packing index is carried by the recipe, so a production_v2 group
    # re-packs the packing it names. Absent it is 0 -- the frozen v1 seed.
    packing_index = _group_index(recipe, "water_packing_index")
    states = mat.materialize_explicit_water(
        recipe=recipe,
        relaxed_parent=parent,
        parent_structure_id=parent_structure_id,
        miller=miller,
        config=surface_config,
        solvent_seed=mat.production_solvent_seed(
            project_seed=surface_config.project_seed,
            hypothesis_key=own_key,
            packing_index=packing_index,
        ),
        layers=tracked_layers,
        n_layers=fallback_count,
    )
    produced = _label_members(states, members, role_key="solvent_state")
    diagnostics["jointly_materialized"] = sorted(produced)
    diagnostics["explicit_water_is_precursor"] = True
    diagnostics["water_packing_index"] = packing_index
    diagnostics["reaction_pair_index"] = _group_index(recipe, "pair_index")
    return produced, diagnostics


def _group_index(recipe: dict[str, Any], field: str) -> int:
    """One realization index shared by every member of a joint group.

    Members of a joint group are, by construction, the members of ONE
    (pair, packing) realization, so their indices agree; disagreement would
    mean the planner grouped two different realizations into one
    materialization and is refused rather than silently resolved.
    """
    values = {
        int(member.get(field, 0) or 0)
        for member in recipe.get("members", [])
        if member.get(field) is not None
    }
    if not values:
        return 0
    if len(values) > 1:
        raise mat.MaterializationBlocked(
            f"joint materialization group mixes {field} values {sorted(values)}; "
            "one materialization cannot stand for two different realizations"
        )
    return values.pop()


def _label_members(
    states: dict[str, Atoms],
    members: dict[str, dict[str, Any]],
    *,
    role_key: str,
) -> dict[str, Atoms]:
    """Map each produced member state onto its own hypothesis key."""
    produced: dict[str, Atoms] = {}
    for hypothesis_key, member in members.items():
        role = str(member.get(role_key, ""))
        if role not in states:
            raise mat.MaterializationBlocked(
                f"joint materialization produced no state {role!r} for {hypothesis_key}"
            )
        produced[hypothesis_key] = states[role]
    if not produced:
        raise mat.MaterializationBlocked(
            "joint materialization recipe listed no members"
        )
    return produced
