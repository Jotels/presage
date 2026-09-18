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
from pathlib import Path
from typing import Any

from ase import Atoms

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
) -> tuple[Atoms, str]:
    """The relaxed production parent surface this recipe builds on."""
    for upstream_id, result in _successful_upstream(node, results_root):
        if not result.produced_structure_ids:
            continue
        structure_id = result.produced_structure_ids[0]
        return read_structure(results_root, upstream_id, structure_id), structure_id
    raise mat.MaterializationBlocked(
        "no successful upstream relaxation supplies a relaxed production "
        "parent; derived hypotheses are never built on preview coordinates"
    )


def _n_layers(recipe: dict[str, Any]) -> int | None:
    size = recipe.get("size")
    if isinstance(size, list) and len(size) == 3:
        return int(size[2])
    return None


def materialize_node(
    *,
    node: WorkflowNodeSpec,
    results_root: Path,
    config: ProductionCampaignConfig,
    surface_config: SurfaceEnsembleConfig,
    read_structure: Any,
) -> tuple[dict[str, Atoms], dict[str, Any]]:
    """Produce the structures for one materialization node.

    Returns (label -> atoms, diagnostics). Labels are hypothesis keys, so a
    jointly materialized Volmer pair or solvent packing hands each member
    to its own downstream relaxation unambiguously.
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

        parent_atoms, parent_structure_id = _find_parent_surface(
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

    parent, parent_structure_id = _find_parent_surface(
        node, results_root, read_structure
    )
    diagnostics["relaxed_parent_structure_id"] = parent_structure_id
    layers = _n_layers(recipe)
    miller = parse_facet(node.facet_label)

    if kind == "segregation_variant":
        atoms = mat.materialize_segregation(
            recipe=recipe,
            relaxed_parent=parent,
            config=surface_config,
            n_layers=layers,
        )
        return {own_key: atoms}, diagnostics

    if kind == "surface_vacancy":
        atoms, removed_index = mat.materialize_vacancy(
            recipe=recipe,
            relaxed_parent=parent,
            config=surface_config,
            n_layers=layers,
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
            n_layers=layers,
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
            n_layers=layers,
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
            n_layers=layers,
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
        n_layers=layers,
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
