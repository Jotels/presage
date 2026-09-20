"""As-built crystallographic layer membership, carried through the DAG.

THE BUG THIS EXISTS TO FIX. A derived surface materialization (segregation,
vacancy, adsorbate, oxygen, Volmer, water) is built on an ALREADY-RELAXED
parent. Asking `resolve_layers()` to re-detect that parent's layers is
unsound: relaxation rumples the surface, and a top layer that rumples past
`layer_tolerance_A` splits into several seed-anchored z-levels. Production
then treated a 1-atom sliver as "the top layer" and, for example, realized a
`mo_rich_subsurface` hypothesis with the Mo enrichment in the TOP plane.

Passing a layer COUNT instead is not a fix either: `coalesce_layers` merges
equal-sized groups, and a rumpled parent's z-levels are not divisible into
the intended count at all (`cannot coalesce 6 detected z-levels into 5`).

WHAT IS SOUND. Crystallographic layer membership is a property of the slab
AS BUILT. It is resolved once, on the PRISTINE root materialization output,
where the layers are still exact, and then carried forward by atom index:

    pristine root slab          resolve_layers(..., n_expected=size[2])
        |  relaxation           preserves atom identity, index for index
        v
    relaxed root
        |  derived materialization   metal coordinates copied verbatim
        v                            (symbol swaps / one deletion /
    derived start                     appended non-metals are allowed)
        |  relaxation
        v
    ... -> the relaxed parent this materialization consumes

Every hop is VERIFIED, never assumed. If any link cannot be proven the
caller must BLOCK the node: falling back to re-detection is the defect.

SCOPE. Only roots whose frozen recipe declares an explicit `size[2]` have an
as-built layer count to recover. An `ordered_root_slab` is sized by pymatgen
from `min_slab_size_A` and declares none; this module says so plainly
(`no_explicit_root_layer_count`) and invents nothing, leaving that family's
existing behaviour untouched.

CPU-only bookkeeping: reads the frozen plan and the produced structures, and
never a model, a GPU, an energy or an experimental outcome.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ase import Atoms

from presage.campaign.lineage import (
    AmbiguousStructureSelection,
    StructureUnavailable,
    read_structure,
    relaxation_preserves_atom_identity,
    select_labelled_structure,
    verified_metal_index_map,
)
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.status import NodeResult, read_node_result
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.disordered import resolve_layers
from presage.ensemble.surface.layers import LayerDetectionError, metal_indices

# Relaxations that carry a slab. The walk stops at anything else -- an
# ordered root slab is cut from a relaxed BULK cell, and a bulk cell has no
# surface layers to inherit.
SLAB_RELAX_KINDS: frozenset[str] = frozenset(
    {"surface_root_relax", "surface_derived_relax", "interface_relax"}
)

# A surface ancestry is root -> segregation/vacancy -> adsorbate at most.
# Anything deeper means a malformed DAG, which is refused rather than walked.
MAX_SURFACE_ANCESTRY_DEPTH = 8

TRACKED = "tracked_from_pristine_root_slab"
NO_EXPLICIT_COUNT = "no_explicit_root_layer_count"


class LayerLineageUnavailable(RuntimeError):
    """The as-built layer membership could not be PROVEN for this node.

    Raised instead of returning a re-detected partition: re-detection on a
    relaxed parent is exactly the defect this module exists to remove.
    """


@dataclass(frozen=True)
class ParentLayerMembership:
    """Intended metal layers, in the RELAXED PARENT's atom indexing."""

    layers: list[list[int]] | None
    status: str
    root_materialization_node_id: str | None
    intended_layer_count: int | None

    @property
    def explicit(self) -> bool:
        return self.layers is not None

    def diagnostics(self) -> dict[str, Any]:
        """Concise provenance for the node result. No index arrays."""
        payload: dict[str, Any] = {
            "layer_membership_source": (
                "pristine_root_slab" if self.explicit else "unavailable"
            ),
            "layer_trace_status": self.status,
            "root_materialization_node_id": self.root_materialization_node_id,
            "intended_layer_count": self.intended_layer_count,
        }
        if self.layers is not None:
            payload["tracked_layer_sizes"] = [len(layer) for layer in self.layers]
        return payload


def recipe_layer_count(recipe: Mapping[str, Any] | None) -> int | None:
    """The crystallographic layer count a slab recipe declares, if any."""
    if not recipe:
        return None
    size = recipe.get("size")
    if isinstance(size, list) and len(size) == 3:
        return int(size[2])
    return None


# --- DAG walking -----------------------------------------------------------


def _materialization_of(
    node: WorkflowNodeSpec, nodes_by_id: Mapping[str, WorkflowNodeSpec]
) -> WorkflowNodeSpec | None:
    for upstream_id in node.upstream_node_ids:
        upstream = nodes_by_id.get(upstream_id)
        if upstream is not None and upstream.workflow_kind == "materialize":
            return upstream
    return None


def _slab_parent_relax(
    materialization: WorkflowNodeSpec, nodes_by_id: Mapping[str, WorkflowNodeSpec]
) -> WorkflowNodeSpec | None:
    for upstream_id in materialization.upstream_node_ids:
        upstream = nodes_by_id.get(upstream_id)
        if upstream is not None and upstream.node_kind in SLAB_RELAX_KINDS:
            return upstream
    return None


def slab_ancestry(
    parent_relax: WorkflowNodeSpec, nodes_by_id: Mapping[str, WorkflowNodeSpec]
) -> tuple[list[WorkflowNodeSpec], WorkflowNodeSpec]:
    """`([root relax, ..., parent relax], root materialization)`.

    Walks relax -> its materialization -> the slab relaxation that fed it,
    stopping at the first materialization with no slab parent: that is the
    root slab.
    """
    chain = [parent_relax]
    current = parent_relax
    for _ in range(MAX_SURFACE_ANCESTRY_DEPTH):
        materialization = _materialization_of(current, nodes_by_id)
        if materialization is None:
            raise LayerLineageUnavailable(
                f"{current.node_kind} {current.hypothesis_key!r} has no "
                "materialization upstream in the frozen plan, so its as-built "
                "layer membership cannot be traced"
            )
        grandparent = _slab_parent_relax(materialization, nodes_by_id)
        if grandparent is None:
            return list(reversed(chain)), materialization
        chain.append(grandparent)
        current = grandparent
    raise LayerLineageUnavailable(
        f"the surface ancestry of {parent_relax.hypothesis_key!r} exceeds "
        f"{MAX_SURFACE_ANCESTRY_DEPTH} levels; refusing to walk further"
    )


# --- Structure access ------------------------------------------------------


def _result(results_root: Path, node: WorkflowNodeSpec) -> NodeResult:
    result = read_node_result(results_root, node.node_id)
    if result is None or result.state != "success":
        raise LayerLineageUnavailable(
            f"{node.node_kind} {node.hypothesis_key!r} has no successful "
            "result on disk, so the layer trace cannot pass through it"
        )
    return result


def _labelled(
    *,
    results_root: Path,
    producer: WorkflowNodeSpec,
    consumer_hypothesis_key: str,
) -> tuple[str, Atoms]:
    """The structure `producer` emitted FOR `consumer_hypothesis_key`.

    Goes through the label-aware contract, so a jointly materialized Volmer
    pair or solvent pack is never resolved by taking member zero.
    """
    result = _result(results_root, producer)
    try:
        selection = select_labelled_structure(
            producer_node_id=producer.node_id,
            producer=result,
            consumer_hypothesis_key=consumer_hypothesis_key,
        )
    except AmbiguousStructureSelection as exc:
        raise LayerLineageUnavailable(str(exc)) from exc
    if selection is None:
        raise LayerLineageUnavailable(
            f"{producer.node_kind} {producer.hypothesis_key!r} produced no "
            f"structure for {consumer_hypothesis_key!r}"
        )
    try:
        atoms = read_structure(results_root, producer.node_id, selection.structure_id)
    except StructureUnavailable as exc:
        raise LayerLineageUnavailable(str(exc)) from exc
    return selection.structure_id, atoms


# --- The resolution itself -------------------------------------------------


def resolve_parent_layer_membership(
    *,
    parent_relax: WorkflowNodeSpec,
    parent_structure_id: str,
    nodes_by_id: Mapping[str, WorkflowNodeSpec],
    results_root: Path,
    surface_config: SurfaceEnsembleConfig,
) -> ParentLayerMembership:
    """Intended layers of `parent_relax`'s output, in ITS atom indexing.

    `parent_structure_id` is the structure the materializer actually
    consumed; the trace must end on exactly it, so a mis-resolved parent can
    never be papered over by a plausible-looking layer list.
    """
    chain, root_materialization = slab_ancestry(parent_relax, nodes_by_id)
    intended = recipe_layer_count(root_materialization.materialization_recipe)
    if intended is None:
        # An ordered root slab: pymatgen sized it, no crystallographic layer
        # count was ever declared. Say so; invent nothing.
        return ParentLayerMembership(
            layers=None,
            status=NO_EXPLICIT_COUNT,
            root_materialization_node_id=root_materialization.node_id,
            intended_layer_count=None,
        )

    root_relax = chain[0]
    _pristine_id, pristine = _labelled(
        results_root=results_root,
        producer=root_materialization,
        consumer_hypothesis_key=root_relax.hypothesis_key,
    )
    try:
        layers = [
            list(layer)
            for layer in resolve_layers(pristine, surface_config, n_expected=intended)
        ]
    except LayerDetectionError as exc:
        raise LayerLineageUnavailable(
            f"the pristine root slab of {root_relax.hypothesis_key!r} does not "
            f"resolve into its declared {intended} crystallographic layers: {exc}"
        ) from exc

    previous_start = pristine
    for position, relax in enumerate(chain):
        final_id, final = _labelled(
            results_root=results_root,
            producer=relax,
            consumer_hypothesis_key=relax.hypothesis_key,
        )
        mismatch = relaxation_preserves_atom_identity(previous_start, final)
        if mismatch is not None:
            raise LayerLineageUnavailable(
                f"{relax.node_kind} {relax.hypothesis_key!r} does not correspond "
                f"to its own input structure ({mismatch}); refusing to carry "
                "layer membership across it"
            )
        if position + 1 < len(chain):
            child = chain[position + 1]
            child_materialization = _materialization_of(child, nodes_by_id)
            if child_materialization is None:  # pragma: no cover - walk built it
                raise LayerLineageUnavailable(
                    f"{child.hypothesis_key!r} lost its materialization"
                )
            _child_id, child_start = _labelled(
                results_root=results_root,
                producer=child_materialization,
                consumer_hypothesis_key=child.hypothesis_key,
            )
            mapping = verified_metal_index_map(final, child_start)
            if mapping is None:
                raise LayerLineageUnavailable(
                    f"the metal atoms of {child.hypothesis_key!r} cannot be "
                    "matched one-for-one to its relaxed parent's; refusing to "
                    "guess which atom became which"
                )
            layers = [
                [
                    mapped
                    for mapped in (mapping.get(i) for i in layer)
                    if mapped is not None
                ]
                for layer in layers
            ]
            if any(not layer for layer in layers):
                raise LayerLineageUnavailable(
                    f"a crystallographic layer vanished entirely between "
                    f"{relax.hypothesis_key!r} and {child.hypothesis_key!r}"
                )
            previous_start = child_start
            continue

        if final_id != parent_structure_id:
            raise LayerLineageUnavailable(
                f"the traced parent structure {final_id} is not the structure "
                f"this materialization consumed ({parent_structure_id})"
            )
        _check_partitions_metals(layers, final)

    return ParentLayerMembership(
        layers=layers,
        status=TRACKED,
        root_materialization_node_id=root_materialization.node_id,
        intended_layer_count=intended,
    )


def _check_partitions_metals(layers: list[list[int]], atoms: Atoms) -> None:
    """The tracked layers must be exactly this structure's metal atoms."""
    tracked = sorted(index for layer in layers for index in layer)
    if tracked != metal_indices(atoms):
        raise LayerLineageUnavailable(
            "the tracked crystallographic layers do not partition the relaxed "
            f"parent's metal atoms ({len(tracked)} tracked vs "
            f"{len(metal_indices(atoms))} metal atoms)"
        )
