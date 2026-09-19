"""Which structure a campaign node consumed, and which one it produced.

A materialization node can emit SEVERAL labelled members at once -- a dry
Volmer initial/final pair, a solvated clean/initial/final set, a solvent
pack. Every consumer of those structures must therefore select its own
member BY LABEL and never by position: `produced_structure_ids[0]` is only
correct when the producer emitted exactly one structure.

`runner.resolve_node_input` (execution) and `extract._Index.start_atoms`
(Stage-F extraction) both implement that rule. This module states it once,
as a reusable, testable contract, for anything downstream that has to
re-derive the same correspondence -- notably the post-UMA geometry
analysis. It is pure bookkeeping: it reads JSON off disk, never a model,
never a GPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms

from presage.campaign.status import NodeResult
from presage.ensemble.surface.layers import metal_indices
from presage.structures.model import PortableStructure, portable_to_ase

STRUCTURES_DIRNAME = "structures"


class StructureUnavailable(RuntimeError):
    """A required structure file is absent or is not a valid structure."""


class AmbiguousStructureSelection(RuntimeError):
    """A multi-member producer offers no label for this consumer.

    Raised instead of silently returning the first member: picking the
    wrong half of a Volmer pair would quietly compare a relaxed final
    state against the WRONG starting geometry.
    """


def own_hypothesis_key(hypothesis_key: str) -> str:
    """The hypothesis a node belongs to, without its trailing role.

    `.../volmer:volmer_initial#pair1/relax` -> `.../volmer:volmer_initial#pair1`
    Materialization labels are keyed by this, so a node and the member
    materialized for it agree on one string.
    """
    return hypothesis_key.rsplit("/", 1)[0]


def structure_labels(result: NodeResult) -> dict[str, str]:
    """`hypothesis key -> structure id` as recorded by the producer."""
    if not result.diagnostics_json:
        return {}
    payload = json.loads(result.diagnostics_json)
    labels = payload.get("structure_labels") or {}
    return {str(key): str(value) for key, value in labels.items()}


def structure_path(results_root: Path, node_id: str, structure_id: str) -> Path:
    node_dir = results_root / "nodes" / node_id
    return node_dir / STRUCTURES_DIRNAME / f"{structure_id}.json"


def read_structure(results_root: Path, node_id: str, structure_id: str) -> Atoms:
    """Load one produced structure, validating its own structure ID.

    `PortableStructure` recomputes and checks `structure_id` on
    validation, so a corrupted or tampered file raises here rather than
    becoming a silently wrong geometry measurement.
    """
    path = structure_path(results_root, node_id, structure_id)
    if not path.is_file():
        raise StructureUnavailable(
            f"structure {structure_id} of node {node_id} is not on disk at "
            f"{path.name}"
        )
    try:
        portable = PortableStructure.model_validate_json(path.read_text())
    except Exception as exc:  # noqa: BLE001 - any parse/validation failure
        raise StructureUnavailable(
            f"structure {structure_id} of node {node_id} is not a valid "
            f"PortableStructure: {type(exc).__name__}: {exc}"
        ) from exc
    return portable_to_ase(portable)


@dataclass(frozen=True)
class StructureSelection:
    """One resolved producer/structure pair, and how it was resolved."""

    producer_node_id: str
    structure_id: str
    selection_rule: str  # "hypothesis_key_label" | "sole_produced_structure"


def select_labelled_structure(
    *,
    producer_node_id: str,
    producer: NodeResult,
    consumer_hypothesis_key: str,
) -> StructureSelection | None:
    """The structure `producer` produced FOR `consumer_hypothesis_key`.

    Returns `None` when this producer supplied nothing at all. Raises
    `AmbiguousStructureSelection` when it produced several members and
    none of them is labelled for this consumer -- the one case where
    guessing would be actively wrong.
    """
    if producer.state != "success" or not producer.produced_structure_ids:
        return None
    wanted = own_hypothesis_key(consumer_hypothesis_key)
    labelled = structure_labels(producer).get(wanted)
    if labelled is not None:
        return StructureSelection(
            producer_node_id=producer_node_id,
            structure_id=labelled,
            selection_rule="hypothesis_key_label",
        )
    if len(producer.produced_structure_ids) == 1:
        return StructureSelection(
            producer_node_id=producer_node_id,
            structure_id=producer.produced_structure_ids[0],
            selection_rule="sole_produced_structure",
        )
    raise AmbiguousStructureSelection(
        f"node {producer_node_id} produced "
        f"{len(producer.produced_structure_ids)} labelled members and none "
        f"of them is labelled {wanted!r}; refusing to guess which member "
        f"{consumer_hypothesis_key!r} was built from"
    )


# --- Atom correspondence across the surface ancestry ------------------------

# Derived materialization copies the relaxed parent's coordinates verbatim,
# so a surviving metal atom must reappear at exactly the same place. The
# tolerance is a float-comparison margin around the 1e-8 A structure-identity
# rounding quantum, not a physical distance.
METAL_POSITION_MATCH_TOL_A = 1e-6


def relaxation_preserves_atom_identity(before: Atoms, after: Atoms) -> str | None:
    """Do a relaxation's input and output describe the same atoms, in order?

    A relaxation moves atoms; it never adds, removes, reorders or transmutes
    them. Returns `None` when that holds, or a short reason when it does
    not. The CELL is deliberately not compared: a cell relaxation would
    still preserve atom identity by index, which is the only thing layer
    membership is carried on.
    """
    if len(before) != len(after):
        return f"atom count changed {len(before)} -> {len(after)}"
    if not np.array_equal(before.get_atomic_numbers(), after.get_atomic_numbers()):
        return "species order changed"
    if not np.array_equal(before.get_pbc(), after.get_pbc()):
        return "periodicity changed"
    return None


def verified_metal_index_map(
    parent_relaxed: Atoms, child_start: Atoms
) -> dict[int, int | None] | None:
    """`parent metal index -> child metal index`, PROVEN by position.

    Every derived materialization builds on a copy of the relaxed parent:
    segregation swaps chemical symbols, a vacancy deletes exactly one metal
    atom, and adsorbate/oxygen/water states append non-metals. In each case
    the surviving metal COORDINATES are carried over untouched, so the
    correspondence can be established by matching positions in order rather
    than by trusting an undocumented ordering convention. A removed atom
    maps to `None`.

    Returns `None` when the match cannot be made -- an unexpected reordering,
    more than one deletion, or a moved metal. The caller must then refuse to
    carry layer membership across, never map the wrong atoms.
    """
    parent_metals = metal_indices(parent_relaxed)
    child_metals = metal_indices(child_start)
    parent_positions = parent_relaxed.get_positions()
    child_positions = child_start.get_positions()
    removed_budget = len(parent_metals) - len(child_metals)
    if removed_budget not in (0, 1):
        return None

    mapping: dict[int, int | None] = {}
    cursor = 0
    for parent_index in parent_metals:
        matched = cursor < len(child_metals) and bool(
            np.allclose(
                parent_positions[parent_index],
                child_positions[child_metals[cursor]],
                atol=METAL_POSITION_MATCH_TOL_A,
                rtol=0.0,
            )
        )
        if matched:
            mapping[parent_index] = child_metals[cursor]
            cursor += 1
        elif removed_budget:
            mapping[parent_index] = None
            removed_budget -= 1
        else:
            return None
    if cursor != len(child_metals) or removed_budget:
        return None
    return mapping
