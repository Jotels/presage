"""Executing a v3 ordering-landscape materialization node.

`presage.campaign.produce` already knows how to rebuild every v1/v2 PR4
hypothesis on relaxed production geometry -- root slabs, segregation,
vacancies, adsorbates, oxygen coverage, dry Volmer pairs, explicit water.
v3 REUSES all of that unchanged and adds exactly the six recipe kinds the
v3 planner invented:

    sqs_cell                           a new-composition SQS bulk cell
    bulk_distortion                    one frozen distortion mode of one
    ordering_swap                      one recorded Ni<->Mo exchange
    ordering_double_swap               two recorded, disjoint exchanges
    vacancy_migration_pair             both atom-preserving endpoints
    oxygen_conditioned_migration_pair  the same, under a shared O layer

FAIL CLOSED, NEVER SUBSTITUTE. Every recipe records the exact indices,
amplitudes and seeds the planner froze. This module re-verifies them
against the structure it actually has in hand -- the species at each
recorded index, the distortion amplitude against the inherited bulk
config, the SQS parameters against that same config -- and raises
`MaterializationBlocked` with a scientific reason rather than emitting a
DIFFERENT structure under the frozen hypothesis key. A blocked node is a
visible hole in the landscape; a substituted one is a false result.

CPU-side only: no model, no GPU, no energy, no outcome file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase import Atoms
from ase.constraints import FixCartesian

from presage.campaign import produce
from presage.campaign.materialize import (
    MaterializationBlocked,
    parent_surface_layers,
)
from presage.campaign.nodes import WorkflowNodeSpec
from presage.ensemble.composition import canonical_x, derive_seed
from presage.ensemble.surface import adsorbates as ads
from presage.ensemble.surface.layers import (
    fixed_indices_of,
    metal_indices,
    top_layer_indices,
)
from presage.ensemble.surface.sites import enumerate_site_candidates
from presage.ordering.geometry import pair_distance
from presage.ordering.migration import (
    MIGRATION_ROLES,
    MigrationConstructionError,
    MigrationEvent,
    build_migration_endpoints,
)
from presage.ordering.swaps import SwapConstructionError, apply_swap_events

if TYPE_CHECKING:  # pragma: no cover - typing only
    from presage.ensemble.records import LatticeFamily

# The recipe kinds the v3 planner invented. Everything else in a v3 plan is
# a frozen v1/v2 kind and is delegated, unchanged, to the proven production
# materializer -- which is what makes a v3 node on a reused v2 parent hash
# to, and rebuild as, the identical calculation.
V3_RECIPE_KINDS: frozenset[str] = frozenset(
    {
        "sqs_cell",
        "bulk_distortion",
        "ordering_swap",
        "ordering_double_swap",
        "vacancy_migration_pair",
        "oxygen_conditioned_migration_pair",
        "rumpling_amplitude_reference",
    }
)

# Joint groups: one materialization, several labelled members.
_JOINT_V3_KINDS: frozenset[str] = frozenset(
    {"vacancy_migration_pair", "oxygen_conditioned_migration_pair"}
)

# Frozen v1/v2 joint kinds whose members carry a Volmer reactive triad.
_VOLMER_JOINT_KINDS: frozenset[str] = frozenset(
    {"dry_volmer_pair", "explicit_water_pack"}
)

# THE REACTIVE-TRIAD ORDERING CONTRACT, which is a property of the frozen
# construction and not of any relaxed geometry.
#
#   initial = water_positions(...)            -> [O, H, H]
#   final   = hydroxyl_positions(...) + [H]   -> [O, H(hydroxyl), H*]
#
# and both are APPENDED LAST to the shared slab
# (`presage.ensemble.surface.adsorbates.volmer_placements`, and
# `water.assemble_solvated`, which appends the reactive placements after
# every spectator molecule). `campaign.materialize._assert_pair_integrity`
# re-checks at materialization time that the two members of a pair differ
# ONLY in those last three atoms.
#
# So the triad offsets below are an ATOM IDENTITY fixed at construction:
# offset 2 is the hydrogen that ends up as H* in the final member and is
# the same water hydrogen in the initial member. Deciding which H is
# "transferring" from a relaxed O-H distance would let relaxation change
# the answer, and is never done.
TRIAD_SIZE = 3
TRIAD_ROLE_OFFSETS: dict[str, int] = {
    "reactive_oxygen": 0,
    "hydroxyl_hydrogen": 1,
    "transferring_hydrogen": 2,
}
TRIAD_IDENTITY_RULE = (
    "frozen_joint_construction_order, ROLE-GATED: only a reactive Volmer "
    "member carries a triad, and its atoms are the last three, ordered "
    "(reactive O, hydroxyl/non-transferring H, transferring H); never "
    "re-derived from a relaxed O-H distance and never read off a member "
    "whose role is not a reaction endpoint"
)

# ONLY THESE ROLES CARRY A REACTIVE TRIAD.
#
# The append-last ordering identifies the REACTIVE placements, and only a
# member that HAS reactive placements has any. A `solvated_clean` state has
# none: `water.assemble_solvated` is called for it with
# `reactive_placements=None`, so its last three atoms are an ordinary
# SPECTATOR water molecule -- which is also (O, H, H) and would otherwise
# be mistaken for a reaction triad. Gating on the recipe's own member role
# is what stops a spectator water being reported as a transferring
# hydrogen.
REACTIVE_VOLMER_ROLES: frozenset[str] = frozenset(
    {
        "volmer_initial",
        "volmer_final",
        "solvated_volmer_initial",
        "solvated_volmer_final",
    }
)

# Recorded verbatim for a member whose role carries no reaction.
NO_TRIAD_REASON = (
    "this member's role is not a Volmer reaction endpoint, so it carries no "
    "reactive triad; its trailing (O, H, H) atoms are spectator water"
)


class TriadContractError(RuntimeError):
    """The produced structure does not honour the triad ordering contract."""


def reactive_triad_roles(atoms: Atoms) -> dict[str, int]:
    """`role -> atom index` for one Volmer member, by CONSTRUCTION ORDER.

    Verified, not assumed: the last three atoms must be exactly
    (O, H, H) in that order. A structure that does not satisfy the frozen
    contract raises rather than having a triad guessed for it.
    """
    if len(atoms) < TRIAD_SIZE:
        raise TriadContractError(
            f"a Volmer member needs at least {TRIAD_SIZE} atoms; found {len(atoms)}"
        )
    base = len(atoms) - TRIAD_SIZE
    symbols = atoms.get_chemical_symbols()[base:]
    if symbols != ["O", "H", "H"]:
        raise TriadContractError(
            f"the last three atoms are {symbols}, not the (O, H, H) reactive "
            "triad the frozen joint construction appends; refusing to infer "
            "which hydrogen transfers"
        )
    return {role: base + offset for role, offset in TRIAD_ROLE_OFFSETS.items()}


def member_roles(recipe: dict[str, Any]) -> dict[str, str]:
    """`member hypothesis key -> the role the FROZEN RECIPE gives it`.

    A dry-Volmer member names its role in `role`; an explicit-water member
    names it in `solvent_state`. Both are read here so the triad gate below
    is driven by the plan, not by what a structure happens to end with.
    """
    mapping: dict[str, str] = {}
    for member in recipe.get("members", []) or []:
        role = str(member.get("role") or member.get("solvent_state") or "")
        if role:
            mapping[str(member["hypothesis_key"])] = role
    return mapping


def volmer_triad_diagnostics(
    produced: dict[str, Atoms], *, roles_by_key: dict[str, str]
) -> dict[str, Any]:
    """Record the triad atom identity of every REACTIVE member of a group.

    This is the SINGLE SOURCE OF TRUTH the descriptor extractor reads. It
    is written once, here, where the structures are built in their frozen
    construction order -- not recovered later from relaxed coordinates.

    ROLE-GATED. Only `REACTIVE_VOLMER_ROLES` can carry a triad. A
    `solvated_clean` state ends in a spectator water molecule whose atoms
    are also (O, H, H); recording those as a reactive oxygen and a
    transferring hydrogen would attribute a reaction coordinate to a
    bystander. Such members are recorded EXPLICITLY as having no triad, so
    a later `unavailable` row is traceable rather than a silent gap.
    """
    roles: dict[str, Any] = {}
    absent: dict[str, str] = {}
    for hypothesis_key, atoms in sorted(produced.items()):
        member_role = roles_by_key.get(hypothesis_key)
        if member_role is None:
            absent[hypothesis_key] = (
                "the frozen recipe gives this member no role, so whether it "
                "carries a reactive triad cannot be established"
            )
            continue
        if member_role not in REACTIVE_VOLMER_ROLES:
            absent[hypothesis_key] = f"role {member_role!r}: {NO_TRIAD_REASON}"
            continue
        try:
            roles[hypothesis_key] = reactive_triad_roles(atoms)
        except TriadContractError as exc:
            absent[hypothesis_key] = str(exc)
    payload: dict[str, Any] = {
        "reactive_triad_identity_rule": TRIAD_IDENTITY_RULE,
        "reactive_triad_reactive_roles": sorted(REACTIVE_VOLMER_ROLES),
        "reactive_triad_roles": roles,
        "reactive_triad_member_roles": dict(sorted(roles_by_key.items())),
    }
    if absent:
        payload["reactive_triad_absent"] = absent
    if len(roles) >= 2:
        # Every member of one pair must name the SAME transferring atom, or
        # a final-minus-initial delta would compare two different atoms.
        transferring = {v["transferring_hydrogen"] for v in roles.values()}
        if len(transferring) != 1:
            raise MaterializationBlocked(
                "the members of this reaction pair do not share one "
                f"transferring-hydrogen atom index (found {sorted(transferring)}); "
                "a paired geometry difference would compare different atoms"
            )
        payload["shared_transferring_hydrogen"] = transferring.pop()
    return payload


# Amplitude fields each distortion mode must agree with the frozen bulk
# ensemble config on, and how to read the config's own value.
_DISTORTION_FIELDS: dict[str, tuple[str, ...]] = {
    "volume_compressed": ("volume_scale",),
    "volume_expanded": ("volume_scale",),
    "rattled": ("rattle_sigma_A",),
    "strained_rattled": ("strain_matrix", "rattle_sigma_A"),
}


@dataclass(frozen=True)
class RecordedSwap:
    """One swap exactly as the frozen recipe recorded it.

    Deliberately NOT a `SwapEvent`: a `SwapEvent` also carries the
    structural signature that drove energy-blind representative SELECTION,
    and selection happened at planning time. Re-deriving a signature on the
    relaxed parent would attach provenance the recipe never claimed. This
    satisfies `presage.ordering.swaps.SwapApplication`, which is all
    applying a swap needs.
    """

    swap_class: str
    ni_index: int
    mo_index: int

    @property
    def atoms(self) -> tuple[int, int]:
        return (self.ni_index, self.mo_index)


def is_v3_recipe(recipe: dict[str, Any] | None) -> bool:
    return bool(recipe) and str((recipe or {}).get("kind")) in V3_RECIPE_KINDS


# --- Entry point -----------------------------------------------------------


def materialize_v3_node(
    *,
    node: WorkflowNodeSpec,
    results_root: Path,
    config: Any,
    surface_config: Any,
    bulk_config: Any,
    read_structure: Any,
    plan_nodes: dict[str, WorkflowNodeSpec] | None = None,
) -> tuple[dict[str, Atoms], dict[str, Any]]:
    """Produce the structures for one v3 materialization node.

    Returns `(hypothesis key -> atoms, diagnostics)`, the same contract
    `presage.campaign.produce.materialize_node` honours, so the worker's
    label bookkeeping and every downstream `resolve_node_input` are
    unchanged. Recipe kinds v3 did not invent are delegated to that proven
    materializer rather than reimplemented here.
    """
    recipe = node.materialization_recipe
    if recipe is None:
        raise MaterializationBlocked(
            f"{node.node_kind} carries no materialization recipe"
        )
    kind = str(recipe["kind"])
    if kind not in V3_RECIPE_KINDS:
        produced, inherited = produce.materialize_node(
            node=node,
            results_root=results_root,
            config=config,
            surface_config=surface_config,
            read_structure=read_structure,
            plan_nodes=plan_nodes,
        )
        if kind in _VOLMER_JOINT_KINDS:
            # The frozen materializer builds the reactive triad; v3 records
            # WHICH ATOMS it is, here, while the construction order is still
            # the only thing that defines it. The recipe's own member roles
            # decide which members have one at all.
            inherited = {
                **inherited,
                **volmer_triad_diagnostics(produced, roles_by_key=member_roles(recipe)),
            }
        return produced, inherited

    own_key = node.hypothesis_key.rsplit("/", 1)[0]
    diagnostics: dict[str, Any] = {"recipe_kind": kind, "materializer": "ordering_v3"}

    if kind == "sqs_cell":
        atoms = _materialize_sqs_cell(recipe, bulk_config, diagnostics)
        return {own_key: atoms}, diagnostics

    if kind == "bulk_distortion":
        atoms = _materialize_bulk_distortion(
            node=node,
            recipe=recipe,
            results_root=results_root,
            bulk_config=bulk_config,
            read_structure=read_structure,
            diagnostics=diagnostics,
        )
        return {own_key: atoms}, diagnostics

    # Everything below rebuilds on a RELAXED production parent surface.
    parent, parent_structure_id, parent_node_id = produce.find_parent_surface(
        node, results_root, read_structure
    )
    diagnostics["relaxed_parent_structure_id"] = parent_structure_id
    fixed = fixed_indices_of(parent)
    diagnostics["n_fixed_substrate_atoms"] = len(fixed)

    if kind in ("ordering_swap", "ordering_double_swap"):
        atoms = _materialize_swaps(recipe, parent, fixed, diagnostics)
        return {own_key: atoms}, diagnostics

    if kind == "rumpling_amplitude_reference":
        if surface_config is None:
            raise MaterializationBlocked(
                "a rumpling-amplitude reference needs the inherited surface "
                "config to recover the frozen crystallographic top layer"
            )
        membership = produce.parent_layer_membership(
            node=node,
            parent_node_id=parent_node_id,
            parent_structure_id=parent_structure_id,
            plan_nodes=plan_nodes,
            results_root=results_root,
            surface_config=surface_config,
            layer_semantics=produce.ROOT_TRACKED,
        )
        diagnostics.update(membership.diagnostics())
        layers = parent_surface_layers(
            parent,
            surface_config,
            layers=membership.layers,
            n_layers=None,
        )
        top = top_layer_indices(layers)
        if not top:
            raise MaterializationBlocked(
                "the tracked parent has no top-layer metal atoms"
            )

        amplitude = float(recipe["rumpling_amplitude"])
        if not 0.0 <= amplitude <= 1.0:
            raise MaterializationBlocked(
                f"rumpling_amplitude must lie in [0,1], got {amplitude}"
            )

        atoms = parent.copy()
        z = atoms.positions[top, 2].copy()
        z_mean = float(np.mean(z))
        initial_std = float(np.std(z))
        atoms.positions[top, 2] = z_mean + amplitude * (z - z_mean)

        inherited_constraints = [
            constraint.copy() if hasattr(constraint, "copy") else constraint
            for constraint in atoms.constraints
        ]
        # Freeze only the out-of-plane coordinate of the tracked top metal
        # layer.  x/y motion, every mobile subsurface atom and every
        # adsorbate/solvent atom remain free.
        inherited_constraints.append(
            FixCartesian(top, mask=(False, False, True))
        )
        atoms.set_constraint(inherited_constraints)

        diagnostics.update(
            {
                "rumpling_reference": True,
                "rumpling_amplitude": amplitude,
                "top_layer_indices": list(map(int, top)),
                "top_layer_mean_z_A": z_mean,
                "source_top_layer_rumpling_std_A": initial_std,
                "imposed_top_layer_rumpling_std_A": float(
                    np.std(atoms.positions[top, 2])
                ),
                "top_z_fixed_only": True,
            }
        )
        return {own_key: atoms}, diagnostics

    if kind == "vacancy_migration_pair":
        produced = _materialize_migration_pair(
            recipe=recipe, parent=parent, fixed=fixed, diagnostics=diagnostics
        )
        return produced, diagnostics

    produced = _materialize_oxygen_conditioned_migration_pair(
        node=node,
        recipe=recipe,
        parent=parent,
        parent_structure_id=parent_structure_id,
        parent_node_id=parent_node_id,
        fixed=fixed,
        results_root=results_root,
        surface_config=surface_config,
        plan_nodes=plan_nodes,
        diagnostics=diagnostics,
    )
    return produced, diagnostics


# --- Bulk: new SQS cells and their distortions ------------------------------


def _materialize_sqs_cell(
    recipe: dict[str, Any], bulk_config: Any, diagnostics: dict[str, Any]
) -> Atoms:
    """Regenerate one frozen v3 SQS cell.

    The recipe mirrors `presage.ensemble.sqs.generate_one_sqs` field for
    field, including its SHA256 seed rule, so the generator reproduces
    exactly the cell the planner described. Every mirrored field is checked
    against the inherited bulk config FIRST: a config drift that would
    silently change the cell is a blocked node, not a different structure.
    """
    from presage.ensemble.sqs import generate_one_sqs

    if bulk_config is None:
        raise MaterializationBlocked(
            "an SQS cell cannot be regenerated without the inherited bulk "
            "ensemble config the recipe was frozen against"
        )
    sqs = bulk_config.sqs
    expected = {
        "n_atoms": int(sqs.n_atoms),
        "pair_cutoff_A": float(sqs.pair_cutoff_A),
        "triplet_cutoff_A": float(sqs.triplet_cutoff_A),
        "n_steps": int(sqs.n_steps),
        "include_smaller_cells": bool(sqs.include_smaller_cells),
        "project_seed": int(bulk_config.project_seed),
    }
    _require_recipe_agrees(recipe, expected, "the inherited bulk ensemble config")

    lattice = str(recipe["lattice"])
    if lattice not in ("fcc", "bcc"):
        raise MaterializationBlocked(
            f"unknown SQS lattice family {lattice!r}; refusing to substitute"
        )
    family = cast("LatticeFamily", lattice)
    x_Mo = canonical_x(float(recipe["x_Mo"]))
    replicate = int(recipe["replicate"])
    try:
        generated = generate_one_sqs(
            x_Mo=x_Mo, lattice=family, replicate=replicate, config=bulk_config
        )
    except Exception as exc:  # noqa: BLE001 - reported as a blocked hypothesis
        raise MaterializationBlocked(
            f"the frozen SQS cell (lattice={lattice}, x_Mo={x_Mo}, "
            f"replicate={replicate}) could not be regenerated: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    atoms: Atoms = generated.atoms
    _require_composition(atoms, x_Mo, f"regenerated SQS cell x_Mo={x_Mo}")
    diagnostics.update(
        {
            "sqs_lattice": lattice,
            "sqs_x_Mo": x_Mo,
            "sqs_replicate": replicate,
            "sqs_seed": None if generated.seed is None else int(generated.seed),
            "n_atoms": len(atoms),
        }
    )
    return atoms


def _materialize_bulk_distortion(
    *,
    node: WorkflowNodeSpec,
    recipe: dict[str, Any],
    results_root: Path,
    bulk_config: Any,
    read_structure: Any,
    diagnostics: dict[str, Any],
) -> Atoms:
    """Apply one frozen distortion mode to the GENERATED (unrelaxed) parent.

    `apply_to: generated_unrelaxed_sqs_parent` is load-bearing: distorting
    the RELAXED cell instead would make the recoverability descriptor a
    different quantity. The seed is re-derived from the parent's actual
    structure ID, so the rattle is the one the frozen rule names.
    """
    if bulk_config is None:
        raise MaterializationBlocked(
            "a bulk distortion cannot be rebuilt without the inherited bulk "
            "ensemble config that fixes its amplitude"
        )
    from presage.ensemble.distortions import DISTORTION_SUBTYPES, distort
    from presage.ordering.keys import distortion_amplitude_payload

    mode = str(recipe["distortion"])
    if mode not in DISTORTION_SUBTYPES:
        raise MaterializationBlocked(
            f"unknown distortion mode {mode!r}; refusing to substitute another"
        )
    applied_to = str(recipe.get("apply_to", ""))
    if applied_to != "generated_unrelaxed_sqs_parent":
        raise MaterializationBlocked(
            f"distortion recipe applies to {applied_to!r}, which this "
            "executor does not implement; distorting anything other than the "
            "generated unrelaxed parent changes what the penalty measures"
        )
    amplitudes = distortion_amplitude_payload(mode=mode, bulk_config=bulk_config)
    _require_recipe_agrees(
        recipe,
        {field: amplitudes[field] for field in _DISTORTION_FIELDS[mode]},
        f"the inherited bulk ensemble config for distortion mode {mode!r}",
    )

    parent, parent_structure_id, _node_id = produce.find_parent_surface(
        node, results_root, read_structure
    )
    seed = derive_seed(
        int(bulk_config.project_seed), "distortion", mode, parent_structure_id
    )
    try:
        atoms: Atoms = distort(parent, mode, bulk_config, seed)
    except Exception as exc:  # noqa: BLE001 - reported as a blocked hypothesis
        raise MaterializationBlocked(
            f"distortion mode {mode!r} could not be applied to the generated "
            f"SQS parent {parent_structure_id}: {type(exc).__name__}: {exc}"
        ) from exc
    if recipe.get("preserve_composition", True) and sorted(
        atoms.get_chemical_symbols()
    ) != sorted(parent.get_chemical_symbols()):
        raise MaterializationBlocked(
            f"distortion mode {mode!r} changed the cell's composition"
        )
    diagnostics.update(
        {
            "distortion_mode": mode,
            "distortion_seed": int(seed),
            "generated_parent_structure_id": parent_structure_id,
            "applied_to": applied_to,
        }
    )
    return atoms


# --- Surface: recorded chemical-ordering swaps ------------------------------


def _materialize_swaps(
    recipe: dict[str, Any],
    parent: Atoms,
    fixed: list[int],
    diagnostics: dict[str, Any],
) -> Atoms:
    """Replay the recorded Ni<->Mo exchanges on the relaxed parent.

    `apply_swap_events` is the frozen, fail-closed applier: it refuses a
    swap whose recorded indices no longer hold (Ni, Mo), a pair of events
    that share an atom, any index inside the frozen substrate, and any
    change to the total composition. None of those are downgraded here.
    """
    recorded = recipe.get("swaps") or []
    if not recorded:
        raise MaterializationBlocked(
            "an ordering-swap recipe recorded no swaps; a state identical to "
            "its own parent is not the hypothesis this node names"
        )
    swap_class = str(recipe.get("swap_class", ""))
    classes = [str(c) for c in (recipe.get("classes") or [])]
    events = [
        RecordedSwap(
            swap_class=(
                classes[index]
                if index < len(classes)
                else (swap_class or f"component{index}")
            ),
            ni_index=int(entry["ni_index"]),
            mo_index=int(entry["mo_index"]),
        )
        for index, entry in enumerate(recorded)
    ]
    n_metals = len(metal_indices(parent))
    for event in events:
        for index in event.atoms:
            if not 0 <= index < len(parent):
                raise MaterializationBlocked(
                    f"swap index {index} is outside the relaxed parent "
                    f"({len(parent)} atoms); the recorded parent is not this one"
                )
    try:
        atoms = apply_swap_events(parent, events, fixed_indices=fixed)
    except SwapConstructionError as exc:
        raise MaterializationBlocked(
            f"the recorded ordering swap cannot be replayed on the relaxed "
            f"production parent: {exc}"
        ) from exc
    if len(metal_indices(atoms)) != n_metals:
        raise MaterializationBlocked(  # pragma: no cover - defensive
            "an ordering swap changed the number of metal atoms"
        )
    diagnostics.update(
        {
            "swap_indices": [list(e.atoms) for e in events],
            "swap_classes": [e.swap_class for e in events],
            "n_swaps": len(events),
            "composition_preserved": True,
        }
    )
    if "component_hypothesis_keys" in recipe:
        diagnostics["component_hypothesis_keys"] = list(
            recipe["component_hypothesis_keys"]
        )
    return atoms


# --- Surface: atom-preserving migration endpoint pairs ----------------------


def _migration_event(member: dict[str, Any], parent: Atoms) -> MigrationEvent:
    """The recorded event, with the hop distance measured on THIS parent."""
    vacancy = int(member["vacancy_parent_index"])
    migrating = int(member["migrating_parent_index"])
    for index, label in ((vacancy, "vacancy"), (migrating, "migrating")):
        if not 0 <= index < len(parent):
            raise MaterializationBlocked(
                f"the recorded {label} index {index} is outside the relaxed "
                f"parent ({len(parent)} atoms)"
            )
    return MigrationEvent(
        mechanism=str(member["mechanism"]),
        migrating_species=str(member["migrating_species"]),
        vacancy_species=str(member["vacancy_species"]),
        vacancy_index=vacancy,
        migrating_index=migrating,
        hop_distance_A=pair_distance(parent, vacancy, migrating),
    )


def _one_recorded_event(recipe: dict[str, Any], parent: Atoms) -> MigrationEvent:
    """The single event both members of a pair must describe."""
    members = recipe.get("members") or []
    if len(members) != 2:
        raise MaterializationBlocked(
            f"a migration pair must record exactly two endpoints; found {len(members)}"
        )
    roles = [str(m.get("role", "")) for m in members]
    if sorted(roles) != sorted(MIGRATION_ROLES):
        raise MaterializationBlocked(
            f"a migration pair must record roles {sorted(MIGRATION_ROLES)}; "
            f"found {sorted(roles)}"
        )
    events = {_migration_event(member, parent) for member in members}
    if len(events) != 1:
        raise MaterializationBlocked(
            "the two endpoints of one migration pair describe different "
            "events; one materialization cannot stand for two hops"
        )
    return events.pop()


def _labelled_endpoints(
    recipe: dict[str, Any], initial: Atoms, final: Atoms
) -> dict[str, Atoms]:
    by_role = {"migration_initial": initial, "migration_final": final}
    produced: dict[str, Atoms] = {}
    for member in recipe["members"]:
        produced[str(member["hypothesis_key"])] = by_role[str(member["role"])]
    return produced


def _endpoint_diagnostics(
    event: MigrationEvent, initial: Atoms, final: Atoms
) -> dict[str, Any]:
    moved = np.flatnonzero(
        np.linalg.norm(initial.get_positions() - final.get_positions(), axis=1) > 1e-9
    )
    return {
        "migration_mechanism": event.mechanism,
        "migrating_species": event.migrating_species,
        "vacancy_species": event.vacancy_species,
        "vacancy_parent_index": event.vacancy_index,
        "migrating_parent_index": event.migrating_index,
        "hop_distance_A": round(float(event.hop_distance_A), 6),
        "n_atoms_moved_between_endpoints": int(len(moved)),
        "endpoints_share_atom_ordering": True,
        "endpoints_share_cell": True,
    }


def _materialize_migration_pair(
    *,
    recipe: dict[str, Any],
    parent: Atoms,
    fixed: list[int],
    diagnostics: dict[str, Any],
) -> dict[str, Atoms]:
    """Both endpoints of one clean vacancy-mediated hop, from ONE build.

    `build_migration_endpoints` is the frozen constructor and enforces
    every identity invariant the downstream NEB gate will re-check: same
    atom list, same cell, same fixed set, exactly one atom displaced.
    """
    event = _one_recorded_event(recipe, parent)
    try:
        initial, final = build_migration_endpoints(parent, event, fixed_indices=fixed)
    except MigrationConstructionError as exc:
        raise MaterializationBlocked(
            f"the recorded migration event cannot be rebuilt on the relaxed "
            f"production parent: {exc}"
        ) from exc
    diagnostics.update(_endpoint_diagnostics(event, initial, final))
    diagnostics["jointly_materialized"] = sorted(
        str(m["hypothesis_key"]) for m in recipe["members"]
    )
    return _labelled_endpoints(recipe, initial, final)


def _materialize_oxygen_conditioned_migration_pair(
    *,
    node: WorkflowNodeSpec,
    recipe: dict[str, Any],
    parent: Atoms,
    parent_structure_id: str,
    parent_node_id: str,
    fixed: list[int],
    results_root: Path,
    surface_config: Any,
    plan_nodes: dict[str, WorkflowNodeSpec] | None,
    diagnostics: dict[str, Any],
) -> dict[str, Atoms]:
    """The same hop, under ONE oxygen layer shared by both endpoints.

    Order is load-bearing and is exactly what the recipe declares: the
    oxygen is placed ONCE on the relaxed parent, BEFORE the vacancy is
    formed, with every site coordinating the vacancy or the migrating atom
    excluded. An adsorbate sitting on the hop itself would turn the barrier
    into a different reaction coordinate; oxygen shared between the
    endpoints keeps the single migrating atom the only difference between
    them. Metal atoms are never moved in response to oxygen.
    """
    if surface_config is None:
        raise MaterializationBlocked(
            "an oxygen-conditioned migration pair needs the PR4 surface "
            "ensemble config to place its oxygen layer"
        )
    event = _one_recorded_event(recipe, parent)
    membership = produce.parent_layer_membership(
        node=node,
        parent_node_id=parent_node_id,
        parent_structure_id=parent_structure_id,
        plan_nodes=plan_nodes,
        results_root=results_root,
        surface_config=surface_config,
        layer_semantics=produce.ROOT_TRACKED,
    )
    diagnostics.update(membership.diagnostics())
    layers = parent_surface_layers(
        parent, surface_config, layers=membership.layers, n_layers=None
    )
    oxygen = surface_config.oxygen_coverage
    coverage = float(recipe["target_coverage_ML"])
    count = ads.oxygen_atom_count(
        coverage, len(top_layer_indices(layers)), oxygen.min_oxygen_atoms
    )
    excluded = [
        int(i) for i in recipe.get("exclude_sites_coordinating_parent_indices", [])
    ]
    candidates = enumerate_site_candidates(
        atoms=parent,
        parent_structure_id=parent_structure_id,
        miller=produce.parse_facet(node.facet_label),
        layers=layers,
        config=surface_config,
    )
    if not candidates:
        raise MaterializationBlocked(
            "no adsorption sites on the relaxed production parent for the "
            "oxygen-conditioned migration pair"
        )
    allowed = [site for site in candidates if not _coordinates_any(site, excluded)]
    if not allowed:
        raise MaterializationBlocked(
            f"every adsorption site on this parent coordinates the hop "
            f"(parent indices {excluded}); an oxygen on the migration path "
            "would measure a different reaction coordinate"
        )
    chosen = ads.greedy_spaced_sites(
        parent,
        allowed,
        count=count,
        min_separation_A=oxygen.greedy_min_separation_A,
    )
    if len(chosen) != count:
        raise MaterializationBlocked(
            f"the deterministic greedy placement found {len(chosen)} of the "
            f"{count} oxygen atoms this coverage requires away from the hop; "
            "refusing to realize a different coverage under the frozen key"
        )
    placements: list[tuple[str, np.ndarray]] = []
    for site in chosen:
        placements.extend(
            ads.build_adsorbate_placements(
                adsorbate="O", site=site, config=surface_config
            )
        )
    covered = ads.attach(parent, placements)
    before = [parent.get_chemical_symbols()[i] for i in metal_indices(parent)]
    after = [covered.get_chemical_symbols()[i] for i in metal_indices(covered)]
    if before != after:  # pragma: no cover - defensive
        raise MaterializationBlocked(
            "oxygen placement altered the metal slab; metals are never moved "
            "in response to oxygen"
        )
    if not recipe.get("share_oxygen_placement", True):  # pragma: no cover - frozen true
        raise MaterializationBlocked(
            "this executor only builds oxygen-conditioned endpoints that "
            "SHARE one placement; anything else changes what the pair means"
        )

    try:
        initial, final = build_migration_endpoints(covered, event, fixed_indices=fixed)
    except MigrationConstructionError as exc:
        raise MaterializationBlocked(
            f"the recorded migration event cannot be rebuilt on the "
            f"oxygen-covered relaxed parent: {exc}"
        ) from exc

    diagnostics.update(_endpoint_diagnostics(event, initial, final))
    diagnostics.update(
        {
            "oxygen_state": str(recipe.get("oxygen_state", "")),
            "target_coverage_ML": coverage,
            "n_oxygen": count,
            "oxygen_site_ids": [site.site_id for site in chosen],
            "excluded_parent_indices": sorted(excluded),
            "n_candidate_sites": len(candidates),
            "n_allowed_sites": len(allowed),
            "oxygen_placed_before_vacancy": True,
            "oxygen_placement_shared_by_endpoints": True,
            "jointly_materialized": sorted(
                str(m["hypothesis_key"]) for m in recipe["members"]
            ),
        }
    )
    return _labelled_endpoints(recipe, initial, final)


def _coordinates_any(site: Any, parent_indices: list[int]) -> bool:
    import json as _json

    nearby = {int(i) for i in _json.loads(site.nearby_metal_indices_json)}
    return bool(nearby & set(parent_indices))


# --- Shared verification ----------------------------------------------------


def _require_recipe_agrees(
    recipe: dict[str, Any], expected: dict[str, Any], source: str
) -> None:
    """Every mirrored field must match, or the node is blocked.

    A recipe mirrors generator parameters so the structure can be rebuilt
    without the generator's own bookkeeping. If the configuration those
    values came from has since moved, rebuilding would produce a DIFFERENT
    structure under a hypothesis key that promises the frozen one.
    """
    drifted = {
        field: (recipe.get(field), value)
        for field, value in expected.items()
        if field in recipe and not _equal(recipe[field], value)
    }
    if drifted:
        detail = "; ".join(
            f"{field}: recipe {frozen!r} vs config {current!r}"
            for field, (frozen, current) in sorted(drifted.items())
        )
        raise MaterializationBlocked(
            f"the frozen recipe disagrees with {source} ({detail}); rebuilding "
            "would produce a different structure under a frozen hypothesis key"
        )


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, list) or isinstance(right, list):
        return bool(
            np.allclose(np.asarray(left, dtype=float), np.asarray(right, dtype=float))
        )
    if isinstance(left, bool) or isinstance(right, bool):
        return bool(left) == bool(right)
    if isinstance(left, int | float) and isinstance(right, int | float):
        return bool(np.isclose(float(left), float(right)))
    return bool(left == right)


def _require_composition(atoms: Atoms, x_Mo: float, label: str) -> None:
    symbols = atoms.get_chemical_symbols()
    n_mo = sum(1 for s in symbols if s == "Mo")
    actual = canonical_x(n_mo / len(symbols)) if symbols else 0.0
    if not np.isclose(actual, canonical_x(x_Mo), atol=1e-9):
        raise MaterializationBlocked(
            f"{label}: rebuilt composition x_Mo={actual} does not match the "
            f"frozen {canonical_x(x_Mo)}"
        )
