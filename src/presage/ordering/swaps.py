"""Single-swap chemical-ordering classes and their structural representatives.

A swap exchanges the species of exactly one Ni atom and one Mo atom, both
in the mobile (unfixed) part of the slab. Total composition is therefore
preserved by construction, the frozen substrate is never touched, and no
atom moves -- only two chemical symbols change -- so every atom keeps its
index and the parent's layer membership stays valid for the variant.

CLASS SEMANTICS (layer roles counted from the surface, over mobile layers
only: `top`, `second`, and `deeper` = every mobile layer below the second):

    A  top Ni <-> second Mo        Mo enriches the top from the second layer
    B  top Ni <-> deeper Mo        Mo enriches the top from deeper
    C  top Mo <-> second Ni        Mo depletes the top into the second layer
    D  top Mo <-> deeper Ni        Mo depletes the top into deeper layers
    E  second Ni <-> deeper Mo     subsurface enrichment
    F  second Mo <-> deeper Ni     subsurface depletion
    G  top Ni <-> top Mo           lateral top-layer reordering
    H  second Ni <-> second Mo     lateral second-layer reordering

A-F change the vertical composition profile; G-H preserve every layer's
composition and change only lateral ordering.

REPRESENTATIVE SELECTION IS ENERGY-BLIND. Every valid event of a class is
described by a purely structural signature -- the Mo coordination of the
two swap sites and their separation -- and the representatives are the
canonical (lowest-signature, lowest-index) event and the event most
dissimilar from it in that signature. No UMA result exists at generation
time and none could enter even if it did.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ase import Atoms

from presage.ordering.geometry import (
    neighbour_lists,
    pair_distance,
    species_neighbour_count,
)
from presage.ordering.parents import PreviewParent

# class -> (layer role of the Ni site, layer role of the Mo site, kind)
SWAP_CLASS_DEFINITIONS: dict[str, tuple[str, str, str]] = {
    "A": ("top", "second", "vertical"),
    "B": ("top", "deeper", "vertical"),
    "C": ("second", "top", "vertical"),
    "D": ("deeper", "top", "vertical"),
    "E": ("second", "deeper", "vertical"),
    "F": ("deeper", "second", "vertical"),
    "G": ("top", "top", "lateral"),
    "H": ("second", "second", "lateral"),
}

SWAP_CLASS_DESCRIPTIONS: dict[str, str] = {
    "A": "top Ni <-> second-layer Mo (top-layer Mo enrichment from below)",
    "B": "top Ni <-> deeper-layer Mo (top-layer Mo enrichment from depth)",
    "C": "top Mo <-> second-layer Ni (top-layer Mo depletion to below)",
    "D": "top Mo <-> deeper-layer Ni (top-layer Mo depletion to depth)",
    "E": "second-layer Ni <-> deeper-layer Mo (subsurface enrichment)",
    "F": "second-layer Mo <-> deeper-layer Ni (subsurface depletion)",
    "G": "lateral top-layer Ni/Mo reordering (per-layer composition kept)",
    "H": "lateral second-layer Ni/Mo reordering (per-layer composition kept)",
}

# Two events are "structurally distinct" when their signatures differ at
# this resolution of the site separation (Angstrom).
_SEPARATION_DIGITS = 2


class SwapConstructionError(ValueError):
    """The requested swap cannot be built on this structure. Never
    downgraded into a different class or an unchanged structure."""


@runtime_checkable
class SwapApplication(Protocol):
    """What `apply_swap_events` actually needs to APPLY one swap.

    A `SwapEvent` carries, besides these three fields, the structural
    signature that drove ENERGY-BLIND REPRESENTATIVE SELECTION at planning
    time. Selection is over; at execution time the frozen recipe records
    only the class and the two indices, and re-deriving a signature on the
    relaxed parent would invent provenance the recipe never claimed. This
    protocol lets the v3 executor replay exactly what was frozen, without
    fabricating selection metadata and without duplicating the fail-closed
    invariants below. Typing only: no behaviour here changes.
    """

    @property
    def swap_class(self) -> str: ...

    @property
    def ni_index(self) -> int: ...

    @property
    def mo_index(self) -> int: ...

    @property
    def atoms(self) -> tuple[int, int]: ...


@dataclass(frozen=True)
class SwapEvent:
    swap_class: str
    ni_index: int
    mo_index: int
    ni_layer_role: str
    mo_layer_role: str
    mo_neighbours_of_ni_site: int
    mo_neighbours_of_mo_site: int
    separation_A: float

    @property
    def atoms(self) -> tuple[int, int]:
        return (self.ni_index, self.mo_index)

    @property
    def signature(self) -> tuple[int, int, float]:
        return (
            self.mo_neighbours_of_ni_site,
            self.mo_neighbours_of_mo_site,
            round(self.separation_A, _SEPARATION_DIGITS),
        )

    @property
    def canonical_key(self) -> tuple[Any, ...]:
        return (*self.signature, self.ni_index, self.mo_index)

    @property
    def kind(self) -> str:
        return SWAP_CLASS_DEFINITIONS[self.swap_class][2]

    def recipe(self) -> dict[str, Any]:
        """The frozen instruction for rebuilding this swap on the RELAXED
        parent. Indices, not coordinates: a positions-only relaxation keeps
        every atom's index, and production asserts the species it finds."""
        return {
            "ni_index": self.ni_index,
            "mo_index": self.mo_index,
            "ni_layer_role": self.ni_layer_role,
            "mo_layer_role": self.mo_layer_role,
        }

    def structural_payload(self) -> dict[str, Any]:
        return {
            "mo_neighbours_of_ni_site": self.mo_neighbours_of_ni_site,
            "mo_neighbours_of_mo_site": self.mo_neighbours_of_mo_site,
            "separation_A": round(self.separation_A, 4),
        }

    def disjoint_from(self, other: SwapEvent) -> bool:
        return not set(self.atoms) & set(other.atoms)


def role_indices(parent: PreviewParent, role: str) -> list[int]:
    if role == "top":
        return list(parent.top)
    if role == "second":
        return list(parent.second)
    if role == "deeper":
        return list(parent.deeper)
    raise ValueError(f"unknown layer role {role!r}")


def coordination_cutoff_A(parent: PreviewParent, factor: float) -> float:
    from presage.ordering.geometry import nearest_metal_distance

    return nearest_metal_distance(parent.atoms) * factor


def enumerate_swap_events(
    parent: PreviewParent,
    swap_class: str,
    *,
    neighbours: dict[int, list[int]],
) -> tuple[list[SwapEvent], str | None]:
    """Every valid event of one class, in canonical order, or the reason
    the class is not constructible on this parent."""
    ni_role, mo_role, _kind = SWAP_CLASS_DEFINITIONS[swap_class]
    symbols = parent.atoms.get_chemical_symbols()
    ni_pool = role_indices(parent, ni_role)
    mo_pool = role_indices(parent, mo_role)
    if not ni_pool:
        return [], f"no mobile {ni_role} layer on this parent"
    if not mo_pool:
        return [], f"no mobile {mo_role} layer on this parent"
    ni_sites = [i for i in ni_pool if symbols[i] == "Ni"]
    mo_sites = [i for i in mo_pool if symbols[i] == "Mo"]
    if not ni_sites:
        return [], f"no Ni in the {ni_role} layer"
    if not mo_sites:
        return [], f"no Mo in the {mo_role} layer"
    fixed = set(parent.fixed_indices)
    events: list[SwapEvent] = []
    for ni in ni_sites:
        for mo in mo_sites:
            if ni == mo or ni in fixed or mo in fixed:
                continue
            events.append(
                SwapEvent(
                    swap_class=swap_class,
                    ni_index=ni,
                    mo_index=mo,
                    ni_layer_role=ni_role,
                    mo_layer_role=mo_role,
                    mo_neighbours_of_ni_site=species_neighbour_count(
                        symbols, neighbours, ni, "Mo"
                    ),
                    mo_neighbours_of_mo_site=species_neighbour_count(
                        symbols, neighbours, mo, "Mo"
                    ),
                    separation_A=pair_distance(parent.atoms, ni, mo),
                )
            )
    events.sort(key=lambda e: e.canonical_key)
    return events, None


def _dissimilarity(a: SwapEvent, b: SwapEvent) -> tuple[float, float]:
    return (
        float(
            abs(a.mo_neighbours_of_ni_site - b.mo_neighbours_of_ni_site)
            + abs(a.mo_neighbours_of_mo_site - b.mo_neighbours_of_mo_site)
        ),
        abs(a.separation_A - b.separation_A),
    )


def select_representatives(events: list[SwapEvent], limit: int) -> list[SwapEvent]:
    """Up to `limit` structurally distinct representatives of one class.

    Representative 0 is the canonical event (lowest signature, then lowest
    indices). Each further representative maximizes structural
    dissimilarity from every already-selected one, must carry a DIFFERENT
    signature from all of them, and ties break by canonical key. A class
    with no further distinct signature yields fewer representatives -- the
    count is an upper bound, never a quota.
    """
    if not events or limit <= 0:
        return []
    ordered = sorted(events, key=lambda e: e.canonical_key)
    selected = [ordered[0]]
    while len(selected) < limit:
        taken = {e.signature for e in selected}
        candidates = [e for e in ordered if e.signature not in taken]
        if not candidates:
            break
        best = max(
            candidates,
            key=lambda e: (
                min(_dissimilarity(e, s) for s in selected),
                tuple(-v for v in e.canonical_key),
            ),
        )
        selected.append(best)
    return selected


def apply_swap_events(
    atoms: Atoms, events: Sequence[SwapApplication], *, fixed_indices: list[int]
) -> Atoms:
    """Apply one or more swaps, failing closed on every invariant.

    Species at the recorded indices must be exactly (Ni, Mo), events must
    be disjoint, no index may lie in the frozen substrate, and the total
    composition must come out unchanged. Any violation raises instead of
    emitting a structure under the wrong label.
    """
    symbols = list(atoms.get_chemical_symbols())
    fixed = set(fixed_indices)
    used: set[int] = set()
    for event in events:
        for index in event.atoms:
            if index in fixed:
                raise SwapConstructionError(
                    f"swap {event.swap_class} touches frozen substrate atom {index}"
                )
            if index in used:
                raise SwapConstructionError(
                    f"swap events are not disjoint: atom {index} used twice"
                )
            used.add(index)
        if symbols[event.ni_index] != "Ni" or symbols[event.mo_index] != "Mo":
            raise SwapConstructionError(
                f"swap {event.swap_class} expected (Ni, Mo) at "
                f"({event.ni_index}, {event.mo_index}) but found "
                f"({symbols[event.ni_index]}, {symbols[event.mo_index]})"
            )
    before = sorted(symbols)
    for event in events:
        symbols[event.ni_index], symbols[event.mo_index] = "Mo", "Ni"
    if sorted(symbols) != before:
        raise SwapConstructionError("a swap changed the total composition")
    out: Atoms = atoms.copy()
    out.set_constraint(atoms.constraints[0] if atoms.constraints else None)
    out.set_chemical_symbols(symbols)
    return out


@dataclass
class ClassEnumeration:
    """Everything the planner needs about one class on one parent."""

    swap_class: str
    events: list[SwapEvent]
    representatives: list[SwapEvent]
    omission_reason: str | None


def enumerate_parent_classes(
    parent: PreviewParent,
    *,
    classes: list[str],
    representatives_per_class: int,
    cutoff_factor: float,
) -> dict[str, ClassEnumeration]:
    cutoff = coordination_cutoff_A(parent, cutoff_factor)
    neighbours = neighbour_lists(parent.atoms, cutoff_A=cutoff)
    result: dict[str, ClassEnumeration] = {}
    for swap_class in classes:
        events, reason = enumerate_swap_events(
            parent, swap_class, neighbours=neighbours
        )
        representatives = select_representatives(events, representatives_per_class)
        result[swap_class] = ClassEnumeration(
            swap_class=swap_class,
            events=events,
            representatives=representatives,
            omission_reason=reason,
        )
    return result
