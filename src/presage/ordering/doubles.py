"""Controlled double swaps: a compact grammar for additivity vs cooperativity.

Not every pair of single swaps is built -- that would be quadratic and
scientifically undirected. Instead a small, predeclared grammar composes
two INDIVIDUALLY PLANNED single swaps so that

    dE_coop = dE_12 - (dE_1 + dE_2)

is computable later from same-composition, same-cell OC25 energies:

    same_class_nearby      class X representative 0 + the disjoint class-X
                           event whose sites lie CLOSEST to it
    same_class_separated   class X representative 0 + the disjoint class-X
                           event whose sites lie FARTHEST from it
    mixed_vertical_lateral class X representative 0 + a disjoint event of a
                           lateral class Y (its representative 0 when
                           disjoint, else the first disjoint event in
                           canonical order)

Partners that are not already class representatives are planned as extra
"component" single swaps, so both constituent energies always exist.
Everything is chosen structurally, before any energy exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from presage.ordering.config import DoubleSwapConfig
from presage.ordering.geometry import event_separation
from presage.ordering.parents import PreviewParent
from presage.ordering.swaps import ClassEnumeration, SwapEvent


@dataclass(frozen=True)
class DoubleSwap:
    grammar: str
    first: SwapEvent
    second: SwapEvent

    @property
    def classes(self) -> tuple[str, str]:
        return (self.first.swap_class, self.second.swap_class)

    @property
    def label(self) -> str:
        if self.first.swap_class == self.second.swap_class:
            return f"{self.grammar}:{self.first.swap_class}"
        return f"{self.grammar}:{self.first.swap_class}+{self.second.swap_class}"

    @property
    def events(self) -> tuple[SwapEvent, SwapEvent]:
        return (self.first, self.second)

    def recipe_payload(self) -> dict[str, Any]:
        return {
            "grammar": self.grammar,
            "swaps": [self.first.recipe(), self.second.recipe()],
            "classes": list(self.classes),
        }


@dataclass
class DoubleSwapOmission:
    grammar: str
    classes: tuple[str, ...]
    reason: str


def _partner_events(rep0: SwapEvent, pool: list[SwapEvent]) -> list[SwapEvent]:
    return [e for e in pool if e.disjoint_from(rep0) and e != rep0]


def build_double_swaps(
    parent: PreviewParent,
    enumerations: dict[str, ClassEnumeration],
    config: DoubleSwapConfig,
) -> tuple[list[DoubleSwap], list[DoubleSwapOmission]]:
    doubles: list[DoubleSwap] = []
    omissions: list[DoubleSwapOmission] = []

    def rep0(swap_class: str) -> SwapEvent | None:
        enumeration = enumerations.get(swap_class)
        if enumeration is None or not enumeration.representatives:
            return None
        return enumeration.representatives[0]

    for swap_class in config.same_class_classes:
        anchor = rep0(swap_class)
        if anchor is None:
            for grammar in ("same_class_nearby", "same_class_separated"):
                if grammar in config.grammar:
                    omissions.append(
                        DoubleSwapOmission(
                            grammar, (swap_class,), "class has no representative"
                        )
                    )
            continue
        partners = _partner_events(anchor, enumerations[swap_class].events)
        if not partners:
            for grammar in ("same_class_nearby", "same_class_separated"):
                if grammar in config.grammar:
                    omissions.append(
                        DoubleSwapOmission(
                            grammar, (swap_class,), "no disjoint same-class partner"
                        )
                    )
            continue
        anchor_atoms = anchor.atoms
        ranked = sorted(
            partners,
            key=lambda e: (
                round(event_separation(parent.atoms, anchor_atoms, e.atoms), 4),
                e.canonical_key,
            ),
        )
        nearby, separated = ranked[0], ranked[-1]
        if "same_class_nearby" in config.grammar:
            doubles.append(DoubleSwap("same_class_nearby", anchor, nearby))
        if "same_class_separated" in config.grammar:
            if separated == nearby:
                omissions.append(
                    DoubleSwapOmission(
                        "same_class_separated",
                        (swap_class,),
                        "only one disjoint same-class partner exists, so the "
                        "separated pair would duplicate the nearby pair",
                    )
                )
            else:
                doubles.append(DoubleSwap("same_class_separated", anchor, separated))

    if "mixed_vertical_lateral" in config.grammar:
        for vertical_class, lateral_class in config.mixed_pairs:
            anchor = rep0(vertical_class)
            lateral = enumerations.get(lateral_class)
            if anchor is None or lateral is None or not lateral.events:
                omissions.append(
                    DoubleSwapOmission(
                        "mixed_vertical_lateral",
                        (vertical_class, lateral_class),
                        "one of the two classes has no constructible event",
                    )
                )
                continue
            preferred = [e for e in lateral.representatives if e.disjoint_from(anchor)]
            fallback = [e for e in lateral.events if e.disjoint_from(anchor)]
            candidates = preferred or fallback
            if not candidates:
                omissions.append(
                    DoubleSwapOmission(
                        "mixed_vertical_lateral",
                        (vertical_class, lateral_class),
                        "every lateral event shares an atom with the vertical "
                        "representative",
                    )
                )
                continue
            doubles.append(DoubleSwap("mixed_vertical_lateral", anchor, candidates[0]))
    return doubles, omissions


def component_events(
    doubles: list[DoubleSwap], enumerations: dict[str, ClassEnumeration]
) -> list[SwapEvent]:
    """Constituent singles a double needs that are not already
    representatives, so dE_1 and dE_2 exist for every dE_12."""
    planned = {
        event
        for enumeration in enumerations.values()
        for event in enumeration.representatives
    }
    extra: list[SwapEvent] = []
    for double in doubles:
        for event in double.events:
            if event not in planned and event not in extra:
                extra.append(event)
    return sorted(extra, key=lambda e: (e.swap_class, e.canonical_key))
