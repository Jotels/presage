"""The v4 hypothesis-key grammar, parsed explicitly.

A node key is `<state key>/<step>`; a state key is a root key followed by
at most one ordering segment, at most one context segment and at most one
constrained-rumpling segment:

    surface/root/fcc(111)/x0.5000/rep0/bulk_like            root (parent)
      /swap:E  /swap:E#rep1  /swap:A#c12-40                 single swap / component
      /dswap:<label>                                        double swap
      /depthswap:d1-d3:Mo_up:r1                             deep-arm swap
      /volmer:volmer_initial#pair1  /volmer_pair#pair1      dry Volmer member/group
      /single_ads:OH@ontop_Mo:r0                            isolated adsorbate
      /ocov:high                                            O coverage
      /water:solvated_volmer_final#pack2  /water_pack#pack1 explicit water
      /rumpling_ref:a0p5                                    constrained reference

Anything else raises `KeyParseError`: an unknown segment is never guessed.
Root keys are supplied by the caller (from hypotheses.csv), so a root key's
own internal format is never parsed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

STEPS = ("relax", "materialize", "single_point", "initial_sp")


class KeyParseError(ValueError):
    """A key does not follow the v4 grammar."""


@dataclass(frozen=True)
class ParsedKey:
    node_key: str
    state_key: str
    step: str
    root_key: str
    ordering: str  # parent | swap | swap_component | dswap | depthswap
    ordering_key: str  # the clean ordering state's key
    swap_class: str | None
    representative: int | None
    depth_shallow: int | None
    depth_deep: int | None
    depth_direction: str | None
    context: str  # clean | volmer_initial | volmer_final | volmer_group | single_H
    # | single_OH | O_low | O_high | water_clean | water_volmer_initial
    # | water_volmer_final | water_group
    pair_index: int | None
    packing_index: int | None
    site_class: str | None
    site_representative: int | None
    amplitude: float  # 1.0 = unconstrained; <1 = constrained reference
    source_state_key: str | None  # constrained reference -> its source state

    @property
    def state_id(self) -> str:
        """Ordering-state identity within one root."""
        if self.ordering == "parent":
            return "parent"
        if self.ordering == "swap":
            return f"{self.swap_class}#r{self.representative}"
        if self.ordering == "depthswap":
            return (
                f"depth:d{self.depth_shallow}-d{self.depth_deep}:"
                f"{self.depth_direction}#r{self.representative}"
            )
        return f"{self.ordering}:{self.swap_class}"

    @property
    def context_id(self) -> str:
        out = self.context
        if self.context in ("volmer_initial", "volmer_final", "volmer_group"):
            out += f"#p{self.pair_index or 0}"
        if self.context in ("water_volmer_initial", "water_volmer_final"):
            out += f"#p{self.pair_index or 0}"
        if self.context.startswith("water_"):
            out += f"#k{self.packing_index or 0}"
        return out


_SWAP = re.compile(r"^swap:([A-H])(?:#rep(\d+))?$")
_SWAP_COMPONENT = re.compile(r"^swap:([A-H])#c(\d+)-(\d+)$")
_DSWAP = re.compile(r"^dswap:(.+)$")
_DEPTH = re.compile(r"^depthswap:d(\d+)-d(\d+):(lateral|Mo_up|Mo_down):r(\d+)$")
_REALIZ = r"((?:#pair\d+|#pack\d+)*)"
_VOLMER = re.compile(rf"^volmer:(volmer_initial|volmer_final){_REALIZ}$")
_VOLMER_GROUP = re.compile(rf"^volmer_pair{_REALIZ}$")
_SINGLE = re.compile(r"^single_ads:(H|OH)@([A-Za-z0-9_]+):r(\d+)$")
_OCOV = re.compile(r"^ocov:(low|high)$")
_WATER = re.compile(
    rf"^water:(solvated_clean|solvated_volmer_initial|solvated_volmer_final){_REALIZ}$"
)
_WATER_GROUP = re.compile(rf"^water_pack{_REALIZ}$")
_REF = re.compile(r"^rumpling_ref:a(\d+(?:p\d+)?)$")
_PAIR = re.compile(r"#pair(\d+)")
_PACK = re.compile(r"#pack(\d+)")

_WATER_CONTEXT = {
    "solvated_clean": "water_clean",
    "solvated_volmer_initial": "water_volmer_initial",
    "solvated_volmer_final": "water_volmer_final",
}


def _realization(text: str) -> tuple[int | None, int | None]:
    pair = _PAIR.search(text)
    pack = _PACK.search(text)
    return (
        int(pair.group(1)) if pair else None,
        int(pack.group(1)) if pack else None,
    )


def amplitude_from_tag(tag: str) -> float:
    return float(tag.replace("p", "."))


class KeyParser:
    def __init__(self, root_keys: Iterable[str]) -> None:
        roots = sorted(set(root_keys), key=len, reverse=True)
        if not roots:
            raise KeyParseError("no root keys supplied")
        self._roots = roots

    def root_of(self, key: str) -> str:
        for root in self._roots:
            if key == root or key.startswith(root + "/"):
                return root
        raise KeyParseError(f"{key!r} has no known root")

    def parse_node_key(self, node_key: str) -> ParsedKey:
        state_key, _, step = node_key.rpartition("/")
        if step not in STEPS:
            raise KeyParseError(f"{node_key!r}: unknown terminal step {step!r}")
        return self.parse_state_key(state_key, node_key=node_key, step=step)

    def parse_state_key(
        self, state_key: str, *, node_key: str = "", step: str = ""
    ) -> ParsedKey:
        root = self.root_of(state_key)
        rest = state_key[len(root) :].strip("/")
        segments = [s for s in rest.split("/") if s] if rest else []

        ordering = "parent"
        swap_class: str | None = None
        rep: int | None = None
        d_shallow: int | None = None
        d_deep: int | None = None
        d_dir: str | None = None
        context = "clean"
        pair: int | None = None
        pack: int | None = None
        site: str | None = None
        site_rep: int | None = None
        amplitude = 1.0
        source: str | None = None
        ordering_key = root

        stage = 0  # 0: ordering allowed, 1: context allowed, 2: ref allowed
        consumed: list[str] = []
        for seg in segments:
            if stage == 0 and (m := _SWAP.match(seg)):
                ordering, swap_class = "swap", m.group(1)
                rep = int(m.group(2)) if m.group(2) else 0
            elif stage == 0 and (m := _SWAP_COMPONENT.match(seg)):
                ordering, swap_class = "swap_component", m.group(1)
            elif stage == 0 and (m := _DSWAP.match(seg)):
                ordering, swap_class = "dswap", m.group(1)
            elif stage == 0 and (m := _DEPTH.match(seg)):
                ordering = "depthswap"
                d_shallow, d_deep = int(m.group(1)), int(m.group(2))
                d_dir, rep = m.group(3), int(m.group(4))
                swap_class = f"depth_d{d_shallow}_d{d_deep}_{d_dir}"
            elif stage <= 1 and (m := _VOLMER.match(seg)):
                context = m.group(1)
                pair, _ = _realization(m.group(2))
                pair = pair or 0
                stage = 2
            elif stage <= 1 and (m := _VOLMER_GROUP.match(seg)):
                context = "volmer_group"
                pair, _ = _realization(m.group(1))
                pair = pair or 0
                stage = 2
            elif stage <= 1 and (m := _SINGLE.match(seg)):
                context = f"single_{m.group(1)}"
                site, site_rep = m.group(2), int(m.group(3))
                stage = 2
            elif stage <= 1 and (m := _OCOV.match(seg)):
                context = f"O_{m.group(1)}"
                stage = 2
            elif stage <= 1 and (m := _WATER.match(seg)):
                context = _WATER_CONTEXT[m.group(1)]
                pair, pack = _realization(m.group(2))
                pack = pack or 0
                if context != "water_clean":
                    pair = pair or 0
                stage = 2
            elif stage <= 1 and (m := _WATER_GROUP.match(seg)):
                context = "water_group"
                pair, pack = _realization(m.group(1))
                pack = pack or 0
                stage = 2
            elif stage <= 2 and (m := _REF.match(seg)):
                amplitude = amplitude_from_tag(m.group(1))
                source = "/".join([root, *consumed]) if consumed else root
                stage = 3
            else:
                raise KeyParseError(f"{state_key!r}: unexpected segment {seg!r}")
            if stage == 0:
                stage = 1
                ordering_key = "/".join([root, *consumed, seg])
            consumed.append(seg)

        return ParsedKey(
            node_key=node_key or state_key,
            state_key=state_key,
            step=step,
            root_key=root,
            ordering=ordering,
            ordering_key=ordering_key,
            swap_class=swap_class,
            representative=rep,
            depth_shallow=d_shallow,
            depth_deep=d_deep,
            depth_direction=d_dir,
            context=context,
            pair_index=pair,
            packing_index=pack,
            site_class=site,
            site_representative=site_rep,
            amplitude=amplitude,
            source_state_key=source,
        )
