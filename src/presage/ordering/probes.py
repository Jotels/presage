"""HER (dry Volmer) probes on structurally preselected ordering states.

For every core parent, four ordering states are preselected -- a
Mo-enriching top-layer state, a Mo-depleting top-layer state, a top-layer
lateral reordering and a subsurface lateral reordering -- plus the
unperturbed parent as the matched control. Selection is a configured
PREFERENCE ORDER over swap classes resolved structurally: the first class
constructible on the parent defines the state, its representative 0 IS
the state. No ordering energy exists yet and none is consulted.

Volmer pairs are seeded with the unchanged PR4 site catalog and pair
selector on the preview state, exactly as production_v2 seeded its
catalytic core, so the future

    ddE_Volmer = dE_Volmer(ordered state) - dE_Volmer(parent)

compares like with like, and the parent-control pairs on a reused parent
hash to the identical v2 nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ase import Atoms

from presage.ensemble.surface import adsorbates as ads
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.records import AdsorptionSiteRecord
from presage.ensemble.surface.sites import build_site_catalog
from presage.ordering.config import HERProbeConfig
from presage.ordering.parents import PreviewParent
from presage.ordering.swaps import ClassEnumeration, SwapEvent, apply_swap_events
from presage.structures.model import portable_from_ase

PROBE_ROLES: tuple[str, ...] = (
    "mo_enriched",
    "mo_depleted",
    "top_lateral",
    "subsurface_lateral",
)


@dataclass
class OrderingState:
    """One (possibly unperturbed) ordering state a probe is planned on."""

    role: str  # parent | mo_enriched | mo_depleted | top_lateral | subsurface_lateral
    parent: PreviewParent
    event: SwapEvent | None
    atoms: Atoms
    preview_structure_id: str
    omission_reason: str | None = None
    _sites: list[AdsorptionSiteRecord] | None = field(default=None, repr=False)

    @property
    def swap_class(self) -> str | None:
        return self.event.swap_class if self.event else None

    @property
    def is_parent(self) -> bool:
        return self.event is None

    def site_catalog(
        self, surface: SurfaceEnsembleConfig
    ) -> list[AdsorptionSiteRecord]:
        if self._sites is None:
            self._sites = build_site_catalog(
                atoms=self.atoms,
                parent_structure_id=self.preview_structure_id,
                miller=self.parent.spec.miller,
                layers=self.parent.layers,
                config=surface,
            )
        return self._sites


def _first_constructible(
    preference: list[str], enumerations: dict[str, ClassEnumeration]
) -> tuple[SwapEvent | None, str]:
    tried: list[str] = []
    for swap_class in preference:
        enumeration = enumerations.get(swap_class)
        if enumeration is not None and enumeration.representatives:
            return enumeration.representatives[0], ""
        tried.append(swap_class)
    return None, f"none of the preferred classes {tried} is constructible"


def parent_state(parent: PreviewParent) -> OrderingState:
    return OrderingState(
        role="parent",
        parent=parent,
        event=None,
        atoms=parent.atoms,
        preview_structure_id=parent.preview_structure_id,
    )


def select_ordering_states(
    parent: PreviewParent,
    enumerations: dict[str, ClassEnumeration],
    config: HERProbeConfig,
) -> list[OrderingState]:
    """The four probe states (with recorded omissions) for one parent."""
    plan: list[tuple[str, list[str]]] = [
        ("mo_enriched", list(config.mo_enriching_preference)),
        ("mo_depleted", list(config.mo_depleting_preference)),
        ("top_lateral", [config.top_lateral_class]),
        ("subsurface_lateral", [config.subsurface_lateral_class]),
    ]
    states: list[OrderingState] = []
    for role, preference in plan:
        event, reason = _first_constructible(preference, enumerations)
        if event is None:
            states.append(
                OrderingState(
                    role=role,
                    parent=parent,
                    event=None,
                    atoms=parent.atoms,
                    preview_structure_id=parent.preview_structure_id,
                    omission_reason=reason,
                )
            )
            continue
        atoms = apply_swap_events(
            parent.atoms, [event], fixed_indices=parent.fixed_indices
        )
        states.append(
            OrderingState(
                role=role,
                parent=parent,
                event=event,
                atoms=atoms,
                preview_structure_id=portable_from_ase(atoms).structure_id,
            )
        )
    return states


@dataclass
class VolmerPlan:
    pairs: list[tuple[AdsorptionSiteRecord, AdsorptionSiteRecord]]
    failure: ads.VolmerSelectionFailure | None

    @property
    def available(self) -> bool:
        return self.failure is None and bool(self.pairs)


def plan_volmer_pairs(
    state: OrderingState, *, surface: SurfaceEnsembleConfig, max_pairs: int
) -> VolmerPlan:
    """Up to `max_pairs` distinct valid dry Volmer pairs on a state, via the
    unchanged PR4 selector. Fewer is fewer; nothing is forced."""
    sites = state.site_catalog(surface)
    selection = ads.select_volmer_pairs_with_geometry(
        state.atoms, sites, surface, max_pairs=max_pairs
    )
    if isinstance(selection, ads.VolmerSelectionFailure):
        return VolmerPlan(pairs=[], failure=selection)
    return VolmerPlan(pairs=list(selection), failure=None)


def volmer_pair_payload(
    water_site: AdsorptionSiteRecord,
    h_site: AdsorptionSiteRecord,
    *,
    pair_index: int,
) -> dict[str, Any]:
    """The generator payload fields a PR4 Volmer record carries, so the
    frozen `campaign.keys` recipe code rebuilds the identical recipe."""
    return {
        "volmer_water_site": water_site.local_chemistry_class,
        "volmer_h_site": h_site.local_chemistry_class,
        "volmer_water_site_representative_index": water_site.representative_index,
        "volmer_h_site_representative_index": h_site.representative_index,
        "volmer_pair_index": pair_index,
    }
