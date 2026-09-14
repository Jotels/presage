"""Adsorbate, oxygen-coverage, and Volmer-pair preview states.

All geometries here are INITIAL-GEOMETRY HEURISTICS anchored on the
adsorption-site catalog, not relaxed structures and not claims about
binding preference. OC25 relaxation in a later PR determines real
geometry; PR4 only seeds it.

Every state keeps its parent slab's atoms and its single consolidated
`FixAtoms` untouched: adsorbates are appended after the metal atoms and
are never fixed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase import Atom, Atoms

from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.records import AdsorptionSiteRecord
from presage.ensemble.surface.sites import minimum_image_distance

SURFACE_NORMAL = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class VolmerSelectionFailure:
    """Why no Volmer (water, H-partner) pair could be seeded.

    Distinguishes an ensemble-level shortage (too few catalogued sites to
    form a pair at all) from a heuristic that legitimately found no
    compatible partner among sites that DO exist -- e.g. a fully
    Mo-terminated top layer offering no Ni-containing site for the
    preferred mixed Ni-Mo final-state geometry. Never invented or
    force-selected; this is a diagnostic, not a fallback pair.
    """

    reason_code: str
    n_sites: int
    site_classes: list[str] = field(default_factory=list)

    @property
    def message(self) -> str:
        classes = ", ".join(self.site_classes) if self.site_classes else "(none)"
        if self.reason_code == "too_few_sites":
            return (
                f"fewer than two catalogued sites ({self.n_sites} retained: "
                f"{classes}), so no Volmer water-dissociation pair could be seeded."
            )
        return (
            "no compatible Volmer site pair could be selected under the "
            f"configured chemistry/geometry heuristic ({self.n_sites} retained "
            f"sites: {classes})."
        )


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else np.array([0.0, 0.0, 1.0])


def _tilted_direction(tilt_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit vector tilted away from the surface normal by `tilt_deg`."""
    tilt = math.radians(tilt_deg)
    azimuth = math.radians(azimuth_deg)
    return np.array(
        [
            math.sin(tilt) * math.cos(azimuth),
            math.sin(tilt) * math.sin(azimuth),
            math.cos(tilt),
        ]
    )


def hydroxyl_positions(
    anchor: np.ndarray, *, bond_length_A: float, tilt_deg: float, azimuth_deg: float
) -> list[tuple[str, np.ndarray]]:
    """O at the anchor with its H pointing generally away from the surface."""
    direction = _tilted_direction(tilt_deg, azimuth_deg)
    return [("O", anchor), ("H", anchor + bond_length_A * direction)]


def water_positions(
    anchor: np.ndarray,
    *,
    bond_length_A: float,
    angle_deg: float,
    tilt_deg: float,
    azimuth_deg: float,
) -> list[tuple[str, np.ndarray]]:
    """Gas-phase-like water with O toward the surface and H atoms tilted up.

    The H-O-H bisector is tilted away from the surface normal so neither H
    points into the metal.
    """
    bisector = _tilted_direction(tilt_deg, azimuth_deg)
    reference = SURFACE_NORMAL if abs(bisector[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    perpendicular = _unit(np.cross(bisector, reference))
    half = math.radians(angle_deg) / 2.0
    first = math.cos(half) * bisector + math.sin(half) * perpendicular
    second = math.cos(half) * bisector - math.sin(half) * perpendicular
    return [
        ("O", anchor),
        ("H", anchor + bond_length_A * _unit(first)),
        ("H", anchor + bond_length_A * _unit(second)),
    ]


def site_anchor(site: AdsorptionSiteRecord, height_A: float, config: Any) -> np.ndarray:
    """Anchor point for an adsorbate above a catalogued site.

    The catalogued z already sits `finder_distance_A` above the surface, so
    the configured anchor height is applied relative to the surface itself,
    not stacked on top of the finder offset.
    """
    return np.array(
        [
            site.x_A,
            site.y_A,
            site.z_A - config.adsorption_sites.finder_distance_A + height_A,
        ]
    )


def attach(atoms: Atoms, placements: list[tuple[str, np.ndarray]]) -> Atoms:
    """Append adsorbate atoms to a slab, leaving its constraint untouched."""
    out: Atoms = atoms.copy()
    out.set_constraint(atoms.constraints[0] if atoms.constraints else None)
    for symbol, position in placements:
        out.append(Atom(symbol, position=np.asarray(position, dtype=float)))
    return out


def build_adsorbate_placements(
    *,
    adsorbate: str,
    site: AdsorptionSiteRecord,
    config: SurfaceEnsembleConfig,
    azimuth_deg: float = 0.0,
) -> list[tuple[str, np.ndarray]]:
    """Initial geometry for one adsorbate on one catalogued site."""
    settings = config.adsorbates
    height = settings.anchor_height_A[adsorbate]
    anchor = site_anchor(site, height, config)
    if adsorbate == "H":
        return [("H", anchor)]
    if adsorbate == "O":
        return [("O", anchor)]
    if adsorbate == "OH":
        return hydroxyl_positions(
            anchor,
            bond_length_A=settings.oh_bond_length_A,
            tilt_deg=settings.oh_tilt_deg,
            azimuth_deg=azimuth_deg,
        )
    if adsorbate == "H2O":
        return water_positions(
            anchor,
            bond_length_A=settings.water_oh_bond_length_A,
            angle_deg=settings.water_hoh_angle_deg,
            tilt_deg=settings.water_tilt_deg,
            azimuth_deg=azimuth_deg,
        )
    raise ValueError(f"unknown adsorbate: {adsorbate!r}")


# --- Site selection plans --------------------------------------------------


def _is_mo_site(site: AdsorptionSiteRecord) -> bool:
    return site.n_local_Mo > 0


def select_sites_for_adsorbate(
    adsorbate: str, sites: list[AdsorptionSiteRecord], config: SurfaceEnsembleConfig
) -> list[AdsorptionSiteRecord]:
    """A compact, site-diverse selection rather than every adsorbate on
    every site class."""
    settings = config.adsorbates
    by_class = {site.local_chemistry_class: site for site in sites}
    ordered = sorted(sites, key=lambda s: (s.selection_priority, s.site_id))

    def first_matching(predicate: Any) -> AdsorptionSiteRecord | None:
        return next((s for s in ordered if predicate(s)), None)

    chosen: list[AdsorptionSiteRecord] = []

    def add(site: AdsorptionSiteRecord | None) -> None:
        if site is not None and all(s.site_id != site.site_id for s in chosen):
            chosen.append(site)

    if adsorbate == "H":
        add(by_class.get("ontop_Ni"))
        add(by_class.get("ontop_Mo"))
        add(by_class.get("bridge_NiMo"))
        add(first_matching(lambda s: s.local_chemistry_class.startswith("hollow")))
        limit = settings.max_H_sites
    elif adsorbate == "OH":
        add(by_class.get("ontop_Ni"))
        add(by_class.get("ontop_Mo"))
        if not chosen:
            add(first_matching(lambda s: s.geometric_site_type == "bridge"))
        limit = settings.max_OH_sites
    elif adsorbate == "O":
        add(
            first_matching(
                lambda s: (
                    s.local_chemistry_class.startswith("hollow") and _is_mo_site(s)
                )
            )
        )
        if not chosen:
            add(
                first_matching(
                    lambda s: s.geometric_site_type == "bridge" and _is_mo_site(s)
                )
            )
        if not chosen:
            add(first_matching(lambda s: s.local_chemistry_class.startswith("hollow")))
        if not chosen:
            add(ordered[0] if ordered else None)
        limit = settings.max_O_sites
    else:
        raise ValueError(f"no site plan for adsorbate {adsorbate!r}")

    return chosen[:limit]


# --- Oxygen coverage -------------------------------------------------------


def oxygen_atom_count(target_fraction: float, n_top_sites: int, minimum: int) -> int:
    """Integer O count nearest a target coverage, at least `minimum`."""
    return max(minimum, int(round(target_fraction * n_top_sites)))


def greedy_spaced_sites(
    atoms: Atoms,
    sites: list[AdsorptionSiteRecord],
    *,
    count: int,
    min_separation_A: float,
) -> list[AdsorptionSiteRecord]:
    """Pick `count` well-separated sites, preferring Mo-containing ones.

    Deterministic: the first pick is the highest-preference site, and each
    subsequent pick maximizes the minimum periodic distance to the already
    chosen set, subject to the separation floor where achievable.
    """
    if count <= 0 or not sites:
        return []
    ordered = sorted(
        sites, key=lambda s: (-s.n_local_Mo, s.selection_priority, s.site_id)
    )
    chosen = [ordered[0]]
    remaining = [s for s in ordered[1:]]

    def separation(candidate: AdsorptionSiteRecord) -> float:
        point = np.array([candidate.x_A, candidate.y_A, candidate.z_A])
        return min(
            float(
                np.linalg.norm(
                    _minimum_image_vector(atoms, point, np.array([s.x_A, s.y_A, s.z_A]))
                )
            )
            for s in chosen
        )

    while len(chosen) < count and remaining:
        scored = sorted(
            remaining, key=lambda s: (-separation(s), s.selection_priority, s.site_id)
        )
        far_enough = [s for s in scored if separation(s) >= min_separation_A]
        pick = far_enough[0] if far_enough else scored[0]
        chosen.append(pick)
        remaining.remove(pick)
    return chosen


def _minimum_image_vector(atoms: Atoms, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cell = atoms.get_cell().array
    delta = b - a
    best = delta
    best_norm = float(np.linalg.norm(delta))
    for na in (-1, 0, 1):
        for nb in (-1, 0, 1):
            shifted = delta + na * cell[0] + nb * cell[1]
            norm = float(np.linalg.norm(shifted))
            if norm < best_norm:
                best, best_norm = shifted, norm
    return np.asarray(best, dtype=float)


# --- Volmer water-dissociation pair ---------------------------------------


def select_volmer_sites(
    atoms: Atoms, sites: list[AdsorptionSiteRecord], config: SurfaceEnsembleConfig
) -> tuple[AdsorptionSiteRecord, AdsorptionSiteRecord] | None:
    """(water/OH site, H partner site) for one representative Volmer pair.

    Heuristic, explicitly NOT a claim about the minimum-energy pathway:
    prefer a Mo-containing site for the water/OH and an adjacent
    Ni-containing site for the dissociated H.
    """
    if len(sites) < 2:
        return None
    volmer = config.volmer
    ordered = sorted(sites, key=lambda s: (s.selection_priority, s.site_id))

    water_site = None
    if volmer.prefer_mo_site_for_water:
        water_site = next((s for s in ordered if _is_mo_site(s)), None)
    if water_site is None:
        water_site = ordered[0]

    water_point = np.array([water_site.x_A, water_site.y_A, water_site.z_A])
    candidates = []
    for site in ordered:
        if site.site_id == water_site.site_id:
            continue
        point = np.array([site.x_A, site.y_A, site.z_A])
        distance = float(
            np.linalg.norm(_minimum_image_vector(atoms, water_point, point))
        )
        if (
            volmer.h_partner_min_separation_A
            <= distance
            <= volmer.h_partner_max_separation_A
        ):
            candidates.append((site.n_local_Ni == 0, distance, site.site_id, site))

    if not candidates:
        # No site inside the preferred window: take the FARTHEST available
        # site rather than an arbitrary one, so the dissociated H* does not
        # start on top of the hydroxyl it came from.
        fallback = [
            (
                -float(
                    np.linalg.norm(
                        _minimum_image_vector(
                            atoms, water_point, np.array([s.x_A, s.y_A, s.z_A])
                        )
                    )
                ),
                s.site_id,
                s,
            )
            for s in ordered
            if s.site_id != water_site.site_id
        ]
        if not fallback:
            return None
        fallback.sort(key=lambda item: (item[0], item[1]))
        return water_site, fallback[0][2]
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return water_site, candidates[0][3]


def _min_internal_separation(placements: list[tuple[str, np.ndarray]]) -> float:
    """Smallest distance between atoms of DIFFERENT adsorbate fragments.

    Bonds inside one fragment (an OH, a water) are intended geometry; only
    contacts between separate fragments matter here.
    """
    import itertools

    best = float("inf")
    for (symbol_a, a), (symbol_b, b) in itertools.combinations(placements, 2):
        del symbol_a, symbol_b
        best = min(best, float(np.linalg.norm(np.asarray(a) - np.asarray(b))))
    return best


def select_volmer_pair_with_geometry(
    atoms: Atoms, sites: list[AdsorptionSiteRecord], config: SurfaceEnsembleConfig
) -> tuple[AdsorptionSiteRecord, AdsorptionSiteRecord] | VolmerSelectionFailure:
    """Pick a Volmer (water, H partner) pair that is also geometrically sane.

    Site-to-site distance alone is not sufficient: the hydroxyl hydrogen and
    the dissociated H* are offset from their sites, so a nominally
    acceptable site separation can still put the two hydrogens too close.
    Candidates are therefore tried in preference order and the first whose
    resulting FINAL geometry clears the nonbonded floor is accepted.

    Returns a `VolmerSelectionFailure` -- never a forced or invented pair --
    when no partner works, distinguishing an outright shortage of catalogued
    sites from a heuristic that found no compatible partner among sites that
    do exist (e.g. an all-Mo top layer with no Ni-containing site for the
    preferred mixed Ni-Mo final state).
    """
    site_classes = sorted({s.local_chemistry_class for s in sites})
    if len(sites) < 2:
        return VolmerSelectionFailure(
            reason_code="too_few_sites", n_sites=len(sites), site_classes=site_classes
        )

    selection = select_volmer_sites(atoms, sites, config)
    if selection is None:  # pragma: no cover - guarded by the len check above
        return VolmerSelectionFailure(
            reason_code="too_few_sites", n_sites=len(sites), site_classes=site_classes
        )
    water_site, preferred = selection

    ordered = [preferred] + [
        site
        for site in sorted(sites, key=lambda s: (s.selection_priority, s.site_id))
        if site.site_id not in {water_site.site_id, preferred.site_id}
    ]
    for partner in ordered:
        _initial, final = volmer_placements(
            water_site=water_site, h_site=partner, config=config
        )
        # The hydroxyl's own O-H bond is intramolecular; compare the H* to
        # the OH fragment instead of every pair blindly.
        hydroxyl = final[:2]
        hydrogen = final[2:]
        separation = min(
            float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
            for _sa, a in hydroxyl
            for _sb, b in hydrogen
        )
        if separation >= config.sanity.min_nonbonded_A:
            return water_site, partner
    return VolmerSelectionFailure(
        reason_code="no_compatible_pair", n_sites=len(sites), site_classes=site_classes
    )


def reaction_pair_id(parent_structure_id: str, kind: str) -> str:
    payload = json.dumps(
        {"parent": parent_structure_id, "kind": kind},
        sort_keys=True,
        separators=(",", ":"),
    )
    return "rxn_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def volmer_placements(
    *,
    water_site: AdsorptionSiteRecord,
    h_site: AdsorptionSiteRecord,
    config: SurfaceEnsembleConfig,
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    """(initial, final) placements with identical elemental composition.

    initial: one molecular H2O at the water site.
    final:   the SAME O and 2 H redistributed into surface OH* + H*.
    """
    # Orient both the molecular water and the product OH AWAY from the H*
    # partner site, so the hydroxyl hydrogen and the dissociated hydrogen do
    # not start on top of each other.
    away_azimuth = math.degrees(
        math.atan2(water_site.y_A - h_site.y_A, water_site.x_A - h_site.x_A)
    )
    initial = build_adsorbate_placements(
        adsorbate="H2O", site=water_site, config=config, azimuth_deg=away_azimuth
    )
    hydroxyl = build_adsorbate_placements(
        adsorbate="OH", site=water_site, config=config, azimuth_deg=away_azimuth
    )
    hydrogen = build_adsorbate_placements(adsorbate="H", site=h_site, config=config)
    final = [*hydroxyl, *hydrogen]

    initial_species = sorted(symbol for symbol, _ in initial)
    final_species = sorted(symbol for symbol, _ in final)
    if initial_species != final_species:  # pragma: no cover - guarded by tests
        raise ValueError(
            f"Volmer pair composition mismatch: {initial_species} vs {final_species}"
        )
    return initial, final


def min_distance_to_metals(atoms: Atoms, point: np.ndarray) -> float:
    """Smallest periodic distance from a point to any metal atom."""
    from presage.ensemble.surface.layers import metal_indices

    return min(
        minimum_image_distance(atoms, point, index) for index in metal_indices(atoms)
    )
