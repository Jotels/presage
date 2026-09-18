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


def catalog_order(sites: list[AdsorptionSiteRecord]) -> list[AdsorptionSiteRecord]:
    """The canonical deterministic order of a site catalog.

    Class priority first, then representative index inside a class, then
    the site ID. Representative 0 of a class therefore always precedes its
    further representatives, so every selection that takes "the first
    matching site" keeps choosing exactly what a single-representative
    (frozen v1) catalog offered.
    """
    return sorted(
        sites, key=lambda s: (s.selection_priority, s.representative_index, s.site_id)
    )


def select_site_classes_for_adsorbate(
    adsorbate: str, sites: list[AdsorptionSiteRecord], config: SurfaceEnsembleConfig
) -> list[str]:
    """The local chemistry CLASSES one adsorbate is placed on.

    The plan is chemical, so it is expressed over classes; how many
    distinct representatives of a chosen class the catalog holds is a
    separate axis (`representatives_per_site_class`) and must not change
    which classes are chosen. `max_*_sites` is therefore a cap on the
    number of CLASSES -- with one representative per class that is
    identical, site for site and in the same order, to the frozen v1
    selection.
    """
    settings = config.adsorbates
    ordered = catalog_order(sites)
    available = {site.local_chemistry_class for site in sites}

    def first_matching(predicate: Any) -> str | None:
        return next((s.local_chemistry_class for s in ordered if predicate(s)), None)

    chosen: list[str] = []

    def add(class_name: str | None) -> None:
        if class_name is None or class_name not in available:
            return
        if class_name not in chosen:
            chosen.append(class_name)

    if adsorbate == "H":
        add("ontop_Ni")
        add("ontop_Mo")
        add("bridge_NiMo")
        add(first_matching(lambda s: s.local_chemistry_class.startswith("hollow")))
        limit = settings.max_H_sites
    elif adsorbate == "OH":
        add("ontop_Ni")
        add("ontop_Mo")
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
            add(ordered[0].local_chemistry_class if ordered else None)
        limit = settings.max_O_sites
    else:
        raise ValueError(f"no site plan for adsorbate {adsorbate!r}")

    return chosen[:limit]


def select_sites_for_adsorbate(
    adsorbate: str, sites: list[AdsorptionSiteRecord], config: SurfaceEnsembleConfig
) -> list[AdsorptionSiteRecord]:
    """A compact, site-diverse selection rather than every adsorbate on
    every site class.

    Each chosen class contributes EVERY representative the catalog retained
    for it, in representative order. With the default one representative
    per class this is byte-identical to the frozen v1 selection.
    """
    by_class: dict[str, list[AdsorptionSiteRecord]] = {}
    for site in catalog_order(sites):
        by_class.setdefault(site.local_chemistry_class, []).append(site)
    return [
        site
        for class_name in select_site_classes_for_adsorbate(adsorbate, sites, config)
        for site in by_class[class_name]
    ]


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


def _water_site_order(
    sites: list[AdsorptionSiteRecord], config: SurfaceEnsembleConfig
) -> list[AdsorptionSiteRecord]:
    """Water/OH sites in the v1 preference order, generalized to a ranking.

    v1 took "the first Mo-containing site in catalog order, else the first
    catalogued site". That is exactly the head of this ranking, so water
    site 0 is unchanged; the ranking merely says what comes after it.
    """
    prefer_mo = config.volmer.prefer_mo_site_for_water
    return sorted(
        catalog_order(sites),
        key=lambda s: (
            0 if (prefer_mo and _is_mo_site(s)) else 1,
            s.selection_priority,
            s.representative_index,
            s.site_id,
        ),
    )


def _partner_order(
    atoms: Atoms,
    water_site: AdsorptionSiteRecord,
    sites: list[AdsorptionSiteRecord],
    config: SurfaceEnsembleConfig,
) -> list[AdsorptionSiteRecord]:
    """H-partner sites for one water site, in the v1 preference order.

    Exactly v1's two-step heuristic, made explicit as a full ranking:

    1. the PREFERRED partner -- a site inside the configured separation
       window, Ni-containing first and then nearest; or, when the window
       is empty, the FARTHEST site, so the dissociated H* never starts on
       top of the hydroxyl it came from;
    2. then every remaining site in catalog order.

    v1 tried the preferred partner and then walked the same remaining
    order until the final geometry cleared the nonbonded floor, so this
    list reproduces its choice as element 0 of the accepted subsequence.
    """
    volmer = config.volmer
    ordered = catalog_order(sites)
    water_point = np.array([water_site.x_A, water_site.y_A, water_site.z_A])
    others = [s for s in ordered if s.site_id != water_site.site_id]

    def distance(site: AdsorptionSiteRecord) -> float:
        point = np.array([site.x_A, site.y_A, site.z_A])
        return float(np.linalg.norm(_minimum_image_vector(atoms, water_point, point)))

    in_window = [
        (site.n_local_Ni == 0, distance(site), site.site_id, site)
        for site in others
        if volmer.h_partner_min_separation_A
        <= distance(site)
        <= volmer.h_partner_max_separation_A
    ]
    if in_window:
        in_window.sort(key=lambda item: (item[0], item[1], item[2]))
        preferred = in_window[0][3]
    else:
        fallback = sorted(
            ((-distance(site), site.site_id, site) for site in others),
            key=lambda item: (item[0], item[1]),
        )
        if not fallback:
            return []
        preferred = fallback[0][2]
    return [preferred] + [s for s in others if s.site_id != preferred.site_id]


def select_volmer_sites(
    atoms: Atoms, sites: list[AdsorptionSiteRecord], config: SurfaceEnsembleConfig
) -> tuple[AdsorptionSiteRecord, AdsorptionSiteRecord] | None:
    """(water/OH site, H partner site) for one representative Volmer pair.

    Heuristic, explicitly NOT a claim about the minimum-energy pathway:
    prefer a Mo-containing site for the water/OH and an adjacent
    Ni-containing site for the dissociated H. Geometry is NOT checked here;
    `select_volmer_pairs_with_geometry` does that.
    """
    if len(sites) < 2:
        return None
    water_site = _water_site_order(sites, config)[0]
    partners = _partner_order(atoms, water_site, sites, config)
    if not partners:
        return None
    return water_site, partners[0]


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


def volmer_pair_geometry_ok(
    *,
    water_site: AdsorptionSiteRecord,
    h_site: AdsorptionSiteRecord,
    config: SurfaceEnsembleConfig,
) -> bool:
    """Whether one candidate pair's FINAL geometry clears the contact floor.

    Site-to-site distance alone is not sufficient: the hydroxyl hydrogen
    and the dissociated H* are offset from their sites, so a nominally
    acceptable site separation can still put the two hydrogens too close.
    Every pair -- the first and every further one -- passes through exactly
    this gate; none is ever waived to reach a requested pair count.
    """
    _initial, final = volmer_placements(
        water_site=water_site, h_site=h_site, config=config
    )
    # The hydroxyl's own O-H bond is intramolecular; compare the H* to the
    # OH fragment instead of every pair blindly.
    hydroxyl = final[:2]
    hydrogen = final[2:]
    separation = min(
        float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
        for _sa, a in hydroxyl
        for _sb, b in hydrogen
    )
    return separation >= config.sanity.min_nonbonded_A


# Candidate site coordinates are compared at this many decimals (1e-3 A)
# when deciding whether two pairs are the same underlying pair expressed
# twice rather than independent coverage. It is a numerical-identity
# tolerance only: genuine site distinctness is governed by
# `adsorption_sites.representative_min_separation_A`, three orders of
# magnitude above it.
_PAIR_COINCIDENCE_DIGITS = 3


def _pair_identity(
    water_site: AdsorptionSiteRecord, h_site: AdsorptionSiteRecord
) -> frozenset[tuple[str, float, float, float]]:
    """Order-free identity of a candidate pair.

    A frozenset, so (A water, B partner) and (B water, A partner) collapse
    to ONE pair: the same two sites with the roles swapped is the same
    underlying site pair under the current representation, not a second
    independent one. Coordinates are rounded so two catalog entries that
    coincide numerically also collapse.
    """
    return frozenset(
        (
            site.local_chemistry_class,
            round(float(site.x_A), _PAIR_COINCIDENCE_DIGITS),
            round(float(site.y_A), _PAIR_COINCIDENCE_DIGITS),
            round(float(site.z_A), _PAIR_COINCIDENCE_DIGITS),
        )
        for site in (water_site, h_site)
    )


def _placement_identity(
    placements: list[tuple[str, np.ndarray]],
) -> tuple[tuple[str, float, float, float], ...]:
    """Order-free numerical identity of one realized endpoint geometry."""
    return tuple(
        sorted(
            (
                symbol,
                round(float(point[0]), _PAIR_COINCIDENCE_DIGITS),
                round(float(point[1]), _PAIR_COINCIDENCE_DIGITS),
                round(float(point[2]), _PAIR_COINCIDENCE_DIGITS),
            )
            for symbol, point in placements
        )
    )


def _endpoint_identities(
    water_site: AdsorptionSiteRecord,
    h_site: AdsorptionSiteRecord,
    config: SurfaceEnsembleConfig,
) -> tuple[
    tuple[tuple[str, float, float, float], ...],
    tuple[tuple[str, float, float, float], ...],
]:
    """The (initial, final) geometries one candidate pair actually builds.

    Two pairs with different site pairs can still REALIZE the same
    endpoint. The initial state is an intact H2O on the water site
    oriented away from the H partner, so two partners that are COLLINEAR
    with the water site produce a byte-identical initial endpoint even
    though the pairs are different site pairs. A pair is persisted as two
    endpoint structures, so such a collision cannot be written: the
    colliding endpoint is dropped as an exact duplicate and the pair is
    left with only one half, which is not a usable reaction pair.
    """
    initial, final = volmer_placements(
        water_site=water_site, h_site=h_site, config=config
    )
    return _placement_identity(initial), _placement_identity(final)


def _ranked_valid_pairs(
    atoms: Atoms,
    sites: list[AdsorptionSiteRecord],
    config: SurfaceEnsembleConfig,
) -> tuple[
    list[tuple[AdsorptionSiteRecord, AdsorptionSiteRecord]],
    list[AdsorptionSiteRecord],
]:
    """Every valid, deduplicated candidate pair of one catalog, best first.

    The ranking is purely the v1 scientific heuristic -- water sites in
    Mo-first catalog order, partners in the separation-window order of
    `_partner_order` -- lexicographic in (water rank, partner rank).
    Reversed, coincident and otherwise equivalent duplicates collapse via
    `_pair_identity`, and every surviving pair has cleared the unchanged
    geometry gate. NOTHING re-ranks this list afterwards: pair diversity is
    not a scientific criterion here, so a pair is never demoted for
    sharing a site with another pair.

    Returns the ranking together with the water-site order it was built
    from, because the EXISTENCE rule is stated in terms of the preferred
    water site.
    """
    water_order = _water_site_order(sites, config)
    ranked: list[tuple[AdsorptionSiteRecord, AdsorptionSiteRecord]] = []
    seen: set[frozenset[tuple[str, float, float, float]]] = set()
    for water_site in water_order:
        for partner in _partner_order(atoms, water_site, sites, config):
            identity = _pair_identity(water_site, partner)
            if len(identity) < 2 or identity in seen:
                continue
            if not volmer_pair_geometry_ok(
                water_site=water_site, h_site=partner, config=config
            ):
                continue
            seen.add(identity)
            ranked.append((water_site, partner))
    return ranked, water_order


def _v1_best_pair(
    atoms: Atoms,
    sites: list[AdsorptionSiteRecord],
    config: SurfaceEnsembleConfig,
) -> tuple[AdsorptionSiteRecord, AdsorptionSiteRecord] | None:
    """The single pair the frozen v1 logic selects from `sites`, or None.

    EXISTENCE is decided exactly as v1 decided it: by the PREFERRED water
    site alone. If the site the heuristic wants the water on admits no
    geometrically acceptable H partner, this catalog has no Volmer pair --
    v1 never quietly demoted the water to a less-preferred site to
    manufacture one. Because the ranking is lexicographic in (water rank,
    partner rank), that is exactly the condition that the best-ranked
    candidate sits on the preferred water site.
    """
    if len(sites) < 2:
        return None
    ranked, water_order = _ranked_valid_pairs(atoms, sites, config)
    if not ranked or ranked[0][0].site_id != water_order[0].site_id:
        return None
    return ranked[0]


def select_volmer_pairs_with_geometry(
    atoms: Atoms,
    sites: list[AdsorptionSiteRecord],
    config: SurfaceEnsembleConfig,
    *,
    max_pairs: int = 1,
) -> list[tuple[AdsorptionSiteRecord, AdsorptionSiteRecord]] | VolmerSelectionFailure:
    """Up to `max_pairs` DISTINCT, individually valid Volmer site pairs.

    EXPANSION, NOT REDEFINITION. Pair 0 is pinned to the hypothesis the
    frozen v1 logic selects, and the richer catalog may only ADD pairs
    after it:

    1. the canonical v1 subcatalog is the `representative_index == 0`
       sites -- exactly the catalog a frozen single-representative run
       produced;
    2. the unchanged v1 single-pair logic runs on that subcatalog;
    3. if it yields a pair, THAT pair is pair 0, whatever the fuller
       catalog would have ranked first. Enabling
       `adsorption_sites.representatives_per_site_class > 1` therefore
       cannot move, re-partner or re-rank the existing v1 hypothesis;
    4. further pairs are then taken from the FULL catalog ranking, in that
       ranking's own order, skipping pair 0's identity;
    5. only if the canonical subcatalog genuinely admits no valid pair may
       the full catalog supply pair 0 instead -- a surface the richer
       catalog rescues is reported as having a pair, not as a failure.

    Ranking order is never overridden for diversity. Two pairs sharing
    their water site are two different reaction hypotheses -- (water A,
    H C) is not (water A, H B) -- so a higher-ranked valid pair is NEVER
    skipped in favour of a lower-ranked disjoint one. The only thing that
    removes a candidate is genuine equivalence: a reversed or coincident
    site pair, or a pair that REALIZES an endpoint geometry an
    already-selected pair realizes (see `_endpoint_identities`), which
    could not be persisted as an independent pair at all.

    The count is an UPPER BOUND: fewer valid distinct pairs than requested
    are returned as fewer, never padded, and no pair is ever waived past
    the geometry gate to reach it. Returns a `VolmerSelectionFailure` --
    never a forced or invented pair -- when not even one pair works.

    With every axis at its default the catalog is entirely
    representative 0, so the canonical subcatalog IS the full catalog and
    `max_pairs=1` returns precisely the single pair
    `select_volmer_pair_with_geometry` returned before this axis existed.
    """
    if max_pairs <= 0:
        raise ValueError("max_pairs must be positive")
    site_classes = sorted({s.local_chemistry_class for s in sites})
    if len(sites) < 2:
        return VolmerSelectionFailure(
            reason_code="too_few_sites", n_sites=len(sites), site_classes=site_classes
        )

    canonical = _v1_best_pair(
        atoms, [s for s in sites if s.representative_index == 0], config
    )
    ranked, water_order = _ranked_valid_pairs(atoms, sites, config)

    if canonical is not None:
        selected = [canonical]
    else:
        # The representative-0 catalog offers nothing; the richer catalog
        # still may, and a real pair beats an invented failure.
        if not ranked or ranked[0][0].site_id != water_order[0].site_id:
            return VolmerSelectionFailure(
                reason_code="no_compatible_pair",
                n_sites=len(sites),
                site_classes=site_classes,
            )
        selected = [ranked[0]]

    used = {_pair_identity(*selected[0])}
    realized = set(_endpoint_identities(selected[0][0], selected[0][1], config))
    for pair in ranked:
        if len(selected) >= max_pairs:
            break
        identity = _pair_identity(*pair)
        if identity in used:
            continue
        endpoints = _endpoint_identities(pair[0], pair[1], config)
        # Equivalent-duplicate removal, NOT a diversity preference: a pair
        # that realizes an endpoint an already-selected pair realizes
        # cannot be persisted as an independent pair, so it is not
        # additional coverage. Ranking order is untouched -- the next
        # candidate in the SAME order is considered, never a lower-ranked
        # one promoted for being disjoint.
        if any(endpoint in realized for endpoint in endpoints):
            continue
        selected.append(pair)
        used.add(identity)
        realized.update(endpoints)
    return selected


def select_volmer_pair_with_geometry(
    atoms: Atoms, sites: list[AdsorptionSiteRecord], config: SurfaceEnsembleConfig
) -> tuple[AdsorptionSiteRecord, AdsorptionSiteRecord] | VolmerSelectionFailure:
    """The single best Volmer pair -- the unchanged single-pair API.

    A thin compatibility wrapper over `select_volmer_pairs_with_geometry`
    with `max_pairs=1`, kept so every existing caller and every frozen v1
    pathway keeps its exact behaviour.
    """
    selection = select_volmer_pairs_with_geometry(atoms, sites, config, max_pairs=1)
    if isinstance(selection, VolmerSelectionFailure):
        return selection
    return selection[0]


def reaction_pair_id(
    parent_structure_id: str,
    kind: str,
    *,
    pair_index: int = 0,
    packing_index: int = 0,
) -> str:
    """Stable identity of one reaction endpoint pair.

    The two multiplicity axes enter the payload ONLY when they are
    non-zero, so the first pair of the first packing keeps byte-identical
    frozen v1 IDs while every further (pair, packing) realization gets its
    own unambiguous ID. The axes are separate keys, never combined into
    one number, so provenance can be read back per axis.
    """
    payload_fields: dict[str, Any] = {"parent": parent_structure_id, "kind": kind}
    if pair_index:
        payload_fields["pair_index"] = int(pair_index)
    if packing_index:
        payload_fields["packing_index"] = int(packing_index)
    payload = json.dumps(payload_fields, sort_keys=True, separators=(",", ":"))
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
