"""Deterministic adsorption-site catalog for the catalytic-core surfaces.

Geometric candidates come from pymatgen's public `AdsorbateSiteFinder`
(ontop / bridge / hollow). PRESAGE then classifies each candidate by its
LOCAL CHEMISTRY (which top-layer Ni/Mo atoms coordinate it), because on a
Ni-Mo alloy the chemical identity of the ensemble matters far more than the
bare geometric label.

Up to `adsorption_sites.representatives_per_site_class` representatives
are retained per local-chemistry class per surface, chosen
deterministically; the field defaults to 1, which is the frozen v1
catalog. PRESAGE never claims a retained site is the lowest-energy site of
its class.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pymatgen.core
from ase import Atoms
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from pymatgen.core.surface import Slab
from pymatgen.io.ase import AseAtomsAdaptor

from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.records import AdsorptionSiteRecord

SITE_SOURCE_LIBRARY = "pymatgen.analysis.adsorption.AdsorbateSiteFinder"
SITE_SOURCE_VERSION = pymatgen.core.__version__

_GEOMETRIC_TYPES = ("ontop", "bridge", "hollow")


def _as_pymatgen_slab(atoms: Atoms, miller: tuple[int, int, int]) -> Slab:
    structure = AseAtomsAdaptor.get_structure(atoms)
    return Slab(
        structure.lattice,
        structure.species,
        structure.frac_coords,
        miller_index=miller,
        oriented_unit_cell=structure,
        shift=0.0,
        scale_factor=np.eye(3),
        site_properties=structure.site_properties,
    )


def minimum_image_distance(atoms: Atoms, point: np.ndarray, index: int) -> float:
    """Full 3D distance from a site point to an atom under xy periodicity.

    The distance must be 3D, not in-plane: a site sits ~2 A ABOVE its
    coordinating ensemble, so an in-plane-only cutoff would count every
    lateral neighbour and report an ontop site as 3-coordinated.
    """
    cell = atoms.get_cell().array
    delta = atoms.get_positions()[index] - point
    best = float("inf")
    for na in (-1, 0, 1):
        for nb in (-1, 0, 1):
            shifted = delta + na * cell[0] + nb * cell[1]
            best = min(best, float(np.linalg.norm(shifted)))
    return best


def surface_metal_indices(
    atoms: Atoms, layers: list[list[int]], z_window_A: float
) -> list[int]:
    """Metal atoms an adsorbate actually sees.

    Not simply the topmost detected layer: finely layered ordered slabs
    split the chemically exposed surface across several thin z-levels, so
    the outermost layer alone can miss the Mo an adsorbate coordinates.
    """
    positions = atoms.get_positions()
    candidates = [i for layer in layers for i in layer]
    z_max = max(positions[i][2] for i in candidates)
    return [i for i in candidates if positions[i][2] >= z_max - z_window_A]


def _coordinating_metals(
    atoms: Atoms, point: np.ndarray, surface_indices: list[int], radius_A: float
) -> list[int]:
    """Surface metal atoms coordinating a site, nearest first."""
    scored = [
        (minimum_image_distance(atoms, point, index), index)
        for index in surface_indices
    ]
    within = sorted(
        (distance, index) for distance, index in scored if distance <= radius_A
    )
    if not within:
        # Degenerate geometry: keep the single nearest atom so the site is
        # still classifiable rather than silently dropped.
        within = [min(scored)]
    return [index for _distance, index in within]


def minimum_image_xy_distance(cell: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """In-plane (xy) periodic minimum-image distance between two points.

    Site distinctness is an IN-PLANE question: two candidates of one local
    chemistry class sit at the same height above the same surface, so a 3D
    distance would only add the z noise of the finder offset.
    """
    delta = np.asarray(b, dtype=float)[:2] - np.asarray(a, dtype=float)[:2]
    best = float("inf")
    for na in (-1, 0, 1):
        for nb in (-1, 0, 1):
            shifted = delta + na * cell[0][:2] + nb * cell[1][:2]
            best = min(best, float(np.linalg.norm(shifted)))
    return best


def select_class_representatives(
    *,
    candidates: list[dict[str, Any]],
    cell: np.ndarray,
    limit: int,
    min_separation_A: float,
) -> list[dict[str, Any]]:
    """Up to `limit` genuinely distinct members of ONE local chemistry class.

    `candidates` must already be in the deterministic canonical rank order
    (lowest rounded (x, y, z) first), so `candidates[0]` is exactly the
    single representative frozen v1 retained. That candidate is always
    representative 0.

    Further representatives are taken greedily in the same rank order, and
    only if they clear `min_separation_A` from EVERY already-selected
    representative under the in-plane periodic minimum image. That single
    rule does all three jobs at once: it rejects exact duplicates, it
    rejects periodic images of an already-selected site (their minimum
    image distance is 0), and it rejects near-coincident candidates that
    would be the same adsorption environment twice.

    The count is an UPPER BOUND. A class whose only other members sit
    inside the separation floor yields exactly one representative; nothing
    is fabricated to reach `limit`.
    """
    if not candidates:
        return []
    selected = [candidates[0]]
    if limit <= 1:
        return selected
    for candidate in candidates[1:]:
        if len(selected) >= limit:
            break
        point = np.asarray(candidate["point"], dtype=float)
        if all(
            minimum_image_xy_distance(
                cell, point, np.asarray(chosen["point"], dtype=float)
            )
            >= min_separation_A
            for chosen in selected
        ):
            selected.append(candidate)
    return selected


def classify_site(species: list[str]) -> str:
    """Local-chemistry class, e.g. `ontop_Mo`, `bridge_NiMo`, `hollow_Ni2Mo`.

    Derived from the ACTUAL coordinating ensemble rather than from
    pymatgen's geometric label. On corrugated ordered slabs a nominally
    "hollow" candidate can genuinely coordinate a different number of
    surface atoms, and a class name that contradicted `n_local_Ni` /
    `n_local_Mo` would be worse than useless downstream. The geometric
    label is still recorded separately as `geometric_site_type`.
    """
    n_mo = species.count("Mo")
    n_ni = species.count("Ni")
    total = n_ni + n_mo
    if total <= 1:
        return f"ontop_{'Mo' if n_mo else 'Ni'}"
    if total == 2:
        if n_mo == 2:
            return "bridge_MoMo"
        return "bridge_NiMo" if n_mo == 1 else "bridge_NiNi"
    if total == 3:
        if n_mo == 0:
            return "hollow_Ni3"
        if n_mo == 1:
            return "hollow_Ni2Mo"
        if n_mo == 2:
            return "hollow_NiMo2"
        return "hollow_Mo3"
    # Higher-coordination ensembles on corrugated surfaces: stay truthful.
    parts = []
    if n_ni:
        parts.append(f"Ni{n_ni}")
    if n_mo:
        parts.append(f"Mo{n_mo}")
    return "hollow_" + "".join(parts)


def _site_id(parent_structure_id: str, class_name: str, point: np.ndarray) -> str:
    payload = json.dumps(
        {
            "parent": parent_structure_id,
            "class": class_name,
            "xyz": [round(float(v), 6) for v in point],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "site_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def enumerate_site_candidates(
    *,
    atoms: Atoms,
    parent_structure_id: str,
    miller: tuple[int, int, int],
    layers: list[list[int]],
    config: SurfaceEnsembleConfig,
) -> list[AdsorptionSiteRecord]:
    """Every classified geometric candidate, WITHOUT per-class thinning.

    The recorded catalog keeps one representative per local-chemistry class,
    which is the right granularity for single-adsorbate states. Multi-atom
    placements (oxygen coverage) need a richer pool: a 4x4 fcc(111) surface
    has ~32 hollow sites, and forcing 4 oxygens onto <=8 class
    representatives would cluster them artificially.
    """
    site_config = config.adsorption_sites
    slab = _as_pymatgen_slab(atoms, miller)
    finder = AdsorbateSiteFinder(slab)
    found = finder.find_adsorption_sites(
        distance=site_config.finder_distance_A,
        positions=tuple(site_config.site_positions),
        symm_reduce=site_config.symm_reduce,
        near_reduce=site_config.near_reduce,
        no_obtuse_hollow=site_config.no_obtuse_hollow,
    )
    surface_indices = surface_metal_indices(
        atoms, layers, site_config.surface_z_window_A
    )
    symbols = atoms.get_chemical_symbols()
    cell = atoms.get_cell().array
    inverse = np.linalg.inv(cell[:2, :2].T)

    records: list[AdsorptionSiteRecord] = []
    for geometric_type in _GEOMETRIC_TYPES:
        for raw_point in found.get(geometric_type, []):
            point = np.asarray(raw_point, dtype=float)
            neighbours = _coordinating_metals(
                atoms, point, surface_indices, site_config.neighbour_radius_A
            )
            species = [symbols[i] for i in neighbours]
            class_name = classify_site(species)
            frac_xy = inverse @ point[:2]
            records.append(
                AdsorptionSiteRecord(
                    site_id=_site_id(parent_structure_id, class_name, point),
                    parent_surface_structure_id=parent_structure_id,
                    geometric_site_type=geometric_type,
                    local_chemistry_class=class_name,
                    x_A=float(point[0]),
                    y_A=float(point[1]),
                    z_A=float(point[2]),
                    frac_x=float(frac_xy[0] % 1.0),
                    frac_y=float(frac_xy[1] % 1.0),
                    nearby_metal_indices_json=json.dumps([int(i) for i in neighbours]),
                    nearby_metal_species_json=json.dumps(species),
                    n_local_Ni=species.count("Ni"),
                    n_local_Mo=species.count("Mo"),
                    coordination_count=len(neighbours),
                    selection_priority=0,
                    source_library=SITE_SOURCE_LIBRARY,
                    source_library_version=SITE_SOURCE_VERSION,
                )
            )
    return sorted(
        records,
        key=lambda r: (r.local_chemistry_class, round(r.x_A, 6), round(r.y_A, 6)),
    )


def build_site_catalog(
    *,
    atoms: Atoms,
    parent_structure_id: str,
    miller: tuple[int, int, int],
    layers: list[list[int]],
    config: SurfaceEnsembleConfig,
) -> list[AdsorptionSiteRecord]:
    """Enumerate, classify, and deterministically thin adsorption sites.

    Thinning happens on two independent axes, and neither changes what a
    local chemistry class IS:

    * across classes -- at most `max_classes_per_surface`, in the
      configured `class_priority` order (unchanged);
    * within a class -- at most `representatives_per_site_class` genuinely
      distinct members, the first of which is exactly the single site v1
      retained. The field defaults to 1, so the frozen v1 catalog is
      reproduced site-for-site and ID-for-ID.
    """
    site_config = config.adsorption_sites
    slab = _as_pymatgen_slab(atoms, miller)
    finder = AdsorbateSiteFinder(slab)
    found = finder.find_adsorption_sites(
        distance=site_config.finder_distance_A,
        positions=tuple(site_config.site_positions),
        symm_reduce=site_config.symm_reduce,
        near_reduce=site_config.near_reduce,
        no_obtuse_hollow=site_config.no_obtuse_hollow,
    )

    surface_indices = surface_metal_indices(
        atoms, layers, site_config.surface_z_window_A
    )
    symbols = atoms.get_chemical_symbols()
    cell = atoms.get_cell().array
    inverse = np.linalg.inv(cell[:2, :2].T)

    # class -> every candidate of that class, keyed by the same stable
    # canonical coordinate rule v1 used to pick its single best.
    pools: dict[str, list[tuple[tuple[float, float, float], dict[str, Any]]]] = {}

    for geometric_type in _GEOMETRIC_TYPES:
        for raw_point in found.get(geometric_type, []):
            point = np.asarray(raw_point, dtype=float)
            neighbours = _coordinating_metals(
                atoms, point, surface_indices, site_config.neighbour_radius_A
            )
            species = [symbols[i] for i in neighbours]
            class_name = classify_site(species)
            # Canonical, deterministic rank key: lowest (x, y, z) first.
            key = (
                round(float(point[0]), 6),
                round(float(point[1]), 6),
                round(float(point[2]), 6),
            )
            payload: dict[str, Any] = {
                "geometric_site_type": geometric_type,
                "point": point,
                "neighbours": neighbours,
                "species": species,
            }
            pools.setdefault(class_name, []).append((key, payload))

    priority = {name: rank for rank, name in enumerate(site_config.class_priority)}
    ranked = sorted(
        pools.items(),
        key=lambda item: (priority.get(item[0], len(priority)), item[0]),
    )[: site_config.max_classes_per_surface]

    records: list[AdsorptionSiteRecord] = []
    for rank, (class_name, pool) in enumerate(ranked):
        candidates = [payload for _key, payload in sorted(pool, key=lambda p: p[0])]
        representatives = select_class_representatives(
            candidates=candidates,
            cell=cell,
            limit=site_config.representatives_per_site_class,
            min_separation_A=site_config.representative_min_separation_A,
        )
        for representative_index, payload in enumerate(representatives):
            point = np.asarray(payload["point"], dtype=float)
            neighbours = list(payload["neighbours"])
            species = list(payload["species"])
            frac_xy = inverse @ point[:2]
            records.append(
                AdsorptionSiteRecord(
                    site_id=_site_id(parent_structure_id, class_name, point),
                    parent_surface_structure_id=parent_structure_id,
                    geometric_site_type=str(payload["geometric_site_type"]),
                    local_chemistry_class=class_name,
                    x_A=float(point[0]),
                    y_A=float(point[1]),
                    z_A=float(point[2]),
                    frac_x=float(frac_xy[0] % 1.0),
                    frac_y=float(frac_xy[1] % 1.0),
                    nearby_metal_indices_json=json.dumps([int(i) for i in neighbours]),
                    nearby_metal_species_json=json.dumps(species),
                    n_local_Ni=species.count("Ni"),
                    n_local_Mo=species.count("Mo"),
                    coordination_count=len(neighbours),
                    selection_priority=rank,
                    representative_index=representative_index,
                    source_library=SITE_SOURCE_LIBRARY,
                    source_library_version=SITE_SOURCE_VERSION,
                )
            )
    return records
