"""Explicit-water interface precursors.

OC25 is trained on explicit solid-liquid environments, so PR4 carries a
small explicit-water family. These are deterministic, randomized,
low-overlap INITIAL interface states -- `explicit_water_precursor` -- and
are deliberately NOT called equilibrated solvent: no molecular dynamics or
equilibration has been run. OC25 itself contains off-equilibrium solvent
configurations, so an unequilibrated starting interface is an intentional,
in-distribution hypothesis rather than a defect.

No K+, OH-, counterions, electric field, surface charge, or electrode
potential is added; potential/pH treatment belongs to later work.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from ase import Atoms

from presage.ensemble.composition import derive_seed
from presage.ensemble.surface.adsorbates import attach, water_positions
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.layers import metal_indices

# Water molar mass (g/mol) and Avogadro's number, for density <-> count.
WATER_MOLAR_MASS = 18.015
AVOGADRO = 6.02214076e23
# g/cm^3 -> molecules/Angstrom^3
_DENSITY_TO_NUMBER_DENSITY = AVOGADRO / WATER_MOLAR_MASS * 1.0e-24


class WaterPackingError(RuntimeError):
    """Raised when the solvent region cannot be packed without overlaps."""


def number_density_per_A3(density_g_cm3: float) -> float:
    return density_g_cm3 * _DENSITY_TO_NUMBER_DENSITY


def water_count_for(
    *, surface_area_A2: float, thickness_A: float, density_g_cm3: float
) -> int:
    """Molecule count derived from area x thickness x number density.

    Deliberately derived per surface rather than hardcoded, so different
    facets and cell sizes get physically consistent solvent loadings.
    """
    volume = surface_area_A2 * thickness_A
    return max(1, int(round(volume * number_density_per_A3(density_g_cm3))))


def nominal_density_g_cm3(
    *, n_water: int, surface_area_A2: float, thickness_A: float
) -> float:
    volume = surface_area_A2 * thickness_A
    if volume <= 0:
        return 0.0
    return n_water / volume / _DENSITY_TO_NUMBER_DENSITY


# Sub-seed label for the packing axis. Kept as a module constant because
# the preview generator and the production materializer MUST derive a
# packing index the same way, or "packing 2" would mean two different
# solvent boxes on the two sides of the campaign.
PACKING_SEED_LABEL = "water_packing"


def packing_seed(base_seed: int, packing_index: int) -> int:
    """The deterministic seed of one packing of a parent/state identity.

    Packing 0 IS the base seed: the frozen v1 solvent seed, and therefore
    the frozen v1 geometry, byte for byte. Every further packing index
    derives its own independent seed by SHA256 from that same scientific
    identity (never from `hash()`, never from a counter that depends on
    generation order), so packing k is reproducible from the parent/state
    alone and is a genuinely different realization of the same policy.
    """
    if packing_index < 0:
        raise ValueError("packing_index must be non-negative")
    if packing_index == 0:
        return int(base_seed)
    return derive_seed(base_seed, PACKING_SEED_LABEL, packing_index)


def solvent_region(atoms: Atoms, config: SurfaceEnsembleConfig) -> tuple[float, float]:
    """(z_low, z_high) of the water region above the topmost metal atom."""
    settings = config.explicit_water
    positions = atoms.get_positions()
    top_metal_z = max(positions[i][2] for i in metal_indices(atoms))
    z_low = top_metal_z + settings.lower_offset_above_metal_A
    return z_low, z_low + settings.solvent_thickness_A


def ensure_vacuum_above(
    atoms: Atoms, z_high: float, config: SurfaceEnsembleConfig
) -> Atoms:
    """Extend the cell along z so the solvent keeps real vacuum above it.

    A slab built with 15 A of vacuum does not automatically leave enough
    room for a 6 A water film plus the configured headroom, so the cell is
    extended rather than letting the film touch its own periodic image.
    """
    out: Atoms = atoms.copy()
    out.set_constraint(atoms.constraints[0] if atoms.constraints else None)
    cell = out.get_cell().array.copy()
    required = z_high + config.explicit_water.min_vacuum_above_solvent_A
    if cell[2][2] < required:
        cell[2][2] = required
        out.set_cell(cell, scale_atoms=False)
    return out


def _minimum_image_xy_distance(cell: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    delta = b - a
    best = float("inf")
    for na in (-1, 0, 1):
        for nb in (-1, 0, 1):
            shifted = delta + na * cell[0] + nb * cell[1]
            best = min(best, float(np.linalg.norm(shifted)))
    return best


def pack_water_molecules(
    *,
    atoms: Atoms,
    n_water: int,
    z_low: float,
    z_high: float,
    config: SurfaceEnsembleConfig,
    seed: int,
    keep_out_positions: list[np.ndarray] | None = None,
) -> tuple[list[list[tuple[str, np.ndarray]]], int]:
    """Deterministic random sequential packing of WHOLE water molecules.

    Position and orientation are accepted together: packing oxygens alone
    and orienting afterwards lets two molecules 2.6 A apart point hydrogens
    at each other and produce sub-angstrom H...H contacts. Every candidate
    molecule is therefore checked atom-by-atom (periodic minimum image)
    against all previously placed water atoms and against every metal atom,
    so the packed solvent satisfies the validation floors by construction.

    `keep_out_positions` reserves space for species that will later occupy
    the active site (the adsorbed water / OH / H of a Volmer pair): without
    it, a spectator water packed above the active site would collide with
    the adsorbate that replaces the reactive molecule.

    Raises rather than emitting an overlapping interface.
    """
    settings = config.explicit_water
    sanity = config.sanity
    cell = atoms.get_cell().array
    metal_positions = [atoms.get_positions()[i] for i in metal_indices(atoms)]
    reserved = list(keep_out_positions or [])

    for restart in range(settings.max_restarts + 1):
        rng = np.random.default_rng(derive_seed(seed, "water_restart", restart))
        placed: list[list[tuple[str, np.ndarray]]] = []
        placed_atoms: list[np.ndarray] = []

        for _ in range(n_water):
            for _attempt in range(settings.max_attempts_per_molecule):
                fractional = rng.random(2)
                base = fractional[0] * cell[0] + fractional[1] * cell[1]
                oxygen = np.array([base[0], base[1], float(rng.uniform(z_low, z_high))])
                if any(
                    _minimum_image_xy_distance(cell, oxygen, other)
                    < settings.min_water_oxygen_separation_A
                    for _symbol, other in (
                        (s, p) for mol in placed for s, p in mol if s == "O"
                    )
                ):
                    continue
                molecule = water_positions(
                    oxygen,
                    bond_length_A=config.adsorbates.water_oh_bond_length_A,
                    angle_deg=config.adsorbates.water_hoh_angle_deg,
                    tilt_deg=float(rng.uniform(0.0, 180.0)),
                    azimuth_deg=float(rng.uniform(0.0, 360.0)),
                )
                candidate_positions = [position for _symbol, position in molecule]
                if any(
                    _minimum_image_xy_distance(cell, position, other)
                    < sanity.min_nonbonded_A
                    for position in candidate_positions
                    for other in placed_atoms
                ):
                    continue
                if any(
                    _minimum_image_xy_distance(cell, position, metal)
                    < settings.min_water_metal_separation_A
                    for position in candidate_positions
                    for metal in metal_positions
                ):
                    continue
                if any(
                    _minimum_image_xy_distance(cell, position, blocked)
                    < sanity.min_nonbonded_A
                    for position in candidate_positions
                    for blocked in reserved
                ):
                    continue
                placed.append(molecule)
                placed_atoms.extend(candidate_positions)
                break
            else:
                break

        if len(placed) == n_water:
            return placed, restart

    raise WaterPackingError(
        f"could not pack {n_water} water molecules between z={z_low:.2f} and "
        f"z={z_high:.2f} within {settings.max_restarts + 1} restarts"
    )


def water_molecule_at(
    oxygen: np.ndarray, config: SurfaceEnsembleConfig, rng: np.random.Generator
) -> list[tuple[str, np.ndarray]]:
    """A randomly oriented, physically shaped water molecule."""
    settings = config.adsorbates
    return water_positions(
        oxygen,
        bond_length_A=settings.water_oh_bond_length_A,
        angle_deg=settings.water_hoh_angle_deg,
        tilt_deg=float(rng.uniform(0.0, 180.0)),
        azimuth_deg=float(rng.uniform(0.0, 360.0)),
    )


def build_solvent_seed(
    *,
    atoms: Atoms,
    config: SurfaceEnsembleConfig,
    seed: int,
    keep_out_positions: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Pack one deterministic solvent seed above a catalytic surface."""
    settings = config.explicit_water
    z_low, z_high = solvent_region(atoms, config)
    extended = ensure_vacuum_above(atoms, z_high, config)

    from presage.ensemble.surface.layers import surface_area_A2

    area = surface_area_A2(extended)
    n_water = water_count_for(
        surface_area_A2=area,
        thickness_A=settings.solvent_thickness_A,
        density_g_cm3=settings.target_density_g_cm3,
    )
    molecules, restarts = pack_water_molecules(
        atoms=extended,
        n_water=n_water,
        z_low=z_low,
        z_high=z_high,
        config=config,
        seed=seed,
        keep_out_positions=keep_out_positions,
    )
    oxygens = np.array(
        [
            position
            for molecule in molecules
            for symbol, position in molecule
            if symbol == "O"
        ]
    )
    return {
        "base_atoms": extended,
        "molecules": molecules,
        "oxygens": oxygens,
        "n_water": n_water,
        "restarts": restarts,
        "z_low": z_low,
        "z_high": z_high,
        "surface_area_A2": area,
        "realized_density_g_cm3": nominal_density_g_cm3(
            n_water=n_water,
            surface_area_A2=area,
            thickness_A=settings.solvent_thickness_A,
        ),
    }


def choose_reactive_molecule(solvent: dict[str, Any], active_point: np.ndarray) -> int:
    """Index of the packed water designated as the reactive molecule.

    The molecule closest (periodic, in-plane) to the active site, so the
    spectator set stays as physically untouched as possible.
    """
    cell = solvent["base_atoms"].get_cell().array
    distances = [
        _minimum_image_xy_distance(
            cell,
            np.array([active_point[0], active_point[1], 0.0]),
            np.array([oxygen[0], oxygen[1], 0.0]),
        )
        for oxygen in solvent["oxygens"]
    ]
    return int(np.argmin(distances))


def assemble_solvated(
    solvent: dict[str, Any],
    *,
    reactive_index: int | None = None,
    reactive_placements: list[tuple[str, np.ndarray]] | None = None,
) -> Atoms:
    """Assemble a solvated state.

    Spectator molecules are byte-identical across the clean / initial /
    final states of one solvent seed; only the designated reactive molecule
    differs, which is what makes the reaction pair comparable.
    """
    placements: list[tuple[str, np.ndarray]] = []
    for index, molecule in enumerate(solvent["molecules"]):
        if reactive_index is not None and index == reactive_index:
            continue
        placements.extend(molecule)
    if reactive_placements is not None:
        placements.extend(reactive_placements)
    return attach(solvent["base_atoms"], placements)


def spectator_signature(solvent: dict[str, Any], reactive_index: int) -> str:
    """A stable signature of the spectator set, for audit cross-checking."""
    import hashlib
    import json

    payload = [
        [
            [symbol, [round(float(v), 6) for v in position]]
            for symbol, position in molecule
        ]
        for index, molecule in enumerate(solvent["molecules"])
        if index != reactive_index
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def solvent_bounds_payload(solvent: dict[str, Any]) -> dict[str, float]:
    return {
        "z_low_A": round(float(solvent["z_low"]), 6),
        "z_high_A": round(float(solvent["z_high"]), 6),
        "thickness_A": round(float(solvent["z_high"] - solvent["z_low"]), 6),
        "surface_area_A2": round(float(solvent["surface_area_A2"]), 6),
    }


def water_internal_geometry_ok(
    atoms: Atoms, *, bond_min_A: float, bond_max_A: float
) -> bool:
    """Every O in the structure has O-H bonds in a sensible molecular range.

    Used by validation so intended covalent O-H bonds are never flagged as
    overlaps.
    """
    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    hydrogens = [i for i, s in enumerate(symbols) if s == "H"]
    for oxygen in (i for i, s in enumerate(symbols) if s == "O"):
        distances = sorted(
            float(np.linalg.norm(positions[h] - positions[oxygen])) for h in hydrogens
        )
        bonded = [d for d in distances if d <= bond_max_A]
        if bonded and min(bonded) < bond_min_A:
            return False
    return True


def rotation_free_orientation_count(n_water: int) -> int:
    """Documented helper: one deterministic orientation per molecule."""
    return int(math.ceil(n_water))
