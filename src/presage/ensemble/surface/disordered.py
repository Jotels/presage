"""Orientation-controlled disordered Ni-Mo slabs and segregation variants.

PREVIEW GEOMETRY. These slabs are built from the KNOWN PARENT LATTICE
(fcc/bcc) at the PR3 interpolated atomic-volume lattice constant for the
composition. Miller planes are deliberately NOT cut from PR3's 40-atom SQS
supercells: an SQS supercell basis has a nontrivial orientation, so its
supercell Miller indices are not clean parent-lattice facets. PR5
rematerializes this same recipe from the relaxed OMat bulk volume.

The substitutional layout is a neutral disordered-surface starting
hypothesis, not a new SQS optimization: Mo is spread as evenly as integer
arithmetic permits across the metal layers, and within each layer chosen by
a deterministic farthest-point rule so Mo is not artificially clustered.

The two `bulk_like` replicates of one (lattice, facet, x_Mo) sample LATERAL
disorder only: they share an identical per-layer Mo-count profile (derived
from a replicate-independent seed) and differ only in which specific atoms
within each layer are chosen Mo (via a replicate-dependent seed). Changing
the vertical composition profile is the separate job of the segregation
hypotheses, not of the replicate axis.
"""

from __future__ import annotations

from typing import Any

import ase
import numpy as np
from ase import Atoms
from ase.build import bcc100, bcc110, fcc100, fcc110, fcc111, fcc211

from presage.ensemble.composition import (
    canonical_x,
    derive_seed,
    starting_lattice_constant_A,
)
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.surface.candidate import SurfaceCandidate
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.layers import (
    apply_single_fixatoms,
    coalesce_layers,
    detect_metal_layers,
    metal_indices,
)

SLAB_BUILDER = "ase.build"
SLAB_BUILDER_VERSION = ase.__version__

_FCC_BUILDERS = {
    (1, 1, 1): fcc111,
    (1, 0, 0): fcc100,
    (1, 1, 0): fcc110,
}
_BCC_BUILDERS = {
    (1, 1, 0): bcc110,
    (1, 0, 0): bcc100,
}


class SlabBuildError(RuntimeError):
    """Raised when the installed ASE builder does not produce the slab
    geometry PR4's composition resolution depends on."""


def facet_label(miller: tuple[int, int, int]) -> str:
    return "".join(str(i) for i in miller)


def build_pure_slab_at_lattice_constant(
    *,
    lattice: str,
    miller: tuple[int, int, int],
    x_Mo: float,
    size: tuple[int, int, int],
    vacuum_A: float,
    lattice_constant_A: float,
) -> Atoms:
    """A pure-element slab at an EXPLICIT cubic lattice constant.

    Split out so the PR5 production campaign can rebuild exactly this
    geometry from a RELAXED bulk lattice parameter instead of PR4's
    interpolated preview constant. The template species is irrelevant;
    substitution sets the real chemistry afterwards.
    """
    template = "Mo" if canonical_x(x_Mo) == 1.0 else "Ni"
    builders = _FCC_BUILDERS if lattice == "fcc" else _BCC_BUILDERS
    if miller not in builders:
        raise SlabBuildError(f"no ASE builder configured for {lattice}{miller}")
    atoms: Atoms = builders[miller](
        template, size=size, a=lattice_constant_A, vacuum=vacuum_A, periodic=False
    )
    atoms.set_pbc([True, True, False])
    # ASE attaches an unhashable `adsorbate_info` dict that EXTXYZ cannot
    # serialize; PRESAGE derives its own site catalog, so drop it.
    atoms.info = {}
    return atoms


def build_pure_slab(
    *,
    lattice: str,
    miller: tuple[int, int, int],
    x_Mo: float,
    size: tuple[int, int, int],
    vacuum_A: float,
    bulk_config: BulkEnsembleConfig,
) -> tuple[Atoms, float]:
    """A pure-element slab at the composition's preview lattice constant.

    Returns (atoms, preview_lattice_constant). The template species is
    irrelevant; substitution sets the real chemistry afterwards.
    """
    a0 = starting_lattice_constant_A(x_Mo, lattice, bulk_config.elemental)  # type: ignore[arg-type]
    atoms = build_pure_slab_at_lattice_constant(
        lattice=lattice,
        miller=miller,
        x_Mo=x_Mo,
        size=size,
        vacuum_A=vacuum_A,
        lattice_constant_A=a0,
    )
    return atoms, a0


def build_stepped_slab(
    *,
    x_Mo: float,
    size: tuple[int, int, int],
    vacuum_A: float,
    bulk_config: BulkEnsembleConfig,
) -> tuple[Atoms, float]:
    """ASE fcc211 stepped slab (requires size[0] divisible by 3)."""
    a0 = starting_lattice_constant_A(x_Mo, "fcc", bulk_config.elemental)
    atoms = fcc211("Ni", size=size, a=a0, vacuum=vacuum_A)
    atoms.set_pbc([True, True, False])
    atoms.info = {}
    return atoms, a0


def _periodic_xy_distance(atoms: Atoms, i: int, j: int) -> float:
    """Minimum-image in-plane distance between two atoms."""
    cell = atoms.get_cell().array
    delta = atoms.get_positions()[j][:2] - atoms.get_positions()[i][:2]
    best = float("inf")
    for na in (-1, 0, 1):
        for nb in (-1, 0, 1):
            shifted = delta + na * cell[0][:2] + nb * cell[1][:2]
            best = min(best, float(np.hypot(shifted[0], shifted[1])))
    return best


def _farthest_point_selection(
    atoms: Atoms, candidates: list[int], count: int, rng: np.random.Generator
) -> list[int]:
    """Pick `count` well-separated atoms from `candidates`.

    Deterministic given `rng`: the seed atom comes from the generator (this
    is what makes replicates differ laterally), every subsequent pick
    maximizes the minimum periodic in-plane distance to the already-chosen
    set, with ties broken by atom index.
    """
    if count <= 0:
        return []
    if count >= len(candidates):
        return sorted(candidates)

    ordered = sorted(candidates)
    start = ordered[int(rng.integers(0, len(ordered)))]
    chosen = [start]
    remaining = [i for i in ordered if i != start]

    while len(chosen) < count and remaining:
        best_index = None
        best_distance = -1.0
        for index in remaining:
            distance = min(_periodic_xy_distance(atoms, index, c) for c in chosen)
            if distance > best_distance + 1e-9:
                best_distance = distance
                best_index = index
        assert best_index is not None
        chosen.append(best_index)
        remaining.remove(best_index)
    return sorted(chosen)


def _layer_mo_counts(n_mo: int, n_layers: int, rng: np.random.Generator) -> list[int]:
    """Spread Mo across layers as evenly as integer arithmetic permits.

    Layer counts differ by at most one; the remainder is assigned to a
    deterministic subset of layers.
    """
    base = n_mo // n_layers
    remainder = n_mo % n_layers
    counts = [base] * n_layers
    if remainder:
        order = list(rng.permutation(n_layers))
        for layer in order[:remainder]:
            counts[int(layer)] += 1
    return counts


def apply_substitution(
    atoms: Atoms,
    *,
    x_Mo: float,
    layers: list[list[int]],
    profile_seed: int,
    layout_seed: int,
) -> Atoms:
    """Substitute Mo into a pure slab at exactly the target composition.

    `profile_seed` and `layout_seed` are deliberately separate SHA256-derived
    seeds:

    - `profile_seed` decides only the per-layer Mo COUNT profile (how many
      Mo atoms sit in each crystallographic layer). This is a property of
      (lattice, facet, x_Mo) alone and must be IDENTICAL for every replicate
      of the same composition/facet -- otherwise a "replicate" would
      silently be a different vertical-composition hypothesis instead of a
      different lateral layout of the same one. Callers with a replicate
      axis pass the same `profile_seed` for every replicate (e.g. by
      pinning replicate to a fixed value when deriving it).
    - `layout_seed` decides the within-layer (lateral) placement via
      farthest-point selection, and is expected to vary per replicate so
      the lateral arrangement actually differs.

    Callers with no replicate axis (e.g. stepped surfaces) may pass the
    same value for both.
    """
    out: Atoms = atoms.copy()
    metals = metal_indices(out)
    n_mo = int(round(canonical_x(x_Mo) * len(metals)))
    if abs(canonical_x(x_Mo) * len(metals) - n_mo) > 1e-9:
        raise SlabBuildError(
            f"x_Mo={x_Mo} is not exactly representable in {len(metals)} metal atoms"
        )

    symbols = list(out.get_chemical_symbols())
    for index in metals:
        symbols[index] = "Ni"

    profile_rng = np.random.default_rng(derive_seed(profile_seed, "layer_profile"))
    counts = _layer_mo_counts(n_mo, len(layers), profile_rng)

    for position, (layer, layer_count) in enumerate(zip(layers, counts, strict=True)):
        layer_rng = np.random.default_rng(derive_seed(layout_seed, "layer", position))
        for index in _farthest_point_selection(out, layer, layer_count, layer_rng):
            symbols[index] = "Mo"

    out.set_chemical_symbols(symbols)
    return out


def _swap(symbols: list[str], a: int, b: int) -> dict[str, int | str]:
    symbols[a], symbols[b] = symbols[b], symbols[a]
    return {"from_index": a, "to_index": b, "new_species_at_from": symbols[a]}


def apply_segregation(
    atoms: Atoms,
    *,
    state: str,
    layers: list[list[int]],
    fixed_layer_count: int,
) -> tuple[Atoms, list[dict[str, Any]]]:
    """Produce a segregation variant by species swaps only.

    Total composition is preserved exactly, and the chemical identities of
    the bottom fixed substrate layers are never altered. Swap partners are
    chosen in sorted index order so the result is deterministic.
    """
    out = atoms.copy()
    symbols = list(out.get_chemical_symbols())
    swaps: list[dict[str, Any]] = []

    mobile = layers[fixed_layer_count:]
    if not mobile:
        return out, swaps
    top = mobile[-1]
    interior = [i for layer in mobile[:-1] for i in layer]
    second = mobile[-2] if len(mobile) >= 2 else []
    deeper = [i for layer in mobile[:-2] for i in layer] if len(mobile) >= 2 else []

    def mo_in(indices: list[int]) -> list[int]:
        return [i for i in sorted(indices) if symbols[i] == "Mo"]

    def ni_in(indices: list[int]) -> list[int]:
        return [i for i in sorted(indices) if symbols[i] == "Ni"]

    if state == "ni_rich_top":
        # Move Mo out of the outermost layer into mobile interior Ni sites.
        for mo_index, ni_index in zip(mo_in(top), ni_in(interior), strict=False):
            swaps.append(_swap(symbols, mo_index, ni_index))
    elif state == "mo_rich_top":
        # Pull Mo up from deeper mobile layers into the outermost layer.
        for ni_index, mo_index in zip(ni_in(top), mo_in(interior), strict=False):
            swaps.append(_swap(symbols, ni_index, mo_index))
    elif state == "mo_rich_subsurface":
        # Keep the outermost layer Ni-rich, then enrich the second layer.
        for mo_index, ni_index in zip(mo_in(top), ni_in(interior), strict=False):
            swaps.append(_swap(symbols, mo_index, ni_index))
        for ni_index, mo_index in zip(ni_in(second), mo_in(deeper), strict=False):
            swaps.append(_swap(symbols, ni_index, mo_index))
    else:
        raise SlabBuildError(f"unknown segregation state: {state!r}")

    out.set_chemical_symbols(symbols)
    return out, swaps


def finalize_slab(
    atoms: Atoms,
    *,
    layers: list[list[int]],
    fixed_layer_count: int,
) -> None:
    """Install the single consolidated FixAtoms on the bottom layers."""
    fixed = [i for layer in layers[:fixed_layer_count] for i in layer]
    apply_single_fixatoms(atoms, fixed)


def resolve_layers(
    atoms: Atoms, config: SurfaceEnsembleConfig, *, n_expected: int | None = None
) -> list[list[int]]:
    """Detect metal layers, coalescing fine z-levels when a stepped surface
    splits each crystallographic layer across several heights."""
    layers = detect_metal_layers(atoms, config.constraints.layer_tolerance_A)
    if n_expected is not None and len(layers) != n_expected:
        layers = coalesce_layers(layers, n_expected)
    return layers


def build_disordered_candidate(
    *,
    lattice: str,
    miller: tuple[int, int, int],
    x_Mo: float,
    replicate: int,
    config: SurfaceEnsembleConfig,
    bulk_config: BulkEnsembleConfig,
    surface_config: Any,
    layout_attempt: int = 0,
) -> SurfaceCandidate:
    """One `bulk_like` disordered slab at an exact target composition.

    `layout_attempt` re-seeds the lateral layout without changing the
    composition. On small, highly symmetric layers (bcc(110) 4x4 at
    x_Mo=0.50, say) farthest-point selection has very few distinct
    outcomes, so two replicates can collide; the caller retries with a
    higher attempt index rather than silently shipping one layout where
    two independent ones were intended. Attempt 0 reproduces the original
    seed exactly.
    """
    x = canonical_x(x_Mo)
    atoms, a0 = build_pure_slab(
        lattice=lattice,
        miller=miller,
        x_Mo=x,
        size=surface_config.size,
        vacuum_A=surface_config.vacuum_A,
        bulk_config=bulk_config,
    )
    if len(atoms) != surface_config.expected_metal_atoms:
        raise SlabBuildError(
            f"{lattice}{miller} size={surface_config.size} produced {len(atoms)} "
            f"atoms, expected {surface_config.expected_metal_atoms}; refusing to "
            "silently change composition resolution"
        )

    layers = resolve_layers(atoms, config, n_expected=surface_config.size[2])
    # The vertical Mo-per-layer profile is a property of (lattice, facet,
    # x_Mo) alone, so it must NOT depend on `replicate` -- pinning replicate
    # to 0 here reproduces exactly the seed replicate 0 always used, so
    # replicate 0's geometry (and every catalytic-core parent, which is
    # always replicate 0) is unchanged by this. The lateral LAYOUT seed
    # below still depends on `replicate`, so replicates continue to differ
    # laterally within an identical layer profile.
    profile_seed = derive_seed(
        config.project_seed, "disordered", lattice, facet_label(miller), x, 0
    )
    seed = derive_seed(
        config.project_seed, "disordered", lattice, facet_label(miller), x, replicate
    )
    if layout_attempt:
        seed = derive_seed(seed, "layout_attempt", layout_attempt)
    substituted = apply_substitution(
        atoms, x_Mo=x, layers=layers, profile_seed=profile_seed, layout_seed=seed
    )
    layers = resolve_layers(substituted, config, n_expected=surface_config.size[2])
    finalize_slab(
        substituted,
        layers=layers,
        fixed_layer_count=config.constraints.disordered_fixed_layer_count,
    )
    return SurfaceCandidate(
        atoms=substituted,
        family="clean_slab",
        subtype="bulk_like",
        seed=seed,
        config_payload={
            "lattice": lattice,
            "miller_index": list(miller),
            "x_Mo": x,
            "replicate": replicate,
            "layout_attempt": layout_attempt,
            "size": list(surface_config.size),
            "vacuum_A": surface_config.vacuum_A,
            "preview_lattice_constant_A": a0,
            "builder": SLAB_BUILDER,
        },
        extra_fields={
            "lattice_family": lattice,
            "bulk_lattice_family": lattice,
            "miller_index": facet_label(miller),
            "facet_label": f"{lattice}({facet_label(miller)})",
            "nominal_parent_x_Mo": x,
            "preview_lattice_constant_A": a0,
            "sqs_hypothesis_family": f"{lattice}_sqs",
            "slab_builder": SLAB_BUILDER,
            "slab_builder_version": SLAB_BUILDER_VERSION,
            "vacuum_A": surface_config.vacuum_A,
            "segregation_state": "bulk_like",
            "replicate": replicate,
        },
    )


def build_segregation_candidate(
    *,
    parent: SurfaceCandidate,
    state: str,
    config: SurfaceEnsembleConfig,
    n_layers: int,
) -> tuple[SurfaceCandidate, list[dict[str, Any]]]:
    """A segregation variant derived from a `bulk_like` parent slab."""
    layers = resolve_layers(parent.atoms, config, n_expected=n_layers)
    fixed_count = config.constraints.disordered_fixed_layer_count
    atoms, swaps = apply_segregation(
        parent.atoms, state=state, layers=layers, fixed_layer_count=fixed_count
    )
    layers = resolve_layers(atoms, config, n_expected=n_layers)
    finalize_slab(atoms, layers=layers, fixed_layer_count=fixed_count)

    extra = dict(parent.extra_fields)
    extra["segregation_state"] = state
    return (
        SurfaceCandidate(
            atoms=atoms,
            family="segregation_variant",
            subtype=state,
            seed=parent.seed,
            config_payload={**parent.config_payload, "segregation_state": state},
            extra_fields=extra,
        ),
        swaps,
    )


def build_stepped_candidate(
    *,
    x_Mo: float,
    state: str,
    config: SurfaceEnsembleConfig,
    bulk_config: BulkEnsembleConfig,
    replicate: int = 0,
    layout_attempt: int = 0,
) -> SurfaceCandidate:
    """One stepped fcc(211) slab, `bulk_like` or `mo_rich_top`.

    `replicate` selects an independent LATERAL substitutional layout, using
    the same profile/layout seed separation the flat disordered slabs use:
    the vertical Mo-per-layer profile is a property of (facet, x_Mo, state)
    alone and is derived from a replicate-independent seed, so a later
    replicate never silently becomes a different vertical-composition
    hypothesis. `layout_attempt` re-seeds the lateral layout without
    changing the composition, for the small, highly symmetric cells where
    farthest-point selection has few distinct outcomes.

    Replicate 0 attempt 0 reproduces the original single-layout seed
    exactly, so a frozen v1 config keeps its v1 stepped geometry.
    """
    stepped = config.stepped
    x = canonical_x(x_Mo)
    atoms, a0 = build_stepped_slab(
        x_Mo=x,
        size=stepped.size,
        vacuum_A=stepped.vacuum_A,
        bulk_config=bulk_config,
    )
    if len(atoms) != stepped.expected_metal_atoms:
        raise SlabBuildError(
            f"fcc211 size={stepped.size} produced {len(atoms)} atoms, expected "
            f"{stepped.expected_metal_atoms}"
        )

    layers = resolve_layers(atoms, config, n_expected=stepped.size[2])
    # The vertical Mo-per-layer profile must NOT depend on `replicate`, so
    # it keeps the original replicate-free seed; only the lateral layout
    # seed is advanced per replicate (and per layout attempt).
    profile_seed = derive_seed(
        config.project_seed, "stepped", facet_label(stepped.facet), x, state
    )
    seed = profile_seed
    if replicate:
        seed = derive_seed(seed, "replicate", replicate)
    if layout_attempt:
        seed = derive_seed(seed, "layout_attempt", layout_attempt)
    substituted = apply_substitution(
        atoms, x_Mo=x, layers=layers, profile_seed=profile_seed, layout_seed=seed
    )
    layers = resolve_layers(substituted, config, n_expected=stepped.size[2])

    swaps: list[dict[str, Any]] = []
    if state != "bulk_like":
        substituted, swaps = apply_segregation(
            substituted,
            state=state,
            layers=layers,
            fixed_layer_count=config.constraints.disordered_fixed_layer_count,
        )
        layers = resolve_layers(substituted, config, n_expected=stepped.size[2])

    finalize_slab(
        substituted,
        layers=layers,
        fixed_layer_count=config.constraints.disordered_fixed_layer_count,
    )
    return SurfaceCandidate(
        atoms=substituted,
        family="stepped_surface",
        subtype=state,
        seed=seed,
        config_payload={
            "lattice": "fcc",
            "miller_index": list(stepped.facet),
            "x_Mo": x,
            "state": state,
            "replicate": replicate,
            "layout_attempt": layout_attempt,
            "size": list(stepped.size),
            "vacuum_A": stepped.vacuum_A,
            "preview_lattice_constant_A": a0,
            "builder": SLAB_BUILDER,
        },
        extra_fields={
            "lattice_family": "fcc",
            "bulk_lattice_family": "fcc",
            "miller_index": facet_label(stepped.facet),
            "facet_label": f"fcc({facet_label(stepped.facet)})",
            "nominal_parent_x_Mo": x,
            "preview_lattice_constant_A": a0,
            "sqs_hypothesis_family": "fcc_sqs",
            "slab_builder": SLAB_BUILDER,
            "slab_builder_version": SLAB_BUILDER_VERSION,
            "vacuum_A": stepped.vacuum_A,
            "segregation_state": state,
            "segregation_swaps": swaps,
            "replicate": replicate,
        },
    )
