"""Production materialization: rebuilding PR4 hypotheses on relaxed geometry.

PR4 slabs are PREVIEW geometry built on an interpolated lattice constant.
Production structures are REMATERIALIZED: the frozen PR4 recipe is re-run on
top of relaxed production parents. PRESAGE deliberately does not copy
preview coordinates forward and relax them, because the preview cell is
wrong in a way relaxation cannot fix (the in-plane lattice parameter is held
fixed during a surface relaxation).

The hierarchy, each level built from the RELAXED level above it:

    relaxed OMat bulk
      -> production lattice parameter  (mean relaxed SQS volume/atom)
      -> production root slab          -> relaxed
      -> segregation variant / vacancy -> relaxed
      -> adsorbate / oxygen / water    -> relaxed

NEVER SUBSTITUTE. If a hypothesis cannot be rebuilt -- the requested
vacancy species is absent from the production top layer, the requested
adsorption-site chemistry class disappeared after relaxation, a
termination did not reappear -- the node is BLOCKED with a recorded reason.
Quietly swapping in a different facet, species or site class would turn a
falsifiable hypothesis into an unfalsifiable one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from ase import Atoms

from presage.ensemble.composition import canonical_x, derive_seed
from presage.ensemble.surface import adsorbates as ads
from presage.ensemble.surface import water as solvent
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.disordered import (
    apply_segregation,
    apply_substitution,
    build_pure_slab_at_lattice_constant,
    facet_label,
    finalize_slab,
    resolve_layers,
)
from presage.ensemble.surface.layers import (
    apply_single_fixatoms,
    fixed_indices_of,
    metal_indices,
    top_layer_indices,
)
from presage.ensemble.surface.records import AdsorptionSiteRecord
from presage.ensemble.surface.sites import build_site_catalog, enumerate_site_candidates

# atoms per conventional cubic cell; the same crystallographic convention
# PR3 uses to turn an atomic volume into a lattice constant.
_ATOMS_PER_CUBIC_CELL = {"fcc": 4, "bcc": 2}


def _miller_tuple(values: Any) -> tuple[int, int, int]:
    """Narrow a recorded Miller index to the exact 3-tuple the PR4 helpers
    are typed against."""
    h, k, ell = (int(v) for v in values)
    return (h, k, ell)


class MaterializationBlocked(RuntimeError):
    """Raised when a hypothesis cannot be rebuilt on production geometry.

    Always carries a scientific reason. The campaign records it as a
    `blocked` node rather than substituting something else.
    """


@dataclass
class ProductionLattice:
    """Resolved production lattice parameter for one (lattice, x_Mo)."""

    lattice: str
    x_Mo: float
    volume_per_atom_A3: float
    lattice_constant_A: float
    n_successful_sources: int
    source_structure_ids: list[str] = field(default_factory=list)
    volume_spread_A3: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "lattice": self.lattice,
            "x_Mo": self.x_Mo,
            "volume_per_atom_A3": round(self.volume_per_atom_A3, 8),
            "lattice_constant_A": round(self.lattice_constant_A, 8),
            "n_successful_sources": self.n_successful_sources,
            "source_structure_ids": sorted(self.source_structure_ids),
            "volume_spread_A3": round(self.volume_spread_A3, 8),
            "warnings": self.warnings,
        }


def lattice_constant_from_volume(volume_per_atom_A3: float, lattice: str) -> float:
    """a = (n_atoms_per_cubic_cell * V_atom)^(1/3) -- PR3's own formula."""
    if lattice not in _ATOMS_PER_CUBIC_CELL:
        raise MaterializationBlocked(f"unknown lattice family {lattice!r}")
    return float((_ATOMS_PER_CUBIC_CELL[lattice] * volume_per_atom_A3) ** (1.0 / 3.0))


def resolve_production_lattice(
    *,
    lattice: str,
    x_Mo: float,
    successful_sources: dict[str, float],
    min_successful_replicates: int,
    warn_below_replicates: int,
) -> ProductionLattice:
    """Aggregate relaxed source volumes into one production lattice constant.

    `successful_sources` maps source structure ID -> relaxed volume per
    atom, and contains ONLY successfully converged relaxations. Both SQS
    replicates normally contribute; one still materializes but warns; zero
    blocks the downstream surfaces rather than silently falling back to
    PR4's preview constant.
    """
    if len(successful_sources) < max(1, min_successful_replicates):
        raise MaterializationBlocked(
            f"{lattice} x_Mo={canonical_x(x_Mo):.4f}: "
            f"{len(successful_sources)} successful relaxed bulk source(s), "
            f"need at least {min_successful_replicates}. Downstream production "
            "surfaces are blocked: PRESAGE will not fall back to the PR4 "
            "interpolated preview lattice constant."
        )
    volumes = [float(v) for v in successful_sources.values()]
    mean_volume = float(np.mean(volumes))
    spread = float(max(volumes) - min(volumes)) if len(volumes) > 1 else 0.0

    warnings: list[str] = []
    if len(volumes) < warn_below_replicates:
        warnings.append(
            f"only {len(volumes)} of the expected {warn_below_replicates} "
            "relaxed replicates converged; the production lattice parameter "
            "rests on a single sample"
        )
    return ProductionLattice(
        lattice=lattice,
        x_Mo=canonical_x(x_Mo),
        volume_per_atom_A3=mean_volume,
        lattice_constant_A=lattice_constant_from_volume(mean_volume, lattice),
        n_successful_sources=len(volumes),
        source_structure_ids=list(successful_sources),
        volume_spread_A3=spread,
        warnings=warnings,
    )


# --- Root surfaces ---------------------------------------------------------


def materialize_disordered_root(
    *,
    recipe: dict[str, Any],
    lattice_constant_A: float,
    config: SurfaceEnsembleConfig,
) -> Atoms:
    """Rebuild a disordered root slab at the PRODUCTION lattice constant.

    Every other ingredient of the PR4 hypothesis is preserved exactly:
    lattice, facet, cell size, replicate index, the deterministic vertical
    Mo profile and the lateral-layout seed, and the fixed-bottom-layer
    policy. Only the lattice parameter changes -- which is the whole point.
    """
    lattice = str(recipe["lattice"])
    miller = _miller_tuple(recipe["miller_index"])
    x_Mo = canonical_x(float(recipe["x_Mo"]))
    size = tuple(int(i) for i in recipe["size"])
    replicate = int(recipe["replicate"])
    layout_attempt = int(recipe.get("layout_attempt", 0))
    n_layers = size[2]

    atoms = build_pure_slab_at_lattice_constant(
        lattice=lattice,
        miller=miller,
        x_Mo=x_Mo,
        size=size,  # type: ignore[arg-type]
        vacuum_A=float(recipe["vacuum_A"]),
        lattice_constant_A=lattice_constant_A,
    )
    layers = resolve_layers(atoms, config, n_expected=n_layers)

    # The same seed decomposition PR4 uses: the vertical Mo-per-layer
    # profile is replicate-INDEPENDENT, the lateral layout is not.
    profile_seed = derive_seed(
        config.project_seed, "disordered", lattice, facet_label(miller), x_Mo, 0
    )
    layout_seed = derive_seed(
        config.project_seed, "disordered", lattice, facet_label(miller), x_Mo, replicate
    )
    if layout_attempt:
        layout_seed = derive_seed(layout_seed, "layout_attempt", layout_attempt)

    substituted = apply_substitution(
        atoms,
        x_Mo=x_Mo,
        layers=layers,
        profile_seed=profile_seed,
        layout_seed=layout_seed,
    )
    layers = resolve_layers(substituted, config, n_expected=n_layers)
    finalize_slab(
        substituted,
        layers=layers,
        fixed_layer_count=int(recipe["fixed_layer_count"]),
    )
    return substituted


def materialize_stepped_root(
    *,
    recipe: dict[str, Any],
    lattice_constant_A: float,
    config: SurfaceEnsembleConfig,
) -> Atoms:
    """Rebuild an fcc(211) stepped root slab at the production constant."""
    from ase.build import fcc211

    size = tuple(int(i) for i in recipe["size"])
    x_Mo = canonical_x(float(recipe["x_Mo"]))
    state = str(recipe["state"])
    n_layers = size[2]

    atoms = fcc211(
        "Ni", size=size, a=lattice_constant_A, vacuum=float(recipe["vacuum_A"])
    )
    atoms.set_pbc([True, True, False])
    atoms.info = {}

    layers = resolve_layers(atoms, config, n_expected=n_layers)
    # The vertical Mo-per-layer profile is a property of
    # (facet, x_Mo, state) alone and keeps the replicate-free seed, so a
    # later layout never becomes a different vertical-composition
    # hypothesis. Only the LATERAL layout seed advances per replicate and
    # per layout attempt -- exactly the separation
    # `disordered.build_stepped_candidate` uses at preview time, so
    # production rebuilds the layout the preview recorded rather than
    # always rebuilding layout 0.
    #
    # Both indices are absent from a frozen v1 recipe and default to 0,
    # which reproduces the v1 seed and therefore the v1 geometry exactly.
    profile_seed = derive_seed(
        config.project_seed,
        "stepped",
        facet_label(_miller_tuple(recipe["miller_index"])),
        x_Mo,
        state,
    )
    seed = profile_seed
    replicate = int(recipe.get("replicate", 0) or 0)
    layout_attempt = int(recipe.get("layout_attempt", 0) or 0)
    if replicate:
        seed = derive_seed(seed, "replicate", replicate)
    if layout_attempt:
        seed = derive_seed(seed, "layout_attempt", layout_attempt)
    substituted = apply_substitution(
        atoms, x_Mo=x_Mo, layers=layers, profile_seed=profile_seed, layout_seed=seed
    )
    layers = resolve_layers(substituted, config, n_expected=n_layers)
    fixed_layer_count = int(recipe["fixed_layer_count"])
    if state != "bulk_like":
        substituted, _swaps = apply_segregation(
            substituted,
            state=state,
            layers=layers,
            fixed_layer_count=fixed_layer_count,
        )
        layers = resolve_layers(substituted, config, n_expected=n_layers)
    finalize_slab(substituted, layers=layers, fixed_layer_count=fixed_layer_count)
    return substituted


def materialize_ordered_root(
    *,
    recipe: dict[str, Any],
    relaxed_parent: Any,
    config: SurfaceEnsembleConfig,
) -> Atoms:
    """Cut the requested termination from the RELAXED ordered parent.

    `relaxed_parent` is a pymatgen `Structure` of the relaxed PR3 ordered
    cell. The PR4 slab-generation policy (stoichiometric terminations,
    minimum slab/vacuum size, lateral repeats, ~4 A fixed substrate) is
    preserved; only the parent geometry is now relaxed rather than the
    unrelaxed prototype.
    """
    from presage.ensemble.surface.ordered import (
        finalize_ordered_slab,
        generate_terminations,
    )

    phase_name = str(recipe["phase"])
    miller = _miller_tuple(recipe["miller_index"])
    wanted_index = int(recipe["termination_index"])

    phase = next(
        (p for p in config.ordered.phases if p.name == phase_name),
        None,
    )
    if phase is None:
        raise MaterializationBlocked(
            f"ordered phase {phase_name!r} is not configured; refusing to "
            "substitute a different phase"
        )

    terminations, _issues = generate_terminations(
        parent=relaxed_parent,
        miller=miller,
        phase=phase,
        config=config,
    )
    match = next(
        (t for t in terminations if int(t["termination_index"]) == wanted_index),
        None,
    )
    if match is None:
        available = sorted(int(t["termination_index"]) for t in terminations)
        raise MaterializationBlocked(
            f"{phase_name}({facet_label(miller)}) termination "
            f"{wanted_index} did not reappear on the relaxed parent "
            f"(available: {available}). Blocking rather than silently "
            "substituting a different termination."
        )
    atoms: Atoms = match["atoms"].copy()
    finalize_ordered_slab(atoms, config)
    return atoms


# --- Dry derived surfaces --------------------------------------------------


def parent_surface_layers(
    atoms: Atoms,
    config: SurfaceEnsembleConfig,
    *,
    layers: list[list[int]] | None,
    n_layers: int | None,
) -> list[list[int]]:
    """The metal layer partition a parent-surface materializer must use.

    EXPLICIT MEMBERSHIP WINS. `layers` is the as-built crystallographic
    membership traced from the pristine root slab (see
    `presage.campaign.layer_lineage`); when production supplies it, no
    re-detection happens at all. Re-detecting on an already-relaxed parent
    is exactly the defect that corrupted part of the production-v2 dry
    derived branch: rumpling splits one crystallographic layer into several
    seed-anchored z-levels.

    `n_layers` remains for direct/legacy callers that have only a count
    (PR4-style tests, and the audit replay of what production-v2 actually
    ran). Supplying both is a caller bug: two competing definitions of the
    same surface must never be in play at once.
    """
    if layers is not None:
        if n_layers is not None:
            raise MaterializationBlocked(
                "both an explicit layer membership and a layer count were "
                "supplied; one surface cannot have two competing layer "
                "definitions"
            )
        expected = metal_indices(atoms)
        tracked = sorted(index for layer in layers for index in layer)
        if tracked != expected:
            raise MaterializationBlocked(
                "the supplied layer membership does not partition this "
                f"structure's metal atoms ({len(tracked)} vs {len(expected)})"
            )
        return [list(layer) for layer in layers]
    return resolve_layers(atoms, config, n_expected=n_layers)


def materialize_segregation(
    *,
    recipe: dict[str, Any],
    relaxed_parent: Atoms,
    config: SurfaceEnsembleConfig,
    layers: list[list[int]] | None = None,
    n_layers: int | None = None,
) -> Atoms:
    """Reapply the PR4 segregation swap to the RELAXED production parent.

    Total composition is preserved exactly (these are internal swaps) and
    the frozen bottom-substrate chemistry is never altered, exactly as the
    PR4 contract requires.
    """
    state = str(recipe["segregation_state"])

    # Ordered-slab swap variants are a DIFFERENT PR4 operation from the
    # disordered layer-swap segregation states, and they keep their own
    # thickness-based fixed-substrate policy. Dispatch to the same function
    # PR4 uses rather than pushing an ordered state through the disordered
    # code path.
    if state.endswith("_surface_enriched_swap"):
        from presage.ensemble.surface.ordered import apply_ordered_swap

        before = sorted(relaxed_parent.get_chemical_symbols())
        swapped: Atoms | None
        swapped, swaps = apply_ordered_swap(relaxed_parent, state=state, config=config)
        if swapped is None or not swaps:
            raise MaterializationBlocked(
                f"ordered swap state {state!r} is not chemically possible on "
                "the relaxed production termination (no suitable Ni/Mo pair); "
                "blocking rather than emitting an unchanged structure under a "
                "segregation label"
            )
        if sorted(swapped.get_chemical_symbols()) != before:
            raise MaterializationBlocked(
                "an ordered swap changed the total composition; this must never happen"
            )
        return cast(Atoms, swapped)

    membership = parent_surface_layers(
        relaxed_parent, config, layers=layers, n_layers=n_layers
    )
    fixed_layer_count = len(_fixed_layers(relaxed_parent, membership))
    before = list(relaxed_parent.get_chemical_symbols())

    variant, swaps = apply_segregation(
        relaxed_parent,
        state=state,
        layers=membership,
        fixed_layer_count=fixed_layer_count,
    )
    if not swaps:
        raise MaterializationBlocked(
            f"segregation state {state!r} is not chemically possible on the "
            "relaxed production parent (no suitable swap pair); blocking "
            "rather than emitting an unchanged structure under a segregation "
            "label"
        )
    after = list(variant.get_chemical_symbols())
    if sorted(before) != sorted(after):
        raise MaterializationBlocked(
            "segregation changed the total composition; this must never happen"
        )
    # A symbol swap moves no atom, so the SAME layer index lists still
    # describe the variant. Re-detecting here would reintroduce the bug on
    # the very structure this function just built.
    finalize_slab(variant, layers=membership, fixed_layer_count=fixed_layer_count)
    return variant


def _fixed_layers(atoms: Atoms, layers: list[list[int]]) -> list[list[int]]:
    """The layers lying entirely inside the slab's frozen substrate."""
    fixed = set(fixed_indices_of(atoms))
    return [layer for layer in layers if layer and set(layer) <= fixed]


def materialize_vacancy(
    *,
    recipe: dict[str, Any],
    relaxed_parent: Atoms,
    config: SurfaceEnsembleConfig,
    layers: list[list[int]] | None = None,
    n_layers: int | None = None,
) -> tuple[Atoms, int]:
    """Remove the requested species from the production top layer.

    Deterministic: among eligible top-layer atoms of the requested species,
    the lowest index wins. If the species is absent from the production top
    layer the node is BLOCKED -- another species is never removed instead,
    because that would answer a different scientific question.
    """
    species = str(recipe["removed_species"])
    membership = parent_surface_layers(
        relaxed_parent, config, layers=layers, n_layers=n_layers
    )
    top = top_layer_indices(membership)
    symbols = relaxed_parent.get_chemical_symbols()
    fixed = set(fixed_indices_of(relaxed_parent))

    eligible = sorted(
        index for index in top if symbols[index] == species and index not in fixed
    )
    if not eligible:
        raise MaterializationBlocked(
            f"no {species} atom in the relaxed production top layer, so the "
            f"surface_vacancy_{species} hypothesis cannot be materialized. "
            "Removing a different species would be a different hypothesis."
        )
    removed_index = eligible[0]

    out = relaxed_parent.copy()
    out.set_constraint()
    del out[removed_index]
    # Reindex the frozen substrate around the removed atom.
    remaining_fixed = sorted(
        (i if i < removed_index else i - 1) for i in fixed if i != removed_index
    )
    apply_single_fixatoms(out, remaining_fixed)
    return out, removed_index


# --- Interfaces ------------------------------------------------------------


def _site_catalog(
    atoms: Atoms,
    *,
    parent_structure_id: str,
    miller: tuple[int, int, int],
    config: SurfaceEnsembleConfig,
    layers: list[list[int]] | None = None,
    n_layers: int | None = None,
) -> list[AdsorptionSiteRecord]:
    membership = parent_surface_layers(
        atoms, config, layers=layers, n_layers=n_layers
    )
    return build_site_catalog(
        atoms=atoms,
        parent_structure_id=parent_structure_id,
        miller=miller,
        layers=membership,
        config=config,
    )


def select_production_site(
    *,
    sites: list[AdsorptionSiteRecord],
    requested_class: str,
    representative_index: int = 0,
) -> AdsorptionSiteRecord:
    """Pick the production site matching the REQUESTED site identity.

    Site enumeration is re-run on the relaxed parent, so the geometry has
    moved. What must not move is the identity: an `ontop_Mo` hypothesis
    stays an `ontop_Mo` hypothesis, and the SECOND distinct representative
    of a class stays the second, or the node is blocked. Ties break on site
    ID so the choice is deterministic.

    `representative_index` defaults to 0, so a frozen v1 hypothesis -- and
    any catalog built with the default one representative per class -- is
    resolved exactly as before this axis existed.
    """
    in_class = [s for s in sites if s.local_chemistry_class == requested_class]
    if not in_class:
        available = sorted({s.local_chemistry_class for s in sites})
        raise MaterializationBlocked(
            f"local chemistry class {requested_class!r} does not exist on the "
            f"relaxed production parent (available: {available}). Substituting "
            "a different class would silently change the hypothesis."
        )
    matches = sorted(
        (s for s in in_class if s.representative_index == representative_index),
        key=lambda s: s.site_id,
    )
    if not matches:
        available_indices = sorted({s.representative_index for s in in_class})
        raise MaterializationBlocked(
            f"local chemistry class {requested_class!r} exposes only "
            f"representative(s) {available_indices} on the relaxed production "
            f"parent, not representative {representative_index}. The requested "
            "distinct site does not physically exist here; substituting "
            "another representative would silently change the hypothesis."
        )
    return matches[0]


def materialize_adsorbate(
    *,
    recipe: dict[str, Any],
    relaxed_parent: Atoms,
    parent_structure_id: str,
    miller: tuple[int, int, int],
    config: SurfaceEnsembleConfig,
    layers: list[list[int]] | None = None,
    n_layers: int | None = None,
) -> tuple[Atoms, AdsorptionSiteRecord]:
    """Place one H / O / OH adsorbate on the relaxed production parent."""
    adsorbate = str(recipe["adsorbate"])
    requested_class = str(recipe["site_class"])
    sites = _site_catalog(
        relaxed_parent,
        parent_structure_id=parent_structure_id,
        miller=miller,
        config=config,
        layers=layers,
        n_layers=n_layers,
    )
    site = select_production_site(
        sites=sites,
        requested_class=requested_class,
        representative_index=int(recipe.get("site_representative_index", 0) or 0),
    )
    placements = ads.build_adsorbate_placements(
        adsorbate=adsorbate, site=site, config=config
    )
    return ads.attach(relaxed_parent, placements), site


def materialize_oxygen_coverage(
    *,
    recipe: dict[str, Any],
    relaxed_parent: Atoms,
    parent_structure_id: str,
    miller: tuple[int, int, int],
    config: SurfaceEnsembleConfig,
    layers: list[list[int]] | None = None,
    n_layers: int | None = None,
) -> tuple[Atoms, list[AdsorptionSiteRecord]]:
    """Re-place the nominal oxygen coverage on the relaxed parent.

    The coverage level and the deterministic greedy well-spaced selection
    rule are preserved. Metal atoms are NOT moved in response to oxygen:
    adsorbate-induced segregation is a hypothesis the calculation is
    supposed to test, not an input.
    """
    oxygen = config.oxygen_coverage
    membership = parent_surface_layers(
        relaxed_parent, config, layers=layers, n_layers=n_layers
    )
    candidates = enumerate_site_candidates(
        atoms=relaxed_parent,
        parent_structure_id=parent_structure_id,
        miller=miller,
        layers=membership,
        config=config,
    )
    if not candidates:
        raise MaterializationBlocked(
            "no adsorption sites on the relaxed production parent for oxygen coverage"
        )
    # The requested coverage is a fraction of the crystallographic top
    # layer, so this population must be the as-built one -- a rumpled
    # re-detection could report a 1-atom "top layer" and collapse the
    # oxygen count.
    n_top = len(top_layer_indices(membership))
    count = ads.oxygen_atom_count(
        float(recipe["target_coverage_ML"]), n_top, oxygen.min_oxygen_atoms
    )
    chosen = ads.greedy_spaced_sites(
        relaxed_parent,
        candidates,
        count=count,
        min_separation_A=oxygen.greedy_min_separation_A,
    )
    if not chosen:
        raise MaterializationBlocked(
            "greedy oxygen placement found no acceptable sites on the relaxed "
            "production parent"
        )
    before_metals = [
        relaxed_parent.get_chemical_symbols()[i] for i in metal_indices(relaxed_parent)
    ]
    placements: list[tuple[str, np.ndarray]] = []
    for site in chosen:
        placements.extend(
            ads.build_adsorbate_placements(adsorbate="O", site=site, config=config)
        )
    out = ads.attach(relaxed_parent, placements)
    after_metals = [out.get_chemical_symbols()[i] for i in metal_indices(out)]
    if before_metals != after_metals:  # pragma: no cover - defensive
        raise MaterializationBlocked(
            "oxygen materialization altered the metal slab; Mo is never moved "
            "in response to O"
        )
    return out, chosen


def materialize_dry_volmer_pair(
    *,
    recipe: dict[str, Any],
    relaxed_parent: Atoms,
    parent_structure_id: str,
    miller: tuple[int, int, int],
    config: SurfaceEnsembleConfig,
    layers: list[list[int]] | None = None,
    n_layers: int | None = None,
) -> dict[str, Atoms]:
    """Materialize BOTH Volmer endpoints from one relaxed parent, jointly.

    Joint construction is what guarantees the pair is comparable: one
    parent, one cell, one non-reactive substrate ordering, and an identical
    elemental composition, with the reactive triad appended last in both
    members (the ordering contract the permanent reaction-pair audit
    checks).
    """
    members = recipe["members"]
    sites = _site_catalog(
        relaxed_parent,
        parent_structure_id=parent_structure_id,
        miller=miller,
        config=config,
        layers=layers,
        n_layers=n_layers,
    )
    water_site, h_site = resolve_recorded_pair_sites(
        sites=sites, pair_recipe=members[0]
    )

    initial, final = ads.volmer_placements(
        water_site=water_site, h_site=h_site, config=config
    )
    states = {
        "volmer_initial": ads.attach(relaxed_parent, initial),
        "volmer_final": ads.attach(relaxed_parent, final),
    }
    _assert_pair_integrity(states["volmer_initial"], states["volmer_final"])
    return states


def resolve_recorded_pair_sites(
    *,
    sites: list[AdsorptionSiteRecord],
    pair_recipe: dict[str, Any],
) -> tuple[AdsorptionSiteRecord, AdsorptionSiteRecord]:
    """The production sites of THE pair a hypothesis recorded.

    Production must rebuild the pair the hypothesis names. Re-running the
    selector here would always hand back pair 0, so a `pair_index=1`
    hypothesis would silently be materialized as pair 0 -- two different
    scientific questions answered by one structure.

    The pair is therefore resolved from its recorded identity: the local
    chemistry class AND the representative index of each of its two sites.
    A frozen v1 recipe carries neither index, both default to 0, and on a
    catalog with one representative per class that resolves to exactly the
    site the old class-only match returned.
    """
    water_class = str(pair_recipe["water_site_class"])
    h_class = str(pair_recipe["h_site_class"])
    water_index = int(pair_recipe.get("water_site_representative_index", 0) or 0)
    h_index = int(pair_recipe.get("h_site_representative_index", 0) or 0)

    water_site = select_production_site(
        sites=sites, requested_class=water_class, representative_index=water_index
    )
    h_candidates = [s for s in sites if s.site_id != water_site.site_id]
    h_site = select_production_site(
        sites=h_candidates, requested_class=h_class, representative_index=h_index
    )
    return water_site, h_site


def _assert_pair_integrity(initial: Atoms, final: Atoms) -> None:
    """The permanent pair contract, re-checked at materialization time."""
    if sorted(initial.get_atomic_numbers()) != sorted(final.get_atomic_numbers()):
        raise MaterializationBlocked(
            "Volmer pair members have different elemental compositions"
        )
    if not np.allclose(initial.get_cell().array, final.get_cell().array, atol=1e-8):
        raise MaterializationBlocked("Volmer pair members have different cells")
    # The reactive triad is appended LAST, so everything before it must be
    # bit-identical between the two members.
    cut = len(initial) - 3
    if list(initial.get_atomic_numbers()[:cut]) != list(
        final.get_atomic_numbers()[:cut]
    ) or not np.allclose(
        initial.get_positions()[:cut], final.get_positions()[:cut], atol=1e-8
    ):
        raise MaterializationBlocked(
            "Volmer pair members differ outside the reactive triad"
        )


def materialize_explicit_water(
    *,
    recipe: dict[str, Any],
    relaxed_parent: Atoms,
    parent_structure_id: str,
    miller: tuple[int, int, int],
    config: SurfaceEnsembleConfig,
    solvent_seed: int,
    layers: list[list[int]] | None = None,
    n_layers: int | None = None,
) -> dict[str, Atoms]:
    """Re-pack explicit water around the RELAXED production parent.

    Still a PRECURSOR: no molecular dynamics, no equilibration, and no K+,
    OH-, counterion, applied field or surface charge. The density and
    thickness policy are preserved, and the states of ONE (pair, packing)
    group share ONE packing, so the initial and final Volmer members have
    byte-identical spectator water before relaxation.

    `solvent_seed` already carries the packing index (see
    `production_solvent_seed`), so packing k re-packs as packing k rather
    than collapsing onto the single v1 seed.

    The reaction pair is resolved from the recorded pair identity where the
    recipe carries one. A frozen v1 recipe carries none, and then -- and
    only then -- the pair is re-selected here exactly as v1 re-selected it.
    """
    sites = _site_catalog(
        relaxed_parent,
        parent_structure_id=parent_structure_id,
        miller=miller,
        config=config,
        layers=layers,
        n_layers=n_layers,
    )
    pair_recipe = _recorded_pair_recipe(recipe)
    if pair_recipe is None:
        selection = ads.select_volmer_pair_with_geometry(relaxed_parent, sites, config)
        if isinstance(selection, ads.VolmerSelectionFailure):
            raise MaterializationBlocked(
                f"solvated Volmer pair unavailable on the relaxed production "
                f"parent: {selection.message}"
            )
        water_site, h_site = selection
    else:
        water_site, h_site = resolve_recorded_pair_sites(
            sites=sites, pair_recipe=pair_recipe
        )
    initial, final = ads.volmer_placements(
        water_site=water_site, h_site=h_site, config=config
    )
    reserved = [position for _symbol, position in (*initial, *final)]

    seed = solvent.build_solvent_seed(
        atoms=relaxed_parent,
        config=config,
        seed=solvent_seed,
        keep_out_positions=reserved,
    )
    active_point = np.array([water_site.x_A, water_site.y_A, water_site.z_A])
    reactive_index = solvent.choose_reactive_molecule(seed, active_point)

    states = {
        "solvated_clean": solvent.assemble_solvated(seed),
        "solvated_volmer_initial": solvent.assemble_solvated(
            seed, reactive_index=reactive_index, reactive_placements=initial
        ),
        "solvated_volmer_final": solvent.assemble_solvated(
            seed, reactive_index=reactive_index, reactive_placements=final
        ),
    }
    _assert_pair_integrity(
        states["solvated_volmer_initial"], states["solvated_volmer_final"]
    )
    return states


def _recorded_pair_recipe(recipe: dict[str, Any]) -> dict[str, Any] | None:
    """The recorded Volmer pair identity of a joint water group, if any.

    `solvated_clean` is not a reaction endpoint and carries no pair, so the
    identity is taken from whichever member recorded one. Members of one
    group are all realizations of the SAME (pair, packing), so any of them
    answers; the planner emits them in sorted hypothesis-key order, so
    taking the first that records a pair is deterministic.
    """
    for member in recipe.get("members", []):
        if member.get("water_site_class") is not None:
            return dict(member)
    return None


def production_solvent_seed(
    *, project_seed: int, hypothesis_key: str, packing_index: int = 0
) -> int:
    """Deterministic SHA256-derived solvent seed (never `hash()`).

    Packing 0 is the unchanged frozen v1 seed. Further packings derive
    their own seed through the SAME rule the preview generator uses
    (`presage.ensemble.surface.water.packing_seed`), so "packing k" means
    one thing across preview and production.
    """
    base = derive_seed(project_seed, "production_solvent", hypothesis_key)
    return solvent.packing_seed(base, packing_index)
