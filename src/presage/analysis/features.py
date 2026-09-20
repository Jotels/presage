"""The frozen geometry-feature contract: what each column actually measures.

Layer A of the downstream analysis is a LABEL-BLIND, RECIPE-BLIND table of
DIRECT STRUCTURAL MEASUREMENTS taken on the relaxed production-campaign
geometries. Nothing here is a physics score, a fitted quantity, or a
function of any synthesis variable, and nothing here reads an experimental
outcome.

Names are literal on purpose. A nearest-six Mo fraction is not a
"coordination number" (PRESAGE has no bond criterion to coordinate with);
oxygen atoms per slab area is not a "water density"; a measured O-H
separation is not an "O-H bond length" unless connectivity is known, and
it is not. Every definition below says exactly which atoms entered it, so
a reviewer can check the claim rather than trust the name.

Only quantities that describe the MATERIAL live here. Columns that
describe how the measurement was obtained -- the neighbour search radius
the expansion happened to need, the provenance status strings -- are
`DIAGNOSTIC_COLUMNS` instead: they are in the table for review, and must
never be handed to the later descriptor search as candidate physics.

`applies_to` is the APPLICABILITY RULE, not a filter that was applied
afterwards: a cell that is null because the feature is undefined for that
structure class (no Mo in a pure-Ni slab, no top layer in a bulk cell) is
normal missingness and is never an issue, and is never a zero.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

GEOMETRY_CONTRACT_VERSION = 1

# Structure classes the applicability rules are written against.
BULK = "bulk"
SURFACE = "surface"
INTERFACE = "interface"

ALL_CLASSES = (BULK, SURFACE, INTERFACE)
SLAB_CLASSES = (SURFACE, INTERFACE)


class GeometryFeature(BaseModel):
    """One numeric column of `geometry_features.csv`."""

    model_config = ConfigDict(extra="forbid")

    name: str
    group: str
    units: str
    definition: str
    applies_to: tuple[str, ...]
    applicability_rule: str


def _f(
    name: str,
    group: str,
    units: str,
    definition: str,
    applies_to: tuple[str, ...],
    rule: str,
) -> GeometryFeature:
    return GeometryFeature(
        name=name,
        group=group,
        units=units,
        definition=definition,
        applies_to=applies_to,
        applicability_rule=rule,
    )


_COUNT_RULE = "Always defined; a species absent from the structure counts 0."
_METAL_RULE = (
    "Defined wherever the structure contains at least one Ni/Mo atom and the "
    "deterministic periodic neighbour search established 12 metal neighbours "
    "for every metal centre."
)
_BULK_DENSITY_RULE = (
    "ONLY for structures that are periodic in all three directions AND "
    "contain no non-metal atoms. A slab carries vacuum inside its cell, so "
    "its cell volume is not a material volume and no density is reported for "
    "it -- null, never a misleadingly small number."
)
_SLAB_RULE = (
    "Slabs only (periodic in a and b, non-periodic along the surface normal)."
)
_LAYER_RULE = (
    "Slabs whose crystallographic metal layers were resolved on a PRISTINE "
    "(as-built, unrelaxed) slab and tracked into the relaxed structure by a "
    "verified atom-index correspondence, so relaxation-induced rumpling "
    "cannot reclassify a layer. `layer_provenance_status` records whether "
    "the membership came from the pristine ROOT slab (primary route) or from "
    "this node's own materialized starting structure (fallback, which was "
    "itself built on an already-relaxed parent). Null when neither route "
    "succeeded -- an issue is recorded in that case."
)
_DISPLACEMENT_RULE = (
    "Only when this relaxation's own labelled starting structure was found "
    "AND start/final agree on atom count, element-by-element species order, "
    "periodicity and cell. Atom correspondence is never re-derived by "
    "structure matching; where it cannot be asserted the cells are null and "
    "`displacement_reference_status` says why."
)
_H_RULE = "Only when the structure contains at least one H atom."
_O_RULE = "Only when the structure contains at least one O atom."
_HO_RULE = "Only when the structure contains at least one H AND one O atom."


COMPOSITION_FEATURES: tuple[GeometryFeature, ...] = (
    _f(
        "n_atoms", "composition", "count",
        "Number of atoms in the relaxed production structure.",
        ALL_CLASSES, _COUNT_RULE,
    ),
    _f(
        "n_metal", "composition", "count",
        "Number of Ni or Mo atoms.", ALL_CLASSES, _COUNT_RULE,
    ),
    _f("n_Ni", "composition", "count", "Number of Ni atoms.", ALL_CLASSES, _COUNT_RULE),
    _f("n_Mo", "composition", "count", "Number of Mo atoms.", ALL_CLASSES, _COUNT_RULE),
    _f("n_H", "composition", "count", "Number of H atoms.", ALL_CLASSES, _COUNT_RULE),
    _f("n_O", "composition", "count", "Number of O atoms.", ALL_CLASSES, _COUNT_RULE),
    _f(
        "n_other_species", "composition", "count",
        "Atoms that are neither Ni, Mo, H nor O. Non-zero is reported as an "
        "issue rather than silently dropped.",
        ALL_CLASSES, _COUNT_RULE,
    ),
    _f(
        "total_metal_x_Mo", "composition", "fraction",
        "n_Mo / n_metal over the whole structure.",
        ALL_CLASSES, "Defined wherever the structure contains a metal atom.",
    ),
)

CELL_FEATURES: tuple[GeometryFeature, ...] = (
    _f(
        "cell_volume_A3", "bulk_packing", "A^3",
        "Volume of the periodic cell.", (BULK,), _BULK_DENSITY_RULE,
    ),
    _f(
        "volume_per_metal_atom_A3", "bulk_packing", "A^3",
        "cell_volume_A3 / n_metal.", (BULK,), _BULK_DENSITY_RULE,
    ),
    _f(
        "metal_number_density_A3_inv", "bulk_packing", "1/A^3",
        "n_metal / cell_volume_A3.", (BULK,), _BULK_DENSITY_RULE,
    ),
    _f(
        "surface_area_A2", "surface_geometry", "A^2",
        "In-plane cell area |a x b| of the slab.", SLAB_CLASSES, _SLAB_RULE,
    ),
)

NEIGHBOUR_FEATURES: tuple[GeometryFeature, ...] = (
    _f(
        "metal_nn_d1_mean_A", "metal_neighbour_order", "A",
        "Mean over metal centres of the distance to that centre's NEAREST "
        "metal neighbour, periodic images included.",
        ALL_CLASSES, _METAL_RULE,
    ),
    _f(
        "metal_nn_d1_std_A", "metal_neighbour_order", "A",
        "Population standard deviation of the same per-centre nearest "
        "metal-neighbour distance.",
        ALL_CLASSES, _METAL_RULE,
    ),
    _f(
        "metal_nn_d6_mean_A", "metal_neighbour_order", "A",
        "Mean over metal centres of the distance to the 6th nearest metal "
        "neighbour (an ORDER statistic, not a shell assignment).",
        ALL_CLASSES, _METAL_RULE,
    ),
    _f(
        "metal_nn_d12_mean_A", "metal_neighbour_order", "A",
        "Mean over metal centres of the distance to the 12th nearest metal "
        "neighbour.",
        ALL_CLASSES, _METAL_RULE,
    ),
    _f(
        "metal_first6_mean_distance_A", "metal_neighbour_order", "A",
        "Mean over metal centres of the MEAN of that centre's 6 nearest "
        "metal-neighbour distances.",
        ALL_CLASSES, _METAL_RULE,
    ),
    _f(
        "metal_first12_mean_distance_A", "metal_neighbour_order", "A",
        "Mean over metal centres of the MEAN of that centre's 12 nearest "
        "metal-neighbour distances.",
        ALL_CLASSES, _METAL_RULE,
    ),
)

# --- Diagnostics, deliberately NOT part of the feature basis ---------------
# These columns exist so a reviewer can see HOW a number was obtained. They
# describe the algorithm, not the material, and must never be handed to the
# later descriptor-search stage as candidate physics.
DIAGNOSTIC_COLUMNS: tuple[tuple[str, str], ...] = (
    (
        "metal_neighbour_search_radius_A",
        "Numerical radius the deterministic expansion happened to need "
        "before the 12-neighbour order and the species coverage were fully "
        "determined. A property of the SEARCH, not of the structure: the "
        "order statistics it produces are provably independent of it. NOT a "
        "candidate descriptor and NOT a bond cutoff.",
    ),
    (
        "metal_neighbour_order_status",
        "Whether that expansion succeeded (`determined`) or hit its maximum "
        "radius (`search_radius_exhausted`).",
    ),
    (
        "displacement_reference_status",
        "Why the reconstruction columns are populated or null.",
    ),
    (
        "layer_provenance_status",
        "Which route produced the crystallographic layer membership.",
    ),
    (
        "layer_count_source",
        "Where the intended layer count came from. Layer-dependent columns "
        "must be stratified on this.",
    ),
)

# Every nearest-k CHEMICAL fraction in this contract is tie-averaged. An
# ideal fcc centre has twelve exactly equidistant first-shell neighbours, so
# "the nearest six" is not a physically defined set; cutting it by stored
# atom order would let the same structure report a different chemistry after
# a harmless reordering. Neighbours strictly inside the boundary shell count
# normally, and the boundary shell contributes its OWN species fraction to
# whatever slots remain, for a total weight of exactly k.
_TIE_AVERAGED = (
    "Tie-averaged: neighbours sharing the k-th distance contribute the "
    "species fraction of their whole degenerate shell, so the value is "
    "invariant to atom storage order. "
)

LOCAL_CHEMISTRY_FEATURES: tuple[GeometryFeature, ...] = (
    _f(
        "local_x_Mo_nn6_mean", "local_chemistry", "fraction",
        _TIE_AVERAGED
        + "Mean over metal centres of the Mo fraction among that centre's 6 "
        "nearest metal neighbours. A k-nearest-neighbour chemical "
        "environment, NOT a coordination number.",
        ALL_CLASSES, _METAL_RULE,
    ),
    _f(
        "local_x_Mo_nn6_std", "local_chemistry", "fraction",
        "Population standard deviation across metal centres of the same "
        "tie-averaged nearest-6 Mo fraction.",
        ALL_CLASSES, _METAL_RULE,
    ),
    _f(
        "local_x_Mo_nn12_mean", "local_chemistry", "fraction",
        _TIE_AVERAGED
        + "Mean over metal centres of the Mo fraction among that centre's 12 "
        "nearest metal neighbours.",
        ALL_CLASSES, _METAL_RULE,
    ),
    _f(
        "local_x_Mo_nn12_std", "local_chemistry", "fraction",
        "Population standard deviation of the tie-averaged nearest-12 Mo "
        "fraction.",
        ALL_CLASSES, _METAL_RULE,
    ),
)


def _species_pair_rule(centre: str, neighbour: str) -> str:
    return (
        f"Only when the structure contains at least one {centre} AND one "
        f"{neighbour} atom, and every {centre} centre found a {neighbour} "
        "neighbour inside the deterministic search window. An absent species "
        "yields null, NEVER zero."
    )


SPECIES_PAIR_FEATURES: tuple[GeometryFeature, ...] = tuple(
    feature
    for centre, neighbour in (
        ("Ni", "Ni"), ("Ni", "Mo"), ("Mo", "Ni"), ("Mo", "Mo")
    )
    for feature in (
        _f(
            f"nearest_{centre}_to_{neighbour}_distance_mean_A",
            "species_resolved_neighbours", "A",
            f"Mean over {centre} centres of the distance to that centre's "
            f"nearest {neighbour} atom, periodic images included.",
            ALL_CLASSES, _species_pair_rule(centre, neighbour),
        ),
        _f(
            f"nearest_{centre}_to_{neighbour}_distance_min_A",
            "species_resolved_neighbours", "A",
            f"Smallest such {centre}-{neighbour} nearest-neighbour distance "
            "over all centres.",
            ALL_CLASSES, _species_pair_rule(centre, neighbour),
        ),
    )
)

LAYER_FEATURES: tuple[GeometryFeature, ...] = (
    _f(
        "intended_metal_layer_count", "surface_layers", "count",
        "Crystallographic metal layer count declared by the root slab "
        "materialization recipe (`size[2]`). Null when the root recipe "
        "declares no explicit layer count -- see `layer_count_source`.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "resolved_metal_layer_count", "surface_layers", "count",
        "Number of metal layers actually resolved on the starting structure "
        "after stepped-terrace coalescing.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "raw_metal_z_levels_at_layer_source", "surface_layers", "count",
        "Distinct seed-anchored metal z-levels detected in the structure the "
        "layers were resolved on (normally the PRISTINE root slab), BEFORE "
        "coalescing. On a stepped surface each crystallographic layer splits "
        "into several terrace heights, so this exceeds "
        "`resolved_metal_layer_count`.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_layer_n_metal", "surface_layers", "count",
        "Metal atoms in the outermost tracked crystallographic layer.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "second_layer_n_metal", "surface_layers", "count",
        "Metal atoms in the second tracked layer from the surface.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_layer_x_Mo", "surface_layers", "fraction",
        "Mo fraction of the tracked top layer.", SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "second_layer_x_Mo", "surface_layers", "fraction",
        "Mo fraction of the tracked second layer.", SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_minus_total_x_Mo", "surface_layers", "fraction",
        "top_layer_x_Mo - total_metal_x_Mo: surface Mo enrichment relative to "
        "the whole slab.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_minus_second_x_Mo", "surface_layers", "fraction",
        "top_layer_x_Mo - second_layer_x_Mo.", SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_layer_metal_areal_density_A2_inv", "surface_layers", "1/A^2",
        "top_layer_n_metal / surface_area_A2.", SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_metal_plane_z_A", "surface_layers", "A",
        "Mean z of the tracked top-layer metal atoms IN THE RELAXED "
        "structure. This is the explicit reference plane every "
        "height-above-surface feature below is measured from.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_layer_rumpling_std_A", "surface_layers", "A",
        "Population standard deviation of the relaxed z coordinates of the "
        "tracked top-layer metal atoms.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_layer_rumpling_peak_to_peak_A", "surface_layers", "A",
        "max(z) - min(z) over the same tracked top-layer metal atoms.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_to_second_layer_mean_spacing_A", "surface_layers", "A",
        "Mean relaxed z of the tracked top layer minus mean relaxed z of the "
        "tracked second layer.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
)

TOP_LAYER_ENVIRONMENT_FEATURES: tuple[GeometryFeature, ...] = (
    _f(
        "top_layer_nn_d1_mean_A", "top_layer_environment", "A",
        "Mean over TRACKED TOP-LAYER metal centres of the distance to the "
        "nearest metal atom anywhere in the structure.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_layer_first6_mean_distance_A", "top_layer_environment", "A",
        "Mean over top-layer metal centres of the mean of their 6 nearest "
        "metal-neighbour distances.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_layer_first12_mean_distance_A", "top_layer_environment", "A",
        "Mean over top-layer metal centres of the mean of their 12 nearest "
        "metal-neighbour distances.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_layer_local_x_Mo_nn6_mean", "top_layer_environment", "fraction",
        _TIE_AVERAGED
        + "Mean over top-layer metal centres of the Mo fraction among their 6 "
        "nearest metal neighbours (neighbours may lie in any layer).",
        SLAB_CLASSES, _LAYER_RULE,
    ),
    _f(
        "top_layer_local_x_Mo_nn12_mean", "top_layer_environment", "fraction",
        _TIE_AVERAGED
        + "Mean over top-layer metal centres of the Mo fraction among their 12 "
        "nearest metal neighbours.",
        SLAB_CLASSES, _LAYER_RULE,
    ),
)

DISPLACEMENT_FEATURES: tuple[GeometryFeature, ...] = (
    _f(
        "all_atom_rms_displacement_A", "reconstruction", "A",
        "Root-mean-square minimum-image displacement of every atom between "
        "this relaxation's own starting structure and its relaxed structure.",
        ALL_CLASSES, _DISPLACEMENT_RULE,
    ),
    _f(
        "metal_rms_displacement_A", "reconstruction", "A",
        "The same RMS restricted to Ni/Mo atoms.", ALL_CLASSES, _DISPLACEMENT_RULE,
    ),
    _f(
        "metal_displacement_p90_A", "reconstruction", "A",
        "90th percentile (linear interpolation) of the per-metal-atom "
        "displacement magnitude.",
        ALL_CLASSES, _DISPLACEMENT_RULE,
    ),
    _f(
        "metal_max_displacement_A", "reconstruction", "A",
        "Largest single metal-atom displacement magnitude.",
        ALL_CLASSES, _DISPLACEMENT_RULE,
    ),
    _f(
        "nonmetal_rms_displacement_A", "reconstruction", "A",
        "The same RMS restricted to non-metal atoms; null when the structure "
        "has none.",
        ALL_CLASSES, _DISPLACEMENT_RULE,
    ),
    _f(
        "top_layer_metal_rms_displacement_A", "reconstruction", "A",
        "The same RMS restricted to the tracked top-layer metal atoms.",
        SLAB_CLASSES, _LAYER_RULE + " " + _DISPLACEMENT_RULE,
    ),
)

ADSORBATE_FEATURES: tuple[GeometryFeature, ...] = (
    _f(
        "H_nearest_metal_mean_A", "adsorbate_geometry", "A",
        "Mean over H atoms of the distance to the nearest Ni/Mo atom.",
        ALL_CLASSES, _H_RULE,
    ),
    _f(
        "H_nearest_metal_min_A", "adsorbate_geometry", "A",
        "Smallest H-to-nearest-metal distance in the structure.",
        ALL_CLASSES, _H_RULE,
    ),
    _f(
        "O_nearest_metal_mean_A", "adsorbate_geometry", "A",
        "Mean over O atoms of the distance to the nearest Ni/Mo atom.",
        ALL_CLASSES, _O_RULE,
    ),
    _f(
        "O_nearest_metal_min_A", "adsorbate_geometry", "A",
        "Smallest O-to-nearest-metal distance in the structure.",
        ALL_CLASSES, _O_RULE,
    ),
    _f(
        "H_nearest_Ni_mean_A", "adsorbate_geometry", "A",
        "Mean over H atoms of the distance to the nearest Ni atom.",
        ALL_CLASSES, _species_pair_rule("H", "Ni"),
    ),
    _f(
        "H_nearest_Mo_mean_A", "adsorbate_geometry", "A",
        "Mean over H atoms of the distance to the nearest Mo atom.",
        ALL_CLASSES, _species_pair_rule("H", "Mo"),
    ),
    _f(
        "O_nearest_Ni_mean_A", "adsorbate_geometry", "A",
        "Mean over O atoms of the distance to the nearest Ni atom.",
        ALL_CLASSES, _species_pair_rule("O", "Ni"),
    ),
    _f(
        "O_nearest_Mo_mean_A", "adsorbate_geometry", "A",
        "Mean over O atoms of the distance to the nearest Mo atom.",
        ALL_CLASSES, _species_pair_rule("O", "Mo"),
    ),
    _f(
        "nearest_OH_distance_mean_A", "adsorbate_geometry", "A",
        "Mean over H atoms of the distance to the nearest O atom. A measured "
        "SEPARATION: no molecular connectivity is inferred, so this is not "
        "called an O-H bond length.",
        ALL_CLASSES, _HO_RULE,
    ),
    _f(
        "nearest_OH_distance_min_A", "adsorbate_geometry", "A",
        "Smallest per-H nearest-oxygen distance.", ALL_CLASSES, _HO_RULE,
    ),
    _f(
        "nearest_OH_distance_max_A", "adsorbate_geometry", "A",
        "Largest per-H nearest-oxygen distance. Large values mark H atoms far "
        "from any oxygen (for example adsorbed H under a water film).",
        ALL_CLASSES, _HO_RULE,
    ),
)

SURFACE_RELATIVE_FEATURES: tuple[GeometryFeature, ...] = (
    _f(
        "H_height_above_top_metal_plane_mean_A", "surface_relative_geometry", "A",
        "Mean over H atoms of (z_H - top_metal_plane_z_A). A SIGNED "
        "GEOMETRIC HEIGHT above the tracked relaxed top-layer metal plane. "
        "Not an adsorption energy and not a free energy.",
        SLAB_CLASSES, _LAYER_RULE + " " + _H_RULE,
    ),
    _f(
        "H_height_above_top_metal_plane_min_A", "surface_relative_geometry", "A",
        "Smallest such H height (the H closest to, or deepest below, the "
        "reference plane).",
        SLAB_CLASSES, _LAYER_RULE + " " + _H_RULE,
    ),
    _f(
        "O_height_above_top_metal_plane_mean_A", "surface_relative_geometry", "A",
        "Mean over O atoms of (z_O - top_metal_plane_z_A).",
        SLAB_CLASSES, _LAYER_RULE + " " + _O_RULE,
    ),
    _f(
        "O_height_above_top_metal_plane_min_A", "surface_relative_geometry", "A",
        "Smallest such O height.", SLAB_CLASSES, _LAYER_RULE + " " + _O_RULE,
    ),
    _f(
        "H_areal_density_A2_inv", "surface_relative_geometry", "1/A^2",
        "n_H / surface_area_A2. Hydrogen atoms per unit SLAB AREA -- not a "
        "volumetric density and not a coverage in monolayers.",
        SLAB_CLASSES, _SLAB_RULE + " " + _H_RULE,
    ),
    _f(
        "O_areal_density_A2_inv", "surface_relative_geometry", "1/A^2",
        "n_O / surface_area_A2. Oxygen atoms per unit SLAB AREA -- not a "
        "water density.",
        SLAB_CLASSES, _SLAB_RULE + " " + _O_RULE,
    ),
)


def all_features() -> tuple[GeometryFeature, ...]:
    """Every numeric feature column, in table order."""
    return (
        *COMPOSITION_FEATURES,
        *CELL_FEATURES,
        *NEIGHBOUR_FEATURES,
        *LOCAL_CHEMISTRY_FEATURES,
        *SPECIES_PAIR_FEATURES,
        *LAYER_FEATURES,
        *TOP_LAYER_ENVIRONMENT_FEATURES,
        *DISPLACEMENT_FEATURES,
        *ADSORBATE_FEATURES,
        *SURFACE_RELATIVE_FEATURES,
    )


def feature_contract_payload() -> dict[str, object]:
    """The contract as written into `geometry_manifest.json`."""
    return {
        "geometry_contract_version": GEOMETRY_CONTRACT_VERSION,
        "policy": (
            "Direct structural measurements on relaxed production geometries "
            "only. No UMA inference, no energy value used, no synthesis/recipe "
            "variables, no experimental outcome. Missing-because-undefined is "
            "null, never zero, and never an issue."
        ),
        "groups": sorted({feature.group for feature in all_features()}),
        "features": [feature.model_dump(mode="json") for feature in all_features()],
        "diagnostic_columns": [
            {"name": name, "note": note} for name, note in DIAGNOSTIC_COLUMNS
        ],
        "diagnostic_columns_policy": (
            "Present in the table for review and debugging. They describe HOW "
            "a value was obtained, not the material, and must never be "
            "treated as candidate physics descriptors by the later "
            "recipe-operator stage."
        ),
    }
