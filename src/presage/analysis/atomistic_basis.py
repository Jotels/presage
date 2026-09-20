"""Layer A -> a composition-resolved atomistic basis, A_k(x_Mo).

Turns the two frozen atomistic releases -- the Stage-F descriptor table and
the geometry feature table -- into a small, CURATED set of curves over the
candidate deposited-film composition support.

CURATED, NOT SWEPT. Every base feature is declared here with its physical
group, units, safety class, structural scope, direction and the aggregators
that are valid for it. Nothing is thrown through mean/min/max because it
happens to be numeric. Three categories are excluded outright:

  * QC values (`oc25_structural_final_max_force_eV_per_A`) -- relaxation
    quality, not physics;
  * indexing coordinates (`oc25_structural_total_metal_x_Mo`) -- that IS the
    composition axis, not a discovery descriptor;
  * geometry diagnostics (search radius, provenance status strings) -- they
    describe the algorithm, not the material.

Two absolute model energies (`omat_relaxed_energy_eV_per_atom`,
`oc25_bulk_reference_proxy_eV_per_atom`) are admitted for DISPERSION ONLY.
Their mean is dominated by the arbitrary reference and by composition; their
spread AT FIXED COMPOSITION AND FIXED TASK is a difference of same-task
energies, so the reference cancels and "how far apart are the polymorphs"
survives.

THE CONTRACT IS ENFORCED, NOT ASSUMED. `relative_only` descriptors carry an
unknown species-dependent offset, so `oc25_raw_attachment_delta_E_eV` and
`oc25_oxygen_coverage_attachment_proxy_eV` are split into separate base
features per ADDED STOICHIOMETRY and never pooled across them. No OMat value
ever meets an OC25 value in an arithmetic expression anywhere in this module.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from presage.analysis.recipe_inputs import BOLTZMANN_eV_per_K

# Softmin reference temperature. A fixed, declared constant used only to
# soften a minimum over alternative reaction sites -- never fitted, and
# never the deposition temperature (that would make an atomistic base
# feature depend on the recipe, which is the NEXT layer's job).
SOFTMIN_T_K = 300.0

# Thermoneutral closeness widths, exp(-|E|/tau). Fixed hypothesis probes.
THERMONEUTRAL_TAU_eV: tuple[float, ...] = (0.25, 0.50, 1.00)

# A spread over one sample is not a spread.
MIN_ROWS_FOR_DISPERSION = 2

# Stage-F names this module refuses to treat as physics.
EXCLUDED_STAGE_F: dict[str, str] = {
    "oc25_structural_final_max_force_eV_per_A": (
        "relaxation QC, not a material property"
    ),
    "oc25_structural_total_metal_x_Mo": (
        "the composition coordinate itself; using it as a descriptor would "
        "just re-encode the axis the basis is indexed on"
    ),
}
ABSOLUTE_ENERGY_DISPERSION_ONLY: dict[str, str] = {
    "omat_relaxed_energy_eV_per_atom": (
        "absolute OMat model energy: only its spread at fixed composition "
        "and fixed task is reference-free"
    ),
    "oc25_bulk_reference_proxy_eV_per_atom": (
        "absolute OC25 model energy: dispersion only, same reasoning"
    ),
}

Aggregator = str
AGGREGATORS: tuple[Aggregator, ...] = (
    "mean",
    "family_balanced_mean",
    "facet_balanced_mean",
    "median",
    "spread",
    "min",
    "max",
    "softmin",
)
DISPERSION_AGGREGATORS: frozenset[str] = frozenset({"spread"})


@dataclass(frozen=True)
class AtomisticBaseFeature:
    """One physical quantity, and how it may legitimately be summarized."""

    key: str
    source: str  # "stage_f" | "geometry"
    column: str
    group: str
    units: str
    safety_class: str
    aggregators: tuple[Aggregator, ...]
    rationale: str
    task: str | None = None
    structure_scope: tuple[str, ...] = ()
    stoichiometry_group: str | None = None
    direction: str | None = None
    row_transform: Callable[[pd.Series], pd.Series] | None = None
    transform_note: str | None = None

    def curve_keys(self) -> list[tuple[str, Aggregator]]:
        return [(self.key, aggregator) for aggregator in self.aggregators]


def _closeness(tau: float) -> Callable[[pd.Series], pd.Series]:
    def transform(values: pd.Series) -> pd.Series:
        return np.exp(-values.abs() / tau)

    return transform


def _stage_f(
    key: str,
    column: str,
    group: str,
    units: str,
    safety_class: str,
    aggregators: tuple[str, ...],
    rationale: str,
    *,
    task: str,
    stoichiometry_group: str | None = None,
    direction: str | None = None,
    row_transform: Callable[[pd.Series], pd.Series] | None = None,
    transform_note: str | None = None,
) -> AtomisticBaseFeature:
    return AtomisticBaseFeature(
        key=key,
        source="stage_f",
        column=column,
        group=group,
        units=units,
        safety_class=safety_class,
        aggregators=aggregators,
        rationale=rationale,
        task=task,
        stoichiometry_group=stoichiometry_group,
        direction=direction,
        row_transform=row_transform,
        transform_note=transform_note,
    )


def _geometry(
    column: str,
    group: str,
    units: str,
    scope: tuple[str, ...],
    aggregators: tuple[str, ...],
    rationale: str,
    *,
    direction: str | None = None,
) -> AtomisticBaseFeature:
    scope_tag = "".join(sorted(s[0] for s in scope))
    return AtomisticBaseFeature(
        key=f"geom_{column}_{scope_tag}",
        source="geometry",
        column=column,
        group=group,
        units=units,
        safety_class="geometric_measurement",
        aggregators=aggregators,
        rationale=rationale,
        structure_scope=scope,
        direction=direction,
    )


_LOWER_STABLE = "lower_is_more_stable"
_SLAB = ("surface", "interface")


def _stage_f_features() -> list[AtomisticBaseFeature]:
    features: list[AtomisticBaseFeature] = [
        # --- 1. bulk stability / formation -----------------------------
        _stage_f(
            "omat_mixing_energy",
            "omat_elemental_mixing_energy_eV_per_atom",
            "bulk_stability",
            "eV/atom",
            "task_consistent_proxy",
            ("family_balanced_mean", "median", "spread", "min"),
            "alloy formation tendency against the relaxed OMat elemental "
            "endpoints; not a hull energy",
            task="omat",
            direction=_LOWER_STABLE,
        ),
        _stage_f(
            "omat_negative_mixing_energy",
            "omat_elemental_mixing_energy_eV_per_atom",
            "bulk_stability",
            "eV/atom",
            "task_consistent_proxy",
            ("family_balanced_mean",),
            "explicit sign alias so 'more stable mixing = larger' is "
            "available literally; carries no information the signed value "
            "does not",
            task="omat",
            direction="higher_is_more_stable",
            row_transform=lambda values: -values,
            transform_note="negated",
        ),
        _stage_f(
            "omat_fcc_vs_bcc_preference",
            "omat_fcc_vs_bcc_preference_eV_per_atom",
            "bulk_stability",
            "eV/atom",
            "reference_safe",
            ("mean",),
            "lattice-family preference at one exact composition; one value "
            "per composition, so only a mean is defined",
            task="omat",
        ),
        _stage_f(
            "omat_ordered_vs_disordered_preference",
            "omat_ordered_vs_disordered_preference_eV_per_atom",
            "bulk_stability",
            "eV/atom",
            "reference_safe",
            ("mean",),
            "ordering tendency at the ordered phases' own compositions; very "
            "sparse support",
            task="omat",
        ),
        _stage_f(
            "omat_relaxed_energy_dispersion",
            "omat_relaxed_energy_eV_per_atom",
            "bulk_stability",
            "eV/atom",
            "reference_safe_dispersion_only",
            ("spread",),
            ABSOLUTE_ENERGY_DISPERSION_ONLY["omat_relaxed_energy_eV_per_atom"],
            task="omat",
        ),
        _stage_f(
            "oc25_bulk_reference_dispersion",
            "oc25_bulk_reference_proxy_eV_per_atom",
            "bulk_stability",
            "eV/atom",
            "reference_safe_dispersion_only",
            ("spread",),
            ABSOLUTE_ENERGY_DISPERSION_ONLY["oc25_bulk_reference_proxy_eV_per_atom"],
            task="oc25",
        ),
        # --- 2. nonequilibrium / trapping ------------------------------
        _stage_f(
            "omat_relaxation_release",
            "omat_relaxation_release_eV_per_atom",
            "metastability",
            "eV/atom",
            "reference_safe",
            ("family_balanced_mean", "spread", "max"),
            "energy released relaxing a generated hypothesis; how far the "
            "as-generated geometry sat from its local minimum",
            task="omat",
        ),
        _stage_f(
            "omat_distortion_penalty",
            "omat_distortion_relaxation_penalty_eV_per_atom",
            "metastability",
            "eV/atom",
            "reference_safe",
            ("family_balanced_mean", "median", "spread", "min"),
            "excess of a distorted hypothesis above the best crystalline "
            "reference at the same composition",
            task="omat",
            direction=_LOWER_STABLE,
        ),
        _stage_f(
            "omat_distortion_recoverability",
            "omat_distortion_recoverability_eV_per_atom",
            "metastability",
            "eV/atom",
            "reference_safe",
            ("family_balanced_mean", "spread", "max"),
            "how much of an imposed distortion relaxation gives back",
            task="omat",
        ),
        _stage_f(
            "omat_melt_quench_excess",
            "omat_melt_quench_excess_energy_eV_per_atom",
            "metastability",
            "eV/atom",
            "reference_safe",
            ("family_balanced_mean", "median", "min"),
            "excess of a melt-quenched candidate above the crystalline "
            "reference; a disorder-trapping proxy",
            task="omat",
            direction=_LOWER_STABLE,
        ),
        # --- 3. surface / segregation ----------------------------------
        _stage_f(
            "oc25_segregation_energy",
            "oc25_segregation_energy_eV",
            "surface_energetics",
            "eV",
            "reference_safe",
            ("facet_balanced_mean", "median", "spread", "min", "softmin"),
            "same-composition, same-cell surface rearrangement energy; "
            "negative means the rearranged surface is preferred",
            task="oc25",
            direction=_LOWER_STABLE,
        ),
        _stage_f(
            "oc25_vacancy_proxy",
            "oc25_vacancy_formation_proxy_eV",
            "surface_energetics",
            "eV",
            "task_consistent_proxy",
            ("mean", "min"),
            "surface vacancy cost against an OC25 elemental chemical "
            "potential proxy; not a true formation energy",
            task="oc25",
        ),
        _stage_f(
            "oc25_surface_reference_excess",
            "oc25_elemental_reference_excess_eV_per_A2",
            "surface_energetics",
            "eV/A^2",
            "task_consistent_proxy",
            ("facet_balanced_mean", "spread", "min"),
            "per-area excess against OC25 elemental references; explicitly "
            "NOT a surface energy, comparable only within this campaign",
            task="oc25",
            direction=_LOWER_STABLE,
        ),
        # --- 4. HER reaction proxies -----------------------------------
        _stage_f(
            "oc25_dry_volmer_reaction_energy",
            "oc25_dry_volmer_reaction_energy_eV",
            "her_reaction",
            "eV",
            "reference_safe",
            ("facet_balanced_mean", "median", "spread", "min", "softmin"),
            "electronic reaction energy of the dry Volmer step between two "
            "jointly materialized endpoints; NOT a CHE free energy",
            task="oc25",
        ),
        _stage_f(
            "oc25_solvated_volmer_reaction_energy",
            "oc25_solvated_volmer_reaction_energy_eV",
            "her_reaction",
            "eV",
            "reference_safe",
            ("facet_balanced_mean", "median", "min"),
            "the same step under an unequilibrated explicit-water precursor",
            task="oc25",
        ),
        _stage_f(
            "oc25_structural_rms_displacement",
            "oc25_structural_rms_displacement_A",
            "reconstruction",
            "A",
            "reference_safe",
            ("facet_balanced_mean", "median", "spread", "max"),
            "all-atom relaxation displacement of a production interface",
            task="oc25",
        ),
    ]
    # Thermoneutral closeness: a per-structure bounded transform, so the
    # aggregate means "how many of these sites sit near thermoneutral",
    # not "how close is the average reaction energy to zero".
    for label, column in (
        ("dry", "oc25_dry_volmer_reaction_energy_eV"),
        ("solvated", "oc25_solvated_volmer_reaction_energy_eV"),
    ):
        for tau in THERMONEUTRAL_TAU_eV:
            tag = f"{tau:.2f}".replace(".", "p")
            features.append(
                _stage_f(
                    f"oc25_{label}_volmer_thermoneutral_closeness_tau{tag}",
                    column,
                    "her_reaction",
                    "dimensionless",
                    "reference_safe",
                    ("facet_balanced_mean", "max"),
                    f"exp(-|E|/{tau} eV) per reaction pair: closeness to a "
                    "thermoneutral ELECTRONIC reaction energy. Not delta_G_H, "
                    "not a free-energy volcano, no potential enters",
                    task="oc25",
                    row_transform=_closeness(tau),
                    transform_note=f"exp(-|E|/{tau})",
                )
            )
    # relative_only proxies, split by added stoichiometry and NEVER pooled.
    for stoichiometry in ('{"H": 1}', '{"O": 1}', '{"H": 1, "O": 1}'):
        tag = (
            stoichiometry.replace('"', "")
            .replace("{", "")
            .replace("}", "")
            .replace(": ", "")
            .replace(", ", "_")
        )
        features.append(
            _stage_f(
                f"oc25_raw_attachment_{tag}",
                "oc25_raw_attachment_delta_E_eV",
                "her_reaction",
                "eV",
                "relative_only",
                ("facet_balanced_mean", "median", "spread", "min"),
                "parent-relative attachment energy. It carries an unknown "
                f"species-dependent offset, so only states adding exactly "
                f"{stoichiometry} are pooled here",
                task="oc25",
                stoichiometry_group=stoichiometry,
            )
        )
    for n_oxygen in (1, 2, 4):
        features.append(
            _stage_f(
                f"oc25_oxygen_coverage_attachment_O{n_oxygen}",
                "oc25_oxygen_coverage_attachment_proxy_eV",
                "her_reaction",
                "eV",
                "relative_only",
                ("mean", "min"),
                f"oxygen-coverage attachment for exactly {n_oxygen} added O. "
                "Different oxygen counts are different reactions and are "
                "never averaged together",
                task="oc25",
                stoichiometry_group=f'{{"O": {n_oxygen}}}',
            )
        )
    return features


def _geometry_features() -> list[AtomisticBaseFeature]:
    bulk = ("bulk",)
    return [
        # --- 5a. bulk packing / local environment ----------------------
        _geometry(
            "volume_per_metal_atom_A3", "packing", "A^3", bulk,
            ("family_balanced_mean", "spread"),
            "atomic volume of the 3D-periodic metal cell",
        ),
        _geometry(
            "metal_number_density_A3_inv", "packing", "1/A^3", bulk,
            ("family_balanced_mean",), "metal atoms per unit volume",
        ),
        _geometry(
            "metal_nn_d1_mean_A", "packing", "A", bulk,
            ("family_balanced_mean", "spread"),
            "mean nearest metal-metal separation, periodic images included",
        ),
        _geometry(
            "metal_nn_d1_std_A", "packing", "A", bulk,
            ("family_balanced_mean",),
            "spread of nearest-neighbour distance across centres: local "
            "bond-length disorder",
        ),
        _geometry(
            "metal_first12_mean_distance_A", "packing", "A", bulk,
            ("family_balanced_mean",), "mean of the 12 nearest distances",
        ),
        _geometry(
            "local_x_Mo_nn6_mean", "local_chemistry", "fraction", bulk,
            ("family_balanced_mean",),
            "tie-averaged Mo fraction among the 6 nearest metal neighbours",
        ),
        _geometry(
            "local_x_Mo_nn6_std", "local_chemistry", "fraction", bulk,
            ("family_balanced_mean",),
            "heterogeneity of the local Mo environment: clustering vs mixing",
        ),
        _geometry(
            "local_x_Mo_nn12_std", "local_chemistry", "fraction", bulk,
            ("family_balanced_mean",), "the same at the wider shell",
        ),
        _geometry(
            "nearest_Ni_to_Mo_distance_mean_A", "local_chemistry", "A", bulk,
            ("family_balanced_mean",), "mean Ni-to-nearest-Mo separation",
        ),
        _geometry(
            "nearest_Mo_to_Mo_distance_mean_A", "local_chemistry", "A", bulk,
            ("family_balanced_mean",),
            "mean Mo-to-nearest-Mo separation: Mo clustering length",
        ),
        # --- 5b. surface composition / morphology ----------------------
        _geometry(
            "top_layer_x_Mo", "surface_composition", "fraction", _SLAB,
            ("facet_balanced_mean", "spread", "max"),
            "Mo fraction of the tracked outermost crystallographic layer",
        ),
        _geometry(
            "second_layer_x_Mo", "surface_composition", "fraction", _SLAB,
            ("facet_balanced_mean",), "Mo fraction of the second layer",
        ),
        _geometry(
            "top_minus_total_x_Mo", "surface_composition", "fraction", _SLAB,
            ("facet_balanced_mean", "max"),
            "surface Mo enrichment relative to the whole slab",
        ),
        _geometry(
            "top_minus_second_x_Mo", "surface_composition", "fraction", _SLAB,
            ("facet_balanced_mean",), "outermost-vs-subsurface Mo contrast",
        ),
        _geometry(
            "top_layer_metal_areal_density_A2_inv",
            "surface_morphology", "1/A^2", _SLAB,
            ("facet_balanced_mean",), "exposed metal atoms per unit area",
        ),
        _geometry(
            "top_layer_rumpling_std_A", "surface_morphology", "A", _SLAB,
            ("facet_balanced_mean", "max"),
            "out-of-plane corrugation of the relaxed outermost layer",
        ),
        _geometry(
            "top_layer_rumpling_peak_to_peak_A",
            "surface_morphology", "A", _SLAB,
            ("facet_balanced_mean",), "worst-case corrugation of that layer",
        ),
        _geometry(
            "top_to_second_layer_mean_spacing_A",
            "surface_morphology", "A", _SLAB,
            ("facet_balanced_mean",), "first interlayer spacing after relaxation",
        ),
        _geometry(
            "top_layer_nn_d1_mean_A", "surface_morphology", "A", _SLAB,
            ("facet_balanced_mean",),
            "nearest metal separation seen from an exposed atom",
        ),
        _geometry(
            "top_layer_first6_mean_distance_A",
            "surface_morphology", "A", _SLAB,
            ("facet_balanced_mean",), "exposed-site packing scale",
        ),
        _geometry(
            "top_layer_local_x_Mo_nn6_mean",
            "surface_composition", "fraction", _SLAB,
            ("facet_balanced_mean",), "Mo in the immediate environment of an "
            "exposed atom",
        ),
        _geometry(
            "top_layer_local_x_Mo_nn12_mean",
            "surface_composition", "fraction", _SLAB,
            ("facet_balanced_mean",), "the same at the wider shell",
        ),
        # --- 5c. reconstruction ----------------------------------------
        _geometry(
            "all_atom_rms_displacement_A", "reconstruction", "A", _SLAB,
            ("facet_balanced_mean", "max"),
            "how far the as-built hypothesis moved during relaxation",
        ),
        _geometry(
            "metal_rms_displacement_A", "reconstruction", "A", _SLAB,
            ("facet_balanced_mean", "max"), "the metal lattice's share of it",
        ),
        _geometry(
            "metal_max_displacement_A", "reconstruction", "A", _SLAB,
            ("facet_balanced_mean",), "the single largest metal excursion",
        ),
        _geometry(
            "top_layer_metal_rms_displacement_A",
            "reconstruction", "A", _SLAB,
            ("facet_balanced_mean", "max"),
            "reconstruction confined to the exposed layer",
        ),
        _geometry(
            "nonmetal_rms_displacement_A", "reconstruction", "A",
            ("interface",), ("facet_balanced_mean",),
            "adsorbate and water rearrangement during relaxation",
        ),
        # --- 5d. adsorbate / interface geometry ------------------------
        _geometry(
            "H_nearest_metal_mean_A", "adsorbate_geometry", "A",
            ("interface",), ("facet_balanced_mean", "min"),
            "mean H-to-nearest-metal distance",
        ),
        _geometry(
            "H_nearest_metal_min_A", "adsorbate_geometry", "A",
            ("interface",), ("facet_balanced_mean",),
            "closest H-metal contact in the cell",
        ),
        _geometry(
            "O_nearest_metal_mean_A", "adsorbate_geometry", "A",
            ("interface",), ("facet_balanced_mean", "min"),
            "mean O-to-nearest-metal distance",
        ),
        _geometry(
            "H_nearest_Ni_mean_A", "adsorbate_geometry", "A",
            ("interface",), ("facet_balanced_mean",), "H-to-nearest-Ni distance",
        ),
        _geometry(
            "H_nearest_Mo_mean_A", "adsorbate_geometry", "A",
            ("interface",), ("facet_balanced_mean",), "H-to-nearest-Mo distance",
        ),
        _geometry(
            "O_nearest_Mo_mean_A", "adsorbate_geometry", "A",
            ("interface",), ("facet_balanced_mean",), "O-to-nearest-Mo distance",
        ),
        _geometry(
            "H_height_above_top_metal_plane_mean_A",
            "adsorbate_geometry", "A", ("interface",),
            ("facet_balanced_mean",),
            "signed H height above the tracked relaxed top metal plane; a "
            "geometric height, not a binding energy",
        ),
        _geometry(
            "H_height_above_top_metal_plane_min_A",
            "adsorbate_geometry", "A", ("interface",),
            ("facet_balanced_mean", "min"), "the lowest-sitting H",
        ),
        _geometry(
            "O_height_above_top_metal_plane_min_A",
            "adsorbate_geometry", "A", ("interface",),
            ("facet_balanced_mean",), "the lowest-sitting O",
        ),
        _geometry(
            "nearest_OH_distance_mean_A", "adsorbate_geometry", "A",
            ("interface",), ("facet_balanced_mean",),
            "per-H nearest-oxygen separation; a measured distance, no "
            "connectivity is inferred",
        ),
        _geometry(
            "nearest_OH_distance_min_A", "adsorbate_geometry", "A",
            ("interface",), ("facet_balanced_mean",),
            "the tightest O-H separation present",
        ),
        _geometry(
            "H_areal_density_A2_inv", "adsorbate_geometry", "1/A^2",
            ("interface",), ("facet_balanced_mean",),
            "hydrogen atoms per unit slab area; not a coverage in monolayers",
        ),
        _geometry(
            "O_areal_density_A2_inv", "adsorbate_geometry", "1/A^2",
            ("interface",), ("facet_balanced_mean",),
            "oxygen atoms per unit slab area; not a water density",
        ),
    ]


def atomistic_base_features() -> tuple[AtomisticBaseFeature, ...]:
    """Every curated base feature, Stage-F and geometry."""
    return tuple(_stage_f_features() + _geometry_features())


# --- Aggregation -----------------------------------------------------------


def _apply(values: pd.Series, aggregator: Aggregator) -> float:
    clean = values.dropna().astype(float)
    if clean.empty:
        return float("nan")
    if aggregator in ("mean", "family_balanced_mean", "facet_balanced_mean"):
        return float(clean.mean())
    if aggregator == "median":
        return float(clean.median())
    if aggregator == "spread":
        if len(clean) < MIN_ROWS_FOR_DISPERSION:
            return float("nan")
        return float(clean.std(ddof=0))
    if aggregator == "min":
        return float(clean.min())
    if aggregator == "max":
        return float(clean.max())
    if aggregator == "softmin":
        # Boltzmann-weighted mean over alternative realizations of the SAME
        # reaction/reference at one composition. Shifted by the minimum so
        # the exponential cannot overflow.
        kt = BOLTZMANN_eV_per_K * SOFTMIN_T_K
        shifted = clean - clean.min()
        weights = np.exp(-shifted / kt)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0.0:
            return float("nan")
        return float((clean * weights).sum() / total)
    raise ValueError(f"unknown aggregator {aggregator!r}")


_BALANCE_COLUMN = {
    "family_balanced_mean": "family",
    "facet_balanced_mean": "facet_label",
}


def aggregate(
    rows: pd.DataFrame, value_column: str, aggregator: Aggregator
) -> float:
    """Summarize one composition's rows under one declared aggregator.

    A balanced mean averages WITHIN each family (or facet) first and then
    across them, so a family that happens to have generated many more
    hypotheses cannot dominate the composition's value merely by count.
    """
    if rows.empty:
        return float("nan")
    balance = _BALANCE_COLUMN.get(aggregator)
    if balance is None or balance not in rows.columns:
        return _apply(rows[value_column], aggregator)
    per_group = [
        _apply(group[value_column], "mean")
        for _key, group in rows.groupby(rows[balance].fillna("__none__"), sort=True)
    ]
    finite = [value for value in per_group if np.isfinite(value)]
    if not finite:
        return float("nan")
    return float(np.mean(finite))


# --- Building the curves ---------------------------------------------------


@dataclass
class CompositionBasis:
    """`A_k(x_Mo)` for every curated (base feature, aggregator) pair."""

    curves: pd.DataFrame  # index: x_Mo, columns: curve key
    row_counts: pd.DataFrame
    features: dict[str, AtomisticBaseFeature]
    curve_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    issues: list[dict[str, str]] = field(default_factory=list)


def _stage_f_rows(
    descriptors: pd.DataFrame, feature: AtomisticBaseFeature
) -> pd.DataFrame:
    rows = descriptors[
        (descriptors["descriptor_name"] == feature.column)
        & (descriptors["status"] == "computed")
    ].copy()
    if feature.stoichiometry_group is not None and not rows.empty:
        keep = []
        for payload in rows["extra_json"]:
            if not isinstance(payload, str):
                keep.append(False)
                continue
            extra = json.loads(payload)
            if "added_stoichiometry" in extra:
                key = json.dumps(extra["added_stoichiometry"], sort_keys=True)
            elif "delta_N_O" in extra:
                key = f"delta_N_O={extra['delta_N_O']}"
            else:
                key = ""
            keep.append(key == feature.stoichiometry_group)
        rows = rows[pd.Series(keep, index=rows.index)]
    return rows


def build_composition_basis(
    *,
    descriptors: pd.DataFrame,
    geometry: pd.DataFrame,
    support: list[float],
) -> CompositionBasis:
    """Evaluate every curated curve on the candidate composition support."""
    features = {feature.key: feature for feature in atomistic_base_features()}
    index = pd.Index(support, name="x_Mo")
    curve_columns: dict[str, list[float]] = {}
    count_columns: dict[str, list[int]] = {}
    meta: dict[str, dict[str, Any]] = {}
    issues: list[dict[str, str]] = []

    for feature in features.values():
        if feature.source == "stage_f":
            rows = _stage_f_rows(descriptors, feature)
        else:
            rows = geometry[
                geometry["structure_class"].isin(feature.structure_scope)
            ].copy()
        value_column = "value" if feature.source == "stage_f" else feature.column
        if value_column not in rows.columns:
            issues.append(
                {
                    "issue_code": "atomistic_source_column_missing",
                    "severity": "error",
                    "experiment_id": "",
                    "message": (
                        f"{feature.key}: column {value_column!r} absent from "
                        f"the {feature.source} release"
                    ),
                }
            )
            continue
        rows = rows[rows["nominal_x_Mo"].isin(support)]
        if feature.row_transform is not None and not rows.empty:
            rows = rows.assign(
                **{value_column: feature.row_transform(rows[value_column])}
            )
        if rows.empty:
            issues.append(
                {
                    "issue_code": "atomistic_group_empty",
                    "severity": "warning",
                    "experiment_id": "",
                    "message": (
                        f"{feature.key}: no computed rows on the candidate "
                        "composition support"
                    ),
                }
            )

        by_composition = {
            float(x): group for x, group in rows.groupby("nominal_x_Mo", sort=True)
        }
        for aggregator in feature.aggregators:
            key = f"{feature.key}__{aggregator}"
            values = []
            row_counts = []
            for x in support:
                group = by_composition.get(float(x))
                if group is None or group.empty:
                    values.append(float("nan"))
                    row_counts.append(0)
                    continue
                values.append(aggregate(group, value_column, aggregator))
                row_counts.append(int(group[value_column].notna().sum()))
            curve_columns[key] = values
            count_columns[key] = row_counts
            meta[key] = {
                "base_feature": feature.key,
                "aggregation": aggregator,
                "atomistic_source": feature.source,
                "atomistic_column": feature.column,
                "atomistic_group": feature.group,
                "units": feature.units,
                "safety_class": feature.safety_class,
                "source_task": feature.task,
                "structure_scope": list(feature.structure_scope),
                "stoichiometry_group": feature.stoichiometry_group,
                "direction": feature.direction,
                "row_transform": feature.transform_note,
                "rationale": feature.rationale,
                "n_supported_compositions": int(
                    sum(1 for value in values if np.isfinite(value))
                ),
            }
    curves = pd.DataFrame(curve_columns, index=index, dtype=float)
    counts = pd.DataFrame(count_columns, index=index, dtype=int)
    return CompositionBasis(
        curves=curves,
        row_counts=counts,
        features=features,
        curve_meta=meta,
        issues=issues,
    )
