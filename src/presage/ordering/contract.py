"""Predeclared v3 descriptor contract.

Frozen BEFORE any v3 UMA result exists. This declares what may later be
derived from the ordering-landscape results and under which safety class;
it implements no extraction and no outcome evaluation.

Every energy difference declared here is a SAME-TASK, SAME-COMPOSITION,
SAME-CELL OC25 difference (or a same-task OMat bulk quantity). No
descriptor mixes OMat and OC25 energies -- `validate_descriptor_contract`
rejects any that tried.

THERMAL-ACCESSIBILITY PROXIES. For one parent (one composition, one cell)
the relaxed ordering energies E_i of its planned states define

    p_i(T) = exp(-(E_i - E_min) / (k_B T)) / sum_j exp(-(E_j - E_min) / (k_B T))

over the SAMPLED states only. These are "sampled accessibility proxies",
not equilibrium probabilities: the enumeration is a preselected structural
sample, not the full configuration space, and no vibrational or
configurational entropy is included.
"""

from __future__ import annotations

from typing import Any

from presage.campaign.descriptors import (
    DescriptorDefinition,
    validate_descriptor_contract,
)

V3_DESCRIPTOR_CONTRACT_VERSION = 1

_SWAP_KINDS = [
    "surface_root_relax",
    "surface_derived_single_point",
    "surface_derived_relax",
]
_RELAXED_KINDS = ["surface_root_relax", "surface_derived_relax"]
_VOLMER_KINDS = ["surface_root_relax", "surface_derived_relax", "interface_relax"]


_BULK_KINDS = ["bulk_initial_single_point", "bulk_relax"]
_NEB_KINDS = ["neb"]
_HER_KINDS = ["interface_relax"]
_SURFACE_GEOMETRY_KINDS = [
    "surface_root_relax",
    "surface_derived_relax",
    "interface_relax",
]


def _omat(
    name: str,
    *,
    family: str,
    formula: str,
    units: str,
    notes: str,
    reference_class: str = "same_composition_same_task_relaxed_endpoints",
    safety: str = "reference_safe",
) -> DescriptorDefinition:
    """An OMat-only bulk descriptor. Never differenced against an OC25 energy."""
    return DescriptorDefinition(
        name=name,
        stage="F",
        formula=formula,
        units=units,
        safety_class=safety,  # type: ignore[arg-type]
        source_tasks=["omat"],
        source_node_kinds=_BULK_KINDS,
        reference_class=reference_class,
        requires_same_composition=True,
        notes=f"[{family}] {notes}",
    )


def _geometry(
    name: str,
    *,
    family: str,
    formula: str,
    units: str,
    kinds: list[str],
    notes: str,
) -> DescriptorDefinition:
    """A pure geometry readout of a relaxed structure: no energy at all, so
    no reference and no task arithmetic can enter it."""
    return DescriptorDefinition(
        name=name,
        stage="F",
        formula=formula,
        units=units,
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=kinds,
        reference_class="geometry_only",
        notes=f"[{family}] {notes}",
    )


def _oc25(
    name: str,
    *,
    family: str,
    formula: str,
    units: str,
    kinds: list[str],
    notes: str,
    safety: str = "reference_safe",
) -> DescriptorDefinition:
    return DescriptorDefinition(
        name=name,
        stage="F",
        formula=formula,
        units=units,
        safety_class=safety,  # type: ignore[arg-type]
        source_tasks=["oc25"],
        source_node_kinds=kinds,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=f"[{family}] {notes}",
    )


# --- Machine-readable environment/state MATCHING POLICY --------------------
#
# `_ENV_MATCHING`-style prose alone let a loophole through: a Volmer
# `volmer_initial` and `volmer_final` share identical TOTAL stoichiometry (one
# O, two H, just rearranged), so "environmental stoichiometry (identical
# adsorbate counts)" alone does not stop an extractor from comparing an
# ordered state's `volmer_final` against a parent's `volmer_initial`. Every
# environment-conditioned comparison below therefore also registers an exact
# per-axis policy in `MATCHING_POLICY`, keyed by descriptor name and written
# into `v3_contract_payload()["matching_policy"]`, so a future extractor can
# enforce it mechanically -- by comparing the plan's own recorded
# `ordering_state_role`, `pair_index`, `packing_index` and `environment`
# fields -- rather than merely inferring it from notes.
MATCHING_POLICY: dict[str, dict[str, bool]] = {}


def _matching_axes(
    *,
    ordering_state_control_relationship: bool = True,
    environmental_stoichiometry: bool = True,
    oxygen_coverage_realization: bool = False,
    reaction_role: bool = False,
    volmer_pair_index: bool = False,
    water_packing_index: bool = False,
) -> dict[str, bool]:
    """The identity axes one environment-conditioned comparison requires.

    `composition`, `cell` and `uma_task` are ALWAYS required and are not
    parameters here: every descriptor built through `_env_matched` already
    carries `requires_same_composition=True` / `requires_same_cell=True` /
    a single `source_tasks` entry via `_oc25`, so the axis list below adds
    only what `DescriptorDefinition` cannot itself express.
    """
    return {
        "composition": True,
        "cell": True,
        "uma_task": True,
        "ordering_state_control_relationship": ordering_state_control_relationship,
        "environmental_stoichiometry": environmental_stoichiometry,
        "oxygen_coverage_realization": oxygen_coverage_realization,
        "reaction_role": reaction_role,
        "volmer_pair_index": volmer_pair_index,
        "water_packing_index": water_packing_index,
    }


_AXIS_LABELS: dict[str, str] = {
    "composition": "composition",
    "cell": "cell",
    "uma_task": "UMA task",
    "ordering_state_control_relationship": "ordering-state/control relationship",
    "environmental_stoichiometry": "environmental stoichiometry",
    "oxygen_coverage_realization": "oxygen coverage state/realization identity",
    "reaction_role": "reaction role",
    "volmer_pair_index": "Volmer pair/site realization index",
    "water_packing_index": "water packing index",
}


def _matching_clause(axes: dict[str, bool]) -> str:
    required = [_AXIS_LABELS[axis] for axis, needed in axes.items() if needed]
    return (
        "MATCHING POLICY (mechanically enforced by the future extractor via "
        "`MATCHING_POLICY` / the contract payload's `matching_policy`, not "
        "merely this prose): defined ONLY between states matched on {"
        + ", ".join(required)
        + "}. An unmatched pair -- including an ordered state's `volmer_final` "
        "against a parent's `volmer_initial` at the same pair index -- is left "
        "undefined, never approximated."
    )


def _env_matched(
    name: str,
    *,
    family: str,
    formula: str,
    units: str,
    kinds: list[str],
    notes: str,
    axes: dict[str, bool],
    safety: str = "reference_safe",
) -> DescriptorDefinition:
    """An environment-conditioned `_oc25` descriptor with a registered,
    mechanically enforceable matching policy."""
    if name in MATCHING_POLICY:
        raise ValueError(f"duplicate matching-policy registration: {name}")
    MATCHING_POLICY[name] = axes
    return _oc25(
        name,
        family=family,
        formula=formula,
        units=units,
        kinds=kinds,
        notes=f"{notes} {_matching_clause(axes)}",
        safety=safety,
    )


ORDERING_ENERGY_DISTRIBUTION: tuple[DescriptorDefinition, ...] = tuple(
    _oc25(
        f"v3_ordering_dE_relaxed_{stat}_eV",
        family="ordering_energy_distribution",
        formula=f"{stat}_i(E_swapped_relaxed_i - E_relaxed_parent) over one parent",
        units="eV",
        kinds=_RELAXED_KINDS,
        notes=(
            "Distribution statistic of the relaxed single-swap ordering energy "
            "over every planned swap of one parent. Computed per parent, then "
            "per composition/facet; never across compositions."
        ),
    )
    for stat in (
        "mean",
        "median",
        "std",
        "mad",
        "iqr",
        "q10",
        "q25",
        "q75",
        "q90",
        "min",
        "max",
        "range",
    )
) + (
    _oc25(
        "v3_ordering_favorable_fraction",
        family="ordering_energy_distribution",
        formula=(
            "fraction of planned swaps with E_swapped_relaxed - E_relaxed_parent < 0"
        ),
        units="dimensionless",
        kinds=_RELAXED_KINDS,
        notes="Share of sampled reorderings that LOWER the OC25 energy.",
    ),
    _oc25(
        "v3_ordering_unfavorable_fraction",
        family="ordering_energy_distribution",
        formula=(
            "fraction of planned swaps with E_swapped_relaxed - E_relaxed_parent > 0"
        ),
        units="dimensionless",
        kinds=_RELAXED_KINDS,
        notes="Share of sampled reorderings that RAISE the OC25 energy.",
    ),
)

DEPTH_RESOLVED: tuple[DescriptorDefinition, ...] = tuple(
    _oc25(
        f"v3_class_{swap_class}_dE_relaxed_mean_eV",
        family="depth_resolved_enrichment_depletion",
        formula=(
            f"mean over class {swap_class} swaps of "
            "E_swapped_relaxed - E_relaxed_parent"
        ),
        units="eV",
        kinds=_RELAXED_KINDS,
        notes=(
            "Per-class ordering cost: A/B top-layer Mo enrichment, C/D "
            "top-layer Mo depletion, E/F subsurface enrichment/depletion, "
            "G/H lateral reordering."
        ),
    )
    for swap_class in "ABCDEFGH"
)

LATERAL_VS_VERTICAL: tuple[DescriptorDefinition, ...] = (
    _oc25(
        "v3_vertical_ordering_std_eV",
        family="lateral_vs_vertical_dispersion",
        formula="std over classes A-F of E_swapped_relaxed - E_relaxed_parent",
        units="eV",
        kinds=_RELAXED_KINDS,
        notes="Dispersion of vertical (segregation-type) ordering energies.",
    ),
    _oc25(
        "v3_lateral_ordering_std_eV",
        family="lateral_vs_vertical_dispersion",
        formula="std over classes G-H of E_swapped_relaxed - E_relaxed_parent",
        units="eV",
        kinds=_RELAXED_KINDS,
        notes="Dispersion of lateral (composition-preserving) ordering energies.",
    ),
    _oc25(
        "v3_lateral_to_vertical_dispersion_ratio",
        family="lateral_vs_vertical_dispersion",
        formula="v3_lateral_ordering_std_eV / v3_vertical_ordering_std_eV",
        units="dimensionless",
        kinds=_RELAXED_KINDS,
        notes="Ratio of the two dispersions; undefined when the denominator is 0.",
    ),
)

RECOVERY: tuple[DescriptorDefinition, ...] = (
    _oc25(
        "v3_dE_imposed_eV",
        family="unrelaxed_vs_relaxed_recovery",
        formula="E_swapped_unrelaxed - E_relaxed_parent",
        units="eV",
        kinds=_SWAP_KINDS,
        notes="Imposed (unrelaxed) ordering energy from the single point.",
    ),
    _oc25(
        "v3_dE_relaxed_eV",
        family="unrelaxed_vs_relaxed_recovery",
        formula="E_swapped_relaxed - E_relaxed_parent",
        units="eV",
        kinds=_RELAXED_KINDS,
        notes="Relaxed ordering energy.",
    ),
    _oc25(
        "v3_relaxation_recovery_eV",
        family="unrelaxed_vs_relaxed_recovery",
        formula="dE_imposed - dE_relaxed",
        units="eV",
        kinds=_SWAP_KINDS,
        notes="Energy recovered by positions-only relaxation of the swapped slab.",
    ),
    _oc25(
        "v3_relaxation_recovery_mean_eV",
        family="unrelaxed_vs_relaxed_recovery",
        formula="mean over one parent's swaps of (dE_imposed - dE_relaxed)",
        units="eV",
        kinds=_SWAP_KINDS,
        notes="Per-parent mean recovery.",
    ),
)

VARIANCE_DECOMPOSITION: tuple[DescriptorDefinition, ...] = (
    _oc25(
        "v3_within_layout_ordering_variance_eV2",
        family="within_vs_between_layout_variance",
        formula="mean over layouts of var_i(dE_relaxed_i) within one layout",
        units="eV^2",
        kinds=_RELAXED_KINDS,
        notes="Ordering-energy variance inside one substitutional layout.",
    ),
    _oc25(
        "v3_between_layout_ordering_variance_eV2",
        family="within_vs_between_layout_variance",
        formula="var over layouts of mean_i(dE_relaxed_i) at one composition/facet",
        units="eV^2",
        kinds=_RELAXED_KINDS,
        notes=(
            "Variance of the per-layout mean ordering energy across the "
            "independent layouts of one composition/facet."
        ),
    ),
)

COOPERATIVITY: tuple[DescriptorDefinition, ...] = (
    _oc25(
        "v3_dE_coop_relaxed_eV",
        family="double_swap_cooperativity",
        formula="dE_12 - (dE_1 + dE_2), all relaxed, same parent",
        units="eV",
        kinds=_RELAXED_KINDS,
        notes="Deviation from additivity of two single swaps.",
    ),
    _oc25(
        "v3_dE_coop_imposed_eV",
        family="double_swap_cooperativity",
        formula="dE_12 - (dE_1 + dE_2), all imposed (unrelaxed), same parent",
        units="eV",
        kinds=_SWAP_KINDS,
        notes="Unrelaxed counterpart of the cooperativity descriptor.",
    ),
    _oc25(
        "v3_dE_coop_abs_mean_eV",
        family="double_swap_cooperativity",
        formula="mean |dE_coop_relaxed| over one parent's planned doubles",
        units="eV",
        kinds=_RELAXED_KINDS,
        notes="Per-parent mean absolute non-additivity.",
    ),
)

VOLMER_SHIFTS: tuple[DescriptorDefinition, ...] = (
    _env_matched(
        "v3_dE_volmer_dry_eV",
        family="ordering_induced_dry_volmer_shift",
        formula="E_volmer_final - E_volmer_initial on one state",
        units="eV",
        kinds=_VOLMER_KINDS,
        notes=(
            "Dry Volmer reaction energy proxy on one ordering state (or parent). "
            "`reaction_role` differs BY DESIGN (final vs initial); the axis this "
            "descriptor still enforces is that both roles come from the SAME "
            "materialized reaction pair, never a different pair index."
        ),
        axes=_matching_axes(
            ordering_state_control_relationship=False, volmer_pair_index=True
        ),
    ),
    _env_matched(
        "v3_ddE_volmer_ordering_eV",
        family="ordering_induced_dry_volmer_shift",
        formula="dE_volmer(ordered state) - dE_volmer(matched parent control)",
        units="eV",
        kinds=_VOLMER_KINDS,
        notes=(
            "Shift of the dry Volmer reaction energy caused by one preselected "
            "ordering change, against the recorded matched parent control, at "
            "the SAME Volmer pair index on both sides."
        ),
        axes=_matching_axes(volmer_pair_index=True),
    ),
)

ENVIRONMENT_SHIFTS: tuple[DescriptorDefinition, ...] = (
    _env_matched(
        "v3_dE_seg_clean_eV",
        family="environment_conditioned_ordering_shift",
        formula="E_state_clean - E_parent_clean",
        units="eV",
        kinds=_RELAXED_KINDS,
        notes="Clean-surface ordering energy of an environment-subset state.",
        axes=_matching_axes(),
    ),
    _env_matched(
        "v3_dE_seg_O_covered_eV",
        family="environment_conditioned_ordering_shift",
        formula="E_state_O(theta) - E_parent_O(theta), same oxygen state",
        units="eV",
        kinds=["interface_relax"],
        notes="Same-environment ordering energy under identical O coverage.",
        axes=_matching_axes(oxygen_coverage_realization=True),
    ),
    _env_matched(
        "v3_ddE_seg_O_eV",
        family="environment_conditioned_ordering_shift",
        formula="dE_seg(O-covered) - dE_seg(clean)",
        units="eV",
        kinds=["surface_root_relax", "surface_derived_relax", "interface_relax"],
        notes="Whether adsorbed oxygen changes the relative Ni/Mo ordering preference.",
        axes=_matching_axes(oxygen_coverage_realization=True),
    ),
    _env_matched(
        "v3_dE_seg_water_eV",
        family="environment_conditioned_ordering_shift",
        formula="E_state_solvated_clean(pack) - E_parent_solvated_clean(pack)",
        units="eV",
        kinds=["interface_relax"],
        notes=(
            "Ordering energy under one explicit-water PRECURSOR packing. Not an "
            "equilibrated electrolyte free energy; compared per packing index."
        ),
        axes=_matching_axes(water_packing_index=True),
    ),
    _env_matched(
        "v3_ddE_seg_water_eV",
        family="environment_conditioned_ordering_shift",
        formula="dE_seg(solvated_clean, pack) - dE_seg(clean)",
        units="eV",
        kinds=["surface_root_relax", "surface_derived_relax", "interface_relax"],
        notes="Water-precursor-conditioned ordering shift, per packing.",
        axes=_matching_axes(water_packing_index=True),
    ),
    _env_matched(
        "v3_ddE_volmer_solvated_minus_dry_eV",
        family="solvated_vs_dry_volmer_shift",
        formula="dE_volmer(solvated, pack, pair) - dE_volmer(dry, pair), same state",
        units="eV",
        kinds=["interface_relax"],
        notes=(
            "Safe only because both endpoints of each pair share their "
            "spectator water and the dry pair shares its substrate: the "
            "reactive triad has identical stoichiometry on both sides."
        ),
        axes=_matching_axes(
            ordering_state_control_relationship=False,
            water_packing_index=True,
            volmer_pair_index=True,
        ),
    ),
)

MIGRATION_BARRIERS: tuple[DescriptorDefinition, ...] = (
    DescriptorDefinition(
        name="v3_vacancy_migration_forward_barrier_eV",
        stage="G",
        formula="max(E_path) - E_initial",
        units="eV",
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=["neb"],
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[vacancy_mediated_migration] OC25 electronic-energy barrier proxy for "
            "one atom-preserving vacancy-mediated Ni/Mo exchange. Not an "
            "activation free energy."
        ),
    ),
    DescriptorDefinition(
        name="v3_vacancy_migration_reverse_barrier_eV",
        stage="G",
        formula="max(E_path) - E_final",
        units="eV",
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=["neb"],
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes="[vacancy_mediated_migration] Reverse counterpart.",
    ),
    _oc25(
        "v3_vacancy_migration_endpoint_asymmetry_eV",
        family="vacancy_mediated_migration",
        formula="E_final - E_initial",
        units="eV",
        kinds=["surface_derived_relax"],
        notes=(
            "Thermodynamic asymmetry of the exchange, from the two relaxed endpoints."
        ),
    ),
)

THERMAL_ACCESSIBILITY: tuple[DescriptorDefinition, ...] = (
    _oc25(
        "v3_sampled_top_layer_Mo_enrichment_T",
        family="sampled_thermal_accessibility_proxy",
        formula=(
            "sum_i p_i(T) * (x_Mo_top,i - x_Mo_top,parent), p_i over sampled states"
        ),
        units="dimensionless",
        kinds=_RELAXED_KINDS,
        notes=(
            "Thermally weighted top-layer Mo enrichment over the SAMPLED states "
            "of one parent; a sampled accessibility proxy, not an equilibrium "
            "probability."
        ),
        safety="task_consistent_proxy",
    ),
    _oc25(
        "v3_sampled_depth_profile_T",
        family="sampled_thermal_accessibility_proxy",
        formula="sum_i p_i(T) * x_Mo_layer,i for each mobile layer",
        units="dimensionless",
        kinds=_RELAXED_KINDS,
        notes="Thermally weighted per-layer Mo fraction over sampled states.",
        safety="task_consistent_proxy",
    ),
    _oc25(
        "v3_sampled_N_eff_T",
        family="sampled_thermal_accessibility_proxy",
        formula="exp(-sum_i p_i(T) log p_i(T))",
        units="dimensionless",
        kinds=_RELAXED_KINDS,
        notes="Effective number of thermally accessible SAMPLED states.",
        safety="task_consistent_proxy",
    ),
    _oc25(
        "v3_sampled_ordering_energy_expectation_T_eV",
        family="sampled_thermal_accessibility_proxy",
        formula="sum_i p_i(T) * (E_i - E_min)",
        units="eV",
        kinds=_RELAXED_KINDS,
        notes="Thermally weighted ordering-energy expectation over sampled states.",
        safety="task_consistent_proxy",
    ),
)

# --- 1. Dense OMat metastability / distortion arm --------------------------

OMAT_METASTABILITY: tuple[DescriptorDefinition, ...] = (
    _omat(
        "v3_E_distortion_penalty_eV_per_atom",
        family="omat_metastability",
        formula="(E_distorted_relaxed - E_crystalline_relaxed) / N",
        units="eV/atom",
        notes=(
            "Cost of a frozen off-equilibrium mode relative to THIS composition's "
            "crystalline SQS parent, both fully relaxed under the same OMat "
            "protocol and the same atom count. Same task, same composition; the "
            "starting cells differ by construction, which is the point."
        ),
    ),
    _omat(
        "v3_E_recoverability_eV_per_atom",
        family="omat_metastability",
        formula="(E_distorted_SP - E_distorted_relaxed) / N",
        units="eV/atom",
        reference_class="same_structure_same_task",
        notes=(
            "Energy the distorted cell recovers on relaxation: the same structure "
            "before and after, so no reference enters at all."
        ),
    ),
    _omat(
        "v3_distortion_penalty_mean_eV_per_atom",
        family="omat_metastability",
        formula="mean over the planned modes and SQS parents of the penalty",
        units="eV/atom",
        notes="Per (lattice, composition) mean over modes x SQS parent layouts.",
    ),
    _omat(
        "v3_distortion_penalty_spread_eV_per_atom",
        family="omat_metastability",
        formula="std over the planned modes and SQS parents of the penalty",
        units="eV/atom",
        notes=(
            "Layout + mode spread of the metastability penalty; meaningful only "
            "because the arm plans several independent SQS parents per composition."
        ),
    ),
    _omat(
        "v3_distortion_penalty_by_mode_eV_per_atom",
        family="omat_metastability",
        formula="mean over SQS parents of the penalty, for ONE frozen mode",
        units="eV/atom",
        notes=(
            "Resolved per frozen mode (volume_compressed, volume_expanded, "
            "rattled, strained_rattled) so volumetric and shear/displacive "
            "metastability stay separable."
        ),
    ),
    _omat(
        "v3_recoverability_mean_eV_per_atom",
        family="omat_metastability",
        formula="mean over the planned modes and SQS parents of the recoverability",
        units="eV/atom",
        notes="Per (lattice, composition) mean relaxation recovery of the arm.",
    ),
)


# --- 2. Barrier-derived mobility (DIRECTION-EXPLICIT) -----------------------
#
# v3's migration NEBs compute a forward and a reverse barrier for every
# event (`MIGRATION_BARRIERS` above: E_forward^double-dagger = max(E_path) -
# E_initial, E_reverse^double-dagger = max(E_path) - E_final). "E_barrier"
# alone is therefore ambiguous, and mobility is declared PER DIRECTION,
# never on an unqualified barrier. Every aggregate below states exactly
# which directed set it aggregates over.

_MOBILITY_DIRECTIONS: tuple[str, ...] = ("forward", "reverse")


def _mobility_proxy(direction: str) -> DescriptorDefinition:
    return DescriptorDefinition(
        name=f"v3_migration_mobility_{direction}_proxy_M_T",
        stage="G",
        formula=f"M_{direction}(T) = exp(-E_{direction}^double-dagger / (k_B T))",
        units="dimensionless",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            f"[barrier_derived_mobility] Dimensionless mobility / rate PROXY built "
            f"from the CALCULATED v3 {direction.upper()} vacancy-migration barrier "
            f"(v3_vacancy_migration_{direction}_barrier_eV) -- never a fixed "
            "hypothesis Arrhenius barrier and never the OTHER direction's barrier. "
            "NO fitted prefactor, no attempt frequency, no entropy: this is "
            "exp(-E/kT) and nothing more, and it is not a complete kinetic rate."
        ),
    )


def _mobility_aggregate(
    direction: str, *, name_suffix: str, formula: str, units: str, notes: str
) -> DescriptorDefinition:
    """`name_suffix` carries its own trailing token (`_T` for a
    temperature-dependent mobility aggregate, `_eV` for a raw barrier that
    does not depend on T) so a non-thermal quantity is never named as if it
    were one."""
    return DescriptorDefinition(
        name=f"v3_migration_mobility_{direction}_{name_suffix}",
        stage="G",
        formula=formula,
        units=units,
        safety_class="task_consistent_proxy" if "eV" not in units else "reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=f"[barrier_derived_mobility] {notes}",
    )


MOBILITY: tuple[DescriptorDefinition, ...] = (
    tuple(_mobility_proxy(direction) for direction in _MOBILITY_DIRECTIONS)
    + tuple(
        _mobility_aggregate(
            direction,
            name_suffix="median_T",
            formula=(
                f"median over matched {direction}-direction migration events "
                f"of M_{direction}(T)"
            ),
            units="dimensionless",
            notes=(
                f"Robust aggregate over the {direction.upper()}-direction barriers of "
                "one matched group. Groups are the planned migration axes only -- "
                "facet, migrating species, surface vs subsurface mechanism, "
                "composition -- and never a Cartesian product with recipe scalars."
            ),
        )
        for direction in _MOBILITY_DIRECTIONS
    )
    + tuple(
        _mobility_aggregate(
            direction,
            name_suffix="min_T",
            formula=(
                f"min over matched {direction}-direction migration events of "
                f"M_{direction}(T)"
            ),
            units="dimensionless",
            notes=(
                f"The slowest sampled {direction.upper()}-direction event of a "
                "group: the rate-limiting hop under this sample, not under the "
                "full path space."
            ),
        )
        for direction in _MOBILITY_DIRECTIONS
    )
    + tuple(
        _mobility_aggregate(
            direction,
            name_suffix="spread_T",
            formula=(
                f"log10(max M_{direction}(T)) - log10(min M_{direction}(T)) over "
                f"matched {direction}-direction events"
            ),
            units="decades",
            notes=(
                f"Spread of the sampled {direction.upper()}-direction mobility proxies."
            ),
        )
        for direction in _MOBILITY_DIRECTIONS
    )
    + tuple(
        _mobility_aggregate(
            direction,
            name_suffix="rate_limiting_barrier_eV",
            formula=(
                f"max over matched {direction}-direction migration events of "
                f"E_{direction}^double-dagger"
            ),
            units="eV",
            notes=(
                f"The largest sampled {direction.upper()}-direction barrier of a "
                "group, reported in eV alongside its mobility proxy so the raw "
                "physics stays visible."
            ),
        )
        for direction in _MOBILITY_DIRECTIONS
    )
    + tuple(
        DescriptorDefinition(
            name=f"v3_oxygen_conditioned_barrier_shift_{direction}_eV",
            stage="G",
            formula=(
                f"E_{direction}^double-dagger(O-covered) - "
                f"E_{direction}^double-dagger(clean), matched event, SAME direction"
            ),
            units="eV",
            safety_class="reference_safe",
            source_tasks=["oc25"],
            source_node_kinds=_NEB_KINDS,
            reference_class="same_composition_same_cell_same_task",
            requires_same_composition=True,
            requires_same_cell=True,
            notes=(
                f"[barrier_derived_mobility] Defined ONLY between an O-covered NEB "
                f"and the clean NEB it names as its counterpart, comparing the "
                f"{direction.upper()} barrier on BOTH sides: same parent, same "
                "vacancy atom, same migrating atom, same mechanism, same direction. "
                "Never between unmatched events, never across directions, and "
                "never against an explicit-water path."
            ),
        )
        for direction in _MOBILITY_DIRECTIONS
    )
    + tuple(
        DescriptorDefinition(
            name=f"v3_oxygen_conditioned_mobility_ratio_{direction}_T",
            stage="G",
            formula=(
                f"M_{direction}^O(T) / M_{direction}^clean(T) = "
                f"exp(-(E_{direction}^O - E_{direction}^clean)/(k_B T))"
            ),
            units="dimensionless",
            safety_class="task_consistent_proxy",
            source_tasks=["oc25"],
            source_node_kinds=_NEB_KINDS,
            reference_class="same_composition_same_cell_same_task",
            requires_same_composition=True,
            requires_same_cell=True,
            notes=(
                f"[barrier_derived_mobility] Whether adsorbed oxygen speeds up or "
                f"slows down the SAME atomic migration event, in the "
                f"{direction.upper()} direction only. Never mixes forward and "
                "reverse."
            ),
        )
        for direction in _MOBILITY_DIRECTIONS
    )
)


# --- 3. Matched HER-state local geometry -----------------------------------

_HER_GEOMETRY_SPEC: tuple[tuple[str, str, str, str], ...] = (
    (
        "v3_her_H_nearest_Ni_distance_A",
        "min over Ni of |r_H - r_Ni|",
        "A",
        "Distance from the reactive H to its nearest Ni.",
    ),
    (
        "v3_her_H_nearest_Mo_distance_A",
        "min over Mo of |r_H - r_Mo|",
        "A",
        "Distance from the reactive H to its nearest Mo.",
    ),
    (
        "v3_her_H_nearest_metal_distance_A",
        "min over metals of |r_H - r_metal|",
        "A",
        "Distance from the reactive H to its nearest metal of either species.",
    ),
    (
        "v3_her_O_nearest_Ni_distance_A",
        "min over Ni of |r_O - r_Ni|",
        "A",
        "Distance from the reactive O to its nearest Ni.",
    ),
    (
        "v3_her_O_nearest_Mo_distance_A",
        "min over Mo of |r_O - r_Mo|",
        "A",
        "Distance from the reactive O to its nearest Mo.",
    ),
    (
        "v3_her_O_nearest_metal_distance_A",
        "min over metals of |r_O - r_metal|",
        "A",
        "Distance from the reactive O to its nearest metal of either species.",
    ),
    (
        "v3_her_H_height_above_top_metal_plane_A",
        "z_H - mean(z of the top metal layer)",
        "A",
        "Meaningful only where a top metal plane is resolved; null otherwise.",
    ),
    (
        "v3_her_O_height_above_top_metal_plane_A",
        "z_O - mean(z of the top metal layer)",
        "A",
        "Meaningful only where a top metal plane is resolved; null otherwise.",
    ),
    (
        "v3_her_volmer_OH_distance_A",
        "|r_O - r_H| within the reactive triad",
        "A",
        "Intact-water vs dissociated-hydroxyl geometry of the Volmer triad; "
        "computed per endpoint, never pooled across endpoints.",
    ),
    (
        "v3_active_site_local_NiMo_spacing_A",
        "mean Ni-Mo separation among metals coordinating the active site",
        "A",
        "Local mixed-pair spacing in the active-site neighbourhood only.",
    ),
    (
        "v3_active_site_local_MoMo_spacing_A",
        "mean Mo-Mo separation among metals coordinating the active site",
        "A",
        "Local Mo-Mo spacing in the active-site neighbourhood only.",
    ),
    (
        "v3_active_site_local_metal_count",
        "number of metals within the coordination cutoff of the active site",
        "count",
        "Local metal density around the active site.",
    ),
    (
        "v3_top_layer_metal_areal_density_A2_inv",
        "n_top_layer_metals / in-plane cell area",
        "1/A^2",
        "Top-layer metal density of the relaxed state.",
    ),
    (
        "v3_top_layer_rumpling_std_A",
        "population std of z over the top metal layer",
        "A",
        "Out-of-plane corrugation of the relaxed top layer.",
    ),
    (
        "v3_top_layer_rumpling_peak_to_peak_A",
        "max(z) - min(z) over the top metal layer",
        "A",
        "Peak-to-peak counterpart of the rumpling std.",
    ),
    (
        "v3_active_site_metal_displacement_A",
        "RMS |r_relaxed - r_parent_relaxed| over active-site metals",
        "A",
        "Local reconstruction against the SAME state's matched parent geometry, "
        "index-for-index; null when the atom correspondence is not exact.",
    ),
)


def _geometry_matched(
    name: str,
    *,
    family: str,
    formula: str,
    units: str,
    kinds: list[str],
    notes: str,
    axes: dict[str, bool],
) -> DescriptorDefinition:
    """A `_geometry` descriptor with a registered matching policy -- same
    mechanism as `_env_matched`, for the no-energy geometry deltas that are
    exactly as exposed to initial/final or pair-0/pair-1 cross-comparison."""
    if name in MATCHING_POLICY:
        raise ValueError(f"duplicate matching-policy registration: {name}")
    MATCHING_POLICY[name] = axes
    return _geometry(
        name,
        family=family,
        formula=formula,
        units=units,
        kinds=kinds,
        notes=f"{notes} {_matching_clause(axes)}",
    )


HER_GEOMETRY: tuple[DescriptorDefinition, ...] = tuple(
    _geometry(
        name,
        family="her_state_local_geometry",
        formula=formula,
        units=units,
        kinds=_HER_KINDS if name.startswith("v3_her_") else _SURFACE_GEOMETRY_KINDS,
        notes=(
            notes
            + " Geometry readout of one relaxed endpoint: no energy, no adsorption "
            "energy, no CHE quantity, and no pooling of unlike stoichiometries."
        ),
    )
    for name, formula, units, notes in _HER_GEOMETRY_SPEC
) + (
    _geometry_matched(
        "v3_her_geometry_final_minus_initial_delta",
        family="her_state_local_geometry",
        formula="g(volmer_final) - g(volmer_initial), same reaction pair",
        units="A (per underlying quantity)",
        kinds=_HER_KINDS,
        notes=(
            "Applied to the H/O nearest-Ni, nearest-Mo, nearest-metal, height and "
            "O-H quantities above. `reaction_role` differs BY DESIGN (final vs "
            "initial); shares its parent, cell, substrate ordering and (when "
            "solvated) its spectator water and packing index -- so the two "
            "endpoints have identical stoichiometry by construction."
        ),
        axes=_matching_axes(
            ordering_state_control_relationship=False,
            volmer_pair_index=True,
            water_packing_index=True,
        ),
    ),
    _geometry_matched(
        "v3_her_geometry_ordered_minus_parent_delta",
        family="her_state_local_geometry",
        formula=(
            "g(ordered state) - g(matched parent control), same role and pair index"
        ),
        units="A (per underlying quantity)",
        kinds=_SURFACE_GEOMETRY_KINDS,
        notes=(
            "Applied to the same geometry set. An ordered state's `volmer_final` "
            "may only be compared to the matched parent's `volmer_final` at the "
            "SAME pair index -- never the parent's `volmer_initial`, and never a "
            "different pair index or packing."
        ),
        axes=_matching_axes(
            reaction_role=True, volmer_pair_index=True, water_packing_index=True
        ),
    ),
)


# --- 4. Environment-conditioned ordering landscape -------------------------

# `_env_matched` registers each descriptor's exact matching axes into
# `MATCHING_POLICY`. Oxygen- and water-conditioned environments both apply
# to this family (an "environment" ranges over clean, O-covered and
# explicit-water states), so both realization axes are marked applicable;
# a future extractor checks whichever one the environment in question
# actually is via the plan's own recorded `environment` field.
_LANDSCAPE_ENV_AXES = _matching_axes(
    oxygen_coverage_realization=True, water_packing_index=True
)

ENVIRONMENT_ORDERING_LANDSCAPE: tuple[DescriptorDefinition, ...] = (
    _env_matched(
        "v3_dE_order_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="E_ordered^env - E_parent^env",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Ordering energy INSIDE one environment.",
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ddE_order_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="dE_order^env - dE_order^clean",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Whether H/O/OH/H2O changes WHICH Ni/Mo arrangement is preferred.",
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ordering_dispersion_std_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="std over matched ordering states of dE_order^env",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Spread of the ordering landscape under one environment.",
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ordering_dispersion_mad_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="median(|dE_order^env - median(dE_order^env)|)",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Robust dispersion of the ordering landscape under one environment.",
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ordering_dispersion_iqr_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="q75(dE_order^env) - q25(dE_order^env)",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Interquartile dispersion under one environment.",
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ordering_range_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="max(dE_order^env) - min(dE_order^env)",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Full range under one environment; the extrema are reported too.",
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ordering_min_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="min over matched ordering states of dE_order^env",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Most favourable sampled reordering under one environment.",
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ordering_max_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="max over matched ordering states of dE_order^env",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Least favourable sampled reordering under one environment.",
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ordering_dispersion_shift_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="dispersion(env) - dispersion(clean), same dispersion measure",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes=(
            "Change in std / MAD / IQR / range relative to clean, over the SAME "
            "set of matched ordering states."
        ),
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ordering_preference_reversal_count_env",
        family="environment_conditioned_ordering_landscape",
        formula="#{states : sign(dE_order^env) != sign(dE_order^clean)}",
        units="count",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes=(
            "How many sampled ordering states flip from favourable to "
            "unfavourable (or back) when the environment is applied."
        ),
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_ordering_preference_reversal_fraction_env",
        family="environment_conditioned_ordering_landscape",
        formula="reversal count / number of matched states",
        units="dimensionless",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Fraction counterpart of the reversal count.",
        axes=_LANDSCAPE_ENV_AXES,
    ),
    _env_matched(
        "v3_sampled_N_eff_env_T",
        family="environment_conditioned_ordering_landscape",
        formula="exp(-sum_i p_i^env(T) log p_i^env(T)), p over states IN that env",
        units="dimensionless",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes=(
            "The sampled accessibility metric computed SEPARATELY for each "
            "environment, never pooled across environments. A sampled proxy, not "
            "an equilibrium probability."
        ),
        axes=_LANDSCAPE_ENV_AXES,
        safety="task_consistent_proxy",
    ),
    _env_matched(
        "v3_sampled_ordering_expectation_env_T_eV",
        family="environment_conditioned_ordering_landscape",
        formula="sum_i p_i^env(T) * (E_i^env - E_min^env)",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Per-environment thermally weighted ordering-energy expectation.",
        axes=_LANDSCAPE_ENV_AXES,
        safety="task_consistent_proxy",
    ),
)


# --- 5. Area-normalized ordering landscape ----------------------------------
#
# The historical AST-degradation analysis implicated the SPREAD of
# `oc25_elemental_reference_excess_eV_per_A2` (`(E_slab - n_Ni*e_Ni_oc25_ref
# - n_Mo*e_Mo_oc25_ref) / (2*A)`, `presage.campaign.descriptors`). For two
# states at the SAME composition and the SAME cell -- exactly what every
# swap in this campaign is -- the two elemental-reference terms are
# IDENTICAL on both sides of an ordered-minus-parent difference, so they
# cancel exactly:
#
#     dE_order_per_area = (E_ordered - E_parent) / (2*A)
#                        = [(E_ordered - n_Ni*e_Ni - n_Mo*e_Mo)
#                           - (E_parent - n_Ni*e_Ni - n_Mo*e_Mo)] / (2*A)
#
# is mathematically the SAME quantity as differencing the historical
# reference-excess metric between the two states. This is therefore the
# REFERENCE-CANCELLED, AREA-NORMALIZED ANALOGUE of that historical
# dispersion signal -- NOT a new absolute surface energy, and NOT itself an
# elemental-reference excess (no e_Ni_oc25_ref / e_Mo_oc25_ref term is ever
# read or introduced here). `A` is the in-plane cell area
# (`presage.ensemble.surface.layers.surface_area_A2`); a swap changes no
# position and no cell, so A_ordered == A_parent exactly and "/(2A)" needs
# only one value.
#
# For an adsorbate/water state this is safe ONLY between states of IDENTICAL
# environmental stoichiometry (an ordered state vs its OWN matched parent
# control under the SAME environment) -- never an absolute O/H/H2O surface
# energy, which would need an adsorbate reference this campaign does not
# have and does not invent.
AREA_NORMALIZED_ORDERING_LANDSCAPE: tuple[DescriptorDefinition, ...] = (
    _oc25(
        "v3_dE_order_per_area_eV_per_A2",
        family="area_normalized_ordering_landscape",
        formula="(E_ordered - E_parent) / (2 * A), clean surface",
        units="eV/A^2",
        kinds=_RELAXED_KINDS,
        notes=(
            "Reference-cancelled, area-normalized analogue of the historical "
            "oc25_elemental_reference_excess_eV_per_A2 dispersion signal, for one "
            "clean ordering state against its matched parent. Not an absolute "
            "surface energy: no elemental reference term is read."
        ),
        safety="task_consistent_proxy",
    ),
    _oc25(
        "v3_ordering_landscape_area_normalized_std_eV_per_A2",
        family="area_normalized_ordering_landscape",
        formula=(
            "std over one parent's sampled CLEAN ordering states of dE_order_per_area"
        ),
        units="eV/A^2",
        kinds=_RELAXED_KINDS,
        notes=(
            "Spread of the area-normalized clean ordering landscape -- the "
            "compact readout preserving the historical AST-implicated dispersion "
            "signal in reference-cancelled form."
        ),
        safety="task_consistent_proxy",
    ),
    _oc25(
        "v3_ordering_landscape_area_normalized_range_eV_per_A2",
        family="area_normalized_ordering_landscape",
        formula=(
            "max - min over one parent's sampled CLEAN ordering states of "
            "dE_order_per_area"
        ),
        units="eV/A^2",
        kinds=_RELAXED_KINDS,
        notes="Range counterpart of the area-normalized dispersion.",
        safety="task_consistent_proxy",
    ),
    _env_matched(
        "v3_dE_order_per_area_env_eV_per_A2",
        family="area_normalized_ordering_landscape",
        formula=(
            "(E_ordered^env - E_parent^env) / (2 * A), SAME environmental stoichiometry"
        ),
        units="eV/A^2",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes=(
            "Environment-matched counterpart of v3_dE_order_per_area_eV_per_A2. "
            "Uses ONLY same-stoichiometry matched ordering differences, so every "
            "unknown adsorbate reference term cancels exactly as the elemental "
            "references do on the clean surface; never an absolute O/H/H2O "
            "surface energy."
        ),
        axes=_LANDSCAPE_ENV_AXES,
        safety="task_consistent_proxy",
    ),
    _env_matched(
        "v3_ordering_landscape_area_normalized_dispersion_shift_env_eV_per_A2",
        family="area_normalized_ordering_landscape",
        formula="std_env(dE_order_per_area) - std_clean(dE_order_per_area)",
        units="eV/A^2",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes=(
            "Change in the area-normalized dispersion relative to clean, over "
            "the SAME set of matched ordering states."
        ),
        axes=_LANDSCAPE_ENV_AXES,
        safety="task_consistent_proxy",
    ),
)


UNDEFINED: tuple[DescriptorDefinition, ...] = (
    DescriptorDefinition(
        name="v3_equilibrium_ordering_probability",
        stage="F",
        formula="undefined",
        units="dimensionless",
        safety_class="undefined_without_reference",
        availability="undefined_without_reference",
        source_tasks=["oc25"],
        source_node_kinds=[],
        reference_class="none",
        unavailable_reason=(
            "The v3 state sample is a preselected structural enumeration, not "
            "an exhaustive or importance-sampled configuration space; only "
            "sampled accessibility proxies are declared."
        ),
        notes="Declared so the omission is explicit.",
    ),
    DescriptorDefinition(
        name="v3_omat_oc25_cross_task_ordering_energy",
        stage="F",
        formula="undefined",
        units="eV",
        safety_class="undefined_without_reference",
        availability="undefined_without_reference",
        source_tasks=["oc25"],
        source_node_kinds=[],
        reference_class="none",
        unavailable_reason=(
            "An OC25 surface energy is never differenced against an OMat bulk "
            "energy; the OMat bulk track only supplies production geometry."
        ),
        notes="Declared so the omission is explicit.",
    ),
)


def v3_descriptors() -> tuple[DescriptorDefinition, ...]:
    return (
        *ORDERING_ENERGY_DISTRIBUTION,
        *DEPTH_RESOLVED,
        *LATERAL_VS_VERTICAL,
        *RECOVERY,
        *VARIANCE_DECOMPOSITION,
        *COOPERATIVITY,
        *VOLMER_SHIFTS,
        *ENVIRONMENT_SHIFTS,
        *MIGRATION_BARRIERS,
        *THERMAL_ACCESSIBILITY,
        *OMAT_METASTABILITY,
        *MOBILITY,
        *HER_GEOMETRY,
        *ENVIRONMENT_ORDERING_LANDSCAPE,
        *AREA_NORMALIZED_ORDERING_LANDSCAPE,
        *UNDEFINED,
    )


DESCRIPTOR_FAMILIES: tuple[str, ...] = (
    "ordering_energy_distribution",
    "depth_resolved_enrichment_depletion",
    "lateral_vs_vertical_dispersion",
    "unrelaxed_vs_relaxed_recovery",
    "within_vs_between_layout_variance",
    "double_swap_cooperativity",
    "ordering_induced_dry_volmer_shift",
    "environment_conditioned_ordering_shift",
    "solvated_vs_dry_volmer_shift",
    "vacancy_mediated_migration",
    "sampled_thermal_accessibility_proxy",
    "omat_metastability",
    "barrier_derived_mobility",
    "her_state_local_geometry",
    "environment_conditioned_ordering_landscape",
    "area_normalized_ordering_landscape",
)


def validate_v3_contract() -> list[str]:
    problems = validate_descriptor_contract(v3_descriptors())
    known = {d.name for d in v3_descriptors()}
    for name in MATCHING_POLICY:
        if name not in known:
            problems.append(
                f"MATCHING_POLICY registers {name!r}, which is not a declared "
                "v3 descriptor"
            )
    return problems


def v3_contract_payload(temperatures_K: list[float]) -> dict[str, Any]:
    return {
        "descriptor_contract_version": V3_DESCRIPTOR_CONTRACT_VERSION,
        "cross_task_energy_differences_allowed": False,
        "families": list(DESCRIPTOR_FAMILIES),
        "thermal_accessibility": {
            "label": "sampled_accessibility_proxy",
            "weights": "p_i(T) = exp(-(E_i - E_min)/(k_B T)) / Z over SAMPLED states",
            "temperatures_K": list(temperatures_K),
            "same_composition_only": True,
            "equilibrium_probability_claimed": False,
        },
        # Machine-readable per-descriptor identity-matching requirements for
        # environment-conditioned comparisons (see `MATCHING_POLICY`'s
        # docstring): every key names a real descriptor above, and every
        # value lists exactly which axes a future extractor must check
        # before forming that difference.
        "matching_policy": {name: dict(axes) for name, axes in MATCHING_POLICY.items()},
        "policy": (
            "Every energy difference is a same-task, same-composition, same-cell "
            "OC25 difference. No OMat energy is ever differenced against an OC25 "
            "energy. No descriptor here is evaluated against any HER outcome by "
            "this package. Recipe-bridge descriptors (coupling j/t/Q to a v3 "
            "mobility basis) are declared separately in "
            "`presage.ordering.recipe_bridge` and are never assigned to a v3 "
            "workflow node."
        ),
        "descriptors": [d.model_dump(mode="json") for d in v3_descriptors()],
    }
