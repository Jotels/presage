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
    _oc25(
        "v3_dE_volmer_dry_eV",
        family="ordering_induced_dry_volmer_shift",
        formula="E_volmer_final - E_volmer_initial on one state",
        units="eV",
        kinds=_VOLMER_KINDS,
        notes="Dry Volmer reaction energy proxy on one ordering state (or parent).",
    ),
    _oc25(
        "v3_ddE_volmer_ordering_eV",
        family="ordering_induced_dry_volmer_shift",
        formula="dE_volmer(ordered state) - dE_volmer(matched parent control)",
        units="eV",
        kinds=_VOLMER_KINDS,
        notes=(
            "Shift of the dry Volmer reaction energy caused by one preselected "
            "ordering change, against the recorded matched parent control."
        ),
    ),
)

ENVIRONMENT_SHIFTS: tuple[DescriptorDefinition, ...] = (
    _oc25(
        "v3_dE_seg_clean_eV",
        family="environment_conditioned_ordering_shift",
        formula="E_state_clean - E_parent_clean",
        units="eV",
        kinds=_RELAXED_KINDS,
        notes="Clean-surface ordering energy of an environment-subset state.",
    ),
    _oc25(
        "v3_dE_seg_O_covered_eV",
        family="environment_conditioned_ordering_shift",
        formula="E_state_O(theta) - E_parent_O(theta), same oxygen state",
        units="eV",
        kinds=["interface_relax"],
        notes="Same-environment ordering energy under identical O coverage.",
    ),
    _oc25(
        "v3_ddE_seg_O_eV",
        family="environment_conditioned_ordering_shift",
        formula="dE_seg(O-covered) - dE_seg(clean)",
        units="eV",
        kinds=["surface_root_relax", "surface_derived_relax", "interface_relax"],
        notes="Whether adsorbed oxygen changes the relative Ni/Mo ordering preference.",
    ),
    _oc25(
        "v3_dE_seg_water_eV",
        family="environment_conditioned_ordering_shift",
        formula="E_state_solvated_clean(pack) - E_parent_solvated_clean(pack)",
        units="eV",
        kinds=["interface_relax"],
        notes=(
            "Ordering energy under one explicit-water PRECURSOR packing. Not an "
            "equilibrated electrolyte free energy; compared per packing index."
        ),
    ),
    _oc25(
        "v3_ddE_seg_water_eV",
        family="environment_conditioned_ordering_shift",
        formula="dE_seg(solvated_clean, pack) - dE_seg(clean)",
        units="eV",
        kinds=["surface_root_relax", "surface_derived_relax", "interface_relax"],
        notes="Water-precursor-conditioned ordering shift, per packing.",
    ),
    _oc25(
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


# --- 2. Barrier-derived mobility -------------------------------------------

MOBILITY: tuple[DescriptorDefinition, ...] = (
    DescriptorDefinition(
        name="v3_migration_mobility_proxy_M_T",
        stage="G",
        formula="M(T) = exp(-E_barrier / (k_B T))",
        units="dimensionless",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[barrier_derived_mobility] Dimensionless mobility / rate PROXY built "
            "from a CALCULATED v3 vacancy-migration barrier -- never from a fixed "
            "hypothesis Arrhenius barrier. NO fitted prefactor, no attempt "
            "frequency, no entropy: this is exp(-E/kT) and nothing more, and it "
            "is not a complete kinetic rate."
        ),
    ),
    DescriptorDefinition(
        name="v3_migration_mobility_median_T",
        stage="G",
        formula="median over matched migration events of M(T)",
        units="dimensionless",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[barrier_derived_mobility] Robust aggregate over one matched group. "
            "Groups are the planned migration axes only -- facet, migrating "
            "species, surface vs subsurface mechanism, composition -- and never a "
            "Cartesian product with recipe scalars."
        ),
    ),
    DescriptorDefinition(
        name="v3_migration_mobility_min_T",
        stage="G",
        formula="min over matched migration events of M(T)",
        units="dimensionless",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[barrier_derived_mobility] The slowest sampled event of a group: the "
            "rate-limiting hop under this sample, not under the full path space."
        ),
    ),
    DescriptorDefinition(
        name="v3_migration_mobility_spread_T",
        stage="G",
        formula="log10(max M(T)) - log10(min M(T)) over matched events",
        units="decades",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes="[barrier_derived_mobility] Spread of the sampled mobility proxies.",
    ),
    DescriptorDefinition(
        name="v3_migration_rate_limiting_barrier_eV",
        stage="G",
        formula="max over matched migration events of E_barrier",
        units="eV",
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[barrier_derived_mobility] The largest sampled barrier of a group, "
            "reported in eV alongside its mobility proxy so the raw physics stays "
            "visible."
        ),
    ),
    DescriptorDefinition(
        name="v3_burial_to_mobility_j_over_M_T",
        stage="G",
        formula="j / M(T), j = deposition current density",
        units="mA/cm^2 (dimensionless denominator)",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[barrier_derived_mobility] Burial-to-mobility proxy: arrival/burial "
            "rate against a BARRIER-DERIVED mobility, replacing the historical "
            "fixed-Ea Arrhenius factor with a calculated one. The recipe scalar "
            "carries no UMA task, so no cross-task arithmetic occurs."
        ),
    ),
    DescriptorDefinition(
        name="v3_mobility_opportunity_t_times_M_T",
        stage="G",
        formula="t_deposition * M(T)",
        units="s (dimensionless factor)",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[barrier_derived_mobility] Mobility opportunity accumulated over the "
            "deposition time. Not a diffusion length: no prefactor and no hop "
            "distance are asserted."
        ),
    ),
    DescriptorDefinition(
        name="v3_charge_dose_coupled_mobility_Q_times_M_T",
        stage="G",
        formula="|Q| * M(T), Q = integrated deposition charge",
        units="C (dimensionless factor)",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[barrier_derived_mobility] Charge/dose-coupled mobility, the "
            "barrier-derived counterpart of the existing charge-scaled recipe "
            "grammar. Declared once, not crossed with every recipe scalar."
        ),
    ),
    DescriptorDefinition(
        name="v3_oxygen_conditioned_barrier_shift_eV",
        stage="G",
        formula="E_barrier(O-covered) - E_barrier(clean), matched event",
        units="eV",
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[barrier_derived_mobility] Defined ONLY between an O-covered NEB and "
            "the clean NEB it names as its counterpart: same parent, same vacancy "
            "atom, same migrating atom, same mechanism. Never between unmatched "
            "events and never against an explicit-water path."
        ),
    ),
    DescriptorDefinition(
        name="v3_oxygen_conditioned_mobility_ratio_T",
        stage="G",
        formula="M_O(T) / M_clean(T) = exp(-(E_O - E_clean)/(k_B T))",
        units="dimensionless",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=_NEB_KINDS,
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "[barrier_derived_mobility] Whether adsorbed oxygen speeds up or slows "
            "down the SAME atomic migration event."
        ),
    ),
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
    _geometry(
        "v3_her_geometry_final_minus_initial_delta",
        family="her_state_local_geometry",
        formula="g(volmer_final) - g(volmer_initial), same reaction pair",
        units="A (per underlying quantity)",
        kinds=_HER_KINDS,
        notes=(
            "Applied to the H/O nearest-Ni, nearest-Mo, nearest-metal, height and "
            "O-H quantities above. Defined ONLY within one reaction pair, which "
            "shares its parent, cell, substrate ordering and (when solvated) its "
            "spectator water and packing index -- so the two endpoints have "
            "identical stoichiometry by construction."
        ),
    ),
    _geometry(
        "v3_her_geometry_ordered_minus_parent_delta",
        family="her_state_local_geometry",
        formula=(
            "g(ordered state) - g(matched parent control), same role and pair index"
        ),
        units="A (per underlying quantity)",
        kinds=_SURFACE_GEOMETRY_KINDS,
        notes=(
            "Applied to the same geometry set. Defined ONLY against the parent "
            "control the plan already records for that ordering state, at the same "
            "endpoint role, the same pair index and the same environment."
        ),
    ),
)


# --- 4. Environment-conditioned ordering landscape -------------------------

_ENV_MATCHING = (
    "Defined ONLY between states matched in composition, cell, UMA task, "
    "environmental stoichiometry (identical adsorbate counts) and -- for "
    "solvated states -- identical water packing index. An unmatched pair is "
    "left undefined, never approximated."
)

ENVIRONMENT_ORDERING_LANDSCAPE: tuple[DescriptorDefinition, ...] = (
    _oc25(
        "v3_dE_order_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="E_ordered^env - E_parent^env",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Ordering energy INSIDE one environment. " + _ENV_MATCHING,
    ),
    _oc25(
        "v3_ddE_order_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="dE_order^env - dE_order^clean",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes=(
            "Whether H/O/OH/H2O changes WHICH Ni/Mo arrangement is preferred. "
            + _ENV_MATCHING
        ),
    ),
    _oc25(
        "v3_ordering_dispersion_std_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="std over matched ordering states of dE_order^env",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Spread of the ordering landscape under one environment.",
    ),
    _oc25(
        "v3_ordering_dispersion_mad_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="median(|dE_order^env - median(dE_order^env)|)",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Robust dispersion of the ordering landscape under one environment.",
    ),
    _oc25(
        "v3_ordering_dispersion_iqr_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="q75(dE_order^env) - q25(dE_order^env)",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Interquartile dispersion under one environment.",
    ),
    _oc25(
        "v3_ordering_range_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="max(dE_order^env) - min(dE_order^env)",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Full range under one environment; the extrema are reported too.",
    ),
    _oc25(
        "v3_ordering_min_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="min over matched ordering states of dE_order^env",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Most favourable sampled reordering under one environment.",
    ),
    _oc25(
        "v3_ordering_max_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="max over matched ordering states of dE_order^env",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Least favourable sampled reordering under one environment.",
    ),
    _oc25(
        "v3_ordering_dispersion_shift_env_eV",
        family="environment_conditioned_ordering_landscape",
        formula="dispersion(env) - dispersion(clean), same dispersion measure",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes=(
            "Change in std / MAD / IQR / range relative to clean, over the SAME "
            "set of matched ordering states. " + _ENV_MATCHING
        ),
    ),
    _oc25(
        "v3_ordering_preference_reversal_count_env",
        family="environment_conditioned_ordering_landscape",
        formula="#{states : sign(dE_order^env) != sign(dE_order^clean)}",
        units="count",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes=(
            "How many sampled ordering states flip from favourable to "
            "unfavourable (or back) when the environment is applied. " + _ENV_MATCHING
        ),
    ),
    _oc25(
        "v3_ordering_preference_reversal_fraction_env",
        family="environment_conditioned_ordering_landscape",
        formula="reversal count / number of matched states",
        units="dimensionless",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Fraction counterpart of the reversal count.",
    ),
    _oc25(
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
        safety="task_consistent_proxy",
    ),
    _oc25(
        "v3_sampled_ordering_expectation_env_T_eV",
        family="environment_conditioned_ordering_landscape",
        formula="sum_i p_i^env(T) * (E_i^env - E_min^env)",
        units="eV",
        kinds=_RELAXED_KINDS + ["interface_relax"],
        notes="Per-environment thermally weighted ordering-energy expectation.",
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
)


def validate_v3_contract() -> list[str]:
    return validate_descriptor_contract(v3_descriptors())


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
        "policy": (
            "Every energy difference is a same-task, same-composition, same-cell "
            "OC25 difference. No OMat energy is ever differenced against an OC25 "
            "energy. No descriptor here is evaluated against any HER outcome by "
            "this package."
        ),
        "descriptors": [d.model_dump(mode="json") for d in v3_descriptors()],
    }
