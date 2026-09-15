"""Frozen descriptor contract for the first production campaign.

Every descriptor PRESAGE is willing to compute from campaign results is
declared here, with its formula, units, source nodes, source tasks and --
most importantly -- its SAFETY CLASS:

    reference_safe
        A same-task, same-composition, same-cell energy difference. No
        external reference enters, so the number means what it says.

    task_consistent_proxy
        Uses a reference derived entirely within one task, but the
        reference is a model proxy rather than a rigorous thermodynamic
        potential. Comparable within this campaign; not a literature
        thermodynamic quantity.

    relative_only
        Contains an unknown, species-dependent reference offset that
        cancels only between structures with the SAME added stoichiometry.
        Never an absolute binding energy.

    undefined_without_reference
        Deliberately NOT computed. Declared so the omission is explicit and
        reviewable rather than silently missing.

THE TWO HARD RULES:

1. An OC25 energy is never subtracted from an OMat energy. They are
   different levels of theory trained against different DFT references;
   their difference is not a physical quantity. `validate_descriptor_
   contract` rejects any declaration whose energy terms span both tasks,
   and the campaign audit runs that validation.

2. No absolute adsorption / CHE free energy is invented. PRESAGE has no
   independently reviewed OC25 atomic-reference convention frozen in this
   repository, so `delta_G_H`, `delta_G_OH`, `delta_G_O` and friends are
   declared `undefined_without_reference` with a reason. OMOL molecular
   energies are not used to patch this, OC20 atomic references are not
   injected into OC25, and no experimental water-formation energy is
   smuggled in. The first production campaign is for trustworthy raw
   physics, not false precision.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

DESCRIPTOR_CONTRACT_VERSION = 1

SafetyClass = Literal[
    "reference_safe",
    "task_consistent_proxy",
    "relative_only",
    "undefined_without_reference",
]

Availability = Literal["computed", "undefined_without_reference"]


class DescriptorDefinition(BaseModel):
    """One frozen descriptor declaration."""

    model_config = ConfigDict(extra="forbid")

    name: str
    stage: str
    formula: str
    units: str
    safety_class: SafetyClass
    availability: Availability = "computed"
    # Every UMA task whose ENERGIES enter the formula. A descriptor whose
    # energy terms span more than one task is rejected outright.
    source_tasks: list[str]
    source_node_kinds: list[str]
    reference_class: str
    requires_same_composition: bool = False
    requires_same_cell: bool = False
    unavailable_reason: str | None = None
    notes: str


# --- Bulk descriptors (OMat only) ----------------------------------------

BULK_DESCRIPTORS: tuple[DescriptorDefinition, ...] = (
    DescriptorDefinition(
        name="omat_relaxed_energy_eV_per_atom",
        stage="F",
        formula="E_relaxed / N",
        units="eV/atom",
        safety_class="task_consistent_proxy",
        source_tasks=["omat"],
        source_node_kinds=["bulk_relax"],
        reference_class="absolute_omat_model_energy",
        notes=(
            "Absolute UMA/OMat total energy per atom. Meaningful only as an "
            "internally consistent model energy; not a formation energy and "
            "not comparable to any other level of theory."
        ),
    ),
    DescriptorDefinition(
        name="omat_relaxation_release_eV_per_atom",
        stage="F",
        formula="(E_initial_single_point - E_relaxed) / N",
        units="eV/atom",
        safety_class="reference_safe",
        source_tasks=["omat"],
        source_node_kinds=["bulk_initial_single_point", "bulk_relax"],
        reference_class="same_structure_same_task",
        requires_same_composition=True,
        notes=(
            "Energy released relaxing one hypothesis from its generated "
            "geometry. Same structure, same composition, same task, so no "
            "reference enters at all."
        ),
    ),
    DescriptorDefinition(
        name="omat_elemental_mixing_energy_eV_per_atom",
        stage="F",
        formula=("E_alloy/N - (1 - x_Mo) * e_Ni_fcc_omat - x_Mo * e_Mo_bcc_omat"),
        units="eV/atom",
        safety_class="task_consistent_proxy",
        source_tasks=["omat"],
        source_node_kinds=["bulk_relax"],
        reference_class="omat_elemental_endpoints",
        notes=(
            "Mixing/formation PROXY against the relaxed OMat elemental "
            "endpoints. This is NOT a Materials Project hull energy and NOT "
            "an energy above hull: no MP energy mixing, no MP corrections, "
            "and no competing-phase hull construction is involved."
        ),
    ),
    DescriptorDefinition(
        name="omat_fcc_vs_bcc_preference_eV_per_atom",
        stage="F",
        formula="mean(E_fcc_sqs/N) - mean(E_bcc_sqs/N)",
        units="eV/atom",
        safety_class="reference_safe",
        source_tasks=["omat"],
        source_node_kinds=["bulk_relax"],
        reference_class="same_composition_same_task",
        requires_same_composition=True,
        notes=(
            "Lattice preference at one exact x_Mo, from relaxed SQS "
            "replicates. Both replicates are aggregated transparently: mean "
            "and spread are recorded, never a silently picked winner. "
            "Reported only where both lattice families exist."
        ),
    ),
    DescriptorDefinition(
        name="omat_ordered_vs_disordered_preference_eV_per_atom",
        stage="F",
        formula="E_ordered/N - mean(E_disordered_sqs/N)",
        units="eV/atom",
        safety_class="reference_safe",
        source_tasks=["omat"],
        source_node_kinds=["bulk_relax"],
        reference_class="same_composition_same_task",
        requires_same_composition=True,
        notes=(
            "Ni4Mo at x_Mo=0.20 and Ni3Mo at x_Mo=0.25 against the relaxed "
            "disordered crystalline reference at the SAME exact composition "
            "and the same task."
        ),
    ),
    DescriptorDefinition(
        name="omat_distortion_relaxation_penalty_eV_per_atom",
        stage="F",
        formula="(E_distorted_relaxed - E_reference_relaxed) / N",
        units="eV/atom",
        safety_class="reference_safe",
        source_tasks=["omat"],
        source_node_kinds=["bulk_relax"],
        reference_class="same_composition_same_task",
        requires_same_composition=True,
        notes=(
            "How far a relaxed nonequilibrium hypothesis sits above the "
            "relaxed crystalline reference at the same exact composition. "
            "Distorted hypotheses that relax back into a similar minimum "
            "are a legitimate result and are never deduplicated away; a "
            "duplicate final structure ID is recorded as a diagnostic."
        ),
    ),
    DescriptorDefinition(
        name="omat_distortion_recoverability_eV_per_atom",
        stage="F",
        formula="(E_distorted_initial_single_point - E_distorted_relaxed) / N",
        units="eV/atom",
        safety_class="reference_safe",
        source_tasks=["omat"],
        source_node_kinds=["bulk_initial_single_point", "bulk_relax"],
        reference_class="same_structure_same_task",
        requires_same_composition=True,
        notes="How much of the imposed distortion the relaxation recovers.",
    ),
    DescriptorDefinition(
        name="omat_melt_quench_excess_energy_eV_per_atom",
        stage="F",
        formula="E_melt_quenched_final/N - E_best_crystalline_reference/N",
        units="eV/atom",
        safety_class="reference_safe",
        source_tasks=["omat"],
        source_node_kinds=["melt_post_relax", "bulk_relax"],
        reference_class="same_composition_same_task",
        requires_same_composition=True,
        notes=(
            "Excess energy of a COMPLETED melt-quenched candidate over the "
            "lowest-energy successfully relaxed crystalline OMat hypothesis "
            "at the same exact x_Mo. The identity of the chosen crystalline "
            "reference is recorded alongside the value. Only defined once "
            "pre-relax, melt, quench, hold and post-relax have all "
            "succeeded."
        ),
    ),
)

# --- OC25 bulk reference track -------------------------------------------

REFERENCE_DESCRIPTORS: tuple[DescriptorDefinition, ...] = (
    DescriptorDefinition(
        name="oc25_bulk_reference_proxy_eV_per_atom",
        stage="F",
        formula="E_oc25_single_point(OMat-relaxed geometry) / N",
        units="eV/atom",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=["oc25_bulk_reference_single_point"],
        reference_class="oc25_bulk_reference_proxy",
        notes=(
            "OC25 single points evaluated on the exact OMat-relaxed "
            "crystalline geometries. These give OC25-consistent reference "
            "energies for surface proxies. They are NOT OMat bulk "
            "thermodynamics, they never overwrite the primary OMat bulk "
            "descriptors, and the geometry they are evaluated on was "
            "optimized under a different task (geometry transfers between "
            "tasks; total energies do not)."
        ),
    ),
)

# --- Surface / interface descriptors (OC25 only) --------------------------

SURFACE_DESCRIPTORS: tuple[DescriptorDefinition, ...] = (
    DescriptorDefinition(
        name="oc25_segregation_energy_eV",
        stage="F",
        formula="E_relaxed_segregated - E_relaxed_bulk_like_parent",
        units="eV",
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=["surface_derived_relax", "surface_root_relax"],
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "PR4 segregation variants are internal species swaps, so the "
            "elemental composition and cell are identical to the bulk_like "
            "parent by construction. Computed only when that is verified on "
            "the production structures."
        ),
    ),
    DescriptorDefinition(
        name="oc25_dry_volmer_reaction_energy_eV",
        stage="F",
        formula="E_relaxed_dry_final - E_relaxed_dry_initial",
        units="eV",
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=["interface_relax"],
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "H2O* -> H* + OH* on one surface. Both members share one parent, "
            "one cell and an identical elemental composition, so the "
            "difference is a genuine reaction energy at this level of "
            "theory (electronic energy, no zero-point or entropy term)."
        ),
    ),
    DescriptorDefinition(
        name="oc25_solvated_volmer_reaction_energy_eV",
        stage="F",
        formula="E_relaxed_solvated_final - E_relaxed_solvated_initial",
        units="eV",
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=["interface_relax"],
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes=(
            "Same as the dry pair, in an explicit-water PRECURSOR "
            "environment. The spectator water identities and coordinates "
            "are identical between the two members before relaxation, which "
            "the permanent reaction-pair audit verifies. Not a solvation "
            "free energy: the solvent is unequilibrated."
        ),
    ),
    DescriptorDefinition(
        name="oc25_raw_attachment_delta_E_eV",
        stage="F",
        formula="E_relaxed_adsorbate_state - E_relaxed_dry_parent",
        units="eV",
        safety_class="relative_only",
        source_tasks=["oc25"],
        source_node_kinds=["interface_relax", "surface_root_relax"],
        reference_class="parent_relative_unknown_species_offset",
        requires_same_cell=True,
        notes=(
            "RAW parent-relative attachment energy for H / O / OH. It "
            "contains an unknown species-dependent reference offset and is "
            "therefore comparable ACROSS SURFACES only between states with "
            "the SAME added stoichiometry. It is deliberately NOT named "
            "adsorption energy, delta_G_H, or a CHE quantity, because it is "
            "none of those."
        ),
    ),
    DescriptorDefinition(
        name="oc25_oxygen_coverage_attachment_proxy_eV",
        stage="F",
        formula="E_relaxed_oxygen_covered - E_relaxed_dry_parent  (with delta_N_O)",
        units="eV",
        safety_class="relative_only",
        source_tasks=["oc25"],
        source_node_kinds=["interface_relax", "surface_root_relax"],
        reference_class="parent_relative_unknown_species_offset",
        requires_same_cell=True,
        notes=(
            "Parent-relative energy recorded together with delta_N_O. Only "
            "like oxygen stoichiometries may be compared directly; any "
            "per-oxygen normalization still carries the unknown O reference "
            "offset, which is retained explicitly rather than absorbed."
        ),
    ),
    DescriptorDefinition(
        name="oc25_vacancy_formation_proxy_eV",
        stage="F",
        formula="E_vacancy - E_parent + mu_species_oc25_reference_proxy",
        units="eV",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=[
            "surface_derived_relax",
            "surface_root_relax",
            "oc25_bulk_reference_single_point",
        ],
        reference_class="oc25_bulk_reference_proxy",
        notes=(
            "A PROXY. The removed-species chemical potential comes entirely "
            "from the OC25 bulk-reference track (never from OMat), so the "
            "whole expression is task-consistent -- but an elemental "
            "reference is not the true chemical potential of that species "
            "in an alloy, so this is not a rigorous formation energy."
        ),
    ),
    DescriptorDefinition(
        name="oc25_elemental_reference_excess_eV_per_A2",
        stage="F",
        formula=("(E_slab - n_Ni * e_Ni_oc25_ref - n_Mo * e_Mo_oc25_ref) / (2 * A)"),
        units="eV/A^2",
        safety_class="task_consistent_proxy",
        source_tasks=["oc25"],
        source_node_kinds=[
            "surface_root_relax",
            "oc25_bulk_reference_single_point",
        ],
        reference_class="oc25_bulk_reference_proxy",
        notes=(
            "Deliberately NOT called a surface energy. Alloy chemical "
            "potentials are not uniquely determined by elemental "
            "references, so this is an elemental-reference EXCESS per unit "
            "area, useful for ranking within this campaign only. Every term "
            "is OC25."
        ),
    ),
    DescriptorDefinition(
        name="oc25_relaxed_structural_descriptors",
        stage="F",
        formula="geometry of the relaxed production structure",
        units="mixed (A, dimensionless, g/cm^3, eV/A)",
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=[
            "surface_root_relax",
            "surface_derived_relax",
            "interface_relax",
        ],
        reference_class="geometry_only",
        notes=(
            "A deliberately compact set: RMS displacement from the "
            "materialized starting geometry, surface rumpling, top-layer "
            "composition, nearest adsorbate-metal distance, Volmer O-H and "
            "H-surface distances, realized water density, final maximum "
            "force and convergence metadata. No energies, so no reference "
            "question arises."
        ),
    ),
)

# --- Deliberately undefined -----------------------------------------------

UNDEFINED_DESCRIPTORS: tuple[DescriptorDefinition, ...] = tuple(
    DescriptorDefinition(
        name=name,
        stage="F",
        formula="not computed in this campaign",
        units="eV",
        safety_class="undefined_without_reference",
        availability="undefined_without_reference",
        source_tasks=["oc25"],
        source_node_kinds=[],
        reference_class="requires_reviewed_oc25_atomic_reference_convention",
        unavailable_reason=(
            "An absolute adsorption / computational-hydrogen-electrode "
            "quantity requires a task-consistent atomic-reference "
            "convention for OC25 that has not been independently validated "
            "and frozen in this repository. PRESAGE will not patch the gap "
            "with OMOL molecular energies, with OC20 atomic-reference "
            "constants, or with an experimental water formation energy. "
            "Until such a convention is separately reviewed and added, this "
            "descriptor stays undefined rather than becoming false "
            "precision."
        ),
        notes=(
            f"{description} Use oc25_raw_attachment_delta_E_eV instead, and "
            "only between states with the same added stoichiometry."
        ),
    )
    for name, description in (
        (
            "delta_E_H_adsorption_eV",
            "Absolute hydrogen adsorption energy against a gas-phase H2 reference.",
        ),
        ("delta_G_H_eV", "CHE hydrogen adsorption free energy."),
        ("delta_G_OH_eV", "CHE hydroxyl adsorption free energy."),
        ("delta_G_O_eV", "CHE oxygen adsorption free energy."),
        (
            "che_limiting_potential_V",
            "Computational-hydrogen-electrode limiting potential.",
        ),
    )
)


NEB_DESCRIPTORS: tuple[DescriptorDefinition, ...] = (
    DescriptorDefinition(
        name="oc25_dry_volmer_forward_barrier_eV",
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
            "An OC25 ELECTRONIC-ENERGY barrier proxy along a converged NEB "
            "path. Not an experimental activation free energy: no zero-point "
            "energy, no entropy, no tunnelling, no potential dependence. A "
            "non-converged NEB is recorded as a first-class result, never "
            "silently dropped."
        ),
    ),
    DescriptorDefinition(
        name="oc25_dry_volmer_reverse_barrier_eV",
        stage="G",
        formula="max(E_path) - E_final",
        units="eV",
        safety_class="reference_safe",
        source_tasks=["oc25"],
        source_node_kinds=["neb"],
        reference_class="same_composition_same_cell_same_task",
        requires_same_composition=True,
        requires_same_cell=True,
        notes="Reverse-direction counterpart of the forward barrier proxy.",
    ),
)


def all_descriptors() -> tuple[DescriptorDefinition, ...]:
    """The complete frozen contract, in declaration order."""
    return (
        *BULK_DESCRIPTORS,
        *REFERENCE_DESCRIPTORS,
        *SURFACE_DESCRIPTORS,
        *NEB_DESCRIPTORS,
        *UNDEFINED_DESCRIPTORS,
    )


class DescriptorContractViolation(ValueError):
    """Raised when a descriptor declaration breaks a hard contract rule."""


def validate_descriptor_contract(
    descriptors: tuple[DescriptorDefinition, ...] | None = None,
) -> list[str]:
    """Check every declaration against the hard rules; return problems.

    An empty list means the contract is clean. The campaign audit turns any
    returned problem into an audit error.
    """
    definitions = descriptors if descriptors is not None else all_descriptors()
    problems: list[str] = []
    seen: set[str] = set()

    for definition in definitions:
        if definition.name in seen:
            problems.append(f"duplicate descriptor name: {definition.name}")
        seen.add(definition.name)

        tasks = set(definition.source_tasks)
        if "omat" in tasks and "oc25" in tasks:
            problems.append(
                f"{definition.name}: energy terms span both OMat and OC25. An "
                "OC25 energy may never be subtracted from an OMat energy."
            )
        unknown = tasks - {"omat", "oc25"}
        if unknown:
            problems.append(
                f"{definition.name}: unknown source task(s) {sorted(unknown)}"
            )

        if definition.availability == "undefined_without_reference":
            if definition.safety_class != "undefined_without_reference":
                problems.append(
                    f"{definition.name}: unavailable descriptors must carry "
                    "safety_class='undefined_without_reference'"
                )
            if not definition.unavailable_reason:
                problems.append(
                    f"{definition.name}: an undefined descriptor must state why"
                )
        elif definition.safety_class == "undefined_without_reference":
            problems.append(
                f"{definition.name}: safety_class='undefined_without_reference' "
                "but availability says it is computed"
            )

        if definition.safety_class == "reference_safe" and definition.source_node_kinds:
            if not (
                definition.requires_same_composition
                or definition.requires_same_cell
                or definition.reference_class
                in ("same_structure_same_task", "geometry_only")
            ):
                problems.append(
                    f"{definition.name}: reference_safe requires an explicit "
                    "same-composition / same-cell / same-structure guarantee"
                )
    return problems
