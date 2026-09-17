"""Deterministic, label-blind v2 ensemble expansion planner.

The planner answers, for every meaningful stratum of the frozen v1
ensembles: how many hypotheses exist, how many of them production v1
actually turned into usable results, how many the reviewed target policy
asks for, what the deficit is, why, and -- critically -- whether the
current generators can produce that deficit at all.

THREE RULES.

1. TARGETS LIVE IN CONFIG. `configs/ensemble_v2_plan.yaml` holds every
   scientific target count. This module holds only the arithmetic and the
   honest accounting of what the code can currently build.

2. CAPABILITY CLAIMS LIVE IN CODE. Whether a replication dimension is
   reachable today is a fact about the generators, not a preference, so it
   is asserted here against named symbols (`GENERATOR_CAPABILITIES`) and
   never taken from the config. A target that needs a generator that does
   not exist is reported as exactly that, never turned into a plan entry
   that cannot be materialized.

3. NO OUTCOME EVER ENTERS. The planner reads the two frozen ensemble
   tables, the frozen campaign plan, the runtime node states and the
   descriptor table -- all through explicit label-blind column
   projections in `presage.ensemble.coverage` -- plus the two frozen
   ensemble configs and this policy. It never opens the curated
   experiment table, and no HER outcome, `eta_100`, activity ranking or
   any other experimental target variable informs a single number.

This module PLANS. It generates no structure, loads no model, and submits
no job. production_v1 is frozen and is only ever read.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from presage.ensemble.composition import canonical_x
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.coverage import CoverageReport, HypothesisCoverage
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ingest.hashing import sha256_file

V2_PLAN_SCHEMA_VERSION = 1


# --- Policy config ---------------------------------------------------------


class CompositionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deposited_film_x_Mo: list[float]
    reference_only_x_Mo: list[float]
    rationale: str

    @model_validator(mode="after")
    def _check(self) -> CompositionPolicy:
        deposited = {canonical_x(x) for x in self.deposited_film_x_Mo}
        reference = {canonical_x(x) for x in self.reference_only_x_Mo}
        overlap = deposited & reference
        if overlap:
            raise ValueError(
                "a composition cannot be both a deposited-film candidate and "
                f"reference-only: {sorted(overlap)}"
            )
        if canonical_x(1.0) in deposited:
            raise ValueError(
                "x_Mo = 1.00 (pure Mo) is an energy reference endpoint, not a "
                "deposited-film candidate, and must not appear in "
                "composition.deposited_film_x_Mo"
            )
        return self


class _Target(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rationale: str


class SQSTarget(_Target):
    realizations_per_composition: int


class MeltTarget(_Target):
    realizations_per_composition: int


class DistortionTarget(_Target):
    sqs_parent_realizations_per_lattice_composition: int
    ordered_parent_realizations: int
    invent_new_modes: bool

    @model_validator(mode="after")
    def _check(self) -> DistortionTarget:
        if self.invent_new_modes:
            raise ValueError(
                "this policy may not invent new distortion modes; the frozen "
                "modes realized in v1 are the only ones planned"
            )
        return self


class OrderedTarget(_Target):
    realizations_per_phase: int

    @model_validator(mode="after")
    def _check(self) -> OrderedTarget:
        if self.realizations_per_phase != 1:
            raise ValueError(
                "an ordered intermetallic anchor is crystallographically "
                "unique; more than one realization per phase would be fake "
                "independence, not coverage"
            )
        return self


class ElementalTarget(_Target):
    realizations_per_endpoint: int


class DisorderedSurfaceTarget(_Target):
    layouts_per_stratum: int
    layouts_per_pure_composition_stratum: int


class SegregationTarget(_Target):
    parent_layouts_per_stratum: int
    force_impossible_states: bool

    @model_validator(mode="after")
    def _check(self) -> SegregationTarget:
        if self.force_impossible_states:
            raise ValueError(
                "segregation.force_impossible_states must stay false: the "
                "existing chemical-validity checks are load-bearing"
            )
        return self


class CarryForwardTarget(_Target):
    carry_forward: bool


class SteppedTarget(_Target):
    layouts_per_stratum: int


class AdsorptionTarget(_Target):
    parent_layouts_per_stratum: int
    representatives_per_site_class: int
    fabricate_symmetry_equivalents: bool

    @model_validator(mode="after")
    def _check(self) -> AdsorptionTarget:
        if self.fabricate_symmetry_equivalents:
            raise ValueError(
                "catalytic_adsorption.fabricate_symmetry_equivalents must stay "
                "false: a symmetry-equivalent duplicate is not an independent "
                "site representative"
            )
        return self


class OxygenTarget(_Target):
    parent_realizations_per_condition: int


class ExplicitWaterTarget(_Target):
    packings_per_parent_state: int


class VolmerTarget(_Target):
    pairs_per_parent: int
    endpoints_per_pair: int


class NebTarget(_Target):
    propose_separately: bool
    automatic_per_volmer_pair: bool
    repropose_v1_not_converged: bool

    @model_validator(mode="after")
    def _check(self) -> NebTarget:
        if self.automatic_per_volmer_pair:
            raise ValueError(
                "neb.automatic_per_volmer_pair must stay false: an NEB is only "
                "meaningful between two relaxed, compatible endpoints"
            )
        return self


class TargetPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bulk_sqs: SQSTarget
    bulk_melt_quench: MeltTarget
    bulk_distortions: DistortionTarget
    bulk_ordered: OrderedTarget
    bulk_elemental_reference: ElementalTarget
    dry_disordered_surfaces: DisorderedSurfaceTarget
    segregation: SegregationTarget
    ordered_surface_swaps: CarryForwardTarget
    stepped_surfaces: SteppedTarget
    surface_vacancies: CarryForwardTarget
    catalytic_adsorption: AdsorptionTarget
    oxygen_coverage: OxygenTarget
    explicit_water: ExplicitWaterTarget
    volmer_endpoints: VolmerTarget
    neb: NebTarget


class PlanInvariants(BaseModel):
    """Contract flags copied into every emitted plan, and enforced here."""

    model_config = ConfigDict(extra="forbid")

    experiment_table_read: bool
    her_performance_labels_used: bool
    eta_100_used: bool
    experiment_rankings_used: bool
    targets_optimized_against_performance: bool
    production_v1_modified: bool
    generates_structures: bool
    runs_uma: bool
    submits_slurm_jobs: bool

    @model_validator(mode="after")
    def _check(self) -> PlanInvariants:
        violated = sorted(
            name for name, value in self.model_dump().items() if value is not False
        )
        if violated:
            raise ValueError(
                f"every v2 planning invariant must be false; asserted true: {violated}"
            )
        return self


class EnsembleV2PlanConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    policy_name: str
    policy_version: int
    composition: CompositionPolicy
    targets: TargetPolicy
    invariants: PlanInvariants


def _bundled_default_plan_config_path() -> Path:
    with resources.as_file(
        resources.files("presage").joinpath("default_ensemble_v2_plan.yaml")
    ) as path:
        return path


def resolve_default_v2_plan_config_path() -> Path:
    """Find configs/ensemble_v2_plan.yaml, searching upward from the CWD,
    falling back to the copy bundled inside the installed package."""
    here = Path.cwd()
    for candidate_dir in (here, *here.parents):
        candidate = candidate_dir / "configs" / "ensemble_v2_plan.yaml"
        if candidate.is_file():
            return candidate
    return _bundled_default_plan_config_path()


def load_v2_plan_config(path: Path | None = None) -> EnsembleV2PlanConfig:
    config_path = path or resolve_default_v2_plan_config_path()
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text())
    return EnsembleV2PlanConfig.model_validate(raw)


# --- Generator capabilities ------------------------------------------------

CapabilityMechanism = Literal[
    "config_only",
    "requires_new_code",
    "crystallographically_fixed",
    "existing_gated_stage",
]


class GeneratorCapability(BaseModel):
    """What the CURRENT generators can actually replicate.

    Deliberately a code-side fact rather than a config switch: a policy
    file must not be able to assert that a generator supports a
    replication dimension it does not.
    """

    model_config = ConfigDict(extra="forbid")

    capability_id: str
    description: str
    supported_now: bool
    mechanism: CapabilityMechanism
    evidence: str
    gap: str = ""


GENERATOR_CAPABILITIES: tuple[GeneratorCapability, ...] = (
    GeneratorCapability(
        capability_id="bulk_sqs_replicates",
        description="N independent SQS realizations per lattice/composition",
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "presage.ensemble.config.SQSConfig.replicates already drives a "
            "replicate loop in presage.ensemble.generator"
        ),
    ),
    GeneratorCapability(
        capability_id="bulk_melt_replicates",
        description="N independent melt-quench precursor packings per composition",
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "presage.ensemble.config.MeltQuenchPrecursorConfig.replicates "
            "already drives a replicate loop in presage.ensemble.generator"
        ),
    ),
    GeneratorCapability(
        capability_id="bulk_distortion_parent_replicates",
        description="frozen distortion modes applied to N independent SQS parents",
        supported_now=False,
        mechanism="requires_new_code",
        evidence=(
            "presage.ensemble.config.DistortionConfig.parent_sqs_replicate_index "
            "is a SINGLE index, so exactly one SQS parent per "
            "lattice/composition is ever distorted"
        ),
        gap=(
            "the distortion stage must accept a list/count of parent replicate "
            "indices and iterate over them; the frozen distortion modes "
            "themselves are unchanged"
        ),
    ),
    GeneratorCapability(
        capability_id="bulk_ordered_anchor",
        description="ordered intermetallic anchors",
        supported_now=True,
        mechanism="crystallographically_fixed",
        evidence=(
            "presage.ensemble.ordered recovers exact AFLOW prototype "
            "coordinates; a phase is unique and is never replicated"
        ),
        gap=(
            "NiMo (delta phase) is absent from the packaged AFLOW prototype "
            "library and PRESAGE refuses to invent coordinates for it, so it "
            "stays unavailable in v2 as well"
        ),
    ),
    GeneratorCapability(
        capability_id="bulk_elemental_endpoint",
        description="elemental reference endpoints",
        supported_now=True,
        mechanism="crystallographically_fixed",
        evidence="presage.ensemble.elemental builds one cell per endpoint",
    ),
    GeneratorCapability(
        capability_id="surface_disordered_replicates",
        description=(
            "N independent substitutional layouts per lattice/facet/composition"
        ),
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "disordered_fcc.replicates / disordered_bcc.replicates already "
            "drive the replicate loop in "
            "presage.ensemble.surface.generator._generate_disordered"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_ordered_terminations",
        description="ordered-phase surface terminations",
        supported_now=True,
        mechanism="crystallographically_fixed",
        evidence=(
            "presage.ensemble.surface.ordered enumerates the native "
            "stoichiometric terminations of a unique parent phase"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_segregation_parent_layouts",
        description="segregation variants built on N independent parent layouts",
        supported_now=False,
        mechanism="requires_new_code",
        evidence=(
            "presage.ensemble.surface.generator._generate_disordered builds "
            "segregation variants only from parents[0]"
        ),
        gap=(
            "segregation generation must iterate over every generated parent "
            "replicate and key the registry by replicate, while keeping the "
            "existing chemical-validity checks that reject impossible states"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_stepped_layouts",
        description="N independent substitutional layouts per stepped stratum",
        supported_now=False,
        mechanism="requires_new_code",
        evidence=(
            "presage.ensemble.surface.config.SteppedConfig has no replicate "
            "dimension and build_stepped_candidate takes no layout index"
        ),
        gap=(
            "the stepped builder needs a layout index feeding the same "
            "deterministic substitutional layout rule the flat slabs use"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_vacancy_carry_forward",
        description="surface vacancies at their existing coverage",
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "presage.ensemble.surface.generator._generate_vacancies resolves "
            "its parents from configs/surface_ensemble.yaml defects.*"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_adsorption_parent_layouts",
        description="adsorbate states on N independent parent layouts",
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "catalytic_core entries carry an explicit `replicate`, and "
            "replicate-1 clean slabs are already generated and registered"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_site_class_representatives",
        description="up to N distinct representatives of each local site class",
        supported_now=False,
        mechanism="requires_new_code",
        evidence=(
            "presage.ensemble.surface.sites.build_site_catalog keeps exactly "
            "ONE best candidate per local chemistry class"
        ),
        gap=(
            "the site catalog needs a per-class retention count plus a "
            "deterministic minimum-separation rule, so a second representative "
            "is genuinely distinct rather than a symmetry image of the first"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_oxygen_parent_realizations",
        description="oxygen coverages on N independent parent realizations",
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "oxygen_coverage.parents entries carry an explicit `replicate` and "
            "are resolved through the same registry as every other parent"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_explicit_water_seeds",
        description="N deterministic independent solvent packings per parent/state",
        supported_now=False,
        mechanism="requires_new_code",
        evidence=(
            "presage.ensemble.surface.generator._generate_water_states derives "
            "exactly one solvent seed per parent structure ID"
        ),
        gap=(
            "the solvent stage needs a packing index folded into the derived "
            "seed and into the hypothesis key, under the unchanged density / "
            "thickness / minimum-distance policy"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_volmer_pairs_per_parent",
        description="N distinct valid Volmer site-pairs per parent",
        supported_now=False,
        mechanism="requires_new_code",
        evidence=(
            "presage.ensemble.surface.adsorbates."
            "select_volmer_pair_with_geometry returns a SINGLE pair"
        ),
        gap=(
            "pair selection must return the top-N disjoint valid pairs while "
            "preserving same-composition, same-cell, same-fixed-atoms and "
            "atom-ordering compatibility between the endpoints"
        ),
    ),
    GeneratorCapability(
        capability_id="neb_followup",
        description="NEB follow-ups on relaxed, compatible endpoint pairs",
        supported_now=True,
        mechanism="existing_gated_stage",
        evidence=(
            "`presage campaign build-neb-stage` already gates NEB creation on "
            "successfully relaxed, compatible endpoint pairs"
        ),
    ),
)

_CAPABILITY_INDEX: dict[str, GeneratorCapability] = {
    capability.capability_id: capability for capability in GENERATOR_CAPABILITIES
}


def capability(capability_id: str) -> GeneratorCapability:
    return _CAPABILITY_INDEX[capability_id]


# --- Plan records ----------------------------------------------------------

MajorGroup = Literal["bulk", "surface", "interface", "followup"]

CATEGORY_GROUPS: dict[str, MajorGroup] = {
    "sqs": "bulk",
    "melt_quench": "bulk",
    "distortions": "bulk",
    "ordered": "bulk",
    "elemental_reference": "bulk",
    "clean_surfaces": "surface",
    "segregation": "surface",
    "stepped_surfaces": "surface",
    "vacancies": "surface",
    "adsorbates": "interface",
    "oxygen_covered": "interface",
    "explicit_water": "interface",
    "volmer_endpoints": "interface",
    "neb_followup": "followup",
}


class PlanStratum(BaseModel):
    """One reviewable row of the v2 plan.

    `n_source` and `n_usable` are different denominators on purpose:
    `n_usable` counts only hypotheses whose production v1 branches all
    succeeded, so a blocked or non-converged hypothesis never silently
    counts as coverage.
    """

    model_config = ConfigDict(extra="forbid")

    category: str
    major_group: MajorGroup
    stratum: str
    lattice_or_phase: str = "none"
    facet: str = "none"
    x_Mo: float | None = None
    state: str = "none"
    deposited_film_candidate: bool = False
    reference_only: bool = False

    n_source: int
    n_usable: int
    n_descriptor_covered: int
    v2_target: int
    deficit: int
    surplus: int
    projected_v2: int

    rationale: str
    capability_id: str
    can_generate_with_current_code: bool
    requires_new_generator_capability: bool
    capability_gap: str = ""
    target_is_upper_bound: bool = False
    notes: str = ""


class EnsembleV2Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    v2_plan_schema_version: int = V2_PLAN_SCHEMA_VERSION
    policy: dict[str, Any]
    inputs: dict[str, Any]
    invariants: dict[str, bool]
    v1_coverage_totals: dict[str, Any]
    strata: list[PlanStratum]
    projected_totals: dict[str, Any]
    capabilities: list[GeneratorCapability]
    capability_gaps: list[str]
    neb_followup: dict[str, Any]


# --- Helpers ---------------------------------------------------------------


def _stratum(
    *,
    category: str,
    stratum: str,
    members: list[HypothesisCoverage],
    target: int,
    rationale: str,
    capability_id: str,
    lattice_or_phase: str = "none",
    facet: str = "none",
    x_Mo: float | None = None,
    state: str = "none",
    deposited_film_candidate: bool = False,
    reference_only: bool = False,
    target_is_upper_bound: bool = False,
    notes: str = "",
) -> PlanStratum:
    usable = sum(1 for m in members if m.state == "success")
    cap = capability(capability_id)
    return PlanStratum(
        category=category,
        major_group=CATEGORY_GROUPS[category],
        stratum=stratum,
        lattice_or_phase=lattice_or_phase,
        facet=facet,
        x_Mo=x_Mo,
        state=state,
        deposited_film_candidate=deposited_film_candidate,
        reference_only=reference_only,
        n_source=len(members),
        n_usable=usable,
        n_descriptor_covered=sum(1 for m in members if m.descriptor_covered),
        v2_target=target,
        deficit=max(0, target - usable),
        surplus=max(0, usable - target),
        projected_v2=max(target, usable),
        rationale=rationale,
        capability_id=capability_id,
        can_generate_with_current_code=cap.supported_now,
        requires_new_generator_capability=not cap.supported_now,
        capability_gap=cap.gap if not cap.supported_now else "",
        target_is_upper_bound=target_is_upper_bound,
        notes=notes,
    )


def _facet(lattice: str, miller: list[int]) -> str:
    return f"{lattice}({''.join(str(i) for i in miller)})"


def _group(
    hypotheses: list[HypothesisCoverage], key: Any
) -> dict[Any, list[HypothesisCoverage]]:
    buckets: dict[Any, list[HypothesisCoverage]] = defaultdict(list)
    for hypothesis in hypotheses:
        label = key(hypothesis)
        if label is None:
            continue
        buckets[label].append(hypothesis)
    return buckets


@dataclass(frozen=True)
class _Context:
    """Everything a stratum builder needs, and nothing else."""

    policy: EnsembleV2PlanConfig
    bulk_config: BulkEnsembleConfig
    surface_config: SurfaceEnsembleConfig
    bulk: list[HypothesisCoverage]
    surface: list[HypothesisCoverage]

    def is_deposited(self, x_Mo: float | None) -> bool:
        if x_Mo is None:
            return False
        return canonical_x(x_Mo) in {
            canonical_x(x) for x in self.policy.composition.deposited_film_x_Mo
        }

    def is_reference_only(self, x_Mo: float | None) -> bool:
        if x_Mo is None:
            return False
        return canonical_x(x_Mo) in {
            canonical_x(x) for x in self.policy.composition.reference_only_x_Mo
        }


# --- Bulk strata -----------------------------------------------------------


def _bulk_sqs_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.bulk_sqs
    rows: list[PlanStratum] = []
    for lattice, compositions in (
        ("fcc", context.bulk_config.sqs.fcc_x_Mo),
        ("bcc", context.bulk_config.sqs.bcc_x_Mo),
    ):
        for raw in compositions:
            x = canonical_x(raw)
            members = [
                h
                for h in context.bulk
                if h.family == "sqs" and h.lattice_family == lattice and h.x_Mo == x
            ]
            rows.append(
                _stratum(
                    category="sqs",
                    stratum=f"sqs/{lattice}/x{x:.4f}",
                    members=members,
                    target=target.realizations_per_composition,
                    rationale=target.rationale,
                    capability_id="bulk_sqs_replicates",
                    lattice_or_phase=lattice,
                    x_Mo=x,
                    deposited_film_candidate=context.is_deposited(x),
                    reference_only=context.is_reference_only(x),
                )
            )
    return rows


def _bulk_melt_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.bulk_melt_quench
    rows: list[PlanStratum] = []
    for raw in context.bulk_config.melt_quench_precursor.x_Mo:
        x = canonical_x(raw)
        members = [
            h
            for h in context.bulk
            if h.family == "melt_quench_precursor" and h.x_Mo == x
        ]
        rows.append(
            _stratum(
                category="melt_quench",
                stratum=f"melt_quench/x{x:.4f}",
                members=members,
                target=target.realizations_per_composition,
                rationale=target.rationale,
                capability_id="bulk_melt_replicates",
                x_Mo=x,
                deposited_film_candidate=context.is_deposited(x),
            )
        )
    return rows


def _bulk_distortion_strata(context: _Context) -> list[PlanStratum]:
    """Distortions, grouped by the parent they were applied to.

    The set of distortion MODES is read off what v1 actually realized, so
    this plan cannot introduce a mode that does not already exist.
    """
    target = context.policy.targets.bulk_distortions
    distorted = [h for h in context.bulk if h.family == "distorted"]
    modes = sorted({h.subtype for h in distorted})
    n_modes = len(modes)
    by_id = {h.structure_id: h for h in context.bulk}
    rows: list[PlanStratum] = []

    def parent_of(hypothesis: HypothesisCoverage) -> HypothesisCoverage | None:
        return by_id.get(hypothesis.parent_structure_id)

    for lattice, compositions in (
        ("fcc", context.bulk_config.sqs.fcc_x_Mo),
        ("bcc", context.bulk_config.sqs.bcc_x_Mo),
    ):
        for raw in compositions:
            x = canonical_x(raw)
            members = [
                h
                for h in distorted
                if (parent := parent_of(h)) is not None
                and parent.family == "sqs"
                and parent.lattice_family == lattice
                and parent.x_Mo == x
            ]
            rows.append(
                _stratum(
                    category="distortions",
                    stratum=f"distorted/sqs/{lattice}/x{x:.4f}",
                    members=members,
                    target=(
                        target.sqs_parent_realizations_per_lattice_composition * n_modes
                    ),
                    rationale=target.rationale,
                    capability_id="bulk_distortion_parent_replicates",
                    lattice_or_phase=lattice,
                    x_Mo=x,
                    deposited_film_candidate=context.is_deposited(x),
                    notes=(
                        f"{n_modes} frozen distortion modes ({', '.join(modes)}) "
                        f"x {target.sqs_parent_realizations_per_lattice_composition} "
                        "independent SQS parents"
                    ),
                )
            )

    for phase in context.bulk_config.ordered_phases:
        members = [
            h
            for h in distorted
            if (parent := parent_of(h)) is not None
            and parent.family == "ordered"
            and parent.subtype == phase.name
        ]
        available = any(
            h.family == "ordered" and h.subtype == phase.name for h in context.bulk
        )
        rows.append(
            _stratum(
                category="distortions",
                stratum=f"distorted/ordered/{phase.name}",
                members=members,
                target=(
                    target.ordered_parent_realizations * n_modes if available else 0
                ),
                rationale=target.rationale,
                capability_id="bulk_ordered_anchor",
                lattice_or_phase=phase.name,
                x_Mo=canonical_x(phase.expected_x_Mo),
                deposited_film_candidate=context.is_deposited(phase.expected_x_Mo),
                notes=(
                    ""
                    if available
                    else "parent anchor unavailable in v1, so no distorted "
                    "variants are planned"
                ),
            )
        )
    return rows


def _bulk_ordered_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.bulk_ordered
    rows: list[PlanStratum] = []
    for phase in context.bulk_config.ordered_phases:
        members = [
            h for h in context.bulk if h.family == "ordered" and h.subtype == phase.name
        ]
        recovered = bool(members)
        rows.append(
            _stratum(
                category="ordered",
                stratum=f"ordered/{phase.name}",
                members=members,
                target=target.realizations_per_phase if recovered else 0,
                rationale=target.rationale,
                capability_id="bulk_ordered_anchor",
                lattice_or_phase=phase.name,
                x_Mo=canonical_x(phase.expected_x_Mo),
                deposited_film_candidate=context.is_deposited(phase.expected_x_Mo),
                notes=(
                    ""
                    if recovered
                    else "exact coordinates are not available in the packaged "
                    "AFLOW prototype library; PRESAGE refuses to invent them, "
                    "so the target stays 0"
                ),
            )
        )
    return rows


def _bulk_elemental_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.bulk_elemental_reference
    rows: list[PlanStratum] = []
    for raw in context.bulk_config.composition_support.elemental_reference_x_Mo:
        x = canonical_x(raw)
        members = [
            h for h in context.bulk if h.family == "elemental_reference" and h.x_Mo == x
        ]
        rows.append(
            _stratum(
                category="elemental_reference",
                stratum=f"elemental_reference/x{x:.4f}",
                members=members,
                target=target.realizations_per_endpoint,
                rationale=target.rationale,
                capability_id="bulk_elemental_endpoint",
                x_Mo=x,
                deposited_film_candidate=context.is_deposited(x),
                reference_only=context.is_reference_only(x),
                notes=(
                    "reference-only endpoint; never a deposited-film candidate"
                    if context.is_reference_only(x)
                    else ""
                ),
            )
        )
    return rows


# --- Surface strata --------------------------------------------------------


def _clean_surface_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.dry_disordered_surfaces
    clean = [h for h in context.surface if h.family == "clean_slab"]
    rows: list[PlanStratum] = []

    for lattice, surface_config in (
        ("fcc", context.surface_config.disordered_fcc),
        ("bcc", context.surface_config.disordered_bcc),
    ):
        for miller in surface_config.facets:
            facet = _facet(lattice, list(miller))
            for raw in surface_config.x_Mo:
                x = canonical_x(raw)
                members = [
                    h
                    for h in clean
                    if h.lattice_family == lattice
                    and h.facet_label == facet
                    and h.x_Mo == x
                ]
                pure = x in (canonical_x(0.0), canonical_x(1.0))
                rows.append(
                    _stratum(
                        category="clean_surfaces",
                        stratum=f"clean/{facet}/x{x:.4f}",
                        members=members,
                        target=(
                            target.layouts_per_pure_composition_stratum
                            if pure
                            else target.layouts_per_stratum
                        ),
                        rationale=target.rationale,
                        capability_id="surface_disordered_replicates",
                        lattice_or_phase=lattice,
                        facet=facet,
                        x_Mo=x,
                        state="bulk_like",
                        deposited_film_candidate=context.is_deposited(x),
                        reference_only=context.is_reference_only(x),
                        notes=(
                            "pure composition: no substitutional freedom, so a "
                            "second layout would be an exact duplicate"
                            if pure
                            else ""
                        ),
                    )
                )

    ordered_clean = [h for h in clean if h.lattice_family == "ordered"]
    for facet, members in sorted(
        _group(ordered_clean, lambda h: h.facet_label).items()
    ):
        rows.append(
            _stratum(
                category="clean_surfaces",
                stratum=f"clean/ordered/{facet}",
                members=members,
                target=sum(1 for m in members if m.state == "success"),
                rationale=(
                    "Ordered-phase terminations are crystallographically "
                    "determined, not replicable: their count is fixed by the "
                    "phase and facet, so v2 carries them forward unchanged."
                ),
                capability_id="surface_ordered_terminations",
                lattice_or_phase="ordered",
                facet=facet,
                x_Mo=members[0].x_Mo,
                state="native_termination",
                deposited_film_candidate=context.is_deposited(members[0].x_Mo),
            )
        )
    return rows


def _segregation_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.segregation
    swap_target = context.policy.targets.ordered_surface_swaps
    variants = [h for h in context.surface if h.family == "segregation_variant"]
    rows: list[PlanStratum] = []

    for lattice, surface_config in (
        ("fcc", context.surface_config.disordered_fcc),
        ("bcc", context.surface_config.disordered_bcc),
    ):
        facet = _facet(lattice, list(surface_config.segregation_facet))
        for raw in surface_config.x_Mo:
            x = canonical_x(raw)
            minimum = surface_config.segregation_min_x_Mo
            maximum = surface_config.segregation_max_x_Mo
            if minimum is not None and x < canonical_x(minimum):
                continue
            if maximum is not None and x > canonical_x(maximum):
                continue
            for state in surface_config.segregation_states:
                members = [
                    h
                    for h in variants
                    if h.lattice_family == lattice
                    and h.facet_label == facet
                    and h.x_Mo == x
                    and h.subtype == state
                ]
                impossible = bool(members) and all(
                    m.state == "blocked" for m in members
                )
                rows.append(
                    _stratum(
                        category="segregation",
                        stratum=f"segregation/{facet}/x{x:.4f}/{state}",
                        members=members,
                        target=0 if impossible else target.parent_layouts_per_stratum,
                        rationale=target.rationale,
                        capability_id="surface_segregation_parent_layouts",
                        lattice_or_phase=lattice,
                        facet=facet,
                        x_Mo=x,
                        state=state,
                        deposited_film_candidate=context.is_deposited(x),
                        reference_only=context.is_reference_only(x),
                        notes=(
                            "v1 materialization was BLOCKED as chemically "
                            "impossible at this composition/state; the policy "
                            "does not force impossible swap states, so the "
                            "target is 0"
                            if impossible
                            else ""
                        ),
                    )
                )

    ordered_swaps = [h for h in variants if h.lattice_family == "ordered"]
    for (facet, state), members in sorted(
        _group(ordered_swaps, lambda h: (h.facet_label, h.subtype)).items()
    ):
        rows.append(
            _stratum(
                category="segregation",
                stratum=f"segregation/ordered/{facet}/{state}",
                members=members,
                target=sum(1 for m in members if m.state == "success"),
                rationale=swap_target.rationale,
                capability_id="surface_ordered_terminations",
                lattice_or_phase="ordered",
                facet=facet,
                x_Mo=members[0].x_Mo,
                state=state,
                deposited_film_candidate=context.is_deposited(members[0].x_Mo),
            )
        )
    return rows


def _stepped_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.stepped_surfaces
    stepped = [h for h in context.surface if h.family == "stepped_surface"]
    facet = _facet(
        context.surface_config.stepped.lattice_family,
        list(context.surface_config.stepped.facet),
    )
    rows: list[PlanStratum] = []
    for raw in context.surface_config.stepped.x_Mo:
        x = canonical_x(raw)
        for state in context.surface_config.stepped.states:
            members = [h for h in stepped if h.x_Mo == x and h.subtype == state]
            rows.append(
                _stratum(
                    category="stepped_surfaces",
                    stratum=f"stepped/{facet}/x{x:.4f}/{state}",
                    members=members,
                    target=target.layouts_per_stratum,
                    rationale=target.rationale,
                    capability_id="surface_stepped_layouts",
                    lattice_or_phase=context.surface_config.stepped.lattice_family,
                    facet=facet,
                    x_Mo=x,
                    state=state,
                    deposited_film_candidate=context.is_deposited(x),
                )
            )
    return rows


def _vacancy_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.surface_vacancies
    vacancies = [h for h in context.surface if h.family == "surface_vacancy"]
    rows: list[PlanStratum] = []
    for (facet, x, parent_state, subtype), members in sorted(
        _group(
            vacancies,
            lambda h: (h.facet_label, h.x_Mo, h.parent_state, h.subtype),
        ).items(),
        key=lambda item: str(item[0]),
    ):
        rows.append(
            _stratum(
                category="vacancies",
                lattice_or_phase=members[0].lattice_family,
                stratum=f"vacancy/{facet}/x{_fmt(x)}/{parent_state}/{subtype}",
                members=members,
                target=sum(1 for m in members if m.state == "success"),
                rationale=target.rationale,
                capability_id="surface_vacancy_carry_forward",
                facet=facet,
                x_Mo=x,
                state=f"{parent_state}/{subtype}",
                deposited_film_candidate=context.is_deposited(x),
            )
        )
    return rows


def _fmt(x_Mo: float | None) -> str:
    return "none" if x_Mo is None else f"{x_Mo:.4f}"


def _adsorbate_strata(context: _Context) -> list[PlanStratum]:
    """Adsorbate states, grouped by parent surface and adsorbate.

    The target is an UPPER BOUND by construction: the number of distinct
    local site classes available on a parent layout that has not been
    generated yet cannot be known without generating it. That is recorded
    on every row rather than presented as a firm count.
    """
    target = context.policy.targets.catalytic_adsorption
    volmer_subtypes = {"volmer_initial", "volmer_final"}
    adsorbates = [
        h
        for h in context.surface
        if h.family == "adsorbate_state" and h.subtype not in volmer_subtypes
    ]
    multiplier = (
        target.parent_layouts_per_stratum * target.representatives_per_site_class
    )
    rows: list[PlanStratum] = []
    for (facet, x, parent_state, adsorbate), members in sorted(
        _group(
            adsorbates,
            lambda h: (
                h.facet_label,
                h.x_Mo,
                h.parent_state,
                h.subtype.split("_", 1)[0],
            ),
        ).items(),
        key=lambda item: str(item[0]),
    ):
        rows.append(
            _stratum(
                category="adsorbates",
                lattice_or_phase=members[0].lattice_family,
                stratum=f"adsorbate/{facet}/x{_fmt(x)}/{parent_state}/{adsorbate}",
                members=members,
                target=len(members) * multiplier,
                rationale=target.rationale,
                capability_id="surface_site_class_representatives",
                facet=facet,
                x_Mo=x,
                state=f"{parent_state}/{adsorbate}",
                deposited_film_candidate=context.is_deposited(x),
                reference_only=context.is_reference_only(x),
                target_is_upper_bound=True,
                notes=(
                    f"upper bound: v1 realized site classes x "
                    f"{target.parent_layouts_per_stratum} parent layouts x "
                    f"{target.representatives_per_site_class} representatives "
                    "per class; the parent-layout factor is reachable today "
                    "(surface_adsorption_parent_layouts), the per-class "
                    "representative factor is not"
                ),
            )
        )
    return rows


def _oxygen_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.oxygen_coverage
    oxygen = [h for h in context.surface if h.family == "oxygen_covered"]
    rows: list[PlanStratum] = []
    for (facet, x, parent_state, subtype), members in sorted(
        _group(
            oxygen,
            lambda h: (h.facet_label, h.x_Mo, h.parent_state, h.subtype),
        ).items(),
        key=lambda item: str(item[0]),
    ):
        rows.append(
            _stratum(
                category="oxygen_covered",
                lattice_or_phase=members[0].lattice_family,
                stratum=f"oxygen/{facet}/x{_fmt(x)}/{parent_state}/{subtype}",
                members=members,
                target=len(members) * target.parent_realizations_per_condition,
                rationale=target.rationale,
                capability_id="surface_oxygen_parent_realizations",
                facet=facet,
                x_Mo=x,
                state=f"{parent_state}/{subtype}",
                deposited_film_candidate=context.is_deposited(x),
            )
        )
    return rows


def _explicit_water_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.explicit_water
    water = [h for h in context.surface if h.family == "explicit_water_precursor"]
    rows: list[PlanStratum] = []
    for (facet, x, parent_state, subtype), members in sorted(
        _group(
            water,
            lambda h: (h.facet_label, h.x_Mo, h.parent_state, h.subtype),
        ).items(),
        key=lambda item: str(item[0]),
    ):
        rows.append(
            _stratum(
                category="explicit_water",
                lattice_or_phase=members[0].lattice_family,
                stratum=f"water/{facet}/x{_fmt(x)}/{parent_state}/{subtype}",
                members=members,
                target=len(members) * target.packings_per_parent_state,
                rationale=target.rationale,
                capability_id="surface_explicit_water_seeds",
                facet=facet,
                x_Mo=x,
                state=f"{parent_state}/{subtype}",
                deposited_film_candidate=context.is_deposited(x),
                notes=(
                    "explicit-water PRECURSOR hypotheses; not a claim of an "
                    "equilibrated electrolyte structure"
                ),
            )
        )
    return rows


def _volmer_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.volmer_endpoints
    endpoints = [
        h
        for h in context.surface
        if h.family == "adsorbate_state"
        and h.subtype in {"volmer_initial", "volmer_final"}
    ]
    rows: list[PlanStratum] = []
    for (facet, x, parent_state), members in sorted(
        _group(endpoints, lambda h: (h.facet_label, h.x_Mo, h.parent_state)).items(),
        key=lambda item: str(item[0]),
    ):
        n_pairs_v1 = len(members) // target.endpoints_per_pair
        rows.append(
            _stratum(
                category="volmer_endpoints",
                lattice_or_phase=members[0].lattice_family,
                stratum=f"volmer/{facet}/x{_fmt(x)}/{parent_state}",
                members=members,
                target=(
                    n_pairs_v1 * target.pairs_per_parent * target.endpoints_per_pair
                ),
                rationale=target.rationale,
                capability_id="surface_volmer_pairs_per_parent",
                facet=facet,
                x_Mo=x,
                state=f"{parent_state}/dry_volmer",
                deposited_film_candidate=context.is_deposited(x),
                notes=(
                    "a pair is only usable when BOTH endpoints relax "
                    "successfully; same-composition, same-cell, same-fixed-atoms "
                    "and atom-ordering compatibility remain hard requirements"
                ),
            )
        )
    return rows


# --- Assembly --------------------------------------------------------------


def _projected_totals(strata: list[PlanStratum]) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}
    for row in strata:
        bucket = by_category.setdefault(
            row.category,
            {
                "n_source": 0,
                "n_usable": 0,
                "v2_target": 0,
                "deficit": 0,
                "projected_v2": 0,
                "n_strata": 0,
                "n_strata_needing_new_generator": 0,
            },
        )
        bucket["n_source"] += row.n_source
        bucket["n_usable"] += row.n_usable
        bucket["v2_target"] += row.v2_target
        bucket["deficit"] += row.deficit
        bucket["projected_v2"] += row.projected_v2
        bucket["n_strata"] += 1
        bucket["n_strata_needing_new_generator"] += int(
            row.requires_new_generator_capability
        )

    by_group: dict[str, dict[str, int]] = {}
    for category, bucket in by_category.items():
        group = CATEGORY_GROUPS[category]
        target_bucket = by_group.setdefault(
            group,
            {
                "n_source": 0,
                "n_usable": 0,
                "v2_target": 0,
                "deficit": 0,
                "projected_v2": 0,
            },
        )
        for field in ("n_source", "n_usable", "v2_target", "deficit", "projected_v2"):
            target_bucket[field] += bucket[field]

    deposited = [row for row in strata if row.deposited_film_candidate]
    reference_only = [row for row in strata if row.reference_only]
    return {
        "by_category": dict(sorted(by_category.items())),
        "by_major_group": dict(sorted(by_group.items())),
        "structural_hypotheses": {
            "v1_source": sum(row.n_source for row in strata),
            "v1_usable": sum(row.n_usable for row in strata),
            "v2_target": sum(row.v2_target for row in strata),
            "v2_deficit": sum(row.deficit for row in strata),
            "v2_projected": sum(row.projected_v2 for row in strata),
        },
        "deposited_film_candidate_projected_v2": sum(
            row.projected_v2 for row in deposited
        ),
        "reference_only_projected_v2": sum(row.projected_v2 for row in reference_only),
        "projected_v2_blocked_on_new_generator_capability": sum(
            row.deficit for row in strata if row.requires_new_generator_capability
        ),
    }


def build_v2_plan(
    *,
    coverage: CoverageReport,
    policy: EnsembleV2PlanConfig,
    bulk_config: BulkEnsembleConfig,
    surface_config: SurfaceEnsembleConfig,
    policy_path: Path | None = None,
) -> EnsembleV2Plan:
    """Compare the v1 coverage audit against the reviewed target policy."""
    context = _Context(
        policy=policy,
        bulk_config=bulk_config,
        surface_config=surface_config,
        bulk=[h for h in coverage.hypotheses if h.scope == "bulk"],
        surface=[h for h in coverage.hypotheses if h.scope == "surface"],
    )

    strata: list[PlanStratum] = []
    strata += _bulk_sqs_strata(context)
    strata += _bulk_melt_strata(context)
    strata += _bulk_distortion_strata(context)
    strata += _bulk_ordered_strata(context)
    strata += _bulk_elemental_strata(context)
    strata += _clean_surface_strata(context)
    strata += _segregation_strata(context)
    strata += _stepped_strata(context)
    strata += _vacancy_strata(context)
    strata += _adsorbate_strata(context)
    strata += _oxygen_strata(context)
    strata += _explicit_water_strata(context)
    strata += _volmer_strata(context)
    strata.sort(key=lambda row: (row.category, row.stratum))

    neb_policy = policy.targets.neb
    volmer_projected = sum(
        row.projected_v2 for row in strata if row.category == "volmer_endpoints"
    )
    endpoints_per_pair = policy.targets.volmer_endpoints.endpoints_per_pair
    neb_totals = coverage.totals["neb"]
    neb_followup: dict[str, Any] = {
        "proposed_separately": neb_policy.propose_separately,
        "automatic_per_volmer_pair": neb_policy.automatic_per_volmer_pair,
        "v1_total": neb_totals["n_total"],
        "v1_converged": neb_totals["n_converged"],
        "v1_not_converged": neb_totals["n_not_converged"],
        "v1_not_converged_reproposed": (
            neb_totals["n_not_converged"]
            if neb_policy.repropose_v1_not_converged
            else 0
        ),
        "v2_max_candidate_pairs": volmer_projected // endpoints_per_pair,
        "v2_committed_nebs": 0,
        "rationale": neb_policy.rationale,
        "gate": (
            "An NEB is proposed only for a pair of RELAXED endpoints that "
            "passed the same-composition / same-cell / atom-ordering checks. "
            "How many of the projected pairs qualify is not knowable before "
            "those relaxations have run, so v2_max_candidate_pairs is an upper "
            "bound and no NEB is committed by this plan."
        ),
    }

    gaps = sorted(
        {
            row.capability_gap
            for row in strata
            if row.requires_new_generator_capability and row.capability_gap
        }
    )

    return EnsembleV2Plan(
        policy={
            "policy_name": policy.policy_name,
            "policy_version": policy.policy_version,
            "schema_version": policy.schema_version,
            "config_path": str(policy_path) if policy_path else None,
            "config_sha256": (
                sha256_file(policy_path)
                if policy_path is not None and policy_path.is_file()
                else None
            ),
            "composition": policy.composition.model_dump(mode="json"),
        },
        inputs=coverage.inputs,
        invariants=policy.invariants.model_dump(),
        v1_coverage_totals=coverage.totals,
        strata=strata,
        projected_totals=_projected_totals(strata),
        capabilities=list(GENERATOR_CAPABILITIES),
        capability_gaps=gaps,
        neb_followup=neb_followup,
    )


# --- Output ----------------------------------------------------------------

PLAN_JSON_FILENAME = "ensemble_v2_plan.json"
PLAN_MARKDOWN_FILENAME = "ensemble_v2_plan.md"
PLAN_STRATA_CSV = "ensemble_v2_strata.csv"
PLAN_TOTALS_CSV = "ensemble_v2_projected_totals.csv"
PLAN_CAPABILITIES_CSV = "ensemble_v2_generator_capabilities.csv"


def write_v2_plan(plan: EnsembleV2Plan, output_dir: Path) -> list[Path]:
    """Write JSON + compact CSVs + a Markdown summary, deterministically."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / PLAN_JSON_FILENAME
    json_path.write_text(
        json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    )

    strata_path = output_dir / PLAN_STRATA_CSV
    pd.DataFrame(
        [row.model_dump(mode="json") for row in plan.strata],
        columns=list(PlanStratum.model_fields),
    ).to_csv(strata_path, index=False)

    totals_path = output_dir / PLAN_TOTALS_CSV
    totals_rows = [
        {
            "category": category,
            "major_group": CATEGORY_GROUPS[category],
            **{key: bucket[key] for key in sorted(bucket)},
        }
        for category, bucket in plan.projected_totals["by_category"].items()
    ]
    pd.DataFrame(totals_rows).to_csv(totals_path, index=False)

    capabilities_path = output_dir / PLAN_CAPABILITIES_CSV
    pd.DataFrame(
        [c.model_dump(mode="json") for c in plan.capabilities],
        columns=list(GeneratorCapability.model_fields),
    ).to_csv(capabilities_path, index=False)

    markdown_path = output_dir / PLAN_MARKDOWN_FILENAME
    markdown_path.write_text(render_v2_plan_markdown(plan))

    return sorted(
        [json_path, strata_path, totals_path, capabilities_path, markdown_path]
    )


def render_v2_plan_markdown(plan: EnsembleV2Plan) -> str:
    totals = plan.projected_totals
    structural = totals["structural_hypotheses"]
    lines: list[str] = [
        "# PRESAGE ensemble v2 expansion plan",
        "",
        f"Policy `{plan.policy['policy_name']}` v{plan.policy['policy_version']}.",
        "",
        "This is a STRUCTURAL COVERAGE POLICY, not a fitted model. No HER "
        "outcome, `eta_100`, activity ranking or experiment table informed "
        "any number below. `production_v1` is frozen and was only read. This "
        "plan generates no structure, runs no UMA, and submits no job.",
        "",
        "## Projected v2 structural hypotheses",
        "",
        "| category | group | v1 source | v1 usable | v2 target | deficit "
        "| projected v2 | strata needing new generator |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for category, bucket in totals["by_category"].items():
        lines.append(
            f"| {category} | {CATEGORY_GROUPS[category]} | {bucket['n_source']} "
            f"| {bucket['n_usable']} | {bucket['v2_target']} "
            f"| {bucket['deficit']} | {bucket['projected_v2']} "
            f"| {bucket['n_strata_needing_new_generator']} |"
        )
    lines += [
        "",
        "| major group | v1 source | v1 usable | v2 target | deficit | projected v2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, bucket in totals["by_major_group"].items():
        lines.append(
            f"| {group} | {bucket['n_source']} | {bucket['n_usable']} "
            f"| {bucket['v2_target']} | {bucket['deficit']} "
            f"| {bucket['projected_v2']} |"
        )
    lines += [
        "",
        f"**Total projected v2 structural hypotheses: "
        f"{structural['v2_projected']}** "
        f"(v1 source {structural['v1_source']}, v1 usable "
        f"{structural['v1_usable']}, deficit {structural['v2_deficit']}).",
        "",
        f"Of the projected total, "
        f"{totals['deposited_film_candidate_projected_v2']} sit on "
        "deposited-film candidate compositions and "
        f"{totals['reference_only_projected_v2']} are reference-only "
        "(pure Mo, x_Mo = 1.00, is never a deposited-film candidate).",
        "",
        f"{totals['projected_v2_blocked_on_new_generator_capability']} of the "
        "deficit cannot be generated with the current code.",
        "",
        "## NEB follow-up (proposed separately, never automatic)",
        "",
        f"- v1 NEBs: {plan.neb_followup['v1_total']} total, "
        f"{plan.neb_followup['v1_converged']} converged, "
        f"{plan.neb_followup['v1_not_converged']} not converged "
        f"({plan.neb_followup['v1_not_converged_reproposed']} re-proposed)",
        f"- v2 upper-bound candidate pairs: "
        f"{plan.neb_followup['v2_max_candidate_pairs']}",
        f"- v2 committed NEBs: {plan.neb_followup['v2_committed_nebs']}",
        "",
        plan.neb_followup["gate"],
        "",
        "## Generator capability gaps",
        "",
    ]
    unsupported = [c for c in plan.capabilities if not c.supported_now]
    if not unsupported:
        lines.append("_(none: every target is reachable with the current code)_")
    for cap in unsupported:
        lines += [
            f"### `{cap.capability_id}`",
            "",
            f"- target: {cap.description}",
            f"- current code: {cap.evidence}",
            f"- gap: {cap.gap}",
            "",
        ]
    lines += [
        "## Strata requiring a generator that does not exist yet",
        "",
        "| stratum | v1 usable | v2 target | deficit | capability |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    blocked = [
        row
        for row in plan.strata
        if row.requires_new_generator_capability and row.deficit > 0
    ]
    for row in blocked:
        lines.append(
            f"| {row.stratum} | {row.n_usable} | {row.v2_target} "
            f"| {row.deficit} | `{row.capability_id}` |"
        )
    if not blocked:
        lines.append("| _(none)_ | | | | |")
    lines += [
        "",
        "Per-stratum rationales, denominators and notes are in "
        f"`{PLAN_STRATA_CSV}` and `{PLAN_JSON_FILENAME}` alongside this file.",
        "",
    ]
    return "\n".join(lines)
