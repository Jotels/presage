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
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "presage.ensemble.config.DistortionConfig."
            "parent_sqs_replicate_indices lists the SQS parents to distort "
            "(defaulting to [parent_sqs_replicate_index]) and "
            "presage.ensemble.generator._distortion_parents iterates them, "
            "applying the SAME frozen distortion modes to each; ordered "
            "anchors stay unique and are never multiplied"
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
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "presage.ensemble.surface.config.DisorderedSurfaceConfig."
            "segregation_parent_replicate_indices selects WHICH clean parent "
            "layouts feed segregation (defaulting to [0], the frozen v1 "
            "parent, independently of the clean-surface replicates count), "
            "and presage.ensemble.surface.generator._generate_disordered "
            "attempts every configured segregation state on each selected "
            "parent, keying the registry and the provenance payload by "
            "replicate; the per-parent chemical-validity gate is unchanged "
            "and a state it rejects on one layout stays absent for that "
            "layout"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_stepped_layouts",
        description="N independent substitutional layouts per stepped stratum",
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "presage.ensemble.surface.config.SteppedConfig.replicates "
            "(default 1) drives a layout loop in "
            "presage.ensemble.surface.generator._generate_stepped, and "
            "build_stepped_candidate takes an explicit replicate/layout "
            "index using the same replicate-independent profile seed and "
            "replicate-dependent layout seed the flat slabs use"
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
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "presage.ensemble.surface.config.AdsorptionSiteConfig."
            "representatives_per_site_class (default 1) and "
            "representative_min_separation_A (default 1.0 A) drive "
            "presage.ensemble.surface.sites.select_class_representatives, "
            "which keeps the v1 canonical candidate as representative 0 and "
            "then greedily takes further candidates in the same deterministic "
            "rank order only when they clear the in-plane periodic "
            "minimum-image separation floor; the class DEFINITION is "
            "unchanged, exact and symmetry-image duplicates fail the floor, "
            "and AdsorptionSiteRecord.representative_index carries the "
            "identity through the adsorbate states, the hypothesis keys and "
            "presage.campaign.materialize.select_production_site"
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
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "presage.ensemble.surface.config.ExplicitWaterConfig."
            "packings_per_parent_state (default 1) drives the packing loop in "
            "presage.ensemble.surface.generator._generate_water_states, with "
            "presage.ensemble.surface.water.packing_seed deriving packing 0 as "
            "the unchanged v1 seed and every further packing by SHA256 from "
            "the same parent/state identity, under the unchanged density / "
            "thickness / minimum-distance policy; the index reaches the "
            "hypothesis key and the recipe, and "
            "presage.campaign.materialize.production_solvent_seed re-derives "
            "it by the SAME rule, so production re-packs the packing the "
            "hypothesis names. Within one packing the initial and final "
            "endpoints are assembled from ONE build and share their spectator "
            "water by construction"
        ),
    ),
    GeneratorCapability(
        capability_id="surface_volmer_pairs_per_parent",
        description="N distinct valid Volmer site-pairs per parent",
        supported_now=True,
        mechanism="config_only",
        evidence=(
            "presage.ensemble.surface.adsorbates."
            "select_volmer_pairs_with_geometry returns up to N distinct pairs "
            "ranked by the unchanged v1 heuristic and each passing the "
            "unchanged v1 geometry gate (max_pairs=1 is the old single-pair "
            "result, still exposed as select_volmer_pair_with_geometry); "
            "volmer.pairs_per_parent and explicit_water.volmer_pairs_per_parent "
            "(both default 1) drive the dry and solvated stages separately, "
            "reversed-order and coincident pairs collapse to one, each pair "
            "gets its own reaction_pair_id and endpoint hypotheses, and the "
            "pair's site identities are frozen into the recipe so "
            "presage.campaign.materialize.resolve_recorded_pair_sites "
            "rebuilds THAT pair instead of re-selecting pair 0. "
            "Same-composition, same-cell, same-fixed-atoms and atom-ordering "
            "compatibility stay enforced by _assert_pair_integrity"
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


TargetProjectionBasis = Literal[
    # A firm count: the policy factor times a structural enumeration that
    # is already known (a composition grid, a unique phase, a frozen mode
    # set). Nothing about generation can make it larger or smaller.
    "exact",
    # An upper bound: every planned realization is still put through a hard
    # validity gate (segregation chemistry, Volmer pair compatibility), so
    # generation may yield fewer.
    "upper_bound",
    # A baseline built from the local site classes v1 happened to realize.
    # It is NOT a mathematical upper bound: a parent layout that has not
    # been generated yet may expose site classes absent from the v1 parent,
    # which would push the eventual count above this number, while the
    # "no fabricated symmetry equivalents" rule may push it below.
    "v1_known_class_baseline",
]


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

    # Capability accounting. `current_code_ceiling` is how much of
    # `v2_target` the CURRENT generators could actually materialize, so the
    # deficit splits into a part that is reachable today (config or
    # existing generator behaviour) and a part that genuinely waits on a
    # capability that does not exist yet. Only the latter is ever reported
    # as blocked: a stratum that needs new code for ONE factor of its
    # target does not make the whole target unbuildable.
    current_code_ceiling: int
    deficit_reachable_with_current_code: int
    deficit_blocked_on_new_generator_capability: int

    rationale: str
    capability_id: str
    target_fully_reachable_with_current_code: bool
    requires_new_generator_capability: bool
    capability_gap: str = ""
    target_projection_basis: TargetProjectionBasis = "exact"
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
    current_code_ceiling: int | None = None,
    lattice_or_phase: str = "none",
    facet: str = "none",
    x_Mo: float | None = None,
    state: str = "none",
    deposited_film_candidate: bool = False,
    reference_only: bool = False,
    target_projection_basis: TargetProjectionBasis = "exact",
    notes: str = "",
) -> PlanStratum:
    usable = sum(1 for m in members if m.state == "success")
    cap = capability(capability_id)
    if current_code_ceiling is None:
        if not cap.supported_now:
            raise ValueError(
                f"{stratum}: capability {capability_id!r} does not exist yet, "
                "so this stratum must state how much of its target the "
                "current generators can still materialize "
                "(current_code_ceiling); assuming zero would over-report "
                "blocked work"
            )
        ceiling = target
    else:
        ceiling = max(0, min(current_code_ceiling, target))
    deficit = max(0, target - usable)
    reachable = min(deficit, max(0, ceiling - usable))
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
        deficit=deficit,
        surplus=max(0, usable - target),
        projected_v2=max(target, usable),
        current_code_ceiling=ceiling,
        deficit_reachable_with_current_code=reachable,
        deficit_blocked_on_new_generator_capability=deficit - reachable,
        rationale=rationale,
        capability_id=capability_id,
        target_fully_reachable_with_current_code=ceiling >= target,
        requires_new_generator_capability=ceiling < target,
        capability_gap=cap.gap if ceiling < target else "",
        target_projection_basis=target_projection_basis,
        notes=notes,
    )


def _facet(lattice: str, miller: list[int]) -> str:
    return f"{lattice}({''.join(str(i) for i in miller)})"


ParentLayoutBasis = Literal["disordered", "ordered", "pure"]


def _parent_layout_multiplicity(
    members: list[HypothesisCoverage], policy_layouts: int
) -> tuple[int, ParentLayoutBasis]:
    """How many INDEPENDENT parent layouts this stratum can physically have.

    Parent replication only means anything where the parent surface has
    substitutional freedom. A crystallographically unique ordered
    termination, or a pure-element slab, has exactly one layout, so a
    second "independent" copy of it would be an exact duplicate rather
    than coverage and the policy factor is deliberately not applied there.
    Where v1 already realized more distinct parents than the policy asks
    for, the realized count wins so the plan never asks for a regression.
    """
    if not members:
        return policy_layouts, "disordered"
    realized = len({(m.parent_structure_id, m.replicate) for m in members})
    if members[0].lattice_family == "ordered":
        return max(1, realized), "ordered"
    x = members[0].x_Mo
    if x is not None and canonical_x(x) in {canonical_x(0.0), canonical_x(1.0)}:
        return 1, "pure"
    return max(policy_layouts, realized), "disordered"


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
                    # The frozen modes now apply to every SQS parent listed
                    # in distortions.parent_sqs_replicate_indices, so the
                    # whole target is reachable with the current code.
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
                # A blocked v1 realization is a fact about ONE parent
                # layout -- the single relaxed production parent offered no
                # suitable Ni/Mo swap pair -- not about the
                # composition/state, which the frozen segregation support
                # still allows. It is counted as 0 usable, its deficit
                # stands, and the target is left alone. Zeroing the whole
                # stratum here would extrapolate one layout's failure into
                # a global impossibility claim the evidence does not carry.
                blocked_v1 = bool(members) and all(
                    m.state == "blocked" for m in members
                )
                rows.append(
                    _stratum(
                        category="segregation",
                        stratum=f"segregation/{facet}/x{x:.4f}/{state}",
                        members=members,
                        target=target.parent_layouts_per_stratum,
                        # disordered_*.segregation_parent_replicate_indices
                        # selects as many clean parent layouts as the
                        # policy asks for and the generator attempts every
                        # configured segregation state on each of them, so
                        # the whole parent-layout target is reachable with
                        # the current code. It stays an UPPER bound:
                        # an individual realization may still be rejected
                        # by the unchanged per-parent chemical-validity
                        # gate. That is a validity outcome, not a missing
                        # generator capability.
                        rationale=target.rationale,
                        capability_id="surface_segregation_parent_layouts",
                        lattice_or_phase=lattice,
                        facet=facet,
                        x_Mo=x,
                        state=state,
                        deposited_film_candidate=context.is_deposited(x),
                        reference_only=context.is_reference_only(x),
                        target_projection_basis="upper_bound",
                        notes=(
                            (
                                "v1 materialization was BLOCKED: no suitable "
                                "Ni/Mo swap pair existed on THAT relaxed "
                                "production parent layout. That is a "
                                "parent-layout fact, not a global "
                                "impossibility: the frozen segregation "
                                "composition support still allows this "
                                "composition/state, so the reviewed target "
                                "stands, the blocked realization counts as 0 "
                                "usable and the deficit remains. "
                                if blocked_v1
                                else ""
                            )
                            + "upper bound: every planned parent layout is put "
                            "through the SAME unchanged per-parent "
                            "chemical-validity gate and may itself be "
                            "rejected; no unchanged structure is ever emitted "
                            "under a segregation label to reach the count"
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
                    # stepped.replicates now drives an independent-layout
                    # loop, so the whole target is reachable with the
                    # current code.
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

    The target is a KNOWN-SITE-CLASS PLANNING PROJECTION, deliberately not
    called an upper bound: it is built from the local site classes the v1
    parent happened to expose, and an independent parent layout that has
    not been generated yet may expose classes that parent did not have, so
    the eventual count can come out ABOVE this number as well as below it.
    The planner still needs one deterministic pre-generation figure; this
    is it, with its epistemic status recorded on every row.
    """
    target = context.policy.targets.catalytic_adsorption
    volmer_subtypes = {"volmer_initial", "volmer_final"}
    adsorbates = [
        h
        for h in context.surface
        if h.family == "adsorbate_state" and h.subtype not in volmer_subtypes
    ]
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
        classes = {m.site_class for m in members if m.site_class}
        n_classes = len(classes) or len(members)
        layouts, layout_basis = _parent_layout_multiplicity(
            members, target.parent_layouts_per_stratum
        )
        rows.append(
            _stratum(
                category="adsorbates",
                lattice_or_phase=members[0].lattice_family,
                stratum=f"adsorbate/{facet}/x{_fmt(x)}/{parent_state}/{adsorbate}",
                members=members,
                target=(n_classes * layouts * target.representatives_per_site_class),
                # Both factors are reachable today: the parent layout
                # through surface_adsorption_parent_layouts, the per-class
                # representative through surface_site_class_representatives.
                # No ceiling override, so the ceiling is the target.
                rationale=target.rationale,
                capability_id="surface_site_class_representatives",
                facet=facet,
                x_Mo=x,
                state=f"{parent_state}/{adsorbate}",
                deposited_film_candidate=context.is_deposited(x),
                reference_only=context.is_reference_only(x),
                target_projection_basis="v1_known_class_baseline",
                notes=(
                    f"v1-known-class baseline: {n_classes} local site "
                    f"class(es) realized on the v1 parent x {layouts} parent "
                    f"layout(s) ({layout_basis}) x "
                    f"{target.representatives_per_site_class} representatives "
                    "per class. NOT a mathematical upper bound: a newly "
                    "generated parent layout may expose valid local site "
                    "classes absent from the v1 parent, which would raise the "
                    "eventual count; equally, where only one distinct "
                    "representative of a class exists no symmetry-equivalent "
                    "duplicate is fabricated to reach the count. The "
                    "Both factors are reachable with the current "
                    "generators, but reachable is not guaranteed: a class "
                    "that physically offers one distinct representative "
                    "yields one"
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
        # "Independent parent realizations" only exist where the parent
        # has substitutional freedom. A unique ordered termination or a
        # pure-element slab has exactly one, and a second copy of it would
        # be a duplicate, not an independent realization.
        realizations, realization_basis = _parent_layout_multiplicity(
            members, target.parent_realizations_per_condition
        )
        rows.append(
            _stratum(
                category="oxygen_covered",
                lattice_or_phase=members[0].lattice_family,
                stratum=f"oxygen/{facet}/x{_fmt(x)}/{parent_state}/{subtype}",
                members=members,
                target=len(members) * realizations,
                rationale=target.rationale,
                capability_id="surface_oxygen_parent_realizations",
                facet=facet,
                x_Mo=x,
                state=f"{parent_state}/{subtype}",
                deposited_film_candidate=context.is_deposited(x),
                reference_only=context.is_reference_only(x),
                notes=(
                    f"{len(members)} v1 coverage condition(s) x "
                    f"{realizations} independent parent realization(s) "
                    f"({realization_basis})"
                ),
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
                # The packing axis exists in the generator
                # (explicit_water.packings_per_parent_state), so the whole
                # target is reachable; no ceiling override.
                rationale=target.rationale,
                capability_id="surface_explicit_water_seeds",
                facet=facet,
                x_Mo=x,
                state=f"{parent_state}/{subtype}",
                deposited_film_candidate=context.is_deposited(x),
                target_projection_basis="upper_bound",
                notes=(
                    "explicit-water PRECURSOR hypotheses; not a claim of an "
                    "equilibrated electrolyte structure. An upper bound: a "
                    "requested packing that cannot be placed without "
                    "overlaps under the unchanged density / thickness / "
                    "minimum-distance policy is recorded as a packing "
                    "failure rather than shipped"
                ),
            )
        )
    return rows


def _volmer_strata(context: _Context) -> list[PlanStratum]:
    target = context.policy.targets.volmer_endpoints
    ads_target = context.policy.targets.catalytic_adsorption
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
        # Volmer endpoints live on the catalytic parent surfaces, so the
        # parent-layout factor is the catalytic one. It is applied only
        # where parent replication is physically meaningful: a unique
        # ordered termination and a pure-element slab keep one layout, and
        # are never multiplied into fake independent parents.
        layouts, layout_basis = _parent_layout_multiplicity(
            members, ads_target.parent_layouts_per_stratum
        )
        rows.append(
            _stratum(
                category="volmer_endpoints",
                lattice_or_phase=members[0].lattice_family,
                stratum=f"volmer/{facet}/x{_fmt(x)}/{parent_state}",
                members=members,
                target=layouts * target.pairs_per_parent * target.endpoints_per_pair,
                # Both factors are reachable today: the parent layout
                # through surface_adsorption_parent_layouts, the second
                # distinct pair through surface_volmer_pairs_per_parent.
                # It stays an upper bound (see `target_projection_basis`):
                # a parent that offers one valid pair yields one.
                rationale=target.rationale,
                capability_id="surface_volmer_pairs_per_parent",
                facet=facet,
                x_Mo=x,
                state=f"{parent_state}/dry_volmer",
                deposited_film_candidate=context.is_deposited(x),
                reference_only=context.is_reference_only(x),
                target_projection_basis="upper_bound",
                notes=(
                    f"{layouts} parent layout(s) ({layout_basis}) x "
                    f"{target.pairs_per_parent} distinct site-pairs per parent "
                    f"WHEN AVAILABLE x {target.endpoints_per_pair} endpoints "
                    "per pair; an upper bound, since generation may yield "
                    "fewer distinct valid pairs. A pair is only usable when "
                    "BOTH endpoints relax successfully; same-composition, "
                    "same-cell, same-fixed-atoms and atom-ordering "
                    "compatibility remain hard requirements"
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
                "deficit_reachable_with_current_code": 0,
                "deficit_blocked_on_new_generator_capability": 0,
                "current_code_ceiling": 0,
                "projected_v2": 0,
                "n_strata": 0,
                "n_strata_needing_new_generator": 0,
            },
        )
        bucket["n_source"] += row.n_source
        bucket["n_usable"] += row.n_usable
        bucket["v2_target"] += row.v2_target
        bucket["deficit"] += row.deficit
        bucket["deficit_reachable_with_current_code"] += (
            row.deficit_reachable_with_current_code
        )
        bucket["deficit_blocked_on_new_generator_capability"] += (
            row.deficit_blocked_on_new_generator_capability
        )
        bucket["current_code_ceiling"] += row.current_code_ceiling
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
                "deficit_reachable_with_current_code": 0,
                "deficit_blocked_on_new_generator_capability": 0,
                "projected_v2": 0,
            },
        )
        for field in (
            "n_source",
            "n_usable",
            "v2_target",
            "deficit",
            "deficit_reachable_with_current_code",
            "deficit_blocked_on_new_generator_capability",
            "projected_v2",
        ):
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
        # The SUM OF THE TRUE BLOCKED REMAINDERS, not the total deficit of
        # every stratum that happens to need new code for part of its
        # target: a stratum whose parent-layout factor is reachable today
        # contributes only its unsupported remainder here.
        "projected_v2_deficit_reachable_with_current_code": sum(
            row.deficit_reachable_with_current_code for row in strata
        ),
        "projected_v2_blocked_on_new_generator_capability": sum(
            row.deficit_blocked_on_new_generator_capability for row in strata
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
        "| deficit reachable now | deficit blocked on new code "
        "| projected v2 | strata not fully reachable now |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for category, bucket in totals["by_category"].items():
        lines.append(
            f"| {category} | {CATEGORY_GROUPS[category]} | {bucket['n_source']} "
            f"| {bucket['n_usable']} | {bucket['v2_target']} "
            f"| {bucket['deficit']} "
            f"| {bucket['deficit_reachable_with_current_code']} "
            f"| {bucket['deficit_blocked_on_new_generator_capability']} "
            f"| {bucket['projected_v2']} "
            f"| {bucket['n_strata_needing_new_generator']} |"
        )
    lines += [
        "",
        "| major group | v1 source | v1 usable | v2 target | deficit "
        "| deficit reachable now | deficit blocked on new code | projected v2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, bucket in totals["by_major_group"].items():
        lines.append(
            f"| {group} | {bucket['n_source']} | {bucket['n_usable']} "
            f"| {bucket['v2_target']} | {bucket['deficit']} "
            f"| {bucket['deficit_reachable_with_current_code']} "
            f"| {bucket['deficit_blocked_on_new_generator_capability']} "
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
        f"Of the {structural['v2_deficit']} deficit, "
        f"{totals['projected_v2_deficit_reachable_with_current_code']} is "
        "reachable with the current generators (config or existing generator "
        "behaviour) and "
        f"{totals['projected_v2_blocked_on_new_generator_capability']} "
        "genuinely cannot be generated until a new generator capability "
        "exists. That second figure is the sum of the per-stratum blocked "
        "REMAINDERS, not the whole deficit of every stratum that needs new "
        "code for part of its target.",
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
        "## Strata with work blocked on a generator that does not exist yet",
        "",
        "Only the blocked REMAINDER is listed as blocked: where part of a "
        "target is reachable with the current generators, that part appears "
        "under `reachable now`.",
        "",
        "| stratum | v1 usable | v2 target | current-code ceiling "
        "| reachable now | blocked | capability |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    blocked = [
        row
        for row in plan.strata
        if row.deficit_blocked_on_new_generator_capability > 0
    ]
    for row in blocked:
        lines.append(
            f"| {row.stratum} | {row.n_usable} | {row.v2_target} "
            f"| {row.current_code_ceiling} "
            f"| {row.deficit_reachable_with_current_code} "
            f"| {row.deficit_blocked_on_new_generator_capability} "
            f"| `{row.capability_id}` |"
        )
    if not blocked:
        lines.append("| _(none)_ | | | | | | |")
    lines += [
        "",
        "## How to read a target",
        "",
        "`target_projection_basis` records what kind of number a target is:",
        "",
        "- `exact` -- a firm count: a policy factor times an enumeration "
        "that is already known.",
        "- `upper_bound` -- generation may yield fewer, because each "
        "realization still has to pass a hard validity gate (segregation "
        "swap chemistry, Volmer pair compatibility).",
        "- `v1_known_class_baseline` -- built from the local site classes "
        "the v1 parent exposed. This is NOT a mathematical upper bound: an "
        "independent parent layout that has not been generated yet may "
        "expose additional valid local site classes, so the eventual count "
        "can exceed it. It is a deterministic pre-generation projection, "
        "and nothing more.",
        "",
        "Per-stratum rationales, denominators and notes are in "
        f"`{PLAN_STRATA_CSV}` and `{PLAN_JSON_FILENAME}` alongside this file.",
        "",
    ]
    return "\n".join(lines)
