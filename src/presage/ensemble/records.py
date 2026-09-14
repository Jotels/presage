"""Typed records for the PRESAGE bulk Ni-Mo structure ensemble (PR3).

Three tables are produced by the bulk generator:

* `CompositionHypothesis` -- the global SUPPORT over plausible deposited
  Mo atomic fractions, plus elemental reference endpoints. These are
  support points, NOT probabilities and NOT claims about the actual films.
* `ExperimentCompositionSupport` -- the (deliberately uniform) link from
  every curated CatBot experiment to every deposited-film candidate
  composition. No recipe-conditioned weighting happens in PR3.
* `BulkStructureRecord` -- one row per generated bulk structure, whose
  `structure_id` is the PR2 `PortableStructure` exact-representation ID.

`GenerationIssue` records anything that could not be generated or that
failed validation; failures are never silently discarded.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

GENERATION_SCHEMA_VERSION = 1

# --- Composition support ---------------------------------------------------

SupportTier = Literal["primary", "extended", "elemental_reference"]
"""`primary` (x_Mo 0.00-0.35) and `extended` (0.40-0.50) are deposited-film
candidate tiers. `elemental_reference` marks a pure-element endpoint used
for later energy references, not a deposited-film hypothesis."""

WeightingStatus = Literal["unweighted"]
"""PR3 deliberately supports only `unweighted`. Recipe-conditioned
weights P(structure | composition, recipe) are explicitly out of scope."""

# --- Structures ------------------------------------------------------------

BulkFamily = Literal[
    "elemental_reference",
    "sqs",
    "ordered",
    "distorted",
    "melt_quench_precursor",
]

LatticeFamily = Literal["fcc", "bcc"]

IssueSeverity = Literal["error", "warning", "info"]


class CompositionHypothesis(BaseModel):
    """One point of the global composition support.

    Carries NO probability: PRESAGE has no measured deposited solid
    composition for any CatBot experiment, so PR3 asserts only which Mo
    atomic fractions are plausible enough to build structures for.
    """

    model_config = ConfigDict(extra="forbid")

    composition_hypothesis_id: str
    schema_version: int = GENERATION_SCHEMA_VERSION
    x_Mo: float
    x_Ni: float
    support_tier: SupportTier
    is_deposit_candidate: bool
    is_elemental_reference: bool
    rationale: str


class ExperimentCompositionSupport(BaseModel):
    """Link between a curated experiment and a deposited-film candidate
    composition. Uniform across all experiments by construction."""

    model_config = ConfigDict(extra="forbid")

    presage_experiment_id: str
    composition_hypothesis_id: str
    x_Mo: float
    support_tier: SupportTier
    weighting_status: WeightingStatus = "unweighted"
    rationale: str


class BulkStructureRecord(BaseModel):
    """One generated bulk structure hypothesis.

    `structure_id` is the PR2 `PortableStructure` exact-representation ID;
    PR3 introduces no competing structure serialization.
    """

    model_config = ConfigDict(extra="forbid")

    # --- Identity ---
    structure_id: str
    composition_hypothesis_id: str
    family: BulkFamily
    subtype: str
    parent_structure_id: str | None = None
    generator_schema_version: int = GENERATION_SCHEMA_VERSION

    # --- Composition ---
    target_x_Mo: float
    realized_x_Mo: float
    n_Ni: int
    n_Mo: int
    n_atoms: int
    formula: str

    # --- Generation provenance ---
    generator_name: str
    generator_version: str
    seed: int | None = None
    config_json: str
    source_metadata_json: str | None = None
    created_at: datetime

    # --- Structure summary ---
    cell_volume_A3: float
    volume_per_atom_A3: float
    min_periodic_pair_distance_A: float
    pbc_all_periodic: bool
    has_constraints: bool

    # --- Files ---
    structure_json_relative_path: str
    extxyz_relative_path: str
    structure_json_sha256: str
    extxyz_sha256: str

    # --- SQS-specific ---
    lattice_family: LatticeFamily | None = None
    starting_lattice_constant_A: float | None = None
    sqs_pair_cutoff_A: float | None = None
    sqs_triplet_cutoff_A: float | None = None
    sqs_n_steps: int | None = None
    sqs_replicate: int | None = None
    sqs_cluster_vector_json: str | None = None
    sqs_cluster_vector_length: int | None = None
    sqs_generation_seconds: float | None = None
    icet_version: str | None = None

    # --- Ordered-phase-specific ---
    ordered_phase_name: str | None = None
    aflow_label: str | None = None
    strukturbericht: str | None = None
    space_group_number: int | None = None
    space_group_symbol: str | None = None
    prototype_source: str | None = None
    pymatgen_version: str | None = None
    pymatgen_core_version: str | None = None
    species_substitution_json: str | None = None
    prototype_volume_rescaled: bool | None = None

    # --- Melt-quench-precursor-specific ---
    packing_min_distance_A: float | None = None
    precursor_volume_scale: float | None = None
    precursor_replicate: int | None = None
    packing_restarts_used: int | None = None


class GenerationIssue(BaseModel):
    """A machine-readable generation/validation issue. Structures that fail
    validation are recorded here and excluded, never silently dropped."""

    model_config = ConfigDict(extra="forbid")

    issue_code: str
    severity: IssueSeverity
    message: str
    family: str | None = None
    subtype: str | None = None
    x_Mo: float | None = None
    structure_id: str | None = None
    details_json: str | None = None
