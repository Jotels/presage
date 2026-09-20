"""Deterministic production-campaign workflow node identity (PR5).

THE CENTRAL DISTINCTION OF PR5:

    workflow node ID   !=   CalculationSpec calculation ID

A `CalculationSpec` (PR2) identifies a calculation whose INPUT STRUCTURE
already exists: its `calculation_id` hashes `structure_id` among other
things, so it cannot be formed before that structure exists.

A production campaign is a DAG in which most downstream input structures do
not exist yet:

    relaxed OMat bulk
      -> production slab materialization
      -> OC25 dry slab relaxation
      -> production adsorbate materialization
      -> OC25 adsorbate relaxation

The slab's structure ID is unknowable until the bulk relaxation has
actually run on a GPU. PRESAGE therefore refuses to pretend otherwise. A
`WorkflowNodeSpec` identifies the scientific INTENT -- "relax the OC25
mo_rich_top fcc(111) x_Mo=0.20 replicate 0 slab that comes out of this
specific upstream chain" -- and is computable before HPC. Once the node's
real input structure exists, a perfectly ordinary PR2 `CalculationSpec` is
formed and its `calculation_id` is recorded in `resolved_calculation_id`.

PR2's `CalculationSpec` is not modified, extended, or reinterpreted by any
of this: existing calculation IDs stay bit-for-bit stable.

WHAT A NODE ID IS MADE OF (and what it is emphatically not):

    IN   campaign schema version, semantic hypothesis key, stage, node
         kind, workflow kind, sorted upstream node IDs, workflow
         parameters, UMA checkpoint and task, materialization recipe

    OUT  filesystem location, output root, hostname, Slurm job/array ID,
         partition, account, QoS, GPU model, device index, walltime,
         bundle size, telemetry settings, timestamps, campaign name

Cluster scheduling is execution provenance, not scientific identity. The
campaign audit re-derives every node ID from the `IN` list alone, so an
execution detail leaking into identity is a test failure and an audit
failure, not a silent drift.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

CAMPAIGN_SCHEMA_VERSION = 1

# Execution stages. Downstream stages genuinely depend on upstream RESULTS,
# which is why the campaign is rendered as staged Slurm submissions rather
# than one enormous array with fabricated dependencies.
Stage = Literal[
    "A",  # crystalline bulk OMat single points + relaxations, melt pre-relax
    "B",  # melt/quench MD, post-relax, bulk reference resolution
    "C",  # production root-surface materialization + OC25 root relaxation
    "D",  # dry derived (segregation, vacancy) materialization + relaxation
    "E",  # adsorbate / oxygen / explicit-water materialization + relaxation
    "F",  # descriptor extraction
    "G",  # gated dry-Volmer NEB
]

NodeKind = Literal[
    # --- Stage A ---
    # v3 ordering landscape: an SQS cell generated at materialization time
    # for a composition the frozen PR3 ensemble does not contain. Its bulk
    # single point / relaxation are then DYNAMIC nodes, like every surface.
    "bulk_sqs_materialize",
    # v3 metastability arm: one frozen v2 distortion mode applied to a v3 SQS
    # cell that does not exist until its parent is materialized.
    "bulk_distort_materialize",
    "bulk_initial_single_point",
    "bulk_relax",
    "melt_pre_relax",
    # --- Stage B ---
    "melt_quench_md",
    "melt_post_relax",
    "production_lattice_resolve",
    "oc25_bulk_reference_single_point",
    # --- Stage C ---
    "surface_root_materialize",
    "surface_root_relax",
    # --- Stage D ---
    "surface_derived_materialize",
    # v3 ordering landscape: OC25 single point on the UNRELAXED derived
    # structure, the sibling of its positions-only relaxation, so an imposed
    # vs relaxed ordering-energy difference is a same-cell same-task pair.
    "surface_derived_single_point",
    "surface_derived_relax",
    # --- Stage E ---
    "interface_materialize",
    "interface_relax",
    # --- Stage F ---
    "descriptor_extract",
    # --- Stage G ---
    "neb",
]

# Coarse execution shape, used for resource classing and bundling. Purely a
# scheduling concept -- it is part of node identity only because it says
# what kind of physics is run, never how it is scheduled.
WorkflowKind = Literal[
    "single_point",
    "relaxation",
    "melt_quench_md",
    "neb",
    "materialize",
    "descriptor",
]

# Explicit, non-overlapping node states. Scientific non-convergence,
# execution exceptions, missing upstream results and invalid
# materialization are deliberately NOT collapsed into one "error".
NodeState = Literal[
    "planned",  # in the static plan, upstream not started
    "waiting",  # upstream exists but has not succeeded yet
    "materialized",  # production input structure now exists
    "running",  # claimed by a worker
    "success",  # completed and scientifically valid
    "not_converged",  # ran to completion, did not reach fmax
    "failed",  # execution raised
    "blocked",  # cannot be materialized/run for a scientific reason
]

_RELAX_KINDS: frozenset[str] = frozenset(
    {"bulk_relax", "melt_pre_relax", "melt_post_relax"}
)

# Node kinds whose input structure is a PR3/PR4 artifact that already
# exists on disk, so a PR2 CalculationSpec can be formed at plan time.
STATICALLY_RESOLVABLE_KINDS: frozenset[str] = frozenset(
    {"bulk_initial_single_point", "bulk_relax", "melt_pre_relax"}
)


def canonical_json(payload: Any) -> str:
    """Stable JSON used for every campaign-level hash."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def derive_node_id(
    *,
    hypothesis_key: str,
    stage: str,
    node_kind: str,
    workflow_kind: str,
    upstream_node_ids: list[str],
    workflow_params: dict[str, Any],
    checkpoint: str | None,
    task_name: str | None,
    materialization_recipe: dict[str, Any] | None,
    campaign_schema_version: int = CAMPAIGN_SCHEMA_VERSION,
) -> str:
    """SHA256 node identity over scientific/workflow inputs only.

    Never uses Python's salted `hash()`. Upstream IDs are sorted so the
    order a planner happens to append dependencies in cannot change
    identity; dependency order is expressed by the DAG, not by a list
    ordering.
    """
    payload = {
        "campaign_schema_version": campaign_schema_version,
        "hypothesis_key": hypothesis_key,
        "stage": stage,
        "node_kind": node_kind,
        "workflow_kind": workflow_kind,
        "upstream_node_ids": sorted(upstream_node_ids),
        "workflow_params": workflow_params,
        "checkpoint": checkpoint,
        "task_name": task_name,
        "materialization_recipe": materialization_recipe,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class WorkflowNodeSpec(BaseModel):
    """One node of the production campaign DAG.

    Self-validating like PR2's `PortableStructure`: constructing a node
    with a `node_id` that does not match its own canonical identity raises
    immediately, so a tampered plan row cannot silently masquerade as a
    valid node.
    """

    model_config = ConfigDict(extra="forbid")

    # --- Identity (hashed) ---
    campaign_schema_version: int = CAMPAIGN_SCHEMA_VERSION
    node_id: str
    hypothesis_key: str
    stage: Stage
    node_kind: NodeKind
    workflow_kind: WorkflowKind
    upstream_node_ids: list[str] = []
    workflow_params_json: str = "{}"
    materialization_recipe_json: str | None = None
    checkpoint: str | None = None
    task_name: str | None = None

    # --- Dynamic resolution (NOT hashed) ---
    # Null until the node's real input structure exists. A PR4 preview
    # structure ID is NEVER written here: preview geometry is provenance.
    resolved_structure_id: str | None = None
    resolved_calculation_id: str | None = None
    input_structure_known_at_plan_time: bool = False

    # --- Provenance (NOT hashed) ---
    source_bulk_structure_id: str | None = None
    preview_surface_structure_id: str | None = None
    preview_geometry_source: bool = False
    family: str | None = None
    subtype: str | None = None
    facet_label: str | None = None
    nominal_x_Mo: float | None = None
    reaction_pair_id: str | None = None
    reaction_role: str | None = None

    # --- Planning metadata (NOT hashed) ---
    # Scheduling hints only. Changing a resource class or an atom estimate
    # must never change `node_id`; the audit enforces this.
    resource_class: str | None = None
    estimated_atoms: int | None = None
    estimated_force_evaluations: int | None = None
    initial_state: NodeState = "planned"
    notes: str | None = None

    @model_validator(mode="after")
    def _check_self_consistent_identity(self) -> WorkflowNodeSpec:
        expected = derive_node_id(
            hypothesis_key=self.hypothesis_key,
            stage=self.stage,
            node_kind=self.node_kind,
            workflow_kind=self.workflow_kind,
            upstream_node_ids=self.upstream_node_ids,
            workflow_params=json.loads(self.workflow_params_json),
            checkpoint=self.checkpoint,
            task_name=self.task_name,
            materialization_recipe=(
                json.loads(self.materialization_recipe_json)
                if self.materialization_recipe_json is not None
                else None
            ),
            campaign_schema_version=self.campaign_schema_version,
        )
        if expected != self.node_id:
            raise ValueError(
                f"WorkflowNodeSpec.node_id {self.node_id!r} does not match the "
                f"identity recomputed from its own scientific content "
                f"({expected!r}). A node ID is never assigned by hand."
            )
        return self

    @property
    def workflow_params(self) -> dict[str, Any]:
        parsed: dict[str, Any] = json.loads(self.workflow_params_json)
        return parsed

    @property
    def materialization_recipe(self) -> dict[str, Any] | None:
        if self.materialization_recipe_json is None:
            return None
        parsed: dict[str, Any] = json.loads(self.materialization_recipe_json)
        return parsed

    @property
    def is_gpu_workflow(self) -> bool:
        return self.workflow_kind in (
            "single_point",
            "relaxation",
            "melt_quench_md",
            "neb",
        )


def build_node(
    *,
    hypothesis_key: str,
    stage: Stage,
    node_kind: NodeKind,
    workflow_kind: WorkflowKind,
    upstream_node_ids: list[str] | None = None,
    workflow_params: dict[str, Any] | None = None,
    materialization_recipe: dict[str, Any] | None = None,
    checkpoint: str | None = None,
    task_name: str | None = None,
    **provenance: Any,
) -> WorkflowNodeSpec:
    """Construct a node with its identity derived, never hand-assigned."""
    upstream = sorted(upstream_node_ids or [])
    params = workflow_params or {}
    node_id = derive_node_id(
        hypothesis_key=hypothesis_key,
        stage=stage,
        node_kind=node_kind,
        workflow_kind=workflow_kind,
        upstream_node_ids=upstream,
        workflow_params=params,
        checkpoint=checkpoint,
        task_name=task_name,
        materialization_recipe=materialization_recipe,
    )
    return WorkflowNodeSpec(
        node_id=node_id,
        hypothesis_key=hypothesis_key,
        stage=stage,
        node_kind=node_kind,
        workflow_kind=workflow_kind,
        upstream_node_ids=upstream,
        workflow_params_json=canonical_json(params),
        materialization_recipe_json=(
            canonical_json(materialization_recipe)
            if materialization_recipe is not None
            else None
        ),
        checkpoint=checkpoint,
        task_name=task_name,
        **provenance,
    )


class NodeDependency(BaseModel):
    """One DAG edge, serialized to `dependencies.csv`."""

    model_config = ConfigDict(extra="forbid")

    node_id: str
    upstream_node_id: str
    stage: Stage
    upstream_stage: Stage
    node_kind: NodeKind
    upstream_node_kind: NodeKind


class CampaignGenerationIssue(BaseModel):
    """A machine-readable planning issue."""

    model_config = ConfigDict(extra="forbid")

    issue_code: str
    severity: Literal["error", "warning", "info"]
    message: str
    stage: str | None = None
    node_kind: str | None = None
    hypothesis_key: str | None = None
    node_id: str | None = None
    details_json: str | None = None
