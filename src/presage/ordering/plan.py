"""The v3 ordering-landscape DAG planner.

Extends the production-campaign machinery rather than replacing it: every
node is a `WorkflowNodeSpec` built through `build_node`, accumulated by the
same `PlanBuilder` production_v2 used, classed by the same resource rules
and charged by the same force-evaluation model. What is new is the
hypothesis GENERATION -- ordering swaps, double swaps, HER probes on
ordering states, environment-conditioned states, vacancy-mediated
migration -- and the exact accounting around it.

STAGES (the existing letters, so waves/Slurm rendering carry over):

    A  new SQS cells (materialize) + OMat SP/relax; reused PR3 bulk nodes
    B  production lattice resolution, OC25 bulk reference proxies
    C  root parent materialization + OC25 relaxation
    D  single/double swaps (materialize, SP on unrelaxed, relaxation) and
       migration endpoints
    E  dry Volmer on ordering states, oxygen, explicit water, solvated Volmer
    F  descriptor extraction (CPU)
    G  vacancy-mediated migration NEB

FAILURE ISOLATION FOR A LATER ONE-SHOT LAUNCHER. Every node lists exactly
its own prerequisites, so a later orchestrator can submit stage bundles
with `afterany` and let each node mark itself BLOCKED when its own
upstream failed while unrelated branches continue. Nothing in this DAG
requires a single global `afterok` chain.

This module reads no outcome, no label, no result energy and no descriptor
association. Its inputs are the v3 config, the three inherited frozen
configs, the v2 PLAN tables, the v2 bulk TABLE and the PR3 ordered-parent
structure files -- all through the recording `InputLedger`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from presage.campaign import keys as campaign_keys
from presage.campaign.config import ProductionCampaignConfig
from presage.campaign.nodes import WorkflowNodeSpec, build_node
from presage.campaign.plan import CampaignPlan, PlanBuilder, relax_params, spec_for
from presage.ensemble.composition import canonical_x
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.surface import adsorbates as ads
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.layers import surface_area_A2
from presage.ensemble.surface.water import water_count_for
from presage.ordering import keys
from presage.ordering.caps import CapReport, enforce_caps
from presage.ordering.config import OrderingLandscapeConfig
from presage.ordering.contract import V3_DESCRIPTOR_CONTRACT_VERSION, v3_descriptors
from presage.ordering.doubles import (
    DoubleSwap,
    build_double_swaps,
    component_events,
)
from presage.ordering.inputs import InputLedger
from presage.ordering.migration import (
    MigrationConstructionError,
    MigrationEvent,
    build_migration_endpoints,
    select_migration_event,
)
from presage.ordering.parents import PreviewParent, build_all_parents
from presage.ordering.probes import (
    OrderingState,
    parent_state,
    plan_volmer_pairs,
    select_ordering_states,
    volmer_pair_payload,
)
from presage.ordering.reuse import (
    ReuseReport,
    V2Reference,
    classify_reuse,
    load_v2_reference,
)
from presage.ordering.swaps import (
    SWAP_CLASS_DEFINITIONS,
    ClassEnumeration,
    SwapEvent,
    enumerate_parent_classes,
)

# Scientific-purpose taxonomy used for every count in the plan summary.
PURPOSES: tuple[str, ...] = (
    "bulk_lattice_reference",
    "bulk_metastability",
    "oc25_bulk_reference",
    "parent_surface",
    "single_swap_landscape",
    "double_swap_component",
    "double_swap_cooperativity",
    "dry_volmer_probe",
    "environment_oxygen",
    "environment_water",
    "solvated_volmer",
    "rumpling_energy_reference",
    "migration_endpoint",
    "migration_neb",
    "oxygen_conditioned_migration_endpoint",
    "oxygen_conditioned_migration_neb",
    "descriptor_extraction",
)


@dataclass
class HypothesisRecord:
    """One scientific hypothesis (a structure the campaign wants an energy
    for), independent of how many nodes realize it."""

    hypothesis_key: str
    tier: str
    purpose: str
    family: str
    parent_key: str | None
    facet_label: str | None
    lattice: str | None
    x_Mo: float | None
    layout: int | None
    swap_class: str | None = None
    swap_kind: str | None = None
    representative_index: int | None = None
    grammar: str | None = None
    role: str | None = None
    ordering_state_role: str | None = None
    control_hypothesis_key: str | None = None
    environment: str | None = None
    pair_index: int | None = None
    packing_index: int | None = None
    mechanism: str | None = None
    migrating_species: str | None = None
    distortion_mode: str | None = None
    structural_json: str | None = None
    node_ids_json: str = "[]"


@dataclass
class NodeProvenance:
    node_id: str
    hypothesis_key: str
    tier: str
    purpose: str
    facet_label: str | None
    lattice: str | None
    x_Mo: float | None
    layout: int | None
    swap_class: str | None
    reused_from_v2: bool = False
    similar_not_identical_to_v2: bool = False


@dataclass
class PlanInputs:
    config: OrderingLandscapeConfig
    campaign_config: ProductionCampaignConfig
    surface: SurfaceEnsembleConfig
    bulk: BulkEnsembleConfig
    v2_bulk_table: pd.DataFrame | None
    v2_reference: V2Reference | None
    paths: dict[str, Path]


@dataclass
class OrderingPlan:
    campaign: CampaignPlan
    hypotheses: list[HypothesisRecord]
    provenance: list[NodeProvenance]
    reuse: ReuseReport
    caps: CapReport
    inputs: PlanInputs
    ledger: InputLedger
    omissions: list[dict[str, Any]] = field(default_factory=list)
    parents: list[PreviewParent] = field(default_factory=list)

    @property
    def nodes(self) -> list[WorkflowNodeSpec]:
        return self.campaign.nodes


# --- Input loading ------------------------------------------------------------


def load_plan_inputs(
    config: OrderingLandscapeConfig, *, ledger: InputLedger, base: Path
) -> PlanInputs:
    from presage.campaign.config import load_campaign_config
    from presage.ensemble.config import load_bulk_ensemble_config
    from presage.ensemble.surface.config import load_surface_ensemble_config

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else base / path

    paths = {
        "production_campaign_config": resolve(
            config.inherits.production_campaign_config
        ),
        "surface_ensemble_config": resolve(config.inherits.surface_ensemble_config),
        "bulk_ensemble_config": resolve(config.inherits.bulk_ensemble_config),
        "v2_plan_root": resolve(config.reuse.v2_plan_root),
        "v2_bulk_ensemble_root": resolve(config.reuse.v2_bulk_ensemble_root),
        "ordered_parent_structures_root": resolve(
            config.reuse.ordered_parent_structures_root
        ),
    }
    campaign_config = load_campaign_config(
        ledger.record(paths["production_campaign_config"], "inherited_campaign_config")
    )
    surface = load_surface_ensemble_config(
        ledger.record(paths["surface_ensemble_config"], "inherited_surface_config")
    )
    bulk = load_bulk_ensemble_config(
        ledger.record(paths["bulk_ensemble_config"], "inherited_bulk_config")
    )

    v2_reference: V2Reference | None = None
    v2_plan_manifest = paths["v2_plan_root"] / "campaign_manifest.json"
    if v2_plan_manifest.is_file():
        v2_reference = load_v2_reference(paths["v2_plan_root"], ledger)
    elif config.reuse.require_v2_plan:
        raise FileNotFoundError(
            f"the frozen production_v2 plan was not found at {paths['v2_plan_root']} "
            "and reuse.require_v2_plan is true"
        )

    v2_bulk_table: pd.DataFrame | None = None
    bulk_table_path = paths["v2_bulk_ensemble_root"] / "structures.csv"
    if bulk_table_path.is_file():
        v2_bulk_table = ledger.read_csv(bulk_table_path, "v2_bulk_structures_table")
    elif config.reuse.require_v2_plan:
        raise FileNotFoundError(f"v2 bulk structures table missing: {bulk_table_path}")

    return PlanInputs(
        config=config,
        campaign_config=campaign_config,
        surface=surface,
        bulk=bulk,
        v2_bulk_table=v2_bulk_table,
        v2_reference=v2_reference,
        paths=paths,
    )


# --- Planner -------------------------------------------------------------------


def _x(parent: PreviewParent) -> float:
    """Canonical composition of a disordered parent (never None there)."""
    if parent.spec.x_Mo is None:  # pragma: no cover - ordered parents carry x too
        raise ValueError(f"{parent.spec.label} has no composition")
    return canonical_x(float(parent.spec.x_Mo))


def _stable_id(prefix: str, payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return prefix + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]


class _Planner:
    def __init__(self, inputs: PlanInputs, ledger: InputLedger) -> None:
        self.inputs = inputs
        self.config = inputs.config
        self.campaign_config = inputs.campaign_config
        self.surface = inputs.surface
        self.bulk = inputs.bulk
        self.ledger = ledger
        self.builder = PlanBuilder(self.campaign_config)
        self.hypotheses: dict[str, HypothesisRecord] = {}
        self.provenance: list[NodeProvenance] = []
        self.omissions: list[dict[str, Any]] = []
        # state hypothesis key -> its relaxation node id (root or swap relax)
        self.state_relax: dict[str, str] = {}
        # (facet, x_Mo, layout, mechanism, species) -> the CLEAN migration event
        # an oxygen-conditioned counterpart may be paired to.
        self.clean_migration_events: dict[
            tuple[str, float, int, str, str],
            tuple[PreviewParent, str, MigrationEvent, str],
        ] = {}
        self.uma = self.campaign_config.uma
        self.substitution = (
            self.campaign_config.surface_materialization.substitution_policy
        )

    # -- bookkeeping ---------------------------------------------------------

    def omit(self, code: str, message: str, **details: Any) -> None:
        self.omissions.append({"code": code, "message": message, **details})
        self.builder.issue(code, "warning", message, details=details or None)

    def hypothesis(self, record: HypothesisRecord) -> HypothesisRecord:
        existing = self.hypotheses.get(record.hypothesis_key)
        if existing is not None:
            return existing
        self.hypotheses[record.hypothesis_key] = record
        return record

    def add(
        self,
        node: WorkflowNodeSpec,
        *,
        record: HypothesisRecord,
        purpose: str | None = None,
    ) -> WorkflowNodeSpec:
        added = self.builder.add(node)
        ids = json.loads(record.node_ids_json)
        if added.node_id not in ids:
            ids.append(added.node_id)
            record.node_ids_json = json.dumps(ids)
        self.provenance.append(
            NodeProvenance(
                node_id=added.node_id,
                hypothesis_key=record.hypothesis_key,
                tier=record.tier,
                purpose=purpose or record.purpose,
                facet_label=record.facet_label,
                lattice=record.lattice,
                x_Mo=record.x_Mo,
                layout=record.layout,
                swap_class=record.swap_class,
            )
        )
        return added

    def _parent_record_fields(self, parent: PreviewParent) -> dict[str, Any]:
        return {
            "facet_label": parent.spec.facet_label,
            "lattice": parent.spec.lattice,
            "x_Mo": parent.spec.x_Mo,
            "layout": parent.spec.layout,
        }

    def _provenance(self, parent: PreviewParent, **extra: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "facet_label": parent.spec.facet_label,
            "nominal_x_Mo": parent.spec.x_Mo,
            "estimated_atoms": len(parent.atoms),
        }
        payload.update(extra)
        return payload

    # -- Stage A/B: bulk -------------------------------------------------------

    def plan_bulk(self, parents: list[PreviewParent]) -> dict[Any, str]:
        """Returns a map (lattice, x) -> production_lattice node id and
        ordered parent structure_id -> bulk relax node id."""
        config = self.campaign_config
        task = self.uma.bulk_task
        lattice_cfg = config.production_lattice
        table = self.inputs.v2_bulk_table
        upstream_for: dict[Any, str] = {}

        needed = sorted(
            {
                (p.spec.lattice, canonical_x(float(p.spec.x_Mo)))
                for p in parents
                if p.spec.lattice in ("fcc", "bcc") and p.spec.x_Mo is not None
            }
        )
        for lattice, x in needed:
            key = campaign_keys.production_lattice_key(lattice=lattice, x_Mo=x)
            record = self.hypothesis(
                HypothesisRecord(
                    hypothesis_key=key,
                    tier="bulk",
                    purpose="bulk_lattice_reference",
                    family="production_lattice",
                    parent_key=None,
                    facet_label=None,
                    lattice=lattice,
                    x_Mo=x,
                    layout=None,
                )
            )
            relax_ids: list[str] = []
            existing = (
                table[
                    (table["family"] == "sqs")
                    & (table["lattice_family"] == lattice)
                    & (table["target_x_Mo"].round(8) == round(x, 8))
                ]
                if table is not None
                else None
            )
            if existing is not None and len(existing):
                parent_rows = existing.sort_values("structure_id").to_dict("records")
                for row in parent_rows:
                    relax_ids.append(self._existing_bulk_nodes(row, task, lattice, x))
                source = "frozen_pr3_sqs"
                self._plan_distortions_existing(parent_rows, lattice, x, task, table)
            else:
                new_parents: list[tuple[int, str]] = []
                for replicate in range(self.config.new_bulk.sqs_replicates):
                    relax_id, materialize_id = self._new_bulk_nodes(
                        lattice, x, replicate, task
                    )
                    relax_ids.append(relax_id)
                    new_parents.append((replicate, materialize_id))
                source = "new_v3_sqs"
                self._plan_distortions_new(new_parents, lattice, x, task)
            if len(relax_ids) < lattice_cfg.warn_below_replicates:
                self.omit(
                    "few_sqs_replicates_for_production_lattice",
                    f"{lattice} x_Mo={x}: only {len(relax_ids)} SQS replicate(s)",
                    lattice=lattice,
                    x_Mo=x,
                )
            node = self.add(
                build_node(
                    hypothesis_key=key,
                    stage="B",
                    node_kind="production_lattice_resolve",
                    workflow_kind="materialize",
                    upstream_node_ids=sorted(relax_ids),
                    workflow_params={
                        "source": lattice_cfg.source,
                        "aggregation": lattice_cfg.aggregation,
                        "min_successful_replicates": (
                            lattice_cfg.min_successful_replicates
                        ),
                        "warn_below_replicates": lattice_cfg.warn_below_replicates,
                        "lattice": lattice,
                        "x_Mo": x,
                        "pure_endpoint": False,
                    },
                    nominal_x_Mo=x,
                    notes=(
                        f"mean relaxed volume-per-atom over SQS replicates ({source})"
                    ),
                ),
                record=record,
            )
            upstream_for[(lattice, x)] = node.node_id

        for parent in parents:
            sid = parent.parent_bulk_structure_id
            if sid is None or sid in upstream_for or table is None:
                continue
            rows = table[table["structure_id"] == sid]
            if rows.empty:
                self.omit(
                    "ordered_parent_not_in_v2_bulk_table",
                    f"{parent.spec.label}: ordered parent {sid} absent from the v2 "
                    "bulk table",
                )
                continue
            row = rows.iloc[0].to_dict()
            record = self.hypothesis(
                HypothesisRecord(
                    hypothesis_key=campaign_keys.bulk_hypothesis_key(
                        family="ordered", structure_id=sid
                    ),
                    tier="bulk",
                    purpose="bulk_lattice_reference",
                    family="ordered_bulk",
                    parent_key=None,
                    facet_label=None,
                    lattice="ordered",
                    x_Mo=float(row["target_x_Mo"]),
                    layout=None,
                )
            )
            upstream_for[sid] = self._static_bulk_pair(
                sid,
                "ordered",
                int(row["n_atoms"]),
                float(row["target_x_Mo"]),
                task,
                record,
            )
            self._oc25_reference(
                campaign_keys.oc25_reference_key(sid),
                upstream_for[sid],
                sid,
                "ordered",
                int(row["n_atoms"]),
                float(row["target_x_Mo"]),
            )
        return upstream_for

    def _static_bulk_pair(
        self,
        sid: str,
        family: str,
        n_atoms: int,
        x: float,
        task: str,
        record: HypothesisRecord,
    ) -> str:
        config = self.campaign_config
        key = campaign_keys.bulk_hypothesis_key(family=family, structure_id=sid)
        common: dict[str, Any] = {
            "source_bulk_structure_id": sid,
            "family": family,
            "nominal_x_Mo": x,
            "estimated_atoms": n_atoms,
            "resolved_structure_id": sid,
            "input_structure_known_at_plan_time": True,
        }
        sp = spec_for(structure_id=sid, config=config, task=task, protocol=None)
        self.add(
            build_node(
                hypothesis_key=f"{key}/initial_sp",
                stage="A",
                node_kind="bulk_initial_single_point",
                workflow_kind="single_point",
                workflow_params={"calculation_mode": "single_point"},
                checkpoint=self.uma.checkpoint,
                task_name=task,
                resolved_calculation_id=sp.calculation_id,
                **common,
            ),
            record=record,
        )
        protocol = config.relaxation.bulk_relax
        relax_spec = spec_for(
            structure_id=sid, config=config, task=task, protocol=protocol
        )
        relax = self.add(
            build_node(
                hypothesis_key=f"{key}/relax",
                stage="A",
                node_kind="bulk_relax",
                workflow_kind="relaxation",
                workflow_params=relax_params(protocol),
                checkpoint=self.uma.checkpoint,
                task_name=task,
                resolved_calculation_id=relax_spec.calculation_id,
                **common,
            ),
            record=record,
        )
        return relax.node_id

    def _existing_bulk_nodes(
        self, row: dict[str, Any], task: str, lattice: str, x: float
    ) -> str:
        sid = str(row["structure_id"])
        record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=campaign_keys.bulk_hypothesis_key(
                    family="sqs", structure_id=sid
                ),
                tier="bulk",
                purpose="bulk_lattice_reference",
                family="sqs",
                parent_key=None,
                facet_label=None,
                lattice=lattice,
                x_Mo=x,
                layout=int(row.get("sqs_replicate", 0) or 0),
            )
        )
        relax_id = self._static_bulk_pair(
            sid, "sqs", int(row["n_atoms"]), x, task, record
        )
        self._oc25_reference(
            campaign_keys.oc25_reference_key(sid),
            relax_id,
            sid,
            "sqs",
            int(row["n_atoms"]),
            x,
        )
        return relax_id

    def _new_bulk_nodes(
        self, lattice: str, x: float, replicate: int, task: str
    ) -> tuple[str, str]:
        config = self.campaign_config
        key = keys.sqs_cell_key(lattice=lattice, x_Mo=x, replicate=replicate)
        record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=key,
                tier="bulk",
                purpose="bulk_lattice_reference",
                family="sqs_v3",
                parent_key=None,
                facet_label=None,
                lattice=lattice,
                x_Mo=x,
                layout=replicate,
            )
        )
        n_atoms = int(self.bulk.sqs.n_atoms)
        common: dict[str, Any] = {
            "family": "sqs_v3",
            "nominal_x_Mo": x,
            "estimated_atoms": n_atoms,
        }
        materialize = self.add(
            build_node(
                hypothesis_key=f"{key}/materialize",
                stage="A",
                node_kind="bulk_sqs_materialize",
                workflow_kind="materialize",
                workflow_params={"generator": "icet_sqs"},
                materialization_recipe=keys.sqs_cell_recipe(
                    lattice=lattice, x_Mo=x, replicate=replicate, bulk_config=self.bulk
                ),
                notes=(
                    "a composition the frozen PR3 ensemble does not contain; the "
                    "SQS cell is generated at materialization time from the "
                    "recorded deterministic recipe"
                ),
                **common,
            ),
            record=record,
        )
        self.add(
            build_node(
                hypothesis_key=f"{key}/initial_sp",
                stage="A",
                node_kind="bulk_initial_single_point",
                workflow_kind="single_point",
                upstream_node_ids=[materialize.node_id],
                workflow_params={"calculation_mode": "single_point"},
                checkpoint=self.uma.checkpoint,
                task_name=task,
                **common,
            ),
            record=record,
        )
        protocol = config.relaxation.bulk_relax
        relax = self.add(
            build_node(
                hypothesis_key=f"{key}/relax",
                stage="A",
                node_kind="bulk_relax",
                workflow_kind="relaxation",
                upstream_node_ids=[materialize.node_id],
                workflow_params=relax_params(protocol),
                checkpoint=self.uma.checkpoint,
                task_name=task,
                **common,
            ),
            record=record,
        )
        self._oc25_reference(
            keys.oc25_reference_v3_key(lattice=lattice, x_Mo=x, replicate=replicate),
            relax.node_id,
            None,
            "sqs_v3",
            n_atoms,
            x,
        )
        return relax.node_id, materialize.node_id

    # -- Stage A: dense OMat metastability / distortion arm -------------------

    def _plan_distortions_existing(
        self,
        parent_rows: list[dict[str, Any]],
        lattice: str,
        x: float,
        task: str,
        table: pd.DataFrame,
    ) -> None:
        """Distorted cells of a composition v2 ALREADY covered.

        Those structures exist on disk, so their Stage-A nodes are emitted at
        exactly the v2 identity and are reused rather than recomputed. The
        arm is still declared here so the penalty/recoverability descriptors
        cover the whole dense grid uniformly.
        """
        meta = self.config.metastability
        if not (meta.enabled and meta.include_v2_covered_compositions):
            return
        ranked = sorted(
            parent_rows,
            key=lambda r: (int(r.get("sqs_replicate", 0) or 0), str(r["structure_id"])),
        )
        selected = ranked[: meta.sqs_parent_realizations]
        if len(selected) < meta.sqs_parent_realizations:
            self.omit(
                "metastability_fewer_sqs_parents",
                f"{lattice} x_Mo={x}: only {len(selected)} SQS parent(s) available "
                f"for the distortion arm, {meta.sqs_parent_realizations} requested",
                lattice=lattice,
                x_Mo=x,
            )
        for row in selected:
            parent_sid = str(row["structure_id"])
            replicate = int(row.get("sqs_replicate", 0) or 0)
            parent_key = campaign_keys.bulk_hypothesis_key(
                family="sqs", structure_id=parent_sid
            )
            children = table[
                (table["family"] == "distorted")
                & (table["parent_structure_id"] == parent_sid)
            ]
            by_mode = {
                str(child["subtype"]): child for child in children.to_dict("records")
            }
            for mode in meta.modes:
                child = by_mode.get(mode)
                if child is None:
                    self.omit(
                        "metastability_mode_unavailable",
                        f"{lattice} x_Mo={x} rep{replicate}: the frozen v2 ensemble "
                        f"has no {mode!r} variant of this parent; planned nothing "
                        "rather than regenerating it under a v3 identity",
                        lattice=lattice,
                        x_Mo=x,
                        mode=mode,
                    )
                    continue
                sid = str(child["structure_id"])
                record = self.hypothesis(
                    HypothesisRecord(
                        hypothesis_key=campaign_keys.bulk_hypothesis_key(
                            family="distorted", structure_id=sid
                        ),
                        tier="bulk",
                        purpose="bulk_metastability",
                        family="distorted",
                        parent_key=parent_key,
                        facet_label=None,
                        lattice=lattice,
                        x_Mo=x,
                        layout=replicate,
                        distortion_mode=mode,
                        control_hypothesis_key=f"{parent_key}/relax",
                        structural_json=json.dumps(
                            {
                                "source": "frozen_v2_distorted_structure",
                                "parent_structure_id": parent_sid,
                                **keys.distortion_amplitude_payload(
                                    mode=mode, bulk_config=self.bulk
                                ),
                            },
                            sort_keys=True,
                        ),
                    )
                )
                self._static_bulk_pair(
                    sid, "distorted", int(child["n_atoms"]), x, task, record
                )

    def _plan_distortions_new(
        self, new_parents: list[tuple[int, str]], lattice: str, x: float, task: str
    ) -> None:
        """Distorted cells of a composition the frozen ensemble does not have.

        The parent SQS cell itself only exists after materialization, so the
        distorted cell is materialized from it with the frozen mode and the
        frozen amplitude, then gets the same single-point + relaxation pair
        every crystalline parent gets.
        """
        meta = self.config.metastability
        if not meta.enabled:
            return
        selected = new_parents[: meta.sqs_parent_realizations]
        if len(selected) < meta.sqs_parent_realizations:
            self.omit(
                "metastability_fewer_sqs_parents",
                f"{lattice} x_Mo={x}: only {len(selected)} new SQS parent(s) "
                f"planned, {meta.sqs_parent_realizations} requested by the "
                "distortion arm",
                lattice=lattice,
                x_Mo=x,
            )
        n_atoms = int(self.bulk.sqs.n_atoms)
        protocol = self.campaign_config.relaxation.bulk_relax
        for replicate, parent_materialize in selected:
            parent_key = keys.sqs_cell_key(lattice=lattice, x_Mo=x, replicate=replicate)
            for mode in meta.modes:
                key = keys.distorted_cell_key(
                    lattice=lattice, x_Mo=x, replicate=replicate, mode=mode
                )
                record = self.hypothesis(
                    HypothesisRecord(
                        hypothesis_key=key,
                        tier="bulk",
                        purpose="bulk_metastability",
                        family="distorted_v3",
                        parent_key=parent_key,
                        facet_label=None,
                        lattice=lattice,
                        x_Mo=x,
                        layout=replicate,
                        distortion_mode=mode,
                        control_hypothesis_key=f"{parent_key}/relax",
                        structural_json=json.dumps(
                            {
                                "source": "v3_distortion_of_new_sqs_cell",
                                **keys.distortion_amplitude_payload(
                                    mode=mode, bulk_config=self.bulk
                                ),
                            },
                            sort_keys=True,
                        ),
                    )
                )
                common: dict[str, Any] = {
                    "family": "distorted_v3",
                    "subtype": mode,
                    "nominal_x_Mo": x,
                    "estimated_atoms": n_atoms,
                }
                materialize = self.add(
                    build_node(
                        hypothesis_key=f"{key}/materialize",
                        stage="A",
                        node_kind="bulk_distort_materialize",
                        workflow_kind="materialize",
                        upstream_node_ids=[parent_materialize],
                        workflow_params={
                            "generator": "frozen_v2_distortion",
                            "mode": mode,
                        },
                        materialization_recipe=keys.distortion_recipe(
                            mode=mode,
                            parent_hypothesis_key=parent_key,
                            crystalline_reference_key=f"{parent_key}/relax",
                            bulk_config=self.bulk,
                        ),
                        notes=(
                            "frozen v2 distortion mode and amplitude applied to the "
                            "GENERATED (unrelaxed) v3 SQS cell; composition is "
                            "preserved exactly"
                        ),
                        **common,
                    ),
                    record=record,
                )
                self.add(
                    build_node(
                        hypothesis_key=f"{key}/initial_sp",
                        stage="A",
                        node_kind="bulk_initial_single_point",
                        workflow_kind="single_point",
                        upstream_node_ids=[materialize.node_id],
                        workflow_params={"calculation_mode": "single_point"},
                        checkpoint=self.uma.checkpoint,
                        task_name=task,
                        notes="E_distorted_SP, the unrelaxed distorted energy",
                        **common,
                    ),
                    record=record,
                )
                self.add(
                    build_node(
                        hypothesis_key=f"{key}/relax",
                        stage="A",
                        node_kind="bulk_relax",
                        workflow_kind="relaxation",
                        upstream_node_ids=[materialize.node_id],
                        workflow_params=relax_params(protocol),
                        checkpoint=self.uma.checkpoint,
                        task_name=task,
                        notes="E_distorted_relaxed, against the crystalline parent",
                        **common,
                    ),
                    record=record,
                )

    def _oc25_reference(
        self,
        key: str,
        relax_id: str,
        sid: str | None,
        family: str,
        n_atoms: int,
        x: float,
    ) -> None:
        track = self.campaign_config.oc25_reference_track
        if not track.enabled:
            return
        record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=key,
                tier="bulk",
                purpose="oc25_bulk_reference",
                family=family,
                parent_key=None,
                facet_label=None,
                lattice=None,
                x_Mo=x,
                layout=None,
            )
        )
        self.add(
            build_node(
                hypothesis_key=key,
                stage="B",
                node_kind="oc25_bulk_reference_single_point",
                workflow_kind="single_point",
                upstream_node_ids=[relax_id],
                workflow_params={
                    "calculation_mode": "single_point",
                    "reference_label": track.label,
                },
                checkpoint=self.uma.checkpoint,
                task_name=self.uma.interface_task,
                source_bulk_structure_id=sid,
                family=family,
                nominal_x_Mo=x,
                estimated_atoms=n_atoms,
                notes=(
                    "task-consistent OC25 reference proxy; never differenced "
                    "against OMat"
                ),
            ),
            record=record,
        )

    # -- Stage C: roots -------------------------------------------------------

    def plan_roots(
        self, parents: list[PreviewParent], upstream_for: dict[Any, str]
    ) -> dict[str, str]:
        protocol = self.campaign_config.relaxation.surface_relax
        relax_by_key: dict[str, str] = {}
        for parent in parents:
            spec = parent.spec
            if spec.lattice == "ordered":
                upstream = upstream_for.get(parent.parent_bulk_structure_id)
            else:
                upstream = upstream_for.get((spec.lattice, _x(parent)))
            if upstream is None:
                self.omit(
                    "parent_without_production_bulk",
                    f"{spec.label}: no production lattice / relaxed ordered parent",
                    facet_label=spec.facet_label,
                    x_Mo=spec.x_Mo,
                )
                continue
            record = self.hypothesis(
                HypothesisRecord(
                    hypothesis_key=parent.root_key,
                    tier=spec.tier,
                    purpose="parent_surface",
                    family="stepped_surface" if spec.stepped else "clean_slab",
                    parent_key=None,
                    **self._parent_record_fields(parent),
                    structural_json=json.dumps(
                        {
                            "preview_structure_id": parent.preview_structure_id,
                            "layout_attempt": parent.layout_attempt,
                            "n_layers": parent.n_layers,
                            "fixed_layer_count": parent.fixed_layer_count,
                        }
                    ),
                )
            )
            family = "stepped_surface" if spec.stepped else "clean_slab"
            subtype = spec.ordered_phase or "bulk_like"
            common = self._provenance(
                parent,
                preview_surface_structure_id=parent.preview_structure_id,
                preview_geometry_source=True,
                family=family,
                subtype=subtype,
            )
            materialize = self.add(
                build_node(
                    hypothesis_key=f"{parent.root_key}/materialize",
                    stage="C",
                    node_kind="surface_root_materialize",
                    workflow_kind="materialize",
                    upstream_node_ids=[upstream],
                    workflow_params={"substitution_policy": self.substitution},
                    materialization_recipe=parent.root_recipe,
                    source_bulk_structure_id=parent.parent_bulk_structure_id,
                    notes="rebuilds the frozen recipe on relaxed production geometry",
                    **common,
                ),
                record=record,
            )
            relax = self.add(
                build_node(
                    hypothesis_key=f"{parent.root_key}/relax",
                    stage="C",
                    node_kind="surface_root_relax",
                    workflow_kind="relaxation",
                    upstream_node_ids=[materialize.node_id],
                    workflow_params=relax_params(protocol),
                    checkpoint=self.uma.checkpoint,
                    task_name=self.uma.interface_task,
                    notes=(
                        "positions only; consolidated bottom-substrate FixAtoms "
                        "retained"
                    ),
                    **common,
                ),
                record=record,
            )
            relax_by_key[parent.root_key] = relax.node_id
            self.state_relax[parent.root_key] = relax.node_id
        return relax_by_key

    # -- Stage D: swaps --------------------------------------------------------

    def _derived_triplet(
        self,
        *,
        key: str,
        recipe: dict[str, Any],
        parent: PreviewParent,
        parent_relax: str,
        record: HypothesisRecord,
        family: str,
        subtype: str,
    ) -> str:
        """materialize -> {single point on unrelaxed, positions-only relax}.
        Returns the relaxation node id."""
        protocol = self.campaign_config.relaxation.surface_relax
        common = self._provenance(parent, family=family, subtype=subtype)
        materialize = self.add(
            build_node(
                hypothesis_key=f"{key}/materialize",
                stage="D",
                node_kind="surface_derived_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[parent_relax],
                workflow_params={"substitution_policy": self.substitution},
                materialization_recipe=recipe,
                notes=(
                    "species exchange at recorded indices on the RELAXED parent; "
                    "fails closed if the recorded species are not found there"
                ),
                **common,
            ),
            record=record,
        )
        self.add(
            build_node(
                hypothesis_key=f"{key}/single_point",
                stage="D",
                node_kind="surface_derived_single_point",
                workflow_kind="single_point",
                upstream_node_ids=[materialize.node_id],
                workflow_params={"calculation_mode": "single_point"},
                checkpoint=self.uma.checkpoint,
                task_name=self.uma.interface_task,
                notes="OC25 energy of the UNRELAXED swapped structure (dE_imposed)",
                **common,
            ),
            record=record,
        )
        relax = self.add(
            build_node(
                hypothesis_key=f"{key}/relax",
                stage="D",
                node_kind="surface_derived_relax",
                workflow_kind="relaxation",
                upstream_node_ids=[materialize.node_id],
                workflow_params=relax_params(protocol),
                checkpoint=self.uma.checkpoint,
                task_name=self.uma.interface_task,
                notes="positions-only relaxation of the swapped structure (dE_relaxed)",
                **common,
            ),
            record=record,
        )
        self.state_relax[key] = relax.node_id
        return relax.node_id

    def _representatives_for(self, parent: PreviewParent) -> int:
        swaps = self.config.single_swaps
        if parent.spec.tier == "core":
            return swaps.core_representatives_per_class
        if parent.spec.tier == "cross_facet":
            return swaps.cross_facet_representatives_per_class
        return swaps.ordered_anchor_representatives_per_class

    def plan_single_swaps(
        self, parent: PreviewParent, parent_relax: str
    ) -> dict[str, ClassEnumeration]:
        swaps = self.config.single_swaps
        enumerations = enumerate_parent_classes(
            parent,
            classes=list(swaps.classes),
            representatives_per_class=self._representatives_for(parent),
            cutoff_factor=swaps.coordination_cutoff_factor,
        )
        for swap_class, enumeration in enumerations.items():
            if enumeration.omission_reason is not None:
                self.omit(
                    "swap_class_not_constructible",
                    f"{parent.spec.label}: class {swap_class} omitted -- "
                    f"{enumeration.omission_reason}",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    swap_class=swap_class,
                )
                continue
            wanted = self._representatives_for(parent)
            if len(enumeration.representatives) < wanted:
                self.omit(
                    "swap_class_fewer_distinct_representatives",
                    f"{parent.spec.label}: class {swap_class} has only "
                    f"{len(enumeration.representatives)} structurally distinct "
                    f"representative(s), {wanted} requested",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    swap_class=swap_class,
                )
            for index, event in enumerate(enumeration.representatives):
                self._plan_swap(parent, parent_relax, event, representative_index=index)
        return enumerations

    def _plan_swap(
        self,
        parent: PreviewParent,
        parent_relax: str,
        event: SwapEvent,
        *,
        representative_index: int | None,
    ) -> str:
        key = keys.swap_key(
            parent.root_key, event, representative_index=representative_index
        )
        if key in self.hypotheses:
            return key
        record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=key,
                tier=parent.spec.tier,
                purpose=(
                    "single_swap_landscape"
                    if representative_index is not None
                    else "double_swap_component"
                ),
                family="ordering_swap",
                parent_key=parent.root_key,
                **self._parent_record_fields(parent),
                swap_class=event.swap_class,
                swap_kind=SWAP_CLASS_DEFINITIONS[event.swap_class][2],
                representative_index=representative_index,
                control_hypothesis_key=parent.root_key,
                structural_json=json.dumps(
                    {**event.recipe(), **event.structural_payload()}, sort_keys=True
                ),
            )
        )
        self._derived_triplet(
            key=key,
            recipe=keys.swap_recipe(event, representative_index=representative_index),
            parent=parent,
            parent_relax=parent_relax,
            record=record,
            family="ordering_swap",
            subtype=f"class_{event.swap_class}",
        )
        return key

    def plan_double_swaps(
        self,
        parent: PreviewParent,
        parent_relax: str,
        enumerations: dict[str, ClassEnumeration],
    ) -> list[DoubleSwap]:
        env = self.config.double_swaps
        if not env.enabled or parent.spec.tier != "core":
            return []
        if _x(parent) not in env.x_Mo:
            return []
        if parent.spec.layout not in env.layouts:
            return []
        doubles, omissions = build_double_swaps(parent, enumerations, env)
        for omission in omissions:
            self.omit(
                "double_swap_not_constructible",
                f"{parent.spec.label}: {omission.grammar} {'+'.join(omission.classes)} "
                f"omitted -- {omission.reason}",
                facet_label=parent.spec.facet_label,
                x_Mo=parent.spec.x_Mo,
            )
        for event in component_events(doubles, enumerations):
            self._plan_swap(parent, parent_relax, event, representative_index=None)
        representatives = {
            event: index
            for enumeration in enumerations.values()
            for index, event in enumerate(enumeration.representatives)
        }
        for double in doubles:
            component_keys = tuple(
                keys.swap_key(
                    parent.root_key,
                    event,
                    representative_index=representatives.get(event),
                )
                for event in double.events
            )
            key = keys.double_swap_key(parent.root_key, double)
            record = self.hypothesis(
                HypothesisRecord(
                    hypothesis_key=key,
                    tier=parent.spec.tier,
                    purpose="double_swap_cooperativity",
                    family="ordering_double_swap",
                    parent_key=parent.root_key,
                    **self._parent_record_fields(parent),
                    swap_class="+".join(double.classes),
                    swap_kind="double",
                    grammar=double.grammar,
                    control_hypothesis_key=parent.root_key,
                    structural_json=json.dumps(
                        {
                            "component_hypothesis_keys": list(component_keys),
                            "swaps": [e.recipe() for e in double.events],
                        },
                        sort_keys=True,
                    ),
                )
            )
            self._derived_triplet(
                key=key,
                recipe=keys.double_swap_recipe(
                    double, component_keys=(component_keys[0], component_keys[1])
                ),
                parent=parent,
                parent_relax=parent_relax,
                record=record,
                family="ordering_double_swap",
                subtype=double.label,
            )
        return doubles

    # -- Stage E: HER probes ----------------------------------------------------

    def _state_key(self, state: OrderingState) -> str:
        if state.event is None:
            return state.parent.root_key
        return keys.swap_key(state.parent.root_key, state.event, representative_index=0)

    def plan_volmer_on_states(
        self, parent: PreviewParent, states: list[OrderingState]
    ) -> None:
        probes = self.config.her_probes
        if not probes.enabled or parent.spec.tier != "core":
            return
        parent_groups: dict[int, str] = {}
        for state in states:
            if state.omission_reason is not None:
                self.omit(
                    "ordering_state_not_constructible",
                    f"{parent.spec.label}: probe state {state.role} omitted -- "
                    f"{state.omission_reason}",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    role=state.role,
                )
                continue
            state_key = self._state_key(state)
            state_relax = self.state_relax[state_key]
            plan = plan_volmer_pairs(
                state, surface=self.surface, max_pairs=probes.volmer_pairs_per_state
            )
            if not plan.available:
                self.omit(
                    "volmer_pair_unavailable",
                    f"{parent.spec.label} state {state.role}: "
                    f"{plan.failure.message if plan.failure else 'no pair'}",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    role=state.role,
                )
                continue
            if len(plan.pairs) < probes.volmer_pairs_per_state:
                self.omit(
                    "volmer_fewer_pairs_than_requested",
                    f"{parent.spec.label} state {state.role}: {len(plan.pairs)} valid "
                    f"pair(s), {probes.volmer_pairs_per_state} requested",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    role=state.role,
                )
            for pair_index, (water_site, h_site) in enumerate(plan.pairs):
                group_key = self._plan_dry_volmer_pair(
                    parent,
                    state,
                    state_key,
                    state_relax,
                    pair_index,
                    volmer_pair_payload(water_site, h_site, pair_index=pair_index),
                    control_group_key=parent_groups.get(pair_index),
                )
                if state.is_parent:
                    parent_groups[pair_index] = group_key

    def _plan_dry_volmer_pair(
        self,
        parent: PreviewParent,
        state: OrderingState,
        state_key: str,
        state_relax: str,
        pair_index: int,
        pair_payload: dict[str, Any],
        *,
        control_group_key: str | None,
    ) -> str:
        protocol = self.campaign_config.relaxation.surface_relax
        group_key = keys.volmer_group_key(state_key, pair_index=pair_index)
        members: list[tuple[str, str, dict[str, Any]]] = []
        for role in ("volmer_initial", "volmer_final"):
            member_key, member_recipe = keys.volmer_member(
                state_key, role=role, pair_payload=pair_payload, pair_index=pair_index
            )
            members.append((role, member_key, member_recipe))
        recipe = keys.joint_recipe(
            "dry_volmer_pair",
            [{"hypothesis_key": k, **r} for _role, k, r in members],
            water=False,
        )
        pair_id = ads.reaction_pair_id(
            state.preview_structure_id, "dry_volmer", pair_index=pair_index
        )
        record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=group_key,
                tier=parent.spec.tier,
                purpose="dry_volmer_probe",
                family="dry_volmer_pair",
                parent_key=state_key,
                **self._parent_record_fields(parent),
                swap_class=state.swap_class,
                ordering_state_role=state.role,
                control_hypothesis_key=control_group_key,
                pair_index=pair_index,
                structural_json=json.dumps(pair_payload, sort_keys=True),
            )
        )
        common = self._provenance(
            parent,
            family="adsorbate_state",
            subtype="dry_volmer_pair",
            estimated_atoms=len(state.atoms) + 3,
        )
        materialize = self.add(
            build_node(
                hypothesis_key=f"{group_key}/materialize",
                stage="E",
                node_kind="interface_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[state_relax],
                workflow_params={
                    "substitution_policy": self.substitution,
                    "joint_group": "volmer",
                },
                materialization_recipe=recipe,
                reaction_pair_id=pair_id,
                notes=(
                    "one materialization for both endpoints: identical cell and "
                    "substrate"
                ),
                **common,
            ),
            record=record,
        )
        for role, member_key, _recipe in members:
            self.add(
                build_node(
                    hypothesis_key=f"{member_key}/relax",
                    stage="E",
                    node_kind="interface_relax",
                    workflow_kind="relaxation",
                    upstream_node_ids=[materialize.node_id],
                    workflow_params=relax_params(protocol),
                    checkpoint=self.uma.checkpoint,
                    task_name=self.uma.interface_task,
                    reaction_pair_id=pair_id,
                    reaction_role=role,
                    **{**common, "subtype": role},
                ),
                record=record,
            )
        return group_key

    # -- Stage E: environment ----------------------------------------------------

    def _in_environment_subset(self, parent: PreviewParent) -> bool:
        env = self.config.environment
        return (
            env.enabled
            and parent.spec.tier == "core"
            and _x(parent) in env.x_Mo
            and parent.spec.layout in env.layouts
        )

    def plan_environment(
        self, parent: PreviewParent, states: list[OrderingState]
    ) -> None:
        env = self.config.environment
        if not self._in_environment_subset(parent):
            return
        wanted = {
            "parent": "parent",
            "mo_enriched": "mo_enriched",
            "mo_depleted": "mo_depleted",
        }
        selected = [
            s
            for s in states
            if s.role in wanted and wanted[s.role] in env.ordering_states
        ]
        for state in selected:
            if state.omission_reason is not None:
                self.omit(
                    "environment_state_unavailable",
                    f"{parent.spec.label}: environment state {state.role} omitted -- "
                    f"{state.omission_reason}",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    role=state.role,
                )
                continue
            state_key = self._state_key(state)
            state_relax = self.state_relax[state_key]
            self._plan_oxygen(parent, state, state_key, state_relax)
            self._plan_water(parent, state, state_key, state_relax)

    def _plan_oxygen(
        self,
        parent: PreviewParent,
        state: OrderingState,
        state_key: str,
        state_relax: str,
    ) -> None:
        protocol = self.campaign_config.relaxation.surface_relax
        oxygen = self.surface.oxygen_coverage
        n_top = len(parent.top)
        for oxygen_state in self.config.environment.oxygen_states:
            fraction = oxygen.states[oxygen_state]
            key, recipe = keys.oxygen_member(
                state_key, oxygen_state=oxygen_state, target_coverage_ML=fraction
            )
            n_oxygen = ads.oxygen_atom_count(fraction, n_top, oxygen.min_oxygen_atoms)
            record = self.hypothesis(
                HypothesisRecord(
                    hypothesis_key=key,
                    tier=parent.spec.tier,
                    purpose="environment_oxygen",
                    family="oxygen_covered",
                    parent_key=state_key,
                    **self._parent_record_fields(parent),
                    swap_class=state.swap_class,
                    ordering_state_role=state.role,
                    control_hypothesis_key=(
                        None
                        if state.is_parent
                        else keys.oxygen_member(
                            parent.root_key,
                            oxygen_state=oxygen_state,
                            target_coverage_ML=fraction,
                        )[0]
                    ),
                    environment=f"O_{oxygen_state}",
                )
            )
            common = self._provenance(
                parent,
                family="oxygen_covered",
                subtype=f"O_{oxygen_state}_coverage",
                estimated_atoms=len(state.atoms) + n_oxygen,
            )
            materialize = self.add(
                build_node(
                    hypothesis_key=f"{key}/materialize",
                    stage="E",
                    node_kind="interface_materialize",
                    workflow_kind="materialize",
                    upstream_node_ids=[state_relax],
                    workflow_params={
                        "substitution_policy": self.substitution,
                        "require_exact_site_class_match": True,
                    },
                    materialization_recipe=recipe,
                    **common,
                ),
                record=record,
            )
            self.add(
                build_node(
                    hypothesis_key=f"{key}/relax",
                    stage="E",
                    node_kind="interface_relax",
                    workflow_kind="relaxation",
                    upstream_node_ids=[materialize.node_id],
                    workflow_params=relax_params(protocol),
                    checkpoint=self.uma.checkpoint,
                    task_name=self.uma.interface_task,
                    **common,
                ),
                record=record,
            )

    def _plan_water(
        self,
        parent: PreviewParent,
        state: OrderingState,
        state_key: str,
        state_relax: str,
    ) -> None:
        env = self.config.environment
        protocol = self.campaign_config.relaxation.surface_relax
        settings = self.surface.explicit_water
        n_water = water_count_for(
            surface_area_A2=surface_area_A2(state.atoms),
            thickness_A=settings.solvent_thickness_A,
            density_g_cm3=settings.target_density_g_cm3,
        )
        estimated = len(state.atoms) + 3 * n_water

        solvated_pairs: list[dict[str, Any]] = []
        if env.solvated_volmer_pairs_per_state > 0:
            plan = plan_volmer_pairs(
                state,
                surface=self.surface,
                max_pairs=env.solvated_volmer_pairs_per_state,
            )
            if not plan.available:
                self.omit(
                    "solvated_volmer_unavailable",
                    f"{parent.spec.label} state {state.role}: "
                    f"{plan.failure.message if plan.failure else 'no pair'}",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    role=state.role,
                )
            else:
                solvated_pairs = [
                    volmer_pair_payload(w, h, pair_index=i)
                    for i, (w, h) in enumerate(plan.pairs)
                ]

        for packing_index in range(env.water_packings):
            # (pair index -> members). `solvated_clean` belongs to the packing
            # and joins pair 0's solvent build, exactly as v2 grouped it.
            groups: dict[int, list[tuple[str | None, str, dict[str, Any]]]] = {0: []}
            clean_key, clean_recipe = keys.water_member(
                state_key,
                solvent_state="solvated_clean",
                packing_index=packing_index,
                surface_config=self.surface,
                pair_payload=None,
            )
            groups[0].append((None, clean_key, clean_recipe))
            if packing_index in env.solvated_volmer_packings:
                for payload in solvated_pairs:
                    pair_index = int(payload["volmer_pair_index"])
                    for role in ("solvated_volmer_initial", "solvated_volmer_final"):
                        member_key, member_recipe = keys.water_member(
                            state_key,
                            solvent_state=role,
                            packing_index=packing_index,
                            surface_config=self.surface,
                            pair_payload=payload,
                        )
                        groups.setdefault(pair_index, []).append(
                            (role, member_key, member_recipe)
                        )
            for pair_index, members in sorted(groups.items()):
                self._plan_water_group(
                    parent,
                    state,
                    state_key,
                    state_relax,
                    pair_index=pair_index,
                    packing_index=packing_index,
                    members=members,
                    estimated_atoms=estimated,
                    protocol_params=relax_params(protocol),
                )

    def _plan_water_group(
        self,
        parent: PreviewParent,
        state: OrderingState,
        state_key: str,
        state_relax: str,
        *,
        pair_index: int,
        packing_index: int,
        members: list[tuple[str | None, str, dict[str, Any]]],
        estimated_atoms: int,
        protocol_params: dict[str, Any],
    ) -> None:
        group_key = keys.water_group_key(
            state_key, pair_index=pair_index, packing_index=packing_index
        )
        has_reaction = any(role is not None for role, _k, _r in members)
        purpose = "solvated_volmer" if has_reaction else "environment_water"
        pair_id = (
            ads.reaction_pair_id(
                state.preview_structure_id,
                "solvated_volmer",
                pair_index=pair_index,
                packing_index=packing_index,
            )
            if has_reaction
            else None
        )
        record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=group_key,
                tier=parent.spec.tier,
                purpose=purpose,
                family="explicit_water_precursor",
                parent_key=state_key,
                **self._parent_record_fields(parent),
                swap_class=state.swap_class,
                ordering_state_role=state.role,
                control_hypothesis_key=(
                    None
                    if state.is_parent
                    else keys.water_group_key(
                        parent.root_key,
                        pair_index=pair_index,
                        packing_index=packing_index,
                    )
                ),
                environment=f"water_pack{packing_index}",
                pair_index=pair_index if has_reaction else None,
                packing_index=packing_index,
            )
        )
        common = self._provenance(
            parent,
            family="explicit_water_precursor",
            subtype="explicit_water_pack",
            estimated_atoms=estimated_atoms,
        )
        materialize = self.add(
            build_node(
                hypothesis_key=f"{group_key}/materialize",
                stage="E",
                node_kind="interface_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[state_relax],
                workflow_params={
                    "substitution_policy": self.substitution,
                    "joint_group": "water",
                },
                materialization_recipe=keys.joint_recipe(
                    "explicit_water_pack",
                    [{"hypothesis_key": k, **r} for _role, k, r in members],
                    water=True,
                ),
                reaction_pair_id=pair_id,
                notes=(
                    "explicit-water PRECURSOR: one deterministic packing shared by "
                    "every member; unequilibrated, no ions, no field"
                ),
                **common,
            ),
            record=record,
        )
        for role, member_key, _recipe in members:
            self.add(
                build_node(
                    hypothesis_key=f"{member_key}/relax",
                    stage="E",
                    node_kind="interface_relax",
                    workflow_kind="relaxation",
                    upstream_node_ids=[materialize.node_id],
                    workflow_params=protocol_params,
                    checkpoint=self.uma.checkpoint,
                    task_name=self.uma.interface_task,
                    reaction_pair_id=pair_id if role else None,
                    reaction_role=role,
                    **{**common, "subtype": role or "solvated_clean"},
                ),
                record=record,
                purpose="solvated_volmer" if role else "environment_water",
            )

    # -- Stage D/G: migration -------------------------------------------------------

    def _in_migration_subset(self, parent: PreviewParent) -> bool:
        mig = self.config.migration
        return (
            mig.enabled
            and parent.spec.tier == "core"
            and _x(parent) in mig.x_Mo
            and parent.spec.layout in mig.layouts
        )

    def plan_migration(self, parent: PreviewParent, parent_relax: str) -> int:
        if not self._in_migration_subset(parent):
            return 0
        mig = self.config.migration
        committed = 0
        for mechanism in mig.mechanisms:
            for species in mig.migrating_species:
                event, reason = select_migration_event(
                    parent,
                    mechanism=mechanism,
                    migrating_species=species,
                    cutoff_factor=self.config.single_swaps.coordination_cutoff_factor,
                )
                if event is None:
                    self.omit(
                        "migration_event_not_constructible",
                        f"{parent.spec.label}: {mechanism} {species} omitted -- "
                        f"{reason}",
                        facet_label=parent.spec.facet_label,
                        x_Mo=parent.spec.x_Mo,
                        mechanism=mechanism,
                        migrating_species=species,
                    )
                    continue
                try:
                    build_migration_endpoints(
                        parent.atoms, event, fixed_indices=parent.fixed_indices
                    )
                except MigrationConstructionError as exc:
                    self.omit(
                        "migration_endpoints_invalid",
                        f"{parent.spec.label}: {event.label} refused -- {exc}",
                        facet_label=parent.spec.facet_label,
                        x_Mo=parent.spec.x_Mo,
                    )
                    continue
                self._plan_migration_event(parent, parent_relax, event)
                self.clean_migration_events[
                    (
                        str(parent.spec.facet_label),
                        _x(parent),
                        int(parent.spec.layout),
                        mechanism,
                        species,
                    )
                ] = (
                    parent,
                    parent_relax,
                    event,
                    keys.migration_group_key(parent.root_key, event),
                )
                committed += 1
        return committed

    def plan_oxygen_conditioned_migration(self, *, clean_nebs: int) -> int:
        """Matched O-covered counterparts of already-planned clean migrations.

        Selection is a deterministic balanced round robin over
        (facet x mechanism x species) cells, rotating the composition by cell
        index so all three axes spread inside whatever NEB budget remains. It
        reads no energy and no outcome: a candidate is admissible only because
        a clean migration event with the identical atomic migration identity
        was already planned.
        """
        cfg = self.config.oxygen_conditioned_migration
        if not cfg.enabled or cfg.max_events == 0:
            return 0
        budget = min(
            cfg.max_events,
            self.config.migration.max_committed_nebs - clean_nebs,
            self.config.caps.max_neb_nodes - clean_nebs,
        )
        if budget <= 0:
            self.omit(
                "oxygen_conditioned_migration_no_budget",
                f"{clean_nebs} clean migration NEBs already consume the committed "
                "NEB budget; no oxygen-conditioned counterpart was planned",
            )
            return 0

        # Cell order decides which axis absorbs the imbalance: 12 events over
        # 8 (facet x mechanism x species) cells cannot balance all three, so
        # the OUTERMOST axis is the one that ends up uneven. Mechanism is
        # outermost deliberately, which leaves facet and migrating species
        # perfectly balanced and puts the residual on surface vs subsurface.
        cells = [
            (facet, mechanism, species)
            for mechanism in cfg.mechanisms
            for species in cfg.migrating_species
            for facet in cfg.facets
        ]
        n_comp = len(cfg.x_Mo)
        candidates: list[tuple[float, tuple[str, str, str]]] = [
            (cfg.x_Mo[(index + rotation) % n_comp], cell)
            for rotation in range(n_comp)
            for index, cell in enumerate(cells)
        ]

        planned = 0
        skipped: list[str] = []
        for x, (facet, mechanism, species) in candidates:
            label = f"{facet} x_Mo={x} {mechanism} {species}"
            if planned >= budget:
                skipped.append(label)
                continue
            entry = None
            for layout in self.config.migration.layouts:
                entry = self.clean_migration_events.get(
                    (facet, x, int(layout), mechanism, species)
                )
                if entry is not None:
                    break
            if entry is None:
                self.omit(
                    "oxygen_conditioned_migration_unmatched",
                    f"{label}: no clean migration event with this identity was "
                    "planned, so no oxygen-conditioned counterpart exists to "
                    "difference against",
                    facet_label=facet,
                    x_Mo=x,
                    mechanism=mechanism,
                    migrating_species=species,
                )
                continue
            parent, parent_relax, event, clean_group_key = entry
            self._plan_oxygen_migration_event(
                parent, parent_relax, event, clean_group_key
            )
            planned += 1
        if skipped:
            self.omit(
                "oxygen_conditioned_migration_budget_exhausted",
                f"{len(skipped)} further matched candidate(s) were not planned "
                f"because the oxygen-conditioned NEB budget of {budget} was "
                f"exhausted: {', '.join(skipped[:8])}"
                + (" ..." if len(skipped) > 8 else ""),
            )
        return planned

    def _plan_oxygen_migration_event(
        self,
        parent: PreviewParent,
        parent_relax: str,
        event: MigrationEvent,
        clean_group_key: str,
    ) -> None:
        cfg = self.config.oxygen_conditioned_migration
        protocol = self.campaign_config.relaxation.surface_relax
        neb = self.campaign_config.neb
        oxygen = self.surface.oxygen_coverage
        fraction = oxygen.states[cfg.oxygen_state]
        n_oxygen = ads.oxygen_atom_count(
            fraction, len(parent.top), oxygen.min_oxygen_atoms
        )
        group_key = keys.oxygen_migration_group_key(
            parent.root_key, event, oxygen_state=cfg.oxygen_state
        )
        recipe = keys.oxygen_migration_pair_recipe(
            event,
            group_key,
            oxygen_state=cfg.oxygen_state,
            target_coverage_ML=fraction,
            clean_group_key=clean_group_key,
        )
        pair_id = _stable_id(
            "migO_",
            {
                "parent": parent.preview_structure_id,
                "event": event.label,
                "oxygen_state": cfg.oxygen_state,
            },
        )
        record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=group_key,
                tier=parent.spec.tier,
                purpose="oxygen_conditioned_migration_endpoint",
                family="oxygen_conditioned_migration",
                parent_key=parent.root_key,
                **self._parent_record_fields(parent),
                mechanism=event.mechanism,
                migrating_species=event.migrating_species,
                environment=f"O_{cfg.oxygen_state}",
                control_hypothesis_key=clean_group_key,
                structural_json=json.dumps(
                    {
                        **event.recipe(),
                        "oxygen_state": cfg.oxygen_state,
                        "n_oxygen": n_oxygen,
                    },
                    sort_keys=True,
                ),
            )
        )
        common = self._provenance(
            parent,
            family="oxygen_conditioned_migration",
            subtype=f"{event.label}@O_{cfg.oxygen_state}",
            estimated_atoms=len(parent.atoms) - 1 + n_oxygen,
        )
        materialize = self.add(
            build_node(
                hypothesis_key=f"{group_key}/materialize",
                stage="D",
                node_kind="surface_derived_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[parent_relax],
                workflow_params={
                    "substitution_policy": self.substitution,
                    "joint_group": "oxygen_conditioned_migration",
                },
                materialization_recipe=recipe,
                reaction_pair_id=pair_id,
                notes=(
                    "one oxygen placement shared by both endpoints, applied before "
                    "the vacancy and excluding sites coordinating the hop, so the "
                    "only difference between the endpoints stays the migrating atom"
                ),
                **common,
            ),
            record=record,
        )
        endpoint_ids: list[str] = []
        for role in ("migration_initial", "migration_final"):
            relax = self.add(
                build_node(
                    hypothesis_key=(
                        f"{keys.migration_member_key(group_key, role)}/relax"
                    ),
                    stage="D",
                    node_kind="surface_derived_relax",
                    workflow_kind="relaxation",
                    upstream_node_ids=[materialize.node_id],
                    workflow_params=relax_params(protocol),
                    checkpoint=self.uma.checkpoint,
                    task_name=self.uma.interface_task,
                    reaction_pair_id=pair_id,
                    reaction_role=role,
                    **{**common, "subtype": role},
                ),
                record=record,
            )
            endpoint_ids.append(relax.node_id)
        neb_record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=f"{group_key}/neb",
                tier=parent.spec.tier,
                purpose="oxygen_conditioned_migration_neb",
                family="oxygen_conditioned_migration_neb",
                parent_key=group_key,
                **self._parent_record_fields(parent),
                mechanism=event.mechanism,
                migrating_species=event.migrating_species,
                environment=f"O_{cfg.oxygen_state}",
                control_hypothesis_key=f"{clean_group_key}/neb",
            )
        )
        self.add(
            build_node(
                hypothesis_key=f"{group_key}/neb",
                stage="G",
                node_kind="neb",
                workflow_kind="neb",
                upstream_node_ids=endpoint_ids,
                workflow_params={
                    **neb.canonical_dict(),
                    "gated": True,
                    "path_family": "vacancy_mediated_migration",
                    "oxygen_conditioned": True,
                    "oxygen_state": cfg.oxygen_state,
                    # The pairing is scientific identity, so it is HASHED: this
                    # node is the O-covered half of exactly that clean barrier.
                    "clean_neb_hypothesis_key": f"{clean_group_key}/neb",
                    "require_same_composition": True,
                    "require_same_cell": True,
                    "require_same_fixed_atoms": True,
                    "require_same_atom_ordering": True,
                },
                checkpoint=self.uma.checkpoint,
                task_name=neb.task,
                reaction_pair_id=pair_id,
                notes=(
                    "oxygen-conditioned counterpart of a planned clean migration "
                    "barrier; the scientific quantity is the DIFFERENCE of the two"
                ),
                **{**common, "subtype": "neb"},
            ),
            record=neb_record,
        )

    def _plan_migration_event(
        self, parent: PreviewParent, parent_relax: str, event: MigrationEvent
    ) -> None:
        protocol = self.campaign_config.relaxation.surface_relax
        neb = self.campaign_config.neb
        group_key = keys.migration_group_key(parent.root_key, event)
        recipe = keys.migration_pair_recipe(event, group_key)
        pair_id = _stable_id(
            "mig_", {"parent": parent.preview_structure_id, "event": event.label}
        )
        record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=group_key,
                tier=parent.spec.tier,
                purpose="migration_endpoint",
                family="vacancy_migration",
                parent_key=parent.root_key,
                **self._parent_record_fields(parent),
                mechanism=event.mechanism,
                migrating_species=event.migrating_species,
                structural_json=json.dumps(
                    {
                        **event.recipe(),
                        "hop_distance_A": round(event.hop_distance_A, 4),
                    },
                    sort_keys=True,
                ),
            )
        )
        common = self._provenance(
            parent,
            family="vacancy_migration",
            subtype=event.label,
            estimated_atoms=len(parent.atoms) - 1,
        )
        materialize = self.add(
            build_node(
                hypothesis_key=f"{group_key}/materialize",
                stage="D",
                node_kind="surface_derived_materialize",
                workflow_kind="materialize",
                upstream_node_ids=[parent_relax],
                workflow_params={
                    "substitution_policy": self.substitution,
                    "joint_group": "migration",
                },
                materialization_recipe=recipe,
                reaction_pair_id=pair_id,
                notes=(
                    "both endpoints from ONE relaxed parent: same atom list, same "
                    "cell, same fixed set; exactly one atom differs in position"
                ),
                **common,
            ),
            record=record,
        )
        endpoint_ids: list[str] = []
        for role in ("migration_initial", "migration_final"):
            relax = self.add(
                build_node(
                    hypothesis_key=(
                        f"{keys.migration_member_key(group_key, role)}/relax"
                    ),
                    stage="D",
                    node_kind="surface_derived_relax",
                    workflow_kind="relaxation",
                    upstream_node_ids=[materialize.node_id],
                    workflow_params=relax_params(protocol),
                    checkpoint=self.uma.checkpoint,
                    task_name=self.uma.interface_task,
                    reaction_pair_id=pair_id,
                    reaction_role=role,
                    **{**common, "subtype": role},
                ),
                record=record,
            )
            endpoint_ids.append(relax.node_id)
        neb_record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=f"{group_key}/neb",
                tier=parent.spec.tier,
                purpose="migration_neb",
                family="vacancy_migration_neb",
                parent_key=group_key,
                **self._parent_record_fields(parent),
                mechanism=event.mechanism,
                migrating_species=event.migrating_species,
            )
        )
        self.add(
            build_node(
                hypothesis_key=f"{group_key}/neb",
                stage="G",
                node_kind="neb",
                workflow_kind="neb",
                upstream_node_ids=endpoint_ids,
                workflow_params={
                    **neb.canonical_dict(),
                    "gated": True,
                    "path_family": "vacancy_mediated_migration",
                    "require_same_composition": True,
                    "require_same_cell": True,
                    "require_same_fixed_atoms": True,
                    "require_same_atom_ordering": True,
                },
                checkpoint=self.uma.checkpoint,
                task_name=neb.task,
                reaction_pair_id=pair_id,
                notes=(
                    "atom-preserving vacancy-mediated exchange; created only when both "
                    "endpoint relaxations succeed and pass the compatibility gates; "
                    "barriers are OC25 electronic-energy proxies"
                ),
                **{**common, "subtype": "neb"},
            ),
            record=neb_record,
        )

    # -- Stage F: descriptors --------------------------------------------------------

    def plan_descriptors(self) -> None:
        """One extraction node per DISTINCT declared source-node-kind
        signature, so a node's `descriptor_names` is never a superset of
        what its upstream can possibly support.

        Grouping by the descriptor's own `source_node_kinds` (never a
        hand-curated label -> kinds mapping) is what makes a multi-domain
        descriptor -- e.g. an environment-conditioned ordering shift, whose
        signature already unions the clean-surface relax kinds with
        `interface_relax` -- automatically depend on BOTH domains: the
        node's upstream is every node of every kind in its signature, so a
        cross-domain descriptor cannot be assigned to a node that only has
        one domain's results. `v3_descriptors()` never includes the
        recipe-bridge declarations (`presage.ordering.recipe_bridge`), so
        those can never reach a workflow node through this path either.
        """
        present_kinds: dict[str, list[str]] = {}
        for node in self.builder.nodes:
            present_kinds.setdefault(node.node_kind, []).append(node.node_id)

        by_signature: dict[tuple[str, ...], list[str]] = {}
        unsatisfiable: list[str] = []
        for definition in v3_descriptors():
            if definition.availability == "undefined_without_reference":
                continue
            signature = tuple(sorted(set(definition.source_node_kinds)))
            if not signature:
                continue
            if not all(kind in present_kinds for kind in signature):
                unsatisfiable.append(definition.name)
                continue
            by_signature.setdefault(signature, []).append(definition.name)

        if unsatisfiable:
            self.omit(
                "descriptor_signature_unsatisfiable",
                f"{len(unsatisfiable)} declared descriptor(s) require a node kind "
                "absent from this plan and were not assigned to any extraction "
                "node: "
                + ", ".join(sorted(unsatisfiable)[:8])
                + (" ..." if len(unsatisfiable) > 8 else ""),
            )

        for signature in sorted(by_signature):
            names = sorted(by_signature[signature])
            upstream = sorted(
                node_id for kind in signature for node_id in present_kinds[kind]
            )
            label = "+".join(signature)
            key = f"descriptors/by_source/{label}"
            record = self.hypothesis(
                HypothesisRecord(
                    hypothesis_key=key,
                    tier="extraction",
                    purpose="descriptor_extraction",
                    family="descriptor_extract",
                    parent_key=None,
                    facet_label=None,
                    lattice=None,
                    x_Mo=None,
                    layout=None,
                )
            )
            self.add(
                build_node(
                    hypothesis_key=key,
                    stage="F",
                    node_kind="descriptor_extract",
                    workflow_kind="descriptor",
                    upstream_node_ids=upstream,
                    workflow_params={
                        "descriptor_group": label,
                        "source_node_kinds": list(signature),
                        "descriptor_contract_version": V3_DESCRIPTOR_CONTRACT_VERSION,
                        "descriptor_names": names,
                    },
                    notes=(
                        "aggregates whatever upstream nodes actually succeeded; a "
                        "missing input yields a recorded unavailable descriptor, "
                        "never a value. descriptor_names is exactly the set of "
                        "declared v3 descriptors whose source_node_kinds equal "
                        "this node's signature -- never a superset."
                    ),
                ),
                record=record,
            )

    # -- Orchestration -------------------------------------------------------------

    def run(self) -> OrderingPlan:
        parents, parent_issues = build_all_parents(
            self.config,
            surface=self.surface,
            bulk=self.bulk,
            bulk_table=self.inputs.v2_bulk_table,
            ledger=self.ledger,
        )
        for issue in parent_issues:
            self.builder.issue(
                issue.code,
                issue.severity,
                issue.message,
                details={"facet_label": issue.facet_label, "x_Mo": issue.x_Mo},
            )
            if issue.severity != "info":
                self.omissions.append(
                    {
                        "code": issue.code,
                        "message": issue.message,
                        "facet_label": issue.facet_label,
                    }
                )
        parents.sort(key=lambda p: p.root_key)

        upstream_for = self.plan_bulk(parents)
        relax_by_key = self.plan_roots(parents, upstream_for)

        committed_nebs = 0
        for parent in parents:
            parent_relax = relax_by_key.get(parent.root_key)
            if parent_relax is None:
                continue
            enumerations = self.plan_single_swaps(parent, parent_relax)
            self.plan_double_swaps(parent, parent_relax, enumerations)
            if parent.spec.tier == "core":
                states = [parent_state(parent)] + select_ordering_states(
                    parent, enumerations, self.config.her_probes
                )
                self.plan_volmer_on_states(parent, states)
                self.plan_environment(parent, states)
            committed_nebs += self.plan_migration(parent, parent_relax)
        committed_nebs += self.plan_oxygen_conditioned_migration(
            clean_nebs=committed_nebs
        )
        if committed_nebs > self.config.migration.max_committed_nebs:
            from presage.ordering.caps import CampaignCapExceeded

            raise CampaignCapExceeded(
                f"REFUSING: {committed_nebs} migration NEBs exceed "
                f"migration.max_committed_nebs={self.config.migration.max_committed_nebs}"
            )
        self.plan_descriptors()

        nodes = self.builder.nodes
        caps = enforce_caps(
            nodes, n_hypotheses=len(self.hypotheses), caps=self.config.caps
        )
        reuse = classify_reuse(nodes, self.inputs.v2_reference)
        for provenance in self.provenance:
            decision = reuse.decisions.get(provenance.node_id)
            if decision is not None:
                provenance.reused_from_v2 = decision.reused
                provenance.similar_not_identical_to_v2 = decision.similar_not_identical
        for node in nodes:
            decision = reuse.decisions.get(node.node_id)
            if decision is not None and decision.similar_not_identical:
                self.builder.issue(
                    "v2_similar_not_identical",
                    "warning",
                    f"{node.hypothesis_key}: a v2 node shares this hypothesis key but "
                    "not this node ID; planned as NEW work, not reused",
                    node=node,
                )

        errors = [i for i in self.builder.issues if i.severity == "error"]
        campaign = CampaignPlan(
            nodes=nodes,
            dependencies=self.builder.dependencies,
            issues=self.builder.issues,
        )
        campaign.manifest = {
            "n_errors": len(errors),
            "purpose_counts": dict(Counter(p.purpose for p in self.provenance)),
        }
        return OrderingPlan(
            campaign=campaign,
            hypotheses=list(self.hypotheses.values()),
            provenance=self.provenance,
            reuse=reuse,
            caps=caps,
            inputs=self.inputs,
            ledger=self.ledger,
            omissions=self.omissions,
            parents=parents,
        )


def build_ordering_plan(inputs: PlanInputs, *, ledger: InputLedger) -> OrderingPlan:
    return _Planner(inputs, ledger).run()
