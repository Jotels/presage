"""Plan the repair of production-v2's derived surface-layer semantics.

READ-ONLY. This module decides WHAT must be recomputed and writes a plan.
It never deletes a node, never overwrites a result, never touches the
campaign plan files, and never evaluates a potential.

WHAT IT COMPARES. For every successfully materialized parent-surface node
it replays the materializer twice, in this process, on the recorded inputs:

  LEGACY     -- `layer_semantics="legacy_detected_on_relaxed_parent"`:
                re-detects the parent's layers, which is what production-v2
                actually ran.
  CORRECTED  -- the as-built crystallographic membership traced from the
                pristine root slab.

FIDELITY FIRST. A node is only classified after the LEGACY replay is shown
to reproduce what is recorded on disk. If it does not, the node is reported
as a fidelity error rather than silently labelled changed or unchanged --
otherwise a replay bug would masquerade as a scientific finding.

WHY IDs ARE NOT COMPARED AGAINST DISK. Production ran on a different
platform, and pymatgen's site finder differs in the last floating-point
digits, which flips the 1e-8 A rounding of a coordinate and therefore the
structure ID. The same reasoning applies one level down to
`production_site_id`/`production_site_ids`: those are hashes of a
coordinate rounded to 6 decimals (see `sites.py::_site_id`), not
independent scientific decisions, so a boundary coordinate can hash
differently on a different platform even though the site and materialized
geometry are identical. So fidelity is judged on the recorded scientific
DECISIONS (`SCIENTIFIC_DECISION_KEYS`) plus coordinates within the
structure-identity quantum; a site-hash-only disagreement is recorded
diagnostically (`identity_only_decision_mismatches`) rather than failing
fidelity. The legacy-vs-corrected comparison -- same process, same
platform -- is exact and still uses every `DECISION_KEYS` entry, site
hashes included.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from presage.campaign import produce, store
from presage.campaign.config import ProductionCampaignConfig
from presage.campaign.lineage import read_structure
from presage.campaign.materialize import MaterializationBlocked
from presage.campaign.nodes import WorkflowNodeSpec, canonical_json
from presage.campaign.slurm import execution_waves
from presage.campaign.status import NodeResult, read_node_result
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.structures.model import portable_from_ase

REPAIR_PLAN_SCHEMA_VERSION = 1

# Two structures agreeing this closely ARE the same hypothesis; their IDs
# can still differ in the last digit because identity rounds at 1e-8 A.
POSITION_TOL_A = 1e-8

# The scientific choices a derived materializer records. These, not the
# coordinate hash, are what "the hypothesis changed" means.
DECISION_KEYS: tuple[str, ...] = (
    "relaxed_parent_structure_id",
    "production_site_id",
    "production_site_class",
    "production_site_ids",
    "n_oxygen",
    "removed_parent_index",
    "water_packing_index",
    "reaction_pair_index",
    "jointly_materialized",
)

# `production_site_id`/`production_site_ids` (see `sites.py::_site_id`) are
# not independent scientific decisions: they are a hash of the parent ID,
# site class, and coordinates ROUNDED TO 6 DECIMALS. A coordinate that sits
# on that rounding boundary can hash differently between the historical
# production platform and this process's replay -- exactly the sub-1e-8 A
# floating-point divergence `POSITION_TOL_A` already tolerates for structure
# IDs (see the module docstring) -- even though the site is the same
# scientific choice on the same materialized geometry. So these two keys are
# excluded from the recorded-vs-legacy FIDELITY gate: a mismatch confined to
# them, with matching geometry and matching site class, is a derived-ID
# artifact, not a fidelity failure. They are still recorded diagnostically
# (`identity_only_decision_mismatches`) and remain full DECISION_KEYS members
# for the legacy-vs-corrected comparison, which runs same-process/same-
# platform and is exact.
IDENTITY_DECISION_KEYS: frozenset[str] = frozenset(
    {"production_site_id", "production_site_ids"}
)

# The subset of DECISION_KEYS that are genuine scientific decisions rather
# than derived identifiers. Fidelity against the historical recording is
# judged on these.
SCIENTIFIC_DECISION_KEYS: tuple[str, ...] = tuple(
    key for key in DECISION_KEYS if key not in IDENTITY_DECISION_KEYS
)


@dataclass
class _Replay:
    produced: dict[str, Atoms] | None = None
    decisions: dict[str, Any] = field(default_factory=dict)
    structure_ids: dict[str, str] = field(default_factory=dict)
    blocked: str | None = None
    error: str | None = None


def _decisions(diagnostics: dict[str, Any]) -> dict[str, Any]:
    return {key: diagnostics[key] for key in DECISION_KEYS if key in diagnostics}


def _structure_ids(produced: dict[str, Atoms]) -> dict[str, str]:
    return {
        label: portable_from_ase(atoms).structure_id
        for label, atoms in sorted(produced.items())
    }


def _same_structures(
    left: dict[str, Atoms], right: dict[str, Atoms]
) -> tuple[bool, float | None, str]:
    """Same members, same atoms, same geometry within the identity quantum."""
    if sorted(left) != sorted(right):
        return False, None, "different member labels"
    worst = 0.0
    for label in sorted(left):
        a, b = left[label], right[label]
        if len(a) != len(b):
            return False, None, f"{label}: atom count {len(a)} vs {len(b)}"
        if a.get_chemical_symbols() != b.get_chemical_symbols():
            return False, None, f"{label}: species order differs"
        worst = max(worst, float(np.abs(a.get_positions() - b.get_positions()).max()))
    return worst <= POSITION_TOL_A, worst, ""


def _replay(
    *,
    node: WorkflowNodeSpec,
    results_root: Path,
    config: ProductionCampaignConfig,
    surface_config: SurfaceEnsembleConfig,
    plan_nodes: dict[str, WorkflowNodeSpec],
    layer_semantics: str,
) -> _Replay:
    try:
        produced, diagnostics = produce.materialize_node(
            node=node,
            results_root=results_root,
            config=config,
            surface_config=surface_config,
            read_structure=read_structure,
            plan_nodes=plan_nodes,
            layer_semantics=layer_semantics,
        )
    except MaterializationBlocked as exc:
        return _Replay(blocked=str(exc))
    except Exception as exc:  # noqa: BLE001 - every outcome is recorded
        return _Replay(error=f"{type(exc).__name__}: {exc}")
    return _Replay(
        produced=produced,
        decisions=_decisions(diagnostics),
        structure_ids=_structure_ids(produced),
    )


def _recorded(
    *, node: WorkflowNodeSpec, result: NodeResult, results_root: Path
) -> tuple[dict[str, Atoms], dict[str, Any]]:
    diagnostics = json.loads(result.diagnostics_json or "{}")
    labels = diagnostics.get("structure_labels") or {}
    produced = {
        str(label): read_structure(results_root, node.node_id, str(structure_id))
        for label, structure_id in labels.items()
    }
    return produced, diagnostics


def _results_fingerprint(
    nodes: list[WorkflowNodeSpec], results_root: Path
) -> tuple[str, dict[str, int]]:
    """Deterministic identity of the results tree this plan was made from.

    Node IDs and produced structure IDs only: no filesystem path, no
    hostname, no timestamp, no energy.
    """
    payload: list[list[Any]] = []
    states: Counter[str] = Counter()
    for node in sorted(nodes, key=lambda n: n.node_id):
        result = read_node_result(results_root, node.node_id)
        state = result.state if result is not None else "no_node_result"
        states[state] += 1
        payload.append(
            [
                node.node_id,
                state,
                sorted(result.produced_structure_ids) if result else [],
            ]
        )
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return digest, dict(sorted(states.items()))


def _downstream_closure(
    nodes: list[WorkflowNodeSpec], seeds: list[str]
) -> set[str]:
    """Every node that transitively consumes any seed node's output."""
    children: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        for upstream in node.upstream_node_ids:
            children[upstream].append(node.node_id)
    reached: set[str] = set()
    frontier = list(seeds)
    while frontier:
        current = frontier.pop()
        for child in children.get(current, []):
            if child not in reached:
                reached.add(child)
                frontier.append(child)
    return reached


def plan_layer_repair(
    *,
    plan_root: Path,
    results_root: Path,
    config: ProductionCampaignConfig,
    surface_config: SurfaceEnsembleConfig,
    surface_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Identify exactly which nodes the layer-semantics fix invalidates."""
    nodes = store.read_nodes(plan_root)
    by_id = {node.node_id: node for node in nodes}
    waves = execution_waves(nodes)

    examined: list[dict[str, Any]] = []
    fidelity_errors: list[dict[str, Any]] = []
    changed_nodes: list[str] = []
    changed_by_kind: Counter[str] = Counter()
    unchanged_by_kind: Counter[str] = Counter()

    for node in sorted(nodes, key=lambda n: n.hypothesis_key):
        if node.workflow_kind != "materialize":
            continue
        recipe = node.materialization_recipe or {}
        kind = str(recipe.get("kind", ""))
        if kind not in produce._PARENT_SURFACE_KINDS:
            continue
        result = read_node_result(results_root, node.node_id)
        if result is None or result.state != "success":
            continue

        recorded_structures, recorded_diagnostics = _recorded(
            node=node, result=result, results_root=results_root
        )
        legacy = _replay(
            node=node,
            results_root=results_root,
            config=config,
            surface_config=surface_config,
            plan_nodes=by_id,
            layer_semantics=produce.LEGACY_DETECTED,
        )
        entry: dict[str, Any] = {
            "node_id": node.node_id,
            "hypothesis_key": node.hypothesis_key,
            "recipe_kind": kind,
            "facet_label": node.facet_label,
            "stage": node.stage,
            "wave": waves.get(node.node_id),
            "recorded_structure_ids": sorted(set(result.produced_structure_ids)),
        }

        # --- fidelity: does the legacy replay reproduce what ran? -------
        if legacy.produced is None:
            entry["fidelity"] = "legacy_replay_failed"
            entry["legacy_blocked"] = legacy.blocked
            entry["legacy_error"] = legacy.error
            fidelity_errors.append(entry)
            examined.append(entry)
            continue
        same, worst, why = _same_structures(recorded_structures, legacy.produced)
        recorded_decisions = _decisions(recorded_diagnostics)
        # Fidelity against the historical recording is judged on the
        # scientific decisions only: `production_site_id`/`production_site_ids`
        # are derived from rounded coordinates (see IDENTITY_DECISION_KEYS
        # above) and can legitimately differ across platforms even when the
        # site and materialized geometry are identical.
        recorded_scientific = {
            key: value
            for key, value in recorded_decisions.items()
            if key in SCIENTIFIC_DECISION_KEYS
        }
        legacy_scientific = {
            key: value
            for key, value in legacy.decisions.items()
            if key in SCIENTIFIC_DECISION_KEYS
        }
        decisions_match = recorded_scientific == legacy_scientific
        identity_only_decision_mismatches = {
            key: {
                "recorded": recorded_decisions.get(key),
                "legacy": legacy.decisions.get(key),
            }
            for key in IDENTITY_DECISION_KEYS
            if recorded_decisions.get(key) != legacy.decisions.get(key)
        }
        entry["legacy_vs_recorded_max_dpos_A"] = worst
        entry["legacy_reproduces_recorded_geometry"] = same
        entry["legacy_reproduces_recorded_decisions"] = decisions_match
        entry["identity_only_decision_mismatches"] = identity_only_decision_mismatches
        if not (same and decisions_match):
            entry["fidelity"] = "legacy_replay_does_not_match_recorded"
            entry["fidelity_note"] = why
            entry["recorded_decisions"] = recorded_decisions
            entry["legacy_decisions"] = legacy.decisions
            fidelity_errors.append(entry)
            examined.append(entry)
            continue
        entry["fidelity"] = "legacy_replay_matches_recorded"

        # --- the actual question -----------------------------------------
        corrected = _replay(
            node=node,
            results_root=results_root,
            config=config,
            surface_config=surface_config,
            plan_nodes=by_id,
            layer_semantics=produce.ROOT_TRACKED,
        )
        if corrected.produced is None:
            entry["corrected_outcome"] = (
                "blocked" if corrected.blocked else "error"
            )
            entry["corrected_reason"] = corrected.blocked or corrected.error
            entry["changed"] = True
            changed_nodes.append(node.node_id)
            changed_by_kind[f"{kind}:corrected_blocks"] += 1
            examined.append(entry)
            continue

        identical, ab_worst, ab_why = _same_structures(
            legacy.produced, corrected.produced
        )
        decisions_identical = legacy.decisions == corrected.decisions
        changed = not (identical and decisions_identical)
        entry.update(
            {
                "corrected_outcome": "materialized",
                "corrected_structure_ids": sorted(
                    set(corrected.structure_ids.values())
                ),
                "legacy_vs_corrected_max_dpos_A": ab_worst,
                "legacy_vs_corrected_note": ab_why,
                "decisions_identical": decisions_identical,
                "changed": changed,
            }
        )
        if changed:
            entry["legacy_decisions"] = legacy.decisions
            entry["corrected_decisions"] = corrected.decisions
            changed_nodes.append(node.node_id)
            changed_by_kind[kind] += 1
        else:
            unchanged_by_kind[kind] += 1
        examined.append(entry)

    # --- transitive closure ------------------------------------------------
    closure_ids = _downstream_closure(nodes, changed_nodes)
    affected_ids = sorted(set(changed_nodes) | closure_ids)

    def _state(node_id: str) -> str:
        result = read_node_result(results_root, node_id)
        return result.state if result is not None else "no_node_result"

    affected: list[dict[str, Any]] = []
    for node_id in affected_ids:
        node = by_id[node_id]
        affected.append(
            {
                "node_id": node_id,
                "hypothesis_key": node.hypothesis_key,
                "stage": node.stage,
                "node_kind": node.node_kind,
                "workflow_kind": node.workflow_kind,
                "resource_class": node.resource_class,
                "is_gpu_workflow": node.is_gpu_workflow,
                "previous_state": _state(node_id),
                "wave": waves.get(node_id),
                "directly_changed": node_id in set(changed_nodes),
            }
        )
    affected.sort(key=lambda row: (row["wave"] or 0, row["node_id"]))

    by_wave: dict[int, list[str]] = defaultdict(list)
    for row in affected:
        by_wave[int(row["wave"] or 0)].append(str(row["node_id"]))

    fingerprint, states = _results_fingerprint(nodes, results_root)
    plan_manifest = store.read_manifest(plan_root)

    def _count(field_name: str) -> dict[str, int]:
        return dict(sorted(Counter(str(row[field_name]) for row in affected).items()))

    relaxed_kinds = {
        "surface_root_relax",
        "surface_derived_relax",
        "interface_relax",
        "bulk_relax",
        "melt_post_relax",
    }
    successful_relaxed = [
        row
        for row in affected
        if row["node_kind"] in relaxed_kinds and row["previous_state"] == "success"
    ]
    not_ready = [
        row
        for row in affected
        if row["previous_state"] in ("waiting", "blocked", "not_converged", "failed")
    ]

    return {
        "repair_plan_schema_version": REPAIR_PLAN_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "defect": (
            "Derived surface materializations re-detected their parent's "
            "crystallographic layers on an ALREADY-RELAXED slab. Rumpling "
            "splits one layer into several z-levels, so the intended top "
            "plane was mis-identified. The corrected semantics resolve layer "
            "membership on the pristine root slab and carry it forward by a "
            "verified atom map."
        ),
        "read_only": True,
        "uma_calculations_performed": False,
        "experiment_table_read": False,
        # --- provenance ---
        "campaign_name": plan_manifest.get("campaign_name"),
        "campaign_manifest_sha256": store.manifest_sha256(plan_root),
        "campaign_config_sha256": plan_manifest.get("config_sha256"),
        "surface_config_sha256": surface_config_sha256,
        "results_fingerprint_sha256": fingerprint,
        "results_states": states,
        "n_plan_nodes": len(nodes),
        # --- examination ---
        "n_examined_materializations": len(examined),
        "n_fidelity_errors": len(fidelity_errors),
        "fidelity_errors": fidelity_errors,
        "examined_by_fidelity": dict(
            sorted(Counter(str(e.get("fidelity")) for e in examined).items())
        ),
        "n_directly_changed": len(changed_nodes),
        "directly_changed_by_recipe_kind": dict(sorted(changed_by_kind.items())),
        "unchanged_by_recipe_kind": dict(sorted(unchanged_by_kind.items())),
        "directly_changed_node_ids": sorted(changed_nodes),
        "directly_changed_hypothesis_keys": sorted(
            by_id[node_id].hypothesis_key for node_id in changed_nodes
        ),
        # --- closure ---
        "n_affected_nodes": len(affected),
        "n_downstream_only": len(affected) - len(changed_nodes),
        "affected_by_stage": _count("stage"),
        "affected_by_node_kind": _count("node_kind"),
        "affected_by_workflow_kind": _count("workflow_kind"),
        "affected_by_resource_class": _count("resource_class"),
        "affected_by_previous_state": _count("previous_state"),
        "affected_gpu_nodes": sum(1 for row in affected if row["is_gpu_workflow"]),
        "affected_cpu_nodes": sum(1 for row in affected if not row["is_gpu_workflow"]),
        "n_successful_relaxed_hypotheses_affected": len(successful_relaxed),
        "successful_relaxed_hypothesis_keys": sorted(
            str(row["hypothesis_key"]) for row in successful_relaxed
        ),
        "n_descriptor_nodes_affected": sum(
            1 for row in affected if row["workflow_kind"] == "descriptor"
        ),
        "descriptor_node_ids": sorted(
            str(row["node_id"])
            for row in affected
            if row["workflow_kind"] == "descriptor"
        ),
        "n_not_ready_descendants": len(not_ready),
        "not_ready_descendants": not_ready,
        "repair_execution_order": [
            {"wave": wave, "node_ids": sorted(by_wave[wave])}
            for wave in sorted(by_wave)
        ],
        "affected_nodes": affected,
        "examined": examined,
        "operational_policy": (
            "This plan is an auditor's output. Executing it means: back up "
            "each affected node directory, remove ONLY those node results so "
            "the completion markers disappear, rerun the existing stage "
            "machinery (which skips every unaffected successful node), then "
            "refresh descriptor and geometry extraction. Nothing outside the "
            "closure may change."
        ),
    }


def write_layer_repair_plan(payload: dict[str, Any], output: Path) -> dict[str, Path]:
    """Write the machine-readable plan and a compact human summary."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))

    lines = [
        "# production-v2 surface-layer semantics: repair plan",
        "",
        f"campaign: {payload['campaign_name']}",
        f"plan manifest sha256:   {payload['campaign_manifest_sha256']}",
        f"results fingerprint:    {payload['results_fingerprint_sha256']}",
        "",
        "## examination",
        f"materializations examined: {payload['n_examined_materializations']}",
        f"fidelity errors:           {payload['n_fidelity_errors']}",
        f"directly changed:          {payload['n_directly_changed']}",
        "",
        "changed by recipe kind:",
    ]
    for key, value in payload["directly_changed_by_recipe_kind"].items():
        lines.append(f"  {key:28s} {value}")
    lines.append("")
    lines.append("unchanged by recipe kind:")
    for key, value in payload["unchanged_by_recipe_kind"].items():
        lines.append(f"  {key:28s} {value}")
    lines += [
        "",
        "## downstream closure",
        f"affected nodes total:      {payload['n_affected_nodes']}",
        f"  directly changed:        {payload['n_directly_changed']}",
        f"  downstream only:         {payload['n_downstream_only']}",
        f"  GPU nodes:               {payload['affected_gpu_nodes']}",
        f"  CPU nodes:               {payload['affected_cpu_nodes']}",
        f"successful relaxed affected: "
        f"{payload['n_successful_relaxed_hypotheses_affected']}",
        f"descriptor nodes affected:   {payload['n_descriptor_nodes_affected']}",
        f"not-ready descendants:       {payload['n_not_ready_descendants']}",
        "",
        "by node kind:",
    ]
    for key, value in payload["affected_by_node_kind"].items():
        lines.append(f"  {key:34s} {value}")
    lines.append("")
    lines.append("by previous state:")
    for key, value in payload["affected_by_previous_state"].items():
        lines.append(f"  {key:34s} {value}")
    lines.append("")
    lines.append("execution waves:")
    for entry in payload["repair_execution_order"]:
        lines.append(f"  wave {entry['wave']:>3}: {len(entry['node_ids'])} node(s)")
    lines.append("")
    lines.append(payload["operational_policy"])

    summary = output.with_name(f"{output.stem}_summary.md")
    summary.write_text("\n".join(lines) + "\n")
    return {"plan": output, "summary": summary}
