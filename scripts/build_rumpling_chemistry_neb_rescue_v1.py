#!/usr/bin/env python3
"""Build an append-only extended-step rescue for chemistry NEBs.

Selection is purely computational: Stage-G NEBs from rumpling_chemistry_v1
whose recorded result state is exactly not_converged and whose two endpoint
relaxations are successful. No historical electrochemistry or experimental
outcome table is read.

The rescue keeps the original endpoints, OC25 task, IDPP interpolation, spring
constant, optimizer and fmax thresholds, but uses the dedicated rescue config
with larger maximum optimization budgets. Those changed workflow parameters
produce NEW node/workflow identities; original chemistry results are never
overwritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from presage.campaign import store
from presage.campaign.config import load_campaign_config
from presage.campaign.nodes import build_node
from presage.campaign.plan import CampaignPlan, PlanBuilder
from presage.campaign.slurm import execution_waves
from presage.campaign.status import read_node_result
from presage.ingest.hashing import sha256_file

DEFAULT_SOURCE = Path(
    "/home/scratch12/jels/presage/runtime/rumpling_chemistry_v1"
)


def _ancestor_closure(roots: list[str], by_id: dict[str, Any]) -> set[str]:
    wanted: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in wanted:
            return
        node = by_id.get(node_id)
        if node is None:
            raise ValueError(f"source ancestor {node_id} is absent from plan")
        for upstream in node.upstream_node_ids:
            visit(upstream)
        wanted.add(node_id)

    for root in roots:
        visit(root)
    return wanted


def _neb_params(config: Any) -> dict[str, Any]:
    neb = config.neb
    return {
        **neb.canonical_dict(),
        "dry_pairs_enabled": True,
        "solvated_pairs_enabled": False,
        "gated": True,
        "require_same_composition": True,
        "require_same_cell": True,
        "require_same_fixed_atoms": True,
        "require_same_atom_ordering": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-runtime", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--campaign-config",
        type=Path,
        default=Path("configs/rumpling_chemistry_neb_rescue_v1_campaign.yaml"),
    )
    parser.add_argument(
        "--surface-config",
        type=Path,
        default=Path("configs/surface_ensemble_rumpling_chemistry_v1.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_runtime = args.source_runtime.resolve()
    source_plan = source_runtime / "plan"
    source_results = source_runtime / "results"
    config = load_campaign_config(args.campaign_config)

    if not store.has_completed_plan(source_plan):
        raise SystemExit(f"source chemistry plan is missing: {source_plan}")

    nodes = store.read_nodes(source_plan)
    by_id = {node.node_id: node for node in nodes}

    selected: list[Any] = []
    still_bad_endpoint: list[Any] = []
    for node in nodes:
        if node.node_kind != "neb" or node.stage != "G":
            continue
        result = read_node_result(source_results, node.node_id)
        if result is None or result.state != "not_converged":
            continue
        endpoints = [
            read_node_result(source_results, upstream_id)
            for upstream_id in node.upstream_node_ids
        ]
        if len(endpoints) != 2 or not all(
            r is not None and r.state == "success" for r in endpoints
        ):
            still_bad_endpoint.append(node)
            continue
        selected.append(node)

    selected.sort(key=lambda n: n.node_id)
    if not selected:
        raise SystemExit("no eligible not-converged NEBs found for rescue")

    endpoint_ids = sorted(
        {
            upstream_id
            for node in selected
            for upstream_id in node.upstream_node_ids
        }
    )
    closure = _ancestor_closure(endpoint_ids, by_id)

    builder = PlanBuilder(config)
    depth = execution_waves(nodes)
    for node in sorted(
        (by_id[node_id] for node_id in closure),
        key=lambda n: (depth[n.node_id], n.stage, n.hypothesis_key),
    ):
        builder.add(node.model_copy(deep=True))

    rescue_map: list[dict[str, Any]] = []
    params = _neb_params(config)
    for original in selected:
        stem = original.hypothesis_key.rsplit("/neb", 1)[0]
        rescue = builder.add(
            build_node(
                hypothesis_key=f"{stem}/extended_steps_rescue_v1/neb",
                stage="G",
                node_kind="neb",
                workflow_kind="neb",
                upstream_node_ids=list(original.upstream_node_ids),
                workflow_params=params,
                checkpoint=config.uma.checkpoint,
                task_name=config.neb.task,
                reaction_pair_id=original.reaction_pair_id,
                family="dry_volmer_neb_rescue",
                subtype="extended_steps_rescue_v1",
                facet_label=original.facet_label,
                nominal_x_Mo=original.nominal_x_Mo,
                estimated_atoms=original.estimated_atoms,
                notes=(
                    "append-only rescue of an original rumpling-chemistry NEB "
                    "that exhausted the 200/300 step budget; unchanged endpoints, "
                    "task, path construction and force thresholds; rescue budget "
                    "is 400 preclimb / 600 climbing steps"
                ),
            )
        )
        rescue_map.append(
            {
                "original_node_id": original.node_id,
                "original_hypothesis_key": original.hypothesis_key,
                "rescue_node_id": rescue.node_id,
                "rescue_hypothesis_key": rescue.hypothesis_key,
                "endpoint_node_ids": list(original.upstream_node_ids),
                "facet_label": original.facet_label,
                "nominal_x_Mo": original.nominal_x_Mo,
            }
        )

    plan = CampaignPlan(
        nodes=builder.nodes,
        dependencies=builder.dependencies,
        issues=builder.issues,
    )

    bulk_root = Path(".presage_runtime/production_v2/ensembles/bulk")
    if not bulk_root.exists():
        bulk_root = Path("data/ensembles/bulk")
    surface_root = Path(".presage_runtime/production_v2/ensembles/surface")
    if not surface_root.exists():
        surface_root = Path("data/ensembles/surface")

    manifest = store.write_campaign_plan(
        root=args.output,
        plan=plan,
        config=config,
        config_path=args.campaign_config,
        bulk_root=bulk_root,
        surface_root=surface_root,
        bulk_config_path=Path("configs/bulk_ensemble_v2.yaml"),
        surface_config_path=args.surface_config,
        force=args.force,
    )

    payload = {
        "schema_version": 1,
        "source_runtime": str(source_runtime),
        "source_plan_root": str(source_plan),
        "source_results_root": str(source_results),
        "source_manifest_sha256": sha256_file(
            source_plan / "campaign_manifest.json"
        ),
        "source_node_ids": sorted(closure),
        "rescue_node_ids": sorted(row["rescue_node_id"] for row in rescue_map),
        "n_selected_original_not_converged": len(selected),
        "n_skipped_bad_endpoint": len(still_bad_endpoint),
        "mapping": rescue_map,
        "selection_rule": (
            "source node_kind=neb, stage=G, result.state=not_converged, "
            "both endpoint relaxations state=success"
        ),
        "historical_outcomes_read": False,
        "original_protocol": {"preclimb_max_steps": 200, "climbing_max_steps": 300},
        "rescue_protocol": {"preclimb_max_steps": 400, "climbing_max_steps": 600},
        "fmax_thresholds_changed": False,
    }
    (args.output / "neb_rescue_source.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True)
    )

    manifest_path = args.output / "campaign_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["companion_kind"] = "rumpling_chemistry_neb_rescue_v1"
    manifest["source_chemistry_manifest_sha256"] = payload[
        "source_manifest_sha256"
    ]
    manifest["historical_outcomes_read"] = False
    manifest["selection_based_on_computational_convergence_only"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    print("PRESAGE rumpling chemistry NEB rescue v1")
    print("========================================")
    print(f"selected original non-converged NEBs: {len(selected)}")
    print(f"skipped for bad endpoint:             {len(still_bad_endpoint)}")
    print(f"imported source closure nodes:        {len(closure)}")
    print(f"new rescue NEBs:                      {len(rescue_map)}")
    print(f"total plan nodes:                     {len(plan.nodes)}")
    print(f"plan issues:                          {len(plan.issues)}")
    print(f"output root:                          {args.output}")


if __name__ == "__main__":
    main()
