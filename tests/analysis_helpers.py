"""Helpers for the post-UMA geometry-analysis tests.

Builds a SYNTHETIC campaign -- a real written plan directory plus a real
results tree -- entirely from hand-placed atoms. Nothing here runs a
calculation, loads a model or touches a GPU: the point is to control the
geometry exactly, so that a layer, a rumpling, a periodic wrap or a
multi-member materialization can be asserted against a number computed by
hand rather than against whatever an optimizer happened to produce.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from presage.campaign import store
from presage.campaign.config import ProductionCampaignConfig
from presage.campaign.nodes import WorkflowNodeSpec, build_node
from presage.campaign.plan import CampaignPlan
from presage.campaign.status import NodeResult, write_node_result
from presage.structures.model import portable_from_ase

LAYER_SPACING_A = 2.0
IN_PLANE_A = 3.0


def fcc_like_slab(
    *,
    n_layers: int = 5,
    nx: int = 2,
    ny: int = 2,
    symbols_per_layer: list[list[str]] | None = None,
    vacuum_A: float = 10.0,
) -> Atoms:
    """A deliberately simple layered slab: exact z levels, square lattice.

    Not a physically relaxed surface -- a test fixture whose layer
    membership, composition and interlayer spacing are known exactly.
    """
    positions: list[list[float]] = []
    symbols: list[str] = []
    for layer in range(n_layers):
        for i in range(nx):
            for j in range(ny):
                positions.append(
                    [i * IN_PLANE_A, j * IN_PLANE_A, vacuum_A + layer * LAYER_SPACING_A]
                )
        if symbols_per_layer is not None:
            symbols.extend(symbols_per_layer[layer])
        else:
            symbols.extend(["Ni"] * (nx * ny))
    cell = [
        [nx * IN_PLANE_A, 0.0, 0.0],
        [0.0, ny * IN_PLANE_A, 0.0],
        [0.0, 0.0, 2 * vacuum_A + (n_layers - 1) * LAYER_SPACING_A],
    ]
    return Atoms(
        symbols=symbols,
        positions=np.array(positions, dtype=float),
        cell=cell,
        pbc=[True, True, False],
    )


def stepped_like_slab(*, n_layers: int = 3, terraces: int = 2) -> Atoms:
    """Each crystallographic layer split across `terraces` z levels.

    Mirrors what ASE's `fcc211` does to layer detection: the terraces of one
    crystallographic layer sit at different heights, so seed-anchored
    z-level detection finds `n_layers * terraces` levels that must be
    coalesced back into `n_layers`.
    """
    positions: list[list[float]] = []
    step = LAYER_SPACING_A / (terraces + 1)
    for layer in range(n_layers):
        for terrace in range(terraces):
            z = 10.0 + layer * LAYER_SPACING_A + terrace * step
            for i in range(2):
                positions.append([i * IN_PLANE_A, terrace * IN_PLANE_A, z])
    n = len(positions)
    cell = [
        [2 * IN_PLANE_A, 0.0, 0.0],
        [0.0, terraces * IN_PLANE_A, 0.0],
        [0.0, 0.0, 20.0 + n_layers * LAYER_SPACING_A],
    ]
    return Atoms(
        symbols=["Ni"] * n,
        positions=np.array(positions, dtype=float),
        cell=cell,
        pbc=[True, True, False],
    )


def write_structure(results_root: Path, node_id: str, atoms: Atoms) -> str:
    portable = portable_from_ase(atoms)
    directory = results_root / "nodes" / node_id / "structures"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{portable.structure_id}.json").write_text(
        portable.model_dump_json()
    )
    return portable.structure_id


class SyntheticCampaign:
    """Accumulates hand-built nodes and their results, then writes both."""

    def __init__(self, root: Path, config: ProductionCampaignConfig) -> None:
        self.root = root
        self.config = config
        self.plan_root = root / "campaign"
        self.results_root = root / "results"
        self.nodes: list[WorkflowNodeSpec] = []
        self.results: dict[str, tuple[str, str, dict[str, Atoms]]] = {}

    def add_node(
        self,
        *,
        hypothesis_key: str,
        stage: str,
        node_kind: str,
        workflow_kind: str,
        upstream: list[WorkflowNodeSpec] | None = None,
        workflow_params: dict[str, Any] | None = None,
        materialization_recipe: dict[str, Any] | None = None,
        **provenance: Any,
    ) -> WorkflowNodeSpec:
        node = build_node(
            hypothesis_key=hypothesis_key,
            stage=stage,  # type: ignore[arg-type]
            node_kind=node_kind,  # type: ignore[arg-type]
            workflow_kind=workflow_kind,  # type: ignore[arg-type]
            upstream_node_ids=[n.node_id for n in (upstream or [])],
            workflow_params=workflow_params or {},
            materialization_recipe=materialization_recipe,
            task_name="oc25",
            **provenance,
        )
        self.nodes.append(node)
        return node

    def record(
        self,
        node: WorkflowNodeSpec,
        *,
        state: str = "success",
        produced: dict[str, Atoms] | None = None,
        failure_class: str = "none",
    ) -> None:
        """Attach a node result, labelling every produced member by key."""
        self.results[node.node_id] = (state, failure_class, produced or {})

    def write(self, *, surface_config_path: Path) -> None:
        empty = self.root / "ensembles"
        (empty / "bulk").mkdir(parents=True, exist_ok=True)
        (empty / "surface").mkdir(parents=True, exist_ok=True)
        store.write_campaign_plan(
            root=self.plan_root,
            plan=CampaignPlan(nodes=self.nodes),
            config=self.config,
            config_path=None,
            bulk_root=empty / "bulk",
            surface_root=empty / "surface",
            surface_config_path=surface_config_path,
            force=True,
        )
        by_id = {node.node_id: node for node in self.nodes}
        for node_id, (state, failure_class, produced) in self.results.items():
            node = by_id[node_id]
            labels: dict[str, str] = {}
            for label, atoms in produced.items():
                labels[label] = write_structure(self.results_root, node_id, atoms)
            write_node_result(
                self.results_root,
                NodeResult(
                    node_id=node_id,
                    hypothesis_key=node.hypothesis_key,
                    stage=node.stage,
                    node_kind=node.node_kind,
                    workflow_kind=node.workflow_kind,
                    state=state,  # type: ignore[arg-type]
                    failure_class=failure_class,  # type: ignore[arg-type]
                    produced_structure_ids=sorted(set(labels.values())),
                    diagnostics_json=json.dumps(
                        {"structure_labels": labels}, sort_keys=True
                    ),
                    resolved_calculation_id=f"calc-{node_id[:8]}",
                ),
            )
