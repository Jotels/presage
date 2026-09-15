"""Resource classing, deterministic work units, and execution bundling.

Everything in this module is SCHEDULING, not science. A resource class
picks a Slurm partition and walltime request; a bundle decides how many
compatible calculations one GPU worker runs sequentially so the loaded UMA
predictor is reused. Neither ever reaches a workflow node ID:

    changing bundle size  ->  identical node IDs, identical results

which `tests/test_campaign_slurm.py` asserts directly.

WORK UNITS are a transparent upper bound on force evaluations, derived
from the frozen protocol (max optimizer steps, MD steps, NEB image steps).
They are deliberately NOT GPU-hours: turning work units into wall time
requires a measured benchmark on the actual cluster, and without one this
campaign refuses to report a GPU-hour number at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from presage.campaign.config import ProductionCampaignConfig, ResourceClassRule
from presage.campaign.nodes import WorkflowNodeSpec


def assign_resource_class(
    node: WorkflowNodeSpec, config: ProductionCampaignConfig
) -> str:
    """Pick a resource class from the node's physics and size.

    Rules are evaluated in declaration order, so the config file reads as a
    priority list. Matching is on workflow kind, task and atom count only
    -- never on anything cluster-specific.
    """
    rules: list[ResourceClassRule] = config.resources.classes
    atoms = node.estimated_atoms

    for rule in rules:
        if rule.workflow_kinds is not None:
            if node.workflow_kind in rule.workflow_kinds:
                if rule.task is None or rule.task == node.task_name:
                    return rule.name
            continue
        if rule.task is not None and rule.task != node.task_name:
            continue
        if not node.is_gpu_workflow:
            continue
        if rule.max_atoms is not None:
            if atoms is None or atoms > rule.max_atoms:
                continue
        return rule.name
    return config.resources.default_class


def estimate_force_evaluations(
    node: WorkflowNodeSpec, config: ProductionCampaignConfig
) -> int:
    """Deterministic UPPER BOUND on force evaluations for one node.

    Relaxations are charged their full `max_steps` budget: a converged
    relaxation costs less, but an upper bound is the only defensible number
    to plan a first campaign against.
    """
    units = config.work_units
    params = node.workflow_params

    if node.workflow_kind == "single_point":
        return units.single_point_evaluations
    if node.workflow_kind == "relaxation":
        max_steps = int(params.get("max_steps", 0))
        return max_steps * units.relaxation_evaluations_per_step
    if node.workflow_kind == "melt_quench_md":
        total_steps = int(params.get("total_md_steps", 0))
        return total_steps * units.md_evaluations_per_step
    if node.workflow_kind == "neb":
        preclimb = int(params.get("preclimb", {}).get("max_steps", 0))
        climbing = int(params.get("climbing", {}).get("max_steps", 0))
        images = units.neb_moving_images
        return (preclimb + climbing) * images * units.neb_evaluations_per_image_step
    # Materialization and descriptor extraction are CPU-side: no model
    # evaluation at all.
    return 0


@dataclass
class ExecutionBundle:
    """A group of nodes one array task executes SEQUENTIALLY.

    Sequential is load-bearing: one worker process owns exactly one UMA
    predictor and evaluates it one structure at a time. PRESAGE never
    shares a predictor between threads and never runs concurrent inference
    inside a process.
    """

    bundle_id: str
    stage: str
    resource_class: str
    node_ids: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.node_ids)


def bundle_nodes(
    nodes: list[WorkflowNodeSpec],
    *,
    bundle_sizes: dict[str, int],
    one_workflow_per_task: frozenset[str] | set[str] | tuple[str, ...] = (),
    default_bundle_size: int = 1,
) -> list[ExecutionBundle]:
    """Group nodes into execution bundles, deterministically.

    Nodes are grouped by (stage, resource class) and then chunked in
    node-ID order, so the same plan and the same profile always produce the
    same bundles. MD and NEB resource classes are forced to one workflow
    per array task.
    """
    per_group: dict[tuple[str, str], list[str]] = {}
    for node in sorted(nodes, key=lambda n: n.node_id):
        resource_class = node.resource_class or "unassigned"
        per_group.setdefault((node.stage, resource_class), []).append(node.node_id)

    bundles: list[ExecutionBundle] = []
    for (stage, resource_class), node_ids in sorted(per_group.items()):
        if resource_class in one_workflow_per_task:
            size = 1
        else:
            size = max(1, int(bundle_sizes.get(resource_class, default_bundle_size)))
        for index in range(0, len(node_ids), size):
            chunk = node_ids[index : index + size]
            bundles.append(
                ExecutionBundle(
                    bundle_id=f"{stage}-{resource_class}-{len(bundles):05d}",
                    stage=stage,
                    resource_class=resource_class,
                    node_ids=chunk,
                )
            )
    return bundles


def atom_count_bins(counts: list[int]) -> dict[str, int]:
    """Coarse atom-count histogram used by the estimate report."""
    edges = ((0, 40), (41, 64), (65, 96), (97, 128), (129, 192), (193, 10**9))
    bins: dict[str, int] = {}
    for low, high in edges:
        label = f"{low}-{high}" if high < 10**9 else f"{low}+"
        bins[label] = sum(1 for value in counts if low <= value <= high)
    return bins
