"""On-disk contract for the static pre-HPC campaign plan.

    <campaign_root>/
        workflow_nodes.csv
        workflow_nodes.parquet
        dependencies.csv
        descriptor_contract.json
        resource_summary.json
        generation_issues.csv
        campaign_manifest.json     # written LAST, completion marker

These are small, deterministic PLANNING artifacts and are meant to be
source-controlled, exactly like the PR3/PR4 ensemble tables. Actual GPU
result directories, Hugging Face caches, Slurm logs, benchmark output and
local cluster profiles are runtime artifacts and are deliberately NOT.

`campaign_manifest.json` is written last, so a directory without it is an
incomplete write and is safe to regenerate -- the same completion-marker
discipline PR2 uses for `result.json`.
"""

from __future__ import annotations

import json
import platform
import shutil
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel

from presage.calc.io import assert_safe_output_root
from presage.campaign.config import ProductionCampaignConfig
from presage.campaign.descriptors import (
    DESCRIPTOR_CONTRACT_VERSION,
    all_descriptors,
)
from presage.campaign.nodes import (
    CAMPAIGN_SCHEMA_VERSION,
    CampaignGenerationIssue,
    NodeDependency,
    WorkflowNodeSpec,
)
from presage.campaign.plan import CampaignPlan
from presage.campaign.resources import atom_count_bins
from presage.ingest.hashing import sha256_file

MANIFEST_FILENAME = "campaign_manifest.json"
NODES_CSV = "workflow_nodes.csv"
NODES_PARQUET = "workflow_nodes.parquet"
DEPENDENCIES_CSV = "dependencies.csv"
DESCRIPTOR_CONTRACT_JSON = "descriptor_contract.json"
RESOURCE_SUMMARY_JSON = "resource_summary.json"
ISSUES_CSV = "generation_issues.csv"

_PLAN_FILES: tuple[str, ...] = (
    NODES_CSV,
    NODES_PARQUET,
    DEPENDENCIES_CSV,
    DESCRIPTOR_CONTRACT_JSON,
    RESOURCE_SUMMARY_JSON,
    ISSUES_CSV,
)

# Upstream artifacts whose content the manifest pins. Changing any of them
# invalidates the plan, which the audit detects by rehashing.
_BULK_SOURCE_FILES: tuple[str, ...] = ("generation_manifest.json", "structures.csv")
_SURFACE_SOURCE_FILES: tuple[str, ...] = (
    "generation_manifest.json",
    "surface_structures.csv",
    "adsorption_sites.csv",
)


class CampaignPlanExistsError(RuntimeError):
    """Raised when a completed plan exists and `force` was not given."""


def manifest_path(root: Path) -> Path:
    return root / MANIFEST_FILENAME


def has_completed_plan(root: Path) -> bool:
    return manifest_path(root).is_file()


def _frame(records: list[Any], model: type[BaseModel]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=list(model.model_fields))
    rows = []
    for record in records:
        payload = record.model_dump(mode="json")
        # List-valued columns are stored as canonical JSON so a CSV
        # round-trip is exact rather than a Python repr that has to be
        # guessed back into a list.
        for key, value in payload.items():
            if isinstance(value, list):
                payload[key] = json.dumps(value, separators=(",", ":"))
        rows.append(payload)
    return pd.DataFrame(rows)


def _portable(path: Path) -> str:
    """Repo-relative where possible, so a plan is not tied to one machine."""
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for distribution in (
        "presage",
        "ase",
        "fairchem-core",
        "torch",
        "numpy",
        "pandas",
        "pymatgen",
        "pymatgen-core",
        "icet",
    ):
        try:
            versions[distribution] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:  # pragma: no cover
            versions[distribution] = "unknown"
    return versions


def _source_hashes(root: Path, names: tuple[str, ...]) -> dict[str, str]:
    return {name: sha256_file(root / name) for name in names if (root / name).is_file()}


def descriptor_contract_payload() -> dict[str, Any]:
    definitions = all_descriptors()
    return {
        "descriptor_contract_version": DESCRIPTOR_CONTRACT_VERSION,
        "cross_task_energy_differences_allowed": False,
        "policy": (
            "An OC25 energy is never subtracted from an OMat energy. Absolute "
            "adsorption / CHE free energies are deliberately undefined until a "
            "separately reviewed OC25 atomic-reference convention exists."
        ),
        "safety_classes": {
            "reference_safe": (
                "same-task, same-composition, same-cell difference; no external "
                "reference enters"
            ),
            "task_consistent_proxy": (
                "reference derived entirely within one task, but a model proxy "
                "rather than a rigorous thermodynamic potential"
            ),
            "relative_only": (
                "carries an unknown species-dependent reference offset; "
                "comparable only between equal added stoichiometries"
            ),
            "undefined_without_reference": (
                "deliberately not computed; the reason is recorded"
            ),
        },
        "descriptors": [d.model_dump(mode="json") for d in definitions],
    }


def resource_summary_payload(
    plan: CampaignPlan, config: ProductionCampaignConfig
) -> dict[str, Any]:
    nodes = plan.nodes
    gpu_nodes = [n for n in nodes if n.is_gpu_workflow]
    atoms = [n.estimated_atoms for n in gpu_nodes if n.estimated_atoms is not None]
    by_class: Counter[str] = Counter(n.resource_class or "unassigned" for n in nodes)
    evaluations: Counter[str] = Counter()
    for node in nodes:
        evaluations[node.resource_class or "unassigned"] += (
            node.estimated_force_evaluations or 0
        )
    return {
        "resource_classes": {
            rule.name: {
                "gpu": rule.gpu,
                "task": rule.task,
                "max_atoms": rule.max_atoms,
                "workflow_kinds": rule.workflow_kinds,
                "node_count": by_class.get(rule.name, 0),
                "upper_bound_force_evaluations": evaluations.get(rule.name, 0),
            }
            for rule in config.resources.classes
        },
        "nodes_by_stage": dict(sorted(Counter(n.stage for n in nodes).items())),
        "nodes_by_kind": dict(sorted(Counter(n.node_kind for n in nodes).items())),
        "nodes_by_workflow_kind": dict(
            sorted(Counter(n.workflow_kind for n in nodes).items())
        ),
        "nodes_by_task": dict(
            sorted(Counter(str(n.task_name) for n in nodes if n.task_name).items())
        ),
        "gpu_node_count": len(gpu_nodes),
        "cpu_node_count": len(nodes) - len(gpu_nodes),
        "atom_count_bins": atom_count_bins(atoms),
        "upper_bound_force_evaluations_total": sum(
            n.estimated_force_evaluations or 0 for n in nodes
        ),
        "gpu_hours_estimate": None,
        "gpu_hours_estimate_status": (
            "unavailable_without_benchmark_calibration: work units are a "
            "deterministic force-evaluation upper bound, not wall time. Run "
            "`presage campaign benchmark-build`, execute the benchmark on the "
            "target cluster, then re-run `presage campaign estimate "
            "--benchmark-root ...`."
        ),
    }


def write_campaign_plan(
    *,
    root: Path,
    plan: CampaignPlan,
    config: ProductionCampaignConfig,
    config_path: Path | None,
    bulk_root: Path,
    surface_root: Path,
    bulk_config_path: Path | None = None,
    surface_config_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Write the full plan contract; returns the manifest."""
    assert_safe_output_root(root)
    if has_completed_plan(root) and not force:
        raise CampaignPlanExistsError(
            f"A completed campaign plan already exists at {root}. Pass --force "
            "to regenerate it."
        )
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    nodes_frame = _frame(plan.nodes, WorkflowNodeSpec)
    nodes_frame.to_csv(root / NODES_CSV, index=False)
    nodes_frame.to_parquet(root / NODES_PARQUET, index=False)
    _frame(plan.dependencies, NodeDependency).to_csv(
        root / DEPENDENCIES_CSV, index=False
    )
    _frame(plan.issues, CampaignGenerationIssue).to_csv(root / ISSUES_CSV, index=False)
    (root / DESCRIPTOR_CONTRACT_JSON).write_text(
        json.dumps(descriptor_contract_payload(), indent=2, sort_keys=True)
    )
    (root / RESOURCE_SUMMARY_JSON).write_text(
        json.dumps(resource_summary_payload(plan, config), indent=2, sort_keys=True)
    )

    issue_severities = Counter(i.severity for i in plan.issues)
    manifest: dict[str, Any] = {
        "campaign_schema_version": CAMPAIGN_SCHEMA_VERSION,
        "campaign_name": config.campaign_name,
        "generated_at": datetime.now(UTC).isoformat(),
        "config_path": _portable(config_path) if config_path else None,
        "config_sha256": sha256_file(config_path) if config_path else None,
        "config_schema_version": config.schema_version,
        "bulk_ensemble_root": _portable(bulk_root),
        "bulk_source_sha256": _source_hashes(bulk_root, _BULK_SOURCE_FILES),
        "surface_ensemble_root": _portable(surface_root),
        "surface_source_sha256": _source_hashes(surface_root, _SURFACE_SOURCE_FILES),
        "bulk_config_path": _portable(bulk_config_path) if bulk_config_path else None,
        "bulk_config_sha256": (
            sha256_file(bulk_config_path) if bulk_config_path else None
        ),
        "surface_config_path": (
            _portable(surface_config_path) if surface_config_path else None
        ),
        "surface_config_sha256": (
            sha256_file(surface_config_path) if surface_config_path else None
        ),
        # --- Load-bearing contract flags ---
        "experiment_table_read": False,
        "her_performance_labels_used": False,
        "cross_task_energy_differences_allowed": False,
        "uma_calculations_performed": False,
        "checkpoint": config.uma.checkpoint,
        "inference_settings": config.uma.inference_settings,
        "bulk_task": config.uma.bulk_task,
        "interface_task": config.uma.interface_task,
        "production_device": config.uma.production_device,
        # --- Plan scale ---
        "n_nodes": len(plan.nodes),
        "n_dependencies": len(plan.dependencies),
        "n_static_resolved_nodes": sum(
            1 for n in plan.nodes if n.resolved_calculation_id is not None
        ),
        "n_dynamic_nodes": sum(
            1 for n in plan.nodes if n.resolved_calculation_id is None
        ),
        "nodes_by_stage": dict(sorted(Counter(n.stage for n in plan.nodes).items())),
        "nodes_by_kind": dict(sorted(Counter(n.node_kind for n in plan.nodes).items())),
        "nodes_by_task": dict(
            sorted(Counter(str(n.task_name) for n in plan.nodes if n.task_name).items())
        ),
        "n_issues": len(plan.issues),
        "issues_by_severity": dict(sorted(issue_severities.items())),
        "issues_by_code": dict(
            sorted(Counter(i.issue_code for i in plan.issues).items())
        ),
        "descriptor_contract_version": DESCRIPTOR_CONTRACT_VERSION,
        "package_versions": package_versions(),
    }
    manifest["output_sha256"] = {
        name: sha256_file(root / name)
        for name in _PLAN_FILES
        if (root / name).is_file()
    }
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def read_manifest(root: Path) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(manifest_path(root).read_text())
    return payload


def manifest_sha256(root: Path) -> str:
    """SHA256 of the actual `campaign_manifest.json` bytes -- NOT the config
    hash it happens to also record. Used purely as telemetry provenance."""
    return sha256_file(manifest_path(root))


class RuntimeConfigMismatchError(RuntimeError):
    """The runtime worker is about to run different physics than the plan.

    Raised BEFORE any model loading. `run-bundle` treats it as a loud,
    terminal configuration error -- never a silent fallback to whatever
    default config happens to exist in the checkout.
    """


def _resolve_recorded_or_override(
    *,
    recorded_path: str | None,
    recorded_sha256: str | None,
    override: Path | None,
    label: str,
) -> Path:
    """Return the ONE file that is both available and hash-identical to
    what the plan was built with.

    An explicit override is accepted only if its content matches the
    recorded hash exactly -- a different path with the same bytes is fine,
    a different path (or the same path with edited content) is not.
    """
    if recorded_sha256 is None:
        if override is None:
            raise RuntimeConfigMismatchError(
                f"the campaign plan recorded no {label}; pass an explicit "
                "override to execute this plan"
            )
        return override

    if override is not None:
        if not override.is_file():
            raise RuntimeConfigMismatchError(
                f"--{label.replace(' ', '-')} does not exist: {override}"
            )
        override_hash = sha256_file(override)
        if override_hash != recorded_sha256:
            raise RuntimeConfigMismatchError(
                f"the given {label} ({override}) has sha256={override_hash}, "
                f"but the plan was built from a {label} with "
                f"sha256={recorded_sha256}. A workflow node ID was computed "
                "from the ORIGINAL config's content; executing it under "
                "different settings would run different physics under the "
                "same precomputed node ID. Use the exact config the plan "
                "was built with, or a byte-identical copy of it."
            )
        return override

    if not recorded_path:
        raise RuntimeConfigMismatchError(
            f"the campaign plan recorded a {label} hash but no path for it; "
            "pass an explicit override whose content matches "
            f"sha256={recorded_sha256}"
        )
    recorded = Path(recorded_path)
    if not recorded.is_file():
        raise RuntimeConfigMismatchError(
            f"the plan's recorded {label} is not available at {recorded} "
            "in this checkout (run from the repository root the plan was "
            f"built from, or pass an explicit override matching "
            f"sha256={recorded_sha256})"
        )
    actual_hash = sha256_file(recorded)
    if actual_hash != recorded_sha256:
        raise RuntimeConfigMismatchError(
            f"{label} at {recorded} has CHANGED since this plan was built "
            f"(recorded sha256={recorded_sha256}, on-disk sha256={actual_hash}). "
            "Someone edited scientific settings after the plan was "
            "generated. Refusing to execute this plan's precomputed "
            "workflow node IDs under different physics -- regenerate the "
            "plan from the new config, or restore the original config."
        )
    return recorded


def resolve_runtime_configs(
    *,
    root: Path,
    config_override: Path | None,
    surface_config_override: Path | None,
    bulk_root_override: Path | None,
) -> tuple[Path, Path, Path]:
    """Resolve the EXACT config, surface config and bulk ensemble the plan
    at `root` was built from, verifying every content hash against the
    manifest before any model is loaded.

    This is the load-bearing guarantee that a worker executes the physics
    the plan's workflow node IDs were actually computed from -- not merely
    whichever default config happens to exist in the current checkout. An
    explicit override is accepted only when it is byte-identical to what
    the manifest recorded. Raises `RuntimeConfigMismatchError` (never a
    silent fallback) on any mismatch or missing file.
    """
    manifest = read_manifest(root)

    config_path = _resolve_recorded_or_override(
        recorded_path=manifest.get("config_path"),
        recorded_sha256=manifest.get("config_sha256"),
        override=config_override,
        label="production campaign config",
    )
    surface_config_path = _resolve_recorded_or_override(
        recorded_path=manifest.get("surface_config_path"),
        recorded_sha256=manifest.get("surface_config_sha256"),
        override=surface_config_override,
        label="surface ensemble config",
    )

    recorded_bulk_root = manifest.get("bulk_ensemble_root")
    bulk_root = bulk_root_override or (
        Path(recorded_bulk_root) if recorded_bulk_root else None
    )
    if bulk_root is None:
        raise RuntimeConfigMismatchError(
            "the campaign plan recorded no bulk_ensemble_root and no "
            "--bulk-root was given"
        )
    recorded_bulk_hashes = manifest.get("bulk_source_sha256") or {}
    if recorded_bulk_hashes:
        actual_bulk_hashes = _source_hashes(bulk_root, _BULK_SOURCE_FILES)
        if actual_bulk_hashes != recorded_bulk_hashes:
            raise RuntimeConfigMismatchError(
                f"the bulk ensemble at {bulk_root} does not match the "
                "plan's recorded source hashes "
                f"(recorded={recorded_bulk_hashes}, actual={actual_bulk_hashes}). "
                "Refusing to execute this plan against a different bulk "
                "ensemble than the one it was built from."
            )
    return config_path, surface_config_path, bulk_root


def read_nodes(root: Path) -> list[WorkflowNodeSpec]:
    """Reload every node, revalidating each ID against its own content."""
    frame = pd.read_csv(root / NODES_CSV)
    nodes: list[WorkflowNodeSpec] = []
    for row in frame.to_dict("records"):
        payload = {
            key: (None if isinstance(value, float) and pd.isna(value) else value)
            for key, value in row.items()
        }
        upstream = payload.get("upstream_node_ids")
        payload["upstream_node_ids"] = (
            json.loads(upstream) if isinstance(upstream, str) else []
        )
        nodes.append(WorkflowNodeSpec.model_validate(payload))
    return nodes


def read_dependencies(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / DEPENDENCIES_CSV)


def read_issues(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / ISSUES_CSV)
