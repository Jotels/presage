"""Optional Weights & Biases telemetry for HPC observability.

W&B IS TELEMETRY ONLY. The authoritative campaign state is always the
PRESAGE filesystem: node result records, completion markers, manifests and
typed result files. Nothing here may ever:

    - fail a scientific calculation
    - change a workflow node state or retry decision
    - change a workflow node ID or a CalculationSpec ID

Every call into the W&B SDK is therefore wrapped so that ANY exception --
import failure, auth failure, network failure, SDK bug -- is swallowed and
recorded locally instead of propagating. `mode="disabled"` short-circuits
before the SDK is imported at all, so the default configuration needs
neither the package nor a network.

Compute nodes are assumed to have no Internet, so the example HPC profile
uses `mode="offline"`: runs are written to a local directory below the
runtime root (never into the source-controlled plan directory) and synced
later from a login node with `wandb sync <dir>`.

API keys are never stored in repository configuration and never printed;
online mode authenticates through W&B's normal environment variables.
"""

from __future__ import annotations

import logging
from types import TracebackType
from typing import Any

from presage.campaign.config import WandbConfig

logger = logging.getLogger(__name__)

# Execution provenance that is useful to see in a dashboard but must never
# reach a scientific identity. Listed explicitly so the separation is
# testable rather than merely asserted.
EXECUTION_PROVENANCE_FIELDS: tuple[str, ...] = (
    "slurm_job_id",
    "slurm_array_task_id",
    "hostname",
    "gpu_name",
    "resource_class",
    "bundle_id",
    "wall_time_s",
)


class TelemetryRun:
    """A best-effort telemetry session.

    Usable as a context manager. When disabled, or when anything at all
    goes wrong, it degrades to a silent no-op that still satisfies the
    whole interface.
    """

    def __init__(self, config: WandbConfig, *, run_name: str, tags: list[str]) -> None:
        self.config = config
        self.run_name = run_name
        self.tags = tags
        self.active = False
        self.failure: str | None = None
        self._run: Any = None

    def __enter__(self) -> TelemetryRun:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.finish()

    def start(self) -> None:
        if self.config.mode == "disabled":
            return
        try:
            import wandb  # noqa: PLC0415 - optional dependency, imported lazily

            self._run = wandb.init(
                project=self.config.project,
                entity=self.config.entity,
                group=self.config.group,
                dir=self.config.directory,
                name=self.run_name,
                tags=self.tags,
                mode=self.config.mode,
                reinit=True,
            )
            self.active = True
        except Exception as exc:  # noqa: BLE001 - telemetry may never fail a run
            self.failure = f"{type(exc).__name__}: {exc}"
            self.active = False
            logger.warning(
                "W&B telemetry unavailable (%s); continuing. Campaign state is "
                "unaffected: the filesystem records remain authoritative.",
                self.failure,
            )

    def log(self, payload: dict[str, Any]) -> None:
        """Log one metrics/metadata payload. Never raises."""
        if not self.active or self._run is None:
            return
        try:
            self._run.log(payload)
        except Exception as exc:  # noqa: BLE001 - telemetry may never fail a run
            self.failure = f"{type(exc).__name__}: {exc}"
            self.active = False
            logger.warning("W&B log failed (%s); continuing.", self.failure)

    def finish(self) -> None:
        if self._run is None:
            return
        try:
            self._run.finish()
        except Exception as exc:  # noqa: BLE001 - telemetry may never fail a run
            self.failure = f"{type(exc).__name__}: {exc}"
            logger.warning("W&B finish failed (%s); continuing.", self.failure)
        finally:
            self.active = False
            self._run = None


def node_telemetry_payload(
    *,
    campaign_name: str,
    manifest_sha256: str | None,
    git_commit: str | None,
    node: Any,
    status: str,
    resolved_calculation_id: str | None = None,
    execution: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the standard per-node telemetry payload.

    Scientific identity (node ID, resolved calculation ID, stage, task,
    composition) is logged for traceability; Slurm IDs and hardware are
    logged as clearly-labelled execution provenance. Logging them changes
    nothing about them.
    """
    payload: dict[str, Any] = {
        "campaign_name": campaign_name,
        "campaign_manifest_sha256": manifest_sha256,
        "git_commit": git_commit,
        "node_id": getattr(node, "node_id", None),
        "hypothesis_key": getattr(node, "hypothesis_key", None),
        "stage": getattr(node, "stage", None),
        "node_kind": getattr(node, "node_kind", None),
        "workflow_kind": getattr(node, "workflow_kind", None),
        "task": getattr(node, "task_name", None),
        "family": getattr(node, "family", None),
        "subtype": getattr(node, "subtype", None),
        "facet_label": getattr(node, "facet_label", None),
        "nominal_x_Mo": getattr(node, "nominal_x_Mo", None),
        "n_atoms": getattr(node, "estimated_atoms", None),
        # The ACTUAL calculation ID produced by this run when the caller
        # knows it. The node's own field is null for every dynamic node, so
        # falling back to it alone would log nothing useful for most of the
        # campaign.
        "resolved_calculation_id": (
            resolved_calculation_id
            if resolved_calculation_id is not None
            else getattr(node, "resolved_calculation_id", None)
        ),
        "status": status,
    }
    for key, value in (execution or {}).items():
        payload[f"execution/{key}"] = value
    for key, value in (metrics or {}).items():
        payload[f"metrics/{key}"] = value
    return payload
