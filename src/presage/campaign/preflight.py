"""Cluster preflight: verify a compute environment BEFORE submitting.

Compute nodes are assumed to have NO Internet access, so the gated
`uma-s-1p2p1` checkpoint must already be cached in a shared filesystem. The
intended sequence is:

    1. On a LOGIN node (which does have Internet, and where you have run
       `hf auth login` yourself):

           export HF_HOME=/shared/project/hf
           export HF_HUB_CACHE=/shared/project/hf/hub
           uv run presage campaign preflight --mode login --device cpu

       This downloads and caches the checkpoint into the shared path.

    2. Point the cluster profile's `environment.env` at the same paths and
       set `HF_HUB_OFFLINE=1`.

    3. On an interactive GPU node:

           uv run presage campaign preflight --mode gpu --device cuda

       This verifies CUDA, the cached checkpoint, both task calculators,
       and that the results filesystem is writable.

THIS LOADS THE REAL GATED MODEL and is therefore never exercised by the
normal test suite: `presage.uma.provider` is imported lazily inside the
check that needs it. PRESAGE never reads, stores or prints a Hugging Face
token; authentication is entirely the user's own `hf auth login` session.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from presage.campaign.config import ProductionCampaignConfig
from presage.campaign.environment import (
    check_environment_consistency,
    environment_manifest,
)

PreflightMode = Literal["login", "gpu", "offline"]

# Environment variables that may point at a shared model cache. Values are
# reported so a misconfiguration is visible; tokens are never among them.
_CACHE_VARIABLES: tuple[str, ...] = ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME")
_SECRET_SUBSTRINGS: tuple[str, ...] = ("TOKEN", "SECRET", "PASSWORD", "KEY")


@dataclass
class PreflightCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class PreflightReport:
    mode: PreflightMode
    checks: list[PreflightCheck] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(check.passed for check in self.checks)

    def add(self, name: str, passed: bool, detail: str) -> None:
        self.checks.append(PreflightCheck(name, passed, detail))


def cache_environment() -> dict[str, str | None]:
    """Report cache paths only -- never anything token-shaped."""
    reported: dict[str, str | None] = {
        name: os.environ.get(name) for name in _CACHE_VARIABLES
    }
    reported["HF_HUB_OFFLINE"] = os.environ.get("HF_HUB_OFFLINE")
    for name in list(reported):
        if any(secret in name.upper() for secret in _SECRET_SUBSTRINGS):
            del reported[name]
    return reported


def run_preflight(
    *,
    config: ProductionCampaignConfig,
    mode: PreflightMode,
    device: str,
    results_root: Path,
    load_model: bool = True,
) -> PreflightReport:
    """Run every preflight check, collecting failures rather than raising.

    `load_model=False` exercises everything except the gated download, so
    the structure of this function can be tested without a checkpoint.
    """
    report = PreflightReport(mode=mode)
    manifest = environment_manifest()
    report.environment = {**manifest, "cache_paths": cache_environment()}

    problems = check_environment_consistency(
        manifest, require_cuda=(mode == "gpu" and device == "cuda")
    )
    report.add(
        "environment_consistent_with_frozen_campaign",
        not problems,
        "; ".join(problems)
        if problems
        else (
            "installed environment matches the frozen campaign expectations "
            "(install with `uv sync --frozen`)"
        ),
    )

    report.add(
        "python_imports",
        True,
        f"python {manifest['python_version']}, presage "
        f"{manifest['packages'].get('presage')}, fairchem-core "
        f"{manifest['packages'].get('fairchem-core')}, ase "
        f"{manifest['packages'].get('ase')}",
    )

    cuda_available = bool(manifest.get("cuda_available"))
    if mode == "gpu":
        report.add(
            "cuda_available",
            cuda_available,
            f"torch.cuda.is_available()={cuda_available}, "
            f"gpu={manifest.get('gpu_name')}, "
            f"cuda_runtime={manifest.get('cuda_runtime_version')}",
        )
        report.add(
            "device_matches_campaign",
            device == config.uma.production_device,
            f"requested device {device!r}, campaign production device "
            f"{config.uma.production_device!r}",
        )

    writable, detail = _check_writable(results_root)
    report.add("results_filesystem_writable", writable, detail)

    if load_model:
        _check_model(report, config=config, device=device)
    else:
        report.add(
            "checkpoint_and_calculators",
            True,
            "skipped (load_model=False): no gated checkpoint was loaded",
        )
    return report


def _check_writable(results_root: Path) -> tuple[bool, str]:
    try:
        results_root.mkdir(parents=True, exist_ok=True)
        probe = results_root / ".presage_preflight_probe"
        probe.write_text("ok")
        probe.unlink()
    except OSError as exc:
        return False, f"cannot write to {results_root}: {exc}"
    return True, f"{results_root} is writable"


def _check_model(
    report: PreflightReport, *, config: ProductionCampaignConfig, device: str
) -> None:
    """Load the checkpoint and build BOTH task calculators.

    Imported lazily so nothing here is touched by a plain `campaign build`
    or by the test suite.
    """
    try:
        from presage.uma.provider import get_provider

        provider = get_provider(config.uma.checkpoint)
        _predictor, resolved = provider.get_predictor(
            device=device, inference_settings=config.uma.inference_settings
        )
        report.add(
            "checkpoint_loads_from_cache",
            True,
            f"{config.uma.checkpoint} loaded on {resolved} with "
            f"inference_settings={config.uma.inference_settings}",
        )
    except Exception as exc:  # noqa: BLE001 - preflight reports, never crashes
        report.add(
            "checkpoint_loads_from_cache",
            False,
            f"{type(exc).__name__}: {exc}. On a compute node this usually means "
            "the checkpoint is not in the shared cache: run the login-node "
            "preflight first.",
        )
        return

    for label, task in (
        ("omat_calculator", config.uma.bulk_task),
        ("oc25_calculator", config.uma.interface_task),
    ):
        try:
            provider.get_calculator(
                task_name=task,
                device=device,
                inference_settings=config.uma.inference_settings,
            )
            report.add(label, True, f"{task} calculator constructed")
        except Exception as exc:  # noqa: BLE001
            report.add(label, False, f"{type(exc).__name__}: {exc}")
