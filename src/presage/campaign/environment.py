"""Environment provenance for reproducible HPC execution.

`pyproject.toml` + `uv.lock` are the authoritative dependency definition,
and installation on the cluster is

    uv sync --frozen

PRESAGE deliberately does not hand-maintain a second requirements file that
could drift. Where a cluster cannot use uv directly, `requirements-hpc.txt`
is GENERATED from the lock and installed in two steps:

    uv export --frozen --no-dev --no-emit-project -o requirements-hpc.txt
    python -m pip install --require-hashes -r requirements-hpc.txt
    python -m pip install --no-deps -e .

The second pip call is required: `--no-emit-project` excludes PRESAGE
itself from the export (a project cannot hash-pin itself), so without it
the dependencies would be installed but the `presage` command would not
exist. `--no-deps` adds only the package, leaving every pinned dependency
exactly as installed.

The production campaign requires Python **3.11.x** -- any patch release in
the 3.11 series, matching `pyproject.toml`'s `requires-python =
">=3.11,<3.12"`. PRESAGE does not assume a Slurm cluster exposes any exact
patch release (e.g. 3.11.15): the HPC contract is the major.minor series
only. `.python-version` pins the LOCAL developer environment to the same
series for convenience (so `uv run` picks a consistent interpreter on a
laptop); it is not itself an HPC scientific requirement, and a cluster
running a different 3.11.x patch is fully compliant.

The actual interpreter patch version in use is always recorded as
EXECUTION PROVENANCE (`python_version` in the environment manifest), never
as a pass/fail requirement -- see `check_environment_consistency`.

Every production worker records an environment manifest alongside its
results. Torch/CUDA/GPU details, and the exact Python patch release, are
EXECUTION provenance: they are recorded so a result can be traced, and they
never enter a workflow node ID or a CalculationSpec ID.
"""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

# The HPC scientific requirement: major.minor series only. Never compared
# against a patch release -- a cluster's Python 3.11.9 is as valid as a
# laptop's 3.11.15.
PRODUCTION_PYTHON_SERIES = "3.11"

_TRACKED_DISTRIBUTIONS: tuple[str, ...] = (
    "presage",
    "fairchem-core",
    "torch",
    "ase",
    "numpy",
    "pandas",
    "pymatgen",
    "pymatgen-core",
    "icet",
)


def _distribution_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


def git_commit_sha(repo_root: Path | None = None) -> str | None:
    """Current commit SHA, or None outside a git checkout.

    Never raises: environment capture must not be able to fail a
    calculation.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def torch_environment() -> dict[str, Any]:
    """Torch/CUDA/GPU facts, if torch is importable.

    Importing torch is deliberately lazy and guarded: `presage campaign
    build` must work on a laptop with no CUDA and must never pay the torch
    import cost just to describe itself.
    """
    info: dict[str, Any] = {
        "torch_version": _distribution_version("torch"),
        "cuda_available": None,
        "cuda_runtime_version": None,
        "gpu_name": None,
        "gpu_count": None,
    }
    try:
        import torch
    except Exception:  # noqa: BLE001 - torch is optional for planning
        return info
    try:
        info["torch_version"] = str(torch.__version__)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_runtime_version"] = getattr(torch.version, "cuda", None)
        if info["cuda_available"]:
            info["gpu_count"] = int(torch.cuda.device_count())
            info["gpu_name"] = str(torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001 - provenance must never raise
        pass
    return info


def python_series(version: str) -> str:
    """The major.minor series of a full Python version string."""
    parts = version.split(".")
    return ".".join(parts[:2])


def environment_manifest(
    *, repo_root: Path | None = None, include_torch: bool = True
) -> dict[str, Any]:
    """The full environment manifest recorded with production results.

    `python_version` is the ACTUAL interpreter patch release in use --
    execution provenance, recorded but never itself a requirement.
    `required_python_series` is the HPC scientific requirement
    (major.minor only); see `check_environment_consistency`.
    """
    manifest: dict[str, Any] = {
        "python_version": platform.python_version(),
        "required_python_series": PRODUCTION_PYTHON_SERIES,
        "platform": platform.platform(),
        "git_commit_sha": git_commit_sha(repo_root),
        "packages": {
            name: _distribution_version(name) for name in _TRACKED_DISTRIBUTIONS
        },
    }
    if include_torch:
        manifest.update(torch_environment())
    else:
        manifest["torch_version"] = _distribution_version("torch")
    return manifest


def check_environment_consistency(
    manifest: dict[str, Any], *, require_cuda: bool = False
) -> list[str]:
    """Problems that would make this environment unfit for production.

    Returned as a list rather than raised so a preflight can report every
    problem at once instead of stopping at the first.
    """
    problems: list[str] = []
    required_series = str(manifest.get("required_python_series"))
    actual = str(manifest.get("python_version"))
    if python_series(actual) != required_series:
        problems.append(
            f"Python {actual} is not in the required {required_series}.x series "
            "(any 3.11 patch release is acceptable; install with "
            "`uv sync --frozen`)"
        )
    packages = manifest.get("packages", {})
    for required in ("presage", "fairchem-core", "torch", "ase"):
        if packages.get(required, "unknown") == "unknown":
            problems.append(f"required distribution {required!r} is not installed")
    if require_cuda and not manifest.get("cuda_available"):
        problems.append(
            "CUDA is not available, but the production campaign device is cuda"
        )
    return problems
