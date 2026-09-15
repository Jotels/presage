#!/usr/bin/env python3
"""PRESAGE environment doctor: is THIS checkout, on THIS machine, usable?

Run it with any python3 the machine already has:

    make doctor

It is deliberately stdlib-only and does not run through `uv run`, because
its whole job is to be useful on a fresh checkout -- including one opened
on a remote login node through VS Code Remote-SSH -- where the project
environment may not exist yet.

WHAT IT NEVER DOES: load UMA, contact Hugging Face, require a GPU, require
Slurm, or touch the network. Missing `sbatch` and missing `nvidia-smi` are
reported as INFORMATION, never as failures: a laptop and a GitHub runner
have neither, and a login node deliberately has no GPU of its own.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# The production contract, from pyproject.toml: requires-python >=3.11,<3.12.
REQUIRED_PYTHON = (3, 11)

OK = "ok"
FAIL = "fail"
INFO = "info"

_MARKS = {OK: "ok  ", FAIL: "FAIL", INFO: "info"}

UV_INSTALL_HINT = (
    "Install uv (https://docs.astral.sh/uv/getting-started/installation/), "
    "then re-run `make setup`."
)


@dataclass
class DoctorCheck:
    """One diagnostic line. `INFO` never fails the run."""

    name: str
    status: str
    detail: str
    hint: str | None = None

    @property
    def failed(self) -> bool:
        return self.status == FAIL


@dataclass
class DoctorReport:
    checks: list[DoctorCheck] = field(default_factory=list)

    def add(
        self, name: str, status: str, detail: str, hint: str | None = None
    ) -> DoctorCheck:
        check = DoctorCheck(name=name, status=status, detail=detail, hint=hint)
        self.checks.append(check)
        return check

    @property
    def ok(self) -> bool:
        return not any(check.failed for check in self.checks)

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "detail": c.detail,
                    "hint": c.hint,
                }
                for c in self.checks
            ],
        }


# --- Small, pure helpers (these are what the tests drive) ------------------


def find_repo_root(start: Path) -> Path | None:
    """Walk up from `start` looking for THIS project's pyproject.toml.

    Matched by content, not just filename, so running the script from a
    nested checkout cannot silently diagnose some unrelated project.
    """
    for candidate in [start, *start.parents]:
        pyproject = candidate / "pyproject.toml"
        if not pyproject.is_file():
            continue
        try:
            text = pyproject.read_text(encoding="utf-8")
        except OSError:  # pragma: no cover - unreadable file
            continue
        if 'name = "presage"' in text:
            return candidate
    return None


def check_python_version(
    version: tuple[int, ...] | None, *, source: str
) -> DoctorCheck:
    """The production contract is >=3.11,<3.12 -- exactly, not 'at least'.

    A 3.12 interpreter is rejected as loudly as a 3.9 one: the cluster,
    CI and this laptop must all run the same minor series.
    """
    if version is None:
        return DoctorCheck(
            name="python 3.11",
            status=FAIL,
            detail=f"could not determine the {source} Python version",
            hint="Run `make setup` to build the project environment.",
        )
    printable = ".".join(str(part) for part in version)
    if tuple(version[:2]) != REQUIRED_PYTHON:
        required = ".".join(str(part) for part in REQUIRED_PYTHON)
        return DoctorCheck(
            name="python 3.11",
            status=FAIL,
            detail=f"{source} Python is {printable}, but PRESAGE requires {required}.x",
            hint=(
                "pyproject.toml pins requires-python >=3.11,<3.12. Make a "
                "3.11 interpreter available (uv can install one: "
                "`uv python install 3.11`) and re-run `make setup`."
            ),
        )
    return DoctorCheck(
        name="python 3.11",
        status=OK,
        detail=f"{source} Python {printable}",
    )


def check_optional_tool(name: str, path: str | None, purpose: str) -> DoctorCheck:
    """Slurm and NVIDIA tooling are INFORMATION ONLY.

    Their absence is completely normal on a laptop, on a GitHub runner and
    inside a container, so it must never fail the diagnostic.
    """
    if path:
        return DoctorCheck(name=name, status=INFO, detail=f"found: {path}")
    return DoctorCheck(
        name=name,
        status=INFO,
        detail=f"not found (fine here; {purpose})",
    )


def check_required_tool(name: str, path: str | None, hint: str) -> DoctorCheck:
    if path:
        return DoctorCheck(name=name, status=OK, detail=path)
    return DoctorCheck(name=name, status=FAIL, detail="not found", hint=hint)


def venv_python(repo_root: Path) -> Path | None:
    """The project interpreter VS Code should be pointed at."""
    for relative in ("bin/python", "Scripts/python.exe"):
        candidate = repo_root / ".venv" / relative
        if candidate.exists():
            return candidate
    return None


def _run(
    argv: list[str], cwd: Path | None = None, timeout: int = 120
) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)
    return completed.returncode, completed.stdout.strip()


def probe_interpreter(python: Path) -> tuple[int, ...] | None:
    """Ask an interpreter for its own version, without importing anything."""
    code = "import sys;print('%d %d %d' % sys.version_info[:3])"
    returncode, output = _run([str(python), "-c", code])
    if returncode != 0:
        return None
    try:
        return tuple(int(part) for part in output.split()[-3:])
    except ValueError:  # pragma: no cover - defensive
        return None


def check_writable_dir(path: Path) -> DoctorCheck:
    name = f"writable {path.name}/"
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".doctor-write-probe"
        probe.write_text("ok\n", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return DoctorCheck(
            name=name,
            status=FAIL,
            detail=f"cannot write to {path}: {exc}",
            hint="Check filesystem permissions/quota for this checkout.",
        )
    return DoctorCheck(name=name, status=OK, detail=str(path))


# --- The diagnostic itself -------------------------------------------------


def run_doctor(repo_root: Path) -> DoctorReport:
    report = DoctorReport()
    report.add("repository root", OK, str(repo_root))

    git = shutil.which("git")
    report.checks.append(
        check_required_tool("git", git, "Install git and re-clone/open this checkout.")
    )
    if git:
        _, branch = _run([git, "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
        _, sha = _run([git, "rev-parse", "--short", "HEAD"], cwd=repo_root)
        report.add("git revision", INFO, f"{branch} @ {sha}")

    uv = shutil.which("uv")
    report.checks.append(check_required_tool("uv", uv, UV_INSTALL_HINT))
    if uv:
        _, uv_version = _run([uv, "--version"])
        report.add("uv version", INFO, uv_version or "unknown")

    # The project environment: the thing VS Code and `uv run` actually use.
    interpreter = venv_python(repo_root)
    if interpreter is None:
        report.add(
            "project environment",
            FAIL,
            f"no .venv interpreter under {repo_root / '.venv'}",
            hint="Run `make setup` (uv sync --frozen) to create it.",
        )
        report.checks.append(check_python_version(None, source="project"))
    else:
        report.add("project environment", OK, str(interpreter))
        report.checks.append(
            check_python_version(probe_interpreter(interpreter), source="project")
        )
        returncode, output = _run(
            [
                str(interpreter),
                "-c",
                "import presage;print(getattr(presage,'__file__','?'))",
            ],
            cwd=repo_root,
        )
        if returncode == 0:
            report.add(
                "presage importable",
                OK,
                output.splitlines()[-1] if output else "",
            )
        else:
            report.add(
                "presage importable",
                FAIL,
                (output.splitlines()[-1] if output else "import failed"),
                hint="Run `make setup` to (re)install the project into .venv.",
            )

    report.add(
        "platform",
        INFO,
        f"{platform.system()} {platform.release()} ({platform.machine()})",
    )
    report.add(
        "doctor interpreter",
        INFO,
        f"{sys.executable} ({platform.python_version()})",
    )
    report.checks.append(check_writable_dir(repo_root / ".review"))

    # Cluster/GPU tooling: informational on purpose. A login node has no GPU,
    # a laptop has no Slurm, and neither fact makes this checkout unusable --
    # production GPU work is submitted through Slurm, never run here.
    report.checks.append(
        check_optional_tool(
            "sbatch (Slurm)",
            shutil.which("sbatch"),
            "only needed on a cluster login node, and PRESAGE never calls it for you",
        )
    )
    report.checks.append(
        check_optional_tool(
            "nvidia-smi (GPU)",
            shutil.which("nvidia-smi"),
            "production GPU work runs inside Slurm jobs, not here",
        )
    )

    virtual_env = os.environ.get("VIRTUAL_ENV")
    report.add(
        "VIRTUAL_ENV",
        INFO,
        virtual_env or "unset (fine -- project commands run through `uv run`)",
    )
    return report


def render(report: DoctorReport) -> str:
    lines = ["PRESAGE doctor", "=============="]
    width = max((len(check.name) for check in report.checks), default=0)
    for check in report.checks:
        lines.append(
            f"  [{_MARKS.get(check.status, check.status)}] "
            f"{check.name.ljust(width)}  {check.detail}"
        )
        if check.hint and check.failed:
            lines.append(f"         -> {check.hint}")
    lines.append("")
    if report.ok:
        lines.append("doctor: OK")
        lines.append("Next: make review")
    else:
        failed = [c.name for c in report.checks if c.failed]
        lines.append(f"doctor: FAILED ({', '.join(failed)})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--json", action="store_true", help="Emit the report as JSON instead of text."
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(Path(__file__).resolve().parent)
    if repo_root is None:
        print(
            "doctor: could not find the PRESAGE repository root "
            '(no pyproject.toml declaring name = "presage" above this script).',
            file=sys.stderr,
        )
        return 1

    report = run_doctor(repo_root)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(render(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
