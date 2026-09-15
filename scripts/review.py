#!/usr/bin/env python3
"""The PRESAGE review workflow: one deterministic gate, run the same way
locally and in CI.

    make review

`make review` runs exactly this orchestrator, and so does GitHub Actions --
there is deliberately ONE review recipe, so "green locally" and "green in
CI" mean the same thing rather than drifting apart.

NOTHING HERE TOUCHES THE SCIENCE. The review never loads UMA, never
contacts Hugging Face, never needs a GPU, never calls `sbatch`, and never
writes into a source-controlled scientific artifact: the campaign,
benchmark and Slurm-render smokes all run into a temporary directory that
is removed afterwards. The final check proves that by fingerprinting the
tracked working tree before and after the whole run.

The working tree does NOT need to be clean. This is meant to be run while
developing a PR, so the mutation guard compares a before/after fingerprint
rather than demanding a globally clean `git status`.

Output:

    .review/review.json        machine-readable report (schema v1)
    .review/review.txt         short human summary, meant to be pasted
    .review/logs/<check>.log   full captured output of one check

Independent checks continue past each other's failures, so one broken
thing does not hide five others. Exit status is 0 only when every required
check passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPORT_SCHEMA_VERSION = 1

REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEW_DIR = REPO_ROOT / ".review"
LOG_DIR = REVIEW_DIR / "logs"

# The production contract, from pyproject.toml: requires-python >=3.11,<3.12.
REQUIRED_PYTHON = (3, 11)

# The frozen scientific invariants of the source-controlled campaign plan.
# These are the numbers the campaign audit must keep reproducing; they are
# asserted here so a refactor that quietly changes the DAG cannot pass
# review. Changing them is a scientific decision, never a tooling one.
PRODUCTION_PLAN = Path("data/campaigns/production_v1")
EXPECTED_NODES = 996
EXPECTED_DEPENDENCIES = 1401
EXPECTED_AUDIT_ERRORS = 0

CAMPAIGN_CONFIG = Path("configs/production_campaign.yaml")
BULK_ROOT = Path("data/ensembles/bulk")
SURFACE_ROOT = Path("data/ensembles/surface")
SLURM_EXAMPLE = Path("configs/slurm.example.yaml")

# Plan files whose content is scientific identity: the planning smoke
# requires these to come back byte-identical from a fresh rebuild.
PLAN_FILES = (
    "workflow_nodes.csv",
    "workflow_nodes.parquet",
    "dependencies.csv",
    "descriptor_contract.json",
    "resource_summary.json",
    "generation_issues.csv",
)

# Manifest keys that are execution provenance, not science. The campaign
# audit already proves node IDs do not depend on them, so the planning
# smoke normalizes them away instead of failing on a new timestamp or a
# different patch release of numpy.
NON_SCIENTIFIC_MANIFEST_KEYS = ("generated_at", "package_versions")

# How many checks a full run records. Only used for the progress
# counter; `start()` never prints a total smaller than the index, so
# adding a check degrades to an honest number instead of "[14/13]".
TOTAL_CHECKS = 13

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

# Tracked paths that must never enter git: runtime output, caches,
# credentials and the local cluster profile. This is a PATH allowlist
# check, deliberately NOT a content-based secret scanner -- a heuristic
# that greps source for "key" or "token" would flag ordinary code and
# comments, and a check nobody trusts is a check nobody reads.
FORBIDDEN_TRACKED_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"^runtime/", "runtime results tree"),
    (r"^wandb/", "W&B telemetry output"),
    (r"^slurm_logs/", "Slurm job logs"),
    (r"^data/campaigns/[^/]+/slurm/", "rendered cluster-specific Slurm scripts"),
    (r"^data/campaigns/[^/]+/benchmark/", "benchmark calibration output"),
    (r"^data/(uma|smoke|raw|tmp|cache)/.+", "local model cache / scratch output"),
    (r"^configs/slurm\.local\.ya?ml$", "local cluster profile (account/partition)"),
    (r"(^|/)\.env($|\.)", "environment/credential file"),
    (r"(^|/)secrets\.ya?ml$", "secrets file"),
    (r"\.(pem|key|pfx|p12)$", "private key material"),
    (r"(^|/)\.netrc$", "credential file"),
    (r"(^|/)models--", "Hugging Face hub cache entry"),
    (r"\.(safetensors|ckpt|pt|pth|bin)$", "model checkpoint artifact"),
    (r"(^|/)\.venv/", "virtual environment"),
    (r"(^|/)__pycache__/", "bytecode cache"),
    (r"(^|/)\.review/", "review report output"),
)

# Intentional placeholders that keep an otherwise-ignored directory in git.
# `data/raw/.gitkeep` is explicitly un-ignored by .gitignore, so it is a
# tracked path inside an ignored tree BY DESIGN and must not be flagged.
ALWAYS_ALLOWED_BASENAMES = frozenset({".gitkeep", ".gitignore", ".gitattributes"})


@dataclass
class Check:
    """One review check, as it appears in the report."""

    name: str
    description: str
    status: str = PASSED
    required: bool = True
    duration_s: float = 0.0
    command: str | None = None
    reason: str | None = None
    log: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "status": self.status,
            "required": self.required,
            "duration_s": round(self.duration_s, 3),
            "command": self.command,
            "reason": self.reason,
            "log": self.log,
            "data": self.data,
        }


@dataclass
class CommandResult:
    argv: list[str]
    returncode: int
    output: str
    log: str | None
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


# --- Pure helpers ----------------------------------------------------------


def hardened_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """A subprocess environment that CANNOT reach the gated model.

    Review must behave identically on a developer machine that happens to
    have Hugging Face and W&B credentials configured and on a runner that
    has none, so the credentials are removed and every integration switch
    is forced off rather than merely left unset.
    """
    env = dict(os.environ if base is None else base)
    env.update(
        {
            "PRESAGE_RUN_UMA_INTEGRATION": "0",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "WANDB_MODE": "disabled",
            "WANDB_DISABLED": "true",
            "WANDB_SILENT": "true",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUTF8": "1",
        }
    )
    for name in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "HF_API_TOKEN",
        "WANDB_API_KEY",
    ):
        env.pop(name, None)
    return env


def pytest_argv() -> list[str]:
    """The test command. `uma_integration` is excluded EXPLICITLY.

    The marked tests already self-skip without PRESAGE_RUN_UMA_INTEGRATION=1,
    but review must not depend on that: deselecting the marker means review
    cannot load the real gated checkpoint even on a machine where somebody
    has exported the opt-in variable.
    """
    return ["pytest", "-q", "-m", "not uma_integration"]


def forbidden_tracked_paths(paths: list[str]) -> list[tuple[str, str]]:
    """Tracked paths that should never have been committed.

    Returns (path, why) pairs. Pure, so the tests can drive it with a
    synthetic file list instead of a synthetic repository.
    """
    found: list[tuple[str, str]] = []
    for path in paths:
        normalized = path.strip()
        if not normalized:
            continue
        if normalized.rsplit("/", 1)[-1] in ALWAYS_ALLOWED_BASENAMES:
            continue
        for pattern, why in FORBIDDEN_TRACKED_PATTERNS:
            if re.search(pattern, normalized):
                found.append((normalized, why))
                break
    return found


def concise_reason(output: str, fallback: str = "check failed") -> str:
    """One short line a human can act on, chosen from a long log."""
    lines = [line.rstrip() for line in output.splitlines() if line.strip()]
    if not lines:
        return fallback
    for line in lines:
        if line.startswith("FAILED ") or line.startswith("ERROR "):
            return line[:300]
    for line in reversed(lines):
        if re.search(r"\b\d+ (failed|error)", line):
            return line[:300]
    for line in lines:
        if re.search(r"\berror:", line, flags=re.IGNORECASE):
            return line[:300]
    return lines[-1][:300]


def overall_status(checks: list[Check]) -> str:
    """Required failures decide the outcome; skipped checks never do."""
    for check in checks:
        if check.required and check.status == FAILED:
            return FAILED
    return PASSED


def slurm_ci_profile(example: Path, destination: Path) -> Path:
    """A synthetic, throwaway Slurm profile for the render smoke.

    Derived from the committed example schema with harmless dummy values,
    written into a TEMPORARY directory. configs/slurm.local.yaml -- the
    real profile, which carries a real partition and account -- is never
    read, created or modified by review.
    """
    import yaml

    raw = yaml.safe_load(example.read_text(encoding="utf-8"))
    raw["profile_name"] = "presage-review-ci"
    raw["cluster"]["partition"] = "ci"
    raw["cluster"]["account"] = ""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return destination


def validate_render_output(output_root: Path) -> list[str]:
    """Check a rendered Slurm tree without submitting anything.

    Verifies the properties that actually matter for a cluster run: the
    scripts are valid shell, the mandatory A-F chain is self-contained,
    optional Stage G stays optional, and no script tries to call `sbatch`
    itself. Returns a list of problems; empty means good.
    """
    problems: list[str] = []
    summary_path = output_root / "render_summary.json"
    plan_path = output_root / "submission_plan.txt"
    if not summary_path.is_file():
        return [f"missing {summary_path.name}"]
    if not plan_path.is_file():
        return [f"missing {plan_path.name}"]

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    plan = plan_path.read_text(encoding="utf-8")
    scripts = sorted(output_root.glob("*.sbatch"))

    if not scripts:
        problems.append("no .sbatch scripts were rendered")
    if summary.get("sbatch_invoked") is not False:
        problems.append("render_summary.json does not record sbatch_invoked=false")
    if summary.get("missing_profile_fields"):
        problems.append(f"profile incomplete: {summary['missing_profile_fields']}")

    # Job arrays and real dependency barriers must both be present.
    if not any("#SBATCH --array=" in s.read_text(encoding="utf-8") for s in scripts):
        problems.append("no rendered script declares a job array")
    if "--dependency=afterok:" not in plan:
        problems.append("submission plan declares no afterok dependency")

    # Scripts are submitted BY a human; they never self-submit.
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        if "sbatch" in text:
            problems.append(f"{script.name} contains an sbatch invocation")

    # Stage G is an optional terminal follow-up: the mandatory A-F chain
    # must not reference a single Stage-G job variable, so skipping every
    # Stage-G submission leaves the rest of the runbook intact.
    marker = "Stage G -- optional dry-Volmer NEB follow-up"
    if marker not in plan:
        problems.append("submission plan has no optional Stage G section")
    else:
        mandatory, stage_g = plan.split(marker, 1)
        g_vars = set(re.findall(r"^(G\d+_\d+)=", stage_g, flags=re.M))
        if not g_vars:
            problems.append("Stage G section defines no jobs")
        for var in g_vars:
            if "${" + var + "}" in mandatory:
                problems.append(f"mandatory A-F chain depends on Stage-G job {var}")
        if not re.findall(r"^W\d+_\d+=", mandatory, flags=re.M):
            problems.append("mandatory A-F chain defines no jobs")
        if re.findall(r"^W\d+_\d+=", stage_g, flags=re.M):
            problems.append("a mandatory job is defined inside the Stage G section")

    # Shell syntax. `bash -n` parses without executing anything at all.
    bash = shutil.which("bash")
    if bash:
        for script in scripts:
            completed = subprocess.run(
                [bash, "-n", str(script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if completed.returncode != 0:
                problems.append(
                    f"{script.name} is not valid shell: {completed.stdout.strip()}"
                )
    return problems


def compare_plan_trees(reference: Path, candidate: Path) -> list[str]:
    """Scientific plan equality: byte-identical files, normalized manifest."""
    problems: list[str] = []
    for name in PLAN_FILES:
        left, right = reference / name, candidate / name
        if not left.is_file():
            problems.append(f"committed plan is missing {name}")
            continue
        if not right.is_file():
            problems.append(f"rebuilt plan is missing {name}")
            continue
        if _sha256_file(left) != _sha256_file(right):
            problems.append(f"{name} differs from the committed plan")

    left_manifest = reference / "campaign_manifest.json"
    right_manifest = candidate / "campaign_manifest.json"
    if not (left_manifest.is_file() and right_manifest.is_file()):
        problems.append("campaign_manifest.json missing from one of the plans")
        return problems

    committed = json.loads(left_manifest.read_text(encoding="utf-8"))
    rebuilt = json.loads(right_manifest.read_text(encoding="utf-8"))
    for key in NON_SCIENTIFIC_MANIFEST_KEYS:
        committed.pop(key, None)
        rebuilt.pop(key, None)
    if committed != rebuilt:
        differing = sorted(
            key
            for key in set(committed) | set(rebuilt)
            if committed.get(key) != rebuilt.get(key)
        )
        problems.append(f"campaign manifest differs in: {', '.join(differing)}")
    return problems


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tracked_tree_fingerprint(repo_root: Path) -> str | None:
    """Fingerprint the tracked working tree, dirty or not.

    `git diff HEAD --binary` carries the full content of every tracked
    change (binary plan artifacts included), so an identical fingerprint
    before and after means review changed no tracked file -- even one that
    a developer had already modified before starting. Untracked files are
    deliberately excluded: .review/ itself is untracked output.
    """
    git = shutil.which("git")
    if git is None:
        return None
    parts: list[str] = []
    for argv in (
        [git, "diff", "HEAD", "--binary"],
        [git, "status", "--porcelain", "--untracked-files=no"],
    ):
        completed = subprocess.run(
            argv,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            return None
        parts.append(completed.stdout)
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def render_text_report(report: dict[str, Any]) -> str:
    """The short, paste-able summary written to .review/review.txt."""
    env = report.get("environment", {})
    lines = [
        "PRESAGE review",
        "==============",
        f"result:   {report.get('overall_status', '?').upper()}",
        f"when:     {report.get('generated_at', '?')}",
        f"commit:   {env.get('git_branch', '?')} @ {env.get('git_sha', '?')}"
        + ("  (working tree dirty)" if env.get("git_dirty") else ""),
        f"python:   {env.get('python_version', '?')}"
        f"   uv: {env.get('uv_version', '?')}",
        f"platform: {env.get('platform', '?')}",
        f"duration: {report.get('duration_s', 0):.1f}s",
        "",
    ]
    audit = report.get("campaign_audit") or {}
    if audit:
        lines.append(
            "campaign production_v1: "
            f"{audit.get('nodes')} nodes, "
            f"{audit.get('dependencies')} dependencies, "
            f"{audit.get('errors')} audit errors"
        )
        lines.append("")

    checks = report.get("checks", [])
    width = max((len(c["name"]) for c in checks), default=0)
    marks = {PASSED: "PASS", FAILED: "FAIL", SKIPPED: "skip"}
    for check in checks:
        mark = marks.get(check["status"], check["status"])
        lines.append(
            f"  [{mark}] {check['name'].ljust(width)}  {check['duration_s']:>7.1f}s"
        )
        if check["status"] == FAILED and check.get("reason"):
            lines.append(f"         {check['reason']}")
        elif check["status"] == SKIPPED and check.get("reason"):
            lines.append(f"         {check['reason']}")

    totals = report.get("totals", {})
    lines += [
        "",
        f"{totals.get('passed', 0)} passed, "
        f"{totals.get('failed', 0)} failed, "
        f"{totals.get('skipped', 0)} skipped",
    ]
    if report.get("overall_status") == FAILED:
        lines.append("Full logs: .review/logs/")
    return "\n".join(lines) + "\n"


# --- The orchestrator ------------------------------------------------------


class Review:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.review_dir = repo_root / ".review"
        self.log_dir = self.review_dir / "logs"
        self.checks: list[Check] = []
        self.environment: dict[str, Any] = {}
        self.campaign_audit: dict[str, Any] = {}
        self.env = hardened_env()
        self.uv = shutil.which("uv")
        self._index = 0
        self._total = 0
        self._started = time.monotonic()

    # -- plumbing ----------------------------------------------------------

    def prepare(self) -> None:
        if self.log_dir.exists():
            shutil.rmtree(self.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def uv_run(self, *args: str) -> list[str]:
        """`uv run --frozen ...` -- never re-resolves or rewrites uv.lock.

        Deliberately the bare name rather than the absolute path `which`
        returned: the recorded command then contains no home directory, so
        the report stays safe to paste. PATH resolution is identical.
        """
        return ["uv", "run", "--frozen", *args]

    def run_command(
        self,
        argv: list[str],
        *,
        log_name: str,
        cwd: Path | None = None,
        timeout: int = 1800,
    ) -> CommandResult:
        log_path = self.log_dir / f"{log_name}.log"
        try:
            completed = subprocess.run(
                argv,
                cwd=str(cwd or self.repo_root),
                env=self.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
            )
            output = completed.stdout
            returncode, timed_out = completed.returncode, False
        except subprocess.TimeoutExpired as exc:
            output = (exc.output or "") + f"\n[review] timed out after {timeout}s\n"
            returncode, timed_out = 124, True
        except OSError as exc:
            output, returncode, timed_out = f"[review] {exc}\n", 127, False

        header = "$ " + " ".join(argv) + "\n\n"
        log_path.write_text(header + output, encoding="utf-8")
        return CommandResult(
            argv=argv,
            returncode=returncode,
            output=output,
            log=str(log_path.relative_to(self.repo_root)),
            timed_out=timed_out,
        )

    def start(self, name: str) -> None:
        self._index += 1
        prefix = f"[{self._index:>2}/{max(self._total, self._index)}]"
        sys.stdout.write(f"{prefix} {name.ljust(34)} ... ")
        sys.stdout.flush()

    def finish(self, check: Check) -> Check:
        marks = {PASSED: "PASS", FAILED: "FAIL", SKIPPED: "skip"}
        sys.stdout.write(
            f"{marks.get(check.status, check.status)} {check.duration_s:>7.1f}s\n"
        )
        if check.status == FAILED and check.reason:
            sys.stdout.write(f"          {check.reason}\n")
            if check.log:
                sys.stdout.write(f"          log: {check.log}\n")
        sys.stdout.flush()
        self.checks.append(check)
        return check

    def command_check(
        self,
        *,
        name: str,
        description: str,
        argv: list[str],
        log_name: str,
        timeout: int = 1800,
        required: bool = True,
    ) -> CommandResult:
        """Run one subprocess and record it as a check."""
        self.start(name)
        began = time.monotonic()
        result = self.run_command(argv, log_name=log_name, timeout=timeout)
        check = Check(
            name=name,
            description=description,
            required=required,
            duration_s=time.monotonic() - began,
            command=" ".join(argv),
            log=result.log,
            status=PASSED if result.ok else FAILED,
        )
        if not result.ok:
            check.reason = concise_reason(
                result.output, f"exit status {result.returncode}"
            )
        self.finish(check)
        return result

    # -- checks ------------------------------------------------------------

    def check_environment(self) -> None:
        """Runtime/repository contract, and the provenance every report needs."""
        self.start("environment")
        began = time.monotonic()
        check = Check(
            name="environment",
            description=(
                "Python 3.11.x, the project imports, and recorded uv/OS/git provenance"
            ),
        )
        problems: list[str] = []

        version = tuple(sys.version_info[:3])
        if tuple(version[:2]) != REQUIRED_PYTHON:
            required = ".".join(str(p) for p in REQUIRED_PYTHON)
            problems.append(
                f"running Python {platform.python_version()}, "
                f"but PRESAGE requires {required}.x"
            )

        try:
            import presage  # noqa: F401

            imported = True
        except Exception as exc:  # noqa: BLE001 - reported, never raised
            imported = False
            problems.append(f"import presage failed: {type(exc).__name__}: {exc}")

        uv_version = "unavailable"
        if self.uv:
            completed = subprocess.run(
                [self.uv, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if completed.returncode == 0:
                uv_version = completed.stdout.strip()
        else:
            problems.append("uv is not on PATH")

        self.environment = {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "python_executable": sys.executable,
            "uv_version": uv_version,
            "platform": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
            "repo_root": str(self.repo_root),
            "presage_importable": imported,
            **self._git_provenance(),
        }
        check.data = dict(self.environment)
        check.duration_s = time.monotonic() - began
        if problems:
            check.status = FAILED
            check.reason = "; ".join(problems)[:300]
        self.finish(check)

    def _git_provenance(self) -> dict[str, Any]:
        git = shutil.which("git")
        if git is None:
            return {"git_sha": None, "git_branch": None, "git_dirty": None}

        def run(*args: str) -> str | None:
            completed = subprocess.run(
                [git, *args],
                cwd=str(self.repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            if completed.returncode != 0:
                return None
            return completed.stdout.strip()

        status = run("status", "--porcelain")
        return {
            "git_sha": run("rev-parse", "HEAD"),
            "git_branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            # Recorded, never required: review is meant to run mid-PR.
            "git_dirty": bool(status) if status is not None else None,
        }

    def check_git_hygiene(self) -> None:
        """Whitespace damage, and runtime/credential paths that got tracked."""
        self.command_check(
            name="git whitespace",
            description="git diff --check (whitespace errors and conflict markers)",
            argv=["git", "diff", "--check", "HEAD"],
            log_name="git-whitespace",
            timeout=120,
        )

        self.start("tracked runtime/secret paths")
        began = time.monotonic()
        check = Check(
            name="tracked runtime/secret paths",
            description=(
                "no runtime output, model cache, local cluster profile or "
                "credential file is tracked by git"
            ),
            command="git ls-files",
        )
        result = self.run_command(
            ["git", "ls-files"], log_name="tracked-paths", timeout=120
        )
        if not result.ok:
            check.status = FAILED
            check.reason = concise_reason(result.output, "git ls-files failed")
            check.log = result.log
        else:
            offenders = forbidden_tracked_paths(result.output.splitlines())
            check.data = {
                "tracked_files": len(result.output.splitlines()),
                "offenders": [{"path": p, "why": w} for p, w in offenders],
            }
            if offenders:
                check.status = FAILED
                shown = ", ".join(f"{p} ({w})" for p, w in offenders[:3])
                check.reason = f"{len(offenders)} forbidden tracked path(s): {shown}"
                check.log = result.log
        check.duration_s = time.monotonic() - began
        self.finish(check)

    def check_campaign_audit(self) -> None:
        """The frozen production plan still audits, with the frozen counts."""
        self.start("campaign audit (frozen plan)")
        began = time.monotonic()
        check = Check(
            name="campaign audit (frozen plan)",
            description=(
                f"presage campaign audit on {PRODUCTION_PLAN}: "
                f"{EXPECTED_NODES} nodes, {EXPECTED_DEPENDENCIES} dependencies, "
                f"{EXPECTED_AUDIT_ERRORS} errors"
            ),
        )
        argv = self.uv_run(
            "presage", "campaign", "audit", "--root", str(PRODUCTION_PLAN)
        )
        check.command = " ".join(argv)
        result = self.run_command(argv, log_name="campaign-audit", timeout=900)
        check.log = result.log
        counts = _parse_audit_counts(result.output)
        self.campaign_audit = {
            **counts,
            "expected": {
                "nodes": EXPECTED_NODES,
                "dependencies": EXPECTED_DEPENDENCIES,
                "errors": EXPECTED_AUDIT_ERRORS,
            },
        }
        problems: list[str] = []
        if not result.ok:
            problems.append(concise_reason(result.output, "audit failed"))
        for key, expected in (
            ("nodes", EXPECTED_NODES),
            ("dependencies", EXPECTED_DEPENDENCIES),
            ("errors", EXPECTED_AUDIT_ERRORS),
        ):
            actual = counts.get(key)
            if actual != expected:
                problems.append(f"{key}: expected {expected}, got {actual}")
        self.campaign_audit["matches_expected"] = not problems
        check.data = dict(self.campaign_audit)
        check.duration_s = time.monotonic() - began
        if problems:
            check.status = FAILED
            check.reason = "; ".join(problems)[:300]
        self.finish(check)

    def check_planning_smoke(self, workdir: Path) -> None:
        """Rebuild the plan in a temp tree and compare it to the frozen one.

        This is what catches stale or broken generation code: the planning
        layer must still produce byte-identical node IDs, dependencies and
        descriptor contract from the committed ensembles and config.
        """
        self.start("planning smoke (temp rebuild)")
        began = time.monotonic()
        destination = workdir / "plan"
        argv = self.uv_run(
            "presage",
            "campaign",
            "build",
            "--config",
            str(CAMPAIGN_CONFIG),
            "--bulk-root",
            str(BULK_ROOT),
            "--surface-root",
            str(SURFACE_ROOT),
            "--output",
            str(destination),
        )
        check = Check(
            name="planning smoke (temp rebuild)",
            description=(
                "rebuild the campaign plan into a temporary directory and "
                "require it to match the committed plan exactly"
            ),
            command=" ".join(argv),
        )
        result = self.run_command(argv, log_name="planning-smoke", timeout=1800)
        check.log = result.log
        problems: list[str] = []
        if not result.ok:
            problems.append(concise_reason(result.output, "campaign build failed"))
        else:
            problems.extend(
                compare_plan_trees(self.repo_root / PRODUCTION_PLAN, destination)
            )
            manifest_path = destination / "campaign_manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                check.data = {
                    "n_nodes": manifest.get("n_nodes"),
                    "n_dependencies": manifest.get("n_dependencies"),
                    "output_root": str(destination),
                }
                if manifest.get("n_nodes") != EXPECTED_NODES:
                    problems.append(f"rebuilt plan has {manifest.get('n_nodes')} nodes")
                if manifest.get("n_dependencies") != EXPECTED_DEPENDENCIES:
                    dependencies = manifest.get("n_dependencies")
                    problems.append(f"rebuilt plan has {dependencies} dependencies")
        check.duration_s = time.monotonic() - began
        if problems:
            check.status = FAILED
            check.reason = "; ".join(problems)[:300]
        self.finish(check)

    def check_estimate_and_benchmark(self, workdir: Path) -> None:
        """Compute estimation and benchmark PLANNING only -- never a run."""
        estimate_output = workdir / "estimate.json"
        self.command_check(
            name="compute estimate",
            description="presage campaign estimate into a temporary file",
            argv=self.uv_run(
                "presage",
                "campaign",
                "estimate",
                "--root",
                str(PRODUCTION_PLAN),
                "--output",
                str(estimate_output),
            ),
            log_name="campaign-estimate",
            timeout=900,
        )

        self.start("benchmark planning")
        began = time.monotonic()
        destination = workdir / "benchmark"
        argv = self.uv_run(
            "presage",
            "campaign",
            "benchmark-build",
            "--root",
            str(PRODUCTION_PLAN),
            "--bulk-root",
            str(BULK_ROOT),
            "--surface-root",
            str(SURFACE_ROOT),
            "--output",
            str(destination),
        )
        check = Check(
            name="benchmark planning",
            description=(
                "presage campaign benchmark-build into a temporary tree; "
                "selects representative structures, runs no calculation"
            ),
            command=" ".join(argv),
        )
        result = self.run_command(argv, log_name="campaign-benchmark", timeout=900)
        check.log = result.log
        problems: list[str] = []
        if not result.ok:
            problems.append(concise_reason(result.output, "benchmark-build failed"))
        else:
            plan_file = destination / "benchmark_plan.json"
            if not plan_file.is_file():
                problems.append("benchmark_plan.json was not written")
            else:
                payload = json.loads(plan_file.read_text(encoding="utf-8"))
                check.data = {
                    "benchmark_root": str(destination),
                    "n_selected": payload.get("n_selected"),
                    "is_benchmark": payload.get("is_benchmark"),
                }
                # A benchmark tree must be self-labelled, so its timings can
                # never be mistaken for production results.
                if payload.get("is_benchmark") is not True:
                    problems.append("benchmark plan is not marked is_benchmark")
                if not payload.get("selections"):
                    problems.append("benchmark plan selected no structures")
        if not estimate_output.is_file():
            problems.append("estimate report was not written")
        check.duration_s = time.monotonic() - began
        if problems:
            check.status = FAILED
            check.reason = "; ".join(problems)[:300]
        self.finish(check)

    def check_slurm_render(self, workdir: Path) -> None:
        """Render Slurm scripts into a temp tree. NEVER submits anything."""
        self.start("slurm render smoke")
        began = time.monotonic()
        destination = workdir / "slurm"
        check = Check(
            name="slurm render smoke",
            description=(
                "render the real Slurm scripts with a synthetic CI profile "
                "into a temporary tree, then validate them without sbatch"
            ),
        )
        problems: list[str] = []
        try:
            profile = slurm_ci_profile(
                self.repo_root / SLURM_EXAMPLE, workdir / "slurm_ci_profile.yaml"
            )
        except Exception as exc:  # noqa: BLE001 - reported as a failure
            check.status = FAILED
            check.reason = f"could not build the CI profile: {exc}"
            check.duration_s = time.monotonic() - began
            self.finish(check)
            return

        argv = self.uv_run(
            "presage",
            "campaign",
            "slurm-render",
            "--root",
            str(PRODUCTION_PLAN),
            "--profile",
            str(profile),
            "--output",
            str(destination),
        )
        check.command = " ".join(argv)
        result = self.run_command(argv, log_name="slurm-render", timeout=900)
        check.log = result.log
        if not result.ok:
            problems.append(concise_reason(result.output, "slurm-render failed"))
        else:
            problems.extend(validate_render_output(destination))
            summary_path = destination / "render_summary.json"
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                check.data = {
                    "n_scripts": summary.get("n_scripts"),
                    "n_waves": summary.get("n_waves"),
                    "n_bundles": summary.get("n_bundles"),
                    "n_stage_g_jobs": len(summary.get("stage_g_jobs", []) or []),
                    "sbatch_invoked": summary.get("sbatch_invoked"),
                    "output_root": str(destination),
                }
        check.duration_s = time.monotonic() - began
        if problems:
            check.status = FAILED
            check.reason = "; ".join(problems)[:300]
        self.finish(check)

    def check_mutation(self, before: str | None) -> None:
        """Did the review itself dirty a tracked file?

        Compares a before/after fingerprint rather than demanding a clean
        `git status`, because the working tree is expected to contain the
        developer's in-progress edits when review starts.
        """
        self.start("no tracked files mutated")
        began = time.monotonic()
        check = Check(
            name="no tracked files mutated",
            description=(
                "the review command itself introduced no tracked-file "
                "changes (pre-existing edits are allowed)"
            ),
            command="git diff HEAD --binary + git status --porcelain -uno",
        )
        after = tracked_tree_fingerprint(self.repo_root)
        if before is None or after is None:
            check.status = SKIPPED
            check.required = False
            check.reason = "git is unavailable, or this is not a git checkout"
        elif before != after:
            check.status = FAILED
            check.reason = (
                "review modified tracked files; inspect `git status` and "
                "`git diff` before trusting this run"
            )
        check.data = {"fingerprint_before": before, "fingerprint_after": after}
        check.duration_s = time.monotonic() - began
        self.finish(check)

    # -- driver ------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        self.prepare()
        self._total = TOTAL_CHECKS
        before = tracked_tree_fingerprint(self.repo_root)

        print("PRESAGE review")
        print("==============")

        self.check_environment()
        self.command_check(
            name="ruff check",
            description="lint the whole repository",
            argv=self.uv_run("ruff", "check", "."),
            log_name="ruff-check",
            timeout=600,
        )
        self.command_check(
            name="ruff format --check",
            description="formatting is canonical",
            argv=self.uv_run("ruff", "format", "--check", "."),
            log_name="ruff-format",
            timeout=600,
        )
        self.command_check(
            name="mypy src",
            description="static types for the shipped package",
            argv=self.uv_run("mypy", "src"),
            log_name="mypy",
            timeout=1800,
        )
        self.command_check(
            name="tests",
            description=(
                "full suite with the opt-in uma_integration marker "
                "deselected; no UMA, no Hugging Face, no GPU"
            ),
            argv=self.uv_run(*pytest_argv()),
            log_name="pytest",
            timeout=3600,
        )
        self.check_git_hygiene()
        self.check_campaign_audit()

        # Everything below writes ONLY into a temporary directory that is
        # removed on the way out: the committed plan and ensembles are read.
        with tempfile.TemporaryDirectory(prefix="presage-review-") as tmp:
            workdir = Path(tmp)
            self.check_planning_smoke(workdir)
            self.check_estimate_and_benchmark(workdir)
            self.check_slurm_render(workdir)

        self.check_mutation(before)
        return self.report()

    def report(self) -> dict[str, Any]:
        totals = {
            PASSED: sum(1 for c in self.checks if c.status == PASSED),
            FAILED: sum(1 for c in self.checks if c.status == FAILED),
            SKIPPED: sum(1 for c in self.checks if c.status == SKIPPED),
        }
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "generated_at": datetime.now(UTC).isoformat(),
            "duration_s": round(time.monotonic() - self._started, 3),
            "overall_status": overall_status(self.checks),
            "environment": self.environment,
            "campaign_audit": self.campaign_audit,
            "checks": [check.to_dict() for check in self.checks],
            "totals": totals,
        }

    def write_report(self, report: dict[str, Any]) -> tuple[Path, Path]:
        self.review_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.review_dir / "review.json"
        text_path = self.review_dir / "review.txt"
        json_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        text_path.write_text(render_text_report(report), encoding="utf-8")
        return json_path, text_path


def _parse_audit_counts(output: str) -> dict[str, int | None]:
    """Pull the audit's own reported counts out of its CLI output."""
    labels = {
        "nodes": r"nodes checked:\s+(\d+)",
        "dependencies": r"dependencies checked:\s+(\d+)",
        "static_specs": r"static specs checked:\s+(\d+)",
        "errors": r"errors:\s+(\d+)",
        "warnings": r"warnings:\s+(\d+)",
    }
    counts: dict[str, int | None] = {}
    for key, pattern in labels.items():
        match = re.search(pattern, output)
        counts[key] = int(match.group(1)) if match else None
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)

    review = Review(REPO_ROOT)
    try:
        report = review.run()
    except KeyboardInterrupt:
        print("\n[review] interrupted", file=sys.stderr)
        report = review.report()
        report["overall_status"] = FAILED
    except Exception as exc:  # noqa: BLE001 - a report is still owed
        import traceback

        review.log_dir.mkdir(parents=True, exist_ok=True)
        (review.log_dir / "orchestrator.log").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        review.checks.append(
            Check(
                name="review orchestrator",
                description="the review workflow itself",
                status=FAILED,
                reason=f"{type(exc).__name__}: {exc}",
                log=".review/logs/orchestrator.log",
            )
        )
        report = review.report()

    json_path, text_path = review.write_report(report)
    print()
    print(render_text_report(report).rstrip())
    print()
    print(f"report: {json_path.relative_to(REPO_ROOT)}")
    print(f"        {text_path.relative_to(REPO_ROOT)}")
    return 0 if report["overall_status"] == PASSED else 1


if __name__ == "__main__":
    raise SystemExit(main())
