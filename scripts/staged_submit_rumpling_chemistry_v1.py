#!/usr/bin/env python3
"""Wave-by-wave Slurm submitter for rumpling-chemistry v1.

The companion is deliberately submitted in small topological waves to avoid
Sara's AssocMaxSubmitJobLimit.  It consumes an already-rendered generic
campaign Slurm tree and never re-renders it once submission starts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from presage.campaign.slurm import load_slurm_profile, sbatch_directives

LIMIT_MARKERS = (
    "AssocMaxSubmitJobLimit",
    "QOSMaxSubmitJob",
    "MaxSubmitJob",
    "job submit limit",
    "violates accounting/QOS policy",
)

DEFAULT_ARRAY_CHUNK_SIZE = 400


class SubmitError(RuntimeError):
    pass


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _sbatch(
    script: Path,
    dependency: list[str] | None = None,
    *,
    array_override: str | None = None,
) -> tuple[str | None, str]:
    command = ["sbatch", "--parsable"]
    if dependency:
        command.append(f"--dependency=afterany:{':'.join(dependency)}")
    if array_override is not None:
        command.append(f"--array={array_override}")
    command.append(str(script))
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    output = run.stderr.strip() or run.stdout.strip()
    if run.returncode:
        return None, output
    job_id = run.stdout.strip().split(";")[0].strip()
    return (job_id or None), output


def _limit(message: str) -> bool:
    lower = message.lower()
    return any(marker.lower() in lower for marker in LIMIT_MARKERS)


def _controller_path(slurm_root: Path) -> Path:
    return slurm_root / "rumpling_chemistry_v1_controller.sbatch"


def _write_controller(
    *,
    slurm_root: Path,
    repo_root: Path,
    profile_path: Path,
) -> Path:
    profile = load_slurm_profile(profile_path)
    path = _controller_path(slurm_root)
    header = sbatch_directives(
        profile=profile,
        job_name="rc1-stage",
        resource_class="cpu_materialize",
        stage="F",
        n_tasks=1,
        wave=99,
    )
    lines = [
        "#!/bin/bash",
        *header,
        "",
        "set -euo pipefail",
    ]
    if profile.environment.working_directory:
        lines.append(f'cd "{profile.environment.working_directory}"')
    else:
        lines.append(f'cd "{repo_root}"')
    lines.extend(
        [f'module load "{name}"' for name in profile.environment.modules]
    )
    lines.extend(
        [
            f'export {key}="{value}"'
            for key, value in sorted(profile.environment.env.items())
            if value is not None
        ]
    )
    lines.extend(profile.environment.pre_commands)
    lines.extend(
        [
            "PYTHONPATH=src uv run --frozen python "
            "scripts/staged_submit_rumpling_chemistry_v1.py "
            "--advance "
            f'--slurm-root "{slurm_root}" '
            f'--repo-root "{repo_root}" '
            f'--profile "{profile_path}"',
            "",
        ]
    )
    path.write_text("\n".join(lines))
    path.chmod(path.stat().st_mode | 0o100)
    return path


def _submit_with_retry(
    script: Path,
    dependency: list[str] | None,
    *,
    attempts: int = 30,
) -> str:
    last = ""
    for _ in range(attempts):
        job_id, output = _sbatch(script, dependency)
        if job_id is not None:
            return job_id
        last = output
        if not _limit(output):
            raise SubmitError(f"{script.name}: {output}")
        time.sleep(10)
    raise SubmitError(f"{script.name}: submit limit persisted: {last}")


def _jobs_by_wave(summary: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = {}
    for row in summary.get("stage_jobs") or []:
        out.setdefault(int(row["wave"]), []).append(row)
    return out


def _array_throttle(script: Path) -> str:
    """Return the rendered Slurm array throttle suffix, e.g. '%8'."""
    for line in script.read_text().splitlines():
        match = re.match(r"^#SBATCH\\s+--array=\\S+(%\\d+)\\s*$", line)
        if match:
            return match.group(1)
    return ""


def _chunk_worker_shim(
    *,
    original_script: Path,
    slurm_root: Path,
    global_start: int,
) -> Path:
    """Map a local Slurm array slice onto frozen global bundle indices."""
    text = original_script.read_text()
    needle = 'TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"'
    replacement = (
        f'TASK_ID="$(( {global_start} + ${{SLURM_ARRAY_TASK_ID:-0}} ))"'
    )
    if text.count(needle) != 1:
        raise SubmitError(
            f"{original_script.name}: expected one TASK_ID assignment, "
            f"found {text.count(needle)}"
        )

    root = slurm_root / "staged_chunk_shims"
    root.mkdir(parents=True, exist_ok=True)
    shim = root / f"{original_script.stem}__offset_{global_start}.sbatch"
    rendered = text.replace(needle, replacement)
    if shim.is_file() and shim.read_text() != rendered:
        raise SubmitError(f"refusing to overwrite drifted chunk shim: {shim}")
    shim.write_text(rendered)
    shim.chmod(shim.stat().st_mode | 0o100)
    return shim


def _has_legacy_full_submission(manifest: dict[str, Any], script: str) -> bool:
    return any(
        str(row.get("script") or "") == script
        and row.get("slurm_job_id")
        and row.get("array_start") is None
        and row.get("array_end") is None
        for row in manifest.get("jobs") or []
    )


def _covered_indices(manifest: dict[str, Any], script: str) -> set[int]:
    covered: set[int] = set()
    for row in manifest.get("jobs") or []:
        if str(row.get("script") or "") != script or not row.get("slurm_job_id"):
            continue
        if row.get("array_start") is None or row.get("array_end") is None:
            continue
        covered.update(
            range(int(row["array_start"]), int(row["array_end"]) + 1)
        )
    return covered


def _job_fully_submitted(
    manifest: dict[str, Any],
    job: dict[str, Any],
) -> bool:
    script = str(job["script"])
    if _has_legacy_full_submission(manifest, script):
        return True
    total = int(job.get("n_array_tasks") or 1)
    return len(_covered_indices(manifest, script)) >= total


def _next_missing_chunk(
    manifest: dict[str, Any],
    job: dict[str, Any],
    *,
    max_chunk_size: int,
) -> tuple[int, int] | None:
    total = int(job.get("n_array_tasks") or 1)
    covered = _covered_indices(manifest, str(job["script"]))
    start = next((i for i in range(total) if i not in covered), None)
    if start is None:
        return None
    end = min(total - 1, start + max_chunk_size - 1)
    while end >= start and any(i in covered for i in range(start, end + 1)):
        end -= 1
    return (start, end)


def _submit_next_chunk(
    *,
    slurm_root: Path,
    manifest: dict[str, Any],
    job: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    chunk_size = max(
        1,
        int(os.environ.get("PRESAGE_STAGED_ARRAY_CHUNK", DEFAULT_ARRAY_CHUNK_SIZE)),
    )
    chunk = _next_missing_chunk(
        manifest,
        job,
        max_chunk_size=chunk_size,
    )
    if chunk is None:
        raise SubmitError(f"{job['script']}: no missing array slice remains")

    start, end = chunk
    original = slurm_root / str(job["script"])
    throttle = _array_throttle(original)

    # Sara also caps the maximum array index. Submit local indices starting
    # from zero and use an execution-only shim to recover frozen bundle IDs.
    while True:
        shim = _chunk_worker_shim(
            original_script=original,
            slurm_root=slurm_root,
            global_start=start,
        )
        local_end = end - start
        array_override = f"0-{local_end}{throttle}"
        job_id, output = _sbatch(
            shim,
            None,
            array_override=array_override,
        )
        if job_id is not None:
            break
        if not _limit(output):
            raise SubmitError(
                f"{job['script']} global[{start}-{end}]: {output}"
            )
        if end == start:
            raise SubmitError(
                f"{job['script']}: even one array task hit the submit limit: "
                f"{output}"
            )
        end = start + max(0, (end - start) // 2)

    entry = {
        **job,
        "slurm_job_id": job_id,
        "chunked_submission": True,
        "array_start": start,
        "array_end": end,
        "array_override": array_override,
        "chunk_worker_shim": str(shim),
        "planned_n_array_tasks": int(job.get("n_array_tasks") or 1),
        "n_array_tasks": end - start + 1,
        "sbatch_output": output,
    }
    return entry, job_id


def _queue_controller(
    *,
    slurm_root: Path,
    repo_root: Path,
    profile_path: Path,
    dependency: list[str],
) -> str:
    controller = _write_controller(
        slurm_root=slurm_root,
        repo_root=repo_root,
        profile_path=profile_path,
    )
    return _submit_with_retry(controller, dependency)


def bootstrap(slurm_root: Path, repo_root: Path, profile_path: Path) -> None:
    summary_path = slurm_root / "render_summary.json"
    if not summary_path.is_file():
        raise SubmitError(f"missing render summary: {summary_path}")
    manifest_path = slurm_root / "chemistry_submission_manifest.json"

    if manifest_path.is_file():
        manifest = _read(manifest_path)
        if manifest.get("all_jobs_submitted"):
            print("rumpling-chemistry v1 is already fully submitted")
            return
        print("existing chemistry submission manifest found; advancing it")
        advance(slurm_root, repo_root, profile_path)
        return

    # Start with an empty journal, then use the same chunk-safe advancement
    # path for wave 0 and every later wave.
    manifest = {
        "schema_version": 2,
        "campaign": "rumpling_chemistry_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "jobs": [],
        "last_submitted_mandatory_wave": None,
        "controller_job_id": None,
        "stage_g_submitted": False,
        "all_jobs_submitted": False,
    }
    _atomic(manifest_path, manifest)
    advance(slurm_root, repo_root, profile_path)


def advance(slurm_root: Path, repo_root: Path, profile_path: Path) -> None:
    summary = _read(slurm_root / "render_summary.json")
    manifest_path = slurm_root / "chemistry_submission_manifest.json"
    manifest = _read(manifest_path)
    by_wave = _jobs_by_wave(summary)

    # Submit exactly one bounded slice per controller cycle. The next
    # controller is afterany on that slice, so a later wave cannot start
    # before the current slice has left Slurm.
    for wave, jobs in sorted(by_wave.items()):
        for job in jobs:
            if _job_fully_submitted(manifest, job):
                continue

            entry, job_id = _submit_next_chunk(
                slurm_root=slurm_root,
                manifest=manifest,
                job=job,
            )
            manifest.setdefault("jobs", []).append(entry)
            manifest["last_submitted_mandatory_wave"] = wave
            manifest["updated_at"] = datetime.now(UTC).isoformat()
            _atomic(manifest_path, manifest)

            controller_id = _queue_controller(
                slurm_root=slurm_root,
                repo_root=repo_root,
                profile_path=profile_path,
                dependency=[job_id],
            )
            manifest["controller_job_id"] = controller_id
            _atomic(manifest_path, manifest)
            print(
                f"chemistry wave {wave} submitted "
                f"{entry['array_start']}-{entry['array_end']} "
                f"({entry['n_array_tasks']} task(s)); "
                f"controller {controller_id} will continue afterany"
            )
            return

    stage_g = list(summary.get("stage_g_jobs") or [])
    for job in stage_g:
        if _job_fully_submitted(manifest, job):
            continue

        entry, job_id = _submit_next_chunk(
            slurm_root=slurm_root,
            manifest=manifest,
            job=job,
        )
        manifest.setdefault("jobs", []).append(entry)
        manifest["updated_at"] = datetime.now(UTC).isoformat()
        _atomic(manifest_path, manifest)

        controller_id = _queue_controller(
            slurm_root=slurm_root,
            repo_root=repo_root,
            profile_path=profile_path,
            dependency=[job_id],
        )
        manifest["controller_job_id"] = controller_id
        _atomic(manifest_path, manifest)
        print(
            "Stage-G chemistry submitted "
            f"{entry['array_start']}-{entry['array_end']} "
            f"({entry['n_array_tasks']} task(s)); "
            f"controller {controller_id} will continue afterany"
        )
        return

    manifest["stage_g_submitted"] = True
    manifest["all_jobs_submitted"] = True
    manifest["updated_at"] = datetime.now(UTC).isoformat()
    _atomic(manifest_path, manifest)
    print("rumpling-chemistry v1 is fully submitted")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bootstrap", action="store_true")
    mode.add_argument("--advance", action="store_true")
    parser.add_argument("--slurm-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()

    slurm_root = args.slurm_root.resolve()
    repo_root = args.repo_root.resolve()
    profile_path = args.profile.resolve()
    if args.bootstrap:
        bootstrap(slurm_root, repo_root, profile_path)
    else:
        advance(slurm_root, repo_root, profile_path)


if __name__ == "__main__":
    main()
