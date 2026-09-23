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


def _sbatch(script: Path, dependency: list[str] | None = None) -> tuple[str | None, str]:
    command = ["sbatch", "--parsable"]
    if dependency:
        command.append(f"--dependency=afterany:{':'.join(dependency)}")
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


def _submitted_scripts(manifest: dict[str, Any]) -> set[str]:
    return {
        str(row["script"])
        for row in manifest.get("jobs") or []
        if row.get("script") and row.get("slurm_job_id")
    }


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
    summary = _read(summary_path)
    manifest_path = slurm_root / "chemistry_submission_manifest.json"

    if manifest_path.is_file():
        manifest = _read(manifest_path)
        if manifest.get("all_jobs_submitted"):
            print("rumpling-chemistry v1 is already fully submitted")
            return
        print("existing chemistry submission manifest found; advancing it")
        advance(slurm_root, repo_root, profile_path)
        return

    by_wave = _jobs_by_wave(summary)
    if not by_wave:
        raise SubmitError("render contains no mandatory chemistry jobs")
    first_wave = min(by_wave)

    submitted: list[dict[str, Any]] = []
    wave_ids: list[str] = []
    for job in by_wave[first_wave]:
        job_id = _submit_with_retry(slurm_root / str(job["script"]), None)
        wave_ids.append(job_id)
        submitted.append({**job, "slurm_job_id": job_id})

    controller_id = _queue_controller(
        slurm_root=slurm_root,
        repo_root=repo_root,
        profile_path=profile_path,
        dependency=wave_ids,
    )
    manifest = {
        "schema_version": 1,
        "campaign": "rumpling_chemistry_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "jobs": submitted,
        "last_submitted_mandatory_wave": first_wave,
        "controller_job_id": controller_id,
        "stage_g_submitted": False,
        "all_jobs_submitted": False,
    }
    _atomic(manifest_path, manifest)
    print(
        f"chemistry wave {first_wave} submitted ({len(wave_ids)} job(s)); "
        f"controller {controller_id} will continue afterany"
    )


def advance(slurm_root: Path, repo_root: Path, profile_path: Path) -> None:
    summary = _read(slurm_root / "render_summary.json")
    manifest_path = slurm_root / "chemistry_submission_manifest.json"
    manifest = _read(manifest_path)
    submitted_scripts = _submitted_scripts(manifest)
    by_wave = _jobs_by_wave(summary)

    missing_waves = [
        wave
        for wave, jobs in sorted(by_wave.items())
        if any(str(job["script"]) not in submitted_scripts for job in jobs)
    ]

    if missing_waves:
        wave = missing_waves[0]
        wave_ids: list[str] = []
        new_entries: list[dict[str, Any]] = []
        for job in by_wave[wave]:
            if str(job["script"]) in submitted_scripts:
                continue
            job_id = _submit_with_retry(slurm_root / str(job["script"]), None)
            wave_ids.append(job_id)
            new_entries.append({**job, "slurm_job_id": job_id})
        manifest.setdefault("jobs", []).extend(new_entries)
        manifest["last_submitted_mandatory_wave"] = wave
        manifest["updated_at"] = datetime.now(UTC).isoformat()
        _atomic(manifest_path, manifest)

        controller_id = _queue_controller(
            slurm_root=slurm_root,
            repo_root=repo_root,
            profile_path=profile_path,
            dependency=wave_ids,
        )
        manifest["controller_job_id"] = controller_id
        _atomic(manifest_path, manifest)
        print(
            f"chemistry wave {wave} submitted ({len(wave_ids)} job(s)); "
            f"controller {controller_id} will continue afterany"
        )
        return

    if not manifest.get("stage_g_submitted", False):
        stage_g = list(summary.get("stage_g_jobs") or [])
        ids: list[str] = []
        entries: list[dict[str, Any]] = []
        for job in stage_g:
            job_id = _submit_with_retry(slurm_root / str(job["script"]), None)
            ids.append(job_id)
            entries.append({**job, "slurm_job_id": job_id})
        manifest.setdefault("jobs", []).extend(entries)
        manifest["stage_g_submitted"] = True
        manifest["all_jobs_submitted"] = True
        manifest["updated_at"] = datetime.now(UTC).isoformat()
        _atomic(manifest_path, manifest)
        print(
            f"all mandatory chemistry waves finished; submitted "
            f"{len(ids)} Stage-G NEB job(s)."
        )
        return

    manifest["all_jobs_submitted"] = True
    _atomic(manifest_path, manifest)
    print("rumpling-chemistry v1 already fully submitted")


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
