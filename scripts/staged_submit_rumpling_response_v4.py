#!/usr/bin/env python3
"""Resume a partially submitted rumpling-response v4 campaign in Slurm-safe stages.

Why this exists
---------------
Sara can enforce a per-user/account maximum number of submitted jobs.  The
ordinary PRESAGE launcher correctly journals a partial submission and refuses
to guess after Slurm rejects the next sbatch.  This helper makes the deliberate
resume policy explicit:

* never re-render or change the frozen workload after any real submission;
* preserve every already-submitted campaign job;
* queue one tiny CPU controller only after the currently submitted jobs;
* each controller submits the next missing execution wave;
* the next controller is itself gated by afterany on that wave;
* if the submit-job limit leaves no slot for the controller, cancel ONE pending
  campaign job from the just-submitted set, record it as missing, and let the
  next controller submit it.  Scientific work is never duplicated.
* the final execution audit is submitted only after the final wave has ended.

This is execution policy only.  It does not read outcomes, alter the plan,
change node IDs, or modify bundle manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from presage.campaign.slurm import (
    load_slurm_profile,
    sbatch_directives,
)

LIMIT_MARKERS = (
    "AssocMaxSubmitJobLimit",
    "QOSMaxSubmitJob",
    "MaxSubmitJob",
    "job submit limit",
    "violates accounting/QOS policy",
)

DEFAULT_ARRAY_CHUNK_SIZE = 400


class ResumeError(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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
    output = (run.stderr.strip() or run.stdout.strip())
    if run.returncode != 0:
        return None, output
    job_id = run.stdout.strip().split(";")[0].strip()
    if not job_id:
        return None, f"sbatch returned no job id: {run.stdout!r}"
    return job_id, output


def _is_limit_error(message: str) -> bool:
    return any(marker.lower() in message.lower() for marker in LIMIT_MARKERS)


def _job_state(job_id: str) -> str:
    run = subprocess.run(
        ["squeue", "-h", "-j", str(job_id), "-o", "%T"],
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        return ""
    return run.stdout.strip().splitlines()[0].strip() if run.stdout.strip() else ""


def _cancel_one_pending(
    manifest: dict[str, Any],
    *,
    allowed_scripts: set[str] | None = None,
) -> dict[str, Any] | None:
    jobs = list(manifest.get("jobs") or [])
    for entry in reversed(jobs):
        script = str(entry.get("script") or "")
        if allowed_scripts is not None and script not in allowed_scripts:
            continue
        job_id = str(entry.get("slurm_job_id") or "")
        if not job_id:
            continue
        state = _job_state(job_id).upper()
        if not state.startswith("PENDING"):
            continue
        subprocess.run(["scancel", job_id], check=False)
        manifest["jobs"] = [
            item
            for item in jobs
            if str(item.get("slurm_job_id") or "") != job_id
        ]
        manifest["slurm_job_ids"] = [
            str(item.get("slurm_job_id"))
            for item in manifest["jobs"]
            if item.get("slurm_job_id")
        ]
        manifest["n_jobs_submitted"] = len(manifest["jobs"])
        return entry
    return None


def _validate_rendered_scripts(
    root: Path,
    manifest: dict[str, Any],
) -> None:
    expected = dict(manifest.get("script_sha256") or {})
    if not expected:
        raise ResumeError("submission manifest records no rendered script hashes")
    drifted = [
        name
        for name, digest in expected.items()
        if not (root / name).is_file() or _sha256(root / name) != digest
    ]
    if drifted:
        raise ResumeError(
            "refusing staged resume because rendered scripts changed after "
            f"submission: {drifted[:5]}"
        )


def _controller_script(
    *,
    slurm_root: Path,
    profile_path: Path,
    repo_root: Path,
) -> Path:
    profile = load_slurm_profile(profile_path)
    path = slurm_root / "v4_staged_submit_controller.sbatch"
    header = sbatch_directives(
        profile=profile,
        job_name="v4-staged-submit",
        resource_class="cpu_materialize",
        stage="Z",
        n_tasks=1,
        wave=99,
    )

    lines = [
        "#!/bin/bash",
        *header,
        "",
        "set -euo pipefail",
        f'mkdir -p {shlex.quote(str(profile.logs.directory))}',
    ]
    if profile.environment.working_directory:
        lines.append(
            f'cd {shlex.quote(str(profile.environment.working_directory))}'
        )
    else:
        lines.append(f'cd {shlex.quote(str(repo_root))}')
    for name in profile.environment.modules:
        lines.append(f"module load {shlex.quote(str(name))}")
    for key, value in sorted(profile.environment.env.items()):
        if value is not None:
            lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.extend(profile.environment.pre_commands)
    lines.extend(
        [
            "",
            "PYTHONPATH=src uv run --frozen python "
            "scripts/staged_submit_rumpling_response_v4.py "
            "--advance "
            f"--slurm-root {shlex.quote(str(slurm_root))} "
            f"--profile {shlex.quote(str(profile_path))} "
            f"--repo-root {shlex.quote(str(repo_root))}",
            "",
        ]
    )
    path.write_text("\n".join(lines))
    path.chmod(path.stat().st_mode | 0o100)
    return path


def _planned_jobs(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for wave in manifest.get("wave_structure") or []:
        wave_id = int(wave["wave"])
        for job in wave.get("jobs") or []:
            rows.append({**job, "wave": wave_id})
    return rows


def _array_throttle(script: Path) -> str:
    """Return the rendered Slurm array throttle suffix, e.g. '%8'."""
    for line in script.read_text().splitlines():
        match = re.match(r"^#SBATCH\s+--array=\S+(%\d+)\s*$", line)
        if match:
            return match.group(1)
    return ""


def _chunk_worker_shim(
    *,
    original_script: Path,
    slurm_root: Path,
    global_start: int,
) -> Path:
    """Create an execution-only shim mapping local array IDs to bundle IDs.

    Sara limits the maximum ARRAY INDEX as well as the number of submitted
    array elements.  A frozen worker script for 4,769 bundles therefore cannot
    be submitted as --array=2000-2399 even though that slice is only 400 tasks.
    We preserve the original rendered worker byte-for-byte and derive a shim
    which changes only its TASK_ID assignment:

        TASK_ID = global_start + SLURM_ARRAY_TASK_ID

    All Slurm variables themselves remain local, so preemption/requeue targets
    the actual submitted array element rather than a nonexistent global index.
    """
    if global_start < 0:
        raise ResumeError(f"invalid negative chunk offset: {global_start}")

    text = original_script.read_text()
    needle = 'TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"'
    replacement = (
        f'TASK_ID="$(( {global_start} + ${{SLURM_ARRAY_TASK_ID:-0}} ))"'
    )
    if text.count(needle) != 1:
        raise ResumeError(
            f"{original_script.name}: expected exactly one frozen TASK_ID "
            f"assignment, found {text.count(needle)}"
        )

    shim_root = slurm_root / "staged_chunk_shims"
    shim_root.mkdir(parents=True, exist_ok=True)
    shim = shim_root / f"{original_script.stem}__offset_{global_start}.sbatch"
    rendered = text.replace(needle, replacement)
    if shim.is_file() and shim.read_text() != rendered:
        raise ResumeError(f"refusing to overwrite drifted chunk shim: {shim}")
    shim.write_text(rendered)
    shim.chmod(shim.stat().st_mode | 0o100)
    return shim


def _chunk_entries(
    manifest: dict[str, Any],
    script: str,
) -> list[dict[str, Any]]:
    return [
        row
        for row in manifest.get("jobs") or []
        if str(row.get("script") or "") == script
        and row.get("slurm_job_id")
        and row.get("array_start") is not None
        and row.get("array_end") is not None
    ]


def _has_legacy_full_submission(
    manifest: dict[str, Any],
    script: str,
) -> bool:
    return any(
        str(row.get("script") or "") == script
        and row.get("slurm_job_id")
        and row.get("array_start") is None
        and row.get("array_end") is None
        for row in manifest.get("jobs") or []
    )


def _covered_indices(
    manifest: dict[str, Any],
    script: str,
) -> set[int]:
    covered: set[int] = set()
    for row in _chunk_entries(manifest, script):
        start = int(row["array_start"])
        end = int(row["array_end"])
        covered.update(range(start, end + 1))
    return covered


def _job_fully_submitted(
    manifest: dict[str, Any],
    job: dict[str, Any],
) -> bool:
    script = str(job["script"])
    if _has_legacy_full_submission(manifest, script):
        return True
    total = int(job.get("n_array_tasks") or 0)
    if total <= 0:
        return False
    return len(_covered_indices(manifest, script)) >= total


def _next_missing_chunk(
    manifest: dict[str, Any],
    job: dict[str, Any],
    *,
    max_chunk_size: int,
) -> tuple[int, int] | None:
    total = int(job.get("n_array_tasks") or 0)
    if total <= 0:
        raise ResumeError(
            f"{job.get('script')}: planned job has invalid n_array_tasks={total}"
        )
    covered = _covered_indices(manifest, str(job["script"]))
    start = next((i for i in range(total) if i not in covered), None)
    if start is None:
        return None
    end = min(total - 1, start + max_chunk_size - 1)
    while end >= start and any(i in covered for i in range(start, end + 1)):
        end -= 1
    if end < start:
        end = start
    return start, end


def _write_stage_state(
    slurm_root: Path,
    **updates: Any,
) -> dict[str, Any]:
    path = slurm_root / "staged_resume.json"
    payload = _read_json(path) if path.is_file() else {}
    payload.update(updates)
    payload["updated_at"] = datetime.now(UTC).isoformat()
    _atomic_json(path, payload)
    return payload


def _queue_controller(
    *,
    slurm_root: Path,
    profile_path: Path,
    repo_root: Path,
    dependency: list[str],
    manifest: dict[str, Any],
    manifest_path: Path,
    cancellable_scripts: set[str] | None,
) -> str:
    controller = _controller_script(
        slurm_root=slurm_root,
        profile_path=profile_path,
        repo_root=repo_root,
    )

    for _ in range(30):
        job_id, output = _sbatch(controller, dependency)
        if job_id is not None:
            _write_stage_state(
                slurm_root,
                controller_job_id=job_id,
                controller_dependency=dependency,
                last_controller_sbatch_output=output,
            )
            return job_id
        if not _is_limit_error(output):
            raise ResumeError(f"controller sbatch failed: {output}")

        cancelled = _cancel_one_pending(
            manifest,
            allowed_scripts=cancellable_scripts,
        )
        if cancelled is not None:
            _atomic_json(manifest_path, manifest)
            cancelled_id = str(cancelled.get("slurm_job_id"))
            dependency[:] = [x for x in dependency if x != cancelled_id]
            _write_stage_state(
                slurm_root,
                last_limit_error=output,
                cancelled_to_reserve_controller_slot=cancelled,
            )
            # Slurm cancellation is asynchronous.
            time.sleep(2.0)
            continue

        # No pending campaign job is safe to sacrifice.  A running job may
        # finish shortly and free the association slot.
        time.sleep(10.0)

    raise ResumeError(
        "could not reserve one submission slot for the staged controller "
        "after repeated retries"
    )


def bootstrap(
    *,
    slurm_root: Path,
    profile_path: Path,
    repo_root: Path,
) -> None:
    manifest_path = slurm_root / "submission_manifest.json"
    if not manifest_path.is_file():
        raise ResumeError(f"no partial submission manifest at {manifest_path}")
    manifest = _read_json(manifest_path)
    if manifest.get("complete"):
        print("Campaign submission is already complete; nothing to resume.")
        return

    _validate_rendered_scripts(slurm_root, manifest)

    existing_state = slurm_root / "staged_resume.json"
    if existing_state.is_file():
        state = _read_json(existing_state)
        controller_id = str(state.get("controller_job_id") or "")
        controller_state = _job_state(controller_id) if controller_id else ""
        if controller_id and controller_state:
            print(
                f"Staged controller {controller_id} is already {controller_state}; "
                "nothing duplicated."
            )
            return

    dependency = [
        str(row["slurm_job_id"])
        for row in manifest.get("jobs") or []
        if row.get("slurm_job_id")
    ]
    # Prefer sacrificing the newest pending campaign job if the association
    # is completely full.  That job becomes simply "missing" and the
    # controller will submit it again in the correct wave.
    cancellable = {
        str(row.get("script"))
        for row in manifest.get("jobs") or []
        if row.get("script")
    }
    controller_id = _queue_controller(
        slurm_root=slurm_root,
        profile_path=profile_path,
        repo_root=repo_root,
        dependency=dependency,
        manifest=manifest,
        manifest_path=manifest_path,
        cancellable_scripts=cancellable,
    )
    manifest["state"] = "partial"
    manifest["complete"] = False
    manifest["partial_submission_failure"] = (
        "staged resume active after cluster submit-job limit"
    )
    _atomic_json(manifest_path, manifest)
    _write_stage_state(
        slurm_root,
        mode="wave_by_wave_afterany_controller",
        bootstrap_controller_job_id=controller_id,
        repo_root=str(repo_root),
        profile_path=str(profile_path),
    )
    print(
        f"Staged resume armed as controller job {controller_id}. "
        "It will submit later waves only after the currently queued work ends."
    )


def advance(
    *,
    slurm_root: Path,
    profile_path: Path,
    repo_root: Path,
) -> None:
    manifest_path = slurm_root / "submission_manifest.json"
    manifest = _read_json(manifest_path)
    _validate_rendered_scripts(slurm_root, manifest)

    planned = _planned_jobs(manifest)
    missing = [row for row in planned if not _job_fully_submitted(manifest, row)]
    if not missing:
        audit_script = str(manifest["final_audit_script"])
        if manifest.get("final_audit_job_id"):
            return
        job_id, output = _sbatch(slurm_root / audit_script, None)
        if job_id is None:
            if _is_limit_error(output):
                raise ResumeError(
                    "final audit hit the submit-job limit even though the "
                    "preceding staged wave has completed"
                )
            raise ResumeError(f"final audit sbatch failed: {output}")
        audit_entry = {
            "wave": None,
            "stage": "Z",
            "resource_class": "cpu_materialize",
            "script": audit_script,
            "role": "final_execution_audit",
            "n_array_tasks": 1,
            "slurm_job_id": job_id,
            "dependency": "staged_controller_afterany",
            "sbatch_output": output,
        }
        manifest.setdefault("jobs", []).append(audit_entry)
        manifest.setdefault("slurm_job_ids", []).append(job_id)
        manifest["n_jobs_submitted"] = len(manifest["jobs"])
        manifest["final_audit_job_id"] = job_id
        manifest["partial_submission_failure"] = None
        manifest["state"] = "submitted"
        manifest["complete"] = True
        _atomic_json(manifest_path, manifest)
        _write_stage_state(
            slurm_root,
            state="all_waves_submitted",
            final_audit_job_id=job_id,
        )
        print(f"All campaign waves complete; final audit submitted as {job_id}.")
        return

    next_wave = min(int(row["wave"]) for row in missing)
    wave_missing = [row for row in missing if int(row["wave"]) == next_wave]

    # Sara counts every array element against the association submit-job
    # limit. A rendered array can therefore be too large to submit even when
    # the user's queue is empty. Submit exactly ONE bounded slice per
    # controller cycle, preserving the rendered script and bundle manifest.
    # The following controller is dependent on that slice, so at most one
    # slice plus one controller needs association slots at a time.
    chunk_size = max(
        1,
        int(os.environ.get("PRESAGE_STAGED_ARRAY_CHUNK", DEFAULT_ARRAY_CHUNK_SIZE)),
    )

    job = wave_missing[0]
    script = str(job["script"])
    chunk = _next_missing_chunk(
        manifest,
        job,
        max_chunk_size=chunk_size,
    )
    if chunk is None:
        raise ResumeError(
            f"{script}: marked missing but no uncovered array indices remain"
        )

    start_index, end_index = chunk
    original_script = slurm_root / script
    throttle = _array_throttle(original_script)

    # Slurm's maximum array INDEX on Sara is lower than several of our frozen
    # manifests. Keep submitted indices local (always starting at zero) and
    # map them to the frozen global bundle index in a derived worker shim.
    # This also keeps SLURM_ARRAY_TASK_ID local for correct requeue semantics.
    shim = _chunk_worker_shim(
        original_script=original_script,
        slurm_root=slurm_root,
        global_start=start_index,
    )
    local_end = end_index - start_index
    array_override = f"0-{local_end}{throttle}"

    # Defensive backoff: if even the configured slice is too large for the
    # current association policy, halve it until Slurm accepts it (down to
    # one task). No submitted GLOBAL slice is repeated because coverage is
    # journaled immediately after sbatch succeeds.
    while True:
        job_id, output = _sbatch(
            shim,
            None,
            array_override=array_override,
        )
        if job_id is not None:
            break
        if not _is_limit_error(output):
            raise ResumeError(
                f"{script} global[{start_index}-{end_index}] "
                f"local[{array_override}]: sbatch failed: {output}"
            )
        if end_index == start_index:
            raise ResumeError(
                f"{script}: even a one-task array slice hit the association "
                f"submit-job limit: {output}"
            )
        end_index = start_index + max(0, (end_index - start_index) // 2)
        local_end = end_index - start_index
        array_override = f"0-{local_end}{throttle}"
        shim = _chunk_worker_shim(
            original_script=original_script,
            slurm_root=slurm_root,
            global_start=start_index,
        )

    entry = {
        **job,
        "slurm_job_id": job_id,
        "dependency": "staged_controller_afterany",
        "sbatch_output": output,
        "chunked_submission": True,
        "array_start": start_index,
        "array_end": end_index,
        "array_override": array_override,
        "global_array_start": start_index,
        "global_array_end": end_index,
        "chunk_worker_shim": str(shim),
        "planned_n_array_tasks": int(job["n_array_tasks"]),
        "n_array_tasks": end_index - start_index + 1,
    }
    manifest.setdefault("jobs", []).append(entry)
    manifest.setdefault("slurm_job_ids", []).append(job_id)
    manifest["n_jobs_submitted"] = len(manifest["jobs"])
    _atomic_json(manifest_path, manifest)

    dependency = [str(job_id)]
    controller_id = _queue_controller(
        slurm_root=slurm_root,
        profile_path=profile_path,
        repo_root=repo_root,
        dependency=dependency,
        manifest=manifest,
        manifest_path=manifest_path,
        cancellable_scripts={script},
    )
    manifest["state"] = "partial"
    manifest["complete"] = False
    manifest["partial_submission_failure"] = (
        f"staged resume active; wave {next_wave} chunked under association limit"
    )
    _atomic_json(manifest_path, manifest)
    _write_stage_state(
        slurm_root,
        state="waiting_for_wave",
        last_submitted_wave=next_wave,
        next_controller_job_id=controller_id,
        current_wave_job_ids=dependency,
        current_script=script,
        current_array_override=array_override,
        current_global_array_range=f"{start_index}-{end_index}",
        current_chunk_worker_shim=str(shim),
    )
    print(
        f"wave {next_wave}: submitted {script} "
        f"global[{start_index}-{end_index}] local[{array_override}] as {job_id}; "
        f"controller {controller_id} will continue afterany."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bootstrap", action="store_true")
    mode.add_argument("--advance", action="store_true")
    parser.add_argument("--slurm-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    args = parser.parse_args()

    slurm_root = args.slurm_root.resolve()
    profile_path = args.profile.resolve()
    repo_root = args.repo_root.resolve()

    if args.bootstrap:
        bootstrap(
            slurm_root=slurm_root,
            profile_path=profile_path,
            repo_root=repo_root,
        )
    else:
        advance(
            slurm_root=slurm_root,
            profile_path=profile_path,
            repo_root=repo_root,
        )


if __name__ == "__main__":
    main()
