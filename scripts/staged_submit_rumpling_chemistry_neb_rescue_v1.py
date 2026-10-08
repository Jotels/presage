#!/usr/bin/env python3
"""Chunked staged submitter for the chemistry NEB rescue v1.

Sara counts array elements against AssocMaxSubmitJobLimit. This submitter
therefore queues one bounded rescue-array slice, then a tiny afterany
controller which submits the next slice after the previous slice leaves Slurm.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from presage.campaign.slurm import load_slurm_profile, sbatch_directives

DEFAULT_RUNTIME = Path(
    "/home/scratch12/jels/presage/runtime/rumpling_chemistry_neb_rescue_v1"
)
DEFAULT_CHUNK = 350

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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _limit(message: str) -> bool:
    lower = message.lower()
    return any(marker.lower() in lower for marker in LIMIT_MARKERS)


def _sbatch(
    script: Path,
    *,
    dependency: list[str] | None = None,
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
    if run.returncode != 0:
        return None, output
    job_id = run.stdout.strip().split(";")[0].strip()
    return (job_id or None), output


def _array_throttle(script: Path) -> str:
    for line in script.read_text().splitlines():
        match = re.match(r"^#SBATCH\s+--array=\S+(%\d+)\s*$", line)
        if match:
            return match.group(1)
    return ""


def _chunk_shim(base: Path, root: Path, offset: int) -> Path:
    text = base.read_text()
    needle = 'TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"'
    replacement = f'TASK_ID="$(( {offset} + ${{SLURM_ARRAY_TASK_ID:-0}} ))"'
    if text.count(needle) != 1:
        raise SubmitError(
            f"{base}: expected exactly one TASK_ID assignment, "
            f"found {text.count(needle)}"
        )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{base.stem}__offset_{offset}.sbatch"
    rendered = text.replace(needle, replacement)
    if path.is_file() and path.read_text() != rendered:
        raise SubmitError(f"refusing to overwrite drifted chunk shim: {path}")
    path.write_text(rendered)
    path.chmod(path.stat().st_mode | 0o100)
    return path


def _controller(runtime: Path, repo_root: Path) -> Path:
    profile = load_slurm_profile(runtime / "slurm_profile.yaml")
    slurm_root = runtime / "slurm"
    path = slurm_root / "neb_rescue_controller.sbatch"
    header = sbatch_directives(
        profile=profile,
        job_name="rc-neb-rescue-stage",
        resource_class="cpu_materialize",
        stage="G",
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
        lines.append(f"cd {shlex.quote(str(profile.environment.working_directory))}")
    else:
        lines.append(f"cd {shlex.quote(str(repo_root))}")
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
            "scripts/staged_submit_rumpling_chemistry_neb_rescue_v1.py "
            "--advance "
            f"--runtime {shlex.quote(str(runtime))} "
            f"--repo-root {shlex.quote(str(repo_root))}",
            "",
        ]
    )
    path.write_text("\n".join(lines))
    path.chmod(path.stat().st_mode | 0o100)
    return path


def advance(runtime: Path, repo_root: Path) -> None:
    slurm_root = runtime / "slurm"
    render = _read(slurm_root / "rescue_render.json")
    state_path = slurm_root / "rescue_submission.json"
    state = _read(state_path)

    if state.get("complete"):
        print("chemistry NEB rescue submission is already complete")
        return

    total = int(render["n_array_tasks"])
    start = int(state.get("next_index", 0))
    if start >= total:
        state["complete"] = True
        state["completed_at"] = datetime.now(UTC).isoformat()
        _atomic(state_path, state)
        print(f"chemistry NEB rescue fully submitted: {total} bands")
        return

    chunk_size = max(
        1,
        int(os.environ.get("PRESAGE_RESCUE_ARRAY_CHUNK", DEFAULT_CHUNK)),
    )
    end = min(total - 1, start + chunk_size - 1)
    base = Path(render["base_script"])
    throttle = _array_throttle(base)

    while True:
        shim = _chunk_shim(base, slurm_root / "chunk_shims", start)
        local_end = end - start
        array_override = f"0-{local_end}{throttle}"
        job_id, output = _sbatch(
            shim,
            array_override=array_override,
        )
        if job_id is not None:
            break
        if not _limit(output):
            raise SubmitError(
                f"rescue global[{start}-{end}] submit failed: {output}"
            )
        if end == start:
            raise SubmitError(
                f"even one rescue task hit Sara's submit limit: {output}"
            )
        end = start + max(0, (end - start) // 2)

    state.setdefault("jobs", []).append(
        {
            "slurm_job_id": job_id,
            "global_start": start,
            "global_end": end,
            "n_array_tasks": end - start + 1,
            "array_override": array_override,
            "shim": str(shim),
            "sbatch_output": output,
        }
    )
    state["next_index"] = end + 1
    state["updated_at"] = datetime.now(UTC).isoformat()
    _atomic(state_path, state)

    controller = _controller(runtime, repo_root)
    controller_id = None
    last = ""
    for _ in range(30):
        controller_id, last = _sbatch(
            controller,
            dependency=[str(job_id)],
        )
        if controller_id is not None:
            break
        if not _limit(last):
            raise SubmitError(f"controller submit failed: {last}")
        time.sleep(5)

    if controller_id is None:
        raise SubmitError(f"controller submit limit persisted: {last}")

    state = _read(state_path)
    state["controller_job_id"] = controller_id
    state["updated_at"] = datetime.now(UTC).isoformat()
    _atomic(state_path, state)

    print(
        f"rescue NEBs {start}-{end} submitted "
        f"({end-start+1} task(s)); controller {controller_id} continues afterany"
    )


def bootstrap(runtime: Path, repo_root: Path) -> None:
    slurm_root = runtime / "slurm"
    render_path = slurm_root / "rescue_render.json"
    if not render_path.is_file():
        raise SubmitError(f"missing rescue render metadata: {render_path}")

    state_path = slurm_root / "rescue_submission.json"
    if not state_path.is_file():
        render = _read(render_path)
        state = {
            "schema_version": 1,
            "created_at": datetime.now(UTC).isoformat(),
            "next_index": 0,
            "n_array_tasks": int(render["n_array_tasks"]),
            "jobs": [],
            "complete": False,
        }
        _atomic(state_path, state)
    else:
        state = _read(state_path)
        if state.get("complete"):
            print("chemistry NEB rescue submission is already complete")
            return
        print("existing chemistry NEB rescue submission found; advancing")

    advance(runtime, repo_root)


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bootstrap", action="store_true")
    mode.add_argument("--advance", action="store_true")
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    runtime = args.runtime.resolve()
    repo_root = args.repo_root.resolve()
    if args.bootstrap:
        bootstrap(runtime, repo_root)
    else:
        advance(runtime, repo_root)


if __name__ == "__main__":
    main()
