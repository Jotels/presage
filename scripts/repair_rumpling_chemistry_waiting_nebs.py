#!/usr/bin/env python3
"""Targeted repair submitter for stale waiting rumpling-chemistry NEBs.

Repairs only Stage-G NEB nodes whose current result is:
  state=waiting, failure_class=missing_upstream
AND whose two endpoint relaxations are NOW both successful.

This is specifically for the multi-pair endpoint-role parsing bug fixed by
commit 6864125. Successful and genuinely not-converged NEBs are never
resubmitted. A waiting NEB with a still-unsuccessful endpoint is also left
untouched.

Submission is chunked so Sara's AssocMaxSubmitJobLimit is respected.
Scientific node IDs, workflow parameters and the frozen campaign plan are
unchanged; this is execution-only repair.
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

from presage.campaign import store
from presage.campaign.resources import ExecutionBundle
from presage.campaign.slurm import (
    load_slurm_profile,
    render_stage_script,
    sbatch_directives,
)
from presage.campaign.status import read_node_result

DEFAULT_RUNTIME = Path(
    "/home/scratch12/jels/presage/runtime/rumpling_chemistry_v1"
)
DEFAULT_CHUNK = 350

LIMIT_MARKERS = (
    "AssocMaxSubmitJobLimit",
    "QOSMaxSubmitJob",
    "MaxSubmitJob",
    "job submit limit",
    "violates accounting/QOS policy",
)


class RepairError(RuntimeError):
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
        raise RepairError(
            f"{base}: expected exactly one TASK_ID assignment, "
            f"found {text.count(needle)}"
        )
    path = root / "chunk_shims" / f"{base.stem}__offset_{offset}.sbatch"
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = text.replace(needle, replacement)
    if path.is_file() and path.read_text() != rendered:
        raise RepairError(f"refusing to overwrite drifted shim: {path}")
    path.write_text(rendered)
    path.chmod(path.stat().st_mode | 0o100)
    return path


def _repairable_nodes(plan: Path, results: Path) -> tuple[list[Any], list[Any]]:
    repairable: list[Any] = []
    still_bad_upstream: list[Any] = []

    for node in store.read_nodes(plan):
        if node.node_kind != "neb" or node.stage != "G":
            continue
        result = read_node_result(results, node.node_id)
        if (
            result is None
            or result.state != "waiting"
            or result.failure_class != "missing_upstream"
        ):
            continue

        upstream = [read_node_result(results, u) for u in node.upstream_node_ids]
        if len(upstream) != 2 or not all(
            r is not None and r.state == "success" for r in upstream
        ):
            still_bad_upstream.append(node)
            continue
        repairable.append(node)

    repairable.sort(key=lambda n: n.node_id)
    still_bad_upstream.sort(key=lambda n: n.node_id)
    return repairable, still_bad_upstream


def _render(
    *,
    runtime: Path,
    repo_root: Path,
) -> tuple[Path, Path, int, int]:
    plan = runtime / "plan"
    results = runtime / "results"
    profile_path = runtime / "slurm_profile.yaml"
    repair_root = runtime / "neb_repair"
    repair_root.mkdir(parents=True, exist_ok=True)

    if not profile_path.is_file():
        raise RepairError(f"missing derived profile: {profile_path}")

    repairable, still_bad = _repairable_nodes(plan, results)
    if not repairable:
        raise RepairError("no repairable stale-waiting NEBs found")

    resource_classes = {str(n.resource_class or "unassigned") for n in repairable}
    if len(resource_classes) != 1:
        raise RepairError(
            f"expected one NEB resource class, got {sorted(resource_classes)}"
        )
    resource_class = next(iter(resource_classes))

    bundles = [
        ExecutionBundle(
            bundle_id=f"G-{resource_class}-repair-{i:05d}",
            stage="G",
            resource_class=resource_class,
            node_ids=[node.node_id],
        )
        for i, node in enumerate(repairable)
    ]

    manifest = repair_root / "waiting_neb_bundles.json"
    manifest.write_text(
        json.dumps(
            {
                "wave": None,
                "stage": "G",
                "gates_on_mandatory_wave": None,
                "resource_class": resource_class,
                "node_kinds": ["neb"],
                "n_array_tasks": len(bundles),
                "note": (
                    "Execution-only targeted repair of stale waiting NEBs. "
                    "Every listed node had missing_upstream recorded earlier "
                    "and has two successful endpoint relaxations now."
                ),
                "bundles": [
                    {
                        "task_index": i,
                        "bundle_id": bundle.bundle_id,
                        "node_ids": bundle.node_ids,
                    }
                    for i, bundle in enumerate(bundles)
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )

    profile = load_slurm_profile(profile_path)
    base = repair_root / "waiting_neb_repair.sbatch"
    base.write_text(
        render_stage_script(
            profile=profile,
            campaign_root=plan,
            stage="G",
            resource_class=resource_class,
            bundles=bundles,
            bundle_manifest_path=str(manifest),
            gates_on_mandatory_wave=1,
        )
    )
    base.chmod(base.stat().st_mode | 0o100)

    summary = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "repo_root": str(repo_root),
        "runtime": str(runtime),
        "repairable_waiting_nebs": len(repairable),
        "waiting_nebs_still_bad_upstream": len(still_bad),
        "resource_class": resource_class,
        "bundle_manifest": str(manifest),
        "base_script": str(base),
        "jobs": [],
        "next_index": 0,
        "complete": False,
    }
    _atomic(repair_root / "repair_submission.json", summary)
    return base, repair_root, len(repairable), len(still_bad)


def _controller(
    *,
    runtime: Path,
    repo_root: Path,
) -> Path:
    profile = load_slurm_profile(runtime / "slurm_profile.yaml")
    repair_root = runtime / "neb_repair"
    path = repair_root / "repair_controller.sbatch"
    header = sbatch_directives(
        profile=profile,
        job_name="rc1-neb-repair-stage",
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
            "scripts/repair_rumpling_chemistry_waiting_nebs.py "
            "--advance "
            f"--runtime {shlex.quote(str(runtime))} "
            f"--repo-root {shlex.quote(str(repo_root))}",
            "",
        ]
    )
    path.write_text("\n".join(lines))
    path.chmod(path.stat().st_mode | 0o100)
    return path


def advance(*, runtime: Path, repo_root: Path) -> None:
    repair_root = runtime / "neb_repair"
    state_path = repair_root / "repair_submission.json"
    if not state_path.is_file():
        raise RepairError(
            f"missing repair state {state_path}; run --bootstrap first"
        )
    state = _read(state_path)
    if state.get("complete"):
        print("waiting-NEB repair submission is already complete")
        return

    manifest = _read(Path(state["bundle_manifest"]))
    total = int(manifest["n_array_tasks"])
    start = int(state.get("next_index", 0))
    if start >= total:
        state["complete"] = True
        state["completed_at"] = datetime.now(UTC).isoformat()
        _atomic(state_path, state)
        print(f"waiting-NEB repair fully submitted: {total} NEBs")
        return

    chunk_size = max(
        1, int(os.environ.get("PRESAGE_REPAIR_ARRAY_CHUNK", DEFAULT_CHUNK))
    )
    end = min(total - 1, start + chunk_size - 1)
    base = Path(state["base_script"])
    throttle = _array_throttle(base)

    while True:
        shim = _chunk_shim(base, repair_root, start)
        local_end = end - start
        array = f"0-{local_end}{throttle}"
        job_id, output = _sbatch(shim, array_override=array)
        if job_id is not None:
            break
        if not _limit(output):
            raise RepairError(
                f"repair global[{start}-{end}] submit failed: {output}"
            )
        if end == start:
            raise RepairError(
                f"even one repair task hit Sara's submit limit: {output}"
            )
        end = start + max(0, (end - start) // 2)

    entry = {
        "slurm_job_id": job_id,
        "global_start": start,
        "global_end": end,
        "n_array_tasks": end - start + 1,
        "array_override": array,
        "shim": str(shim),
        "sbatch_output": output,
    }
    state.setdefault("jobs", []).append(entry)
    state["next_index"] = end + 1
    state["updated_at"] = datetime.now(UTC).isoformat()
    _atomic(state_path, state)

    controller = _controller(runtime=runtime, repo_root=repo_root)
    controller_id = None
    last = ""
    for _ in range(30):
        controller_id, last = _sbatch(controller, dependency=[job_id])
        if controller_id is not None:
            break
        if not _limit(last):
            raise RepairError(f"controller submit failed: {last}")
        time.sleep(5)
    if controller_id is None:
        raise RepairError(f"controller submit limit persisted: {last}")

    state = _read(state_path)
    state["controller_job_id"] = controller_id
    state["updated_at"] = datetime.now(UTC).isoformat()
    _atomic(state_path, state)

    print(
        f"repair NEBs {start}-{end} submitted "
        f"({end-start+1} task(s)); controller {controller_id} continues afterany"
    )


def bootstrap(*, runtime: Path, repo_root: Path) -> None:
    repair_root = runtime / "neb_repair"
    state_path = repair_root / "repair_submission.json"
    if state_path.is_file():
        state = _read(state_path)
        if state.get("complete"):
            print("waiting-NEB repair submission is already complete")
            return
        print("existing waiting-NEB repair state found; advancing")
        advance(runtime=runtime, repo_root=repo_root)
        return

    _base, _root, n_repair, n_bad = _render(
        runtime=runtime,
        repo_root=repo_root,
    )
    print(f"repairable stale-waiting NEBs: {n_repair}")
    print(f"waiting NEBs left untouched due unsuccessful endpoint: {n_bad}")
    advance(runtime=runtime, repo_root=repo_root)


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
        bootstrap(runtime=runtime, repo_root=repo_root)
    else:
        advance(runtime=runtime, repo_root=repo_root)


if __name__ == "__main__":
    main()
