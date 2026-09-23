#!/usr/bin/env bash
set -euo pipefail

REPO="$(git rev-parse --show-toplevel)"
cd "$REPO"

PLAN="/home/scratch12/jels/presage/runtime/rumpling_response_v4/plan"
RESULTS="/home/scratch12/jels/presage/runtime/rumpling_response_v4/results"
REPAIR_ROOT="/home/scratch12/jels/presage/runtime/rumpling_response_v4/slurm/fixcart_relax_repair"
PROFILE="configs/slurm_ordering_v3.local.yaml"

mkdir -p "$(dirname "$REPAIR_ROOT")"

PLAN="$PLAN" RESULTS="$RESULTS" REPAIR_ROOT="$REPAIR_ROOT" PROFILE="$PROFILE" PYTHONPATH=src uv run --frozen python - <<'PY'
import json
import os
import shutil
import subprocess
from pathlib import Path

from presage.campaign import store as campaign_store
from presage.campaign.slurm import load_slurm_profile
from presage.campaign.status import read_node_result
from presage.ordering.slurm import render

plan = Path(os.environ["PLAN"])
results = Path(os.environ["RESULTS"])
repair = Path(os.environ["REPAIR_ROOT"])
profile_path = Path(os.environ["PROFILE"])

nodes = campaign_store.read_nodes(plan)
by_id = {n.node_id: n for n in nodes}

targets = []
refused = []

for node in nodes:
    result = read_node_result(results, node.node_id)
    if result is None or result.state != "blocked":
        continue
    if "/rumpling_ref:" not in node.hypothesis_key:
        continue
    if node.workflow_kind != "relaxation":
        continue

    upstream = [by_id[u] for u in node.upstream_node_ids if u in by_id]
    if len(upstream) != 1:
        refused.append((node.node_id, "expected exactly one upstream"))
        continue

    parent = upstream[0]
    recipe = parent.materialization_recipe
    parent_result = read_node_result(results, parent.node_id)

    ok = (
        parent.workflow_kind == "materialize"
        and isinstance(recipe, dict)
        and recipe.get("kind") == "rumpling_amplitude_reference"
        and parent_result is not None
        and parent_result.state == "success"
        and result.failure_class == "invalid_materialization"
        and "prerequisite" in (result.failure_reason or "")
        and "terminal non-success state" in (result.failure_reason or "")
    )
    if not ok:
        refused.append(
            (
                node.node_id,
                (
                    f"parent_kind={parent.node_kind} "
                    f"recipe_kind={None if not isinstance(recipe, dict) else recipe.get('kind')} "
                    f"parent_state={None if parent_result is None else parent_result.state} "
                    f"reason={(result.failure_reason or '')[:160]}"
                ),
            )
        )
        continue
    targets.append(node)

if refused:
    print("REFUSING: found rumpling relaxation blocks outside the exact repair contract:")
    for node_id, reason in refused[:20]:
        print(f"  {node_id[:12]}  {reason}")
    raise SystemExit(2)

if not targets:
    print("No blocked rumpling relaxations with repaired successful parents remain.")
    raise SystemExit(0)

if repair.exists():
    submission = repair / "repair_submission.json"
    if submission.is_file():
        payload = json.loads(submission.read_text())
        print(
            "Repair wave already submitted: "
            f"{payload.get('slurm_job_ids', [])}. Refusing duplicate submission."
        )
        raise SystemExit(0)
    shutil.rmtree(repair)

profile = load_slurm_profile(profile_path)
summary = render(
    plan_root=plan,
    nodes=targets,
    profile=profile,
    output_root=repair,
    results_root=results,
    device="cuda",
)

jobs = summary.get("jobs", [])
if not jobs:
    raise SystemExit("target nodes were found but render produced no repair jobs")

rendered_ids = []
for job in jobs:
    manifest = json.loads((repair / job["bundle_manifest"]).read_text())
    for bundle in manifest["bundles"]:
        rendered_ids.extend(bundle["node_ids"])

target_ids = sorted(n.node_id for n in targets)
if sorted(rendered_ids) != target_ids:
    raise SystemExit(
        f"repair render mismatch: targeted {len(target_ids)} node(s), "
        f"rendered {len(rendered_ids)}"
    )

print("PRESAGE rumpling-relax repair")
print("=============================")
print(f"target blocked relaxations: {len(targets)}")
print(f"repair jobs:                {len(jobs)}")
print(f"array tasks:                {sum(int(j['n_array_tasks']) for j in jobs)}")
print(f"repair root:                {repair}")

job_ids = []
for job in jobs:
    run = subprocess.run(
        ["sbatch", "--parsable", str(repair / job["script"])],
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        raise SystemExit(
            f"sbatch failed for {job['script']}: "
            f"{run.stderr.strip() or run.stdout.strip()}"
        )
    job_id = run.stdout.strip().split(";")[0]
    job_ids.append(job_id)
    print(f"submitted {job['script']} -> {job_id}")

(repair / "repair_submission.json").write_text(
    json.dumps(
        {
            "target_node_ids": target_ids,
            "slurm_job_ids": job_ids,
            "n_targets": len(target_ids),
        },
        indent=2,
        sort_keys=True,
    )
)
print(f"submitted repair job id(s): {', '.join(job_ids)}")
PY
