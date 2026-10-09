#!/usr/bin/env bash
set -euo pipefail

REPO="$(git rev-parse --show-toplevel)"
cd "$REPO"

PLAN="/home/scratch12/jels/presage/runtime/rumpling_response_v4/plan"
RESULTS="/home/scratch12/jels/presage/runtime/rumpling_response_v4/results"
REPAIR_DIR="/home/scratch12/jels/presage/runtime/rumpling_response_v4/slurm/fixcart_repair"
BUNDLE="$REPAIR_DIR/bundles_fixcart_repair.json"

mkdir -p "$REPAIR_DIR"

PLAN="$PLAN" RESULTS="$RESULTS" BUNDLE="$BUNDLE" PYTHONPATH=src uv run --frozen python - <<'PY'
import json
import os
from pathlib import Path

from presage.campaign import store

plan = Path(os.environ["PLAN"])
results = Path(os.environ["RESULTS"])
bundle = Path(os.environ["BUNDLE"])

nodes = store.read_nodes(plan)
by_id = {n.node_id: n for n in nodes}

failed = []
unexpected = []
for marker in sorted((results / "nodes").glob("*/node_result.json")):
    payload = json.loads(marker.read_text())
    if payload.get("state") != "failed":
        continue
    node_id = str(payload["node_id"])
    node = by_id.get(node_id)
    reason = str(payload.get("failure_reason") or "")
    recipe = node.materialization_recipe if node is not None else None
    fixcart_failure = (
        ("UnsupportedConstraintError" in reason and "FixCartesian" in reason)
        or (
            "Unknown constraint type in canonicalization" in reason
            and "FixCartesian" in reason
        )
    )
    is_target = (
        node is not None
        and node.node_kind == "surface_derived_materialize"
        and node.workflow_kind == "materialize"
        and isinstance(recipe, dict)
        and recipe.get("kind") == "rumpling_amplitude_reference"
        and fixcart_failure
    )
    if is_target:
        failed.append(node_id)
    else:
        unexpected.append(
            {
                "node_id": node_id,
                "node_kind": None if node is None else node.node_kind,
                "failure_class": payload.get("failure_class"),
                "failure_reason": reason[:240],
            }
        )

if unexpected:
    print("REFUSING REPAIR: unrelated failed nodes are present:")
    for row in unexpected[:20]:
        print(json.dumps(row, sort_keys=True))
    raise SystemExit(2)

if not failed:
    print("No matching FixCartesian materialization failures remain.")
    raise SystemExit(0)

bundle.write_text(
    json.dumps(
        {
            "bundles": [
                {
                    "task_index": 0,
                    "bundle_id": "v4-fixcart-materialization-repair",
                    "node_ids": failed,
                }
            ]
        },
        indent=2,
        sort_keys=True,
    )
)
print(f"targeted failed materializers: {len(failed)}")
print(f"bundle: {bundle}")
PY

if [ ! -f "$BUNDLE" ]; then
  exit 0
fi

echo
echo "Re-running only targeted CPU materializers..."
PYTHONPATH=src uv run --frozen presage ordering run-bundle   --root "$PLAN"   --bundle-manifest "$BUNDLE"   --task-index 0   --stage E   --resource-class cpu_materialize   --results-root "$RESULTS"   --device cpu   --execute

echo
echo "Post-repair targeted state:"
PLAN="$PLAN" RESULTS="$RESULTS" PYTHONPATH=src uv run --frozen python - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path

from presage.campaign import store

plan = Path(os.environ["PLAN"])
results = Path(os.environ["RESULTS"])
by_id = {n.node_id: n for n in store.read_nodes(plan)}

states = Counter()
targets = 0
for marker in (results / "nodes").glob("*/node_result.json"):
    payload = json.loads(marker.read_text())
    node = by_id.get(str(payload.get("node_id")))
    if node is None:
        continue
    recipe = node.materialization_recipe
    if (
        node.node_kind == "surface_derived_materialize"
        and isinstance(recipe, dict)
        and recipe.get("kind") == "rumpling_amplitude_reference"
    ):
        targets += 1
        states[str(payload.get("state"))] += 1

print(f"rumpling-amplitude materializers with results: {targets}")
print(dict(states))
PY
