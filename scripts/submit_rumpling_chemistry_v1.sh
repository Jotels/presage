#!/usr/bin/env bash
set -euo pipefail

# One-command launcher for the POST-v4 rumpling-chemistry companion.
#
# Run after rumpling-response v4 has produced the required relaxed source
# states:
#
#   bash scripts/submit_rumpling_chemistry_v1.sh
#
# It never modifies the v4 plan or results.

REPO="$($(git rev-parse --show-toplevel))"
cd "$REPO"

RUNTIME="${RUNTIME:-/home/scratch12/jels/presage/runtime/rumpling_chemistry_v1}"
PLAN_ROOT="$RUNTIME/plan"
RESULTS_ROOT="$RUNTIME/results"
SLURM_ROOT="$RUNTIME/slurm"
LOG_ROOT="$RUNTIME/driver_logs"
PROFILE_DERIVED="$RUNTIME/slurm_profile.yaml"

V4_RESULTS="/home/scratch12/jels/presage/runtime/rumpling_response_v4/results"
SCOPE="configs/rumpling_chemistry_v1.yaml"
CAMPAIGN_CONFIG="configs/rumpling_chemistry_v1_campaign.yaml"
SURFACE_CONFIG="configs/surface_ensemble_rumpling_chemistry_v1.yaml"

mkdir -p "$RUNTIME" "$RESULTS_ROOT" "$LOG_ROOT"

if [ -z "${PROFILE:-}" ]; then
  PROFILE="configs/slurm_ordering_v3.local.yaml"
fi
if [ ! -f "$PROFILE" ]; then
  echo "Missing Sara profile: $PROFILE"
  exit 2
fi

echo "Rumpling chemistry v1"
echo "====================="
echo "repo:         $REPO"
echo "runtime:      $RUNTIME"
echo "v4 source:    $V4_RESULTS"
echo

# A completed submission manifest means do not submit twice.
if [ -f "$SLURM_ROOT/chemistry_submission_manifest.json" ]; then
  COMPLETE="$(
    uv run --frozen python - <<PY
import json
from pathlib import Path
p=Path("$SLURM_ROOT/chemistry_submission_manifest.json")
x=json.loads(p.read_text())
print("1" if x.get("all_jobs_submitted") else "0")
PY
  )"
  if [ "$COMPLETE" = "1" ]; then
    echo "Chemistry campaign is already fully submitted."
    exit 0
  fi
  PYTHONPATH=src uv run --frozen python \
    scripts/staged_submit_rumpling_chemistry_v1.py \
    --bootstrap \
    --slurm-root "$SLURM_ROOT" \
    --repo-root "$REPO" \
    --profile "$PROFILE_DERIVED"
  exit 0
fi

# Derive a companion-only execution profile. This changes execution paths only,
# never scientific identity.
PROFILE="$PROFILE" PROFILE_DERIVED="$PROFILE_DERIVED" RESULTS_ROOT="$RESULTS_ROOT" RUNTIME="$RUNTIME" \
uv run --frozen python - <<'PY'
import os
from pathlib import Path
import yaml

src = Path(os.environ["PROFILE"])
dst = Path(os.environ["PROFILE_DERIVED"])
results = os.environ["RESULTS_ROOT"]
runtime = os.environ["RUNTIME"]

raw = yaml.safe_load(src.read_text())
raw["profile_name"] = str(raw.get("profile_name", "sara")) + "-rumpling-chemistry-v1"
raw.setdefault("runtime", {})["results_root"] = results
raw.setdefault("logs", {})["directory"] = f"{runtime}/slurm_logs"
telemetry = raw.setdefault("telemetry", {}).setdefault("wandb", {})
telemetry["directory"] = f"{runtime}/wandb"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(yaml.safe_dump(raw, sort_keys=False))
PY

echo "[1/4] Building companion plan from completed v4 structures..."
set +e
PYTHONPATH=src uv run --frozen python scripts/build_rumpling_chemistry_v1.py \
  --scope "$SCOPE" \
  --campaign-config "$CAMPAIGN_CONFIG" \
  --surface-config "$SURFACE_CONFIG" \
  --output "$PLAN_ROOT" \
  --force \
  >"$LOG_ROOT/build.log" 2>&1
BUILD_EXIT=$?
set -e

if [ "$BUILD_EXIT" -ne 0 ]; then
  echo
  echo "Companion is not ready to launch yet."
  tail -n 30 "$LOG_ROOT/build.log"
  echo
  echo "Nothing was submitted. Re-run this same command after v4 has progressed."
  exit "$BUILD_EXIT"
fi
tail -n 20 "$LOG_ROOT/build.log"

echo
echo "[2/4] Hydrating immutable v4 source nodes..."
PLAN_ROOT="$PLAN_ROOT" RESULTS_ROOT="$RESULTS_ROOT" V4_RESULTS="$V4_RESULTS" \
uv run --frozen python - <<'PY' >"$LOG_ROOT/source_reuse.log" 2>&1
import json
import os
from pathlib import Path

plan = Path(os.environ["PLAN_ROOT"])
target = Path(os.environ["RESULTS_ROOT"])
source = Path(os.environ["V4_RESULTS"])
contract = json.loads((plan / "rumpling_chemistry_source.json").read_text())

linked = already = 0
for node_id in contract["source_node_ids"]:
    src = source / "nodes" / node_id
    marker = src / "node_result.json"
    if not marker.is_file():
        raise SystemExit(f"required v4 source node has no completion marker: {node_id}")
    payload = json.loads(marker.read_text())
    if payload.get("state") != "success":
        raise SystemExit(
            f"required v4 source node is not successful: {node_id} "
            f"({payload.get('state')})"
        )
    dst = target / "nodes" / node_id
    if (dst / "node_result.json").is_file():
        already += 1
        continue
    if dst.exists() or dst.is_symlink():
        raise SystemExit(f"refusing to overwrite nonempty companion node path: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src.resolve(), target_is_directory=True)
    linked += 1

print(json.dumps({"linked": linked, "already_present": already}, indent=2))
PY
cat "$LOG_ROOT/source_reuse.log"

echo
echo "[3/4] Auditing and rendering only NEW chemistry work..."
PYTHONPATH=src uv run --frozen presage campaign audit \
  --root "$PLAN_ROOT" >"$LOG_ROOT/audit.log" 2>&1
tail -n 20 "$LOG_ROOT/audit.log"

rm -rf "$SLURM_ROOT"
mkdir -p "$SLURM_ROOT"

PLAN_ROOT="$PLAN_ROOT" RESULTS_ROOT="$RESULTS_ROOT" SLURM_ROOT="$SLURM_ROOT" PROFILE_DERIVED="$PROFILE_DERIVED" \
PYTHONPATH=src uv run --frozen python - <<'PY' >"$LOG_ROOT/render.log" 2>&1
import json
import os
from pathlib import Path

from presage.campaign import store
from presage.campaign.slurm import load_slurm_profile, render_campaign
from presage.campaign.status import read_node_result

plan = Path(os.environ["PLAN_ROOT"])
results = Path(os.environ["RESULTS_ROOT"])
slurm = Path(os.environ["SLURM_ROOT"])
profile = load_slurm_profile(Path(os.environ["PROFILE_DERIVED"]))

all_nodes = store.read_nodes(plan)
pending = []
for node in all_nodes:
    result = read_node_result(results, node.node_id)
    if result is None or result.state != "success":
        pending.append(node)

summary = render_campaign(
    nodes=pending,
    profile=profile,
    campaign_root=plan,
    output_root=slurm,
)
print(json.dumps({
    "plan_nodes": len(all_nodes),
    "already_complete_source_nodes": len(all_nodes) - len(pending),
    "new_nodes_to_execute": len(pending),
    "mandatory_scripts": len(summary["stage_jobs"]),
    "stage_g_scripts": len(summary["stage_g_jobs"]),
    "array_tasks": summary["n_bundles"],
}, indent=2))
PY
cat "$LOG_ROOT/render.log"

echo
echo "[4/4] Starting wave-by-wave Slurm submission..."
PYTHONPATH=src uv run --frozen python \
  scripts/staged_submit_rumpling_chemistry_v1.py \
  --bootstrap \
  --slurm-root "$SLURM_ROOT" \
  --repo-root "$REPO" \
  --profile "$PROFILE_DERIVED"

echo
echo "Chemistry companion is staged under:"
echo "  $RUNTIME"
