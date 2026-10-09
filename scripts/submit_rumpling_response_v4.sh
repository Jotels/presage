#!/usr/bin/env bash
set -euo pipefail

# One-shot builder + launcher for the comprehensive rumpling-response v4 DAG.
# Run from anywhere inside the presage checkout:
#
#   bash scripts/submit_rumpling_response_v4.sh
#
# Optional overrides:
#   PROFILE=/path/to/slurm_profile.yaml
#   RUNTIME=/home/scratch12/jels/presage/runtime/rumpling_response_v4
#   V2_RESULTS_ROOT=/path/to/frozen/production_v2/results
#   V3_RESULTS_ROOT=/path/to/completed/ordering_v3/results

REPO="$(git rev-parse --show-toplevel)"
cd "$REPO"

RUNTIME="${RUNTIME:-/home/scratch12/jels/presage/runtime/rumpling_response_v4}"
PLAN_ROOT="$RUNTIME/plan"
RESULTS_ROOT="$RUNTIME/results"
SLURM_ROOT="$RUNTIME/slurm"
LOG_ROOT="$RUNTIME/driver_logs"

mkdir -p "$RUNTIME" "$RESULTS_ROOT" "$LOG_ROOT"

CONFIG="configs/rumpling_response_v4.yaml"
PROBE_CONFIG="configs/rumpling_response_v4_probe.yaml"

fail_tail() {
  code=$?
  echo
  echo "FAILED (exit $code). Recent driver logs:"
  for f in "$LOG_ROOT"/*.log; do
    [ -f "$f" ] || continue
    echo "----- $f -----"
    tail -n 60 "$f" || true
  done
  exit "$code"
}
trap fail_tail ERR

# Reuse the Sara v3 Slurm profile if the caller did not supply one.
if [ -z "${PROFILE:-}" ]; then
  for p in \
    configs/slurm_ordering_v3.local.yaml \
    configs/slurm_ordering_v3.sara.yaml
  do
    if [ -f "$p" ]; then
      PROFILE="$p"
      break
    fi
  done
fi

if [ -z "${PROFILE:-}" ]; then
  PROFILE="$(
    find configs -maxdepth 1 -type f -name 'slurm_ordering_v3*.yaml' \
      ! -name '*example*' -print | sort | head -n 1
  )"
fi

if [ -z "${PROFILE:-}" ] || [ ! -f "$PROFILE" ]; then
  echo "No Sara Slurm profile found."
  echo "Set PROFILE=/path/to/the/profile/you-used-for-v3 and rerun this same command."
  exit 2
fi

# Locate the frozen v2 result tree for exact-identity reuse. Reuse is optional.
if [ -z "${V2_RESULTS_ROOT:-}" ]; then
  for p in \
    "$REPO/.presage_runtime/production_v2/results" \
    /home/scratch12/jels/presage/runtime/production_v2/results \
    /home/scratch12/jels/presage/runtime/production_v2_effective/results
  do
    if [ -d "$p" ]; then
      V2_RESULTS_ROOT="$p"
      break
    fi
  done
fi

if [ -z "${V2_RESULTS_ROOT:-}" ] && [ -d /home/scratch12/jels/presage/runtime ]; then
  V2_RESULTS_ROOT="$(
    find /home/scratch12/jels/presage/runtime -maxdepth 3 -type d \
      -path '*production_v2*/results' -print 2>/dev/null | sort | head -n 1
  )"
fi

# Exact-ID reuse from the completed ordering-landscape v3 run. This is
# independent of production_v2 reuse: it only avoids recomputing nodes whose
# scientific/execution identity is byte-for-byte the same in the new plan.
if [ -z "${V3_RESULTS_ROOT:-}" ]; then
  for p in \
    /home/scratch12/jels/presage/runtime/ordering_landscape_v3_effective/results \
    /home/scratch12/jels/presage/runtime/ordering_landscape_v3/results
  do
    if [ -d "$p/nodes" ]; then
      V3_RESULTS_ROOT="$p"
      break
    fi
  done
fi

if [ -z "${V3_RESULTS_ROOT:-}" ] && [ -d /home/scratch12/jels/presage/runtime ]; then
  nodes_dir="$(
    find /home/scratch12/jels/presage/runtime -maxdepth 4 -type d -name nodes \
      -path '*ordering_landscape_v3*' -print 2>/dev/null | sort | head -n 1
  )"
  if [ -n "$nodes_dir" ]; then
    V3_RESULTS_ROOT="$(dirname "$nodes_dir")"
  fi
fi

echo "Rumpling-response v4"
echo "===================="
echo "repo:         $REPO"
echo "profile:      $PROFILE"
echo "runtime:      $RUNTIME"
echo "plan:         $PLAN_ROOT"
echo "results:      $RESULTS_ROOT"
if [ -n "${V2_RESULTS_ROOT:-}" ]; then
  echo "v2 reuse:     $V2_RESULTS_ROOT"
else
  echo "v2 reuse:     not found (safe; exact old nodes will be recomputed)"
fi
if [ -n "${V3_RESULTS_ROOT:-}" ]; then
  echo "v3 reuse:     $V3_RESULTS_ROOT"
else
  echo "v3 reuse:     not found (safe; matching v3 nodes will be recomputed)"
fi
echo

# Never overwrite a submitted Slurm tree. A partial submission caused by a
# cluster submit-job limit is the one deliberate exception: resume it through
# the staged controller without re-rendering any script/bundle already visible
# to Slurm.
if [ -f "$SLURM_ROOT/submission_manifest.json" ]; then
  COMPLETE="$(
    uv run --frozen python - <<PY
import json
from pathlib import Path
p=Path("$SLURM_ROOT/submission_manifest.json")
x=json.loads(p.read_text())
print("1" if x.get("complete") else "0")
PY
  )"
  if [ "$COMPLETE" = "1" ]; then
    echo "This campaign submission is already complete:"
    echo "  $SLURM_ROOT/submission_manifest.json"
    echo "Nothing was resubmitted."
    exit 0
  fi

  echo "Partial submission detected; arming staged wave-by-wave resume..."
  PYTHONPATH=src uv run --frozen python \
    scripts/staged_submit_rumpling_response_v4.py \
    --bootstrap \
    --slurm-root "$SLURM_ROOT" \
    --profile "$PROFILE" \
    --repo-root "$REPO"
  echo
  echo "Staged resume is now controlled by Slurm; no login-shell process needs to stay alive."
  echo "Status file:"
  echo "  $SLURM_ROOT/staged_resume.json"
  exit 0
fi

# 1) Freeze the scientific plan from THIS checkout.
#
# The wrapper already refuses to touch a campaign with a submission manifest,
# so before first submission it is safer to regenerate than to trust a stale
# plan built from an earlier v4 branch revision.
echo "[1/4] Building frozen campaign plan from current checkout..."
PYTHONPATH=src uv run --frozen python scripts/build_rumpling_response_v4.py \
  --config "$CONFIG" \
  --probe-config "$PROBE_CONFIG" \
  --output "$PLAN_ROOT" \
  --force \
  >"$LOG_ROOT/build.log" 2>&1
tail -n 20 "$LOG_ROOT/build.log"

# 2) Independent identity/DAG/anti-leakage audit.
echo
echo "[2/4] Auditing frozen plan..."
PYTHONPATH=src uv run --frozen presage ordering audit \
  --root "$PLAN_ROOT" \
  >"$LOG_ROOT/audit.log" 2>&1
tail -n 20 "$LOG_ROOT/audit.log"

# 3) Reuse exact successful v3 nodes when available.
echo
echo "[3/4] Reusing exact completed v3 nodes when possible..."
if [ -n "${V3_RESULTS_ROOT:-}" ] && [ -d "$V3_RESULTS_ROOT/nodes" ]; then
  PLAN_ROOT="$PLAN_ROOT" RESULTS_ROOT="$RESULTS_ROOT" V3_RESULTS_ROOT="$V3_RESULTS_ROOT" \
  uv run --frozen python - <<'PY' >"$LOG_ROOT/v3_exact_reuse.log" 2>&1
import csv
import json
import sys
import os
from pathlib import Path

plan_root = Path(os.environ["PLAN_ROOT"])
results_root = Path(os.environ["RESULTS_ROOT"])
source_root = Path(os.environ["V3_RESULTS_ROOT"])

# workflow_nodes.csv contains large serialized JSON fields; raise Python's
# conservative default parser limit before reading it.
csv.field_size_limit(sys.maxsize)

with (plan_root / "workflow_nodes.csv").open(newline="") as handle:
    planned = {row["node_id"] for row in csv.DictReader(handle)}

target_nodes = results_root / "nodes"
target_nodes.mkdir(parents=True, exist_ok=True)

linked = 0
already = 0
not_success = 0

for node_id in sorted(planned):
    source = source_root / "nodes" / node_id
    marker = source / "node_result.json"
    if not marker.is_file():
        continue
    try:
        payload = json.loads(marker.read_text())
    except Exception:
        continue
    if payload.get("node_id") != node_id or payload.get("state") != "success":
        not_success += 1
        continue

    target = target_nodes / node_id
    if (target / "node_result.json").is_file():
        already += 1
        continue
    if target.is_symlink() or target.exists():
        # Never overwrite a local partial/non-empty result directory.
        continue
    target.symlink_to(source.resolve(), target_is_directory=True)
    linked += 1

manifest = {
    "identity_rule": "exact_node_id_equality",
    "source_results_root": str(source_root),
    "planned_node_count": len(planned),
    "linked_successful_nodes": linked,
    "already_present_nodes": already,
    "non_successful_source_matches": not_success,
    "source_mutated": False,
}
(results_root / "v3_exact_reuse.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True)
)
print(json.dumps(manifest, indent=2, sort_keys=True))
PY
  cat "$LOG_ROOT/v3_exact_reuse.log"
else
  echo "No completed v3 result tree detected; skipping this optional reuse step."
fi

# 4) Official launch route: v2 reuse/render/check/sbatch the entire DAG.
echo
echo "[4/4] Submitting full DAG..."

LAUNCH=(
  uv run --frozen presage ordering launch
  --root "$PLAN_ROOT"
  --profile "$PROFILE"
  --output "$SLURM_ROOT"
  --results-root "$RESULTS_ROOT"
  --device cuda
  --submit
)

if [ -n "${V2_RESULTS_ROOT:-}" ]; then
  LAUNCH+=(--v2-results-root "$V2_RESULTS_ROOT" --reuse-mode symlink)
fi

PYTHONPATH=src "${LAUNCH[@]}" >"$LOG_ROOT/launch.log" 2>&1

tail -n 80 "$LOG_ROOT/launch.log"

echo
echo "Submitted. Useful follow-ups:"
echo "  PYTHONPATH=src uv run --frozen presage ordering status --root '$PLAN_ROOT' --results-root '$RESULTS_ROOT'"
echo "  tail -n 100 '$LOG_ROOT/launch.log'"
