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
echo

# Never overwrite a submitted Slurm tree.
if [ -f "$SLURM_ROOT/submission_manifest.json" ]; then
  echo "This campaign is already submitted:"
  echo "  $SLURM_ROOT/submission_manifest.json"
  echo "Nothing was resubmitted."
  exit 0
fi

# 1) Freeze the scientific plan once.
if [ ! -f "$PLAN_ROOT/campaign_manifest.json" ]; then
  echo "[1/3] Building frozen campaign plan..."
  PYTHONPATH=src uv run --frozen python scripts/build_rumpling_response_v4.py \
    --config "$CONFIG" \
    --probe-config "$PROBE_CONFIG" \
    --output "$PLAN_ROOT" \
    >"$LOG_ROOT/build.log" 2>&1
  tail -n 20 "$LOG_ROOT/build.log"
else
  echo "[1/3] Frozen plan already exists; leaving it untouched."
fi

# 2) Independent identity/DAG/anti-leakage audit.
echo
echo "[2/3] Auditing frozen plan..."
PYTHONPATH=src uv run --frozen presage ordering audit \
  --root "$PLAN_ROOT" \
  >"$LOG_ROOT/audit.log" 2>&1
tail -n 20 "$LOG_ROOT/audit.log"

# 3) Official launch route: reuse/render/check/sbatch the entire DAG.
echo
echo "[3/3] Submitting full DAG..."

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
