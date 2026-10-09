#!/usr/bin/env bash
set -euo pipefail

# Submit the outcome-blind v4 response-descriptor extraction to a Sara CPU
# node. Nothing heavy runs on the login node; no GPU is requested; the v4
# plan/results trees are only read.
#
#   MODE=smoke bash scripts/submit_rumpling_response_v4_descriptors.sh   # subset
#   bash scripts/submit_rumpling_response_v4_descriptors.sh              # full
#
# Optional overrides:
#   RUNTIME=/home/scratch12/jels/presage/runtime/rumpling_response_v4
#   VERSION=v1   PARTITION=xeon24el9   CPUS=16   MEM=64G   TIME=06:00:00
#   ALLOW_DIRTY=1   (permit uncommitted library code; recorded in the manifest)

REPO="$(git rev-parse --show-toplevel)"
cd "$REPO"

RUNTIME="${RUNTIME:-/home/scratch12/jels/presage/runtime/rumpling_response_v4}"
MODE="${MODE:-full}"
VERSION="${VERSION:-v1}"
PARTITION="${PARTITION:-xeon24el9}"
CPUS="${CPUS:-16}"
MEM="${MEM:-64G}"
ANALYSIS="$RUNTIME/analysis"
LOGDIR="$ANALYSIS/slurm_logs"

case "$MODE" in
  smoke)
    OUT="$ANALYSIS/response_descriptor_library_${VERSION}_smoke"
    # 2 core facets x 5 compositions x 4 layouts + the deep arm at x=0.5, 0.6
    FILTER='^surface/(root|deep10)/(fcc\(111\)|bcc\(110\))/x0\.(5000|5250|5500|5750|6000)/'
    TIME="${TIME:-01:00:00}"
    ;;
  full)
    OUT="$ANALYSIS/response_descriptor_library_${VERSION}"
    FILTER=""
    TIME="${TIME:-06:00:00}"
    ;;
  *)
    echo "MODE must be smoke or full" >&2
    exit 2
    ;;
esac

if [ ! -f "$RUNTIME/plan/campaign_manifest.json" ]; then
  echo "no frozen v4 plan at $RUNTIME/plan" >&2
  exit 2
fi
if [ -f "$OUT/FROZEN_MANIFEST.json" ]; then
  echo "REFUSING: $OUT already holds a frozen library (append-only)." >&2
  echo "Use VERSION=v2 (or later) for a new library." >&2
  exit 2
fi
DIRTY="$(git status --porcelain -- src/presage/response_v4 \
  scripts/extract_rumpling_response_v4_descriptors.py)"
if [ -n "$DIRTY" ] && [ "$MODE" = full ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
  echo "REFUSING: library code has uncommitted changes:" >&2
  echo "$DIRTY" >&2
  echo "Commit first (or ALLOW_DIRTY=1 for a non-final run)." >&2
  exit 2
fi

mkdir -p "$LOGDIR"
UV="${UV:-$(command -v uv || echo /home/energy/jels/.local/bin/uv)}"
SCRIPT=scripts/extract_rumpling_response_v4_descriptors.py
RUN_CMD="$(printf '%q ' "$UV" run --frozen python "$SCRIPT" run \
  --runtime "$RUNTIME" --out "$OUT")"
if [ -n "$FILTER" ]; then
  RUN_CMD+="$(printf '%q ' --root-filter "$FILTER")"
fi
RUN_CMD+='--workers "$SLURM_CPUS_PER_TASK"'
VERIFY_CMD="$(printf '%q ' "$UV" run --frozen python "$SCRIPT" verify --out "$OUT")"

JOB="$(
  sbatch --parsable \
    --job-name="v4desc_${MODE}" \
    --partition="$PARTITION" \
    --account=ecsvip \
    --nodes=1 --ntasks=1 \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --time="$TIME" \
    --output="$LOGDIR/v4desc_${MODE}_${VERSION}_%j.out" \
    --error="$LOGDIR/v4desc_${MODE}_${VERSION}_%j.err" \
    --wrap="set -euo pipefail
cd $(printf '%q' "$REPO")
echo \"commit \$(git rev-parse HEAD) host \$(hostname) cpus \$SLURM_CPUS_PER_TASK\"
$RUN_CMD
$VERIFY_CMD"
)"

echo "submitted job $JOB ($MODE)"
echo "output:  $OUT"
echo "logs:    $LOGDIR/v4desc_${MODE}_${VERSION}_${JOB}.{out,err}"
echo "watch:   squeue -j $JOB; tail -f $LOGDIR/v4desc_${MODE}_${VERSION}_${JOB}.out"
