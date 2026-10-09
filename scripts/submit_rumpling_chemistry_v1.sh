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

REPO="$(git rev-parse --show-toplevel)"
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

linked = already = optional_reused = 0

def link_success(node_id: str, *, required: bool) -> bool:
    global linked, already, optional_reused
    src = source / "nodes" / node_id
    marker = src / "node_result.json"
    if not marker.is_file():
        if required:
            raise SystemExit(
                f"required v4 source node has no completion marker: {node_id}"
            )
        return False
    payload = json.loads(marker.read_text())
    if payload.get("state") != "success":
        if required:
            raise SystemExit(
                f"required v4 source node is not successful: {node_id} "
                f"({payload.get('state')})"
            )
        return False

    dst = target / "nodes" / node_id
    if (dst / "node_result.json").is_file():
        already += 1
        return True
    if dst.exists() or dst.is_symlink():
        if required:
            raise SystemExit(
                f"refusing to overwrite nonempty companion node path: {dst}"
            )
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src.resolve(), target_is_directory=True)
    linked += 1
    if not required:
        optional_reused += 1
    return True

for node_id in contract["source_node_ids"]:
    link_success(node_id, required=True)

# Opportunistically reuse exact chemistry nodes already computed by v4
# (typically pair-0/pair-1 Volmer and some isolated-H states). Anything
# without an exact successful node ID simply remains new companion work.
for node_id in contract.get("generated_node_ids", []):
    link_success(node_id, required=False)

print(json.dumps({
    "linked_total": linked,
    "already_present": already,
    "optional_exact_v4_chemistry_reused": optional_reused,
}, indent=2))
PY
cat "$LOG_ROOT/source_reuse.log"

echo
echo "[3/4] Auditing and rendering only NEW chemistry work..."
PLAN_ROOT="$PLAN_ROOT" CAMPAIGN_CONFIG="$CAMPAIGN_CONFIG" \
PYTHONPATH=src uv run --frozen python - <<'PY' >"$LOG_ROOT/audit.log" 2>&1
import json
import os
from pathlib import Path

from presage.campaign.audit import audit_campaign_plan
from presage.campaign.config import load_campaign_config

plan = Path(os.environ["PLAN_ROOT"])
config = load_campaign_config(Path(os.environ["CAMPAIGN_CONFIG"]))
contract = json.loads((plan / "rumpling_chemistry_source.json").read_text())
source_ids = frozenset(str(x) for x in contract["source_node_ids"])

report = audit_campaign_plan(
    plan,
    config,
    bulk_root=None,
    surface_root=None,
    static_spec_exempt_node_ids=source_ids,
)

print("PRESAGE rumpling chemistry companion audit")
print("===========================================")
print(f"nodes checked:         {report.n_nodes_checked}")
print(f"dependencies checked:  {report.n_dependencies_checked}")
print(f"static specs checked:  {report.n_static_specs_checked}")
print(f"imported source nodes: {len(source_ids)}")
print(f"errors:                {len(report.errors)}")
print(f"warnings:              {len(report.warnings)}")
for finding in report.findings:
    marker = {"error": "ERROR", "warning": "warn ", "info": "info "}.get(
        finding.severity, "info "
    )
    suffix = f" [{finding.node_id[:12]}]" if finding.node_id else ""
    print(f"  {marker} {finding.code}: {finding.message}{suffix}")
if not report.ok:
    raise SystemExit(1)
print("audit: OK")
PY
tail -n 30 "$LOG_ROOT/audit.log"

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
contract = json.loads((plan / "rumpling_chemistry_source.json").read_text())
generated_ids = set(contract["generated_node_ids"])
generated = [node for node in all_nodes if node.node_id in generated_ids]

summary = render_campaign(
    # Render the entire companion-generated sub-DAG, including exact-v4
    # chemistry nodes already symlinked above. Workers skip successful nodes,
    # while keeping those endpoints in the rendered DAG preserves the correct
    # topological gate for their Stage-G NEBs.
    nodes=generated,
    profile=profile,
    campaign_root=plan,
    output_root=slurm,
)
already_generated = sum(
    1
    for node in generated
    if (
        (result := read_node_result(results, node.node_id)) is not None
        and result.state == "success"
    )
)
print(json.dumps({
    "plan_nodes": len(all_nodes),
    "source_nodes_not_rendered": len(all_nodes) - len(generated),
    "generated_nodes": len(generated),
    "generated_nodes_exactly_reused": already_generated,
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
