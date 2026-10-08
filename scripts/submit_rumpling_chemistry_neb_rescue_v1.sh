#!/usr/bin/env bash
set -euo pipefail

# One-command append-only rescue for the rumpling-chemistry NEBs that exhausted
# the original 200/300-step optimization budget.
#
# The rescue uses NEW workflow/node identities under a dedicated 400/600-step
# protocol. Original chemistry plan/results are read-only sources.

REPO="$(git rev-parse --show-toplevel)"
cd "$REPO"

SOURCE_RUNTIME="${SOURCE_RUNTIME:-/home/scratch12/jels/presage/runtime/rumpling_chemistry_v1}"
RUNTIME="${RUNTIME:-/home/scratch12/jels/presage/runtime/rumpling_chemistry_neb_rescue_v1}"
PLAN_ROOT="$RUNTIME/plan"
RESULTS_ROOT="$RUNTIME/results"
SLURM_ROOT="$RUNTIME/slurm"
LOG_ROOT="$RUNTIME/driver_logs"
PROFILE_DERIVED="$RUNTIME/slurm_profile.yaml"

CAMPAIGN_CONFIG="configs/rumpling_chemistry_neb_rescue_v1_campaign.yaml"
SURFACE_CONFIG="configs/surface_ensemble_rumpling_chemistry_v1.yaml"

if [ -z "${PROFILE:-}" ]; then
  PROFILE="configs/slurm_ordering_v3.local.yaml"
fi
if [ ! -f "$PROFILE" ]; then
  echo "Missing Sara profile: $PROFILE"
  exit 2
fi

mkdir -p "$RUNTIME" "$RESULTS_ROOT" "$SLURM_ROOT" "$LOG_ROOT"

echo "Rumpling chemistry NEB rescue v1"
echo "================================"
echo "repo:           $REPO"
echo "source runtime: $SOURCE_RUNTIME"
echo "rescue runtime: $RUNTIME"
echo

if [ -f "$SLURM_ROOT/rescue_submission.json" ]; then
  COMPLETE="$(
    python - <<PY
import json
from pathlib import Path
p = Path("$SLURM_ROOT/rescue_submission.json")
x = json.loads(p.read_text())
print("1" if x.get("complete") else "0")
PY
  )"
  if [ "$COMPLETE" = "1" ]; then
    echo "NEB rescue is already fully submitted."
    exit 0
  fi
  PYTHONPATH=src uv run --frozen python     scripts/staged_submit_rumpling_chemistry_neb_rescue_v1.py     --bootstrap     --runtime "$RUNTIME"     --repo-root "$REPO"
  exit 0
fi

PROFILE="$PROFILE" PROFILE_DERIVED="$PROFILE_DERIVED" RESULTS_ROOT="$RESULTS_ROOT" RUNTIME="$RUNTIME" uv run --frozen python - <<'PY'
import os
from pathlib import Path
import yaml

src = Path(os.environ["PROFILE"])
dst = Path(os.environ["PROFILE_DERIVED"])
results = os.environ["RESULTS_ROOT"]
runtime = os.environ["RUNTIME"]

raw = yaml.safe_load(src.read_text())
raw["profile_name"] = str(raw.get("profile_name", "sara")) + "-rumpling-chemistry-neb-rescue-v1"
raw.setdefault("runtime", {})["results_root"] = results
raw.setdefault("logs", {})["directory"] = f"{runtime}/slurm_logs"
telemetry = raw.setdefault("telemetry", {}).setdefault("wandb", {})
telemetry["directory"] = f"{runtime}/wandb"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(yaml.safe_dump(raw, sort_keys=False))
PY

echo "[1/4] Building rescue plan from original non-converged NEBs..."
PYTHONPATH=src uv run --frozen python   scripts/build_rumpling_chemistry_neb_rescue_v1.py   --source-runtime "$SOURCE_RUNTIME"   --campaign-config "$CAMPAIGN_CONFIG"   --surface-config "$SURFACE_CONFIG"   --output "$PLAN_ROOT"   --force   >"$LOG_ROOT/build.log" 2>&1
tail -n 20 "$LOG_ROOT/build.log"

echo
echo "[2/4] Hydrating immutable successful source closure..."
PLAN_ROOT="$PLAN_ROOT" RESULTS_ROOT="$RESULTS_ROOT" SOURCE_RESULTS="$SOURCE_RUNTIME/results" uv run --frozen python - <<'PY' >"$LOG_ROOT/source_reuse.log" 2>&1
import json
import os
from pathlib import Path

plan = Path(os.environ["PLAN_ROOT"])
target = Path(os.environ["RESULTS_ROOT"])
source = Path(os.environ["SOURCE_RESULTS"])
contract = json.loads((plan / "neb_rescue_source.json").read_text())

linked = already = 0
for node_id in contract["source_node_ids"]:
    src = source / "nodes" / node_id
    marker = src / "node_result.json"
    if not marker.is_file():
        raise SystemExit(f"required source result missing: {node_id}")
    payload = json.loads(marker.read_text())
    if payload.get("state") != "success":
        raise SystemExit(
            f"required source node is not successful: {node_id} "
            f"({payload.get('state')})"
        )

    dst = target / "nodes" / node_id
    if (dst / "node_result.json").is_file():
        already += 1
        continue
    if dst.exists() or dst.is_symlink():
        raise SystemExit(f"refusing to overwrite source path: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src.resolve(), target_is_directory=True)
    linked += 1

print(json.dumps({
    "source_nodes": len(contract["source_node_ids"]),
    "linked": linked,
    "already_present": already,
}, indent=2))
PY
cat "$LOG_ROOT/source_reuse.log"

echo
echo "[3/4] Auditing rescue plan..."
PLAN_ROOT="$PLAN_ROOT" CAMPAIGN_CONFIG="$CAMPAIGN_CONFIG" PYTHONPATH=src uv run --frozen python - <<'PY' >"$LOG_ROOT/audit.log" 2>&1
import json
import os
from pathlib import Path

from presage.campaign.audit import audit_campaign_plan
from presage.campaign.config import load_campaign_config

plan = Path(os.environ["PLAN_ROOT"])
config = load_campaign_config(Path(os.environ["CAMPAIGN_CONFIG"]))
contract = json.loads((plan / "neb_rescue_source.json").read_text())
source_ids = frozenset(str(x) for x in contract["source_node_ids"])

report = audit_campaign_plan(
    plan,
    config,
    bulk_root=None,
    surface_root=None,
    static_spec_exempt_node_ids=source_ids,
)

print("PRESAGE chemistry NEB rescue audit")
print("==================================")
print(f"nodes checked:         {report.n_nodes_checked}")
print(f"dependencies checked: {report.n_dependencies_checked}")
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

echo
echo "[4/4] Rendering and starting Sara-safe staged submission..."
PLAN_ROOT="$PLAN_ROOT" SLURM_ROOT="$SLURM_ROOT" PROFILE_DERIVED="$PROFILE_DERIVED" PYTHONPATH=src uv run --frozen python - <<'PY' >"$LOG_ROOT/render.log" 2>&1
import json
import os
from pathlib import Path

from presage.campaign import store
from presage.campaign.resources import ExecutionBundle
from presage.campaign.slurm import load_slurm_profile, render_stage_script

plan = Path(os.environ["PLAN_ROOT"])
slurm = Path(os.environ["SLURM_ROOT"])
profile = load_slurm_profile(Path(os.environ["PROFILE_DERIVED"]))
contract = json.loads((plan / "neb_rescue_source.json").read_text())

by_id = {node.node_id: node for node in store.read_nodes(plan)}
rescue_nodes = [by_id[node_id] for node_id in contract["rescue_node_ids"]]
rescue_nodes.sort(key=lambda n: n.node_id)

classes = {str(node.resource_class or "unassigned") for node in rescue_nodes}
if len(classes) != 1:
    raise SystemExit(f"expected one rescue resource class, got {sorted(classes)}")
resource_class = next(iter(classes))

bundles = [
    ExecutionBundle(
        bundle_id=f"G-{resource_class}-rescue-{i:05d}",
        stage="G",
        resource_class=resource_class,
        node_ids=[node.node_id],
    )
    for i, node in enumerate(rescue_nodes)
]

manifest = slurm / "rescue_bundles.json"
manifest.write_text(json.dumps({
    "wave": 0,
    "stage": "G",
    "resource_class": resource_class,
    "node_kinds": ["neb"],
    "n_array_tasks": len(bundles),
    "note": (
        "Append-only extended-step rescue. One array task per new NEB node; "
        "all endpoints are immutable successful source results."
    ),
    "bundles": [
        {
            "task_index": i,
            "bundle_id": bundle.bundle_id,
            "node_ids": bundle.node_ids,
        }
        for i, bundle in enumerate(bundles)
    ],
}, indent=2, sort_keys=True))

script = slurm / "neb_rescue.sbatch"
script.write_text(render_stage_script(
    profile=profile,
    campaign_root=plan,
    stage="G",
    resource_class=resource_class,
    bundles=bundles,
    bundle_manifest_path=str(manifest),
    wave=0,
))
script.chmod(script.stat().st_mode | 0o100)

render = {
    "n_array_tasks": len(bundles),
    "resource_class": resource_class,
    "base_script": str(script),
    "bundle_manifest": str(manifest),
}
(slurm / "rescue_render.json").write_text(
    json.dumps(render, indent=2, sort_keys=True)
)
print(json.dumps(render, indent=2, sort_keys=True))
PY
cat "$LOG_ROOT/render.log"

PYTHONPATH=src uv run --frozen python   scripts/staged_submit_rumpling_chemistry_neb_rescue_v1.py   --bootstrap   --runtime "$RUNTIME"   --repo-root "$REPO"

echo
echo "Rescue runtime:"
echo "  $RUNTIME"
