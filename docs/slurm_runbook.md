# PRESAGE Slurm Runbook

How to take the frozen campaign plan and actually run it on a GPU Slurm
cluster. The scientific contract is in
[`production_campaign_contract.md`](production_campaign_contract.md).

**PRESAGE never calls `sbatch`.** It renders scripts and a submission plan;
you submit.

---

## 0. The one thing to keep straight

Nothing in this runbook changes a scientific result. Partition, account,
QoS, GPU model, walltime, bundle size, module names, log paths, requeue
policy and telemetry are **execution provenance**. Change any of them and
every workflow node ID and every `CalculationSpec` ID stays bit-for-bit
identical — the audit proves this by perturbation, and the test suite
asserts it.

So: tune your cluster settings freely. You are not touching the science.

---

## 1. Install the environment on the cluster

`pyproject.toml` + `uv.lock` are authoritative. The required Python series
is **3.11.x** (`requires-python = ">=3.11,<3.12"`) -- any 3.11 patch
release is acceptable. PRESAGE does not assume a Slurm cluster exposes any
particular exact patch (e.g. 3.11.15); `.python-version` (also `3.11`) only
pins the local developer environment for convenience and is not itself an
HPC requirement. The actual interpreter patch in use on each worker is
recorded as execution provenance (`python_version` in the environment
manifest), never checked against an exact value.

```bash
git clone <repo> && cd presage
uv sync --frozen
```

`--frozen` installs exactly the locked versions and fails rather than
silently resolving something new.

If your cluster cannot use uv directly, `requirements-hpc.txt` is
**generated** from the lock (never hand-edited):

```bash
# 1. Regenerate from uv.lock whenever the lock changes (repo side).
uv export --frozen --no-dev --no-emit-project -o requirements-hpc.txt

# 2. Install the locked DEPENDENCIES, hash-pinned (cluster side).
python -m pip install --require-hashes -r requirements-hpc.txt

# 3. Install PRESAGE ITSELF without re-resolving anything.
python -m pip install --no-deps -e .
```

**Step 3 is not optional.** `--no-emit-project` deliberately excludes
PRESAGE from the export (a project cannot hash-pin itself), so step 2 alone
installs every dependency but leaves you with no `presage` command. The
`--no-deps` install adds the package and its console script while touching
nothing that step 2 pinned, so the environment stays exactly as locked.

A hand-maintained second requirements file would drift; this one cannot.
It includes `wandb`, so the example profile's offline telemetry works in
the documented environment without any manual extra install.

---

## 2. Cache the gated checkpoint on a login node

Compute nodes are assumed to have **no Internet access**. The gated
`uma-s-1p2p1` checkpoint must already be in a shared filesystem.

On a **login node**, where you have already run `hf auth login` yourself:

```bash
export HF_HOME=/shared/project/hf
export HF_HUB_CACHE=/shared/project/hf/hub
export TORCH_HOME=/shared/project/torch

uv run presage campaign preflight --mode login --device cpu
```

PRESAGE never reads, stores or prints your Hugging Face token; downloads
are authenticated entirely by your own `hf` session.

Then point the cluster profile's `environment.env` at the same paths and
set `HF_HUB_OFFLINE=1`.

---

## 3. Create your local cluster profile

```bash
cp configs/slurm.example.yaml configs/slurm.local.yaml
```

`configs/slurm.local.yaml` is gitignored. **Never commit an account code, a
partition assumption, or any credential.**

Fill in at least:

```yaml
cluster:
  partition: <your gpu partition>
  account: <your account>     # or "" to omit --account entirely
  gres: "gpu:1"               # or e.g. "gpu:a100:1"
environment:
  modules: ["cuda/<version>", ...]
  pre_commands: ["source /path/to/venv/bin/activate"]
  env:
    HF_HOME: /shared/project/hf
    HF_HUB_CACHE: /shared/project/hf/hub
    HF_HUB_OFFLINE: "1"
runtime:
  results_root: /scratch/<you>/presage/production_v1/results
```

Rendering reports any required field you left unset, and the submission
plan is prefixed with a loud warning until you fix them.

---

## 4. Verify the compute environment

On an **interactive GPU node**:

```bash
uv run presage campaign preflight --mode gpu --device cuda
```

This checks: the installed environment matches the frozen campaign
expectations, Python imports, `torch.cuda.is_available()`, the GPU and CUDA
runtime, the requested device matches the campaign's production device,
the checkpoint loads **from the cache**, both the OMat and OC25 calculators
construct, and the results filesystem is writable. Cache *paths* are
printed; tokens never are.

This is the only command that loads the real gated model. It is never run
by the test suite.

---

## 5. Render the campaign

```bash
uv run presage campaign slurm-render \
  --root data/campaigns/production_v1 \
  --profile configs/slurm.local.yaml \
  --output data/campaigns/production_v1/slurm
```

Produces, per (stage, resource class): one `stage_<x>_<class>.sbatch` array
script and one `bundles_stage_<x>_<class>.json` manifest, plus
`submission_plan.txt` and `render_summary.json`.

### What the scripts do

- **Job arrays.** `--array=0-N%C`, where `%C` is your
  `arrays.max_concurrent_tasks`.
- **One array task = one GPU worker process = one UMA predictor.**
  `--nodes=1 --ntasks=1 --gres=gpu:1`, and exactly one `campaign run-bundle`
  invocation. Within a task, a bundle's nodes run **sequentially**, reusing
  the loaded predictor. PRESAGE never evaluates a predictor from multiple
  threads and never shares one between processes.
- **MD and NEB get one workflow per array element** (`one_workflow_per_task`).
- **CPU materialization stages request no GPU.**
- **Safe shell:** `set -euo pipefail`, quoted paths, no secrets.
- **Logs** at `slurm_logs/<stage>_<class>_%A_%a.{out,err}` (`%A` array job,
  `%a` array task).

### Bundle size

`arrays.bundle_size` is pure execution policy. Bigger bundles amortise
checkpoint loading over more nodes; smaller bundles lose less work to a
preemption. Changing it cannot change a node ID or a result.

---

## 6. Submit, stage by stage

```bash
cat data/campaigns/production_v1/slurm/submission_plan.txt
```

The runbook prints the real `sbatch --parsable` commands with `afterok`
dependencies. The chain is genuine: a production slab cannot be built
before its bulk cell has relaxed.

```
Stage A  crystalline bulk OMat SP + relax, melt pre-relax
Stage B  melt/quench MD + post-relax, production lattice, OC25 references
Stage C  production root surfaces (materialize + OC25 relax)
Stage D  dry derived: segregation, vacancies
Stage E  adsorbates, oxygen coverage, explicit water
Stage F  descriptor extraction
Stage G  gated dry-Volmer NEB  (optional; the campaign is complete without it)
```

Submit a stage, then inspect before submitting the next:

```bash
uv run presage campaign status \
  --root data/campaigns/production_v1 \
  --results-root /scratch/<you>/presage/production_v1/results
```

---

## 7. Preemption and requeue

With `preemption.requeue: true`, the rendered script carries:

```
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
```

The `B:` prefix sends `USR1` to the **batch shell** 180 s before the
walltime kill; the script traps it and forwards it to the worker PID. The
worker then:

1. checkpoints MD/NEB,
2. stops cleanly,
3. leaves **no completion marker**.

**`--requeue` alone does not guarantee a resubmission.** It only makes the
job *eligible* for Slurm to requeue on certain conditions; a worker that
checkpoints and exits cleanly is not one of Slurm's own automatic triggers.
So after the worker returns, the script itself -- having recorded that it
actually received the signal, never merely inferring it from an exit code
an ordinary completed run could also produce -- explicitly runs
`scontrol requeue <job_id>[_<array_task_id>]` and only then exits. That
requeue call is what puts the task back in the queue; nothing here relies
on Slurm noticing the exit on its own.

Campaign resume logic then skips completed nodes and continues interrupted
resumable workflows from their checkpoint, whether the requeued task runs
on the same node or a different one.

With `preemption.requeue: false`, the script does **not** call `scontrol
requeue`: it checkpoints and exits, prints that no automatic resubmission
will happen, and expects a human or retry tooling to resubmit the task
manually. PRESAGE never claims an automatic resume it does not perform.

**Ordinary relaxations restart from the beginning after a preemption.**
PRESAGE does not claim optimizer step-level resume, because exact ASE
optimizer state restoration would complicate the PR2 contract for little
gain. Size your walltime accordingly.

---

## 8. Inspecting failures and retrying

```bash
uv run presage campaign status --root <plan> --results-root <results>
```

States are explicit and never conflated: `planned`, `waiting`,
`materialized`, `running`, `success`, `not_converged`, `failed`, `blocked`.

Each failed node keeps a full `node_result.json` with `failure_class` and
`failure_reason`, plus its `calculation/` directory (a standard PR2 output
tree), `md/` checkpoints or `neb/` images. Nothing is deleted.

```bash
uv run presage campaign retry-manifest \
  --root <plan> --results-root <results>
```

| class | retried? |
| --- | --- |
| `execution_error`, `signal_interrupt`, `slurm_preemption` | yes, up to `retry.max_attempts_transient` (3) |
| `not_converged` | at most once (`retry.max_attempts_not_converged`) |
| `missing_upstream` | yes — upstream may succeed later |
| `invalid_materialization`, `blocked`, `incompatible_checkpoint` | **never** — a human must look |

Scientific invalidity is never retried in a loop, and an unrecognised
failure class is treated as terminal rather than retried forever.

---

## 9. Benchmark and GPU-hour calibration

`presage campaign estimate` reports a deterministic **upper bound on force
evaluations** and refuses to report GPU-hours without a measurement:

```
GPU-hours:
  UNAVAILABLE -- no benchmark calibration.
  PRESAGE will not fabricate a GPU-hour number from an unmeasured machine.
```

To calibrate:

```bash
uv run presage campaign benchmark-build \
  --root data/campaigns/production_v1 \
  --output data/campaigns/production_v1/benchmark
```

This selects four representative structures (~40-atom OMat crystalline,
60-atom OMat melt precursor, ~80-atom OC25 slab, ~130-atom OC25
explicit-water interface) and freezes a **truncated** protocol.

Run it on the cluster, write `benchmark_results.json` with measured
`wall_time_s` and `force_evaluations` per measurement, then:

```bash
uv run presage campaign estimate \
  --root data/campaigns/production_v1 \
  --benchmark-root data/campaigns/production_v1/benchmark
```

The resulting figure is explicitly labelled an approximate extrapolation,
with its calibration rates and assumptions recorded (linear in atom count,
linear in evaluation count, relaxations charged their full step budget, no
batching speed-up, queue time excluded). It is never implied to be exact.

**Benchmark output lives in its own tree**, is stamped `is_benchmark: true`
with a warning, and uses step counts far below production, so it cannot be
mistaken for or merged into production results.

---

## 10. Optional W&B telemetry

Telemetry is **observability only**. The authoritative campaign state is
always the PRESAGE filesystem: node results, completion markers, manifests.

A W&B failure can never fail a calculation, change a node state, change
retry behaviour, or change any ID. Every SDK call is wrapped so that an
import failure, auth failure, network failure or SDK bug degrades to a
silent no-op.

Modes: `disabled` (campaign default — the SDK is not even imported),
`offline` (the example HPC profile default), `online`.

Offline runs are written below the runtime root, never into the
source-controlled plan directory. Sync later from a login node:

```bash
wandb sync /scratch/<you>/presage/production_v1/wandb/<run>
```

Never put an API key in repository configuration. Online mode uses W&B's
normal environment authentication.

---

## 11. What is and is not source-controlled

**Source-controlled:** the static plan — `workflow_nodes.{csv,parquet}`,
`dependencies.csv`, `campaign_manifest.json`, `descriptor_contract.json`,
`resource_summary.json`, `generation_issues.csv`.

**Gitignored:** `data/campaigns/*/slurm/` (embeds your local profile),
`data/campaigns/*/benchmark/`, `runtime/`, `slurm_logs/`, `wandb/`,
`configs/slurm.local.yaml`, and the Hugging Face cache.

The audit warns if a runtime tree appears inside the plan directory.
