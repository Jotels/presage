# PRESAGE development workflow

One command to run before asking for review:

```bash
make review
```

It runs lint, formatting, static types, the full test suite, git hygiene,
the frozen campaign audit, a temporary campaign rebuild, compute-estimate
and benchmark planning, and a Slurm render smoke -- then writes a short
report to `.review/review.txt` and a machine-readable one to
`.review/review.json`.

GitHub Actions runs the **same** command. There is deliberately no second
CI recipe to drift away from this one.

`make review` never loads UMA, never contacts Hugging Face, never needs a
GPU, never calls `sbatch`, and never modifies a source-controlled
scientific artifact.

---

## 1. Requirements

- **git**
- **[uv](https://docs.astral.sh/uv/)** -- the only thing you install by hand.
- **Python 3.11.** You do not need to install it yourself: `uv` will fetch a
  3.11 interpreter if the machine has none. The project pins
  `requires-python = ">=3.11,<3.12"`, and that exact contract holds on a
  laptop, in CI and on the cluster.

Everything else comes from `uv.lock`.

If `uv` is not on the machine, install it with the official installer
(see the uv documentation above), then make sure its install directory is
on `PATH` in your login shell. This works the same in `bash` and `zsh`;
nothing in PRESAGE depends on which one you use.

---

## 2. Quick start

```bash
make setup     # uv sync --frozen: build the environment from the lockfile
make doctor    # diagnose this checkout and this machine
make review    # the full pre-review workflow
```

`make setup && make doctor` is the fastest way to validate a brand-new
checkout, including one you just cloned onto a remote login node.

**No virtualenv activation is required, ever.** Every project command runs
through `uv run`, which resolves the environment from the lockfile itself:

```bash
uv run presage campaign summary --root data/campaigns/production_v1
uv run pytest -m "not uma_integration"
```

Other targets, for a tight edit loop:

```bash
make lint        # ruff check + ruff format --check
make typecheck   # mypy src
make test        # the test suite alone
```

These are conveniences, not a second review path: `make review` runs the
same commands plus everything else, and it is the one CI uses.

---

## 3. VS Code Remote-SSH (developing on a login node)

This is a first-class workflow: you edit on the remote host, and everything
you run in VS Code runs on the remote host.

### The contract

When you connect VS Code to a login host with Remote-SSH and open the
repository **there**:

- the source code lives on the **remote** filesystem;
- integrated-terminal commands execute **remotely**;
- the Python interpreter is the **remote** `.venv`;
- `make review` runs **remotely**;
- Slurm rendering and submission happen from the **remote** login
  environment, where `sbatch` actually exists.

Nothing depends on your local machine's filesystem or its Python. Your
laptop is a screen and a keyboard.

### Steps

1. Install the **Remote-SSH** extension in your **local** VS Code. (It is
   deliberately not listed in `.vscode/extensions.json`: it belongs to the
   local machine, not to a remote workspace.)
2. Connect to the login host (`Remote-SSH: Connect to Host...`). Use your
   usual `~/.ssh/config` entry; no PRESAGE file records host names,
   accounts or paths.
3. Clone (or open) PRESAGE **on the remote filesystem**, and open that
   folder with `File > Open Folder...` while connected.
4. Make sure `uv` is available on the login node. Check with `make doctor`,
   which tells you if it is missing and how to fix it.
5. In the integrated terminal (which is already a remote shell):

   ```bash
   make setup
   make doctor
   make review
   ```

6. Select the interpreter: `Python: Select Interpreter` ->
   `./.venv/bin/python`. `.vscode/settings.json` already points at
   `${workspaceFolder}/.venv/bin/python`, which resolves on the remote
   host.
7. Do **not** activate a virtualenv. Terminal activation is switched off in
   the workspace settings on purpose, because project commands go through
   `uv run`.
8. **Opening VS Code over SSH must never cause calculations to run on the
   login node.** `make review` is CPU-only, model-free and fast enough for
   a login node; production GPU work is always submitted as a Slurm job.
   PRESAGE never calls `sbatch` for you -- `presage campaign slurm-render`
   writes scripts and a runbook, and you submit them.
9. Model cache and cluster-profile setup are governed by the existing
   process, not by this document: see [`slurm_runbook.md`](slurm_runbook.md)
   and `presage campaign preflight`. The gated UMA checkpoint is fetched
   once on a login node; compute nodes then run offline.
10. **No credentials, account names, partitions, host names or absolute
    home paths belong in repository files.** Your local cluster profile
    lives at `configs/slurm.local.yaml`, which is gitignored; `make review`
    fails if anything like it is ever tracked.

### Workspace files

`.vscode/` is intentionally tiny and machine-independent:

| File | Purpose |
| --- | --- |
| `settings.json` | interpreter `${workspaceFolder}/.venv/bin/python`, no shell activation, pytest discovery with `uma_integration` deselected |
| `extensions.json` | suggests the Python and Ruff extensions |
| `tasks.json` | **PRESAGE: Setup / Doctor / Review**, each running from `${workspaceFolder}` |

Every path is workspace-relative, so the tasks execute on whichever host
has the folder open. Run them from the command palette with
`Tasks: Run Task`.

---

## 4. `make doctor`

A fast, offline diagnostic aimed squarely at a fresh Remote-SSH checkout.
It does not load UMA, need a GPU, need Slurm, or touch the network, and it
runs with whatever `python3` the machine already has -- so it still works
before `make setup` has ever succeeded.

It reports:

- the detected repository root;
- `git`, and the current branch/SHA;
- `uv`, and its version;
- the project interpreter (`.venv`), and that it is Python **3.11.x**;
- that `import presage` works in that interpreter;
- platform and architecture;
- that `.review/` is writable;
- `VIRTUAL_ENV`, if you happen to have one active (never required).

Two checks are **informational only** and never fail the run:

- `sbatch` -- absent on a laptop and on a CI runner; present on a login node.
- `nvidia-smi` -- absent on a login node, which is correct: GPU work belongs
  in a Slurm job.

A wrong Python minor version (3.10, 3.12) **is** a failure: the production
contract is 3.11.

---

## 5. What `make review` checks

| Check | What it proves |
| --- | --- |
| environment | Python is 3.11.x, `import presage` works; records uv/OS/arch/git provenance |
| `ruff check .` | lint |
| `ruff format --check .` | canonical formatting |
| `mypy src` | static types for the shipped package |
| tests | the full suite, with the opt-in `uma_integration` marker **deselected** |
| git whitespace | `git diff --check HEAD` |
| tracked runtime/secret paths | no `runtime/`, `wandb/`, `slurm_logs/`, `.env`, `configs/slurm.local.yaml`, model cache or key material is tracked |
| campaign audit (frozen plan) | `data/campaigns/production_v1` still audits at **996 nodes / 1401 dependencies / 0 errors** |
| planning smoke | rebuilding the plan in a temp directory reproduces the committed plan byte-for-byte (timestamps and package versions normalized) |
| compute estimate | `presage campaign estimate` runs, into a temp file |
| benchmark planning | `presage campaign benchmark-build` selects structures into a temp tree, marked `is_benchmark` -- it runs no calculation |
| slurm render smoke | real scripts render with a synthetic CI profile into a temp tree, pass `bash -n`, declare job arrays and `afterok` barriers, contain no `sbatch` call, and keep the mandatory A-F chain independent of optional Stage G |
| no tracked files mutated | the review itself changed no tracked file |

The tracked-path check is a **path** guard, not a content-grepping secret
scanner: a heuristic that flags the word "token" in source comments is a
check nobody trusts.

The working tree does **not** have to be clean. Review is meant to be run
mid-PR, so the mutation guard fingerprints tracked content before and after
and only complains if the review itself changed something.

Independent checks keep going after a failure, so one broken thing does not
hide five others.

---

## 6. The report

```
.review/review.txt         short human summary -- paste this
.review/review.json        machine-readable report (schema v1)
.review/logs/<check>.log   full captured output of one check
```

`.review/` is gitignored. Console output stays compact: one line per check
plus a concise reason for each failure, with full logs on disk.

Example:

```
PRESAGE review
==============
result:   PASSED
when:     2026-09-15T11:16:35.452236+00:00
commit:   claude/ci-review-workflow @ a474400  (working tree dirty)
python:   3.11.15   uv: uv 0.10.10
platform: macOS-14.4.1-arm64-arm-64bit
duration: 333.3s

campaign production_v1: 996 nodes, 1401 dependencies, 0 audit errors

  [PASS] environment                        0.1s
  [PASS] ruff check                         0.1s
  [PASS] ruff format --check                0.1s
  [PASS] mypy src                           1.8s
  [PASS] tests                            273.6s
  [PASS] git whitespace                     0.1s
  [PASS] tracked runtime/secret paths       0.0s
  [PASS] campaign audit (frozen plan)      11.8s
  [PASS] planning smoke (temp rebuild)     11.8s
  [PASS] compute estimate                  11.7s
  [PASS] benchmark planning                11.5s
  [PASS] slurm render smoke                10.2s
  [PASS] no tracked files mutated           0.1s

13 passed, 0 failed, 0 skipped
```

"working tree dirty" is recorded, never required: the whole point is that
this runs while you still have uncommitted work.

Exit status is 0 only if every required check passed.

---

## 7. Continuous integration

`.github/workflows/review.yml` runs `make review` on every pull request,
on pushes to `main`, and on demand (`workflow_dispatch`).

- Ubuntu runner, Python 3.11, official `astral-sh/setup-uv` with caching.
- `permissions: contents: read`; concurrency per PR/ref with
  `cancel-in-progress`.
- **No secrets at all** -- no Hugging Face token, no W&B key, no GPU, no
  Slurm. The job additionally exports `HF_HUB_OFFLINE=1`,
  `WANDB_MODE=disabled` and `PRESAGE_RUN_UMA_INTEGRATION=0`, so the gated
  integration cannot be reached even by accident.
- `.review/` is uploaded as a workflow artifact **even when the review
  fails**, so a failed run explains itself without re-reading the raw log.

Pass/fail is the exit status of `make review` and nothing else.

Note: the first CI run on a new lockfile downloads a large PyTorch wheel.
The uv cache makes subsequent runs much faster.

---

## 8. The opt-in UMA integration test

One test suite really does load the gated checkpoint. It is excluded from
review and CI in two independent ways -- the marker is deselected, and the
opt-in environment variable is forced off -- so it can only ever run when
you ask for it yourself:

```bash
PRESAGE_RUN_UMA_INTEGRATION=1 uv run pytest tests/test_uma_integration.py \
    -m uma_integration
```

Run it on a machine that is already authenticated for the gated model,
never in CI.

---

## 9. Troubleshooting

**`uv: command not found`** — install uv and ensure its bin directory is on
`PATH` in your login shell. `make doctor` says so explicitly rather than
failing with a traceback.

**`make doctor` says the project environment is missing** — run
`make setup`.

**VS Code cannot find the interpreter** — run `make setup`, then
`Python: Select Interpreter` -> `./.venv/bin/python`. If you are on
Remote-SSH, make sure the folder you opened is the remote one.

**`ModuleNotFoundError: No module named 'presage'` on macOS, right after a
successful `uv sync`** — on affected macOS setups, `.pth` files created
during `uv sync` can carry the `UF_HIDDEN` flag, and CPython's `site`
module *skips hidden `.pth` files*, so the editable install exists but
never gets added to `sys.path`. `make setup` clears the flag for you
(`make unhide-pth` does it on its own); if you ran `uv sync` by hand, run
`make setup` instead. The whole thing is a no-op on Linux.

**Review fails on "no tracked files mutated"** — something in the run wrote
into a tracked file. Inspect `git status` and `git diff`; the review's own
outputs belong in `.review/`, which is untracked.

**Review fails on the campaign audit counts** — that is a scientific change,
not a tooling one. The frozen plan's 996 nodes / 1401 dependencies are a
contract; changing them is a deliberate decision that belongs in its own
PR with the regenerated `data/campaigns/production_v1`.
