# PRESAGE

PRESAGE will construct a **zero-shot, physics-informed atomistic prior** for
autonomous materials optimization, built on top of a pretrained UMA
(Universal Model for Atoms) checkpoint. It targets electrodeposited Ni-Mo
thin-film catalysts as its first application, using legacy CatBot
autonomous-experimentation data as a source of real deposition recipes and
raw process descriptors.

## Status

This repository currently implements:

- Configuration, CLI, and testing scaffolding.
- A provenance-first pipeline that parses the legacy CatBot experiment
  archives into an authoritative, compact experiment table plus a
  machine-readable issue log and file inventory.
- A local UMA execution engine: typed structure identity, typed
  calculation specs/results, a device/predictor/calculator provider, and a
  `presage uma ...` CLI for single points, relaxations, and a built-in
  smoke test.
- A bulk Ni-Mo composition-hypothesis and structure-ensemble layer:
  a global composition support, SQS solid solutions, ordered intermetallic
  anchors recovered from the packaged AFLOW prototype library, controlled
  distorted variants, melt-quench precursors, and a `presage ensemble ...`
  CLI with an independent integrity audit.
- A Ni-Mo surface, segregation, defect, adsorbate and explicit-water
  interface hypothesis layer: orientation-controlled disordered slabs,
  ordered-phase terminations, stepped surfaces, surface vacancies, an
  alloy-aware adsorption-site catalog, H/OH/O/H2O states, Volmer
  water-dissociation pairs, oxygen coverages, explicit-water interface
  precursors, and a matching `presage ensemble ...-surface` CLI with its
  own independent audit.
- A label-blind coverage audit of what the frozen production campaign
  actually computed, and a deterministic v2 ensemble expansion planner
  driven by a reviewable target-count policy, behind
  `presage ensemble coverage-report` and `presage ensemble plan-v2`.
- A frozen production calculation campaign: a deterministic workflow DAG
  over the bulk and surface hypotheses, a melt/quench MD workflow, a
  descriptor contract with explicit safety classes, a gated NEB follow-up,
  and a configurable Slurm renderer, behind a `presage campaign ...` CLI
  with its own independent audit.

**UMA model access requires gated Hugging Face authentication**, done by
the user, separately from PRESAGE:

```bash
uv run hf auth login
```

PRESAGE never reads, stores, or prints your Hugging Face token; it never
appears in any file this project writes.

The physics-informed PRESAGE score itself is future work, built on top of
the execution contract in `docs/uma_execution_contract.md`, the bulk
hypotheses in `docs/bulk_ensemble_contract.md`, the surface/interface
hypotheses in `docs/surface_interface_contract.md`, and the production
campaign frozen in `docs/production_campaign_contract.md`. **No UMA
production calculation has been run yet** -- the campaign is planned,
audited and rendered, but not submitted.

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
make setup     # uv sync --frozen, straight from the lockfile
make doctor    # check this checkout and this machine; no UMA/GPU/network
```

No virtualenv activation is needed: every project command runs through
`uv run`.

## Development and review

One command before asking for review, and the same one GitHub Actions runs:

```bash
make review
```

It runs lint, formatting, `mypy`, the full test suite (the gated UMA
integration is excluded), git hygiene, the frozen campaign audit, a
temporary campaign rebuild compared against the committed plan, compute and
benchmark planning, and a Slurm render smoke -- then writes
`.review/review.txt` and `.review/review.json`. It never loads UMA, needs a
GPU, or calls `sbatch`.

See [`docs/development.md`](docs/development.md) for the full workflow,
including first-class **VS Code Remote-SSH** development on a cluster login
node.

## Commands

Show the validated configuration:

```bash
uv run presage config-show
```

Ingest the legacy CatBot campaigns into the canonical experiment table:

```bash
uv run presage ingest-legacy --root catbot_legacy_data --output data/processed
```

This parses the three legacy CatBot campaigns
(`Strategy_1_UCB_beta_1`, `Strategy_2_UCB_beta_5`, `Strategy_3_Hybrid`) and
writes:

- `data/processed/legacy_experiments.csv` / `.parquet` -- the authoritative
  compact experiment table (one row per experiment).
- `data/processed/legacy_ingest_issues.csv` -- machine-readable ingestion
  issues (missing files, malformed data, unexpected deposition durations,
  etc.).
- `data/processed/legacy_file_inventory.csv` -- one row per raw source
  file, with SHA256 hashes, for traceability without copying raw data.
- `docs/legacy_data_manifest.md` -- a human-readable summary (campaign
  counts, issue counts, schema notes, provenance policy).

See `docs/catbot_legacy_semantics.md` for the legacy CatBot schema quirks
this pipeline encodes (nominal vs. 2x potentiostat deposition time, the
`Deposition_T_K`/`Testing_T_K` Celsius naming bug, bath-vs-solid
composition, folder-index vs. experiment-cycle numbering, and more).

## UMA execution

See `docs/uma_execution_contract.md` for the full contract (structure/
calculation identity, units, task semantics, output directory layout).
Summary:

**Device policy** -- local Mac execution is **CPU only**; future HPC
execution uses **CUDA**. `--device auto` picks CUDA if available, else
CPU. **PRESAGE does not support or advertise Apple MPS/Metal.**

Check that UMA loads correctly (downloads/caches the checkpoint on first
run; requires `uv run hf auth login` first and access to the gated
checkpoint):

```bash
uv run presage uma check --device cpu
```

Run a single-point calculation (energy, forces, stress) on a structure
file ASE can read:

```bash
uv run presage uma single-point structure.extxyz \
    --task omat --device cpu --output data/uma/single_point
```

Run a relaxation (`--mode positions` keeps the cell fixed; `--mode cell`
also relaxes the cell via ASE's `FrechetCellFilter`):

```bash
uv run presage uma relax structure.extxyz \
    --task omat --mode positions --device cpu --output data/uma/relax
uv run presage uma relax structure.extxyz \
    --task omat --mode cell --device cpu --output data/uma/relax \
    --fmax 0.05 --max-steps 200
```

Run the built-in deterministic smoke test (tiny fcc Ni / bcc Mo OMat single
points, no hardcoded expected energies; add `--with-relax` for a tiny,
possibly-not-converged cell-relaxation smoke test):

```bash
uv run presage uma smoke --device cpu --output data/smoke/uma
uv run presage uma smoke --device cpu --output data/smoke/uma \
    --with-relax --max-steps 3
```

Each calculation writes a directory keyed by its deterministic calculation
ID under the given `--output` root (`spec.json`, `input_structure.json`,
`result.json`, `final_structure.json`, plus `.extxyz` convenience copies
and, for relaxations, `trajectory.extxyz`). PRESAGE refuses to overwrite a
completed calculation directory unless `--force` is passed, and refuses to
write anywhere under `catbot_legacy_data/`.

`data/smoke/` (like `data/uma/`) is generated output, `.gitignore`d, and
must never be committed -- same for any local Hugging Face model cache.

An opt-in integration test exercises the real gated UMA checkpoint on CPU
(never run by plain `uv run pytest`):

```bash
PRESAGE_RUN_UMA_INTEGRATION=1 uv run pytest tests/test_uma_integration.py \
    -m uma_integration
```

## Bulk Ni-Mo structure ensemble

The bulk hypothesis layer turns the curated experiment table into a
composition support and a concrete set of candidate bulk structures. See
`docs/bulk_ensemble_contract.md` for the scientific reasoning and
`docs/bulk_ensemble_manifest.md` for the contents of the generated
ensemble.

```bash
uv run presage ensemble generate-bulk \
    --experiments data/processed/legacy_experiments.parquet \
    --output data/ensembles/bulk

uv run presage ensemble audit-bulk --root data/ensembles/bulk
uv run presage ensemble summary-bulk --root data/ensembles/bulk
```

`generate-bulk` supports `--config` and `--force`. Generation is
deterministic (SHA256-derived seeds from a single project seed) but the
production SQS step takes roughly half an hour.

Outputs under `data/ensembles/bulk/` -- composition hypotheses, the
experiment-composition support table, the structures table, generation
issues, the manifest, and one portable JSON plus EXTXYZ per structure --
**are intended to be source controlled**.

`audit-bulk` independently reloads every authoritative structure JSON and
re-verifies structure IDs, file hashes, manifest consistency, composition
consistency, support coverage, duplicates, and sanity thresholds. It exits
non-zero on any integrity failure.

A local UMA validation pass over deterministically chosen representative
structures (one fcc SQS, one bcc SQS, the Ni4Mo anchor, one melt-quench
precursor) is available. It is **not** a production campaign, and its
output directory is gitignored:

```bash
uv run presage ensemble uma-smoke-bulk \
    --root data/ensembles/bulk \
    --device cpu \
    --output data/smoke/pr3-bulk
```

### Composition is a latent variable, on purpose

No CatBot experiment has a measured deposited Ni/Mo solid composition, and
Ni-Mo is an induced-codeposition system, so PRESAGE **never** infers a
solid composition from bath concentrations. Instead every experiment
shares one identical, **unweighted** global support over plausible Mo
atomic fractions (0.00-0.50 in 5 at.% steps), plus a pure-Mo elemental
reference endpoint that is excluded from experiment support.
Recipe-conditioned weighting is deliberately left to later work.

## Ni-Mo surface and interface hypotheses

The surface layer turns the bulk hypotheses into concrete surface,
segregation, defect, adsorbate, and explicit-water interface candidates.
See `docs/surface_interface_contract.md` for the scientific reasoning and
`docs/surface_interface_manifest.md` for the contents of the generated
ensemble.

```bash
uv run presage ensemble generate-surface \
    --bulk-root data/ensembles/bulk \
    --output data/ensembles/surface

uv run presage ensemble audit-surface --root data/ensembles/surface
uv run presage ensemble summary-surface --root data/ensembles/surface
```

`generate-surface` supports `--config` and `--force`, and takes roughly
two minutes. Outputs under `data/ensembles/surface/` -- the structures
table, the adsorption-site catalog, generation issues, the manifest, and
one portable JSON plus EXTXYZ per structure -- **are intended to be
source controlled**.

`audit-surface` independently reloads every authoritative structure JSON
and re-verifies structure IDs, file hashes, manifest consistency,
constraints, per-contact-class distances, PR3 parent links, reaction-pair
composition equality, task routing, and the anti-leakage flags. It exits
non-zero on any integrity failure.

A local UMA validation pass over deterministically chosen representative
surfaces is available. It is **not** a production campaign, and its output
directory is gitignored:

```bash
uv run presage ensemble uma-smoke-surface \
    --root data/ensembles/surface \
    --device cpu \
    --output data/smoke/pr4-surface
```

Unrelaxed preview geometry legitimately produces large forces; pass
`--allow-high-forces` to report them instead of failing.

### Everything here is a hypothesis, and everything here is OC25

No structure in this layer is claimed to be the real electrodeposited
Ni-Mo catalyst surface. Every surface/interface structure routes to the
**OC25** task, and **an OC25 energy may never be differenced against a
PR3 OMat energy** -- the two tasks are trained against different DFT
references, so such a difference is not a physical quantity. Any surface
quantity needing a bulk reference must use a matching OC25 bulk
calculation. The PR3 bulk cells are unrelaxed, so these slabs are
explicitly marked `preview_geometry`; production geometry is
rematerialized from relaxed bulk cells later.

## Production calculation campaign

The campaign layer turns the bulk and surface hypotheses into a frozen,
auditable production DAG and the Slurm machinery to run it on a GPU
cluster. See `docs/production_campaign_contract.md` for the scientific
contract, `docs/descriptor_contract.md` for what may be derived from the
results, and `docs/slurm_runbook.md` for the cluster workflow.

```bash
uv run presage campaign build \
    --config configs/production_campaign.yaml \
    --bulk-root data/ensembles/bulk \
    --surface-root data/ensembles/surface \
    --output data/campaigns/production_v1

uv run presage campaign audit    --root data/campaigns/production_v1
uv run presage campaign summary  --root data/campaigns/production_v1
uv run presage campaign estimate --root data/campaigns/production_v1
```

Planning loads no model and touches no GPU. The static plan under
`data/campaigns/production_v1/` -- workflow nodes, dependencies, the
descriptor contract, the resource summary and the manifest -- **is intended
to be source controlled**. Rendered Slurm scripts, benchmark output, GPU
results, logs and telemetry are runtime artifacts and are gitignored.

To render (but never submit) the staged job-array scripts:

```bash
cp configs/slurm.example.yaml configs/slurm.local.yaml   # then fill it in
uv run presage campaign slurm-render \
    --root data/campaigns/production_v1 \
    --profile configs/slurm.local.yaml \
    --output data/campaigns/production_v1/slurm
```

`presage campaign` also provides `benchmark-build`, `status`,
`retry-manifest`, `extract-descriptors`, `materialize-stage`,
`build-neb-stage`, `run-bundle` and `preflight`.

### Workflow node ID is not calculation ID

A PR2 `CalculationSpec.calculation_id` hashes its input `structure_id`, so
it cannot exist before that structure does -- and most production
structures do not exist until the upstream GPU work has run. The campaign
therefore identifies scientific INTENT with a separate SHA256
`WorkflowNodeSpec.node_id`, computed from the hypothesis key, stage, node
kind, upstream node IDs, workflow parameters, checkpoint and task. Cluster
scheduling (partition, account, GPU model, walltime, bundle size,
telemetry) is execution provenance and **never** enters a node ID; the
audit proves this by perturbation. In the shipped plan 242 of 996 nodes
resolve to a real `CalculationSpec` at plan time and 754 stay dynamic until
materialization.

### OMat and OC25 are never mixed

Bulk hypotheses run on OMat; every surface and interface structure runs on
OC25. **An OC25 energy is never subtracted from an OMat energy** -- they
are different levels of theory. Where a surface proxy needs a bulk
reference, it uses a task-consistent OC25 single point evaluated on the
OMat-relaxed geometry. Absolute adsorption and CHE free energies
(`delta_G_H`, `delta_G_OH`, `delta_G_O`, limiting potential) are
deliberately declared `undefined_without_reference`: PRESAGE has no
independently reviewed OC25 atomic-reference convention, and will not patch
the gap with OMOL energies or OC20 constants.

### HPC environment

`pyproject.toml` + `uv.lock` are authoritative; the required Python series
is **3.11.x** (`requires-python = ">=3.11,<3.12"`) -- any 3.11 patch
release is acceptable, since a Slurm cluster cannot be assumed to expose an
exact patch version. The actual interpreter patch in use is recorded as
execution provenance in every result's environment manifest, never
enforced as a requirement. Install on the cluster with `uv sync --frozen`.
`requirements-hpc.txt` is **generated** from the lock (`uv export --frozen
--no-dev --no-emit-project`) for clusters that cannot use uv, and is never
edited by hand. Because that export deliberately excludes PRESAGE itself,
the pip fallback is two steps -- `pip install --require-hashes -r
requirements-hpc.txt` for the locked dependencies, then `pip install
--no-deps -e .` for the `presage` command itself. W&B is a normal locked
dependency, so the example profile's offline telemetry works in the
documented environment with no manual extra install.

## Post-UMA geometry feature basis (Layer A)

The campaign produces relaxed structures; this layer measures them.

```bash
uv run presage analysis extract-geometry \
    --plan-root      data/campaigns/production_v2 \
    --results-root   runtime/production_v2/results \
    --surface-config configs/surface_ensemble_v2.yaml \
    --output         runtime/production_v2/analysis/geometry
```

One wide row per **successfully relaxed** hypothesis, plus a manifest and
an issues table. It is CPU-only: no model is loaded, no GPU is used, and
**no energy value enters a feature or the input fingerprint** -- so nothing
here can drift into an adsorption energy or a CHE limiting potential. It
uses no synthesis/recipe variable and never opens the experiment table; the
manifest asserts all of that as machine-readable flags.

The features are direct structural measurements -- periodic
nearest-neighbour ORDER statistics (never a bond cutoff), tie-averaged
k-nearest chemical environments (never "coordination numbers", and
invariant to atom storage order), surface layer composition and rumpling
tracked from the pristine root slab, minimum-image reconstruction
displacement, adsorbate and explicit-water geometry. A feature that is
undefined for a structure class is **null, never zero**: a pure-Ni slab has
no Mo-specific distance, a vacuum slab has no material density. Columns
that describe the algorithm rather than the material (the neighbour search
radius, the provenance status strings) are labelled diagnostics and are
deliberately outside the feature basis.

`presage analysis geometry-contract` prints every feature with its units,
what it measures, and where it applies. See
`docs/geometry_analysis_contract.md` for the full contract -- in
particular the layer-provenance rules and the ordered-slab comparability
caveat.

A later stage combines this basis with synthesis physics; experimental HER
outcomes stay sealed until after that.

## Ensemble coverage audit and v2 expansion planning

`production_v1` is **frozen**. Nothing in this layer modifies it, its
config, or the two source ensembles it was built from -- both commands
only ever read.

```bash
uv run presage ensemble coverage-report \
    --bulk-root data/ensembles/bulk \
    --surface-root data/ensembles/surface \
    --campaign-root data/campaigns/production_v1 \
    --results-root <runtime>/production_v1/results

uv run presage ensemble plan-v2 \
    --results-root <runtime>/production_v1/results \
    --policy configs/ensemble_v2_plan.yaml
```

`coverage-report` audits what v1 actually computed, stratum by stratum,
and keeps three denominators rigorously distinct:

- **source** -- the hypothesis exists in a frozen ensemble table;
- **production-successful** -- every production node for it reached
  `success`;
- **descriptor-covered** -- at least one descriptor row with
  `status="computed"` exists for it.

"339 source surface hypotheses", "327 production-successful surface
hypotheses" and "327 descriptor-covered surface hypotheses" are three
different numbers about three different things, and every table carries
its own denominator. Blocked (the materialization gate refused this
realization -- a statement about that realization, not a global
impossibility claim), failed (execution raised), not-converged (ran,
missed `fmax`), waiting (blocked upstream) and missing (no completion
marker) branches are counted
separately, never collapsed into one "failed" bucket -- and converged NEBs
stay distinguishable from non-converged ones. It reports counts by nominal
`x_Mo`, bulk family/lattice, surface family/facet/lattice-or-phase,
segregation and adsorbate state, replicate index, adsorption site class,
explicit-water state, dry and solvated Volmer pairs, plus composition x
family and composition x facet matrices.

`plan-v2` compares that coverage against the reviewed target policy in
`configs/ensemble_v2_plan.yaml` and emits, for every stratum: existing
source count, successful usable count, v2 target, deficit, rationale, and
whether the deficit can be generated with the current code or needs a
generator capability that **does not exist yet**. The scientific target
counts live in that config, not in Python. The capability claims are the
other way round -- they are code-side facts asserted against named symbols
in `presage.ensemble.v2_plan.GENERATOR_CAPABILITIES`, so a config file
cannot claim a replication dimension the generators do not support.

Both commands write machine-readable JSON, compact CSV tables and a
human-readable Markdown summary. Output is a pure function of the inputs:
there is deliberately **no wall-clock timestamp** anywhere in it, so two
runs over identical inputs are byte-identical and two reports diff down to
only the science that changed. Reports default to a runtime
`reports/` directory beside the results tree, and both commands refuse to
write into `data/campaigns/`, `data/ensembles/` or `data/processed/`.

### v2 planning is label-blind, and plans nothing it cannot build

Every input table is read through an explicit column projection, so an
outcome column added to any of them is not merely ignored -- it is never
loaded. The curated experiment table is not opened at all. No HER
performance outcome, `eta_100`, activity ranking or any other experimental
target variable informs a single number, and no target count is optimized
against observed performance. **The plan is a structural coverage policy,
not a fitted model.**

`plan-v2` **executes no calculation**: it generates no structure, loads no
UMA checkpoint and submits no Slurm job. Where a target needs a generator
that does not exist, the plan says so explicitly and names the gap, rather
than emitting a plan entry that cannot be materialized.

That claim is made per unit of work, not per stratum. Each stratum reports
a `current_code_ceiling` -- how much of its target the current generators
could actually materialize -- so its deficit splits into
`deficit_reachable_with_current_code` and
`deficit_blocked_on_new_generator_capability`, and only the second is ever
reported as blocked. The global "blocked on a generator that does not
exist yet" figure is the sum of those per-stratum remainders.

Every replication dimension the reviewed v2 policy asks for now exists in
the generators -- SQS and melt-quench replicates, distortion parents,
surface layouts, segregation parents, stepped layouts, several
representatives per local adsorption-site class, several deterministic
solvent packings per parent state, and several distinct Volmer site-pairs
per parent -- so that figure is currently zero. Capability is not a
guarantee of realization: these stay upper bounds, because a site class
may physically offer one distinct representative, a parent one valid pair,
and a packing may fail to place without overlaps. Each new dimension is an
additive, v1-defaulted config field, so the frozen v1 configs still drive
exactly the v1 generator behaviour.

NEB follow-ups are proposed separately with an upper-bound candidate count
that follows the projected Volmer pair count, and are never auto-required
for every Volmer pair, because an NEB is only meaningful between two
relaxed, compatible endpoints.

Pure Mo (`x_Mo = 1.00`) remains an energy-reference endpoint only, and the
policy config refuses to list it as a deposited-film candidate.

See `docs/ensemble_v2_plan_contract.md` for the full contract.

## `catbot_legacy_data/` is read-only, local-only, and never committed

`catbot_legacy_data/` contains irreplaceable legacy CatBot experiment
archives. It is `.gitignore`d and must **never** be committed. The
ingestion pipeline treats it strictly as read-only: it never modifies,
renames, moves, or deletes anything inside it, and never writes generated
output into it. Everything it produces is written to `data/processed/`
and `docs/` instead, with `source_relative_path` and SHA256 hashes linking
every record back to its raw source file.

## Outcome labels are deliberately excluded from this layer

The descriptor/prior pipeline must remain independent of retrospective
catalyst-performance outcomes. This ingestion layer does not calculate,
extract, or store `eta_100`, overpotential, stability score, Tafel slope,
ECSA-derived performance, BO objective, or any other HER performance
target -- even though the raw testing CSV containing that information is
inventoried for provenance. See docs/catbot_legacy_semantics.md for the
rationale.

The production campaign layer likewise never opens the curated experiment
table: its only inputs are the two generated ensembles and its config, and
its manifest records `experiment_table_read: false` and
`her_performance_labels_used: false`, both enforced by the audit.

The surface/interface layer goes further: it does not open the curated
experiment table at all. Its only inputs are the generated bulk ensemble
and the two config files, and its manifest records
`experiment_table_read: false`, which the audit enforces.

The same separation holds for the bulk ensemble: its generator reads
exactly one column from the curated table (`presage_experiment_id`) by
explicit column projection, so no performance target is even loaded, let
alone used. That is what makes any later evaluation against those
outcomes meaningful rather than circular.
