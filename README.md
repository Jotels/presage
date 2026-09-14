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

**UMA model access requires gated Hugging Face authentication**, done by
the user, separately from PRESAGE:

```bash
uv run hf auth login
```

PRESAGE never reads, stores, or prints your Hugging Face token; it never
appears in any file this project writes.

Descriptors, adsorption and formation energies, energy above hull,
reaction barriers, and the physics-informed PRESAGE score itself are
future work, built on top of the execution contract in
`docs/uma_execution_contract.md`, the bulk hypotheses in
`docs/bulk_ensemble_contract.md`, and the surface/interface hypotheses in
`docs/surface_interface_contract.md`. **No UMA production calculation has
been run over either ensemble yet** -- PR3 and PR4 generate structures
only.

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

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

The surface/interface layer goes further: it does not open the curated
experiment table at all. Its only inputs are the generated bulk ensemble
and the two config files, and its manifest records
`experiment_table_read: false`, which the audit enforces.

The same separation holds for the bulk ensemble: its generator reads
exactly one column from the curated table (`presage_experiment_id`) by
explicit column projection, so no performance target is even loaded, let
alone used. That is what makes any later evaluation against those
outcomes meaningful rather than circular.
