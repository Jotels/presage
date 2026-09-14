# PRESAGE

PRESAGE will construct a **zero-shot, physics-informed atomistic prior** for
autonomous materials optimization, built on top of a pretrained UMA
(Universal Model for Atoms) checkpoint. It targets electrodeposited Ni-Mo
thin-film catalysts as its first application, using legacy CatBot
autonomous-experimentation data as a source of real deposition recipes and
raw process descriptors.

## Status

This repository currently implements the **project foundation and the
legacy CatBot ingestion layer only**:

- Configuration, CLI, and testing scaffolding.
- A provenance-first pipeline that parses the legacy CatBot experiment
  archives into an authoritative, compact experiment table plus a
  machine-readable issue log and file inventory.

**UMA model access is pending.** The `uma:` section of
`configs/default.yaml` records the configuration PRESAGE will use once
access is available (checkpoint `uma-s-1p2p1`, `omat` bulk task, `oc25`
interface task) -- it is configuration data only. Nothing in this
repository downloads, authenticates to, instantiates, or runs UMA.

Structure-ensemble generation, UMA-based calculations, and the physics-
informed PRESAGE score itself are future work, to be built on top of the
experiment table produced here.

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
