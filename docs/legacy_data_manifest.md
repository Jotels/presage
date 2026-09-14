# PRESAGE Legacy CatBot Data Manifest

Generated: 2026-09-14T07:27:05.254800+00:00

Input root: `catbot_legacy_data`

## Regeneration command

```bash
uv run presage ingest-legacy --root catbot_legacy_data --output data/processed
```

## Campaigns discovered

- Strategy_1_UCB_beta_1: 36 experiments
- Strategy_2_UCB_beta_5: 42 experiments
- Strategy_3_Hybrid: 107 experiments

**Total experiments:** 185
**Duplicate experiment IDs:** 0

## Deposition duration ratio (raw Constant Current / nominal)

- min: 1.983
- median: 1.998
- max: 1.998
- n: 175

## Issue counts

### By severity

- info: 185
- warning: 30

### By code

- malformed_temperature_file: 2
- missing_deposition_file: 10
- missing_measured_solid_composition: 185
- missing_temperature_file: 7
- missing_testing_file: 11

## Measured solid composition availability

- Experiments with an explicit measured solid composition: 0
- Experiments missing a measured solid composition: 185

## Schema variants encountered

- Parameter JSON: single-key-wrapped dict containing the legacy CatBot parameter mapping (see docs/catbot_legacy_semantics.md).
- A small number of experiments' `temperature_data.json` files were unreadable (e.g. null-byte/corrupted); handled as `malformed_temperature_file`.
- A handful of experiments have only a parameter file (no deposition/testing CSV); handled as `missing_deposition_file` / `missing_testing_file` without failing the campaign.

## Provenance policy

`catbot_legacy_data/` is treated strictly read-only: nothing in this pipeline modifies, renames, moves, or deletes any legacy source file, and no generated file is ever written into it. Every experiment record and file-inventory row links back to the raw source via `source_relative_path` and a SHA256 hash.

## Outcome-label separation

This layer intentionally excludes eta_100, overpotential, stability score, Tafel slope, ECSA-derived performance, BO objective, or any other catalyst-performance target. See docs/catbot_legacy_semantics.md.

## Data dictionary

See `LegacyExperimentRecord` in `src/presage/models/legacy.py` for the authoritative field list, types, and grouping (identity, deposition recipe, bath chemistry, pretreatment, test conditions, measured solid composition, raw deposition trace, temperature trace, testing file inventory).
