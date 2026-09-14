# PRESAGE Bulk Ni-Mo Ensemble Manifest

Generated from the actual contents of `data/ensembles/bulk` -- do not edit by hand.

- Generated at: 2026-09-14T11:08:35.355426+00:00
- Generation schema version: 1
- Project seed: 42
- Config: `configs/bulk_ensemble.yaml`
- Config SHA256: `a21b08d47b3aad88053b77978781041c689026c3a05a980d437aae9c04d7b1b2`
- Input experiments: `data/processed/legacy_experiments.parquet`
- Input SHA256: `da53590bb1acd29a0db8153aaa0dc6578695b1541a5ed196b66e7f8a284526db`
- Columns read from the curated experiment table: `['presage_experiment_id']` (no HER performance outcome, and no bath chemistry, is read here)

## Regeneration

```bash
uv run presage ensemble generate-bulk \
    --experiments data/processed/legacy_experiments.parquet \
    --output data/ensembles/bulk --force
uv run presage ensemble audit-bulk --root data/ensembles/bulk
```

## Composition support

These are SUPPORT POINTS over a latent quantity, not probabilities and not measurements. No CatBot experiment has a measured deposited solid composition.

| x_Mo | tier | deposit candidate | elemental reference | composition_hypothesis_id |
| ---: | --- | --- | --- | --- |
| 0.00 | primary | yes | yes | `comp_db1fdba72a14` |
| 0.05 | primary | yes | no | `comp_c255fb63958b` |
| 0.10 | primary | yes | no | `comp_fdd12af04b68` |
| 0.15 | primary | yes | no | `comp_20d1cede2766` |
| 0.20 | primary | yes | no | `comp_c34d6c3cae89` |
| 0.25 | primary | yes | no | `comp_b032c9954a23` |
| 0.30 | primary | yes | no | `comp_f377a3261dd7` |
| 0.35 | primary | yes | no | `comp_893a08b3f5d3` |
| 0.40 | extended | yes | no | `comp_be7cdbde4d42` |
| 0.45 | extended | yes | no | `comp_1183a181ce75` |
| 0.50 | extended | yes | no | `comp_c9f322ef7193` |
| 1.00 | elemental_reference | no | yes | `comp_790d9684364a` |

- Experiments: **185**
- Deposit-candidate compositions: **11**
- Experiment-composition links: **2035**
- Distinct experiments in the support table: **185**
- Weighting status: **['unweighted']** (PR3 assigns no recipe-conditioned weights)

## Structures

Total: **128**

| family | count | atoms (min-max) | cell volume A^3 (min-max) | min pair distance A (min-max) |
| --- | ---: | ---: | ---: | ---: |
| distorted | 76 | 5-40 | 54.8-561.5 | 2.304-2.708 |
| elemental_reference | 2 | 1-1 | 10.9-15.6 | 2.489-2.725 |
| melt_quench_precursor | 14 | 60-60 | 736.9-827.8 | 2.000-2.012 |
| ordered | 2 | 5-8 | 58.3-96.6 | 2.486-2.539 |
| sqs | 34 | 40-40 | 445.5-529.7 | 2.487-2.656 |

### Structure count by target x_Mo

| x_Mo | structures |
| ---: | ---: |
| 0.00 | 1 |
| 0.05 | 6 |
| 0.10 | 8 |
| 0.15 | 8 |
| 0.20 | 19 |
| 0.25 | 19 |
| 0.30 | 14 |
| 0.35 | 14 |
| 0.40 | 14 |
| 0.45 | 12 |
| 0.50 | 12 |
| 1.00 | 1 |

### SQS settings

- Cells: **34** (20 fcc, 14 bcc)
- Atoms per cell: 40-40
- Pair cutoff: 5.0 A; triplet cutoff: 3.5 A
- Monte Carlo steps: 30000
- Replicates per lattice/composition: 2
- Cluster-vector components: 6
- icet version: 4.0
- Quality scalar: not stored; the ideal random target cluster vector is only available through a private icet API, so PRESAGE records the generated cluster vector instead.

### Ordered intermetallic anchors

| phase | AFLOW label | Strukturbericht | space group | x_Mo | atoms | volume rescaled |
| --- | --- | --- | --- | ---: | ---: | --- |
| Ni3Mo | `A3B_oP8_59_bf_a` | D0_a | 59 (Pmmn) | 0.25 | 8 | True |
| Ni4Mo | `AB4_tI10_87_a_h` | D1_a | 87 (I4/m) | 0.20 | 5 | False |

### Distorted / nonequilibrium variants

- Count: **76**
  - `rattled`: 19
  - `strained_rattled`: 19
  - `volume_compressed`: 19
  - `volume_expanded`: 19

### Melt-quench precursors

- Count: **14**
- Atoms per cell: 60
- Packing minimum distance: 2.0 A
- Volume scale: 1.08
- Realized minimum pair distance: 2.0004-2.0124 A
- These are randomized low-overlap STARTING configurations. No molecular dynamics has been run; they are not amorphous structures.

## Integrity

- Exact duplicate structure IDs dropped during generation: **0**
- Distinct structure IDs in the table: **128** of 128 rows

## Generation issues

| severity | code | subtype | message |
| --- | --- | --- | --- |
| warning | `ordered_phase_prototype_unavailable` | NiMo | Ordered phase 'NiMo' has no AFLOW prototype label configured because it is not present in the packaged pymatgen AFLOW prototype library. PRESAGE refuses to invent coordinates or substitute a different structure, so this anchor is omitted from the ensemble. Note: Orthorhombic delta phase, reported with P2_12_12_1 (space group 19) symmetry and a large (oP56) unit cell. It is NOT present in the packaged AFLOW prototype library shipped with pymatgen, and PRESAGE refuses to invent coordinates or substitute an unrelated AB structure. Generation records an explicit issue instead. |

## Status

**No UMA production calculation has been performed for this ensemble.** PR3 generates hypotheses only; UMA energies, relaxations, descriptors, and any scoring belong to later PRs.

**No HER performance outcome was read, derived, or used** in constructing this ensemble. See `docs/bulk_ensemble_contract.md`.
