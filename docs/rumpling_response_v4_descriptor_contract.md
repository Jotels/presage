# Rumpling-response v4 descriptor library — contract

Status: **milestone 1, outcome-blind**. This library is generated and frozen
*before* any experimental model is fit. The next milestone consumes the frozen
library and asks which candidates improve out-of-fold prediction over the
current final model. Nothing here ranks, filters or tunes a descriptor
using historical HER outcomes.

Code: `src/presage/response_v4/` · CLI: `scripts/extract_rumpling_response_v4_descriptors.py`
· Slurm: `scripts/submit_rumpling_response_v4_descriptors.sh`
· Tests: `tests/test_response_v4_descriptors.py`.

## 1. Anti-leakage

* Every input path is checked against `contract.FORBIDDEN_INPUT_FRAGMENTS`
  (`outcome`, `association`, `evaluation`, `legacy_experiments`, `posthoc`,
  `experiment_descriptors`, `recipe_descriptors`, `data/processed`, …)
  **before** it is opened. The output path is checked too.
* Inputs: the frozen v4 plan (`campaign_manifest.json`, `workflow_nodes.parquet`,
  `hypotheses.csv`, byte-verified against the plan manifest), the ordering and
  surface configs (hash-verified against the plan), per-node
  `node_result.json`, `calculation/<id>/spec.json`, `structures/<sid>.json`,
  and the v3-contract `descriptors.parquet` (only `v3_top_layer_rumpling_std_A`,
  for a cross-check).
* `inputs/input_ledger.json` records every file with its SHA256; bulk per-node
  files are recorded as one digest over the sorted (path, sha256) list.
* The test suite records every `open()` during a full fixture run with a
  Python audit hook and fails if any forbidden path is touched, even with
  decoy outcome files planted next to the inputs.

## 2. Structural conventions

* **Layers** are resolved once per root on the *pristine* root
  materialization (`resolve_layers`, frozen surface config,
  `n_expected = recipe size[2]`), exactly as the v3 extractor does, and
  carried to every state of that root by atom index. Metals must occupy
  indices `0..N-1` in every state (swaps change two symbols; adsorbates,
  oxygen and water append). Layers are never re-detected on a relaxed slab.
* **sigma_top** = population std of z over the tracked top-layer metals
  (identical to `v3_top_layer_rumpling_std_A`; verified row by row).
* **Corrugation field** between index-matched X, Y on layer L:
  `dz~_i = (z_i(X) − <z>_L(X)) − (z_i(Y) − <z>_L(Y))`.
* **In-plane distances** are minimum-image in the slab (a, b) plane over 3×3
  images. First shell = `1.2 ×` nearest metal–metal distance of the relaxed
  parent (the frozen v4 `coordination_cutoff_factor`, verified at run time).

## 3. Matching (an unmatched pair is `refused`, a missing input `unavailable`)

| observation | reference | required |
| --- | --- | --- |
| ordering | clean parent of the same root | both success + converged; metals 0..N−1; species differ at **exactly** the recorded `ni_index`/`mo_index`, as Ni↔Mo; identical cell |
| context (H*, OH*, H2O*, H*+OH*, O, water) | the **same** ordering state, clean | identical metal species index by index; identical in-plane cell |
| ordered − parent context response | the parent's response in the same context | same site class + representative (single adsorbates), same Volmer site pair (Volmer), same non-metal stoichiometry (O, water; packings paired index by index) |
| constrained energy `f(a) = E[a] − E[1]` | the unconstrained relaxed source | both converged; **executed** task and checkpoint identical (from each `spec.json`) and equal to the plan; identical atoms and full cell; recorded source structure = source's produced structure; recorded constrained layer = root-tracked top layer; `FixCartesian(z)` on exactly that layer; every constrained z within 1e-4 Å of `<z> + a (z − <z>)`; **no non-metal anchor atom (every O; every H not within 1.2 Å of an O) moved more than 0.5 Å laterally** |

The anchor rule protects the constrained-relaxation semantics: `f(a)` is the
energy of the *same* chemical state with its top-metal z constrained. In the
completed campaign the lateral anchor displacement is bimodal — in-site
relaxation below ~0.3 Å and site hops at 1.0–1.5 Å (ontop/bridge/hollow
separations) — and most `f < 0` adsorbate references were site hops, i.e.
the constrained relaxation reached a different adsorbate configuration. Such
references are `refused`. The remaining `f < 0` values (no configuration
change: the unconstrained source sat in a higher local minimum) are kept and
counted in `diagnostics/constrained_reference_checks.json`. The 0.5 Å bound
(≈ d_nn/5) was set from geometry only, outcome-blind.

Energy differences are only ever formed inside one constrained/unconstrained
pair (same task, checkpoint, composition, atom order and cell). Descriptors
that compare states or contexts subtract **matched differences**, never raw
total energies of different states. Ordered-vs-parent explicit-water
energies, whose cells differ (the v3 refusal), are never formed.

## 4. Arms, layouts, representatives

| arm | roots | primary (core) layouts | robustness |
| --- | --- | --- | --- |
| `clean_core` | core fcc(111), bcc(110); 35 x | {0, 1} | layouts {2, 3}; reps 0 vs 1–2; cross-facet tier as generalization curves |
| `probe_core` | core; 35 x | {0, 1} | layouts {2, 3}; E/H rep 1; Volmer pair 1 |
| `energy_dense` | core; 35 x | {0, 1} | layout 0 vs 1; E/H rep 1 |
| `energy_env` | core; x = 0.1…0.9 | {0} | none planned (flagged `sparse`) |
| `deep` | 10-layer slabs; x = 0.1…0.9 | {0} | near vs far realization (flagged `sparse`) |

{0, 1} is the layout set shared by every dense arm (the constrained-energy
arm has no other layouts), so every primary curve is built on the same
independent SQS realizations. Layouts {2, 3} never enter a primary curve.

Representatives follow the campaign's declared intent: the clean landscape
planned three energy-blind representatives per class to sample structure
(pooled, equal weight); the probe and energy arms planned rep 0 as the
canonical state and E/H rep 1 explicitly as a robustness check.

## 5. Aggregation (never by row count)

1. within a root: equal weight per representative, then per class; **every
   class a descriptor names must be present** (no silent change of the class
   set across composition); water: equal weight per packing, ≥ 2 of 3;
2. curve point (facet, x): equal-weight mean over the layouts of the set;
   **supported only if every planned layout of the set is present**,
   otherwise NaN (the partial mean is kept in `value_partial` for audit);
3. facet-balanced point: unweighted mean of the two core facets, both
   required (the existing composition basis's `facet_balanced_mean`).

Within-composition dispersion (`layout_sd`) is reported only as a
diagnostic and flagged defined only with ≥ 3 layouts.

Reproducibility diagnostics (no outcome involved, no permutation test):
split-half correlation over x of disjoint layout halves ({0,1} vs {2,3};
layout 0 vs 1 for the energy arm); correlation of DISJOINT representative
sets (clean: rep 0 vs reps 1–2; deep: near vs far; probe/energy: rep 0 vs
E/H rep 1; Volmer pair 0 vs pair 1); composition eta² = between-composition
share of the layout-level variance. `library/candidate_library_metadata.csv`
collects coverage, these statistics, and the pre-declared `coverage_ok`
flag (facet-balanced coverage ≥ 50 % of the arm grid). Flags never remove a
candidate.

## 6. Quantity kinds

`energy_difference` (matched UMA energy difference or a difference/ratio of
such), `energy_geometry_ratio` (harmonic stiffness), `geometry_change`
(difference of a geometric quantity between matched structures),
`geometric_state` (one relaxed state), `geometric_proxy` (spatial summaries:
response radius, local fraction, transmission ratios, response depth).

## 7. Outputs (`<runtime>/analysis/response_descriptor_library_<version>/`)

* `library/candidate_library_facet_balanced_wide.csv` — x_Mo × candidates
  (primary variant, core layouts, facet-balanced): **the frozen library**.
* `library/candidate_library_facet_resolved_wide.csv`, `candidate_library_long.csv`,
  `reference_curves_wide.csv` (non-candidate collinearity references).
* `curves/curves_long.{csv,parquet}` — every descriptor × variant × layout
  set × facet (incl. cross-facet generalization and facet-balanced);
  `curves/class_resolved_curves.csv` — per-class decompositions.
* `catalog/descriptor_catalog.{json,csv,md}` — exact definitions, units,
  scope, provenance, rationale, sign, caveats.
* `diagnostics/` — node coverage, observation status, descriptor coverage,
  normalized missingness reasons, split-half / variant reproducibility and
  composition eta², constrained-reference checks, root-layer resolution,
  v3 sigma cross-check, unavailable descriptor groups.
* `stage0*/` — reusable intermediate stages with `STAGE_COMPLETE.json`.
* `REPORT.md`; `FROZEN_MANIFEST.json` (written last: catalog hash, code hash,
  git state, thresholds, arms, input ledger, SHA256 of every output).

The directory is append-only: an existing `FROZEN_MANIFEST.json` makes the
pipeline refuse; a new library needs a new version directory.
