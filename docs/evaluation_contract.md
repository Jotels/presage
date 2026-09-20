# PRESAGE Evaluation Contract

The last stage: open the retrospective HER outcome and ask whether the
frozen physics descriptor library relates to it.

```
descriptors frozen + hashed   (no outcome had been read)
          |
          v
    open eta100
          |
          v
  max |Spearman| over the whole library
          |
          v
  is that maximum larger than searching the same
  library on permuted outcomes would produce?
```

**This is a hypothesis-library evaluation, not supervised learning.** No
model is trained. No coefficient is fitted. No descriptor is selected using
eta100. The answer is a single selection-aware p-value for the whole search.

---

## eta100 — the frozen definition

**eta100 is the iR-corrected HER overpotential at |j| = 100 mA/cm², on the
AS-DEPOSITED catalyst.** Every constant was established from the CatBot
Ni-Mo protocol (`Jotels/CatBot-2.1`) and the canonical PRESAGE provenance,
and frozen before any outcome value was read.

```
I_target     = -0.100 A/cm² × 0.975 cm²  =  -0.0975 A      (cathodic)
E_RHE        = raw `Working Electrode Voltage [V]`
E_corrected  = E_raw − I_target·Rs       =  E_raw + 0.0975·Rs
eta100_mV    = |E_corrected| × 1000
```

| Decision | Value | Source |
| --- | --- | --- |
| **Electrode area** | `A = 0.975 cm²` | CatBot Ni-Mo optimization protocol |
| **Target current** | `-0.0975 A`, cathodic sign explicit | area × −100 mA/cm². The raw CSV records **total** `Current [A]`, so the area is applied **once**, to form the target. |
| **Which sweep** | the **first / pre-stability** `Potential Linear Sweep` | PRESAGE's descriptors describe the synthesized film, so initial HER activity is the primary outcome |
| **RHE reference** | `E_RHE = E_raw` | `reference_shift_vs_RHE_mV` is explicitly `0.0` for all 185; CatBot's BO setup also uses shift = 0 |
| **iR** | Rs from the **first** `Galvanostatic EIS` group | historical CatBot `get_interpolation_EIS()` / `extract_GEIS_data_general_protocol()`, `use_GEIS_i_for_IR = 0` |

Sweeps and EIS groups are identified as **ordered contiguous runs** of the
step name, never by absolute step number — a GEIS spectrum is written as
many consecutive one-frequency steps, so a contiguous run is one spectrum.
The second, post-stability sweep is a different scientific quantity; it may
later be extracted as a separately named secondary outcome but is **not**
part of this evaluation.

### The historical Rs estimator: definition preserved, numerics stabilized

This is the historical CatBot Rs estimator's DEFINITION and OBJECTIVE --
not a byte-for-byte reproduction of the historical runtime's own numerics
(see the third departure below). From
`Python/Live_data_analysis/analysis_scripts.py`:

1. historical sign convention `Im = -Im_Z`;
2. keep points with `Re_Z < 0.7 Ω`;
3. take `abs(Im)` and select the **10 points nearest `Im = 0`**;
4. fit `y = a·x + b` to those 10 points by minimizing the **sum of
   perpendicular distances**, Nelder-Mead from `[0.6, 0]`;
5. `Rs = -b/a`, the real-axis intercept;
6. if `|a| < 0.5` the fit is too shallow to intercept meaningfully, so
   `Rs = mean(Re_Z)` of those same 10 points.

`abs(Im)` is the **selection** criterion; the **fit uses the signed `Im`**.
That is what makes `-b/a` the real-axis intercept: fitting the folded
`abs(Im)` of points straddling zero gives a V whose best straight line is
nearly flat, which would push almost every spectrum into the `|a| < 0.5`
fallback and leave the documented primary rule unreachable. Where the
selected points lie on one side of zero the two readings coincide exactly,
since negating every `y` negates both `a` and `b`.

### Three deliberate departures from the historical code

1. **No double area factor.** The historical helper multiplied by the
   electrode area on top of a current that was already total current. That
   normalization inconsistency is not reproduced; the physically correct
   rule is preregistered instead.
2. **A failed Rs is refused, not zeroed.** The historical runtime silently
   set `Rs = 0` on failure, which turns a broken EIS spectrum into a
   confidently wrong overpotential. Here it is a recorded QC issue.
3. **The optimizer actually converges.** Scipy's default Nelder-Mead
   tolerances stall in a flat region of the perpendicular-distance surface —
   on a spectrum lying exactly on a line (true cost 0) they return `a ≈ 0` at
   cost 0.5, which would be misreported as "too shallow to intercept". The
   objective, method and start point are the historical ones; only the
   stopping tolerance is tightened, plus one deterministic restart.

### QC — refuse, never fabricate

`missing_testing_file`, `unsupported_testing_protocol` (a testing CSV
exists under a protocol the eta100 semantics were not established for),
`testing_file_not_found`, `missing_testing_file_hash` (a testing CSV exists
but the canonical `testing_csv_sha256` is absent -- refused *before* the CSV
is parsed), `testing_file_hash_mismatch` (SHA256 against the canonical
record), `malformed_testing_csv`, `missing_reference_metadata` (never
defaulted to zero), `unsupported_reference_shift`, `missing_her_sweep_step`,
`missing_first_geis_group`, `nonfinite_sweep_data`,
`no_target_current_bracket` (never extrapolated),
`ambiguous_target_crossings`, `series_resistance_unavailable`,
`nonfinite_corrected_potential`.

Both bracketing points, the interpolation weight, Rs and the fit
coefficients are written per experiment, so every number can be audited from
the outcome table alone.

### Dataset facts (verified without opening outcomes)

185 experiments; 174 with a testing trace and 11 without. Protocol labels:
176 `testing_protocol_Ni_Mo`, 8
`testing_protocol_Ni_Mo_upper_anodic_limit_0.4`, 1
`testing_protocol_Ni_Cr_upper_anodic_limit_0.4_n_scans_100` — and that
single Ni-Cr experiment is one of the 11 with no testing CSV, so **all 174
traces are Ni-Mo protocols**. The number of valid eta100 values is not
predicted: some traces may legitimately fail the bracket, EIS or QC rules.

As a safety net, extraction still checks `testing_protocol` against
`SUPPORTED_TESTING_PROTOCOLS` (`testing_protocol_Ni_Mo` and
`testing_protocol_Ni_Mo_upper_anodic_limit_0.4`) for every experiment that
DOES have a testing CSV, refusing with `unsupported_testing_protocol`
otherwise. This never changes the outcome of an experiment with no testing
CSV, even one carrying the Ni-Cr label — that stays a
`missing_testing_file` outcome.

---

## The preregistered primary test

Everything below was fixed in `configs/evaluation_v1.yaml` while the project
was still outcome-blind.

### Eligibility — decided without outcome values

Excluded: identity columns, all-null descriptors, constants, and anything
with **< 80 % finite coverage** across the full frozen 185-row matrix.
Nothing is excluded because of how it relates to eta100. Exact duplicates
were already collapsed by the factory.

A hard QC floor then requires

```
n_pair >= ceil(min_paired_fraction_of_valid_outcomes * N_valid_eta100)
```

with `min_paired_fraction_of_valid_outcomes = 0.75`, resolved at evaluation
time against however many experiments actually turned out to have a finite
eta100 — **not** a row count fixed against the planned 185-experiment
matrix. (It was originally fixed as `139 = ceil(0.75 * 185)`; the first real
extraction produced only 138 valid outcomes, making that literal floor
impossible for every descriptor. The 0.75 fraction is unchanged — only the
row count it is measured against was corrected, before any association was
computed. See `docs/evaluation_amendment_2026-09-20.md`.) Descriptors below
the resolved floor are not part of the primary search. The resolution
depends only on outcome **availability**, never on any outcome's value, and
uses the exact same outcome-finite mask the permutation test fixes for
every permutation.

Proportional groups (exact scalar multiples, *including sign reversals*)
remain in the search. Because the statistic is a maximum of **absolute**
rho, a scalar multiple or a sign flip cannot inflate it — they produce the
same \|rho\|. Their information-equivalence is reported.

### Statistic

For every eligible descriptor, Spearman rho against eta100 over the
pairwise-finite observations. Direction is **not** predeclared per
descriptor, so the search statistic is

```
T_obs = max_j |rho_j|
```

with the signed rho of the winner reported alongside. Ties break
lexicographically on descriptor id, deterministically.

`T_obs` and the reported winner are computed **only over primary-eligible
descriptors** (coverage-eligible AND meeting the paired-n floor). The full
`descriptor_associations.csv` still lists every coverage-eligible descriptor
with its `primary_eligible` flag, so a descriptor that fails the paired-n
floor remains visible for audit -- but it can never be reported as the
primary winner, and it never appears in the "Top descriptors" table.

### The null is for the whole search

10,000 permutations, seed **20260920**, permuting finite eta100 values
**within campaign**. The three campaigns are sequential optimization runs
with their own recipe and outcome distributions; a global shuffle would
break that too, and a descriptor that merely tracks *which campaign* would
then look significant. Within-campaign permutation destroys exactly the
experiment-level link under test.

Each permutation re-runs the **complete eligible-descriptor search** and
keeps only its maximum, giving

```
p_global   = (1 + #{T_perm >= T_obs}) / 10001
p_FWER,j   = (1 + #{T_perm >= |rho_j|}) / 10001
```

Both come from the same max-statistic null. Uncorrected per-descriptor
p-values are never the main evidence and are not reported as such.

The search is vectorized — descriptor ranks never change under permutation,
so they are standardized once and each permutation is a matrix product — and
a test asserts it agrees with a brute-force `scipy.stats.spearmanr` loop.

---

## Secondary analyses — descriptive, not confirmatory

For the top 20 **primary-eligible** descriptors by \|rho\| only:

* **Kendall tau-b**, signed, with paired n.
* **Stratified bootstrap**: 2,000 replicates, seed 20260921, resampling
  experiments with replacement *within* each campaign; percentile 95 % CI.
* **Top-tail behaviour**: the best-performing experiments are the **lowest
  20 %** of finite eta100 (lower overpotential is better); ROC-AUC oriented
  by each descriptor's own observed Spearman sign. Both the positive
  ("best") and negative ("rest") classes are restricted to experiments with
  a **real, finite eta100** -- an experiment with no valid outcome is never
  counted as a negative just because its descriptor value happens to be
  finite. The descriptor's own non-finite values are still pairwise
  excluded within that restricted set.

> These descriptors were chosen **by** the primary search. The intervals are
> therefore **not selection-corrected**, and the AUC orientation is
> presentation, not a predeclared direction. None of this is a second
> confirmatory test.

---

## Controls and how to read them

The report summarizes each descriptor family separately —
`recipe_scalar`, `composition_weighted_atomistic`,
`atomistic_recipe_interaction`, `thermodynamic_accessibility`,
`joint_score`, `composition_kernel_shape` — and names the best recipe-only
scalar, the best atomistic-containing descriptor, and the best
uniform-kernel negative control.

**Beating zero correlation is not evidence of usefulness.** The interesting
questions are whether the global permutation test rejects the frozen-library
null at all, and whether physics-containing descriptors carry anything
beyond trivial recipe/process variables.

> Comparing the best atomistic-containing descriptor to the best recipe-only
> scalar is a **diagnostic, not a conditional or incremental-information
> test, and not a causal claim.** Neither is fitted and no model controls
> one for the other.

---

## The frozen-input gate

`presage evaluation run` verifies, **before reading any outcome value**:

* `experiment_descriptors.csv`, `descriptor_registry.csv` and
  `recipe_descriptor_manifest.json` hash exactly as frozen;
* the manifest's recorded Stage-F and geometry hashes match the contract;
* the manifest is **not** provisional;
* the manifest's own anti-leakage flags are all false;
* experiment identities are present and unique;
* the experiment and descriptor counts are the frozen 185 × 5361.

Any mismatch aborts. There is no flag to skip it: a selection-aware p-value
is only meaningful for the exact library it was registered against.

---

## The outcome provenance chain

Freezing the descriptor library before eta100 exists does not, by itself,
guarantee that the outcome table `evaluation run` reads later is the one
`extract-outcomes` actually produced. `data/processed/legacy_experiments.csv`
contains no HER outcome, so its SHA256 was frozen alongside the descriptor
hashes -- `legacy_experiments_sha256` in `configs/evaluation_v1.yaml` --
while the project was still outcome-blind.

`evaluation run` requires `--outcome-manifest <outcome_manifest.json>` and,
before trusting a single eta100 value, verifies:

* `outcome_manifest.json`'s own `output_sha256["outcomes.csv"]` matches the
  actual `outcomes.csv` on disk -- the outcome table has not been hand-edited
  since it was written;
* the outcome manifest's `experiment_table_sha256` matches the frozen
  `legacy_experiments_sha256` -- the outcomes were extracted from the exact
  canonical, outcome-free experiment table, not a different or edited copy;
* `eta100_semantics_established` is `true` in the outcome manifest;
* `outcome_schema_version` matches the frozen `expected_outcome_schema_version`;
* the outcome table has **exactly one row per frozen-matrix experiment** --
  no missing IDs, no extra IDs, no duplicates -- joined by a
  `validate="one_to_one"` merge so a silent many-to-one expansion is
  impossible;
* `campaign` in the outcome table agrees with `campaign` in the descriptor
  matrix for every experiment;
* a **finite** eta100 appears only on rows whose extraction `status` is
  `"ok"`, and every non-`"ok"` row has a **missing** eta100.

This does **not** mean eta100 values are preregistered or frozen before
being observed -- they are read after the descriptor library, by
definition. It means the evaluation consumes exactly the audited extractor's
output and cannot silently consume a hand-edited substitute. The verified
outcome-manifest hash and the checks above are recorded under
`outcome_provenance` in `evaluation_manifest.json`.

---

## Isolation

Outcomes enter the project only in `src/presage/evaluation/`. That package
imports nothing from `presage.analysis`, `presage.ensemble` or the
campaign materialization modules, and none of them import it — a test
asserts this on the live import graph, so the freeze is a structural
property rather than a claim about commit order. `presage.ingest` keeps its
own contract of never computing a performance metric.

---

## Outputs

```
evaluation/outcomes.csv              experiment, campaign, eta100, status, provenance
evaluation/outcome_issues.csv        machine-readable QC
evaluation/outcome_manifest.json

evaluation/descriptor_associations.csv   rho, |rho|, paired n, p_FWER, registry metadata
evaluation/top20.csv                     shortlist + secondary analyses
evaluation/permutation_null.npz          the 10,000 max statistics
evaluation/evaluation_manifest.json
evaluation/report.md
```

Manifests are written last, as completion markers.

---

## Limitations

1. **Retrospective association on 185 experiments. Not causation**, and not
   prospective validation.
2. The campaigns are **sequential BO runs**, not a randomized design. The
   within-campaign permutation respects that structure but cannot remove
   the confounding it creates.
3. A descriptor surviving the FWER correction has survived *this* library's
   multiplicity, not every analysis that could have been run.
4. **eta100 is conditional on its frozen definition.** A different choice
   of sweep (pre- vs post-stability), area, reference convention or iR
   treatment would produce a different target and could reorder the results.
   The definition above is preregistered and the config refuses to run under
   any other.
5. **Only initial activity is tested.** Post-stability performance is a
   separate outcome that this evaluation does not address.
