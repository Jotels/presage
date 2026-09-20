# PRESAGE Recipe-Physics Descriptor Contract

This layer turns the two frozen atomistic bases into an experiment-level
descriptor matrix over the 185 historical Ni–Mo electrodeposition runs.

```
atomistic basis  d_k(s)
      |  composition aggregation
      v
   A_k(x_Mo)
      |  bath accessibility kernels
      v
   A_k(r)
      |  recipe-physics operators
      v
  D_kq(r)   ->   frozen 185 x N matrix
```

```bash
uv run presage analysis build-recipe-descriptors \
    --descriptors         <stage-F descriptors.csv> \
    --geometry            <geometry_features.csv> \
    --composition-support <composition_hypotheses.csv> \
    --output              <analysis/recipe_descriptors> \
    [--provisional-pending-layer-repair]
```

---

## What this is not

**It is not a model.** No coefficient is fitted. No descriptor is selected.
No correlation, no regression, no PCA, no variance filter, no ranking.

**It has not seen an outcome.** `eta_100` and every other HER performance
label are unsealed only in the stage that follows. The matrix is frozen
first, and that ordering is the only reason the later evaluation can mean
anything: a descriptor set chosen after looking at the answer proves nothing.

`recipe_descriptor_manifest.json` asserts this as machine-readable flags —
`experiment_outcomes_read`, `her_performance_labels_used`,
`descriptor_selection_used_outcomes`, `models_fitted`,
`uma_calculations_performed`, all `false`.

---

## The anti-leakage gate

The factory never receives the experiment dataframe. It names in advance
every column it will read (`RECIPE_COLUMN_ALLOWLIST` in
`src/presage/analysis/recipe_inputs.py`) and loads only those.

It **fails closed**: if the source table contains *any* column whose name
denotes a performance label, the run aborts with `OutcomeLeakageError`
rather than reading around it. Building descriptors next to an unsealed
outcome and merely promising not to look is not a guarantee worth making.

Matching is on name **tokens**, not substrings, because
`retained_electrolyte` contains the letters "eta" and
`deposition_time_expected_potentiostat_s` contains "potentiost". Both are
innocent; `eta_100`, `overpotential`, `reward`, `tafel`, `objective`,
`score`, `performance` are not.

**All `testing_*` columns are excluded on purpose.** They describe the cell
the outcome was measured in, not the synthesis that made the film.

---

## Canonical recipe variables

| quantity | source, in preference order |
| --- | --- |
| bath Mo fraction | `bath_Na2MoO4_mol_L / (bath_NiSO4_mol_L + bath_Na2MoO4_mol_L)` |
| total metal precursor | `bath_NiSO4_mol_L + bath_Na2MoO4_mol_L` |
| acidity | `bath_H2SO4_mol_L` |
| deposition temperature | `temp_electrolyte_c_mean` → `legacy_realized_deposition_start_temperature_c` → `deposition_temperature_target_c` |
| current density | `deposition_current_density_mA_cm2` |
| deposition voltage | `raw_working_electrode_voltage_V_median` |
| voltage drift | `raw_working_electrode_voltage_V_slope_V_per_s` |
| voltage excursion | `raw_working_electrode_voltage_V_std` |
| deposition time | `deposition_time_raw_constant_current_s` → `deposition_time_expected_potentiostat_s` |
| charge | `raw_applied_charge_C` |

Realized measurement first, configured setpoint last; the per-experiment
source counts are recorded in the manifest under `resolved_source_counts`.
Temperatures are Celsius in the legacy schema despite the `_T_K` key (see
`docs/catbot_legacy_semantics.md`) and are converted once, here.

`raw_current_A_mean` is *not* used: it is the current density times a
constant electrode area, so it carries no independent information.

**Deposition voltage is a process variable in the legacy sign convention.**
It is not a catalytic operating potential, and it is never inserted into an
OC25 energy — no `E − neU` term exists anywhere in this code.

---

## Bath chemistry is a prior, not a measurement

There is **no measured deposited-film composition** for any of the 185 runs.
Bath composition is the only bridge, and bath Mo fraction is emphatically not
film Mo fraction.

So no single film composition is ever assumed. Every atomistic quantity is
integrated over the authoritative candidate deposited-film support —
`x_Mo = 0.00, 0.05, …, 0.50`, read from PR3's
`composition_hypotheses.csv` where `is_deposit_candidate` is true. Pure Mo
(`x_Mo = 1.00`) is an elemental *reference* and is excluded by that flag.

### The declared kernel family

**Uniform** — every candidate composition weighted equally. This is the
**negative control**: it carries no bath information at all, so a descriptor
that only works here is not composition physics.

**Gaussian**, centred on a transformed bath fraction:

```
odds(p) = p / (1 - p)
odds(mu) = alpha * odds(b)          b clipped to [1e-6, 1 - 1e-6]
w(x) ∝ exp[-0.5 ((x - mu) / sigma)^2],  normalized over the support
```

| alpha | family |
| --- | --- |
| 0.25, 0.5 | Mo-suppressed incorporation |
| 1.0 | bath-centred (`mu = b` exactly) |
| 2.0, 4.0 | Mo-enhanced incorporation |

| sigma | reading |
| --- | --- |
| 0.05 | relatively strong composition linkage |
| 0.10 | moderate |
| 0.20 | weak |
| 0.35 | very weak |

21 kernels in total. **None is claimed to be correct.** They are uncertainty
hypotheses, not a fitted incorporation model; the spread of a descriptor
across the family *is* the composition uncertainty, stated explicitly rather
than buried in a point estimate.

Every composition-weighted descriptor records its kernel family, alpha and
sigma in the registry, and each kernel's per-experiment
`effective_x_Mo_mean` / `effective_x_Mo_std` are emitted as their own
columns so the effective composition is inspectable, not inferred.

### Missing composition coverage

```
A_k(r) = Σ_x w(x) A_k(x) / Σ_x w(x)      over x where A_k(x) is defined
coverage = Σ_x w(x) over those same x
```

Uncovered compositions are **renormalized away, never zero-filled**. If the
covered weight falls below `MIN_KERNEL_COVERAGE = 0.5` the descriptor is
null for that experiment: a kernel concentrated where nothing was computed
does not describe those compositions, and letting a distant composition
stand in would be a fabrication.

---

## Atomistic safety rules

The base features are **curated**, not swept — each is declared in
`src/presage/analysis/atomistic_basis.py` with its group, units, safety
class, structural scope, direction and the aggregators valid for it.

**Excluded outright**

* `oc25_structural_final_max_force_eV_per_A` — relaxation QC, not physics.
* `oc25_structural_total_metal_x_Mo` — that is the composition axis itself.
* every geometry **diagnostic** column (search radius, provenance statuses).

**Dispersion only.** `omat_relaxed_energy_eV_per_atom` and
`oc25_bulk_reference_proxy_eV_per_atom` are absolute model energies. Their
mean is dominated by an arbitrary reference and by composition; only their
**spread at fixed composition and fixed task** is a difference of same-task
energies, so only `spread` is admitted.

**Never pooled across stoichiometries.** `oc25_raw_attachment_delta_E_eV`
carries an unknown species-dependent offset, so it is split into separate
base features for added `{H:1}`, `{O:1}` and `{H:1,O:1}`.
`oc25_oxygen_coverage_attachment_proxy_eV` is split by oxygen count (1, 2,
4): different oxygen counts are different reactions.

### `relative_only` values may stand alone, and nothing more

Splitting by stoichiometry makes the unknown reference offset *constant
within a group*:

```
A(r) = A_physical(r) + C            C unknown, fixed within the group
```

That constant is harmless where it cancels or is ignored — under direct
comparison, under ranking, and under translation-equivariant aggregation
inside one group. It is **not** harmless under multiplication:

```
A(r) * g(r) = A_physical(r) * g(r)  +  C * g(r)
```

The second term is pure unknown reference, and because `g(r)` varies with
the recipe it now varies from experiment to experiment. A constant offset
has been laundered into something that looks like recipe physics. The same
defect wears a disguise in the Boltzmann transform, where
`exp(-(E + C)/kT) = exp(-C/kT) · exp(-E/kT)` turns the offset into a
multiplicative, temperature-dependent factor.

So a `relative_only` curve is emitted as a standalone
`composition_weighted_atomistic` descriptor **and never enters**:

* an atomistic × recipe interaction,
* a thermodynamic-accessibility transform,
* a joint score.

The rule is keyed on **safety class**
(`MULTIPLICATION_UNSAFE_SAFETY_CLASSES`), not on feature names, so any
`relative_only` base feature added later inherits the protection without
anyone remembering to. A joint-score template that named such a factor is
refused with a recorded issue rather than silently emitted.

This does **not** touch the Volmer descriptors. `oc25_dry_volmer_reaction_energy_eV`
and `oc25_solvated_volmer_reaction_energy_eV` are `reference_safe` — a
same-task difference between two jointly materialized endpoints, with no
free offset — so they and their thermoneutral-closeness transforms keep
their full interaction grammar.

**No cross-task arithmetic.** Every atomistic descriptor derives from exactly
one base feature, which derives from exactly one task. An OMat value and an
OC25 value never meet in an expression.

**No invented electrochemistry.** No `delta_G_H`, no CHE limiting potential,
no absolute adsorption energy. The Volmer descriptors are *electronic
reaction energy proxies* and are named as such.

### Aggregators

`mean`, `family_balanced_mean`, `facet_balanced_mean`, `median`, `spread`,
`min`, `max`, `softmin` — each declared per base feature.

A **balanced mean** averages within each family (or facet) first and then
across them, so a family that happens to have generated many more hypotheses
cannot dominate a composition's value by sheer row count.

`softmin` is a Boltzmann-weighted mean at a fixed 300 K, used **only** where
the values combined are alternative realizations of the same reaction or the
same reference at one composition. `spread` requires at least two samples.

---

## Recipe-physics operators

**Scalars.** Temperature and `1/T`; Arrhenius mobility probes
`exp(-Ea / k_B T)` at fixed `Ea ∈ {0.10, 0.25, 0.50, 1.00} eV`; current
density and its log; voltage, |voltage|, drift, |drift|, excursion; time,
log time, |Q|, log |Q|; bath fraction, total metal, acidity. Logs only where
the argument is strictly positive. Nothing is imputed.

The Arrhenius barriers are **hypothesis probes, not fitted activation
energies.**

**Composites**, per barrier: `mobility_dose_proxy = t · M`,
`charge_weighted_mobility_proxy = |Q| · M`,
`mobility_to_arrival_proxy = M / j`, `burial_to_mobility_proxy = j / M`.
Plus `electrical_throughput_proxy = j · t`,
`charge_voltage_throughput_proxy = |Q| · |U|`,
`power_density_proxy = j · |U|`. The names are literal descriptions of the
arithmetic, not claims of mechanism.

**Interactions.** `A_k(r) · g(r)` — for multiplication-safe curves only
(see above) — with `g` restricted per atomistic group
(`GROUP_INTERACTION_SCALARS`) — packing and reconstruction meet mobility,
burial, charge and time; metastability meets mobility and trapping; surface
groups meet mobility, current and charge; HER proxies meet mobility, current
and time. `|U|` appears **only** for the purely geometric adsorbate group,
so no applied potential ever multiplies an OC25 energy.

Interactions use a **reduced kernel subset** — the uniform control, the full
bath-centred width ladder, and the two extreme incorporation hypotheses at
sigma = 0.10. Testing an interaction under all 21 composition hypotheses
would multiply the search burden without adding physics.

**Bounded transforms.**

* *Thermoneutral closeness*, applied per reaction pair before aggregation:
  `exp(-|E| / tau)` for `tau ∈ {0.25, 0.50, 1.00} eV`. This is closeness to a
  thermoneutral **electronic reaction energy**. It is not `delta_G_H`, not a
  free-energy volcano, and no potential enters it.
* *Thermodynamic accessibility*: `exp(-max(0, E) / (k_B T_dep))`, applied
  **only** to excesses above a same-composition reference (distortion
  penalty, melt-quench excess), where a Boltzmann reading is defensible.
  Absolute energies are never Boltzmann-transformed.
* *Sign alias*: `omat_negative_mixing_energy` exists so "more stable = larger"
  is available literally. It is an exact negation and carries no new
  information; the manifest's proportional-group QC records that.

**Joint scores** exist only where both factors have a named physical role,
each with its own formula and rationale in the registry: accessibility ×
Volmer closeness, segregation accessibility × Volmer closeness, mobility dose
× surface rumpling, burial × melt-quench excess, mobility × surface Mo
enrichment. **There are no generic pairwise products anywhere.**

---

## Deduplication and QC

Exact duplicate columns collapse to one canonical descriptor, with the
dropped names recorded as `aliases` in the registry. Constant, all-null and
per-descriptor missing fractions are recorded.

Columns that are exact nonzero **scalar multiples** of one another —
**including sign reversals**, since the normalization divides by each
column's first finite nonzero value, so `x` and `-2x` group together — are
recorded as `proportional_groups` but **retained**; removing one would be a
selection decision. A sign flip carries the same information and is the same
statistical test, so each group is **one information-equivalent test
family**, and the evaluation stage should count it once when accounting for
multiplicity.

Nothing is removed on the basis of variance magnitude, and nothing whatsoever
on the basis of any relation to an outcome.

---

## Multiplicity is a debt, not a feature

The factory emits thousands of descriptors on 185 experiments. That is
deliberate — the physics grammar is broad on purpose — but it means **the
number of ways to find a spurious correlation is enormous.**

This contract does not discharge that debt. The evaluation stage must, and
must do so explicitly:

* the descriptor count is frozen and recorded here, so the multiple-testing
  burden is known in advance and cannot be renegotiated after the fact;
* the `uniform` kernel family is a built-in negative control — a descriptor
  that survives only there is carrying no composition information;
* recipe-only scalars are controls: an "atomistic" descriptor that does no
  better than `deposition_time_s` has not demonstrated atomistic content;
* proportional groups and exact aliases must be counted once, not many times;
* nothing in this matrix has been shown to work. Nothing here claims it does.

---

## Provisional output

`provisional_due_to_pending_layer_repair` is an **explicit command-line
input**, never inferred from the data. It marks a matrix built on atomistic
inputs that predate the 129-node surface-layer repair. The final run sets it
false; the code is otherwise identical, so rerunning the same command on
repaired inputs yields the frozen matrix.

---

## Limitations

1. **No measured film composition.** The kernel family expresses that
   uncertainty; it does not remove it.
2. **Sparse atomistic support.** Some Stage-F descriptors exist at only a
   few compositions, so narrow kernels can fall below the coverage floor and
   return null. That is honest missingness, not a defect.
3. **Uniform-kernel atomistic descriptors are constant across experiments**
   by construction — the control carries no bath dependence. They are flagged
   as constant in the QC block. For the same reason, an experiment with no
   bath Mo fraction loses its *bath-conditioned* descriptors but keeps its
   uniform negative-control ones; the recorded issue says exactly that.
4. **`|Q|` and `j·t` are proportional** for this dataset (constant electrode
   area). Both are retained; the proportional-group record says so.
5. **Correlation is not causation, and breadth is not evidence.** This
   library makes hypotheses testable. It does not make them true.
