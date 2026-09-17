# Ensemble v2 coverage audit and expansion plan: the contract

This document covers `presage ensemble coverage-report` and
`presage ensemble plan-v2`. Both are **planning/audit only**.

## What is frozen

`production_v1` is frozen. That means:

- `configs/bulk_ensemble.yaml`, `configs/surface_ensemble.yaml`,
  `configs/production_campaign.yaml`, `data/ensembles/bulk`,
  `data/ensembles/surface` and `data/campaigns/production_v1` are read-only
  inputs here;
- the extracted descriptor table and the runtime results tree are read-only
  inputs here;
- the descriptor contract is unchanged;
- these commands write **only** into a runtime report directory, and refuse
  to write into `data/campaigns/`, `data/ensembles/` or `data/processed/`.

Neither command generates a structure, loads a UMA checkpoint, or submits a
Slurm job.

## Three denominators, never interchangeable

| count | meaning |
| --- | --- |
| source | the hypothesis exists in a frozen ensemble table |
| production-successful | every production node for it reached `success` |
| descriptor-covered | at least one `status="computed"` descriptor row exists for it |

A hypothesis is summarized by its **worst** branch, most diagnostic first:
`blocked` > `failed` > `not_converged` > `missing` > `waiting` > `success`.
A blocked materialization is the *reason* its relaxation is waiting, so
reporting "blocked" says more than reporting "waiting". The six states
partition the source denominator exactly, in every stratum.

`missing` is reserved for a node with no `node_result.json` at all. An
in-flight or unrecognised recorded state (`planned`, `materialized`,
`running`) becomes `waiting`: recorded, but not yet a usable result. It is
never silently promoted to success.

A Volmer pair is counted as a **pair**, and is complete only when BOTH
endpoints relaxed successfully. A half-pair is not a usable reaction
hypothesis. Converged and non-converged NEBs stay distinct.

## Label blindness is enforced, not declared

Every input table is read through an explicit column projection
(`usecols`), declared in `presage.ensemble.coverage`. An outcome column
added to any input is not merely ignored -- it is never loaded. A guard
(`_assert_label_blind`) refuses any projection naming an outcome-like
column, matched on word tokens so that honest structural columns such as
`facet_label` and `target_x_Mo` are not tripped.

The curated experiment table is never opened. The emitted plan records
`experiment_table_read: false`, `her_performance_labels_used: false`,
`eta_100_used: false`, `experiment_rankings_used: false` and
`targets_optimized_against_performance: false`, and the policy config
refuses to load if any of them is asserted true.

**The plan is a structural coverage policy, not a fitted model.** Every
target count is a statement about how many independent structural
realizations a stratum deserves for the ensemble to be balanced. None of
them is derived from, or optimized against, observed catalyst performance.
That separation is what makes a later evaluation against those outcomes
meaningful rather than circular.

## Targets live in config; capability claims live in code

`configs/ensemble_v2_plan.yaml` holds the scientific target counts, with a
rationale per category, so they are reviewable as data.

Whether a replication dimension is reachable **today** is a fact about the
generators, not a preference. It therefore lives in
`presage.ensemble.v2_plan.GENERATOR_CAPABILITIES`, asserted against named
symbols, and a config file cannot claim a capability the code does not
have. Each stratum reports `target_fully_reachable_with_current_code` and
`requires_new_generator_capability`, plus the concrete gap when there is
one.

Capability is accounted per unit of work, not per stratum. Every stratum
also reports a `current_code_ceiling`: how much of its `v2_target` the
CURRENT generators could actually materialize. Its deficit therefore
splits, exactly and without overlap, into

- `deficit_reachable_with_current_code` -- buildable today, through config
  or existing generator behaviour;
- `deficit_blocked_on_new_generator_capability` -- the remainder that
  genuinely waits on a capability that does not exist yet.

The global `projected_v2_blocked_on_new_generator_capability` is the sum
of those remainders, **not** the total deficit of every stratum that needs
new code for part of its target. A stratum with a mixed target contributes
only its unsupported part: catalytic adsorption asks for
2 parent layouts x 2 representatives per site class, and the parent-layout
factor is reachable today, so for N v1 site classes only 2N of the 3N
deficit is blocked, not 3N.

Capabilities reachable today by config alone: SQS replicates, melt-quench
replicates, disordered-surface layouts, adsorption parent layouts, oxygen
parent realizations. Capabilities that **do not exist yet**:

| capability | why it does not exist yet |
| --- | --- |
| `bulk_distortion_parent_replicates` | `DistortionConfig.parent_sqs_replicate_index` is a single index |
| `surface_segregation_parent_layouts` | segregation variants are built only from `parents[0]` |
| `surface_stepped_layouts` | `SteppedConfig` has no replicate/layout dimension |
| `surface_site_class_representatives` | `build_site_catalog` keeps one best candidate per local chemistry class |
| `surface_explicit_water_seeds` | exactly one solvent seed is derived per parent structure ID |
| `surface_volmer_pairs_per_parent` | `select_volmer_pair_with_geometry` returns a single pair |

## Scientific invariants the policy encodes

- The deposited-film composition support is unchanged (0.00-0.50 in 5 at.%
  steps). Pure Mo (`x_Mo = 1.00`) stays an energy-reference endpoint only;
  the config refuses to list it as a deposited-film candidate.
- A pure-composition slab has no substitutional freedom, so its layout
  target stays at one: a second layout would be an exact duplicate.
- Ni4Mo and Ni3Mo are crystallographically unique anchors and are never
  multiplied into fake independent structures. NiMo (delta) is absent from
  the packaged AFLOW prototype library; PRESAGE refuses to invent
  coordinates, so its target stays 0.
- No new distortion mode is introduced. The modes planned are exactly the
  frozen modes v1 realized.
- Segregation chemical-validity checks are unchanged and stay load-bearing:
  every planned parent layout is put through the same per-parent gate and
  may be rejected, and no unchanged structure is ever emitted under a
  segregation label to reach a count. But a blocked v1 realization is a
  fact about **one parent layout** -- the single relaxed production parent
  offered no suitable Ni/Mo swap pair -- not about the composition/state.
  It is counted as 0 usable and its deficit stands; the stratum keeps the
  reviewed target, because an independent layout at the same
  lattice/composition/state may well admit a valid swap pair. A target is
  zeroed only by an actual scientific or config constraint -- outside the
  frozen composition support, a pure endpoint with no substitutional
  freedom, a phase with no recoverable coordinates -- never by
  extrapolating from one failed parent layout.
- Parent replication is applied only where it is physically meaningful.
  A substitutionally disordered parent surface gets the policy's
  independent-layout factor; a crystallographically unique ordered
  termination and a pure-element slab keep one layout, since a second copy
  would be an exact duplicate. This governs the catalytic adsorption,
  oxygen coverage and Volmer endpoint targets alike.
- Adsorption targets are a **known-site-class planning projection**, not an
  upper bound. They are built from the local site classes the v1 parent
  exposed (`target_projection_basis = v1_known_class_baseline`); an
  independent parent layout that has not been generated yet may expose
  additional valid local site classes, so the eventual count can come out
  above the projection as well as below it. The projection is still a
  single deterministic pre-generation number; only its epistemic status is
  qualified. A symmetry-equivalent duplicate is never fabricated to reach a
  count.
- Explicit-water states remain **precursor** hypotheses under the unchanged
  density / thickness / minimum-distance policy. They are not, and are
  never presented as, equilibrated electrolyte structures.
- Volmer endpoint targets are parent layouts x distinct site-pairs per
  parent x endpoints per pair, with the parent-layout factor taken from the
  catalytic adsorption policy and applied only where parent replication is
  physically meaningful (see above). "Two distinct valid pairs per parent"
  is a `when available` upper bound: generation may yield fewer, and
  same-composition, same-cell, same-fixed-atoms and atom-ordering
  compatibility between the endpoints remain hard gates.
- NEB is proposed separately, with an upper-bound candidate count that
  follows the projected Volmer pair count automatically, and zero
  committed NEBs. An NEB is only meaningful between two relaxed, compatible
  endpoints, and how many projected pairs qualify is not knowable before
  those relaxations have run.

## Determinism

Both commands are pure functions of their inputs. There is deliberately no
wall-clock timestamp anywhere in the output; provenance comes from the
recorded input paths and SHA256 hashes instead. Two runs over identical
inputs produce byte-identical JSON, CSV and Markdown, so two reports diff
down to only the science that changed.
