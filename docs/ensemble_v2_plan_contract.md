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
new code for part of its target. That accounting is unchanged; what has
changed is its result. **Every generator multiplicity dimension the
reviewed v2 policy asks for now exists, so that global figure is zero and
the whole deficit sits in `deficit_reachable_with_current_code`.**

Capabilities reachable today by config alone: SQS replicates, melt-quench
replicates, disordered-surface layouts, adsorption parent layouts, oxygen
parent realizations, distortion SQS parents, segregation parent layouts,
stepped layouts, and -- since the interface-multiplicity change described
below -- site-class representatives, explicit-water packings and Volmer
pairs per parent.

### Structural parent/layout replication is implemented

The three STRUCTURAL replication dimensions now exist in the generators:

| capability | how it is reached |
| --- | --- |
| `bulk_distortion_parent_replicates` | `DistortionConfig.parent_sqs_replicate_indices` (optional; absent it resolves to `[parent_sqs_replicate_index]`) lists the SQS parents `_distortion_parents` applies the unchanged frozen modes to |
| `surface_segregation_parent_layouts` | `DisorderedSurfaceConfig.segregation_parent_replicate_indices` (optional; absent it resolves to `[0]`) selects which clean parent layouts feed segregation, and `_generate_disordered` attempts every configured segregation state on each selected parent, keyed by replicate |
| `surface_stepped_layouts` | `SteppedConfig.replicates` (default 1) drives a layout loop, and `build_stepped_candidate` takes an explicit replicate/layout index |

Three consequences are load-bearing:

- **Frozen v1 configs still produce frozen v1 behaviour.** All three new
  fields are additive with v1-preserving defaults, no existing field
  changed meaning, and the ordered distortion anchors are still applied
  once each rather than once per SQS parent. In particular the
  clean-surface replicate count and the segregation parent selection are
  SEPARATE axes: the frozen config already sets
  `disordered_*.replicates: 2` while v1 segregated only parent 0, so
  segregation follows its own `segregation_parent_replicate_indices` list,
  which defaults to `[0]`. Raising `replicates` for clean-surface coverage
  alone therefore cannot change the segregation output.
- **The stepped replicate axis is lateral only.** It reuses the flat-slab
  separation: a replicate-independent profile seed fixes the vertical
  Mo-per-layer profile, a replicate-dependent layout seed varies the
  lateral arrangement, and a colliding layout is deterministically
  re-seeded rather than shipped twice as independent coverage.
- **Segregation validity is unchanged.** Each SELECTED parent layout is
  attempted independently, because a state that no swap pair exists for on
  one layout is not thereby globally impossible; but a realization that
  produces no chemically meaningful swap stays absent and is recorded as
  a `segregation_state_not_realizable` issue. The unchanged clean slab is
  never emitted under a segregation label to reach a count, and
  pure-element compositions therefore acquire no segregation variants.

What this means for the plan: `distortions`, `segregation` and
`stepped_surfaces` no longer report any of their deficit as blocked on
missing generator code. The segregation target stays
`target_projection_basis = upper_bound`, because each attempted
realization still has to pass the per-parent chemical-validity gate --
that is a validity outcome, not a missing capability.

### Interface-state multiplicity is implemented

The three INTERFACE multiplicity dimensions now exist in the generators
too, which was the last missing layer:

| capability | how it is reached |
| --- | --- |
| `surface_site_class_representatives` | `AdsorptionSiteConfig.representatives_per_site_class` (default 1) with `representative_min_separation_A` (default 1.0 Å) drives `sites.select_class_representatives`: representative 0 is the v1 candidate, further ones are taken greedily in the same rank order only when they clear the in-plane periodic minimum-image floor |
| `surface_explicit_water_seeds` | `ExplicitWaterConfig.packings_per_parent_state` (default 1) drives the packing loop, with `water.packing_seed` deriving packing 0 as the unchanged v1 seed and every further packing by SHA256 from the same parent/state identity |
| `surface_volmer_pairs_per_parent` | `VolmerConfig.pairs_per_parent` and `ExplicitWaterConfig.volmer_pairs_per_parent` (both default 1) drive `adsorbates.select_volmer_pairs_with_geometry`, which pins pair 0 to the pair the canonical `representative_index == 0` subcatalog selects, then appends further pairs from the full catalog in plain ranking order -- no diversity re-ranking -- each through the unchanged v1 geometry gate; `select_volmer_pair_with_geometry` remains as the single-pair API |

Four consequences are load-bearing:

- **Frozen v1 configs still produce frozen v1 behaviour.** All five new
  fields are additive with v1-preserving defaults, no existing field
  changed meaning, and index 0 of every axis reproduces the v1 site, pair,
  seed, structure ID, subtype and hypothesis key exactly. This holds even
  when a *non-frozen* config enriches the catalog: expanding
  `representatives_per_site_class` adds Volmer hypotheses and never
  redefines the existing one, because pair 0 is resolved on the
  representative-0 subcatalog.
- **The axes stay separate.** Site-class representatives, Volmer pairs and
  water packings multiply nothing but themselves; the dry and solvated
  Volmer stages take their pair counts from separate fields; and a
  hypothesis records each index in its own provenance field rather than in
  one combined counter. `solvated_clean` is not a reaction endpoint and
  carries the packing axis alone.
- **Pair integrity is unchanged and now applies per realization.** Within
  one (pair, packing) the initial and final endpoints come from one solvent
  build and one designated reactive molecule, so their spectator water is
  byte-identical by construction; `_assert_pair_integrity` and the
  permanent PR4 reaction-pair audit still check it.
- **Production rebuilds the realization the hypothesis names.** The pair's
  site identities and the packing index are frozen into the materialization
  recipe, so a `pair_index=1` hypothesis is not silently re-materialized as
  pair 0 and a `packing_index=2` hypothesis is not collapsed onto the v1
  seed. Two packings, or two pairs, are two materialization nodes.

What this means for the plan: `adsorbates`, `explicit_water` and
`volmer_endpoints` no longer report any of their deficit as blocked on
missing generator code, so **no category does**.

**Capability is not a guarantee of realization.** These targets stay upper
bounds, and the honest failure modes are unchanged: a local site class may
physically offer only one distinct representative, a parent may offer only
one geometrically valid Volmer pair, and a requested packing may fail to
place without overlaps under the unchanged solvent policy. In each case
fewer structures are emitted and the shortfall is recorded as a generation
issue -- nothing is fabricated to reach a count.

No `production_v2` structures have been materialized: the generators can
now express every dimension the policy asks for, but nothing here generates
a structure, runs UMA, or creates a campaign, and `production_v1` is
untouched. **The next step is materialization/estimation of a
production_v2 campaign, not another capability-design change.**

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
  never presented as, equilibrated electrolyte structures. The packing
  target is an upper bound (`target_projection_basis = upper_bound`): a
  packing that cannot be placed without overlaps is recorded as a failure
  rather than shipped.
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
