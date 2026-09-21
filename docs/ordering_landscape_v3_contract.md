# PRESAGE v3 -- Surface Chemical-Ordering Landscape Contract

This document explains the scientific and structural logic of the third
PRESAGE campaign: a comprehensive interrogation of Ni-Mo surface chemical
ordering, its thermal accessibility, its coupling to HER (dry Volmer)
energetics, and whether HER-relevant environments change which Ni/Mo
arrangements are preferred. The machine-readable companion is the plan
written by `presage ordering build`; the scientific choices live in
`configs/ordering_landscape_v3.yaml`.

**This phase plans. It runs no UMA calculation, submits no Slurm job, and
implements no launcher.** production_v2 and every v1/v2 scientific output
are frozen and are only ever read (plan tables, never result energies).

> **Scientific provenance, stated plainly.** v3's *emphasis* — which arms
> exist and which descriptors are predeclared — was informed by
> **retrospective analysis of the historical CatBot outcomes**. That is
> hypothesis GENERATION, not validation. Fitting or selecting v3 descriptors
> against those same historical outcomes would be **exploratory only**;
> **prospective LOOM experiments are required** before any v3 descriptor may
> be called validated. The planner, the execution layer and descriptor
> generation remain structurally unable to read any outcome file. All six
> statements are machine-readable in the config's `scientific_provenance`
> block, copied into the plan manifest, and re-checked by the v3 audit.

> **Anti-leakage is enforced in code, not asserted in prose.** The planner
> reads every input through an `InputLedger` that refuses any path
> containing a forbidden fragment (`outcomes`, `descriptor_associations`,
> `evaluation_v1`, `posthoc`, `/results/`, ...) and records the SHA256 of
> every file it did read. The written manifest carries
> `experiment_outcomes_read=false`, `her_performance_labels_used=false`,
> `targets_optimized_against_performance=false`,
> `new_uma_results_read_during_planning=false`, `v2_results_read=false`,
> and the v3 audit fails if any of them is not literally `false` or if any
> recorded input matches a forbidden fragment.

---

## 1. What v3 inherits, and why that matters

v3 does not redefine a single protocol. Checkpoint, tasks, every `fmax` and
`max_steps`, the production-lattice policy, the NEB protocol, the resource
classes and the work-unit model are loaded from
`configs/production_campaign_v2.yaml`; slab geometry, constraints, the site
catalog, Volmer, oxygen and explicit-water machinery from
`configs/surface_ensemble_v2.yaml`; elemental lattice constants and SQS
settings from `configs/bulk_ensemble_v2.yaml`.

This is what makes **identity-level reuse** possible. A `WorkflowNodeSpec`
node ID hashes hypothesis key, stage, node kind, workflow kind, sorted
upstream node IDs, workflow parameters, checkpoint, task and materialization
recipe. A v3 node reuses a v2 calculation **if and only if its node ID is
byte-identical to a node ID in the frozen v2 plan**. Nothing weaker counts.
A v3 node whose hypothesis *key* matches a v2 key but whose ID does not is
recorded as `similar_not_identical`, warned about, and planned as new work.
(The current plan has four such nodes: v2's second explicit-water packing
also carried solvated Volmer endpoints, v3's carries only `solvated_clean`,
so the joint materialization recipe differs and the group is not the same
calculation.)

Parents are built with the same frozen PR4 builders v2 used and keyed
through the same frozen `presage.campaign.keys` code from synthetic
PR4-shaped rows, so a v3 parent at a composition v2 already covered
reproduces v2's root recipe **and** v2's preview structure ID exactly.

## 1b. The mechanistic chain this campaign interrogates

```
recipe conditions (j, T, Q)
  -> adatom mobility vs burial          (barrier-derived, section 7b)
  -> metastability and chemical ordering (sections 1c, 3, 4)
  -> clean and operating-state surface structure (sections 5, 6)
  -> Volmer geometry and energetics      (sections 5, 8b)
  -> activity / durability hypotheses    (PROSPECTIVE test required)
```

Each arrow is a planned, same-task, same-composition comparison. The last
arrow is the one v3 cannot close on its own: it needs new experiments.

## 1c. Dense OMat metastability / distortion arm

The historical high-current degradation analysis implicated an OMat
distortion penalty coupled to burial-to-mobility, so the dense v3
composition support needs explicit metastability coverage.

**Nothing new is invented.** The four modes are the complete frozen v2
grammar (`volume_compressed`, `volume_expanded`, `rattled`,
`strained_rattled`) and every amplitude — the 0.94/1.06 total-volume scales,
the rattle sigmas, the symmetric strain tensor — is read at plan time from
the inherited `configs/bulk_ensemble_v2.yaml`. Three SQS parent
realizations per composition matches the v2 philosophy, so the penalty and
recoverability descriptors carry layout spread rather than a single number.

The distortion is applied to the **generated (unrelaxed)** SQS parent,
exactly as the v2 stage does; applying it to a relaxed cell would make the
penalty a different quantity. Each distorted cell gets an OMat single point
and an OMat relaxation, and the crystalline relaxed parent is retained as
the same-composition reference, so extraction can form

```
E_distortion_penalty = (E_distorted_relaxed - E_crystalline_relaxed) / N
E_recoverability     = (E_distorted_SP      - E_distorted_relaxed)   / N
```

On a composition v2 **already** distorted, the nodes are emitted at their
exact v2 identity and are therefore reused: identical old distortion work is
never recomputed, while the arm still covers the whole dense grid uniformly.
On a **new** composition the distorted cell does not exist yet, so it is
materialized from its parent's SQS materialization by a
`bulk_distort_materialize` node carrying the frozen mode and amplitude.

## 2. Core and cross-facet grid

| tier | facet | x_Mo | layouts |
| --- | --- | --- | --- |
| core | fcc(111) | 0.05, 0.075, ..., 0.50 (step 0.025), 0.55, 0.60, 0.70, 0.80 | 4 |
| core | bcc(110) | 0.20, 0.225, ..., 0.50 (step 0.025), 0.55, 0.60, 0.70, 0.80 | 4 |
| cross-facet | fcc(100), fcc(110), bcc(100), stepped fcc(211) | 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80 | 2 |
| ordered anchor | Ni3Mo(101), Ni3Mo(111), Ni4Mo(001), Ni4Mo(110), termination 0 | -- | 1 |

Slabs are 4x4x5 (80 metal atoms; every 0.025 step is exactly two atoms),
stepped slabs 3x4x5 (60 atoms). Layouts are independent lateral
substitutional arrangements sharing one vertical Mo-per-layer profile,
exactly as in v2; a layout that collides with an earlier one is re-seeded
up to `MAX_LAYOUT_ATTEMPTS` and a shortfall is **recorded, never padded**.
Pure endpoints are excluded by config validation: they have no
substitutional ordering freedom.

Compositions absent from the frozen PR3 ensemble get their own SQS cells
(`bulk_sqs_materialize`, six replicates to match v2's lattice-parameter
policy), OMat single point + relaxation, an OC25 bulk-reference proxy, and
a `production_lattice_resolve` node. Compositions v2 already had reuse the
v2 bulk chain by identity.

## 3. Single-swap chemical-ordering landscape

A swap exchanges the species of one Ni and one Mo atom in the mobile part
of the slab. No atom moves, so indices and layer membership stay valid;
composition is preserved by construction; the frozen substrate is never
touched. Layer roles are counted over mobile layers from the surface:
`top`, `second`, `deeper` (every mobile layer below the second).

| class | swap | interpretation |
| --- | --- | --- |
| A | top Ni <-> second Mo | Mo enrichment of the top from the second layer |
| B | top Ni <-> deeper Mo | Mo enrichment of the top from deeper |
| C | top Mo <-> second Ni | Mo depletion of the top into the second layer |
| D | top Mo <-> deeper Ni | Mo depletion of the top into deeper layers |
| E | second Ni <-> deeper Mo | subsurface enrichment |
| F | second Mo <-> deeper Ni | subsurface depletion |
| G | top Ni <-> top Mo | lateral top-layer reordering (layer composition kept) |
| H | second Ni <-> second Mo | lateral second-layer reordering (layer composition kept) |

**Representative selection is energy-blind.** Every valid event of a class
carries a structural signature: Mo coordination of the Ni site, Mo
coordination of the Mo site (within 1.2x the shortest metal-metal
distance), and the site separation. Representative 0 is the canonical
event (lowest signature, then lowest indices). Representative 1 maximizes
structural dissimilarity from it and must carry a *different* signature;
a class with no second distinct signature yields one representative and a
recorded omission. Core parents get up to two representatives per class,
cross-facet and ordered anchors one.

A class that cannot be constructed (no Mo in the deeper layer at x_Mo =
0.05, no Mo in an ordered termination's top layer) is **omitted with a
recorded reason, never substituted**.

Every swap hypothesis plans BOTH an OC25 single point on the unrelaxed
swapped structure and a positions-only OC25 relaxation under the
production surface protocol, so a later extraction can form

    dE_imposed          = E_swapped_unrelaxed - E_relaxed_parent
    dE_relaxed          = E_swapped_relaxed   - E_relaxed_parent
    relaxation_recovery = dE_imposed - dE_relaxed

as same-task, same-composition, same-cell differences. The recipe records
atom indices and required species; production materialization must fail
closed if the relaxed parent does not carry those species at those indices.

## 4. Controlled double swaps

At x_Mo in {0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80} on both core facets
(bcc(110) lacks 0.10 -- a visible omission) and layouts 0-1, a compact
grammar composes two individually planned singles:

| grammar | construction |
| --- | --- |
| `same_class_nearby` | class A (or C) representative 0 + the disjoint same-class event whose sites lie closest |
| `same_class_separated` | ... + the disjoint same-class event whose sites lie farthest |
| `mixed_vertical_lateral` | class A (or C) representative 0 + a disjoint class-G event (its representative 0 when disjoint) |

Partners that are not class representatives are planned as extra
component singles, so `dE_coop = dE_12 - (dE_1 + dE_2)` is always
computable. Everything is chosen structurally before any energy exists.

## 5. Dry HER / Volmer on ordering states

For every core parent, four states are preselected by a configured
structural preference order (Mo-enriching top: A then B; Mo-depleting top:
C then D; top lateral: G; subsurface lateral: H), plus the unperturbed
parent as the matched control. Each state receives up to two distinct dry
Volmer pairs from the unchanged PR4 site catalog and pair selector. The
plan records, per pair, the matched parent-control pair group so that

    ddE_Volmer = dE_Volmer(ordered state) - dE_Volmer(parent)

is a declared correspondence, not a later guess.

## 6. Environment-conditioned ordering

On the balanced subset (x_Mo in {0.10, ..., 0.80}, both core facets,
layouts 0-1), for the parent, the Mo-enriched and the Mo-depleted state:
clean (already planned), low and high O coverage (0.0625 / 0.25 ML, sites
chosen deterministically at materialization on the relaxed state),
explicit-water precursors with **two** deterministic independent packings,
and a smaller solvated Volmer set (one pair, packing 0). The recipe for an
environment state on an ordered state names its parent-control counterpart
under the same environment, so

    ddE_seg^O = dE_seg(O-covered) - dE_seg(clean)

is formed only between same-environment references. Explicit water remains
a **precursor** configuration: unequilibrated, no ions, no field, no
electrolyte free energy is claimed.

## 7. Vacancy-mediated migration kinetics

A NEB between two species-swapped structures would require an atom to
change identity along the path; PRESAGE does not plan that. The event is
the elementary step of vacancy-mediated exchange: endpoint A is the parent
with one atom removed; endpoint B is the **same atom list** with one
neighbouring atom of the migrating species moved into the vacancy. Both
share composition, cell, atom ordering, atom identities and the fixed
index set by construction, which is exactly the run-time NEB gate.

The vacancy species is the *opposite* of the migrating species, so the hop
changes local chemical ordering. Two mechanisms (top-layer lateral hop;
second-to-top hop), both migrating species, x_Mo in {0.10, ..., 0.80},
both core facets, layout 0: 52 committed NEBs, capped at 64. Endpoints are
`surface_derived_relax` nodes with `migration_initial`/`migration_final`
roles; the Stage-G NEB uses the inherited NEB protocol under a distinct
`path_family = vacancy_mediated_migration`.

## 7b. Oxygen-conditioned migration, and barrier-derived mobility

The remaining NEB budget (52 clean + 12 = the 64 hard cap) buys matched
**oxygen-conditioned** counterparts of already-planned clean migration
events. Each is paired to a clean event with the **identical atomic
migration identity** — same parent, same vacancy atom, same migrating atom,
same mechanism — so the quantity is a difference of two barriers:

```
dE_barrier_O = E_barrier(O-covered) - E_barrier(clean)
```

The oxygen layer is placed once, on the relaxed parent, **before** the
vacancy, excluding sites that coordinate the vacancy or the migrating atom,
and the identical placement is carried into both endpoints — so the only
thing that differs between them remains the single migrating atom. Selection
is a deterministic balanced round robin over (facet x mechanism x species)
cells with the composition rotated by cell index; 12 events over 8 cells
cannot balance all three binary axes, so mechanism is placed outermost and
absorbs the residual (facet 6/6, species 6/6, mechanism 8/4). Every
candidate the budget cannot fit is recorded as an omission. **Explicit-water
NEBs are deliberately refused in this revision**: solvent rearrangement along
the path would confound the migration coordinate.

Because v3 now has *calculated* barriers, the contract predeclares mobility
proxies built from them rather than from the historical fixed hypothesis
barriers (0.25 eV, 0.5 eV, 1 eV):

```
M(T) = exp(-E_barrier / (k_B T))
```

with **no fitted prefactor**, no attempt frequency and no entropy. It is a
dimensionless mobility/rate **proxy**, explicitly not a complete kinetic
rate. Aggregations are robust (median, minimum, spread, rate-limiting
barrier) over the planned migration axes only — facet, species, mechanism,
composition. Three process couplings are declared once each, never as a
Cartesian product with the recipe grammar: `j / M(T)` (burial-to-mobility),
`t * M(T)` (mobility opportunity), and `|Q| * M(T)` (charge/dose-coupled
mobility). The recipe scalars carry no UMA task, so no cross-task arithmetic
occurs.

## 8b. Matched HER-state local geometry

Every applicable dry and solvated HER endpoint gets explicit geometry
readouts: H and O nearest-Ni / nearest-Mo / nearest-metal distances, H and O
heights above the top metal plane, the Volmer O-H distance, local Ni-Mo and
Mo-Mo spacings and metal count in the active-site neighbourhood, top-layer
areal density, top-layer rumpling (std and peak-to-peak), and active-site
metal displacement against the matched parent geometry.

These are **geometry only**: no energy enters, so no adsorption energy and no
CHE quantity is invented, and no unlike stoichiometries are pooled. Two
matched deltas are declared: `final - initial` **within one reaction pair**
(which shares parent, cell, substrate ordering and, when solvated, spectator
water and packing index, so stoichiometry is identical by construction), and
`ordered state - matched parent control` at the same endpoint role, pair
index and environment. Mostly extraction, not new calculations.

## 8c. Environment-conditioned ordering energies and landscape statistics

Within each environment (clean, low/high O, each water packing, HER states):

```
dE_order^env  = E_ordered^env - E_parent^env
ddE_order^env = dE_order^env  - dE_order^clean
```

defined **only** when composition, cell, UMA task, environmental
stoichiometry and — for solvated states — water packing index all match. An
unmatched pair is left undefined, never approximated; unmatched water
packings and unmatched adsorbate stoichiometries are never compared, and no
cross-task OMat/OC25 arithmetic is ever performed. On top of those, the
contract predeclares per-environment dispersion (std, MAD, IQR, range,
extrema), the **change** in each dispersion measure relative to clean, the
**count and fraction of ordering states whose energetic preference reverses**
between clean and the environment, and the sampled accessibility metrics
(`N_eff`, weighted expectation) computed separately for each environment.

## 8. Predeclared descriptor contract

`presage.ordering.contract` declares 98 descriptors across 15 families,
before any result exists: ordering-energy distributions (mean, median, std, MAD, IQR,
quantiles, min/max/range, favorable/unfavorable fractions), depth-resolved
per-class costs, lateral vs vertical dispersion, unrelaxed-vs-relaxed
recovery, within- vs between-layout variance, double-swap cooperativity,
ordering-induced dry Volmer shifts, O- and water-conditioned ordering
shifts, solvated-vs-dry Volmer shifts, vacancy-migration barriers, and
**sampled thermal-accessibility proxies**

    p_i(T) = exp(-(E_i - E_min) / k_B T) / Z     over the SAMPLED states

including thermally weighted top-layer Mo enrichment, depth profile,
`N_eff = exp(-sum p_i log p_i)` and the ordering-energy expectation. These
are sampled accessibility proxies, not equilibrium probabilities, and the
contract declares `v3_equilibrium_ordering_probability` as
`undefined_without_reference`. No descriptor differences OMat and OC25
energies; `validate_descriptor_contract` rejects any that tried.

Added by this revision: `omat_metastability` (penalty, recoverability and
their mode/layout aggregates), `barrier_derived_mobility`,
`her_state_local_geometry`, and `environment_conditioned_ordering_landscape`.
Every descriptor is single-task by construction — OMat-only for the bulk
metastability arm, OC25-only for everything else — and
`validate_descriptor_contract` rejects any that spanned both.

## 9. Hard caps

`caps.max_total_gpu_nodes = 15000`, `caps.max_neb_nodes = 64` (plus optional
hypothesis and relaxation caps). The planner **refuses** and writes nothing
when a cap is exceeded. It never truncates to fit.

## 10. One-shot execution preparation

Nothing is submitted in this phase. The DAG is designed so a later launcher
can submit stage bundles with `afterany` rather than one global `afterok`
chain: every node lists exactly its own prerequisites, unrelated branches
continue when one calculation fails, and a downstream node can mark itself
BLOCKED when its own prerequisite failed. `node_provenance.csv` marks every
reused v2 node so a launcher can skip completed work and verify it against
the v2 result tree at run time -- the planner itself never reads that tree.

## 10b. Execution boundary -- the v3 execution layer

The frozen v3 plan is executed by a **v3-specific execution layer** under
`presage.ordering`, not by the production_v1/v2 runner. The plan itself is
unchanged by any of it: partition, walltime, bundle size, results root,
scratch path, Slurm job IDs and reuse paths are execution policy and reach
no node ID, no `CalculationSpec` and no recipe.

**Do not point `presage campaign slurm-render` / `materialize-stage` /
`run-bundle` at a v3 plan.** They are the production_v1/v2 runner: their
materializer has no handler for v3's recipe kinds, their NEB dispatch
resolves endpoint roles by parsing `/volmer:` out of a hypothesis key
(which matches nothing in v3), and their submission plan labels Stage G
"OPTIONAL, TERMINAL", which would misrepresent 64 mandatory v3 NEBs as
skippable. Use the v3 commands below.

| module | what it adds |
| --- | --- |
| `presage.ordering.materialize` | the six v3 recipe kinds (`sqs_cell`, `bulk_distortion`, `ordering_swap`, `ordering_double_swap`, `vacancy_migration_pair`, `oxygen_conditioned_migration_pair`); every frozen v1/v2 kind is DELEGATED to `presage.campaign.produce` unchanged |
| `presage.ordering.execution` | the worker: v3 dispatch, endpoint-role resolution from frozen node metadata, upstream-failure semantics, a CPU-only pool that refuses to load UMA |
| `presage.ordering.runtime_reuse` | exact-identity reuse of frozen production_v2 RESULTS, verified node by node and linked read-only |
| `presage.ordering.extract` | the v3 descriptor extractor: all 105 computable declarations, with `descriptor_contract_v3.json`'s `matching_policy` applied mechanically |
| `presage.ordering.slurm` | full-DAG wave submission with `afterany`, Stage G included, plus the terminal audit job |
| `presage.ordering.execution_audit` | the report. Describes; repairs nothing |

Everything else -- loading the UMA checkpoint once per worker process,
relaxations, single points, NEB bands and their compatibility gate, result
serialization, the preemption trap and explicit requeue, structure IO and
telemetry -- is `presage.campaign`'s, reused unchanged.

Five execution rules are load-bearing.

- **Endpoint roles come from frozen node metadata.** A v3 NEB resolves its
  two endpoints from `reaction_role`, `reaction_pair_id` and the declared
  `path_family`, requiring exactly one `migration_initial` and one
  `migration_final` of its OWN pair. A duplicate role, a missing role, an
  upstream from another pair, or endpoints that disagree in composition,
  cell, atom ordering, fixed-atom set or environmental stoichiometry is a
  BLOCKED node with a reason. `run_neb_node`'s `check_endpoints` remains
  the final physical gate.
- **Stage G is mandatory.** All 64 migration NEBs are ordinary nodes of
  their own DAG wave, and the final audit waits for them.
- **Waves chain with `afterany`, never `afterok`.** A wave starts even when
  part of the wave before it failed; each node then decides for itself
  whether its own prerequisites permit execution and records `blocked` (or
  `waiting`) with a precise reason. Two declared aggregate exceptions: a
  `production_lattice_resolve` node may resolve from its configured
  minimum number of successful SQS replicates, and a `descriptor_extract`
  node runs over whatever its source domain produced, turning a failed
  member into an `unavailable` row rather than skipping the group.
- **The final audit always runs and never repairs.** It is submitted with
  `afterany` on the last scheduled wave, writes `execution_report.json` /
  `.md`, and only then may exit nonzero. Repair and retry are a separate
  human decision taken after reading it.
- **The descriptor product is part of "complete".** The seven frozen
  descriptor groups are MANDATORY execution outputs, so the audit raises an
  ERROR — and the campaign is not complete — when aggregation throws, when
  no group artifact exists at all although the plan declares
  `descriptor_extract` nodes, when a declared group produced no artifact,
  or when a group artifact failed its integrity checks and was refused.
  This is about the group ARTIFACTS, never about the science in them: a row
  whose status is `computed`, `unavailable` or `refused` is a legitimate
  result and never makes the campaign incomplete.

Three extraction rules follow from the frozen contract rather than from
convenience.

- **Mobility aggregates keep the planned migration axes.** Median, minimum,
  decade spread and rate-limiting barrier pool ONLY within one
  `(facet, x_Mo, migrating species, mechanism, environment, direction)`
  group. A Ni hop is never averaged with a Mo hop and a `surface_lateral`
  hop is never averaged with a `subsurface_to_surface` one. A clean vs
  oxygen-conditioned comparison additionally verifies the full atomic
  event identity -- same parent, same migrating atom index, same vacancy
  index -- rather than trusting the recorded counterpart key.
- **The transferring hydrogen is an atom identity, not a distance, and
  only a reaction endpoint has one.** The frozen joint Volmer construction
  appends the reactive triad last, in the order (reactive O,
  hydroxyl/non-transferring H, transferring H), and
  `presage.ordering.materialize` records those atom indices in the
  materialization diagnostics. The extractor reads that record and carries
  the SAME atom through both members of a pair. Relaxation is never
  allowed to change which hydrogen is deemed to transfer. The record is
  ROLE-GATED: only `volmer_initial`, `volmer_final`,
  `solvated_volmer_initial` and `solvated_volmer_final` can carry a triad.
  A `solvated_clean` state ends in an ordinary spectator water, whose
  atoms are also (O, H, H); it is explicitly recorded as having no triad,
  and its active site falls back to the clean-state ordering locus rather
  than to that bystander molecule.
- **Descriptor output cannot depend on Slurm bundling.** Several Stage-F
  nodes share an execution wave, and whether they also share an array task
  is `bundle_size` — execution policy. Each node therefore writes an
  IMMUTABLE artifact under `descriptors_v3/groups/<slug>/` and never reads
  or rewrites another group's bytes. One deterministic aggregation, run by
  the terminal execution audit (or by a full manual extraction), merges
  the group artifacts in stable group order into the canonical
  `descriptors.csv` / `.parquet` / `extraction_issues.csv` /
  `extraction_manifest.json`, via temp-file + `os.replace`. A group counts
  as PRESENT only if its whole artifact is coherent: the manifest exists
  and parses, it names THIS group and no other, its plan manifest hash and
  descriptor contract version match, all three data files exist, each
  one's SHA256 still equals the hash the manifest recorded at write time,
  and every row in the table carries exactly this group. Anything short of
  that is REFUSED — named in `groups_refused`, never half-merged and never
  counted as present, because a canonical table that is quietly missing a
  group's rows is indistinguishable from one where that group had nothing
  to say. The aggregate manifest records which of the seven groups were
  present, missing or refused, and the per-group hashes it verified.

**Runtime reuse of production_v2 is READ-ONLY and exact.** The v2 results
root is named on the command line, never in the plan. For each of the
1,037 candidates the plan listed by node-ID equality, reuse requires that
the v2 result on disk records that same `node_id`, has state `success`,
and still has every structure it claims to have produced; anything weaker
is refused, recorded in `runtime_reuse_manifest.json`, and recomputed
locally. Reuse is materialized as a read-only symlink into the v3 results
root, so nothing ever writes to the production_v2 tree.

**Path overlap is refused before anything is written.** Resolved paths are
compared first: if `--results-root`, `--output` or the report root IS the
v2 results root or lies inside it, the launch refuses outright — on a dry
run too, because a render writes scripts and bundle manifests. A v2 root
that merely shares a scratch parent with the v3 roots is fine.

**A campaign is never submitted twice.** `submission_manifest.json` is
written atomically BEFORE the first `sbatch` with `state: submitting`, and
rewritten after every successful submission, so a launcher that dies
mid-flight still leaves every job ID it obtained on disk. Any manifest
recording a real submission attempt — complete, partial, or still
submitting — refuses a second launch into that output root, matching plan
and profile hashes included. There is no resume command yet and no flag
overrides this: read the recorded job IDs, cancel them with
`scancel`/`sacct` if the campaign is to be restarted, and move the
manifest aside deliberately. A dry run writes no submission manifest, so
it never blocks a later launch.

**Acquisition is atomic.** The submission manifest is the DURABLE guard,
but it only exists from just before the first `sbatch`; between "no
manifest yet" and "manifest written" two launchers could each look, each
see nothing, and each submit the whole campaign. For `--submit`, launch
therefore takes an exclusive `.launch_claim.json` in the output root with
`O_CREAT | O_EXCL` BEFORE any mutable preparation, recording a random
`claim_id`, purpose, state, hostname, pid, timestamp, plan manifest hash
and profile hash. The loser of the race submits nothing and never touches
the winner's claim. The claim is released only once
`submission_manifest.json` is safely on disk (the durable guard has taken
over) or journaling never started (nothing is in flight). A launcher that
DIES before the manifest leaves a stale claim behind, deliberately:
PRESAGE never deletes it and never guesses that the dead attempt
submitted nothing. Blocking the next launch until a human has checked
`squeue` is the safe failure. Dry runs take no claim.

**The claim is written only after READ-ONLY validation.** Taking the claim
creates the output root and writes a file into it, so every gate that
could reject that very location must already have passed, and must have
passed by reading only. `launch` therefore runs, in order and before the
claim exists: the frozen-plan audit and output-hash check; the descriptor
and recipe-bridge contract checks; the profile completeness and
resource-class checks; `assert_safe_output_root` on the output and results
roots; the prior-submission guard; and then, by pure path resolution, the
production_v2 containment gate over `results_root`, `output_root` AND
`report_root`. Only then may `acquire_launch_claim` create anything. This
is what stops an operator who points `--output` inside the frozen v2 tree
from getting a claim file written INTO production_v2 before PRESAGE
notices the path is forbidden — a transient write that a before/after
snapshot would miss, because an ordinary caught refusal releases the claim
on its way out.

**An ACTIVE claim freezes the output root too.** The submission manifest
covers the directory from the first `sbatch` onwards, but a real launch
prepares reuse and renders every script and bundle manifest before that.
During that window another process running `slurm-render`, or `launch
--no-submit`, would see no manifest and rewrite the very files the live
launcher is about to submit. So `render()` also refuses whenever a claim
is held, unless the caller presents that claim's exact `claim_id`.
`acquire_launch_claim` generates that id, stores it in the claim file and
returns it to `launch`, which passes it inward to its OWN `render` call
alone. It is an ownership capability, never a CLI flag and never a bypass:
standalone `slurm-render` owns no real-launch claim and therefore refuses,
`launch --no-submit` takes no claim and therefore refuses, and a wrong or
absent id refuses before a single file is touched.

**Once submitted, the output directory is IMMUTABLE.** Queued array tasks
read their bundle manifests from disk when they start, which can be hours
after submission, so rewriting `bundles_*.json`, the `.sbatch` scripts,
`render_summary.json` or `submission_plan.txt` would change the workload
of jobs that are already in the queue. `render()` itself refuses when the
output root records a real submission, or while another launch holds its
claim — which covers `launch --submit`, `launch --no-submit` and the
standalone `presage ordering slurm-render` alike. Render into a different `--output`, or cancel the recorded jobs and
move the campaign aside deliberately. A previous DRY RUN writes no
submission manifest and so freezes nothing.

**There is exactly one submission route.** `submission_plan.txt` describes
the wave/dependency plan and what `launch --submit` will submit; it is an
inspection and runbook artifact and emits no runnable `sbatch`. A
copy-pastable shell equivalent would bypass the launch claim, the
submission journal and the duplicate guard all at once, so it is not
offered. Real submission goes through `presage ordering launch --submit`.

**`presage ordering run-bundle` has no `--force`.** A verified reuse is a
read-only symlink `<v3 results>/nodes/<id> -> <production_v2
results>/nodes/<id>`, so recomputing an already-successful reused node
would write THROUGH the symlink into the frozen v2 tree. v3 execution
workers therefore always run with `force=False` and skip nodes that
already succeeded. A future explicit repair workflow would first have to
detach such a node into a local v3 directory; until it exists, refusing to
recompute is the only safe rule. The generic production_v1/v2 runner's own
force semantics are unchanged.

### Running it

**ONE command submits the campaign.** `presage ordering launch --submit`
performs, in this order: the frozen-plan audit; profile and safe-root
validation; exact-identity production_v2 reuse preparation and
verification (when `--v2-results-root` is given); classification of every
node as reused / already complete / scheduled; the full DAG render; the
check that every frozen node is accounted for exactly once; the
pre-submission artifacts; every scheduled wave on `afterany`; the terminal
audit job on `afterany`; and the persistence of every returned job ID.

`prepare-reuse` and `slurm-render` remain as OPTIONAL inspection commands.
Neither is a prerequisite. Launch is idempotent with respect to both: if
reuse was already prepared, it verifies and keeps that state.

Omitting `--v2-results-root` is not an error — those reuse candidates are
simply scheduled as ordinary local work.

`--results-root` defaults to the profile's own `runtime.results_root` on
every command that takes a profile, so the tree a render classifies
against is always the tree its jobs write to.

```bash
# ONE command. --submit is the only thing in this layer that calls sbatch.
presage ordering launch \
  --root .presage_runtime/ordering_landscape_v3/plan \
  --profile configs/slurm_ordering_v3.local.yaml \
  --v2-results-root <frozen production_v2 results> \
  --output .presage_runtime/ordering_landscape_v3/slurm \
  --submit

# later, at any point
presage ordering status
presage ordering execution-audit     # also submitted automatically, last

# OPTIONAL inspection, never required:
presage ordering slurm-render --profile configs/slurm_ordering_v3.local.yaml
presage ordering prepare-reuse --profile ... --v2-results-root ...
```

Profile editing and the login-node checkpoint preflight are environment
setup, done once; they are not part of scientific wave submission.

## 11. Regenerating and auditing the plan

    uv run --frozen presage ordering build --config configs/ordering_landscape_v3.yaml \
        --output .presage_runtime/ordering_landscape_v3/plan --force
    uv run --frozen presage ordering summary --root .presage_runtime/ordering_landscape_v3/plan
    uv run --frozen presage ordering audit   --root .presage_runtime/ordering_landscape_v3/plan

`plan_summary.json` / `plan_summary.md` give exact counts (reused v2
calculations, new OMat cells, new root OC25 relaxations, parents by tier,
single/double swaps, single points, relaxations, Volmer pairs and
endpoints, oxygen, water, solvated Volmer, migration NEBs, descriptor nodes,
CPU/GPU totals, force-evaluation upper bounds by resource class) broken
down by composition, facet, swap class and scientific purpose, together
with every recorded omission.
