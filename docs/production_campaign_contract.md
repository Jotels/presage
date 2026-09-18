# PRESAGE Production Campaign Contract (PR5)

This document explains the scientific and structural logic of the first
production UMA campaign: what it calculates, in what order, under which
task, and -- as important -- what it refuses to conclude. The generated
plan under `data/campaigns/production_v1/` is the machine-readable
companion; `docs/descriptor_contract.md` covers what may be derived from
the results, and `docs/slurm_runbook.md` covers how to run it.

PR5 freezes the campaign. It runs no UMA calculation, submits no Slurm job,
and touches no GPU.

> **Everything downstream of the bulk relaxations is a PLAN, not a result.**
> The production geometry of a slab, an adsorbate state or a solvated
> interface does not exist until the upstream GPU work has actually run.
> PR5 is explicit about that rather than pretending otherwise.

---

## 1. Node ID vs calculation ID: why downstream IDs are dynamic

PR2's `CalculationSpec.calculation_id` hashes, among other things, the
`structure_id` of the input. That is a good contract and PR5 does not
change it — every existing PR2 calculation ID remains bit-for-bit stable.

But it has a consequence: **a `CalculationSpec` cannot exist before its
input structure exists.** The production campaign is a chain in which most
inputs do not exist yet:

```
relaxed OMat bulk cell
  -> production lattice parameter (mean relaxed SQS volume/atom)
  -> production slab materialization
  -> OC25 dry slab relaxation
  -> production adsorbate materialization
  -> OC25 adsorbate relaxation
```

The slab's `structure_id` is unknowable until the bulk relaxation has run
on a GPU. So PR5 introduces a second, higher-level identity:

| | `WorkflowNodeSpec.node_id` | `CalculationSpec.calculation_id` |
| --- | --- | --- |
| identifies | scientific INTENT | a concrete calculation |
| exists | before HPC | only once the input structure exists |
| hashes | hypothesis key, stage, node kind, upstream node IDs, workflow parameters, checkpoint, task, materialization recipe | schema version, structure ID, checkpoint, task, mode, inference settings, optimizer, fmax, max steps |

A node whose input is still unknown carries

```
resolved_structure_id   = null
resolved_calculation_id = null
```

and fills them in at materialization time. In the shipped plan, **242 of
996 nodes** are statically resolvable (Stage A, whose inputs are the
existing PR3 structures) and **754 are dynamic**.

### What a node ID is made of — and what it is not

**In:** campaign schema version, semantic hypothesis key, stage, node kind,
workflow kind, sorted upstream node IDs, workflow parameters, UMA
checkpoint and task, materialization recipe.

**Out:** filesystem location, output root, hostname, Slurm job/array ID,
partition, account, QoS, GPU model, device index, walltime, bundle size,
telemetry settings, timestamps, campaign name.

Cluster scheduling is execution provenance, not scientific identity. The
audit proves this by *perturbation*: it mutates each excluded field and
confirms the recomputed ID is unchanged. Changing your partition, your
bundle size or your W&B project cannot move a single node ID.

Upstream IDs are **sorted** before hashing, so the order a planner happens
to append dependencies in cannot change identity; ordering is expressed by
the DAG, not by a list.

### Semantic hypothesis keys

The stable link from a PR4 preview record to a production structure is a
readable key naming the *hypothesis*, never a set of coordinates:

```
surface/root/fcc(111)/x0.2000/rep0/bulk_like
surface/root/fcc(111)/x0.2000/rep0/bulk_like/seg:mo_rich_top
surface/root/Ni3Mo(101)/term0/ads:H@ontop_Mo
bulk/melt_quench/<pr3 structure id>/md
```

Where a v2 multiplicity axis is enabled, the key carries a **realization
suffix** naming which realization it is — `#rep1` (the second distinct
representative of one local site class), `#pair1` (the second distinct
Volmer site pair on one parent), `#pack2` (the third solvent packing).
Realization 0 of every axis carries **no** suffix, so every frozen v1 key
is byte-identical to what it was before the axes existed, and the axes
stay separately readable rather than collapsing into one counter
(`.../water:solvated_volmer_final#pair1#pack2`).

The PR4 preview structure ID is kept only as `preview_surface_structure_id`
provenance. **It is never used as a production structure ID**, and the
audit fails if one appears in `resolved_structure_id`.

---

## 2. Preview geometry vs production geometry

PR4 slabs were built on PR3's *interpolated* atomic-volume lattice
constant, because no relaxed bulk existed yet. They are honest preview
geometry.

Production does not copy those coordinates forward and relax them. It
**rematerializes** the frozen PR4 recipe on relaxed parents. That is not
pedantry: a surface relaxation holds the in-plane cell fixed, so a wrong
preview lattice parameter is precisely the error relaxation *cannot*
correct.

| | preview (PR4) | production (PR5) |
| --- | --- | --- |
| disordered lattice constant | interpolated atomic volume | mean relaxed SQS volume/atom at the same exact x_Mo |
| ordered slab parent | unrelaxed PR3 prototype cell | relaxed PR3 ordered cell |
| derived states | built on preview coordinates | rebuilt on the RELAXED production parent |

Everything else about each hypothesis is preserved exactly: lattice, facet,
cell size, replicate index, the deterministic vertical Mo profile and
lateral-layout seed, the fixed-bottom-layer policy, the ~4 Å fixed
substrate thickness for ordered slabs, the segregation swap semantics,
adsorbate site chemistry, coverage level and solvent seed.

**Never substitute.** If a hypothesis cannot be rebuilt — the vacancy
species is absent from the production top layer, the requested adsorption
chemistry class vanished after relaxation, a termination did not reappear —
the node is **blocked** with a recorded reason. Silently swapping in a
different facet, species or site class would convert a falsifiable
hypothesis into an unfalsifiable one.

---

## 3. OMat and OC25 are never mixed

| task | used for |
| --- | --- |
| **OMat** | every crystalline bulk single point and relaxation, the melt pre-relaxation, the melt/quench MD, the post-quench relaxation |
| **OC25** | every surface and interface relaxation, the OC25 bulk reference track, the NEB |

**An OC25 energy is never subtracted from an OMat energy.** They are
different heads trained against different DFT references; their difference
is not a physical quantity. This is enforced in four places: the config
(`cross_task_energy_differences_allowed: false`, a `Literal[False]` so a
config that says otherwise will not load), the manifest, the descriptor
contract validator (which rejects any declaration whose energy terms span
both tasks), and the audit.

Geometry, unlike total energy, *does* transfer between tasks. That is why
the OC25 bulk reference track evaluates OC25 single points **on the exact
OMat-relaxed geometries**: it gives task-consistent reference energies for
surface proxies without ever differencing across tasks. Those references
are labelled `oc25_bulk_reference_proxy` and never overwrite the primary
OMat bulk descriptors.

---

## 4. Stage A — crystalline bulk (OMat)

All 114 non-melt PR3 bulk hypotheses (2 elemental references, 34 SQS, 2
ordered, 76 distorted) receive two independent OMat nodes:

1. an **initial-geometry single point**, and
2. a **full cell + position relaxation** — FIRE, fmax 0.05 eV/Å, max 500
   steps.

They are siblings, not a chain: both start from the same PR3 geometry. The
pair yields a same-task, same-composition relaxation-energy release.

Distorted hypotheses are **not aggressively deduplicated**. Several will
relax back into similar minima; that is a legitimate result, and a
duplicate final structure ID is recorded as a diagnostic rather than
silently discarding a hypothesis.

The 14 melt precursors receive only their mandatory pre-relaxation here
(Stage B does the rest).

---

## 5. Stage B — melt / quench

A PR3 `melt_quench_precursor` is a **60-atom randomized box**, not an
amorphous structure. A representative precursor carries ~19.4 eV/Å of
initial maximum force: starting MD there would be meaningless.

```
precursor
  -> mandatory fixed-cell pre-relaxation   (OMat, relax_positions, fmax 0.20, 500 steps)
  -> 2500 K NVT melt                       (5 ps)
  -> linear NVT quench 2500 K -> 300 K     (10 ps)
  -> 300 K hold                            (1 ps)
  -> final OMat cell+position relaxation   (FIRE, fmax 0.05, 500 steps)
```

The pre-relaxation cell is held fixed **deliberately**, so a randomized box
cannot collapse before the melt. The DAG makes it a hard prerequisite: the
audit rejects any plan in which MD could consume an unrelaxed precursor.

**Protocol:** 1.0 fs timestep, Langevin thermostat, friction 0.01 fs⁻¹,
trajectory every 20 steps, checkpoint every 250 steps. 16 ps total = 16 000
integration steps per precursor. 2500 K is chosen for the Ni-rich
x_Mo = 0.10–0.40 support: above the Ni-rich liquidus, far from the Mo
endpoint regime this campaign does not target.

**Determinism:** velocities and thermostat noise come from a SHA256-derived
seed carried in the `MeltQuenchSpec`, realized as an explicit
`numpy.random.Generator`. No global RNG, never Python's salted `hash()`.
The centre of mass is zeroed once at initialization (ASE `Stationary`) and
the thermostat runs with `fixcm=False`, rather than relying on ASE's
deprecated per-step `fixcm` behaviour.

**Terminology.** Only after pre-relax, melt, quench, hold *and* the final
relaxation have all succeeded may the output be called a
`melt_quenched_candidate`. It is never called amorphous: PRESAGE has
demonstrated that a randomized cell was melted and quenched under one
model, not that the material is experimentally amorphous.

Cheap structural diagnostics are recorded (volume per atom, density,
minimum periodic distance, coordination summary) — enough to spot a cell
that collapsed or evaporated, and no more. PR5 is a campaign PR, not a
structural-analysis project.

---

## 6. Production lattice parameters

For each (lattice family, exact x_Mo) the surfaces actually need:

- **Source:** successfully converged relaxed **SQS** replicates at that
  lattice and that exact composition. Relaxed *distorted* cells are
  explicitly ineligible — they are nonequilibrium hypotheses, not a lattice
  measurement. (The config validator rejects a config that lists them.)
- **Aggregation:** arithmetic mean volume per atom; mean and spread both
  recorded.
- **Pure endpoints** (x_Mo = 0.00, 1.00) use the relaxed elemental
  structure.
- **Conversion:** `a = (n_atoms_per_cubic_cell · V_atom)^(1/3)` — the same
  crystallographic formula PR3 uses (4 for fcc, 2 for bcc).

| successful replicates | behaviour |
| --- | --- |
| 2 (normal) | both contribute; mean + spread recorded |
| 1 | materializes, with an explicit warning that the parameter rests on a single sample |
| 0 | **blocks** the downstream surfaces; PRESAGE does not fall back to the preview constant |

---

## 7. Stages C–E — the surface hierarchy

Each level is built from the **relaxed** level above it, and every surface
relaxation is OC25 `relax_positions` (FIRE, fmax 0.05 eV/Å, 500 steps) with
no cell relaxation and the single consolidated bottom-substrate `FixAtoms`
retained.

**Stage C — root surfaces (119).** Disordered clean slabs and stepped
fcc(211) slabs are rebuilt at the production lattice constant; ordered
slabs are cut from the relaxed PR3 ordered parent with the PR4 termination
policy preserved.

**Stage D — dry derived (72).** Segregation variants and surface vacancies,
reapplied to the relaxed production root. Segregation preserves total
composition exactly (internal swaps) and never alters the frozen substrate
chemistry. A vacancy removes the requested species from the production top
layer or blocks.

**Stage E — interfaces (148 relaxations from 122 materializations).**
Adsorbates, oxygen coverage and explicit water, all built on the relaxed
dry parent:

- *Adsorbates:* sites are re-enumerated on the relaxed parent and matched
  to the **same requested local-chemistry class** and, where the catalog
  retains several distinct representatives of a class, the same requested
  representative index. An `ontop_Mo` hypothesis stays `ontop_Mo` or it
  blocks; a hypothesis on the second distinct representative blocks rather
  than falling back to the first. A v1 recipe carries no index, resolves to
  representative 0, and is therefore materialized exactly as before.
- *Oxygen coverage:* nominal coverage level and the deterministic greedy
  well-spaced selection preserved. **Mo is never moved in response to O** —
  adsorbate-induced segregation is what the calculation is meant to test,
  not an input.
- *Volmer pairs:* both endpoints are materialized **jointly from one parent
  in one node**, so they share one cell, one non-reactive substrate
  ordering and an identical elemental composition by construction. The
  reactive triad is appended last, which is the ordering contract the
  permanent PR4 pair audit checks. Production rebuilds **the pair the
  hypothesis recorded** — each site's chemistry class *and* representative
  index, plus the pair index — rather than re-running the selector, which
  would hand back pair 0 for every pair. A v1 recipe records no indices,
  they resolve to 0, and the pair is rebuilt exactly as before.
- *Explicit water:* re-packed around the relaxed parent with the same
  deterministic solvent seed, density (1.0 g/cm³) and thickness (6.0 Å)
  policy. The solvated states of **one (pair, packing) realization** come
  from one packing node, so the initial and final Volmer members have
  byte-identical spectator water before relaxation. Two packings, or two
  reaction pairs, are two different solvent boxes and therefore two
  different materialization nodes; the packing index is part of the recipe
  and enters the production solvent seed through the same derivation rule
  the preview generator uses, so packing *k* re-packs as packing *k*
  instead of collapsing onto the v1 seed. Packing 0 keeps the v1 seed
  exactly. It remains an unequilibrated **precursor**: no MD, no
  equilibration, no K⁺, no OH⁻, no counterions, no applied field, no
  surface charge.

---

## 8. Stage G — gated dry-Volmer NEB

NEB is a **gated follow-up**. The main relaxation campaign and descriptor
extraction complete without it.

- **Dry matched Volmer pairs only** — 14 in the current ensemble. Solvated
  NEB is disabled by default: explicit solvent rearrangement turns a clean
  two-endpoint path into a substantially harder problem.
- **Endpoint gate.** A NEB node only executes when both production
  endpoints relaxed successfully *and* are genuinely comparable: same task,
  identical elemental composition, identical cell to PR2 structure
  precision, compatible atom ordering, identical fixed-atom sets. Every
  violation is reported; a violation **blocks** the node rather than
  interpolating between incompatible structures.
- **Protocol:** OC25, 9 images total (7 moving), IDPP interpolation, spring
  constant 0.1 eV/Å², ASE `improvedtangent`, two stages — pre-climb to
  fmax 0.20 eV/Å (≤200 steps), then climbing-image to fmax 0.08 eV/Å
  (≤300 steps).
- **Barriers are proxies.** `forward_barrier_eV = max(E_path) - E_initial`
  is an OC25 *electronic-energy* barrier along a model path: no zero-point
  energy, no entropy, no tunnelling, no potential dependence. It is never
  called an experimental activation free energy.
- A failed or non-converged NEB is a **first-class recorded result**, never
  silently discarded.

Each band image gets its own `Calculator` object (ASE requires this), all
wrapping the **same** loaded predictor: the checkpoint is still loaded once
per worker, images are evaluated sequentially, and no predictor is ever
shared between threads.

---

## 9. Checkpoint, resume and failure states

PR2's `result.json` remains the authoritative completion marker for an
ordinary calculation. At the campaign level, `node_result.json` plays the
same role and is likewise **written last** (atomically, via temp-file
rename): a node directory without it is by definition incomplete.

| workflow | resume behaviour |
| --- | --- |
| MD | resumes from a checkpoint carrying step, phase, target temperature, positions, cell, velocities and the exact RNG bit-generator state |
| NEB | band images and per-image energies persisted; completion record written last |
| ordinary relaxation | **restarts from the beginning.** PRESAGE does *not* claim optimizer step-level resume, because exact ASE optimizer state restoration would complicate the PR2 contract for little gain. This limitation is documented, not papered over. |

A checkpoint whose workflow ID, input structure or schema does not match
**fails loudly**. It never silently "resumes" different physics.

### Failure taxonomy

Five distinct things, never collapsed into one "error":

| state / class | meaning | retried? |
| --- | --- | --- |
| `not_converged` | ran fine, did not reach fmax | once, at most |
| `execution_error` | an exception during execution | yes, bounded |
| `signal_interrupt` / `slurm_preemption` | checkpointed and stopped | yes, bounded |
| `missing_upstream` | a dependency has not succeeded yet | yes |
| `invalid_materialization` / `blocked` | scientifically impossible | **never** |
| `incompatible_checkpoint` | cannot be trusted to resume | **never** |

An unrecognised failure class is treated as terminal rather than retried in
a loop. `presage campaign retry-manifest` lists exactly which nodes are
eligible and which are terminal, with the reason.

---

## 10. What PR5 deliberately does not do

- No UMA fine-tuning.
- No use of `eta_100`, overpotential, Tafel slope, stability score, ECSA
  activity, BO reward, or any HER outcome. The planner never opens the
  curated experiment table at all (`experiment_table_read: false`).
- No inference of film composition from bath composition.
- No modification of PR1 processed data, PR3 artifacts or PR4 artifacts.
- No expansion of the composition support, and no new facets, ordered
  phases, adsorbate chemistries or segregation hypotheses.
- No cross-task (OMat/OC25) energy difference, anywhere.
- No absolute ΔE_H / ΔG_H / ΔG_OH / ΔG_O / CHE quantity — see
  `docs/descriptor_contract.md` §"Deliberately undefined".
- No OMOL molecular energies and no OC20 atomic-reference constants
  injected into OC25.
- No structure called amorphous.
- No energy proxy called a thermodynamic surface energy.
- No hard-coded partition, account, QoS, GPU model, module name or scratch
  path.
- No Python `hash()`, no shared predictor across threads, no turbo/TF32.
- No Ray, no multi-GPU graph-parallel inference: PR5 deliberately uses many
  independent one-GPU Slurm workers.
- No automatic `sbatch`. A human submits.

---

## 11. The shipped plan

`data/campaigns/production_v1/`, built from the 128-structure PR3 bulk
ensemble and the 339-structure PR4 surface ensemble:

| stage | nodes | content |
| --- | ---: | --- |
| A | 242 | 114 bulk single points + 114 bulk relaxations + 14 melt pre-relaxations |
| B | 85 | 14 MD + 14 post-relaxations + 19 production lattice resolutions + 38 OC25 bulk references |
| C | 238 | 119 root materializations + 119 root OC25 relaxations |
| D | 144 | 72 derived materializations + 72 relaxations |
| E | 270 | 122 interface materializations + 148 relaxations |
| F | 3 | descriptor extraction (bulk, OC25 reference, surface) |
| G | 14 | gated dry-Volmer NEB |
| **total** | **996** | 1401 dependency edges, 242 static / 754 dynamic |

Task routing: 270 OMat nodes, 391 OC25 nodes, 335 CPU-side nodes with no
task at all.
