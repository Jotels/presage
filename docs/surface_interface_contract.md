# PRESAGE Surface / Interface Hypothesis Contract

This document explains the scientific logic of the PR4 surface,
segregation, defect, adsorbate and explicit-water interface layer: what it
claims, what it deliberately refuses to claim, and why. The
machine-generated companion document
[`surface_interface_manifest.md`](surface_interface_manifest.md)
describes whatever ensemble currently exists on disk.

PR4 produces **hypotheses only**. No UMA calculation, adsorption energy,
descriptor, coverage-corrected free energy, or score is computed here.

> **PR4 does not claim that any structure here is the real catalyst.**
> The electrodeposited Ni-Mo films in the CatBot dataset are polycrystalline,
> nanostructured, compositionally graded, hydrogen- and oxygen-contaminated,
> and covered by a potential-dependent surface oxide/hydroxide in operando.
> Nothing in this ensemble is asserted to be *the* catalyst surface. Every
> record is a candidate atomistic environment that the real material
> plausibly contains some of.

---

## 1. Task routing: why every structure here is OC25

PR3 bulk cells route to **OMat**; every structure in PR4 routes to
**OC25**, recorded per structure in `recommended_task` and asserted by the
audit.

OC25 (Open Catalyst 2025) is the UMA task trained on electrocatalytic
solid-liquid interfaces: slabs with adsorbates in explicit solvent
environments, computed with a consistent surface/interface DFT setup
(RPBE-family functional with dispersion, dipole corrections, VASP) [6].
Every family PR4 generates -- clean slabs, segregation variants, stepped
surfaces, surface vacancies, adsorbates, oxygen-covered surfaces, explicit
water -- is a catalysis/interface structure, so all of them belong on OC25.
There is no reason to route any of them elsewhere, and no PR4 structure is
routed to OC20 or OC22.

**The hard rule, which the audit enforces:**

> An energy produced on the OC25 task may **never** be differenced against
> an energy produced on the OMat task.

UMA tasks are separate heads trained against separate DFT reference
settings. Their total energies live on different absolute scales, so
`E_oc25(slab) - E_omat(bulk)` is not a surface energy, not a segregation
energy, and not any physical quantity at all -- it is the difference of two
unrelated references. The config records this as
`task_routing.cross_task_energy_differences_allowed: false`, the manifest
records `omat_oc25_cross_task_energy_differences_allowed: false`, and the
audit fails if either says otherwise.

The consequence is a real constraint on later work: any surface quantity
that needs a bulk chemical-potential reference (a surface energy, a
segregation energy, a vacancy formation energy) must obtain that reference
from a **matching OC25 bulk calculation** scheduled in PR5, not from the
PR3 OMat bulk energies that already exist. The config records this as
`task_routing.bulk_reference_policy`. PR4 therefore also declines to
compute any such quantity itself.

Reaction pairs are the one place where an energy difference *is* intended
(`E(final) - E(initial)` for a Volmer step). Those pairs are constructed so
the difference is legitimate: both members are OC25, share one parent
surface, and have **identical elemental composition** (see §8). The audit
re-verifies all three properties.

---

## 2. Preview geometry vs production geometry

PR3's bulk cells were generated from interpolated lattice constants and
have **not been relaxed with UMA** -- UMA access was pending when they were
built. PR4 slabs are therefore explicitly labelled **preview geometry**:

- Every record carries `preview_geometry: true`.
- Every record carries `preview_lattice_source`, naming the interpolation.
- Every record carries `production_materialization_stage`, naming the
  pipeline that will supersede it.

This distinction is machine-readable on purpose, so no downstream consumer
can mistake a preview slab for a production one.

The **disordered** slabs use lattice constants from PR3's atomic-volume
interpolation between the elemental Ni and Mo references (V_Ni = a³/4 for
fcc, V_Mo = a³/2 for bcc), evaluated at the composition hypothesis. This is
a starting guess, not a relaxed lattice constant, and it is recorded as
`preview_lattice_constant_A`.

The **ordered** slabs are cut from the exact PR3 ordered parent
`PortableStructure` (Ni3Mo, AFLOW `A3B_oP8_59_bf_a`; Ni4Mo,
`AB4_tI10_87_a_h`), whose `structure_id` is recorded in
`parent_bulk_structure_id`.

The production path, frozen in the config so it cannot drift:

```
OMat bulk relaxation
  -> extract relaxed volume-per-atom / relaxed ordered parent
  -> rematerialize THIS SAME frozen surface recipe
  -> OC25 surface/interface calculation
```

Note that the first step is on OMat and the last on OC25. That is not a
cross-task energy difference: OMat supplies *geometry*, OC25 supplies
*energetics*. Geometry is transferable between tasks in a way total
energies are not.

### 2.1 Why disordered slabs are not cut from the PR3 SQS supercell

It would be tempting to take the PR3 40-atom SQS cell and cut a (111) plane
from it. **PR4 deliberately does not do this.** An SQS supercell is
constructed to match a target correlation function, and its cell vectors
are a general (often non-cubic, non-axis-aligned) supercell of the parent
lattice. Miller indices are defined relative to a basis, so `(1,1,1)` in
the SQS supercell basis is *not* the fcc(111) surface -- it is some
arbitrary high-index plane of the parent lattice with an uncontrolled step
density and an uncontrolled termination.

PR4 instead builds **orientation-controlled slabs from the known parent
lattice** at the PR3-interpolated lattice constant, then substitutes Mo
into the resulting slab (§3). The facet is then exactly the facet it
claims to be. The cost is that the chemical short-range order of the PR3
SQS cell is not inherited; PR4 records this honestly rather than shipping a
mislabelled facet. The policy is stored in
`production.disordered_parent_policy`.

---

## 3. Disordered slabs: composition without a measured composition

PR3's central principle carries forward unchanged: **the deposited solid
composition is latent.** No CatBot experiment has a measured Ni/Mo solid
composition, so PR4 does not build "the" surface at "the" composition. It
builds slabs across the same unweighted composition support PR3 defined,
and the composition of each is recorded as `nominal_parent_x_Mo` -- a
*hypothesis label*, not a measurement.

Disordered fcc slabs span x_Mo 0.00-0.50 on (111), (100) and (110);
disordered bcc slabs span x_Mo 0.20-0.50 plus the pure-Mo reference on
(110) and (100). Both use 4x4x5 cells (80 metal atoms), 15 Å vacuum, and
non-periodic z (`pbc = [true, true, false]`).

Substitution is deterministic and structured rather than uniformly random:

- **Layer balance.** The Mo budget is distributed as evenly as possible
  across layers. A slab that happened to put all its Mo in one layer would
  be a segregation hypothesis wearing a `bulk_like` label; keeping the
  profile even is what makes `bulk_like` a meaningful reference against
  which the explicit segregation variants of §4 are contrasted.
- **Within-layer placement.** Farthest-point selection maximizes the
  minimum periodic in-plane separation between Mo atoms, avoiding
  accidental Mo clusters that would be an unlabelled short-range-order
  hypothesis.
- **Replicates.** Two independent lateral layouts per (facet, composition)
  probe whether a result depends on one particular arrangement. Replicates
  differ only in the random seed that chooses the farthest-point start
  atom.

Every random choice is seeded via a **SHA256-derived** seed from the
project seed and the structure's own descriptors. Python's built-in
`hash()` is never used: it is salted per process and would silently destroy
reproducibility.

Two consequences are recorded rather than hidden. A pure composition
(x_Mo = 0.00 or 1.00) has no substitutional freedom, so only one replicate
is generated and an `info` issue says so. And on small, highly symmetric
layers, farthest-point selection admits very few distinct outcomes, so two
replicates can collide; the generator re-seeds deterministically up to a
bounded number of attempts, and records a `duplicate_structure_id` warning
if a genuine duplicate still results.

---

## 4. Surface segregation as an explicit hypothesis

Ni-Mo surfaces are not expected to terminate at their bulk composition.
Which species enriches the surface depends on composition, facet,
temperature, and -- under electrochemical conditions -- on adsorbate
coverage, which can invert the clean-surface preference. PR4 does not
attempt to predict the answer. It **enumerates the competing hypotheses**
and leaves the discrimination to later calculation:

| state | hypothesis |
| --- | --- |
| `bulk_like` | no segregation; the even-profile reference |
| `ni_rich_top` | Ni enriches the topmost layer |
| `mo_rich_top` | Mo enriches the topmost layer |
| `mo_rich_subsurface` | Mo enriches the second layer while the top layer depletes |

Segregation variants are generated on fcc(111) and bcc(110) -- the
close-packed facet of each lattice, where layer identity is least
ambiguous -- for the nonzero, non-pure compositions where segregation is
meaningful.

Two independent axes decide how many segregation variants exist.
`disordered_*.replicates` is how many independent CLEAN substitutional
layouts are built per facet/composition stratum;
`disordered_*.segregation_parent_replicate_indices` is which of those
clean layouts segregation is then built FROM. The second field is optional
and resolves to `[0]` when absent, which is exactly the frozen v1
behaviour: v1 built segregation variants from parent replicate 0 only,
even though `replicates` was already 2. Raising the clean-surface
replicate count therefore never silently multiplies the segregation
output; a config that wants more segregation parents has to say so. The
requested indices are validated against `replicates`: the list must be
non-empty, non-negative, duplicate-free, and every index must name a clean
layout the config actually generates.

Each SELECTED clean parent replicate is an independent starting layout and
is attempted separately: a state that admits no suitable swap pair on one
layout is not thereby impossible on another. A realization that would
require no swap at all is omitted with a
`segregation_state_not_realizable` warning -- the unchanged clean slab is
never re-emitted under a segregation label to reach a count. A selected
parent replicate that the clean-slab stage did not produce is reported as
`segregation_parent_layout_unavailable`; no other layout is substituted
for it.

Three properties are enforced and re-verified by the audit:

1. **Total composition is exactly preserved.** A segregation variant is a
   set of *internal species swaps*, never a re-composition. Comparing a
   Mo-rich-top slab against a bulk-like slab of a different total
   composition would confound segregation with composition. Each record
   stores the exact swap list in `segregation_swaps_json`.
2. **The bottom two layers are chemically unchanged.** They are the frozen
   bulk-mimicking substrate (§5); segregating *them* would make the
   constraint meaningless.
3. **Total, top-layer, and second-layer x_Mo are all recorded**
   (`total_metal_x_Mo`, `top_layer_x_Mo`, `second_layer_x_Mo`), so the
   hypothesis is legible from the table without reopening the structure.

The ordered phases get an analogous treatment: `mo_surface_enriched_swap`
and `ni_surface_enriched_swap` on selected terminations. Where a
termination has no suitable Ni/Mo pair to swap -- a genuinely Ni-only
termination, for instance -- the variant is omitted with an
`ordered_swap_not_possible` warning rather than invented.

---

## 5. Constraints: exactly one consolidated `FixAtoms`

Every slab carries **exactly one** ASE `FixAtoms` constraint, fixing the
bottom metal layers. This is checked at generation, recorded in
`fixed_atom_indices_json`, and independently re-derived by the audit from
the on-disk JSON.

*Why one.* Multiple stacked constraints are a recurring source of silent
error: they compose in ways that are easy to misread, and a later consumer
inspecting `atoms.constraints[0]` sees only part of the truth. One
consolidated constraint means the fixed set is exactly what the record
says it is.

*Why the bottom layers.* The slab is a finite model of a semi-infinite
solid. Freezing the bottom layers at bulk-like positions keeps the model
anchored to the bulk it represents; letting the whole slab relax would let
it contract into something that is no longer a surface of that solid.

*What is never fixed.* No adsorbate, no water molecule, and no solvent atom
is ever constrained. Freezing an adsorbate would make its adsorption
geometry an assumption rather than a result; freezing solvent would make
the interface structure an input. The audit fails on any fixed light atom.

For disordered slabs the fixed set is the bottom **two metal layers**
(`constraints.disordered_fixed_layer_count: 2`). For ordered slabs, whose
interlayer spacings differ from phase to phase, it is defined by a
**thickness** (`ordered_fixed_thickness_A: 4.0`) instead, so a finely
layered termination does not end up with an absurd fraction of its atoms
frozen.

Layers themselves are detected by **seed-anchored** z-clustering: each
atom is compared to the z of the layer's *first* atom, not to the previous
atom. A chained "gap to previous atom" rule collapses finely spaced
ordered slabs into a single layer -- which would have fixed 100% of the
atoms -- and this was an actual bug caught during development, not a
hypothetical.

---

## 6. Ordered-phase surfaces

The ordered intermetallic anchors from PR3 (Ni3Mo and Ni4Mo) are cut with
pymatgen's `SlabGenerator` [4], with `min_slab_size = 10.0 Å`,
`min_vacuum_size = 15.0 Å`, `center_slab = True`, and a minimum in-plane
length of 8.5 Å enforced by lateral repetition so an adsorbate does not
interact with its own periodic image.

Terminations are filtered to **stoichiometric** ones and capped at two per
facet, ordered by shift. Non-stoichiometric terminations of an ordered
intermetallic have a different composition from the parent phase, so
comparing them to each other, or to the parent, requires chemical-potential
bookkeeping PR4 has deliberately not set up (§1). Slabs exceeding 180 atoms
are rejected as too expensive for the intended screening scale.

Where a facet yields **no** acceptable termination, PR4 emits a warning and
omits that facet. It does not relax the stoichiometry filter, silently
substitute a different facet, or reduce the vacuum to squeeze under the
atom cap.

**No delta-NiMo phase is invented.** PR4 uses only the ordered phases PR3
established; introducing a new intermetallic at the surface layer would be
a new bulk-phase claim smuggled in through a surface PR.

---

## 7. Stepped surfaces and defects

Real electrodeposited films are not perfect terraces. PR4 carries two kinds
of imperfection hypothesis, both labelled as such.

**Steps.** fcc(211) slabs at x_Mo 0.10-0.40, in `bulk_like` and
`mo_rich_top` states. Step and kink sites are the classic
undercoordinated-site hypothesis for HER activity, and (211) is the
standard minimal stepped fcc model. ASE's `fcc211` requires the first size
component to be a multiple of three and returns untagged atoms whose z
levels are finer than the crystallographic layers, so PR4 coalesces them
explicitly rather than trusting a naive layer count. `stepped.replicates`
(default 1, so the frozen PR4 config is unchanged) adds independent
LATERAL layouts using the same seed separation the flat slabs use: the
vertical Mo-per-layer profile is replicate-independent, only the
within-layer arrangement varies, and a layout that collides with an
earlier one is deterministically re-seeded rather than counted twice.

**Surface vacancies.** Single top-layer vacancies of each species, on six
disordered and four ordered parents. Removing an atom changes the
composition, so two different quantities are recorded separately and never
conflated:

- `nominal_parent_x_Mo` -- the composition hypothesis of the parent slab.
- `realized_x_Mo` -- the composition of the structure that actually exists
  after removal.

Where the top layer contains none of the species to be removed, the variant
is skipped with an `info` issue rather than removing an atom from a deeper
layer and mislabelling it a surface vacancy.

---

## 8. Adsorption sites and adsorbate states

A catalytic core of roughly fifteen parent surfaces carries the adsorbate
chemistry. Sites are enumerated with pymatgen's `AdsorbateSiteFinder` [4],
which returns `ontop`, `bridge` and `hollow` positions from a Delaunay
analysis of the surface layer.

On an **alloy**, the geometric label is not the chemistry: an fcc hollow
coordinated by three Ni atoms and one coordinated by two Ni and one Mo are
chemically different sites with the same geometric name. PR4 therefore
classifies each site by its **actual coordinating ensemble**, derived from
the metal atoms within a cutoff radius using full three-dimensional
periodic minimum-image distances -- `ontop_Ni`, `ontop_Mo`, `bridge_NiMo`,
`hollow_Ni2Mo`, and so on. The geometric label is retained alongside it.
(Deriving the class from assumed geometry instead produced records like
`hollow_Ni2Mo` with zero coordinating Ni; this classification exists
because that happened.)

Up to `adsorption_sites.representatives_per_site_class` representatives
per local-chemistry class are retained, and at most eight classes per
surface, ranked by a configured priority. This keeps the ensemble compact
while preserving chemical diversity. **A retained site is never claimed to
be the lowest-energy site** -- PR4 has computed no energies and cannot
make that claim.

The representative count defaults to **1**, which is the frozen v1 catalog
site-for-site and ID-for-ID. Above 1 the axis works strictly *within* an
existing class -- it never splits, merges or invents a class:

- representative 0 is exactly the candidate a one-representative catalog
  retains, the lowest canonical `(x, y, z)` of its class;
- further representatives are taken greedily in that same deterministic
  rank order, and only when they clear
  `adsorption_sites.representative_min_separation_A` (default 1.0 Å) from
  every already-selected representative under the **in-plane periodic
  minimum image**. That one rule rejects exact duplicates, periodic images
  and near-coincident points alike;
- the count is an **upper bound**. A class whose only other members sit
  inside that floor yields exactly one representative; no
  symmetry-equivalent duplicate is ever fabricated to reach a number.

The floor is deliberately not reused from `sanity.min_nonbonded_A`
(1.60 Å): the canonical pair of genuinely different same-class sites, the
fcc and hcp hollows of a close-packed (111) surface, are only ~1.44 Å apart
on Ni, so that threshold would reject the very case this axis exists for.

Each site records its `representative_index` alongside its class, and that
index travels with the hypothesis into the adsorbate subtype, the
production hypothesis key and the materialization recipe, so two
representatives of one class are never confusable.

Adsorbates are placed at config-driven anchor heights above the site:
H (1.5 Å), O and OH (1.8 Å), H2O (2.2 Å), with O-H bond lengths and H-O-H
angles from standard molecular geometry. These are **starting geometries**
for a later relaxation, not predicted adsorption geometries.

### 8.1 Volmer reaction pairs

The Volmer step in alkaline HER is water dissociation:

```
H2O + *  ->  H* + OH*
```

PR4 seeds `volmer_initial` (adsorbed intact H2O) and `volmer_final`
(co-adsorbed H* and OH* on distinct sites) states, linked by a
deterministic `reaction_pair_id`.

The pair is constructed so `E(final) - E(initial)` is a legitimate
quantity: **identical elemental composition**, same parent surface, same
cell, both on OC25. The audit re-verifies composition equality, parent
identity, atom count equality, and task identity for every pair. A pair
whose two members had different compositions would give a difference that
is not a reaction energy at all.

Partner-site selection is geometric, not energetic: sites are tried in a
deterministic preference order and the first whose *final* geometry clears
the nonbonded distance floor is accepted. Where no partner site yields an
acceptable geometry, a `volmer_pair_unavailable` warning is recorded and
the pair is skipped -- PR4 does not ship an H···H contact at 1.3 Å and call
it a reaction state.

`volmer.pairs_per_parent` (default 1, the frozen v1 single pair) asks for
up to N **distinct** valid pairs on one parent. Candidates are ranked by
exactly that same heuristic -- Mo-preferred water site first, then the
partner order above -- and every pair, the first and every further one,
passes the identical geometry gate; none is ever waived to reach a count.

**Pair 0 is expansion-safe.** Enriching the site catalog
(`adsorption_sites.representatives_per_site_class > 1`) introduces new
candidate partner sites, and a new representative can be nearer to the
water site than the v1 partner and so outrank it. That would *redefine*
the existing v1 hypothesis rather than add to it, so pair 0 is pinned
explicitly:

1. the `representative_index == 0` sites form the canonical v1
   subcatalog -- exactly the catalog a frozen single-representative run
   produced;
2. the unchanged v1 single-pair logic runs on that subcatalog;
3. if it yields a pair, **that** pair is pair 0, whatever the fuller
   catalog would rank first;
4. further pairs then come from the full catalog ranking, in that
   ranking's own order;
5. only when the canonical subcatalog genuinely admits no valid pair may
   the full catalog supply pair 0 instead -- a surface the richer catalog
   rescues is reported as having a pair, not as a deficit.

**Distinct is not disjoint.** After pair 0, further pairs are taken in
plain ranking order. Sharing a site does not make two pairs the same
hypothesis: `(water A, H C)` is a different reaction from
`(water A, H B)`, so a higher-ranked valid pair is never skipped in
favour of a lower-ranked disjoint one. Ranking order is scientific; pair
diversity is not a criterion here.

Only genuine **equivalence** removes a candidate: the same two sites with
the roles reversed, sites that coincide numerically, or a pair that
*realizes* an endpoint geometry an already-selected pair realizes. The
last case is real -- the initial endpoint is an intact H2O oriented away
from the H partner, so two partners collinear with the water site build a
byte-identical `volmer_initial`. Such a pair cannot be persisted as an
independent pair at all (one of its two endpoints would be dropped as an
exact duplicate, leaving a half pair), so it is not counted as additional
coverage. Each selected pair gets its own `reaction_pair_id`, its own
initial and final endpoints, and its own recorded site identities.

Existence is still decided by the **preferred** water site alone, exactly
as before: if the site the heuristic wants the water on admits no
acceptable partner, the parent is reported as having no Volmer pair rather
than demoting the water to a less-preferred site to manufacture one.

### 8.2 Oxygen coverage

Two coverage hypotheses -- low (1/16 ML) and high (1/4 ML) -- on five
parents, with oxygen atoms placed greedily at well-separated sites drawn
from the *full* site pool rather than the per-class-thinned catalog (using
the thinned catalog forced four O atoms onto a handful of representatives
and clustered them artificially).

**The metal lattice is not rearranged in response to oxygen.** Ni-Mo
surfaces oxidize, and Mo in particular is expected to interact strongly
with oxygen -- but moving Mo toward the adsorbed O would be *assuming* the
adsorbate-induced segregation that the calculation is supposed to test.
The coverage hypothesis and the segregation hypothesis are kept
independent.

---

## 9. Explicit water: a precursor, not an equilibrated interface

OC25 is trained on explicit solid-liquid environments, so PR4 carries a
small explicit-water family: six parent surfaces, each in three states
(`solvated_clean`, `volmer_initial`, `volmer_final`).

The water count is **derived**, not hardcoded: from the actual surface area
of the cell, a 6.0 Å solvent thickness, and liquid water's number density
at 1.0 g/cm³ (0.033428 molecules/Å³). Different facets and cell sizes
therefore get physically consistent loadings, and the realized nominal
density is recorded per structure so the derivation is checkable.

Molecules are packed by deterministic random sequential addition in which
**position and orientation are accepted together**. Packing oxygens first
and orienting afterwards lets two molecules 2.6 Å apart point hydrogens at
each other, producing sub-ångström H···H contacts; every candidate molecule
is therefore checked atom-by-atom under periodic minimum image against all
previously placed atoms, the metal slab, and any positions reserved for a
species that will later occupy the active site.

**These are called `explicit_water_precursor` and nothing stronger.** No
molecular dynamics and no equilibration has been run, so this is not an
equilibrated solvent structure and no solvation free energy may be read off
it. That is a deliberate, in-distribution choice rather than a defect: OC25
itself contains off-equilibrium solvent configurations, so an unequilibrated
starting interface is a reasonable input to the model.

Equally deliberate is what is **absent**: no K+, no OH-, no counterions, no
electrolyte, no applied electric field, no surface charge, and no electrode
potential. PR4 models a neutral water-metal interface. Potential- and
pH-dependent treatment (and the reference-electrode bookkeeping it
requires) belongs to later work and is not faked here.

The states of one solvent seed share a **byte-identical spectator set** --
only the single designated reactive molecule differs between them. That is
what makes the solvated reaction pair comparable rather than a comparison
of two unrelated solvent configurations.

Two independent multiplicity axes live here, and they are never allowed to
multiply each other by accident:

- `explicit_water.packings_per_parent_state` (default 1) is how many
  independent solvent realizations are packed per parent/state, under the
  entirely unchanged density / thickness / minimum-distance policy.
  Packing 0 *is* the frozen v1 seed and the frozen v1 geometry; every
  further packing derives its own seed by SHA256 from the same scientific
  parent/state identity, never from a counter or from `hash()`.
- `explicit_water.volmer_pairs_per_parent` (default 1) is how many
  distinct reaction site pairs the solvated endpoints are seeded on. It is
  deliberately separate from `volmer.pairs_per_parent`: the dry and
  solvated families are different hypotheses with different costs.

A solvated endpoint pair therefore exists per (reaction pair, packing), and
**within one such realization the initial and final endpoints come from one
solvent build and one designated reactive molecule** -- they never sample
solvent independently. `solvated_clean` is not a reaction endpoint, so it
carries the packing axis alone and is emitted once per packing, from the
same build as that packing's first pair, which is exactly what v1 did with
its single build. A packing that cannot be placed without overlaps is
recorded as a `water_packing_failed` issue rather than shipped: requesting
three packings is a request, not a guarantee.

---

## 10. Validation, identity, and the audit

Every structure is written as a PR2 `PortableStructure` whose
`structure_id` is a SHA256 of the exact representation, plus an `extxyz`
copy for inspection. Both files' hashes are recorded in the table.

Sanity validation uses **per-contact-class distance floors** rather than
one global minimum:

| contact class | floor |
| --- | --- |
| metal-metal | 1.80 Å |
| adsorbate/solvent-metal | 1.20 Å |
| unrelated nonbonded | 1.60 Å |
| water internal O-H | 0.85-1.15 Å (a *range*, not a floor) |

A single global floor is wrong here in both directions. A covalent O-H bond
at 0.96 Å is *intended* geometry and must never be flagged; so is the
1.518 Å intramolecular H···H separation that follows from a 104.5° H-O-H
angle. Conversely, a 1.7 Å metal-metal contact is a real defect that a
floor loose enough to permit O-H would miss. Validation therefore groups
atoms into molecules first (each H assigned to its nearest O within bonding
range) and excludes intramolecular pairs from the nonbonded check.

### 10.1 Output schema version and environment provenance

`SURFACE_GENERATION_SCHEMA_VERSION` describes the **persisted record
layout**, not the scientific config. It is **2** for newly generated
ensembles, having been bumped when the v2 interface axes added
`site_representative_index`, `reaction_pair_index` and
`water_packing_index` to `SurfaceStructureRecord` and
`representative_index` to `AdsorptionSiteRecord`.

The bump is backward compatible in both directions that matter:

- every new field has a default that reproduces the v1 single
  realization, so a stored schema-1 row that carries none of them still
  loads and still means what it meant;
- the frozen v1 `generation_manifest.json` is **not** rewritten. It keeps
  reporting `generation_schema_version: 1`, which is the schema it was
  actually generated under; relabelling it would be a provenance lie.

The scientific config schema is deliberately **unchanged** -- the record
layout grew, the science did not.

The manifest's `package_versions` records `scipy` and `spglib` alongside
the existing entries. The adsorption-site catalog is symmetry-reduced
through pymatgen's `AdsorbateSiteFinder`, which reaches spglib for the
surface symmetry and scipy for the neighbour work, and which sites survive
that reduction has drifted with those versions in practice. An ensemble
that does not record them cannot be audited against the environment that
produced its site catalog.

`presage ensemble audit-surface` re-derives everything independently from
the on-disk JSON rather than trusting the tables: structure IDs, file
hashes, round-trip stability, constraint sets and their coincidence with
the bottom layers, compositions, distances, PBC, vacuum, referenced PR3
parent IDs and composition hypotheses, reaction-pair composition equality,
task routing, and the anti-leakage flags. Recorded `warning` and `info`
issues coexist with `audit: OK`; any `error` fails the audit with a nonzero
exit code.

---

## 11. Separation from HER performance outcomes

**PR4 does not read the curated experiment table at all.** Its only inputs
are `data/ensembles/bulk/` (PR3 structures and composition hypotheses),
`configs/bulk_ensemble.yaml`, and the PR2/PR3 structure code.

No overpotential (`eta_100`), Tafel slope, stability metric, ECSA-normalized
activity, Bayesian-optimization reward, or any other retrospective
catalyst-performance label influenced which facets, compositions,
segregation states, defects, sites, adsorbates, or coverages were
generated. The generation manifest records
`experiment_table_read: false` and `no_her_performance_labels_used: true`,
and the audit fails if either is missing or untrue.

This matters because PRESAGE's purpose is a **zero-shot prior**. A prior
tuned -- even informally, even by a human choosing which facet to build --
against the outcomes it will later be evaluated on is not zero-shot, and
any agreement it shows with those outcomes is uninterpretable.

---

## 12. What PR4 deliberately does not do

- No UMA calculation, adsorption energy, free energy, descriptor or score.
- No claim that any structure is the real electrodeposited catalyst
  surface, or that any facet or composition is the active one.
- No claim that a retained adsorption site is the most stable site.
- No surface energy, segregation energy, or vacancy formation energy --
  those need the matching OC25 bulk references that PR5 will schedule.
- No cross-task (OMat/OC25) energy difference, anywhere.
- No NEB, transition state, or barrier. Reaction *endpoints* are seeded;
  the pathway between them is PR5 work, and
  `fairchem-applications-cattsunami` is not used here.
- No surface oxide, hydroxide, or passivating film phase, despite these
  being expected in operando -- that is a distinct phase-stability problem.
- No electrode potential, applied field, surface charge, counterions, or
  pH.
- No equilibrated solvent; no solvation free energies.
- No new intermetallic phase beyond the PR3 ordered anchors.
- No use of bath composition as if it were a measured solid composition
  (PR3's principle, carried forward).

---

## References

[1] Yu, Z. et al. *Fabrication and Characterization of Ni-Mo Alloys*,
Materials **9**(1), 5 (2016). DOI
[10.3390/ma9010005](https://doi.org/10.3390/ma9010005) -- electrodeposited
Ni-Mo film composition, microstructure, and the induced-codeposition
behaviour that keeps the deposited solid composition latent.

[2] Pham, T. H. et al. *Applied Surface Science* **537**, 147894 (2021).
DOI
[10.1016/j.apsusc.2020.147894](https://doi.org/10.1016/j.apsusc.2020.147894)
-- DFT treatment of Ni-Mo surfaces and hydrogen adsorption, background for
the facet, segregation-state, and H-site hypotheses enumerated here.

[3] *Advanced Science*, DOI
[10.1002/advs.202518742](https://doi.org/10.1002/advs.202518742) --
Ni-Mo HER electrocatalysis, background for the alkaline Volmer
water-dissociation step seeded in §8.1 and the oxygen-coverage hypotheses
in §8.2.

[4] Ong, S. P. et al. *pymatgen*: `SlabGenerator` and `AdsorbateSiteFinder`
(`pymatgen.analysis.adsorption`) --
<https://pymatgen.org/pymatgen.analysis.adsorption.html>. Termination
enumeration and adsorption-site enumeration; the local-chemistry
classification layered on top of the returned sites is PRESAGE's own.

[5] ASE surface builders (`ase.build.fcc111`, `fcc100`, `fcc110`, `bcc110`,
`bcc100`, `fcc211`) --
<https://wiki.fysik.dtu.dk/ase/ase/build/surface.html>. Note that ASE tags
layers with **tag 1 = topmost layer**, and that `fcc211` returns untagged
atoms; both are handled explicitly rather than assumed.

[6] Open Catalyst 2025 (OC25) dataset and the UMA multi-task model --
the interface/electrocatalysis task whose training distribution (slabs,
adsorbates, explicit solvent) is what makes it the correct and only task
for every structure in this PR. See the FAIR Chemistry UMA and OC25
documentation for the reference DFT settings.

### Limitations of this ensemble, stated plainly

1. **Preview geometry.** Lattice constants are interpolated, not relaxed;
   ordered parents are unrelaxed PR3 cells. Production geometry requires
   the OMat relaxation step of §2.
2. **No short-range order.** Disordered slabs are built by structured
   substitution into a parent-lattice slab, not cut from the PR3 SQS cell,
   so PR3's fitted chemical short-range order is not inherited.
3. **Idealized surfaces.** Flat low-index terraces plus one stepped facet;
   no grain boundaries, no roughness, no nanostructure, no compositional
   gradient through the film.
4. **Clean-metal chemistry only.** No oxide/hydroxide overlayer, despite
   these being expected on Ni-Mo in operando.
5. **Neutral, field-free, unequilibrated interface.** No potential, no
   electrolyte ions, no solvent equilibration.
6. **Endpoints without pathways.** Volmer initial/final states are seeded;
   no barrier is computed or implied.
7. **Small cells, finite coverage resolution.** 80-atom metal slabs limit
   the coverages and site environments that are exactly representable.
8. **Hypotheses, not predictions.** Nothing here is claimed to be the real
   catalyst, and no site retained here is claimed to be the most stable
   one.
