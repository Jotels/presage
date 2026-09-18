# PRESAGE Bulk Ni-Mo Ensemble Contract

This document explains the scientific logic of the PR3 bulk hypothesis
layer: what it claims, what it deliberately refuses to claim, and why.
The machine-generated companion document
`docs/bulk_ensemble_manifest.md` describes whatever ensemble currently
exists on disk.

PR3 produces **hypotheses only**. No UMA calculation, descriptor,
formation energy, hull quantity, or score is computed here.

## 1. The central principle: solid composition is latent

**No CatBot experiment in the curated PR1 dataset has a measured
deposited Ni/Mo solid composition.** PR1 recorded this explicitly:
`measured_solid_composition_json` is null for all 185 experiments, with a
`missing_measured_solid_composition` issue raised for each.

It is tempting to recover a composition from the deposition bath, e.g.

```
x_Mo_solid  =  [Na2MoO4] / ([NiSO4] + [Na2MoO4])          # NOT USED
```

**PRESAGE does not do this, and no monotonic transformation of the bath
ratio is used as if it were a measured solid composition.** Ni-Mo is an
*induced codeposition* system: molybdate is not reducible to metallic Mo
in aqueous solution on its own and deposits only in the presence of an
iron-group metal, through a coupled mechanism in which the deposited Mo
content depends on bath ratio *and* on current density, temperature, pH,
complexant chemistry, hydrodynamics, and electrode history
[1]. The map from bath composition to deposited solid composition is
therefore neither the identity, nor a fixed monotone function that PR3
could invert without measurements it does not have.

Consequently PR3 defines a **global support** over plausible deposited
compositions, shared identically by every experiment, and leaves the
latent variable latent.

## 2. Composition support

The canonical coordinate is the Mo atomic fraction `x_Mo`.

Deposited-film candidate support points (5 at.% grid):

| tier | x_Mo |
| --- | --- |
| primary | 0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35 |
| extended | 0.40, 0.45, 0.50 |

Plus one elemental reference endpoint:

| tier | x_Mo | role |
| --- | --- | --- |
| elemental_reference | 1.00 | pure bcc Mo, energy reference only |

Notes:

* These are **support points, not probabilities**. PR3 assigns no prior,
  no posterior, and no weight of any kind. `CompositionHypothesis`
  deliberately has no probability field.
* `x_Mo = 0.00` plays two roles at once: a plausible limiting
  deposited-film hypothesis (a nearly pure Ni deposit), and the elemental
  Ni reference.
* `x_Mo = 1.00` is an elemental reference **only**. Pure Mo is not a
  plausible product of aqueous Ni-Mo induced codeposition, so it is
  excluded from experiment composition support; it exists because later
  energy/reference calculations need an elemental Mo endpoint.
* The upper deposit bound of 0.50 reflects that electrodeposited Ni-Mo
  films are reported across a broad Mo-content range, with Ni-rich
  compositions most common and high-Mo films increasingly difficult to
  deposit [1, 2]. It is chosen to be generously broad, not narrow
  and confident.
* Composition hypothesis IDs are SHA256 digests of the hypothesis's
  canonical scientific content, so they are stable across machines and
  runs.

## 3. Experiment to composition support

`experiment_composition_support` links **every** curated experiment to
**every** deposited-film candidate composition, with:

* `weighting_status = "unweighted"`
* `rationale = "global_support_no_measured_solid_composition"`

This is the anti-assumption invariant of PR3, and it is enforced by test:
two experiments with very different bath ratios receive **identical**
composition support. Nothing about an experiment's recipe influences its
PR3 support.

Later PRESAGE work may introduce recipe-conditioned weights

```
P(structure | composition, deposition recipe)
```

but **PR3 must not and does not create them.** Keeping generation
(hypothesis space) separate from weighting (belief) means a future
weighting model can be changed, audited, or rejected without
regenerating or contaminating the structural ensemble.

## 4. Physical hypothesis categories

PR3 represents four broad categories. **None of them is claimed to be
the actual deposit.** They span the structural possibilities that the
electrodeposited Ni-Mo literature makes plausible [1, 2].

### 4.1 Elemental references

fcc Ni and bcc Mo, from documented starting lattice constants
(`a_Ni = 3.52 A`, `a_Mo = 3.147 A`). These are starting geometries only;
UMA cell relaxation may adjust them. They anchor the atomic-volume
interpolation below and provide elemental endpoints for later reference
schemes.

### 4.2 Substitutionally disordered solid solutions (SQS)

Electrodeposited Ni-Mo is frequently reported as a supersaturated
substitutional solid solution of Mo in fcc Ni, often nanocrystalline,
with bcc-like character appearing at higher Mo content [1, 2].
PR3 therefore builds special quasirandom structures (SQS) on both fcc and
bcc parent lattices.

An SQS approximates the correlation functions of an infinite random alloy
in a finite periodic cell [3], generated here by simulated annealing
against a target cluster vector with icet [4], using the cluster-vector
difference measure of van de Walle et al. [5].

* fcc: `x_Mo` = 0.05 ... 0.50 (5 at.% steps)
* bcc: `x_Mo` = 0.20 ... 0.50 (5 at.% steps)
* 40 atoms per cell -- every 5 at.% increment is exactly representable,
  and the cell stays affordable for production UMA calculations
* pair cutoff 5.0 A, triplet cutoff 3.5 A, 30000 Monte Carlo steps
* **two independently seeded replicates** per lattice/composition

The replicates matter scientifically: **PR3 does not claim any SQS is the
uniquely optimal or physically preferred random-alloy realization.** A
finite SQS is one sample of a structural motif; carrying more than one
keeps that visible downstream.

Seeds are derived deterministically by SHA256 from (project seed,
"sqs", lattice, composition, replicate) -- never from Python's
process-randomized `hash()`. Combined with the recorded icet/package
versions in each structure's provenance, this gives expected
reproducibility under the pinned environment; PRESAGE does not claim
stronger cross-platform bitwise reproducibility than third-party
stochastic numerical software (icet's simulated annealing, BLAS/LAPACK,
etc.) can independently guarantee.

**Quality scalar:** icet exposes the *generated* cluster vector through
its public API (`ClusterSpace.get_cluster_vector`), which PRESAGE records
in full. The *ideal random target* vector is reachable only through a
private helper (`_get_sqs_cluster_vector`), so PR3 stores no scalar "SQS
quality" rather than depending on a private API for reporting.

### 4.3 Ordered intermetallic anchors

The equilibrium Ni-Mo system contains well-characterized Ni-rich and
equiatomic ordered phases [6, 7]:

| phase | x_Mo | Strukturbericht | structure |
| --- | ---: | --- | --- |
| Ni4Mo | 0.20 | D1a | body-centred tetragonal, I4/m |
| Ni3Mo | 0.25 | D0a | orthorhombic, Pmmn (Cu3Ti type) |
| NiMo | 0.50 | (delta) | orthorhombic, P2_12_12_1 |

These are included as *anchors*: even when a deposit is disordered, the
ordered phases are the thermodynamically meaningful reference points of
the same composition range, and short-range order toward them is commonly
discussed in the Ni-Mo literature.

**Crystallographic provenance.** PRESAGE never invents coordinates. Each
anchor is recovered from the AFLOW Library of Crystallographic Prototypes
[8, 9] as packaged with the locally installed pymatgen -- no network
access and no Materials Project API. For each phase PRESAGE verifies the
reduced composition and the expected space group before accepting the
structure, and records the AFLOW label, Strukturbericht designation,
space group, prototype tags, and pymatgen version.

* **Ni4Mo** is recovered directly from AFLOW prototype
  `AB4_tI10_87_a_h` (D1a, tI10, I4/m), which is already stored with Ni
  and Mo species. Its reference lattice and internal coordinates are
  preserved exactly.
* **Ni3Mo** is recovered from AFLOW prototype `A3B_oP8_59_bf_a` (D0a,
  oP8, Pmmn), which the library stores under its type-representative
  species as beta-Cu3Ti. PRESAGE substitutes Cu -> Ni and Ti -> Mo,
  preserving the fractional coordinates and cell shape exactly, and then
  rescales the cell **isotropically** to the interpolated Ni-Mo atomic
  volume, because the stored lattice parameters are those of Cu3Ti rather
  than Ni3Mo. Both the substitution and the rescaling are recorded in
  provenance, and the rescale is a starting-geometry choice only.
* **NiMo (delta)** is **not present** in the AFLOW prototype library
  packaged with the installed pymatgen. The delta phase is a large, low
  symmetry P2_12_12_1 cell [6], and the packaged 288-entry library
  contains no such AB prototype. PRESAGE therefore **omits the anchor and
  records an explicit `ordered_phase_prototype_unavailable` generation
  issue** rather than inventing coordinates or silently substituting an
  unrelated AB structure (for example a B2 cell, which would be
  scientifically wrong for this phase). Recovering delta-NiMo from an
  authoritative offline source is deferred to a later PR.

### 4.4 Nonequilibrium / distorted variants and melt-quench precursors

Electrodeposited films are commonly metastable, strained, nanocrystalline
or amorphous rather than ideal equilibrium crystals; amorphous and
nanocrystalline NiMo is a substantial part of the HER literature [2].
PR3 represents this in two ways.

**Distorted variants.** From a representative subset of crystalline
parents (the first SQS replicate of each lattice/composition, plus each
ordered anchor), PR3 derives four deterministic variants:

| variant | perturbation |
| --- | --- |
| `volume_compressed` | total cell **volume** scale 0.94 |
| `volume_expanded` | total cell **volume** scale 1.06 |
| `rattled` | Gaussian Cartesian displacement, sigma = 0.05 A |
| `strained_rattled` | fixed symmetric strain (max abs component 0.02) + sigma = 0.03 A rattle |

Volume scales are **total cell volume** scales (linear factor
`s^(1/3)`), with atomic positions scaled consistently, never raw per-axis
length scales. All variants preserve the parent's exact chemical
composition, carry no ASE constraints, and use recorded deterministic
seeds. They are deliberately off-equilibrium starting structures; **none
corresponds to a particular experimentally measured strain state.**

The SQS parent set is configurable without changing the modes.
`distortions.parent_sqs_replicate_indices` (optional) lists the SQS
replicate indices the same frozen modes are applied to, so several
INDEPENDENT disordered parents per lattice/composition can carry the
distortion descriptors. Omitted -- as in the frozen PR3 config -- it
resolves to exactly `[parent_sqs_replicate_index]`, the single-parent v1
behaviour. Ordered anchors are crystallographically unique and are
distorted once each, never once per SQS parent.

**Melt-quench precursors.** PR3 generates `melt_quench_precursor`
structures: 60-atom cubic cells (every 5 at.% increment exactly
representable) at `x_Mo` = 0.10 ... 0.40, two seeds each, built by
deterministic random sequential packing with a 2.0 A minimum periodic
separation, in a cell whose volume is `N * V_atom(x) * 1.08`.

**These are deliberately not called "amorphous."** No melt has been run,
and an un-melted randomized packing has no claim to amorphous structure.
They are randomized, low-overlap **starting configurations** intended for
a later HPC workflow: a **mandatory pre-relaxation / energy minimization
stage** before the high-temperature UMA molecular dynamics melt (random
packing alone can leave large residual forces even at a physically
sensible minimum separation -- this was confirmed by the PR3 local UMA
smoke test), followed by equilibration, controlled quench, and final
relaxation. **The production MD protocol -- including the pre-relaxation
criteria, melt temperature, timesteps, thermostat, and convergence
thresholds -- is frozen before HPC in PR5**; PR3 runs no molecular
dynamics or energy minimization of any kind.

## 5. Geometry initialization heuristic

Alloy starting cells interpolate elemental **atomic volume**, not lattice
constant:

```
V_Ni = a_Ni^3 / 4          (fcc)
V_Mo = a_Mo^3 / 2          (bcc)
V_atom(x) = (1 - x) * V_Ni + x * V_Mo

a_fcc(x) = (4 * V_atom(x))^(1/3)
a_bcc(x) = (2 * V_atom(x))^(1/3)
```

Interpolating atomic volume is the well-behaved choice when the parent
lattices differ (fcc Ni vs bcc Mo), since lattice constants of different
lattice types are not directly comparable.

**This is a neutral geometry-initialization heuristic only. It is not a
physical prediction of Ni-Mo alloy lattice parameters**, makes no
Vegard's-law claim, and is superseded by UMA cell relaxation.

## 6. Structure identity, deduplication, and validation

Structure IDs are the PR2 `PortableStructure` **exact-representation**
IDs (SHA256 over ordered species, positions, cell, PBC, constraints), not
symmetry fingerprints. The authoritative serialization is the PR2
portable JSON, which self-validates its ID on load; the EXTXYZ twin is a
convenience artifact.

**Deduplication policy.** PR3 removes **exact** duplicate structure IDs
only, and records each dropped duplicate as a generation issue. It
deliberately does **not** run `StructureMatcher` (or any symmetry-aware
collapse) over the ensemble: different lattice families, different SQS
realizations, controlled strains, and rattled variants are *intentionally
distinct hypotheses* even when a symmetry matcher would consider them
related. Physically informed deduplication belongs after relaxation, in a
later PR.

**Bulk structures carry no ASE constraints.** Surface slabs in PR4 will
use a single consolidated `FixAtoms` constraint where appropriate.

Every structure must pass deterministic validation before it is written:
only Ni/Mo species, positive atom count, full 3D periodicity, positive
finite cell volume, finite positions, exact ID round-trip through the PR2
representation, zero constraints, exact realized-vs-target composition,
unique ID, and a minimum periodic pair distance above configured
per-family thresholds. Failures are recorded as issues and the structure
is excluded -- never silently discarded, never silently kept.

## 7. Separation from HER performance outcomes

**No HER performance outcome was read, derived, used, or inspected in
PR3.** The generator reads exactly one column from the curated PR1
table -- `presage_experiment_id` -- by explicit column projection, so
`eta_100`, overpotential, stability, Tafel slope, ECSA-derived
performance, and any BO objective are not merely unused but never loaded.
PR1 already excluded such labels from the curated table by design.

The bulk structure ensemble is therefore defined entirely independently
of retrospective catalyst performance, which is what makes any later
evaluation against those outcomes meaningful rather than circular.

## 8. What PR3 deliberately does not do

* No bath-to-solid composition inference.
* No composition weighting, prior, or posterior.
* No surfaces, slabs, defects, or adsorbates (PR4+).
* No descriptors, formation energies, energy above hull, or scoring.
* No molecular dynamics; no UMA production calculations.
* No Bayesian optimization and no HPC/Slurm orchestration.

## References

Items 1 and 2 are the electrodeposition/HER reviews that motivate the
structural breadth of this ensemble. Items 3-9 are the methodological and
crystallographic sources for the generation machinery.

1. X. Wen et al., "Electrodeposition of NiMo alloys and composite
   coatings: A review and future directions", *Journal of Manufacturing
   Processes* (2024). DOI: `10.1016/j.jmapro.2024.03.099`
2. Zhang et al., "Recent progress in NiMo-based amorphous alloys for
   electrocatalytic hydrogen evolution reaction", *Transactions of
   Nonferrous Metals Society of China* **34** (2024) 26-49.
   DOI: `10.1016/S1003-6326(23)66380-0`
3. A. Zunger, S.-H. Wei, L. G. Ferreira, J. E. Bernard, "Special
   quasirandom structures", *Physical Review Letters* **65** (1990) 353.
   DOI: `10.1103/PhysRevLett.65.353`
4. M. Angqvist et al., "ICET -- A Python Library for Constructing and
   Sampling Alloy Cluster Expansions", *Advanced Theory and Simulations*
   **2** (2019) 1900015. DOI: `10.1002/adts.201900015`
5. A. van de Walle et al., "Efficient stochastic generation of special
   quasirandom structures", *Calphad* **42** (2013) 13-18.
   DOI: `10.1016/j.calphad.2013.06.006` (the cluster-vector difference
   measure used by icet's SQS annealing)
6. C. B. Shoemaker, D. P. Shoemaker, "The crystal structure of the delta
   phase Mo-Ni", *Acta Crystallographica* **16** (1963) 997 -- the
   orthorhombic P2_12_12_1 delta-NiMo phase.
7. Ni-Mo ordering and phase equilibria: the equilibrium Ni-rich ordered
   phases Ni4Mo (D1a, I4/m) and Ni3Mo (D0a, Pmmn) together with delta
   NiMo are standard features of the assessed Mo-Ni binary phase diagram;
   see e.g. T. B. Massalski (ed.), *Binary Alloy Phase Diagrams*, 2nd ed.,
   ASM International (1990), and D. Harker's determination of the
   Ni4Mo (MoNi4) structure, *Journal of Chemical Physics* **12** (1944)
   315.
8. M. J. Mehl et al., "The AFLOW Library of Crystallographic Prototypes:
   Part 1", *Computational Materials Science* **136** (2017) S1-S828.
   DOI: `10.1016/j.commatsci.2017.01.017`
9. D. Hicks et al., "The AFLOW Library of Crystallographic Prototypes:
   Part 2", *Computational Materials Science* **161** (2019) S1-S1011.
   DOI: `10.1016/j.commatsci.2018.10.043`

Bibliographic details for items 1-2 are as supplied in the PR3
specification; items 3-9 are standard methodological and crystallographic
sources. Page-level details should be re-verified against the publisher of
record before any external publication.
