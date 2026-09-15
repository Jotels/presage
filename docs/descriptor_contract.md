# PRESAGE Descriptor Contract

Every descriptor PRESAGE is willing to compute from the production campaign
is declared in `src/presage/campaign/descriptors.py` and written to
`data/campaigns/<name>/descriptor_contract.json` at plan time. Formulas are
frozen **now**, before any result exists, and no weight is ever fitted to
experiment.

`presage campaign extract-descriptors --root <plan>` prints the contract.

---

## Safety classes

Every descriptor carries one, and the class is the first thing to read:

| class | meaning |
| --- | --- |
| **`reference_safe`** | A same-task, same-composition, same-cell difference. No external reference enters, so the number means what it says. |
| **`task_consistent_proxy`** | Uses a reference derived entirely within one task, but the reference is a model proxy rather than a rigorous thermodynamic potential. Comparable within this campaign; not a literature thermodynamic quantity. |
| **`relative_only`** | Contains an unknown, species-dependent reference offset that cancels only between structures with the **same added stoichiometry**. Never an absolute binding energy. |
| **`undefined_without_reference`** | Deliberately not computed. Declared so the omission is explicit and reviewable rather than silently missing. |

---

## The two hard rules

**1. An OC25 energy is never subtracted from an OMat energy.** They are
different heads trained against different DFT references; their difference
is not a physical quantity. `validate_descriptor_contract()` rejects any
declaration whose energy terms span both tasks, and the campaign audit runs
that validation against both the code and the written JSON.

**2. No absolute adsorption or CHE free energy is invented.** See the final
section.

Every descriptor also records its source node IDs, source task(s), formula,
units, reference class and — when unavailable — the reason.

---

## Bulk descriptors (OMat only)

### `omat_relaxed_energy_eV_per_atom` — `task_consistent_proxy`
```
E_relaxed / N
```
Absolute UMA/OMat total energy per atom. Meaningful only as an internally
consistent model energy: not a formation energy, not comparable to any
other level of theory.

### `omat_relaxation_release_eV_per_atom` — `reference_safe`
```
(E_initial_single_point - E_relaxed) / N
```
Energy released relaxing one hypothesis from its generated geometry. Same
structure, same composition, same task — no reference enters at all. This
is why Stage A schedules an initial single point alongside every
relaxation.

### `omat_elemental_mixing_energy_eV_per_atom` — `task_consistent_proxy`
```
E_alloy/N - (1 - x_Mo)·e_Ni_fcc_omat - x_Mo·e_Mo_bcc_omat
```
A mixing/formation **proxy** against the relaxed OMat elemental endpoints.

> This is **not** a Materials Project hull energy and **not** an energy
> above hull. No MP energy mixing, no MP corrections, no competing-phase
> hull construction. The name says `elemental_mixing_energy` precisely so
> it cannot be mistaken for one.

### `omat_fcc_vs_bcc_preference_eV_per_atom` — `reference_safe`
```
mean(E_fcc_sqs/N) - mean(E_bcc_sqs/N)
```
Lattice preference at one exact x_Mo, from relaxed SQS replicates. Both
replicates are aggregated transparently — mean *and* spread are recorded,
never a silently picked winner. Reported only where both lattice families
exist at that composition.

### `omat_ordered_vs_disordered_preference_eV_per_atom` — `reference_safe`
```
E_ordered/N - mean(E_disordered_sqs/N)
```
Ni4Mo at x_Mo = 0.20 and Ni3Mo at x_Mo = 0.25, against the relaxed
disordered crystalline reference at the **same exact composition and task**.

### `omat_distortion_relaxation_penalty_eV_per_atom` — `reference_safe`
```
(E_distorted_relaxed - E_reference_relaxed) / N
```
How far a relaxed nonequilibrium hypothesis sits above the relaxed
crystalline reference at the same composition. Distorted hypotheses that
relax back into a similar minimum are a legitimate result and are never
deduplicated away; a duplicate final structure ID is recorded as a
diagnostic.

### `omat_distortion_recoverability_eV_per_atom` — `reference_safe`
```
(E_distorted_initial_single_point - E_distorted_relaxed) / N
```

### `omat_melt_quench_excess_energy_eV_per_atom` — `reference_safe`
```
E_melt_quenched_final/N - E_best_crystalline_reference/N
```
Excess energy of a **completed** melt-quenched candidate over the
lowest-energy successfully relaxed crystalline OMat hypothesis at the same
exact x_Mo. The identity of the chosen crystalline reference is recorded
alongside the value. Only defined once pre-relax, melt, quench, hold and
post-relax have all succeeded.

---

## OC25 bulk reference track

### `oc25_bulk_reference_proxy_eV_per_atom` — `task_consistent_proxy`
```
E_oc25_single_point(OMat-relaxed geometry) / N
```
OC25 single points evaluated on the exact OMat-relaxed crystalline
geometries, giving OC25-consistent reference energies for the surface
proxies below.

> Geometry transfers between tasks; total energies do not. These are **not**
> OMat bulk thermodynamics, and they never overwrite the primary OMat bulk
> descriptors.

---

## Surface / interface descriptors (OC25 only)

### `oc25_segregation_energy_eV` — `reference_safe`
```
E_relaxed_segregated - E_relaxed_bulk_like_parent
```
PR4 segregation variants are internal species swaps, so composition and
cell are identical to the parent by construction. Computed only when that
is verified on the production structures.

### `oc25_dry_volmer_reaction_energy_eV` — `reference_safe`
```
E_relaxed_dry_final - E_relaxed_dry_initial
```
H₂O\* → H\* + OH\* on one surface. Both members share one parent, one cell
and an identical elemental composition, so this is a genuine reaction
energy at this level of theory — electronic energy only, no zero-point or
entropy term.

### `oc25_solvated_volmer_reaction_energy_eV` — `reference_safe`
```
E_relaxed_solvated_final - E_relaxed_solvated_initial
```
Same, in an explicit-water **precursor** environment, with byte-identical
spectator water between the two members before relaxation. Not a solvation
free energy: the solvent is unequilibrated.

### `oc25_raw_attachment_delta_E_eV` — `relative_only`
```
E_relaxed_adsorbate_state - E_relaxed_dry_parent
```
Raw parent-relative attachment energy for H / O / OH.

> It contains an **unknown species-dependent reference offset**, so it is
> comparable across surfaces only between states with the **same added
> stoichiometry**. It is deliberately not named adsorption energy, ΔG_H, or
> any CHE quantity, because it is none of those.

### `oc25_oxygen_coverage_attachment_proxy_eV` — `relative_only`
Parent-relative energy recorded **together with ΔN_O**. Only like oxygen
stoichiometries may be compared directly; any per-oxygen normalization
still carries the unknown O reference offset, which is retained explicitly
rather than absorbed.

### `oc25_vacancy_formation_proxy_eV` — `task_consistent_proxy`
```
E_vacancy - E_parent + mu_species_oc25_reference_proxy
```
The removed-species chemical potential comes entirely from the OC25
bulk-reference track (never from OMat), so the expression is
task-consistent — but an elemental reference is not the true chemical
potential of that species in an alloy. Hence **proxy**.

### `oc25_elemental_reference_excess_eV_per_A2` — `task_consistent_proxy`
```
(E_slab - n_Ni·e_Ni_oc25_ref - n_Mo·e_Mo_oc25_ref) / (2A)
```
> Deliberately **not** called a surface energy. Alloy chemical potentials
> are not uniquely determined by elemental references, so this is an
> elemental-reference *excess* per unit area, useful for ranking within
> this campaign only. Every term is OC25.

### `oc25_relaxed_structural_descriptors` — `reference_safe`
A deliberately compact set, not hundreds of arbitrary numbers: RMS
displacement from the materialized starting geometry, surface rumpling,
top-layer composition, selected local coordination, nearest
adsorbate–metal distance, Volmer O–H and H–surface distances, realized
water density, final maximum force and convergence metadata. No energies,
so no reference question arises.

---

## NEB barrier proxies (Stage G, OC25)

### `oc25_dry_volmer_forward_barrier_eV` / `..._reverse_barrier_eV` — `reference_safe`
```
forward = max(E_path) - E_initial
reverse = max(E_path) - E_final
```
> OC25 **electronic-energy** barrier proxies along a converged NEB path.
> Not experimental activation free energies: no zero-point energy, no
> entropy, no tunnelling, no potential dependence. A non-converged NEB is
> recorded as a first-class result.

---

## Deliberately undefined: absolute adsorption and CHE

These are declared with `availability: undefined_without_reference` and a
stated reason, rather than being silently absent:

- `delta_E_H_adsorption_eV`
- `delta_G_H_eV`
- `delta_G_OH_eV`
- `delta_G_O_eV`
- `che_limiting_potential_V`

**Why.** An absolute adsorption or computational-hydrogen-electrode
quantity requires a task-consistent **atomic-reference convention for
OC25** that has not been independently validated and frozen in this
repository. Current FAIR catalyst-energy guidance requires such a scheme,
and PRESAGE does not have one it can defend.

**What PRESAGE will not do to fill the gap:**

- not patch it with **OMOL molecular energies**;
- not inject **OC20 atomic-reference constants** into OC25;
- not smuggle in an **experimental water formation energy**;
- not quietly convert an electronic-energy descriptor into a Gibbs free
  energy.

Use `oc25_raw_attachment_delta_E_eV` instead, and only between states with
the same added stoichiometry.

This is deliberate. The first production campaign exists to generate
trustworthy raw physics, not false precision. When a reference convention
is separately proposed, reviewed and frozen, these descriptors can be
switched on — and the plan will record exactly which convention was used.
