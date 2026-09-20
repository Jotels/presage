# PRESAGE Geometry Analysis Contract (Layer A)

The production campaign turned a label-blind Ni–Mo hypothesis ensemble into
relaxed atomistic structures. **Layer A** turns those structures into an
explicit, reproducible table of *direct structural measurements*:

```
production-v2 relaxed structures
        |
        v
direct structural measurements        <- THIS document
        |
        v
frozen geometry feature basis
```

A later stage combines this basis with synthesis physics (bath composition,
temperature, current, voltage, time, charge) to derive candidate
descriptors. Experimental HER outcomes are unsealed only after that.

```
presage analysis extract-geometry \
    --plan-root   <campaign plan> \
    --results-root <runtime results> \
    --surface-config configs/surface_ensemble_v2.yaml \
    --output      <analysis output>
```

`presage analysis geometry-contract` prints every feature, its units, what
it measures and where it applies.

---

## What this stage is, and is not

It is implemented in `src/presage/analysis/` — deliberately separate from
`presage.campaign`, whose frozen descriptor extraction is unchanged by any
of this.

| | |
| --- | --- |
| UMA inference | **none** — no model is loaded, no GPU is used |
| Energies | **no energy value is used** — `node_result.json` is parsed with the ordinary `NodeResult` model, which carries an `energy_eV` field, but no code path reads it, it enters no feature, and the input fingerprint projects it away. So nothing here can drift into an adsorption energy or a CHE limiting potential |
| Synthesis / recipe variables | **none** — they belong to the next stage |
| Experimental outcomes, `eta_100`, BO rewards | **never opened** |
| Cross-task OMat/OC25 operations | **none** — there are no energy operations at all |
| Fitting, polynomial expansion, physics scores | **none** — these are measurements |

`geometry_manifest.json` asserts this as machine-readable flags:
`experiment_table_read`, `her_performance_labels_used`,
`recipe_variables_used`, `uma_calculations_performed`,
`energies_used_in_features`, `energies_used_in_input_fingerprint` — all
`false` — and `label_blind: true`. The energy flags are deliberately about
*use*, not about which bytes a JSON parser touched.

---

## Which nodes become rows

One row per **successfully relaxed** workflow hypothesis:

```
bulk_relax  melt_post_relax  surface_root_relax  surface_derived_relax  interface_relax
```

Everything else is excluded by construction: materializations, single
points, the production lattice resolver, melt/quench MD, pre-relaxations
and descriptor-extraction nodes. A node whose state is not `success` never
becomes a row **even when a partial structure sits on disk** — a
`not_converged` relaxation writes its last geometry so a human can inspect
it, and that geometry is not a relaxed hypothesis.

`geometry_manifest.json` records `n_nodes_considered`, `n_rows_emitted`,
`n_nodes_excluded` and `excluded_by_node_kind_and_state`.

Three structure classes carry the applicability rules:

| class | node kinds | periodicity |
| --- | --- | --- |
| `bulk` | `bulk_relax`, `melt_post_relax` | 3-D periodic |
| `surface` | `surface_root_relax`, `surface_derived_relax` | slab, vacuum along the normal |
| `interface` | `interface_relax` | slab plus adsorbates / oxygen / explicit water |

---

## Provenance

Every row carries `node_id`, `hypothesis_key`, `node_kind`, `stage`,
`task_name`, `family`, `subtype`, `facet_label`, `nominal_x_Mo`,
`reaction_pair_id`, `reaction_role`, `calculation_mode`,
`resolved_calculation_id`, `final_structure_id`, `start_structure_id`,
`start_structure_node_id`, `materialization_node_id` and
`root_materialization_node_id`.

**No absolute filesystem path is scientific identity.** The manifest
fingerprints the runtime inputs deterministically instead: relative paths
only, sorted, hashed. Node results are first projected onto their
scientific fields, so hostnames, Slurm IDs, wall times and timestamps never
enter the fingerprint — and neither do energies, because this stage does
not read them.

The surface ensemble config is **hash-checked against the campaign
manifest** before anything is measured. Layer membership depends on
`constraints.layer_tolerance_A`; measuring layers under a different
tolerance than production materialized them with would silently regroup
atoms, so a mismatch is refused (`SurfaceConfigMismatchError`) rather than
absorbed.

---

## Start / final matching

Displacement and layer tracking compare a relaxation against **its own**
starting structure. A materialization node can emit several labelled
members at once — a dry Volmer initial/final pair, a solvated
clean/initial/final set, a solvent pack — so the member is selected **by
hypothesis-key label**, never by position. `produced_structure_ids[0]` is
used only when the producer emitted exactly one structure. A multi-member
producer that offers no label for this child raises rather than guessing;
the row records the refusal and leaves the dependent cells null.

This is the same rule `runner.resolve_node_input` uses to decide what a
node consumed and `campaign.extract._Index.start_atoms` uses in Stage F. It
is stated once in `presage.campaign.lineage`, and a test asserts the
analysis and Stage F agree on every start structure of the executed test
campaign.

Stage-A bulk relaxations read a structure from the PR3 bulk ensemble, which
lives outside the results tree. Without `--bulk-root` there is simply no
source to read; that is recorded as
`displacement_reference_status = no_start_structure_source` and is **not**
an issue.

### Correspondence is asserted, never re-derived

Before any displacement is computed, start and final must agree on atom
count, element-by-element species order, periodicity and cell.
`displacement_reference_status` records the outcome:

| value | meaning |
| --- | --- |
| `matched` | displacement is defined |
| `cell_changed` | the cell moved — expected under `relax_cell`, where Cartesian displacement would mix homogeneous strain with internal rearrangement |
| `atom_count_mismatch`, `species_order_mismatch`, `pbc_mismatch` | a real data problem; an issue is recorded |
| `start_structure_unavailable`, `start_structure_ambiguous` | the reference could not be resolved; an issue is recorded |
| `no_start_structure_source` | the reference lives outside the supplied inputs; not an issue |

PRESAGE does **not** re-derive a correspondence here — no Hungarian
assignment, no `StructureMatcher`, no sorting by position. Where the stored
ordering does not already correspond, the honest answer is that the
displacement is unavailable.

Displacement uses the **minimum image** along the periodic directions only
(`ase.geometry.find_mic`). A raw coordinate difference would report roughly
one cell vector of motion for an atom that crossed a boundary while barely
moving.

---

## Bulk packing: where a density is meaningful

`cell_volume_A3`, `volume_per_metal_atom_A3` and
`metal_number_density_A3_inv` are emitted **only** for structures that are
periodic in all three directions *and* contain no non-metal atoms.

A slab's cell is mostly vacuum. Reporting its cell volume as a material
volume would make every surface look implausibly dilute, so slabs get
`null` — never a misleadingly small number. Slabs instead carry
`surface_area_A2` (the in-plane cell area), which bulk cells do not.

*Limitation.* A 3-D periodic cell containing an internal void would still
report a density. The campaign contains no such class by construction
(bulk cells are dense crystalline or melt-quenched), but nothing in the
code detects one.

---

## Periodic neighbours: order, not bonds

`Atoms.get_all_distances(mic=True)` compares only the atoms **stored** in
the cell. A one-atom fcc primitive cell has twelve nearest neighbours,
every one of them a replica of the single stored atom, and
`get_all_distances` reports exactly one distance: zero. Every neighbour
quantity here is therefore built on ASE's periodic neighbour list, which
enumerates images. `tests/test_analysis_neighbours.py` pins that case
directly.

**The search radius is not a bond cutoff.** PRESAGE has no independent
physical bond-length criterion for Ni–Mo, so none is invented. The radius
is a numerical collection window, expanded through a fixed deterministic
sequence — 6.0, 9.0, 13.5, 20.25, 30.0 Å (factor 1.5, capped at 30 Å) —
until the requested statistic is fully determined:

* every metal centre has at least **12** metal neighbours, and
* every metal centre sees at least one neighbour of each metal species
  actually present (so the species-resolved distances below are defined for
  every centre).

Only the **order** of the collected distances is then used, never whether a
distance falls inside or outside the window, so the reported statistics do
not depend on which radius happened to be needed. A test asserts exactly
that. `metal_neighbour_search_radius_A` records the radius and
`metal_neighbour_order_status` says whether the order was determined; if
the expansion is exhausted, an issue is recorded and the affected
statistics stay null rather than being computed over a truncated shell.

Both of those are **diagnostics, not features**. The radius is a property
of the search — which window the expansion happened to need — not of the
material, and the statistics it produces are provably independent of it.
It is excluded from `all_features()` and from `n_feature_columns`, listed
under `diagnostic_columns` in the manifest, and **must not be handed to the
later descriptor search as candidate physics.**

Slabs are handled correctly: periodic in-plane, non-periodic through the
vacuum.

### k-nearest-neighbour chemistry, tie-averaged

`local_x_Mo_nn6_mean/std` and `local_x_Mo_nn12_mean/std` are the Mo
fraction among each metal centre's 6 or 12 nearest metal neighbours,
summarized over centres (population standard deviation, `ddof=0`).
`top_layer_local_x_Mo_nn6_mean` and `top_layer_local_x_Mo_nn12_mean` are
the same statistic restricted to top-layer centres.

These are **k-nearest-neighbour chemical environments, not coordination
numbers.** No bond is established, nothing is counted within a cutoff, and
no shell is identified. The names say `nn6` / `nn12` for that reason.

**Degenerate shells are averaged, not cut.** In an ideal fcc crystal all
*twelve* first-shell neighbours are exactly equidistant, so "the nearest
six" is not a physically defined set — which six you get depends on how the
atoms happen to be ordered in storage. Distances are unaffected (tied
neighbours have equal distances), but a chemical fraction is not: the same
structure could report a different local chemistry after a harmless
reordering. So with `d_k` the k-th nearest distance and the *boundary
group* every neighbour numerically equal to it:

```
m = neighbours strictly closer than the boundary group
r = k - m
x = (member among those m  +  r * member fraction of the whole boundary group) / k
```

The effective weight is exactly `k`, and the value depends only on geometry
and chemistry. With no degeneracy the boundary group is a single neighbour
and this reduces exactly to the plain nearest-k fraction.

"Numerically equal" uses `NEIGHBOUR_DISTANCE_TIE_TOLERANCE_A = 1e-6 Å`.
That is a float-comparison tolerance and nothing else — it never decides
whether an atom *is* a neighbour. It is sized against the data: positions
round-trip through `PortableStructure` at `1e-8 Å`, so genuinely
equidistant neighbours can disagree in the 8th decimal, while distinct
shells in these materials are ~0.4 Å apart (fcc Ni: 2.49 → 3.52 Å).

Species-resolved nearest distances — `nearest_Ni_to_Ni_*`,
`nearest_Ni_to_Mo_*`, `nearest_Mo_to_Ni_*`, `nearest_Mo_to_Mo_*` — are the
distance from each centre of one species to its nearest atom of the other,
summarized over centres. **An absent species yields `null`, never zero:** a
pure-Ni slab has no Mo-specific distance, and reporting 0 Å would be a
fabricated contact.

---

## Surface layers: membership comes from the pristine slab

Layer membership is a property of the slab **as built**. Resolving it on a
structure that has already been relaxed is unreliable: a top layer that
rumples by more than `layer_tolerance_A` splits into several detected
z-levels, and no equal-group coalescing can put those back together. (On
the real production-v2 results this affects 130 derived and interface
slabs — every one of them built on an already-relaxed parent.)

The membership is therefore taken from the **pristine root slab** — the
root materialization's own output, before any relaxation — and carried
forward along the ancestry by a **verified** atom-index map. This is what
`geometry_manifest.json` records under `surface_layer_policy`
(`primary_membership_source`, `intended_layer_count_source`,
`membership_propagation`, `fallback`):

```
pristine root slab --(relaxation: same count, species, cell)--> relaxed root
relaxed root --(materialization: metal positions verified unchanged)--> derived start
derived start --(relaxation)--> derived final
```

Every derived materialization builds on a copy of the relaxed parent:
segregation swaps chemical symbols, a vacancy deletes exactly one metal
atom, adsorbate/oxygen/water states append non-metals. In each case the
surviving metal **coordinates** are carried over untouched, so the
correspondence is *proven by matching positions in order* rather than
assumed from an ordering convention. If the match fails, the trace is
abandoned rather than applied to the wrong atoms.

`layer_provenance_status` records which route produced the membership:

| value | meaning |
| --- | --- |
| `tracked_from_pristine_root_slab` | primary route, as above |
| `tracked_from_own_start_structure` | the trace could not be verified, so layers were resolved on this node's own materialized start — which was itself built on an already-relaxed parent, so an atom that rumpled past the tolerance may sit in a different layer than it did as built. A **warning** issue is recorded. |
| `not_applicable_bulk` | bulk cells have no surface layers |
| `layer_resolution_failed`, `root_materialization_not_found`, `start_correspondence_unavailable`, `slab_ancestry_too_deep` | layer-dependent columns are null; an **error** issue is recorded |

The tracked indices are then evaluated in the **relaxed** structure, so
rumpling is measured rather than allowed to reclassify a layer.

### Intended layer count, and stepped surfaces

`intended_metal_layer_count` comes from the root slab materialization's
frozen recipe (`size[2]`), which `layer_count_source` labels
`root_materialization_recipe_size`. It is passed to
`resolve_layers(..., n_expected=...)`, whose `coalesce_layers` merges the
several terrace z-levels a **stepped** surface produces per crystallographic
layer. Naive z clustering is never used; `raw_metal_z_levels_at_layer_source`
exposes the pre-coalescing level count so a terraced slab is visible.

### Ordered slabs declare no layer count — read their layers differently

`ordered_root_slab` recipes declare no `size`: pymatgen sizes those slabs by
`min_slab_size_A`, and production itself resolved their layers by plain
z-level detection. `layer_count_source` is then `detected_metal_z_levels`,
and a **warning** issue is recorded on every affected row.

This matters. On production-v2, ordered-root descendants resolve into
roughly 16 thin z-levels of ~7 atoms spaced ~0.6 Å apart, where ASE-built
slabs give 5 crystallographic layers of 16 atoms spaced ~1.9 Å apart. A
"top layer" on an ordered slab is therefore a **thin sub-level, not a
close-packed plane**.

> **Layer-dependent columns must not be pooled across the two
> `layer_count_source` populations.** Stratify on that column, or restrict
> to `root_materialization_recipe_size`.

### The reference plane

`top_metal_plane_z_A` is the **mean z of the tracked top-layer metal atoms
in the relaxed structure**. It is stated explicitly because every
`*_height_above_top_metal_plane_*` column is measured from it. Those are
signed geometric heights. They are **not** adsorption energies, binding
energies or catalytic free energies.

---

## Adsorbate and interface geometry

`H_nearest_metal_*`, `O_nearest_metal_*` and the species-resolved
`H_nearest_Ni_mean_A`, `H_nearest_Mo_mean_A`, `O_nearest_Ni_mean_A`,
`O_nearest_Mo_mean_A` use the same periodic neighbour machinery.

`nearest_OH_distance_mean/min/max_A` is, for each **H** atom, the distance
to its nearest **O** atom, summarized over H atoms. **No molecular
connectivity is inferred.** It is called a *nearest O–H distance*, never an
O–H bond length: the maximum is informative precisely because it marks H
atoms far from any oxygen, such as an adsorbed H under a water film.

`H_areal_density_A2_inv` and `O_areal_density_A2_inv` are atoms per unit
**slab area**. They are not volumetric densities and not coverages in
monolayers, and `O_areal_density_A2_inv` is not a water density.

---

## No electrochemical energy claims

This stage computes no `delta_G_H`, no CHE limiting potential, no
potential-dependent adsorption free energy, no `U` correction and no
absolute H/O/OH adsorption energy. The production descriptor contract
(`docs/descriptor_contract.md`) deliberately leaves those undefined until a
separately reviewed OC25 atomic-reference convention exists, and geometry
does not create one.

---

## Missingness versus issues

**Null is the normal answer** when a feature is undefined for a structure:

* a clean slab has no H and no O;
* a pure-Ni slab has no Mo-specific nearest-neighbour distance;
* a bulk cell has no top layer and no surface area;
* a slab has no material density, because its cell is mostly vacuum;
* a `relax_cell` relaxation has no well-defined Cartesian displacement.

None of these is an issue and **none of them is ever a zero**.

`geometry_issues.csv` is for actual structural or data problems:

| code | severity |
| --- | --- |
| `final_structure_unavailable` | error |
| `start_structure_unavailable` | error |
| `start_structure_ambiguous_multi_member` | error |
| `start_final_atom_count_mismatch` / `start_final_species_order_mismatch` / `start_final_pbc_mismatch` | error |
| `start_final_cell_changed_unexpectedly` | error |
| `surface_layer_resolution_failed` | error |
| `surface_layers_need_start_structure` | error |
| `root_materialization_not_found` / `slab_ancestry_too_deep` | error |
| `insufficient_periodic_metal_neighbours` / `insufficient_periodic_nonmetal_neighbours` | error |
| `surface_layers_fell_back_to_own_start_structure` | warning |
| `ordered_root_slab_declares_no_layer_count` | warning |
| `unexpected_species` | warning |

Species outside Ni/Mo/H/O are counted in `n_other_species`, listed in
`other_species_json` and reported as a warning — never silently discarded.

---

## Output contract

```
<output>/
    geometry_features.csv        # wide: one row per relaxed hypothesis
    geometry_features.parquet
    geometry_manifest.json       # written last; pins the artifacts above
    geometry_issues.csv
```

`geometry_manifest.json` is the directory's **completion marker**, so the
writer removes any existing one *before* replacing the first artifact. A
run that fails partway therefore leaves a directory with no marker — which
is what "incomplete, safe to regenerate" has to look like — instead of a
half-overwritten table still vouched for by a stale manifest. This is the
same discipline PR2 uses for `result.json` and the campaign plan uses for
`campaign_manifest.json`. A normal rerun simply overwrites.

Rows are sorted by `hypothesis_key`, then `node_id`. The column order is
the declared `GeometryRow` schema. Re-running against the same inputs
reproduces the table and the fingerprints exactly; only
`generated_at` differs.

---

## Limitations

1. **Layer comparability.** See the ordered-slab section above. This is the
   single most important caveat in the table.
2. **Bulk start geometries.** Without `--bulk-root`, Stage-A bulk
   relaxations have no starting structure available, so their displacement
   columns are null. Even with it, `bulk_relax` and `melt_post_relax` use
   `relax_cell`, so Cartesian displacement stays undefined by design.
3. **Internal voids.** A 3-D periodic cell with a void would still report a
   density (see above).
4. **Atom correspondence** is asserted from stored ordering, never
   re-derived. A materializer that reordered atoms would be refused, not
   silently matched.
5. **`top_metal_plane_z_A` assumes the surface normal is z**, which every
   slab in this campaign satisfies (`pbc = (True, True, False)`). A slab
   built along another axis would need an explicit normal.
6. **These are measurements, not physics.** Nothing here is normalized,
   weighted, combined or scored. That is the next stage's job, and it is
   the stage that may finally use synthesis variables.
