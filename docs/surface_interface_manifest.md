# PRESAGE Surface / Interface Hypothesis Manifest

Generated from the actual contents of `data/ensembles/surface` -- do not edit by hand.
The scientific reasoning behind these choices is in [`surface_interface_contract.md`](surface_interface_contract.md).

**Every structure in this ensemble is a HYPOTHESIS.** None of them is claimed to be the real electrodeposited Ni-Mo catalyst surface, and no HER performance outcome informed their construction.

- Generated at: 2026-09-14T17:57:56.333140+00:00
- Generation schema version: 1
- Project seed: 42
- Config: `configs/surface_ensemble.yaml`
- Config SHA256: `41ecc46c7dde267897e750446a391f34c827a221d010fdcc50a217d295543e68`
- PR3 bulk ensemble root: `data/ensembles/bulk`
- Preview geometry: **True**
- Primary task for every structure here: **oc25**
- OMat/OC25 cross-task energy differences allowed: **False**
- Experiment table read: **False**
- HER performance labels used: **False**
- UMA calculations performed: **False**

## Regeneration

```bash
uv run presage ensemble generate-surface \
    --bulk-root data/ensembles/bulk \
    --output data/ensembles/surface --force
uv run presage ensemble audit-surface --root data/ensembles/surface
uv run presage ensemble summary-surface --root data/ensembles/surface
```

## Totals

- Structures: **339**
- Adsorption sites catalogued: **86**
- Reaction (Volmer) pairs: **20**
- Explicit-water precursor states: **18**
- Atom-count range: **60-215**
- Minimum metal-metal distance across the ensemble: **2.486 A**
- Generation issues: **13**

## Structures by family

| family | count | subtypes | atoms (min-max) | min metal-metal A (min) |
| --- | ---: | --- | ---: | ---: |
| adsorbate_state | 120 | H_bridge_NiMo, H_hollow_Mo3, H_hollow_Ni2Mo, H_hollow_Ni3, H_hollow_Ni3Mo1, H_ontop_Mo, H_ontop_Ni, OH_ontop_Mo, OH_ontop_Ni, O_bridge_NiMo, O_hollow_Mo3, O_hollow_Ni2Mo, O_hollow_Ni3, O_hollow_Ni3Mo1, volmer_final, volmer_initial | 81-131 | 2.486 |
| clean_slab | 111 | Ni3Mo, Ni4Mo, bulk_like | 64-128 | 2.486 |
| explicit_water_precursor | 18 | solvated_clean, solvated_volmer_final, solvated_volmer_initial | 131-215 | 2.486 |
| oxygen_covered | 10 | O_high_coverage, O_low_coverage | 81-130 | 2.486 |
| segregation_variant | 56 | mo_rich_subsurface, mo_rich_top, mo_surface_enriched_swap, ni_rich_top, ni_surface_enriched_swap | 80-128 | 2.486 |
| stepped_surface | 8 | bulk_like, mo_rich_top | 60-60 | 2.524 |
| surface_vacancy | 16 | surface_vacancy_Mo, surface_vacancy_Ni | 79-127 | 2.486 |

## Structures by facet

| facet | count | lattice family |
| --- | ---: | --- |
| Ni3Mo(001) | 1 | ordered |
| Ni3Mo(010) | 2 | ordered |
| Ni3Mo(100) | 1 | ordered |
| Ni3Mo(101) | 13 | ordered |
| Ni3Mo(111) | 19 | ordered |
| Ni4Mo(001) | 11 | ordered |
| Ni4Mo(100) | 2 | ordered |
| Ni4Mo(101) | 2 | ordered |
| Ni4Mo(110) | 12 | ordered |
| Ni4Mo(111) | 2 | ordered |
| bcc(100) | 15 | bcc |
| bcc(110) | 36 | bcc |
| fcc(100) | 39 | fcc |
| fcc(110) | 21 | fcc |
| fcc(111) | 155 | fcc |
| fcc(211) | 8 | fcc |

## Structures by nominal parent x_Mo

| nominal parent x_Mo | count |
| --- | ---: |
| 0.00 | 12 |
| 0.05 | 9 |
| 0.10 | 20 |
| 0.15 | 9 |
| 0.20 | 88 |
| 0.25 | 52 |
| 0.30 | 56 |
| 0.35 | 16 |
| 0.40 | 34 |
| 0.45 | 16 |
| 0.50 | 25 |
| 1.00 | 2 |

The nominal parent x_Mo is the composition HYPOTHESIS the slab was built from. For defect structures it differs from the realized composition after atom removal; both are recorded separately.

## Segregation variants

Segregation variants preserve the total metal composition exactly -- they are internal swaps, not re-compositions -- and never touch the two chemically frozen bottom layers.

| segregation state | count | total x_Mo (min-max) | top-layer x_Mo (min-max) |
| --- | ---: | ---: | ---: |
| bulk_like | 185 | 0.000-1.000 | 0.000-1.000 |
| mo_rich_subsurface | 17 | 0.050-0.500 | 0.000-0.000 |
| mo_rich_top | 55 | 0.050-0.500 | 0.125-1.000 |
| mo_surface_enriched_swap | 2 | 0.250-0.250 | 1.000-1.000 |
| native_termination | 60 | 0.190-0.252 | 0.000-1.000 |
| ni_rich_top | 17 | 0.050-0.500 | 0.000-0.000 |
| ni_surface_enriched_swap | 3 | 0.200-0.250 | 0.000-0.000 |

## Ordered-phase terminations

| phase | facet | termination | shift | atoms | x_Mo | subtype |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Ni3Mo | Ni3Mo(001) | 0 | 0.1250 | 64 | 0.250 | Ni3Mo |
| Ni3Mo | Ni3Mo(010) | 0 | 0.0000 | 96 | 0.250 | Ni3Mo |
| Ni3Mo | Ni3Mo(010) | 1 | 0.2514 | 96 | 0.250 | Ni3Mo |
| Ni3Mo | Ni3Mo(100) | 0 | 0.0000 | 96 | 0.250 | Ni3Mo |
| Ni3Mo | Ni3Mo(101) | 0 | 0.1225 | 128 | 0.250 | Ni3Mo |
| Ni3Mo | Ni3Mo(101) | 0 | 0.1225 | 128 | 0.250 | mo_surface_enriched_swap |
| Ni3Mo | Ni3Mo(101) | 1 | 0.3725 | 128 | 0.250 | Ni3Mo |
| Ni3Mo | Ni3Mo(111) | 0 | 0.0000 | 128 | 0.250 | Ni3Mo |
| Ni3Mo | Ni3Mo(111) | 0 | 0.0000 | 128 | 0.250 | mo_surface_enriched_swap |
| Ni3Mo | Ni3Mo(111) | 0 | 0.0000 | 128 | 0.250 | ni_surface_enriched_swap |
| Ni3Mo | Ni3Mo(111) | 1 | 0.1211 | 128 | 0.250 | Ni3Mo |
| Ni4Mo | Ni4Mo(001) | 0 | 0.1000 | 90 | 0.200 | Ni4Mo |
| Ni4Mo | Ni4Mo(001) | 0 | 0.1000 | 90 | 0.200 | ni_surface_enriched_swap |
| Ni4Mo | Ni4Mo(001) | 1 | 0.3000 | 90 | 0.200 | Ni4Mo |
| Ni4Mo | Ni4Mo(100) | 0 | 0.1000 | 80 | 0.200 | Ni4Mo |
| Ni4Mo | Ni4Mo(100) | 1 | 0.3000 | 80 | 0.200 | Ni4Mo |
| Ni4Mo | Ni4Mo(101) | 0 | 0.1000 | 80 | 0.200 | Ni4Mo |
| Ni4Mo | Ni4Mo(101) | 1 | 0.3000 | 80 | 0.200 | Ni4Mo |
| Ni4Mo | Ni4Mo(110) | 0 | 0.1000 | 80 | 0.200 | Ni4Mo |
| Ni4Mo | Ni4Mo(110) | 0 | 0.1000 | 80 | 0.200 | ni_surface_enriched_swap |
| Ni4Mo | Ni4Mo(110) | 1 | 0.3000 | 80 | 0.200 | Ni4Mo |
| Ni4Mo | Ni4Mo(111) | 0 | 0.1000 | 80 | 0.200 | Ni4Mo |
| Ni4Mo | Ni4Mo(111) | 1 | 0.3000 | 80 | 0.200 | Ni4Mo |

## Defects

| defect | removed species | count | nominal parent x_Mo | realized x_Mo |
| --- | --- | ---: | ---: | ---: |
| surface_vacancy | Mo | 1 | 0.200 | 0.1899 |
| surface_vacancy | Mo | 1 | 0.300 | 0.2911 |
| surface_vacancy | Mo | 1 | 0.400 | 0.3924 |
| surface_vacancy | Mo | 1 | 0.200 | 0.1899 |
| surface_vacancy | Mo | 1 | 0.300 | 0.2911 |
| surface_vacancy | Mo | 1 | 0.400 | 0.3924 |
| surface_vacancy | Mo | 1 | 0.250 | 0.2441 |
| surface_vacancy | Mo | 1 | 0.200 | 0.1910 |
| surface_vacancy | Mo | 1 | 0.200 | 0.1899 |
| surface_vacancy | Ni | 1 | 0.200 | 0.2025 |
| surface_vacancy | Ni | 1 | 0.300 | 0.3038 |
| surface_vacancy | Ni | 1 | 0.400 | 0.4051 |
| surface_vacancy | Ni | 1 | 0.200 | 0.2025 |
| surface_vacancy | Ni | 1 | 0.300 | 0.3038 |
| surface_vacancy | Ni | 1 | 0.250 | 0.2520 |
| surface_vacancy | Ni | 1 | 0.250 | 0.2520 |

## Adsorption site catalog

Sites are classified by their ACTUAL local coordinating ensemble, capped at 1 representative(s) per local-chemistry class -- an upper bound, so a class with only one physically distinct member keeps one. A retained site is never claimed to be the lowest-energy site.

| local chemistry class | count | geometric types |
| --- | ---: | --- |
| bridge_MoMo | 7 | bridge |
| bridge_NiMo | 12 | bridge |
| bridge_NiNi | 12 | bridge |
| hollow_Mo3 | 5 | hollow |
| hollow_Ni1Mo3 | 1 | ontop |
| hollow_Ni2Mo | 8 | bridge, hollow |
| hollow_Ni3 | 5 | bridge, hollow |
| hollow_Ni3Mo1 | 2 | bridge |
| hollow_Ni4 | 2 | bridge, ontop |
| hollow_NiMo2 | 6 | hollow |
| ontop_Mo | 13 | hollow, ontop |
| ontop_Ni | 13 | bridge, ontop |

## Adsorbate states

| subtype | count |
| --- | ---: |
| H_bridge_NiMo | 12 |
| H_hollow_Mo3 | 1 |
| H_hollow_Ni2Mo | 8 |
| H_hollow_Ni3 | 2 |
| H_hollow_Ni3Mo1 | 2 |
| H_ontop_Mo | 13 |
| H_ontop_Ni | 13 |
| Ni3Mo | 8 |
| Ni4Mo | 10 |
| OH_ontop_Mo | 13 |
| OH_ontop_Ni | 13 |
| O_bridge_NiMo | 2 |
| O_high_coverage | 5 |
| O_hollow_Mo3 | 1 |
| O_hollow_Ni2Mo | 8 |
| O_hollow_Ni3 | 2 |
| O_hollow_Ni3Mo1 | 2 |
| O_low_coverage | 5 |
| bulk_like | 97 |
| mo_rich_subsurface | 17 |
| mo_rich_top | 21 |
| mo_surface_enriched_swap | 2 |
| ni_rich_top | 17 |
| ni_surface_enriched_swap | 3 |
| solvated_clean | 6 |
| solvated_volmer_final | 6 |
| solvated_volmer_initial | 6 |
| surface_vacancy_Mo | 9 |
| surface_vacancy_Ni | 7 |
| volmer_final | 14 |
| volmer_initial | 14 |

## Explicit-water interface precursors

Water counts are DERIVED per surface from area x thickness x number density, not hardcoded. These are unequilibrated precursors: no molecular dynamics has been run, and no K+, OH-, counterion, applied field, surface charge, or electrode potential is present.

| parent surface | subtype | n_water | realized nominal density g/cm^3 | atoms |
| --- | --- | ---: | ---: | ---: |
| `0b04eaad0915` | solvated_clean | 29 | 0.986 | 215 |
| `0b04eaad0915` | solvated_volmer_final | 29 | 0.986 | 215 |
| `0b04eaad0915` | solvated_volmer_initial | 29 | 0.986 | 215 |
| `1a46bd9bcdd5` | solvated_clean | 18 | 0.990 | 134 |
| `1a46bd9bcdd5` | solvated_volmer_final | 18 | 0.990 | 134 |
| `1a46bd9bcdd5` | solvated_volmer_initial | 18 | 0.990 | 134 |
| `21f9fef1e2c4` | solvated_clean | 18 | 0.990 | 134 |
| `21f9fef1e2c4` | solvated_volmer_final | 18 | 0.990 | 134 |
| `21f9fef1e2c4` | solvated_volmer_initial | 18 | 0.990 | 134 |
| `8639cb089cbf` | solvated_clean | 24 | 1.012 | 200 |
| `8639cb089cbf` | solvated_volmer_final | 24 | 1.012 | 200 |
| `8639cb089cbf` | solvated_volmer_initial | 24 | 1.012 | 200 |
| `9549cd250cfa` | solvated_clean | 19 | 1.018 | 137 |
| `9549cd250cfa` | solvated_volmer_final | 19 | 1.018 | 137 |
| `9549cd250cfa` | solvated_volmer_initial | 19 | 1.018 | 137 |
| `a63a0cfacf28` | solvated_clean | 17 | 0.987 | 131 |
| `a63a0cfacf28` | solvated_volmer_final | 17 | 0.987 | 131 |
| `a63a0cfacf28` | solvated_volmer_initial | 17 | 0.987 | 131 |

## Generation issues

| severity | issue_code | count |
| --- | --- | ---: |
| info | single_replicate_pure_composition | 5 |
| info | vacancy_species_absent | 4 |
| warning | ordered_swap_not_possible | 3 |
| warning | volmer_pair_unavailable | 1 |

## Package versions

- ase: `3.29.0`
- numpy: `2.4.6`
- pandas: `3.0.5`
- presage: `0.1.0`
- pymatgen: `2026.5.4`
- pymatgen-core: `2026.8.30`
- python: `3.11.15`

## Output file hashes

- `adsorption_sites.csv`: `c1653c0c702819b25feb39f54cca9dfcf9ae493bd926ee0eba2ed86babd6394a`
- `adsorption_sites.parquet`: `35dbcb70e31c8d15d592e28aef3f4e5d289f0d6bb5a5cf3ff5e65ea94ada9613`
- `generation_issues.csv`: `929809e6443bede5793486f035553f1d16aaa35592002ec10be4f2485ec43510`
- `surface_structures.csv`: `8ceda83baf4b8d21b94d93fa3e8c24ba2f68de5caa02b1f7d762c5c13cad3f84`
- `surface_structures.parquet`: `e8ec211f597748ef89a8f345d510c7808a39bc1a347d4ae619ef674f67a8b9d3`
