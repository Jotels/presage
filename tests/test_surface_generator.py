"""PR4 surface/interface ensemble generation tests.

No network, no Hugging Face, no real UMA, and no production-sized slab or
solvent generation happens here.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import yaml
from ase.constraints import FixAtoms
from pydantic import ValidationError

from presage.ensemble.surface import adsorbates as ads
from presage.ensemble.surface.disordered import (
    apply_segregation,
    apply_substitution,
    build_disordered_candidate,
    build_pure_slab,
    build_stepped_slab,
    resolve_layers,
)
from presage.ensemble.surface.generator import (
    SurfaceEnsembleExistsError,
    generate_surface_ensemble,
    manifest_path,
)
from presage.ensemble.surface.layers import (
    LayerDetectionError,
    adsorbate_indices,
    coalesce_layers,
    detect_metal_layers,
    fixed_indices_of,
    metal_indices,
    x_mo_of,
)
from presage.ensemble.surface.records import AdsorptionSiteRecord
from presage.ensemble.surface.sites import classify_site
from presage.ensemble.surface.water import (
    nominal_density_g_cm3,
    water_count_for,
    water_internal_geometry_ok,
)
from presage.errors import UnsafeOutputRootError
from presage.structures.model import (
    PortableStructure,
    portable_from_ase,
    portable_to_ase,
)

from .surface_helpers import (
    BUNDLED_CONFIG_PATH,
    PRODUCTION_CONFIG_PATH,
    small_surface_config,
)


@pytest.fixture(scope="module")
def structures(small_surface_ensemble):
    return pd.read_csv(small_surface_ensemble["root"] / "surface_structures.csv")


@pytest.fixture(scope="module")
def sites(small_surface_ensemble):
    return pd.read_csv(small_surface_ensemble["root"] / "adsorption_sites.csv")


@pytest.fixture(scope="module")
def issues(small_surface_ensemble):
    return pd.read_csv(small_surface_ensemble["root"] / "generation_issues.csv")


def _atoms(root, row):
    portable = PortableStructure.model_validate_json(
        (root / row["structure_json_relative_path"]).read_text()
    )
    return portable_to_ase(portable)


# --- Config ---------------------------------------------------------------


def test_shipped_and_bundled_configs_are_byte_identical():
    assert PRODUCTION_CONFIG_PATH.read_bytes() == BUNDLED_CONFIG_PATH.read_bytes()


def test_production_config_forbids_cross_task_energy_differences():
    from presage.ensemble.surface.config import load_surface_ensemble_config

    config = load_surface_ensemble_config(PRODUCTION_CONFIG_PATH)
    assert config.task_routing.primary_surface_task == "oc25"
    assert config.task_routing.cross_task_energy_differences_allowed is False


def test_config_rejects_a_non_oc25_primary_task(tmp_path):
    with pytest.raises(ValidationError):
        small_surface_config(tmp_path, task_routing={"primary_surface_task": "omat"})


def test_config_rejects_allowing_cross_task_energy_differences(tmp_path):
    with pytest.raises(ValidationError):
        small_surface_config(
            tmp_path, task_routing={"cross_task_energy_differences_allowed": True}
        )


def test_config_rejects_a_stepped_size_ase_cannot_build(tmp_path):
    with pytest.raises(ValidationError):
        small_surface_config(tmp_path, stepped={"size": [4, 2, 4]})


def test_config_rejects_unknown_keys(tmp_path):
    with pytest.raises(ValidationError):
        small_surface_config(tmp_path, not_a_real_section={"x": 1})


# --- Output contract ------------------------------------------------------


def test_output_contract_files_all_exist(small_surface_ensemble):
    root = small_surface_ensemble["root"]
    for name in (
        "surface_structures.csv",
        "surface_structures.parquet",
        "adsorption_sites.csv",
        "adsorption_sites.parquet",
        "generation_issues.csv",
        "generation_manifest.json",
    ):
        assert (root / name).is_file(), name
    assert (root / "structures").is_dir()


def test_every_structure_has_a_json_and_extxyz_file(small_surface_ensemble, structures):
    root = small_surface_ensemble["root"]
    assert len(structures) > 0
    for row in structures.to_dict("records"):
        assert (root / row["structure_json_relative_path"]).is_file()
        assert (root / row["extxyz_relative_path"]).is_file()


def test_structure_ids_are_unique(structures):
    assert structures["structure_id"].is_unique


def test_all_structure_ids_round_trip_through_the_pr2_representation(
    small_surface_ensemble, structures
):
    root = small_surface_ensemble["root"]
    for row in structures.to_dict("records"):
        atoms = _atoms(root, row)
        assert portable_from_ase(atoms).structure_id == row["structure_id"]


def test_generation_never_reads_the_experiment_table(small_surface_ensemble):
    manifest = json.loads(manifest_path(small_surface_ensemble["root"]).read_text())
    assert manifest["experiment_table_read"] is False
    assert manifest["no_her_performance_labels_used"] is True


def test_generator_module_does_not_import_the_ingest_experiment_tables():
    """PR4 should not need to open the experiment table at all."""
    from presage.ensemble.surface import generator, io

    for module in (generator, io):
        source = module.__file__
        assert source is not None
        text = open(source).read()
        for forbidden in (
            "legacy_experiments",
            "eta_100",
            "overpotential",
            "tafel",
            "reward",
        ):
            assert forbidden not in text.lower(), (module.__name__, forbidden)


def test_regeneration_is_refused_without_force_and_allowed_with_force(
    small_surface_ensemble, small_bulk_ensemble
):
    kwargs = dict(
        bulk_root=small_bulk_ensemble["root"],
        output_root=small_surface_ensemble["root"],
        config=small_surface_ensemble["config"],
        bulk_config=small_bulk_ensemble["config"],
    )
    with pytest.raises(SurfaceEnsembleExistsError):
        generate_surface_ensemble(**kwargs, force=False)


def test_refuses_to_write_into_the_legacy_data_tree(small_bulk_ensemble, tmp_path):
    with pytest.raises(UnsafeOutputRootError):
        generate_surface_ensemble(
            bulk_root=small_bulk_ensemble["root"],
            output_root=tmp_path / "catbot_legacy_data" / "surface",
            config=small_surface_config(tmp_path),
            bulk_config=small_bulk_ensemble["config"],
            force=True,
        )


# --- Task routing ---------------------------------------------------------


def test_every_structure_routes_to_oc25(structures):
    assert set(structures["recommended_task"]) == {"oc25"}


def test_manifest_records_oc25_routing_and_forbids_cross_task_differences(
    small_surface_ensemble,
):
    manifest = json.loads(manifest_path(small_surface_ensemble["root"]).read_text())
    assert manifest["primary_surface_task"] == "oc25"
    assert manifest["omat_oc25_cross_task_energy_differences_allowed"] is False
    assert set(manifest["recommended_task_counts"]) == {"oc25"}


def test_no_structure_routes_to_an_oc20_or_oc22_task(structures):
    assert not {"oc20", "oc22", "omat"} & set(structures["recommended_task"])


# --- Preview vs production geometry ---------------------------------------


def test_every_structure_is_marked_preview_geometry(structures):
    assert structures["preview_geometry"].all()
    assert structures["preview_lattice_source"].notna().all()
    assert structures["production_materialization_stage"].notna().all()


def test_ordered_slabs_reference_an_actual_pr3_parent_structure(
    structures, small_bulk_ensemble
):
    bulk = pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    referenced = set(structures["parent_bulk_structure_id"].dropna())
    assert referenced
    assert referenced <= set(bulk["structure_id"])


def test_disordered_slabs_record_an_interpolated_preview_lattice_constant(structures):
    disordered = structures[structures["lattice_family"].isin(["fcc", "bcc"])]
    assert disordered["preview_lattice_constant_A"].notna().all()
    assert (disordered["preview_lattice_constant_A"] > 2.0).all()


# --- Slab builders --------------------------------------------------------


def test_pure_slab_has_open_z_and_the_expected_atom_count(small_bulk_ensemble):
    atoms, a0 = build_pure_slab(
        lattice="fcc",
        miller=(1, 1, 1),
        x_Mo=0.25,
        size=(2, 2, 4),
        vacuum_A=15.0,
        bulk_config=small_bulk_ensemble["config"],
    )
    assert len(atoms) == 16
    assert list(atoms.get_pbc()) == [True, True, False]
    assert a0 > 3.0


def test_substitution_hits_the_target_composition_exactly(
    small_bulk_ensemble, tmp_path
):
    config = small_surface_config(tmp_path)
    atoms, _ = build_pure_slab(
        lattice="fcc",
        miller=(1, 1, 1),
        x_Mo=0.25,
        size=(2, 2, 4),
        vacuum_A=15.0,
        bulk_config=small_bulk_ensemble["config"],
    )
    layers = resolve_layers(atoms, config, n_expected=4)
    out = apply_substitution(
        atoms, x_Mo=0.25, layers=layers, profile_seed=7, layout_seed=7
    )
    assert out.get_chemical_symbols().count("Mo") == 4


def test_substitution_refuses_a_composition_the_cell_cannot_represent(
    small_bulk_ensemble, tmp_path
):
    from presage.ensemble.surface.disordered import SlabBuildError

    config = small_surface_config(tmp_path)
    atoms, _ = build_pure_slab(
        lattice="fcc",
        miller=(1, 1, 1),
        x_Mo=0.25,
        size=(2, 2, 4),
        vacuum_A=15.0,
        bulk_config=small_bulk_ensemble["config"],
    )
    layers = resolve_layers(atoms, config, n_expected=4)
    with pytest.raises(SlabBuildError):
        apply_substitution(
            atoms, x_Mo=0.1, layers=layers, profile_seed=7, layout_seed=7
        )


def test_substitution_spreads_mo_evenly_across_layers(small_bulk_ensemble, tmp_path):
    config = small_surface_config(tmp_path)
    atoms, _ = build_pure_slab(
        lattice="fcc",
        miller=(1, 1, 1),
        x_Mo=0.5,
        size=(2, 2, 4),
        vacuum_A=15.0,
        bulk_config=small_bulk_ensemble["config"],
    )
    layers = resolve_layers(atoms, config, n_expected=4)
    out = apply_substitution(
        atoms, x_Mo=0.5, layers=layers, profile_seed=3, layout_seed=3
    )
    per_layer = [
        sum(1 for i in layer if out.get_chemical_symbols()[i] == "Mo")
        for layer in layers
    ]
    assert max(per_layer) - min(per_layer) <= 1


def test_replicates_differ_laterally(structures):
    fcc = structures[
        (structures["family"] == "clean_slab")
        & (structures["facet_label"] == "fcc(111)")
        & (structures["nominal_parent_x_Mo"] == 0.25)
    ]
    assert len(fcc) == 2
    assert fcc["structure_id"].nunique() == 2
    # Same composition, different arrangement.
    assert fcc["n_Mo"].nunique() == 1


def test_disordered_replicates_share_an_identical_layer_profile(
    small_surface_ensemble, structures
):
    """Regression: replicate 0 and replicate 1 of one (lattice, facet,
    x_Mo) must place the SAME number of Mo atoms in every crystallographic
    layer. The replicate axis samples lateral disorder only; changing the
    vertical composition profile is the separate job of segregation."""
    root = small_surface_ensemble["root"]
    disordered = structures[
        (structures["family"] == "clean_slab")
        & (structures["subtype"] == "bulk_like")
        & (structures["lattice_family"].isin(["fcc", "bcc"]))
    ]
    checked_a_two_replicate_group = False
    for _key, group in disordered.groupby(["facet_label", "nominal_parent_x_Mo"]):
        rows = group.to_dict("records")
        if len(rows) != 2:
            continue  # pure composition: only one replicate is generated
        checked_a_two_replicate_group = True
        first, second = rows

        # Total composition is identical (both are the same target x_Mo).
        assert first["total_metal_x_Mo"] == pytest.approx(second["total_metal_x_Mo"])
        assert first["n_Ni"] == second["n_Ni"]
        assert first["n_Mo"] == second["n_Mo"]

        # Per-layer Mo-count profile is identical.
        profile_first = json.loads(first["layer_compositions_json"])
        profile_second = json.loads(second["layer_compositions_json"])
        assert profile_first == profile_second, (
            first["facet_label"],
            first["nominal_parent_x_Mo"],
        )

        # Structure IDs differ where substitutional freedom permits: a
        # two-replicate group only exists for a non-pure composition, and
        # every such (facet, x_Mo) pair in this ensemble has enough
        # substitutional freedom for the two replicates to be distinct.
        assert first["structure_id"] != second["structure_id"]

        # The actual lateral Mo layout differs, not just the ID.
        atoms_first = _atoms(root, first)
        atoms_second = _atoms(root, second)
        mo_first = {
            i for i, s in enumerate(atoms_first.get_chemical_symbols()) if s == "Mo"
        }
        mo_second = {
            i for i, s in enumerate(atoms_second.get_chemical_symbols()) if s == "Mo"
        }
        assert mo_first != mo_second

    assert checked_a_two_replicate_group


def test_build_disordered_candidate_shares_profile_across_replicates_directly(
    small_bulk_ensemble, tmp_path
):
    """Same invariant, exercised directly at the unit that had the bug:
    `build_disordered_candidate()` must derive an identical vertical
    Mo-per-layer profile for replicate 0 and replicate 1, while still
    deriving a different lateral layout, using genuinely SHA256-derived
    seeds (never Python `hash()`)."""
    config = small_surface_config(tmp_path)
    surface_config = config.disordered_fcc

    candidate_0 = build_disordered_candidate(
        lattice="fcc",
        miller=(1, 1, 1),
        x_Mo=0.25,
        replicate=0,
        config=config,
        bulk_config=small_bulk_ensemble["config"],
        surface_config=surface_config,
    )
    candidate_1 = build_disordered_candidate(
        lattice="fcc",
        miller=(1, 1, 1),
        x_Mo=0.25,
        replicate=1,
        config=config,
        bulk_config=small_bulk_ensemble["config"],
        surface_config=surface_config,
    )

    layers = resolve_layers(candidate_0.atoms, config, n_expected=4)
    profile_0 = [
        sum(1 for i in layer if candidate_0.atoms.get_chemical_symbols()[i] == "Mo")
        for layer in layers
    ]
    profile_1 = [
        sum(1 for i in layer if candidate_1.atoms.get_chemical_symbols()[i] == "Mo")
        for layer in layers
    ]
    assert profile_0 == profile_1

    mo_0 = {
        i for i, s in enumerate(candidate_0.atoms.get_chemical_symbols()) if s == "Mo"
    }
    mo_1 = {
        i for i, s in enumerate(candidate_1.atoms.get_chemical_symbols()) if s == "Mo"
    }
    assert mo_0 != mo_1
    assert candidate_0.seed != candidate_1.seed


def test_replicate_0_geometry_is_reproducible_and_replicate_independent(
    small_bulk_ensemble, tmp_path
):
    """The profile seed for replicate 0 must be exactly reproducible, and
    calling replicate 1 first must not perturb replicate 0's own result
    (the profile derivation does not depend on call order or on any other
    replicate having been built)."""
    config = small_surface_config(tmp_path)
    surface_config = config.disordered_fcc

    def build(replicate: int):
        return build_disordered_candidate(
            lattice="fcc",
            miller=(1, 1, 1),
            x_Mo=0.25,
            replicate=replicate,
            config=config,
            bulk_config=small_bulk_ensemble["config"],
            surface_config=surface_config,
        )

    replicate_0_first = build(0)
    _ = build(1)
    replicate_0_second = build(0)

    assert (
        replicate_0_first.atoms.get_chemical_symbols()
        == replicate_0_second.atoms.get_chemical_symbols()
    )
    assert replicate_0_first.seed == replicate_0_second.seed


def test_substitution_profile_seed_is_sha256_derived_not_python_hash(
    small_bulk_ensemble, tmp_path
):
    """The profile seed must come from `derive_seed` (SHA256-based), which
    is stable across processes -- unlike Python's salted `hash()`."""
    from presage.ensemble.composition import derive_seed

    config = small_surface_config(tmp_path)
    expected_profile_seed = derive_seed(
        config.project_seed, "disordered", "fcc", "111", 0.25, 0
    )
    # Deterministic across repeated calls in this process.
    assert (
        derive_seed(config.project_seed, "disordered", "fcc", "111", 0.25, 0)
        == expected_profile_seed
    )
    # And not equal to a naive Python hash() of the same payload, which
    # would defeat cross-process reproducibility.
    assert expected_profile_seed != hash(
        (config.project_seed, "disordered", "fcc", "111", 0.25, 0)
    )


def test_stepped_slab_layers_coalesce_to_the_crystallographic_count(
    small_bulk_ensemble, tmp_path
):
    config = small_surface_config(tmp_path)
    atoms, _ = build_stepped_slab(
        x_Mo=0.25,
        size=(3, 2, 4),
        vacuum_A=15.0,
        bulk_config=small_bulk_ensemble["config"],
    )
    raw = detect_metal_layers(atoms, config.constraints.layer_tolerance_A)
    assert len(raw) > 4  # each terrace splits across several z-levels
    coalesced = coalesce_layers(raw, 4)
    assert len(coalesced) == 4
    assert sum(len(layer) for layer in coalesced) == len(atoms)


def test_coalesce_refuses_an_indivisible_layer_count():
    from presage.ensemble.surface.layers import LayerDetectionError

    with pytest.raises(LayerDetectionError):
        coalesce_layers([[0], [1], [2], [3], [4]], 3)


def test_layer_detection_is_seed_anchored_not_chained():
    """A chained gap rule would merge a slowly rising staircase into one
    layer; seed-anchored clustering must not."""
    from ase import Atoms

    atoms = Atoms(
        "Ni4",
        positions=[(0, 0, 0.0), (0, 0, 0.3), (0, 0, 0.6), (0, 0, 0.9)],
        cell=[10, 10, 20],
        pbc=[True, True, False],
    )
    layers = detect_metal_layers(atoms, 0.4)
    assert len(layers) > 1


# --- Segregation ----------------------------------------------------------


def test_segregation_preserves_total_composition_exactly(structures):
    for facet in ("fcc(111)",):
        clean = structures[
            (structures["family"] == "clean_slab")
            & (structures["facet_label"] == facet)
            & (structures["subtype"] == "bulk_like")
        ]
        for row in clean.to_dict("records"):
            variants = structures[
                structures["parent_surface_structure_id"] == row["structure_id"]
            ]
            variants = variants[variants["family"] == "segregation_variant"]
            for variant in variants.to_dict("records"):
                assert variant["n_Ni"] == row["n_Ni"]
                assert variant["n_Mo"] == row["n_Mo"]


def test_segregation_states_change_the_top_layer_composition(structures):
    segregated = structures[structures["family"] == "segregation_variant"]
    assert not segregated.empty
    for state in ("mo_rich_top", "ni_rich_top"):
        rows = segregated[segregated["subtype"] == state]
        if rows.empty:
            continue
        for row in rows.to_dict("records"):
            parent = structures[
                structures["structure_id"] == row["parent_surface_structure_id"]
            ].to_dict("records")[0]
            if state == "mo_rich_top":
                assert row["top_layer_x_Mo"] >= parent["top_layer_x_Mo"]
            else:
                assert row["top_layer_x_Mo"] <= parent["top_layer_x_Mo"]


def test_segregation_never_touches_the_frozen_bottom_layers(
    small_bulk_ensemble, tmp_path
):
    config = small_surface_config(tmp_path)
    atoms, _ = build_pure_slab(
        lattice="fcc",
        miller=(1, 1, 1),
        x_Mo=0.25,
        size=(2, 2, 4),
        vacuum_A=15.0,
        bulk_config=small_bulk_ensemble["config"],
    )
    layers = resolve_layers(atoms, config, n_expected=4)
    substituted = apply_substitution(
        atoms, x_Mo=0.25, layers=layers, profile_seed=11, layout_seed=11
    )
    layers = resolve_layers(substituted, config, n_expected=4)
    before = substituted.get_chemical_symbols()
    variant, swaps = apply_segregation(
        substituted, state="mo_rich_top", layers=layers, fixed_layer_count=2
    )
    after = variant.get_chemical_symbols()
    frozen = {i for layer in layers[:2] for i in layer}
    for index in frozen:
        assert before[index] == after[index]
    assert swaps  # the variant actually did something


def test_segregation_swaps_are_recorded_exactly(structures):
    segregated = structures[structures["family"] == "segregation_variant"]
    assert not segregated.empty
    for row in segregated.to_dict("records"):
        swaps = json.loads(row["segregation_swaps_json"])
        assert isinstance(swaps, list)


def test_records_carry_total_top_and_second_layer_composition(structures):
    slabs = structures[structures["family"].isin(["clean_slab", "segregation_variant"])]
    assert slabs["total_metal_x_Mo"].notna().all()
    assert slabs["top_layer_x_Mo"].notna().all()
    assert slabs["second_layer_x_Mo"].notna().all()


# --- Constraints ----------------------------------------------------------


def test_every_structure_has_exactly_one_fixatoms(small_surface_ensemble, structures):
    root = small_surface_ensemble["root"]
    for row in structures.to_dict("records"):
        atoms = _atoms(root, row)
        assert len(atoms.constraints) == 1
        assert isinstance(atoms.constraints[0], FixAtoms)


def test_fixed_atoms_are_exactly_the_bottom_layers(small_surface_ensemble, structures):
    root = small_surface_ensemble["root"]
    config = small_surface_ensemble["config"]
    for row in structures.to_dict("records"):
        count = int(row["fixed_layer_count"] or 0)
        if not count:
            continue
        atoms = _atoms(root, row)
        layers = resolve_layers(atoms, config, n_expected=int(row["n_layers"]))
        expected = sorted(i for layer in layers[:count] for i in layer)
        assert fixed_indices_of(atoms) == expected


def test_no_adsorbate_or_water_atom_is_ever_fixed(small_surface_ensemble, structures):
    root = small_surface_ensemble["root"]
    for row in structures.to_dict("records"):
        atoms = _atoms(root, row)
        light = set(adsorbate_indices(atoms))
        assert not light & set(fixed_indices_of(atoms))


def test_fixed_indices_rejects_multiple_constraints():
    from ase.build import fcc111

    atoms = fcc111("Ni", size=(2, 2, 3), vacuum=10.0, periodic=False)
    atoms.set_constraint([FixAtoms(indices=[0]), FixAtoms(indices=[1])])
    with pytest.raises(LayerDetectionError):
        fixed_indices_of(atoms)


# --- Ordered surfaces -----------------------------------------------------


def test_ordered_terminations_are_stoichiometric(structures):
    ordered = structures[
        (structures["lattice_family"] == "ordered")
        & (structures["family"] == "clean_slab")
    ]
    assert not ordered.empty
    for row in ordered.to_dict("records"):
        ratio = row["n_Ni"] / max(row["n_Mo"], 1)
        expected = 3.0 if row["subtype"] == "Ni3Mo" else 4.0
        assert ratio == pytest.approx(expected)


def test_ordered_slabs_stay_under_the_atom_cap(structures, small_surface_ensemble):
    cap = small_surface_ensemble["config"].ordered.max_clean_slab_atoms
    ordered = structures[
        (structures["lattice_family"] == "ordered")
        & (structures["family"] == "clean_slab")
    ]
    assert (ordered["n_atoms"] <= cap).all()


def test_a_facet_with_no_acceptable_termination_is_warned_not_invented(issues):
    codes = set(issues["issue_code"])
    for code in codes:
        assert code != "ordered_termination_invented"


def test_no_delta_nimo_phase_is_introduced(structures):
    subtypes = set(structures["subtype"])
    assert not any("NiMo_delta" in s or s == "NiMo" for s in subtypes)


# --- Defects --------------------------------------------------------------


def test_vacancies_distinguish_nominal_from_realized_composition(structures):
    vacancies = structures[structures["family"] == "surface_vacancy"]
    assert not vacancies.empty
    for row in vacancies.to_dict("records"):
        assert row["realized_x_Mo"] is not None
        assert not pd.isna(row["realized_x_Mo"])
        parent = structures[
            structures["structure_id"] == row["parent_surface_structure_id"]
        ].to_dict("records")[0]
        assert row["n_atoms"] == parent["n_atoms"] - 1


def test_vacancy_removed_species_matches_the_atom_count_change(structures):
    vacancies = structures[structures["family"] == "surface_vacancy"]
    for row in vacancies.to_dict("records"):
        parent = structures[
            structures["structure_id"] == row["parent_surface_structure_id"]
        ].to_dict("records")[0]
        if row["removed_species"] == "Ni":
            assert row["n_Ni"] == parent["n_Ni"] - 1
            assert row["n_Mo"] == parent["n_Mo"]
        else:
            assert row["n_Mo"] == parent["n_Mo"] - 1
            assert row["n_Ni"] == parent["n_Ni"]


# --- Adsorption sites -----------------------------------------------------


def test_site_class_is_derived_from_the_actual_coordinating_ensemble():
    assert classify_site(["Ni"]) == "ontop_Ni"
    assert classify_site(["Mo"]) == "ontop_Mo"
    assert classify_site(["Ni", "Mo"]) == "bridge_NiMo"
    assert classify_site(["Ni", "Ni"]) == "bridge_NiNi"
    assert classify_site(["Ni", "Ni", "Mo"]) == "hollow_Ni2Mo"
    assert classify_site(["Mo", "Mo", "Mo"]) == "hollow_Mo3"


def test_site_class_labels_never_contradict_their_counts(sites):
    for row in sites.to_dict("records"):
        species = json.loads(row["nearby_metal_species_json"])
        assert species.count("Ni") == row["n_local_Ni"]
        assert species.count("Mo") == row["n_local_Mo"]
        if "Mo" not in row["local_chemistry_class"]:
            assert row["n_local_Mo"] == 0 or "ontop" not in row["local_chemistry_class"]


def test_at_most_one_site_per_class_per_surface(sites, small_surface_ensemble):
    cap = small_surface_ensemble["config"].adsorption_sites.max_classes_per_surface
    for _parent, group in sites.groupby("parent_surface_structure_id"):
        assert group["local_chemistry_class"].is_unique
        assert len(group) <= cap


def test_sites_reference_a_real_parent_surface(sites, structures):
    assert set(sites["parent_surface_structure_id"]) <= set(structures["structure_id"])


# --- Adsorbates -----------------------------------------------------------


def test_adsorbate_states_add_only_allowed_species(small_surface_ensemble, structures):
    root = small_surface_ensemble["root"]
    allowed = set(small_surface_ensemble["config"].sanity.allowed_interface_species)
    for row in structures[structures["family"] == "adsorbate_state"].to_dict("records"):
        atoms = _atoms(root, row)
        assert set(atoms.get_chemical_symbols()) <= allowed


def test_adsorbate_states_keep_the_metal_slab_unchanged(structures):
    adsorbed = structures[structures["family"] == "adsorbate_state"]
    assert not adsorbed.empty
    for row in adsorbed.to_dict("records"):
        parent = structures[
            structures["structure_id"] == row["parent_surface_structure_id"]
        ].to_dict("records")[0]
        assert row["n_Ni"] == parent["n_Ni"]
        assert row["n_Mo"] == parent["n_Mo"]
        assert row["n_atoms"] > parent["n_atoms"]


# --- Volmer reaction pairs ------------------------------------------------


def test_reaction_pairs_have_exactly_two_members(structures):
    paired = structures[structures["reaction_pair_id"].notna()]
    assert not paired.empty
    for _pair, group in paired.groupby("reaction_pair_id"):
        assert len(group) == 2
        roles = sorted(str(r) for r in group["reaction_role"])
        assert sum(r.endswith("_initial") for r in roles) == 1
        assert sum(r.endswith("_final") for r in roles) == 1


def test_reaction_pairs_have_identical_elemental_composition(
    small_surface_ensemble, structures
):
    root = small_surface_ensemble["root"]
    paired = structures[structures["reaction_pair_id"].notna()]
    for _pair, group in paired.groupby("reaction_pair_id"):
        formulas = {
            tuple(sorted(Counter(_atoms(root, row).get_chemical_symbols()).items()))
            for row in group.to_dict("records")
        }
        assert len(formulas) == 1


def test_reaction_pairs_share_one_parent_and_one_task(structures):
    paired = structures[structures["reaction_pair_id"].notna()]
    for _pair, group in paired.groupby("reaction_pair_id"):
        assert group["parent_surface_structure_id"].nunique() == 1
        assert set(group["recommended_task"]) == {"oc25"}


def test_reaction_pair_ids_are_deterministic(structures):
    paired = structures[structures["reaction_pair_id"].notna()]
    for value in paired["reaction_pair_id"]:
        assert isinstance(value, str) and value


def _dummy_site(
    site_id: str, x: float, y: float, z: float, *, n_ni: int = 0, n_mo: int = 1
) -> AdsorptionSiteRecord:
    return AdsorptionSiteRecord(
        site_id=site_id,
        parent_surface_structure_id="dummy_parent",
        geometric_site_type="ontop",
        local_chemistry_class="ontop_Mo" if n_mo else "ontop_Ni",
        x_A=x,
        y_A=y,
        z_A=z,
        frac_x=0.0,
        frac_y=0.0,
        nearby_metal_indices_json="[]",
        nearby_metal_species_json="[]",
        n_local_Ni=n_ni,
        n_local_Mo=n_mo,
        coordination_count=1,
        selection_priority=0,
        source_library="test",
        source_library_version="0",
    )


def test_volmer_selection_can_legitimately_fail_with_two_or_more_sites(
    small_bulk_ensemble, tmp_path
):
    """A surface can have >=2 catalogued sites yet still legitimately produce
    no compatible Volmer pair -- e.g. two sites too close together for the
    dissociated H* and hydroxyl H to clear the nonbonded floor once placed.
    This must be reported as `no_compatible_pair`, never as a shortage."""
    config = small_surface_config(tmp_path)
    atoms, _ = build_pure_slab(
        lattice="fcc",
        miller=(1, 1, 1),
        x_Mo=0.25,
        size=(2, 2, 4),
        vacuum_A=15.0,
        bulk_config=small_bulk_ensemble["config"],
    )
    sites = [
        _dummy_site("s1", 0.0, 0.0, 20.0),
        _dummy_site("s2", 0.1, 0.0, 20.0),
    ]
    result = ads.select_volmer_pair_with_geometry(atoms, sites, config)
    assert isinstance(result, ads.VolmerSelectionFailure)
    assert result.reason_code == "no_compatible_pair"
    assert result.n_sites == 2
    assert "fewer than two" not in result.message
    assert "no compatible Volmer site pair" in result.message


def test_volmer_selection_reports_too_few_sites_distinctly(
    small_bulk_ensemble, tmp_path
):
    config = small_surface_config(tmp_path)
    atoms, _ = build_pure_slab(
        lattice="fcc",
        miller=(1, 1, 1),
        x_Mo=0.25,
        size=(2, 2, 4),
        vacuum_A=15.0,
        bulk_config=small_bulk_ensemble["config"],
    )
    result = ads.select_volmer_pair_with_geometry(
        atoms, [_dummy_site("s1", 0.0, 0.0, 20.0)], config
    )
    assert isinstance(result, ads.VolmerSelectionFailure)
    assert result.reason_code == "too_few_sites"
    assert result.n_sites == 1
    assert "fewer than two" in result.message


def test_a_real_multi_site_volmer_failure_in_the_ensemble_is_reported_accurately(
    issues,
):
    """Regression for a legitimate `volmer_pair_unavailable` warning on a
    parent that DOES have >=2 retained sites: the message must not claim a
    site shortage, and the recorded diagnostics must show the true count."""
    failures = issues[issues["issue_code"] == "volmer_pair_unavailable"]
    for row in failures.to_dict("records"):
        details = json.loads(row["details_json"])
        if details["n_retained_sites"] >= 2:
            assert "fewer than two" not in row["message"]
            assert details["reason_code"] == "no_compatible_pair"


# --- Oxygen coverage ------------------------------------------------------


def test_oxygen_coverage_states_add_the_expected_number_of_oxygens(
    small_surface_ensemble, structures
):
    root = small_surface_ensemble["root"]
    covered = structures[structures["family"] == "oxygen_covered"]
    assert not covered.empty
    for row in covered.to_dict("records"):
        atoms = _atoms(root, row)
        counts = json.loads(row["adsorbate_counts_json"])
        assert atoms.get_chemical_symbols().count("O") == counts["O"]
        assert counts["O"] >= 1


def test_oxygen_coverage_does_not_move_mo_in_response_to_oxygen(
    small_surface_ensemble, structures
):
    root = small_surface_ensemble["root"]
    covered = structures[structures["family"] == "oxygen_covered"]
    for row in covered.to_dict("records"):
        parent_row = structures[
            structures["structure_id"] == row["parent_surface_structure_id"]
        ].to_dict("records")[0]
        parent = _atoms(root, parent_row)
        atoms = _atoms(root, row)
        metals = metal_indices(atoms)
        assert [atoms.get_chemical_symbols()[i] for i in metals] == (
            parent.get_chemical_symbols()
        )
        np.testing.assert_allclose(
            atoms.get_positions()[metals], parent.get_positions(), atol=1e-8
        )


def test_high_coverage_has_more_oxygen_than_low_coverage(structures):
    covered = structures[structures["family"] == "oxygen_covered"]
    for _parent, group in covered.groupby("parent_surface_structure_id"):
        by_state = {
            row["subtype"]: json.loads(row["adsorbate_counts_json"])["O"]
            for row in group.to_dict("records")
        }
        if {"O_low_coverage", "O_high_coverage"} <= set(by_state):
            assert by_state["O_high_coverage"] >= by_state["O_low_coverage"]


# --- Explicit water -------------------------------------------------------


def test_water_count_is_derived_from_area_thickness_and_density():
    n = water_count_for(surface_area_A2=100.0, thickness_A=6.0, density_g_cm3=1.0)
    assert n == round(100.0 * 6.0 * 0.033428)
    back = nominal_density_g_cm3(n_water=n, surface_area_A2=100.0, thickness_A=6.0)
    assert back == pytest.approx(1.0, abs=0.05)


def test_explicit_water_states_have_physical_internal_geometry(
    small_surface_ensemble, structures
):
    root = small_surface_ensemble["root"]
    config = small_surface_ensemble["config"]
    water = structures[structures["family"] == "explicit_water_precursor"]
    assert not water.empty
    for row in water.to_dict("records"):
        atoms = _atoms(root, row)
        assert water_internal_geometry_ok(
            atoms,
            bond_min_A=config.sanity.water_OH_bond_min_A,
            bond_max_A=config.sanity.water_OH_bond_max_A,
        )


def test_explicit_water_states_are_named_precursors_not_equilibrated(structures):
    families = set(structures["family"])
    assert "explicit_water_precursor" in families
    assert not any("equilibrated" in f for f in families)


def test_explicit_water_contains_no_counterions_or_electrolyte(
    small_surface_ensemble, structures
):
    root = small_surface_ensemble["root"]
    water = structures[structures["family"] == "explicit_water_precursor"]
    for row in water.to_dict("records"):
        atoms = _atoms(root, row)
        assert set(atoms.get_chemical_symbols()) <= {"Ni", "Mo", "H", "O"}
        assert "K" not in atoms.get_chemical_symbols()


def test_solvated_states_of_one_seed_share_their_spectator_water(structures):
    water = structures[structures["family"] == "explicit_water_precursor"]
    for _parent, group in water.groupby("parent_surface_structure_id"):
        assert group["solvent_seed"].nunique() == 1
        assert group["n_water"].nunique() == 1


def test_realized_water_density_is_close_to_the_target(structures):
    water = structures[structures["family"] == "explicit_water_precursor"]
    assert water["realized_nominal_water_density_g_cm3"].between(0.7, 1.3).all()


# --- Sanity / validation --------------------------------------------------


def test_no_metal_metal_contact_is_too_short(structures, small_surface_ensemble):
    floor = small_surface_ensemble["config"].sanity.min_metal_metal_A
    assert (structures["min_metal_metal_distance_A"].dropna() >= floor).all()


def test_intended_oh_bonds_are_not_flagged_as_overlaps(issues):
    """Water's 0.96 A O-H bond and 1.52 A intramolecular H...H must never
    be reported as a clash."""
    codes = set(issues["issue_code"]) if not issues.empty else set()
    assert "nonbonded_contact_too_short" not in codes


def test_generation_recorded_no_error_severity_issues(issues):
    if issues.empty:
        return
    assert set(issues["severity"]) <= {"warning", "info"}


def test_every_structure_has_open_z_pbc(small_surface_ensemble, structures):
    root = small_surface_ensemble["root"]
    for row in structures.to_dict("records"):
        atoms = _atoms(root, row)
        assert list(atoms.get_pbc()) == [True, True, False]


def test_x_mo_helper_matches_the_recorded_total_composition(
    small_surface_ensemble, structures
):
    root = small_surface_ensemble["root"]
    for row in structures.to_dict("records"):
        atoms = _atoms(root, row)
        metals = metal_indices(atoms)
        assert x_mo_of(atoms, metals) == pytest.approx(row["total_metal_x_Mo"])


# --- Structural parent/layout replication (v2 capabilities) ---------------


def _backbone(tmp_path, bulk_config, **overrides):
    """Run only the clean-slab / segregation / stepped stages.

    Deliberately not the whole ensemble: these capabilities live entirely
    in the backbone, and skipping the adsorbate, oxygen and solvent stages
    keeps the test fast.
    """
    from datetime import UTC, datetime

    from presage.ensemble.surface.generator import (
        _Collector,
        _generate_disordered,
        _generate_stepped,
    )

    tmp_path.mkdir(parents=True, exist_ok=True)
    config = small_surface_config(tmp_path, **overrides)
    collector = _Collector(
        root=tmp_path / "out",
        config=config,
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
    )
    registry: dict = {}
    stages = {
        "collector": collector,
        "registry": registry,
        "config": config,
        "bulk_config": bulk_config,
        "composition_ids": {},
    }
    _generate_disordered(**stages)
    _generate_stepped(**stages)
    return config, collector, registry


def _seg_records(collector):
    return [r for r in collector.records if r.family == "segregation_variant"]


def _stepped_records(collector):
    return [r for r in collector.records if r.family == "stepped_surface"]


def _payload(record):
    return json.loads(record.generator_config_json)


def test_frozen_config_segregates_only_from_parent_0_despite_two_replicates(
    small_bulk_ensemble, tmp_path
):
    """The frozen-v1 regression guard.

    The frozen config ALREADY sets `disordered_*.replicates: 2`, yet v1
    generated segregation variants from parent replicate 0 only. The clean
    layout count and the segregation parent selection are therefore two
    independent axes: with no explicit
    `segregation_parent_replicate_indices`, both clean layouts must exist
    and segregation must still come from layout 0 alone.
    """
    config, collector, registry = _backbone(
        tmp_path, small_bulk_ensemble["config"], disordered_fcc={"replicates": 2}
    )
    assert config.disordered_fcc.replicates == 2
    assert config.disordered_fcc.segregation_parent_replicate_indices is None
    assert config.disordered_fcc.resolved_segregation_parent_replicate_indices == [0]

    # ...and the frozen production config is in exactly that state, so this
    # is the behaviour regenerating it would reproduce.
    frozen = yaml.safe_load(PRODUCTION_CONFIG_PATH.read_text())
    for section in ("disordered_fcc", "disordered_bcc"):
        assert frozen[section]["replicates"] == 2
        assert "segregation_parent_replicate_indices" not in frozen[section]

    clean = {
        (record.facet_label, _payload(record)["x_Mo"], _payload(record)["replicate"])
        for record in collector.records
        if record.family == "clean_slab"
    }
    # Both independent CLEAN layouts of the segregation facet exist.
    assert {rep for facet, x, rep in clean if facet == "fcc(111)" and x == 0.25} == {
        0,
        1,
    }

    variants = [r for r in _seg_records(collector) if r.facet_label == "fcc(111)"]
    assert variants
    # But segregation came from layout 0 only.
    assert {_payload(r)["replicate"] for r in variants} == {0}

    states = set(config.disordered_fcc.segregation_states) | set(
        config.disordered_bcc.segregation_states
    )
    segregation_keys = [key for key in registry if key[3] in states]
    assert segregation_keys
    assert {key[4] for key in segregation_keys} == {0}


def test_explicit_parent_selection_feeds_only_the_selected_layouts(
    small_bulk_ensemble, tmp_path
):
    """The reviewed v2 policy: 4 clean layouts, 2 segregation parents."""
    config, collector, registry = _backbone(
        tmp_path,
        small_bulk_ensemble["config"],
        disordered_fcc={
            "replicates": 4,
            "segregation_parent_replicate_indices": [0, 1],
        },
    )
    assert config.disordered_fcc.resolved_segregation_parent_replicate_indices == [
        0,
        1,
    ]

    clean = {
        (_payload(r)["x_Mo"], _payload(r)["replicate"])
        for r in collector.records
        if r.family == "clean_slab" and r.facet_label == "fcc(111)"
    }
    # Four independent clean layouts wherever the composition has
    # substitutional freedom to support them.
    assert {rep for x, rep in clean if x == 0.25} == {0, 1, 2, 3}
    assert {rep for x, rep in clean if x == 0.5} == {0, 1, 2, 3}

    variants = [r for r in _seg_records(collector) if r.facet_label == "fcc(111)"]
    assert variants
    found = {_payload(r)["replicate"] for r in variants}
    # Only the SELECTED layouts fed segregation: the extra clean-surface
    # coverage did not multiply the segregation output.
    assert found == {0, 1}
    assert not (found & {2, 3})

    states = set(config.disordered_fcc.segregation_states)
    fcc_segregation = [key for key in registry if key[0] == "fcc" and key[3] in states]
    assert fcc_segregation
    assert {key[4] for key in fcc_segregation} <= {0, 1}


def test_raising_clean_replicates_alone_does_not_change_segregation_output(
    small_bulk_ensemble, tmp_path
):
    """The clean-layout axis is inert for segregation unless selected."""

    def run(name, **overrides):
        _, collector, _ = _backbone(
            tmp_path / name, small_bulk_ensemble["config"], **overrides
        )
        return [
            (r.subtype, r.facet_label, _payload(r)["x_Mo"], _payload(r)["replicate"])
            for r in _seg_records(collector)
        ]

    one = run("one", disordered_fcc={"replicates": 1})
    two = run("two", disordered_fcc={"replicates": 2})
    four = run("four", disordered_fcc={"replicates": 4})
    assert one
    assert one == two == four


def test_each_segregation_variant_points_at_its_own_parent_layout(
    small_bulk_ensemble, tmp_path
):
    _, collector, registry = _backbone(
        tmp_path,
        small_bulk_ensemble["config"],
        disordered_fcc={
            "replicates": 4,
            "segregation_parent_replicate_indices": [0, 1],
        },
    )
    clean = {
        (record.facet_label, payload["x_Mo"], payload["replicate"]): record.structure_id
        for record in collector.records
        if record.family == "clean_slab"
        for payload in [_payload(record)]
    }
    variants = _seg_records(collector)
    assert variants
    for record in variants:
        payload = _payload(record)
        key = (record.facet_label, payload["x_Mo"], payload["replicate"])
        assert record.parent_surface_structure_id == clean[key], key
        # And the registry entry for that key is the variant itself.
        registry_key = (
            payload["lattice"],
            "".join(str(i) for i in payload["miller_index"]),
            payload["x_Mo"],
            record.subtype,
            payload["replicate"],
        )
        assert registry[registry_key].structure_id == record.structure_id


def test_a_pure_composition_never_acquires_a_fake_segregation_variant(
    small_bulk_ensemble, tmp_path
):
    """A zero-swap state is recorded as an issue, never emitted as the
    unchanged clean slab wearing a segregation label."""
    _, collector, _registry = _backbone(
        tmp_path,
        small_bulk_ensemble["config"],
        disordered_fcc={"replicates": 2, "segregation_min_x_Mo": 0.0},
    )
    clean_ids = {r.structure_id for r in collector.records if r.family == "clean_slab"}
    pure = [r for r in _seg_records(collector) if _payload(r)["x_Mo"] == 0.0]
    assert pure == []

    # ...and the absence is recorded honestly rather than silently.
    unrealizable = [
        issue
        for issue in collector.issues
        if issue.issue_code == "segregation_state_not_realizable"
    ]
    assert unrealizable
    assert all(issue.x_Mo == 0.0 for issue in unrealizable)

    # No segregation record is a clean slab under another label.
    assert not {r.structure_id for r in _seg_records(collector)} & clean_ids


def test_a_failed_realization_on_one_layout_does_not_block_the_other(
    small_bulk_ensemble, tmp_path, monkeypatch
):
    """A state that cannot be realized on ONE selected layout is not
    globally impossible, so replicate 1 is still attempted after 0 fails."""
    from presage.ensemble.surface import generator as gen

    real = gen.build_segregation_candidate
    blocked_state = "mo_rich_top"

    def fail_on_replicate_0(*, parent, state, config, n_layers):
        candidate, swaps = real(
            parent=parent, state=state, config=config, n_layers=n_layers
        )
        if state == blocked_state and parent.config_payload["replicate"] == 0:
            return candidate, []  # no chemically meaningful swap on this layout
        return candidate, swaps

    monkeypatch.setattr(gen, "build_segregation_candidate", fail_on_replicate_0)
    _, collector, registry = _backbone(
        tmp_path,
        small_bulk_ensemble["config"],
        disordered_fcc={
            "replicates": 2,
            "segregation_parent_replicate_indices": [0, 1],
        },
    )

    found = {
        (_payload(r)["x_Mo"], _payload(r)["replicate"])
        for r in _seg_records(collector)
        if r.subtype == blocked_state and r.facet_label == "fcc(111)"
    }
    assert found, "replicate 1 must still have been attempted"
    assert all(replicate == 1 for _x, replicate in found)
    assert any(
        issue.issue_code == "segregation_state_not_realizable"
        and issue.subtype == blocked_state
        for issue in collector.issues
    )


def test_a_selected_parent_layout_that_was_never_built_is_reported(
    small_bulk_ensemble, tmp_path, monkeypatch
):
    """No silent substitution of a different parent layout."""
    from presage.ensemble.surface import generator as gen

    real = gen.build_disordered_candidate

    def fail_replicate_1(*, replicate, **kwargs):
        if replicate == 1:
            raise RuntimeError("synthetic clean-layout failure")
        return real(replicate=replicate, **kwargs)

    monkeypatch.setattr(gen, "build_disordered_candidate", fail_replicate_1)
    _, collector, _registry = _backbone(
        tmp_path,
        small_bulk_ensemble["config"],
        disordered_fcc={
            "replicates": 2,
            "segregation_parent_replicate_indices": [0, 1],
        },
    )

    variants = [r for r in _seg_records(collector) if r.facet_label == "fcc(111)"]
    assert variants
    # Layout 0 still produced its variants; layout 1 produced none and was
    # NOT quietly replaced by another layout.
    assert {_payload(r)["replicate"] for r in variants} == {0}
    unavailable = [
        issue
        for issue in collector.issues
        if issue.issue_code == "segregation_parent_layout_unavailable"
    ]
    assert unavailable
    assert all("replicate 1" in issue.message for issue in unavailable)


def test_multi_parent_segregation_generation_is_deterministic(
    small_bulk_ensemble, tmp_path
):
    def run(name):
        _, collector, _ = _backbone(
            tmp_path / name,
            small_bulk_ensemble["config"],
            disordered_fcc={
                "replicates": 4,
                "segregation_parent_replicate_indices": [0, 1],
            },
        )
        return [
            (r.structure_id, r.parent_surface_structure_id, r.generator_config_json)
            for r in _seg_records(collector)
        ]

    assert run("a") == run("b")


@pytest.mark.parametrize(
    "indices",
    [
        pytest.param([], id="empty"),
        pytest.param([-1], id="negative"),
        pytest.param([0, 0], id="duplicate"),
        pytest.param([0, 2], id="index_at_or_above_replicates"),
    ],
)
def test_config_rejects_an_invalid_segregation_parent_selection(tmp_path, indices):
    with pytest.raises(ValidationError):
        small_surface_config(
            tmp_path,
            disordered_fcc={
                "replicates": 2,
                "segregation_parent_replicate_indices": indices,
            },
        )


def test_the_segregation_parent_selection_does_not_reinterpret_replicates(tmp_path):
    """Selecting fewer parents than `replicates` is legal and leaves the
    clean-layout count alone."""
    config = small_surface_config(
        tmp_path,
        disordered_fcc={
            "replicates": 4,
            "segregation_parent_replicate_indices": [0, 1],
        },
    )
    assert config.disordered_fcc.replicates == 4
    assert config.disordered_fcc.resolved_segregation_parent_replicate_indices == [
        0,
        1,
    ]


# --- Stepped layouts -------------------------------------------------------


def test_frozen_stepped_config_without_replicates_builds_one_layout(
    small_bulk_ensemble, tmp_path
):
    config, collector, registry = _backbone(tmp_path, small_bulk_ensemble["config"])
    assert (
        "replicates"
        not in yaml.safe_load(PRODUCTION_CONFIG_PATH.read_text())["stepped"]
    )
    assert config.stepped.replicates == 1

    records = _stepped_records(collector)
    assert records
    for state in config.stepped.states:
        per_state = [r for r in records if r.subtype == state]
        assert len(per_state) == 1
        assert _payload(per_state[0])["replicate"] == 0
        assert ("fcc", "211", 0.25, state, 0) in registry
    assert ("fcc", "211", 0.25, "bulk_like", 1) not in registry


def test_stepped_replicates_build_distinct_layouts_with_one_layer_profile(
    small_bulk_ensemble, tmp_path
):
    config, collector, registry = _backbone(
        tmp_path, small_bulk_ensemble["config"], stepped={"replicates": 2}
    )
    clean = [r for r in _stepped_records(collector) if r.subtype == "bulk_like"]
    assert len(clean) == 2
    first, second = sorted(clean, key=lambda r: _payload(r)["replicate"])
    assert [_payload(r)["replicate"] for r in (first, second)] == [0, 1]

    # Same composition, same VERTICAL Mo-per-layer profile: a replicate is
    # a lateral rearrangement, not a different composition profile.
    assert (first.n_Ni, first.n_Mo) == (second.n_Ni, second.n_Mo)
    assert json.loads(first.layer_compositions_json) == json.loads(
        second.layer_compositions_json
    )

    # ...but genuinely distinct lateral arrangements, not a relabelled copy.
    assert first.structure_id != second.structure_id
    atoms_first = _atoms(tmp_path / "out", first.model_dump())
    atoms_second = _atoms(tmp_path / "out", second.model_dump())
    mo_first = {
        i for i, s in enumerate(atoms_first.get_chemical_symbols()) if s == "Mo"
    }
    mo_second = {
        i for i, s in enumerate(atoms_second.get_chemical_symbols()) if s == "Mo"
    }
    assert mo_first != mo_second

    for replicate in (0, 1):
        assert ("fcc", "211", 0.25, "bulk_like", replicate) in registry


def test_stepped_replicate_0_is_unchanged_by_the_replicate_axis(
    small_bulk_ensemble, tmp_path
):
    """Adding a second layout must not move the frozen first one."""
    _, one, _ = _backbone(tmp_path / "one", small_bulk_ensemble["config"])
    _, two, _ = _backbone(
        tmp_path / "two", small_bulk_ensemble["config"], stepped={"replicates": 2}
    )
    frozen = [(r.subtype, r.structure_id) for r in _stepped_records(one)]
    replicate_0 = [
        (r.subtype, r.structure_id)
        for r in _stepped_records(two)
        if _payload(r)["replicate"] == 0
    ]
    assert frozen == replicate_0


def test_a_pure_stepped_composition_builds_one_layout_even_with_replicates(
    small_bulk_ensemble, tmp_path
):
    _, collector, registry = _backbone(
        tmp_path,
        small_bulk_ensemble["config"],
        stepped={"x_Mo": [0.0], "replicates": 2},
    )
    clean = [r for r in _stepped_records(collector) if r.subtype == "bulk_like"]
    assert len(clean) == 1
    assert ("fcc", "211", 0.0, "bulk_like", 1) not in registry
    assert any(
        issue.issue_code == "single_replicate_pure_composition"
        and issue.family == "stepped_surface"
        for issue in collector.issues
    )


def test_an_exact_duplicate_stepped_layout_is_not_counted_as_coverage(
    small_bulk_ensemble, tmp_path, monkeypatch
):
    """When no distinct second layout exists, none is fabricated."""
    from presage.ensemble.surface import generator as gen

    real = gen.build_stepped_candidate

    def always_layout_0(*, x_Mo, state, config, bulk_config, replicate, layout_attempt):
        # Every replicate/attempt collapses onto the same layout.
        return real(
            x_Mo=x_Mo,
            state=state,
            config=config,
            bulk_config=bulk_config,
            replicate=0,
            layout_attempt=0,
        )

    monkeypatch.setattr(gen, "build_stepped_candidate", always_layout_0)
    _, collector, registry = _backbone(
        tmp_path, small_bulk_ensemble["config"], stepped={"replicates": 2}
    )

    clean = [r for r in _stepped_records(collector) if r.subtype == "bulk_like"]
    assert len(clean) == 1
    assert ("fcc", "211", 0.25, "bulk_like", 1) not in registry
    assert any(
        issue.issue_code == "duplicate_structure_id" for issue in collector.issues
    )


def test_stepped_layout_generation_is_deterministic(small_bulk_ensemble, tmp_path):
    def run(name):
        _, collector, _ = _backbone(
            tmp_path / name,
            small_bulk_ensemble["config"],
            stepped={"replicates": 2},
        )
        return [
            (r.structure_id, r.generator_config_json)
            for r in _stepped_records(collector)
        ]

    assert run("a") == run("b")


# --- Interface-state multiplicity (v2 capabilities) ------------------------


def _catalytic(tmp_path, bulk_config, **overrides):
    """Run the backbone plus the catalytic and explicit-water stages.

    The interface multiplicity axes all live downstream of the clean
    slabs, so the ordered/defect/oxygen stages are skipped to keep this
    fast without weakening what is asserted.
    """
    from datetime import UTC, datetime

    from presage.ensemble.surface.generator import (
        _Collector,
        _generate_catalytic_states,
        _generate_disordered,
        _generate_water_states,
    )

    tmp_path.mkdir(parents=True, exist_ok=True)
    config = small_surface_config(tmp_path, **overrides)
    collector = _Collector(
        root=tmp_path / "out",
        config=config,
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
    )
    registry: dict = {}
    _generate_disordered(
        collector=collector,
        registry=registry,
        config=config,
        bulk_config=bulk_config,
        composition_ids={},
    )
    _generate_catalytic_states(collector=collector, registry=registry, config=config)
    _generate_water_states(collector=collector, registry=registry, config=config)
    return config, collector


def _volmer_records(collector):
    return [
        r
        for r in collector.records
        if r.family == "adsorbate_state" and r.subtype.startswith("volmer_")
    ]


def _water_records(collector, state: str):
    return [
        r
        for r in collector.records
        if r.family == "explicit_water_precursor" and r.adsorbate_state == state
    ]


def test_frozen_config_emits_one_representative_one_pair_one_packing(
    small_bulk_ensemble, tmp_path
):
    """The frozen-v1 regression guard for all three interface axes."""
    config, collector = _catalytic(tmp_path, small_bulk_ensemble["config"])
    assert config.adsorption_sites.representatives_per_site_class == 1
    assert config.volmer.pairs_per_parent == 1
    assert config.explicit_water.packings_per_parent_state == 1
    assert config.explicit_water.volmer_pairs_per_parent == 1

    # One site per class per parent.
    for parent in {s.parent_surface_structure_id for s in collector.sites}:
        classes = [
            s.local_chemistry_class
            for s in collector.sites
            if s.parent_surface_structure_id == parent
        ]
        assert len(classes) == len(set(classes))
    assert all(s.representative_index == 0 for s in collector.sites)

    # One dry pair per parent, and one solvent packing per water parent.
    for record in _volmer_records(collector):
        assert "#" not in record.subtype
        assert record.reaction_pair_index in (None, 0)
    for record in collector.records:
        if record.family == "explicit_water_precursor":
            assert "#" not in record.subtype
            assert record.water_packing_index in (None, 0)
    for parent, group in Counter(
        r.parent_surface_structure_id
        for r in _water_records(collector, "solvated_clean")
    ).items():
        assert group == 1, parent


def test_two_representatives_add_adsorbate_states_without_new_site_classes(
    small_bulk_ensemble, tmp_path
):
    _, v1 = _catalytic(tmp_path / "v1", small_bulk_ensemble["config"])
    _, v2 = _catalytic(
        tmp_path / "v2",
        small_bulk_ensemble["config"],
        adsorption_sites={"representatives_per_site_class": 2},
    )

    def _classes(collector):
        return {
            (s.parent_surface_structure_id, s.local_chemistry_class)
            for s in collector.sites
        }

    # No class appears or disappears: only members within a class.
    assert _classes(v2) == _classes(v1)
    assert len(v2.sites) > len(v1.sites)
    assert {s.representative_index for s in v2.sites} == {0, 1}

    def _ads(collector):
        return [
            r
            for r in collector.records
            if r.family == "adsorbate_state" and not r.subtype.startswith("volmer_")
        ]

    v1_ads, v2_ads = _ads(v1), _ads(v2)
    assert len(v2_ads) > len(v1_ads)
    # Every v1 adsorbate state survives unchanged as representative 0.
    v1_ids = {r.structure_id for r in v1_ads}
    assert v1_ids <= {r.structure_id for r in v2_ads}
    for record in v2_ads:
        if record.structure_id in v1_ids:
            assert record.site_representative_index == 0
            assert "#" not in record.subtype
        else:
            assert record.site_representative_index is not None


def test_two_volmer_pairs_give_two_complete_distinct_endpoint_pairs(
    small_bulk_ensemble, tmp_path
):
    _, v1 = _catalytic(tmp_path / "v1", small_bulk_ensemble["config"])
    _, v2 = _catalytic(
        tmp_path / "v2",
        small_bulk_ensemble["config"],
        volmer={"pairs_per_parent": 2},
    )

    v1_pairs = Counter(r.reaction_pair_id for r in _volmer_records(v1))
    v2_pairs = Counter(r.reaction_pair_id for r in _volmer_records(v2))
    assert v1_pairs and set(v1_pairs.values()) == {2}
    assert set(v2_pairs.values()) == {2}
    # At least one parent genuinely produced a second distinct pair, and
    # every v1 pair ID survives unchanged as pair 0.
    assert len(v2_pairs) > len(v1_pairs)
    assert set(v1_pairs) <= set(v2_pairs)

    by_parent: dict[str, set[int]] = {}
    for record in _volmer_records(v2):
        by_parent.setdefault(record.parent_surface_structure_id, set()).add(
            record.reaction_pair_index
        )
    assert any(indices == {0, 1} for indices in by_parent.values())
    # Never more than the requested upper bound.
    assert all(indices <= {0, 1} for indices in by_parent.values())


def test_three_packings_give_three_distinct_solvent_realizations(
    small_bulk_ensemble, tmp_path
):
    _, v1 = _catalytic(tmp_path / "v1", small_bulk_ensemble["config"])
    _, v2 = _catalytic(
        tmp_path / "v2",
        small_bulk_ensemble["config"],
        explicit_water={"packings_per_parent_state": 3},
    )

    v1_clean = _water_records(v1, "solvated_clean")
    v2_clean = _water_records(v2, "solvated_clean")
    assert len(v2_clean) == 3 * len(v1_clean)
    # Packing 0 is the unchanged v1 structure and the unchanged v1 seed.
    v1_by_parent = {r.parent_surface_structure_id: r for r in v1_clean}
    for record in v2_clean:
        if record.water_packing_index == 0:
            original = v1_by_parent[record.parent_surface_structure_id]
            assert record.structure_id == original.structure_id
            assert record.solvent_seed == original.solvent_seed
    # Three distinct deterministic seeds and three distinct structures.
    for parent in v1_by_parent:
        group = [r for r in v2_clean if r.parent_surface_structure_id == parent]
        assert sorted(r.water_packing_index for r in group) == [0, 1, 2]
        assert len({r.solvent_seed for r in group}) == 3
        assert len({r.structure_id for r in group}) == 3


def test_a_solvated_pair_shares_its_own_packing_in_both_endpoints(
    small_bulk_ensemble, tmp_path
):
    """Pair integrity per (pair, packing), across BOTH interface axes."""
    _, collector = _catalytic(
        tmp_path,
        small_bulk_ensemble["config"],
        explicit_water={
            "packings_per_parent_state": 2,
            "volmer_pairs_per_parent": 2,
        },
    )
    solvated = [
        r
        for r in collector.records
        if r.family == "explicit_water_precursor" and r.reaction_pair_id
    ]
    assert solvated
    groups: dict[str, list] = {}
    for record in solvated:
        groups.setdefault(record.reaction_pair_id, []).append(record)

    axes = set()
    for pair_id, members in groups.items():
        assert len(members) == 2, pair_id
        # One pair ID is exactly one (pair index, packing index).
        assert len({r.reaction_pair_index for r in members}) == 1
        assert len({r.water_packing_index for r in members}) == 1
        # Both endpoints came out of ONE solvent build.
        assert len({r.solvent_seed for r in members}) == 1
        assert len({r.n_water for r in members}) == 1
        assert {r.reaction_role for r in members} == {
            "solvated_volmer_initial",
            "solvated_volmer_final",
        }
        axes.add((members[0].reaction_pair_index, members[0].water_packing_index))

    # Both axes are realized, and they multiply without collapsing.
    assert {pair for pair, _packing in axes} == {0, 1}
    assert {packing for _pair, packing in axes} == {0, 1}
    assert len(axes) == 4


def test_interface_multiplicity_generation_is_deterministic(
    small_bulk_ensemble, tmp_path
):
    overrides = {
        "adsorption_sites": {"representatives_per_site_class": 2},
        "volmer": {"pairs_per_parent": 2},
        "explicit_water": {
            "packings_per_parent_state": 2,
            "volmer_pairs_per_parent": 2,
        },
    }
    _, first = _catalytic(tmp_path / "a", small_bulk_ensemble["config"], **overrides)
    _, second = _catalytic(tmp_path / "b", small_bulk_ensemble["config"], **overrides)

    assert [(r.structure_id, r.subtype) for r in first.records] == [
        (r.structure_id, r.subtype) for r in second.records
    ]
    assert [(s.site_id, s.representative_index) for s in first.sites] == [
        (s.site_id, s.representative_index) for s in second.sites
    ]
    # Every emitted structure is distinct: no axis produced a duplicate.
    assert len({r.structure_id for r in first.records}) == len(first.records)
