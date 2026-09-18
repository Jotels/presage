"""The three INTERFACE multiplicity axes of the v2 generator capabilities.

Three axes, deliberately kept separate and separately tested:

* site-class representatives -- several genuinely distinct geometries
  inside ONE existing local chemistry class;
* Volmer site pairs -- several distinct valid reaction pairs on one parent;
* explicit-water packings -- several independent solvent realizations of
  one parent/state.

Every axis defaults to 1, and the frozen v1 configs set none of them, so
the first thing each group establishes is that the default reproduces v1
exactly. Nothing here generates a production ensemble, loads a model, or
touches `data/`.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from ase.build import fcc111

from presage.campaign import keys
from presage.campaign.materialize import (
    MaterializationBlocked,
    materialize_dry_volmer_pair,
    materialize_explicit_water,
    production_solvent_seed,
    resolve_recorded_pair_sites,
    select_production_site,
)
from presage.ensemble.composition import derive_seed
from presage.ensemble.surface import adsorbates as ads
from presage.ensemble.surface import water as solvent
from presage.ensemble.surface.config import (
    SurfaceEnsembleConfig,
    load_surface_ensemble_config,
)
from presage.ensemble.surface.disordered import resolve_layers
from presage.ensemble.surface.layers import apply_single_fixatoms
from presage.ensemble.surface.records import realization_suffix
from presage.ensemble.surface.sites import (
    build_site_catalog,
    minimum_image_xy_distance,
    select_class_representatives,
)

from .surface_helpers import small_surface_config_dict

# --- Fixtures --------------------------------------------------------------


def _config(tmp_path, **overrides) -> SurfaceEnsembleConfig:
    raw = small_surface_config_dict()
    for section, values in overrides.items():
        raw[section].update(values)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "surface_multiplicity.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return load_surface_ensemble_config(path)


def _slab(nx: int = 3, ny: int = 3, mo_top: tuple[int, ...] | None = None):
    """A NiMo fcc(111) slab wide enough to hold several sites per class.

    A 3x3 cell exposes nine top-layer atoms, so a local chemistry class
    such as `hollow_Ni3` genuinely has several distinct members -- which is
    the situation the representative axis exists for. The Mo placement is
    fixed, not random, so every test here is a statement about one
    reproducible surface.
    """
    atoms = fcc111("Ni", size=(nx, ny, 4), a=3.52, vacuum=10.0)
    atoms.set_pbc([True, True, False])
    symbols = atoms.get_chemical_symbols()
    top = sorted(range(len(atoms)), key=lambda i: -atoms.get_positions()[i][2])[
        : nx * ny
    ]
    chosen = (0, 5) if mo_top is None and nx * ny > 5 else (mo_top or (0,))
    for index in chosen:
        symbols[sorted(top)[index]] = "Mo"
    atoms.set_chemical_symbols(symbols)
    apply_single_fixatoms(atoms, sorted(range(nx * ny)))
    return atoms


def _catalog(atoms, config, parent: str = "parent"):
    layers = resolve_layers(atoms, config, n_expected=4)
    return build_site_catalog(
        atoms=atoms,
        parent_structure_id=parent,
        miller=(1, 1, 1),
        layers=layers,
        config=config,
    )


def _by_class(sites) -> dict[str, list]:
    out: dict[str, list] = {}
    for site in sites:
        out.setdefault(site.local_chemistry_class, []).append(site)
    return out


# --- Site-class representatives -------------------------------------------


def test_default_config_keeps_exactly_the_frozen_v1_one_representative(tmp_path):
    """No field set -> one representative per class, as v1 built it."""
    config = _config(tmp_path)
    assert config.adsorption_sites.representatives_per_site_class == 1

    sites = _catalog(_slab(), config)
    assert sites
    for class_name, members in _by_class(sites).items():
        assert len(members) == 1, class_name
        assert members[0].representative_index == 0


def test_two_representatives_are_two_genuinely_distinct_sites_of_one_class(tmp_path):
    single = _catalog(_slab(), _config(tmp_path / "one"))
    double = _catalog(
        _slab(),
        _config(
            tmp_path / "two", adsorption_sites={"representatives_per_site_class": 2}
        ),
    )

    grouped = _by_class(double)
    multi = {name: rows for name, rows in grouped.items() if len(rows) > 1}
    assert multi, "the test surface must expose at least one multi-member class"

    for class_name, members in multi.items():
        assert len(members) == 2, class_name
        assert [m.representative_index for m in members] == [0, 1]
        # Genuinely distinct: different IDs and different coordinates.
        assert members[0].site_id != members[1].site_id
        assert (members[0].x_A, members[0].y_A) != (members[1].x_A, members[1].y_A)
        # And the same class -- no class was invented to hit the count.
        assert {m.local_chemistry_class for m in members} == {class_name}

    # No class present in the richer catalog is absent from the v1 one and
    # vice versa: the class DEFINITION is untouched by this axis.
    assert set(grouped) == set(_by_class(single))


def test_representative_zero_is_exactly_the_site_v1_selected(tmp_path):
    single = {s.local_chemistry_class: s for s in _catalog(_slab(), _config(tmp_path))}
    double = _catalog(
        _slab(),
        _config(
            tmp_path / "two", adsorption_sites={"representatives_per_site_class": 2}
        ),
    )
    for site in double:
        if site.representative_index != 0:
            continue
        v1 = single[site.local_chemistry_class]
        assert site.site_id == v1.site_id
        assert (site.x_A, site.y_A, site.z_A) == (v1.x_A, v1.y_A, v1.z_A)
        assert site.selection_priority == v1.selection_priority


def test_extra_representatives_obey_the_periodic_separation_floor(tmp_path):
    config = _config(tmp_path, adsorption_sites={"representatives_per_site_class": 3})
    atoms = _slab()
    floor = config.adsorption_sites.representative_min_separation_A
    cell = atoms.get_cell().array
    for members in _by_class(_catalog(atoms, config)).values():
        for i, first in enumerate(members):
            for second in members[i + 1 :]:
                distance = minimum_image_xy_distance(
                    cell,
                    np.array([first.x_A, first.y_A, first.z_A]),
                    np.array([second.x_A, second.y_A, second.z_A]),
                )
                assert distance >= floor


def test_a_class_with_one_valid_site_still_returns_one(tmp_path):
    """The count is an upper bound: nothing is fabricated to reach it."""
    sites = _catalog(
        _slab(),
        _config(tmp_path, adsorption_sites={"representatives_per_site_class": 2}),
    )
    grouped = _by_class(sites)
    singles = {name: rows for name, rows in grouped.items() if len(rows) == 1}
    assert singles, "this surface must have a class with only one distinct member"
    for members in singles.values():
        assert members[0].representative_index == 0


def test_a_coordinate_duplicate_is_never_counted_as_extra_coverage():
    """Duplicates, periodic images and near-coincidences all fail the floor."""
    cell = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 30.0]])
    base = np.array([1.0, 1.0, 12.0])
    candidates = [
        {"point": base},
        {"point": base.copy()},  # exact duplicate
        {"point": base + np.array([10.0, 0.0, 0.0])},  # periodic image
        {"point": base + np.array([0.2, 0.0, 0.0])},  # near-coincident
    ]
    chosen = select_class_representatives(
        candidates=candidates, cell=cell, limit=4, min_separation_A=1.0
    )
    assert len(chosen) == 1

    # A genuinely separated candidate IS taken, at the same floor.
    candidates.append({"point": base + np.array([3.0, 0.0, 0.0])})
    chosen = select_class_representatives(
        candidates=candidates, cell=cell, limit=4, min_separation_A=1.0
    )
    assert len(chosen) == 2


def test_representative_identity_is_stable_and_repeatable(tmp_path):
    config = _config(tmp_path, adsorption_sites={"representatives_per_site_class": 2})
    first = _catalog(_slab(), config)
    second = _catalog(_slab(), config)
    assert [
        (s.site_id, s.local_chemistry_class, s.representative_index) for s in first
    ] == [(s.site_id, s.local_chemistry_class, s.representative_index) for s in second]
    assert [(s.x_A, s.y_A, s.z_A) for s in first] == [
        (s.x_A, s.y_A, s.z_A) for s in second
    ]
    # IDs distinguish representatives without a collision anywhere.
    assert len({s.site_id for s in first}) == len(first)


@pytest.mark.parametrize("value", [0, -1])
def test_config_rejects_a_non_positive_representative_count(tmp_path, value):
    with pytest.raises(ValueError, match="representatives_per_site_class"):
        _config(tmp_path, adsorption_sites={"representatives_per_site_class": value})


def test_adsorbate_selection_expands_classes_without_changing_which_classes(tmp_path):
    """`max_*_sites` caps CLASSES, so v1 selection is byte-identical."""
    atoms = _slab()
    v1_config = _config(tmp_path)
    v1_sites = _catalog(atoms, v1_config)
    v2_config = _config(
        tmp_path / "two", adsorption_sites={"representatives_per_site_class": 2}
    )
    v2_sites = _catalog(atoms, v2_config)

    for adsorbate in ("H", "OH", "O"):
        v1_chosen = ads.select_sites_for_adsorbate(adsorbate, v1_sites, v1_config)
        v2_chosen = ads.select_sites_for_adsorbate(adsorbate, v2_sites, v2_config)
        v1_classes = [s.local_chemistry_class for s in v1_chosen]
        v2_classes = [s.local_chemistry_class for s in v2_chosen]
        # Same classes, in the same order; only the representatives expand.
        assert dict.fromkeys(v2_classes) == dict.fromkeys(v1_classes)
        assert [s.site_id for s in v1_chosen] == [
            s.site_id for s in v2_chosen if s.representative_index == 0
        ]
        assert len(v2_chosen) >= len(v1_chosen)


def test_production_site_selection_resolves_the_requested_representative(tmp_path):
    atoms = _slab()
    config = _config(tmp_path, adsorption_sites={"representatives_per_site_class": 2})
    sites = _catalog(atoms, config)
    multi = next(rows for rows in _by_class(sites).values() if len(rows) > 1)
    class_name = multi[0].local_chemistry_class

    for index, expected in enumerate(multi):
        chosen = select_production_site(
            sites=sites, requested_class=class_name, representative_index=index
        )
        assert chosen.site_id == expected.site_id

    # A representative the production parent does not physically expose is
    # BLOCKED, never quietly swapped for another one.
    with pytest.raises(MaterializationBlocked, match="representative"):
        select_production_site(
            sites=sites, requested_class=class_name, representative_index=9
        )


def test_a_v1_hypothesis_without_an_index_resolves_to_representative_zero(tmp_path):
    sites = _catalog(
        _slab(),
        _config(tmp_path, adsorption_sites={"representatives_per_site_class": 2}),
    )
    class_name = next(name for name, rows in _by_class(sites).items() if len(rows) > 1)
    chosen = select_production_site(sites=sites, requested_class=class_name)
    assert chosen.representative_index == 0


def test_the_hypothesis_key_carries_the_representative_index():
    row = {
        "structure_id": "s1",
        "family": "adsorbate_state",
        "subtype": "H_hollow_Ni3",
        "generator_config_json": '{"adsorbate": "H", "site_class": "hollow_Ni3"}',
    }
    assert keys.surface_child_key(parent_key="p", row=row) == "p/ads:H@hollow_Ni3"
    assert "site_representative_index" not in keys.child_materialization_recipe(row)

    row["subtype"] = "H_hollow_Ni3#rep1"
    row["generator_config_json"] = (
        '{"adsorbate": "H", "site_class": "hollow_Ni3", "site_representative_index": 1}'
    )
    assert keys.surface_child_key(parent_key="p", row=row) == "p/ads:H@hollow_Ni3#rep1"
    recipe = keys.child_materialization_recipe(row)
    assert recipe["site_class"] == "hollow_Ni3"
    assert recipe["site_representative_index"] == 1


# --- Volmer site pairs -----------------------------------------------------


def _pairs(atoms, sites, config, n):
    selection = ads.select_volmer_pairs_with_geometry(atoms, sites, config, max_pairs=n)
    assert not isinstance(selection, ads.VolmerSelectionFailure), selection
    return selection


def test_one_requested_pair_is_exactly_the_v1_selected_pair(tmp_path):
    atoms = _slab()
    config = _config(tmp_path)
    sites = _catalog(atoms, config)

    legacy = ads.select_volmer_pair_with_geometry(atoms, sites, config)
    assert not isinstance(legacy, ads.VolmerSelectionFailure)
    only = _pairs(atoms, sites, config, 1)
    assert len(only) == 1
    assert (only[0][0].site_id, only[0][1].site_id) == (
        legacy[0].site_id,
        legacy[1].site_id,
    )


def test_two_requested_pairs_are_two_distinct_valid_pairs(tmp_path):
    atoms = _slab()
    config = _config(tmp_path)
    sites = _catalog(atoms, config)
    pairs = _pairs(atoms, sites, config, 2)
    assert len(pairs) == 2

    identities = [frozenset({w.site_id, h.site_id}) for w, h in pairs]
    assert identities[0] != identities[1]
    for water_site, h_site in pairs:
        assert water_site.site_id != h_site.site_id
        assert ads.volmer_pair_geometry_ok(
            water_site=water_site, h_site=h_site, config=config
        )


def test_the_original_pair_stays_pair_index_zero(tmp_path):
    atoms = _slab()
    config = _config(tmp_path)
    sites = _catalog(atoms, config)
    one = _pairs(atoms, sites, config, 1)
    many = _pairs(atoms, sites, config, 4)
    assert (many[0][0].site_id, many[0][1].site_id) == (
        one[0][0].site_id,
        one[0][1].site_id,
    )


def test_a_reversed_or_coincident_pair_is_not_independent_coverage(tmp_path):
    """Order-free identity: the same two sites are one pair, not two."""
    atoms = _slab()
    config = _config(tmp_path)
    sites = _catalog(atoms, config)
    pairs = _pairs(atoms, sites, config, 6)

    identities = [frozenset({w.site_id, h.site_id}) for w, h in pairs]
    assert len(set(identities)) == len(identities)
    # A reversed duplicate would collapse onto an existing identity.
    for water_site, h_site in pairs:
        assert frozenset({h_site.site_id, water_site.site_id}) in identities


def test_only_one_valid_pair_returns_one_rather_than_a_fabricated_second(tmp_path):
    """A two-site catalog admits exactly one pair, and one is returned."""
    atoms = _slab()
    config = _config(tmp_path)
    sites = _catalog(atoms, config)
    ordered = ads.catalog_order(sites)
    two_sites = [ordered[0], ordered[-1]]

    pairs = ads.select_volmer_pairs_with_geometry(atoms, two_sites, config, max_pairs=3)
    if isinstance(pairs, ads.VolmerSelectionFailure):
        pytest.skip("this two-site subset has no geometrically valid pair at all")
    assert len(pairs) == 1


def test_no_pair_at_all_is_reported_not_forced(tmp_path):
    config = _config(tmp_path)
    sites = _catalog(_slab(), config)
    failure = ads.select_volmer_pairs_with_geometry(
        _slab(), sites[:1], config, max_pairs=2
    )
    assert isinstance(failure, ads.VolmerSelectionFailure)
    assert failure.reason_code == "too_few_sites"


def test_pair_selection_is_deterministic(tmp_path):
    atoms = _slab()
    config = _config(tmp_path)
    sites = _catalog(atoms, config)
    first = _pairs(atoms, sites, config, 3)
    second = _pairs(atoms, sites, config, 3)
    assert [(w.site_id, h.site_id) for w, h in first] == [
        (w.site_id, h.site_id) for w, h in second
    ]


def test_each_pair_gets_its_own_reaction_pair_id_and_endpoint_keys():
    first = ads.reaction_pair_id("parent", "dry_volmer")
    assert first == ads.reaction_pair_id("parent", "dry_volmer", pair_index=0)
    second = ads.reaction_pair_id("parent", "dry_volmer", pair_index=1)
    assert first != second

    row = {
        "structure_id": "s1",
        "family": "adsorbate_state",
        "subtype": "volmer_final",
        "generator_config_json": (
            '{"volmer_water_site": "ontop_Mo", "volmer_h_site": "hollow_Ni3"}'
        ),
    }
    assert keys.surface_child_key(parent_key="p", row=row) == "p/volmer:volmer_final"
    v1_recipe = keys.child_materialization_recipe(row)
    assert v1_recipe["water_site_class"] == "ontop_Mo"
    assert "pair_index" not in v1_recipe
    assert "water_site_representative_index" not in v1_recipe

    row["subtype"] = "volmer_final#pair1"
    row["generator_config_json"] = (
        '{"volmer_water_site": "ontop_Mo", "volmer_h_site": "hollow_Ni3", '
        '"volmer_pair_index": 1, "volmer_water_site_representative_index": 0, '
        '"volmer_h_site_representative_index": 1}'
    )
    assert (
        keys.surface_child_key(parent_key="p", row=row) == "p/volmer:volmer_final#pair1"
    )
    recipe = keys.child_materialization_recipe(row)
    assert recipe["role"] == "volmer_final"
    assert recipe["pair_index"] == 1
    assert recipe["h_site_representative_index"] == 1


def test_production_materializes_the_recorded_pair_not_always_pair_zero(tmp_path):
    atoms = _slab()
    config = _config(tmp_path)
    sites = _catalog(atoms, config)
    pairs = _pairs(atoms, sites, config, 2)
    assert pairs[0][0].site_id != pairs[1][0].site_id or (
        pairs[0][1].site_id != pairs[1][1].site_id
    )

    for pair_index, (water_site, h_site) in enumerate(pairs):
        recipe = {
            "water_site_class": water_site.local_chemistry_class,
            "h_site_class": h_site.local_chemistry_class,
            "water_site_representative_index": water_site.representative_index,
            "h_site_representative_index": h_site.representative_index,
            "pair_index": pair_index,
        }
        resolved = resolve_recorded_pair_sites(sites=sites, pair_recipe=recipe)
        assert (resolved[0].site_id, resolved[1].site_id) == (
            water_site.site_id,
            h_site.site_id,
        )

    # The whole joint materialization follows the recorded pair, so pair 1
    # produces a different structure from pair 0.
    def _states(pair_index):
        water_site, h_site = pairs[pair_index]
        return materialize_dry_volmer_pair(
            recipe={
                "kind": "dry_volmer_pair",
                "members": [
                    {
                        "hypothesis_key": f"k{pair_index}",
                        "role": "volmer_initial",
                        "water_site_class": water_site.local_chemistry_class,
                        "h_site_class": h_site.local_chemistry_class,
                        "water_site_representative_index": (
                            water_site.representative_index
                        ),
                        "h_site_representative_index": h_site.representative_index,
                        "pair_index": pair_index,
                    }
                ],
            },
            relaxed_parent=atoms,
            parent_structure_id="parent",
            miller=(1, 1, 1),
            config=config,
            n_layers=4,
        )

    zero = _states(0)["volmer_final"]
    one = _states(1)["volmer_final"]
    assert not np.allclose(
        zero.get_positions()[-3:], one.get_positions()[-3:], atol=1e-6
    )


def test_a_v1_pair_recipe_without_indices_still_materializes_pair_zero(tmp_path):
    atoms = _slab()
    config = _config(tmp_path)
    sites = _catalog(atoms, config)
    water_site, h_site = _pairs(atoms, sites, config, 1)[0]

    legacy = resolve_recorded_pair_sites(
        sites=sites,
        pair_recipe={
            "water_site_class": water_site.local_chemistry_class,
            "h_site_class": h_site.local_chemistry_class,
        },
    )
    assert (legacy[0].site_id, legacy[1].site_id) == (
        water_site.site_id,
        h_site.site_id,
    )


@pytest.mark.parametrize("value", [0, -2])
def test_config_rejects_a_non_positive_pair_count(tmp_path, value):
    with pytest.raises(ValueError, match="pairs_per_parent"):
        _config(tmp_path, volmer={"pairs_per_parent": value})


# --- Explicit-water packings ----------------------------------------------


def test_packing_zero_is_exactly_the_v1_seed(tmp_path):
    base = derive_seed(1234, "solvent", "parent")
    assert solvent.packing_seed(base, 0) == base


def test_further_packings_derive_distinct_deterministic_seeds():
    base = derive_seed(1234, "solvent", "parent")
    seeds = [solvent.packing_seed(base, index) for index in range(3)]
    assert len(set(seeds)) == 3
    assert seeds == [solvent.packing_seed(base, index) for index in range(3)]
    # Derived from the scientific identity, so a different parent gives a
    # different packing 1 -- the axis is not a global counter.
    other = derive_seed(1234, "solvent", "other_parent")
    assert solvent.packing_seed(other, 1) != seeds[1]


def test_three_packings_are_three_distinct_solvent_realizations(tmp_path):
    config = _config(tmp_path, explicit_water={"packings_per_parent_state": 3})
    atoms = _slab(nx=2, ny=2)
    base = derive_seed(config.project_seed, "solvent", "parent")

    packings = []
    for index in range(config.explicit_water.packings_per_parent_state):
        built = solvent.build_solvent_seed(
            atoms=atoms, config=config, seed=solvent.packing_seed(base, index)
        )
        packings.append(built)
    signatures = [solvent.spectator_signature(p, -1) for p in packings]
    assert len(set(signatures)) == 3

    # Packing 0 is byte-identical to the single v1 packing.
    v1 = solvent.build_solvent_seed(atoms=atoms, config=config, seed=base)
    assert solvent.spectator_signature(v1, -1) == signatures[0]


def test_one_packing_gives_both_volmer_endpoints_the_same_spectator_water(tmp_path):
    config = _config(
        tmp_path,
        explicit_water={"packings_per_parent_state": 2},
    )
    atoms = _slab(nx=2, ny=2)
    sites = _catalog(atoms, config)
    selection = ads.select_volmer_pair_with_geometry(atoms, sites, config)
    assert not isinstance(selection, ads.VolmerSelectionFailure)
    water_site, h_site = selection
    initial, final = ads.volmer_placements(
        water_site=water_site, h_site=h_site, config=config
    )
    reserved = [position for _symbol, position in (*initial, *final)]
    base = derive_seed(config.project_seed, "solvent", "parent")

    signatures = []
    for index in range(2):
        built = solvent.build_solvent_seed(
            atoms=atoms,
            config=config,
            seed=solvent.packing_seed(base, index),
            keep_out_positions=reserved,
        )
        reactive = solvent.choose_reactive_molecule(
            built, np.array([water_site.x_A, water_site.y_A, water_site.z_A])
        )
        first = solvent.assemble_solvated(
            built, reactive_index=reactive, reactive_placements=initial
        )
        second = solvent.assemble_solvated(
            built, reactive_index=reactive, reactive_placements=final
        )
        # The spectator prefix -- everything before the reactive triad --
        # is identical between the two endpoints of ONE packing.
        cut = len(first) - 3
        assert list(first.get_atomic_numbers()[:cut]) == list(
            second.get_atomic_numbers()[:cut]
        )
        assert np.allclose(
            first.get_positions()[:cut], second.get_positions()[:cut], atol=1e-12
        )
        signatures.append(solvent.spectator_signature(built, reactive))

    # ...and different BETWEEN packings, which is the point of the axis.
    assert signatures[0] != signatures[1]


def test_water_hypothesis_keys_and_recipes_carry_the_packing_index():
    row = {
        "structure_id": "s1",
        "family": "explicit_water_precursor",
        "subtype": "solvated_clean",
        "generator_config_json": (
            '{"solvent_state": "solvated_clean", "target_density_g_cm3": 1.0, '
            '"solvent_thickness_A": 6.0}'
        ),
    }
    assert keys.surface_child_key(parent_key="p", row=row) == "p/water:solvated_clean"
    # Packing 0 writes NO index into the recipe: a recipe is hashed into
    # the production node ID, so a frozen v1 recipe must stay byte-identical.
    assert "water_packing_index" not in keys.child_materialization_recipe(row)

    row["subtype"] = "solvated_clean#pack2"
    row["generator_config_json"] = (
        '{"solvent_state": "solvated_clean", "target_density_g_cm3": 1.0, '
        '"solvent_thickness_A": 6.0, "water_packing_index": 2}'
    )
    assert (
        keys.surface_child_key(parent_key="p", row=row)
        == "p/water:solvated_clean#pack2"
    )
    assert keys.child_materialization_recipe(row)["water_packing_index"] == 2


def test_production_solvent_seed_keeps_v1_and_separates_packings():
    v1 = production_solvent_seed(project_seed=7, hypothesis_key="k/water_pack")
    assert v1 == production_solvent_seed(
        project_seed=7, hypothesis_key="k/water_pack", packing_index=0
    )
    seeds = {
        index: production_solvent_seed(
            project_seed=7, hypothesis_key="k/water_pack", packing_index=index
        )
        for index in range(3)
    }
    assert len(set(seeds.values())) == 3
    # The preview and the production side derive a packing the SAME way.
    assert seeds[2] == solvent.packing_seed(v1, 2)


def test_production_water_materialization_follows_the_recorded_packing(tmp_path):
    config = _config(tmp_path, explicit_water={"packings_per_parent_state": 2})
    atoms = _slab(nx=2, ny=2)

    def _clean(packing_index):
        return materialize_explicit_water(
            recipe={
                "kind": "explicit_water_pack",
                "members": [
                    {
                        "hypothesis_key": f"k#pack{packing_index}",
                        "solvent_state": "solvated_clean",
                        "water_packing_index": packing_index,
                    }
                ],
            },
            relaxed_parent=atoms,
            parent_structure_id="parent",
            miller=(1, 1, 1),
            config=config,
            solvent_seed=production_solvent_seed(
                project_seed=config.project_seed,
                hypothesis_key="k/water_pack",
                packing_index=packing_index,
            ),
            n_layers=4,
        )["solvated_clean"]

    zero, one = _clean(0), _clean(1)
    assert len(zero) == len(one)
    assert not np.allclose(zero.get_positions(), one.get_positions(), atol=1e-6)
    # Deterministic: the same packing index rebuilds the same structure.
    assert np.allclose(_clean(1).get_positions(), one.get_positions(), atol=1e-12)


def test_production_water_pair_integrity_holds_within_a_packing(tmp_path):
    config = _config(tmp_path, explicit_water={"packings_per_parent_state": 2})
    atoms = _slab(nx=2, ny=2)
    states = materialize_explicit_water(
        recipe={
            "kind": "explicit_water_pack",
            "members": [
                {
                    "hypothesis_key": "k",
                    "solvent_state": "solvated_volmer_initial",
                    "water_packing_index": 1,
                }
            ],
        },
        relaxed_parent=atoms,
        parent_structure_id="parent",
        miller=(1, 1, 1),
        config=config,
        solvent_seed=production_solvent_seed(
            project_seed=config.project_seed,
            hypothesis_key="k/water_pack",
            packing_index=1,
        ),
        n_layers=4,
    )
    initial = states["solvated_volmer_initial"]
    final = states["solvated_volmer_final"]
    cut = len(initial) - 3
    assert np.allclose(
        initial.get_positions()[:cut], final.get_positions()[:cut], atol=1e-12
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("packings_per_parent_state", 0), ("volmer_pairs_per_parent", 0)],
)
def test_config_rejects_a_non_positive_water_multiplicity(tmp_path, field, value):
    with pytest.raises(ValueError, match=field):
        _config(tmp_path, explicit_water={field: value})


# --- The axes stay independent --------------------------------------------


def test_the_realization_suffix_keeps_every_axis_separately_readable():
    assert realization_suffix() == ""
    assert (
        realization_suffix(representative_index=0, pair_index=0, packing_index=0) == ""
    )
    assert realization_suffix(representative_index=1) == "#rep1"
    assert realization_suffix(pair_index=1, packing_index=2) == "#pair1#pack2"
    assert realization_suffix(packing_index=2) == "#pack2"


def test_pair_and_packing_indices_stay_independent_in_keys_and_recipes():
    def _row(pair_index, packing_index):
        return {
            "structure_id": "s",
            "family": "explicit_water_precursor",
            "subtype": "solvated_volmer_final",
            "generator_config_json": (
                '{"solvent_state": "solvated_volmer_final", '
                '"target_density_g_cm3": 1.0, "solvent_thickness_A": 6.0, '
                '"volmer_water_site": "ontop_Mo", "volmer_h_site": "hollow_Ni3", '
                '"volmer_water_site_representative_index": 0, '
                '"volmer_h_site_representative_index": 1, '
                f'"volmer_pair_index": {pair_index}, '
                f'"water_packing_index": {packing_index}}}'
            ),
        }

    seen = set()
    for pair_index in range(2):
        for packing_index in range(3):
            row = _row(pair_index, packing_index)
            key = keys.surface_child_key(parent_key="p", row=row)
            recipe = keys.child_materialization_recipe(row)
            assert recipe.get("pair_index", 0) == pair_index
            assert recipe.get("water_packing_index", 0) == packing_index
            seen.add(key)
    # 2 pairs x 3 packings = 6 distinct hypothesis keys, never 6 collapsed
    # into one axis.
    assert len(seen) == 6
    assert "p/water:solvated_volmer_final" in seen
    assert "p/water:solvated_volmer_final#pair1#pack2" in seen


def _water_row(state: str, *, pair_index: int | None = None, packing_index: int = 0):
    payload = {
        "solvent_state": state,
        "target_density_g_cm3": 1.0,
        "solvent_thickness_A": 6.0,
        "water_packing_index": packing_index,
    }
    if pair_index is not None:
        payload.update(
            {
                "volmer_pair_index": pair_index,
                "volmer_water_site": "ontop_Mo",
                "volmer_h_site": "hollow_Ni3",
                "volmer_water_site_representative_index": 0,
                "volmer_h_site_representative_index": 0,
            }
        )
    import json as _json

    return {
        "structure_id": f"{state}-{pair_index}-{packing_index}",
        "family": "explicit_water_precursor",
        "subtype": state,
        "generator_config_json": _json.dumps(payload),
    }


def test_two_packings_of_one_parent_are_two_materialization_groups():
    """A solvent box is not shared across packings, nor across pairs."""
    groups: dict[str, list] = {}
    rows = [
        _water_row("solvated_clean", packing_index=0),
        _water_row("solvated_volmer_initial", pair_index=0, packing_index=0),
        _water_row("solvated_volmer_final", pair_index=0, packing_index=0),
        _water_row("solvated_volmer_initial", pair_index=1, packing_index=0),
        _water_row("solvated_volmer_final", pair_index=1, packing_index=0),
        _water_row("solvated_clean", packing_index=1),
        _water_row("solvated_volmer_initial", pair_index=0, packing_index=1),
        _water_row("solvated_volmer_final", pair_index=0, packing_index=1),
    ]
    for row in rows:
        groups.setdefault(keys.water_group_discriminator(row), []).append(row)

    # `solvated_clean` joins pair 0 of its own packing, exactly as v1
    # grouped its single clean state with its single pair.
    assert sorted(groups) == ["", "#pack1", "#pair1"]
    assert len(groups[""]) == 3
    assert len(groups["#pack1"]) == 3
    assert len(groups["#pair1"]) == 2
    assert keys.joint_group_suffix(groups[""]) == ""
    assert keys.joint_group_suffix(groups["#pack1"]) == "#pack1"
    assert keys.joint_group_suffix(groups["#pair1"]) == "#pair1"


def test_a_joint_group_never_mixes_two_realizations():
    from presage.campaign import produce

    recipe = {
        "kind": "explicit_water_pack",
        "members": [
            {"hypothesis_key": "a", "water_packing_index": 1},
            {"hypothesis_key": "b", "water_packing_index": 1},
        ],
    }
    assert produce._group_index(recipe, "water_packing_index") == 1
    assert produce._group_index(recipe, "pair_index") == 0

    recipe["members"][1]["water_packing_index"] = 2
    with pytest.raises(MaterializationBlocked, match="two different realizations"):
        produce._group_index(recipe, "water_packing_index")


# --- Pair 0 is preserved, and ranking is not overridden --------------------


def _bare_cell(size: float = 40.0):
    """An empty periodic cell.

    Pair selection reads the parent only for its cell (minimum-image
    distances between sites), so a hand-built catalog needs no metals. A
    large cell keeps every separation below here its own plain distance.
    """
    from ase import Atoms

    return Atoms(cell=[size, size, 30.0], pbc=[True, True, False])


def _hand_site(
    site_id: str,
    x: float,
    y: float,
    *,
    priority: int,
    n_Ni: int,
    n_Mo: int,
    class_name: str,
    representative_index: int = 0,
):
    from presage.ensemble.surface.records import AdsorptionSiteRecord

    return AdsorptionSiteRecord(
        site_id=site_id,
        parent_surface_structure_id="parent",
        geometric_site_type="ontop",
        local_chemistry_class=class_name,
        x_A=x,
        y_A=y,
        z_A=10.0,
        frac_x=0.0,
        frac_y=0.0,
        nearby_metal_indices_json="[]",
        nearby_metal_species_json="[]",
        n_local_Ni=n_Ni,
        n_local_Mo=n_Mo,
        coordination_count=n_Ni + n_Mo,
        selection_priority=priority,
        representative_index=representative_index,
        source_library="test",
        source_library_version="0",
    )


def _ranking_catalog():
    """A/B/C/D/E laid out so the ranking is known by construction.

    A is the only Mo-containing site, so it is water site 0 and every pair
    on A outranks every pair on another water site. B is A's preferred
    partner (Ni-containing and inside the separation window), C is next in
    catalog order, and D/E are a fully DISJOINT valid pair that ranks
    below all of them. B and C sit on perpendicular directions from A, so
    the two hypotheses also realize different endpoint geometries.
    """
    return [
        _hand_site("A", 0.0, 0.0, priority=0, n_Ni=0, n_Mo=1, class_name="ontop_Mo"),
        _hand_site("B", 3.0, 0.0, priority=4, n_Ni=1, n_Mo=0, class_name="ontop_Ni"),
        _hand_site("C", 0.0, 3.5, priority=1, n_Ni=0, n_Mo=0, class_name="hollow_X"),
        _hand_site("D", 20.0, 20.0, priority=2, n_Ni=0, n_Mo=0, class_name="hollow_Y"),
        _hand_site("E", 23.0, 20.0, priority=3, n_Ni=0, n_Mo=0, class_name="hollow_Z"),
    ]


def test_pair_one_follows_the_ranking_and_is_not_replaced_by_a_disjoint_pair(tmp_path):
    """Sharing a site does NOT make a pair non-independent.

    (water A, H C) is a different reaction hypothesis from (water A, H B),
    so the higher-ranked A/C must be pair 1. Taking the fully disjoint
    D/E instead would silently re-rank the scientific heuristic to serve a
    diversity preference that is not part of the contract.
    """
    config = _config(tmp_path)
    atoms = _bare_cell()
    sites = _ranking_catalog()
    by_id = {s.site_id: s for s in sites}

    # Premise 1: D/E really is a valid pair, so it COULD have been chosen.
    disjoint = ads.select_volmer_pairs_with_geometry(
        atoms, [by_id["D"], by_id["E"]], config, max_pairs=1
    )
    assert not isinstance(disjoint, ads.VolmerSelectionFailure), disjoint

    pairs = _pairs(atoms, sites, config, 2)
    assert [(w.site_id, h.site_id) for w, h in pairs] == [("A", "B"), ("A", "C")]

    # Premise 2: pair 1 shares its water site with pair 0 -- which is
    # exactly the situation the removed diversity rule used to override.
    assert pairs[0][0].site_id == pairs[1][0].site_id


def test_a_shared_site_pair_is_still_gated_on_geometry(tmp_path):
    """Ranking order is followed, but never past the geometry gate."""
    config = _config(tmp_path)
    atoms = _bare_cell()
    sites = _ranking_catalog()
    for water_site, h_site in _pairs(atoms, sites, config, 3):
        assert ads.volmer_pair_geometry_ok(
            water_site=water_site, h_site=h_site, config=config
        )


def test_two_pairs_never_realize_the_same_endpoint_geometry(tmp_path):
    """Distinct site pairs must also be distinct STRUCTURES.

    The initial endpoint is an intact H2O on the water site oriented away
    from the H partner, so two partners COLLINEAR with the water site
    realize a byte-identical initial endpoint. Such a pair cannot be
    persisted as an independent pair -- one of its two endpoints would be
    dropped as an exact duplicate, leaving a half pair -- so it is not
    counted as additional coverage.
    """
    config = _config(tmp_path)
    atoms = _bare_cell()
    # B, C and D are collinear with A, so every A-pair among them builds
    # the same volmer_initial. Only ONE of them is independent coverage.
    sites = [
        _hand_site("A", 0.0, 0.0, priority=0, n_Ni=0, n_Mo=1, class_name="ontop_Mo"),
        _hand_site("B", 3.0, 0.0, priority=1, n_Ni=1, n_Mo=0, class_name="ontop_Ni"),
        _hand_site("C", 4.0, 0.0, priority=2, n_Ni=0, n_Mo=0, class_name="hollow_X"),
        _hand_site("D", 5.0, 0.0, priority=3, n_Ni=0, n_Mo=0, class_name="hollow_Y"),
    ]
    pairs = _pairs(atoms, sites, config, 3)
    realized = [
        ads._placement_identity(
            ads.volmer_placements(water_site=w, h_site=h, config=config)[0]
        )
        for w, h in pairs
    ]
    assert len(set(realized)) == len(realized)


# --- Expanding the site catalog never redefines pair 0 ---------------------


def _core_parents(tmp_path, bulk_config, **overrides):
    """The catalytic-core parents of the small fixture ensemble.

    The real frozen fixtures, not a hand-built toy: the representative
    axis must be shown not to disturb pair 0 on the surfaces the ensemble
    actually carries.
    """
    from datetime import UTC, datetime

    from presage.ensemble.surface.generator import (
        _catalytic_parents,
        _Collector,
        _generate_disordered,
    )

    from .surface_helpers import small_surface_config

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
    parents = _catalytic_parents(registry=registry, config=config, collector=collector)
    return config, parents


def _parent_catalog(parent, config):
    return build_site_catalog(
        atoms=parent.atoms,
        parent_structure_id=parent.structure_id,
        miller=parent.miller,
        layers=parent.layers,
        config=config,
    )


def test_a_richer_catalog_never_moves_pair_zero_on_the_real_fixtures(
    small_bulk_ensemble, tmp_path
):
    """EXPANSION, NOT REDEFINITION, across every catalytic-core fixture.

    Enabling a second representative per site class introduces new
    candidate partner sites into the ranking. Pair 0 must stay the pair
    the representative-0 (frozen v1) catalog selects on EVERY parent;
    the extra representatives may only add further pairs.
    """
    v1_config, v1_parents = _core_parents(
        tmp_path / "v1", small_bulk_ensemble["config"]
    )
    v2_config, v2_parents = _core_parents(
        tmp_path / "v2",
        small_bulk_ensemble["config"],
        adsorption_sites={"representatives_per_site_class": 2},
    )
    assert v1_parents, "the fixture ensemble produced no catalytic-core parent"

    compared = 0
    richer = 0
    for v1_parent, v2_parent in zip(v1_parents, v2_parents, strict=True):
        assert v1_parent.structure_id == v2_parent.structure_id
        v1_sites = _parent_catalog(v1_parent, v1_config)
        v2_sites = _parent_catalog(v2_parent, v2_config)
        assert len(v2_sites) >= len(v1_sites)
        if len(v2_sites) > len(v1_sites):
            richer += 1
        # The representative-0 subcatalog IS the v1 catalog, site for site.
        assert [s.site_id for s in v2_sites if s.representative_index == 0] == [
            s.site_id for s in v1_sites
        ]

        v1_pair = ads.select_volmer_pair_with_geometry(
            v1_parent.atoms, v1_sites, v1_config
        )
        if isinstance(v1_pair, ads.VolmerSelectionFailure):
            continue
        v2_pairs = ads.select_volmer_pairs_with_geometry(
            v2_parent.atoms, v2_sites, v2_config, max_pairs=2
        )
        assert not isinstance(v2_pairs, ads.VolmerSelectionFailure), v2_pairs
        assert (v2_pairs[0][0].site_id, v2_pairs[0][1].site_id) == (
            v1_pair[0].site_id,
            v1_pair[1].site_id,
        )
        compared += 1

    assert compared >= 1, "no fixture parent had a v1 Volmer pair to preserve"
    assert richer >= 1, "the representative axis did not enrich any fixture catalog"


def test_a_richer_catalog_may_add_a_pair_without_touching_pair_zero(
    small_bulk_ensemble, tmp_path
):
    """The point of the axis: more hypotheses, same first hypothesis."""
    v1_config, v1_parents = _core_parents(
        tmp_path / "v1", small_bulk_ensemble["config"]
    )
    v2_config, v2_parents = _core_parents(
        tmp_path / "v2",
        small_bulk_ensemble["config"],
        adsorption_sites={"representatives_per_site_class": 2},
    )
    added = 0
    for v1_parent, v2_parent in zip(v1_parents, v2_parents, strict=True):
        v1_sites = _parent_catalog(v1_parent, v1_config)
        v2_sites = _parent_catalog(v2_parent, v2_config)
        v1_only = ads.select_volmer_pairs_with_geometry(
            v1_parent.atoms, v1_sites, v1_config, max_pairs=2
        )
        v2_many = ads.select_volmer_pairs_with_geometry(
            v2_parent.atoms, v2_sites, v2_config, max_pairs=2
        )
        if isinstance(v1_only, ads.VolmerSelectionFailure) or isinstance(
            v2_many, ads.VolmerSelectionFailure
        ):
            continue
        assert (v2_many[0][0].site_id, v2_many[0][1].site_id) == (
            v1_only[0][0].site_id,
            v1_only[0][1].site_id,
        )
        if len(v2_many) > 1:
            added += 1
    assert added >= 1, "the richer catalog never produced a second pair"


def test_a_new_representative_never_re_partners_the_v1_pair(tmp_path):
    """The mechanism BLOCKER 1 is about: a better-ranked new partner.

    A new representative cannot outrank an existing site as the WATER
    site -- inside a class, representative 0 always sorts first. What it
    CAN do is enter the H-partner separation window closer than the v1
    partner and take over as the preferred partner, which would re-partner
    the existing v1 hypothesis rather than add to it. P below is exactly
    that: Ni-containing, in-window, and nearer to A than B is.
    """
    config = _config(tmp_path)
    atoms = _bare_cell()
    canonical = _ranking_catalog()
    closer = _hand_site(
        "P",
        0.0,
        -2.9,
        priority=4,
        n_Ni=1,
        n_Mo=0,
        class_name="ontop_Ni",
        representative_index=1,
    )
    by_id = {s.site_id: s for s in canonical}

    # Premise: A/P is itself a perfectly valid pair and outranks A/B,
    # so nothing but the canonical rule keeps it out of pair 0.
    assert ads.volmer_pair_geometry_ok(
        water_site=by_id["A"], h_site=closer, config=config
    )
    partners = ads._partner_order(atoms, by_id["A"], [*canonical, closer], config)
    assert partners[0].site_id == "P"

    v1_pairs = _pairs(atoms, canonical, config, 1)
    assert (v1_pairs[0][0].site_id, v1_pairs[0][1].site_id) == ("A", "B")

    rich = _pairs(atoms, [*canonical, closer], config, 2)
    assert (rich[0][0].site_id, rich[0][1].site_id) == ("A", "B")
    # The new representative is not discarded -- it becomes an ADDITIONAL
    # hypothesis, which is the whole point of the axis.
    assert rich[1][1].site_id == "P"


def test_the_richer_catalog_may_supply_pair_zero_when_v1_has_none(tmp_path):
    """A surface the v1 catalog cannot pair is rescued, not failed.

    If the representative-0 subcatalog genuinely admits no valid pair,
    reporting a failure while the richer catalog holds a perfectly good
    one would be inventing a deficit.
    """
    config = _config(tmp_path)
    atoms = _bare_cell()
    # A single representative-0 site: too few to pair on its own.
    lonely = _hand_site(
        "A", 0.0, 0.0, priority=0, n_Ni=0, n_Mo=1, class_name="ontop_Mo"
    )
    extra_water = _hand_site(
        "N",
        10.0,
        10.0,
        priority=1,
        n_Ni=0,
        n_Mo=1,
        class_name="ontop_Mo",
        representative_index=1,
    )
    extra_partner = _hand_site(
        "M",
        13.0,
        10.0,
        priority=2,
        n_Ni=1,
        n_Mo=0,
        class_name="ontop_Ni",
        representative_index=1,
    )
    assert isinstance(
        ads.select_volmer_pairs_with_geometry(atoms, [lonely], config, max_pairs=1),
        ads.VolmerSelectionFailure,
    )
    rescued = _pairs(atoms, [lonely, extra_water, extra_partner], config, 1)
    assert len(rescued) == 1
    # The pair exists only because a non-canonical representative supplied
    # the partner the representative-0 catalog did not have.
    assert max(site.representative_index for site in rescued[0]) > 0
    assert ads.volmer_pair_geometry_ok(
        water_site=rescued[0][0], h_site=rescued[0][1], config=config
    )


# --- Output schema version and provenance ---------------------------------


def test_the_generation_output_schema_is_version_two():
    from presage.ensemble.surface.records import SURFACE_GENERATION_SCHEMA_VERSION

    assert SURFACE_GENERATION_SCHEMA_VERSION == 2


def test_the_frozen_v1_manifest_still_reports_schema_one():
    """The frozen v1 ensemble records the schema it was generated under."""
    import json
    from pathlib import Path

    frozen = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "ensembles"
        / "surface"
        / "generation_manifest.json"
    )
    if not frozen.is_file():
        pytest.skip("the frozen v1 surface ensemble is not present in this checkout")
    assert json.loads(frozen.read_text())["generation_schema_version"] == 1


def test_a_schema_one_record_without_the_v2_fields_still_loads():
    """BACKWARD COMPATIBILITY of the persisted record contract.

    Every field the schema-2 bump adds has a default that reproduces the
    v1 single realization, so a stored schema-1 row -- which carries none
    of them -- must still load, keep its own schema version, and default
    each new axis to "the one realization v1 had".
    """
    from presage.ensemble.surface.records import (
        AdsorptionSiteRecord,
        SurfaceStructureRecord,
    )

    v1_row = {
        "structure_id": "s1",
        "family": "adsorbate_state",
        "subtype": "volmer_final",
        "generator_schema_version": 1,
        "production_parent_policy": "preview",
        "production_materialization_stage": "preview",
        "bulk_lattice_family": "fcc",
        "preview_lattice_source": "vegard",
        "task_reason": "interface",
        "lattice_family": "fcc",
        "slab_builder": "ase",
        "slab_builder_version": "3.29.0",
        "surface_area_A2": 10.0,
        "vacuum_A": 12.0,
        "n_atoms": 20,
        "n_metal_atoms": 16,
        "n_Ni": 12,
        "n_Mo": 4,
        "n_layers": 4,
        "fixed_layer_count": 2,
        "fixed_atom_indices_json": "[]",
        "top_layer_indices_json": "[]",
        "second_layer_indices_json": "[]",
        "total_metal_x_Mo": 0.25,
        "cell_volume_A3": 100.0,
        "pbc_json": "[true, true, false]",
        "structure_json_relative_path": "a.json",
        "extxyz_relative_path": "a.xyz",
        "structure_json_sha256": "0" * 64,
        "extxyz_sha256": "0" * 64,
        "created_at": "2024-01-01T00:00:00Z",
        "generator_config_json": "{}",
    }
    record = SurfaceStructureRecord(**v1_row)
    # The row keeps the schema it was written under; it is not relabelled.
    assert record.generator_schema_version == 1
    # Every new axis is absent, which means "the single v1 realization".
    assert record.site_representative_index is None
    assert record.reaction_pair_index is None
    assert record.water_packing_index is None

    v1_site = {
        "site_id": "site_a",
        "parent_surface_structure_id": "s0",
        "geometric_site_type": "ontop",
        "local_chemistry_class": "ontop_Mo",
        "x_A": 0.0,
        "y_A": 0.0,
        "z_A": 10.0,
        "frac_x": 0.0,
        "frac_y": 0.0,
        "nearby_metal_indices_json": "[]",
        "nearby_metal_species_json": "[]",
        "n_local_Ni": 0,
        "n_local_Mo": 1,
        "coordination_count": 1,
        "selection_priority": 0,
        "source_library": "pymatgen",
        "source_library_version": "2026.5.4",
    }
    site = AdsorptionSiteRecord(**v1_site)
    # A v1 catalog held exactly one representative per class: index 0.
    assert site.representative_index == 0


def test_the_site_catalog_environment_is_recorded(tmp_path):
    """scipy and spglib decide which sites survive symmetry reduction.

    The adsorption-site catalog is reduced through pymatgen's
    AdsorbateSiteFinder, which reaches spglib and scipy. Site survivors
    have drifted with those versions before, so an ensemble that does not
    record them cannot be audited.
    """
    from importlib import metadata as importlib_metadata

    from presage.ensemble.surface.generator import _package_versions

    versions = _package_versions()
    for distribution in ("scipy", "spglib"):
        assert versions[distribution] == importlib_metadata.version(distribution)
