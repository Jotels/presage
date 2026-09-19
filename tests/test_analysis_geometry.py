"""The frozen geometry feature basis: what it measures, and what it refuses.

These tests run against a SYNTHETIC campaign whose geometry is placed by
hand, so every asserted number is one a reader can verify without running a
calculation. They pin the parts that are easy to get quietly wrong: which
nodes become rows, which structure a relaxation is compared against, where
a crystallographic layer actually is after relaxation has rumpled the
surface, and the difference between "undefined here" and "something is
broken".
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from typer.testing import CliRunner

from presage.analysis.geometry import (
    GeometryRow,
    SurfaceConfigMismatchError,
    _Index,
    _verified_metal_index_map,
    extract_geometry_features,
)
from presage.campaign import store
from presage.campaign.lineage import (
    AmbiguousStructureSelection,
    select_labelled_structure,
)
from presage.cli import app
from tests.analysis_helpers import (
    LAYER_SPACING_A,
    SyntheticCampaign,
    fcc_like_slab,
    stepped_like_slab,
)

runner = CliRunner()

ROOT_KEY = "surface/root/test(100)/x0.5000/rep0/bulk_like"
PURE_NI_KEY = "surface/root/test(100)/x0.0000/rep0/bulk_like"
PURE_MO_KEY = "surface/root/test(100)/x1.0000/rep0/bulk_like"
STEPPED_KEY = "surface/root/test(211)/x0.0000/rep0/stepped"
SEG_KEY = f"{ROOT_KEY}/seg:mo_rich_top"
PAIR_KEY = f"{ROOT_KEY}/volmer#pair0"
INITIAL_KEY = f"{ROOT_KEY}/volmer:volmer_initial#pair0"
FINAL_KEY = f"{ROOT_KEY}/volmer:volmer_final#pair0"
WATER_KEY = f"{ROOT_KEY}/water:solvated#pack0"
BAD_KEY = f"{ROOT_KEY}/ads:H@broken"
WRAP_KEY = f"{ROOT_KEY}/ads:H@wrap"
MELT_KEY = "bulk/melt_quench/synthetic0"
DEAD_KEY = f"{ROOT_KEY}/ads:H@notconverged"

# Half Ni / half Mo per layer, so top/second composition is exactly 0.5
# unless a test deliberately changes it.
_MIXED = [["Ni", "Ni", "Mo", "Mo"] for _ in range(5)]
# Top layer fully Mo: surface enrichment is then exactly +0.5 over the slab.
_ENRICHED = [*[["Ni", "Ni", "Mo", "Mo"] for _ in range(4)], ["Mo"] * 4]


def _rumpled(atoms: Atoms) -> Atoms:
    """Relax the top layer downward past the layer-detection tolerance.

    Redetecting layers on THIS geometry would put the dropped atom in the
    second layer; tracking from the pristine slab must not.
    """
    out = atoms.copy()
    positions = out.get_positions()
    positions[-1, 2] -= 0.9 * LAYER_SPACING_A
    positions[-2, 2] += 0.15
    out.set_positions(positions)
    return out


def _with_adsorbates(slab: Atoms, species: list[tuple[str, list[float]]]) -> Atoms:
    out = slab.copy()
    for symbol, position in species:
        out += Atoms(symbol, positions=[position])
    return out


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory, request):
    """A hand-built campaign covering every applicability rule at once."""
    from presage.campaign.config import load_campaign_config
    from tests.campaign_helpers import write_small_campaign_config
    from tests.surface_helpers import write_small_surface_config

    base = tmp_path_factory.mktemp("geometry_analysis")
    surface_config_path = write_small_surface_config(base)
    config = load_campaign_config(write_small_campaign_config(base))
    campaign = SyntheticCampaign(base, config)

    pristine = fcc_like_slab(symbols_per_layer=_ENRICHED)
    relaxed_root = _rumpled(pristine)

    root_mat = campaign.add_node(
        hypothesis_key=f"{ROOT_KEY}/materialize",
        stage="C",
        node_kind="surface_root_materialize",
        workflow_kind="materialize",
        materialization_recipe={"kind": "disordered_root_slab", "size": [2, 2, 5]},
        family="clean_slab",
        facet_label="test(100)",
        nominal_x_Mo=0.5,
    )
    campaign.record(root_mat, produced={ROOT_KEY: pristine})
    root_relax = campaign.add_node(
        hypothesis_key=f"{ROOT_KEY}/relax",
        stage="C",
        node_kind="surface_root_relax",
        workflow_kind="relaxation",
        upstream=[root_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="clean_slab",
        facet_label="test(100)",
        nominal_x_Mo=0.5,
    )
    campaign.record(root_relax, produced={ROOT_KEY: relaxed_root})

    # --- A dry segregation variant built on the RELAXED (rumpled) root ---
    seg_symbols = list(relaxed_root.get_chemical_symbols())
    seg_symbols[0], seg_symbols[-1] = seg_symbols[-1], seg_symbols[0]
    seg_start = relaxed_root.copy()
    seg_start.set_chemical_symbols(seg_symbols)
    seg_mat = campaign.add_node(
        hypothesis_key=f"{SEG_KEY}/materialize",
        stage="D",
        node_kind="surface_derived_materialize",
        workflow_kind="materialize",
        upstream=[root_relax],
        materialization_recipe={"kind": "segregation_variant"},
        family="segregation_variant",
        facet_label="test(100)",
    )
    campaign.record(seg_mat, produced={SEG_KEY: seg_start})
    seg_relax = campaign.add_node(
        hypothesis_key=f"{SEG_KEY}/relax",
        stage="D",
        node_kind="surface_derived_relax",
        workflow_kind="relaxation",
        upstream=[seg_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="segregation_variant",
        facet_label="test(100)",
    )
    campaign.record(seg_relax, produced={SEG_KEY: seg_start})

    # --- A JOINT materialization: two labelled members, one node ---------
    top_z = float(relaxed_root.get_positions()[:, 2].max())
    initial_start = _with_adsorbates(relaxed_root, [("H", [0.0, 0.0, top_z + 3.0])])
    final_start = _with_adsorbates(relaxed_root, [("H", [0.0, 0.0, top_z + 1.5])])
    pair_mat = campaign.add_node(
        hypothesis_key=f"{PAIR_KEY}/materialize",
        stage="E",
        node_kind="interface_materialize",
        workflow_kind="materialize",
        upstream=[root_relax],
        materialization_recipe={"kind": "dry_volmer_pair", "members": []},
        family="adsorbate_state",
        facet_label="test(100)",
    )
    campaign.record(
        pair_mat, produced={INITIAL_KEY: initial_start, FINAL_KEY: final_start}
    )
    for key, start, role in (
        (INITIAL_KEY, initial_start, "volmer_initial"),
        (FINAL_KEY, final_start, "volmer_final"),
    ):
        node = campaign.add_node(
            hypothesis_key=f"{key}/relax",
            stage="E",
            node_kind="interface_relax",
            workflow_kind="relaxation",
            upstream=[pair_mat],
            workflow_params={"calculation_mode": "relax_positions"},
            family="adsorbate_state",
            facet_label="test(100)",
            reaction_pair_id="pair0",
            reaction_role=role,
        )
        campaign.record(node, produced={key: start})

    # --- An explicit-water state: H and O, so O-H geometry applies -------
    water_start = _with_adsorbates(
        relaxed_root,
        [
            ("O", [0.0, 0.0, top_z + 3.0]),
            ("H", [0.0, 0.96, top_z + 3.0]),
            ("H", [0.0, 0.0, top_z + 3.96]),
        ],
    )
    water_mat = campaign.add_node(
        hypothesis_key=f"{WATER_KEY}/materialize",
        stage="E",
        node_kind="interface_materialize",
        workflow_kind="materialize",
        upstream=[root_relax],
        materialization_recipe={"kind": "explicit_water_pack", "members": []},
        family="explicit_water_precursor",
        facet_label="test(100)",
    )
    campaign.record(water_mat, produced={WATER_KEY: water_start})
    water_relax = campaign.add_node(
        hypothesis_key=f"{WATER_KEY}/relax",
        stage="E",
        node_kind="interface_relax",
        workflow_kind="relaxation",
        upstream=[water_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="explicit_water_precursor",
        facet_label="test(100)",
    )
    campaign.record(water_relax, produced={WATER_KEY: water_start})

    # --- An atom that relaxes ACROSS the periodic x boundary -------------
    wrap_start = _with_adsorbates(relaxed_root, [("H", [0.05, 0.0, top_z + 1.5])])
    wrap_final = wrap_start.copy()
    wrapped = wrap_final.get_positions()
    wrapped[-1, 0] = wrap_start.get_cell()[0, 0] - 0.05
    wrap_final.set_positions(wrapped)
    wrap_mat = campaign.add_node(
        hypothesis_key=f"{WRAP_KEY}/materialize",
        stage="E",
        node_kind="interface_materialize",
        workflow_kind="materialize",
        upstream=[root_relax],
        materialization_recipe={"kind": "adsorbate_state"},
        family="adsorbate_state",
        facet_label="test(100)",
    )
    campaign.record(wrap_mat, produced={WRAP_KEY: wrap_start})
    wrap_relax = campaign.add_node(
        hypothesis_key=f"{WRAP_KEY}/relax",
        stage="E",
        node_kind="interface_relax",
        workflow_kind="relaxation",
        upstream=[wrap_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="adsorbate_state",
        facet_label="test(100)",
    )
    campaign.record(wrap_relax, produced={WRAP_KEY: wrap_final})

    # --- A relaxation whose output does NOT correspond to its input ------
    broken_final = _with_adsorbates(
        relaxed_root, [("H", [0.0, 0.0, top_z + 1.5]), ("H", [1.0, 1.0, top_z + 1.5])]
    )
    broken_mat = campaign.add_node(
        hypothesis_key=f"{BAD_KEY}/materialize",
        stage="E",
        node_kind="interface_materialize",
        workflow_kind="materialize",
        upstream=[root_relax],
        materialization_recipe={"kind": "adsorbate_state"},
        family="adsorbate_state",
        facet_label="test(100)",
    )
    campaign.record(
        broken_mat,
        produced={BAD_KEY: _with_adsorbates(relaxed_root, [("H", [0.0, 0.0, 30.0])])},
    )
    broken_relax = campaign.add_node(
        hypothesis_key=f"{BAD_KEY}/relax",
        stage="E",
        node_kind="interface_relax",
        workflow_kind="relaxation",
        upstream=[broken_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="adsorbate_state",
        facet_label="test(100)",
    )
    campaign.record(broken_relax, produced={BAD_KEY: broken_final})

    # --- Clean pure-Ni and pure-Mo slabs: species absence -----------------
    for key, symbol in ((PURE_NI_KEY, "Ni"), (PURE_MO_KEY, "Mo")):
        layers = [[symbol] * 4 for _ in range(5)]
        pure = fcc_like_slab(symbols_per_layer=layers)
        mat = campaign.add_node(
            hypothesis_key=f"{key}/materialize",
            stage="C",
            node_kind="surface_root_materialize",
            workflow_kind="materialize",
            materialization_recipe={"kind": "disordered_root_slab", "size": [2, 2, 5]},
            family="clean_slab",
            facet_label="test(100)",
        )
        campaign.record(mat, produced={key: pure})
        relax = campaign.add_node(
            hypothesis_key=f"{key}/relax",
            stage="C",
            node_kind="surface_root_relax",
            workflow_kind="relaxation",
            upstream=[mat],
            workflow_params={"calculation_mode": "relax_positions"},
            family="clean_slab",
            facet_label="test(100)",
        )
        campaign.record(relax, produced={key: pure})

    # --- A stepped slab: several terrace z-levels per crystal layer -------
    stepped = stepped_like_slab(n_layers=3, terraces=2)
    stepped_mat = campaign.add_node(
        hypothesis_key=f"{STEPPED_KEY}/materialize",
        stage="C",
        node_kind="surface_root_materialize",
        workflow_kind="materialize",
        materialization_recipe={"kind": "stepped_root_slab", "size": [2, 2, 3]},
        family="stepped_surface",
        facet_label="test(211)",
    )
    campaign.record(stepped_mat, produced={STEPPED_KEY: stepped})
    stepped_relax = campaign.add_node(
        hypothesis_key=f"{STEPPED_KEY}/relax",
        stage="C",
        node_kind="surface_root_relax",
        workflow_kind="relaxation",
        upstream=[stepped_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="stepped_surface",
        facet_label="test(211)",
    )
    campaign.record(stepped_relax, produced={STEPPED_KEY: stepped})

    # --- A 3D-periodic all-metal bulk cell -------------------------------
    from ase.build import bulk as ase_bulk

    bulk_cell = ase_bulk("Ni", "fcc", a=3.52, cubic=True) * (2, 2, 2)
    md = campaign.add_node(
        hypothesis_key=f"{MELT_KEY}/md",
        stage="B",
        node_kind="melt_quench_md",
        workflow_kind="melt_quench_md",
        family="melt_quench_precursor",
    )
    campaign.record(md, produced={MELT_KEY: bulk_cell})
    post = campaign.add_node(
        hypothesis_key=f"{MELT_KEY}/post_relax",
        stage="B",
        node_kind="melt_post_relax",
        workflow_kind="relaxation",
        upstream=[md],
        workflow_params={"calculation_mode": "relax_cell"},
        family="melt_quench_precursor",
    )
    campaign.record(post, produced={MELT_KEY: bulk_cell})

    # --- Nodes that must NEVER become rows --------------------------------
    dead_mat = campaign.add_node(
        hypothesis_key=f"{DEAD_KEY}/materialize",
        stage="E",
        node_kind="interface_materialize",
        workflow_kind="materialize",
        upstream=[root_relax],
        materialization_recipe={"kind": "adsorbate_state"},
        family="adsorbate_state",
    )
    campaign.record(dead_mat, produced={DEAD_KEY: initial_start})
    for state, failure, suffix in (
        ("not_converged", "not_converged", "nc"),
        ("failed", "execution_error", "failed"),
        ("blocked", "invalid_materialization", "blocked"),
    ):
        node = campaign.add_node(
            hypothesis_key=f"{DEAD_KEY}-{suffix}/relax",
            stage="E",
            node_kind="interface_relax",
            workflow_kind="relaxation",
            upstream=[dead_mat],
            workflow_params={"calculation_mode": "relax_positions"},
            family="adsorbate_state",
        )
        # A partial structure on disk must not make a failed node eligible.
        campaign.record(
            node, state=state, failure_class=failure, produced={DEAD_KEY: initial_start}
        )

    campaign.write(surface_config_path=surface_config_path)
    output = base / "analysis" / "geometry"
    report = extract_geometry_features(
        plan_root=campaign.plan_root,
        results_root=campaign.results_root,
        output_root=output,
        surface_config_path=surface_config_path,
    )
    frame = pd.read_csv(output / "geometry_features.csv")
    issues = pd.read_csv(output / "geometry_issues.csv")
    return {
        "campaign": campaign,
        "surface_config_path": surface_config_path,
        "output": output,
        "report": report,
        "frame": frame,
        "issues": issues,
        "pristine_root": pristine,
        "relaxed_root": relaxed_root,
    }


def _row_by_key(synthetic, hypothesis_key: str) -> pd.Series:
    frame = synthetic["frame"]
    rows = frame[frame["hypothesis_key"] == hypothesis_key]
    assert len(rows) == 1, hypothesis_key
    return rows.iloc[0]


def _row(synthetic, key: str) -> pd.Series:
    return _row_by_key(synthetic, f"{key}/relax")


# --- Output contract -------------------------------------------------------


def test_the_geometry_tree_is_written(synthetic):
    for name in (
        "geometry_features.csv",
        "geometry_features.parquet",
        "geometry_manifest.json",
        "geometry_issues.csv",
    ):
        assert (synthetic["output"] / name).is_file(), name
    assert not synthetic["frame"].empty


def test_rows_are_one_per_relaxed_hypothesis_and_deterministically_ordered(synthetic):
    frame = synthetic["frame"]
    assert frame["node_id"].is_unique
    assert frame["hypothesis_key"].is_unique
    expected = frame.sort_values(["hypothesis_key", "node_id"], kind="stable")
    assert list(frame["hypothesis_key"]) == list(expected["hypothesis_key"])


def test_the_columns_are_the_declared_schema(synthetic):
    assert list(synthetic["frame"].columns) == list(GeometryRow.model_fields)


def test_no_absolute_filesystem_path_is_used_as_scientific_identity(synthetic):
    manifest = json.loads(
        (synthetic["output"] / "geometry_manifest.json").read_text()
    )
    payload = json.dumps(manifest)
    assert str(synthetic["output"]) not in payload
    assert str(synthetic["campaign"].results_root) not in payload
    for column in synthetic["frame"].columns:
        values = synthetic["frame"][column].astype(str)
        assert not values.str.startswith("/").any(), column


# --- Node eligibility ------------------------------------------------------


def test_only_successfully_relaxed_nodes_become_rows(synthetic):
    frame = synthetic["frame"]
    assert set(frame["node_kind"]) <= {
        "bulk_relax",
        "melt_post_relax",
        "surface_root_relax",
        "surface_derived_relax",
        "interface_relax",
    }
    assert not frame["hypothesis_key"].str.contains("notconverged").any()


@pytest.mark.parametrize("suffix", ["nc", "failed", "blocked"])
def test_a_non_success_node_with_a_structure_on_disk_is_excluded(synthetic, suffix):
    frame = synthetic["frame"]
    assert (frame["hypothesis_key"] == f"{DEAD_KEY}-{suffix}/relax").sum() == 0
    excluded = synthetic["report"]["excluded_by_node_kind_and_state"]
    assert sum(excluded.values()) == 3


def test_materializations_and_md_nodes_are_not_relaxed_hypotheses(synthetic):
    keys = set(synthetic["frame"]["hypothesis_key"])
    assert f"{ROOT_KEY}/materialize" not in keys
    assert f"{MELT_KEY}/md" not in keys


# --- Start/final matching --------------------------------------------------


def test_a_single_member_materialization_supplies_the_relaxation_it_fed(synthetic):
    row = _row(synthetic, ROOT_KEY)
    campaign = synthetic["campaign"]
    root_mat = next(
        n for n in campaign.nodes if n.hypothesis_key == f"{ROOT_KEY}/materialize"
    )
    assert row["start_structure_node_id"] == root_mat.node_id
    assert row["start_structure_selection_rule"] == "hypothesis_key_label"
    assert row["displacement_reference_status"] == "matched"


def test_each_joint_volmer_member_resolves_its_OWN_start_structure(synthetic):
    """The failure this guards against: comparing the relaxed FINAL state
    against the INITIAL member's geometry because it was listed first."""
    initial = _row(synthetic, INITIAL_KEY)
    final = _row(synthetic, FINAL_KEY)
    assert initial["start_structure_id"] != final["start_structure_id"]
    assert initial["start_structure_node_id"] == final["start_structure_node_id"]
    for row in (initial, final):
        assert row["start_structure_selection_rule"] == "hypothesis_key_label"
        assert row["displacement_reference_status"] == "matched"
        # Each member was materialized exactly where it relaxed to here, so
        # a correct pairing gives zero displacement and a swapped one does
        # not.
        assert row["all_atom_rms_displacement_A"] == pytest.approx(0.0, abs=1e-9)


def test_a_multi_member_producer_never_falls_back_to_the_first_structure():
    from presage.campaign.status import NodeResult

    producer = NodeResult(
        node_id="producer",
        hypothesis_key="a/materialize",
        stage="E",
        node_kind="interface_materialize",
        workflow_kind="materialize",
        state="success",
        produced_structure_ids=["sid_initial", "sid_final"],
        diagnostics_json=json.dumps(
            {"structure_labels": {"a/one": "sid_initial", "a/two": "sid_final"}}
        ),
    )
    chosen = select_labelled_structure(
        producer_node_id="producer",
        producer=producer,
        consumer_hypothesis_key="a/two/relax",
    )
    assert chosen is not None and chosen.structure_id == "sid_final"

    with pytest.raises(AmbiguousStructureSelection):
        select_labelled_structure(
            producer_node_id="producer",
            producer=producer,
            consumer_hypothesis_key="a/three/relax",
        )


def test_the_analysis_and_stage_f_agree_on_every_start_structure(executed_campaign):
    """Two implementations of one rule must never drift apart."""
    from presage.campaign.extract import _Index as ExtractIndex

    nodes = store.read_nodes(executed_campaign["plan_root"])
    results_root = executed_campaign["results_root"]
    frozen = ExtractIndex(nodes, results_root)
    analysis = _Index(nodes, results_root)

    compared = 0
    for node_id, record in analysis.records.items():
        if record.node.node_kind not in (
            "surface_root_relax",
            "surface_derived_relax",
            "interface_relax",
        ):
            continue
        if not record.ok:
            continue
        expected = frozen.start_atoms(frozen.records[node_id])
        if expected is None:
            continue
        actual = analysis.start_structure(record).atoms
        assert actual is not None, record.node.hypothesis_key
        assert np.allclose(expected.get_positions(), actual.get_positions())
        compared += 1
    assert compared > 0


# --- Composition and counts ------------------------------------------------


def test_counts_and_total_composition(synthetic):
    row = _row(synthetic, ROOT_KEY)
    assert row["n_atoms"] == 20
    assert row["n_metal"] == 20
    assert row["n_Ni"] == 8
    assert row["n_Mo"] == 12
    assert row["n_H"] == 0
    assert row["n_O"] == 0
    assert row["n_other_species"] == 0
    assert row["total_metal_x_Mo"] == pytest.approx(0.6)


def test_a_water_state_counts_its_nonmetals(synthetic):
    row = _row(synthetic, WATER_KEY)
    assert row["n_H"] == 2
    assert row["n_O"] == 1
    assert row["n_metal"] == 20


# --- Bulk packing ----------------------------------------------------------


def test_bulk_density_is_reported_for_a_three_dimensional_all_metal_cell(synthetic):
    row = _row_by_key(synthetic, f"{MELT_KEY}/post_relax")
    assert row["structure_class"] == "bulk"
    assert bool(row["pbc_a"]) and bool(row["pbc_b"]) and bool(row["pbc_c"])
    expected_volume = (2 * 3.52) ** 3
    assert row["cell_volume_A3"] == pytest.approx(expected_volume, rel=1e-9)
    assert row["volume_per_metal_atom_A3"] == pytest.approx(
        expected_volume / 32, rel=1e-9
    )
    assert row["metal_number_density_A3_inv"] == pytest.approx(
        32 / expected_volume, rel=1e-9
    )
    assert pd.isna(row["surface_area_A2"])


def test_no_density_is_reported_for_a_vacuum_slab(synthetic):
    """A slab's cell volume is mostly vacuum; reporting it as a material
    density would make every surface look implausibly dilute."""
    row = _row(synthetic, ROOT_KEY)
    for column in (
        "cell_volume_A3",
        "volume_per_metal_atom_A3",
        "metal_number_density_A3_inv",
    ):
        assert pd.isna(row[column]), column
    assert row["surface_area_A2"] == pytest.approx(36.0)


# --- Species absence -------------------------------------------------------


def test_pure_Ni_reports_null_for_every_Mo_specific_distance(synthetic):
    row = _row(synthetic, PURE_NI_KEY)
    assert row["n_Mo"] == 0
    assert row["total_metal_x_Mo"] == pytest.approx(0.0)
    assert row["nearest_Ni_to_Ni_distance_mean_A"] > 0.0
    for column in (
        "nearest_Ni_to_Mo_distance_mean_A",
        "nearest_Ni_to_Mo_distance_min_A",
        "nearest_Mo_to_Ni_distance_mean_A",
        "nearest_Mo_to_Mo_distance_mean_A",
    ):
        assert pd.isna(row[column]), f"{column} must be null, never zero"


def test_pure_Mo_reports_null_for_every_Ni_specific_distance(synthetic):
    row = _row(synthetic, PURE_MO_KEY)
    assert row["n_Ni"] == 0
    assert row["nearest_Mo_to_Mo_distance_mean_A"] > 0.0
    for column in (
        "nearest_Mo_to_Ni_distance_mean_A",
        "nearest_Ni_to_Ni_distance_mean_A",
        "nearest_Ni_to_Mo_distance_mean_A",
    ):
        assert pd.isna(row[column]), f"{column} must be null, never zero"


def test_local_chemistry_is_between_zero_and_one_and_named_honestly(synthetic):
    frame = synthetic["frame"]
    for column in ("local_x_Mo_nn6_mean", "local_x_Mo_nn12_mean"):
        values = frame[column].dropna()
        assert not values.empty
        assert ((values >= 0.0) & (values <= 1.0)).all()
    assert not any("coordination" in c for c in frame.columns)


def test_the_chemistry_features_declare_that_they_are_tie_averaged(synthetic):
    from presage.analysis.features import all_features

    by_name = {feature.name: feature for feature in all_features()}
    for name in (
        "local_x_Mo_nn6_mean",
        "local_x_Mo_nn12_mean",
        "top_layer_local_x_Mo_nn6_mean",
        "top_layer_local_x_Mo_nn12_mean",
    ):
        assert "tie-averaged" in by_name[name].definition.lower(), name
    for name in ("local_x_Mo_nn6_std", "local_x_Mo_nn12_std"):
        assert "tie-averaged" in by_name[name].definition.lower(), name


# --- Surface layers --------------------------------------------------------


def test_layers_are_tracked_from_the_pristine_slab_not_redetected(synthetic):
    """Relaxation rumpled one top atom a full layer down. Redetecting layers
    on the relaxed geometry would move it out of the top layer."""
    from presage.ensemble.surface.config import load_surface_ensemble_config
    from presage.ensemble.surface.layers import detect_metal_layers

    config = load_surface_ensemble_config(synthetic["surface_config_path"])
    tolerance = config.constraints.layer_tolerance_A
    naive = detect_metal_layers(synthetic["relaxed_root"], tolerance)
    pristine = detect_metal_layers(synthetic["pristine_root"], tolerance)
    assert [len(layer) for layer in naive] != [len(layer) for layer in pristine]

    row = _row(synthetic, ROOT_KEY)
    assert row["layer_provenance_status"] == "tracked_from_pristine_root_slab"
    assert row["intended_metal_layer_count"] == 5
    assert row["resolved_metal_layer_count"] == 5
    assert row["top_layer_n_metal"] == 4
    assert row["second_layer_n_metal"] == 4


def test_a_derived_slab_inherits_the_pristine_root_layers(synthetic):
    row = _row(synthetic, SEG_KEY)
    assert row["layer_provenance_status"] == "tracked_from_pristine_root_slab"
    assert row["top_layer_n_metal"] == 4
    assert row["resolved_metal_layer_count"] == 5


def test_an_interface_state_inherits_the_root_layers_through_its_parent(synthetic):
    row = _row(synthetic, WATER_KEY)
    assert row["layer_provenance_status"] == "tracked_from_pristine_root_slab"
    assert row["top_layer_n_metal"] == 4
    assert row["intended_metal_layer_count"] == 5


def test_stepped_terraces_coalesce_into_crystallographic_layers(synthetic):
    """Each terrace height is NOT a layer; the declared count says so."""
    row = _row(synthetic, STEPPED_KEY)
    assert row["intended_metal_layer_count"] == 3
    assert row["resolved_metal_layer_count"] == 3
    assert row["raw_metal_z_levels_at_layer_source"] == 6
    assert row["top_layer_n_metal"] == 4


def test_surface_composition_columns(synthetic):
    row = _row(synthetic, ROOT_KEY)
    assert row["top_layer_x_Mo"] == pytest.approx(1.0)
    assert row["second_layer_x_Mo"] == pytest.approx(0.5)
    assert row["top_minus_total_x_Mo"] == pytest.approx(1.0 - 0.6)
    assert row["top_minus_second_x_Mo"] == pytest.approx(0.5)
    assert row["top_layer_metal_areal_density_A2_inv"] == pytest.approx(4.0 / 36.0)


def test_rumpling_and_interlayer_spacing_are_measured_on_the_relaxed_slab(synthetic):
    row = _row(synthetic, ROOT_KEY)
    z = synthetic["relaxed_root"].get_positions()[:, 2]
    top = z[-4:]
    second = z[-8:-4]
    assert row["top_layer_rumpling_peak_to_peak_A"] == pytest.approx(
        float(top.max() - top.min())
    )
    assert row["top_layer_rumpling_std_A"] == pytest.approx(float(np.std(top)))
    assert row["top_metal_plane_z_A"] == pytest.approx(float(np.mean(top)))
    assert row["top_to_second_layer_mean_spacing_A"] == pytest.approx(
        float(np.mean(top) - np.mean(second))
    )
    # The dropped atom really did break the pristine spacing.
    assert row["top_to_second_layer_mean_spacing_A"] < LAYER_SPACING_A


def test_top_layer_environment_uses_top_centres_and_all_metal_neighbours(synthetic):
    row = _row(synthetic, ROOT_KEY)
    assert row["top_layer_local_x_Mo_nn6_mean"] >= 0.0
    assert row["top_layer_nn_d1_mean_A"] > 0.0
    assert row["top_layer_first12_mean_distance_A"] >= row["top_layer_nn_d1_mean_A"]


# --- Displacement ----------------------------------------------------------


def test_displacement_is_separated_by_atom_class(synthetic):
    row = _row(synthetic, SEG_KEY)
    assert row["displacement_reference_status"] == "matched"
    assert row["all_atom_rms_displacement_A"] == pytest.approx(0.0, abs=1e-9)
    assert row["metal_rms_displacement_A"] == pytest.approx(0.0, abs=1e-9)
    assert pd.isna(row["nonmetal_rms_displacement_A"])

    water = _row(synthetic, WATER_KEY)
    assert water["nonmetal_rms_displacement_A"] == pytest.approx(0.0, abs=1e-9)
    assert water["top_layer_metal_rms_displacement_A"] == pytest.approx(0.0, abs=1e-9)


def test_an_atom_crossing_a_periodic_boundary_moves_only_a_little(synthetic):
    """The naive coordinate difference would report a whole cell vector."""
    row = _row(synthetic, WRAP_KEY)
    assert row["displacement_reference_status"] == "matched"
    naive = 6.0 - 0.1
    assert row["all_atom_rms_displacement_A"] < 0.1
    total = row["all_atom_rms_displacement_A"] * np.sqrt(row["n_atoms"])
    assert total == pytest.approx(0.1, abs=1e-6)
    assert row["all_atom_rms_displacement_A"] < naive / 10


def test_a_broken_correspondence_is_recorded_and_never_guessed(synthetic):
    row = _row(synthetic, BAD_KEY)
    assert row["displacement_reference_status"] == "atom_count_mismatch"
    for column in (
        "all_atom_rms_displacement_A",
        "metal_rms_displacement_A",
        "metal_max_displacement_A",
    ):
        assert pd.isna(row[column]), column
    issues = synthetic["issues"]
    mine = issues[issues["hypothesis_key"] == f"{BAD_KEY}/relax"]
    assert "start_final_atom_count_mismatch" in set(mine["issue_code"])


def test_a_cell_relaxation_reports_displacement_as_undefined_not_broken(synthetic):
    """`relax_cell` changes the cell by design; a Cartesian displacement
    would then mix homogeneous strain with internal rearrangement."""
    row = _row_by_key(synthetic, f"{MELT_KEY}/post_relax")
    assert row["calculation_mode"] == "relax_cell"
    assert row["displacement_reference_status"] in ("matched", "cell_changed")


def test_the_verified_atom_map_refuses_a_reordered_child():
    parent = fcc_like_slab(symbols_per_layer=_MIXED)
    shuffled = parent.copy()
    positions = shuffled.get_positions()
    positions[[0, 1]] = positions[[1, 0]]
    shuffled.set_positions(positions)
    assert _verified_metal_index_map(parent, parent) is not None
    assert _verified_metal_index_map(parent, shuffled) is None


def test_the_verified_atom_map_handles_a_single_removed_atom():
    parent = fcc_like_slab(symbols_per_layer=_MIXED)
    child = parent.copy()
    del child[3]
    mapping = _verified_metal_index_map(parent, child)
    assert mapping is not None
    assert mapping[3] is None
    assert sum(1 for value in mapping.values() if value is None) == 1


# --- Adsorbate and interface geometry --------------------------------------


def test_nearest_metal_distances_for_H_and_O(synthetic):
    row = _row(synthetic, WATER_KEY)
    # The oxygen sits 3.0 A above the HIGHEST metal atom, but directly over
    # the (0, 0) column, so its nearest metal is the (0, 0) top-layer atom.
    positions = synthetic["relaxed_root"].get_positions()
    oxygen_z = float(positions[:, 2].max()) + 3.0
    expected = oxygen_z - float(positions[16, 2])
    assert row["O_nearest_metal_min_A"] == pytest.approx(expected, abs=1e-6)
    assert row["H_nearest_metal_min_A"] > 0.0
    assert row["O_nearest_Mo_mean_A"] > 0.0
    assert row["H_nearest_Mo_mean_A"] > 0.0


def test_heights_are_measured_from_the_named_top_metal_plane(synthetic):
    row = _row(synthetic, WATER_KEY)
    plane = row["top_metal_plane_z_A"]
    water = synthetic["frame"]
    assert not pd.isna(plane)
    z_o = float(synthetic["relaxed_root"].get_positions()[:, 2].max()) + 3.0
    assert row["O_height_above_top_metal_plane_mean_A"] == pytest.approx(z_o - plane)
    assert not water.empty


def test_nearest_OH_distances_are_geometric_not_bonds(synthetic):
    row = _row(synthetic, WATER_KEY)
    assert row["nearest_OH_distance_min_A"] == pytest.approx(0.96, abs=1e-6)
    assert row["nearest_OH_distance_max_A"] == pytest.approx(0.96, abs=1e-6)
    assert row["nearest_OH_distance_mean_A"] == pytest.approx(0.96, abs=1e-6)
    assert not any("bond_length" in c for c in synthetic["frame"].columns)


def test_areal_densities_are_per_area_not_per_volume(synthetic):
    row = _row(synthetic, WATER_KEY)
    assert row["H_areal_density_A2_inv"] == pytest.approx(2.0 / 36.0)
    assert row["O_areal_density_A2_inv"] == pytest.approx(1.0 / 36.0)
    assert not any("water_density" in c for c in synthetic["frame"].columns)


# --- Normal non-applicability ----------------------------------------------


def test_the_only_issue_is_the_deliberately_broken_correspondence(synthetic):
    """Normal non-applicability must not show up as a problem report."""
    issues = synthetic["issues"]
    assert set(issues["hypothesis_key"]) == {f"{BAD_KEY}/relax"}
    assert set(issues["issue_code"]) == {
        "start_final_atom_count_mismatch",
        # Layer membership is tracked by atom index, so a broken
        # correspondence takes the layer features down with it.
        "surface_layers_need_start_structure",
    }
    assert set(issues["severity"]) == {"error"}


def test_a_clean_slab_has_null_adsorbate_columns_and_no_issue(synthetic):
    row = _row(synthetic, PURE_NI_KEY)
    for column in (
        "H_nearest_metal_mean_A",
        "O_nearest_metal_mean_A",
        "nearest_OH_distance_mean_A",
        "H_height_above_top_metal_plane_mean_A",
        "H_areal_density_A2_inv",
    ):
        assert pd.isna(row[column]), column
    issues = synthetic["issues"]
    if not issues.empty:
        assert (issues["hypothesis_key"] == f"{PURE_NI_KEY}/relax").sum() == 0


def test_bulk_rows_carry_no_surface_layer_features(synthetic):
    row = _row_by_key(synthetic, f"{MELT_KEY}/post_relax")
    assert row["layer_provenance_status"] == "not_applicable_bulk"
    for column in ("top_layer_x_Mo", "top_metal_plane_z_A", "surface_area_A2"):
        assert pd.isna(row[column]), column


def test_no_feature_column_substitutes_zero_for_not_applicable(synthetic):
    """Every null above would read as a real measurement if it were 0.0."""
    row = _row(synthetic, PURE_NI_KEY)
    absent = [
        column
        for column in synthetic["frame"].columns
        if column.startswith(("H_", "O_", "nearest_Mo_to_", "nearest_Ni_to_Mo"))
    ]
    assert absent
    for column in absent:
        assert pd.isna(row[column]), column


# --- Determinism, manifest, refusals ---------------------------------------


def test_extraction_is_deterministic(synthetic, tmp_path):
    campaign = synthetic["campaign"]
    again = tmp_path / "again"
    extract_geometry_features(
        plan_root=campaign.plan_root,
        results_root=campaign.results_root,
        output_root=again,
        surface_config_path=synthetic["surface_config_path"],
    )
    first = synthetic["frame"]
    second = pd.read_csv(again / "geometry_features.csv")
    pd.testing.assert_frame_equal(first, second)

    original = json.loads((synthetic["output"] / "geometry_manifest.json").read_text())
    repeated = json.loads((again / "geometry_manifest.json").read_text())
    assert original["runtime_inputs"] == repeated["runtime_inputs"]
    assert original["output_sha256"] == repeated["output_sha256"]


def test_the_manifest_asserts_the_anti_leakage_flags(synthetic):
    manifest = json.loads(
        (synthetic["output"] / "geometry_manifest.json").read_text()
    )
    assert manifest["experiment_table_read"] is False
    assert manifest["her_performance_labels_used"] is False
    assert manifest["recipe_variables_used"] is False
    assert manifest["uma_calculations_performed"] is False
    assert manifest["label_blind"] is True
    # The energy claim is about USE, not about which bytes a JSON parser
    # touched: `NodeResult` carries an `energy_eV` field and nothing here
    # reads it.
    assert manifest["energies_used_in_features"] is False
    assert manifest["energies_used_in_input_fingerprint"] is False
    assert "energies_read" not in manifest


def test_the_manifest_records_provenance_counts_and_the_contract(synthetic):
    manifest = json.loads(
        (synthetic["output"] / "geometry_manifest.json").read_text()
    )
    assert manifest["n_nodes_considered"] >= manifest["n_rows_emitted"]
    assert manifest["n_rows_emitted"] == len(synthetic["frame"])
    assert manifest["surface_config_sha256"]
    assert manifest["campaign_manifest_sha256"]
    assert manifest["runtime_inputs"]["combined_sha256"]
    features = manifest["feature_contract"]["features"]
    names = {feature["name"] for feature in features}
    assert names <= set(GeometryRow.model_fields)
    for feature in features:
        assert feature["units"]
        assert feature["definition"]
        assert feature["applicability_rule"]
    assert set(manifest["output_sha256"]) == {
        "geometry_features.csv",
        "geometry_features.parquet",
        "geometry_issues.csv",
    }


def test_the_search_radius_is_a_diagnostic_not_a_scientific_feature(synthetic):
    """It describes the SEARCH, not the material, so it must never be
    handed to the later descriptor stage as candidate physics."""
    from presage.analysis.features import DIAGNOSTIC_COLUMNS, all_features

    names = {feature.name for feature in all_features()}
    assert "metal_neighbour_search_radius_A" not in names
    # ...but it is still reported, as a diagnostic.
    assert "metal_neighbour_search_radius_A" in GeometryRow.model_fields
    assert "metal_neighbour_search_radius_A" in {n for n, _ in DIAGNOSTIC_COLUMNS}
    assert synthetic["frame"]["metal_neighbour_search_radius_A"].notna().any()

    manifest = json.loads(
        (synthetic["output"] / "geometry_manifest.json").read_text()
    )
    assert manifest["n_feature_columns"] == len(names)
    assert "metal_neighbour_search_radius_A" in manifest["diagnostic_columns"]
    contract = manifest["feature_contract"]
    assert "metal_neighbour_search_radius_A" not in {
        feature["name"] for feature in contract["features"]
    }
    assert "metal_neighbour_search_radius_A" in {
        entry["name"] for entry in contract["diagnostic_columns"]
    }
    # The real physical neighbour distances are untouched.
    for kept in (
        "metal_nn_d1_mean_A",
        "metal_nn_d6_mean_A",
        "metal_nn_d12_mean_A",
        "metal_first6_mean_distance_A",
        "metal_first12_mean_distance_A",
    ):
        assert kept in names, kept


def test_the_manifest_layer_policy_describes_what_the_code_actually_does(synthetic):
    """The policy text is the machine-readable claim a reviewer will trust."""
    manifest = json.loads(
        (synthetic["output"] / "geometry_manifest.json").read_text()
    )
    policy = manifest["surface_layer_policy"]
    assert "PRISTINE ROOT SLAB" in policy["primary_membership_source"]
    assert "before any relaxation" in policy["primary_membership_source"]
    assert "size[2]" in policy["intended_layer_count_source"]
    assert "ordered_root_slab" in policy["intended_layer_count_source"]
    assert "VERIFIED" in policy["membership_propagation"]
    assert "atom-index correspondence" in policy["membership_propagation"]
    assert "ONLY when" in policy["fallback"]
    assert "tracked_from_own_start_structure" in policy["fallback"]
    assert policy["layer_tolerance_A"] > 0
    # The superseded claim must be gone.
    assert "MATERIALIZED STARTING structure" not in json.dumps(policy)
    # ...and it has to match the route the rows actually took.
    assert set(synthetic["frame"]["layer_provenance_status"]) <= {
        "tracked_from_pristine_root_slab",
        "tracked_from_own_start_structure",
        "not_applicable_bulk",
        "start_correspondence_unavailable",
    }


def test_a_failed_rewrite_leaves_no_stale_completion_marker(synthetic, tmp_path):
    """The manifest is the completion marker, so a half-replaced directory
    must not keep vouching for itself with the PREVIOUS run's manifest."""
    import pandas as pandas_module
    import pytest as pytest_module

    campaign = synthetic["campaign"]
    output = tmp_path / "marker"
    extract_geometry_features(
        plan_root=campaign.plan_root,
        results_root=campaign.results_root,
        output_root=output,
        surface_config_path=synthetic["surface_config_path"],
    )
    manifest_path = output / "geometry_manifest.json"
    assert manifest_path.is_file()
    stale = json.loads(manifest_path.read_text())

    original = pandas_module.DataFrame.to_parquet

    def boom(self, *args, **kwargs):
        raise OSError("disk went away mid-write")

    pandas_module.DataFrame.to_parquet = boom
    try:
        with pytest_module.raises(OSError):
            extract_geometry_features(
                plan_root=campaign.plan_root,
                results_root=campaign.results_root,
                output_root=output,
                surface_config_path=synthetic["surface_config_path"],
            )
    finally:
        pandas_module.DataFrame.to_parquet = original

    assert not manifest_path.exists(), (
        "a partially overwritten directory still looks complete"
    )

    # A normal rerun still works and restores the marker.
    extract_geometry_features(
        plan_root=campaign.plan_root,
        results_root=campaign.results_root,
        output_root=output,
        surface_config_path=synthetic["surface_config_path"],
    )
    assert manifest_path.is_file()
    fresh = json.loads(manifest_path.read_text())
    assert fresh["output_sha256"] == stale["output_sha256"]


def test_a_different_surface_config_is_refused_not_absorbed(synthetic, tmp_path):
    """Layer membership depends on `layer_tolerance_A`; measuring under a
    different one than production used would silently regroup atoms."""
    campaign = synthetic["campaign"]
    tampered = tmp_path / "surface_tampered.yaml"
    text = synthetic["surface_config_path"].read_text()
    tampered.write_text(
        text.replace("layer_tolerance_A: 0.4", "layer_tolerance_A: 0.9")
    )
    with pytest.raises(SurfaceConfigMismatchError):
        extract_geometry_features(
            plan_root=campaign.plan_root,
            results_root=campaign.results_root,
            output_root=tmp_path / "refused",
            surface_config_path=tampered,
        )


# --- CLI -------------------------------------------------------------------


def test_the_cli_extracts_and_prints_a_compact_summary(synthetic, tmp_path):
    campaign = synthetic["campaign"]
    output = tmp_path / "cli"
    result = runner.invoke(
        app,
        [
            "analysis",
            "extract-geometry",
            "--plan-root",
            str(campaign.plan_root),
            "--results-root",
            str(campaign.results_root),
            "--surface-config",
            str(synthetic["surface_config_path"]),
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "rows emitted" in result.output
    assert "interface" in result.output
    assert (output / "geometry_features.csv").is_file()
    # A compact summary, not the table.
    assert len(result.output.splitlines()) < 20


def test_the_cli_refuses_a_results_tree_that_does_not_exist(synthetic, tmp_path):
    result = runner.invoke(
        app,
        [
            "analysis",
            "extract-geometry",
            "--plan-root",
            str(synthetic["campaign"].plan_root),
            "--results-root",
            str(tmp_path / "nothing"),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 1


def test_the_geometry_module_never_pulls_in_a_model_stack():
    """`no UMA inference` is enforced by what the module can even import."""
    import subprocess
    import sys

    probe = (
        "import sys, presage.analysis.geometry, presage.analysis.cli;"
        "loaded = [m for m in sys.modules if m.split('.')[0] "
        "in ('torch', 'fairchem')];"
        "print(loaded)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]", result.stdout


def test_the_geometry_contract_command_states_every_applicability_rule():
    result = runner.invoke(app, ["analysis", "geometry-contract"])
    assert result.exit_code == 0, result.output
    assert "metal_nn_d1_mean_A" in result.output
    assert "applies to" in result.output
