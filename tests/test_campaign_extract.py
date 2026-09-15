"""Stage-F descriptor extraction: real values, and real refusals.

Extraction reads only completed results. The compatibility rules are
re-verified against the produced structures at extraction time, and a
violation produces a RECORDED refusal rather than a silently missing (or
worse, silently computed) number.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from presage.campaign.extract import (
    _Refused,
    _require_same_cell,
    _require_same_composition,
    _require_same_task,
    extract_descriptors,
)
from presage.cli import app

runner = CliRunner()


@pytest.fixture(scope="module")
def descriptors(executed_campaign):
    """Every group extracted from the executed campaign."""
    extract_descriptors(
        plan_root=executed_campaign["plan_root"],
        results_root=executed_campaign["results_root"],
        config=executed_campaign["config"],
        bulk_root=executed_campaign["bulk_root"],
    )
    return pd.read_csv(
        executed_campaign["results_root"] / "descriptors" / "descriptors.csv"
    )


def _computed(frame, name):
    rows = frame[(frame["descriptor_name"] == name) & (frame["status"] == "computed")]
    return rows


# --- Output contract ------------------------------------------------------


def test_the_descriptor_tree_is_written(executed_campaign, descriptors):
    root = executed_campaign["results_root"] / "descriptors"
    for name in (
        "descriptors.csv",
        "descriptors.parquet",
        "extraction_manifest.json",
        "extraction_issues.csv",
    ):
        assert (root / name).is_file(), name
    assert not descriptors.empty


def test_every_row_carries_its_provenance(descriptors):
    for row in descriptors.to_dict("records"):
        assert row["descriptor_name"]
        assert row["contract_descriptor_name"]
        assert row["hypothesis_key"]
        assert row["units"]
        assert row["safety_class"]
        assert row["status"] in ("computed", "unavailable", "refused")
        json.loads(row["source_node_ids_json"])
        json.loads(row["source_calculation_ids_json"])
        if row["status"] == "computed":
            assert pd.notna(row["value"])
        else:
            assert isinstance(row["reason"], str) and row["reason"]


def test_the_extraction_manifest_states_the_policy(executed_campaign):
    manifest = json.loads(
        (
            executed_campaign["results_root"]
            / "descriptors"
            / "extraction_manifest.json"
        ).read_text()
    )
    assert manifest["cross_task_energy_differences_allowed"] is False
    assert "No OMat/OC25 subtraction" in manifest["policy"]
    assert manifest["n_rows"] > 0


# --- Bulk descriptors actually computed -----------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "omat_relaxed_energy_eV_per_atom",
        "omat_relaxation_release_eV_per_atom",
        "omat_elemental_mixing_energy_eV_per_atom",
        "omat_fcc_vs_bcc_preference_eV_per_atom",
        "omat_ordered_vs_disordered_preference_eV_per_atom",
        "omat_distortion_relaxation_penalty_eV_per_atom",
        "omat_distortion_recoverability_eV_per_atom",
        "omat_melt_quench_excess_energy_eV_per_atom",
    ],
)
def test_each_bulk_descriptor_is_actually_computed(descriptors, name):
    assert not _computed(descriptors, name).empty, name


def test_bulk_descriptors_are_omat_only(descriptors):
    bulk = descriptors[descriptors["descriptor_group"] == "bulk"]
    assert not bulk.empty
    assert set(bulk["task"].dropna()) <= {"omat"}


def test_fcc_vs_bcc_records_mean_and_spread(descriptors):
    rows = _computed(descriptors, "omat_fcc_vs_bcc_preference_eV_per_atom")
    assert not rows.empty
    extra = json.loads(rows.iloc[0]["extra_json"])
    for key in (
        "fcc_mean_eV_per_atom",
        "fcc_spread_eV_per_atom",
        "bcc_mean_eV_per_atom",
        "bcc_spread_eV_per_atom",
    ):
        assert key in extra


def test_melt_quench_excess_names_its_crystalline_reference(descriptors):
    rows = _computed(descriptors, "omat_melt_quench_excess_energy_eV_per_atom")
    assert not rows.empty
    row = rows.iloc[0]
    assert isinstance(row["reference_hypothesis_key"], str)
    extra = json.loads(row["extra_json"])
    assert extra["selected_crystalline_reference"]
    assert extra["label"] == "melt_quenched_candidate"


def test_mixing_energy_is_not_called_a_hull_energy(descriptors):
    rows = _computed(descriptors, "omat_elemental_mixing_energy_eV_per_atom")
    assert not rows.empty
    extra = json.loads(rows.iloc[0]["extra_json"])
    assert extra["not_a_hull_energy"] is True


# --- OC25 descriptors -----------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "oc25_bulk_reference_proxy_eV_per_atom",
        "oc25_segregation_energy_eV",
        "oc25_dry_volmer_reaction_energy_eV",
        "oc25_solvated_volmer_reaction_energy_eV",
        "oc25_raw_attachment_delta_E_eV",
        "oc25_oxygen_coverage_attachment_proxy_eV",
        "oc25_vacancy_formation_proxy_eV",
        "oc25_elemental_reference_excess_eV_per_A2",
    ],
)
def test_each_surface_descriptor_is_actually_computed(descriptors, name):
    assert not _computed(descriptors, name).empty, name


def test_structural_descriptors_are_compact_and_named(descriptors):
    structural = descriptors[
        descriptors["contract_descriptor_name"] == "oc25_relaxed_structural_descriptors"
    ]
    assert not structural.empty
    names = set(structural["descriptor_name"])
    assert names == {
        "oc25_structural_rms_displacement_A",
        "oc25_structural_total_metal_x_Mo",
        "oc25_structural_final_max_force_eV_per_A",
    }


def test_joint_dry_volmer_pair_members_resolve_their_own_start_structure(
    executed_campaign,
):
    """Each member of a joint materialization is compared against ITS OWN
    starting geometry, never member [0] of the shared materialization."""
    from presage.campaign.extract import _Index

    index = _Index(executed_campaign["nodes"], executed_campaign["results_root"])
    pairs: dict[str, list] = {}
    for record in index.records.values():
        if (
            record.node.node_kind == "interface_relax"
            and record.node.reaction_pair_id
            and record.ok
        ):
            pairs.setdefault(record.node.reaction_pair_id, []).append(record)

    checked = 0
    for pair_id, members in pairs.items():
        if len(members) != 2:
            continue
        starts = [index.start_atoms(m) for m in members]
        assert all(s is not None for s in starts), pair_id
        # Different roles must resolve DIFFERENT starting geometries -- if
        # both silently fell back to member [0] they would be identical.
        assert not np.allclose(starts[0].get_positions(), starts[1].get_positions())
        checked += 1
    assert checked


def test_a_solvated_triples_members_each_resolve_their_own_start_structure(
    executed_campaign,
):
    """The same guarantee for a joint solvated (clean/initial/final) group,
    which has THREE members instead of two."""
    from presage.campaign.extract import _Index

    index = _Index(executed_campaign["nodes"], executed_campaign["results_root"])
    materializations = [
        r
        for r in index.records.values()
        if r.node.node_kind == "interface_materialize"
        and r.ok
        and r.result is not None
        and len(r.result.produced_structure_ids) > 1
        and "water" in r.node.hypothesis_key
    ]
    assert materializations, "expected a solvated joint materialization"

    checked = 0
    for materialization in materializations:
        children = [
            r
            for r in index.records.values()
            if r.node.node_kind == "interface_relax"
            and materialization.node.node_id in r.node.upstream_node_ids
            and r.ok
        ]
        assert len(children) >= 2
        starts = [index.start_atoms(child) for child in children]
        assert all(s is not None for s in starts)
        signatures = {
            tuple(np.round(atoms.get_positions(), 6).flatten().tolist())
            for atoms in starts
        }
        assert len(signatures) == len(children), (
            "distinct solvated pair members must not resolve to the same "
            "starting structure"
        )
        checked += 1
    assert checked


def test_attachment_energies_record_their_added_stoichiometry(descriptors):
    """The offset only cancels between equal additions, so every row says
    what was added."""
    rows = _computed(descriptors, "oc25_raw_attachment_delta_E_eV")
    assert not rows.empty
    for row in rows.to_dict("records"):
        extra = json.loads(row["extra_json"])
        assert extra["added_stoichiometry"]
        assert "SAME added stoichiometry" in extra["comparable_only_to"]


def test_oxygen_coverage_records_delta_n_o(descriptors):
    rows = _computed(descriptors, "oc25_oxygen_coverage_attachment_proxy_eV")
    assert not rows.empty
    extra = json.loads(rows.iloc[0]["extra_json"])
    assert extra["delta_N_O"] >= 1
    assert set(extra["added_stoichiometry"]) == {"O"}


def test_vacancy_proxy_uses_an_oc25_chemical_potential(descriptors):
    rows = _computed(descriptors, "oc25_vacancy_formation_proxy_eV")
    assert not rows.empty
    extra = json.loads(rows.iloc[0]["extra_json"])
    assert extra["removed_species"] in ("Ni", "Mo")
    assert "mu_species_oc25_proxy_eV" in extra
    assert rows.iloc[0]["safety_class"] == "task_consistent_proxy"


def test_surface_descriptors_are_oc25_only(descriptors):
    surface = descriptors[descriptors["descriptor_group"] == "surface"]
    assert set(surface["task"].dropna()) <= {"oc25"}


def test_volmer_reaction_energies_record_the_pair_identity(descriptors):
    rows = _computed(descriptors, "oc25_dry_volmer_reaction_energy_eV")
    assert not rows.empty
    extra = json.loads(rows.iloc[0]["extra_json"])
    assert extra["reaction_pair_id"]
    assert extra["initial_role"].endswith("_initial")
    assert extra["final_role"].endswith("_final")
    assert extra["electronic_energy_only"] is True


def test_neb_barriers_extract_after_stage_g(executed_campaign, descriptors):
    extract_descriptors(
        plan_root=executed_campaign["plan_root"],
        results_root=executed_campaign["results_root"],
        config=executed_campaign["config"],
        groups=("neb",),
        bulk_root=executed_campaign["bulk_root"],
    )
    frame = pd.read_csv(
        executed_campaign["results_root"] / "descriptors" / "descriptors.csv"
    )
    forward = _computed(frame, "oc25_dry_volmer_forward_barrier_eV")
    assert not forward.empty
    extra = json.loads(forward.iloc[0]["extra_json"])
    assert extra["barrier_kind"] == "oc25_electronic_energy_proxy"


# --- Deliberate non-computation -------------------------------------------


def test_absolute_adsorption_and_che_stay_undefined(descriptors):
    for name in (
        "delta_E_H_adsorption_eV",
        "delta_G_H_eV",
        "delta_G_OH_eV",
        "delta_G_O_eV",
        "che_limiting_potential_V",
    ):
        rows = descriptors[descriptors["descriptor_name"] == name]
        assert not rows.empty, name
        assert set(rows["status"]) == {"unavailable"}
        assert rows["value"].isna().all()
        reason = rows.iloc[0]["reason"]
        assert "OMOL" in reason and "OC20" in reason


def test_nothing_is_fabricated(descriptors):
    """No row claims a value without a status of `computed`."""
    for row in descriptors.to_dict("records"):
        if row["status"] != "computed":
            assert pd.isna(row["value"]), row["descriptor_name"]


# --- Compatibility rules refuse, loudly ------------------------------------


class _FakeNode:
    def __init__(self, task: str, kind: str = "relax") -> None:
        self.task_name = task
        self.node_kind = kind


class _FakeRecord:
    def __init__(self, task: str) -> None:
        self.node = _FakeNode(task)
        self.task = task


def test_a_cross_task_difference_is_refused():
    """The hard rule, enforced at extraction, not merely declared."""
    with pytest.raises(_Refused) as excinfo:
        _require_same_task(_FakeRecord("oc25"), _FakeRecord("omat"))
    message = str(excinfo.value)
    assert "cross-task" in message
    assert "never subtracted" in message


def test_same_task_passes():
    _require_same_task(_FakeRecord("oc25"), _FakeRecord("oc25"))


def test_a_composition_mismatch_is_refused():
    from ase.build import bulk as ase_bulk

    a = ase_bulk("Ni", "fcc", a=3.52, cubic=True)
    b = a.copy()
    b.symbols[0] = "Mo"
    with pytest.raises(_Refused) as excinfo:
        _require_same_composition(a, b)
    assert "compositions differ" in str(excinfo.value)


def test_a_cell_mismatch_is_refused():
    from ase.build import bulk as ase_bulk

    a = ase_bulk("Ni", "fcc", a=3.52, cubic=True)
    b = a.copy()
    cell = b.get_cell().array.copy()
    cell[0][0] += 0.1
    b.set_cell(cell, scale_atoms=False)
    with pytest.raises(_Refused) as excinfo:
        _require_same_cell(a, b)
    assert "cells differ" in str(excinfo.value)


def test_a_missing_structure_is_refused_not_guessed():
    with pytest.raises(_Refused):
        _require_same_composition(None, None)


def test_incompatible_results_produce_a_recorded_refusal(
    executed_campaign, tmp_path, monkeypatch
):
    """Corrupt one pair member's cell and confirm extraction REFUSES the
    reaction energy with a recorded reason rather than computing it."""
    import shutil

    from presage.campaign import store
    from presage.campaign.status import read_node_result
    from presage.structures.model import (
        PortableStructure,
        portable_from_ase,
        portable_to_ase,
    )

    results_root = tmp_path / "results"
    shutil.copytree(executed_campaign["results_root"], results_root)
    shutil.rmtree(results_root / "descriptors", ignore_errors=True)

    nodes = store.read_nodes(executed_campaign["plan_root"])
    target = next(
        node
        for node in nodes
        if node.node_kind == "interface_relax"
        and node.reaction_role == "volmer_final"
        and read_node_result(results_root, node.node_id) is not None
        and read_node_result(results_root, node.node_id).state == "success"
    )
    result = read_node_result(results_root, target.node_id)
    path = (
        results_root
        / "nodes"
        / target.node_id
        / "structures"
        / f"{result.produced_structure_ids[0]}.json"
    )
    atoms = portable_to_ase(PortableStructure.model_validate_json(path.read_text()))
    cell = atoms.get_cell().array.copy()
    cell[0][0] += 0.5
    atoms.set_cell(cell, scale_atoms=False)
    path.write_text(portable_from_ase(atoms).model_dump_json())

    extract_descriptors(
        plan_root=executed_campaign["plan_root"],
        results_root=results_root,
        config=executed_campaign["config"],
        groups=("surface",),
        bulk_root=executed_campaign["bulk_root"],
    )
    frame = pd.read_csv(results_root / "descriptors" / "descriptors.csv")
    refused = frame[
        (frame["descriptor_name"] == "oc25_dry_volmer_reaction_energy_eV")
        & (frame["status"] == "refused")
    ]
    assert not refused.empty
    assert "cells differ" in refused.iloc[0]["reason"]


def test_extraction_needs_results_not_just_a_plan(small_campaign_plan, tmp_path):
    result = runner.invoke(
        app,
        [
            "campaign",
            "extract-descriptors",
            "--root",
            str(small_campaign_plan["root"]),
            "--results-root",
            str(tmp_path / "nothing-here"),
            "--config",
            str(small_campaign_plan["config_path"]),
        ],
    )
    assert result.exit_code != 0
    assert "never invented" in result.stdout + str(result.stderr)


def test_extract_cli_writes_the_tables(executed_campaign, tmp_path):
    import shutil

    results_root = tmp_path / "results"
    shutil.copytree(executed_campaign["results_root"], results_root)
    shutil.rmtree(results_root / "descriptors", ignore_errors=True)

    result = runner.invoke(
        app,
        [
            "campaign",
            "extract-descriptors",
            "--root",
            str(executed_campaign["plan_root"]),
            "--results-root",
            str(results_root),
            "--config",
            str(executed_campaign["config_path"]),
            "--bulk-root",
            str(executed_campaign["bulk_root"]),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "computed:" in result.stdout
    assert (results_root / "descriptors" / "descriptors.csv").is_file()


def test_contract_only_mode_still_prints_the_contract(small_campaign_plan):
    result = runner.invoke(
        app,
        [
            "campaign",
            "extract-descriptors",
            "--root",
            str(small_campaign_plan["root"]),
            "--contract-only",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "delta_G_H_eV" in result.stdout
    assert "UNAVAILABLE" in result.stdout
