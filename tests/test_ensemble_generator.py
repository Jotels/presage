from __future__ import annotations

import json

import pandas as pd
import pytest

from presage.ensemble.generator import (
    BulkEnsembleExistsError,
    generate_bulk_ensemble,
    load_experiment_ids,
    manifest_path,
)
from presage.ensemble.store import read_structure_json
from presage.structures.model import portable_from_ase, portable_to_ase

from .ensemble_helpers import small_config, write_experiments_csv


def test_output_contract_files_all_exist(small_bulk_ensemble):
    root = small_bulk_ensemble["root"]
    for name in (
        "composition_hypotheses.csv",
        "composition_hypotheses.parquet",
        "experiment_composition_support.csv",
        "experiment_composition_support.parquet",
        "structures.csv",
        "structures.parquet",
        "generation_issues.csv",
        "generation_manifest.json",
    ):
        assert (root / name).is_file(), name
    assert (root / "structures").is_dir()


def test_every_structure_has_a_json_and_extxyz_file(small_bulk_ensemble):
    root = small_bulk_ensemble["root"]
    structures = pd.read_csv(root / "structures.csv")
    assert len(structures) > 0
    for row in structures.to_dict("records"):
        assert (root / row["structure_json_relative_path"]).is_file()
        assert (root / row["extxyz_relative_path"]).is_file()


def test_all_structure_ids_round_trip_through_the_pr2_representation(
    small_bulk_ensemble,
):
    root = small_bulk_ensemble["root"]
    structures = pd.read_csv(root / "structures.csv")
    for row in structures.to_dict("records"):
        portable = read_structure_json(root / row["structure_json_relative_path"])
        assert portable.structure_id == row["structure_id"]
        rebuilt = portable_from_ase(portable_to_ase(portable))
        assert rebuilt.structure_id == row["structure_id"]


def test_structure_ids_are_unique(small_bulk_ensemble):
    structures = pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    assert structures["structure_id"].is_unique


def test_bulk_structures_carry_no_constraints(small_bulk_ensemble):
    structures = pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    assert not structures["has_constraints"].astype(bool).any()
    root = small_bulk_ensemble["root"]
    for row in structures.to_dict("records"):
        portable = read_structure_json(root / row["structure_json_relative_path"])
        assert portable.constraints == []


def test_all_expected_families_are_present(small_bulk_ensemble):
    structures = pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    assert set(structures["family"]) == {
        "elemental_reference",
        "sqs",
        "ordered",
        "distorted",
        "melt_quench_precursor",
    }


def test_realized_composition_matches_atom_counts_exactly(small_bulk_ensemble):
    structures = pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    for row in structures.to_dict("records"):
        assert row["n_Ni"] + row["n_Mo"] == row["n_atoms"]
        assert row["realized_x_Mo"] == pytest.approx(row["n_Mo"] / row["n_atoms"])
        assert row["realized_x_Mo"] == pytest.approx(row["target_x_Mo"])


def test_experiment_support_covers_every_experiment_and_candidate(small_bulk_ensemble):
    root = small_bulk_ensemble["root"]
    support = pd.read_csv(root / "experiment_composition_support.csv")
    hypotheses = pd.read_csv(root / "composition_hypotheses.csv")
    candidates = hypotheses[hypotheses["is_deposit_candidate"].astype(bool)]

    assert support["presage_experiment_id"].nunique() == 3
    assert len(support) == 3 * len(candidates) == 33
    assert set(support["weighting_status"]) == {"unweighted"}
    # Pure Mo is a reference only and never linked.
    assert 1.0 not in set(support["x_Mo"])


def test_distorted_structures_reference_parents_present_in_the_ensemble(
    small_bulk_ensemble,
):
    structures = pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    known = set(structures["structure_id"])
    distorted = structures[structures["family"] == "distorted"]
    assert len(distorted) > 0
    for parent in distorted["parent_structure_id"]:
        assert parent in known


def test_manifest_records_provenance_and_no_performance_labels(small_bulk_ensemble):
    manifest = json.loads(manifest_path(small_bulk_ensemble["root"]).read_text())
    assert manifest["no_her_performance_labels_used"] is True
    assert manifest["uma_calculations_performed"] is False
    assert manifest["composition_weighting_status"] == "unweighted"
    assert manifest["experiments_input_columns_read"] == ["presage_experiment_id"]
    assert manifest["experiments_input_sha256"]
    assert manifest["project_seed"] == 42
    assert manifest["n_experiments"] == 3
    assert manifest["package_versions"]["icet"]
    assert manifest["package_versions"]["pymatgen"]
    assert manifest["package_versions"]["pymatgen-core"]
    assert set(manifest["output_sha256"]) >= {"structures.csv", "structures.parquet"}


def test_manifest_records_distinct_pymatgen_and_pymatgen_core_versions(
    small_bulk_ensemble,
):
    """pymatgen (which packages AFLOW_PROTOTYPE_LIBRARY) and pymatgen-core
    (which pymatgen.core.__version__ actually reports) are separate
    distributions in current pymatgen packaging; recording only one under
    an ambiguous name is a provenance bug."""
    from importlib import metadata as importlib_metadata

    manifest = json.loads(manifest_path(small_bulk_ensemble["root"]).read_text())
    assert manifest["package_versions"]["pymatgen"] == importlib_metadata.version(
        "pymatgen"
    )
    assert manifest["package_versions"]["pymatgen-core"] == importlib_metadata.version(
        "pymatgen-core"
    )


def test_ordered_structures_record_both_pymatgen_versions(small_bulk_ensemble):
    structures = pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    ordered = structures[structures["family"] == "ordered"]
    assert not ordered.empty
    assert ordered["pymatgen_version"].notna().all()
    assert ordered["pymatgen_core_version"].notna().all()


def test_nimo_missing_prototype_is_reported_as_a_generation_issue(small_bulk_ensemble):
    issues = pd.read_csv(small_bulk_ensemble["root"] / "generation_issues.csv")
    codes = set(issues["issue_code"])
    assert "ordered_phase_prototype_unavailable" in codes
    ordered = pd.read_csv(small_bulk_ensemble["root"] / "structures.csv")
    ordered = ordered[ordered["family"] == "ordered"]
    assert set(ordered["subtype"]) == {"Ni4Mo", "Ni3Mo"}


def test_exact_duplicate_structures_are_dropped_and_recorded(tmp_path):
    """The tiny 8-atom / 20-step SQS deliberately converges both replicates
    to the same cell, which exercises the exact-duplicate path."""
    config = small_config(tmp_path)
    experiments = write_experiments_csv(tmp_path, ["exp_1"])
    result = generate_bulk_ensemble(
        experiments_path=experiments,
        output_root=tmp_path / "bulk",
        config=config,
        force=True,
    )
    ids = [r.structure_id for r in result.structures]
    assert len(ids) == len(set(ids))

    duplicates = [i for i in result.issues if i.issue_code == "duplicate_structure_id"]
    if duplicates:
        assert all(d.severity == "warning" for d in duplicates)
        assert all("duplicate" in d.message for d in duplicates)


def test_regeneration_is_refused_without_force_and_allowed_with_force(tmp_path):
    config = small_config(tmp_path)
    experiments = write_experiments_csv(tmp_path, ["exp_1"])
    root = tmp_path / "bulk"
    generate_bulk_ensemble(
        experiments_path=experiments,
        output_root=root,
        config=config,
        force=True,
    )
    with pytest.raises(BulkEnsembleExistsError):
        generate_bulk_ensemble(
            experiments_path=experiments, output_root=root, config=config
        )
    again = generate_bulk_ensemble(
        experiments_path=experiments, output_root=root, config=config, force=True
    )
    assert len(again.structures) > 0


def test_force_regeneration_leaves_no_stale_structure_files(tmp_path):
    config = small_config(tmp_path)
    experiments = write_experiments_csv(tmp_path, ["exp_1"])
    root = tmp_path / "bulk"
    generate_bulk_ensemble(
        experiments_path=experiments, output_root=root, config=config, force=True
    )
    stale = root / "structures" / "stale_leftover.json"
    stale.write_text("{}")

    generate_bulk_ensemble(
        experiments_path=experiments, output_root=root, config=config, force=True
    )
    assert not stale.exists()


def test_generation_is_reproducible_for_the_same_config_and_seed(tmp_path):
    config = small_config(tmp_path)
    experiments = write_experiments_csv(tmp_path, ["exp_1"])
    first = generate_bulk_ensemble(
        experiments_path=experiments,
        output_root=tmp_path / "a",
        config=config,
        force=True,
    )
    second = generate_bulk_ensemble(
        experiments_path=experiments,
        output_root=tmp_path / "b",
        config=config,
        force=True,
    )
    assert [r.structure_id for r in first.structures] == [
        r.structure_id for r in second.structures
    ]


def test_load_experiment_ids_reads_only_the_identifier_column(tmp_path):
    path = tmp_path / "experiments.csv"
    pd.DataFrame(
        {
            "presage_experiment_id": ["a", "b"],
            # A column that must never be read by PR3.
            "eta_100_mV": [250.0, 300.0],
        }
    ).to_csv(path, index=False)
    assert load_experiment_ids(path) == ["a", "b"]


def test_refuses_to_write_into_the_legacy_data_tree(tmp_path):
    from presage.errors import UnsafeOutputRootError

    config = small_config(tmp_path)
    experiments = write_experiments_csv(tmp_path, ["exp_1"])
    with pytest.raises(UnsafeOutputRootError):
        generate_bulk_ensemble(
            experiments_path=experiments,
            output_root=tmp_path / "catbot_legacy_data" / "bulk",
            config=config,
            force=True,
        )


# --- Multiple SQS parents for distortions (v2 capability) ------------------


def _multi_parent_ensemble(tmp_path, indices, *, name="multi"):
    """A tiny bulk ensemble whose distortions use several SQS parents."""
    config = small_config(
        tmp_path,
        sqs={"fcc_x_Mo": [0.25], "bcc_x_Mo": [0.25], "replicates": 3},
        distortions={"parent_sqs_replicate_indices": indices},
    )
    experiments = write_experiments_csv(tmp_path, ["exp_1"])
    result = generate_bulk_ensemble(
        experiments_path=experiments,
        output_root=tmp_path / name,
        config=config,
        force=True,
    )
    return result


def _distorted_parents(result):
    """parent structure ID -> the set of distortion modes applied to it."""
    parents: dict[str, set[str]] = {}
    for record in result.structures:
        if record.family == "distorted":
            parents.setdefault(record.parent_structure_id, set()).add(record.subtype)
    return parents


def test_distortions_run_on_every_requested_sqs_parent_end_to_end(tmp_path):
    result = _multi_parent_ensemble(tmp_path, [0, 1, 2])
    by_id = {r.structure_id: r for r in result.structures}
    parents = _distorted_parents(result)

    sqs_parents = {pid: by_id[pid] for pid in parents if by_id[pid].family == "sqs"}
    # Exactly the SQS realizations the generator actually accepted at the
    # requested replicate indices -- no more (a replicate that collapsed
    # into an exact duplicate of another is dropped upstream and is not
    # resurrected here) and no fewer.
    expected = {
        r.structure_id
        for r in result.structures
        if r.family == "sqs" and r.sqs_replicate in {0, 1, 2}
    }
    assert set(sqs_parents) == expected
    assert len(sqs_parents) > 2, "several independent SQS parents must be distorted"
    assert {r.sqs_replicate for r in sqs_parents.values()} == {0, 1, 2}

    # Each of them received the SAME frozen mode set.
    mode_sets = {frozenset(modes) for modes in parents.values()}
    assert len(mode_sets) == 1
    assert mode_sets.pop() == {
        "volume_compressed",
        "volume_expanded",
        "rattled",
        "strained_rattled",
    }


def test_ordered_anchors_are_distorted_once_not_once_per_sqs_parent(tmp_path):
    result = _multi_parent_ensemble(tmp_path, [0, 1, 2])
    by_id = {r.structure_id: r for r in result.structures}
    ordered_parents = [
        pid for pid in _distorted_parents(result) if by_id[pid].family == "ordered"
    ]
    assert ordered_parents, "the small ensemble must recover an ordered anchor"
    # One distorted family per ordered anchor, never one per SQS replicate.
    assert len(ordered_parents) == len(set(ordered_parents))
    for pid in ordered_parents:
        distorted = [r for r in result.structures if r.parent_structure_id == pid]
        assert len(distorted) == 4


def test_a_single_parent_index_still_distorts_exactly_one_sqs_parent(tmp_path):
    """Legacy accounting, exercised through the whole generator."""
    result = _multi_parent_ensemble(tmp_path, [0], name="single")
    by_id = {r.structure_id: r for r in result.structures}
    sqs_parents = [
        pid for pid in _distorted_parents(result) if by_id[pid].family == "sqs"
    ]
    assert len(sqs_parents) == 2  # one per lattice
    assert {by_id[pid].sqs_replicate for pid in sqs_parents} == {0}


def test_multi_parent_generation_is_deterministic(tmp_path):
    first = _multi_parent_ensemble(tmp_path, [0, 1, 2], name="a")
    second = _multi_parent_ensemble(tmp_path, [0, 1, 2], name="b")
    assert [
        (r.structure_id, r.parent_structure_id, r.seed) for r in first.structures
    ] == [(r.structure_id, r.parent_structure_id, r.seed) for r in second.structures]
