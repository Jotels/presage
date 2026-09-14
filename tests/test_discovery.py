from __future__ import annotations

from pathlib import Path

from presage.ingest.discovery import (
    discover_campaign_dirs,
    discover_experiments_in_campaign,
    generate_presage_experiment_id,
)
from tests.conftest import build_full_experiment


def _make_campaign(root: Path, name: str, nested: bool = True) -> Path:
    campaign_dir = root / name
    campaign_dir.mkdir(parents=True)
    inner = campaign_dir / name if nested else campaign_dir
    if nested:
        inner.mkdir()
    return inner


def test_double_nested_campaign_discovery(legacy_root_factory):
    root = legacy_root_factory()
    inner = _make_campaign(root, "Strategy_1_UCB_beta_1", nested=True)
    build_full_experiment(inner, "01_01_2025_00_00__exp_1")
    build_full_experiment(inner, "01_01_2025_01_00__exp_2")

    campaign_dirs = discover_campaign_dirs(root)
    assert len(campaign_dirs) == 1
    experiments = discover_experiments_in_campaign(campaign_dirs[0], root)
    assert len(experiments) == 2
    assert {e.legacy_folder_name for e in experiments} == {
        "01_01_2025_00_00__exp_1",
        "01_01_2025_01_00__exp_2",
    }


def test_zip_archives_are_ignored(legacy_root_factory):
    root = legacy_root_factory()
    (root / "Strategy_1_UCB_beta_1.zip").write_bytes(b"PK\x03\x04fake-zip")
    inner = _make_campaign(root, "Strategy_1_UCB_beta_1", nested=True)
    build_full_experiment(inner, "01_01_2025_00_00__exp_1")

    campaign_dirs = discover_campaign_dirs(root)
    assert all(d.suffix != ".zip" for d in campaign_dirs)
    assert len(campaign_dirs) == 1


def test_macosx_and_dsstore_are_ignored(legacy_root_factory):
    root = legacy_root_factory()
    inner = _make_campaign(root, "Strategy_2_UCB_beta_5", nested=True)
    build_full_experiment(inner, "01_01_2025_00_00__exp_1")

    macosx_dir = root / "Strategy_2_UCB_beta_5" / "__MACOSX"
    macosx_dir.mkdir()
    fake_exp = macosx_dir / "._some_experiment"
    fake_exp.mkdir()
    (fake_exp / "._parameter_dict.json").write_text("{}")
    (root / "Strategy_2_UCB_beta_5" / ".DS_Store").write_bytes(b"\x00\x00")

    campaign_dirs = discover_campaign_dirs(root)
    experiments = discover_experiments_in_campaign(campaign_dirs[0], root)
    assert len(experiments) == 1


def test_deterministic_experiment_ids_are_stable_and_unique():
    id_a = generate_presage_experiment_id(
        "Strategy_1_UCB_beta_1", "Strategy_1_UCB_beta_1/exp_1"
    )
    id_a_again = generate_presage_experiment_id(
        "Strategy_1_UCB_beta_1", "Strategy_1_UCB_beta_1/exp_1"
    )
    id_b = generate_presage_experiment_id(
        "Strategy_1_UCB_beta_1", "Strategy_1_UCB_beta_1/exp_2"
    )
    assert id_a == id_a_again
    assert id_a != id_b
    assert id_a.startswith("S1_")


def test_no_double_counting_across_multiple_experiments(legacy_root_factory):
    root = legacy_root_factory()
    inner = _make_campaign(root, "Strategy_3_Hybrid", nested=True)
    for i in range(5):
        build_full_experiment(inner, f"01_01_2025_0{i}_00__exp_{i}")

    campaign_dirs = discover_campaign_dirs(root)
    experiments = discover_experiments_in_campaign(campaign_dirs[0], root)
    assert len(experiments) == 5
    assert len({e.source_relative_path for e in experiments}) == 5
