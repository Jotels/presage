from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from presage.ensemble.config import BulkEnsembleConfig, load_bulk_ensemble_config

from .ensemble_helpers import PRODUCTION_CONFIG_PATH, REPO_ROOT, production_config

BUNDLED_CONFIG_PATH = REPO_ROOT / "src" / "presage" / "default_bulk_ensemble.yaml"


def test_external_and_bundled_bulk_configs_are_identical():
    assert PRODUCTION_CONFIG_PATH.read_text() == BUNDLED_CONFIG_PATH.read_text()


def test_production_config_scientific_values():
    config = production_config()
    assert config.schema_version == 1
    assert config.project_seed == 42
    assert config.elemental.ni.a_A == 3.52
    assert config.elemental.ni.lattice == "fcc"
    assert config.elemental.mo.a_A == 3.147
    assert config.elemental.mo.lattice == "bcc"

    support = config.composition_support
    assert support.x_mo_grid == [round(0.05 * i, 2) for i in range(11)]
    assert support.primary_max_x_Mo == 0.35
    assert support.deposit_candidate_max_x_Mo == 0.50
    assert support.elemental_reference_x_Mo == [0.00, 1.00]

    melt = config.melt_quench_precursor
    assert melt.n_atoms == 60
    assert melt.replicates == 2
    assert melt.volume_scale == 1.08
    assert melt.min_distance_A == 2.0
    assert melt.x_Mo == [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    # The later production MD workflow must include a mandatory
    # pre-relaxation stage before high-temperature melt MD (confirmed
    # necessary by the PR3 local UMA smoke test); it must not be described
    # as merely optional.
    assert "mandatory pre-relaxation" in melt.protocol_note
    assert "optional short pre-relaxation" not in melt.protocol_note

    distortions = config.distortions
    assert distortions.volume_compressed == 0.94
    assert distortions.volume_expanded == 1.06
    assert distortions.rattle_sigma_A == 0.05
    assert distortions.strain_rattle_sigma_A == 0.03
    assert distortions.parent_sqs_replicate_index == 0
    assert distortions.include_ordered_parents is True


def _raw() -> dict:
    return yaml.safe_load(PRODUCTION_CONFIG_PATH.read_text())


def test_off_grid_composition_is_rejected():
    raw = _raw()
    raw["sqs"]["fcc_x_Mo"] = [0.07]
    with pytest.raises(ValidationError):
        BulkEnsembleConfig.model_validate(raw)


def test_asymmetric_strain_matrix_is_rejected():
    raw = _raw()
    raw["distortions"]["strain_matrix"] = [
        [0.02, 0.01, 0.0],
        [0.0, -0.01, 0.0],
        [0.0, 0.0, 0.0],
    ]
    with pytest.raises(ValidationError):
        BulkEnsembleConfig.model_validate(raw)


def test_triplet_cutoff_larger_than_pair_cutoff_is_rejected():
    raw = _raw()
    raw["sqs"]["triplet_cutoff_A"] = 9.0
    with pytest.raises(ValidationError):
        BulkEnsembleConfig.model_validate(raw)


def test_unsorted_composition_grid_is_rejected():
    raw = _raw()
    raw["composition_support"]["x_mo_grid"] = [0.10, 0.05, 0.15]
    with pytest.raises(ValidationError):
        BulkEnsembleConfig.model_validate(raw)


def test_unknown_config_key_is_rejected():
    raw = _raw()
    raw["unexpected_section"] = {"a": 1}
    with pytest.raises(ValidationError):
        BulkEnsembleConfig.model_validate(raw)


def test_bundled_config_loads_standalone():
    config = load_bulk_ensemble_config(BUNDLED_CONFIG_PATH)
    assert config.project_seed == 42


# --- Real-data anti-assumption evidence ------------------------------------

LEGACY_EXPERIMENTS = REPO_ROOT / "data" / "processed" / "legacy_experiments.parquet"


@pytest.mark.skipif(
    not LEGACY_EXPERIMENTS.is_file(),
    reason="curated PR1 experiment table is not available locally",
)
def test_real_experiments_with_different_bath_ratios_get_identical_support():
    """Evidence on the real curated dataset that bath chemistry does not
    leak into PR3 composition support.

    Bath concentrations are read HERE ONLY to pick two genuinely different
    recipes for the assertion; they are process inputs, not HER outcomes,
    and the generator itself never reads them.
    """
    import pandas as pd

    from presage.ensemble.composition import (
        build_composition_support,
        build_experiment_support,
    )

    frame = pd.read_parquet(
        LEGACY_EXPERIMENTS,
        columns=["presage_experiment_id", "bath_NiSO4_mol_L", "bath_Na2MoO4_mol_L"],
    ).dropna(subset=["bath_NiSO4_mol_L", "bath_Na2MoO4_mol_L"])
    frame["bath_ratio"] = frame["bath_Na2MoO4_mol_L"] / (
        frame["bath_NiSO4_mol_L"] + frame["bath_Na2MoO4_mol_L"]
    )
    frame = frame.sort_values("bath_ratio")
    lowest = frame.iloc[0]
    highest = frame.iloc[-1]
    assert highest["bath_ratio"] - lowest["bath_ratio"] > 0.05, (
        "expected two materially different bath ratios in the curated dataset"
    )

    config = production_config()
    hypotheses = build_composition_support(config)
    links = build_experiment_support(
        [str(lowest["presage_experiment_id"]), str(highest["presage_experiment_id"])],
        hypotheses,
        config,
    )
    support = {}
    for link in links:
        support.setdefault(link.presage_experiment_id, set()).add(
            (link.composition_hypothesis_id, link.x_Mo, link.weighting_status)
        )
    assert len(support) == 2
    values = list(support.values())
    assert values[0] == values[1]
    assert len(values[0]) == 11


# --- Multi-parent distortion axis (v2 capability) --------------------------


def test_frozen_config_resolves_to_exactly_one_sqs_distortion_parent():
    """The frozen v1 YAML has no `parent_sqs_replicate_indices` key, so the
    resolved parent set must be exactly `[parent_sqs_replicate_index]`."""
    distortions = production_config().distortions
    assert distortions.parent_sqs_replicate_indices is None
    assert distortions.resolved_parent_sqs_replicate_indices == [0]


def test_explicit_parent_indices_replace_the_single_index():
    raw = _raw()
    raw["sqs"]["replicates"] = 3
    raw["distortions"]["parent_sqs_replicate_indices"] = [0, 1, 2]
    config = BulkEnsembleConfig.model_validate(raw)
    assert config.distortions.resolved_parent_sqs_replicate_indices == [0, 1, 2]
    # The legacy field keeps its own value and its own meaning.
    assert config.distortions.parent_sqs_replicate_index == 0


def test_duplicate_distortion_parent_indices_are_rejected():
    raw = _raw()
    raw["sqs"]["replicates"] = 3
    raw["distortions"]["parent_sqs_replicate_indices"] = [0, 1, 1]
    with pytest.raises(ValidationError, match="duplicates"):
        BulkEnsembleConfig.model_validate(raw)


def test_negative_distortion_parent_indices_are_rejected():
    raw = _raw()
    raw["distortions"]["parent_sqs_replicate_indices"] = [0, -1]
    with pytest.raises(ValidationError, match="non-negative"):
        BulkEnsembleConfig.model_validate(raw)

    raw = _raw()
    raw["distortions"]["parent_sqs_replicate_index"] = -1
    with pytest.raises(ValidationError, match="non-negative"):
        BulkEnsembleConfig.model_validate(raw)


def test_empty_distortion_parent_index_list_is_rejected():
    raw = _raw()
    raw["distortions"]["parent_sqs_replicate_indices"] = []
    with pytest.raises(ValidationError, match="must not be empty"):
        BulkEnsembleConfig.model_validate(raw)


def test_distortion_parent_index_beyond_the_sqs_replicate_count_is_rejected():
    """An index no SQS stage ever emits would silently distort nothing."""
    raw = _raw()
    assert raw["sqs"]["replicates"] == 2
    raw["distortions"]["parent_sqs_replicate_indices"] = [0, 1, 2]
    with pytest.raises(ValidationError, match="sqs.replicates=2"):
        BulkEnsembleConfig.model_validate(raw)
