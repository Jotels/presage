"""Workflow node identity: the central PR5 contract.

A node ID must be a deterministic function of scientific/workflow content
alone. Cluster scheduling, filesystem layout, timestamps, bundle sizes and
telemetry settings are execution provenance and must leave identity
bit-for-bit unchanged.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from presage.campaign.config import load_campaign_config
from presage.campaign.nodes import (
    CAMPAIGN_SCHEMA_VERSION,
    WorkflowNodeSpec,
    build_node,
    derive_node_id,
)
from presage.campaign.resources import bundle_nodes
from presage.campaign.workflows import (
    MeltQuenchSpec,
    NEBSpec,
    melt_quench_spec_from_config,
    neb_spec_from_config,
)

from .campaign_helpers import (
    BUNDLED_CONFIG_PATH,
    PRODUCTION_CONFIG_PATH,
    production_campaign_config,
    small_campaign_config,
)


def _node(**overrides):
    payload = dict(
        hypothesis_key="surface/root/fcc(111)/x0.2000/rep0/bulk_like/relax",
        stage="C",
        node_kind="surface_root_relax",
        workflow_kind="relaxation",
        upstream_node_ids=["a" * 64],
        workflow_params={"optimizer": "FIRE", "fmax_eV_per_A": 0.05, "max_steps": 500},
        checkpoint="uma-s-1p2p1",
        task_name="oc25",
    )
    payload.update(overrides)
    return build_node(**payload)


# --- Config ---------------------------------------------------------------


def test_shipped_and_bundled_campaign_configs_are_byte_identical():
    assert PRODUCTION_CONFIG_PATH.read_bytes() == BUNDLED_CONFIG_PATH.read_bytes()


def test_production_config_pins_checkpoint_and_batch_inference():
    config = production_campaign_config()
    assert config.uma.checkpoint == "uma-s-1p2p1"
    assert config.uma.inference_settings == "batch"
    assert config.uma.production_device == "cuda"
    assert config.uma.cross_task_energy_differences_allowed is False


def test_config_rejects_turbo_inference_settings(tmp_path):
    with pytest.raises(ValidationError):
        small_campaign_config(tmp_path, uma={"inference_settings": "turbo"})


def test_config_rejects_routing_bulk_to_oc25(tmp_path):
    with pytest.raises(ValidationError):
        small_campaign_config(tmp_path, uma={"bulk_task": "oc25"})


def test_config_rejects_allowing_cross_task_energy_differences(tmp_path):
    with pytest.raises(ValidationError):
        small_campaign_config(
            tmp_path, uma={"cross_task_energy_differences_allowed": True}
        )


def test_config_rejects_deprecated_langevin_fixcm(tmp_path):
    with pytest.raises(ValidationError):
        small_campaign_config(
            tmp_path, melt_quench={"fix_center_of_mass_during_md": True}
        )


def test_config_rejects_a_melt_pre_relax_that_relaxes_the_cell(tmp_path):
    with pytest.raises(ValidationError):
        small_campaign_config(
            tmp_path,
            relaxation={
                **load_campaign_config(PRODUCTION_CONFIG_PATH).relaxation.model_dump(),
                "melt_pre_relax": {
                    "calculation_mode": "relax_cell",
                    "optimizer": "FIRE",
                    "fmax_eV_per_A": 0.2,
                    "max_steps": 500,
                },
            },
        )


def test_config_rejects_distorted_cells_as_a_lattice_source(tmp_path):
    with pytest.raises(ValidationError):
        small_campaign_config(
            tmp_path, production_lattice={"eligible_families": ["sqs", "distorted"]}
        )


# --- Identity determinism -------------------------------------------------


def test_node_id_is_deterministic():
    assert _node().node_id == _node().node_id


def test_node_id_changes_with_scientific_content():
    baseline = _node().node_id
    assert _node(hypothesis_key="something/else").node_id != baseline
    assert _node(task_name="omat").node_id != baseline
    assert _node(checkpoint="uma-s-1p2").node_id != baseline
    assert _node(stage="D").node_id != baseline
    assert (
        _node(
            workflow_params={
                "optimizer": "FIRE",
                "fmax_eV_per_A": 0.01,
                "max_steps": 500,
            }
        ).node_id
        != baseline
    )
    assert _node(upstream_node_ids=["b" * 64]).node_id != baseline


def test_node_id_ignores_upstream_ordering():
    first = _node(upstream_node_ids=["a" * 64, "b" * 64]).node_id
    second = _node(upstream_node_ids=["b" * 64, "a" * 64]).node_id
    assert first == second


def test_node_id_never_depends_on_execution_or_filesystem_details():
    """Paths, hosts, Slurm IDs, timestamps and resource classes are not
    scientific identity."""
    baseline = _node()
    for field, value in (
        ("resource_class", "some_partition_class"),
        ("estimated_atoms", 4242),
        ("estimated_force_evaluations", 999),
        ("initial_state", "running"),
        ("notes", "ran on a different cluster at a different time"),
        ("resolved_structure_id", "f" * 64),
        ("resolved_calculation_id", "e" * 64),
        ("preview_surface_structure_id", "d" * 64),
        ("family", "clean_slab"),
    ):
        mutated = baseline.model_copy(update={field: value})
        recomputed = derive_node_id(
            hypothesis_key=mutated.hypothesis_key,
            stage=mutated.stage,
            node_kind=mutated.node_kind,
            workflow_kind=mutated.workflow_kind,
            upstream_node_ids=mutated.upstream_node_ids,
            workflow_params=mutated.workflow_params,
            checkpoint=mutated.checkpoint,
            task_name=mutated.task_name,
            materialization_recipe=mutated.materialization_recipe,
        )
        assert recomputed == baseline.node_id, field


def test_node_id_never_uses_python_hash():
    """SHA256 is stable across processes; Python's salted hash() is not."""
    node = _node()
    assert node.node_id != str(hash((node.hypothesis_key, node.stage, node.node_kind)))
    assert len(node.node_id) == 64
    int(node.node_id, 16)  # a real hex digest


def test_node_rejects_a_hand_assigned_id():
    node = _node()
    payload = node.model_dump()
    payload["node_id"] = "0" * 64
    with pytest.raises(ValidationError):
        WorkflowNodeSpec.model_validate(payload)


def test_node_rejects_tampered_workflow_params():
    node = _node()
    payload = node.model_dump()
    payload["workflow_params_json"] = json.dumps({"max_steps": 1})
    with pytest.raises(ValidationError):
        WorkflowNodeSpec.model_validate(payload)


def test_campaign_schema_version_is_part_of_identity():
    node = _node()
    other = derive_node_id(
        hypothesis_key=node.hypothesis_key,
        stage=node.stage,
        node_kind=node.node_kind,
        workflow_kind=node.workflow_kind,
        upstream_node_ids=node.upstream_node_ids,
        workflow_params=node.workflow_params,
        checkpoint=node.checkpoint,
        task_name=node.task_name,
        materialization_recipe=None,
        campaign_schema_version=CAMPAIGN_SCHEMA_VERSION + 1,
    )
    assert other != node.node_id


# --- Bundling is not identity ---------------------------------------------


def test_bundle_size_changes_do_not_change_node_ids():
    nodes = [
        _node(hypothesis_key=f"surface/root/fcc(111)/x0.2000/rep{i}/bulk_like/relax")
        for i in range(10)
    ]
    for node in nodes:
        node.resource_class = "oc25_surface_small"
    before = [node.node_id for node in nodes]

    small = bundle_nodes(nodes, bundle_sizes={"oc25_surface_small": 2})
    large = bundle_nodes(nodes, bundle_sizes={"oc25_surface_small": 7})

    assert len(small) != len(large)
    assert [node.node_id for node in nodes] == before
    assert sorted(n for b in small for n in b.node_ids) == sorted(
        n for b in large for n in b.node_ids
    )


def test_md_and_neb_are_one_workflow_per_array_task():
    nodes = [
        _node(
            hypothesis_key=f"bulk/melt_quench/{i}/md",
            stage="B",
            node_kind="melt_quench_md",
            workflow_kind="melt_quench_md",
            task_name="omat",
        )
        for i in range(5)
    ]
    for node in nodes:
        node.resource_class = "omat_md"
    bundles = bundle_nodes(
        nodes, bundle_sizes={"omat_md": 8}, one_workflow_per_task={"omat_md"}
    )
    assert len(bundles) == 5
    assert all(bundle.size == 1 for bundle in bundles)


# --- Workflow specs are separate from CalculationSpec ---------------------


def test_melt_quench_spec_id_is_deterministic_and_protocol_sensitive(tmp_path):
    config = small_campaign_config(tmp_path)
    spec = melt_quench_spec_from_config(
        config=config.melt_quench,
        input_structure_id="a" * 64,
        checkpoint="uma-s-1p2p1",
        inference_settings="batch",
        velocity_seed=7,
    )
    assert spec.workflow_id == spec.model_copy().workflow_id
    hotter = spec.model_copy(update={"melt_temperature_K": 2600.0})
    assert hotter.workflow_id != spec.workflow_id
    # Bookkeeping frequency is not physics.
    chatty = spec.model_copy(update={"trajectory_stride_steps": 1})
    assert chatty.workflow_id == spec.workflow_id


def test_melt_quench_temperature_schedule_ramps_linearly():
    spec = MeltQuenchSpec(
        input_structure_id="a" * 64,
        checkpoint="uma-s-1p2p1",
        task_name="omat",
        inference_settings="batch",
        timestep_fs=1.0,
        melt_temperature_K=2500.0,
        melt_steps=10,
        quench_start_K=2500.0,
        quench_end_K=300.0,
        quench_steps=11,
        hold_temperature_K=300.0,
        hold_steps=5,
        thermostat="Langevin",
        friction_per_fs=0.01,
        velocity_seed=1,
        zero_center_of_mass_at_start=True,
        fix_center_of_mass_during_md=False,
        trajectory_stride_steps=2,
        checkpoint_interval_steps=2,
    )
    assert spec.phase_at_step(0) == "melt"
    assert spec.target_temperature_K(0) == 2500.0
    assert spec.phase_at_step(10) == "quench"
    assert spec.target_temperature_K(10) == pytest.approx(2500.0)
    assert spec.target_temperature_K(15) == pytest.approx(1400.0)
    assert spec.target_temperature_K(20) == pytest.approx(300.0)
    assert spec.phase_at_step(21) == "hold"
    assert spec.target_temperature_K(21) == 300.0
    assert spec.total_steps == 26


def test_neb_spec_is_oc25_and_deterministic(tmp_path):
    config = small_campaign_config(tmp_path)
    spec = neb_spec_from_config(
        config=config.neb,
        initial_structure_id="a" * 64,
        final_structure_id="b" * 64,
        checkpoint="uma-s-1p2p1",
        inference_settings="batch",
    )
    assert spec.task_name == "oc25"
    assert spec.workflow_id == spec.model_copy().workflow_id
    assert spec.n_moving_images == spec.n_images_total - 2
    assert (
        spec.model_copy(update={"spring_constant_eV_per_A2": 0.2}).workflow_id
        != spec.workflow_id
    )


def test_neb_spec_requires_at_least_three_images():
    with pytest.raises(ValidationError):
        NEBSpec(
            initial_structure_id="a" * 64,
            final_structure_id="b" * 64,
            checkpoint="uma-s-1p2p1",
            task_name="oc25",
            inference_settings="batch",
            n_images_total=2,
            interpolation="idpp",
            spring_constant_eV_per_A2=0.1,
            optimizer="FIRE",
            preclimb_fmax_eV_per_A=0.2,
            preclimb_max_steps=10,
            climbing_enabled=True,
            climbing_fmax_eV_per_A=0.08,
            climbing_max_steps=10,
        )
