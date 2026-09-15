"""Slurm submission order must match the ACTUAL dependency DAG.

The bug these guard against: grouping jobs by coarse stage letter and then
depending only on the FIRST job of the previous stage. That launches a
relaxation whose materialization has not finished, and a melt post-relax
whose MD has not finished.
"""

from __future__ import annotations

import json
import re

import pytest

from presage.campaign import store
from presage.campaign.slurm import execution_waves, load_slurm_profile, render_campaign

from .campaign_helpers import write_slurm_profile


@pytest.fixture(scope="module")
def waves(small_campaign_plan):
    nodes = store.read_nodes(small_campaign_plan["root"])
    return {"nodes": nodes, "depth": execution_waves(nodes)}


@pytest.fixture(scope="module")
def rendered(small_campaign_plan, tmp_path_factory):
    base = tmp_path_factory.mktemp("waves")
    profile = load_slurm_profile(write_slurm_profile(base))
    nodes = store.read_nodes(small_campaign_plan["root"])
    output = base / "render"
    summary = render_campaign(
        nodes=nodes,
        profile=profile,
        campaign_root=small_campaign_plan["root"],
        output_root=output,
    )
    return {
        "output": output,
        "summary": summary,
        "nodes": nodes,
        "plan": (output / "submission_plan.txt").read_text(),
    }


def _wave_of(waves, node_kind: str) -> set[int]:
    return {
        waves["depth"][node.node_id]
        for node in waves["nodes"]
        if node.node_kind == node_kind
    }


def _by_id(waves):
    return {node.node_id: node for node in waves["nodes"]}


# --- Wave assignment respects every edge ----------------------------------


def test_every_node_is_in_a_strictly_later_wave_than_its_upstream(waves):
    by_id = _by_id(waves)
    for node in waves["nodes"]:
        for upstream in node.upstream_node_ids:
            if upstream not in by_id:
                continue
            assert waves["depth"][node.node_id] > waves["depth"][upstream], (
                node.node_kind,
                by_id[upstream].node_kind,
            )


def test_melt_post_relax_cannot_launch_before_melt_quench_md(waves):
    assert min(_wave_of(waves, "melt_post_relax")) > max(
        _wave_of(waves, "melt_quench_md")
    )


def test_melt_quench_md_cannot_launch_before_its_pre_relaxation(waves):
    assert min(_wave_of(waves, "melt_quench_md")) > max(
        _wave_of(waves, "melt_pre_relax")
    )


def test_root_relaxation_waits_for_root_materialization(waves):
    """Per EDGE, not globally: an ordered root (built on a relaxed bulk
    cell) legitimately materializes a wave earlier than a disordered root
    (which must wait for a production lattice parameter), so two branches
    can share a wave index while every individual edge still advances."""
    by_id = _by_id(waves)
    checked = 0
    for node in waves["nodes"]:
        if node.node_kind != "surface_root_relax":
            continue
        materializations = [
            u
            for u in node.upstream_node_ids
            if by_id[u].node_kind == "surface_root_materialize"
        ]
        assert materializations
        for upstream in materializations:
            assert waves["depth"][node.node_id] > waves["depth"][upstream]
            checked += 1
    assert checked


def test_derived_materialization_waits_for_a_successful_root_relaxation(waves):
    assert min(_wave_of(waves, "surface_derived_materialize")) > min(
        _wave_of(waves, "surface_root_relax")
    )


def test_derived_relaxation_waits_for_derived_materialization(waves):
    by_id = _by_id(waves)
    for node in waves["nodes"]:
        if node.node_kind != "surface_derived_relax":
            continue
        materializations = [
            u
            for u in node.upstream_node_ids
            if by_id[u].node_kind == "surface_derived_materialize"
        ]
        assert materializations
        for upstream in materializations:
            assert waves["depth"][node.node_id] > waves["depth"][upstream]


def test_interface_materialization_waits_for_its_dry_parent_relaxation(waves):
    by_id = _by_id(waves)
    for node in waves["nodes"]:
        if node.node_kind != "interface_materialize":
            continue
        parents = [
            u
            for u in node.upstream_node_ids
            if by_id[u].node_kind in ("surface_root_relax", "surface_derived_relax")
        ]
        assert parents
        for upstream in parents:
            assert waves["depth"][node.node_id] > waves["depth"][upstream]


def test_interface_relaxation_waits_for_interface_materialization(waves):
    assert min(_wave_of(waves, "interface_relax")) > min(
        _wave_of(waves, "interface_materialize")
    )


def test_descriptor_extraction_waits_for_production_energy_results(waves):
    """Each descriptor group waits for every result it actually consumes.

    The groups are independent: the OC25-reference group needs only the
    reference single points, while the surface group needs every interface
    relaxation, so they sit in different waves by construction.
    """
    by_id = _by_id(waves)
    energy_kinds = {
        "bulk_initial_single_point",
        "bulk_relax",
        "melt_post_relax",
        "surface_root_relax",
        "surface_derived_relax",
        "interface_relax",
        "oc25_bulk_reference_single_point",
    }
    checked = 0
    for node in waves["nodes"]:
        if node.node_kind != "descriptor_extract":
            continue
        consumed = [u for u in node.upstream_node_ids if u in by_id]
        assert consumed, node.hypothesis_key
        assert any(by_id[u].node_kind in energy_kinds for u in consumed)
        for upstream in consumed:
            assert waves["depth"][node.node_id] > waves["depth"][upstream]
            checked += 1
    assert checked


def test_neb_waits_for_both_endpoint_relaxations(waves):
    by_id = _by_id(waves)
    for node in waves["nodes"]:
        if node.node_kind != "neb":
            continue
        endpoints = [u for u in node.upstream_node_ids if u in by_id]
        assert len(endpoints) == 2
        for upstream in endpoints:
            assert by_id[upstream].node_kind == "interface_relax"
            assert waves["depth"][node.node_id] > waves["depth"][upstream]


def test_a_vacancy_carved_from_a_segregation_variant_waits_for_that_variant():
    """The case a coarse stage letter cannot express: both nodes are Stage D,
    but one genuinely depends on the other.

    Checked against the REAL production plan, which contains vacancies cut
    from segregation variants; the tiny test fixture does not.
    """
    from .campaign_helpers import REPO_ROOT

    plan_root = REPO_ROOT / "data" / "campaigns" / "production_v1"
    if not (plan_root / "campaign_manifest.json").is_file():
        pytest.skip("no generated production campaign plan on disk")
    nodes = store.read_nodes(plan_root)
    waves = {"nodes": nodes, "depth": execution_waves(nodes)}

    by_id = _by_id(waves)
    checked = 0
    for node in waves["nodes"]:
        if node.node_kind != "surface_derived_materialize":
            continue
        parents = [
            by_id[u]
            for u in node.upstream_node_ids
            if by_id[u].node_kind == "surface_derived_relax"
        ]
        for parent in parents:
            assert node.stage == parent.stage == "D"
            assert waves["depth"][node.node_id] > waves["depth"][parent.node_id]
            checked += 1
    assert checked, "expected at least one vacancy cut from a segregation variant"


# --- The rendered submission plan -----------------------------------------


def test_render_reports_multiple_waves(rendered):
    assert rendered["summary"]["n_waves"] >= 5
    assert all("wave" in job for job in rendered["summary"]["stage_jobs"])


def test_scripts_and_manifests_are_named_by_wave(rendered):
    """Mandatory scripts are named by wave; Stage-G scripts are named by the
    mandatory wave they gate on, never mixed into the wave sequence."""
    scripts = sorted(rendered["output"].glob("*.sbatch"))
    assert scripts
    assert all(
        script.name.startswith("wave") or script.name.startswith("stageg_")
        for script in scripts
    )
    assert any(script.name.startswith("stageg_") for script in scripts)
    for manifest in rendered["output"].glob("bundles_*.json"):
        payload = json.loads(manifest.read_text())
        if payload["stage"] == "G":
            assert payload["wave"] is None
            assert "gates_on_mandatory_wave" in payload
        else:
            assert "wave" in payload
        assert payload["node_kinds"]


def test_every_wave_after_the_first_declares_an_afterok_dependency(rendered):
    plan = rendered["plan"]
    submissions = re.findall(r"^(W\d+_\d+)=\$\(sbatch --parsable(.*)\)$", plan, re.M)
    assert submissions
    first_wave = submissions[0][0].split("_")[0]
    for var, tail in submissions:
        if var.startswith(first_wave):
            assert "--dependency" not in tail
        else:
            assert "--dependency=afterok:" in tail, var


def test_a_multi_job_barrier_names_every_job_not_just_the_first(rendered):
    """The exact bug being fixed: `afterok:${FIRST}` alone is wrong."""
    plan = rendered["plan"]
    # Collect the jobs defined per wave and the dependency each wave uses.
    per_wave: dict[str, list[str]] = {}
    dependency_per_wave: dict[str, str] = {}
    for var, tail in re.findall(
        r"^(W\d+_\d+)=\$\(sbatch --parsable(.*)\)$", plan, re.M
    ):
        wave = var.split("_")[0]
        per_wave.setdefault(wave, []).append(var)
        match = re.search(r"--dependency=afterok:(\S+)", tail)
        if match:
            dependency_per_wave[wave] = match.group(1)

    waves = sorted(per_wave)
    multi_job_barriers = 0
    for previous, current in zip(waves, waves[1:], strict=False):
        expected = per_wave[previous]
        dependency = dependency_per_wave.get(current, "")
        assert dependency, current
        for var in expected:
            assert f"${{{var}}}" in dependency, (current, var)
        if len(expected) > 1:
            multi_job_barriers += 1
            assert dependency.count(":") == len(expected) - 1
    assert multi_job_barriers, "expected at least one wave with several jobs"


def test_the_submission_plan_explains_waves_not_stages(rendered):
    plan = rendered["plan"]
    assert "WAVES, NOT STAGES" in plan
    assert "naming EVERY job of wave N-1" in plan
    assert "PRESAGE does NOT submit anything" in plan


def test_rendered_scripts_execute_rather_than_dry_run(rendered):
    for script in rendered["output"].glob("*.sbatch"):
        text = script.read_text()
        assert "campaign run-bundle" in text
        assert "--execute" in text, script.name


def test_wave_scripts_do_not_collide_on_log_paths(rendered):
    patterns = []
    for script in rendered["output"].glob("*.sbatch"):
        text = script.read_text()
        match = re.search(r"#SBATCH --output=(\S+)", text)
        assert match
        patterns.append(match.group(1))
    assert len(patterns) == len(set(patterns))


def test_waves_are_independent_of_bundle_size(small_campaign_plan, tmp_path):
    """Bundling is execution policy; the wave structure is the DAG."""
    nodes = store.read_nodes(small_campaign_plan["root"])
    baseline = execution_waves(nodes)
    for size in (1, 16):
        directory = tmp_path / f"p{size}"
        directory.mkdir(parents=True, exist_ok=True)
        profile = load_slurm_profile(
            write_slurm_profile(
                directory,
                arrays={
                    "max_concurrent_tasks": 4,
                    "bundle_size": dict.fromkeys(
                        (
                            "cpu_materialize",
                            "omat_small_relax",
                            "omat_bulk_large",
                            "oc25_surface_small",
                            "oc25_interface_medium",
                            "oc25_interface_large",
                        ),
                        size,
                    ),
                    "one_workflow_per_task": ["omat_md", "oc25_neb"],
                },
            )
        )
        render_campaign(
            nodes=nodes,
            profile=profile,
            campaign_root=small_campaign_plan["root"],
            output_root=tmp_path / f"out{size}",
        )
        assert execution_waves(nodes) == baseline


# --- Stage G is an OPTIONAL, TERMINAL follow-up: nothing may depend on it --


def _mandatory_and_g_sections(plan: str) -> tuple[str, str]:
    marker = "Stage G -- optional dry-Volmer NEB follow-up"
    assert marker in plan
    index = plan.index(marker)
    return plan[:index], plan[index:]


def test_the_af_chain_is_syntactically_self_contained_without_stage_g(rendered):
    """Deleting every Stage-G submission command must not break the A-F
    chain: it must not reference any variable only Stage G defines."""
    mandatory, g_section = _mandatory_and_g_sections(rendered["plan"])
    g_vars = set(re.findall(r"^(G\d+_\d+)=", g_section, re.M))
    assert g_vars, "expected at least one Stage G job in the test fixture"
    for var in g_vars:
        assert f"${{{var}}}" not in mandatory


def test_no_af_job_dependency_references_a_stage_g_variable(rendered):
    mandatory, g_section = _mandatory_and_g_sections(rendered["plan"])
    g_vars = set(re.findall(r"^(G\d+_\d+)=", g_section, re.M))
    dependencies = re.findall(r"--dependency=afterok:(\S+)", mandatory)
    for dependency in dependencies:
        referenced = set(re.findall(r"\$\{(\S+?)\}", dependency))
        assert not (referenced & g_vars)


def test_stage_g_is_rendered_after_the_mandatory_campaign(rendered):
    plan = rendered["plan"]
    mandatory, g_section = _mandatory_and_g_sections(plan)
    # Every mandatory W-job line precedes the Stage G section entirely.
    assert re.findall(r"^W\d+_\d+=", mandatory, re.M)
    assert not re.findall(r"^W\d+_\d+=", g_section, re.M)


def test_stage_g_still_gates_on_both_endpoint_relaxations(rendered, waves):
    """Each Stage-G job depends on the mandatory wave that produced BOTH of
    its dry-Volmer endpoint relaxations -- never an earlier one."""
    by_id = _by_id(waves)
    _, g_section = _mandatory_and_g_sections(rendered["plan"])
    gates = {int(g) for g in re.findall(r"gated on mandatory wave (\d+)", g_section)}
    assert gates
    for node in waves["nodes"]:
        if node.node_kind != "neb":
            continue
        endpoints = [u for u in node.upstream_node_ids if u in by_id]
        assert len(endpoints) == 2
        required_wave = max(waves["depth"][u] for u in endpoints)
        assert required_wave in gates


def test_stage_g_jobs_may_all_be_omitted_without_editing_anything_else(rendered):
    """The literal user workflow: comment out / never run every Stage-G
    sbatch line. Nothing else in the file needs to change."""
    mandatory, g_section = _mandatory_and_g_sections(rendered["plan"])
    assert "may be omitted without editing any other" in g_section
    # The mandatory section never mentions needing to edit anything for G.
    assert "drop its" not in mandatory
    assert "edit" not in mandatory.lower()


def test_no_stage_g_script_appears_inside_a_mandatory_wave(rendered):
    for job in rendered["summary"]["stage_jobs"]:
        assert job["stage"] != "G"
    stage_g_jobs = rendered["summary"].get("stage_g_jobs", [])
    assert stage_g_jobs
    for job in stage_g_jobs:
        assert job["stage"] == "G"
        assert "wave" not in job
        assert "gates_on_mandatory_wave" in job
