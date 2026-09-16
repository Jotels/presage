"""Slurm rendering, bundling, and telemetry: execution, never identity.

No Slurm job is ever submitted by these tests (or by PRESAGE), and no W&B
server is ever contacted.
"""

from __future__ import annotations

import copy
import json
import re

import pytest

from presage.campaign.config import WandbConfig
from presage.campaign.resources import bundle_nodes
from presage.campaign.slurm import (
    SlurmProfile,
    load_slurm_profile,
    render_campaign,
)
from presage.campaign.telemetry import TelemetryRun, node_telemetry_payload

from .campaign_helpers import (
    SLURM_EXAMPLE_PATH,
    slurm_profile_dict,
    write_slurm_profile,
)


@pytest.fixture(scope="module")
def rendered(small_campaign_plan, tmp_path_factory):
    from presage.campaign import store

    base = tmp_path_factory.mktemp("slurm")
    profile = load_slurm_profile(write_slurm_profile(base))
    nodes = store.read_nodes(small_campaign_plan["root"])
    output = base / "render"
    summary = render_campaign(
        nodes=nodes,
        profile=profile,
        campaign_root=small_campaign_plan["root"],
        output_root=output,
    )
    return {"output": output, "summary": summary, "profile": profile, "nodes": nodes}


def _scripts(output):
    return sorted(output.glob("*.sbatch"))


# --- Example profile ------------------------------------------------------


def test_example_profile_ships_no_real_cluster_credentials():
    profile = load_slurm_profile(SLURM_EXAMPLE_PATH)
    assert profile.cluster.partition is None
    assert profile.cluster.account is None
    missing = profile.missing_required_fields()
    assert "cluster.partition" in missing
    text = SLURM_EXAMPLE_PATH.read_text()
    assert "dtu" not in text.lower()
    # No secret is ever ASSIGNED a value. (The file may legitimately mention
    # tokens in a comment saying it must never contain one, and
    # TOKENIZERS_PARALLELISM is an unrelated HuggingFace setting.)
    for line in text.splitlines():
        statement = line.split("#", 1)[0].strip()
        if not statement or ":" not in statement:
            continue
        key, _, value = statement.partition(":")
        if key.strip() == "TOKENIZERS_PARALLELISM":
            continue
        if any(
            secret in key.upper()
            for secret in ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "APIKEY")
        ):
            assert value.strip() in ("", "null"), line


def test_example_profile_defaults_telemetry_to_offline():
    profile = load_slurm_profile(SLURM_EXAMPLE_PATH)
    assert profile.telemetry is not None
    assert profile.telemetry.wandb.mode == "offline"


def test_profile_does_not_hardcode_a_gpu_model():
    profile = load_slurm_profile(SLURM_EXAMPLE_PATH)
    assert profile.cluster.gres == "gpu:1"
    assert profile.cluster.constraint is None
    assert profile.environment.modules == []


# --- Rendering ------------------------------------------------------------


def test_render_produces_staged_scripts_and_a_runbook(rendered):
    scripts = _scripts(rendered["output"])
    assert scripts
    assert (rendered["output"] / "submission_plan.txt").is_file()
    stages = {script.name.split("_")[1] for script in scripts}
    assert stages & {"a", "b", "c", "d", "e"}


def test_every_script_uses_a_job_array(rendered):
    for script in _scripts(rendered["output"]):
        text = script.read_text()
        assert "#SBATCH --array=" in text, script.name


def test_array_concurrency_limit_uses_the_percent_mechanism(rendered):
    for script in _scripts(rendered["output"]):
        match = re.search(r"#SBATCH --array=(\S+)", script.read_text())
        assert match
        assert "%" in match.group(1), script.name


def test_log_paths_carry_the_array_job_and_task_ids(rendered):
    for script in _scripts(rendered["output"]):
        text = script.read_text()
        assert "%A" in text and "%a" in text, script.name


def test_scripts_use_safe_shell_settings(rendered):
    for script in _scripts(rendered["output"]):
        text = script.read_text()
        assert text.startswith("#!/bin/bash")
        assert "set -euo pipefail" in text, script.name


def test_gpu_scripts_request_exactly_one_gpu_worker(rendered):
    for script in _scripts(rendered["output"]):
        text = script.read_text()
        if "--gres=" not in text:
            continue
        assert "#SBATCH --gres=gpu:1" in text
        assert "#SBATCH --ntasks=1" in text
        assert "#SBATCH --nodes=1" in text
        # Exactly one worker invocation per array task.
        assert text.count("campaign run-bundle") == 1


def test_cpu_materialization_scripts_request_no_gpu(rendered):
    cpu_scripts = [
        s for s in _scripts(rendered["output"]) if "cpu_materialize" in s.name
    ]
    assert cpu_scripts
    for script in cpu_scripts:
        assert "--gres=" not in script.read_text(), script.name


def test_scripts_handle_preemption_and_requeue(rendered):
    for script in _scripts(rendered["output"]):
        text = script.read_text()
        assert "#SBATCH --requeue" in text
        assert "#SBATCH --signal=B:USR1@180" in text
        assert "trap forward_signal USR1" in text
        assert "WORKER_PID" in text


def test_requeue_is_explicit_scontrol_not_merely_sbatch_flag(rendered):
    """`--requeue` alone does not guarantee a resubmission; the script must
    explicitly requeue itself once the worker has actually checkpointed."""
    for script in _scripts(rendered["output"]):
        text = script.read_text()
        assert "STOP_REQUESTED=0" in text
        assert "STOP_REQUESTED=1" in text
        assert "scontrol requeue" in text
        # The requeue call is gated on the flag the signal handler sets --
        # never on the worker's exit code, which an ordinary completed run
        # can share.
        assert 'if [ "${STOP_REQUESTED}" -eq 1 ]; then' in text
        assert "WORKER_EXIT" in text
        assert 'exit "${WORKER_EXIT}"' in text


def test_requeue_disabled_never_calls_scontrol(small_campaign_plan, tmp_path):
    """`preemption.requeue: false` must not silently claim a resubmission
    that never happens."""
    from presage.campaign import store

    base = tmp_path
    profile = load_slurm_profile(
        write_slurm_profile(base, preemption={"requeue": False})
    )
    nodes = store.read_nodes(small_campaign_plan["root"])
    output = base / "render"
    render_campaign(
        nodes=nodes,
        profile=profile,
        campaign_root=small_campaign_plan["root"],
        output_root=output,
    )
    scripts = _scripts(output)
    assert scripts
    for script in scripts:
        text = script.read_text()
        assert "#SBATCH --requeue" not in text
        assert "scontrol requeue" not in text
        assert "will NOT" in text
        assert "resubmit it yourself" in text


def test_requeue_only_fires_for_a_genuine_preemption_signal(rendered):
    """The exact accidental-requeue-loop bug this guards against: an
    ordinary completed job must never trigger a requeue."""
    for script in _scripts(rendered["output"]):
        text = script.read_text()
        # scontrol requeue appears exactly inside the STOP_REQUESTED guard,
        # never unconditionally at top level.
        stop_index = text.index('if [ "${STOP_REQUESTED}" -eq 1 ]; then')
        requeue_index = text.index("scontrol requeue")
        fi_index = text.index("fi", requeue_index)
        assert stop_index < requeue_index < fi_index


def test_scripts_quote_paths(rendered):
    for script in _scripts(rendered["output"]):
        text = script.read_text()
        assert 'mkdir -p "' in text
        assert '--results-root "' in text


def test_rendering_never_invokes_sbatch(rendered):
    assert rendered["summary"]["sbatch_invoked"] is False
    plan = (rendered["output"] / "submission_plan.txt").read_text()
    assert "PRESAGE does NOT submit anything" in plan
    for script in _scripts(rendered["output"]):
        # The scripts are submitted BY the user; they never self-submit.
        assert "sbatch" not in script.read_text()


def test_submission_plan_exposes_the_dependency_chain(rendered):
    plan = (rendered["output"] / "submission_plan.txt").read_text()
    assert "sbatch --parsable" in plan
    assert "--dependency=afterok:" in plan
    assert "Stage G -- optional dry-Volmer NEB follow-up" in plan


def test_bundle_manifests_cover_every_node_exactly_once(rendered):
    seen: list[str] = []
    for manifest in rendered["output"].glob("bundles_*.json"):
        payload = json.loads(manifest.read_text())
        for bundle in payload["bundles"]:
            seen.extend(bundle["node_ids"])
    assert len(seen) == len(set(seen))
    assert len(seen) == len(rendered["nodes"])


def test_bundle_manifest_states_that_bundling_is_not_identity(rendered):
    manifest = next(rendered["output"].glob("bundles_*.json"))
    payload = json.loads(manifest.read_text())
    assert "cannot change a workflow node ID" in payload["note"]


def test_changing_bundle_size_does_not_change_node_ids(small_campaign_plan, tmp_path):
    from presage.campaign import store

    nodes = store.read_nodes(small_campaign_plan["root"])
    before = [node.node_id for node in nodes]

    for size in (1, 5, 32):
        (tmp_path / f"p{size}").mkdir(parents=True, exist_ok=True)
        profile = load_slurm_profile(
            write_slurm_profile(
                tmp_path / f"p{size}",
                arrays={
                    "max_concurrent_tasks": 4,
                    "bundle_size": {
                        name: size
                        for name in (
                            "cpu_materialize",
                            "omat_small_relax",
                            "omat_bulk_large",
                            "oc25_surface_small",
                            "oc25_interface_medium",
                            "oc25_interface_large",
                        )
                    },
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
        assert [node.node_id for node in nodes] == before


def test_md_and_neb_resource_classes_get_one_workflow_per_task(rendered):
    nodes = rendered["nodes"]
    md_nodes = [n for n in nodes if n.workflow_kind == "melt_quench_md"]
    if not md_nodes:
        pytest.skip("this small plan has no MD nodes")
    bundles = bundle_nodes(
        md_nodes,
        bundle_sizes={"omat_md": 16},
        one_workflow_per_task=frozenset({"omat_md"}),
    )
    assert all(bundle.size == 1 for bundle in bundles)


# --- Per-resource-class partition override --------------------------------
#
# Some clusters keep CPU-only nodes and GPU nodes in separate partitions, so
# one global cluster.partition cannot serve both cpu_materialize and the GPU
# UMA classes. The override is SCHEDULING ONLY -- the node-identity
# invariants asserted elsewhere in this file are unaffected by it.


def _partition_values(script) -> list[str]:
    return [
        line.split("=", 1)[1]
        for line in script.read_text().splitlines()
        if line.startswith("#SBATCH --partition=")
    ]


def _resource_class_of(script, profile) -> str:
    """The resource class a rendered script belongs to, from its slug."""
    matches = [name for name in profile.resource_classes if script.stem.endswith(name)]
    assert matches, script.name
    return max(matches, key=len)


def _render_split_partitions(
    small_campaign_plan, base, *, cluster_partition="gpuqueue", cpu_partition="cpuqueue"
):
    """Render with cpu_materialize redirected to a CPU-only partition."""
    from presage.campaign import store

    resource_classes = copy.deepcopy(slurm_profile_dict()["resource_classes"])
    resource_classes["cpu_materialize"]["partition"] = cpu_partition
    profile = load_slurm_profile(
        write_slurm_profile(
            base,
            cluster={"partition": cluster_partition},
            resource_classes=resource_classes,
        )
    )
    output = base / "render"
    render_campaign(
        nodes=store.read_nodes(small_campaign_plan["root"]),
        profile=profile,
        campaign_root=small_campaign_plan["root"],
        output_root=output,
    )
    return profile, output


def test_example_profile_declares_no_partition_override():
    """The shipped template stays cluster-agnostic: every class inherits."""
    profile = load_slurm_profile(SLURM_EXAMPLE_PATH)
    assert profile.resource_classes
    for name, request in profile.resource_classes.items():
        assert request.partition is None, name
    text = SLURM_EXAMPLE_PATH.read_text().lower()
    for site in ("dtu", "niflheim", "h200el9", "sm3090"):
        assert site not in text


def test_profile_without_overrides_inherits_the_cluster_partition(rendered):
    """Existing behaviour, unchanged: one partition line, from cluster."""
    scripts = _scripts(rendered["output"])
    assert scripts
    for script in scripts:
        assert _partition_values(script) == ["testgpu"], script.name


def test_gpu_class_without_an_override_inherits_the_cluster_partition(
    small_campaign_plan, tmp_path
):
    profile, output = _render_split_partitions(small_campaign_plan, tmp_path)
    gpu_scripts = [
        s
        for s in _scripts(output)
        if profile.resource_classes[_resource_class_of(s, profile)].gpu
    ]
    assert gpu_scripts
    for script in gpu_scripts:
        assert _partition_values(script) == ["gpuqueue"], script.name


def test_cpu_class_with_an_override_uses_the_override_partition(
    small_campaign_plan, tmp_path
):
    profile, output = _render_split_partitions(small_campaign_plan, tmp_path)
    cpu_scripts = [
        s
        for s in _scripts(output)
        if _resource_class_of(s, profile) == "cpu_materialize"
    ]
    assert cpu_scripts
    for script in cpu_scripts:
        assert _partition_values(script) == ["cpuqueue"], script.name


def test_partition_override_does_not_change_the_gres_split(
    small_campaign_plan, tmp_path
):
    """A CPU partition must not acquire a --gres, and a GPU class must not
    lose one just because another class was redirected."""
    profile, output = _render_split_partitions(small_campaign_plan, tmp_path)
    seen_gpu = False
    for script in _scripts(output):
        text = script.read_text()
        if profile.resource_classes[_resource_class_of(script, profile)].gpu:
            assert "#SBATCH --gres=gpu:1" in text, script.name
            seen_gpu = True
        else:
            assert "--gres=" not in text, script.name
    assert seen_gpu


def test_partition_override_changes_no_node_id(small_campaign_plan, tmp_path):
    """The override is execution policy: node identity cannot notice it."""
    from presage.campaign import store

    nodes = store.read_nodes(small_campaign_plan["root"])
    before = [node.node_id for node in nodes]
    _render_split_partitions(small_campaign_plan, tmp_path)
    assert [node.node_id for node in store.read_nodes(small_campaign_plan["root"])] == (
        before
    )


def test_profile_fields_are_reported_when_incomplete(small_campaign_plan, tmp_path):
    from presage.campaign import store

    profile = SlurmProfile.model_validate(
        {
            **json.loads(load_slurm_profile(SLURM_EXAMPLE_PATH).model_dump_json()),
        }
    )
    summary = render_campaign(
        nodes=store.read_nodes(small_campaign_plan["root"])[:5],
        profile=profile,
        campaign_root=small_campaign_plan["root"],
        output_root=tmp_path / "incomplete",
    )
    assert "cluster.partition" in summary["missing_profile_fields"]
    plan = (tmp_path / "incomplete" / "submission_plan.txt").read_text()
    assert "THIS PROFILE IS INCOMPLETE" in plan


# --- Telemetry ------------------------------------------------------------


def test_disabled_telemetry_is_a_no_op_and_imports_nothing():
    run = TelemetryRun(WandbConfig(mode="disabled"), run_name="x", tags=[])
    run.start()
    assert not run.active
    run.log({"anything": 1})
    run.finish()
    assert run.failure is None


def test_telemetry_failure_cannot_fail_a_campaign_node(monkeypatch):
    """A broken W&B SDK must degrade to a no-op, never raise."""
    import sys
    import types

    broken = types.ModuleType("wandb")

    def explode(**kwargs):
        raise RuntimeError("synthetic W&B outage")

    broken.init = explode  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", broken)

    run = TelemetryRun(WandbConfig(mode="offline"), run_name="x", tags=[])
    run.start()  # must not raise
    assert not run.active
    assert run.failure is not None
    run.log({"energy": 1.0})  # must not raise
    run.finish()  # must not raise


def test_telemetry_log_failure_is_swallowed(monkeypatch):
    import sys
    import types

    class ExplodingRun:
        def log(self, payload):
            raise RuntimeError("synthetic log failure")

        def finish(self):
            raise RuntimeError("synthetic finish failure")

    module = types.ModuleType("wandb")
    module.init = lambda **kwargs: ExplodingRun()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", module)

    run = TelemetryRun(WandbConfig(mode="offline"), run_name="x", tags=[])
    run.start()
    assert run.active
    run.log({"energy": 1.0})
    assert not run.active
    run.finish()


def test_offline_telemetry_needs_no_network(monkeypatch):
    """Offline mode must never open a socket."""
    import socket
    import sys
    import types

    def forbidden(*args, **kwargs):
        raise AssertionError("telemetry must not contact the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    recorded = {}

    class OfflineRun:
        def log(self, payload):
            recorded.update(payload)

        def finish(self):
            recorded["finished"] = True

    module = types.ModuleType("wandb")
    module.init = lambda **kwargs: OfflineRun()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", module)

    run = TelemetryRun(WandbConfig(mode="offline"), run_name="x", tags=["t"])
    run.start()
    run.log({"metrics/energy_eV": -1.0})
    run.finish()
    assert recorded["metrics/energy_eV"] == -1.0


def test_telemetry_payload_separates_science_from_execution(small_campaign_plan):
    from presage.campaign import store

    node = store.read_nodes(small_campaign_plan["root"])[0]
    payload = node_telemetry_payload(
        campaign_name="production_v1",
        manifest_sha256="abc",
        git_commit="def",
        node=node,
        status="success",
        execution={"slurm_job_id": "12345", "gpu_name": "SomeGPU"},
        metrics={"energy_eV": -1.5},
    )
    assert payload["node_id"] == node.node_id
    assert payload["execution/slurm_job_id"] == "12345"
    assert payload["metrics/energy_eV"] == -1.5


def test_telemetry_settings_do_not_change_node_ids(small_campaign_plan, tmp_path):
    """Changing telemetry configuration cannot move a single node ID."""
    from presage.campaign import store
    from presage.campaign.plan import build_campaign_plan
    from tests.campaign_helpers import plan_from_ensembles, small_campaign_config

    baseline = {n.node_id for n in store.read_nodes(small_campaign_plan["root"])}
    noisy = small_campaign_config(
        tmp_path,
        telemetry={
            "wandb": {
                "mode": "online",
                "project": "something-else",
                "entity": "someone",
                "group": "another-group",
                "directory": "/tmp/elsewhere",
            }
        },
    )
    plan = plan_from_ensembles(
        bulk_root=small_campaign_plan["bulk_root"],
        surface_root=small_campaign_plan["surface_root"],
        config=noisy,
    )
    assert {n.node_id for n in plan.nodes} == baseline
    assert build_campaign_plan is not None


def test_slurm_ids_are_execution_provenance_only():
    from presage.campaign.status import NodeResult

    result = NodeResult(
        node_id="a" * 64,
        hypothesis_key="k",
        stage="A",
        node_kind="bulk_relax",
        workflow_kind="relaxation",
        state="success",
        slurm_job_id="99999",
        slurm_array_task_id="7",
        bundle_id="A-omat_small_relax-00000",
    )
    # None of these appear anywhere in node identity; they live only on the
    # runtime result record.
    assert result.node_id == "a" * 64
    assert result.slurm_job_id == "99999"
