"""The one-launch v3 Slurm layer.

NO TEST HERE EVER CONTACTS SLURM. Submission is exercised by monkeypatching
`subprocess.run`, and every assertion about a dry run includes the claim
that `sbatch` was not invoked at all.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from presage.campaign.slurm import execution_waves, load_slurm_profile
from presage.campaign.status import NodeResult, write_node_result
from presage.ordering import slurm as v3_slurm
from presage.ordering.slurm import (
    AUDIT_RESOURCE_CLASS,
    SUBMISSION_MANIFEST,
    SubmissionRefused,
    classify_nodes,
    launch,
    plan_waves,
    preflight,
    render,
)
from tests.ordering_execution_helpers import slurm_profile_for_v3


@pytest.fixture(scope="module")
def v3_profile(tmp_path_factory):
    return slurm_profile_for_v3(tmp_path_factory.mktemp("v3_profile"))


def _render(built, profile_path, tmp_path, **kwargs):
    return render(
        plan_root=built["plan_root"],
        nodes=built["nodes"],
        profile=load_slurm_profile(profile_path),
        output_root=tmp_path / "slurm",
        results_root=kwargs.pop("results_root", tmp_path / "results"),
        **kwargs,
    )


class _FakeSbatch:
    """A stand-in for `subprocess.run` that never leaves the process."""

    def __init__(self, fail_at: int | None = None) -> None:
        self.calls: list[list[str]] = []
        self.returned: list[str] = []
        self.fail_at = fail_at
        self._next = 1000

    def __call__(self, command, **kwargs):  # noqa: ANN001
        self.calls.append(list(command))
        if self.fail_at is not None and len(self.calls) > self.fail_at:
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="synthetic sbatch rejection"
            )
        self._next += 1
        self.returned.append(str(self._next))
        return subprocess.CompletedProcess(
            command, 0, stdout=f"{self._next}\n", stderr=""
        )


# --- Waves -----------------------------------------------------------------


def test_waves_come_from_the_real_dag_and_never_from_the_stage_letter(
    executed_ordering_v3,
):
    nodes = executed_ordering_v3["nodes"]
    depth = execution_waves(nodes)
    by_id = {n.node_id: n for n in nodes}
    for node in nodes:
        for upstream_id in node.upstream_node_ids:
            assert depth[node.node_id] > depth[upstream_id], node.hypothesis_key
    # Stage letters genuinely disagree with depth somewhere, which is the
    # entire reason waves exist.
    assert len({(by_id[n].stage, depth[n]) for n in depth}) > len(
        {by_id[n].stage for n in depth}
    )


def test_stage_g_is_scheduled_as_an_ordinary_mandatory_wave(
    executed_ordering_v3, v3_profile, tmp_path
):
    """production_v2 renders Stage G outside the chain. v3 must not."""
    summary = _render(executed_ordering_v3, v3_profile, tmp_path)
    neb_jobs = [j for j in summary["jobs"] if j["resource_class"] == "oc25_neb"]
    assert neb_jobs
    assert summary["stage_g_is_mandatory"] is True
    scheduled = summary["scheduled_waves"]
    for job in neb_jobs:
        assert job["wave"] in scheduled
        assert job["node_kinds"] == ["neb"]
        # One workflow per array task: a band owns its own worker.
        assert job["n_array_tasks"] == job["n_nodes"]
    # The final audit is later than every NEB job, so it genuinely waits.
    assert max(j["wave"] for j in neb_jobs) <= max(scheduled)


def test_every_frozen_node_is_bundled_exactly_once_and_never_across_waves(
    executed_ordering_v3, v3_profile, tmp_path
):
    summary = _render(executed_ordering_v3, v3_profile, tmp_path)
    seen: list[str] = []
    for job in summary["jobs"]:
        manifest = json.loads(Path(job["bundle_manifest_path"]).read_text())
        assert manifest["wave"] == job["wave"]
        for bundle in manifest["bundles"]:
            seen.extend(bundle["node_ids"])
    assert len(seen) == len(set(seen)) == len(executed_ordering_v3["nodes"])
    assert set(seen) == {n.node_id for n in executed_ordering_v3["nodes"]}
    assert summary["n_nodes_bundled"] == summary["n_nodes_total"]


def test_an_empty_wave_produces_no_job(executed_ordering_v3, v3_profile, tmp_path):
    nodes = executed_ordering_v3["nodes"]
    depth = execution_waves(nodes)
    scheduled = {n.node_id for n in nodes if depth[n.node_id] != 1}
    waves = plan_waves(
        nodes=nodes,
        scheduled=scheduled,
        profile=load_slurm_profile(v3_profile),
    )
    assert 1 not in waves
    assert 0 in waves and 2 in waves


def test_completed_and_reused_nodes_are_not_scheduled_again(
    executed_ordering_v3, v3_profile, tmp_path
):
    """The whole executed campaign is already complete: nothing to schedule."""
    summary = _render(
        executed_ordering_v3,
        v3_profile,
        tmp_path,
        results_root=executed_ordering_v3["results_root"],
    )
    disposition = summary["node_disposition"]
    assert disposition["already_complete"] == len(executed_ordering_v3["nodes"])
    assert disposition["scheduled"] == 0
    assert summary["jobs"] == []
    # The final audit is rendered even when there is nothing to run.
    assert (tmp_path / "slurm" / summary["final_audit_script"]).is_file()


def test_the_three_dispositions_partition_the_plan(executed_ordering_v3, tmp_path):
    results_root = tmp_path / "results"
    nodes = executed_ordering_v3["nodes"]
    half = nodes[: len(nodes) // 2]
    for node in half:
        write_node_result(
            results_root,
            NodeResult(
                node_id=node.node_id,
                hypothesis_key=node.hypothesis_key,
                stage=node.stage,
                node_kind=node.node_kind,
                workflow_kind=node.workflow_kind,
                state="success",
            ),
        )
    (results_root / "runtime_reuse_manifest.json").write_text(
        json.dumps({"verified_node_ids": [n.node_id for n in half[:5]]})
    )
    disposition = classify_nodes(nodes=nodes, results_root=results_root)
    assert len(disposition.reused) == 5
    assert len(disposition.already_complete) == len(half) - 5
    assert len(disposition.scheduled) == len(nodes) - len(half)
    assert disposition.total() == len(nodes)
    combined = [
        *disposition.reused,
        *disposition.already_complete,
        *disposition.scheduled,
    ]
    assert len(combined) == len(set(combined))


# --- Scripts ---------------------------------------------------------------


def test_rendered_scripts_preserve_the_execution_invariants(
    executed_ordering_v3, v3_profile, tmp_path
):
    summary = _render(executed_ordering_v3, v3_profile, tmp_path)
    profile = load_slurm_profile(v3_profile)
    gpu_seen = cpu_seen = False
    for job in summary["jobs"]:
        text = (tmp_path / "slurm" / job["script"]).read_text()
        assert "ordering run-bundle" in text
        assert "--execute" in text
        assert "afterany" in text
        assert f"--array=0-{job['n_array_tasks'] - 1}" in text
        assert f"%{profile.arrays.max_concurrent_tasks}" in text
        assert "--requeue" in text
        assert "scontrol requeue" in text
        assert "trap forward_signal USR1" in text
        if profile.resource_classes[job["resource_class"]].gpu:
            gpu_seen = True
            assert "--gres=gpu:1" in text
            assert "ONE loaded UMA" in text
            assert '--device "cuda"' in text
        else:
            cpu_seen = True
            assert "--gres" not in text
            assert "never load the UMA checkpoint" in text
            assert '--device "cpu"' in text
    assert gpu_seen and cpu_seen


def test_the_final_audit_job_is_always_rendered_cpu_only_and_repairs_nothing(
    executed_ordering_v3, v3_profile, tmp_path
):
    summary = _render(executed_ordering_v3, v3_profile, tmp_path)
    text = (tmp_path / "slurm" / summary["final_audit_script"]).read_text()
    assert "ordering execution-audit" in text
    assert "REPAIRS NOTHING" in text
    assert "--gres" not in text
    assert "execution_report.json" in text
    # It writes the report BEFORE deciding its own exit code.
    assert text.index("ordering execution-audit") < text.index('exit "${AUDIT_EXIT}"')
    assert summary["final_audit_repairs"] is False
    assert summary["final_audit_always_submitted"] is True


def test_a_dry_run_invokes_no_sbatch_at_all(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    summary = _render(executed_ordering_v3, v3_profile, tmp_path)
    assert summary["sbatch_invoked"] is False
    assert fake.calls == []
    rendered = json.loads((tmp_path / "slurm" / "render_summary.json").read_text())
    assert rendered["sbatch_invoked"] is False
    plan_text = (tmp_path / "slurm" / "submission_plan.txt").read_text()
    assert "afterany" in plan_text
    assert "afterok" not in plan_text
    # The plan describes the waves; it is NOT a second submission route.
    # Script names still end in `.sbatch`, but no token *invokes* sbatch.
    assert "sbatch" not in re.findall(r"[\w./-]+", plan_text)
    assert "#!/bin/bash" not in plan_text
    assert "presage ordering launch --submit" in plan_text


# --- Safety gates ----------------------------------------------------------


def test_launch_without_submit_checks_everything_and_submits_nothing(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    summary = launch(
        plan_root=executed_ordering_v3["plan_root"],
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(v3_profile),
        profile_path=v3_profile,
        output_root=tmp_path / "slurm",
        results_root=tmp_path / "results",
        submit=False,
    )
    assert summary["sbatch_invoked"] is False
    assert summary["safety_refusals"] == []
    assert summary["safety_checks"]["plan_audit"] is True
    assert summary["safety_checks"]["campaign_kind"] is True
    assert summary["safety_checks"]["plan_output_hashes"] is True
    assert summary["safety_checks"]["exact_node_identities"] is True
    assert fake.calls == []
    assert not (tmp_path / "slurm" / SUBMISSION_MANIFEST).exists()


def test_an_incomplete_profile_refuses_the_launch(
    executed_ordering_v3, tmp_path, monkeypatch
):
    import yaml

    from tests.ordering_execution_helpers import REPO_ROOT

    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "slurm_ordering_v3.example.yaml").read_text()
    )
    path = tmp_path / "incomplete.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(SubmissionRefused, match="profile_complete"):
        launch(
            plan_root=executed_ordering_v3["plan_root"],
            nodes=executed_ordering_v3["nodes"],
            profile=load_slurm_profile(path),
            profile_path=path,
            output_root=tmp_path / "slurm",
            results_root=tmp_path / "results",
            submit=True,
        )
    assert fake.calls == []


def test_a_tampered_plan_refuses_the_launch(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    import shutil

    plan_root = tmp_path / "plan"
    shutil.copytree(executed_ordering_v3["plan_root"], plan_root)
    nodes_csv = plan_root / "workflow_nodes.csv"
    nodes_csv.write_text(nodes_csv.read_text() + "\n")
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(SubmissionRefused, match="plan_output_hashes|plan_audit"):
        launch(
            plan_root=plan_root,
            nodes=executed_ordering_v3["nodes"],
            profile=load_slurm_profile(v3_profile),
            profile_path=v3_profile,
            output_root=tmp_path / "slurm",
            results_root=tmp_path / "results",
            submit=True,
        )
    assert fake.calls == []


def test_a_profile_missing_a_required_resource_class_refuses(
    executed_ordering_v3, tmp_path
):
    import yaml

    from tests.ordering_execution_helpers import slurm_profile_for_v3

    path = slurm_profile_for_v3(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["resource_classes"].pop("oc25_neb")
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    report = preflight(
        plan_root=executed_ordering_v3["plan_root"],
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(path),
        profile_path=path,
        output_root=tmp_path / "slurm",
        results_root=tmp_path / "results",
        scheduled={n.node_id for n in executed_ordering_v3["nodes"]},
    )
    assert not report.ok
    assert report.checks["profile_resource_classes"] is False


def test_a_scheduled_node_outside_the_frozen_plan_refuses(
    executed_ordering_v3, v3_profile, tmp_path
):
    report = preflight(
        plan_root=executed_ordering_v3["plan_root"],
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(v3_profile),
        profile_path=v3_profile,
        output_root=tmp_path / "slurm",
        results_root=tmp_path / "results",
        scheduled={"deadbeef" * 8},
    )
    assert report.checks["exact_node_identities"] is False
    assert any("not in the frozen plan" in r for r in report.refusals)


@pytest.mark.parametrize(
    "previous",
    [
        pytest.param(
            {"state": "submitted", "complete": True, "slurm_job_ids": ["1", "2"]},
            id="complete",
        ),
        pytest.param(
            {"state": "partial", "complete": False, "slurm_job_ids": ["1"]},
            id="partial",
        ),
        pytest.param(
            {"state": "submitting", "complete": False, "slurm_job_ids": []},
            id="still-submitting",
        ),
    ],
)
def test_any_prior_real_submission_refuses_a_second_one(
    previous, executed_ordering_v3, v3_profile, tmp_path
):
    """Matching plan and profile hashes are NOT permission to launch again."""
    from presage.ingest.hashing import sha256_file
    from presage.ordering import store

    output_root = tmp_path / "slurm"
    output_root.mkdir()
    (output_root / SUBMISSION_MANIFEST).write_text(
        json.dumps(
            {
                # Deliberately the SAME plan and profile: the old gate would
                # have waved this straight through.
                "plan_manifest_sha256": store.manifest_sha256(
                    executed_ordering_v3["plan_root"]
                ),
                "profile_sha256": sha256_file(v3_profile),
                **previous,
            }
        )
    )
    report = preflight(
        plan_root=executed_ordering_v3["plan_root"],
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(v3_profile),
        profile_path=v3_profile,
        output_root=output_root,
        results_root=tmp_path / "results",
        scheduled=set(),
    )
    assert report.checks["no_prior_submission"] is False
    assert not report.ok
    assert any("second" in r.lower() for r in report.refusals)


def test_launch_no_longer_accepts_a_force_override(
    executed_ordering_v3, v3_profile, tmp_path
):
    """`--force` was removed from real submission semantics entirely."""
    import inspect

    assert "force" not in inspect.signature(launch).parameters
    assert "force" not in inspect.signature(preflight).parameters


# --- Submission ------------------------------------------------------------


def test_submission_chains_every_wave_with_afterany_and_ends_in_the_audit(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    summary = launch(
        plan_root=executed_ordering_v3["plan_root"],
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(v3_profile),
        profile_path=v3_profile,
        output_root=tmp_path / "slurm",
        results_root=tmp_path / "results",
        submit=True,
    )
    assert summary["sbatch_invoked"] is True
    assert all(call[:2] == ["sbatch", "--parsable"] for call in fake.calls)
    assert not any("afterok" in part for call in fake.calls for part in call)

    manifest = json.loads((tmp_path / "slurm" / SUBMISSION_MANIFEST).read_text())
    assert manifest["dependency_type"] == "afterany"
    assert manifest["complete"] is True
    assert manifest["final_audit_job_id"] == summary["final_audit_job_id"]
    assert manifest["final_audit_repairs"] is False
    assert manifest["plan_manifest_sha256"]
    assert manifest["profile_sha256"]
    assert manifest["script_sha256"]
    assert len(manifest["slurm_job_ids"]) == len(fake.calls)

    # Wave N depends on EVERY job of wave N-1, and on nothing else.
    by_wave: dict[int, list[str]] = {}
    for job in manifest["jobs"]:
        if job.get("role") == "final_execution_audit":
            continue
        by_wave.setdefault(job["wave"], []).append(job["slurm_job_id"])
    waves = sorted(by_wave)
    for previous, current in zip(waves, waves[1:], strict=False):
        expected = f"afterany:{':'.join(by_wave[previous])}"
        for job in manifest["jobs"]:
            if job.get("wave") == current:
                assert job["dependency"] == expected
    for job in manifest["jobs"]:
        if job["wave"] == waves[0]:
            assert job["dependency"] is None
    audit = next(
        j for j in manifest["jobs"] if j.get("role") == "final_execution_audit"
    )
    assert audit["dependency"] == f"afterany:{':'.join(by_wave[waves[-1]])}"
    assert audit["resource_class"] == AUDIT_RESOURCE_CLASS


def test_a_partial_sbatch_failure_writes_what_happened_and_stops(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch(fail_at=3)
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(SubmissionRefused, match="PARTIAL SUBMISSION"):
        launch(
            plan_root=executed_ordering_v3["plan_root"],
            nodes=executed_ordering_v3["nodes"],
            profile=load_slurm_profile(v3_profile),
            profile_path=v3_profile,
            output_root=tmp_path / "slurm",
            results_root=tmp_path / "results",
            submit=True,
        )
    manifest = json.loads((tmp_path / "slurm" / SUBMISSION_MANIFEST).read_text())
    assert manifest["complete"] is False
    assert manifest["partial_submission_failure"]
    assert len(manifest["slurm_job_ids"]) == 3
    assert manifest["final_audit_job_id"] is None
    # It stopped: no further sbatch after the rejection.
    assert len(fake.calls) == 4


def test_nothing_in_the_profile_can_change_a_node_id(
    executed_ordering_v3, v3_profile, tmp_path
):
    """Execution policy is not scientific identity, proved by perturbation."""
    import yaml

    before = [n.node_id for n in executed_ordering_v3["nodes"]]
    other = tmp_path / "other.yaml"
    raw = yaml.safe_load(v3_profile.read_text())
    raw["cluster"].update({"partition": "elsewhere", "gres": "gpu:h100:4"})
    raw["arrays"]["bundle_size"] = {k: 1 for k in raw["arrays"]["bundle_size"]}
    raw["arrays"]["max_concurrent_tasks"] = 1
    raw["runtime"]["results_root"] = str(tmp_path / "elsewhere")
    other.write_text(yaml.safe_dump(raw, sort_keys=False))

    first = _render(executed_ordering_v3, v3_profile, tmp_path / "a")
    second = _render(executed_ordering_v3, other, tmp_path / "b")
    assert first["n_nodes_bundled"] == second["n_nodes_bundled"]
    assert first["scheduled_waves"] == second["scheduled_waves"]
    assert [n.node_id for n in executed_ordering_v3["nodes"]] == before
    # More jobs, identical science.
    assert second["n_array_tasks"] >= first["n_array_tasks"]


def test_the_shipped_example_profile_declares_every_class_the_plan_uses(
    executed_ordering_v3, v3_profile
):
    profile = load_slurm_profile(v3_profile)
    needed = {
        n.resource_class for n in executed_ordering_v3["nodes"] if n.resource_class
    }
    assert needed <= set(profile.resource_classes)
    assert AUDIT_RESOURCE_CLASS in profile.resource_classes
    assert profile.resource_classes[AUDIT_RESOURCE_CLASS].gpu is False
    assert "oc25_neb" in profile.arrays.one_workflow_per_task
    assert v3_slurm.V3_CAMPAIGN_KIND == "ordering_landscape_v3"


# --- One-command launch ----------------------------------------------------


def _pristine(tmp_path):
    """An output/results pair with nothing prepared in either."""
    output = tmp_path / "pristine_slurm"
    results = tmp_path / "pristine_results"
    assert not output.exists() and not results.exists()
    return output, results


def _launch(executed_ordering_v3, v3_profile, output, results, **kwargs):
    return launch(
        plan_root=executed_ordering_v3["plan_root"],
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(v3_profile),
        profile_path=v3_profile,
        output_root=output,
        results_root=results,
        **kwargs,
    )


def _plan_with_reuse_candidates(plan_root, destination, candidates):
    """A copy of the plan whose reuse manifest lists `candidates`.

    The plan manifest's `output_sha256` is re-stamped, because a v3 plan
    is self-verifying: `launch` audits it and would (correctly) refuse a
    plan whose files no longer match their recorded hashes.
    """
    import shutil

    from presage.ingest.hashing import sha256_file
    from presage.ordering import store

    shutil.copytree(plan_root, destination)
    reuse = destination / "reuse_manifest.json"
    payload = json.loads(reuse.read_text())
    payload["identity_rule"] = "exact_node_id_equality"
    payload["reused_node_ids"] = sorted(n.node_id for n in candidates)
    payload["n_reused_nodes"] = len(candidates)
    reuse.write_text(json.dumps(payload, indent=2, sort_keys=True))

    manifest_path = store.manifest_path(destination)
    manifest = json.loads(manifest_path.read_text())
    manifest["output_sha256"]["reuse_manifest.json"] = sha256_file(reuse)
    manifest["reuse"]["n_reused_nodes"] = len(candidates)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return destination


def _copy_v2_results(executed_ordering_v3, destination, candidates):
    import shutil

    for node in candidates:
        shutil.copytree(
            executed_ordering_v3["results_root"] / "nodes" / node.node_id,
            destination / "nodes" / node.node_id,
        )
    return destination


def test_launch_works_from_a_pristine_directory_with_no_prior_commands(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """No prepare-reuse, no slurm-render, no existing artifacts."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    summary = _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert summary["sbatch_invoked"] is True
    # Launch rendered everything itself.
    assert (output / "render_summary.json").is_file()
    assert (output / "submission_plan.txt").is_file()
    assert list(output.glob("*.sbatch"))
    assert list(output.glob("bundles_*.json"))
    assert (output / SUBMISSION_MANIFEST).is_file()
    assert len(fake.calls) == len(summary["submitted_jobs"])
    manifest = json.loads((output / SUBMISSION_MANIFEST).read_text())
    assert manifest["every_node_accounted_for_exactly_once"] is True
    assert manifest["complete"] is True


def test_launch_prepares_reuse_itself_and_that_reduces_scheduled_work(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    candidates = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:4]
    plan_root = _plan_with_reuse_candidates(
        executed_ordering_v3["plan_root"], tmp_path / "plan", candidates
    )
    v2 = _copy_v2_results(executed_ordering_v3, tmp_path / "v2_results", candidates)

    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    profile = load_slurm_profile(v3_profile)

    without = launch(
        plan_root=plan_root,
        nodes=executed_ordering_v3["nodes"],
        profile=profile,
        profile_path=v3_profile,
        output_root=tmp_path / "no_reuse",
        results_root=tmp_path / "no_reuse_results",
        submit=False,
    )
    with_reuse = launch(
        plan_root=plan_root,
        nodes=executed_ordering_v3["nodes"],
        profile=profile,
        profile_path=v3_profile,
        output_root=tmp_path / "with_reuse",
        results_root=tmp_path / "with_reuse_results",
        v2_results_root=v2,
        submit=False,
    )
    # Launch did the reuse preparation; the helper was never called.
    assert (tmp_path / "with_reuse_results" / "runtime_reuse_manifest.json").is_file()
    assert with_reuse["runtime_reuse"]["attempted"] is True
    assert with_reuse["runtime_reuse"]["n_verified"] == len(candidates)
    assert with_reuse["runtime_reuse"]["v2_results_mutated"] is False
    assert with_reuse["node_disposition"]["reused_from_production_v2"] == len(
        candidates
    )
    assert with_reuse["node_disposition"]["scheduled"] == (
        without["node_disposition"]["scheduled"] - len(candidates)
    )
    assert without["runtime_reuse"]["attempted"] is False


def test_omitting_the_v2_root_schedules_those_candidates_instead(
    executed_ordering_v3, v3_profile, tmp_path
):
    output, results = _pristine(tmp_path)
    summary = _launch(executed_ordering_v3, v3_profile, output, results, submit=False)
    assert summary["runtime_reuse"]["attempted"] is False
    assert "scheduled as ordinary local work" in summary["runtime_reuse"]["note"]
    assert summary["node_disposition"]["reused_from_production_v2"] == 0
    assert summary["node_disposition"]["scheduled"] == len(
        executed_ordering_v3["nodes"]
    )
    assert summary["safety_checks"]["every_node_accounted_for_exactly_once"] is True


def test_launch_is_idempotent_over_an_already_prepared_reuse(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    from presage.ordering.runtime_reuse import prepare_reuse

    candidates = [
        n for n in executed_ordering_v3["nodes"] if n.node_kind == "surface_root_relax"
    ][:2]
    plan_root = _plan_with_reuse_candidates(
        executed_ordering_v3["plan_root"], tmp_path / "plan", candidates
    )
    v2 = _copy_v2_results(executed_ordering_v3, tmp_path / "v2_results", candidates)
    results = tmp_path / "results"
    # The OPTIONAL helper ran first. Launch must accept that, not trip on it.
    first = prepare_reuse(plan_root=plan_root, results_root=results, v2_results_root=v2)
    assert first["n_verified"] == len(candidates)

    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    summary = launch(
        plan_root=plan_root,
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(v3_profile),
        profile_path=v3_profile,
        output_root=tmp_path / "slurm",
        results_root=results,
        v2_results_root=v2,
        submit=True,
    )
    assert summary["runtime_reuse"]["n_verified"] == len(candidates)
    assert summary["node_disposition"]["reused_from_production_v2"] == len(candidates)
    assert summary["sbatch_invoked"] is True


def test_a_dry_run_launch_from_pristine_invokes_zero_sbatch(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    summary = _launch(executed_ordering_v3, v3_profile, output, results, submit=False)
    assert fake.calls == []
    assert summary["sbatch_invoked"] is False
    assert not (output / SUBMISSION_MANIFEST).exists()
    # ... but it still rendered and still checked everything.
    assert (output / "render_summary.json").is_file()
    assert summary["safety_refusals"] == []


def test_launch_audits_the_plan_before_it_touches_the_results_tree(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """A bad plan must not get as far as linking anything."""
    import shutil

    plan_root = tmp_path / "plan"
    shutil.copytree(executed_ordering_v3["plan_root"], plan_root)
    nodes_csv = plan_root / "workflow_nodes.csv"
    nodes_csv.write_text(nodes_csv.read_text() + "\n")
    v2 = tmp_path / "v2_results"
    v2.mkdir()
    results = tmp_path / "results"
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(SubmissionRefused):
        launch(
            plan_root=plan_root,
            nodes=executed_ordering_v3["nodes"],
            profile=load_slurm_profile(v3_profile),
            profile_path=v3_profile,
            output_root=tmp_path / "slurm",
            results_root=results,
            v2_results_root=v2,
            submit=True,
        )
    assert fake.calls == []
    assert not (results / "runtime_reuse_manifest.json").exists()


def test_an_unusable_v2_root_refuses_the_launch_rather_than_silently_skipping(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(SubmissionRefused, match="could not be verified"):
        _launch(
            executed_ordering_v3,
            v3_profile,
            tmp_path / "slurm",
            tmp_path / "results",
            v2_results_root=tmp_path / "does_not_exist",
            submit=True,
        )
    assert fake.calls == []


def test_a_partial_failure_from_pristine_still_records_what_was_submitted(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch(fail_at=2)
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    with pytest.raises(SubmissionRefused, match="PARTIAL SUBMISSION"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    manifest = json.loads((output / SUBMISSION_MANIFEST).read_text())
    assert manifest["complete"] is False
    assert len(manifest["slurm_job_ids"]) == 2
    assert manifest["final_audit_job_id"] is None
    assert manifest["partial_submission_failure"]


def test_cli_launch_accepts_a_v2_results_root_in_one_command(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    from presage.ordering.cli import ordering_app

    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    v2 = tmp_path / "v2_results"
    v2.mkdir()
    result = CliRunner().invoke(
        ordering_app,
        [
            "launch",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--profile",
            str(v3_profile),
            "--v2-results-root",
            str(v2),
            "--output",
            str(tmp_path / "slurm"),
            "--results-root",
            str(tmp_path / "results"),
            "--submit",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "runtime reuse:" in result.stdout
    assert "every node accounted for exactly once: True" in result.stdout
    assert "final audit job id" in result.stdout
    assert fake.calls


# --- Never submit the same campaign twice ---------------------------------


def test_a_second_identical_launch_submits_nothing(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """The exact operator mistake: running the same command twice."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)

    first = _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert first["sbatch_invoked"] is True
    submitted_first = len(fake.calls)
    assert submitted_first > 0
    manifest_before = (output / SUBMISSION_MANIFEST).read_text()

    with pytest.raises(SubmissionRefused, match="already records a real submission"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    # Not one extra job, and the first campaign's record is untouched.
    assert len(fake.calls) == submitted_first
    assert (output / SUBMISSION_MANIFEST).read_text() == manifest_before


def test_a_prior_partial_submission_also_refuses(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch(fail_at=2)
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    with pytest.raises(SubmissionRefused, match="PARTIAL SUBMISSION"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    after_partial = len(fake.calls)
    recorded = json.loads((output / SUBMISSION_MANIFEST).read_text())
    assert recorded["state"] == "partial"
    assert recorded["slurm_job_ids"]

    with pytest.raises(SubmissionRefused, match="already records a real submission"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert len(fake.calls) == after_partial
    # The partial campaign's job ids are still the ones on disk.
    assert json.loads((output / SUBMISSION_MANIFEST).read_text()) == recorded


def test_the_refusal_names_the_recorded_jobs_so_they_can_be_cancelled(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    recorded = json.loads((output / SUBMISSION_MANIFEST).read_text())
    with pytest.raises(SubmissionRefused) as excinfo:
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    message = str(excinfo.value)
    assert str(len(recorded["slurm_job_ids"])) in message
    assert recorded["slurm_job_ids"][0] in message
    assert "squeue" in message or "sacct" in message
    assert "no resume command" in message


def test_a_dry_run_leaves_no_submission_manifest_so_it_never_blocks_a_launch(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=False)
    assert fake.calls == []
    assert not (output / SUBMISSION_MANIFEST).exists()
    # A real launch into the same, already-rendered output root is fine.
    summary = _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert summary["sbatch_invoked"] is True


# --- Submission journaling -------------------------------------------------


class _JournalWatchingSbatch(_FakeSbatch):
    """Records what the manifest held at the moment of each sbatch call."""

    def __init__(self, manifest_path, fail_at=None):
        super().__init__(fail_at=fail_at)
        self.manifest_path = manifest_path
        self.snapshots: list[dict] = []

    def __call__(self, command, **kwargs):
        self.snapshots.append(
            json.loads(self.manifest_path.read_text())
            if self.manifest_path.is_file()
            else {}
        )
        return super().__call__(command, **kwargs)


def test_the_manifest_exists_before_the_first_sbatch(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    output, results = _pristine(tmp_path)
    fake = _JournalWatchingSbatch(output / SUBMISSION_MANIFEST)
    monkeypatch.setattr(subprocess, "run", fake)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=True)

    first = fake.snapshots[0]
    assert first, "the manifest must exist before the first sbatch"
    assert first["state"] == "submitting"
    assert first["slurm_job_ids"] == []
    assert first["complete"] is False
    assert first["plan_manifest_sha256"]
    assert first["profile_sha256"]
    assert first["script_sha256"]
    assert first["wave_structure"]
    assert first["safety_checks"]


def test_after_job_n_the_manifest_already_holds_jobs_1_to_n(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    output, results = _pristine(tmp_path)
    fake = _JournalWatchingSbatch(output / SUBMISSION_MANIFEST)
    monkeypatch.setattr(subprocess, "run", fake)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=True)

    # Snapshot k was taken just before sbatch k+1, so it must already hold
    # every job up to k.
    for index, snapshot in enumerate(fake.snapshots):
        assert len(snapshot["slurm_job_ids"]) == index, index
        assert snapshot["state"] == "submitting"
    final = json.loads((output / SUBMISSION_MANIFEST).read_text())
    assert final["state"] == "submitted"
    assert final["complete"] is True
    assert len(final["slurm_job_ids"]) == len(fake.calls)


def test_an_interruption_after_n_submissions_leaves_those_n_durable(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """Simulates the process dying mid-launch, not an sbatch rejection."""
    output, results = _pristine(tmp_path)
    killed_after = 3

    class _Interrupting(_FakeSbatch):
        def __call__(self, command, **kwargs):
            if len(self.calls) >= killed_after:
                raise KeyboardInterrupt("simulated launcher death")
            return super().__call__(command, **kwargs)

    fake = _Interrupting()
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(KeyboardInterrupt):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)

    # The launcher never reached its final write, but the journal did.
    recorded = json.loads((output / SUBMISSION_MANIFEST).read_text())
    assert recorded["state"] == "submitting"
    assert len(recorded["slurm_job_ids"]) == killed_after
    assert recorded["slurm_job_ids"] == fake.returned
    assert recorded["complete"] is False

    # And a later launch cannot duplicate them.
    before = len(fake.calls)
    with pytest.raises(SubmissionRefused, match="already records a real submission"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert len(fake.calls) == before


def test_the_manifest_is_never_written_non_atomically(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """Every observed state parses; no temp file survives."""
    output, results = _pristine(tmp_path)
    fake = _JournalWatchingSbatch(output / SUBMISSION_MANIFEST)
    monkeypatch.setattr(subprocess, "run", fake)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert all(isinstance(s, dict) for s in fake.snapshots)
    leftovers = list(output.glob(f".{SUBMISSION_MANIFEST}*"))
    assert leftovers == []


# --- production_v2 path-overlap safety ------------------------------------


def _v2_tree(tmp_path):
    v2 = tmp_path / "frozen_v2" / "results"
    (v2 / "nodes").mkdir(parents=True)
    (v2 / "sentinel.json").write_text('{"frozen": true}')
    return v2


def _snapshot(root):
    return {
        str(p.relative_to(root)): (p.stat().st_mtime_ns, p.read_bytes())
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.mark.parametrize(
    "placement",
    ["results_is_v2", "results_inside_v2", "output_is_v2", "output_inside_v2"],
)
def test_a_writable_path_inside_the_v2_tree_is_refused(
    placement, executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    v2 = _v2_tree(tmp_path)
    before = _snapshot(v2)

    roots = {
        "results_is_v2": (tmp_path / "slurm", v2),
        "results_inside_v2": (tmp_path / "slurm", v2 / "v3_results"),
        "output_is_v2": (v2, tmp_path / "results"),
        "output_inside_v2": (v2 / "v3_slurm", tmp_path / "results"),
    }
    output, results = roots[placement]

    with pytest.raises(SubmissionRefused, match="READ ONLY"):
        _launch(
            executed_ordering_v3,
            v3_profile,
            output,
            results,
            v2_results_root=v2,
            submit=True,
        )
    assert fake.calls == []
    assert _snapshot(v2) == before


def test_an_overlapping_dry_run_is_refused_before_anything_is_rendered(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """A render writes too, so the gate cannot wait for --submit."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    v2 = _v2_tree(tmp_path)
    before = _snapshot(v2)
    with pytest.raises(SubmissionRefused, match="READ ONLY"):
        _launch(
            executed_ordering_v3,
            v3_profile,
            v2 / "slurm",
            tmp_path / "results",
            v2_results_root=v2,
            submit=False,
        )
    assert fake.calls == []
    assert _snapshot(v2) == before
    assert not (v2 / "slurm").exists()


def test_a_report_root_inside_the_v2_tree_is_refused(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    v2 = _v2_tree(tmp_path)
    before = _snapshot(v2)
    with pytest.raises(SubmissionRefused, match="report_root"):
        _launch(
            executed_ordering_v3,
            v3_profile,
            tmp_path / "slurm",
            tmp_path / "results",
            v2_results_root=v2,
            report_root=v2 / "report",
            submit=True,
        )
    assert fake.calls == []
    assert _snapshot(v2) == before


def test_prepare_reuse_itself_refuses_an_overlapping_results_root(tmp_path):
    from presage.ordering.runtime_reuse import RuntimeReuseError, prepare_reuse

    v2 = _v2_tree(tmp_path)
    before = _snapshot(v2)
    with pytest.raises(RuntimeReuseError, match="READ ONLY"):
        prepare_reuse(
            plan_root=tmp_path / "unused_plan",
            results_root=v2 / "inside",
            v2_results_root=v2,
        )
    assert _snapshot(v2) == before


def test_a_v2_root_merely_sharing_a_scratch_parent_is_fine(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """Only CONTAINMENT is refused, not a common ancestor."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    scratch = tmp_path / "scratch"
    v2 = scratch / "production_v2" / "results"
    (v2 / "nodes").mkdir(parents=True)
    before = _snapshot(v2)
    summary = _launch(
        executed_ordering_v3,
        v3_profile,
        scratch / "v3" / "slurm",
        scratch / "v3" / "results",
        v2_results_root=v2,
        submit=True,
    )
    assert summary["sbatch_invoked"] is True
    assert _snapshot(v2) == before


def test_symlinked_overlap_is_still_caught(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """Paths are resolved before comparison."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    v2 = _v2_tree(tmp_path)
    link = tmp_path / "v2_link"
    link.symlink_to(v2, target_is_directory=True)
    with pytest.raises(SubmissionRefused, match="READ ONLY"):
        _launch(
            executed_ordering_v3,
            v3_profile,
            tmp_path / "slurm",
            link / "sneaky_results",
            v2_results_root=v2,
            submit=True,
        )
    assert fake.calls == []


# --- A submitted output root is immutable ----------------------------------
#
# Queued array tasks read their bundle manifests from disk when they start,
# which can be hours after submission. Re-rendering into the same output
# root would change the workload of jobs that are ALREADY in the queue, so
# `render` itself refuses -- not just `launch`.


def _byte_snapshot(root):
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _submitted_output(executed_ordering_v3, v3_profile, tmp_path, fake):
    output, results = _pristine(tmp_path)
    summary = _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert summary["sbatch_invoked"] is True
    assert fake.calls
    return output, results


def test_a_render_over_a_submitted_output_root_is_refused(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _submitted_output(
        executed_ordering_v3, v3_profile, tmp_path, fake
    )
    before = _byte_snapshot(output)
    submitted = len(fake.calls)

    with pytest.raises(SubmissionRefused, match="IMMUTABLE"):
        render(
            plan_root=executed_ordering_v3["plan_root"],
            nodes=executed_ordering_v3["nodes"],
            profile=load_slurm_profile(v3_profile),
            output_root=output,
            results_root=results,
        )
    assert _byte_snapshot(output) == before
    assert len(fake.calls) == submitted


def test_a_no_submit_launch_over_a_submitted_output_root_is_refused(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """`--no-submit` is not a safe way to "just re-render" a live campaign."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _submitted_output(
        executed_ordering_v3, v3_profile, tmp_path, fake
    )
    before = _byte_snapshot(output)
    submitted = len(fake.calls)

    with pytest.raises(SubmissionRefused, match="IMMUTABLE"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=False)
    assert _byte_snapshot(output) == before
    assert len(fake.calls) == submitted


def test_rendering_after_a_dry_run_is_still_allowed(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """A dry run writes no submission manifest, so it freezes nothing."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=False)
    assert fake.calls == []
    render(
        plan_root=executed_ordering_v3["plan_root"],
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(v3_profile),
        output_root=output,
        results_root=results,
    )
    summary = _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert summary["sbatch_invoked"] is True


# --- The exclusive launch claim --------------------------------------------
#
# The submission manifest is the DURABLE guard, but it only exists from
# just before the first sbatch. The claim closes the window before it.


def _claim(output):
    return output / v3_slurm.LAUNCH_CLAIM


def test_only_one_process_can_take_the_launch_claim(
    executed_ordering_v3, v3_profile, tmp_path
):
    output, _results = _pristine(tmp_path)
    first = v3_slurm.acquire_launch_claim(
        output, plan_root=executed_ordering_v3["plan_root"], profile_path=v3_profile
    )
    assert first.is_file()
    payload = json.loads(first.read_text())
    assert payload["state"] == "claimed"
    assert payload["pid"] and payload["hostname"]
    assert payload["plan_manifest_sha256"] and payload["profile_sha256"]

    with pytest.raises(SubmissionRefused, match="already holds the claim"):
        v3_slurm.acquire_launch_claim(
            output,
            plan_root=executed_ordering_v3["plan_root"],
            profile_path=v3_profile,
        )
    assert json.loads(first.read_text()) == payload


def test_a_pre_existing_claim_refuses_the_launch_with_zero_sbatch(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    output.mkdir(parents=True)
    _claim(output).write_text(json.dumps({"hostname": "gpu042", "pid": 4242}))

    with pytest.raises(SubmissionRefused, match="already holds the claim"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert fake.calls == []
    assert not (output / SUBMISSION_MANIFEST).exists()
    # The loser never removes the winner's claim.
    assert json.loads(_claim(output).read_text())["pid"] == 4242


def test_a_normal_launch_leaves_a_manifest_and_no_claim(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert (output / SUBMISSION_MANIFEST).is_file()
    assert not _claim(output).exists()


def test_a_partial_launch_leaves_a_manifest_and_no_claim(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """The durable guard exists, so the transient one has done its job."""
    fake = _FakeSbatch(fail_at=2)
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    with pytest.raises(SubmissionRefused, match="PARTIAL SUBMISSION"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert json.loads((output / SUBMISSION_MANIFEST).read_text())["state"] == "partial"
    assert not _claim(output).exists()


def test_a_validation_failure_before_any_sbatch_releases_the_claim(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """Nothing was submitted and nothing is in flight: do not block forever."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)

    def boom(**_kwargs):
        raise SubmissionRefused("synthetic render refusal")

    monkeypatch.setattr(v3_slurm, "render", boom)
    with pytest.raises(SubmissionRefused, match="synthetic render refusal"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert fake.calls == []
    assert not (output / SUBMISSION_MANIFEST).exists()
    assert not _claim(output).exists()


def test_a_launcher_that_dies_before_journaling_leaves_a_blocking_claim(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """A stale claim is the SAFE outcome: block, never guess."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)

    def die(**_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(v3_slurm, "render", die)
    with pytest.raises(KeyboardInterrupt):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert fake.calls == []
    assert not (output / SUBMISSION_MANIFEST).exists()
    assert _claim(output).is_file()

    # And it blocks the next launch rather than silently re-submitting.
    monkeypatch.undo()
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(SubmissionRefused, match="already holds the claim"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert fake.calls == []
    assert _claim(output).is_file()


def test_a_crash_after_journaling_is_guarded_by_the_manifest(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """Once the manifest is durable it owns the guard; the claim may go."""
    fake = _FakeSbatch(fail_at=1)
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    with pytest.raises(SubmissionRefused, match="PARTIAL SUBMISSION"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert (output / SUBMISSION_MANIFEST).is_file()
    assert not _claim(output).exists()
    submitted = len(fake.calls)
    with pytest.raises(SubmissionRefused, match="already records a real submission"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert len(fake.calls) == submitted


def test_a_dry_run_needs_no_claim_and_leaves_none(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=False)
    assert fake.calls == []
    assert not _claim(output).exists()


def test_a_second_launch_is_refused_by_the_manifest_not_left_a_claim(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """The durable guard is consulted BEFORE the claim is ever created."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert not _claim(output).exists()
    with pytest.raises(SubmissionRefused, match="already records a real submission"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    # No claim was dropped into an output root that is already frozen.
    assert not _claim(output).exists()


def test_the_slurm_render_cli_refuses_over_a_submitted_output_root(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    from presage.ordering.cli import ordering_app

    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _submitted_output(
        executed_ordering_v3, v3_profile, tmp_path, fake
    )
    before = _byte_snapshot(output)

    result = CliRunner().invoke(
        ordering_app,
        [
            "slurm-render",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--profile",
            str(v3_profile),
            "--output",
            str(output),
            "--results-root",
            str(results),
        ],
    )
    assert result.exit_code == 1
    assert "RENDER REFUSED" in result.output
    assert "IMMUTABLE" in result.output
    assert _byte_snapshot(output) == before


# --- The claim is written only after read-only validation ------------------
#
# `acquire_launch_claim` mkdirs the output root and writes a file into it.
# So every gate that could reject that very location -- a protected output
# root, a writable path inside the frozen production_v2 tree, a prior
# submission -- must already have passed, and must have passed by READING
# only. Asserting the final state is not enough: an ordinary caught failure
# releases the claim on the way out, so the test has to prove the claim was
# never taken at all.


class _ClaimSpy:
    """Stands in for `acquire_launch_claim` and records every call."""

    def __init__(self, real=None):
        self.calls: list[Path] = []
        self._real = real

    def __call__(self, output_root, **kwargs):
        self.calls.append(Path(output_root))
        if self._real is None:
            raise AssertionError(
                f"acquire_launch_claim was called on {output_root} although "
                "read-only validation should have refused first"
            )
        return self._real(output_root, **kwargs)


def _tree(root):
    """Every path under `root`, so a transient file cannot hide."""
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.mark.parametrize(
    "placement",
    ["results_is_v2", "results_inside_v2", "output_is_v2", "output_inside_v2"],
)
def test_no_claim_is_written_when_a_writable_path_overlaps_v2(
    placement, executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """The claim would otherwise land INSIDE the frozen v2 tree."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    spy = _ClaimSpy()
    monkeypatch.setattr(v3_slurm, "acquire_launch_claim", spy)

    v2 = _v2_tree(tmp_path)
    before_files = _snapshot(v2)
    before_tree = _tree(v2)
    roots = {
        "results_is_v2": (tmp_path / "slurm", v2),
        "results_inside_v2": (tmp_path / "slurm", v2 / "v3_results"),
        "output_is_v2": (v2, tmp_path / "results"),
        "output_inside_v2": (v2 / "v3_slurm", tmp_path / "results"),
    }
    output, results = roots[placement]

    with pytest.raises(SubmissionRefused, match="READ ONLY"):
        _launch(
            executed_ordering_v3,
            v3_profile,
            output,
            results,
            v2_results_root=v2,
            submit=True,
        )
    assert spy.calls == [], "a claim was taken before the overlap gate"
    assert fake.calls == []
    # Not even transiently: no new path of any kind appeared under v2.
    assert _tree(v2) == before_tree
    assert _snapshot(v2) == before_files
    assert not (v2 / v3_slurm.LAUNCH_CLAIM).exists()


def test_no_claim_is_written_when_the_report_root_overlaps_v2(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """The report root is writable too, and is checked before the claim."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    spy = _ClaimSpy()
    monkeypatch.setattr(v3_slurm, "acquire_launch_claim", spy)

    v2 = _v2_tree(tmp_path)
    before_tree = _tree(v2)
    with pytest.raises(SubmissionRefused, match="READ ONLY"):
        launch(
            plan_root=executed_ordering_v3["plan_root"],
            nodes=executed_ordering_v3["nodes"],
            profile=load_slurm_profile(v3_profile),
            profile_path=v3_profile,
            output_root=tmp_path / "slurm",
            results_root=tmp_path / "results",
            report_root=v2 / "report",
            v2_results_root=v2,
            submit=True,
        )
    assert spy.calls == []
    assert fake.calls == []
    assert _tree(v2) == before_tree


def test_no_claim_is_written_into_an_unsafe_output_root(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    spy = _ClaimSpy()
    monkeypatch.setattr(v3_slurm, "acquire_launch_claim", spy)

    unsafe = tmp_path / "catbot_legacy_data" / "slurm"
    with pytest.raises(SubmissionRefused, match="safe_output_root"):
        _launch(
            executed_ordering_v3, v3_profile, unsafe, tmp_path / "results", submit=True
        )
    assert spy.calls == []
    assert fake.calls == []
    assert not unsafe.exists()


def test_no_claim_is_written_into_an_already_submitted_output_root(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """The durable guard is read-only and runs first."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    submitted = len(fake.calls)

    spy = _ClaimSpy()
    monkeypatch.setattr(v3_slurm, "acquire_launch_claim", spy)
    with pytest.raises(SubmissionRefused, match="already records a real submission"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert spy.calls == []
    assert len(fake.calls) == submitted
    assert not (output / v3_slurm.LAUNCH_CLAIM).exists()


def test_the_claim_is_taken_before_any_reuse_or_render_write(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """Validation first, then the claim, then everything that writes."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)

    order: list[str] = []
    real_acquire = v3_slurm.acquire_launch_claim
    real_render = v3_slurm.render

    def acquire(output_root, **kwargs):
        order.append("claim")
        return real_acquire(output_root, **kwargs)

    def rendering(**kwargs):
        order.append("render")
        return real_render(**kwargs)

    monkeypatch.setattr(v3_slurm, "acquire_launch_claim", acquire)
    monkeypatch.setattr(v3_slurm, "render", rendering)
    _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert order == ["claim", "render"]


# --- An active claim freezes the output root for everyone else -------------


def _held_claim(executed_ordering_v3, v3_profile, tmp_path):
    """A rendered output root with a claim held by 'another launcher'."""
    output, results = _pristine(tmp_path)
    render(
        plan_root=executed_ordering_v3["plan_root"],
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(v3_profile),
        output_root=output,
        results_root=results,
    )
    claim = v3_slurm.acquire_launch_claim(
        output, plan_root=executed_ordering_v3["plan_root"], profile_path=v3_profile
    )
    return output, results, claim


def test_a_standalone_render_under_an_active_claim_is_refused(
    executed_ordering_v3, v3_profile, tmp_path
):
    output, results, _claim = _held_claim(executed_ordering_v3, v3_profile, tmp_path)
    before = _byte_snapshot(output)
    assert not (output / SUBMISSION_MANIFEST).exists()

    with pytest.raises(SubmissionRefused, match="currently holds the claim"):
        render(
            plan_root=executed_ordering_v3["plan_root"],
            nodes=executed_ordering_v3["nodes"],
            profile=load_slurm_profile(v3_profile),
            output_root=output,
            results_root=results,
        )
    assert _byte_snapshot(output) == before


def test_a_dry_launch_cannot_race_a_real_launch_that_holds_the_claim(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results, _claim = _held_claim(executed_ordering_v3, v3_profile, tmp_path)
    before = _byte_snapshot(output)

    with pytest.raises(SubmissionRefused, match="currently holds the claim"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=False)
    assert fake.calls == []
    assert _byte_snapshot(output) == before


def test_the_slurm_render_cli_refuses_under_an_active_claim(
    executed_ordering_v3, v3_profile, tmp_path
):
    from typer.testing import CliRunner

    from presage.ordering.cli import ordering_app

    output, results, _claim = _held_claim(executed_ordering_v3, v3_profile, tmp_path)
    before = _byte_snapshot(output)
    result = CliRunner().invoke(
        ordering_app,
        [
            "slurm-render",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--profile",
            str(v3_profile),
            "--output",
            str(output),
            "--results-root",
            str(results),
        ],
    )
    assert result.exit_code == 1
    assert "RENDER REFUSED" in result.output
    assert "currently holds the claim" in result.output
    assert _byte_snapshot(output) == before


def test_the_claim_holder_may_render_and_a_wrong_token_may_not(
    executed_ordering_v3, v3_profile, tmp_path
):
    """The token is an ownership capability, not a bypass flag."""
    output, results, claim = _held_claim(executed_ordering_v3, v3_profile, tmp_path)
    assert json.loads(claim.read_text())["claim_id"] == claim.claim_id
    assert len(claim.claim_id) == 32

    def attempt(claim_id):
        return render(
            plan_root=executed_ordering_v3["plan_root"],
            nodes=executed_ordering_v3["nodes"],
            profile=load_slurm_profile(v3_profile),
            output_root=output,
            results_root=results,
            claim_id=claim_id,
        )

    for wrong in ("", "0" * 32, claim.claim_id[:-1] + "x"):
        before = _byte_snapshot(output)
        with pytest.raises(SubmissionRefused, match="currently holds the claim"):
            attempt(wrong)
        assert _byte_snapshot(output) == before

    # The owner renders normally.
    summary = attempt(claim.claim_id)
    assert summary["n_nodes_total"] == len(executed_ordering_v3["nodes"])
    assert summary["sbatch_invoked"] is False


def test_the_claim_id_is_unique_per_acquisition(
    executed_ordering_v3, v3_profile, tmp_path
):
    seen = set()
    for index in range(3):
        output = tmp_path / f"claim{index}"
        claim = v3_slurm.acquire_launch_claim(
            output,
            plan_root=executed_ordering_v3["plan_root"],
            profile_path=v3_profile,
        )
        seen.add(claim.claim_id)
    assert len(seen) == 3


def test_a_real_launch_renders_under_its_own_claim(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """The owner's render must see its own claim_id, not None."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)

    seen: dict[str, object] = {}
    real_render = v3_slurm.render

    def watching(**kwargs):
        seen["claim_id"] = kwargs.get("claim_id")
        seen["claim_on_disk"] = json.loads(
            (kwargs["output_root"] / v3_slurm.LAUNCH_CLAIM).read_text()
        )["claim_id"]
        return real_render(**kwargs)

    monkeypatch.setattr(v3_slurm, "render", watching)
    summary = _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert summary["sbatch_invoked"] is True
    assert seen["claim_id"] is not None
    assert seen["claim_id"] == seen["claim_on_disk"]
    assert not (output / v3_slurm.LAUNCH_CLAIM).exists()
    assert (output / SUBMISSION_MANIFEST).is_file()


def test_the_loser_of_a_claim_race_prepares_nothing(
    executed_ordering_v3, v3_profile, tmp_path, monkeypatch
):
    """Two real launchers: the loser must not reuse, render or submit."""
    fake = _FakeSbatch()
    monkeypatch.setattr(subprocess, "run", fake)
    output, results = _pristine(tmp_path)
    winner = v3_slurm.acquire_launch_claim(
        output, plan_root=executed_ordering_v3["plan_root"], profile_path=v3_profile
    )
    before = _byte_snapshot(output)

    def never(**_kwargs):
        raise AssertionError("the loser reached render")

    monkeypatch.setattr(v3_slurm, "render", never)
    with pytest.raises(SubmissionRefused, match="already holds the claim"):
        _launch(executed_ordering_v3, v3_profile, output, results, submit=True)
    assert fake.calls == []
    assert _byte_snapshot(output) == before
    assert json.loads(winner.read_text())["claim_id"] == winner.claim_id
    assert not (output / SUBMISSION_MANIFEST).exists()
