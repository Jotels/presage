"""The terminal execution audit and the v3 execution CLI.

The audit describes; it never repairs. Every test here asserts both halves
of that: what the report says, and that the results tree is untouched.
"""

from __future__ import annotations

import json
import subprocess

import pytest
from typer.testing import CliRunner

from presage.campaign.status import NodeResult, write_node_result
from presage.ordering.cli import ordering_app
from presage.ordering.execution_audit import (
    EXECUTION_REPORT_JSON,
    EXECUTION_REPORT_MD,
    audit_execution,
    render_markdown,
    write_report,
)

runner = CliRunner()


def _snapshot(root):
    return {
        str(p.relative_to(root)): p.stat().st_mtime
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_a_complete_campaign_audits_clean_and_accounts_for_every_node(
    executed_ordering_v3,
):
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"],
        results_root=executed_ordering_v3["results_root"],
    )
    assert report.complete
    assert not report.errors
    consistency = report.payload["execution_plan_consistency"]
    assert consistency["every_node_accounted_for_exactly_once"] is True
    assert consistency["n_nodes"] == len(executed_ordering_v3["nodes"])
    assert consistency["sum_of_buckets"] == consistency["n_nodes"]
    assert consistency["n_duplicated"] == 0
    assert consistency["n_unaccounted"] == 0
    outcomes = report.payload["node_outcomes"]
    assert outcomes["by_state"] == {"success": len(executed_ordering_v3["nodes"])}
    assert report.payload["migration_nebs"]["n_success"] > 0
    assert (
        report.payload["migration_nebs"]["n_success"]
        == report.payload["migration_nebs"]["n_planned"]
    )
    assert report.payload["descriptor_extraction"]["manifest_present"] is True
    assert report.payload["audit"]["repairs_performed"] is False
    assert report.payload["audit"]["retries_performed"] is False


def test_the_audit_changes_nothing_except_the_canonical_descriptor_tables(
    executed_ordering_v3, tmp_path
):
    """The audit ASSEMBLES; it never touches a scientific result.

    Its one write is the deterministic merge of the per-group descriptor
    artifacts into the canonical tables -- the step that exists so Stage-F
    workers never have to share a file. Everything else on disk, every
    node result and every produced structure and every GROUP artifact, is
    byte-for-byte and mtime unchanged.
    """
    import shutil

    from presage.ordering.extract import DESCRIPTORS_DIRNAME, GROUPS_DIRNAME

    results_root = tmp_path / "results"
    shutil.copytree(executed_ordering_v3["results_root"], results_root)
    canonical = {
        f"{DESCRIPTORS_DIRNAME}/descriptors.csv",
        f"{DESCRIPTORS_DIRNAME}/descriptors.parquet",
        f"{DESCRIPTORS_DIRNAME}/extraction_issues.csv",
        f"{DESCRIPTORS_DIRNAME}/extraction_manifest.json",
    }

    def untouchable(root):
        return {k: v for k, v in _snapshot(root).items() if k not in canonical}

    before = untouchable(results_root)
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    write_report(report, tmp_path / "report")
    assert untouchable(results_root) == before

    # In particular: no node result, and no per-group artifact, moved.
    assert all(
        not key.startswith(f"{DESCRIPTORS_DIRNAME}/{GROUPS_DIRNAME}/") or key in before
        for key in untouchable(results_root)
    )
    assert report.payload["audit"]["repairs_performed"] is False


def test_an_incomplete_campaign_is_reported_as_an_error_with_reasons(
    executed_ordering_v3, tmp_path
):
    results_root = tmp_path / "results"
    results_root.mkdir()
    nodes = executed_ordering_v3["nodes"]
    write_node_result(
        results_root,
        NodeResult(
            node_id=nodes[0].node_id,
            hypothesis_key=nodes[0].hypothesis_key,
            stage=nodes[0].stage,
            node_kind=nodes[0].node_kind,
            workflow_kind=nodes[0].workflow_kind,
            state="blocked",
            failure_class="invalid_materialization",
            failure_reason="a synthetic scientific refusal",
        ),
    )
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    assert not report.complete
    codes = {f.code for f in report.errors}
    assert "campaign_incomplete" in codes
    outcomes = report.payload["node_outcomes"]
    assert outcomes["n_blocked"] == 1
    assert outcomes["by_state"]["no_result"] == len(nodes) - 1
    blocked = outcomes["blocked_examples"][0]
    assert blocked["reason"] == "a synthetic scientific refusal"
    # A blocked node is still ACCOUNTED for -- as scheduled work, not as done.
    consistency = report.payload["execution_plan_consistency"]
    assert consistency["every_node_accounted_for_exactly_once"] is True
    assert consistency["counts"]["scheduled"] == len(nodes)


def test_missing_nebs_are_a_warning_naming_the_kinetics_arm(
    executed_ordering_v3, tmp_path
):
    results_root = tmp_path / "results"
    for node in executed_ordering_v3["nodes"]:
        if node.node_kind == "neb":
            continue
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
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    codes = {f.code for f in report.warnings}
    assert "migration_nebs_incomplete" in codes
    assert report.payload["migration_nebs"]["n_success"] == 0
    assert report.payload["migration_nebs"]["mandatory"] is True


def test_the_report_is_written_before_any_exit_decision(executed_ordering_v3, tmp_path):
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"],
        results_root=tmp_path / "nothing_ran",
    )
    assert not report.complete
    paths = write_report(report, tmp_path / "out")
    assert paths["json"].is_file() and paths["markdown"].is_file()
    payload = json.loads(paths["json"].read_text())
    assert payload["audit"]["repairs_performed"] is False
    text = paths["markdown"].read_text()
    assert "repairs nothing" in text.lower()
    assert "Repair and retry" in text


def test_the_markdown_report_survives_a_campaign_with_no_findings(
    executed_ordering_v3,
):
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"],
        results_root=executed_ordering_v3["results_root"],
    )
    text = render_markdown(report)
    assert "No findings" in text
    assert "## Node accounting" in text
    assert "## Migration NEBs (mandatory in v3)" in text


# --- CLI -------------------------------------------------------------------


def test_cli_execution_audit_exits_nonzero_but_still_writes_the_report(
    executed_ordering_v3, tmp_path
):
    result = runner.invoke(
        ordering_app,
        [
            "execution-audit",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--results-root",
            str(tmp_path / "nothing_ran"),
            "--output",
            str(tmp_path / "report"),
        ],
    )
    assert result.exit_code == 1
    assert (tmp_path / "report" / EXECUTION_REPORT_JSON).is_file()
    assert (tmp_path / "report" / EXECUTION_REPORT_MD).is_file()
    assert "repaired nothing" in result.stdout


def test_cli_execution_audit_passes_on_the_completed_campaign(executed_ordering_v3):
    result = runner.invoke(
        ordering_app,
        [
            "execution-audit",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--results-root",
            str(executed_ordering_v3["results_root"]),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "every node accounted for exactly once: True" in result.stdout


def test_cli_status_reports_the_three_dispositions(executed_ordering_v3):
    result = runner.invoke(
        ordering_app,
        [
            "status",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--results-root",
            str(executed_ordering_v3["results_root"]),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "already_complete" in result.stdout
    assert "reused_from_production_v2" in result.stdout
    assert "success" in result.stdout


def test_cli_slurm_render_is_a_dry_run_and_prints_the_counts_that_matter(
    executed_ordering_v3, tmp_path, monkeypatch
):
    from tests.ordering_execution_helpers import slurm_profile_for_v3

    calls: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: calls.append(list(command))
    )
    result = runner.invoke(
        ordering_app,
        [
            "slurm-render",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--profile",
            str(slurm_profile_for_v3(tmp_path)),
            "--output",
            str(tmp_path / "slurm"),
            "--results-root",
            str(tmp_path / "results"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert calls == []
    assert "DRY RUN" in result.stdout
    for line in (
        "reused from v2",
        "already complete",
        "scheduled now",
        "scheduled waves",
        "array jobs",
        "dependency:                afterany",
        "Stage G mandatory:         True",
        "final audit script",
    ):
        assert line in result.stdout


def test_cli_launch_without_submit_never_calls_sbatch(
    executed_ordering_v3, tmp_path, monkeypatch
):
    from tests.ordering_execution_helpers import slurm_profile_for_v3

    calls: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: calls.append(list(command))
    )
    result = runner.invoke(
        ordering_app,
        [
            "launch",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--profile",
            str(slurm_profile_for_v3(tmp_path)),
            "--output",
            str(tmp_path / "slurm"),
            "--results-root",
            str(tmp_path / "results"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert calls == []
    assert "Dry run: nothing was submitted" in result.stdout


def test_cli_run_bundle_dry_run_loads_no_model(executed_ordering_v3, tmp_path):
    from presage.campaign.slurm import load_slurm_profile
    from presage.ordering.slurm import render
    from tests.ordering_execution_helpers import slurm_profile_for_v3

    summary = render(
        plan_root=executed_ordering_v3["plan_root"],
        nodes=executed_ordering_v3["nodes"],
        profile=load_slurm_profile(slurm_profile_for_v3(tmp_path)),
        output_root=tmp_path / "slurm",
        results_root=tmp_path / "results",
    )
    job = summary["jobs"][0]
    result = runner.invoke(
        ordering_app,
        [
            "run-bundle",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--bundle-manifest",
            job["bundle_manifest_path"],
            "--task-index",
            "0",
            "--results-root",
            str(tmp_path / "results"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "Dry run: no model loaded" in result.stdout
    assert not (tmp_path / "results" / "nodes").exists()


def test_cli_extract_descriptors_reports_the_contract_coverage(
    executed_ordering_v3, tmp_path
):
    import shutil

    results_root = tmp_path / "results"
    shutil.copytree(executed_ordering_v3["results_root"], results_root)
    shutil.rmtree(results_root / "descriptors_v3", ignore_errors=True)
    result = runner.invoke(
        ordering_app,
        [
            "extract-descriptors",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--results-root",
            str(results_root),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "105 of 107 declarations implemented" in result.stdout
    assert "no recipe-bridge value was computed" in result.stdout


def test_cli_prepare_reuse_requires_an_explicit_v2_results_root(
    executed_ordering_v3, tmp_path
):
    result = runner.invoke(
        ordering_app,
        [
            "prepare-reuse",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--results-root",
            str(tmp_path / "results"),
        ],
    )
    assert result.exit_code == 1
    assert "--v2-results-root is required" in result.output


def test_cli_prepare_reuse_defaults_its_results_root_to_the_profiles(
    executed_ordering_v3, tmp_path
):
    """Reuse must land in the tree the jobs will actually write to."""
    import yaml

    from tests.ordering_execution_helpers import slurm_profile_for_v3

    shared = tmp_path / "shared_results"
    profile = slurm_profile_for_v3(tmp_path)
    raw = yaml.safe_load(profile.read_text())
    raw["runtime"]["results_root"] = str(shared)
    profile.write_text(yaml.safe_dump(raw, sort_keys=False))

    v2 = tmp_path / "v2_results"
    v2.mkdir()
    result = runner.invoke(
        ordering_app,
        [
            "prepare-reuse",
            "--root",
            str(executed_ordering_v3["plan_root"]),
            "--profile",
            str(profile),
            "--v2-results-root",
            str(v2),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert str(shared) in result.stdout
    assert (shared / "runtime_reuse_manifest.json").is_file()


@pytest.mark.parametrize(
    "command", ["slurm-render", "launch", "status", "execution-audit", "run-bundle"]
)
def test_every_execution_command_refuses_a_root_without_a_plan(command, tmp_path):
    result = runner.invoke(ordering_app, [command, "--root", str(tmp_path)])
    assert result.exit_code == 1
    assert "campaign_manifest.json" in result.output


# --- The terminal audit assembles the canonical descriptor tables ---------


def test_the_audit_assembles_group_artifacts_into_the_canonical_tables(
    executed_ordering_v3, tmp_path
):
    """Stage-F workers leave only group artifacts; the audit merges them."""
    import shutil

    from presage.ordering.extract import (
        DESCRIPTORS_DIRNAME,
        OWNED_BY_GROUP,
        extract_v3_descriptors,
    )

    results_root = tmp_path / "results"
    shutil.copytree(executed_ordering_v3["results_root"], results_root)
    shutil.rmtree(results_root / DESCRIPTORS_DIRNAME, ignore_errors=True)
    # Exactly what the workers do: one group each, no shared-table write.
    for group in sorted(OWNED_BY_GROUP):
        extract_v3_descriptors(
            plan_root=executed_ordering_v3["plan_root"],
            results_root=results_root,
            groups=(group,),
            surface_config=executed_ordering_v3["surface_config"],
            coordination_cutoff_factor=1.2,
            aggregate=False,
        )
    canonical = results_root / DESCRIPTORS_DIRNAME / "descriptors.csv"
    assert not canonical.exists()

    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    extraction = report.payload["descriptor_extraction"]
    assert extraction["aggregated_by_this_audit"] is True
    assert extraction["aggregation_is_assembly_not_repair"] is True
    assert set(extraction["groups_present"]) == set(OWNED_BY_GROUP)
    assert extraction["groups_missing"] == []
    assert extraction["groups_refused"] == {}
    assert canonical.is_file()
    assert extraction["n_rows"] > 0


def test_the_audit_reports_a_descriptor_group_that_never_ran(
    executed_ordering_v3, tmp_path
):
    import shutil

    from presage.ordering.extract import (
        DESCRIPTORS_DIRNAME,
        OWNED_BY_GROUP,
        extract_v3_descriptors,
    )

    results_root = tmp_path / "results"
    shutil.copytree(executed_ordering_v3["results_root"], results_root)
    shutil.rmtree(results_root / DESCRIPTORS_DIRNAME, ignore_errors=True)
    groups = sorted(OWNED_BY_GROUP)
    for group in groups[:-1]:
        extract_v3_descriptors(
            plan_root=executed_ordering_v3["plan_root"],
            results_root=results_root,
            groups=(group,),
            surface_config=executed_ordering_v3["surface_config"],
            coordination_cutoff_factor=1.2,
            aggregate=False,
        )
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    extraction = report.payload["descriptor_extraction"]
    assert extraction["groups_missing"] == [groups[-1]]
    # A missing declared group is a missing mandatory execution output, so
    # the campaign is NOT complete.
    assert "descriptor_groups_missing" in {f.code for f in report.errors}
    assert report.complete is False
    # A missing group is a visible hole, never a silently short table.
    assert groups[-1] not in extraction["groups_present"]


def test_the_audit_still_repairs_nothing_while_assembling(
    executed_ordering_v3, tmp_path
):
    """Assembly touches the descriptor tables and NOTHING else."""
    import shutil

    from presage.ordering.extract import DESCRIPTORS_DIRNAME

    results_root = tmp_path / "results"
    shutil.copytree(executed_ordering_v3["results_root"], results_root)
    nodes_before = _snapshot(results_root / "nodes")
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    assert report.payload["audit"]["repairs_performed"] is False
    assert report.payload["audit"]["retries_performed"] is False
    # Not one node result was rewritten.
    assert _snapshot(results_root / "nodes") == nodes_before
    assert (results_root / DESCRIPTORS_DIRNAME / "descriptors.csv").is_file()


# --- The descriptor product is part of "complete" --------------------------
#
# The seven frozen descriptor groups are MANDATORY execution outputs. A
# campaign whose every node succeeded but whose descriptor product could
# not be assembled has not delivered what it was asked for, and must not
# call itself complete. This is about the group ARTIFACTS: a row whose
# status is `unavailable` or `refused` is a legitimate scientific result
# and never makes the campaign incomplete.


def _all_groups_extracted(executed_ordering_v3, tmp_path):
    """A results tree with one artifact per group and nothing merged yet."""
    import shutil

    from presage.ordering.extract import (
        DESCRIPTORS_DIRNAME,
        OWNED_BY_GROUP,
        extract_v3_descriptors,
    )

    results_root = tmp_path / "results"
    shutil.copytree(executed_ordering_v3["results_root"], results_root)
    shutil.rmtree(results_root / DESCRIPTORS_DIRNAME, ignore_errors=True)
    for group in sorted(OWNED_BY_GROUP):
        extract_v3_descriptors(
            plan_root=executed_ordering_v3["plan_root"],
            results_root=results_root,
            groups=(group,),
            surface_config=executed_ordering_v3["surface_config"],
            coordination_cutoff_factor=1.2,
            aggregate=False,
        )
    return results_root


def _group_directory(results_root, group):
    from presage.ordering.extract import (
        DESCRIPTORS_DIRNAME,
        GROUPS_DIRNAME,
        group_slug,
    )

    return results_root / DESCRIPTORS_DIRNAME / GROUPS_DIRNAME / group_slug(group)


def test_every_node_succeeding_is_not_enough_if_a_group_artifact_is_gone(
    executed_ordering_v3, tmp_path
):
    """All nodes green, one descriptor group deleted: NOT complete."""
    import shutil

    from presage.ordering.extract import OWNED_BY_GROUP

    results_root = _all_groups_extracted(executed_ordering_v3, tmp_path)
    victim = sorted(OWNED_BY_GROUP)[3]
    shutil.rmtree(_group_directory(results_root, victim))

    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    assert report.payload["node_outcomes"]["by_state"] == {
        "success": len(executed_ordering_v3["nodes"])
    }
    assert report.complete is False
    codes = {f.code for f in report.errors}
    assert "descriptor_groups_missing" in codes
    assert victim in report.payload["descriptor_extraction"]["groups_missing"]


def test_a_refused_group_artifact_makes_the_campaign_incomplete(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.extract import OWNED_BY_GROUP

    results_root = _all_groups_extracted(executed_ordering_v3, tmp_path)
    victim = sorted(OWNED_BY_GROUP)[2]
    table = _group_directory(results_root, victim) / "descriptors.csv"
    table.write_text(table.read_text() + "\n")

    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    assert report.complete is False
    assert "descriptor_group_artifact_refused" in {f.code for f in report.errors}
    assert victim in report.payload["descriptor_extraction"]["groups_refused"]


def test_an_aggregation_failure_is_an_error_not_a_footnote(
    executed_ordering_v3, tmp_path, monkeypatch
):
    """If assembly throws, the audit says so and refuses to call it done."""
    from presage.ordering import execution_audit as audit_module

    results_root = _all_groups_extracted(executed_ordering_v3, tmp_path)

    def explode(**_kwargs):
        raise RuntimeError("disk went away mid-merge")

    monkeypatch.setattr(audit_module, "aggregate_group_artifacts", explode)
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    assert report.complete is False
    finding = next(
        f for f in report.errors if f.code == "descriptor_aggregation_failed"
    )
    assert "disk went away mid-merge" in finding.message
    extraction = report.payload["descriptor_extraction"]
    assert extraction["aggregated_by_this_audit"] is False
    assert "RuntimeError" in extraction["aggregation_error"]


def test_no_descriptor_artifacts_at_all_is_an_error(executed_ordering_v3, tmp_path):
    import shutil

    from presage.ordering.extract import DESCRIPTORS_DIRNAME

    results_root = tmp_path / "results"
    shutil.copytree(executed_ordering_v3["results_root"], results_root)
    shutil.rmtree(results_root / DESCRIPTORS_DIRNAME, ignore_errors=True)

    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    assert report.complete is False
    codes = {f.code for f in report.errors}
    assert codes & {"no_descriptor_extraction", "descriptor_groups_missing"}


def test_all_seven_valid_group_artifacts_raise_no_descriptor_error(
    executed_ordering_v3, tmp_path
):
    from presage.ordering.extract import OWNED_BY_GROUP

    results_root = _all_groups_extracted(executed_ordering_v3, tmp_path)
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"], results_root=results_root
    )
    gate = {
        "descriptor_aggregation_failed",
        "no_descriptor_extraction",
        "descriptor_groups_missing",
        "descriptor_group_artifact_refused",
    }
    assert not gate & {f.code for f in report.errors}
    assert set(report.payload["descriptor_extraction"]["groups_present"]) == set(
        OWNED_BY_GROUP
    )


def test_unavailable_and_refused_descriptor_rows_do_not_make_it_incomplete(
    executed_ordering_v3,
):
    """Row-level science statuses are results, not execution failures."""
    report = audit_execution(
        plan_root=executed_ordering_v3["plan_root"],
        results_root=executed_ordering_v3["results_root"],
    )
    extraction = report.payload["descriptor_extraction"]
    assert extraction["n_unavailable"] > 0
    assert report.complete is True
    assert not report.errors
