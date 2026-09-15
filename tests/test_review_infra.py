"""The review/doctor tooling itself.

These tests drive the Python orchestration in `scripts/`, not Make. They
never load UMA, never reach the network, and never write outside a tmp
directory -- including the one test that renders the REAL committed plan,
which exists precisely to prove the review leaves source-controlled
scientific artifacts untouched.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from .campaign_helpers import REPO_ROOT


def _load(name: str, relative: str) -> ModuleType:
    """Import a stdlib-only script from scripts/ without packaging it.

    The scripts deliberately do not live in `src/presage/`: doctor must
    stay runnable before the project environment exists, and neither script
    is shipped to the cluster.
    """
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


review = _load("presage_review_script", "scripts/review.py")
doctor = _load("presage_doctor_script", "scripts/doctor.py")

PLAN_ROOT = REPO_ROOT / "data" / "campaigns" / "production_v1"


def _sha256_tree(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digests[str(path.relative_to(root))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return digests


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@pytest.fixture
def tiny_repo(tmp_path: Path) -> Path:
    """A throwaway git repository with one tracked file."""
    if shutil.which("git") is None:  # pragma: no cover - git is a hard dep
        pytest.skip("git is unavailable")
    root = tmp_path / "repo"
    root.mkdir()
    _git("init", "-q", cwd=root)
    _git("config", "user.email", "review@example.invalid", cwd=root)
    _git("config", "user.name", "Review Test", cwd=root)
    (root / "tracked.txt").write_text("original\n", encoding="utf-8")
    _git("add", "tracked.txt", cwd=root)
    _git("commit", "-qm", "initial", cwd=root)
    return root


# --- The report contract --------------------------------------------------


def test_the_report_carries_the_documented_schema(tmp_path):
    run = review.Review(tmp_path)
    run.environment = {"python_version": "3.11.15", "uv_version": "uv 0.10.10"}
    run.campaign_audit = {"nodes": 996, "dependencies": 1401, "errors": 0}
    run.checks = [
        review.Check(name="ruff check", description="lint", duration_s=1.0),
        review.Check(
            name="tests", description="suite", status=review.SKIPPED, duration_s=0.0
        ),
    ]
    report = run.report()

    for key in (
        "schema_version",
        "generated_at",
        "duration_s",
        "overall_status",
        "environment",
        "campaign_audit",
        "checks",
        "totals",
    ):
        assert key in report, key
    assert report["schema_version"] == review.REPORT_SCHEMA_VERSION
    assert report["overall_status"] == review.PASSED
    assert report["totals"] == {"passed": 1, "failed": 0, "skipped": 1}
    for check in report["checks"]:
        for key in ("name", "status", "duration_s", "command", "description", "reason"):
            assert key in check, key


def test_both_report_files_are_written_even_when_a_check_failed(tmp_path):
    run = review.Review(tmp_path)
    run.checks = [
        review.Check(name="ruff check", description="lint"),
        review.Check(
            name="mypy src",
            description="types",
            status=review.FAILED,
            reason="src/x.py:1: error: boom",
        ),
    ]
    report = run.report()
    assert report["overall_status"] == review.FAILED

    json_path, text_path = run.write_report(report)
    assert json_path.is_file() and text_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["overall_status"] == review.FAILED
    summary = text_path.read_text(encoding="utf-8")
    assert "FAILED" in summary
    assert "mypy src" in summary
    # The concise failure reason belongs in the pasteable summary.
    assert "error: boom" in summary


def test_a_failing_command_is_recorded_with_a_reason_and_a_log(tmp_path, capsys):
    """A failed check keeps its full output on disk and surfaces one line."""
    run = review.Review(tmp_path)
    run.prepare()
    run._total = 1
    result = run.command_check(
        name="deliberate failure",
        description="a command that exits nonzero",
        argv=[
            sys.executable,
            "-c",
            "import sys; print('src/x.py:1: error: boom'); sys.exit(3)",
        ],
        log_name="deliberate-failure",
    )
    assert result.ok is False
    check = run.checks[-1]
    assert check.status == review.FAILED
    assert "error: boom" in (check.reason or "")

    log_path = tmp_path / str(check.log)
    assert log_path.is_file()
    assert "error: boom" in log_path.read_text(encoding="utf-8")
    # Progress stays compact: the log is on disk, not dumped to stdout.
    assert "FAIL" in capsys.readouterr().out


def test_main_still_writes_a_report_when_the_orchestrator_itself_crashes(
    tmp_path, monkeypatch, capsys
):
    """A report is owed even when review breaks in an unplanned way."""

    def explode(self):  # noqa: ANN001, ANN202 - test double
        raise RuntimeError("orchestrator exploded")

    monkeypatch.setattr(review, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(review.Review, "run", explode)

    exit_code = review.main([])
    assert exit_code != 0

    payload = json.loads((tmp_path / ".review" / "review.json").read_text())
    assert payload["overall_status"] == review.FAILED
    reasons = [c["reason"] for c in payload["checks"]]
    assert any("orchestrator exploded" in (r or "") for r in reasons)
    assert (tmp_path / ".review" / "review.txt").is_file()
    assert (tmp_path / ".review" / "logs" / "orchestrator.log").is_file()
    capsys.readouterr()


def test_a_skipped_check_never_fails_the_run():
    checks = [
        review.Check(name="a", description=""),
        review.Check(name="b", description="", status=review.SKIPPED, required=False),
    ]
    assert review.overall_status(checks) == review.PASSED
    checks.append(review.Check(name="c", description="", status=review.FAILED))
    assert review.overall_status(checks) == review.FAILED


def test_a_concise_reason_is_extracted_from_a_long_log():
    pytest_log = "\n".join(
        ["." * 70, "some noise", "FAILED tests/test_x.py::test_y - AssertionError"]
    )
    assert review.concise_reason(pytest_log).startswith("FAILED tests/test_x.py")
    mypy_log = "note: irrelevant\nsrc/presage/x.py:3: error: bad type\nfinished"
    assert "error: bad type" in review.concise_reason(mypy_log)
    assert review.concise_reason("", "fallback text") == "fallback text"


# --- UMA/credential containment -------------------------------------------


def test_the_test_command_explicitly_deselects_uma_integration():
    argv = review.pytest_argv()
    assert argv[0] == "pytest"
    assert "-m" in argv
    assert argv[argv.index("-m") + 1] == "not uma_integration"


def test_the_subprocess_environment_cannot_reach_the_gated_model():
    env = review.hardened_env(
        {
            "HF_TOKEN": "secret",
            "HUGGING_FACE_HUB_TOKEN": "secret",
            "WANDB_API_KEY": "secret",
            "PRESAGE_RUN_UMA_INTEGRATION": "1",
            "PATH": "/usr/bin",
        }
    )
    assert env["PRESAGE_RUN_UMA_INTEGRATION"] == "0"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["WANDB_MODE"] == "disabled"
    for removed in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WANDB_API_KEY"):
        assert removed not in env
    assert env["PATH"] == "/usr/bin"


# --- Git hygiene guard ----------------------------------------------------


def test_the_tracked_path_guard_catches_runtime_and_credential_paths():
    offenders = dict(
        review.forbidden_tracked_paths(
            [
                "runtime/production_v1/results/nodes/x/node_result.json",
                "wandb/run-20260101_000000-abc/files/output.log",
                "slurm_logs/w00_A_omat_%A.out",
                "configs/slurm.local.yaml",
                ".env",
                "secrets.yaml",
                "deploy/id_rsa.pem",
                "data/campaigns/production_v1/slurm/wave00_a.sbatch",
                "data/campaigns/production_v1/benchmark/benchmark_plan.json",
                "data/uma/models--facebook--UMA/config.json",
                "src/presage/campaign/runner.py",
                "tests/test_campaign_slurm.py",
                "docs/slurm_runbook.md",
                "configs/slurm.example.yaml",
            ]
        )
    )
    assert "runtime/production_v1/results/nodes/x/node_result.json" in offenders
    assert "configs/slurm.local.yaml" in offenders
    assert ".env" in offenders
    assert "data/uma/models--facebook--UMA/config.json" in offenders
    # The EXAMPLE profile, the runbook and ordinary source are not secrets.
    assert "configs/slurm.example.yaml" not in offenders
    assert "src/presage/campaign/runner.py" not in offenders
    assert "docs/slurm_runbook.md" not in offenders
    assert "tests/test_campaign_slurm.py" not in offenders


def test_intentional_placeholders_are_not_flagged():
    """`data/raw/.gitkeep` is explicitly un-ignored by .gitignore: it is a
    tracked path inside an otherwise-ignored tree BY DESIGN."""
    assert review.forbidden_tracked_paths(["data/raw/.gitkeep"]) == []
    assert review.forbidden_tracked_paths(["data/raw/leaked_result.json"]) != []


def test_this_repository_tracks_no_forbidden_path():
    """The guard, applied to the real checkout."""
    listed = subprocess.run(
        ["git", "ls-files"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert listed
    assert review.forbidden_tracked_paths(listed) == []


# --- Mutation guard -------------------------------------------------------


def test_mutation_detection_sees_a_modified_tracked_file(tiny_repo):
    before = review.tracked_tree_fingerprint(tiny_repo)
    assert before is not None
    assert review.tracked_tree_fingerprint(tiny_repo) == before

    (tiny_repo / "tracked.txt").write_text("changed\n", encoding="utf-8")
    assert review.tracked_tree_fingerprint(tiny_repo) != before


def test_mutation_detection_ignores_untracked_output(tiny_repo):
    """`.review/` itself is untracked: creating it must not look like a
    mutation, while a further edit to an ALREADY dirty tracked file must."""
    (tiny_repo / "tracked.txt").write_text("developer edit\n", encoding="utf-8")
    dirty = review.tracked_tree_fingerprint(tiny_repo)

    (tiny_repo / ".review").mkdir()
    (tiny_repo / ".review" / "review.json").write_text("{}", encoding="utf-8")
    assert review.tracked_tree_fingerprint(tiny_repo) == dirty

    (tiny_repo / "tracked.txt").write_text("edited again\n", encoding="utf-8")
    assert review.tracked_tree_fingerprint(tiny_repo) != dirty


def test_mutation_detection_degrades_to_none_outside_a_repository(tmp_path):
    assert review.tracked_tree_fingerprint(tmp_path) is None


def test_a_missing_fingerprint_skips_rather_than_fails(tmp_path):
    run = review.Review(tmp_path)
    run.prepare()
    run._total = 1
    run.check_mutation(None)
    check = run.checks[-1]
    assert check.status == review.SKIPPED
    assert check.required is False
    assert review.overall_status(run.checks) == review.PASSED


# --- Temporary-only campaign/Slurm smokes ---------------------------------


def test_the_ci_slurm_profile_is_synthetic_temporary_and_complete(tmp_path):
    from presage.campaign.slurm import load_slurm_profile

    destination = tmp_path / "slurm_ci_profile.yaml"
    written = review.slurm_ci_profile(
        REPO_ROOT / "configs" / "slurm.example.yaml", destination
    )
    assert written == destination
    assert destination.is_file()

    profile = load_slurm_profile(destination)
    assert profile.missing_required_fields() == []
    assert profile.cluster.partition == "ci"
    assert profile.cluster.account == ""


def test_the_ci_slurm_profile_never_reads_or_writes_a_real_local_profile(tmp_path):
    """`configs/slurm.local.yaml` is intentionally gitignored and is
    EXPECTED to exist on a correctly configured cluster checkout -- in
    particular the Remote-SSH/HPC workflow this PR supports. The review
    workflow must not care whether it exists, and must never read or
    modify it: only the synthetic, temporary CI profile is ever built.

    Everything here runs against a TEMPORARY, fake "repo" layout rather
    than the real `configs/` directory, so this test can never touch (or
    even risk touching) a developer's real local cluster profile.
    """
    import shutil

    import yaml

    from presage.campaign.slurm import load_slurm_profile

    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "configs").mkdir(parents=True)
    shutil.copy(
        REPO_ROOT / "configs" / "slurm.example.yaml",
        fake_repo / "configs" / "slurm.example.yaml",
    )
    # A schema-complete "real" local profile -- the example schema with the
    # required cluster fields filled in, exactly what a configured cluster
    # checkout actually has.
    local_payload = yaml.safe_load(
        (fake_repo / "configs" / "slurm.example.yaml").read_text(encoding="utf-8")
    )
    local_payload["profile_name"] = "a-real-cluster-profile"
    local_payload["cluster"]["partition"] = "a-real-partition"
    local_payload["cluster"]["account"] = "a-real-account"
    local_profile = fake_repo / "configs" / "slurm.local.yaml"
    local_profile.write_text(
        yaml.safe_dump(local_payload, sort_keys=False), encoding="utf-8"
    )
    before_bytes = local_profile.read_bytes()
    before_mtime = local_profile.stat().st_mtime_ns

    destination = tmp_path / "slurm_ci_profile.yaml"
    review.slurm_ci_profile(fake_repo / "configs" / "slurm.example.yaml", destination)

    # The synthetic profile is exactly what review actually uses.
    synthetic = load_slurm_profile(destination)
    assert synthetic.cluster.partition == "ci"
    assert synthetic.cluster.account == ""

    # The local profile was never read into the synthetic one, and its
    # bytes/mtime on disk are byte-for-byte and timestamp-for-timestamp
    # unchanged: it was neither used nor touched.
    assert local_profile.read_bytes() == before_bytes
    assert local_profile.stat().st_mtime_ns == before_mtime
    local = load_slurm_profile(local_profile)
    assert local.cluster.partition == "a-real-partition"
    assert local.cluster.account == "a-real-account"


@pytest.mark.skipif(
    not (PLAN_ROOT / "campaign_manifest.json").is_file(),
    reason="no committed production campaign plan on disk",
)
def test_a_render_smoke_writes_only_into_temp_and_validates(tmp_path):
    """The committed plan is READ; every byte written goes to tmp_path."""
    from presage.campaign import store
    from presage.campaign.slurm import load_slurm_profile, render_campaign

    before = _sha256_tree(PLAN_ROOT)

    profile = load_slurm_profile(
        review.slurm_ci_profile(
            REPO_ROOT / "configs" / "slurm.example.yaml", tmp_path / "profile.yaml"
        )
    )
    output = tmp_path / "slurm"
    render_campaign(
        nodes=store.read_nodes(PLAN_ROOT),
        profile=profile,
        campaign_root=PLAN_ROOT,
        output_root=output,
    )

    assert review.validate_render_output(output) == []
    assert _sha256_tree(PLAN_ROOT) == before, "the committed plan was modified"


def test_render_validation_rejects_a_stage_g_dependency(tmp_path):
    """The invariant that matters: skipping optional Stage G must not break
    the mandatory A-F chain."""
    output = tmp_path / "slurm"
    output.mkdir()
    (output / "render_summary.json").write_text(
        json.dumps({"sbatch_invoked": False, "missing_profile_fields": []}),
        encoding="utf-8",
    )
    (output / "wave00_a_omat.sbatch").write_text(
        "#!/bin/bash\n#SBATCH --array=0-1\nset -euo pipefail\necho hello\n",
        encoding="utf-8",
    )
    (output / "submission_plan.txt").write_text(
        "W00_0=$(sbatch --parsable wave00_a_omat.sbatch)\n"
        "W01_0=$(sbatch --parsable --dependency=afterok:${G00_0} x.sbatch)\n"
        "\nStage G -- optional dry-Volmer NEB follow-up\n"
        "G00_0=$(sbatch --parsable neb.sbatch)\n",
        encoding="utf-8",
    )
    problems = review.validate_render_output(output)
    assert any("depends on Stage-G job G00_0" in problem for problem in problems)


def test_plan_comparison_ignores_timestamps_but_not_science(tmp_path):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    for root in (reference, candidate):
        root.mkdir()
        for name in review.PLAN_FILES:
            (root / name).write_text("same\n", encoding="utf-8")
    (reference / "campaign_manifest.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-01-01T00:00:00+00:00",
                "package_versions": {"python": "3.11.15"},
                "n_nodes": 996,
            }
        ),
        encoding="utf-8",
    )
    (candidate / "campaign_manifest.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-09-15T12:00:00+00:00",
                "package_versions": {"python": "3.11.99"},
                "n_nodes": 996,
            }
        ),
        encoding="utf-8",
    )
    assert review.compare_plan_trees(reference, candidate) == []

    # A scientific difference is never normalized away.
    (candidate / "workflow_nodes.csv").write_text("different\n", encoding="utf-8")
    problems = review.compare_plan_trees(reference, candidate)
    assert any("workflow_nodes.csv" in problem for problem in problems)


def test_the_expected_campaign_invariants_are_pinned():
    assert review.EXPECTED_NODES == 996
    assert review.EXPECTED_DEPENDENCIES == 1401
    assert review.EXPECTED_AUDIT_ERRORS == 0


def test_audit_counts_are_parsed_from_the_real_cli_wording():
    counts = review._parse_audit_counts(
        "PRESAGE campaign plan audit\n"
        "nodes checked:         996\n"
        "dependencies checked:  1401\n"
        "static specs checked:  242\n"
        "errors:                0\n"
        "warnings:              0\n"
    )
    assert counts["nodes"] == 996
    assert counts["dependencies"] == 1401
    assert counts["errors"] == 0


# --- doctor ---------------------------------------------------------------


def test_doctor_treats_missing_slurm_and_gpu_as_informational():
    for name in ("sbatch (Slurm)", "nvidia-smi (GPU)"):
        check = doctor.check_optional_tool(name, None, "not needed here")
        assert check.status == doctor.INFO
        assert check.failed is False
    found = doctor.check_optional_tool("sbatch (Slurm)", "/usr/bin/sbatch", "x")
    assert found.status == doctor.INFO


def test_doctor_rejects_a_wrong_python_minor_version():
    ok = doctor.check_python_version((3, 11, 15), source="project")
    assert ok.status == doctor.OK
    for wrong in ((3, 12, 1), (3, 10, 14), (2, 7, 18)):
        check = doctor.check_python_version(wrong, source="project")
        assert check.status == doctor.FAIL
        assert check.failed is True
        assert check.hint
    missing = doctor.check_python_version(None, source="project")
    assert missing.status == doctor.FAIL


def test_doctor_reports_a_missing_required_tool_without_a_traceback():
    check = doctor.check_required_tool("uv", None, doctor.UV_INSTALL_HINT)
    assert check.status == doctor.FAIL
    assert "install" in (check.hint or "").lower()


def test_doctor_finds_this_repository_root_by_content():
    found = doctor.find_repo_root(REPO_ROOT / "src" / "presage")
    assert found == REPO_ROOT


def test_doctor_reports_an_unwritable_review_directory(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory\n", encoding="utf-8")
    check = doctor.check_writable_dir(blocked / ".review")
    assert check.status == doctor.FAIL


def test_doctor_runs_end_to_end_on_this_checkout():
    report = doctor.run_doctor(REPO_ROOT)
    names = {check.name for check in report.checks}
    assert {"repository root", "git", "uv", "python 3.11", "platform"} <= names
    rendered = doctor.render(report)
    assert "PRESAGE doctor" in rendered
    # Whatever this machine looks like, missing Slurm/GPU never fails it.
    slurm = next(c for c in report.checks if c.name.startswith("sbatch"))
    assert slurm.failed is False


# --- CI workflow: the .review/ artifact upload ------------------------------


def test_the_ci_workflow_uploads_review_as_a_hidden_directory_artifact():
    """`.review/` is a dotdir, and `actions/upload-artifact@v4` excludes
    hidden paths unless told otherwise -- without `include-hidden-files:
    true`, the upload step silently finds nothing to upload even though
    `make review` always writes its report there. This is a plain text
    assertion against the committed YAML on purpose: parsing full GitHub
    Actions semantics is not worth a new dependency for one upload step.
    """
    workflow = (REPO_ROOT / ".github" / "workflows" / "review.yml").read_text(
        encoding="utf-8"
    )
    assert "actions/upload-artifact@v4" in workflow
    upload_step = workflow[workflow.index("actions/upload-artifact@v4") :]
    # Scope the assertions to THIS step, not any later one in the file.
    with_block = upload_step[: upload_step.find("\n\n")]
    assert "path: .review/" in with_block
    assert "include-hidden-files: true" in with_block
