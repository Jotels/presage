"""The label-blind v1 coverage audit.

Everything here runs on synthetic tables written into `tmp_path`: no real
ensemble, no model, no GPU, and the frozen production_v1 tree is never
touched.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from presage.ensemble.coverage import (
    LabelLeakageError,
    TrackedOutputError,
    _assert_label_blind,
    assert_report_root_is_runtime,
    build_coverage_report,
    write_coverage_report,
)

from .coverage_helpers import (
    BLOCKED_MATERIALIZE,
    MISSING_MARKER_STRUCTURE,
    NO_DESCRIPTOR,
    NON_SUCCESS_STRUCTURE_STATES,
    write_synthetic_case,
)


def _build(case):
    return build_coverage_report(
        bulk_root=case["bulk_root"],
        surface_root=case["surface_root"],
        campaign_root=case["campaign_root"],
        results_root=case["results_root"],
        descriptor_table=case["descriptor_table"],
    )


def _report(base, **kwargs):
    case = write_synthetic_case(base, **kwargs)
    return case, _build(case)


def test_source_success_and_descriptor_counts_are_three_different_numbers(tmp_path):
    case, report = _report(tmp_path)
    surface = report.totals["surface"]

    # Source > production-successful > descriptor-covered, strictly.
    assert surface["n_source_hypotheses"] == case["n_surface_source"]
    assert surface["n_production_success"] == (
        case["n_surface_source"] - len(NON_SUCCESS_STRUCTURE_STATES)
    )
    assert surface["n_descriptor_covered"] == (
        surface["n_production_success"] - len(NO_DESCRIPTOR)
    )
    assert (
        surface["n_source_hypotheses"]
        > surface["n_production_success"]
        > surface["n_descriptor_covered"]
    )

    bulk = report.totals["bulk"]
    assert bulk["n_source_hypotheses"] == case["n_bulk_source"]
    assert bulk["n_production_success"] == case["n_bulk_source"]


def test_hypothesis_states_partition_the_source_denominator(tmp_path):
    _, report = _report(tmp_path)
    for scope in ("bulk", "surface"):
        totals = report.totals[scope]
        assert sum(totals["by_state"].values()) == totals["n_source_hypotheses"]

    for row in report.strata:
        accounted = (
            row.n_production_success
            + row.n_blocked
            + row.n_failed
            + row.n_not_converged
            + row.n_waiting
            + row.n_missing
            + row.n_no_production_node
        )
        assert accounted == row.n_source, row.stratum


def test_blocked_waiting_not_converged_and_success_are_counted_separately(tmp_path):
    _, report = _report(tmp_path)
    nodes = report.totals["nodes"]

    assert nodes["n_blocked"] == 1
    assert nodes["n_waiting"] == 1
    assert nodes["n_not_converged"] == 2  # one interface relax + one NEB
    assert nodes["n_missing"] == 1
    assert nodes["by_state"]["success"] == (
        nodes["n_planned"]
        - nodes["n_blocked"]
        - nodes["n_waiting"]
        - nodes["n_not_converged"]
        - nodes["n_missing"]
    )

    by_state = {}
    for branch in report.branches:
        by_state.setdefault(branch.state, []).append(branch)
    assert set(by_state) == {"blocked", "waiting", "not_converged", "missing"}
    assert by_state["blocked"][0].failure_class == "invalid_materialization"
    assert by_state["waiting"][0].failure_class == "missing_upstream"

    # A blocked materialization dominates its own waiting relaxation, so the
    # hypothesis is reported by its root cause rather than its symptom.
    blocked = [h for h in report.hypotheses if h.structure_id in BLOCKED_MATERIALIZE]
    assert [h.state for h in blocked] == ["blocked"]

    missing = [
        h for h in report.hypotheses if h.structure_id == MISSING_MARKER_STRUCTURE
    ]
    assert [h.state for h in missing] == ["missing"]


def test_neb_converged_and_not_converged_stay_distinct(tmp_path):
    _, report = _report(tmp_path)
    neb = report.totals["neb"]
    assert neb["n_total"] == 2
    assert neb["n_converged"] == 1
    assert neb["n_not_converged"] == 1
    assert neb["n_converged"] + neb["n_not_converged"] == neb["n_total"]
    assert {n.converged for n in report.neb} == {True, False}


def test_volmer_pairs_are_counted_as_pairs_not_endpoints(tmp_path):
    _, report = _report(tmp_path)
    dry = report.totals["volmer_pairs"]["dry"]
    solvated = report.totals["volmer_pairs"]["solvated"]

    assert dry == {"n_pairs": 1, "n_complete": 1}
    # The solvated pair has one non-converged endpoint, so it is NOT complete.
    assert solvated == {"n_pairs": 1, "n_complete": 0}


def test_matrices_are_deterministic_and_carry_both_layers(tmp_path):
    _, first = _report(tmp_path / "a")
    _, second = _report(tmp_path / "b")

    assert first.matrices == second.matrices
    assert json.dumps(first.matrices, sort_keys=True) == json.dumps(
        second.matrices, sort_keys=True
    )
    for name in (
        "bulk_composition_by_family",
        "surface_composition_by_family",
        "surface_composition_by_facet",
    ):
        layers = first.matrices[name]
        assert set(layers) == {"source", "production_success"}
        source_total = sum(sum(row.values()) for row in layers["source"].values())
        success_total = sum(
            sum(row.values()) for row in layers["production_success"].values()
        )
        assert success_total <= source_total
    assert (
        first.matrices["surface_composition_by_facet"]["source"]["0.25"]["fcc(111)"] > 0
    )


def test_report_is_byte_stable_across_runs(tmp_path):
    # The SAME inputs, audited twice: every artifact must come back
    # byte-identical, so two reviewers can diff two reports and see only
    # the science that changed.
    case = write_synthetic_case(tmp_path / "case")
    first = _build(case)
    second = _build(case)

    first_dir = tmp_path / "out_a"
    second_dir = tmp_path / "out_b"
    first_files = write_coverage_report(first, first_dir)
    second_files = write_coverage_report(second, second_dir)

    assert [p.name for p in first_files] == [p.name for p in second_files]
    for left, right in zip(first_files, second_files, strict=True):
        assert left.read_bytes() == right.read_bytes(), left.name


def test_outcome_columns_are_never_loaded(tmp_path):
    _, plain = _report(tmp_path / "plain")
    _, contaminated = _report(tmp_path / "labelled", with_outcome_columns=True)

    assert contaminated.totals == plain.totals
    assert contaminated.strata == plain.strata
    assert contaminated.matrices == plain.matrices
    assert contaminated.hypotheses == plain.hypotheses

    columns = pd.read_csv(
        tmp_path / "labelled" / "ensembles" / "surface" / "surface_structures.csv",
        nrows=0,
    ).columns
    assert "eta_100" in columns  # the decoy really is there


def test_projections_refuse_outcome_columns():
    with pytest.raises(LabelLeakageError):
        _assert_label_blind(("structure_id", "eta_100"), "test table")
    with pytest.raises(LabelLeakageError):
        _assert_label_blind(("structure_id", "activity"), "test table")
    # Honest structural columns that merely contain a forbidden substring
    # are not tripped.
    _assert_label_blind(("facet_label", "target_x_Mo", "nominal_x_Mo"), "test table")


def test_report_refuses_to_write_into_the_frozen_tracked_tree(tmp_path):
    repo = tmp_path / "repo"
    (repo / "data" / "campaigns" / "production_v1").mkdir(parents=True)
    with pytest.raises(TrackedOutputError):
        assert_report_root_is_runtime(
            repo / "data" / "campaigns" / "production_v1" / "reports", repo_root=repo
        )
    # A runtime directory is fine.
    assert_report_root_is_runtime(repo / "runtime" / "reports", repo_root=repo)


def test_written_artifacts_cover_json_csv_and_markdown(tmp_path):
    _, report = _report(tmp_path)
    written = write_coverage_report(report, tmp_path / "out")
    names = {path.name for path in written}

    assert "coverage_report.json" in names
    assert "coverage_summary.md" in names
    assert {
        "coverage_strata.csv",
        "coverage_hypotheses.csv",
        "coverage_branches.csv",
        "coverage_reaction_pairs.csv",
        "coverage_neb.csv",
    } <= names
    assert any(name.startswith("coverage_matrix_") for name in names)

    payload = json.loads((tmp_path / "out" / "coverage_report.json").read_text())
    assert payload["inputs"]["experiment_table_read"] is False
    assert payload["inputs"]["her_performance_labels_used"] is False

    markdown = (tmp_path / "out" / "coverage_summary.md").read_text()
    assert "source hypotheses" in markdown
    assert "production-successful" in markdown
    assert "descriptor-covered" in markdown
