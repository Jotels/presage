"""The deterministic, label-blind v2 expansion planner.

Runs entirely on synthetic tables in `tmp_path`. The planner is a pure
function of the frozen inputs plus a reviewed target policy, so these
tests pin the arithmetic, the scientific invariants, and the honesty of
its generator-capability claims.
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pandas as pd
import pytest

from presage.ensemble.v2_plan import (
    GENERATOR_CAPABILITIES,
    EnsembleV2PlanConfig,
    build_v2_plan,
    load_v2_plan_config,
    write_v2_plan,
)

from .coverage_helpers import (
    V2_PLAN_CONFIG_PATH,
    plan_policy,
    synthetic_bulk_config,
    synthetic_surface_config,
    write_synthetic_case,
)
from .test_ensemble_coverage import _build


def _plan(base, *, policy=None, **kwargs):
    case = write_synthetic_case(base, **kwargs)
    coverage = _build(case)
    return case, build_v2_plan(
        coverage=coverage,
        policy=policy or plan_policy(),
        bulk_config=synthetic_bulk_config(base),
        surface_config=synthetic_surface_config(base),
        policy_path=V2_PLAN_CONFIG_PATH,
    )


def _by_stratum(plan):
    return {row.stratum: row for row in plan.strata}


def test_deficit_is_exactly_target_minus_usable(tmp_path):
    _, plan = _plan(tmp_path)
    assert plan.strata
    for row in plan.strata:
        assert row.deficit == max(0, row.v2_target - row.n_usable), row.stratum
        assert row.surplus == max(0, row.n_usable - row.v2_target), row.stratum
        assert row.projected_v2 == max(row.v2_target, row.n_usable), row.stratum
        # Usable never exceeds source, and descriptor coverage never
        # exceeds usable.
        assert row.n_usable <= row.n_source
        assert row.n_descriptor_covered <= row.n_usable


def test_sqs_targets_come_from_the_policy_not_from_v1(tmp_path):
    _, plan = _plan(tmp_path)
    rows = _by_stratum(plan)
    target = plan_policy().targets.bulk_sqs.realizations_per_composition

    # Two realizations exist at fcc x=0.25; the policy asks for six.
    fcc_025 = rows["sqs/fcc/x0.2500"]
    assert (fcc_025.n_source, fcc_025.n_usable) == (2, 2)
    assert fcc_025.v2_target == target
    assert fcc_025.deficit == target - 2

    # A supported composition with no v1 realization at all still gets a
    # target and a full deficit rather than being dropped.
    fcc_050 = rows["sqs/bcc/x0.5000"]
    assert fcc_050.n_source == 0
    assert fcc_050.deficit == target


def test_x_mo_one_is_never_a_deposited_film_candidate(tmp_path):
    _, plan = _plan(tmp_path)

    pure_mo = [row for row in plan.strata if row.x_Mo == 1.0]
    assert pure_mo, "the synthetic case must contain a pure-Mo stratum"
    for row in pure_mo:
        assert row.deposited_film_candidate is False, row.stratum
        assert row.reference_only is True, row.stratum

    assert all(
        not (row.deposited_film_candidate and row.reference_only) for row in plan.strata
    )
    totals = plan.projected_totals
    assert totals["reference_only_projected_v2"] > 0
    assert (
        totals["deposited_film_candidate_projected_v2"]
        + totals["reference_only_projected_v2"]
        == totals["structural_hypotheses"]["v2_projected"]
    )

    # A pure composition has no substitutional freedom, so its clean-slab
    # target stays at one layout, not four.
    pure = _by_stratum(plan)["clean/bcc(110)/x1.0000"]
    assert pure.v2_target == 1


def test_config_rejects_pure_mo_as_a_deposited_film_candidate():
    raw = json.loads(
        json.dumps(load_v2_plan_config(V2_PLAN_CONFIG_PATH).model_dump(mode="json"))
    )
    raw["composition"]["deposited_film_x_Mo"].append(1.00)
    with pytest.raises(ValueError, match="both a deposited-film candidate"):
        EnsembleV2PlanConfig.model_validate(raw)

    # Even with the reference list emptied, pure Mo is refused outright.
    raw["composition"]["reference_only_x_Mo"] = []
    with pytest.raises(ValueError, match="pure Mo"):
        EnsembleV2PlanConfig.model_validate(raw)


def test_ordered_phases_are_not_multiplied_into_fake_independence(tmp_path):
    _, plan = _plan(tmp_path)
    rows = _by_stratum(plan)

    for phase in ("Ni4Mo", "Ni3Mo"):
        row = rows[f"ordered/{phase}"]
        assert row.n_source == 1
        assert row.v2_target == 1
        assert row.deficit == 0
        assert row.projected_v2 == 1

    # NiMo has no recoverable coordinates, so it is planned as zero rather
    # than invented.
    nimo = rows["ordered/NiMo"]
    assert nimo.n_source == 0
    assert nimo.v2_target == 0
    assert nimo.deficit == 0
    assert "refuses to invent" in nimo.notes

    ordered_totals = plan.projected_totals["by_category"]["ordered"]
    assert ordered_totals["projected_v2"] == 2


def test_impossible_segregation_states_are_not_required_successes(tmp_path):
    _, plan = _plan(tmp_path)
    rows = _by_stratum(plan)

    blocked = rows["segregation/fcc(111)/x0.2500/mo_rich_top"]
    assert blocked.n_source == 1
    assert blocked.n_usable == 0
    assert blocked.v2_target == 0
    assert blocked.deficit == 0
    assert "BLOCKED" in blocked.notes

    possible = rows["segregation/fcc(111)/x0.2500/ni_rich_top"]
    assert possible.n_usable == 1
    assert possible.v2_target == (
        plan_policy().targets.segregation.parent_layouts_per_stratum
    )
    assert possible.deficit == possible.v2_target - 1


def test_capability_claims_are_honest_about_missing_generators(tmp_path):
    _, plan = _plan(tmp_path)

    unsupported = {
        c.capability_id for c in GENERATOR_CAPABILITIES if not c.supported_now
    }
    assert {
        "bulk_distortion_parent_replicates",
        "surface_segregation_parent_layouts",
        "surface_stepped_layouts",
        "surface_site_class_representatives",
        "surface_explicit_water_seeds",
        "surface_volmer_pairs_per_parent",
    } <= unsupported

    for row in plan.strata:
        assert row.can_generate_with_current_code != (
            row.requires_new_generator_capability
        )
        if row.requires_new_generator_capability:
            assert row.capability_gap, row.stratum
            assert row.capability_id in unsupported
        else:
            assert row.capability_gap == ""

    # The blocked-on-new-code figure is a real subtotal, not a label.
    blocked = plan.projected_totals["projected_v2_blocked_on_new_generator_capability"]
    assert blocked == sum(
        row.deficit for row in plan.strata if row.requires_new_generator_capability
    )
    assert blocked > 0
    assert plan.capability_gaps


def test_neb_is_proposed_separately_and_never_committed(tmp_path):
    _, plan = _plan(tmp_path)
    neb = plan.neb_followup

    assert neb["proposed_separately"] is True
    assert neb["automatic_per_volmer_pair"] is False
    assert neb["v2_committed_nebs"] == 0
    assert neb["v1_total"] == 2
    assert neb["v1_converged"] == 1
    assert neb["v1_not_converged"] == 1
    assert neb["v1_not_converged_reproposed"] == 1
    # An upper bound over projected pairs, not one NEB per Volmer pair.
    volmer = plan.projected_totals["by_category"]["volmer_endpoints"]
    assert neb["v2_max_candidate_pairs"] == volmer["projected_v2"] // 2


def test_every_source_hypothesis_lands_in_exactly_one_stratum(tmp_path):
    case, plan = _plan(tmp_path)
    structural = plan.projected_totals["structural_hypotheses"]
    assert structural["v1_source"] == (case["n_bulk_source"] + case["n_surface_source"])
    assert structural["v1_usable"] < structural["v1_source"]
    assert structural["v2_projected"] > structural["v1_source"]


def test_projected_totals_split_by_every_major_category(tmp_path):
    _, plan = _plan(tmp_path)
    categories = set(plan.projected_totals["by_category"])
    assert {
        "sqs",
        "melt_quench",
        "distortions",
        "ordered",
        "elemental_reference",
        "clean_surfaces",
        "segregation",
        "stepped_surfaces",
        "vacancies",
        "adsorbates",
        "oxygen_covered",
        "explicit_water",
        "volmer_endpoints",
    } <= categories
    assert set(plan.projected_totals["by_major_group"]) <= {
        "bulk",
        "surface",
        "interface",
        "followup",
    }


def test_outcome_columns_do_not_change_the_plan(tmp_path):
    _, plain = _plan(tmp_path / "plain")
    _, contaminated = _plan(tmp_path / "labelled", with_outcome_columns=True)

    assert contaminated.strata == plain.strata
    assert contaminated.projected_totals == plain.projected_totals
    assert contaminated.neb_followup == plain.neb_followup

    columns = pd.read_csv(
        tmp_path / "labelled" / "campaigns" / "production_v1" / "workflow_nodes.csv",
        nrows=0,
    ).columns
    assert {"eta_100", "activity", "reward", "rank", "target", "performance"} <= set(
        columns
    )


def test_planner_never_opens_the_legacy_experiment_table(tmp_path, monkeypatch):
    """The strongest form of label blindness: the file is never touched."""
    case = write_synthetic_case(tmp_path)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    decoy = processed / "legacy_experiments.csv"
    decoy.write_text("presage_experiment_id,eta_100\nexp_1,0.25\n")

    opened: list[str] = []
    real_open = builtins.open
    real_path_open = Path.open
    real_read_csv = pd.read_csv
    real_read_parquet = pd.read_parquet

    def record(path: object) -> None:
        opened.append(str(path))

    def traced_open(file, *args, **kwargs):  # type: ignore[no-untyped-def]
        record(file)
        return real_open(file, *args, **kwargs)

    def traced_path_open(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        record(self)
        return real_path_open(self, *args, **kwargs)

    def traced_read_csv(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        record(path)
        return real_read_csv(path, *args, **kwargs)

    def traced_read_parquet(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        record(path)
        return real_read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", traced_open)
    monkeypatch.setattr(Path, "open", traced_path_open)
    monkeypatch.setattr(pd, "read_csv", traced_read_csv)
    monkeypatch.setattr(pd, "read_parquet", traced_read_parquet)

    build_v2_plan(
        coverage=_build(case),
        policy=plan_policy(),
        bulk_config=synthetic_bulk_config(tmp_path),
        surface_config=synthetic_surface_config(tmp_path),
        policy_path=V2_PLAN_CONFIG_PATH,
    )

    assert opened, "the tracer must have seen at least one real read"
    for path in opened:
        assert "legacy_experiments" not in path, path
        assert "data/processed" not in path.replace("\\", "/"), path
    assert not any(str(decoy) == path for path in opened)


def test_plan_output_is_byte_stable_across_runs(tmp_path):
    case = write_synthetic_case(tmp_path / "case")
    coverage = _build(case)
    kwargs = {
        "policy": plan_policy(),
        "bulk_config": synthetic_bulk_config(tmp_path),
        "surface_config": synthetic_surface_config(tmp_path),
        "policy_path": V2_PLAN_CONFIG_PATH,
    }
    first = write_v2_plan(build_v2_plan(coverage=coverage, **kwargs), tmp_path / "a")
    second = write_v2_plan(build_v2_plan(coverage=coverage, **kwargs), tmp_path / "b")

    assert [p.name for p in first] == [p.name for p in second]
    for left, right in zip(first, second, strict=True):
        assert left.read_bytes() == right.read_bytes(), left.name


def test_plan_records_its_scientific_invariants(tmp_path):
    _, plan = _plan(tmp_path)
    assert plan.invariants == {
        "experiment_table_read": False,
        "her_performance_labels_used": False,
        "eta_100_used": False,
        "experiment_rankings_used": False,
        "targets_optimized_against_performance": False,
        "production_v1_modified": False,
        "generates_structures": False,
        "runs_uma": False,
        "submits_slurm_jobs": False,
    }
    assert plan.inputs["experiment_table_read"] is False


def test_written_plan_covers_json_csv_and_markdown(tmp_path):
    _, plan = _plan(tmp_path)
    written = write_v2_plan(plan, tmp_path / "out")
    names = {path.name for path in written}
    assert {
        "ensemble_v2_plan.json",
        "ensemble_v2_plan.md",
        "ensemble_v2_strata.csv",
        "ensemble_v2_projected_totals.csv",
        "ensemble_v2_generator_capabilities.csv",
    } == names

    markdown = (tmp_path / "out" / "ensemble_v2_plan.md").read_text()
    assert "STRUCTURAL COVERAGE POLICY, not a fitted model" in markdown
    assert "Generator capability gaps" in markdown

    strata = pd.read_csv(tmp_path / "out" / "ensemble_v2_strata.csv")
    for column in (
        "n_source",
        "n_usable",
        "v2_target",
        "deficit",
        "rationale",
        "can_generate_with_current_code",
        "requires_new_generator_capability",
    ):
        assert column in strata.columns
    assert strata["rationale"].notna().all()


def test_bundled_policy_matches_the_repository_config():
    """The packaged fallback must stay byte-identical to `configs/`."""
    bundled = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "presage"
        / "default_ensemble_v2_plan.yaml"
    )
    assert V2_PLAN_CONFIG_PATH.read_bytes() == bundled.read_bytes()
    assert load_v2_plan_config(bundled).policy_name == "ensemble_coverage_v2"
