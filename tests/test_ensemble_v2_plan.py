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

from presage.ensemble.coverage import HypothesisCoverage
from presage.ensemble.v2_plan import (
    GENERATOR_CAPABILITIES,
    EnsembleV2PlanConfig,
    _Context,
    _oxygen_strata,
    _volmer_strata,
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


def _hypothesis(**overrides) -> HypothesisCoverage:
    """One surface hypothesis, for the parent-multiplicity rule."""
    fields: dict = {
        "scope": "surface",
        "structure_id": "s_endpoint",
        "family": "adsorbate_state",
        "subtype": "volmer_initial",
        "lattice_family": "fcc",
        "facet_label": "fcc(111)",
        "x_Mo": 0.25,
        "replicate": 0,
        "site_class": "",
        "parent_state": "bulk_like",
        "parent_structure_id": "",
        "state": "success",
        "descriptor_covered": True,
        "n_nodes": 1,
    }
    fields.update(overrides)
    return HypothesisCoverage(**fields)


def _endpoint(**overrides) -> HypothesisCoverage:
    return _hypothesis(**overrides)


def _oxygen(**overrides) -> HypothesisCoverage:
    return _hypothesis(
        **{
            "structure_id": "s_oxy",
            "family": "oxygen_covered",
            "subtype": "O_low_coverage",
            **overrides,
        }
    )


def _rows(builder, base, members):
    """Run one stratum builder over a hand-made stratum."""
    base.mkdir(parents=True, exist_ok=True)
    return builder(
        _Context(
            policy=plan_policy(),
            bulk_config=synthetic_bulk_config(base),
            surface_config=synthetic_surface_config(base),
            bulk=[],
            surface=members,
        )
    )


def _volmer_rows(base, members):
    return _rows(_volmer_strata, base, members)


def _oxygen_rows(base, members):
    return _rows(_oxygen_strata, base, members)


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


def test_one_blocked_parent_layout_does_not_zero_a_segregation_stratum(tmp_path):
    """A v1 block is a fact about ONE parent layout, not about the stratum.

    v1 built segregation variants from a single relaxed production parent.
    "No suitable Ni/Mo swap pair on THAT layout" says nothing about a
    different independent layout at the same lattice/composition/state, so
    the reviewed target stands and the deficit stays on the books.
    """
    _, plan = _plan(tmp_path)
    rows = _by_stratum(plan)
    layouts = plan_policy().targets.segregation.parent_layouts_per_stratum

    blocked = rows["segregation/fcc(111)/x0.2500/mo_rich_top"]
    # The blocked realization itself remains unusable...
    assert blocked.n_source == 1
    assert blocked.n_usable == 0
    # ...but the stratum keeps the reviewed parent-layout target, and the
    # deficit remains rather than being defined away.
    assert blocked.v2_target == layouts
    assert blocked.deficit == layouts
    assert blocked.projected_v2 == layouts
    # It is still an upper bound: every new layout goes through the same
    # unchanged per-parent chemical-validity gate.
    assert blocked.target_projection_basis == "upper_bound"
    assert "parent-layout fact, not a global" in blocked.notes
    assert "chemical-validity gate and may itself be rejected" in blocked.notes

    possible = rows["segregation/fcc(111)/x0.2500/ni_rich_top"]
    assert possible.n_usable == 1
    assert possible.v2_target == layouts
    assert possible.deficit == possible.v2_target - 1

    # Global impossibility comes from real constraints -- composition
    # support, a phase with no recoverable coordinates -- never from
    # extrapolating one failed parent layout.
    assert rows["ordered/NiMo"].v2_target == 0
    seg = [row for row in plan.strata if row.category == "segregation"]
    assert [row for row in seg if row.v2_target == 0] == [
        row
        for row in seg
        if row.lattice_or_phase == "ordered"
        and row.v2_target == 0  # carried-forward ordered swaps only
    ]


def test_segregation_targets_follow_the_frozen_composition_support(tmp_path):
    """Only the frozen support, never a v1 outcome, gates a stratum."""
    _, plan = _plan(tmp_path)
    surface = synthetic_surface_config(tmp_path)
    layouts = plan_policy().targets.segregation.parent_layouts_per_stratum

    planned = {
        row.stratum
        for row in plan.strata
        if row.category == "segregation" and row.lattice_or_phase != "ordered"
    }
    expected = {
        f"segregation/fcc(111)/x{x:.4f}/{state}"
        for x in surface.disordered_fcc.x_Mo
        if surface.disordered_fcc.segregation_min_x_Mo is None
        or x >= surface.disordered_fcc.segregation_min_x_Mo
        for state in surface.disordered_fcc.segregation_states
    }
    assert expected <= planned
    for row in plan.strata:
        if row.category == "segregation" and row.lattice_or_phase != "ordered":
            assert row.v2_target == layouts, row.stratum


def test_volmer_target_multiplies_parent_layouts_pairs_and_endpoints(tmp_path):
    """A Volmer endpoint target carries all three factors, not just two.

    v1 realized ONE pair on ONE parent layout. The policy asks for
    independent catalytic parent layouts AND distinct site-pairs per
    parent, so the projection is layouts x pairs x endpoints, not
    v1-pairs x pairs x endpoints.
    """
    _, plan = _plan(tmp_path)
    policy = plan_policy()
    layouts = policy.targets.catalytic_adsorption.parent_layouts_per_stratum
    pairs = policy.targets.volmer_endpoints.pairs_per_parent
    endpoints = policy.targets.volmer_endpoints.endpoints_per_pair

    row = _by_stratum(plan)["volmer/fcc(111)/x0.2500/bulk_like"]
    assert row.n_source == endpoints  # one v1 pair
    assert row.v2_target == layouts * pairs * endpoints == 8

    # "When available" is load-bearing: this is an upper bound, and pair
    # compatibility stays a hard gate.
    assert row.target_projection_basis == "upper_bound"
    assert "WHEN AVAILABLE" in row.notes
    assert "atom-ordering" in row.notes

    # Both factors are reachable today: parent-layout replication and a
    # second distinct pair per parent. Nothing here is blocked on code.
    assert row.current_code_ceiling == row.v2_target
    assert row.deficit_reachable_with_current_code == row.deficit
    assert row.deficit_blocked_on_new_generator_capability == 0

    # The NEB upper bound follows the corrected pair count automatically.
    volmer = plan.projected_totals["by_category"]["volmer_endpoints"]
    assert volmer["v2_target"] == row.v2_target
    assert plan.neb_followup["v2_max_candidate_pairs"] == (
        volmer["projected_v2"] // endpoints
    )
    assert plan.neb_followup["v2_committed_nebs"] == 0


def test_ordered_and_pure_volmer_parents_are_not_multiplied(tmp_path):
    """Parent replication is applied only where it is physically real."""
    policy = plan_policy()
    layouts = policy.targets.catalytic_adsorption.parent_layouts_per_stratum
    pairs = policy.targets.volmer_endpoints.pairs_per_parent
    endpoints = policy.targets.volmer_endpoints.endpoints_per_pair

    def pair(**overrides):
        return [
            _endpoint(structure_id="s_i", subtype="volmer_initial", **overrides),
            _endpoint(structure_id="s_f", subtype="volmer_final", **overrides),
        ]

    # A crystallographically unique ordered termination keeps ONE parent,
    # but still gets the distinct-site-pair factor on that parent.
    (ordered,) = _volmer_rows(
        tmp_path / "ordered",
        pair(
            lattice_family="ordered",
            facet_label="Ni4Mo(110)",
            parent_state="native_termination",
            x_Mo=0.20,
        ),
    )
    assert ordered.v2_target == 1 * pairs * endpoints == 4
    assert ordered.v2_target < layouts * pairs * endpoints
    assert "(ordered)" in ordered.notes

    # A pure-element slab has no substitutional freedom either.
    (pure,) = _volmer_rows(tmp_path / "pure", pair(x_Mo=0.0))
    assert pure.v2_target == 1 * pairs * endpoints

    # A substitutionally disordered parent does get replicated.
    (disordered,) = _volmer_rows(tmp_path / "disordered", pair(x_Mo=0.25))
    assert disordered.v2_target == layouts * pairs * endpoints


def test_ordered_and_pure_oxygen_parents_are_not_multiplied(tmp_path):
    """An "independent parent realization" must be physically possible.

    Two independent parent realizations per oxygen condition is
    meaningful on a substitutionally disordered slab, where independent
    layouts exist. A unique ordered Ni3Mo/Ni4Mo termination and a
    pure-element slab have exactly one, so the factor is not applied and
    no independent parent is fabricated to reach the count.
    """
    realizations = (
        plan_policy().targets.oxygen_coverage.parent_realizations_per_condition
    )

    (ordered,) = _oxygen_rows(
        tmp_path / "ordered",
        [
            _oxygen(
                lattice_family="ordered",
                facet_label="Ni4Mo(110)",
                parent_state="native_termination",
                x_Mo=0.20,
            )
        ],
    )
    assert ordered.v2_target == 1
    assert ordered.v2_target < realizations
    assert "(ordered)" in ordered.notes

    (pure,) = _oxygen_rows(tmp_path / "pure", [_oxygen(x_Mo=1.0)])
    assert pure.v2_target == 1
    assert "(pure)" in pure.notes

    (disordered,) = _oxygen_rows(tmp_path / "disordered", [_oxygen(x_Mo=0.25)])
    assert disordered.v2_target == realizations
    assert "(disordered)" in disordered.notes

    # And in the full plan, the disordered synthetic condition is still
    # replicated -- the rule narrows nothing that is physically real.
    _, plan = _plan(tmp_path / "plan")
    row = _by_stratum(plan)["oxygen/fcc(111)/x0.2500/bulk_like/O_low_coverage"]
    assert row.n_source == 1
    assert row.v2_target == realizations
    # Oxygen parent realizations are config-only reachable, so nothing
    # here is ever reported as blocked on new generator code.
    assert row.deficit_blocked_on_new_generator_capability == 0


def test_adsorption_deficit_is_now_wholly_reachable_with_current_code(tmp_path):
    """Both adsorption factors exist in the generators.

    With N v1 site classes and a target of 2 parent layouts x 2
    representatives per class, the whole 3N deficit is reachable: the
    parent-layout factor through `surface_adsorption_parent_layouts` and
    the per-class representative factor through
    `surface_site_class_representatives`. The invariant
    reachable + blocked == deficit still has to hold exactly.
    """
    _, plan = _plan(tmp_path)
    policy = plan_policy()
    layouts = policy.targets.catalytic_adsorption.parent_layouts_per_stratum
    reps = policy.targets.catalytic_adsorption.representatives_per_site_class

    row = _by_stratum(plan)["adsorbate/fcc(111)/x0.2500/bulk_like/H"]
    n_classes = row.n_source
    assert (n_classes, row.n_usable) == (2, 2)
    # The TARGET is unchanged by the capability now existing.
    assert row.v2_target == n_classes * layouts * reps
    assert row.deficit == n_classes * layouts * reps - n_classes  # 3N

    assert row.current_code_ceiling == row.v2_target
    assert row.deficit_reachable_with_current_code == row.deficit
    assert row.deficit_blocked_on_new_generator_capability == 0
    assert (
        row.deficit_reachable_with_current_code
        + row.deficit_blocked_on_new_generator_capability
        == row.deficit
    )
    assert row.capability_id == "surface_site_class_representatives"
    assert row.requires_new_generator_capability is False
    assert row.capability_gap == ""


def test_adsorption_projection_is_a_known_class_baseline_not_an_upper_bound(tmp_path):
    """The epistemic status of the adsorbate projection is stated honestly."""
    _, plan = _plan(tmp_path)
    adsorbates = [row for row in plan.strata if row.category == "adsorbates"]
    assert adsorbates
    for row in adsorbates:
        assert row.target_projection_basis == "v1_known_class_baseline", row.stratum
        assert "NOT a mathematical upper bound" in row.notes
        assert "may expose valid local site classes absent" in row.notes

    # Still deterministic: one projected count, characterized, not guessed.
    _, again = _plan(tmp_path / "again")
    assert [row.v2_target for row in again.strata if row.category == "adsorbates"] == [
        row.v2_target for row in adsorbates
    ]


def test_blocked_total_is_the_sum_of_true_blocked_remainders(tmp_path):
    """The global figure counts unbuildable work, not whole strata."""
    _, plan = _plan(tmp_path)
    totals = plan.projected_totals

    blocked = totals["projected_v2_blocked_on_new_generator_capability"]
    reachable = totals["projected_v2_deficit_reachable_with_current_code"]
    assert blocked == sum(
        row.deficit_blocked_on_new_generator_capability for row in plan.strata
    )
    assert reachable == sum(
        row.deficit_reachable_with_current_code for row in plan.strata
    )
    assert blocked + reachable == totals["structural_hypotheses"]["v2_deficit"]

    # Every generator multiplicity dimension the policy asks for now
    # exists, so nothing is blocked and the whole deficit is reachable.
    assert blocked == 0
    assert reachable == totals["structural_hypotheses"]["v2_deficit"] > 0
    assert not [row for row in plan.strata if row.requires_new_generator_capability]

    for row in plan.strata:
        assert row.current_code_ceiling <= row.v2_target, row.stratum
        assert (
            row.deficit_reachable_with_current_code
            + row.deficit_blocked_on_new_generator_capability
            == row.deficit
        ), row.stratum
        if row.target_fully_reachable_with_current_code:
            assert row.deficit_blocked_on_new_generator_capability == 0, row.stratum

    # Config-only categories are never reported as blocked at all.
    for category in ("sqs", "melt_quench", "clean_surfaces", "oxygen_covered"):
        bucket = totals["by_category"][category]
        assert bucket["deficit_blocked_on_new_generator_capability"] == 0
        assert bucket["deficit_reachable_with_current_code"] == bucket["deficit"]


INTERFACE_MULTIPLICITY_CAPABILITIES = {
    "surface_site_class_representatives",
    "surface_explicit_water_seeds",
    "surface_volmer_pairs_per_parent",
}
STRUCTURAL_REPLICATION_CAPABILITIES = {
    "bulk_distortion_parent_replicates",
    "surface_segregation_parent_layouts",
    "surface_stepped_layouts",
}
STRUCTURAL_REPLICATION_CATEGORIES = ("distortions", "segregation", "stepped_surfaces")


def test_every_generator_capability_the_policy_needs_now_exists(tmp_path):
    """No target in the reviewed policy waits on a generator any more."""
    _, plan = _plan(tmp_path)

    unsupported = {
        c.capability_id for c in GENERATOR_CAPABILITIES if not c.supported_now
    }
    assert unsupported == set()
    # The interface-multiplicity dimensions in particular are claimed as
    # config-reachable facts about named symbols, not as aspirations.
    by_id = {c.capability_id: c for c in GENERATOR_CAPABILITIES}
    for capability_id in INTERFACE_MULTIPLICITY_CAPABILITIES:
        capability = by_id[capability_id]
        assert capability.supported_now is True
        assert capability.mechanism == "config_only"
        assert capability.gap == ""

    for row in plan.strata:
        assert row.target_fully_reachable_with_current_code != (
            row.requires_new_generator_capability
        )
        assert row.requires_new_generator_capability is False, row.stratum
        assert row.capability_gap == ""
        assert row.current_code_ceiling == row.v2_target, row.stratum

    # The blocked-on-new-code figure is a real subtotal, not a label: it
    # sums the per-stratum remainders the current generators cannot build,
    # and that sum is now exactly zero.
    blocked = plan.projected_totals["projected_v2_blocked_on_new_generator_capability"]
    assert blocked == sum(
        row.deficit_blocked_on_new_generator_capability for row in plan.strata
    )
    assert blocked == 0
    assert plan.capability_gaps == []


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
        "current_code_ceiling",
        "deficit_reachable_with_current_code",
        "deficit_blocked_on_new_generator_capability",
        "target_fully_reachable_with_current_code",
        "requires_new_generator_capability",
        "target_projection_basis",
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


# --- Structural replication capabilities now exist -------------------------


def test_structural_replication_capabilities_are_declared_supported():
    """The three structural replication dimensions are code facts now."""
    by_id = {c.capability_id: c for c in GENERATOR_CAPABILITIES}
    for capability_id in STRUCTURAL_REPLICATION_CAPABILITIES:
        capability = by_id[capability_id]
        assert capability.supported_now is True, capability_id
        assert capability.mechanism == "config_only", capability_id
        assert capability.gap == "", capability_id
        # The evidence must name the symbol that actually implements it.
        assert "presage." in capability.evidence, capability_id

    assert (
        "parent_sqs_replicate_indices"
        in by_id["bulk_distortion_parent_replicates"].evidence
    )
    segregation_evidence = by_id["surface_segregation_parent_layouts"].evidence
    assert "_generate_disordered" in segregation_evidence
    # The evidence must cite the EXPLICIT parent-selection field, not
    # "every generated parent replicate": the clean-surface replicate
    # count is a separate axis and does not by itself feed segregation.
    assert "segregation_parent_replicate_indices" in segregation_evidence
    assert "every generated clean" not in segregation_evidence
    assert "SteppedConfig.replicates" in by_id["surface_stepped_layouts"].evidence


def test_distortion_and_stepped_deficits_are_no_longer_blocked_on_new_code(tmp_path):
    _, plan = _plan(tmp_path)
    totals = plan.projected_totals["by_category"]

    for category in ("distortions", "stepped_surfaces"):
        bucket = totals[category]
        assert bucket["deficit"] > 0, category
        assert bucket["deficit_blocked_on_new_generator_capability"] == 0, category
        assert bucket["deficit_reachable_with_current_code"] == bucket["deficit"]
        assert bucket["n_strata_needing_new_generator"] == 0, category

    rows = _by_stratum(plan)
    distorted = rows["distorted/sqs/fcc/x0.2500"]
    # The whole target -- every frozen mode on every planned SQS parent --
    # is reachable with the current generators.
    assert distorted.current_code_ceiling == distorted.v2_target
    assert distorted.requires_new_generator_capability is False
    assert distorted.capability_gap == ""

    stepped = rows["stepped/fcc(211)/x0.2500/bulk_like"]
    assert stepped.current_code_ceiling == stepped.v2_target
    assert stepped.requires_new_generator_capability is False


def test_segregation_deficit_is_not_blocked_even_where_v1_was_blocked(tmp_path):
    """A rejected realization is a validity outcome, not a missing generator.

    The generator can now attempt every configured state on every parent
    layout, so nothing about segregation waits on new code. The target
    stays an UPPER bound because each attempted realization still has to
    pass the unchanged per-parent chemical-validity gate.
    """
    _, plan = _plan(tmp_path)
    rows = _by_stratum(plan)
    layouts = plan_policy().targets.segregation.parent_layouts_per_stratum

    blocked_in_v1 = rows["segregation/fcc(111)/x0.2500/mo_rich_top"]
    assert blocked_in_v1.n_usable == 0
    assert blocked_in_v1.deficit == layouts
    assert blocked_in_v1.requires_new_generator_capability is False
    assert blocked_in_v1.deficit_blocked_on_new_generator_capability == 0
    assert blocked_in_v1.deficit_reachable_with_current_code == layouts
    # Still an upper bound, and still honest about why.
    assert blocked_in_v1.target_projection_basis == "upper_bound"
    assert "chemical-validity gate and may itself be rejected" in blocked_in_v1.notes
    assert "no unchanged structure is ever emitted" in blocked_in_v1.notes

    bucket = plan.projected_totals["by_category"]["segregation"]
    assert bucket["deficit"] > 0
    assert bucket["deficit_blocked_on_new_generator_capability"] == 0
    assert bucket["n_strata_needing_new_generator"] == 0


def test_no_stratum_is_blocked_solely_on_missing_generator_functionality(tmp_path):
    """Nothing anywhere in the plan is blocked on code any more."""
    _, plan = _plan(tmp_path)
    totals = plan.projected_totals

    blocked_rows = [
        row
        for row in plan.strata
        if row.deficit_blocked_on_new_generator_capability > 0
    ]
    assert blocked_rows == []

    blocked = totals["projected_v2_blocked_on_new_generator_capability"]
    assert blocked == 0
    for bucket in totals["by_category"].values():
        assert bucket["deficit_blocked_on_new_generator_capability"] == 0
        assert bucket["n_strata_needing_new_generator"] == 0
        assert bucket["deficit_reachable_with_current_code"] == bucket["deficit"]

    # The interface categories in particular, which were the last ones
    # blocked, are now wholly reachable.
    for category in ("adsorbates", "explicit_water", "volmer_endpoints"):
        bucket = totals["by_category"][category]
        assert bucket["deficit"] > 0, category
        assert bucket["deficit_blocked_on_new_generator_capability"] == 0, category

    # The invariant still holds exactly, per stratum and in total.
    assert (
        blocked + totals["projected_v2_deficit_reachable_with_current_code"]
        == totals["structural_hypotheses"]["v2_deficit"]
    )
    structural = sum(
        totals["by_category"][category]["deficit"]
        for category in STRUCTURAL_REPLICATION_CATEGORIES
    )
    assert structural > 0
    assert totals["projected_v2_deficit_reachable_with_current_code"] >= structural


def test_the_plan_reports_no_remaining_capability_gap(tmp_path):
    """No stratum still names a generator gap.

    A SUPPORTED capability may still carry a `gap` note about a physical
    limit -- the NiMo delta prototype is still unavailable -- but that is a
    crystallographic fact, not missing generator code, and no stratum
    reports it as blocking work.
    """
    _, plan = _plan(tmp_path)
    assert plan.capability_gaps == []
    assert [c for c in plan.capabilities if not c.supported_now] == []
    for capability_id in INTERFACE_MULTIPLICITY_CAPABILITIES:
        assert not next(
            c for c in plan.capabilities if c.capability_id == capability_id
        ).gap
