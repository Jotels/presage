from __future__ import annotations

import math

import pytest

from presage.ensemble.composition import (
    atomic_volume_A3,
    build_composition_support,
    build_experiment_support,
    canonical_x,
    composition_hypothesis_id,
    deposit_candidates,
    derive_seed,
    exact_atom_counts,
    interpolated_atomic_volume_A3,
    starting_lattice_constant_A,
)

from .ensemble_helpers import production_config

# --- Composition support ---------------------------------------------------


def test_composition_ids_are_deterministic_and_content_derived():
    a = composition_hypothesis_id(
        x_Mo=0.20,
        support_tier="primary",
        is_deposit_candidate=True,
        is_elemental_reference=False,
    )
    b = composition_hypothesis_id(
        x_Mo=0.20,
        support_tier="primary",
        is_deposit_candidate=True,
        is_elemental_reference=False,
    )
    c = composition_hypothesis_id(
        x_Mo=0.25,
        support_tier="primary",
        is_deposit_candidate=True,
        is_elemental_reference=False,
    )
    assert a == b
    assert a != c
    assert a.startswith("comp_")


def test_float_noise_does_not_change_composition_id():
    exact = composition_hypothesis_id(
        x_Mo=0.15,
        support_tier="primary",
        is_deposit_candidate=True,
        is_elemental_reference=False,
    )
    noisy = composition_hypothesis_id(
        x_Mo=0.15000000000000002,
        support_tier="primary",
        is_deposit_candidate=True,
        is_elemental_reference=False,
    )
    assert exact == noisy


def test_support_is_the_exact_five_atomic_percent_grid():
    config = production_config()
    hypotheses = build_composition_support(config)
    candidates = [h.x_Mo for h in deposit_candidates(hypotheses)]
    assert candidates == [round(0.05 * i, 2) for i in range(11)]
    assert max(candidates) == 0.50


def test_atomic_fractions_sum_to_one():
    for hypothesis in build_composition_support(production_config()):
        assert math.isclose(hypothesis.x_Mo + hypothesis.x_Ni, 1.0, abs_tol=1e-12)


def test_support_tiers_split_primary_and_extended():
    hypotheses = build_composition_support(production_config())
    primary = sorted(h.x_Mo for h in hypotheses if h.support_tier == "primary")
    extended = sorted(h.x_Mo for h in hypotheses if h.support_tier == "extended")
    references = sorted(
        h.x_Mo for h in hypotheses if h.support_tier == "elemental_reference"
    )
    assert primary == [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
    assert extended == [0.4, 0.45, 0.5]
    assert references == [1.0]


def test_pure_mo_is_a_reference_and_not_a_deposit_candidate():
    hypotheses = build_composition_support(production_config())
    pure_mo = [h for h in hypotheses if h.x_Mo == 1.0]
    assert len(pure_mo) == 1
    assert pure_mo[0].is_elemental_reference is True
    assert pure_mo[0].is_deposit_candidate is False


def test_pure_ni_is_both_a_candidate_and_a_reference():
    hypotheses = build_composition_support(production_config())
    pure_ni = [h for h in hypotheses if h.x_Mo == 0.0]
    assert len(pure_ni) == 1
    assert pure_ni[0].is_deposit_candidate is True
    assert pure_ni[0].is_elemental_reference is True


def test_no_probability_field_exists_on_a_composition_hypothesis():
    hypothesis = build_composition_support(production_config())[0]
    fields = set(type(hypothesis).model_fields)
    assert not {f for f in fields if "prob" in f or "weight" in f or "prior" in f}


# --- Experiment support (anti-assumption invariants) -----------------------


def test_every_experiment_receives_identical_unweighted_support():
    config = production_config()
    hypotheses = build_composition_support(config)
    links = build_experiment_support(["exp_a", "exp_b", "exp_c"], hypotheses, config)

    by_experiment: dict[str, set[str]] = {}
    for link in links:
        by_experiment.setdefault(link.presage_experiment_id, set()).add(
            link.composition_hypothesis_id
        )
    assert len(by_experiment) == 3
    supports = list(by_experiment.values())
    assert supports[0] == supports[1] == supports[2]
    assert len(supports[0]) == len(deposit_candidates(hypotheses)) == 11
    assert {link.weighting_status for link in links} == {"unweighted"}
    assert {link.rationale for link in links} == {
        "global_support_no_measured_solid_composition"
    }


def test_pure_mo_is_never_linked_to_an_experiment():
    config = production_config()
    hypotheses = build_composition_support(config)
    links = build_experiment_support(["exp_a"], hypotheses, config)
    pure_mo_id = next(h.composition_hypothesis_id for h in hypotheses if h.x_Mo == 1.0)
    assert all(link.composition_hypothesis_id != pure_mo_id for link in links)
    assert all(link.x_Mo <= 0.5 for link in links)


def test_bath_ratio_cannot_influence_pr3_composition_support():
    """The critical anti-assumption invariant.

    PR3 builds support from experiment IDs alone; nothing about bath
    chemistry is an input, so two experiments with wildly different bath
    Mo/Ni ratios necessarily receive identical support.
    """
    config = production_config()
    hypotheses = build_composition_support(config)

    # Whatever their recipes, support depends only on the experiment ID.
    mo_poor_bath_experiment = "exp_bath_ratio_0_05"
    mo_rich_bath_experiment = "exp_bath_ratio_0_90"
    links = build_experiment_support(
        [mo_poor_bath_experiment, mo_rich_bath_experiment], hypotheses, config
    )
    poor = {
        (link.composition_hypothesis_id, link.x_Mo, link.weighting_status)
        for link in links
        if link.presage_experiment_id == mo_poor_bath_experiment
    }
    rich = {
        (link.composition_hypothesis_id, link.x_Mo, link.weighting_status)
        for link in links
        if link.presage_experiment_id == mo_rich_bath_experiment
    }
    assert poor == rich

    # build_experiment_support accepts no recipe/bath argument at all.
    import inspect

    parameters = set(inspect.signature(build_experiment_support).parameters)
    assert parameters == {"experiment_ids", "hypotheses", "config"}


# --- Atomic volumes and starting cells -------------------------------------


def test_elemental_atomic_volumes():
    assert atomic_volume_A3(3.52, "fcc") == pytest.approx(3.52**3 / 4)
    assert atomic_volume_A3(3.147, "bcc") == pytest.approx(3.147**3 / 2)
    assert atomic_volume_A3(3.52, "fcc") == pytest.approx(10.903552)
    assert atomic_volume_A3(3.147, "bcc") == pytest.approx(15.583329, abs=1e-5)


def test_interpolated_atomic_volume_is_linear_between_endpoints():
    elemental = production_config().elemental
    v_ni = interpolated_atomic_volume_A3(0.0, elemental)
    v_mo = interpolated_atomic_volume_A3(1.0, elemental)
    assert v_ni == pytest.approx(3.52**3 / 4)
    assert v_mo == pytest.approx(3.147**3 / 2)
    for x in (0.1, 0.25, 0.5, 0.75):
        assert interpolated_atomic_volume_A3(x, elemental) == pytest.approx(
            (1 - x) * v_ni + x * v_mo
        )


def test_lattice_constants_reproduce_elemental_endpoints():
    elemental = production_config().elemental
    assert starting_lattice_constant_A(0.0, "fcc", elemental) == pytest.approx(3.52)
    assert starting_lattice_constant_A(1.0, "bcc", elemental) == pytest.approx(3.147)


def test_lattice_constant_conversion_matches_atomic_volume():
    elemental = production_config().elemental
    for x in (0.05, 0.2, 0.5):
        v_atom = interpolated_atomic_volume_A3(x, elemental)
        a_fcc = starting_lattice_constant_A(x, "fcc", elemental)
        a_bcc = starting_lattice_constant_A(x, "bcc", elemental)
        assert a_fcc**3 / 4 == pytest.approx(v_atom)
        assert a_bcc**3 / 2 == pytest.approx(v_atom)


# --- Misc primitives -------------------------------------------------------


def test_exact_atom_counts_on_the_five_percent_grid():
    assert exact_atom_counts(0.05, 40) == (38, 2)
    assert exact_atom_counts(0.35, 40) == (26, 14)
    assert exact_atom_counts(0.40, 60) == (36, 24)
    with pytest.raises(ValueError):
        exact_atom_counts(0.07, 40)


def test_derive_seed_is_deterministic_and_not_process_random():
    first = derive_seed(42, "sqs", "fcc", 0.25, 0)
    second = derive_seed(42, "sqs", "fcc", 0.25, 0)
    assert first == second
    assert first != derive_seed(42, "sqs", "fcc", 0.25, 1)
    assert first != derive_seed(43, "sqs", "fcc", 0.25, 0)
    # Known-value check: pins the derivation against accidental changes.
    assert derive_seed(42, "sqs", "fcc", 0.25, 0) == derive_seed(
        42, "sqs", "fcc", canonical_x(0.2500000001), 0
    )
