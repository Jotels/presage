"""The label-blind descriptor factory: what it computes, and what it refuses.

The factory's only real guarantee is that it was frozen before any outcome
existed. These tests pin that guarantee (the allowlist must fail closed, and
must not panic at innocent names that merely contain the letters "eta"), the
exact arithmetic of every declared physics operator, and the determinism and
deduplication that make the frozen matrix auditable.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from presage.analysis.atomistic_basis import (
    SOFTMIN_T_K,
    aggregate,
    atomistic_base_features,
    build_composition_basis,
)
from presage.analysis.recipe_descriptors import (
    ALPHA_GRID,
    MIN_KERNEL_COVERAGE,
    MULTIPLICATION_UNSAFE_SAFETY_CLASSES,
    SIGMA_GRID,
    DescriptorRecord,
    build_recipe_descriptors,
    composition_kernels,
    incorporation_centre,
    interaction_kernels,
    kernel_weights,
    multiplication_safe,
    recipe_scalars,
    write_recipe_descriptors,
)
from presage.analysis.recipe_inputs import (
    CELSIUS_TO_KELVIN,
    RECIPE_COLUMN_ALLOWLIST,
    BOLTZMANN_eV_per_K,
    OutcomeLeakageError,
    load_recipe_table,
    looks_like_outcome,
    resolve_recipe_variables,
)
from presage.cli import app

runner = CliRunner()

SUPPORT = [round(0.05 * i, 2) for i in range(11)]


# --- Synthetic inputs ------------------------------------------------------


def _experiment_table(path: Path, *, extra: dict[str, list] | None = None) -> Path:
    rows = {
        "presage_experiment_id": ["E1", "E2", "E3"],
        "campaign": ["C1", "C1", "C2"],
        "source_relative_path": ["a", "b", "c"],
        "bath_NiSO4_mol_L": [0.20, 0.10, 0.30],
        "bath_Na2MoO4_mol_L": [0.20, 0.30, 0.10],
        "bath_H2SO4_mol_L": [0.04, 0.05, 0.03],
        "temp_electrolyte_c_mean": [60.0, np.nan, 40.0],
        "legacy_realized_deposition_start_temperature_c": [59.0, np.nan, 41.0],
        "deposition_temperature_target_c": [58.0, 50.0, 42.0],
        "deposition_current_density_mA_cm2": [100.0, 50.0, 25.0],
        "raw_working_electrode_voltage_V_median": [0.40, 0.30, 0.20],
        "raw_working_electrode_voltage_V_slope_V_per_s": [1e-4, -2e-4, 3e-4],
        "raw_working_electrode_voltage_V_std": [0.05, 0.06, 0.07],
        "deposition_time_raw_constant_current_s": [1000.0, np.nan, 500.0],
        "deposition_time_expected_potentiostat_s": [1200.0, 600.0, 400.0],
        "raw_applied_charge_C": [-100.0, -50.0, -25.0],
        "testing_temp_koh_c_mean": [80.0, 80.0, 80.0],
    }
    if extra:
        rows.update(extra)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _descriptor_table(path: Path) -> Path:
    """Two Stage-F descriptors across the support, plus excluded ones."""
    rows = []
    for i, x in enumerate(SUPPORT):
        rows.append(
            {
                "descriptor_name": "omat_elemental_mixing_energy_eV_per_atom",
                "status": "computed",
                "value": -0.1 * i,
                "nominal_x_Mo": x,
                "family": "sqs",
                "facet_label": None,
                "subtype": "fcc_sqs",
                "extra_json": None,
            }
        )
        rows.append(
            {
                "descriptor_name": "oc25_dry_volmer_reaction_energy_eV",
                "status": "computed",
                "value": 0.2 * i - 0.5,
                "nominal_x_Mo": x,
                "family": "adsorbate_state",
                "facet_label": "fcc(111)",
                "subtype": "volmer",
                "extra_json": None,
            }
        )
        # QC and indexing values that must never become descriptors.
        rows.append(
            {
                "descriptor_name": "oc25_structural_final_max_force_eV_per_A",
                "status": "computed",
                "value": 0.01,
                "nominal_x_Mo": x,
                "family": "clean_slab",
                "facet_label": "fcc(111)",
                "subtype": None,
                "extra_json": None,
            }
        )
        rows.append(
            {
                "descriptor_name": "oc25_structural_total_metal_x_Mo",
                "status": "computed",
                "value": x,
                "nominal_x_Mo": x,
                "family": "clean_slab",
                "facet_label": "fcc(111)",
                "subtype": None,
                "extra_json": None,
            }
        )
        # A refused row that must never be used.
        rows.append(
            {
                "descriptor_name": "omat_elemental_mixing_energy_eV_per_atom",
                "status": "refused",
                "value": 999.0,
                "nominal_x_Mo": x,
                "family": "sqs",
                "facet_label": None,
                "subtype": "fcc_sqs",
                "extra_json": None,
            }
        )
    # Incompatible added stoichiometries, across the support so the
    # relative-only curves are genuinely covered. The values coincide with
    # -0.30 (H) and -3.00 (O) exactly at x_Mo = 0.20, where the no-pooling
    # assertion below reads them.
    for i, x in enumerate(SUPPORT):
        offset = 0.02 * (i - 4)
        for stoichiometry, value in (
            ({"H": 1}, -0.30 + offset),
            ({"O": 1}, -3.00 + offset),
        ):
            rows.append(
                {
                    "descriptor_name": "oc25_raw_attachment_delta_E_eV",
                    "status": "computed",
                    "value": value,
                    "nominal_x_Mo": x,
                    "family": "adsorbate_state",
                    "facet_label": "fcc(111)",
                    "subtype": "ads",
                    "extra_json": json.dumps(
                        {"added_stoichiometry": stoichiometry}
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _geometry_table(path: Path) -> Path:
    rows = []
    for i, x in enumerate(SUPPORT):
        rows.append(
            {
                "structure_class": "bulk",
                "nominal_x_Mo": x,
                "family": "sqs",
                "facet_label": None,
                "metal_nn_d1_mean_A": 2.5 + 0.01 * i,
                "metal_neighbour_search_radius_A": 6.0,
                "layer_provenance_status": "not_applicable_bulk",
            }
        )
    frame = pd.DataFrame(rows)
    for feature in atomistic_base_features():
        if feature.source == "geometry" and feature.column not in frame.columns:
            frame[feature.column] = np.nan
    frame.to_csv(path, index=False)
    return path


def _support_table(path: Path) -> Path:
    rows = [
        {"x_Mo": x, "is_deposit_candidate": True, "support_tier": "primary"}
        for x in SUPPORT
    ]
    rows.append(
        {"x_Mo": 1.0, "is_deposit_candidate": False, "support_tier": "elemental"}
    )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def inputs(tmp_path):
    return {
        "experiments": _experiment_table(tmp_path / "experiments.csv"),
        "descriptors": _descriptor_table(tmp_path / "descriptors.csv"),
        "geometry": _geometry_table(tmp_path / "geometry.csv"),
        "support": _support_table(tmp_path / "support.csv"),
        "tmp": tmp_path,
    }


def _build(inputs, **overrides):
    kwargs = {
        "experiments_path": inputs["experiments"],
        "descriptors_path": inputs["descriptors"],
        "geometry_path": inputs["geometry"],
        "composition_support_path": inputs["support"],
        "provisional_pending_layer_repair": True,
    }
    kwargs.update(overrides)
    return build_recipe_descriptors(**kwargs)


# --- 1-2: the anti-leakage gate --------------------------------------------


def test_an_outcome_column_in_the_source_aborts_the_run(tmp_path):
    path = _experiment_table(
        tmp_path / "leaky.csv", extra={"eta_100": [300.0, 310.0, 290.0]}
    )
    with pytest.raises(OutcomeLeakageError) as raised:
        load_recipe_table(path)
    assert "eta_100" in str(raised.value)


@pytest.mark.parametrize(
    "column",
    ["eta_100", "overpotential_mV", "bo_reward", "tafel_slope", "HER_performance"],
)
def test_outcome_like_names_are_recognised(column):
    assert looks_like_outcome(column)


@pytest.mark.parametrize(
    "column",
    [
        "retained_electrolyte",
        "deposition_time_expected_potentiostat_s",
        "raw_working_electrode_voltage_V_median",
        "raw_working_electrode_voltage_V_slope_V_per_s",
        "deposition_current_density_mA_cm2",
        "reference_shift_vs_RHE_mV",
    ],
)
def test_legitimate_deposition_columns_are_not_rejected(column):
    """`retained` contains "eta"; `potentiostat` is not a potential."""
    assert not looks_like_outcome(column)


def test_only_allowlisted_columns_are_read(inputs):
    table = load_recipe_table(inputs["experiments"])
    assert set(table.columns_read) <= {c.name for c in RECIPE_COLUMN_ALLOWLIST}
    assert "source_relative_path" not in table.columns_read
    assert "testing_temp_koh_c_mean" not in table.columns_read
    assert "testing_temp_koh_c_mean" in table.excluded_by_prefix


def test_no_allowlist_entry_is_itself_outcome_like():
    for column in RECIPE_COLUMN_ALLOWLIST:
        assert not looks_like_outcome(column.name), column.name


# --- 3-7: composition accessibility ----------------------------------------


def test_the_candidate_support_excludes_the_elemental_reference(inputs):
    result = _build(inputs)
    assert result.manifest["candidate_x_Mo_support"] == SUPPORT
    assert 1.0 not in result.manifest["candidate_x_Mo_support"]


def test_the_uniform_kernel_is_flat_and_independent_of_the_bath():
    support = np.asarray(SUPPORT)
    uniform = next(k for k in composition_kernels() if k.family == "uniform")
    for bath in (0.0, 0.3, 1.0, float("nan")):
        weights = kernel_weights(uniform, bath, support)
        assert np.allclose(weights, 1.0 / len(SUPPORT))
    assert uniform.is_control


@pytest.mark.parametrize("bath", [0.1, 0.4, 0.75])
def test_alpha_one_preserves_the_bath_fraction(bath):
    assert incorporation_centre(bath, 1.0) == pytest.approx(bath, abs=1e-9)


def test_alpha_below_one_suppresses_and_above_one_enhances():
    bath = 0.5
    assert incorporation_centre(bath, 0.25) < bath
    assert incorporation_centre(bath, 4.0) > bath
    # The odds transform is exact: odds(0.5) = 1, so alpha = 4 -> 4/5.
    assert incorporation_centre(0.5, 4.0) == pytest.approx(0.8)
    assert incorporation_centre(0.5, 0.25) == pytest.approx(0.2)


@pytest.mark.parametrize("bath", [0.0, 1.0])
def test_extreme_bath_fractions_stay_finite(bath):
    for alpha in ALPHA_GRID:
        centre = incorporation_centre(bath, alpha)
        assert math.isfinite(centre)
        assert 0.0 <= centre <= 1.0


def test_gaussian_weights_normalize_to_one():
    support = np.asarray(SUPPORT)
    for kernel in composition_kernels():
        weights = kernel_weights(kernel, 0.3, support)
        assert weights.sum() == pytest.approx(1.0)
        assert (weights >= 0).all()


def test_a_narrow_kernel_concentrates_more_than_a_broad_one():
    support = np.asarray(SUPPORT)
    kernels = {k.sigma: k for k in composition_kernels() if k.alpha == 1.0}
    spreads = []
    for sigma in SIGMA_GRID:
        weights = kernel_weights(kernels[sigma], 0.25, support)
        mean = float(weights @ support)
        spreads.append(float(np.sqrt(weights @ (support - mean) ** 2)))
    assert spreads == sorted(spreads)
    assert spreads[0] < spreads[-1]


def test_a_missing_bath_fraction_gives_null_not_a_guess(tmp_path, inputs):
    path = _experiment_table(
        tmp_path / "nobath.csv", extra={"bath_Na2MoO4_mol_L": [0.2, np.nan, 0.1]}
    )
    result = _build(inputs, experiments_path=path)
    row = result.matrix[result.matrix["experiment_id"] == "E2"].iloc[0]
    weighted = [c for c in result.matrix.columns if c.startswith("atom__")]
    bath_centred = [c for c in weighted if "__k_a1_s0p1" in c]
    assert bath_centred
    assert all(pd.isna(row[c]) for c in bath_centred)
    codes = set(result.issues["issue_code"])
    assert "bath_composition_unavailable" in codes
    # The uniform negative control does not use the bath, so it survives.
    uniform = [c for c in weighted if c.endswith("__k_uniform")]
    assert uniform
    assert any(pd.notna(row[c]) for c in uniform)
    message = result.issues.loc[
        result.issues["issue_code"] == "bath_composition_unavailable", "message"
    ].iloc[0]
    assert "BATH-CONDITIONED" in message
    assert "uniform negative-control" in message


# --- 8-10: atomistic aggregation -------------------------------------------


def test_weighted_aggregation_matches_a_hand_computation(inputs):
    result = _build(inputs)
    curves = result.basis.curves["omat_mixing_energy__family_balanced_mean"]
    support = np.asarray(SUPPORT)
    kernel = next(
        k for k in composition_kernels() if k.alpha == 1.0 and k.sigma == 0.10
    )
    row = result.matrix[result.matrix["experiment_id"] == "E1"].iloc[0]
    bath = 0.20 / (0.20 + 0.20)
    weights = kernel_weights(kernel, bath, support)
    expected = float(weights @ curves.to_numpy()) / float(weights.sum())
    column = "atom__omat_mixing_energy__family_balanced_mean__k_a1_s0p1"
    assert row[column] == pytest.approx(expected, rel=1e-12)


def test_uncovered_compositions_renormalize_and_never_fill_with_zero():
    curves = pd.DataFrame(
        {"c": [1.0, np.nan, 3.0]}, index=pd.Index([0.0, 0.05, 0.10], name="x_Mo")
    )
    from presage.analysis.recipe_descriptors import _weighted_curves

    weights = np.array([[0.5, 0.25, 0.25]])
    values, coverage = _weighted_curves(weights, curves)
    # Only the covered 0.75 of the weight participates; the gap is not zero.
    assert coverage[0, 0] == pytest.approx(0.75)
    assert values[0, 0] == pytest.approx((0.5 * 1.0 + 0.25 * 3.0) / 0.75)

    thin = np.array([[0.1, 0.8, 0.1]])
    values, coverage = _weighted_curves(thin, curves)
    assert coverage[0, 0] == pytest.approx(0.2)
    assert coverage[0, 0] < MIN_KERNEL_COVERAGE
    assert np.isnan(values[0, 0])


def test_family_balancing_resists_a_numerous_family():
    """One family with many rows must not outvote a sparse one."""
    rows = pd.DataFrame(
        {
            "value": [10.0] * 99 + [0.0],
            "family": ["crowded"] * 99 + ["sparse"],
        }
    )
    assert aggregate(rows, "value", "mean") == pytest.approx(9.9)
    assert aggregate(rows, "value", "family_balanced_mean") == pytest.approx(5.0)


def test_softmin_leans_toward_the_most_favourable_state():
    rows = pd.DataFrame({"value": [-1.0, 0.0], "facet_label": ["a", "b"]})
    kt = BOLTZMANN_eV_per_K * SOFTMIN_T_K
    weights = np.exp(-(np.array([-1.0, 0.0]) - -1.0) / kt)
    expected = float((np.array([-1.0, 0.0]) * weights).sum() / weights.sum())
    assert aggregate(rows, "value", "softmin") == pytest.approx(expected)
    assert aggregate(rows, "value", "softmin") < aggregate(rows, "value", "mean")


def test_a_spread_needs_more_than_one_sample():
    rows = pd.DataFrame({"value": [1.0]})
    assert math.isnan(aggregate(rows, "value", "spread"))


# --- 11-14: contract safety ------------------------------------------------


def test_incompatible_added_stoichiometries_are_never_pooled(inputs):
    descriptors = pd.read_csv(inputs["descriptors"])
    geometry = pd.read_csv(inputs["geometry"])
    basis = build_composition_basis(
        descriptors=descriptors, geometry=geometry, support=SUPPORT
    )
    h_only = basis.curves.loc[0.20, "oc25_raw_attachment_H1__facet_balanced_mean"]
    o_only = basis.curves.loc[0.20, "oc25_raw_attachment_O1__facet_balanced_mean"]
    assert h_only == pytest.approx(-0.30)
    assert o_only == pytest.approx(-3.00)
    # The pooled mean would have been -1.65; it appears nowhere.
    for column in basis.curves.columns:
        value = basis.curves.loc[0.20, column]
        if pd.notna(value):
            assert value != pytest.approx(-1.65)


def test_omat_and_oc25_never_meet_in_one_descriptor(inputs):
    result = _build(inputs)
    registry = result.registry
    energy_families = registry[
        registry["descriptor_family"].isin(
            ["composition_weighted_atomistic", "atomistic_recipe_interaction"]
        )
    ]
    # Every atomistic descriptor comes from exactly ONE base feature, which
    # comes from exactly one task; there is no cross-task arithmetic at all.
    assert energy_families["source_task"].dropna().isin(["omat", "oc25"]).all()
    for base in energy_families["atomistic_base_feature"].dropna().unique():
        tasks = energy_families[
            energy_families["atomistic_base_feature"] == base
        ]["source_task"].dropna().unique()
        assert len(tasks) <= 1


def test_qc_and_indexing_values_are_excluded(inputs):
    result = _build(inputs)
    joined = " ".join(result.registry["column_name"])
    assert "final_max_force" not in joined
    assert "structural_total_metal_x_Mo" not in joined


def test_geometry_diagnostic_columns_are_excluded(inputs):
    from presage.analysis.features import DIAGNOSTIC_COLUMNS

    result = _build(inputs)
    joined = " ".join(result.registry["column_name"])
    for name, _note in DIAGNOSTIC_COLUMNS:
        assert name not in joined, name


def test_refused_stage_f_rows_are_never_used(inputs):
    descriptors = pd.read_csv(inputs["descriptors"])
    basis = build_composition_basis(
        descriptors=descriptors,
        geometry=pd.read_csv(inputs["geometry"]),
        support=SUPPORT,
    )
    values = basis.curves["omat_mixing_energy__family_balanced_mean"].dropna()
    assert (values <= 0).all()
    assert 999.0 not in set(values)


# --- relative_only may stand alone, but must never be multiplied ----------
#
# A(r) = A_physical(r) + C with C unknown. Harmless under comparison; under
# multiplication it becomes A_physical*g + C*g, and the second term varies
# from experiment to experiment purely because of an unknown reference.


def test_relative_only_descriptors_still_exist_standalone(inputs):
    result = _build(inputs)
    registry = result.registry
    relative = registry[registry["safety_class"] == "relative_only"]
    assert not relative.empty
    assert set(relative["descriptor_family"]) == {"composition_weighted_atomistic"}
    # The stoichiometry split itself survives: separate H and O descriptors.
    bases = set(relative["atomistic_base_feature"])
    assert any("raw_attachment_H1" in base for base in bases)
    assert any("raw_attachment_O1" in base for base in bases)


def test_no_interaction_multiplies_a_relative_only_descriptor(inputs):
    result = _build(inputs)
    registry = result.registry
    interactions = registry[
        registry["descriptor_family"] == "atomistic_recipe_interaction"
    ]
    assert not interactions.empty
    assert not (
        interactions["safety_class"].isin(MULTIPLICATION_UNSAFE_SAFETY_CLASSES)
    ).any()


def test_no_accessibility_transform_uses_a_relative_only_feature(inputs):
    result = _build(inputs)
    registry = result.registry
    accessibility = registry[
        registry["descriptor_family"] == "thermodynamic_accessibility"
    ]
    assert not (
        accessibility["safety_class"].isin(MULTIPLICATION_UNSAFE_SAFETY_CLASSES)
    ).any()


def test_no_joint_score_depends_on_a_relative_only_curve(inputs):
    result = _build(inputs)
    joint = result.registry[result.registry["is_joint_score"]]
    assert not (
        joint["safety_class"].isin(MULTIPLICATION_UNSAFE_SAFETY_CLASSES)
    ).any()
    # And a joint template that DID name one would be refused, not emitted.
    from presage.analysis.recipe_descriptors import MULTIPLICATION_EXCLUSION_REASON

    assert "experiment-dependent" in MULTIPLICATION_EXCLUSION_REASON


def test_reference_safe_volmer_keeps_its_recipe_interactions(inputs):
    """The fix must not catch the reference-safe HER reaction proxies."""
    result = _build(inputs)
    registry = result.registry
    interactions = registry[
        registry["descriptor_family"] == "atomistic_recipe_interaction"
    ]
    volmer = interactions[
        interactions["atomistic_base_feature"].astype(str).str.contains("volmer")
    ]
    assert not volmer.empty
    assert set(volmer["safety_class"]) == {"reference_safe"}
    assert "oc25_dry_volmer_reaction_energy" in set(
        volmer["atomistic_base_feature"]
    )
    # ...including the thermoneutral-closeness transforms of those energies.
    closeness = volmer[
        volmer["atomistic_base_feature"].astype(str).str.contains("closeness")
    ]
    assert not closeness.empty


def test_the_exclusion_is_keyed_on_safety_class_not_feature_names():
    assert multiplication_safe("reference_safe")
    assert multiplication_safe("task_consistent_proxy")
    assert multiplication_safe("geometric_measurement")
    assert not multiplication_safe("relative_only")
    # A future relative_only feature inherits the protection for free.
    assert "relative_only" in MULTIPLICATION_UNSAFE_SAFETY_CLASSES


def test_the_manifest_states_the_multiplication_policy(inputs):
    manifest = _build(inputs).manifest
    assert manifest["multiplication_unsafe_safety_classes"] == ["relative_only"]
    assert "additive reference" in manifest["multiplication_exclusion_reason"]


# --- 15-18: exact operator arithmetic --------------------------------------


def _variables(inputs):
    return resolve_recipe_variables(load_recipe_table(inputs["experiments"])).frame


def test_thermoneutral_closeness_is_exact(inputs):
    descriptors = pd.read_csv(inputs["descriptors"])
    basis = build_composition_basis(
        descriptors=descriptors,
        geometry=pd.read_csv(inputs["geometry"]),
        support=SUPPORT,
    )
    # At x = 0.00 the dry Volmer reaction energy is -0.5 eV by construction.
    raw = basis.curves.loc[0.0, "oc25_dry_volmer_reaction_energy__facet_balanced_mean"]
    assert raw == pytest.approx(-0.5)
    for tau in (0.25, 0.50, 1.00):
        tag = f"{tau:.2f}".replace(".", "p")
        column = (
            f"oc25_dry_volmer_thermoneutral_closeness_tau{tag}"
            "__facet_balanced_mean"
        )
        assert basis.curves.loc[0.0, column] == pytest.approx(math.exp(-0.5 / tau))


def test_arrhenius_factors_are_exact(inputs):
    variables = _variables(inputs)
    scalars = recipe_scalars(variables)
    temperature = 60.0 + CELSIUS_TO_KELVIN
    row = variables.index[variables["experiment_id"] == "E1"][0]
    assert variables.loc[row, "deposition_T_K"] == pytest.approx(temperature)
    for barrier, key in (
        (0.10, "arrhenius_mobility_Ea0p1"),
        (1.00, "arrhenius_mobility_Ea1"),
    ):
        expected = math.exp(-barrier / (BOLTZMANN_eV_per_K * temperature))
        assert scalars[key].values[row] == pytest.approx(expected)


def test_mobility_dose_and_burial_proxies_are_exact(inputs):
    variables = _variables(inputs)
    scalars = recipe_scalars(variables)
    row = variables.index[variables["experiment_id"] == "E1"][0]
    mobility = scalars["arrhenius_mobility_Ea0p25"].values[row]
    assert scalars["mobility_dose_proxy_Ea0p25"].values[row] == pytest.approx(
        1000.0 * mobility
    )
    assert scalars["burial_to_mobility_proxy_Ea0p25"].values[row] == pytest.approx(
        100.0 / mobility
    )
    assert scalars["mobility_to_arrival_proxy_Ea0p25"].values[row] == pytest.approx(
        mobility / 100.0
    )
    assert scalars["electrical_throughput_proxy"].values[row] == pytest.approx(
        100.0 * 1000.0
    )
    assert scalars["abs_charge_C"].values[row] == pytest.approx(100.0)


def test_an_interaction_is_exactly_the_product_of_its_factors(inputs):
    result = _build(inputs)
    row = result.matrix[result.matrix["experiment_id"] == "E1"].iloc[0]
    base = "atom__omat_mixing_energy__family_balanced_mean__k_a1_s0p1"
    scalar = "recipe__arrhenius_mobility_Ea0p25"
    product = f"{base}__x_arrhenius_mobility_Ea0p25"
    assert row[product] == pytest.approx(row[base] * row[scalar], rel=1e-12)


def test_the_temperature_and_time_fallbacks_are_recorded(inputs):
    table = load_recipe_table(inputs["experiments"])
    variables = resolve_recipe_variables(table)
    sources = variables.sources["deposition_T_K"].source.tolist()
    # E2 has no realized temperature, so it falls through to the setpoint.
    assert "deposition_temperature_target_c" in sources
    assert "temp_electrolyte_c_mean" in sources
    duration = variables.sources["deposition_time_s"].source.tolist()
    assert "deposition_time_expected_potentiostat_s" in duration


def test_voltage_never_enters_an_energy_valued_interaction(inputs):
    result = _build(inputs)
    voltage_rows = result.registry[
        result.registry["recipe_operator"] == "abs_deposition_voltage_V"
    ]
    interactions = voltage_rows[
        voltage_rows["descriptor_family"] == "atomistic_recipe_interaction"
    ]
    assert set(interactions["atomistic_group"]) <= {"adsorbate_geometry"}


# --- 19-23: registry, dedup, determinism -----------------------------------


def test_proportional_groups_include_sign_reversals():
    """A sign flip is the same information and the same test."""
    from presage.analysis.recipe_descriptors import _proportional_groups

    matrix = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "minus_two_x": [-2.0, -4.0, -6.0],
            "unrelated": [1.0, 0.0, 5.0],
        }
    )
    groups = _proportional_groups(matrix, ["x", "minus_two_x", "unrelated"])
    members = {frozenset([canonical, *rest]) for canonical, rest in groups.items()}
    assert frozenset({"x", "minus_two_x"}) in members
    assert all("unrelated" not in group for group in members)


def test_the_proportional_group_note_does_not_claim_positivity(inputs):
    manifest = _build(inputs).manifest
    note = manifest["proportional_groups_note"]
    assert "sign reversal" in note
    assert "positive multiples" not in note


def test_descriptor_ids_are_deterministic_and_definition_based():
    first = DescriptorRecord(column_name="a", descriptor_family="f", formula="x")
    same = DescriptorRecord(column_name="a", descriptor_family="f", formula="x")
    different = DescriptorRecord(column_name="a", descriptor_family="f", formula="y")
    assert first.descriptor_id == same.descriptor_id
    assert first.descriptor_id != different.descriptor_id


def test_the_registry_covers_every_matrix_column(inputs):
    result = _build(inputs)
    identity = ("experiment_id", "campaign")
    columns = [c for c in result.matrix.columns if c not in identity]
    assert sorted(columns) == sorted(result.registry["column_name"])
    assert result.registry["descriptor_id"].is_unique
    for field in ("formula", "physical_rationale", "missingness_rule"):
        assert result.registry[field].astype(str).str.len().gt(0).all()


def test_duplicate_columns_collapse_to_one_canonical_descriptor(inputs):
    result = _build(inputs)
    assert result.manifest["n_descriptors_after_dedup"] < result.manifest[
        "n_descriptors_before_dedup"
    ]
    aliases = result.registry["aliases"].map(json.loads)
    collapsed = [a for a in aliases if a]
    assert collapsed, "the synthetic grammar should collapse at least one pair"
    flat = [name for group in collapsed for name in group]
    assert len(flat) == len(set(flat))
    assert not set(flat) & set(result.registry["column_name"])


def test_no_outcome_name_appears_anywhere_in_the_output(inputs):
    result = _build(inputs)
    for column in result.matrix.columns:
        assert not looks_like_outcome(column), column
    for column in result.registry["column_name"]:
        assert not looks_like_outcome(column), column
    assert "eta" not in " ".join(result.matrix.columns).lower().split("_")


def test_the_factory_is_deterministic(inputs):
    first = _build(inputs)
    second = _build(inputs)
    pd.testing.assert_frame_equal(first.matrix, second.matrix)
    pd.testing.assert_frame_equal(first.registry, second.registry)
    a = dict(first.manifest)
    b = dict(second.manifest)
    a.pop("generated_at")
    b.pop("generated_at")
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(
        b, sort_keys=True, default=str
    )


def test_csv_and_parquet_agree(inputs, tmp_path):
    result = _build(inputs)
    output = tmp_path / "out"
    write_recipe_descriptors(result, output)
    csv = pd.read_csv(output / "experiment_descriptors.csv")
    parquet = pd.read_parquet(output / "experiment_descriptors.parquet")
    assert list(csv.columns) == list(parquet.columns)
    assert len(csv) == len(parquet)
    numeric = [c for c in csv.columns if c not in ("experiment_id", "campaign")]
    np.testing.assert_allclose(
        csv[numeric].to_numpy(dtype=float),
        parquet[numeric].to_numpy(dtype=float),
        rtol=1e-9,
        atol=0,
        equal_nan=True,
    )


# --- 24-27: manifest, provisional flag, cap, CLI ---------------------------


def test_the_manifest_asserts_the_anti_leakage_flags(inputs):
    result = _build(inputs)
    manifest = result.manifest
    assert manifest["experiment_outcomes_read"] is False
    assert manifest["her_performance_labels_used"] is False
    assert manifest["descriptor_selection_used_outcomes"] is False
    assert manifest["models_fitted"] is False
    assert manifest["uma_calculations_performed"] is False
    assert manifest["selection_performed"] == "none"
    assert manifest["dimensionality_reduction_performed"] == "none"
    assert manifest["outcome_like_columns_in_source"] == []


def test_the_manifest_records_the_frozen_grids_and_sources(inputs):
    manifest = _build(inputs).manifest
    assert manifest["alpha_grid"] == list(ALPHA_GRID)
    assert manifest["sigma_grid"] == list(SIGMA_GRID)
    assert manifest["min_kernel_coverage"] == MIN_KERNEL_COVERAGE
    assert manifest["temperature_source_policy"][0] == "temp_electrolyte_c_mean"
    assert manifest["experiment_table_sha256"]
    assert manifest["geometry_features_sha256"]
    assert manifest["composition_support_sha256"]
    assert manifest["resolved_source_counts"]["deposition_T_K"]


@pytest.mark.parametrize("provisional", [True, False])
def test_the_provisional_flag_is_explicit_input_never_inferred(inputs, provisional):
    result = _build(inputs, provisional_pending_layer_repair=provisional)
    assert (
        result.manifest["provisional_due_to_pending_layer_repair"] is provisional
    )


def test_the_hard_cap_refuses_rather_than_truncating(inputs, monkeypatch):
    import presage.analysis.recipe_descriptors as module
    from presage.analysis.recipe_descriptors import DescriptorContractError

    monkeypatch.setattr(module, "HARD_DESCRIPTOR_CAP", 10)
    with pytest.raises(DescriptorContractError) as raised:
        _build(inputs)
    assert "hard cap" in str(raised.value)
    assert "never truncate" in str(raised.value)


def test_interaction_kernels_are_a_declared_subset():
    full = {k.key for k in composition_kernels()}
    subset = {k.key for k in interaction_kernels()}
    assert subset < full
    assert "uniform" in subset
    assert all(k.alpha in (None, 1.0, 0.25, 4.0) for k in interaction_kernels())


def test_the_cli_builds_and_prints_a_compact_summary(inputs, tmp_path):
    output = tmp_path / "cli"
    result = runner.invoke(
        app,
        [
            "analysis",
            "build-recipe-descriptors",
            "--experiments",
            str(inputs["experiments"]),
            "--descriptors",
            str(inputs["descriptors"]),
            "--geometry",
            str(inputs["geometry"]),
            "--composition-support",
            str(inputs["support"]),
            "--output",
            str(output),
            "--provisional-pending-layer-repair",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "descriptors after dedup" in result.output
    assert "No outcome was read" in result.output
    assert len(result.output.splitlines()) < 30
    for name in (
        "experiment_descriptors.csv",
        "experiment_descriptors.parquet",
        "descriptor_registry.csv",
        "descriptor_registry.json",
        "recipe_descriptor_manifest.json",
        "recipe_descriptor_issues.csv",
    ):
        assert (output / name).is_file(), name
    manifest = json.loads((output / "recipe_descriptor_manifest.json").read_text())
    assert manifest["provisional_due_to_pending_layer_repair"] is True
    assert manifest["output_sha256"]


def test_the_cli_refuses_a_table_carrying_an_outcome(inputs, tmp_path):
    leaky = _experiment_table(
        tmp_path / "leaky.csv", extra={"eta_100": [1.0, 2.0, 3.0]}
    )
    result = runner.invoke(
        app,
        [
            "analysis",
            "build-recipe-descriptors",
            "--experiments",
            str(leaky),
            "--descriptors",
            str(inputs["descriptors"]),
            "--geometry",
            str(inputs["geometry"]),
            "--composition-support",
            str(inputs["support"]),
            "--output",
            str(tmp_path / "refused"),
        ],
    )
    assert result.exit_code == 1
