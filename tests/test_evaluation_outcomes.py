"""eta100 extraction: the frozen definition, its arithmetic, and its refusals.

Entirely synthetic. The real CatBot traces are never read here, and the
extraction is never run against them in this branch.

The definition under test:

    I_target    = -0.100 A/cm^2 * 0.975 cm^2 = -0.0975 A
    E_RHE       = raw Working Electrode Voltage [V]   (recorded shift 0.0)
    E_corrected = E_raw - I_target*Rs = E_raw + 0.0975*Rs
    eta100_mV   = abs(E_corrected) * 1000
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from presage.evaluation import outcomes as oc


def _semantics(**overrides: object) -> oc.Eta100Semantics:
    payload = {
        "established": True,
        "electrode_area_cm2": 0.975,
        "which_linear_sweep": "first_pre_stability",
        "rhe_reference_convention": "explicit_recorded_shift_must_be_zero",
        "ir_correction": "catbot_historical_first_geis_rs",
    }
    payload.update(overrides)
    return oc.Eta100Semantics.from_config(payload)


# A clean EIS spectrum: Im = -Im_Z falls linearly through zero at Re_Z = Rs.
def _eis_rows(step_start: int, rs: float, slope: float = 2.0, n: int = 12):
    rows = []
    for i in range(n):
        re = rs - 0.05 + 0.01 * i
        im_true = slope * (re - rs)  # Im, zero exactly at Re_Z = rs
        rows.append(
            {
                "Step name": oc.EIS_STEP_NAME,
                "Step number": step_start + i,
                "Working Electrode Voltage [V]": np.nan,
                "Current [A]": np.nan,
                "Re_Z": re,
                "Im_Z": -im_true,  # stored convention: Im = -Im_Z
            }
        )
    return rows


def _sweep_rows(step: int, currents, potentials):
    return [
        {
            "Step name": oc.HER_SWEEP_STEP_NAME,
            "Step number": step,
            "Working Electrode Voltage [V]": e,
            "Current [A]": i,
            "Re_Z": np.nan,
            "Im_Z": np.nan,
        }
        for i, e in zip(currents, potentials, strict=True)
    ]


def _write_trace(
    path: Path,
    *,
    rs: float = 0.30,
    currents=(0.0, -0.05, -0.15),
    potentials=(0.0, -0.20, -0.40),
    n_sweeps: int = 2,
    include_eis: bool = True,
    sweep_step_name: str | None = None,
) -> str:
    rows: list[dict] = [
        {
            "Step name": "Open Circuit Potential",
            "Step number": 1,
            "Working Electrode Voltage [V]": 0.0,
            "Current [A]": 0.0,
            "Re_Z": np.nan,
            "Im_Z": np.nan,
        }
    ]
    if include_eis:
        rows += _eis_rows(2, rs)
    name = sweep_step_name or oc.HER_SWEEP_STEP_NAME
    first = [
        {**r, "Step name": name} for r in _sweep_rows(100, currents, potentials)
    ]
    rows += first
    if n_sweeps > 1:
        # A DIFFERENT post-stability sweep. Picking it would change eta100,
        # so these tests can tell which one was used.
        rows += [{"Step name": "Cyclic Voltammetry", "Step number": 150,
                  "Working Electrode Voltage [V]": 0.0, "Current [A]": 0.0,
                  "Re_Z": np.nan, "Im_Z": np.nan}]
        rows += _sweep_rows(200, (0.0, -0.05, -0.15), (0.0, -0.80, -0.99))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_experiments(path: Path, records: list[dict[str, object]]) -> Path:
    frame = pd.DataFrame(records)
    for column in oc.REQUIRED_EXPERIMENT_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame.to_csv(path, index=False)
    return path


@pytest.fixture
def synthetic(tmp_path):
    legacy = tmp_path / "legacy"
    relative = "camp/exp1/Testing_data_exp1.csv"
    digest = _write_trace(legacy / relative)
    experiments = _write_experiments(
        tmp_path / "experiments.csv",
        [
            {
                "presage_experiment_id": "E1",
                "campaign": "C1",
                "testing_csv_relative_path": relative,
                "testing_csv_sha256": digest,
                "testing_protocol": "testing_protocol_Ni_Mo",
                "reference_shift_vs_RHE_mV": 0.0,
            },
            {
                "presage_experiment_id": "E2",
                "campaign": "C1",
                "testing_csv_relative_path": None,
                "testing_csv_sha256": None,
                "testing_protocol": "testing_protocol_Ni_Mo",
                "reference_shift_vs_RHE_mV": 0.0,
            },
        ],
    )
    return {
        "legacy": legacy,
        "experiments": experiments,
        "relative": relative,
        "digest": digest,
        "tmp": tmp_path,
    }


def _extract(synthetic, **kwargs):
    return oc.extract_outcomes(
        experiments_path=kwargs.pop("experiments_path", synthetic["experiments"]),
        legacy_root=kwargs.pop("legacy_root", synthetic["legacy"]),
        semantics=kwargs.pop("semantics", _semantics()),
    )


# --- The frozen constants ---------------------------------------------------


def test_the_target_current_is_the_area_times_the_target_density():
    assert oc.ELECTRODE_AREA_CM2 == 0.975
    assert oc.TARGET_CURRENT_DENSITY_mA_CM2 == -100.0
    # -0.100 A/cm^2 * 0.975 cm^2, cathodic.
    assert oc.TARGET_CURRENT_A == pytest.approx(-0.0975)
    assert oc.TARGET_CURRENT_A == pytest.approx(
        oc.TARGET_CURRENT_DENSITY_mA_CM2 / 1000.0 * oc.ELECTRODE_AREA_CM2
    )


def test_the_area_is_never_applied_twice(synthetic):
    """The raw CSV already records TOTAL current."""
    result = _extract(synthetic)
    row = result.outcomes[result.outcomes["experiment_id"] == "E1"].iloc[0]
    assert row["target_current_A"] == pytest.approx(-0.0975)
    # The historical double-area bug would have targeted -0.0975*0.975.
    assert row["target_current_A"] != pytest.approx(-0.0975 * 0.975)


def test_a_config_requesting_a_different_definition_is_refused():
    with pytest.raises(oc.OutcomeSemanticsUndetermined, match="which_linear_sweep"):
        _semantics(which_linear_sweep="post_stability").require_implemented()
    with pytest.raises(oc.OutcomeSemanticsUndetermined, match="electrode_area_cm2"):
        _semantics(electrode_area_cm2=1.0).require_implemented()
    with pytest.raises(oc.OutcomeSemanticsUndetermined):
        oc.Eta100Semantics.from_config({"established": False}).require_implemented()
    _semantics().require_implemented()  # the shipped contract agrees


# --- The historical Rs estimator --------------------------------------------


def test_rs_recovers_the_real_axis_intercept_exactly():
    """Im = -Im_Z crosses zero at Re_Z = Rs, so -b/a must return it."""
    rs_true = 0.30
    frame = pd.DataFrame(_eis_rows(1, rs_true, slope=2.0, n=12))
    rs, diagnostics = oc.estimate_series_resistance(
        frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
    )
    assert rs == pytest.approx(rs_true, abs=1e-4)
    assert diagnostics["rs_rule"] == "real_axis_intercept"
    assert diagnostics["rs_n_points_fitted"] == oc.N_EIS_FIT_POINTS
    assert diagnostics["rs_fit_slope"] == pytest.approx(2.0, abs=1e-3)


def test_the_fit_uses_signed_im_so_the_intercept_is_reachable():
    """Fitting folded abs(Im) would collapse a straddling spectrum to the
    shallow-slope fallback and make Rs = -b/a unreachable."""
    frame = pd.DataFrame(_eis_rows(1, 0.30, slope=2.0, n=12))
    _rs, diagnostics = oc.estimate_series_resistance(
        frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
    )
    assert diagnostics["rs_rule"] == "real_axis_intercept"


def test_rs_uses_the_historical_minus_im_z_convention():
    """Flipping the stored Im_Z sign must not move the intercept."""
    frame = pd.DataFrame(_eis_rows(1, 0.25, slope=3.0, n=14))
    forward = oc.estimate_series_resistance(
        frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
    )[0]
    flipped = oc.estimate_series_resistance(
        frame["Re_Z"].to_numpy(), -frame["Im_Z"].to_numpy()
    )[0]
    assert forward == pytest.approx(flipped, abs=1e-6)


def test_rs_keeps_only_points_below_the_re_z_ceiling():
    good = _eis_rows(1, 0.30, n=10)
    far = [
        {**r, "Re_Z": 5.0 + i, "Im_Z": 0.0}
        for i, r in enumerate(_eis_rows(20, 0.3, n=6))
    ]
    frame = pd.DataFrame(good + far)
    rs, diagnostics = oc.estimate_series_resistance(
        frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
    )
    # The six far points sit at Im = 0 and would dominate the selection if
    # the Re_Z < 0.7 filter were not applied first.
    assert diagnostics["rs_n_points_considered"] == 10
    assert rs == pytest.approx(0.30, abs=1e-3)


def test_rs_selects_the_ten_points_nearest_zero_imaginary_part():
    frame = pd.DataFrame(_eis_rows(1, 0.30, slope=2.0, n=40))
    _rs, diagnostics = oc.estimate_series_resistance(
        frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
    )
    assert diagnostics["rs_n_points_considered"] == 40
    assert diagnostics["rs_n_points_fitted"] == 10


def test_rs_falls_back_to_the_mean_when_the_slope_is_too_shallow():
    """|a| < 0.5 means the line barely intercepts; use mean(Re_Z)."""
    rows = _eis_rows(1, 0.30, slope=0.0, n=10)  # Im identically zero
    frame = pd.DataFrame(rows)
    rs, diagnostics = oc.estimate_series_resistance(
        frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
    )
    assert diagnostics["rs_rule"] == "mean_re_z_shallow_slope"
    assert abs(diagnostics["rs_fit_slope"]) < oc.MIN_SLOPE_FOR_INTERCEPT
    assert rs == pytest.approx(float(np.mean(frame["Re_Z"].to_numpy())))


def test_rs_refuses_rather_than_returning_zero_when_there_are_too_few_points():
    frame = pd.DataFrame(_eis_rows(1, 0.30, n=4))
    with pytest.raises(oc.SeriesResistanceError, match="only 4 EIS points"):
        oc.estimate_series_resistance(
            frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
        )


def test_rs_refuses_a_nonphysical_estimate():
    # An intercept at negative Re_Z is not a physical series resistance.
    frame = pd.DataFrame(_eis_rows(1, -0.40, slope=2.0, n=12))
    with pytest.raises(oc.SeriesResistanceError, match="nonphysical"):
        oc.estimate_series_resistance(
            frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
        )


def test_rs_is_deterministic():
    frame = pd.DataFrame(_eis_rows(1, 0.33, slope=1.7, n=20))
    first = oc.estimate_series_resistance(
        frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
    )
    second = oc.estimate_series_resistance(
        frame["Re_Z"].to_numpy(), frame["Im_Z"].to_numpy()
    )
    assert first[0] == second[0]
    assert first[1] == second[1]


def test_the_perpendicular_cost_is_the_point_line_distance():
    # The line y = x (a=1, b=0); the point (0, 1) sits 1/sqrt(2) away.
    cost = oc._perpendicular_cost(
        np.array([1.0, 0.0]), np.array([0.0]), np.array([1.0])
    )
    assert cost == pytest.approx(1.0 / np.sqrt(2.0))


# --- Interpolation at the target current -------------------------------------


def test_interpolation_at_the_target_current_is_exact():
    # -0.0975 A sits 95% of the way from -0.05 to -0.15 A.
    current = np.array([0.0, -0.05, -0.15])
    potential = np.array([0.0, -0.20, -0.40])
    value, bracket = oc.interpolate_potential_at_current(
        current, potential, oc.TARGET_CURRENT_A
    )
    weight = (-0.0975 - -0.05) / (-0.15 - -0.05)
    assert weight == pytest.approx(0.475)
    assert bracket["bracket_weight"] == pytest.approx(0.475)
    assert value == pytest.approx(-0.20 + 0.475 * (-0.40 - -0.20))
    assert value == pytest.approx(-0.295)


def test_interpolation_lands_exactly_on_a_measured_sample():
    value, bracket = oc.interpolate_potential_at_current(
        np.array([0.0, -0.0975, -0.2]), np.array([0.0, -0.31, -0.5]),
        oc.TARGET_CURRENT_A,
    )
    assert value == pytest.approx(-0.31)
    assert bracket["bracket_weight"] == pytest.approx(0.0)
    assert bracket["bracket_lower_current_A"] == pytest.approx(-0.0975)


def test_interpolation_refuses_to_extrapolate():
    with pytest.raises(ValueError, match="never brackets"):
        oc.interpolate_potential_at_current(
            np.array([0.0, -0.01, -0.02]), np.array([0.0, -0.1, -0.2]),
            oc.TARGET_CURRENT_A,
        )


def test_multiple_target_crossings_are_counted():
    current = np.array([0.0, -0.2, -0.05, -0.2])
    assert len(oc.find_target_brackets(current, oc.TARGET_CURRENT_A)) == 3
    assert len(oc.find_target_brackets(np.array([0.0, -0.2]), oc.TARGET_CURRENT_A)) == 1


# --- Step-group ordering -----------------------------------------------------


def test_step_groups_are_contiguous_runs_in_recorded_order():
    trace = pd.DataFrame(
        {
            "Step name": ["A", "B", "B", "A", "B", "B", "B"],
            "Step number": [1, 2, 3, 4, 5, 6, 7],
        }
    )
    groups = oc.ordered_step_groups(trace, "B")
    assert len(groups) == 2
    np.testing.assert_array_equal(groups[0], [1, 2])
    np.testing.assert_array_equal(groups[1], [4, 5, 6])


def test_a_multi_step_eis_block_is_one_group(synthetic):
    """A GEIS spectrum is written as many consecutive one-frequency steps."""
    trace = pd.read_csv(synthetic["legacy"] / synthetic["relative"])
    assert len(oc.ordered_step_groups(trace, oc.EIS_STEP_NAME)) == 1
    assert len(oc.ordered_step_groups(trace, oc.HER_SWEEP_STEP_NAME)) == 2


# --- End to end ---------------------------------------------------------------


def test_eta100_is_the_ir_corrected_magnitude_and_uses_the_first_sweep(synthetic):
    result = _extract(synthetic)
    row = result.outcomes[result.outcomes["experiment_id"] == "E1"].iloc[0]
    assert row["status"] == "ok"
    # First sweep -> E_raw = -0.295 V (see the interpolation test above).
    assert row["e_raw_V"] == pytest.approx(-0.295)
    assert row["rs_ohm"] == pytest.approx(0.30, abs=1e-4)
    # E_corrected = E_raw - I*Rs = -0.295 + 0.0975*0.30
    expected_corrected = -0.295 + 0.0975 * row["rs_ohm"]
    assert row["e_corrected_V"] == pytest.approx(expected_corrected)
    assert row["eta100_mV"] == pytest.approx(abs(expected_corrected) * 1000.0)
    assert row["eta100_mV"] == pytest.approx(265.75, abs=0.05)
    # The POST-stability sweep would have given ~ -0.89 V; it was not used.
    assert row["eta100_mV"] < 500.0
    assert row["n_her_sweep_groups"] == 2


def test_the_ir_correction_moves_the_potential_toward_zero(synthetic, tmp_path):
    """I is cathodic, so -I*Rs is positive and reduces the overpotential."""
    plain = _extract(synthetic)
    row = plain.outcomes.iloc[0]
    assert row["e_corrected_V"] > row["e_raw_V"]
    assert row["eta100_mV"] < abs(row["e_raw_V"]) * 1000.0


def test_provenance_is_recorded_for_an_audit(synthetic):
    result = _extract(synthetic)
    row = result.outcomes.iloc[0]
    assert row["testing_csv_sha256_observed"] == synthetic["digest"]
    for column in (
        "bracket_lower_current_A",
        "bracket_upper_current_A",
        "bracket_lower_potential_V",
        "bracket_upper_potential_V",
        "bracket_weight",
        "rs_rule",
        "rs_fit_slope",
        "rs_n_points_fitted",
    ):
        assert pd.notna(row[column]), column
    assert result.manifest["eta100_definition"]["target_current_A"] == -0.0975


# --- Refusals -----------------------------------------------------------------


def test_a_missing_testing_file_is_an_issue_never_a_number(synthetic):
    result = _extract(synthetic)
    row = result.outcomes[result.outcomes["experiment_id"] == "E2"].iloc[0]
    assert row["status"] == "missing_testing_file"
    assert pd.isna(row["eta100_mV"])
    assert any(i.issue_code == "missing_testing_file" for i in result.issues)


def _single(tmp_path, legacy, relative, digest, **overrides):
    record = {
        "presage_experiment_id": "E1",
        "campaign": "C1",
        "testing_csv_relative_path": relative,
        "testing_csv_sha256": digest,
        "testing_protocol": "testing_protocol_Ni_Mo",
        "reference_shift_vs_RHE_mV": 0.0,
    }
    record.update(overrides)
    return _write_experiments(tmp_path / "one.csv", [record])


def test_a_hash_mismatch_is_refused(synthetic, tmp_path):
    experiments = _single(
        tmp_path, synthetic["legacy"], synthetic["relative"], "deadbeef" * 8
    )
    result = _extract(synthetic, experiments_path=experiments)
    assert result.outcomes.iloc[0]["status"] == "testing_file_hash_mismatch"


def test_an_all_digit_recorded_hash_is_still_compared(synthetic, tmp_path):
    experiments = _single(
        tmp_path, synthetic["legacy"], synthetic["relative"], "0" * 64
    )
    result = _extract(synthetic, experiments_path=experiments)
    assert result.outcomes.iloc[0]["status"] == "testing_file_hash_mismatch"


def test_an_absent_canonical_hash_is_refused_before_the_csv_is_parsed(
    synthetic, tmp_path
):
    """A testing CSV that exists on disk but carries no canonical hash to
    check against must never be trusted -- and must never even be parsed."""
    experiments = _single(
        tmp_path, synthetic["legacy"], synthetic["relative"], None
    )
    result = _extract(synthetic, experiments_path=experiments)
    row = result.outcomes.iloc[0]
    assert row["status"] == "missing_testing_file_hash"
    assert pd.isna(row["eta100_mV"])
    # The file WAS resolved and hashed for provenance, but never parsed:
    # every field that only exists after `pd.read_csv` on the trace is null.
    assert row["testing_csv_sha256_observed"] == synthetic["digest"]
    assert row["n_her_sweep_groups"] is None
    assert row["n_eis_groups"] is None
    assert any(
        i.issue_code == "missing_testing_file_hash" for i in result.issues
    )


def test_an_empty_string_recorded_hash_is_also_refused(synthetic, tmp_path):
    experiments = _single(
        tmp_path, synthetic["legacy"], synthetic["relative"], "   "
    )
    result = _extract(synthetic, experiments_path=experiments)
    assert result.outcomes.iloc[0]["status"] == "missing_testing_file_hash"


def test_missing_reference_metadata_is_refused_never_defaulted(synthetic, tmp_path):
    experiments = _single(
        tmp_path,
        synthetic["legacy"],
        synthetic["relative"],
        synthetic["digest"],
        reference_shift_vs_RHE_mV=None,
    )
    result = _extract(synthetic, experiments_path=experiments)
    assert result.outcomes.iloc[0]["status"] == "missing_reference_metadata"


def test_an_unsupported_reference_shift_is_refused(synthetic, tmp_path):
    experiments = _single(
        tmp_path,
        synthetic["legacy"],
        synthetic["relative"],
        synthetic["digest"],
        reference_shift_vs_RHE_mV=930.0,
    )
    result = _extract(synthetic, experiments_path=experiments)
    assert result.outcomes.iloc[0]["status"] == "unsupported_reference_shift"


def test_no_current_bracket_is_refused(tmp_path):
    legacy = tmp_path / "legacy"
    relative = "c/e/Testing_data_e.csv"
    digest = _write_trace(
        legacy / relative, currents=(0.0, -0.01, -0.02),
        potentials=(0.0, -0.1, -0.2), n_sweeps=1,
    )
    experiments = _single(tmp_path, legacy, relative, digest)
    result = oc.extract_outcomes(
        experiments_path=experiments, legacy_root=legacy, semantics=_semantics()
    )
    row = result.outcomes.iloc[0]
    assert row["status"] == "no_target_current_bracket"
    assert pd.isna(row["eta100_mV"])


def test_ambiguous_target_crossings_are_refused(tmp_path):
    legacy = tmp_path / "legacy"
    relative = "c/e/Testing_data_e.csv"
    digest = _write_trace(
        legacy / relative,
        currents=(0.0, -0.20, -0.05, -0.20),
        potentials=(0.0, -0.3, -0.2, -0.4),
        n_sweeps=1,
    )
    experiments = _single(tmp_path, legacy, relative, digest)
    result = oc.extract_outcomes(
        experiments_path=experiments, legacy_root=legacy, semantics=_semantics()
    )
    assert result.outcomes.iloc[0]["status"] == "ambiguous_target_crossings"
    assert result.outcomes.iloc[0]["n_target_crossings"] == 3


def test_a_missing_first_geis_group_is_refused(tmp_path):
    legacy = tmp_path / "legacy"
    relative = "c/e/Testing_data_e.csv"
    digest = _write_trace(legacy / relative, include_eis=False, n_sweeps=1)
    experiments = _single(tmp_path, legacy, relative, digest)
    result = oc.extract_outcomes(
        experiments_path=experiments, legacy_root=legacy, semantics=_semantics()
    )
    assert result.outcomes.iloc[0]["status"] == "missing_first_geis_group"


def test_an_unusable_eis_spectrum_is_refused_not_zeroed(tmp_path):
    """The historical runtime set Rs = 0 here; this refuses instead."""
    legacy = tmp_path / "legacy"
    relative = "c/e/Testing_data_e.csv"
    rows = [
        {
            "Step name": oc.EIS_STEP_NAME, "Step number": 2 + i,
            "Working Electrode Voltage [V]": np.nan, "Current [A]": np.nan,
            "Re_Z": 3.0 + i, "Im_Z": 0.1,  # all above the 0.7 ohm ceiling
        }
        for i in range(12)
    ] + _sweep_rows(100, (0.0, -0.05, -0.15), (0.0, -0.20, -0.40))
    (legacy / relative).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(legacy / relative, index=False)
    digest = hashlib.sha256((legacy / relative).read_bytes()).hexdigest()
    experiments = _single(tmp_path, legacy, relative, digest)
    result = oc.extract_outcomes(
        experiments_path=experiments, legacy_root=legacy, semantics=_semantics()
    )
    row = result.outcomes.iloc[0]
    assert row["status"] == "series_resistance_unavailable"
    assert pd.isna(row["eta100_mV"])
    assert pd.isna(row["rs_ohm"]) or row["rs_ohm"] is None


def test_a_missing_her_sweep_is_refused(tmp_path):
    legacy = tmp_path / "legacy"
    relative = "c/e/Testing_data_e.csv"
    digest = _write_trace(
        legacy / relative, n_sweeps=1, sweep_step_name="Cyclic Voltammetry"
    )
    experiments = _single(tmp_path, legacy, relative, digest)
    result = oc.extract_outcomes(
        experiments_path=experiments, legacy_root=legacy, semantics=_semantics()
    )
    assert result.outcomes.iloc[0]["status"] == "missing_her_sweep_step"


def test_a_file_absent_from_disk_is_reported(tmp_path):
    experiments = _single(tmp_path, tmp_path, "nowhere/T.csv", "deadbeef" * 8)
    result = oc.extract_outcomes(
        experiments_path=experiments,
        legacy_root=tmp_path / "legacy",
        semantics=_semantics(),
    )
    assert result.outcomes.iloc[0]["status"] == "testing_file_not_found"


# --- Protocol safety ----------------------------------------------------------


def test_an_unsupported_protocol_WITH_a_testing_csv_is_refused(synthetic, tmp_path):
    """The eta100 semantics were established for Ni-Mo protocols only. An
    experiment that DOES have a testing CSV under a different protocol must
    be refused rather than silently run through Ni-Mo semantics."""
    experiments = _single(
        tmp_path,
        synthetic["legacy"],
        synthetic["relative"],
        synthetic["digest"],
        testing_protocol="testing_protocol_Ni_Cr_upper_anodic_limit_0.4_n_scans_100",
    )
    result = _extract(synthetic, experiments_path=experiments)
    row = result.outcomes.iloc[0]
    assert row["status"] == "unsupported_testing_protocol"
    assert pd.isna(row["eta100_mV"])
    # Refused before the trace was ever parsed.
    assert row["n_her_sweep_groups"] is None
    assert any(
        i.issue_code == "unsupported_testing_protocol" for i in result.issues
    )


def test_the_upper_anodic_limit_ni_mo_variant_is_supported(synthetic, tmp_path):
    """The second Ni-Mo protocol label (176 vs 8 of the 185 experiments)
    must NOT be refused: only the non-Ni-Mo label is out of scope."""
    experiments = _single(
        tmp_path,
        synthetic["legacy"],
        synthetic["relative"],
        synthetic["digest"],
        testing_protocol="testing_protocol_Ni_Mo_upper_anodic_limit_0.4",
    )
    result = _extract(synthetic, experiments_path=experiments)
    assert result.outcomes.iloc[0]["status"] == "ok"


def test_a_ni_cr_experiment_with_no_testing_csv_stays_missing_testing_file(
    tmp_path,
):
    """A Ni-Cr label must not change the outcome for an experiment that has
    no testing CSV at all -- it stays exactly the same `missing_testing_file`
    refusal a Ni-Mo experiment with no CSV would get."""
    experiments = _write_experiments(
        tmp_path / "experiments.csv",
        [
            {
                "presage_experiment_id": "E1",
                "campaign": "C1",
                "testing_csv_relative_path": None,
                "testing_csv_sha256": None,
                "testing_protocol": (
                    "testing_protocol_Ni_Cr_upper_anodic_limit_0.4_n_scans_100"
                ),
                "reference_shift_vs_RHE_mV": 0.0,
            }
        ],
    )
    result = oc.extract_outcomes(
        experiments_path=experiments,
        legacy_root=tmp_path / "legacy",
        semantics=_semantics(),
    )
    row = result.outcomes.iloc[0]
    assert row["status"] == "missing_testing_file"
    assert row["status"] != "unsupported_testing_protocol"


# --- Writing and isolation -----------------------------------------------------


def test_extraction_is_deterministic(synthetic):
    first = _extract(synthetic).outcomes
    second = _extract(synthetic).outcomes
    pd.testing.assert_frame_equal(first, second)


def test_outputs_are_written_with_the_manifest_last(synthetic, tmp_path):
    result = _extract(synthetic)
    output = tmp_path / "out"
    manifest = oc.write_outcomes(result, output)
    for name in ("outcomes.csv", "outcome_issues.csv", "outcome_manifest.json"):
        assert (output / name).is_file()
    written = json.loads((output / "outcome_manifest.json").read_text())
    assert written["output_sha256"]
    assert manifest["n_valid_eta100"] == 1
    assert manifest["valid_eta100_by_campaign"] == {"C1": 1}
    frame = pd.read_csv(output / "outcomes.csv")
    # Provenance and the outcome only: no descriptor value may appear here.
    assert not any(
        c.startswith(("atom__", "recipe__", "joint__", "access__", "kernel__"))
        for c in frame.columns
    )


def test_the_manifest_records_the_frozen_definition(synthetic):
    definition = _extract(synthetic).manifest["eta100_definition"]
    assert definition["electrode_area_cm2"] == 0.975
    assert definition["target_current_A"] == -0.0975
    assert "first (pre-stability)" in definition["sweep_selection"]
    assert definition["rs_estimator"]["geis_group_index"] == 0
    assert definition["rs_estimator"]["re_z_max_ohm"] == 0.7
    assert definition["rs_estimator"]["n_fit_points"] == 10
    departures = definition["deliberate_departures_from_historical_code"]
    assert any("area" in d for d in departures)
    assert any("Rs = 0" in d for d in departures)


# --- CLI ---------------------------------------------------------------------


def test_extract_outcomes_cli_exits_zero_with_established_semantics(
    synthetic, tmp_path
):
    """Regression: a successful, established-semantics extraction wrote all
    three artifacts and then crashed post-write on a stale manifest key
    (`eta100_semantics_undetermined`), which schema v2 no longer has. The
    CLI must print its compact summary and exit 0."""
    from typer.testing import CliRunner

    from presage.cli import app

    runner = CliRunner()
    output = tmp_path / "cli_out"
    result = runner.invoke(
        app,
        [
            "evaluation",
            "extract-outcomes",
            "--experiments",
            str(synthetic["experiments"]),
            "--legacy-root",
            str(synthetic["legacy"]),
            "--config",
            "configs/evaluation_v1.yaml",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "PRESAGE outcome extraction" in result.output
    assert "eta100 was NOT computed" not in result.output
    assert (output / "outcome_manifest.json").is_file()
    manifest = json.loads((output / "outcome_manifest.json").read_text())
    assert manifest["eta100_semantics_established"] is True


def test_the_outcome_layer_imports_no_descriptor_construction_module():
    """The freeze is a property of the import graph, not just of git order."""
    import subprocess
    import sys

    probe = (
        "import sys, presage.evaluation.outcomes, presage.evaluation.statistics, "
        "presage.evaluation.report, presage.evaluation.cli;"
        "bad=[m for m in sys.modules if m.startswith(("
        "'presage.analysis','presage.campaign.materialize',"
        "'presage.campaign.produce','presage.ensemble'))];"
        "print(sorted(bad))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]", result.stdout
