"""Retrospective HER outcome extraction: eta100 from the raw testing trace.

SEPARATE FROM `presage.ingest` ON PURPOSE. That layer's contract states it
never computes a performance metric, and nothing here is imported by it or
by any descriptor-construction module. Outcomes enter the project here and
only here.

THE DEFINITION, PREREGISTERED
=============================

eta100 is the iR-corrected HER overpotential at |j| = 100 mA/cm^2 on the
AS-DEPOSITED catalyst. Every constant below was established from the CatBot
Ni-Mo protocol and the canonical PRESAGE provenance before any outcome value
was read, and none of it is inferred at runtime:

  area            A = 0.975 cm^2, fixed by the CatBot Ni-Mo protocol.
  target current  I = -100 mA/cm^2 * 0.975 cm^2 = -0.0975 A, cathodic.
                  The raw CSV records total `Current [A]`, so the target is
                  applied in amperes directly -- the area is NOT applied a
                  second time.
  sweep           the FIRST (pre-stability) `Potential Linear Sweep` group.
                  PRESAGE's descriptors describe the synthesized film, so
                  initial activity is the primary outcome. The second,
                  post-stability sweep is a different scientific quantity
                  and is deliberately not extracted here.
  reference       the canonical table records
                  `reference_shift_vs_RHE_mV = 0.0` explicitly, so
                  E_RHE = raw `Working Electrode Voltage [V]`. The field
                  must be PRESENT; a missing one is refused, never defaulted.
  iR              Rs from the FIRST `Galvanostatic EIS` group via the
                  historical CatBot estimator (see
                  `estimate_series_resistance`), then
                  E_corrected = E_raw - I*Rs = E_raw + 0.0975*Rs.

  eta100_mV = |E_corrected| * 1000, since 0 V vs RHE is the HER equilibrium.

WHERE THIS DEPARTS FROM THE HISTORICAL CODE, DELIBERATELY
=========================================================

The Rs estimator below implements the HISTORICAL CATBOT Rs ESTIMATOR
DEFINITION/OBJECTIVE -- same sign convention, same point-selection rule,
same perpendicular-distance objective, same optimizer and start point --
WITH A PREREGISTERED DETERMINISTIC NUMERICAL STABILIZATION (tightened
Nelder-Mead tolerances plus one deterministic restart; see
`estimate_series_resistance`). It is not a byte-for-byte reproduction of the
historical runtime's numerics, and is not described as one anywhere in this
module.

Three departures are deliberate:

1. The historical helper applied an extra area factor on top of a current
   that was already total current. That normalization inconsistency is not
   reproduced; the physically correct rule is preregistered instead.
2. The historical runtime silently set Rs = 0 when estimation failed. Here a
   failed estimate is a recorded refusal, because a silent zero would turn a
   broken measurement into a confidently wrong overpotential.
3. Scipy's default Nelder-Mead tolerances stall short of the historical
   OBJECTIVE's own optimum on a clean spectrum (see below); the tolerance is
   tightened and the fit restarted once, deterministically, so the stated
   objective is actually minimized.

Nothing is ever extrapolated, defaulted or imputed. An experiment whose
trace cannot support the definition gets a machine-readable issue and a
missing eta100.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from presage.ingest.hashing import sha256_file

OUTCOME_SCHEMA_VERSION = 2

# --- The preregistered constants -------------------------------------------

ELECTRODE_AREA_CM2 = 0.975
TARGET_CURRENT_DENSITY_mA_CM2 = -100.0
# -0.100 A/cm^2 * 0.975 cm^2. Cathodic sign kept explicit.
TARGET_CURRENT_A = -0.0975

# The reference shift the canonical table records for all 185 experiments.
EXPECTED_REFERENCE_SHIFT_mV = 0.0

# Historical CatBot Rs estimator (analysis_scripts.get_interpolation_EIS).
RE_Z_MAX_OHM = 0.7
N_EIS_FIT_POINTS = 10
NELDER_MEAD_START = (0.6, 0.0)
# Scipy's default Nelder-Mead tolerances stall in a flat region of the
# perpendicular-distance surface: on a spectrum lying exactly on a line
# (true cost 0) they return a ~ 0 at cost 0.5, which would then be
# misreported as a "too shallow to intercept" spectrum. The objective,
# method and start point are the historical ones; only the stopping
# tolerance is tightened, plus one deterministic restart from the first
# result, so that the stated objective is actually minimized.
NELDER_MEAD_OPTIONS = {"xatol": 1e-10, "fatol": 1e-12, "maxiter": 10_000}
MIN_SLOPE_FOR_INTERCEPT = 0.5
USE_GEIS_GROUP_INDEX = 0  # use_GEIS_i_for_IR = 0

HER_SWEEP_STEP_NAME = "Potential Linear Sweep"
EIS_STEP_NAME = "Galvanostatic EIS"
POTENTIAL_COLUMN = "Working Electrode Voltage [V]"
CURRENT_COLUMN = "Current [A]"
RE_Z_COLUMN = "Re_Z"
IM_Z_COLUMN = "Im_Z"
REQUIRED_TRACE_COLUMNS: tuple[str, ...] = (
    "Step name",
    "Step number",
    POTENTIAL_COLUMN,
    CURRENT_COLUMN,
    RE_Z_COLUMN,
    IM_Z_COLUMN,
)

REQUIRED_EXPERIMENT_COLUMNS: tuple[str, ...] = (
    "presage_experiment_id",
    "campaign",
    "testing_csv_relative_path",
    "testing_csv_sha256",
    "testing_protocol",
    "reference_shift_vs_RHE_mV",
)

# The eta100 semantics above were established for the Ni-Mo testing
# protocols. Of the 185 canonical experiments, 176 carry
# `testing_protocol_Ni_Mo` and 8 carry
# `testing_protocol_Ni_Mo_upper_anodic_limit_0.4`; both are the same HER
# polarization/EIS/stability sequence under a different upper anodic limit
# for the earlier CV/ECSA steps, which does not touch the first LSV or the
# first GEIS group this extraction reads. The single
# `testing_protocol_Ni_Cr_upper_anodic_limit_0.4_n_scans_100` experiment in
# this dataset has no testing CSV at all, so it never reaches this check in
# practice -- but an experiment under an unsupported protocol that DOES have
# a trace is refused rather than silently run through Ni-Mo semantics that
# were never established for it.
SUPPORTED_TESTING_PROTOCOLS: frozenset[str] = frozenset(
    {
        "testing_protocol_Ni_Mo",
        "testing_protocol_Ni_Mo_upper_anodic_limit_0.4",
    }
)

# The four decisions the contract froze. The config must agree with what is
# implemented here; asking for something else is refused rather than ignored.
PREREGISTERED_SEMANTICS: dict[str, Any] = {
    "electrode_area_cm2": ELECTRODE_AREA_CM2,
    "which_linear_sweep": "first_pre_stability",
    "rhe_reference_convention": "explicit_recorded_shift_must_be_zero",
    "ir_correction": "catbot_historical_first_geis_rs",
}


class OutcomeSemanticsUndetermined(RuntimeError):
    """The configured eta100 definition is absent or not the implemented one."""


class SeriesResistanceError(RuntimeError):
    """Rs could not be estimated. Never silently replaced with zero."""


@dataclass
class OutcomeIssue:
    issue_code: str
    severity: str
    experiment_id: str
    message: str


@dataclass
class OutcomeExtraction:
    outcomes: pd.DataFrame
    issues: list[OutcomeIssue] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Eta100Semantics:
    """The four decisions eta100 needs, as read from the evaluation config."""

    established: bool
    electrode_area_cm2: float | None = None
    which_linear_sweep: str | None = None
    rhe_reference_convention: str | None = None
    ir_correction: str | None = None

    @classmethod
    def from_config(cls, payload: dict[str, Any] | None) -> Eta100Semantics:
        payload = payload or {}
        return cls(
            established=bool(payload.get("established", False)),
            electrode_area_cm2=payload.get("electrode_area_cm2"),
            which_linear_sweep=payload.get("which_linear_sweep"),
            rhe_reference_convention=payload.get("rhe_reference_convention"),
            ir_correction=payload.get("ir_correction"),
        )

    def disagreements(self) -> list[str]:
        """Which configured decisions differ from what this module implements."""
        if not self.established:
            return sorted(PREREGISTERED_SEMANTICS)
        out = []
        for name, expected in PREREGISTERED_SEMANTICS.items():
            value = getattr(self, name)
            if isinstance(expected, float):
                if value is None or not np.isclose(float(value), expected):
                    out.append(name)
            elif value != expected:
                out.append(name)
        return out

    def require_implemented(self) -> None:
        bad = self.disagreements()
        if bad:
            raise OutcomeSemanticsUndetermined(
                "the configured eta100 semantics are absent or differ from the "
                f"preregistered implementation for {bad}. Expected "
                f"{ {k: PREREGISTERED_SEMANTICS[k] for k in bad} }. Refusing to "
                "extract an outcome under an unimplemented definition."
            )


# --- Trace structure --------------------------------------------------------


def ordered_step_groups(trace: pd.DataFrame, step_name: str) -> list[np.ndarray]:
    """Contiguous runs of `step_name`, in recorded order.

    A GEIS spectrum is written as many consecutive one-frequency steps, so a
    "group" is a contiguous run rather than a single `Step number`. The same
    rule applied to the linear sweeps gives one group per sweep, which is
    what selecting "the first LSV" means -- no absolute step number is ever
    hard-coded.
    """
    is_step = (trace["Step name"] == step_name).to_numpy()
    groups: list[np.ndarray] = []
    start: int | None = None
    for index, flag in enumerate(is_step):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            groups.append(np.arange(start, index))
            start = None
    if start is not None:
        groups.append(np.arange(start, len(is_step)))
    return groups


# --- Interpolation at the target current ------------------------------------


def find_target_brackets(current_a: np.ndarray, target_a: float) -> list[int]:
    """Indices `i` where samples `i` and `i+1` straddle `target_a`."""
    brackets = []
    for i in range(len(current_a) - 1):
        low, high = current_a[i], current_a[i + 1]
        if not (np.isfinite(low) and np.isfinite(high)):
            continue
        if low == target_a:
            brackets.append(i)
        elif (low - target_a) * (high - target_a) < 0:
            brackets.append(i)
    return brackets


def interpolate_potential_at_current(
    current_a: np.ndarray, potential_v: np.ndarray, target_a: float
) -> tuple[float, dict[str, float]]:
    """Potential where the sweep reaches `target_a`, by linear interpolation.

    Requires a genuine bracket of consecutive samples; never extrapolates
    outside the measured current range. Returns the potential and both
    bracketing points, so the arithmetic is auditable from the written
    provenance alone.
    """
    brackets = find_target_brackets(current_a, target_a)
    if not brackets:
        raise ValueError(
            f"the sweep never brackets I = {target_a} A; refusing to "
            "extrapolate outside the measured current range"
        )
    i = brackets[0]
    low, high = float(current_a[i]), float(current_a[i + 1])
    e_low, e_high = float(potential_v[i]), float(potential_v[i + 1])
    if not (np.isfinite(e_low) and np.isfinite(e_high)):
        raise ValueError("the bracketing samples carry a non-finite potential")
    weight = 0.0 if low == target_a else (target_a - low) / (high - low)
    return e_low + weight * (e_high - e_low), {
        "bracket_lower_current_A": low,
        "bracket_upper_current_A": high,
        "bracket_lower_potential_V": e_low,
        "bracket_upper_potential_V": e_high,
        "bracket_weight": float(weight),
    }


# --- The historical CatBot series-resistance estimator -----------------------


def _perpendicular_cost(
    params: np.ndarray, x: np.ndarray, y: np.ndarray
) -> float:
    """Sum of perpendicular distances from the points to y = a*x + b."""
    a, b = float(params[0]), float(params[1])
    return float(np.sum(np.abs(a * x - y + b) / np.sqrt(a * a + 1.0)))


def estimate_series_resistance(
    re_z: np.ndarray, im_z: np.ndarray
) -> tuple[float, dict[str, Any]]:
    """Rs via the historical CatBot Rs estimator DEFINITION/OBJECTIVE, with
    a preregistered deterministic numerical stabilization.

    From `CatBot-2.1 Python/Live_data_analysis/analysis_scripts.py`,
    `get_interpolation_EIS`:

      * the historical sign convention is `Im = -Im_Z`;
      * keep points with `Re_Z < 0.7` ohm;
      * take `abs(Im)` and select the 10 points nearest `Im = 0`;
      * fit `y = a*x + b` to those 10 points by minimizing the SUM of
        PERPENDICULAR distances (Nelder-Mead from `[0.6, 0]`);
      * `Rs = -b/a`, the real-axis intercept;
      * if `abs(a) < 0.5` the fit is too shallow to intercept meaningfully,
        so `Rs = mean(Re_Z)` of those same 10 points.

    `abs(Im)` is the SELECTION criterion -- "nearest to `Im = 0`" -- and the
    fit then runs on the SIGNED `Im`. That is what makes `-b/a` the real-axis
    intercept: fitting the folded `abs(Im)` of points straddling zero gives a
    V whose straight-line fit is nearly flat, which would push almost every
    spectrum into the `abs(a) < 0.5` fallback and leave the documented
    primary rule unreachable. Where the selected points happen to lie on one
    side of zero the two readings coincide exactly, since negating every `y`
    negates both `a` and `b` and leaves `-b/a` unchanged.

    The sign convention, point-selection rule (`abs(Im)`), the fit's
    objective (signed-`Im` perpendicular distance) and its optimizer/start
    point are the historical ones, UNCHANGED. Only the numerical tolerance
    is tightened and the fit restarted once -- a deliberate, deterministic
    stabilization documented at `NELDER_MEAD_OPTIONS`, not a reproduction of
    the historical runtime's own convergence behaviour.

    Raises `SeriesResistanceError` rather than returning 0.0 on failure --
    a silent zero would convert a broken EIS spectrum into a confidently
    wrong overpotential.
    """
    im = -np.asarray(im_z, dtype=float)
    re = np.asarray(re_z, dtype=float)
    usable = np.isfinite(re) & np.isfinite(im) & (re < RE_Z_MAX_OHM)
    re_sel, im_sel = re[usable], im[usable]
    if re_sel.size < N_EIS_FIT_POINTS:
        raise SeriesResistanceError(
            f"only {re_sel.size} EIS points with Re_Z < {RE_Z_MAX_OHM} ohm; "
            f"the historical estimator needs {N_EIS_FIT_POINTS}"
        )

    # abs() picks the points nearest the real axis; the fit uses signed Im.
    chosen = np.argsort(np.abs(im_sel), kind="stable")[:N_EIS_FIT_POINTS]
    x = re_sel[chosen]
    y = im_sel[chosen]

    result = minimize(
        _perpendicular_cost,
        np.asarray(NELDER_MEAD_START, dtype=float),
        args=(x, y),
        method="Nelder-Mead",
        options=NELDER_MEAD_OPTIONS,
    )
    # One deterministic restart: re-seeding collapses the simplex and
    # reliably escapes the flat region described above.
    polished = minimize(
        _perpendicular_cost,
        result.x,
        args=(x, y),
        method="Nelder-Mead",
        options=NELDER_MEAD_OPTIONS,
    )
    if polished.success and polished.fun <= result.fun:
        result = polished
    if not result.success:
        raise SeriesResistanceError(
            f"the Nelder-Mead perpendicular-distance fit did not converge: "
            f"{result.message}"
        )
    a, b = float(result.x[0]), float(result.x[1])

    if abs(a) < MIN_SLOPE_FOR_INTERCEPT:
        rs = float(np.mean(x))
        rule = "mean_re_z_shallow_slope"
    else:
        rs = float(-b / a)
        rule = "real_axis_intercept"

    if not np.isfinite(rs) or rs <= 0.0:
        raise SeriesResistanceError(
            f"the estimated Rs is nonphysical ({rs!r}); refusing to use it"
        )
    return rs, {
        "rs_ohm": rs,
        "rs_rule": rule,
        "rs_fit_slope": a,
        "rs_fit_intercept": b,
        "rs_n_points_considered": int(re_sel.size),
        "rs_n_points_fitted": int(x.size),
    }


# --- Extraction --------------------------------------------------------------


_NULL_ROW: dict[str, Any] = {
    "eta100_mV": float("nan"),
    "e_raw_V": None,
    "e_corrected_V": None,
    "rs_ohm": None,
    "rs_rule": None,
    "rs_fit_slope": None,
    "rs_fit_intercept": None,
    "rs_n_points_considered": None,
    "rs_n_points_fitted": None,
    "n_her_sweep_groups": None,
    "n_eis_groups": None,
    "n_target_crossings": None,
    "bracket_lower_current_A": None,
    "bracket_upper_current_A": None,
    "bracket_lower_potential_V": None,
    "bracket_upper_potential_V": None,
    "bracket_weight": None,
}


def extract_outcomes(
    *,
    experiments_path: Path,
    legacy_root: Path,
    semantics: Eta100Semantics,
) -> OutcomeExtraction:
    """Extract eta100 for every experiment with a usable testing trace."""
    semantics.require_implemented()

    header = pd.read_csv(experiments_path, nrows=0)
    missing_columns = [
        c for c in REQUIRED_EXPERIMENT_COLUMNS if c not in header.columns
    ]
    if missing_columns:
        raise ValueError(
            f"the experiment table is missing required provenance columns "
            f"{missing_columns}"
        )
    table = pd.read_csv(experiments_path, usecols=list(REQUIRED_EXPERIMENT_COLUMNS))
    table = table.sort_values("presage_experiment_id", kind="stable").reset_index(
        drop=True
    )

    rows: list[dict[str, Any]] = []
    issues: list[OutcomeIssue] = []

    for record in table.to_dict("records"):
        experiment_id = str(record["presage_experiment_id"])
        row: dict[str, Any] = {
            "experiment_id": experiment_id,
            "campaign": str(record["campaign"]),
            "status": "pending",
            "testing_csv_relative_path": record["testing_csv_relative_path"],
            "testing_csv_sha256_recorded": record["testing_csv_sha256"],
            "testing_csv_sha256_observed": None,
            "testing_protocol": record["testing_protocol"],
            "reference_shift_vs_RHE_mV": record["reference_shift_vs_RHE_mV"],
            "target_current_A": TARGET_CURRENT_A,
            **_NULL_ROW,
        }

        def refuse(
            code: str,
            message: str,
            *,
            row: dict[str, Any] = row,
            experiment_id: str = experiment_id,
        ) -> None:
            """Record a refusal for THIS experiment and move on."""
            row["status"] = code
            issues.append(OutcomeIssue(code, "error", experiment_id, message))
            rows.append(row)

        # --- reference metadata must be present and supported ----------
        shift = record["reference_shift_vs_RHE_mV"]
        if shift is None or (isinstance(shift, float) and pd.isna(shift)):
            refuse(
                "missing_reference_metadata",
                "reference_shift_vs_RHE_mV is absent; a reference conversion "
                "is never defaulted to zero",
            )
            continue
        if not np.isclose(float(shift), EXPECTED_REFERENCE_SHIFT_mV):
            refuse(
                "unsupported_reference_shift",
                f"reference_shift_vs_RHE_mV is {shift}; only the recorded "
                f"{EXPECTED_REFERENCE_SHIFT_mV} mV convention is preregistered",
            )
            continue

        relative = record["testing_csv_relative_path"]
        if not isinstance(relative, str) or not relative:
            refuse(
                "missing_testing_file",
                "no testing CSV was inventoried; eta100 stays missing and is "
                "never imputed",
            )
            continue

        # An experiment WITH a testing CSV must be one of the protocols the
        # eta100 semantics were established for. This never changes the
        # outcome of an experiment that has no testing CSV, even if its
        # protocol label is Ni-Cr.
        protocol = record["testing_protocol"]
        if protocol not in SUPPORTED_TESTING_PROTOCOLS:
            refuse(
                "unsupported_testing_protocol",
                f"testing_protocol {protocol!r} is not one of the "
                f"established Ni-Mo protocols "
                f"{sorted(SUPPORTED_TESTING_PROTOCOLS)}; the preregistered "
                "eta100 semantics were established only for those",
            )
            continue

        path = legacy_root / relative
        if not path.is_file():
            refuse(
                "testing_file_not_found",
                f"the inventoried testing CSV is not on disk at {relative}",
            )
            continue

        observed = sha256_file(path)
        row["testing_csv_sha256_observed"] = observed
        raw_recorded = record["testing_csv_sha256"]
        # Coerced to text deliberately: an all-digit hash round-trips through
        # CSV as an integer, and a skipped comparison is an unverified file.
        recorded = "" if pd.isna(raw_recorded) else str(raw_recorded).strip().lower()
        if not recorded:
            refuse(
                "missing_testing_file_hash",
                "the testing CSV exists on disk but the canonical "
                "testing_csv_sha256 is absent; refusing to read an "
                "unverifiable trace",
            )
            continue
        if observed.lower() != recorded:
            refuse(
                "testing_file_hash_mismatch",
                f"testing CSV sha256 {observed} does not match the canonical "
                f"record {recorded}; refusing to read it",
            )
            continue

        try:
            trace = pd.read_csv(path, usecols=list(REQUIRED_TRACE_COLUMNS))
        except Exception as exc:  # noqa: BLE001 - every outcome is recorded
            refuse(
                "malformed_testing_csv",
                f"could not read the testing CSV: {type(exc).__name__}: {exc}",
            )
            continue

        sweeps = ordered_step_groups(trace, HER_SWEEP_STEP_NAME)
        eis_groups = ordered_step_groups(trace, EIS_STEP_NAME)
        row["n_her_sweep_groups"] = len(sweeps)
        row["n_eis_groups"] = len(eis_groups)
        if not sweeps:
            refuse(
                "missing_her_sweep_step",
                f"no {HER_SWEEP_STEP_NAME!r} group in the testing CSV",
            )
            continue
        if len(eis_groups) <= USE_GEIS_GROUP_INDEX:
            refuse(
                "missing_first_geis_group",
                f"no {EIS_STEP_NAME!r} group at index {USE_GEIS_GROUP_INDEX}; "
                "the iR correction cannot be reconstructed",
            )
            continue

        # --- the FIRST, pre-stability sweep ----------------------------
        sweep = trace.iloc[sweeps[0]]
        current = sweep[CURRENT_COLUMN].to_numpy(dtype=float)
        potential = sweep[POTENTIAL_COLUMN].to_numpy(dtype=float)
        if not np.isfinite(current).any() or not np.isfinite(potential).any():
            refuse(
                "nonfinite_sweep_data",
                "the first linear sweep carries no finite current/potential",
            )
            continue

        crossings = len(find_target_brackets(current, TARGET_CURRENT_A))
        row["n_target_crossings"] = crossings
        if crossings == 0:
            refuse(
                "no_target_current_bracket",
                f"the first sweep never reaches I = {TARGET_CURRENT_A} A "
                f"(|j| = {abs(TARGET_CURRENT_DENSITY_mA_CM2)} mA/cm^2 over "
                f"{ELECTRODE_AREA_CM2} cm^2); refusing to extrapolate",
            )
            continue
        if crossings > 1:
            refuse(
                "ambiguous_target_crossings",
                f"the first sweep crosses I = {TARGET_CURRENT_A} A "
                f"{crossings} times; refusing to choose one",
            )
            continue

        try:
            e_raw, bracket = interpolate_potential_at_current(
                current, potential, TARGET_CURRENT_A
            )
        except ValueError as exc:
            refuse("no_target_current_bracket", str(exc))
            continue
        row.update(bracket)
        row["e_raw_V"] = e_raw

        # --- iR from the FIRST GEIS group ------------------------------
        eis = trace.iloc[eis_groups[USE_GEIS_GROUP_INDEX]]
        try:
            rs, rs_diagnostics = estimate_series_resistance(
                eis[RE_Z_COLUMN].to_numpy(dtype=float),
                eis[IM_Z_COLUMN].to_numpy(dtype=float),
            )
        except SeriesResistanceError as exc:
            refuse("series_resistance_unavailable", str(exc))
            continue
        row.update(rs_diagnostics)

        # E_corrected = E_raw - I*Rs, with I negative, so the correction
        # raises the potential toward zero by |I|*Rs.
        e_corrected = e_raw - TARGET_CURRENT_A * rs
        if not np.isfinite(e_corrected):
            refuse(
                "nonfinite_corrected_potential",
                "the iR-corrected potential is not finite",
            )
            continue
        row["e_corrected_V"] = float(e_corrected)
        # 0 V vs RHE is the HER equilibrium potential, so the overpotential
        # magnitude is simply |E_corrected|.
        row["eta100_mV"] = float(abs(e_corrected) * 1000.0)
        row["status"] = "ok"
        rows.append(row)

    frame = pd.DataFrame(rows)
    manifest = _manifest(frame, issues, experiments_path, semantics)
    return OutcomeExtraction(outcomes=frame, issues=issues, manifest=manifest)


def _manifest(
    frame: pd.DataFrame,
    issues: list[OutcomeIssue],
    experiments_path: Path,
    semantics: Eta100Semantics,
) -> dict[str, Any]:
    by_campaign = (
        frame[frame["eta100_mV"].notna()]["campaign"].value_counts().to_dict()
        if not frame.empty
        else {}
    )
    return {
        "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "experiment_table_sha256": sha256_file(experiments_path),
        "n_experiments": int(len(frame)),
        "n_valid_eta100": int(frame["eta100_mV"].notna().sum())
        if not frame.empty
        else 0,
        "valid_eta100_by_campaign": {str(k): int(v) for k, v in by_campaign.items()},
        "status_counts": dict(sorted(frame["status"].value_counts().items()))
        if not frame.empty
        else {},
        "issues_by_code": dict(
            sorted(pd.Series([i.issue_code for i in issues]).value_counts().items())
        )
        if issues
        else {},
        # --- the frozen definition ---
        "eta100_definition": {
            "outcome": "iR-corrected HER overpotential at |j| = 100 mA/cm^2",
            "electrode_area_cm2": ELECTRODE_AREA_CM2,
            "target_current_density_mA_cm2": TARGET_CURRENT_DENSITY_mA_CM2,
            "target_current_A": TARGET_CURRENT_A,
            "sweep_selection": "first (pre-stability) Potential Linear Sweep "
            "group, identified by order, never by absolute step number",
            "rhe_reference": "E_RHE = raw Working Electrode Voltage [V]; the "
            "recorded reference_shift_vs_RHE_mV must be present and 0.0",
            "ir_correction": "Rs from the first Galvanostatic EIS group via "
            "the historical CatBot Rs estimator definition/objective, with "
            "a preregistered deterministic numerical stabilization; "
            "E_corrected = E_raw - I*Rs",
            "eta100_mV": "abs(E_corrected) * 1000",
            "rs_estimator": {
                "re_z_max_ohm": RE_Z_MAX_OHM,
                "n_fit_points": N_EIS_FIT_POINTS,
                "im_convention": "Im = -Im_Z; abs(Im) selects the 10 "
                "points nearest the real axis and the fit uses signed Im",
                "optimizer": "Nelder-Mead on the sum of perpendicular "
                "distances, tightened tolerances plus one deterministic "
                "restart",
                "start": list(NELDER_MEAD_START),
                "optimizer_options": dict(NELDER_MEAD_OPTIONS),
                "shallow_slope_fallback": (
                    f"Rs = mean(Re_Z) of the fitted points when |a| < "
                    f"{MIN_SLOPE_FOR_INTERCEPT}"
                ),
                "geis_group_index": USE_GEIS_GROUP_INDEX,
            },
            "deliberate_departures_from_historical_code": [
                "scipy's default Nelder-Mead tolerances stall short of the "
                "optimum on a clean spectrum and would misreport it as "
                "too shallow to intercept; the tolerance is tightened and "
                "the fit restarted once, deterministically",
                "the historical helper multiplied by the electrode area on "
                "top of an already-total current; that normalization "
                "inconsistency is not reproduced",
                "the historical runtime silently set Rs = 0 on failure; here "
                "a failed estimate is a recorded refusal",
            ],
        },
        "eta100_semantics_established": semantics.established,
        "policy": (
            "Outcome values enter the project only here. eta100 is never "
            "imputed, never defaulted and never extrapolated; an experiment "
            "without a usable trace stays missing."
        ),
    }


def write_outcomes(extraction: OutcomeExtraction, output_root: Path) -> dict[str, Any]:
    """Write the outcome table, its issues and its manifest (marker last)."""
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "outcome_manifest.json").unlink(missing_ok=True)
    extraction.outcomes.to_csv(output_root / "outcomes.csv", index=False)
    pd.DataFrame(
        [issue.__dict__ for issue in extraction.issues],
        columns=["issue_code", "severity", "experiment_id", "message"],
    ).to_csv(output_root / "outcome_issues.csv", index=False)
    manifest = dict(extraction.manifest)
    manifest["output_sha256"] = {
        name: sha256_file(output_root / name)
        for name in ("outcomes.csv", "outcome_issues.csv")
    }
    (output_root / "outcome_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str)
    )
    return manifest
