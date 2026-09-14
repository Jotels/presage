"""Parsing of the raw deposition (galvanostatic) electrochemistry CSV.

The relevant deposition step in the legacy CatBot schema is named
``Constant Current``. All summaries below are computed over exactly those
rows, using the raw time-series timestamps rather than nominal metadata.

Current and voltage sign conventions are preserved exactly as measured:
this module never takes an absolute value of the stored raw summary, and
never reinterprets voltage against a reference electrode.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from presage.ingest.issues import ParsedIssue
from presage.ingest.stats import summarize

CONSTANT_CURRENT_STEP_NAME = "Constant Current"
_ABSOLUTE_TIMESTAMP_FORMAT = "%d_%m_%Y %H:%M:%S"

_REQUIRED_COLUMNS = {
    "Step name",
    "Timestamp",
    "Working Electrode Voltage [V]",
    "Current [A]",
    "Absolute timestamp",
}


@dataclass
class DepositionParseResult:
    fields: dict[str, Any] = field(default_factory=dict)
    issues: list[ParsedIssue] = field(default_factory=list)
    raw_deposition_start_dt: datetime | None = None
    raw_deposition_end_dt: datetime | None = None
    raw_constant_current_seconds: float | None = None


def find_deposition_csv(experiment_dir: Path) -> Path | None:
    candidates = sorted(
        p
        for p in experiment_dir.glob("*.csv")
        if "optdep" in p.name.lower() and not p.name.startswith("._")
    )
    return candidates[0] if candidates else None


def parse_deposition_csv(path: Path) -> DepositionParseResult:
    result = DepositionParseResult()
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - any parse failure is reported, not raised
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_deposition_csv",
                message=f"Could not read deposition CSV: {exc}",
                severity="error",
            )
        )
        return result

    missing_columns = _REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_deposition_csv",
                message=(
                    "Deposition CSV missing expected columns: "
                    f"{sorted(missing_columns)}"
                ),
                severity="error",
            )
        )
        return result

    step_counts = df["Step name"].value_counts().to_dict()
    result.fields["deposition_step_names_json"] = json.dumps(
        {str(k): int(v) for k, v in step_counts.items()}, sort_keys=True
    )

    cc = df[df["Step name"] == CONSTANT_CURRENT_STEP_NAME]
    if cc.empty:
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_deposition_csv",
                message="Deposition CSV contains no 'Constant Current' rows.",
                severity="error",
            )
        )
        return result

    try:
        abs_ts = pd.to_datetime(
            cc["Absolute timestamp"], format=_ABSOLUTE_TIMESTAMP_FORMAT
        )
    except (ValueError, TypeError) as exc:
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_deposition_csv",
                message=f"Could not parse Absolute timestamp in deposition CSV: {exc}",
                severity="error",
            )
        )
        return result

    result.raw_deposition_start_dt = abs_ts.iloc[0].to_pydatetime()
    result.raw_deposition_end_dt = abs_ts.iloc[-1].to_pydatetime()
    result.fields["raw_deposition_start_timestamp"] = result.raw_deposition_start_dt
    result.fields["raw_deposition_end_timestamp"] = result.raw_deposition_end_dt

    rel_time = cc["Timestamp"].to_numpy(dtype=float)
    rel_time = rel_time - rel_time[0]
    raw_duration = float(rel_time[-1])
    result.raw_constant_current_seconds = raw_duration
    result.fields["deposition_time_raw_constant_current_s"] = raw_duration

    current = cc["Current [A]"].to_numpy(dtype=float)
    voltage = cc["Working Electrode Voltage [V]"].to_numpy(dtype=float)

    current_summary = summarize(current)
    voltage_summary = summarize(voltage)
    for key, value in current_summary.items():
        result.fields[f"raw_current_A_{key}"] = value
    for key, value in voltage_summary.items():
        result.fields[f"raw_working_electrode_voltage_V_{key}"] = value

    n = len(voltage)
    tenth = max(1, round(n * 0.10))
    result.fields["raw_working_electrode_voltage_V_initial_10pct_median"] = float(
        np.median(voltage[:tenth])
    )
    result.fields["raw_working_electrode_voltage_V_final_10pct_median"] = float(
        np.median(voltage[-tenth:])
    )

    slope: float | None = None
    if n >= 2 and raw_duration > 0:
        slope = float(np.polyfit(rel_time, voltage, 1)[0])
    result.fields["raw_working_electrode_voltage_V_slope_V_per_s"] = slope

    # Signed charge: trapezoidal integration of raw (signed) current over
    # the continuous relative-time axis. Sign convention as measured.
    result.fields["raw_applied_charge_C"] = float(np.trapezoid(current, rel_time))

    return result
