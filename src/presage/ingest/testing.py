"""Inventory of the raw testing CSV.

Deliberately limited to provenance and protocol-structure summaries
(path, hash, time range, row count, step-name counts). No HER performance
metric is calculated here or anywhere else in this ingestion layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from presage.ingest.issues import ParsedIssue

_ABSOLUTE_TIMESTAMP_FORMAT = "%d_%m_%Y %H:%M:%S"
_REQUIRED_COLUMNS = {"Step name", "Absolute timestamp"}


@dataclass
class TestingParseResult:
    fields: dict[str, Any] = field(default_factory=dict)
    issues: list[ParsedIssue] = field(default_factory=list)
    start_dt: datetime | None = None
    end_dt: datetime | None = None


def find_testing_csv(experiment_dir: Path) -> Path | None:
    candidates = sorted(
        p
        for p in experiment_dir.glob("Testing_data*.csv")
        if not p.name.startswith("._")
    )
    return candidates[0] if candidates else None


def parse_testing_csv(path: Path) -> TestingParseResult:
    result = TestingParseResult()
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_testing_csv",
                message=f"Could not read testing CSV: {exc}",
                severity="error",
            )
        )
        return result

    missing_columns = _REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_testing_csv",
                message=(
                    f"Testing CSV missing expected columns: {sorted(missing_columns)}"
                ),
                severity="error",
            )
        )
        return result

    result.fields["testing_row_count"] = int(len(df))
    step_counts = df["Step name"].value_counts().to_dict()
    result.fields["testing_step_counts_json"] = json.dumps(
        {str(k): int(v) for k, v in step_counts.items()}, sort_keys=True
    )

    try:
        abs_ts = pd.to_datetime(
            df["Absolute timestamp"], format=_ABSOLUTE_TIMESTAMP_FORMAT
        )
    except (ValueError, TypeError) as exc:
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_testing_csv",
                message=f"Could not parse Absolute timestamp in testing CSV: {exc}",
                severity="warning",
            )
        )
        return result

    if len(abs_ts) > 0:
        result.start_dt = abs_ts.iloc[0].to_pydatetime()
        result.end_dt = abs_ts.iloc[-1].to_pydatetime()
        result.fields["testing_start_timestamp"] = result.start_dt
        result.fields["testing_end_timestamp"] = result.end_dt

    return result
