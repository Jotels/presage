"""Parsing and interval alignment of ``temperature_data.json``.

The legacy sensor arrays (``Temp Electrolyte``, ``Temp Copper holder dep``,
``Heating power dep``, ``Temp KOH``, ``Temp Copper holder test``) are
aligned to a raw electrochemistry interval via the ``Exact time`` sensor
timestamps, then summarized with descriptive statistics over that interval.
This is distinct from ``legacy_realized_deposition_start_temperature_c``,
which the legacy analysis code computed only over the first ~10 samples
after deposition start -- that value is read directly from the parameter
dict rather than recomputed here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from presage.ingest.issues import ParsedIssue
from presage.ingest.stats import summarize

_EXACT_TIME_FORMAT = "%d_%m_%Y %H:%M:%S"

_DEPOSITION_SENSOR_PREFIX_MAP = {
    "Temp Electrolyte": "temp_electrolyte_c",
    "Temp Copper holder dep": "temp_copper_holder_dep_c",
}
_DEPOSITION_HEATING_KEY = "Heating power dep"

_TESTING_SENSOR_PREFIX_MAP = {
    "Temp KOH": "testing_temp_koh_c",
    "Temp Copper holder test": "testing_temp_copper_holder_test_c",
}

# Stats that are only meaningful with p05/p95 for the primary electrolyte
# sensor per the canonical schema; other sensors get a reduced stat set.
_FULL_STAT_KEYS = ("mean", "median", "std", "min", "max", "p05", "p95")
_REDUCED_STAT_KEYS = ("mean", "median", "std", "min", "max")
_MIN_MAX_ONLY_KEYS = ("mean", "median", "min", "max")


@dataclass
class TemperatureParseResult:
    fields: dict[str, Any] = field(default_factory=dict)
    issues: list[ParsedIssue] = field(default_factory=list)


def find_temperature_json(experiment_dir: Path) -> Path | None:
    candidate = experiment_dir / "temperature_data.json"
    return candidate if candidate.is_file() else None


def _load(path: Path) -> dict[str, Any] | None:
    try:
        data: Any = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _select_window(exact_time: list[str], start: datetime, end: datetime) -> np.ndarray:
    parsed = np.full(len(exact_time), np.datetime64("NaT"), dtype="datetime64[s]")
    for i, raw in enumerate(exact_time):
        try:
            parsed[i] = np.datetime64(
                datetime.strptime(raw, _EXACT_TIME_FORMAT).replace(microsecond=0)
            )
        except (ValueError, TypeError):
            continue
    start64 = np.datetime64(start.replace(microsecond=0))
    end64 = np.datetime64(end.replace(microsecond=0))
    mask = (parsed >= start64) & (parsed <= end64) & ~np.isnat(parsed)
    return np.nonzero(mask)[0]


def _apply_stats(
    fields: dict[str, Any],
    prefix: str,
    values: np.ndarray,
    stat_keys: tuple[str, ...],
) -> None:
    summary = summarize(values)
    for key in stat_keys:
        fields[f"{prefix}_{key}"] = summary[key]


def parse_temperature_json(
    path: Path,
    deposition_window: tuple[datetime, datetime] | None,
    testing_window: tuple[datetime, datetime] | None,
) -> TemperatureParseResult:
    result = TemperatureParseResult()
    data = _load(path)
    if data is None:
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_temperature_file",
                message="temperature_data.json could not be parsed as JSON.",
                severity="warning",
            )
        )
        return result

    exact_time = data.get("Exact time")
    if not isinstance(exact_time, list) or not exact_time:
        result.issues.append(
            ParsedIssue(
                issue_code="temperature_alignment_failed",
                message=(
                    "temperature_data.json has no usable 'Exact time' sensor array."
                ),
                severity="warning",
            )
        )
        return result

    present_sensor_keys = [k for k in data if isinstance(data[k], list)]
    result.fields["temperature_sensor_keys_json"] = json.dumps(
        sorted(present_sensor_keys)
    )

    if deposition_window is not None:
        start, end = deposition_window
        indices = _select_window(exact_time, start, end)
        if indices.size == 0:
            result.issues.append(
                ParsedIssue(
                    issue_code="temperature_alignment_failed",
                    message=(
                        "No temperature samples fell within the deposition "
                        "Constant Current interval."
                    ),
                    severity="warning",
                )
            )
        else:
            for raw_key, prefix in _DEPOSITION_SENSOR_PREFIX_MAP.items():
                series = data.get(raw_key)
                if not isinstance(series, list):
                    continue
                valid = indices[indices < len(series)]
                values = np.array([series[i] for i in valid], dtype=float)
                stat_keys = (
                    _FULL_STAT_KEYS
                    if raw_key == "Temp Electrolyte"
                    else _REDUCED_STAT_KEYS
                )
                _apply_stats(result.fields, prefix, values, stat_keys)

            heating_series = data.get(_DEPOSITION_HEATING_KEY)
            if isinstance(heating_series, list):
                valid = indices[indices < len(heating_series)]
                values = np.array([heating_series[i] for i in valid], dtype=float)
                _apply_stats(
                    result.fields, "heating_power_dep", values, _MIN_MAX_ONLY_KEYS
                )

    if testing_window is not None:
        start, end = testing_window
        indices = _select_window(exact_time, start, end)
        if indices.size > 0:
            for raw_key, prefix in _TESTING_SENSOR_PREFIX_MAP.items():
                series = data.get(raw_key)
                if not isinstance(series, list):
                    continue
                valid = indices[indices < len(series)]
                values = np.array([series[i] for i in valid], dtype=float)
                _apply_stats(result.fields, prefix, values, _REDUCED_STAT_KEYS)

    return result
