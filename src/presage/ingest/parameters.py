"""Parsing of legacy CatBot ``*_parameter_dict.json`` files.

Encodes the recognized legacy CatBot schema quirks documented in
docs/catbot_legacy_semantics.md:

- ``Deposition_T_K`` / ``Testing_T_K`` are misleadingly named: the values
  are operational inputs in degrees Celsius, not Kelvin. They are
  canonicalized WITHOUT subtracting 273.15.
- ``Concentrations [mol/L]`` is deposition-BATH chemistry, never the
  deposited solid Ni/Mo stoichiometry.
- ``deposition_time_s`` is the nominal recipe parameter; CatBot's execution
  intentionally programs 2x that duration on the potentiostat.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from presage.ingest.issues import ParsedIssue

LEGACY_DEPOSITION_TEMP_KEY = "Deposition_T_K"
LEGACY_TESTING_TEMP_KEY = "Testing_T_K"

_EXP_START_TIME_FORMAT = "%d.%m.%Y at %H:%M"
_FOLDER_EXP_NUMBER_PATTERN = re.compile(r"exp[_-]?(\d+)\s*$", re.IGNORECASE)

_BATH_SPECIES_CANONICAL_MAP = {
    "NiSO4": "NiSO4",
    "Na2Mo": "Na2MoO4",
    "H2SO4": "H2SO4",
}

_WATER_CLEANING_KEYS = (
    "Water cleaning cycles after testing",
    "Water cleaning cycles after deposition",
    "Water cleaning time testing [s]",
    "Water cleaning time deposition [s]",
    "Water amount [ml]",
)

_MAPPED_INNER_KEYS = {
    "deposition_time_s",
    "deposition_current_density_cm2",
    LEGACY_DEPOSITION_TEMP_KEY,
    "Concentrations [mol/L]",
    "KOH concentration [wt %]",
    "HCl dipping time [s]",
    "HCl concentration [mol/L]",
    LEGACY_TESTING_TEMP_KEY,
    "general comment",
    "wire type",
    "KOH batch",
    "Deposition batch",
    "KOH filling volume",
    "Deposition filling volume",
    "Retained electrolyte",
    "Experiment start time",
    "Experiment cycle number",
    "Roll while depositing",
    "Protocol",
    "Wire rolling sequence",
    "Reference shift vs RHE [mV]",
    "Pumped volumes [ml]",
    "Realized deposition temperature C",
    *_WATER_CLEANING_KEYS,
}


@dataclass
class ParameterParseResult:
    fields: dict[str, Any] = field(default_factory=dict)
    issues: list[ParsedIssue] = field(default_factory=list)
    raw_inner: dict[str, Any] | None = None


def _parse_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return None


def _parse_experiment_start_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, _EXP_START_TIME_FORMAT)
    except ValueError:
        return None


def _folder_experiment_number(folder_name: str) -> int | None:
    match = _FOLDER_EXP_NUMBER_PATTERN.search(folder_name)
    if match is None:
        return None
    return int(match.group(1))


def _unwrap(raw: Any) -> dict[str, Any] | None:
    """CatBot writes parameter dicts wrapped under a single descriptive
    top-level key (the historical output-file name). Unwrap that; fall back
    to treating the top level as the parameter dict directly for
    forward/backward compatibility."""
    if not isinstance(raw, dict):
        return None
    if len(raw) == 1:
        (only_value,) = raw.values()
        if isinstance(only_value, dict):
            return only_value
    return raw


def parse_parameter_file(path: Path, legacy_folder_name: str) -> ParameterParseResult:
    result = ParameterParseResult()
    result.fields["legacy_folder_experiment_number"] = _folder_experiment_number(
        legacy_folder_name
    )

    try:
        raw_text = path.read_text()
        raw_json = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_parameter_file",
                message=f"Could not parse parameter JSON: {exc}",
                severity="error",
            )
        )
        return result

    inner = _unwrap(raw_json)
    if inner is None:
        result.issues.append(
            ParsedIssue(
                issue_code="malformed_parameter_file",
                message="Parameter JSON did not contain a parameter mapping.",
                severity="error",
            )
        )
        return result

    result.raw_inner = inner

    has_core_recognized_keys = (
        "deposition_time_s" in inner
        and LEGACY_DEPOSITION_TEMP_KEY in inner
        and LEGACY_TESTING_TEMP_KEY in inner
    )
    if not has_core_recognized_keys:
        result.issues.append(
            ParsedIssue(
                issue_code="unrecognized_legacy_schema",
                message=(
                    "Parameter file is missing one or more core recognized "
                    "legacy CatBot keys (deposition_time_s, "
                    f"{LEGACY_DEPOSITION_TEMP_KEY}, {LEGACY_TESTING_TEMP_KEY}); "
                    "extracting best-effort subset."
                ),
            )
        )

    f = result.fields

    nominal_time = inner.get("deposition_time_s")
    f["deposition_time_nominal_s"] = nominal_time
    f["deposition_time_expected_potentiostat_s"] = (
        2 * nominal_time if isinstance(nominal_time, (int, float)) else None
    )
    f["deposition_current_density_mA_cm2"] = inner.get("deposition_current_density_cm2")

    dep_temp_raw = inner.get(LEGACY_DEPOSITION_TEMP_KEY)
    f["deposition_temperature_target_c"] = dep_temp_raw
    f["legacy_temperature_field_name_deposition"] = (
        LEGACY_DEPOSITION_TEMP_KEY if LEGACY_DEPOSITION_TEMP_KEY in inner else None
    )
    f["legacy_temperature_field_value_deposition"] = dep_temp_raw

    test_temp_raw = inner.get(LEGACY_TESTING_TEMP_KEY)
    f["testing_temperature_target_c"] = test_temp_raw
    f["legacy_temperature_field_name_testing"] = (
        LEGACY_TESTING_TEMP_KEY if LEGACY_TESTING_TEMP_KEY in inner else None
    )
    f["legacy_temperature_field_value_testing"] = test_temp_raw

    f["legacy_realized_deposition_start_temperature_c"] = inner.get(
        "Realized deposition temperature C"
    )

    f["roll_while_depositing"] = _parse_bool(inner.get("Roll while depositing"))
    f["retained_electrolyte"] = _parse_bool(inner.get("Retained electrolyte"))
    f["wire_type"] = inner.get("wire type")
    f["deposition_fill_volume_ml"] = inner.get("Deposition filling volume")
    f["deposition_batch"] = inner.get("Deposition batch")
    f["wire_rolling_sequence"] = inner.get("Wire rolling sequence")

    f["experiment_cycle_number"] = inner.get("Experiment cycle number")
    f["experiment_start_time"] = _parse_experiment_start_time(
        inner.get("Experiment start time")
    )
    f["protocol"] = inner.get("Protocol")
    f["testing_protocol"] = inner.get("Protocol")
    f["general_comment"] = inner.get("general comment")

    bath_raw = inner.get("Concentrations [mol/L]")
    if isinstance(bath_raw, dict):
        f["bath_concentrations_raw_json"] = json.dumps(bath_raw, sort_keys=True)
        canonical_bath = {
            _BATH_SPECIES_CANONICAL_MAP.get(k, k): v for k, v in bath_raw.items()
        }
        f["bath_concentrations_canonical_json"] = json.dumps(
            canonical_bath, sort_keys=True
        )
        f["bath_NiSO4_mol_L"] = bath_raw.get("NiSO4")
        f["bath_Na2MoO4_mol_L"] = bath_raw.get("Na2Mo")
        f["bath_H2SO4_mol_L"] = bath_raw.get("H2SO4")

    pumped_volumes = inner.get("Pumped volumes [ml]")
    if pumped_volumes is not None:
        f["pumped_volumes_json"] = json.dumps(pumped_volumes, sort_keys=True)

    f["HCl_dipping_time_s"] = inner.get("HCl dipping time [s]")
    f["HCl_concentration_mol_L"] = inner.get("HCl concentration [mol/L]")

    water_cleaning = {k: inner[k] for k in _WATER_CLEANING_KEYS if k in inner}
    if water_cleaning:
        f["water_cleaning_json"] = json.dumps(water_cleaning, sort_keys=True)

    f["KOH_concentration_wt_pct"] = inner.get("KOH concentration [wt %]")
    f["KOH_batch"] = inner.get("KOH batch")
    f["KOH_filling_volume_ml"] = inner.get("KOH filling volume")
    f["reference_shift_vs_RHE_mV"] = inner.get("Reference shift vs RHE [mV]")

    # Never inferred from bath chemistry; populated only by an explicit
    # measured-composition source, which legacy CatBot exports do not
    # provide anywhere in this ingestion layer.
    f["measured_solid_composition_json"] = None
    f["measured_solid_composition_source"] = None
    f["measured_solid_composition_method"] = None
    result.issues.append(
        ParsedIssue(
            issue_code="missing_measured_solid_composition",
            message=(
                "No explicit measured solid Ni/Mo composition was found for "
                "this experiment; bath concentrations are not a substitute."
            ),
            severity="info",
        )
    )

    unmapped = {k: v for k, v in inner.items() if k not in _MAPPED_INNER_KEYS}
    if unmapped:
        f["unmapped_parameter_fields_json"] = json.dumps(unmapped, sort_keys=True)

    return result
