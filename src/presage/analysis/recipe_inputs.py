"""The recipe side of the descriptor factory, behind a fail-closed gate.

WHAT THIS GUARDS. The next PR joins `eta_100` to this factory's output. Until
then the factory must be able to prove it never saw an outcome. It therefore
never receives the experiment dataframe: it names, in advance, every column
it intends to read, and reads only those. A column whose name looks like a
performance label aborts the run rather than being quietly skipped, so the
manifest can never claim purity while sitting next to an unsealed outcome.

Matching is by NAME TOKEN, not substring. `retained_electrolyte` contains the
letters "eta" and is perfectly innocent; `deposition_time_expected_potentiostat_s`
contains "potentiost" and is a synthesis variable. Tokenising the name avoids
both false alarms while still catching `eta_100`, `overpotential`, `reward`.

WHAT IS DELIBERATELY NOT READ. Every `testing_*` column. They describe the
measurement cell the outcome was recorded in, not the synthesis that made the
film. Reading them would let measurement context leak into a descriptor that
is supposed to be about deposition physics alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

# --- Physical constants and the FIXED, PREDECLARED parameter grids --------

BOLTZMANN_eV_per_K = 8.617333262e-5
CELSIUS_TO_KELVIN = 273.15

# Arrhenius probe barriers. Hypothesis probes spanning weak surface diffusion
# to strong bulk-like trapping -- NOT fitted activation energies.
ARRHENIUS_BARRIERS_eV: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)

RoleName = Literal[
    "identity",
    "bath",
    "thermal",
    "current",
    "voltage",
    "time",
    "charge",
]


@dataclass(frozen=True)
class RecipeColumn:
    """One experiment-table column this factory is allowed to read."""

    name: str
    role: RoleName
    why: str
    required: bool = True


# THE ALLOWLIST. Anything not named here is never loaded.
RECIPE_COLUMN_ALLOWLIST: tuple[RecipeColumn, ...] = (
    RecipeColumn("presage_experiment_id", "identity", "stable experiment identity"),
    RecipeColumn("campaign", "identity", "provenance / batch stratum"),
    # --- bath chemistry: the only bridge to film composition we have ---
    RecipeColumn("bath_NiSO4_mol_L", "bath", "Ni precursor molarity"),
    RecipeColumn("bath_Na2MoO4_mol_L", "bath", "Mo precursor molarity"),
    RecipeColumn("bath_H2SO4_mol_L", "bath", "bath acidity"),
    # --- thermal: realized first, configured target as documented fallback ---
    RecipeColumn(
        "temp_electrolyte_c_mean",
        "thermal",
        "realized electrolyte temperature over the Constant Current interval",
    ),
    RecipeColumn(
        "legacy_realized_deposition_start_temperature_c",
        "thermal",
        "legacy realized start temperature; second fallback",
    ),
    RecipeColumn(
        "deposition_temperature_target_c",
        "thermal",
        "configured setpoint (Celsius despite the legacy _T_K key); last resort",
    ),
    # --- drive ---
    RecipeColumn(
        "deposition_current_density_mA_cm2",
        "current",
        "galvanostatic setpoint; the only area-normalised current available",
    ),
    RecipeColumn(
        "raw_working_electrode_voltage_V_median",
        "voltage",
        "realized deposition cell voltage, legacy process sign convention",
    ),
    RecipeColumn(
        "raw_working_electrode_voltage_V_slope_V_per_s",
        "voltage",
        "monotonic voltage drift during deposition",
    ),
    RecipeColumn(
        "raw_working_electrode_voltage_V_std",
        "voltage",
        "voltage excursion magnitude; distinct from monotonic drift",
    ),
    # --- dose ---
    RecipeColumn(
        "deposition_time_raw_constant_current_s",
        "time",
        "measured Constant Current duration",
    ),
    RecipeColumn(
        "deposition_time_expected_potentiostat_s",
        "time",
        "2x nominal, the documented expectation; fallback when raw is absent",
    ),
    RecipeColumn(
        "raw_applied_charge_C", "charge", "integrated deposition charge", required=False
    ),
)

# Name TOKENS that mark a performance label. Compared against the column
# name split on separators, so innocent substrings never trip the gate.
FORBIDDEN_NAME_TOKENS: frozenset[str] = frozenset(
    {
        "eta",
        "eta100",
        "overpotential",
        "potential",
        "reward",
        "objective",
        "score",
        "tafel",
        "performance",
        "activity",
        "onset",
        "durability",
        "degradation",
    }
)
# Whole-name patterns that no token split would catch.
FORBIDDEN_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"eta[_\-]?\d+", re.IGNORECASE),
    re.compile(r"her[_\-]?(perf|result|outcome|metric)", re.IGNORECASE),
    re.compile(r"stability[_\-]?outcome", re.IGNORECASE),
)

# Columns describing the TESTING cell rather than the synthesis. Excluded on
# purpose: they are the conditions the outcome was measured under.
EXCLUDED_COLUMN_PREFIXES: tuple[str, ...] = ("testing_",)

_TOKEN_SPLIT = re.compile(r"[^A-Za-z0-9]+")


class OutcomeLeakageError(RuntimeError):
    """A performance label was present where this factory can reach it.

    Raised rather than skipped. The factory's whole claim is that the
    descriptors were frozen before any outcome was opened, and that claim is
    only worth something if violating it is loud.
    """


def name_tokens(column: str) -> set[str]:
    return {token.lower() for token in _TOKEN_SPLIT.split(column) if token}


def looks_like_outcome(column: str) -> bool:
    """Does this column name denote a measured performance label?"""
    if name_tokens(column) & FORBIDDEN_NAME_TOKENS:
        return True
    return any(pattern.search(column) for pattern in FORBIDDEN_NAME_PATTERNS)


def audit_source_columns(columns: list[str]) -> list[str]:
    """Outcome-looking columns present in the source table."""
    return sorted(column for column in columns if looks_like_outcome(column))


@dataclass(frozen=True)
class RecipeTable:
    """The allowlisted slice of the experiment table, and how it was read."""

    frame: pd.DataFrame
    columns_read: tuple[str, ...]
    outcome_columns_in_source: tuple[str, ...]
    excluded_by_prefix: tuple[str, ...]
    n_source_columns: int


def load_recipe_table(path: Path) -> RecipeTable:
    """Read ONLY the allowlisted recipe columns. Fail closed on outcomes."""
    header = pd.read_csv(path, nrows=0)
    source_columns = list(header.columns)

    for column in RECIPE_COLUMN_ALLOWLIST:
        if looks_like_outcome(column.name):
            raise OutcomeLeakageError(
                f"the allowlist itself names an outcome-like column "
                f"{column.name!r}; refusing to read the experiment table"
            )

    present_outcomes = audit_source_columns(source_columns)
    if present_outcomes:
        raise OutcomeLeakageError(
            f"the experiment table at {path.name} contains outcome-like "
            f"column(s) {present_outcomes}. This factory must be frozen "
            "BEFORE any performance label is available; refusing to run "
            "beside one. Build the descriptors from an outcome-free table, "
            "then join the outcome downstream."
        )

    missing = [
        column.name
        for column in RECIPE_COLUMN_ALLOWLIST
        if column.required and column.name not in source_columns
    ]
    if missing:
        raise OutcomeLeakageError(
            f"the experiment table is missing required recipe columns {missing}"
        )

    wanted = [
        column.name
        for column in RECIPE_COLUMN_ALLOWLIST
        if column.name in source_columns
    ]
    frame = pd.read_csv(path, usecols=wanted)[wanted]
    excluded = tuple(
        column
        for column in source_columns
        if column.startswith(EXCLUDED_COLUMN_PREFIXES)
    )
    return RecipeTable(
        frame=frame,
        columns_read=tuple(wanted),
        outcome_columns_in_source=tuple(present_outcomes),
        excluded_by_prefix=excluded,
        n_source_columns=len(source_columns),
    )


# --- Canonical recipe variables -------------------------------------------


@dataclass(frozen=True)
class ResolvedColumn:
    """A canonical quantity plus which source column supplied each value."""

    values: pd.Series
    source: pd.Series
    policy: tuple[str, ...]


def _coalesce(frame: pd.DataFrame, order: list[str]) -> ResolvedColumn:
    """First non-null wins, in the declared preference order."""
    values = pd.Series(np.nan, index=frame.index, dtype=float)
    source = pd.Series("unavailable", index=frame.index, dtype=object)
    for name in order:
        if name not in frame.columns:
            continue
        candidate = pd.to_numeric(frame[name], errors="coerce")
        take = values.isna() & candidate.notna()
        values = values.where(~take, candidate)
        source = source.where(~take, name)
    return ResolvedColumn(values=values, source=source, policy=tuple(order))


# Realized measurement first, configured setpoint last. Declared here so the
# manifest can state the rule rather than a reader having to infer it.
TEMPERATURE_PREFERENCE = [
    "temp_electrolyte_c_mean",
    "legacy_realized_deposition_start_temperature_c",
    "deposition_temperature_target_c",
]
TIME_PREFERENCE = [
    "deposition_time_raw_constant_current_s",
    "deposition_time_expected_potentiostat_s",
]


@dataclass(frozen=True)
class RecipeVariables:
    """The canonical deposition variables, one row per experiment."""

    frame: pd.DataFrame
    sources: dict[str, ResolvedColumn]
    issues: list[dict[str, str]]


def resolve_recipe_variables(table: RecipeTable) -> RecipeVariables:
    """Turn allowlisted columns into the canonical deposition quantities."""
    raw = table.frame
    out = pd.DataFrame(index=raw.index)
    out["experiment_id"] = raw["presage_experiment_id"].astype(str)
    out["campaign"] = raw["campaign"].astype(str)

    issues: list[dict[str, str]] = []

    ni = pd.to_numeric(raw["bath_NiSO4_mol_L"], errors="coerce")
    mo = pd.to_numeric(raw["bath_Na2MoO4_mol_L"], errors="coerce")
    total_metal = ni + mo
    with np.errstate(invalid="ignore", divide="ignore"):
        bath_x_mo = mo / total_metal
    bath_x_mo = bath_x_mo.where(total_metal > 0.0)
    out["bath_x_Mo"] = bath_x_mo
    out["bath_total_metal_mol_L"] = total_metal
    out["bath_H2SO4_mol_L"] = pd.to_numeric(raw["bath_H2SO4_mol_L"], errors="coerce")

    temperature = _coalesce(raw, TEMPERATURE_PREFERENCE)
    out["deposition_T_K"] = temperature.values + CELSIUS_TO_KELVIN
    duration = _coalesce(raw, TIME_PREFERENCE)
    out["deposition_time_s"] = duration.values

    out["current_density_mA_cm2"] = pd.to_numeric(
        raw["deposition_current_density_mA_cm2"], errors="coerce"
    )
    out["deposition_voltage_V"] = pd.to_numeric(
        raw["raw_working_electrode_voltage_V_median"], errors="coerce"
    )
    out["deposition_voltage_drift_V_per_s"] = pd.to_numeric(
        raw["raw_working_electrode_voltage_V_slope_V_per_s"], errors="coerce"
    )
    out["deposition_voltage_excursion_V"] = pd.to_numeric(
        raw["raw_working_electrode_voltage_V_std"], errors="coerce"
    )
    if "raw_applied_charge_C" in raw.columns:
        out["applied_charge_C"] = pd.to_numeric(
            raw["raw_applied_charge_C"], errors="coerce"
        )
    else:
        out["applied_charge_C"] = np.nan

    for name, minimum in (
        ("bath_total_metal_mol_L", 0.0),
        ("deposition_T_K", 0.0),
        ("deposition_time_s", 0.0),
        ("current_density_mA_cm2", 0.0),
    ):
        bad = out[name].notna() & (out[name] <= minimum)
        for experiment_id in out.loc[bad, "experiment_id"]:
            issues.append(
                {
                    "issue_code": "nonphysical_recipe_value",
                    "severity": "error",
                    "experiment_id": str(experiment_id),
                    "message": f"{name} is not strictly positive",
                }
            )
    missing_bath = out["bath_x_Mo"].isna()
    for experiment_id in out.loc[missing_bath, "experiment_id"]:
        issues.append(
            {
                "issue_code": "bath_composition_unavailable",
                "severity": "error",
                "experiment_id": str(experiment_id),
                "message": (
                    "no bath Mo fraction; every BATH-CONDITIONED "
                    "composition-weighted descriptor is null for this "
                    "experiment. The uniform negative-control kernel does not "
                    "use bath composition, so its descriptors remain defined"
                ),
            }
        )

    out = out.sort_values("experiment_id", kind="stable").reset_index(drop=True)
    return RecipeVariables(
        frame=out,
        sources={"deposition_T_K": temperature, "deposition_time_s": duration},
        issues=issues,
    )
