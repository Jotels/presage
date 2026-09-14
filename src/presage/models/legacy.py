"""Typed records produced by the legacy CatBot ingestion pipeline.

These models deliberately exclude any retrospective HER performance labels
(eta_100, overpotential, stability score, Tafel slope, ECSA-derived
performance, BO objective, or any other catalyst-performance target). See
docs/catbot_legacy_semantics.md for the rationale.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

IssueSeverity = Literal["error", "warning", "info"]

FileCategory = Literal[
    "parameters",
    "deposition",
    "testing",
    "temperature",
    "calibration",
    "plot",
    "other",
]


class LegacyIngestIssue(BaseModel):
    """A single machine-readable ingestion issue."""

    model_config = ConfigDict(extra="forbid")

    presage_experiment_id: str
    campaign: str
    source_relative_path: str
    severity: IssueSeverity
    issue_code: str
    message: str
    details_json: str | None = None


class LegacyFileInventoryRow(BaseModel):
    """One row per relevant raw source file, for traceability without
    copying raw data."""

    model_config = ConfigDict(extra="forbid")

    presage_experiment_id: str
    campaign: str
    source_relative_path: str
    category: FileCategory
    size_bytes: int
    sha256: str | None = None


class LegacyExperimentRecord(BaseModel):
    """The authoritative compact record for one legacy CatBot experiment.

    All fields except identity are optional: legacy experiments vary in
    which raw files and parameter keys are present, and a single malformed
    or partial experiment must not prevent ingestion of the rest of the
    campaign.
    """

    model_config = ConfigDict(extra="forbid")

    # --- Identity / provenance ---
    presage_experiment_id: str
    campaign: str
    source_relative_path: str
    legacy_folder_name: str
    legacy_folder_experiment_number: int | None = None
    experiment_cycle_number: int | None = None
    experiment_start_time: datetime | None = None
    parameter_json_relative_path: str | None = None
    parameter_json_sha256: str | None = None
    protocol: str | None = None
    general_comment: str | None = None

    # --- Deposition recipe ---
    deposition_time_nominal_s: float | None = None
    deposition_time_expected_potentiostat_s: float | None = None
    deposition_time_raw_constant_current_s: float | None = None
    deposition_duration_ratio_raw_to_nominal: float | None = None
    deposition_current_density_mA_cm2: float | None = None
    deposition_temperature_target_c: float | None = None
    legacy_realized_deposition_start_temperature_c: float | None = None
    legacy_temperature_field_name_deposition: str | None = None
    legacy_temperature_field_value_deposition: float | None = None
    legacy_temperature_field_name_testing: str | None = None
    legacy_temperature_field_value_testing: float | None = None
    roll_while_depositing: bool | None = None
    retained_electrolyte: bool | None = None
    wire_type: str | None = None
    deposition_fill_volume_ml: float | None = None
    deposition_batch: str | None = None
    wire_rolling_sequence: str | None = None

    # --- Bath chemistry (deposition-bath composition, NOT solid composition) ---
    bath_concentrations_raw_json: str | None = None
    bath_concentrations_canonical_json: str | None = None
    bath_NiSO4_mol_L: float | None = None
    bath_Na2MoO4_mol_L: float | None = None
    bath_H2SO4_mol_L: float | None = None
    pumped_volumes_json: str | None = None

    # --- Pretreatment ---
    HCl_dipping_time_s: float | None = None
    HCl_concentration_mol_L: float | None = None
    water_cleaning_json: str | None = None

    # --- Test conditions (conditions only, not performance) ---
    testing_temperature_target_c: float | None = None
    KOH_concentration_wt_pct: float | None = None
    KOH_batch: str | None = None
    KOH_filling_volume_ml: float | None = None
    reference_shift_vs_RHE_mV: float | None = None
    testing_protocol: str | None = None

    # --- Measured solid composition (only from explicit measurement source) ---
    measured_solid_composition_json: str | None = None
    measured_solid_composition_source: str | None = None
    measured_solid_composition_method: str | None = None

    # --- Raw deposition (Constant Current) trace ---
    raw_deposition_start_timestamp: datetime | None = None
    raw_deposition_end_timestamp: datetime | None = None
    raw_current_A_mean: float | None = None
    raw_current_A_median: float | None = None
    raw_current_A_std: float | None = None
    raw_current_A_p05: float | None = None
    raw_current_A_p95: float | None = None
    raw_current_A_min: float | None = None
    raw_current_A_max: float | None = None
    raw_working_electrode_voltage_V_mean: float | None = None
    raw_working_electrode_voltage_V_median: float | None = None
    raw_working_electrode_voltage_V_std: float | None = None
    raw_working_electrode_voltage_V_p05: float | None = None
    raw_working_electrode_voltage_V_p95: float | None = None
    raw_working_electrode_voltage_V_min: float | None = None
    raw_working_electrode_voltage_V_max: float | None = None
    raw_working_electrode_voltage_V_initial_10pct_median: float | None = None
    raw_working_electrode_voltage_V_final_10pct_median: float | None = None
    raw_working_electrode_voltage_V_slope_V_per_s: float | None = None
    raw_applied_charge_C: float | None = None
    deposition_step_names_json: str | None = None
    deposition_csv_relative_path: str | None = None
    deposition_csv_sha256: str | None = None

    # --- Temperature trace over the actual Constant Current interval ---
    temp_electrolyte_c_mean: float | None = None
    temp_electrolyte_c_median: float | None = None
    temp_electrolyte_c_std: float | None = None
    temp_electrolyte_c_min: float | None = None
    temp_electrolyte_c_max: float | None = None
    temp_electrolyte_c_p05: float | None = None
    temp_electrolyte_c_p95: float | None = None
    temp_copper_holder_dep_c_mean: float | None = None
    temp_copper_holder_dep_c_median: float | None = None
    temp_copper_holder_dep_c_std: float | None = None
    temp_copper_holder_dep_c_min: float | None = None
    temp_copper_holder_dep_c_max: float | None = None
    heating_power_dep_mean: float | None = None
    heating_power_dep_median: float | None = None
    heating_power_dep_min: float | None = None
    heating_power_dep_max: float | None = None
    temperature_sensor_keys_json: str | None = None
    temperature_json_relative_path: str | None = None
    temperature_json_sha256: str | None = None

    # --- Best-effort testing-interval temperature summary ---
    testing_temp_koh_c_mean: float | None = None
    testing_temp_koh_c_median: float | None = None
    testing_temp_koh_c_std: float | None = None
    testing_temp_koh_c_min: float | None = None
    testing_temp_koh_c_max: float | None = None
    testing_temp_copper_holder_test_c_mean: float | None = None
    testing_temp_copper_holder_test_c_median: float | None = None
    testing_temp_copper_holder_test_c_std: float | None = None
    testing_temp_copper_holder_test_c_min: float | None = None
    testing_temp_copper_holder_test_c_max: float | None = None

    # --- Testing file inventory / protocol structure (no performance) ---
    testing_csv_relative_path: str | None = None
    testing_csv_sha256: str | None = None
    testing_start_timestamp: datetime | None = None
    testing_end_timestamp: datetime | None = None
    testing_row_count: int | None = None
    testing_step_counts_json: str | None = None

    # --- Forward-compatible catch-all for unmapped raw parameter keys ---
    unmapped_parameter_fields_json: str | None = None
