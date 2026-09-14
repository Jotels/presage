"""Orchestration of the legacy CatBot ingestion pipeline.

Reads only from the legacy raw-data root (treated as read-only) and writes
only into the given output/docs directories -- never back into the legacy
source tree.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from presage.ingest import deposition, parameters, temperature, testing
from presage.ingest.discovery import (
    CANONICAL_CAMPAIGNS,
    DiscoveredExperiment,
    discover_campaign_dirs,
    discover_experiments_in_campaign,
    generate_presage_experiment_id,
    parameter_dict_candidates,
)
from presage.ingest.hashing import sha256_file
from presage.ingest.issues import ParsedIssue
from presage.models.legacy import (
    FileCategory,
    LegacyExperimentRecord,
    LegacyFileInventoryRow,
    LegacyIngestIssue,
)

DEPOSITION_DURATION_RELATIVE_TOLERANCE = 0.15
"""Relative tolerance, against the *expected* 2x-nominal potentiostat
duration, before an `unexpected_deposition_duration` issue is raised."""

_IGNORED_FILE_NAMES = {".DS_Store"}


@dataclass
class IngestResult:
    records: list[LegacyExperimentRecord] = field(default_factory=list)
    issues: list[LegacyIngestIssue] = field(default_factory=list)
    file_inventory: list[LegacyFileInventoryRow] = field(default_factory=list)
    campaigns_discovered: list[str] = field(default_factory=list)
    experiment_count_by_campaign: dict[str, int] = field(default_factory=dict)
    duplicate_id_count: int = 0


def _categorize_file(name: str) -> FileCategory:
    lower = name.lower()
    if lower.endswith("parameter_dict.json"):
        return "parameters"
    if "optdep" in lower and lower.endswith(".csv"):
        return "deposition"
    if lower.startswith("testing_data") and lower.endswith(".csv"):
        return "testing"
    if lower == "temperature_data.json":
        return "temperature"
    if "calibration" in lower and lower.endswith(".csv"):
        return "calibration"
    if lower.endswith(".png"):
        return "plot"
    return "other"


def _build_file_inventory(
    experiment_dir: Path, presage_id: str, campaign: str, root: Path
) -> list[LegacyFileInventoryRow]:
    rows: list[LegacyFileInventoryRow] = []
    for p in sorted(experiment_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name in _IGNORED_FILE_NAMES or p.name.startswith("._"):
            continue
        rel = p.relative_to(root).as_posix()
        try:
            sha = sha256_file(p)
        except OSError:
            sha = None
        rows.append(
            LegacyFileInventoryRow(
                presage_experiment_id=presage_id,
                campaign=campaign,
                source_relative_path=rel,
                category=_categorize_file(p.name),
                size_bytes=p.stat().st_size,
                sha256=sha,
            )
        )
    return rows


def _to_issue(
    parsed: ParsedIssue,
    presage_id: str,
    campaign: str,
    source_relative_path: str,
) -> LegacyIngestIssue:
    return LegacyIngestIssue(
        presage_experiment_id=presage_id,
        campaign=campaign,
        source_relative_path=source_relative_path,
        severity=parsed.severity,  # type: ignore[arg-type]
        issue_code=parsed.issue_code,
        message=parsed.message,
        details_json=json.dumps(parsed.details) if parsed.details else None,
    )


def _process_experiment(
    discovered: DiscoveredExperiment, root: Path
) -> tuple[
    LegacyExperimentRecord, list[LegacyIngestIssue], list[LegacyFileInventoryRow]
]:
    campaign = discovered.campaign
    rel_path = discovered.source_relative_path
    presage_id = generate_presage_experiment_id(campaign, rel_path)

    issues: list[LegacyIngestIssue] = []

    def add_issue(parsed: ParsedIssue) -> None:
        issues.append(_to_issue(parsed, presage_id, campaign, rel_path))

    fields: dict[str, Any] = {
        "presage_experiment_id": presage_id,
        "campaign": campaign,
        "source_relative_path": rel_path,
        "legacy_folder_name": discovered.legacy_folder_name,
    }

    # --- Parameters ---
    param_candidates = parameter_dict_candidates(discovered.path)
    if not param_candidates:
        add_issue(
            ParsedIssue(
                issue_code="missing_parameter_file",
                message="No *parameter_dict.json file found in experiment directory.",
                severity="error",
            )
        )
    else:
        if len(param_candidates) > 1:
            add_issue(
                ParsedIssue(
                    issue_code="multiple_parameter_files",
                    message=(
                        "Multiple parameter_dict.json candidates found; using "
                        f"{param_candidates[0].name} deterministically. "
                        f"All candidates: {[p.name for p in param_candidates]}"
                    ),
                )
            )
        chosen = param_candidates[0]
        param_result = parameters.parse_parameter_file(
            chosen, discovered.legacy_folder_name
        )
        fields.update(param_result.fields)
        fields["parameter_json_relative_path"] = chosen.relative_to(root).as_posix()
        try:
            fields["parameter_json_sha256"] = sha256_file(chosen)
        except OSError:
            fields["parameter_json_sha256"] = None
        for parsed_issue in param_result.issues:
            add_issue(parsed_issue)

    # --- Deposition trace ---
    dep_window: tuple[datetime, datetime] | None = None
    dep_path = deposition.find_deposition_csv(discovered.path)
    if dep_path is None:
        add_issue(
            ParsedIssue(
                issue_code="missing_deposition_file",
                message=(
                    "No deposition (*optdep*.csv) file found in experiment directory."
                ),
            )
        )
    else:
        dep_result = deposition.parse_deposition_csv(dep_path)
        fields.update(dep_result.fields)
        fields["deposition_csv_relative_path"] = dep_path.relative_to(root).as_posix()
        try:
            fields["deposition_csv_sha256"] = sha256_file(dep_path)
        except OSError:
            fields["deposition_csv_sha256"] = None
        for parsed_issue in dep_result.issues:
            add_issue(parsed_issue)
        if dep_result.raw_deposition_start_dt and dep_result.raw_deposition_end_dt:
            dep_window = (
                dep_result.raw_deposition_start_dt,
                dep_result.raw_deposition_end_dt,
            )

    # --- Deposition duration ratio / unexpected-duration check ---
    nominal = fields.get("deposition_time_nominal_s")
    raw_duration = fields.get("deposition_time_raw_constant_current_s")
    if (
        isinstance(nominal, (int, float))
        and nominal > 0
        and isinstance(raw_duration, (int, float))
    ):
        fields["deposition_duration_ratio_raw_to_nominal"] = raw_duration / nominal
        expected = 2 * nominal
        relative_diff = abs(raw_duration - expected) / expected
        if relative_diff > DEPOSITION_DURATION_RELATIVE_TOLERANCE:
            add_issue(
                ParsedIssue(
                    issue_code="unexpected_deposition_duration",
                    message=(
                        "Raw Constant Current duration deviates from the "
                        "expected 2x-nominal potentiostat duration by more "
                        f"than {DEPOSITION_DURATION_RELATIVE_TOLERANCE:.0%}."
                    ),
                    details={
                        "deposition_time_nominal_s": nominal,
                        "deposition_time_expected_potentiostat_s": expected,
                        "deposition_time_raw_constant_current_s": raw_duration,
                        "relative_difference": relative_diff,
                        "tolerance": DEPOSITION_DURATION_RELATIVE_TOLERANCE,
                    },
                )
            )

    # --- Testing inventory ---
    test_window: tuple[datetime, datetime] | None = None
    test_path = testing.find_testing_csv(discovered.path)
    if test_path is None:
        add_issue(
            ParsedIssue(
                issue_code="missing_testing_file",
                message="No Testing_data*.csv file found in experiment directory.",
            )
        )
    else:
        test_result = testing.parse_testing_csv(test_path)
        fields.update(test_result.fields)
        fields["testing_csv_relative_path"] = test_path.relative_to(root).as_posix()
        try:
            fields["testing_csv_sha256"] = sha256_file(test_path)
        except OSError:
            fields["testing_csv_sha256"] = None
        for parsed_issue in test_result.issues:
            add_issue(parsed_issue)
        if test_result.start_dt and test_result.end_dt:
            test_window = (test_result.start_dt, test_result.end_dt)

    # --- Temperature trace ---
    temp_path = temperature.find_temperature_json(discovered.path)
    if temp_path is None:
        add_issue(
            ParsedIssue(
                issue_code="missing_temperature_file",
                message="No temperature_data.json file found in experiment directory.",
            )
        )
    else:
        temp_result = temperature.parse_temperature_json(
            temp_path, dep_window, test_window
        )
        fields.update(temp_result.fields)
        fields["temperature_json_relative_path"] = temp_path.relative_to(
            root
        ).as_posix()
        try:
            fields["temperature_json_sha256"] = sha256_file(temp_path)
        except OSError:
            fields["temperature_json_sha256"] = None
        for parsed_issue in temp_result.issues:
            add_issue(parsed_issue)

    known_fields = set(LegacyExperimentRecord.model_fields)
    clean_fields = {k: v for k, v in fields.items() if k in known_fields}
    try:
        record = LegacyExperimentRecord.model_validate(clean_fields)
    except ValidationError as exc:
        add_issue(
            ParsedIssue(
                issue_code="malformed_parameter_file",
                message=f"Failed to build experiment record: {exc}",
                severity="error",
            )
        )
        record = LegacyExperimentRecord(
            presage_experiment_id=presage_id,
            campaign=campaign,
            source_relative_path=rel_path,
            legacy_folder_name=discovered.legacy_folder_name,
        )

    file_rows = _build_file_inventory(discovered.path, presage_id, campaign, root)

    return record, issues, file_rows


def run_legacy_ingest(root: Path) -> IngestResult:
    result = IngestResult()
    seen_ids: Counter[str] = Counter()

    for campaign_dir in discover_campaign_dirs(root):
        campaign = campaign_dir.name
        result.campaigns_discovered.append(campaign)
        experiments = discover_experiments_in_campaign(campaign_dir, root)
        result.experiment_count_by_campaign[campaign] = len(experiments)
        for discovered in experiments:
            record, issues, file_rows = _process_experiment(discovered, root)
            seen_ids[record.presage_experiment_id] += 1
            result.records.append(record)
            result.issues.extend(issues)
            result.file_inventory.extend(file_rows)

    result.duplicate_id_count = sum(c - 1 for c in seen_ids.values() if c > 1)
    return result


_RECORD_COLUMNS = list(LegacyExperimentRecord.model_fields)
_ISSUE_COLUMNS = list(LegacyIngestIssue.model_fields)
_FILE_COLUMNS = list(LegacyFileInventoryRow.model_fields)


def records_to_dataframe(records: list[LegacyExperimentRecord]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=_RECORD_COLUMNS)
    return pd.DataFrame([r.model_dump() for r in records], columns=_RECORD_COLUMNS)


def issues_to_dataframe(issues: list[LegacyIngestIssue]) -> pd.DataFrame:
    if not issues:
        return pd.DataFrame(columns=_ISSUE_COLUMNS)
    return pd.DataFrame([i.model_dump() for i in issues], columns=_ISSUE_COLUMNS)


def file_inventory_to_dataframe(rows: list[LegacyFileInventoryRow]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=_FILE_COLUMNS)
    return pd.DataFrame([r.model_dump() for r in rows], columns=_FILE_COLUMNS)


def write_outputs(result: IngestResult, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records_df = records_to_dataframe(result.records)
    issues_df = issues_to_dataframe(result.issues)
    files_df = file_inventory_to_dataframe(result.file_inventory)

    paths = {
        "experiments_csv": output_dir / "legacy_experiments.csv",
        "experiments_parquet": output_dir / "legacy_experiments.parquet",
        "issues_csv": output_dir / "legacy_ingest_issues.csv",
        "file_inventory_csv": output_dir / "legacy_file_inventory.csv",
    }
    records_df.to_csv(paths["experiments_csv"], index=False)
    records_df.to_parquet(paths["experiments_parquet"], index=False)
    issues_df.to_csv(paths["issues_csv"], index=False)
    files_df.to_csv(paths["file_inventory_csv"], index=False)
    return paths


def _issue_counts(issues: list[LegacyIngestIssue]) -> dict[str, dict[str, int]]:
    by_severity: Counter[str] = Counter(i.severity for i in issues)
    by_code: Counter[str] = Counter(i.issue_code for i in issues)
    return {"by_severity": dict(by_severity), "by_code": dict(by_code)}


def write_manifest(
    result: IngestResult, root: Path, output_dir: Path, manifest_path: Path
) -> Path:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    counts = _issue_counts(result.issues)
    total_experiments = len(result.records)
    missing_composition = sum(
        1 for i in result.issues if i.issue_code == "missing_measured_solid_composition"
    )
    ratios = [
        r.deposition_duration_ratio_raw_to_nominal
        for r in result.records
        if r.deposition_duration_ratio_raw_to_nominal is not None
    ]
    ratio_summary = ""
    if ratios:
        sorted_ratios = sorted(ratios)
        n = len(sorted_ratios)
        median_ratio = (
            sorted_ratios[n // 2]
            if n % 2
            else (sorted_ratios[n // 2 - 1] + sorted_ratios[n // 2]) / 2
        )
        ratio_summary = (
            f"- min: {min(ratios):.3f}\n"
            f"- median: {median_ratio:.3f}\n"
            f"- max: {max(ratios):.3f}\n"
            f"- n: {n}\n"
        )

    lines = [
        "# PRESAGE Legacy CatBot Data Manifest",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        "",
        f"Input root: `{root}`",
        "",
        "## Regeneration command",
        "",
        "```bash",
        f"uv run presage ingest-legacy --root {root} --output {output_dir}",
        "```",
        "",
        "## Campaigns discovered",
        "",
    ]
    for campaign in CANONICAL_CAMPAIGNS:
        n = result.experiment_count_by_campaign.get(campaign, 0)
        lines.append(f"- {campaign}: {n} experiments")
    other_campaigns = set(result.experiment_count_by_campaign) - set(
        CANONICAL_CAMPAIGNS
    )
    for campaign in sorted(other_campaigns):
        n = result.experiment_count_by_campaign[campaign]
        lines.append(f"- {campaign} (non-canonical): {n} experiments")
    lines += [
        "",
        f"**Total experiments:** {total_experiments}",
        f"**Duplicate experiment IDs:** {result.duplicate_id_count}",
        "",
        "## Deposition duration ratio (raw Constant Current / nominal)",
        "",
        ratio_summary or "_No ratios available._",
        "## Issue counts",
        "",
        "### By severity",
        "",
    ]
    for sev, n in sorted(counts["by_severity"].items()):
        lines.append(f"- {sev}: {n}")
    lines += ["", "### By code", ""]
    for code, n in sorted(counts["by_code"].items()):
        lines.append(f"- {code}: {n}")
    lines += [
        "",
        "## Measured solid composition availability",
        "",
        f"- Experiments with an explicit measured solid composition: "
        f"{total_experiments - missing_composition}",
        f"- Experiments missing a measured solid composition: {missing_composition}",
        "",
        "## Schema variants encountered",
        "",
        "- Parameter JSON: single-key-wrapped dict containing the legacy "
        "CatBot parameter mapping (see docs/catbot_legacy_semantics.md).",
        "- A small number of experiments' `temperature_data.json` files "
        "were unreadable (e.g. null-byte/corrupted); handled as "
        "`malformed_temperature_file`.",
        "- A handful of experiments have only a parameter file (no "
        "deposition/testing CSV); handled as `missing_deposition_file` / "
        "`missing_testing_file` without failing the campaign.",
        "",
        "## Provenance policy",
        "",
        "`catbot_legacy_data/` is treated strictly read-only: nothing in "
        "this pipeline modifies, renames, moves, or deletes any legacy "
        "source file, and no generated file is ever written into it. "
        "Every experiment record and file-inventory row links back to the "
        "raw source via `source_relative_path` and a SHA256 hash.",
        "",
        "## Outcome-label separation",
        "",
        "This layer intentionally excludes eta_100, overpotential, "
        "stability score, Tafel slope, ECSA-derived performance, BO "
        "objective, or any other catalyst-performance target. See "
        "docs/catbot_legacy_semantics.md.",
        "",
        "## Data dictionary",
        "",
        "See `LegacyExperimentRecord` in `src/presage/models/legacy.py` for "
        "the authoritative field list, types, and grouping (identity, "
        "deposition recipe, bath chemistry, pretreatment, test conditions, "
        "measured solid composition, raw deposition trace, temperature "
        "trace, testing file inventory).",
        "",
    ]
    manifest_path.write_text("\n".join(lines))
    return manifest_path
