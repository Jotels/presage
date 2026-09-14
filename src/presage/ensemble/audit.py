"""Independent integrity audit of a generated bulk ensemble.

The audit deliberately re-derives everything from the authoritative
on-disk `PortableStructure` JSON files rather than trusting the generated
tables: it recomputes structure IDs, file hashes, compositions, and sanity
thresholds, and cross-checks the tables and manifest against them.

Any `error` finding means the ensemble on disk is not trustworthy and the
CLI exits non-zero.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from presage.ensemble.composition import canonical_x, composition_hypothesis_id
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.generator import MANIFEST_FILENAME, manifest_path
from presage.ensemble.records import IssueSeverity
from presage.ensemble.store import STRUCTURES_DIRNAME, read_structure_json
from presage.ensemble.validate import (
    realized_x_Mo,
    species_counts,
    validate_structure,
)
from presage.ingest.hashing import sha256_file
from presage.structures.model import portable_from_ase, portable_to_ase

_REQUIRED_FILES = (
    "composition_hypotheses.csv",
    "experiment_composition_support.csv",
    "structures.csv",
    "generation_issues.csv",
    MANIFEST_FILENAME,
)


@dataclass
class AuditFinding:
    code: str
    severity: IssueSeverity
    message: str
    structure_id: str | None = None


@dataclass
class AuditReport:
    findings: list[AuditFinding] = field(default_factory=list)
    n_structures_checked: int = 0
    n_experiments: int = 0
    n_links: int = 0
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors


def audit_bulk_ensemble(root: Path, config: BulkEnsembleConfig) -> AuditReport:
    report = AuditReport()

    def add(
        code: str,
        severity: IssueSeverity,
        message: str,
        structure_id: str | None = None,
    ) -> None:
        report.findings.append(AuditFinding(code, severity, message, structure_id))

    def fail(code: str, message: str, structure_id: str | None = None) -> None:
        add(code, "error", message, structure_id)

    def warn(code: str, message: str, structure_id: str | None = None) -> None:
        add(code, "warning", message, structure_id)

    for name in _REQUIRED_FILES:
        if not (root / name).is_file():
            fail("missing_output_file", f"required output file is missing: {name}")
    if report.errors:
        return report

    manifest = json.loads(manifest_path(root).read_text())
    report.manifest = manifest

    # --- manifest vs on-disk table hashes ---
    for name, expected in (manifest.get("output_sha256") or {}).items():
        target = root / name
        if not target.is_file():
            fail("manifest_file_missing", f"manifest lists {name}, which is missing")
            continue
        actual = sha256_file(target)
        if actual != expected:
            fail(
                "manifest_hash_mismatch",
                f"{name} sha256 {actual} does not match manifest value {expected}",
            )

    hypotheses = pd.read_csv(root / "composition_hypotheses.csv")
    support = pd.read_csv(root / "experiment_composition_support.csv")
    structures = pd.read_csv(root / "structures.csv")
    issues = pd.read_csv(root / "generation_issues.csv")

    _audit_hypotheses(hypotheses, fail)
    report.n_experiments, report.n_links = _audit_support(
        support, hypotheses, fail, warn
    )
    report.n_structures_checked = _audit_structures(
        root, structures, hypotheses, config, fail, warn
    )
    _audit_generation_issues(issues, manifest, add, fail)
    _audit_manifest_counts(
        manifest, hypotheses, support, structures, issues, report.n_experiments, fail
    )
    _audit_source_provenance(manifest, fail, warn)
    return report


def _audit_hypotheses(hypotheses: pd.DataFrame, fail: Any) -> None:
    if hypotheses.empty:
        fail("empty_composition_support", "composition_hypotheses.csv has no rows")
        return
    for row in hypotheses.to_dict("records"):
        recomputed = composition_hypothesis_id(
            x_Mo=float(row["x_Mo"]),
            support_tier=row["support_tier"],
            is_deposit_candidate=bool(row["is_deposit_candidate"]),
            is_elemental_reference=bool(row["is_elemental_reference"]),
            schema_version=int(row["schema_version"]),
        )
        if recomputed != row["composition_hypothesis_id"]:
            fail(
                "composition_hypothesis_id_mismatch",
                f"composition hypothesis for x_Mo={row['x_Mo']} has ID "
                f"{row['composition_hypothesis_id']}, recomputed {recomputed}",
            )
        if abs(float(row["x_Mo"]) + float(row["x_Ni"]) - 1.0) > 1e-9:
            fail(
                "composition_fractions_do_not_sum",
                f"x_Mo + x_Ni != 1 for {row['composition_hypothesis_id']}",
            )
    duplicates = [
        cid
        for cid, count in Counter(hypotheses["composition_hypothesis_id"]).items()
        if count > 1
    ]
    if duplicates:
        fail(
            "duplicate_composition_hypothesis_id",
            f"duplicate composition hypothesis IDs: {duplicates}",
        )


def _audit_support(
    support: pd.DataFrame, hypotheses: pd.DataFrame, fail: Any, warn: Any
) -> tuple[int, int]:
    if support.empty:
        fail("empty_experiment_support", "experiment_composition_support.csv is empty")
        return 0, 0

    candidates = hypotheses[hypotheses["is_deposit_candidate"].astype(bool)]
    expected_ids = set(candidates["composition_hypothesis_id"])
    reference_only = set(hypotheses["composition_hypothesis_id"]) - expected_ids

    linked = set(support["composition_hypothesis_id"])
    leaked = linked & reference_only
    if leaked:
        fail(
            "reference_only_composition_linked",
            "experiment support links a reference-only composition (e.g. pure Mo) "
            f"to experiments: {sorted(leaked)}",
        )

    by_experiment: defaultdict[str, set[str]] = defaultdict(set)
    for experiment_id, hypothesis_id in zip(
        support["presage_experiment_id"],
        support["composition_hypothesis_id"],
        strict=True,
    ):
        by_experiment[str(experiment_id)].add(str(hypothesis_id))

    for experiment_id, ids in by_experiment.items():
        if ids != expected_ids:
            fail(
                "incomplete_experiment_support",
                f"experiment {experiment_id} links {len(ids)} compositions, "
                f"expected the full support of {len(expected_ids)}",
            )
            break

    statuses = set(support["weighting_status"])
    if statuses != {"unweighted"}:
        fail(
            "unexpected_weighting_status",
            f"PR3 composition support must be unweighted, found {sorted(statuses)}",
        )

    expected_links = len(by_experiment) * len(expected_ids)
    if len(support) != expected_links:
        fail(
            "experiment_support_count_mismatch",
            f"expected {expected_links} links, found {len(support)}",
        )
    return len(by_experiment), len(support)


def _audit_structures(
    root: Path,
    structures: pd.DataFrame,
    hypotheses: pd.DataFrame,
    config: BulkEnsembleConfig,
    fail: Any,
    warn: Any,
) -> int:
    if structures.empty:
        fail("empty_structures_table", "structures.csv has no rows")
        return 0

    duplicates = [
        sid for sid, count in Counter(structures["structure_id"]).items() if count > 1
    ]
    if duplicates:
        fail(
            "duplicate_structure_id", f"duplicate structure IDs in table: {duplicates}"
        )

    hypothesis_x = {
        str(row["composition_hypothesis_id"]): float(row["x_Mo"])
        for row in hypotheses.to_dict("records")
    }
    known_ids = set(structures["structure_id"])
    referenced_files: set[Path] = set()
    checked = 0

    for row in structures.to_dict("records"):
        structure_id = str(row["structure_id"])
        json_path = root / str(row["structure_json_relative_path"])
        extxyz_path = root / str(row["extxyz_relative_path"])
        referenced_files.update({json_path, extxyz_path})

        if not json_path.is_file():
            fail("missing_structure_file", f"missing {json_path}", structure_id)
            continue
        if not extxyz_path.is_file():
            fail("missing_structure_file", f"missing {extxyz_path}", structure_id)

        if sha256_file(json_path) != str(row["structure_json_sha256"]):
            fail(
                "structure_file_hash_mismatch",
                f"{json_path.name} sha256 does not match the structures table",
                structure_id,
            )
        if extxyz_path.is_file() and sha256_file(extxyz_path) != str(
            row["extxyz_sha256"]
        ):
            fail(
                "structure_file_hash_mismatch",
                f"{extxyz_path.name} sha256 does not match the structures table",
                structure_id,
            )

        try:
            portable = read_structure_json(json_path)
        except Exception as exc:  # noqa: BLE001 - any load failure is an audit error
            fail(
                "structure_json_invalid",
                f"{json_path.name} failed to load/validate: "
                f"{type(exc).__name__}: {exc}",
                structure_id,
            )
            continue

        if portable.structure_id != structure_id:
            fail(
                "structure_id_mismatch",
                f"{json_path.name} declares {portable.structure_id}, table says "
                f"{structure_id}",
                structure_id,
            )

        atoms = portable_to_ase(portable)
        rebuilt = portable_from_ase(atoms).structure_id
        if rebuilt != structure_id:
            fail(
                "structure_id_not_reproducible",
                f"rebuilding {structure_id} from JSON produced {rebuilt}",
                structure_id,
            )

        n_ni, n_mo = species_counts(atoms)
        if (n_ni, n_mo, len(atoms)) != (
            int(row["n_Ni"]),
            int(row["n_Mo"]),
            int(row["n_atoms"]),
        ):
            fail(
                "structure_composition_mismatch",
                f"atom counts from JSON (Ni={n_ni}, Mo={n_mo}, N={len(atoms)}) "
                f"disagree with the table",
                structure_id,
            )
        if abs(realized_x_Mo(atoms) - float(row["realized_x_Mo"])) > 1e-9:
            fail(
                "structure_composition_mismatch",
                f"realized x_Mo from JSON {realized_x_Mo(atoms)} disagrees with "
                f"table value {row['realized_x_Mo']}",
                structure_id,
            )

        hypothesis_id = str(row["composition_hypothesis_id"])
        if hypothesis_id not in hypothesis_x:
            fail(
                "unknown_composition_hypothesis",
                f"structure references unknown composition {hypothesis_id}",
                structure_id,
            )
        elif canonical_x(hypothesis_x[hypothesis_id]) != canonical_x(
            float(row["target_x_Mo"])
        ):
            fail(
                "composition_link_mismatch",
                f"structure target x_Mo={row['target_x_Mo']} does not match linked "
                f"composition x_Mo={hypothesis_x[hypothesis_id]}",
                structure_id,
            )

        parent = row.get("parent_structure_id")
        if isinstance(parent, str) and parent and parent not in known_ids:
            fail(
                "dangling_parent_structure_id",
                f"parent_structure_id {parent} is not present in the ensemble",
                structure_id,
            )

        for issue in validate_structure(
            atoms=atoms,
            family=str(row["family"]),
            subtype=str(row["subtype"]),
            target_x_Mo=float(row["target_x_Mo"]),
            config=config,
            structure_id=structure_id,
        ):
            fail(f"sanity_{issue.issue_code}", issue.message, structure_id)

        checked += 1

    store = root / STRUCTURES_DIRNAME
    if store.is_dir():
        for path in sorted(store.iterdir()):
            if path.is_file() and path not in referenced_files:
                warn(
                    "orphan_structure_file",
                    f"{path.name} is present on disk but not referenced by "
                    "structures.csv",
                )
    return checked


_VALID_ISSUE_SEVERITIES = ("error", "warning", "info")
_REQUIRED_ISSUE_COLUMNS = ("issue_code", "severity", "message")


def _audit_generation_issues(
    issues: pd.DataFrame, manifest: dict[str, Any], add: Any, fail: Any
) -> None:
    """Surface every recorded generation issue as an audit finding, with
    its recorded severity preserved. A generated ensemble that shipped with
    a warning must audit as having that warning -- not as clean."""
    missing_columns = set(_REQUIRED_ISSUE_COLUMNS) - set(issues.columns)
    if missing_columns:
        fail(
            "malformed_generation_issues_table",
            f"generation_issues.csv is missing required columns: "
            f"{sorted(missing_columns)}",
        )
        return

    for row in issues.to_dict("records"):
        severity = row.get("severity")
        issue_code = row.get("issue_code")
        message = row.get("message")
        if severity not in _VALID_ISSUE_SEVERITIES:
            fail(
                "malformed_generation_issue_row",
                f"generation_issues.csv row has invalid severity {severity!r} "
                f"(issue_code={issue_code!r}); expected one of "
                f"{_VALID_ISSUE_SEVERITIES}",
            )
            continue
        if not isinstance(issue_code, str) or not issue_code:
            fail(
                "malformed_generation_issue_row",
                f"generation_issues.csv row has an empty/missing issue_code: {row}",
            )
            continue
        if not isinstance(message, str) or not message:
            fail(
                "malformed_generation_issue_row",
                f"generation_issues.csv row {issue_code!r} has an empty/missing "
                "message",
            )
            continue
        structure_id = row.get("structure_id")
        structure_id = str(structure_id) if isinstance(structure_id, str) else None
        add(issue_code, severity, message, structure_id)

    actual_n_issues = len(issues)
    if "n_issues" in manifest and int(manifest["n_issues"]) != actual_n_issues:
        fail(
            "manifest_count_mismatch",
            f"manifest n_issues={manifest['n_issues']} but generation_issues.csv "
            f"holds {actual_n_issues} rows",
        )

    if "issue_code" in issues.columns:
        actual_by_code = dict(sorted(Counter(issues["issue_code"]).items()))
        declared_by_code = manifest.get("issues_by_code")
        if declared_by_code is not None and actual_by_code != {
            str(k): int(v) for k, v in sorted(declared_by_code.items())
        }:
            fail(
                "manifest_issues_by_code_mismatch",
                f"manifest issues_by_code {declared_by_code} disagrees with "
                f"{actual_by_code}",
            )


def _audit_manifest_counts(
    manifest: dict[str, Any],
    hypotheses: pd.DataFrame,
    support: pd.DataFrame,
    structures: pd.DataFrame,
    issues: pd.DataFrame,
    n_experiments: int,
    fail: Any,
) -> None:
    n_deposit_candidates = int(hypotheses["is_deposit_candidate"].astype(bool).sum())
    expectations = (
        ("n_experiments", n_experiments),
        ("n_composition_hypotheses", len(hypotheses)),
        ("n_deposit_candidate_compositions", n_deposit_candidates),
        ("n_experiment_composition_links", len(support)),
        ("n_structures", len(structures)),
        ("n_issues", len(issues)),
    )
    for key, actual in expectations:
        if key in manifest and int(manifest[key]) != actual:
            fail(
                "manifest_count_mismatch",
                f"manifest {key}={manifest[key]} but independently derived value "
                f"is {actual}",
            )
    families = Counter(str(f) for f in structures["family"])
    declared = manifest.get("structures_by_family") or {}
    if declared and dict(sorted(families.items())) != {
        str(k): int(v) for k, v in sorted(declared.items())
    }:
        fail(
            "manifest_family_counts_mismatch",
            f"manifest structures_by_family {declared} disagrees with "
            f"{dict(sorted(families.items()))}",
        )


def _resolve_source_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else Path.cwd() / path


def _check_source_hash(
    *,
    label: str,
    path_str: str | None,
    expected_sha256: str | None,
    fail: Any,
    warn: Any,
) -> None:
    """Verify a recorded source file (config or curated experiment table)
    still hashes to what the manifest recorded at generation time.

    A source path that cannot be resolved (e.g. auditing on a different
    machine/checkout) is reported as a warning, never treated as a
    structural failure of the ensemble itself.
    """
    if not path_str or not expected_sha256:
        return
    resolved = _resolve_source_path(path_str)
    if not resolved.is_file():
        warn(
            "source_file_unavailable_for_hash_check",
            f"{label} recorded at {path_str!r} could not be found for hash "
            "verification (expected if auditing on a different machine or "
            "location); its recorded hash was not verified.",
        )
        return
    actual = sha256_file(resolved)
    if actual != expected_sha256:
        fail(
            "source_file_hash_mismatch",
            f"{label} at {resolved} has sha256 {actual}, but the manifest "
            f"recorded {expected_sha256} at generation time -- the source file "
            "has changed since this ensemble was generated.",
        )


_EXPECTED_EXPERIMENTS_INPUT_COLUMNS = ["presage_experiment_id"]


def _audit_source_provenance(manifest: dict[str, Any], fail: Any, warn: Any) -> None:
    """PR3's anti-leakage contract: verify the recorded config/experiment
    source files are unchanged, and that only the experiment identifier
    column was ever read from the curated table."""
    _check_source_hash(
        label="config file",
        path_str=manifest.get("config_path"),
        expected_sha256=manifest.get("config_sha256"),
        fail=fail,
        warn=warn,
    )
    _check_source_hash(
        label="experiments input file",
        path_str=manifest.get("experiments_input_path"),
        expected_sha256=manifest.get("experiments_input_sha256"),
        fail=fail,
        warn=warn,
    )

    columns_read = manifest.get("experiments_input_columns_read")
    if columns_read is not None and columns_read != _EXPECTED_EXPERIMENTS_INPUT_COLUMNS:
        fail(
            "unexpected_experiments_input_columns_read",
            "manifest records experiments_input_columns_read="
            f"{columns_read!r}, expected exactly "
            f"{_EXPECTED_EXPERIMENTS_INPUT_COLUMNS!r} -- reading any other "
            "column from the curated table would risk leaking retrospective "
            "performance data into the bulk ensemble.",
        )
