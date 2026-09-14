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

    def fail(code: str, message: str, structure_id: str | None = None) -> None:
        report.findings.append(AuditFinding(code, "error", message, structure_id))

    def warn(code: str, message: str, structure_id: str | None = None) -> None:
        report.findings.append(AuditFinding(code, "warning", message, structure_id))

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

    _audit_hypotheses(hypotheses, fail)
    report.n_experiments, report.n_links = _audit_support(
        support, hypotheses, fail, warn
    )
    report.n_structures_checked = _audit_structures(
        root, structures, hypotheses, config, fail, warn
    )
    _audit_manifest_counts(manifest, hypotheses, support, structures, fail)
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


def _audit_manifest_counts(
    manifest: dict[str, Any],
    hypotheses: pd.DataFrame,
    support: pd.DataFrame,
    structures: pd.DataFrame,
    fail: Any,
) -> None:
    expectations = (
        ("n_composition_hypotheses", len(hypotheses)),
        ("n_experiment_composition_links", len(support)),
        ("n_structures", len(structures)),
    )
    for key, actual in expectations:
        if key in manifest and int(manifest[key]) != actual:
            fail(
                "manifest_count_mismatch",
                f"manifest {key}={manifest[key]} but table holds {actual}",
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
