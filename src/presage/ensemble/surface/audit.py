"""Independent integrity audit of a generated surface/interface ensemble.

The audit re-derives everything from the authoritative on-disk
`PortableStructure` JSON files rather than trusting the generated tables:
it recomputes structure IDs, file hashes, constraints, layer membership,
compositions, and per-contact-class distances, then cross-checks the
tables, the manifest, and the PR3 inputs against them.

Any `error` finding means the ensemble on disk is not trustworthy and the
CLI exits non-zero. A recorded `warning` may coexist with `audit: OK`.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms

from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.disordered import resolve_layers
from presage.ensemble.surface.generator import MANIFEST_FILENAME, manifest_path
from presage.ensemble.surface.io import load_bulk_structures_table
from presage.ensemble.surface.layers import (
    adsorbate_indices,
    fixed_indices_of,
    metal_indices,
)
from presage.ensemble.surface.records import IssueSeverity
from presage.ensemble.surface.validate import validate_surface_structure
from presage.ingest.hashing import sha256_file
from presage.structures.identity import STRUCTURE_ID_PRECISION_A
from presage.structures.model import (
    PortableStructure,
    portable_from_ase,
    portable_to_ase,
)

_REQUIRED_FILES = (
    "surface_structures.csv",
    "adsorption_sites.csv",
    "generation_issues.csv",
    MANIFEST_FILENAME,
)

_VALID_SEVERITIES = ("error", "warning", "info")
_REQUIRED_ISSUE_COLUMNS = ("issue_code", "severity", "message")
_EXPECTED_TASK = "oc25"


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
    n_sites: int = 0
    n_reaction_pairs: int = 0
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors


def audit_surface_ensemble(
    root: Path, config: SurfaceEnsembleConfig, *, bulk_root: Path | None = None
) -> AuditReport:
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

    for name, expected in (manifest.get("output_sha256") or {}).items():
        target = root / name
        if not target.is_file():
            fail("manifest_file_missing", f"manifest lists {name}, which is missing")
            continue
        if sha256_file(target) != expected:
            fail(
                "manifest_hash_mismatch",
                f"{name} sha256 does not match the manifest value",
            )

    structures = pd.read_csv(root / "surface_structures.csv")
    sites = pd.read_csv(root / "adsorption_sites.csv")
    issues = pd.read_csv(root / "generation_issues.csv")

    report.n_sites = len(sites)
    _audit_provenance(manifest, config, bulk_root, fail, warn)
    _audit_generation_issues(issues, manifest, add, fail)
    report.n_structures_checked = _audit_structures(
        root, structures, sites, config, fail, warn
    )
    report.n_reaction_pairs = _audit_reaction_pairs(root, structures, fail)
    _audit_bulk_links(root, structures, bulk_root, fail, warn)
    _audit_manifest_counts(manifest, structures, sites, issues, fail)
    return report


# --- Provenance ------------------------------------------------------------


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else Path.cwd() / path


def _check_source_hash(
    *, label: str, path_str: str | None, expected: str | None, fail: Any, warn: Any
) -> None:
    if not path_str or not expected:
        return
    resolved = _resolve(path_str)
    if not resolved.is_file():
        warn(
            "source_file_unavailable_for_hash_check",
            f"{label} recorded at {path_str!r} could not be found for hash "
            "verification (expected when auditing on a different machine); its "
            "recorded hash was not verified.",
        )
        return
    if sha256_file(resolved) != expected:
        fail(
            "source_file_hash_mismatch",
            f"{label} at {resolved} no longer matches the hash recorded at "
            "generation time -- the source has changed since this ensemble was "
            "generated.",
        )


def _audit_provenance(
    manifest: dict[str, Any],
    config: SurfaceEnsembleConfig,
    bulk_root: Path | None,
    fail: Any,
    warn: Any,
) -> None:
    """Task routing and anti-leakage provenance are load-bearing claims."""
    if manifest.get("primary_surface_task") != _EXPECTED_TASK:
        fail(
            "unexpected_primary_task",
            f"manifest primary_surface_task={manifest.get('primary_surface_task')!r}, "
            f"expected {_EXPECTED_TASK!r}",
        )
    if manifest.get("omat_oc25_cross_task_energy_differences_allowed") is not False:
        fail(
            "cross_task_energy_differences_allowed",
            "manifest must record that OMat/OC25 cross-task energy differences "
            "are not allowed",
        )
    if manifest.get("experiment_table_read") is not False:
        fail(
            "experiment_table_read",
            "PR4 must never read the curated experiment table; the manifest "
            f"records experiment_table_read={manifest.get('experiment_table_read')!r}",
        )
    if manifest.get("no_her_performance_labels_used") is not True:
        fail(
            "her_labels_used",
            "manifest must record that no HER performance label was used",
        )

    _check_source_hash(
        label="surface config",
        path_str=manifest.get("config_path"),
        expected=manifest.get("config_sha256"),
        fail=fail,
        warn=warn,
    )
    _check_source_hash(
        label="bulk config",
        path_str=manifest.get("bulk_config_path"),
        expected=manifest.get("bulk_config_sha256"),
        fail=fail,
        warn=warn,
    )
    recorded_root = manifest.get("bulk_ensemble_root")
    for name, expected in (manifest.get("bulk_source_sha256") or {}).items():
        base = bulk_root if bulk_root is not None else _resolve(str(recorded_root))
        _check_source_hash(
            label=f"PR3 bulk {name}",
            path_str=str(base / name),
            expected=expected,
            fail=fail,
            warn=warn,
        )


# --- Issues ----------------------------------------------------------------


def _audit_generation_issues(
    issues: pd.DataFrame, manifest: dict[str, Any], add: Any, fail: Any
) -> None:
    missing = set(_REQUIRED_ISSUE_COLUMNS) - set(issues.columns)
    if missing:
        fail(
            "malformed_generation_issues_table",
            f"generation_issues.csv is missing required columns: {sorted(missing)}",
        )
        return

    for row in issues.to_dict("records"):
        severity = row.get("severity")
        code = row.get("issue_code")
        message = row.get("message")
        if severity not in _VALID_SEVERITIES:
            fail(
                "malformed_generation_issue_row",
                f"invalid severity {severity!r} for issue_code={code!r}",
            )
            continue
        if not isinstance(code, str) or not code:
            fail("malformed_generation_issue_row", f"empty issue_code in row: {row}")
            continue
        if not isinstance(message, str) or not message:
            fail("malformed_generation_issue_row", f"issue {code!r} has no message")
            continue
        structure_id = row.get("structure_id")
        add(
            code,
            severity,
            message,
            str(structure_id) if isinstance(structure_id, str) else None,
        )

    if "n_issues" in manifest and int(manifest["n_issues"]) != len(issues):
        fail(
            "manifest_count_mismatch",
            f"manifest n_issues={manifest['n_issues']} but generation_issues.csv "
            f"holds {len(issues)} rows",
        )
    declared = manifest.get("issues_by_code")
    if declared is not None:
        actual = dict(sorted(Counter(issues["issue_code"]).items()))
        if actual != {str(k): int(v) for k, v in sorted(declared.items())}:
            fail(
                "manifest_issues_by_code_mismatch",
                f"manifest issues_by_code {declared} disagrees with {actual}",
            )


# --- Structures ------------------------------------------------------------


def _audit_structures(
    root: Path,
    structures: pd.DataFrame,
    sites: pd.DataFrame,
    config: SurfaceEnsembleConfig,
    fail: Any,
    warn: Any,
) -> int:
    if structures.empty:
        fail("empty_structures_table", "surface_structures.csv has no rows")
        return 0

    duplicates = [
        sid for sid, count in Counter(structures["structure_id"]).items() if count > 1
    ]
    if duplicates:
        fail("duplicate_structure_id", f"duplicate structure IDs: {duplicates}")

    known_ids = set(structures["structure_id"])
    site_ids = set(sites["site_id"]) if not sites.empty else set()
    site_parents = (
        set(sites["parent_surface_structure_id"]) if not sites.empty else set()
    )
    checked = 0

    for row in structures.to_dict("records"):
        structure_id = str(row["structure_id"])
        json_path = root / str(row["structure_json_relative_path"])
        extxyz_path = root / str(row["extxyz_relative_path"])

        if str(row["recommended_task"]) != _EXPECTED_TASK:
            fail(
                "unexpected_recommended_task",
                f"recommended_task={row['recommended_task']!r}, every PR4 structure "
                f"must route to {_EXPECTED_TASK!r}",
                structure_id,
            )

        if not json_path.is_file():
            fail("missing_structure_file", f"missing {json_path}", structure_id)
            continue
        if not extxyz_path.is_file():
            fail("missing_structure_file", f"missing {extxyz_path}", structure_id)
        elif sha256_file(extxyz_path) != str(row["extxyz_sha256"]):
            fail(
                "structure_file_hash_mismatch",
                f"{extxyz_path.name} sha256 does not match the table",
                structure_id,
            )
        if sha256_file(json_path) != str(row["structure_json_sha256"]):
            fail(
                "structure_file_hash_mismatch",
                f"{json_path.name} sha256 does not match the table",
                structure_id,
            )

        try:
            portable = PortableStructure.model_validate_json(json_path.read_text())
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
                f"{json_path.name} declares {portable.structure_id}",
                structure_id,
            )

        atoms = portable_to_ase(portable)
        if portable_from_ase(atoms).structure_id != structure_id:
            fail(
                "structure_id_not_reproducible",
                f"rebuilding {structure_id} from JSON changed its ID",
                structure_id,
            )

        # Composition and constraint, re-derived from the JSON.
        symbols = atoms.get_chemical_symbols()
        metals = metal_indices(atoms)
        metal_symbols = [symbols[i] for i in metals]
        if (
            metal_symbols.count("Ni") != int(row["n_Ni"])
            or metal_symbols.count("Mo") != int(row["n_Mo"])
            or len(atoms) != int(row["n_atoms"])
        ):
            fail(
                "structure_composition_mismatch",
                "atom counts recomputed from JSON disagree with the table",
                structure_id,
            )

        try:
            fixed = fixed_indices_of(atoms)
        except Exception as exc:  # noqa: BLE001
            fail("invalid_constraint", str(exc), structure_id)
            continue

        recorded_fixed = sorted(json.loads(str(row["fixed_atom_indices_json"])))
        if fixed != recorded_fixed:
            fail(
                "fixed_atoms_mismatch",
                "the FixAtoms set on disk disagrees with fixed_atom_indices_json",
                structure_id,
            )

        light = set(adsorbate_indices(atoms))
        if set(fixed) & light:
            fail(
                "fixed_adsorbate_atoms",
                "adsorbate/water atoms must never be fixed",
                structure_id,
            )

        # Coalesce to the crystallographic layer count the record declares:
        # a stepped fcc(211) surface splits each real layer across several
        # z-levels, so raw z-level clustering would not match the fixed set.
        layers = resolve_layers(
            atoms,
            config,
            n_expected=int(row["n_layers"]) if row.get("n_layers") else None,
        )
        fixed_layer_count = int(row.get("fixed_layer_count") or 0)
        if fixed and fixed_layer_count:
            expected = sorted(i for layer in layers[:fixed_layer_count] for i in layer)
            if fixed != expected:
                fail(
                    "fixed_atoms_not_bottom_layers",
                    f"fixed atoms are not exactly the bottom {fixed_layer_count} "
                    "metal layers",
                    structure_id,
                )

        for issue in validate_surface_structure(
            atoms=atoms,
            family=str(row["family"]),
            subtype=str(row["subtype"]),
            config=config,
            expect_constraint=bool(fixed),
            fixed_indices=fixed,
            structure_id=structure_id,
        ):
            fail(f"sanity_{issue.issue_code}", issue.message, structure_id)

        parent = row.get("parent_surface_structure_id")
        if isinstance(parent, str) and parent and parent not in known_ids:
            fail(
                "dangling_parent_surface_id",
                f"parent_surface_structure_id {parent} is not in the ensemble",
                structure_id,
            )

        # Single-site adsorbate states must reference a catalogued site.
        # Oxygen coverage records a comma-joined list drawn from the full
        # candidate pool rather than the per-class catalog, so it is exempt.
        site_id = row.get("adsorption_site_id")
        if (
            isinstance(site_id, str)
            and site_id
            and "," not in site_id
            and str(row["family"]) == "adsorbate_state"
            and site_id not in site_ids
        ):
            fail(
                "unknown_adsorption_site_id",
                f"adsorption_site_id {site_id} is not present in adsorption_sites.csv",
                structure_id,
            )
        checked += 1

    for parent in sorted(site_parents - known_ids):
        fail(
            "dangling_site_parent",
            f"adsorption_sites references unknown surface {parent}",
        )
    return checked


# The Volmer reactive fragment is always exactly 3 atoms: H2O (O+H+H) on the
# initial side, or OH*+H* (O+H, then H) on the final side. `attach()` and
# `assemble_solvated()` always APPEND the reactive placements last -- after
# the metal slab and, for solvated states, after every spectator water
# molecule -- and never interspersed. Comparing the leading `n_atoms - 3`
# atoms of the two authoritative structures is therefore a direct,
# ordering-based proof that the metal slab (and every spectator water
# molecule, for solvated pairs) is pixel-for-pixel identical between the
# initial and final state, not merely that their counts/seeds agree.
_REACTIVE_ATOM_COUNT = 3


def _load_pair_atoms(root: Path, row: dict[str, Any]) -> Atoms:
    json_path = root / str(row["structure_json_relative_path"])
    portable = PortableStructure.model_validate_json(json_path.read_text())
    return portable_to_ase(portable)


def _spectator_prefix(atoms: Atoms) -> tuple[list[int], np.ndarray]:
    """Atomic numbers and positions of every atom BEFORE the trailing
    reactive triad (see `_REACTIVE_ATOM_COUNT`)."""
    n = len(atoms)
    cut = max(0, n - _REACTIVE_ATOM_COUNT)
    return atoms.get_atomic_numbers()[:cut].tolist(), atoms.get_positions()[:cut]


def _audit_reaction_pairs(root: Path, structures: pd.DataFrame, fail: Any) -> int:
    """Initial/final pairs must be strictly comparable within OC25.

    Table-level checks (same parent, atom count, n_Ni/n_Mo, task, distinct
    IDs) are necessary but not sufficient: they cannot catch a tampered H/O
    count, a shifted cell, or a spectator water molecule whose coordinates
    silently changed between the initial and final state. Every pair is
    therefore also re-verified from the authoritative on-disk
    `PortableStructure` JSON of BOTH members.
    """
    paired = structures[structures["reaction_pair_id"].notna()]
    if paired.empty:
        return 0
    for pair_id, group in paired.groupby("reaction_pair_id"):
        rows = group.to_dict("records")
        if len(rows) != 2:
            fail(
                "reaction_pair_incomplete",
                f"reaction pair {pair_id} has {len(rows)} members, expected 2",
            )
            continue
        first, second = rows
        if (
            first["parent_surface_structure_id"]
            != second["parent_surface_structure_id"]
        ):
            fail(
                "reaction_pair_parent_mismatch",
                f"reaction pair {pair_id} spans two different parent surfaces",
            )
        if int(first["n_atoms"]) != int(second["n_atoms"]):
            fail(
                "reaction_pair_atom_count_mismatch",
                f"reaction pair {pair_id} members have different atom counts",
            )
        if int(first["n_Ni"]) != int(second["n_Ni"]) or int(first["n_Mo"]) != int(
            second["n_Mo"]
        ):
            fail(
                "reaction_pair_composition_mismatch",
                f"reaction pair {pair_id} members have different metal compositions",
            )
        if first["structure_id"] == second["structure_id"]:
            fail(
                "reaction_pair_identical_structures",
                f"reaction pair {pair_id} members share a structure ID",
            )
        if {str(first["recommended_task"]), str(second["recommended_task"])} != {
            _EXPECTED_TASK
        }:
            fail(
                "reaction_pair_cross_task",
                f"reaction pair {pair_id} is not entirely on {_EXPECTED_TASK}",
            )

        # --- Authoritative re-derivation from the structure JSON ---------
        try:
            atoms_first = _load_pair_atoms(root, first)
            atoms_second = _load_pair_atoms(root, second)
        except Exception as exc:  # noqa: BLE001 - any load failure is an audit error
            fail(
                "reaction_pair_structure_unreadable",
                f"reaction pair {pair_id}: failed to load a member structure: "
                f"{type(exc).__name__}: {exc}",
            )
            continue

        # A. Exact full elemental composition (H, O, Ni, Mo, ...), not just
        # the n_Ni/n_Mo table columns.
        numbers_first = sorted(int(z) for z in atoms_first.get_atomic_numbers())
        numbers_second = sorted(int(z) for z in atoms_second.get_atomic_numbers())
        if numbers_first != numbers_second:
            fail(
                "reaction_pair_full_composition_mismatch",
                f"reaction pair {pair_id}: authoritative elemental composition "
                f"differs between members ({numbers_first} vs {numbers_second})",
            )

        # B. Same cell, to PR2 structure-identity precision.
        cell_first = atoms_first.get_cell().array
        cell_second = atoms_second.get_cell().array
        if not np.allclose(
            cell_first, cell_second, atol=STRUCTURE_ID_PRECISION_A, rtol=0.0
        ):
            fail(
                "reaction_pair_cell_mismatch",
                f"reaction pair {pair_id}: authoritative cell differs between "
                f"members by more than {STRUCTURE_ID_PRECISION_A:g} A",
            )

        # D. Identical non-reactive/spectator structure: the metal slab
        # (and, for solvated pairs, every spectator water molecule) must be
        # pixel-for-pixel identical between initial and final -- see
        # `_spectator_prefix` for the ordering assumption this relies on.
        spectator_numbers_first, spectator_positions_first = _spectator_prefix(
            atoms_first
        )
        spectator_numbers_second, spectator_positions_second = _spectator_prefix(
            atoms_second
        )
        if spectator_numbers_first != spectator_numbers_second or (
            spectator_positions_first.shape != spectator_positions_second.shape
        ):
            fail(
                "reaction_pair_spectator_mismatch",
                f"reaction pair {pair_id}: non-reactive atoms (metal slab and "
                "any spectator water) differ in identity/count between members",
            )
        elif not np.allclose(
            spectator_positions_first,
            spectator_positions_second,
            atol=STRUCTURE_ID_PRECISION_A,
            rtol=0.0,
        ):
            fail(
                "reaction_pair_spectator_mismatch",
                f"reaction pair {pair_id}: a non-reactive atom (metal slab or "
                "spectator water) moved by more than "
                f"{STRUCTURE_ID_PRECISION_A:g} A between the initial and final "
                "state",
            )
    return int(paired["reaction_pair_id"].nunique())


def _audit_bulk_links(
    root: Path,
    structures: pd.DataFrame,
    bulk_root: Path | None,
    fail: Any,
    warn: Any,
) -> None:
    """Every referenced PR3 ordered parent must actually exist."""
    referenced = {
        str(value)
        for value in structures["parent_bulk_structure_id"].dropna().unique()
        if str(value)
    }
    if not referenced:
        return
    if bulk_root is None or not (bulk_root / "structures.csv").is_file():
        warn(
            "bulk_ensemble_unavailable_for_cross_check",
            "the PR3 bulk ensemble was not available, so PR3 parent IDs and "
            "composition hypotheses could not be cross-checked.",
        )
        return
    bulk = load_bulk_structures_table(bulk_root)
    known = set(bulk["structure_id"])
    missing = sorted(referenced - known)
    if missing:
        fail(
            "unknown_bulk_parent",
            f"structures reference PR3 parents that do not exist: {missing}",
        )

    composition_table = bulk_root / "composition_hypotheses.csv"
    if composition_table.is_file():
        hypotheses = set(pd.read_csv(composition_table)["composition_hypothesis_id"])
        used = {
            str(value)
            for value in structures["composition_hypothesis_id"].dropna().unique()
            if str(value)
        }
        unknown = sorted(used - hypotheses)
        if unknown:
            fail(
                "unknown_composition_hypothesis",
                f"structures reference unknown composition hypotheses: {unknown}",
            )


def _audit_manifest_counts(
    manifest: dict[str, Any],
    structures: pd.DataFrame,
    sites: pd.DataFrame,
    issues: pd.DataFrame,
    fail: Any,
) -> None:
    reaction_pairs = structures["reaction_pair_id"].dropna().nunique()
    water_states = int((structures["family"] == "explicit_water_precursor").sum())
    expectations = (
        ("n_structures", len(structures)),
        ("n_adsorption_sites", len(sites)),
        ("n_issues", len(issues)),
        ("n_reaction_pairs", int(reaction_pairs)),
        ("n_explicit_water_states", water_states),
    )
    for key, actual in expectations:
        if key in manifest and int(manifest[key]) != actual:
            fail(
                "manifest_count_mismatch",
                f"manifest {key}={manifest[key]} but independently derived value "
                f"is {actual}",
            )

    declared_families = manifest.get("structures_by_family") or {}
    actual_families = dict(
        sorted(Counter(str(f) for f in structures["family"]).items())
    )
    if declared_families and actual_families != {
        str(k): int(v) for k, v in sorted(declared_families.items())
    }:
        fail(
            "manifest_family_counts_mismatch",
            f"manifest structures_by_family disagrees with {actual_families}",
        )

    declared_tasks = manifest.get("recommended_task_counts") or {}
    if declared_tasks and set(declared_tasks) != {_EXPECTED_TASK}:
        fail(
            "manifest_task_counts_unexpected",
            f"manifest recommended_task_counts must contain only {_EXPECTED_TASK!r}, "
            f"found {sorted(declared_tasks)}",
        )
