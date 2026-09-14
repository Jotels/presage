"""PR4 surface-ensemble audit tests.

The audit must catch tampering with the generated ensemble, and must treat
recorded `warning`/`info` generation issues as compatible with a passing
audit while any `error` fails it.
"""

from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

from presage.ensemble.surface.audit import audit_surface_ensemble
from presage.ensemble.surface.generator import manifest_path
from presage.structures.model import (
    PortableStructure,
    portable_from_ase,
    portable_to_ase,
)


@pytest.fixture
def ensemble_copy(small_surface_ensemble, tmp_path):
    """A writable copy, so tampering tests never mutate the shared fixture."""
    root = tmp_path / "surface"
    shutil.copytree(small_surface_ensemble["root"], root)
    return {
        "root": root,
        "config": small_surface_ensemble["config"],
        "bulk_root": small_surface_ensemble["bulk_root"],
    }


def _audit(ensemble):
    return audit_surface_ensemble(
        ensemble["root"], ensemble["config"], bulk_root=ensemble["bulk_root"]
    )


def _rewrite(root, frame, name):
    frame.to_csv(root / name, index=False)
    manifest = json.loads(manifest_path(root).read_text())
    # Keep the manifest's own file hashes consistent so the tampering under
    # test is the only thing the audit can complain about.
    from presage.ingest.hashing import sha256_file

    if name in (manifest.get("output_sha256") or {}):
        manifest["output_sha256"][name] = sha256_file(root / name)
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))


def _codes(report):
    return {f.code for f in report.errors}


# --- Clean ensemble -------------------------------------------------------


def test_a_freshly_generated_ensemble_passes(ensemble_copy):
    report = _audit(ensemble_copy)
    assert report.ok, [f"{f.code}: {f.message}" for f in report.errors]
    assert report.n_structures_checked > 0


def test_recorded_warnings_coexist_with_a_passing_audit(ensemble_copy):
    root = ensemble_copy["root"]
    issues = pd.read_csv(root / "generation_issues.csv")
    issues = pd.concat(
        [
            issues,
            pd.DataFrame(
                [
                    {
                        "issue_code": "synthetic_warning",
                        "severity": "warning",
                        "message": "a recorded, non-fatal generation warning",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    manifest = json.loads(manifest_path(root).read_text())
    manifest["n_issues"] = len(issues)
    manifest.pop("issues_by_code", None)
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    _rewrite(root, issues, "generation_issues.csv")

    report = _audit(ensemble_copy)
    assert report.ok
    assert any(f.code == "synthetic_warning" for f in report.findings)


def test_a_recorded_error_issue_fails_the_audit(ensemble_copy):
    root = ensemble_copy["root"]
    issues = pd.read_csv(root / "generation_issues.csv")
    issues = pd.concat(
        [
            issues,
            pd.DataFrame(
                [
                    {
                        "issue_code": "synthetic_error",
                        "severity": "error",
                        "message": "a recorded, fatal generation error",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    manifest = json.loads(manifest_path(root).read_text())
    manifest["n_issues"] = len(issues)
    manifest.pop("issues_by_code", None)
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    _rewrite(root, issues, "generation_issues.csv")

    report = _audit(ensemble_copy)
    assert not report.ok
    assert "synthetic_error" in _codes(report)


# --- Tampering ------------------------------------------------------------


def test_missing_output_file_is_fatal(ensemble_copy):
    (ensemble_copy["root"] / "adsorption_sites.csv").unlink()
    report = _audit(ensemble_copy)
    assert "missing_output_file" in _codes(report)


def test_a_deleted_structure_file_is_detected(ensemble_copy):
    root = ensemble_copy["root"]
    structures = pd.read_csv(root / "surface_structures.csv")
    (root / structures.iloc[0]["structure_json_relative_path"]).unlink()
    report = _audit(ensemble_copy)
    assert "missing_structure_file" in _codes(report)


def test_a_modified_structure_file_is_detected(ensemble_copy):
    root = ensemble_copy["root"]
    structures = pd.read_csv(root / "surface_structures.csv")
    target = root / structures.iloc[0]["structure_json_relative_path"]
    portable = PortableStructure.model_validate_json(target.read_text())
    atoms = portable_to_ase(portable)
    positions = atoms.get_positions()
    positions[-1][0] += 0.5
    atoms.set_positions(positions)
    target.write_text(portable_from_ase(atoms).model_dump_json())
    report = _audit(ensemble_copy)
    assert "structure_file_hash_mismatch" in _codes(report)


def test_a_tampered_recommended_task_is_fatal(ensemble_copy):
    root = ensemble_copy["root"]
    structures = pd.read_csv(root / "surface_structures.csv")
    structures.loc[0, "recommended_task"] = "omat"
    _rewrite(root, structures, "surface_structures.csv")
    report = _audit(ensemble_copy)
    assert "unexpected_recommended_task" in _codes(report)


def test_a_manifest_claiming_the_experiment_table_was_read_is_fatal(ensemble_copy):
    root = ensemble_copy["root"]
    manifest = json.loads(manifest_path(root).read_text())
    manifest["experiment_table_read"] = True
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    report = _audit(ensemble_copy)
    assert "experiment_table_read" in _codes(report)


def test_a_manifest_allowing_cross_task_differences_is_fatal(ensemble_copy):
    root = ensemble_copy["root"]
    manifest = json.loads(manifest_path(root).read_text())
    manifest["omat_oc25_cross_task_energy_differences_allowed"] = True
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    report = _audit(ensemble_copy)
    assert "cross_task_energy_differences_allowed" in _codes(report)


def test_a_wrong_manifest_structure_count_is_fatal(ensemble_copy):
    root = ensemble_copy["root"]
    manifest = json.loads(manifest_path(root).read_text())
    manifest["n_structures"] = manifest["n_structures"] + 1
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    report = _audit(ensemble_copy)
    assert "manifest_count_mismatch" in _codes(report)


def test_a_broken_reaction_pair_composition_is_fatal(ensemble_copy):
    root = ensemble_copy["root"]
    structures = pd.read_csv(root / "surface_structures.csv")
    paired = structures[structures["reaction_pair_id"].notna()]
    assert not paired.empty
    index = paired.index[0]
    structures.loc[index, "n_Mo"] = int(structures.loc[index, "n_Mo"]) + 1
    _rewrite(root, structures, "surface_structures.csv")
    report = _audit(ensemble_copy)
    assert "reaction_pair_composition_mismatch" in _codes(report)


def test_a_dangling_parent_reference_is_fatal(ensemble_copy):
    root = ensemble_copy["root"]
    structures = pd.read_csv(root / "surface_structures.csv")
    derived = structures[structures["parent_surface_structure_id"].notna()]
    index = derived.index[0]
    structures.loc[index, "parent_surface_structure_id"] = "0" * 64
    _rewrite(root, structures, "surface_structures.csv")
    report = _audit(ensemble_copy)
    assert "dangling_parent_surface_id" in _codes(report)


def test_an_unknown_bulk_parent_is_fatal(ensemble_copy):
    root = ensemble_copy["root"]
    structures = pd.read_csv(root / "surface_structures.csv")
    ordered = structures[structures["parent_bulk_structure_id"].notna()]
    assert not ordered.empty
    structures.loc[ordered.index[0], "parent_bulk_structure_id"] = "f" * 64
    _rewrite(root, structures, "surface_structures.csv")
    report = _audit(ensemble_copy)
    assert "unknown_bulk_parent" in _codes(report)


def test_a_tampered_fixed_atom_list_is_fatal(ensemble_copy):
    root = ensemble_copy["root"]
    structures = pd.read_csv(root / "surface_structures.csv")
    structures.loc[0, "fixed_atom_indices_json"] = json.dumps([0])
    _rewrite(root, structures, "surface_structures.csv")
    report = _audit(ensemble_copy)
    assert "fixed_atoms_mismatch" in _codes(report)


def test_a_malformed_issue_severity_is_fatal(ensemble_copy):
    root = ensemble_copy["root"]
    issues = pd.read_csv(root / "generation_issues.csv")
    issues = pd.concat(
        [
            issues,
            pd.DataFrame(
                [
                    {
                        "issue_code": "bad",
                        "severity": "catastrophe",
                        "message": "not a valid severity",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    manifest = json.loads(manifest_path(root).read_text())
    manifest["n_issues"] = len(issues)
    manifest.pop("issues_by_code", None)
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    _rewrite(root, issues, "generation_issues.csv")
    report = _audit(ensemble_copy)
    assert "malformed_generation_issue_row" in _codes(report)


# --- Hardened reaction-pair audit -----------------------------------------
#
# These tamper the AUTHORITATIVE PortableStructure JSON directly (never the
# CSV), the same way test_a_modified_structure_file_is_detected does, so
# each failure is genuinely derived from the structure files. Leaving the
# CSV's own hash/n_Ni/n_Mo columns untouched also means these tests fail
# for exactly the reason under test even though a stale-hash finding from
# `_audit_structures` may also legitimately appear alongside it.


def _paired_rows(root):
    structures = pd.read_csv(root / "surface_structures.csv")
    return structures[structures["reaction_pair_id"].notna()]


def test_a_reaction_pair_h_o_composition_tamper_is_fatal(ensemble_copy):
    """H/O composition must be checked directly from the authoritative
    structure files, not inferred from the n_Ni/n_Mo table columns: this
    tamper leaves every metal count untouched."""
    root = ensemble_copy["root"]
    paired = _paired_rows(root)
    row = paired[paired["family"] == "adsorbate_state"].iloc[0]
    target = root / row["structure_json_relative_path"]
    portable = PortableStructure.model_validate_json(target.read_text())
    atoms = portable_to_ase(portable)
    symbols = atoms.get_chemical_symbols()

    light_indices = [i for i, s in enumerate(symbols) if s not in ("Ni", "Mo")]
    assert light_indices, "expected at least one H/O atom to tamper"
    index = light_indices[0]
    symbols[index] = "O" if symbols[index] != "O" else "H"
    atoms.set_chemical_symbols(symbols)
    target.write_text(portable_from_ase(atoms).model_dump_json())

    report = _audit(ensemble_copy)
    assert not report.ok
    assert "reaction_pair_full_composition_mismatch" in _codes(report)
    # The table-level metal-only check must NOT be the one catching this --
    # it legitimately cannot, since n_Ni/n_Mo are unchanged.
    assert "reaction_pair_composition_mismatch" not in _codes(report)


def test_a_reaction_pair_cell_tamper_is_fatal(ensemble_copy):
    """The two pair members' cells must match to PR2 structure-identity
    precision; this tamper leaves composition and atom count untouched."""
    root = ensemble_copy["root"]
    paired = _paired_rows(root)
    row = paired.iloc[0]
    target = root / row["structure_json_relative_path"]
    portable = PortableStructure.model_validate_json(target.read_text())
    atoms = portable_to_ase(portable)
    cell = atoms.get_cell().array.copy()
    cell[0][0] += 0.05
    atoms.set_cell(cell, scale_atoms=False)
    target.write_text(portable_from_ase(atoms).model_dump_json())

    report = _audit(ensemble_copy)
    assert not report.ok
    assert "reaction_pair_cell_mismatch" in _codes(report)


def test_a_reaction_pair_spectator_water_tamper_is_fatal(ensemble_copy):
    """A single spectator water atom moving between the initial and final
    state of a solvated Volmer pair must be caught, even though
    composition, cell, and atom count are all left untouched -- comparing
    only `solvent_seed`/`n_water` provenance could never catch this."""
    root = ensemble_copy["root"]
    paired = _paired_rows(root)
    solvated = paired[paired["family"] == "explicit_water_precursor"]
    if solvated.empty:
        pytest.skip("this test ensemble has no solvated Volmer pair")
    row = solvated.iloc[0]
    target = root / row["structure_json_relative_path"]
    portable = PortableStructure.model_validate_json(target.read_text())
    atoms = portable_to_ase(portable)
    symbols = atoms.get_chemical_symbols()
    n = len(atoms)

    # A spectator water oxygen: present before the trailing 3-atom reactive
    # triad, so moving it never changes composition, atom count, or cell.
    spectator_oxygens = [i for i, s in enumerate(symbols[: n - 3]) if s == "O"]
    assert spectator_oxygens, "expected at least one spectator water molecule"
    index = spectator_oxygens[0]
    positions = atoms.get_positions()
    positions[index][0] += 0.5
    atoms.set_positions(positions)
    target.write_text(portable_from_ase(atoms).model_dump_json())

    report = _audit(ensemble_copy)
    assert not report.ok
    assert "reaction_pair_spectator_mismatch" in _codes(report)
    assert "reaction_pair_full_composition_mismatch" not in _codes(report)
    assert "reaction_pair_cell_mismatch" not in _codes(report)


def test_audit_without_the_bulk_ensemble_warns_rather_than_failing(
    small_surface_ensemble, tmp_path
):
    root = tmp_path / "surface"
    shutil.copytree(small_surface_ensemble["root"], root)
    report = audit_surface_ensemble(
        root, small_surface_ensemble["config"], bulk_root=None
    )
    assert report.ok
    assert any(
        f.code == "bulk_ensemble_unavailable_for_cross_check" for f in report.findings
    )
