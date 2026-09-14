"""PR4 surface CLI, docs-manifest and UMA-smoke tests.

The smoke path is exercised with an injected fake provider: no network, no
Hugging Face, and no real UMA model is ever loaded here.
"""

from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest
from typer.testing import CliRunner

from presage.cli import app
from presage.ensemble import cli as ensemble_cli
from presage.ensemble.surface.docs import write_surface_ensemble_manifest_doc
from presage.ensemble.surface.generator import manifest_path
from presage.ensemble.surface.smoke import (
    DEFAULT_SURFACE_SMOKE_TARGETS,
    SurfaceSmokeTarget,
    select_surface_smoke_structures,
)

from .calc_helpers import FakeProvider
from .surface_helpers import REPO_ROOT

runner = CliRunner()


def _patch_provider(monkeypatch) -> FakeProvider:
    provider = FakeProvider("uma-s-1p2p1")
    monkeypatch.setattr(ensemble_cli, "get_provider", lambda checkpoint: provider)
    return provider


def test_surface_subcommands_exist():
    result = runner.invoke(app, ["ensemble", "--help"])
    assert result.exit_code == 0
    for name in (
        "generate-surface",
        "audit-surface",
        "summary-surface",
        "uma-smoke-surface",
    ):
        assert name in result.stdout


# --- audit-surface / summary-surface --------------------------------------


def test_audit_surface_passes_on_a_generated_ensemble(small_surface_ensemble, tmp_path):
    result = runner.invoke(
        app,
        [
            "ensemble",
            "audit-surface",
            "--root",
            str(small_surface_ensemble["root"]),
            "--bulk-root",
            str(small_surface_ensemble["bulk_root"]),
            "--config",
            str(small_surface_ensemble["config_path"]),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "audit: OK" in result.stdout


def test_audit_surface_exits_non_zero_on_integrity_failure(
    small_surface_ensemble, tmp_path
):
    root = tmp_path / "surface"
    shutil.copytree(small_surface_ensemble["root"], root)
    manifest = json.loads(manifest_path(root).read_text())
    manifest["experiment_table_read"] = True
    manifest_path(root).write_text(json.dumps(manifest, indent=2, sort_keys=True))

    result = runner.invoke(
        app,
        [
            "ensemble",
            "audit-surface",
            "--root",
            str(root),
            "--bulk-root",
            str(small_surface_ensemble["bulk_root"]),
            "--config",
            str(small_surface_ensemble["config_path"]),
        ],
    )
    assert result.exit_code != 0
    assert "experiment_table_read" in result.stdout


def test_audit_surface_fails_cleanly_on_a_missing_root(tmp_path):
    result = runner.invoke(
        app, ["ensemble", "audit-surface", "--root", str(tmp_path / "nope")]
    )
    assert result.exit_code != 0


def test_summary_surface_reports_the_ensemble(small_surface_ensemble):
    result = runner.invoke(
        app,
        ["ensemble", "summary-surface", "--root", str(small_surface_ensemble["root"])],
    )
    assert result.exit_code == 0, result.stdout
    assert "surface/interface hypothesis ensemble summary" in result.stdout
    assert "'oc25'" in result.stdout
    assert "HYPOTHESIS" in result.stdout


def test_summary_surface_requires_a_generated_ensemble(tmp_path):
    result = runner.invoke(
        app, ["ensemble", "summary-surface", "--root", str(tmp_path / "empty")]
    )
    assert result.exit_code != 0


# --- Generated manifest document ------------------------------------------


def test_manifest_doc_is_generated_from_the_actual_output(
    small_surface_ensemble, tmp_path
):
    doc = write_surface_ensemble_manifest_doc(
        root=small_surface_ensemble["root"],
        docs_path=tmp_path / "surface_interface_manifest.md",
    )
    text = doc.read_text()
    structures = pd.read_csv(small_surface_ensemble["root"] / "surface_structures.csv")
    assert f"Structures: **{len(structures)}**" in text
    assert "HYPOTHESIS" in text
    assert "oc25" in text
    assert "do not edit by hand" in text


def test_manifest_doc_reports_the_anti_leakage_flags(small_surface_ensemble, tmp_path):
    doc = write_surface_ensemble_manifest_doc(
        root=small_surface_ensemble["root"],
        docs_path=tmp_path / "manifest.md",
    )
    text = doc.read_text()
    assert "Experiment table read: **False**" in text
    assert "HER performance labels used: **False**" in text


def test_shipped_contract_doc_states_the_cross_task_rule():
    text = (REPO_ROOT / "docs" / "surface_interface_contract.md").read_text()
    assert "OC25" in text and "OMat" in text
    assert "never" in text.lower()
    for citation in (
        "10.3390/ma9010005",
        "10.1016/j.apsusc.2020.147894",
        "10.1002/advs.202518742",
    ):
        assert citation in text


# --- Smoke selection ------------------------------------------------------


def test_surface_smoke_selection_is_deterministic(small_surface_ensemble):
    structures = pd.read_csv(small_surface_ensemble["root"] / "surface_structures.csv")
    first, missing_first = select_surface_smoke_structures(structures)
    second, missing_second = select_surface_smoke_structures(structures)
    assert first == second
    assert missing_first == missing_second
    assert first
    assert {s.recommended_task for s in first} == {"oc25"}


def test_surface_smoke_selection_covers_the_five_scientific_categories(
    small_surface_ensemble,
):
    """The default smoke targets must attempt, in order: a clean disordered
    slab, an H-adsorbed state, an O-covered (high coverage) state, a dry
    Volmer-final state, and a solvated Volmer-initial state -- whether via
    the exact criteria or a documented, reported fallback."""
    structures = pd.read_csv(small_surface_ensemble["root"] / "surface_structures.csv")
    selections, missing = select_surface_smoke_structures(structures)
    categories = [(s.family, s.subtype) for s in selections]

    assert ("clean_slab", "bulk_like") in categories
    assert any(
        family == "adsorbate_state" and subtype.startswith("H_")
        for family, subtype in categories
    )
    assert any(
        family == "oxygen_covered" and subtype == "O_high_coverage"
        for family, subtype in categories
    )
    assert any(
        family == "adsorbate_state" and subtype == "volmer_final"
        for family, subtype in categories
    )
    assert any(
        family == "explicit_water_precursor" and subtype == "solvated_volmer_initial"
        for family, subtype in categories
    )

    # Every selection (exact or fallback) must be self-reporting.
    for selection in selections:
        if selection.used_fallback:
            assert selection.fallback_reason


def test_surface_smoke_selection_covers_the_five_categories_on_production_config():
    """Same check against the full production config's default targets --
    labels and filters must actually address the five contract categories,
    independent of what any particular generated ensemble contains."""
    labels = [t.label for t in DEFAULT_SURFACE_SMOKE_TARGETS]
    assert len(labels) == 5
    assert DEFAULT_SURFACE_SMOKE_TARGETS[0].family == "clean_slab"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[0].subtype == "bulk_like"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[0].facet_label == "fcc(111)"

    assert DEFAULT_SURFACE_SMOKE_TARGETS[1].family == "adsorbate_state"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[1].subtype_prefix == "H_"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[1].facet_label == "fcc(111)"

    assert DEFAULT_SURFACE_SMOKE_TARGETS[2].family == "oxygen_covered"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[2].subtype == "O_high_coverage"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[2].facet_label == "fcc(111)"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[2].segregation_state == "mo_rich_top"

    assert DEFAULT_SURFACE_SMOKE_TARGETS[3].family == "adsorbate_state"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[3].subtype == "volmer_final"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[3].facet_label == "Ni3Mo(101)"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[3].fallback is not None

    assert DEFAULT_SURFACE_SMOKE_TARGETS[4].family == "explicit_water_precursor"
    assert DEFAULT_SURFACE_SMOKE_TARGETS[4].subtype == "solvated_volmer_initial"


def test_surface_smoke_selection_on_the_real_production_ensemble_needs_no_fallback():
    """Sanity-checks the target design against the actual generated
    production ensemble, when present: all five categories should be found
    directly, without needing any fallback."""
    root = REPO_ROOT / "data" / "ensembles" / "surface" / "surface_structures.csv"
    if not root.is_file():
        pytest.skip("no generated production surface ensemble on disk")
    structures = pd.read_csv(root)
    selections, missing = select_surface_smoke_structures(structures)
    assert len(selections) == 5
    assert missing == []
    assert not any(s.used_fallback for s in selections)


def test_surface_smoke_selection_reports_unsatisfiable_targets():
    structures = pd.DataFrame(
        [
            {
                "structure_id": "a",
                "family": "clean_slab",
                "subtype": "bulk_like",
                "facet_label": "fcc(111)",
                "nominal_parent_x_Mo": 0.2,
                "n_atoms": 16,
                "recommended_task": "oc25",
                "structure_json_relative_path": "structures/a.json",
            }
        ]
    )
    selections, missing = select_surface_smoke_structures(structures)
    assert len(selections) == 1
    assert len(missing) == 4


def test_surface_smoke_selection_prefers_the_smaller_structure():
    structures = pd.DataFrame(
        [
            {
                "structure_id": "big",
                "family": "clean_slab",
                "subtype": "bulk_like",
                "facet_label": "fcc(111)",
                "nominal_parent_x_Mo": 0.2,
                "n_atoms": 200,
                "recommended_task": "oc25",
                "structure_json_relative_path": "structures/big.json",
            },
            {
                "structure_id": "small",
                "family": "clean_slab",
                "subtype": "bulk_like",
                "facet_label": "fcc(111)",
                "nominal_parent_x_Mo": 0.2,
                "n_atoms": 16,
                "recommended_task": "oc25",
                "structure_json_relative_path": "structures/small.json",
            },
        ]
    )
    selections, _ = select_surface_smoke_structures(
        structures,
        targets=(
            SurfaceSmokeTarget(
                "clean slab", "clean_slab", "bulk_like", None, "fcc(111)", 0.2
            ),
        ),
    )
    assert selections[0].structure_id == "small"


# --- uma-smoke-surface ----------------------------------------------------


def test_uma_smoke_surface_runs_with_an_injected_fake_provider(
    small_surface_ensemble, tmp_path, monkeypatch
):
    provider = _patch_provider(monkeypatch)
    output = tmp_path / "smoke"

    result = runner.invoke(
        app,
        [
            "ensemble",
            "uma-smoke-surface",
            "--root",
            str(small_surface_ensemble["root"]),
            "--device",
            "cpu",
            "--output",
            str(output),
            "--allow-high-forces",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "PRESAGE PR4 surface/interface UMA smoke" in result.stdout
    assert "task: oc25" in result.stdout

    # The predictor is loaded exactly once for the whole smoke run.
    assert len(provider.calls) == 1
    assert provider.calls[0][0] == "oc25"

    written = list(output.iterdir())
    assert written
    for calculation_dir in written:
        payload = json.loads((calculation_dir / "result.json").read_text())
        assert payload["task_name"] == "oc25"
        assert payload["status"] == "success"

    # The five scientific categories from the smoke contract were attempted;
    # on the small test ensemble some legitimately use a reported fallback.
    structures = pd.read_csv(small_surface_ensemble["root"] / "surface_structures.csv")
    selections, _ = select_surface_smoke_structures(structures)
    for selection in selections:
        assert f"--- {selection.label} ---" in result.stdout
        if selection.used_fallback:
            assert "fallback used:" in result.stdout
            assert selection.fallback_reason in result.stdout


def test_uma_smoke_surface_rejects_an_invalid_device(small_surface_ensemble, tmp_path):
    result = runner.invoke(
        app,
        [
            "ensemble",
            "uma-smoke-surface",
            "--root",
            str(small_surface_ensemble["root"]),
            "--device",
            "mps",
            "--output",
            str(tmp_path / "smoke"),
        ],
    )
    assert result.exit_code != 0


def test_uma_smoke_surface_requires_a_generated_ensemble(tmp_path, monkeypatch):
    _patch_provider(monkeypatch)
    result = runner.invoke(
        app,
        [
            "ensemble",
            "uma-smoke-surface",
            "--root",
            str(tmp_path / "empty"),
            "--output",
            str(tmp_path / "smoke"),
        ],
    )
    assert result.exit_code != 0


@pytest.mark.parametrize("flag", [True, False])
def test_high_forces_are_a_warning_only_with_the_flag(
    small_surface_ensemble, tmp_path, monkeypatch, flag
):
    """Unrelaxed preview geometry legitimately produces large forces; the
    flag decides whether that is reported or fatal."""
    provider = FakeProvider("uma-s-1p2p1", k=500.0)
    monkeypatch.setattr(ensemble_cli, "get_provider", lambda checkpoint: provider)
    args = [
        "ensemble",
        "uma-smoke-surface",
        "--root",
        str(small_surface_ensemble["root"]),
        "--output",
        str(tmp_path / f"smoke-{flag}"),
    ]
    if flag:
        args.append("--allow-high-forces")
    result = runner.invoke(app, args)
    if flag:
        assert result.exit_code == 0, result.stdout
    else:
        assert result.exit_code != 0
