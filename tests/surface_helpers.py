"""Helpers for surface/interface (PR4) tests.

Tests must never generate the production surface ensemble: everything here
shrinks the production config to a handful of small slabs so the whole
suite stays fast, while keeping every structural feature (segregation,
steps, ordered terminations, defects, adsorbates, Volmer pairs, oxygen
coverage, explicit water) represented at least once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from presage.ensemble.surface.config import (
    SurfaceEnsembleConfig,
    load_surface_ensemble_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_CONFIG_PATH = REPO_ROOT / "configs" / "surface_ensemble.yaml"
BUNDLED_CONFIG_PATH = REPO_ROOT / "src" / "presage" / "default_surface_ensemble.yaml"

# A 2x2x4 fcc slab has 16 metal atoms, so x_Mo is exactly representable in
# steps of 1/16; 0.25 and 0.50 both are.
SMALL_X_MO = [0.0, 0.25, 0.5]


def production_surface_config() -> SurfaceEnsembleConfig:
    return load_surface_ensemble_config(PRODUCTION_CONFIG_PATH)


def small_surface_config_dict(**overrides: Any) -> dict[str, Any]:
    """The production config shrunk to test size."""
    raw = yaml.safe_load(PRODUCTION_CONFIG_PATH.read_text())

    raw["disordered_fcc"].update(
        {
            "x_Mo": SMALL_X_MO,
            "facets": [[1, 1, 1], [1, 0, 0]],
            "size": [2, 2, 4],
            "expected_metal_atoms": 16,
            "replicates": 2,
            "segregation_min_x_Mo": 0.25,
        }
    )
    raw["disordered_bcc"].update(
        {
            "x_Mo": [0.25, 0.5],
            "facets": [[1, 1, 0]],
            "size": [2, 2, 4],
            "expected_metal_atoms": 16,
            "replicates": 1,
        }
    )
    # fcc211 requires size[0] % 3 == 0; 3x2x4 gives 24 metal atoms.
    raw["stepped"].update(
        {"x_Mo": [0.25], "size": [3, 2, 4], "expected_metal_atoms": 24}
    )
    raw["ordered"].update(
        {
            "phases": [
                {
                    "name": "Ni3Mo",
                    "expected_reduced_formula": "Ni3Mo",
                    "facets": [[1, 0, 1], [1, 1, 1]],
                },
                {
                    "name": "Ni4Mo",
                    "expected_reduced_formula": "Ni4Mo",
                    "facets": [[0, 0, 1]],
                },
            ],
            "swap_variant_facets": [
                {"phase": "Ni3Mo", "miller": [1, 1, 1]},
            ],
            "max_terminations_per_facet": 1,
        }
    )
    raw["defects"].update(
        {
            "disordered_parents": [
                {
                    "lattice": "fcc",
                    "miller": [1, 1, 1],
                    "x_Mo": 0.25,
                    "state": "bulk_like",
                    "replicate": 0,
                }
            ],
            "ordered_parents": [{"phase": "Ni3Mo", "miller": [1, 1, 1]}],
        }
    )
    raw["catalytic_core"].update(
        {
            "disordered": [
                {
                    "lattice": "fcc",
                    "miller": [1, 1, 1],
                    "state": "bulk_like",
                    "replicate": 0,
                    "x_Mo": [0.25, 0.5],
                },
                {
                    "lattice": "fcc",
                    "miller": [1, 1, 1],
                    "state": "mo_rich_top",
                    "replicate": 0,
                    "x_Mo": [0.25],
                },
            ],
            "ordered": [{"phase": "Ni3Mo", "miller": [1, 1, 1]}],
        }
    )
    raw["oxygen_coverage"]["parents"] = {
        "disordered": [
            {
                "lattice": "fcc",
                "miller": [1, 1, 1],
                "x_Mo": 0.25,
                "state": "bulk_like",
                "replicate": 0,
            }
        ],
        "ordered": [],
    }
    raw["explicit_water"].update(
        {
            "parents": {
                "disordered": [
                    {
                        "lattice": "fcc",
                        "miller": [1, 1, 1],
                        "x_Mo": 0.25,
                        "state": "bulk_like",
                        "replicate": 0,
                    }
                ],
                "ordered": [],
            },
            # A 2x2 cell is small, so packing is easy; keep the budget low
            # so a pathological case fails fast instead of grinding.
            "max_attempts_per_molecule": 400,
            "max_restarts": 8,
        }
    )

    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key].update(value)
        else:
            raw[key] = value
    return raw


def write_small_surface_config(tmp_path: Path, **overrides: Any) -> Path:
    path = tmp_path / "surface_ensemble_small.yaml"
    path.write_text(
        yaml.safe_dump(small_surface_config_dict(**overrides), sort_keys=False)
    )
    return path


def small_surface_config(tmp_path: Path, **overrides: Any) -> SurfaceEnsembleConfig:
    return load_surface_ensemble_config(
        write_small_surface_config(tmp_path, **overrides)
    )
