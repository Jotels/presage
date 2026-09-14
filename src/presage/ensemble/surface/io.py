"""Reading the PR3 bulk ensemble inputs.

PR4's only scientific inputs are the PR3 bulk ensemble and the two
configuration files. It never opens the curated experiment table, so no
retrospective HER performance label can reach the surface hypotheses.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from ase import Atoms

from presage.structures.model import PortableStructure, portable_to_ase

BULK_STRUCTURES_TABLE = "structures.csv"
BULK_COMPOSITIONS_TABLE = "composition_hypotheses.csv"
BULK_MANIFEST = "generation_manifest.json"


class BulkEnsembleMissingError(RuntimeError):
    """Raised when the PR3 bulk ensemble does not provide a required input."""


def read_bulk_structure(path: Path) -> tuple[PortableStructure, Atoms]:
    """Load a PR3 structure; `PortableStructure` self-validates its ID."""
    portable = PortableStructure.model_validate_json(Path(path).read_text())
    return portable, portable_to_ase(portable)


def load_bulk_structures_table(bulk_root: Path) -> pd.DataFrame:
    table = bulk_root / BULK_STRUCTURES_TABLE
    if not table.is_file():
        raise BulkEnsembleMissingError(f"missing PR3 bulk structures table: {table}")
    return pd.read_csv(table)


def load_composition_hypotheses(bulk_root: Path) -> dict[float, str]:
    """Map canonical x_Mo -> composition_hypothesis_id, preferring the
    deposited-film candidate entry when two share an x_Mo."""
    table = bulk_root / BULK_COMPOSITIONS_TABLE
    if not table.is_file():
        raise BulkEnsembleMissingError(f"missing PR3 composition table: {table}")
    frame = pd.read_csv(table)
    mapping: dict[float, str] = {}
    for row in frame.to_dict("records"):
        x = round(float(row["x_Mo"]), 6)
        if x not in mapping or bool(row["is_deposit_candidate"]):
            mapping[x] = str(row["composition_hypothesis_id"])
    return mapping


def find_ordered_parent(structures: pd.DataFrame, phase_name: str) -> tuple[str, str]:
    """(structure_id, structure_json_relative_path) of a PR3 ordered phase."""
    matches = structures[
        (structures["family"] == "ordered") & (structures["subtype"] == phase_name)
    ]
    if matches.empty:
        raise BulkEnsembleMissingError(
            f"PR3 bulk ensemble contains no ordered parent for {phase_name!r}"
        )
    row = matches.sort_values("structure_id").iloc[0]
    return str(row["structure_id"]), str(row["structure_json_relative_path"])
