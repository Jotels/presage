"""In-flight representation of a generated structure, before it is
validated, serialized, and turned into a `BulkStructureRecord`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ase import Atoms

from presage.ensemble.records import BulkFamily


@dataclass
class GeneratedStructure:
    """A generated ASE structure plus everything needed for provenance."""

    atoms: Atoms
    family: BulkFamily
    subtype: str
    target_x_Mo: float
    generator_name: str
    generator_version: str
    config_payload: dict[str, Any]
    seed: int | None = None
    parent_structure_id: str | None = None
    source_metadata: dict[str, Any] | None = None
    # Family-specific columns merged into the BulkStructureRecord.
    extra_fields: dict[str, Any] = field(default_factory=dict)
