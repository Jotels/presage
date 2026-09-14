"""In-flight representation of a generated surface/interface structure,
before validation, serialization, and conversion to a
`SurfaceStructureRecord`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ase import Atoms

from presage.ensemble.surface.records import SurfaceFamily


@dataclass
class SurfaceCandidate:
    """A generated ASE surface/interface plus everything needed for
    provenance and the output record."""

    atoms: Atoms
    family: SurfaceFamily
    subtype: str
    config_payload: dict[str, Any]
    seed: int | None = None
    parent_surface_structure_id: str | None = None
    parent_bulk_structure_id: str | None = None
    # Extra columns merged into the SurfaceStructureRecord.
    extra_fields: dict[str, Any] = field(default_factory=dict)
    # Adsorption sites discovered on this surface (catalytic core only).
    site_records: list[Any] = field(default_factory=list)
