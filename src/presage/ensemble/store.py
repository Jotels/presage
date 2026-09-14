"""On-disk store for generated bulk structures.

The authoritative serialization is the PR2 `PortableStructure` JSON, which
self-validates its exact structure ID on load. The EXTXYZ twin written
alongside it is a human-readable/interoperable convenience only -- PR3
introduces no competing structure serialization.
"""

from __future__ import annotations

from pathlib import Path

from ase import Atoms
from ase.io import write as ase_write

from presage.ingest.hashing import sha256_file
from presage.structures.model import (
    PortableStructure,
    portable_from_ase,
    portable_to_ase,
)

STRUCTURES_DIRNAME = "structures"


class StructureRoundTripError(RuntimeError):
    """Raised when a written structure does not reload to the same exact
    structure ID."""


def structures_dir(root: Path) -> Path:
    return root / STRUCTURES_DIRNAME


def structure_paths(root: Path, structure_id: str) -> tuple[Path, Path]:
    """(portable JSON path, EXTXYZ path) for a structure ID."""
    base = structures_dir(root)
    return base / f"{structure_id}.json", base / f"{structure_id}.extxyz"


def relative_paths(structure_id: str) -> tuple[str, str]:
    """Root-relative paths recorded in the structures table."""
    return (
        f"{STRUCTURES_DIRNAME}/{structure_id}.json",
        f"{STRUCTURES_DIRNAME}/{structure_id}.extxyz",
    )


def write_structure(
    root: Path, atoms: Atoms
) -> tuple[PortableStructure, str, str, str, str]:
    """Write one structure and verify it round-trips.

    Returns (portable, json_relative_path, extxyz_relative_path,
    json_sha256, extxyz_sha256).
    """
    portable = portable_from_ase(atoms)
    json_path, extxyz_path = structure_paths(root, portable.structure_id)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    # Compact JSON: these artifacts are source-controlled, and the EXTXYZ
    # twin already provides human readability.
    json_path.write_text(portable.model_dump_json())
    ase_write(extxyz_path, atoms, format="extxyz")

    reloaded = read_structure_json(json_path)
    if reloaded.structure_id != portable.structure_id:
        raise StructureRoundTripError(
            f"structure {portable.structure_id} reloaded as {reloaded.structure_id}"
        )
    rebuilt_id = portable_from_ase(portable_to_ase(reloaded)).structure_id
    if rebuilt_id != portable.structure_id:
        raise StructureRoundTripError(
            f"structure {portable.structure_id} rebuilt from JSON as {rebuilt_id}"
        )

    json_rel, extxyz_rel = relative_paths(portable.structure_id)
    return (
        portable,
        json_rel,
        extxyz_rel,
        sha256_file(json_path),
        sha256_file(extxyz_path),
    )


def read_structure_json(path: Path) -> PortableStructure:
    """Load a portable structure. Raises pydantic ValidationError if the
    stored structure ID no longer matches its own fields (tampering or
    corruption), because `PortableStructure` self-validates."""
    return PortableStructure.model_validate_json(path.read_text())
