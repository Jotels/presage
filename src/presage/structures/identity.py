"""Deterministic structure identity.

A structure ID is a SHA256 digest of a canonical JSON serialization of the
scientifically relevant structural state: ordered atomic numbers, positions
(Angstrom), the 3x3 cell (Angstrom), PBC flags, and supported constraints.

IMPORTANT -- this is an EXACT REPRESENTATION ID, not a symmetry or
deduplication fingerprint. Two crystallographically equivalent structures
that differ by atom reordering, a rigid translation, or a symmetry-
equivalent cell choice are NOT required to (and generally will not) share a
structure ID. Atom order and coordinate origin are both part of the exact
representation on purpose: PRESAGE needs to know, byte-for-byte, which
input produced which UMA calculation. Deduplicating structures that are
physically equivalent but differently represented is a separate concern
left to later PRs (e.g. a symmetry-aware fingerprint).

Floating point values are canonicalized to a fixed precision
(`STRUCTURE_ID_PRECISION_A` Angstrom, default 1e-8) before hashing, so
serialization noise (e.g. float64 repr differences) does not change the ID.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

STRUCTURE_ID_PRECISION_A = 1e-8
_NDIGITS = 8  # -log10(STRUCTURE_ID_PRECISION_A)


def canonical_float(value: float) -> float:
    """Round to the fixed structure-identity precision and normalize -0.0
    to 0.0 so serialization noise never changes a structure ID."""
    rounded = round(float(value), _NDIGITS)
    return 0.0 if rounded == 0.0 else rounded


def _canonical_constraint(constraint: dict[str, Any]) -> dict[str, Any]:
    if constraint["type"] == "FixAtoms":
        return {
            "type": "FixAtoms",
            "indices": sorted(int(i) for i in constraint["indices"]),
        }
    if constraint["type"] == "FixCartesian":
        mask = [bool(v) for v in constraint["mask"]]
        if len(mask) != 3:
            raise ValueError(
                f"FixCartesian mask must have length 3 in canonicalization: {constraint}"
            )
        return {
            "type": "FixCartesian",
            "indices": sorted(int(i) for i in constraint["indices"]),
            "mask": mask,
        }
    raise ValueError(f"Unknown constraint type in canonicalization: {constraint}")


def canonical_structure_dict(
    *,
    atomic_numbers: list[int],
    positions_A: list[list[float]],
    cell_A: list[list[float]],
    pbc: list[bool],
    constraints: list[dict[str, Any]],
) -> dict[str, Any]:
    """The exact dict that is hashed to produce a structure ID. Exposed for
    testing/inspection; not itself part of the public identity contract."""
    return {
        "atomic_numbers": [int(z) for z in atomic_numbers],
        "positions_A": [[canonical_float(c) for c in row] for row in positions_A],
        "cell_A": [[canonical_float(c) for c in row] for row in cell_A],
        "pbc": [bool(p) for p in pbc],
        "constraints": [_canonical_constraint(c) for c in constraints],
    }


def compute_structure_id(
    *,
    atomic_numbers: list[int],
    positions_A: list[list[float]],
    cell_A: list[list[float]],
    pbc: list[bool],
    constraints: list[dict[str, Any]],
) -> str:
    canonical = canonical_structure_dict(
        atomic_numbers=atomic_numbers,
        positions_A=positions_A,
        cell_A=cell_A,
        pbc=pbc,
        constraints=constraints,
    )
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
