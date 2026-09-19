"""Post-UMA analysis of the completed production campaign.

Deliberately separate from `presage.campaign`: the campaign package plans,
executes and extracts the FROZEN descriptor contract, and none of that
behaviour changes because a downstream analysis exists. Everything in this
package is CPU-only, loads no model, uses no energy value, uses no
synthesis variable and never opens an experimental outcome.
"""

from __future__ import annotations

from presage.analysis.features import GEOMETRY_CONTRACT_VERSION
from presage.analysis.geometry import (
    GEOMETRY_SCHEMA_VERSION,
    GeometryIssue,
    GeometryRow,
    extract_geometry_features,
)

__all__ = [
    "GEOMETRY_CONTRACT_VERSION",
    "GEOMETRY_SCHEMA_VERSION",
    "GeometryIssue",
    "GeometryRow",
    "extract_geometry_features",
]
