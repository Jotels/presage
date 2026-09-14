"""Shared lightweight issue-draft type used by the individual parsers
before they are attached to an experiment ID/campaign/path in the pipeline
and turned into a `LegacyIngestIssue`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ParsedIssue:
    issue_code: str
    message: str
    severity: str = "warning"
    details: dict[str, Any] | None = None
