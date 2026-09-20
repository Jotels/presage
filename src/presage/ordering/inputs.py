"""Guarded, recorded input reading for the v3 planner.

Every file the ordering planner reads goes through `InputLedger`. Two
things happen there and nowhere else:

1. the path is refused if it contains any configured forbidden fragment
   (`outcomes`, `descriptor_associations`, `evaluation_v1`, ...), so an
   HER outcome or a post-hoc ranking cannot reach hypothesis generation
   even by accident;
2. the path and its SHA256 are recorded, so the written manifest lists
   EXACTLY which inputs the plan was derived from.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from presage.ingest.hashing import sha256_file


class ForbiddenInputError(RuntimeError):
    """The planner was asked to read something it must never read."""


@dataclass
class InputLedger:
    forbidden_fragments: tuple[str, ...]
    records: list[dict[str, str]] = field(default_factory=list)
    _seen: set[str] = field(default_factory=set)

    def check(self, path: Path) -> Path:
        text = str(path).replace("\\", "/")
        for fragment in self.forbidden_fragments:
            if fragment and fragment in text:
                raise ForbiddenInputError(
                    f"refusing to read {path}: path contains forbidden fragment "
                    f"{fragment!r}. The v3 planner never reads HER outcomes, "
                    "performance labels, descriptor associations, evaluation "
                    "artifacts, post-hoc results or UMA result trees."
                )
        return path

    def record(self, path: Path, purpose: str) -> Path:
        checked = self.check(path)
        key = f"{purpose}:{checked}"
        if key not in self._seen and checked.is_file():
            self._seen.add(key)
            self.records.append(
                {
                    "path": str(checked),
                    "purpose": purpose,
                    "sha256": sha256_file(checked),
                }
            )
        return checked

    def read_text(self, path: Path, purpose: str) -> str:
        return self.record(path, purpose).read_text()

    def read_yaml(self, path: Path, purpose: str) -> dict[str, Any]:
        payload: dict[str, Any] = yaml.safe_load(self.read_text(path, purpose))
        return payload

    def read_json(self, path: Path, purpose: str) -> dict[str, Any]:
        payload: dict[str, Any] = json.loads(self.read_text(path, purpose))
        return payload

    def read_csv(self, path: Path, purpose: str) -> pd.DataFrame:
        return pd.read_csv(self.record(path, purpose))

    def manifest_payload(self) -> list[dict[str, str]]:
        return sorted(self.records, key=lambda r: (r["purpose"], r["path"]))
