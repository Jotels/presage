"""Anti-leakage input ledger for v4 descriptor generation.

Every file the library reads is checked against
`contract.FORBIDDEN_INPUT_FRAGMENTS` BEFORE it is opened and is recorded
with its SHA256. Bulk per-node files (node_result.json, spec.json and
structure JSON under results/nodes/) are checked individually and recorded
as one digest over the sorted (relative path, sha256) list, so the frozen
manifest names exactly which bytes the library was derived from without a
130k-line ledger.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from presage.ingest.hashing import sha256_file
from presage.response_v4.contract import FORBIDDEN_INPUT_FRAGMENTS


class ForbiddenInputError(RuntimeError):
    """Descriptor generation was asked to read something it must never read."""


def check_path(
    path: Path | str, fragments: tuple[str, ...] = FORBIDDEN_INPUT_FRAGMENTS
) -> str:
    text = str(path).replace("\\", "/")
    lowered = text.lower()
    for fragment in fragments:
        if fragment and fragment.lower() in lowered:
            raise ForbiddenInputError(
                f"refusing to read {text}: path contains forbidden fragment "
                f"{fragment!r}. v4 descriptor generation never reads historical "
                "outcomes, associations, evaluation or experiment tables."
            )
    return text


@dataclass
class ResponseLedger:
    fragments: tuple[str, ...] = FORBIDDEN_INPUT_FRAGMENTS
    records: list[dict[str, str]] = field(default_factory=list)
    bulk: dict[str, dict[str, Any]] = field(default_factory=dict)
    _seen: set[str] = field(default_factory=set)

    def check(self, path: Path | str) -> Path:
        check_path(path, self.fragments)
        return Path(path)

    def record(self, path: Path, purpose: str) -> Path:
        checked = self.check(path)
        key = f"{purpose}:{checked}"
        if key not in self._seen:
            if not checked.is_file():
                raise FileNotFoundError(f"required input missing: {checked}")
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

    def read_json(self, path: Path, purpose: str) -> Any:
        return json.loads(self.read_text(path, purpose))

    def record_bulk(
        self, purpose: str, root: Path, entries: list[tuple[str, str]]
    ) -> None:
        """Record a digest over many (relative path, sha256) entries."""
        self.check(root)
        digest = hashlib.sha256()
        for rel, sha in sorted(entries):
            digest.update(f"{rel}\t{sha}\n".encode())
        self.bulk[purpose] = {
            "root": str(root),
            "n_files": len(entries),
            "sorted_path_sha256_digest": digest.hexdigest(),
        }

    def payload(self) -> dict[str, Any]:
        return {
            "forbidden_fragments": list(self.fragments),
            "files": sorted(self.records, key=lambda r: (r["purpose"], r["path"])),
            "bulk": dict(sorted(self.bulk.items())),
        }


def read_bytes_checked(
    path: Path, fragments: tuple[str, ...] = FORBIDDEN_INPUT_FRAGMENTS
) -> tuple[bytes, str]:
    """Read one bulk input file after the fragment check; return bytes + sha."""
    check_path(path, fragments)
    data = path.read_bytes()
    return data, hashlib.sha256(data).hexdigest()
