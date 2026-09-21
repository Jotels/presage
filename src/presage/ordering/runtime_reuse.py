"""Reusing FROZEN production_v2 RESULTS for byte-identical v3 nodes.

The v3 planner already decided WHICH nodes may be reused, by the only rule
that means anything: `node_id` equality. `reuse_manifest.json` lists those
1,037 candidates. This module is the RUNTIME half -- it takes a v2 results
tree the operator names on the command line (never in the plan, because a
filesystem path is not scientific identity) and, for each listed candidate
ONLY, proves that tree really holds that calculation:

    the node ID is one the v3 plan listed as an exact-reuse candidate
    the v2 result on disk records THAT SAME node_id
    its state is `success`
    every structure it claims to have produced is actually present

Anything weaker is refused. A key-only match, a "similar" node, a node
whose result records a different ID, a `not_converged` or `failed` v2 run:
all of them are recorded as NOT reused and left to be recomputed locally,
which is visible in the manifest and in the execution report. PRESAGE does
not silently inherit a result it cannot prove is the same calculation.

THE V2 TREE IS NEVER WRITTEN TO. Reuse is materialized as a read-only
SYMLINK from `<v3 results>/nodes/<node_id>` to the v2 node directory, so
every existing reader -- `read_node_result`, `read_produced_structure`, the
layer-lineage walk, the descriptor extractor -- resolves it unchanged with
no special case anywhere. Where symlinks are unavailable the same entries
are resolved by COPYING the verified node directory into the v3 tree; the
direction of travel is always v2 -> v3.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from presage.campaign.status import (
    NODE_RESULT_FILENAME,
    NodeResult,
    node_dir,
    node_result_path,
)
from presage.ingest.hashing import sha256_file
from presage.ordering import store

RUNTIME_REUSE_MANIFEST = "runtime_reuse_manifest.json"
STRUCTURES_DIRNAME = "structures"

# Why a planned candidate was not reused. Every one of these leaves the
# node as ordinary local work rather than as a silently accepted result.
REFUSAL_MISSING = "missing_in_v2_results"
REFUSAL_IDENTITY = "result_records_a_different_node_id"
REFUSAL_NOT_SUCCESS = "v2_state_is_not_success"
REFUSAL_STRUCTURES = "produced_structures_absent_from_v2_results"


class RuntimeReuseError(RuntimeError):
    """The reuse source itself cannot be trusted. Refuses before linking."""


@dataclass
class CandidateVerdict:
    node_id: str
    verified: bool
    refusal: str | None = None
    detail: str | None = None
    v2_state: str | None = None
    node_result_sha256: str | None = None
    n_structures: int = 0


@dataclass
class ReuseIndex:
    """Verified, on-demand access to the v2 results tree.

    `resolve` is the "search local v3 results first, then the verified v2
    root, and ONLY for a listed exact-reuse candidate" rule, applied per
    node at the moment of need.
    """

    v2_results_root: Path
    verified: dict[str, CandidateVerdict] = field(default_factory=dict)

    def is_reusable(self, node_id: str) -> bool:
        verdict = self.verified.get(node_id)
        return bool(verdict and verdict.verified)

    def resolve(self, results_root: Path, node_id: str) -> Path | None:
        """The directory holding this node's result, or None.

        Local v3 results always win: once a node has been computed (or
        already linked) in the v3 tree, that is the authoritative record.
        """
        local = node_dir(results_root, node_id)
        if (local / NODE_RESULT_FILENAME).is_file():
            return local
        if not self.is_reusable(node_id):
            return None
        return node_dir(self.v2_results_root, node_id)


# --- Verification -----------------------------------------------------------


def planned_candidates(plan_root: Path) -> list[str]:
    """The exact-identity reuse candidates the FROZEN v3 plan listed."""
    payload = json.loads((plan_root / store.REUSE_JSON).read_text())
    if str(payload.get("identity_rule")) != "exact_node_id_equality":
        raise RuntimeReuseError(
            "the v3 reuse manifest does not declare exact node-ID equality as "
            "its identity rule; refusing to reuse anything"
        )
    return sorted(str(node_id) for node_id in payload.get("reused_node_ids", []))


def _verify_one(node_id: str, v2_results_root: Path) -> CandidateVerdict:
    path = node_result_path(v2_results_root, node_id)
    if not path.is_file():
        return CandidateVerdict(
            node_id,
            False,
            REFUSAL_MISSING,
            f"no {NODE_RESULT_FILENAME} under {node_dir(v2_results_root, node_id)}",
        )
    try:
        result = NodeResult.model_validate_json(path.read_text())
    except Exception as exc:  # noqa: BLE001 - a corrupt record is a refusal
        return CandidateVerdict(
            node_id, False, REFUSAL_MISSING, f"unreadable v2 result: {exc}"
        )
    if result.node_id != node_id:
        return CandidateVerdict(
            node_id,
            False,
            REFUSAL_IDENTITY,
            f"the result at {path} records node_id {result.node_id!r}",
        )
    if result.state != "success":
        return CandidateVerdict(
            node_id,
            False,
            REFUSAL_NOT_SUCCESS,
            f"v2 state is {result.state!r} ({result.failure_class})",
            v2_state=result.state,
        )
    structures = node_dir(v2_results_root, node_id) / STRUCTURES_DIRNAME
    absent = [
        structure_id
        for structure_id in result.produced_structure_ids
        if not (structures / f"{structure_id}.json").is_file()
    ]
    if absent:
        return CandidateVerdict(
            node_id,
            False,
            REFUSAL_STRUCTURES,
            f"{len(absent)} produced structure(s) missing: {sorted(absent)[:3]}",
            v2_state=result.state,
        )
    return CandidateVerdict(
        node_id,
        True,
        v2_state=result.state,
        node_result_sha256=sha256_file(path),
        n_structures=len(result.produced_structure_ids),
    )


def _is_within(child: Path, parent: Path) -> bool:
    """Is `child` the same directory as, or inside, `parent`?"""
    resolved_child = child.resolve()
    resolved_parent = parent.resolve()
    return resolved_child == resolved_parent or resolved_parent in (
        resolved_child.parents
    )


def assert_no_v2_overlap(*, v2_results_root: Path, writable: dict[str, Path]) -> None:
    """Refuse before writing anything if a v3 path is inside the v2 tree.

    production_v2 is READ ONLY. Nothing structurally prevents an operator
    from pointing `--results-root` or `--output` at (or inside) the frozen
    v2 result tree, and if they did, hydrating reuse or rendering scripts
    would write into the very tree whose immutability the whole reuse
    argument rests on. Paths are resolved first, so a symlink or a `..`
    cannot slip past the comparison.

    A v2 root that merely SHARES a scratch parent with the v3 roots is
    fine; only containment is refused.
    """
    offenders = [
        f"{label} ({path}) is the frozen production_v2 results root or lies inside it"
        for label, path in sorted(writable.items())
        if _is_within(path, v2_results_root)
    ]
    if offenders:
        raise RuntimeReuseError(
            "refusing to run: production_v2 is READ ONLY and these writable "
            f"v3 paths would write into {v2_results_root.resolve()} -- "
            + "; ".join(offenders)
        )


def verify_candidates(
    *, plan_root: Path, v2_results_root: Path, candidates: Iterable[str] | None = None
) -> ReuseIndex:
    """Prove, one by one, which listed candidates this tree really holds."""
    if not v2_results_root.is_dir():
        raise RuntimeReuseError(
            f"the v2 results root {v2_results_root} does not exist; reuse needs "
            "the frozen production_v2 result tree, which is only ever READ"
        )
    listed = (
        list(candidates) if candidates is not None else planned_candidates(plan_root)
    )
    index = ReuseIndex(v2_results_root=v2_results_root.resolve())
    for node_id in listed:
        index.verified[node_id] = _verify_one(node_id, v2_results_root)
    return index


# --- Materializing reuse into the v3 results tree ---------------------------


def hydrate(
    *,
    results_root: Path,
    index: ReuseIndex,
    node_ids: Iterable[str] | None = None,
    mode: str = "symlink",
) -> dict[str, str]:
    """Make verified reuse visible in the v3 tree. Returns node_id -> action.

    Only nodes `index` has VERIFIED are touched, and only when the v3 tree
    does not already hold a result of its own -- a locally computed node is
    never overwritten by an inherited one.
    """
    if mode not in ("symlink", "copy"):
        raise RuntimeReuseError(f"unknown reuse mode {mode!r}")
    wanted = (
        [n for n in node_ids if index.is_reusable(n)]
        if node_ids is not None
        else sorted(n for n, v in index.verified.items() if v.verified)
    )
    actions: dict[str, str] = {}
    for node_id in wanted:
        local = node_dir(results_root, node_id)
        if (local / NODE_RESULT_FILENAME).is_file():
            actions[node_id] = "already_present"
            continue
        source = node_dir(index.v2_results_root, node_id)
        local.parent.mkdir(parents=True, exist_ok=True)
        if local.is_symlink() or local.exists():
            # A dangling link or an empty directory from an interrupted run.
            if local.is_symlink() or not any(local.iterdir()):
                _remove(local)
            else:  # pragma: no cover - defensive
                actions[node_id] = "left_alone_non_empty"
                continue
        if mode == "symlink":
            try:
                local.symlink_to(source, target_is_directory=True)
                actions[node_id] = "symlinked"
                continue
            except OSError:
                pass  # fall through to copy on filesystems without symlinks
        shutil.copytree(source, local)
        _make_read_only(local)
        actions[node_id] = "copied"
    return actions


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:  # pragma: no cover - defensive
        shutil.rmtree(path)


def _make_read_only(root: Path) -> None:
    """A copied inheritance is not this campaign's to edit."""
    for current, _dirs, files in os.walk(root):
        for name in files:
            target = Path(current) / name
            target.chmod(target.stat().st_mode & 0o555)


# --- The manifest -----------------------------------------------------------


def manifest_payload(
    *,
    plan_root: Path,
    results_root: Path,
    index: ReuseIndex,
    planned: list[str],
    actions: dict[str, str],
    mode: str,
) -> dict[str, Any]:
    verdicts = [
        index.verified.get(n) or CandidateVerdict(n, False, REFUSAL_MISSING)
        for n in planned
    ]
    by_refusal: dict[str, list[str]] = {}
    for verdict in verdicts:
        if verdict.verified:
            continue
        by_refusal.setdefault(str(verdict.refusal), []).append(verdict.node_id)
    plan_manifest = store.read_manifest(plan_root)
    reuse_manifest = json.loads((plan_root / store.REUSE_JSON).read_text())
    verified_ids = sorted(v.node_id for v in verdicts if v.verified)
    return {
        "runtime_reuse_schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "identity_rule": "exact_node_id_equality",
        "similar_not_identical_accepted": False,
        "v2_results_root": str(index.v2_results_root),
        "v2_results_mutated": False,
        "reuse_mode": mode,
        "plan_root": str(plan_root),
        "results_root": str(results_root),
        "v3_plan_manifest_sha256": store.manifest_sha256(plan_root),
        "v3_campaign_kind": plan_manifest.get("campaign_kind"),
        "v2_plan_root": reuse_manifest.get("v2_plan_root"),
        "v2_manifest_sha256": reuse_manifest.get("v2_manifest_sha256"),
        "v2_workflow_nodes_sha256": reuse_manifest.get("v2_workflow_nodes_sha256"),
        "n_planned_candidates": len(planned),
        "n_verified": len(verified_ids),
        "n_refused": len(planned) - len(verified_ids),
        "n_locally_recomputed": len(planned) - len(verified_ids),
        "refusals_by_reason": {
            reason: len(ids) for reason, ids in sorted(by_refusal.items())
        },
        "planned_candidate_node_ids": sorted(planned),
        "verified_node_ids": verified_ids,
        "missing_node_ids": sorted(by_refusal.get(REFUSAL_MISSING, [])),
        "identity_mismatch_node_ids": sorted(by_refusal.get(REFUSAL_IDENTITY, [])),
        "non_success_node_ids": sorted(by_refusal.get(REFUSAL_NOT_SUCCESS, [])),
        "missing_structure_node_ids": sorted(by_refusal.get(REFUSAL_STRUCTURES, [])),
        "locally_recomputed_node_ids": sorted(
            v.node_id for v in verdicts if not v.verified
        ),
        "refusal_detail": {
            v.node_id: f"{v.refusal}: {v.detail}" for v in verdicts if not v.verified
        },
        "identity_hashes": {
            v.node_id: v.node_result_sha256 for v in verdicts if v.verified
        },
        "actions": dict(sorted(actions.items())),
        "action_counts": _counts(actions.values()),
    }


def _counts(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def write_manifest(results_root: Path, payload: dict[str, Any]) -> Path:
    results_root.mkdir(parents=True, exist_ok=True)
    path = results_root / RUNTIME_REUSE_MANIFEST
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return path


def prepare_reuse(
    *,
    plan_root: Path,
    results_root: Path,
    v2_results_root: Path,
    mode: str = "symlink",
    also_writable: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Verify, hydrate and record runtime reuse in one call.

    The overlap gate runs FIRST, before a single byte is written, so a
    misdirected results root cannot mutate the frozen v2 tree even
    partially. `also_writable` lets a caller declare the other paths it is
    about to write (a Slurm output root, a report root) so they are
    checked by the same gate.
    """
    writable = {"results_root": results_root, **(also_writable or {})}
    assert_no_v2_overlap(v2_results_root=v2_results_root, writable=writable)
    planned = planned_candidates(plan_root)
    index = verify_candidates(
        plan_root=plan_root, v2_results_root=v2_results_root, candidates=planned
    )
    actions = hydrate(results_root=results_root, index=index, mode=mode)
    payload = manifest_payload(
        plan_root=plan_root,
        results_root=results_root,
        index=index,
        planned=planned,
        actions=actions,
        mode=mode,
    )
    write_manifest(results_root, payload)
    return payload
