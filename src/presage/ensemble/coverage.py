"""Label-blind coverage audit of the frozen v1 ensembles and campaign.

This module answers ONE question: what did PRESAGE actually manage to
compute, stratum by stratum, out of what it set out to compute?

Three counts are kept rigorously distinct, because collapsing them is the
easiest way to overstate coverage:

* SOURCE          -- a hypothesis exists in a frozen ensemble table.
* PRODUCTION      -- every production workflow node for that hypothesis
                     reached `success` in the runtime results tree.
* DESCRIPTOR      -- at least one descriptor row with `status="computed"`
                     exists for one of that hypothesis's node keys.

"339 source surface hypotheses", "327 production-successful surface
hypotheses" and "327 descriptor-covered surface hypotheses" are three
different numbers about three different things, and every table written
here carries its own denominator.

LABEL BLINDNESS IS ENFORCED, NOT DECLARED. Every table is read through an
explicit column projection (`usecols`), so an outcome column added to any
input is not merely ignored -- it is never loaded. The curated experiment
table is never opened at all, and `_assert_label_blind` refuses any
projection that names an outcome-like column.

NOTHING HERE IS A TIMESTAMPED SNAPSHOT. The report is a pure function of
its inputs: identical inputs produce byte-identical JSON, CSV and
Markdown. Provenance comes from the recorded input paths and SHA256
hashes instead of a wall-clock `generated_at`, so two reviewers can
diff two reports and see only the science that changed.

Production v1 is FROZEN: this module only ever reads it.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

from presage.campaign.status import read_node_result
from presage.ensemble.composition import canonical_x
from presage.ingest.hashing import sha256_file

COVERAGE_SCHEMA_VERSION = 1

# --- Label blindness -------------------------------------------------------

FORBIDDEN_OUTCOME_TOKENS: frozenset[str] = frozenset(
    {
        "eta",
        "eta100",
        "overpotential",
        "activity",
        "performance",
        "reward",
        "objective",
        "tafel",
        "ecsa",
        "her",
        "rank",
        "ranking",
    }
)
"""Whole words that may never appear in a column this module projects.

Matched on word tokens, not substrings, so an honest structural column
such as `facet_label` or `target_x_Mo` is not tripped by a coincidental
letter sequence -- while `eta_100`, `activity`, `reward` and `rank`
are."""

FORBIDDEN_OUTCOME_COLUMNS: frozenset[str] = frozenset(
    {
        "eta_100",
        "label",
        "labels",
        "target",
        "score",
        "stability_score",
        "target_variable",
    }
)
"""Exact column names that are outcome targets rather than structure."""


class LabelLeakageError(RuntimeError):
    """Raised when a projection would load an outcome-like column.

    Never downgraded to a warning: a coverage audit that reads a
    performance label is not a coverage audit.
    """


def _tokens(column: str) -> set[str]:
    return {token for token in re.split(r"[^0-9a-z]+", column.lower()) if token}


def _assert_label_blind(columns: tuple[str, ...], source: str) -> None:
    offenders = sorted(
        column
        for column in columns
        if column.lower() in FORBIDDEN_OUTCOME_COLUMNS
        or _tokens(column) & FORBIDDEN_OUTCOME_TOKENS
    )
    if offenders:
        raise LabelLeakageError(
            f"refusing to project outcome-like columns from {source}: {offenders}"
        )


# --- Explicit column projections ------------------------------------------
#
# Every column this module is allowed to see is named here. Anything else
# in these tables -- including any column a later PR adds -- is never read.

BULK_COLUMNS: tuple[str, ...] = (
    "structure_id",
    "family",
    "subtype",
    "target_x_Mo",
    "lattice_family",
    "sqs_replicate",
    "precursor_replicate",
    "ordered_phase_name",
    "parent_structure_id",
)

SURFACE_COLUMNS: tuple[str, ...] = (
    "structure_id",
    "family",
    "subtype",
    "facet_label",
    "lattice_family",
    "nominal_parent_x_Mo",
    "segregation_state",
    "adsorbate_state",
    "defect_type",
    "reaction_pair_id",
    "reaction_role",
    "generator_config_json",
)

SITE_COLUMNS: tuple[str, ...] = (
    "site_id",
    "parent_surface_structure_id",
    "geometric_site_type",
    "local_chemistry_class",
)

NODE_COLUMNS: tuple[str, ...] = (
    "node_id",
    "hypothesis_key",
    "stage",
    "node_kind",
    "workflow_kind",
    "family",
    "subtype",
    "facet_label",
    "nominal_x_Mo",
    "reaction_pair_id",
    "reaction_role",
    "source_bulk_structure_id",
    "preview_surface_structure_id",
)

DESCRIPTOR_COLUMNS: tuple[str, ...] = (
    "descriptor_name",
    "descriptor_group",
    "hypothesis_key",
    "status",
    "safety_class",
)

for _columns, _source in (
    (BULK_COLUMNS, "bulk structures.csv"),
    (SURFACE_COLUMNS, "surface_structures.csv"),
    (SITE_COLUMNS, "adsorption_sites.csv"),
    (NODE_COLUMNS, "workflow_nodes.csv"),
    (DESCRIPTOR_COLUMNS, "descriptors.csv"),
):
    _assert_label_blind(_columns, _source)


# --- Coverage states -------------------------------------------------------

CoverageState = Literal[
    "success",
    "blocked",
    "failed",
    "not_converged",
    "waiting",
    "missing",
    "no_production_node",
]
"""Branch outcomes, deliberately NOT collapsed into one "failed" bucket.

`blocked` (scientifically impossible), `failed` (execution raised),
`not_converged` (ran, did not reach fmax), `waiting` (recorded but not yet
a usable result) and `missing` (no completion marker on disk at all) mean
different things and imply different v2 actions."""

COVERAGE_STATES: tuple[CoverageState, ...] = (
    "success",
    "blocked",
    "failed",
    "not_converged",
    "waiting",
    "missing",
    "no_production_node",
)

# A hypothesis is summarized by its WORST branch, most diagnostic first:
# a blocked materialization is the reason its relaxation is waiting, so
# reporting "blocked" says more than reporting "waiting".
_STATE_PRECEDENCE: tuple[CoverageState, ...] = (
    "blocked",
    "failed",
    "not_converged",
    "missing",
    "waiting",
    "success",
)


class Denominator(BaseModel):
    """One stratum's counts, always carrying its own denominator.

    `n_source` is the denominator for everything else in this row. The six
    state counts partition `n_source` exactly.
    """

    model_config = ConfigDict(extra="forbid")

    scope: Literal["bulk", "surface"]
    dimension: str
    stratum: str
    n_source: int
    n_production_success: int
    n_descriptor_covered: int
    n_blocked: int = 0
    n_failed: int = 0
    n_not_converged: int = 0
    n_waiting: int = 0
    n_missing: int = 0
    n_no_production_node: int = 0


class HypothesisCoverage(BaseModel):
    """Per-source-hypothesis coverage, the atom every table aggregates."""

    model_config = ConfigDict(extra="forbid")

    scope: Literal["bulk", "surface"]
    structure_id: str
    family: str
    subtype: str
    lattice_family: str
    facet_label: str
    x_Mo: float | None
    replicate: int | None
    site_class: str
    parent_state: str
    parent_structure_id: str
    state: CoverageState
    descriptor_covered: bool
    n_nodes: int


class BranchRecord(BaseModel):
    """One production node that did not succeed, kept as a first-class row.

    Blocked, not-converged and waiting/missing branches are never merged
    into a single "failed" bucket: they mean different things and imply
    different v2 actions.
    """

    model_config = ConfigDict(extra="forbid")

    state: CoverageState
    failure_class: str
    stage: str
    node_kind: str
    family: str
    subtype: str
    facet_label: str
    x_Mo: float | None
    hypothesis_key: str
    reason: str


class ReactionPairCoverage(BaseModel):
    """A Volmer initial/final endpoint pair, counted as ONE hypothesis pair."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["dry", "solvated"]
    reaction_pair_id: str
    facet_label: str
    x_Mo: float | None
    n_endpoints_source: int
    n_endpoints_success: int
    complete: bool


class NebCoverage(BaseModel):
    """NEB follow-ups, with converged and non-converged kept distinct."""

    model_config = ConfigDict(extra="forbid")

    reaction_pair_id: str
    hypothesis_key: str
    facet_label: str
    x_Mo: float | None
    state: CoverageState
    converged: bool | None


class CoverageReport(BaseModel):
    """The whole audit. Deterministic, self-describing, label-blind."""

    model_config = ConfigDict(extra="forbid")

    coverage_schema_version: int = COVERAGE_SCHEMA_VERSION
    inputs: dict[str, Any]
    totals: dict[str, Any]
    strata: list[Denominator]
    matrices: dict[str, dict[str, dict[str, dict[str, int]]]]
    hypotheses: list[HypothesisCoverage]
    branches: list[BranchRecord]
    reaction_pairs: list[ReactionPairCoverage]
    neb: list[NebCoverage]
    descriptors: dict[str, Any]

    @property
    def experiment_table_read(self) -> bool:
        return False


# --- Readers ---------------------------------------------------------------


def _read_projected(path: Path, columns: tuple[str, ...], source: str) -> pd.DataFrame:
    """Read ONLY `columns`. A column absent from the file is an error, and
    a column present in the file but absent here is never loaded."""
    _assert_label_blind(columns, source)
    available = set(pd.read_csv(path, nrows=0).columns)
    missing = sorted(set(columns) - available)
    if missing:
        raise ValueError(f"{source} ({path}) is missing required columns: {missing}")
    frame = pd.read_csv(path, usecols=list(columns))
    return frame[list(columns)]


def _payload(raw: object) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw:
        return {}
    parsed: dict[str, Any] = json.loads(raw)
    return parsed


def _text(value: object, default: str = "none") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    text = str(value)
    return text if text and text != "nan" else default


def _number(value: object) -> float | None:
    if value is None or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    return canonical_x(float(value))


def _integer(value: object) -> int | None:
    if value is None or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    return int(float(value))


def _x_label(x_Mo: float | None) -> str:
    return "unassigned" if x_Mo is None else f"{x_Mo:.2f}"


# --- Node states -----------------------------------------------------------


class _NodeState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: CoverageState
    failure_class: str
    converged: bool | None
    reason: str


def _coverage_state(raw: str) -> CoverageState:
    """Map a recorded node state onto the coverage vocabulary.

    An in-flight or unrecognised state (`planned`, `materialized`,
    `running`, anything new) becomes `waiting`: recorded, but not yet a
    usable result. It is never silently promoted to success, and
    `missing` stays reserved for a node with no completion marker at all.
    """
    for known in COVERAGE_STATES:
        if raw == known:
            return known
    return "waiting"


def _read_node_states(nodes: pd.DataFrame, results_root: Path) -> dict[str, _NodeState]:
    """On-disk state of every planned node. A node with no completion
    marker is `missing`, never silently treated as planned-and-fine."""
    states: dict[str, _NodeState] = {}
    for node_id in nodes["node_id"]:
        result = read_node_result(results_root, str(node_id))
        if result is None:
            states[str(node_id)] = _NodeState(
                state="missing",
                failure_class="none",
                converged=None,
                reason="no node_result.json in the results tree",
            )
            continue
        states[str(node_id)] = _NodeState(
            state=_coverage_state(str(result.state)),
            failure_class=str(result.failure_class),
            converged=result.converged,
            reason=result.failure_reason or "",
        )
    return states


def _summarize(states: list[CoverageState]) -> CoverageState:
    if not states:
        return "no_production_node"
    for candidate in _STATE_PRECEDENCE:
        if candidate in states:
            return candidate
    return "missing"


# --- Aggregation -----------------------------------------------------------


def _tally(
    hypotheses: list[HypothesisCoverage],
    *,
    scope: Literal["bulk", "surface"],
    dimension: str,
    key: Any,
) -> list[Denominator]:
    """Group `hypotheses` by `key` into deterministic, sorted strata rows."""
    buckets: dict[str, list[HypothesisCoverage]] = defaultdict(list)
    for hypothesis in hypotheses:
        label = key(hypothesis)
        if label is None:
            continue
        buckets[label].append(hypothesis)

    rows: list[Denominator] = []
    for label in sorted(buckets):
        members = buckets[label]
        counts = Counter(member.state for member in members)
        rows.append(
            Denominator(
                scope=scope,
                dimension=dimension,
                stratum=label,
                n_source=len(members),
                n_production_success=counts.get("success", 0),
                n_descriptor_covered=sum(1 for m in members if m.descriptor_covered),
                n_blocked=counts.get("blocked", 0),
                n_failed=counts.get("failed", 0),
                n_not_converged=counts.get("not_converged", 0),
                n_waiting=counts.get("waiting", 0),
                n_missing=counts.get("missing", 0),
                n_no_production_node=counts.get("no_production_node", 0),
            )
        )
    return rows


def _matrix(
    hypotheses: list[HypothesisCoverage], row_key: Any, column_key: Any
) -> dict[str, dict[str, int]]:
    """A deterministic count matrix; empty cells are omitted, not zero-filled,
    so the JSON stays compact and diffable."""
    cells: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for hypothesis in hypotheses:
        cells[row_key(hypothesis)][column_key(hypothesis)] += 1
    return {row: dict(sorted(cells[row].items())) for row in sorted(cells)}


def _matrix_pair(
    hypotheses: list[HypothesisCoverage], row_key: Any, column_key: Any
) -> dict[str, dict[str, dict[str, int]]]:
    """Source and production-success matrices side by side, so a cell can
    never be read as coverage when it is only a denominator."""
    successes = [h for h in hypotheses if h.state == "success"]
    return {
        "source": _matrix(hypotheses, row_key, column_key),
        "production_success": _matrix(successes, row_key, column_key),
    }


# --- Report construction ---------------------------------------------------


def _bulk_hypotheses(
    bulk: pd.DataFrame,
    node_index: dict[str, list[str]],
    node_states: dict[str, _NodeState],
    node_keys: dict[str, str],
    computed_keys: set[str],
) -> list[HypothesisCoverage]:
    rows: list[HypothesisCoverage] = []
    for record in bulk.to_dict("records"):
        structure_id = str(record["structure_id"])
        node_ids = node_index.get(structure_id, [])
        states = [node_states[n].state for n in node_ids]
        replicate = _integer(record["sqs_replicate"])
        if replicate is None:
            replicate = _integer(record["precursor_replicate"])
        rows.append(
            HypothesisCoverage(
                scope="bulk",
                structure_id=structure_id,
                family=_text(record["family"]),
                subtype=_text(record["subtype"]),
                lattice_family=_text(record["lattice_family"], "none"),
                facet_label="none",
                x_Mo=_number(record["target_x_Mo"]),
                replicate=replicate,
                site_class="none",
                parent_state="none",
                parent_structure_id=_text(record["parent_structure_id"], ""),
                state=_summarize(states),
                descriptor_covered=any(node_keys[n] in computed_keys for n in node_ids),
                n_nodes=len(node_ids),
            )
        )
    return sorted(rows, key=lambda h: h.structure_id)


def _surface_hypotheses(
    surface: pd.DataFrame,
    node_index: dict[str, list[str]],
    node_states: dict[str, _NodeState],
    node_keys: dict[str, str],
    computed_keys: set[str],
) -> list[HypothesisCoverage]:
    rows: list[HypothesisCoverage] = []
    for record in surface.to_dict("records"):
        structure_id = str(record["structure_id"])
        node_ids = node_index.get(structure_id, [])
        states = [node_states[n].state for n in node_ids]
        payload = _payload(record["generator_config_json"])
        rows.append(
            HypothesisCoverage(
                scope="surface",
                structure_id=structure_id,
                family=_text(record["family"]),
                subtype=_text(record["subtype"]),
                lattice_family=_text(record["lattice_family"], "none"),
                facet_label=_text(record["facet_label"], "none"),
                x_Mo=_number(record["nominal_parent_x_Mo"]),
                replicate=_integer(payload.get("replicate")),
                site_class=_text(payload.get("site_class"), "none"),
                parent_state=_text(record["segregation_state"], "none"),
                parent_structure_id="",
                state=_summarize(states),
                descriptor_covered=any(node_keys[n] in computed_keys for n in node_ids),
                n_nodes=len(node_ids),
            )
        )
    return sorted(rows, key=lambda h: h.structure_id)


def _reaction_pairs(
    surface: pd.DataFrame, by_id: dict[str, HypothesisCoverage]
) -> list[ReactionPairCoverage]:
    """Volmer endpoints grouped into pairs.

    A pair is `complete` only when BOTH endpoints relaxed successfully; a
    half-pair is not a usable reaction hypothesis.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in surface.to_dict("records"):
        pair_id = _text(record["reaction_pair_id"], "")
        role = _text(record["reaction_role"], "")
        if not pair_id or not role:
            continue
        kind = "solvated" if role.startswith("solvated_") else "dry"
        groups[(kind, pair_id)].append(record)

    pairs: list[ReactionPairCoverage] = []
    for kind, pair_id in sorted(groups):
        members = groups[(kind, pair_id)]
        coverages = [by_id[str(m["structure_id"])] for m in members]
        n_success = sum(1 for c in coverages if c.state == "success")
        pairs.append(
            ReactionPairCoverage(
                kind="solvated" if kind == "solvated" else "dry",
                reaction_pair_id=pair_id,
                facet_label=_text(members[0]["facet_label"], "none"),
                x_Mo=_number(members[0]["nominal_parent_x_Mo"]),
                n_endpoints_source=len(members),
                n_endpoints_success=n_success,
                complete=len(members) == 2 and n_success == 2,
            )
        )
    return pairs


def _neb_coverage(
    nodes: pd.DataFrame, node_states: dict[str, _NodeState]
) -> list[NebCoverage]:
    records: list[NebCoverage] = []
    for record in nodes[nodes["node_kind"] == "neb"].to_dict("records"):
        state = node_states[str(record["node_id"])]
        records.append(
            NebCoverage(
                reaction_pair_id=_text(record["reaction_pair_id"], "none"),
                hypothesis_key=str(record["hypothesis_key"]),
                facet_label=_text(record["facet_label"], "none"),
                x_Mo=_number(record["nominal_x_Mo"]),
                state=state.state,
                converged=state.converged,
            )
        )
    return sorted(records, key=lambda n: n.hypothesis_key)


def _branches(
    nodes: pd.DataFrame, node_states: dict[str, _NodeState]
) -> list[BranchRecord]:
    rows: list[BranchRecord] = []
    for record in nodes.to_dict("records"):
        state = node_states[str(record["node_id"])]
        if state.state == "success":
            continue
        rows.append(
            BranchRecord(
                state=state.state,
                failure_class=state.failure_class,
                stage=str(record["stage"]),
                node_kind=str(record["node_kind"]),
                family=_text(record["family"]),
                subtype=_text(record["subtype"]),
                facet_label=_text(record["facet_label"], "none"),
                x_Mo=_number(record["nominal_x_Mo"]),
                hypothesis_key=str(record["hypothesis_key"]),
                reason=state.reason,
            )
        )
    return sorted(rows, key=lambda b: (b.state, b.hypothesis_key))


def _state_counts(hypotheses: list[HypothesisCoverage]) -> dict[str, int]:
    counts = Counter(h.state for h in hypotheses)
    return {state: counts.get(state, 0) for state in COVERAGE_STATES}


def _input_record(path: Path, *, hashed: bool) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": sha256_file(path) if hashed and path.is_file() else None,
    }


def build_coverage_report(
    *,
    bulk_root: Path,
    surface_root: Path,
    campaign_root: Path,
    results_root: Path,
    descriptor_table: Path,
) -> CoverageReport:
    """Audit what v1 actually computed, stratum by stratum.

    Reads the two frozen ensembles, the frozen campaign plan, the runtime
    node results and the extracted descriptor table -- and nothing else.
    The curated experiment table is never opened.
    """
    bulk_path = bulk_root / "structures.csv"
    surface_path = surface_root / "surface_structures.csv"
    sites_path = surface_root / "adsorption_sites.csv"
    nodes_path = campaign_root / "workflow_nodes.csv"

    bulk = _read_projected(bulk_path, BULK_COLUMNS, "bulk structures.csv")
    surface = _read_projected(surface_path, SURFACE_COLUMNS, "surface_structures.csv")
    nodes = _read_projected(nodes_path, NODE_COLUMNS, "workflow_nodes.csv")
    sites = (
        _read_projected(sites_path, SITE_COLUMNS, "adsorption_sites.csv")
        if sites_path.is_file()
        else pd.DataFrame(columns=list(SITE_COLUMNS))
    )
    descriptors = (
        _read_projected(descriptor_table, DESCRIPTOR_COLUMNS, "descriptors.csv")
        if descriptor_table.is_file()
        else pd.DataFrame(columns=list(DESCRIPTOR_COLUMNS))
    )

    node_states = _read_node_states(nodes, results_root)
    node_keys = {
        str(r["node_id"]): str(r["hypothesis_key"]) for r in nodes.to_dict("records")
    }
    bulk_index: dict[str, list[str]] = defaultdict(list)
    surface_index: dict[str, list[str]] = defaultdict(list)
    for record in nodes.to_dict("records"):
        node_id = str(record["node_id"])
        bulk_id = _text(record["source_bulk_structure_id"], "")
        if bulk_id:
            bulk_index[bulk_id].append(node_id)
        surface_id = _text(record["preview_surface_structure_id"], "")
        if surface_id:
            surface_index[surface_id].append(node_id)

    computed_keys = set(
        descriptors.loc[descriptors["status"] == "computed", "hypothesis_key"]
        .astype(str)
        .tolist()
    )

    bulk_rows = _bulk_hypotheses(
        bulk, bulk_index, node_states, node_keys, computed_keys
    )
    surface_rows = _surface_hypotheses(
        surface, surface_index, node_states, node_keys, computed_keys
    )
    by_id = {h.structure_id: h for h in (*bulk_rows, *surface_rows)}

    strata: list[Denominator] = []
    strata += _tally(
        bulk_rows, scope="bulk", dimension="family", key=lambda h: h.family
    )
    strata += _tally(
        bulk_rows, scope="bulk", dimension="subtype", key=lambda h: h.subtype
    )
    strata += _tally(
        bulk_rows, scope="bulk", dimension="lattice", key=lambda h: h.lattice_family
    )
    strata += _tally(
        bulk_rows,
        scope="bulk",
        dimension="nominal_x_Mo",
        key=lambda h: _x_label(h.x_Mo),
    )
    strata += _tally(
        bulk_rows,
        scope="bulk",
        dimension="replicate_index",
        key=lambda h: None if h.replicate is None else f"rep{h.replicate}",
    )

    strata += _tally(
        surface_rows, scope="surface", dimension="family", key=lambda h: h.family
    )
    strata += _tally(
        surface_rows, scope="surface", dimension="subtype", key=lambda h: h.subtype
    )
    strata += _tally(
        surface_rows, scope="surface", dimension="facet", key=lambda h: h.facet_label
    )
    strata += _tally(
        surface_rows,
        scope="surface",
        dimension="lattice_or_phase",
        key=lambda h: h.lattice_family,
    )
    strata += _tally(
        surface_rows,
        scope="surface",
        dimension="nominal_x_Mo",
        key=lambda h: _x_label(h.x_Mo),
    )
    strata += _tally(
        surface_rows,
        scope="surface",
        dimension="replicate_index",
        key=lambda h: None if h.replicate is None else f"rep{h.replicate}",
    )
    strata += _tally(
        surface_rows,
        scope="surface",
        dimension="site_class",
        key=lambda h: None if h.site_class == "none" else h.site_class,
    )
    strata += _tally(
        surface_rows,
        scope="surface",
        dimension="parent_state",
        key=lambda h: h.parent_state,
    )
    strata += _tally(
        [h for h in surface_rows if h.family == "explicit_water_precursor"],
        scope="surface",
        dimension="explicit_water_state",
        key=lambda h: h.subtype,
    )

    matrices = {
        "bulk_composition_by_family": _matrix_pair(
            bulk_rows, lambda h: _x_label(h.x_Mo), lambda h: h.family
        ),
        "surface_composition_by_family": _matrix_pair(
            surface_rows, lambda h: _x_label(h.x_Mo), lambda h: h.family
        ),
        "surface_composition_by_facet": _matrix_pair(
            surface_rows, lambda h: _x_label(h.x_Mo), lambda h: h.facet_label
        ),
    }

    pairs = _reaction_pairs(surface, by_id)
    neb = _neb_coverage(nodes, node_states)
    branches = _branches(nodes, node_states)

    node_state_counts = Counter(state.state for state in node_states.values())
    site_classes = Counter(
        str(value) for value in sites.get("local_chemistry_class", pd.Series(dtype=str))
    )

    totals: dict[str, Any] = {
        "bulk": {
            "n_source_hypotheses": len(bulk_rows),
            "n_production_success": sum(1 for h in bulk_rows if h.state == "success"),
            "n_descriptor_covered": sum(1 for h in bulk_rows if h.descriptor_covered),
            "by_state": _state_counts(bulk_rows),
        },
        "surface": {
            "n_source_hypotheses": len(surface_rows),
            "n_production_success": sum(
                1 for h in surface_rows if h.state == "success"
            ),
            "n_descriptor_covered": sum(
                1 for h in surface_rows if h.descriptor_covered
            ),
            "by_state": _state_counts(surface_rows),
        },
        "nodes": {
            "n_planned": len(nodes),
            "by_state": {
                state: node_state_counts.get(state, 0) for state in COVERAGE_STATES
            },
            "n_blocked": node_state_counts.get("blocked", 0),
            "n_failed": node_state_counts.get("failed", 0),
            "n_not_converged": node_state_counts.get("not_converged", 0),
            "n_waiting": node_state_counts.get("waiting", 0),
            "n_missing": node_state_counts.get("missing", 0),
        },
        "volmer_pairs": {
            "dry": {
                "n_pairs": sum(1 for p in pairs if p.kind == "dry"),
                "n_complete": sum(1 for p in pairs if p.kind == "dry" and p.complete),
            },
            "solvated": {
                "n_pairs": sum(1 for p in pairs if p.kind == "solvated"),
                "n_complete": sum(
                    1 for p in pairs if p.kind == "solvated" and p.complete
                ),
            },
        },
        "neb": {
            "n_total": len(neb),
            "n_converged": sum(1 for n in neb if n.converged is True),
            "n_not_converged": sum(1 for n in neb if n.converged is False),
            "n_without_result": sum(1 for n in neb if n.converged is None),
        },
        "explicit_water": {
            "n_source": sum(
                1 for h in surface_rows if h.family == "explicit_water_precursor"
            ),
            "n_production_success": sum(
                1
                for h in surface_rows
                if h.family == "explicit_water_precursor" and h.state == "success"
            ),
        },
        "adsorption_site_catalog": {
            "n_sites": int(len(sites)),
            "by_local_chemistry_class": dict(sorted(site_classes.items())),
        },
    }

    descriptor_summary: dict[str, Any] = {
        "n_rows": int(len(descriptors)),
        "by_status": dict(sorted(Counter(descriptors["status"].astype(str)).items())),
        "by_safety_class": dict(
            sorted(Counter(descriptors["safety_class"].astype(str)).items())
        ),
        "by_group": dict(
            sorted(Counter(descriptors["descriptor_group"].astype(str)).items())
        ),
        "by_descriptor_name": dict(
            sorted(Counter(descriptors["descriptor_name"].astype(str)).items())
        ),
        "n_distinct_hypothesis_keys_computed": len(computed_keys),
    }

    inputs: dict[str, Any] = {
        "bulk_structures": _input_record(bulk_path, hashed=True),
        "surface_structures": _input_record(surface_path, hashed=True),
        "adsorption_sites": _input_record(sites_path, hashed=True),
        "workflow_nodes": _input_record(nodes_path, hashed=True),
        "descriptor_table": _input_record(descriptor_table, hashed=True),
        # The runtime results tree is large and machine-specific; its path
        # is provenance, its content is summarized by the node states above.
        "results_root": {"path": str(results_root), "sha256": None},
        "projected_columns": {
            "bulk_structures": list(BULK_COLUMNS),
            "surface_structures": list(SURFACE_COLUMNS),
            "adsorption_sites": list(SITE_COLUMNS),
            "workflow_nodes": list(NODE_COLUMNS),
            "descriptor_table": list(DESCRIPTOR_COLUMNS),
        },
        "experiment_table_read": False,
        "her_performance_labels_used": False,
        "production_v1_modified": False,
    }

    return CoverageReport(
        inputs=inputs,
        totals=totals,
        strata=strata,
        matrices=matrices,
        hypotheses=[*bulk_rows, *surface_rows],
        branches=branches,
        reaction_pairs=pairs,
        neb=neb,
        descriptors=descriptor_summary,
    )


# --- Output ----------------------------------------------------------------

JSON_FILENAME = "coverage_report.json"
MARKDOWN_FILENAME = "coverage_summary.md"
STRATA_CSV = "coverage_strata.csv"
HYPOTHESES_CSV = "coverage_hypotheses.csv"
BRANCHES_CSV = "coverage_branches.csv"
PAIRS_CSV = "coverage_reaction_pairs.csv"
NEB_CSV = "coverage_neb.csv"
MATRIX_CSV_TEMPLATE = "coverage_matrix_{name}_{layer}.csv"


class TrackedOutputError(RuntimeError):
    """Raised when a report would be written into source-controlled data."""


TRACKED_PREFIXES: tuple[str, ...] = (
    "data/campaigns",
    "data/ensembles",
    "data/processed",
)


def assert_report_root_is_runtime(output_dir: Path, *, repo_root: Path) -> None:
    """Refuse to write a runtime report into the frozen tracked tree.

    Production v1 is frozen. A coverage report is a runtime artifact about
    it, not part of it, so writing one into `data/campaigns/production_v1`
    would quietly modify the very thing being audited.
    """
    try:
        relative = output_dir.resolve().relative_to(repo_root.resolve())
    except ValueError:
        return
    text = relative.as_posix()
    for prefix in TRACKED_PREFIXES:
        if text == prefix or text.startswith(f"{prefix}/"):
            raise TrackedOutputError(
                f"refusing to write a runtime coverage report into the "
                f"source-controlled tree at {output_dir}. production_v1 is "
                "frozen; choose a runtime directory instead."
            )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_frame(path: Path, records: Sequence[BaseModel], columns: list[str]) -> None:
    frame = pd.DataFrame([r.model_dump(mode="json") for r in records], columns=columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _write_matrix(path: Path, matrix: dict[str, dict[str, int]]) -> None:
    columns = sorted({column for row in matrix.values() for column in row})
    rows = [
        {"row": label, **{column: matrix[label].get(column, 0) for column in columns}}
        for label in sorted(matrix)
    ]
    frame = pd.DataFrame(rows, columns=["row", *columns])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def write_coverage_report(report: CoverageReport, output_dir: Path) -> list[Path]:
    """Write JSON + compact CSVs + a Markdown summary, deterministically."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    payload = report.model_dump(mode="json")
    _write_json(output_dir / JSON_FILENAME, payload)
    written.append(output_dir / JSON_FILENAME)

    _write_frame(output_dir / STRATA_CSV, report.strata, list(Denominator.model_fields))
    _write_frame(
        output_dir / HYPOTHESES_CSV,
        report.hypotheses,
        list(HypothesisCoverage.model_fields),
    )
    _write_frame(
        output_dir / BRANCHES_CSV, report.branches, list(BranchRecord.model_fields)
    )
    _write_frame(
        output_dir / PAIRS_CSV,
        report.reaction_pairs,
        list(ReactionPairCoverage.model_fields),
    )
    _write_frame(output_dir / NEB_CSV, report.neb, list(NebCoverage.model_fields))
    written += [
        output_dir / STRATA_CSV,
        output_dir / HYPOTHESES_CSV,
        output_dir / BRANCHES_CSV,
        output_dir / PAIRS_CSV,
        output_dir / NEB_CSV,
    ]

    for name, layers in sorted(report.matrices.items()):
        for layer, matrix in sorted(layers.items()):
            path = output_dir / MATRIX_CSV_TEMPLATE.format(name=name, layer=layer)
            _write_matrix(path, matrix)
            written.append(path)

    markdown = output_dir / MARKDOWN_FILENAME
    markdown.write_text(render_coverage_markdown(report))
    written.append(markdown)
    return sorted(written)


def _strata_table(report: CoverageReport, scope: str, dimension: str) -> list[str]:
    rows = [
        row
        for row in report.strata
        if row.scope == scope and row.dimension == dimension
    ]
    if not rows:
        return ["", "_(no strata)_"]
    lines = [
        "",
        "| stratum | source | prod. success | descriptor | blocked | not conv. "
        "| failed | waiting | missing |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.stratum} | {row.n_source} | {row.n_production_success} "
            f"| {row.n_descriptor_covered} | {row.n_blocked} | {row.n_not_converged} "
            f"| {row.n_failed} | {row.n_waiting} | {row.n_missing} |"
        )
    return lines


def render_coverage_markdown(report: CoverageReport) -> str:
    """A compact, reviewable summary. No timestamps: identical inputs give
    an identical document."""
    totals = report.totals
    lines: list[str] = [
        "# PRESAGE v1 ensemble coverage audit",
        "",
        "Label-blind. No HER outcome, `eta_100`, ranking or experiment "
        "table informed any number below. `production_v1` is frozen and was "
        "only read.",
        "",
        "## Headline denominators",
        "",
        "| scope | source hypotheses | production-successful | descriptor-covered |",
        "| --- | ---: | ---: | ---: |",
        f"| bulk | {totals['bulk']['n_source_hypotheses']} | "
        f"{totals['bulk']['n_production_success']} | "
        f"{totals['bulk']['n_descriptor_covered']} |",
        f"| surface/interface | {totals['surface']['n_source_hypotheses']} | "
        f"{totals['surface']['n_production_success']} | "
        f"{totals['surface']['n_descriptor_covered']} |",
        "",
        "These three columns are three different things and are never interchangeable.",
        "",
        "## Production branches",
        "",
        f"- planned nodes: {totals['nodes']['n_planned']}",
        f"- blocked: {totals['nodes']['n_blocked']} "
        "(scientifically impossible to materialize)",
        f"- not converged: {totals['nodes']['n_not_converged']} "
        "(ran, did not reach fmax)",
        f"- failed: {totals['nodes']['n_failed']} (execution raised)",
        f"- waiting: {totals['nodes']['n_waiting']} (blocked upstream)",
        f"- missing: {totals['nodes']['n_missing']} (no completion marker)",
        "",
        "## Reaction and NEB coverage",
        "",
        f"- dry Volmer pairs: {totals['volmer_pairs']['dry']['n_complete']} "
        f"complete of {totals['volmer_pairs']['dry']['n_pairs']}",
        f"- solvated Volmer pairs: "
        f"{totals['volmer_pairs']['solvated']['n_complete']} complete of "
        f"{totals['volmer_pairs']['solvated']['n_pairs']}",
        f"- NEB: {totals['neb']['n_total']} total, "
        f"{totals['neb']['n_converged']} converged, "
        f"{totals['neb']['n_not_converged']} not converged",
        f"- explicit-water precursors: "
        f"{totals['explicit_water']['n_production_success']} successful of "
        f"{totals['explicit_water']['n_source']}",
        "",
        "## Bulk coverage by family",
    ]
    lines += _strata_table(report, "bulk", "family")
    lines += ["", "## Bulk coverage by lattice"]
    lines += _strata_table(report, "bulk", "lattice")
    lines += ["", "## Bulk coverage by nominal x_Mo"]
    lines += _strata_table(report, "bulk", "nominal_x_Mo")
    lines += ["", "## Surface coverage by family"]
    lines += _strata_table(report, "surface", "family")
    lines += ["", "## Surface coverage by facet"]
    lines += _strata_table(report, "surface", "facet")
    lines += ["", "## Surface coverage by lattice / ordered phase"]
    lines += _strata_table(report, "surface", "lattice_or_phase")
    lines += ["", "## Surface coverage by nominal parent x_Mo"]
    lines += _strata_table(report, "surface", "nominal_x_Mo")
    lines += ["", "## Surface coverage by segregation / adsorbate subtype"]
    lines += _strata_table(report, "surface", "subtype")
    lines += ["", "## Surface coverage by adsorption site class"]
    lines += _strata_table(report, "surface", "site_class")
    lines += ["", "## Replicate coverage (surface)"]
    lines += _strata_table(report, "surface", "replicate_index")
    lines += [
        "",
        "## Composition x family (source counts)",
        "",
    ]
    lines += _render_matrix(report.matrices["surface_composition_by_family"]["source"])
    lines += [
        "",
        "## Composition x facet (source counts)",
        "",
    ]
    lines += _render_matrix(report.matrices["surface_composition_by_facet"]["source"])
    lines += [
        "",
        "Full per-hypothesis rows, per-branch reasons and the "
        "production-success layer of every matrix are in the CSV and JSON "
        "artifacts alongside this file.",
        "",
    ]
    return "\n".join(lines)


def _render_matrix(matrix: dict[str, dict[str, int]]) -> list[str]:
    columns = sorted({column for row in matrix.values() for column in row})
    if not columns:
        return ["_(empty)_"]
    lines = [
        "| x_Mo | " + " | ".join(columns) + " |",
        "| --- | " + " | ".join("---:" for _ in columns) + " |",
    ]
    for label in sorted(matrix):
        cells = [str(matrix[label].get(column, 0)) for column in columns]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines
