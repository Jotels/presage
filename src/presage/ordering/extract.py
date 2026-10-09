"""Extracting the FROZEN v3 descriptor contract from v3 results.

WHAT THIS READS. The predeclared contract (`descriptor_contract_v3.json`)
and its machine-readable `matching_policy`, the frozen WorkflowNodeSpecs,
`hypotheses.csv` (which records every ordering state's role, control,
environment, pair and packing index), `node_provenance.csv`, and the
successful NodeResults and produced structures on disk.

WHAT THIS NEVER READS. Any HER outcome, measured overpotential,
experimental ranking, descriptor association, evaluation artifact or
post-hoc result, and the recipe-bridge OUTCOME layer.
`presage.ordering.recipe_bridge` stays DECLARATIVE: this pass extracts the
atomistic mobility basis it is defined against and computes no bridge value
at all.

THREE RULES THE IMPLEMENTATION ENFORCES MECHANICALLY.

1. EVERY COMPUTABLE DECLARATION HAS AN IMPLEMENTATION. `validate_coverage`
   compares the 105 `availability == "computed"` names against the
   registry below and raises if any is unimplemented -- a declared
   descriptor that silently produces no rows is indistinguishable from one
   whose inputs were missing, and the two must never be confused.

2. THE MATCHING POLICY IS APPLIED, NOT DESCRIBED. Every environment
   conditioned comparison runs `_enforce` against
   `matching_policy[<descriptor>]` from the plan's own contract file, axis
   by axis, using the plan's recorded `ordering_state_role`,
   `control_hypothesis_key`, `environment`, `pair_index` and
   `packing_index` plus the produced structures themselves. An unmatched
   pair is a `refused` row, never an approximated value.

3. BARRIERS COME FROM THE CALCULATED PATH. A migration barrier is read off
   the NEB node's own recorded image energies -- max(E_path) - E_endpoint
   -- never from an endpoint energy difference and never from a fit.

No OMat energy is ever differenced against an OC25 energy. Area
normalization is exactly `(E_ordered - E_parent) / (2 * A)` with `A` the
in-plane cell area, for the two surfaces of the slab.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from pydantic import BaseModel, ConfigDict

from presage.campaign import store as campaign_store
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.status import NodeResult, read_node_result
from presage.ensemble.surface.layers import METAL_SPECIES
from presage.ordering import store

V3_EXTRACTION_SCHEMA_VERSION = 1
DESCRIPTORS_DIRNAME = "descriptors_v3"

BOLTZMANN_eV_per_K = 8.617333262e-5
LN_10 = math.log(10.0)

# WHICH ATOM TRANSFERS IS AN IDENTITY, NOT A MEASUREMENT.
#
# The reactive triad is appended LAST by both the dry-Volmer and the
# solvated-Volmer materializers, in the frozen construction order
# (reactive O, hydroxyl/non-transferring H, transferring H), and
# `presage.ordering.materialize.volmer_triad_diagnostics` records those
# atom indices at materialization time. This extractor READS that record.
#
# It never picks the transferring hydrogen by comparing relaxed O-H
# distances: relaxation is exactly the thing that is allowed to move these
# atoms, so letting it decide which one "is" H* would mean the descriptor
# silently changes meaning whenever a water rotates.
TRIAD_SIZE = 3
TRIAD_IDENTITY_RULE = (
    "recorded_at_materialization: reactive-triad atom indices come from the "
    "frozen joint construction order (reactive O, hydroxyl H, transferring "
    "H), never from a relaxed O-H distance"
)

_DISPERSION_MEASURES: tuple[str, ...] = ("std", "mad", "iqr")

# Ordering-state families that make up one parent's sampled landscape.
_SINGLE_SWAP_PURPOSE = "single_swap_landscape"
_DOUBLE_SWAP_FAMILY = "ordering_double_swap"


class V3ExtractionError(RuntimeError):
    """The extractor cannot be trusted to produce a faithful table."""


class Refused(Exception):
    """A matching or compatibility rule refused this value."""


class Unavailable(Exception):
    """The inputs for this value do not exist. Recorded, never invented."""


# --- Output schema ----------------------------------------------------------


class V3DescriptorRow(BaseModel):
    """One extracted -- or deliberately unextracted -- v3 descriptor value."""

    model_config = ConfigDict(extra="forbid")

    descriptor_name: str
    contract_descriptor_name: str
    descriptor_group: str
    family: str
    scope: str
    hypothesis_key: str
    status: str  # computed | unavailable | refused
    value: float | None = None
    units: str
    safety_class: str
    task: str | None = None
    stage: str = "F"
    temperature_K: float | None = None
    layer_index: int | None = None
    component: str | None = None
    swap_class: str | None = None
    environment: str | None = None
    reaction_pair_id: str | None = None
    reaction_role: str | None = None
    volmer_pair_index: int | None = None
    water_packing_index: int | None = None
    distortion_mode: str | None = None
    facet_label: str | None = None
    lattice: str | None = None
    nominal_x_Mo: float | None = None
    n_states: int | None = None
    reference_hypothesis_key: str | None = None
    source_node_ids_json: str = "[]"
    source_calculation_ids_json: str = "[]"
    matching_policy_json: str | None = None
    reason: str | None = None
    extra_json: str | None = None


class V3ExtractionIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_code: str
    severity: str
    message: str
    descriptor_name: str | None = None
    hypothesis_key: str | None = None


# --- Plan + results index ---------------------------------------------------


_UNLOADED_RESULT = object()


class Rec:
    """One frozen plan node joined lazily with whatever result exists on disk.

    Large v4 plans contain >100k nodes. Descriptor groups only touch a subset
    of them, so eagerly opening every `node_result.json` at index
    construction turns a CPU-only reduction into a filesystem crawl. Results
    are therefore loaded on first access and cached for the lifetime of the
    extraction pass.

    The optional positional `result` argument is kept for tests and callers
    that deliberately construct a record around an already-loaded result.
    """

    def __init__(
        self,
        node: WorkflowNodeSpec,
        result: NodeResult | None | object = _UNLOADED_RESULT,
        *,
        results_root: Path | None = None,
    ) -> None:
        self.node = node
        self._result = result
        self._results_root = results_root

    @property
    def result(self) -> NodeResult | None:
        if self._result is _UNLOADED_RESULT:
            if self._results_root is None:
                self._result = None
            else:
                self._result = read_node_result(self._results_root, self.node.node_id)
        return self._result  # type: ignore[return-value]

    @property
    def ok(self) -> bool:
        return self.result is not None and self.result.state == "success"

    @property
    def energy(self) -> float | None:
        return self.result.energy_eV if self.result is not None else None

    @property
    def calculation_id(self) -> str | None:
        return self.result.resolved_calculation_id if self.result else None

    @property
    def diagnostics(self) -> dict[str, Any]:
        if self.result is None or not self.result.diagnostics_json:
            return {}
        payload: dict[str, Any] = json.loads(self.result.diagnostics_json)
        return payload


@dataclass
class Hypothesis:
    """One row of the frozen `hypotheses.csv`, typed for lookup."""

    key: str
    tier: str | None
    purpose: str | None
    family: str | None
    parent_key: str | None
    facet_label: str | None
    lattice: str | None
    x_Mo: float | None
    layout: int | None
    swap_class: str | None
    swap_kind: str | None
    representative_index: int | None
    grammar: str | None
    ordering_state_role: str | None
    control_hypothesis_key: str | None
    environment: str | None
    pair_index: int | None
    packing_index: int | None
    mechanism: str | None
    migrating_species: str | None
    distortion_mode: str | None
    structural: dict[str, Any] = field(default_factory=dict)


def _opt_str(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value)
    return None if text in ("", "nan") else text


def _opt_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def _opt_int(value: Any) -> int | None:
    number = _opt_float(value)
    return None if number is None else int(number)


class V3Index:
    """The frozen plan, the recorded hypotheses, and the results on disk."""

    def __init__(self, *, plan_root: Path, results_root: Path) -> None:
        self.plan_root = plan_root
        self.results_root = results_root
        self.nodes: list[WorkflowNodeSpec] = campaign_store.read_nodes(plan_root)
        self.by_id: dict[str, Rec] = {
            node.node_id: Rec(node, results_root=results_root) for node in self.nodes
        }
        self.by_key: dict[str, Rec] = {
            rec.node.hypothesis_key: rec for rec in self.by_id.values()
        }
        self.contract: dict[str, Any] = json.loads(
            (plan_root / store.CONTRACT_JSON).read_text()
        )
        self.matching_policy: dict[str, dict[str, bool]] = {
            str(name): {str(k): bool(v) for k, v in axes.items()}
            for name, axes in (self.contract.get("matching_policy") or {}).items()
        }
        self.temperatures_K: list[float] = [
            float(t)
            for t in (self.contract.get("thermal_accessibility") or {}).get(
                "temperatures_K", []
            )
        ]
        self.hypotheses: dict[str, Hypothesis] = _read_hypotheses(plan_root)
        self._atoms: dict[str, Atoms | None] = {}
        self._members: dict[str, dict[str, str]] = {}
        self._children: dict[str, list[str]] = defaultdict(list)
        for hypothesis in self.hypotheses.values():
            if hypothesis.parent_key:
                self._children[hypothesis.parent_key].append(hypothesis.key)

    # -- node access --------------------------------------------------------

    def relax(self, key: str) -> Rec | None:
        return self.by_key.get(f"{key}/relax")

    def single_point(self, key: str) -> Rec | None:
        return self.by_key.get(f"{key}/single_point") or self.by_key.get(
            f"{key}/initial_sp"
        )

    def materialize(self, key: str) -> Rec | None:
        return self.by_key.get(f"{key}/materialize")

    def neb(self, key: str) -> Rec | None:
        return self.by_key.get(f"{key}/neb")

    def children(self, key: str) -> list[str]:
        return sorted(self._children.get(key, []))

    def members(self, group_key: str) -> dict[str, str]:
        """`role -> member hypothesis key` for a jointly materialized group.

        Read from the group's own frozen materialization recipe, so a
        Volmer pair or a solvent packing is never resolved positionally.
        """
        if group_key in self._members:
            return self._members[group_key]
        rec = self.materialize(group_key)
        mapping: dict[str, str] = {}
        recipe = rec.node.materialization_recipe if rec is not None else None
        for member in (recipe or {}).get("members", []) or []:
            role = str(member.get("role") or member.get("solvent_state") or "")
            if role:
                mapping[role] = str(member["hypothesis_key"])
        self._members[group_key] = mapping
        return mapping

    # -- structure access ---------------------------------------------------

    def atoms(self, rec: Rec | None) -> Atoms | None:
        """The production structure this node produced, if any."""
        if rec is None or rec.result is None or not rec.result.produced_structure_ids:
            return None
        node_id = rec.node.node_id
        if node_id not in self._atoms:
            from presage.campaign.runner import read_produced_structure

            try:
                self._atoms[node_id] = read_produced_structure(
                    self.results_root, node_id, rec.result.produced_structure_ids[0]
                )
            except (OSError, ValueError):  # pragma: no cover - defensive
                self._atoms[node_id] = None
        return self._atoms[node_id]

    def relaxed_atoms(self, key: str) -> Atoms | None:
        rec = self.relax(key)
        return self.atoms(rec) if rec is not None and rec.ok else None

    def energy_of(self, key: str) -> tuple[float, Rec]:
        rec = self.relax(key)
        if rec is None:
            raise Unavailable(f"{key!r} has no relaxation node in the frozen plan")
        if not rec.ok or rec.energy is None:
            state = rec.result.state if rec.result else "no result"
            raise Unavailable(f"the relaxation of {key!r} did not succeed ({state})")
        return float(rec.energy), rec

    def single_point_energy_of(self, key: str) -> tuple[float, Rec]:
        rec = self.single_point(key)
        if rec is None:
            raise Unavailable(f"{key!r} has no single-point node in the frozen plan")
        if not rec.ok or rec.energy is None:
            state = rec.result.state if rec.result else "no result"
            raise Unavailable(f"the single point of {key!r} did not succeed ({state})")
        return float(rec.energy), rec


def _read_hypotheses(plan_root: Path) -> dict[str, Hypothesis]:
    frame = pd.read_csv(plan_root / store.HYPOTHESES_CSV)
    out: dict[str, Hypothesis] = {}
    for row in frame.to_dict("records"):
        structural_raw = _opt_str(row.get("structural_json"))
        out[str(row["hypothesis_key"])] = Hypothesis(
            key=str(row["hypothesis_key"]),
            tier=_opt_str(row.get("tier")),
            purpose=_opt_str(row.get("purpose")),
            family=_opt_str(row.get("family")),
            parent_key=_opt_str(row.get("parent_key")),
            facet_label=_opt_str(row.get("facet_label")),
            lattice=_opt_str(row.get("lattice")),
            x_Mo=_opt_float(row.get("x_Mo")),
            layout=_opt_int(row.get("layout")),
            swap_class=_opt_str(row.get("swap_class")),
            swap_kind=_opt_str(row.get("swap_kind")),
            representative_index=_opt_int(row.get("representative_index")),
            grammar=_opt_str(row.get("grammar")),
            ordering_state_role=_opt_str(row.get("ordering_state_role")),
            control_hypothesis_key=_opt_str(row.get("control_hypothesis_key")),
            environment=_opt_str(row.get("environment")),
            pair_index=_opt_int(row.get("pair_index")),
            packing_index=_opt_int(row.get("packing_index")),
            mechanism=_opt_str(row.get("mechanism")),
            migrating_species=_opt_str(row.get("migrating_species")),
            distortion_mode=_opt_str(row.get("distortion_mode")),
            structural=json.loads(structural_raw) if structural_raw else {},
        )
    return out


# --- Geometry helpers -------------------------------------------------------


def in_plane_area_A2(atoms: Atoms) -> float:
    """|a x b| -- the area of ONE surface of the slab."""
    cell = np.asarray(atoms.get_cell().array, dtype=float)
    return float(np.linalg.norm(np.cross(cell[0], cell[1])))


def metal_index_list(atoms: Atoms) -> list[int]:
    return [i for i, s in enumerate(atoms.get_chemical_symbols()) if s in METAL_SPECIES]


def adsorbate_counts(atoms: Atoms) -> dict[str, int]:
    counts: Counter[str] = Counter(
        s for s in atoms.get_chemical_symbols() if s not in METAL_SPECIES
    )
    return dict(sorted(counts.items()))


def nearest_metal_metal_A(atoms: Atoms) -> float:
    from presage.ordering.geometry import nearest_metal_distance

    return float(nearest_metal_distance(atoms))


def min_distance_to(atoms: Atoms, origin: int, targets: Sequence[int]) -> float | None:
    from presage.ordering.geometry import minimum_image_distance

    if not targets:
        return None
    cell = np.asarray(atoms.get_cell().array, dtype=float)
    positions = atoms.get_positions()
    return min(
        minimum_image_distance(cell, positions[origin], positions[t]) for t in targets
    )


@dataclass(frozen=True)
class Triad:
    """The reacting atoms of one Volmer state, by RECORDED ATOM IDENTITY."""

    oxygen: int
    hydroxyl_hydrogen: int
    transferring_hydrogen: int
    oh_distance_A: float
    source: str

    @property
    def hydrogens(self) -> tuple[int, int]:
        return (self.hydroxyl_hydrogen, self.transferring_hydrogen)


def reactive_triad(
    atoms: Atoms,
    recorded: dict[str, int] | None = None,
    *,
    member_role: str | None = None,
) -> Triad:
    """The triad of one Volmer member.

    `recorded` is the role -> atom index map the MATERIALIZER wrote, which
    is authoritative. Without it the same frozen construction order is
    re-applied (last three atoms, O then hydroxyl H then transferring H)
    and verified against the species actually present. Either way the
    answer is fixed by construction, so a relaxation that swings the water
    around cannot change which hydrogen is deemed to transfer.

    `member_role` gates BOTH paths. Only a reaction endpoint has a triad;
    a `solvated_clean` state ends in an ordinary spectator water whose
    atoms are also (O, H, H), and the construction-order fallback would
    happily report that bystander as a reactive oxygen and a transferring
    hydrogen. Supplying the role refuses that outright rather than letting
    the species check wave it through.
    """
    from presage.ordering.geometry import minimum_image_distance
    from presage.ordering.materialize import REACTIVE_VOLMER_ROLES

    if member_role is not None and member_role not in REACTIVE_VOLMER_ROLES:
        raise Unavailable(
            f"role {member_role!r} is not a Volmer reaction endpoint "
            f"({sorted(REACTIVE_VOLMER_ROLES)}), so this state carries no "
            "reactive triad; its trailing (O, H, H) atoms, if any, are "
            "spectator water and are never read as a reaction coordinate"
        )

    if recorded:
        missing = {
            "reactive_oxygen",
            "hydroxyl_hydrogen",
            "transferring_hydrogen",
        } - set(recorded)
        if missing:
            raise Unavailable(
                f"the recorded reactive triad is missing {sorted(missing)}"
            )
        oxygen = int(recorded["reactive_oxygen"])
        hydroxyl = int(recorded["hydroxyl_hydrogen"])
        transferring = int(recorded["transferring_hydrogen"])
        source = "materialization_diagnostics"
    else:
        if len(atoms) < TRIAD_SIZE:
            raise Unavailable("structure is too small to carry a reactive triad")
        base = len(atoms) - TRIAD_SIZE
        oxygen, hydroxyl, transferring = base, base + 1, base + 2
        source = "frozen_construction_order"

    symbols = atoms.get_chemical_symbols()
    for index, expected, role in (
        (oxygen, "O", "reactive oxygen"),
        (hydroxyl, "H", "hydroxyl hydrogen"),
        (transferring, "H", "transferring hydrogen"),
    ):
        if not 0 <= index < len(atoms):
            raise Unavailable(
                f"the {role} index {index} is outside this structure "
                f"({len(atoms)} atoms)"
            )
        if symbols[index] != expected:
            raise Unavailable(
                f"the {role} of this state is {symbols[index]}, not {expected}; "
                "this structure does not carry the frozen Volmer reactive triad "
                "and no triad is inferred from geometry"
            )
    cell = np.asarray(atoms.get_cell().array, dtype=float)
    positions = atoms.get_positions()
    return Triad(
        oxygen=oxygen,
        hydroxyl_hydrogen=hydroxyl,
        transferring_hydrogen=transferring,
        oh_distance_A=minimum_image_distance(
            cell, positions[oxygen], positions[transferring]
        ),
        source=source,
    )


def top_layer_z_stats(atoms: Atoms, top_indices: Sequence[int]) -> tuple[float, float]:
    z = np.asarray([atoms.get_positions()[i][2] for i in top_indices], dtype=float)
    return float(np.std(z)), float(np.max(z) - np.min(z))


# --- Statistics -------------------------------------------------------------


def _mad(values: np.ndarray) -> float:
    median = float(np.median(values))
    return float(np.median(np.abs(values - median)))


def _iqr(values: np.ndarray) -> float:
    return float(np.quantile(values, 0.75) - np.quantile(values, 0.25))


DISTRIBUTION_STATS: dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda v: float(np.mean(v)),
    "median": lambda v: float(np.median(v)),
    "std": lambda v: float(np.std(v)),
    "mad": _mad,
    "iqr": _iqr,
    "q10": lambda v: float(np.quantile(v, 0.10)),
    "q25": lambda v: float(np.quantile(v, 0.25)),
    "q75": lambda v: float(np.quantile(v, 0.75)),
    "q90": lambda v: float(np.quantile(v, 0.90)),
    "min": lambda v: float(np.min(v)),
    "max": lambda v: float(np.max(v)),
    "range": lambda v: float(np.max(v) - np.min(v)),
}


def boltzmann_weights(energies: Sequence[float], temperature_K: float) -> np.ndarray:
    """p_i(T) over the SAMPLED states only. Never an equilibrium probability."""
    values = np.asarray(energies, dtype=float)
    shifted = -(values - float(np.min(values))) / (
        BOLTZMANN_eV_per_K * float(temperature_K)
    )
    weights = np.exp(shifted)
    return weights / float(np.sum(weights))


def effective_state_count(weights: np.ndarray) -> float:
    positive = weights[weights > 0.0]
    return float(np.exp(-np.sum(positive * np.log(positive))))


# --- Emitting ---------------------------------------------------------------


@dataclass
class MatchContext:
    """Everything one side of a matched comparison is identified by."""

    key: str
    atoms: Atoms | None
    task: str | None
    ordering_state_role: str | None = None
    control_hypothesis_key: str | None = None
    environment: str | None = None
    reaction_role: str | None = None
    volmer_pair_index: int | None = None
    water_packing_index: int | None = None


class Emitter:
    """Every row, computed or deliberately not, in one place."""

    def __init__(self, index: V3Index) -> None:
        self.index = index
        self.rows: list[V3DescriptorRow] = []
        self.issues: list[V3ExtractionIssue] = []
        self.definitions: dict[str, dict[str, Any]] = {
            str(d["name"]): d for d in index.contract["descriptors"]
        }

    def definition(self, name: str) -> dict[str, Any]:
        try:
            return self.definitions[name]
        except KeyError as exc:  # pragma: no cover - coverage check precedes
            raise V3ExtractionError(
                f"{name!r} is not declared in the frozen v3 descriptor contract"
            ) from exc

    def family_of(self, name: str) -> str:
        notes = str(self.definition(name).get("notes", ""))
        return notes.split("]")[0].lstrip("[") if notes.startswith("[") else "unknown"

    def emit(
        self,
        contract_name: str,
        *,
        group: str,
        key: str,
        scope: str,
        status: str = "computed",
        value: float | None = None,
        descriptor_name: str | None = None,
        sources: Sequence[Rec] = (),
        reference_key: str | None = None,
        reason: str | None = None,
        extra: dict[str, Any] | None = None,
        **columns: Any,
    ) -> None:
        definition = self.definition(contract_name)
        hypothesis = self.index.hypotheses.get(key)
        policy = self.index.matching_policy.get(contract_name)
        self.rows.append(
            V3DescriptorRow(
                descriptor_name=descriptor_name or contract_name,
                contract_descriptor_name=contract_name,
                descriptor_group=group,
                family=self.family_of(contract_name),
                scope=scope,
                hypothesis_key=key,
                status=status,
                value=None if value is None else float(value),
                units=str(definition["units"]),
                safety_class=str(definition["safety_class"]),
                facet_label=columns.pop(
                    "facet_label", hypothesis.facet_label if hypothesis else None
                ),
                lattice=columns.pop(
                    "lattice", hypothesis.lattice if hypothesis else None
                ),
                nominal_x_Mo=columns.pop(
                    "nominal_x_Mo", hypothesis.x_Mo if hypothesis else None
                ),
                reference_hypothesis_key=reference_key,
                source_node_ids_json=json.dumps(
                    sorted({r.node.node_id for r in sources})
                ),
                source_calculation_ids_json=json.dumps(
                    sorted({r.calculation_id for r in sources if r.calculation_id})
                ),
                matching_policy_json=(
                    json.dumps(policy, sort_keys=True) if policy else None
                ),
                reason=reason,
                extra_json=json.dumps(extra, sort_keys=True) if extra else None,
                **columns,
            )
        )

    def attempt(
        self,
        contract_name: str,
        *,
        group: str,
        key: str,
        scope: str,
        compute: Callable[[], dict[str, Any] | None],
        descriptor_name: str | None = None,
        **columns: Any,
    ) -> None:
        """Run one computation; a refusal or a gap is a first-class row."""
        try:
            payload = compute()
        except Refused as exc:
            self.emit(
                contract_name,
                group=group,
                key=key,
                scope=scope,
                status="refused",
                descriptor_name=descriptor_name,
                reason=str(exc),
                **columns,
            )
            return
        except Unavailable as exc:
            self.emit(
                contract_name,
                group=group,
                key=key,
                scope=scope,
                status="unavailable",
                descriptor_name=descriptor_name,
                reason=str(exc),
                **columns,
            )
            return
        if payload is None:
            return
        merged = {**columns, **payload}
        self.emit(
            contract_name,
            group=group,
            key=key,
            scope=scope,
            descriptor_name=descriptor_name,
            **merged,
        )

    # -- the matching policy, applied ---------------------------------------

    def enforce(
        self, contract_name: str, left: MatchContext, right: MatchContext
    ) -> None:
        """Check every axis `matching_policy[<name>]` marks required.

        The policy lives in the plan's own frozen contract file, so this is
        the declaration being enforced rather than a second, hand-written
        copy of it.

        A descriptor with no `matching_policy` entry is not unconstrained:
        it falls back to exactly what its own DECLARATION says, via
        `requires_same_composition` and `requires_same_cell`. Defaulting to
        "same cell" instead would refuse the one comparison that is defined
        BETWEEN cells -- a distorted cell against its crystalline reference
        -- which is the whole content of the OMat metastability family.
        """
        axes = self.index.matching_policy.get(contract_name)
        if axes is None:
            definition = self.definition(contract_name)
            axes = {
                "composition": bool(definition.get("requires_same_composition")),
                "cell": bool(definition.get("requires_same_cell")),
                "uma_task": True,
            }
        problems: list[str] = []
        for axis, required in sorted(axes.items()):
            if not required:
                continue
            problem = _axis_problem(axis, left, right)
            if problem:
                problems.append(problem)
        if problems:
            raise Refused(
                f"matching policy for {contract_name} refuses "
                f"{left.key!r} vs {right.key!r}: " + "; ".join(problems)
            )


def _axis_problem(axis: str, left: MatchContext, right: MatchContext) -> str | None:
    if axis == "composition":
        if left.atoms is None or right.atoms is None:
            return "a structure is missing, so composition cannot be verified"
        if sorted(left.atoms.get_chemical_symbols()) != sorted(
            right.atoms.get_chemical_symbols()
        ):
            return "compositions differ"
        return None
    if axis == "cell":
        if left.atoms is None or right.atoms is None:
            return "a structure is missing, so the cell cannot be verified"
        if not np.allclose(
            np.asarray(left.atoms.get_cell().array, dtype=float),
            np.asarray(right.atoms.get_cell().array, dtype=float),
            atol=1e-4,
        ):
            return "cells differ"
        return None
    if axis == "uma_task":
        if left.task != right.task:
            return f"UMA tasks differ ({left.task} vs {right.task})"
        return None
    if axis == "ordering_state_control_relationship":
        if left.control_hypothesis_key != right.key:
            return (
                f"{left.key!r} records its control as "
                f"{left.control_hypothesis_key!r}, not {right.key!r}"
            )
        if right.ordering_state_role not in (None, "parent"):
            return (
                f"the control {right.key!r} is itself an ordering state "
                f"(role {right.ordering_state_role!r}), not a parent control"
            )
        return None
    if axis == "environmental_stoichiometry":
        if left.atoms is None or right.atoms is None:
            return "a structure is missing, so the environment cannot be verified"
        if adsorbate_counts(left.atoms) != adsorbate_counts(right.atoms):
            return (
                f"environmental stoichiometry differs "
                f"({adsorbate_counts(left.atoms)} vs {adsorbate_counts(right.atoms)})"
            )
        return None
    if axis == "oxygen_coverage_realization":
        if left.environment != right.environment:
            return (
                f"oxygen coverage realizations differ "
                f"({left.environment} vs {right.environment})"
            )
        return None
    if axis == "reaction_role":
        if left.reaction_role != right.reaction_role:
            return (
                f"reaction roles differ ({left.reaction_role} vs {right.reaction_role})"
            )
        return None
    if axis == "volmer_pair_index":
        if left.volmer_pair_index != right.volmer_pair_index:
            return (
                f"Volmer pair indices differ ({left.volmer_pair_index} vs "
                f"{right.volmer_pair_index})"
            )
        return None
    if axis == "water_packing_index":
        if left.water_packing_index != right.water_packing_index:
            return (
                f"water packing indices differ ({left.water_packing_index} vs "
                f"{right.water_packing_index})"
            )
        return None
    raise V3ExtractionError(  # pragma: no cover - contract is closed
        f"the frozen matching policy names an axis this extractor cannot "
        f"enforce: {axis!r}"
    )


# --- Shared scientific structure --------------------------------------------


@dataclass
class ParentLayers:
    """Crystallographic layers of one root slab, in parent atom indexing.

    Resolved ON THE PRISTINE ROOT MATERIALIZATION, where the layers are
    still exact, exactly as `presage.campaign.layer_lineage` does it.
    Re-detecting layers on an already-relaxed, rumpled slab is the defect
    that corrupted part of production_v2 and is not repeated here. Every
    state of this parent shares the parent's atom indexing -- a swap
    changes two symbols, an adsorbate appends -- so one resolution serves
    the whole landscape.
    """

    layers: list[list[int]]
    fixed: frozenset[int]
    n_metals: int

    @property
    def top(self) -> list[int]:
        return self.layers[-1]

    def applies_to(self, atoms: Atoms) -> bool:
        """Do these indices still name the same atoms in this state?

        A swap changes two symbols and an adsorbate appends, so both keep
        the root slab's metal indexing. A VACANCY or a migration endpoint
        deletes a metal, and every later index shifts by one: the root's
        layer membership simply does not describe that structure, and
        reusing it would silently report a different atom's height. Those
        states get an `unavailable` row instead.
        """
        metals = metal_index_list(atoms)
        return len(metals) == self.n_metals and metals[: self.n_metals] == list(
            range(self.n_metals)
        )

    @property
    def mobile(self) -> list[tuple[int, list[int]]]:
        """(layer index counted from the surface, indices), mobile only."""
        out: list[tuple[int, list[int]]] = []
        for depth, layer in enumerate(reversed(self.layers)):
            if any(i not in self.fixed for i in layer):
                out.append((depth, list(layer)))
        return out


@dataclass
class Entry:
    """One relaxed ordering state of a landscape, with its energy."""

    hypothesis: Hypothesis
    energy_key: str
    energy: float
    rec: Rec
    atoms: Atoms

    @property
    def key(self) -> str:
        return self.hypothesis.key


@dataclass
class Landscape:
    """One parent's sampled ordering landscape in one environment."""

    parent: Hypothesis
    environment: str | None
    control: Entry
    states: list[Entry]
    skipped: list[str] = field(default_factory=list)

    @property
    def sampled(self) -> list[Entry]:
        """The parent control plus its planned states.

        The control is a planned, relaxed state of this parent's landscape;
        omitting it would make every thermal proxy an average over swaps
        only, which is not the sample the contract describes.
        """
        return [self.control, *self.states]

    def dE(self, entry: Entry) -> float:
        return entry.energy - self.control.energy

    @property
    def deltas(self) -> np.ndarray:
        return np.asarray([self.dE(e) for e in self.states], dtype=float)

    @property
    def sources(self) -> list[Rec]:
        return [self.control.rec, *(e.rec for e in self.states)]


class Extractor:
    """One extraction pass over one plan + one results tree."""

    def __init__(
        self,
        *,
        index: V3Index,
        emitter: Emitter,
        surface_config: Any,
        coordination_cutoff_factor: float,
    ) -> None:
        self.index = index
        self.out = emitter
        self.surface_config = surface_config
        self.cutoff_factor = float(coordination_cutoff_factor)
        self._layers: dict[str, ParentLayers | None] = {}
        # Several environment descriptors query the same operational active
        # site for one relaxed state.  Computing it repeatedly is expensive:
        # it includes an O(N_metal^2) nearest-metal-spacing search.  Cache the
        # resolved coordinating metals (or the scientific unavailability)
        # once per state for this extraction pass.
        self._active_sites: dict[str, list[int] | Unavailable] = {}

    # -- parents and states --------------------------------------------------

    def root_parents(self) -> list[Hypothesis]:
        return sorted(
            (
                h
                for h in self.index.hypotheses.values()
                if h.family in ("clean_slab", "stepped_surface") and not h.parent_key
            ),
            key=lambda h: h.key,
        )

    def swap_states(self, parent_key: str) -> list[Hypothesis]:
        return [
            self.index.hypotheses[k]
            for k in self.index.children(parent_key)
            if self.index.hypotheses[k].purpose == _SINGLE_SWAP_PURPOSE
        ]

    def double_states(self, parent_key: str) -> list[Hypothesis]:
        return [
            self.index.hypotheses[k]
            for k in self.index.children(parent_key)
            if self.index.hypotheses[k].family == _DOUBLE_SWAP_FAMILY
        ]

    def parent_layers(self, parent_key: str) -> ParentLayers:
        if parent_key in self._layers:
            resolved = self._layers[parent_key]
            if resolved is None:
                raise Unavailable(
                    f"the crystallographic layers of {parent_key!r} could not be "
                    "resolved on its pristine root slab"
                )
            return resolved
        self._layers[parent_key] = None
        if self.surface_config is None:
            raise Unavailable(
                "layer-resolved descriptors need the inherited PR4 surface "
                "ensemble config; none was supplied to the extractor"
            )
        from presage.ensemble.surface.disordered import resolve_layers
        from presage.ensemble.surface.layers import (
            LayerDetectionError,
            fixed_indices_of,
        )

        materialize = self.index.materialize(parent_key)
        if materialize is None or not materialize.ok:
            raise Unavailable(
                f"the root materialization of {parent_key!r} has no successful "
                "result, so its as-built layers cannot be resolved"
            )
        recipe = materialize.node.materialization_recipe or {}
        size = recipe.get("size")
        if not (isinstance(size, list) and len(size) == 3):
            raise Unavailable(
                f"the root recipe of {parent_key!r} declares no explicit "
                "crystallographic layer count (no_explicit_root_layer_count); "
                "layer-resolved descriptors are left undefined rather than "
                "re-detected on a relaxed slab"
            )
        pristine = self.index.atoms(materialize)
        relaxed = self.index.relaxed_atoms(parent_key)
        if pristine is None or relaxed is None:
            raise Unavailable(
                f"{parent_key!r} has no pristine/relaxed structure pair on disk"
            )
        if list(pristine.get_atomic_numbers()) != list(relaxed.get_atomic_numbers()):
            raise Unavailable(
                f"the relaxation of {parent_key!r} does not correspond to its own "
                "pristine root slab index for index; refusing to carry layers"
            )
        try:
            layers = [
                list(layer)
                for layer in resolve_layers(
                    pristine, self.surface_config, n_expected=int(size[2])
                )
            ]
        except LayerDetectionError as exc:
            raise Unavailable(
                f"the pristine root slab of {parent_key!r} does not resolve into "
                f"its declared {size[2]} layers: {exc}"
            ) from exc
        try:
            fixed = frozenset(fixed_indices_of(relaxed))
        except Exception as exc:  # noqa: BLE001 - reported as unavailable
            raise Unavailable(
                f"{parent_key!r} has an unusable constraint: {exc}"
            ) from exc
        resolved = ParentLayers(
            layers=layers, fixed=fixed, n_metals=len(metal_index_list(pristine))
        )
        self._layers[parent_key] = resolved
        return resolved

    # -- landscapes ----------------------------------------------------------

    def _entry(self, hypothesis: Hypothesis, energy_key: str | None = None) -> Entry:
        key = energy_key or hypothesis.key
        energy, rec = self.index.energy_of(key)
        atoms = self.index.atoms(rec)
        if atoms is None:
            raise Unavailable(f"{key!r} succeeded but produced no structure")
        return Entry(
            hypothesis=hypothesis, energy_key=key, energy=energy, rec=rec, atoms=atoms
        )

    def clean_landscape(self, parent: Hypothesis) -> Landscape:
        control = self._entry(parent)
        states: list[Entry] = []
        skipped: list[str] = []
        for state in sorted(self.swap_states(parent.key), key=lambda h: h.key):
            try:
                entry = self._entry(state)
            except Unavailable as exc:
                skipped.append(f"{state.key}: {exc}")
                continue
            problem = _axis_problem(
                "composition",
                MatchContext(state.key, entry.atoms, entry.rec.node.task_name),
                MatchContext(parent.key, control.atoms, control.rec.node.task_name),
            ) or _axis_problem(
                "cell",
                MatchContext(state.key, entry.atoms, entry.rec.node.task_name),
                MatchContext(parent.key, control.atoms, control.rec.node.task_name),
            )
            if problem:
                skipped.append(f"{state.key}: {problem}")
                continue
            states.append(entry)
        if not states:
            raise Unavailable(
                f"no planned ordering state of {parent.key!r} has a usable relaxed "
                "energy" + (f" ({len(skipped)} skipped)" if skipped else "")
            )
        return Landscape(
            parent=parent,
            environment=None,
            control=control,
            states=states,
            skipped=skipped,
        )

    def environment_energy_key(self, hypothesis: Hypothesis) -> str:
        """Where one environment state's relaxed energy actually lives.

        An oxygen-covered state IS the relaxed node. A water packing is a
        GROUP whose members are separate hypotheses; its ordering energy is
        the `solvated_clean` member, resolved from the group's own frozen
        materialization recipe rather than positionally.
        """
        if hypothesis.family == "oxygen_covered":
            return hypothesis.key
        if hypothesis.family == "explicit_water_precursor":
            members = self.index.members(hypothesis.key)
            member = members.get("solvated_clean")
            if member is None:
                raise Unavailable(
                    f"the water packing {hypothesis.key!r} declares no "
                    "`solvated_clean` member to carry its ordering energy"
                )
            return member
        raise Unavailable(
            f"{hypothesis.key!r} (family {hypothesis.family!r}) is not an "
            "environment-conditioned ordering state"
        )

    def environments_of(self, parent_key: str) -> list[str]:
        found = {
            self.index.hypotheses[k].environment
            for k in self.index.children(parent_key)
            if self.index.hypotheses[k].environment
        }
        return sorted(e for e in found if e)

    def environment_child(self, state_key: str, environment: str) -> Hypothesis | None:
        for child_key in self.index.children(state_key):
            child = self.index.hypotheses[child_key]
            if child.environment == environment and child.family in (
                "oxygen_covered",
                "explicit_water_precursor",
            ):
                return child
        return None

    def environment_landscape(self, parent: Hypothesis, environment: str) -> Landscape:
        parent_env = self.environment_child(parent.key, environment)
        if parent_env is None:
            raise Unavailable(
                f"{parent.key!r} has no {environment!r} control state, so an "
                "environment-conditioned ordering energy has no reference"
            )
        control = self._entry(parent_env, self.environment_energy_key(parent_env))
        states: list[Entry] = []
        skipped: list[str] = []
        for state in sorted(self.swap_states(parent.key), key=lambda h: h.key):
            child = self.environment_child(state.key, environment)
            if child is None:
                continue
            try:
                entry = self._entry(child, self.environment_energy_key(child))
            except Unavailable as exc:
                skipped.append(f"{child.key}: {exc}")
                continue
            states.append(entry)
        if not states:
            raise Unavailable(
                f"no {environment!r} ordering state of {parent.key!r} has a usable "
                "relaxed energy"
            )
        return Landscape(
            parent=parent,
            environment=environment,
            control=control,
            states=states,
            skipped=skipped,
        )

    def match_context(self, entry: Entry) -> MatchContext:
        h = entry.hypothesis
        return MatchContext(
            key=h.key,
            atoms=entry.atoms,
            task=entry.rec.node.task_name,
            ordering_state_role=h.ordering_state_role,
            control_hypothesis_key=h.control_hypothesis_key,
            environment=h.environment,
            reaction_role=None,
            volmer_pair_index=h.pair_index,
            water_packing_index=h.packing_index,
        )


# --- Descriptor group names, exactly as the frozen plan declares them -------

G_BULK = "bulk_initial_single_point+bulk_relax"
G_INTERFACE = "interface_relax"
G_ENV = "interface_relax+surface_derived_relax+surface_root_relax"
G_NEB = "neb"
G_ENDPOINT = "surface_derived_relax"
G_IMPOSED = "surface_derived_relax+surface_derived_single_point+surface_root_relax"
G_CLEAN = "surface_derived_relax+surface_root_relax"

_SWAP_CLASSES: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")
_VERTICAL_CLASSES = frozenset("ABCDEF")
_LATERAL_CLASSES = frozenset("GH")

# The nine scalar HER-geometry quantities the two delta descriptors are
# defined "per underlying quantity" over.
HER_GEOMETRY_COMPONENTS: tuple[str, ...] = (
    "v3_her_H_nearest_Ni_distance_A",
    "v3_her_H_nearest_Mo_distance_A",
    "v3_her_H_nearest_metal_distance_A",
    "v3_her_O_nearest_Ni_distance_A",
    "v3_her_O_nearest_Mo_distance_A",
    "v3_her_O_nearest_metal_distance_A",
    "v3_her_H_height_above_top_metal_plane_A",
    "v3_her_O_height_above_top_metal_plane_A",
    "v3_her_volmer_OH_distance_A",
)


def _aggregate_key(kind: str, *parts: Any) -> str:
    return "aggregate/" + "/".join([kind, *(str(p) for p in parts)])


class V3Extractors(Extractor):
    """The 105 computable declarations, implemented."""

    # =====================================================================
    # Group: clean ordering landscape (38)
    # =====================================================================

    def extract_clean_landscape(self) -> None:
        group = G_CLEAN
        by_composition: dict[tuple[str, float], list[Landscape]] = defaultdict(list)

        for parent in self.root_parents():
            columns = _parent_columns(parent)
            try:
                land = self.clean_landscape(parent)
            except Unavailable as exc:
                for name in _CLEAN_PARENT_SCOPE:
                    self.out.emit(
                        name,
                        group=group,
                        key=parent.key,
                        scope="parent",
                        status="unavailable",
                        reason=str(exc),
                        **columns,
                    )
                continue
            if parent.facet_label and parent.x_Mo is not None:
                by_composition[(parent.facet_label, parent.x_Mo)].append(land)
            self._emit_clean_per_state(land)
            self._emit_clean_statistics(land)
            self._emit_clean_area(land)
            self._emit_clean_thermal(land)
            self._emit_cooperativity(land)

        self._emit_layout_variance(by_composition)

    def _emit_clean_per_state(self, land: Landscape) -> None:
        group = G_CLEAN
        area = in_plane_area_A2(land.control.atoms)
        for entry in land.states:
            columns = _state_columns(entry.hypothesis)
            sources = [entry.rec, land.control.rec]
            self.out.emit(
                "v3_dE_relaxed_eV",
                group=group,
                key=entry.key,
                scope="state",
                value=land.dE(entry),
                sources=sources,
                reference_key=land.parent.key,
                task=entry.rec.node.task_name,
                **columns,
            )
            self.out.emit(
                "v3_dE_seg_clean_eV",
                group=group,
                key=entry.key,
                scope="state",
                value=land.dE(entry),
                sources=sources,
                reference_key=land.parent.key,
                task=entry.rec.node.task_name,
                **columns,
            )
            self.out.emit(
                "v3_dE_order_per_area_eV_per_A2",
                group=group,
                key=entry.key,
                scope="state",
                value=land.dE(entry) / (2.0 * area),
                sources=sources,
                reference_key=land.parent.key,
                task=entry.rec.node.task_name,
                extra={"in_plane_area_A2": area, "surfaces_per_slab": 2},
                **columns,
            )
        for entry in self.double_entries(land):
            columns = _state_columns(entry.hypothesis)
            self.out.emit(
                "v3_dE_seg_clean_eV",
                group=group,
                key=entry.key,
                scope="state",
                value=land.dE(entry),
                sources=[entry.rec, land.control.rec],
                reference_key=land.parent.key,
                task=entry.rec.node.task_name,
                **columns,
            )

    def _emit_clean_statistics(self, land: Landscape) -> None:
        group = G_CLEAN
        columns = _parent_columns(land.parent)
        deltas = land.deltas
        n = len(deltas)
        for stat, fn in DISTRIBUTION_STATS.items():
            self.out.emit(
                f"v3_ordering_dE_relaxed_{stat}_eV",
                group=group,
                key=land.parent.key,
                scope="parent",
                value=fn(deltas),
                sources=land.sources,
                n_states=n,
                **columns,
            )
        self.out.emit(
            "v3_ordering_favorable_fraction",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=float(np.sum(deltas < 0.0)) / n,
            sources=land.sources,
            n_states=n,
            **columns,
        )
        self.out.emit(
            "v3_ordering_unfavorable_fraction",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=float(np.sum(deltas > 0.0)) / n,
            sources=land.sources,
            n_states=n,
            **columns,
        )
        by_class: dict[str, list[Entry]] = defaultdict(list)
        for entry in land.states:
            if entry.hypothesis.swap_class:
                by_class[entry.hypothesis.swap_class].append(entry)
        for swap_class in _SWAP_CLASSES:
            members = by_class.get(swap_class, [])
            name = f"v3_class_{swap_class}_dE_relaxed_mean_eV"
            if not members:
                self.out.emit(
                    name,
                    group=group,
                    key=land.parent.key,
                    scope="parent",
                    status="unavailable",
                    reason=(
                        f"class {swap_class} is not constructible on this parent, "
                        "or none of its states has a usable relaxed energy"
                    ),
                    swap_class=swap_class,
                    **columns,
                )
                continue
            self.out.emit(
                name,
                group=group,
                key=land.parent.key,
                scope="parent",
                value=float(np.mean([land.dE(e) for e in members])),
                sources=[land.control.rec, *(e.rec for e in members)],
                swap_class=swap_class,
                n_states=len(members),
                **columns,
            )

        vertical = [
            land.dE(e)
            for e in land.states
            if (e.hypothesis.swap_class or "") in _VERTICAL_CLASSES
        ]
        lateral = [
            land.dE(e)
            for e in land.states
            if (e.hypothesis.swap_class or "") in _LATERAL_CLASSES
        ]
        std_vertical = float(np.std(vertical)) if vertical else None
        std_lateral = float(np.std(lateral)) if lateral else None
        for name, values, value in (
            ("v3_vertical_ordering_std_eV", vertical, std_vertical),
            ("v3_lateral_ordering_std_eV", lateral, std_lateral),
        ):
            if value is None:
                self.out.emit(
                    name,
                    group=group,
                    key=land.parent.key,
                    scope="parent",
                    status="unavailable",
                    reason="no state of the required swap classes has a relaxed energy",
                    **columns,
                )
            else:
                self.out.emit(
                    name,
                    group=group,
                    key=land.parent.key,
                    scope="parent",
                    value=value,
                    sources=land.sources,
                    n_states=len(values),
                    **columns,
                )
        if std_vertical is None or std_lateral is None or std_vertical == 0.0:
            self.out.emit(
                "v3_lateral_to_vertical_dispersion_ratio",
                group=group,
                key=land.parent.key,
                scope="parent",
                status="unavailable",
                reason=(
                    "the vertical dispersion is zero or undefined, so the ratio "
                    "is not defined; it is left undefined rather than clipped"
                ),
                **columns,
            )
        else:
            self.out.emit(
                "v3_lateral_to_vertical_dispersion_ratio",
                group=group,
                key=land.parent.key,
                scope="parent",
                value=std_lateral / std_vertical,
                sources=land.sources,
                **columns,
            )

    def _emit_clean_area(self, land: Landscape) -> None:
        group = G_CLEAN
        columns = _parent_columns(land.parent)
        area = in_plane_area_A2(land.control.atoms)
        per_area = land.deltas / (2.0 * area)
        self.out.emit(
            "v3_ordering_landscape_area_normalized_std_eV_per_A2",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=float(np.std(per_area)),
            sources=land.sources,
            n_states=len(per_area),
            extra={"in_plane_area_A2": area, "surfaces_per_slab": 2},
            **columns,
        )
        self.out.emit(
            "v3_ordering_landscape_area_normalized_range_eV_per_A2",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=float(np.max(per_area) - np.min(per_area)),
            sources=land.sources,
            n_states=len(per_area),
            extra={"in_plane_area_A2": area, "surfaces_per_slab": 2},
            **columns,
        )

    def _emit_clean_thermal(self, land: Landscape) -> None:
        group = G_CLEAN
        columns = _parent_columns(land.parent)
        sampled = land.sampled
        energies = [e.energy for e in sampled]
        for temperature in self.index.temperatures_K:
            weights = boltzmann_weights(energies, temperature)
            self.out.emit(
                "v3_sampled_N_eff_T",
                group=group,
                key=land.parent.key,
                scope="parent",
                value=effective_state_count(weights),
                sources=land.sources,
                temperature_K=temperature,
                n_states=len(sampled),
                **columns,
            )
            self.out.emit(
                "v3_sampled_ordering_energy_expectation_T_eV",
                group=group,
                key=land.parent.key,
                scope="parent",
                value=float(
                    np.sum(weights * (np.asarray(energies) - float(np.min(energies))))
                ),
                sources=land.sources,
                temperature_K=temperature,
                n_states=len(sampled),
                **columns,
            )

        def layer_fractions() -> tuple[ParentLayers, list[dict[int, float]]]:
            layers = self.parent_layers(land.parent.key)
            profiles: list[dict[int, float]] = []
            for entry in sampled:
                symbols = entry.atoms.get_chemical_symbols()
                profile: dict[int, float] = {}
                for depth, indices in layers.mobile:
                    metals = [i for i in indices if symbols[i] in METAL_SPECIES]
                    if not metals:  # pragma: no cover - defensive
                        continue
                    profile[depth] = sum(1 for i in metals if symbols[i] == "Mo") / len(
                        metals
                    )
                profiles.append(profile)
            return layers, profiles

        try:
            layers, profiles = layer_fractions()
        except Unavailable as exc:
            for temperature in self.index.temperatures_K:
                for name in (
                    "v3_sampled_top_layer_Mo_enrichment_T",
                    "v3_sampled_depth_profile_T",
                ):
                    self.out.emit(
                        name,
                        group=group,
                        key=land.parent.key,
                        scope="parent",
                        status="unavailable",
                        reason=str(exc),
                        temperature_K=temperature,
                        **columns,
                    )
            return

        depths = sorted({d for profile in profiles for d in profile})
        parent_profile = profiles[0]
        for temperature in self.index.temperatures_K:
            weights = boltzmann_weights(energies, temperature)
            if 0 in parent_profile:
                enrichment = float(
                    np.sum(
                        weights
                        * np.asarray(
                            [
                                p.get(0, parent_profile[0]) - parent_profile[0]
                                for p in profiles
                            ]
                        )
                    )
                )
                self.out.emit(
                    "v3_sampled_top_layer_Mo_enrichment_T",
                    group=group,
                    key=land.parent.key,
                    scope="parent",
                    value=enrichment,
                    sources=land.sources,
                    temperature_K=temperature,
                    n_states=len(sampled),
                    layer_index=0,
                    **columns,
                )
            for depth in depths:
                self.out.emit(
                    "v3_sampled_depth_profile_T",
                    group=group,
                    key=land.parent.key,
                    scope="parent",
                    value=float(
                        np.sum(
                            weights
                            * np.asarray([p.get(depth, np.nan) for p in profiles])
                        )
                    ),
                    descriptor_name=f"v3_sampled_depth_profile_T:layer{depth}",
                    sources=land.sources,
                    temperature_K=temperature,
                    layer_index=depth,
                    n_states=len(sampled),
                    extra={"n_mobile_layers": len(layers.mobile)},
                    **columns,
                )

    # -- double-swap cooperativity ------------------------------------------

    def double_entries(self, land: Landscape) -> list[Entry]:
        entries: list[Entry] = []
        for double in sorted(self.double_states(land.parent.key), key=lambda h: h.key):
            try:
                entries.append(self._entry(double))
            except Unavailable:
                continue
        return entries

    def _component_keys(self, double: Hypothesis) -> list[str]:
        keys = double.structural.get("component_hypothesis_keys") or []
        if len(keys) != 2:
            raise Unavailable(
                f"{double.key!r} records {len(keys)} component swaps; "
                "cooperativity is defined against exactly two"
            )
        return [str(k) for k in keys]

    def _emit_cooperativity(self, land: Landscape) -> None:
        group = G_CLEAN
        values: list[float] = []
        sources: list[Rec] = []
        for double in sorted(self.double_states(land.parent.key), key=lambda h: h.key):
            columns = _state_columns(double)

            def compute(double: Hypothesis = double) -> dict[str, Any]:
                pair = self._component_keys(double)
                total, total_rec = self.index.energy_of(double.key)
                parts = [self.index.energy_of(k) for k in pair]
                value = (total - land.control.energy) - sum(
                    e - land.control.energy for e, _ in parts
                )
                return {
                    "value": value,
                    "sources": [total_rec, land.control.rec, *(r for _, r in parts)],
                    "reference_key": land.parent.key,
                    "extra": {"component_hypothesis_keys": pair},
                }

            before = len(self.out.rows)
            self.out.attempt(
                "v3_dE_coop_relaxed_eV",
                group=group,
                key=double.key,
                scope="state",
                compute=compute,
                **columns,
            )
            row = self.out.rows[before]
            if row.status == "computed" and row.value is not None:
                values.append(row.value)
                sources.append(land.control.rec)
        parent_columns = _parent_columns(land.parent)
        if values:
            self.out.emit(
                "v3_dE_coop_abs_mean_eV",
                group=group,
                key=land.parent.key,
                scope="parent",
                value=float(np.mean(np.abs(values))),
                sources=land.sources,
                n_states=len(values),
                **parent_columns,
            )
        elif self.double_states(land.parent.key):
            self.out.emit(
                "v3_dE_coop_abs_mean_eV",
                group=group,
                key=land.parent.key,
                scope="parent",
                status="unavailable",
                reason=(
                    "no planned double swap of this parent has a usable cooperativity"
                ),
                **parent_columns,
            )

    def _emit_layout_variance(
        self, by_composition: dict[tuple[str, float], list[Landscape]]
    ) -> None:
        group = G_CLEAN
        for (facet, x_Mo), landscapes in sorted(by_composition.items()):
            key = _aggregate_key("layout_variance", facet, f"x{x_Mo:.4f}")
            columns: dict[str, Any] = {
                "facet_label": facet,
                "nominal_x_Mo": x_Mo,
                "lattice": landscapes[0].parent.lattice,
            }
            per_layout = [land.deltas for land in landscapes]
            self.out.emit(
                "v3_within_layout_ordering_variance_eV2",
                group=group,
                key=key,
                scope="composition_facet",
                value=float(np.mean([float(np.var(d)) for d in per_layout])),
                sources=[r for land in landscapes for r in land.sources],
                n_states=len(per_layout),
                extra={"layout_parent_keys": [land.parent.key for land in landscapes]},
                **columns,
            )
            if len(per_layout) < 2:
                self.out.emit(
                    "v3_between_layout_ordering_variance_eV2",
                    group=group,
                    key=key,
                    scope="composition_facet",
                    status="unavailable",
                    reason=(
                        f"only {len(per_layout)} layout has a usable landscape at "
                        "this composition/facet; a between-layout variance needs at "
                        "least two"
                    ),
                    **columns,
                )
                continue
            self.out.emit(
                "v3_between_layout_ordering_variance_eV2",
                group=group,
                key=key,
                scope="composition_facet",
                value=float(np.var([float(np.mean(d)) for d in per_layout])),
                sources=[r for land in landscapes for r in land.sources],
                n_states=len(per_layout),
                extra={"layout_parent_keys": [land.parent.key for land in landscapes]},
                **columns,
            )

    # =====================================================================
    # Group: imposed (unrelaxed) vs relaxed recovery (4)
    # =====================================================================

    def extract_imposed(self) -> None:
        group = G_IMPOSED
        for parent in self.root_parents():
            parent_columns = _parent_columns(parent)
            try:
                parent_energy, parent_rec = self.index.energy_of(parent.key)
            except Unavailable as exc:
                for name in (
                    "v3_dE_imposed_eV",
                    "v3_relaxation_recovery_eV",
                    "v3_relaxation_recovery_mean_eV",
                    "v3_dE_coop_imposed_eV",
                ):
                    self.out.emit(
                        name,
                        group=group,
                        key=parent.key,
                        scope="parent",
                        status="unavailable",
                        reason=str(exc),
                        **parent_columns,
                    )
                continue
            self._emit_imposed_for_parent(parent, parent_energy, parent_rec)

    def _emit_imposed_for_parent(
        self, parent: Hypothesis, parent_energy: float, parent_rec: Rec
    ) -> None:
        group = G_IMPOSED
        parent_columns = _parent_columns(parent)
        recoveries: list[float] = []
        for state in sorted(self.swap_states(parent.key), key=lambda h: h.key):
            columns = _state_columns(state)

            def imposed(state: Hypothesis = state) -> dict[str, Any]:
                energy, rec = self.index.single_point_energy_of(state.key)
                return {
                    "value": energy - parent_energy,
                    "sources": [rec, parent_rec],
                    "reference_key": parent.key,
                    "task": rec.node.task_name,
                }

            before = len(self.out.rows)
            self.out.attempt(
                "v3_dE_imposed_eV",
                group=group,
                key=state.key,
                scope="state",
                compute=imposed,
                **columns,
            )
            imposed_row = self.out.rows[before]

            def recovery(
                state: Hypothesis = state, imposed_row: Any = imposed_row
            ) -> dict[str, Any]:
                if imposed_row.status != "computed" or imposed_row.value is None:
                    raise Unavailable(
                        f"the imposed (unrelaxed) energy of {state.key!r} is "
                        f"not available: {imposed_row.reason}"
                    )
                relaxed, rec = self.index.energy_of(state.key)
                return {
                    "value": imposed_row.value - (relaxed - parent_energy),
                    "sources": [rec, parent_rec],
                    "reference_key": parent.key,
                    "task": rec.node.task_name,
                }

            before = len(self.out.rows)
            self.out.attempt(
                "v3_relaxation_recovery_eV",
                group=group,
                key=state.key,
                scope="state",
                compute=recovery,
                **columns,
            )
            row = self.out.rows[before]
            if row.status == "computed" and row.value is not None:
                recoveries.append(row.value)

        if recoveries:
            self.out.emit(
                "v3_relaxation_recovery_mean_eV",
                group=group,
                key=parent.key,
                scope="parent",
                value=float(np.mean(recoveries)),
                sources=[parent_rec],
                n_states=len(recoveries),
                **parent_columns,
            )
        else:
            self.out.emit(
                "v3_relaxation_recovery_mean_eV",
                group=group,
                key=parent.key,
                scope="parent",
                status="unavailable",
                reason=(
                    "no planned swap of this parent has both an imposed and a "
                    "relaxed energy"
                ),
                **parent_columns,
            )

        for double in sorted(self.double_states(parent.key), key=lambda h: h.key):
            columns = _state_columns(double)

            def coop(double: Hypothesis = double) -> dict[str, Any]:
                pair = self._component_keys(double)
                total, total_rec = self.index.single_point_energy_of(double.key)
                parts = [self.index.single_point_energy_of(k) for k in pair]
                value = (total - parent_energy) - sum(
                    e - parent_energy for e, _ in parts
                )
                return {
                    "value": value,
                    "sources": [total_rec, parent_rec, *(r for _, r in parts)],
                    "reference_key": parent.key,
                    "extra": {"component_hypothesis_keys": pair},
                }

            self.out.attempt(
                "v3_dE_coop_imposed_eV",
                group=group,
                key=double.key,
                scope="state",
                compute=coop,
                **columns,
            )

    # =====================================================================
    # Group: migration endpoint asymmetry (1)
    # =====================================================================

    def migration_groups(self) -> list[Hypothesis]:
        return sorted(
            (
                h
                for h in self.index.hypotheses.values()
                if h.family in ("vacancy_migration", "oxygen_conditioned_migration")
            ),
            key=lambda h: h.key,
        )

    def extract_endpoint_asymmetry(self) -> None:
        group = G_ENDPOINT
        for migration in self.migration_groups():
            columns = _state_columns(migration)

            def compute(migration: Hypothesis = migration) -> dict[str, Any]:
                members = self.index.members(migration.key)
                missing = {"migration_initial", "migration_final"} - set(members)
                if missing:
                    raise Unavailable(
                        f"{migration.key!r} declares no {sorted(missing)} member"
                    )
                initial, initial_rec = self.index.energy_of(
                    members["migration_initial"]
                )
                final, final_rec = self.index.energy_of(members["migration_final"])
                left = MatchContext(
                    members["migration_final"],
                    self.index.atoms(final_rec),
                    final_rec.node.task_name,
                )
                right = MatchContext(
                    members["migration_initial"],
                    self.index.atoms(initial_rec),
                    initial_rec.node.task_name,
                )
                self.out.enforce(
                    "v3_vacancy_migration_endpoint_asymmetry_eV", left, right
                )
                return {
                    "value": final - initial,
                    "sources": [initial_rec, final_rec],
                    "reference_key": members["migration_initial"],
                    "task": final_rec.node.task_name,
                }

            self.out.attempt(
                "v3_vacancy_migration_endpoint_asymmetry_eV",
                group=group,
                key=migration.key,
                scope="pair",
                compute=compute,
                environment=migration.environment,
                **columns,
            )

    # =====================================================================
    # Group: NEB barriers and barrier-derived mobility (16)
    # =====================================================================

    def neb_records(self) -> list[tuple[Hypothesis, Rec]]:
        found: list[tuple[Hypothesis, Rec]] = []
        for migration in self.migration_groups():
            rec = self.index.neb(migration.key)
            if rec is not None:
                found.append((migration, rec))
        return found

    def migration_group(self, migration: Hypothesis) -> MigrationGroup:
        """The physically matched group one migration event belongs to.

        Species and mechanism come from the hypothesis row the planner
        wrote; falling back to the structural payload only if the column is
        absent. A group cannot be formed without both, because pooling an
        unknown species or mechanism with a known one is exactly the
        mistake this exists to prevent.
        """
        structural = migration.structural
        species = migration.migrating_species or structural.get("migrating_species")
        mechanism = migration.mechanism or structural.get("mechanism")
        if not species or not mechanism:
            raise Unavailable(
                f"{migration.key!r} records no migrating species / mechanism, so "
                "it cannot be placed in a matched mobility group"
            )
        return MigrationGroup(
            facet_label=str(migration.facet_label),
            x_label=(f"x{migration.x_Mo:.4f}" if migration.x_Mo is not None else "xNA"),
            migrating_species=str(species),
            mechanism=str(mechanism),
            environment=migration.environment or "clean",
        )

    def migration_event_identity(self, migration: Hypothesis) -> tuple[Any, ...]:
        """Everything but the environment that a matched pair must share."""
        structural = migration.structural
        for name in ("migrating_parent_index", "vacancy_parent_index"):
            if name not in structural:
                raise Unavailable(
                    f"{migration.key!r} records no {name}, so its atomic "
                    "migration identity cannot be matched"
                )
        return (
            migration.facet_label,
            migration.x_Mo,
            migration.layout,
            migration.migrating_species or structural.get("migrating_species"),
            structural.get("vacancy_species"),
            migration.mechanism or structural.get("mechanism"),
            int(structural["migrating_parent_index"]),
            int(structural["vacancy_parent_index"]),
        )

    def path_barriers(self, rec: Rec) -> tuple[float, float, list[float]]:
        """Forward and reverse barriers FROM THE CALCULATED PATH.

        `max(E_path) - E_initial` and `max(E_path) - E_final`, read off the
        band's own recorded image energies. Never an endpoint difference,
        never a fit, and cross-checked against the values the NEB workflow
        recorded so a silent disagreement cannot pass.
        """
        if not rec.ok:
            state = rec.result.state if rec.result else "no result"
            raise Unavailable(
                f"the NEB {rec.node.hypothesis_key!r} did not succeed ({state})"
            )
        diagnostics = rec.diagnostics
        energies = [float(e) for e in diagnostics.get("image_energies_eV") or []]
        if len(energies) < 3:
            raise Unavailable(
                f"the NEB {rec.node.hypothesis_key!r} recorded "
                f"{len(energies)} image energies; a barrier needs a path"
            )
        peak = max(energies)
        forward = peak - energies[0]
        reverse = peak - energies[-1]
        for label, derived, recorded in (
            ("forward", forward, diagnostics.get("forward_barrier_eV")),
            ("reverse", reverse, diagnostics.get("reverse_barrier_eV")),
        ):
            if recorded is not None and not math.isclose(
                float(recorded), derived, abs_tol=1e-6
            ):
                raise Refused(
                    f"the {label} barrier derived from the calculated path "
                    f"({derived:.6f} eV) disagrees with the value the NEB "
                    f"workflow recorded ({float(recorded):.6f} eV)"
                )
        return forward, reverse, energies

    def extract_neb(self) -> None:
        group = G_NEB
        forward_by_group: dict[MigrationGroup, list[tuple[str, float, Rec]]] = (
            defaultdict(list)
        )
        reverse_by_group: dict[MigrationGroup, list[tuple[str, float, Rec]]] = (
            defaultdict(list)
        )
        barriers: dict[str, tuple[tuple[float, float], Rec]] = {}

        for migration, rec in self.neb_records():
            columns = _state_columns(migration)
            try:
                forward, reverse, energies = self.path_barriers(rec)
            except (Unavailable, Refused) as exc:
                status = "refused" if isinstance(exc, Refused) else "unavailable"
                for name in (
                    "v3_vacancy_migration_forward_barrier_eV",
                    "v3_vacancy_migration_reverse_barrier_eV",
                ):
                    self.out.emit(
                        name,
                        group=group,
                        key=migration.key,
                        scope="pair",
                        status=status,
                        reason=str(exc),
                        environment=migration.environment,
                        reaction_pair_id=rec.node.reaction_pair_id,
                        **columns,
                    )
                continue
            barriers[migration.key] = ((forward, reverse), rec)
            extra = {
                "n_images": len(energies),
                "barrier_source": "calculated_neb_path",
                "path_peak_index": int(np.argmax(energies)),
            }
            for name, value in (
                ("v3_vacancy_migration_forward_barrier_eV", forward),
                ("v3_vacancy_migration_reverse_barrier_eV", reverse),
            ):
                self.out.emit(
                    name,
                    group=group,
                    key=migration.key,
                    scope="pair",
                    value=value,
                    sources=[rec],
                    environment=migration.environment,
                    reaction_pair_id=rec.node.reaction_pair_id,
                    task=rec.node.task_name,
                    extra=extra,
                    **columns,
                )
            try:
                group_key = self.migration_group(migration)
            except Unavailable as exc:
                # No matched group means no aggregate, not a pooled one.
                for direction in ("forward", "reverse"):
                    for suffix in (
                        "rate_limiting_barrier_eV",
                        "median_T",
                        "min_T",
                        "spread_T",
                    ):
                        self.out.emit(
                            f"v3_migration_mobility_{direction}_{suffix}",
                            group=group,
                            key=migration.key,
                            scope="pair",
                            status="unavailable",
                            reason=str(exc),
                            environment=migration.environment,
                            **columns,
                        )
                continue
            forward_by_group[group_key].append((migration.key, forward, rec))
            reverse_by_group[group_key].append((migration.key, reverse, rec))

            for temperature in self.index.temperatures_K:
                for name, barrier in (
                    ("v3_migration_mobility_forward_proxy_M_T", forward),
                    ("v3_migration_mobility_reverse_proxy_M_T", reverse),
                ):
                    self.out.emit(
                        name,
                        group=group,
                        key=migration.key,
                        scope="pair",
                        value=_arrhenius(barrier, temperature),
                        sources=[rec],
                        temperature_K=temperature,
                        environment=migration.environment,
                        reaction_pair_id=rec.node.reaction_pair_id,
                        task=rec.node.task_name,
                        **columns,
                    )

        self._emit_mobility_aggregates(forward_by_group, "forward")
        self._emit_mobility_aggregates(reverse_by_group, "reverse")
        self._emit_oxygen_conditioned(barriers)

    def _emit_mobility_aggregates(
        self,
        by_group: dict[MigrationGroup, list[tuple[str, float, Rec]]],
        direction: str,
    ) -> None:
        """Aggregate ONLY within one physically matched migration group.

        A group is (facet, composition, migrating species, mechanism,
        environment), and the direction is this call. Ni and Mo hops never
        pool; surface_lateral and subsurface_to_surface never pool. Where
        the campaign planned a single event per such group, the median and
        the minimum are that event, `n_states` says so, and the decade
        spread is 0.0 -- the frozen formula log10(max M) - log10(min M) is
        mathematically defined at n=1 (max == min), not a special case that
        needs at least two events. `extra.n_events` / `extra.singleton_group`
        let a downstream reader tell a true singleton zero apart from a
        genuinely narrow multi-event distribution.
        """
        group = G_NEB
        for group_key, events in sorted(by_group.items(), key=lambda kv: kv[0].parts):
            key = _aggregate_key("migration_mobility", *group_key.parts, direction)
            barriers = np.asarray([b for _k, b, _r in events], dtype=float)
            sources = [r for _k, _b, r in events]
            columns: dict[str, Any] = group_key.columns()
            extra = {
                "matched_on": list(MOBILITY_GROUP_AXES),
                "direction": direction,
                "migrating_species": group_key.migrating_species,
                "mechanism": group_key.mechanism,
                "pools_migrating_species": False,
                "pools_mechanisms": False,
                "event_hypothesis_keys": [k for k, _b, _r in events],
            }
            self.out.emit(
                f"v3_migration_mobility_{direction}_rate_limiting_barrier_eV",
                group=group,
                key=key,
                scope="composition_facet",
                value=float(np.max(barriers)),
                sources=sources,
                n_states=len(events),
                extra=extra,
                **columns,
            )
            n_events = len(events)
            spread_extra = {
                **extra,
                "n_events": n_events,
                "singleton_group": n_events == 1,
            }
            # E_max/E_min do not depend on temperature; hoisted once.
            e_max = float(np.max(barriers))
            e_min = float(np.min(barriers))
            for temperature in self.index.temperatures_K:
                mobilities = np.asarray(
                    [_arrhenius(b, temperature) for b in barriers], dtype=float
                )
                self.out.emit(
                    f"v3_migration_mobility_{direction}_median_T",
                    group=group,
                    key=key,
                    scope="composition_facet",
                    value=float(np.median(mobilities)),
                    sources=sources,
                    temperature_K=temperature,
                    n_states=len(events),
                    extra=extra,
                    **columns,
                )
                self.out.emit(
                    f"v3_migration_mobility_{direction}_min_T",
                    group=group,
                    key=key,
                    scope="composition_facet",
                    value=float(np.min(mobilities)),
                    sources=sources,
                    temperature_K=temperature,
                    n_states=len(events),
                    extra=extra,
                    **columns,
                )
                # The frozen formula is log10(max M) - log10(min M), which is
                # mathematically defined for n=1 (max == min -> spread 0.0).
                # Computed in the BARRIER domain, not by taking logs of
                # exponentials: M = exp(-E/(k_B T)), so
                #   log10(M_max) - log10(M_min)
                #     = (-E_min/(k_B T) + E_max/(k_B T)) / ln(10)
                #     = (E_max - E_min) / (k_B * T * ln(10))
                # A high barrier's exp() can underflow to a subnormal or
                # exact 0.0 in the mobility domain; working in the barrier
                # domain avoids that entirely, and needs no "at least two"
                # gate -- a singleton group's spread is exactly 0.0 by the
                # same formula, not a special case.
                self.out.emit(
                    f"v3_migration_mobility_{direction}_spread_T",
                    group=group,
                    key=key,
                    scope="composition_facet",
                    value=(e_max - e_min) / (BOLTZMANN_eV_per_K * temperature * LN_10),
                    sources=sources,
                    temperature_K=temperature,
                    n_states=len(events),
                    extra=spread_extra,
                    **columns,
                )

    def _emit_oxygen_conditioned(
        self, barriers: dict[str, tuple[tuple[float, float], Rec]]
    ) -> None:
        group = G_NEB
        for migration in self.migration_groups():
            if migration.family != "oxygen_conditioned_migration":
                continue
            columns = _state_columns(migration)
            clean_key = migration.control_hypothesis_key

            def matched_clean(
                migration: Hypothesis = migration,
                clean_key: str | None = clean_key,
            ) -> Hypothesis:
                """The clean counterpart, VERIFIED to be the same event.

                The recorded control key is the plan's claim; this checks
                it. The two bands must describe one atom hopping into one
                vacancy on one parent, differing only in the oxygen layer.
                Comparing a Ni hop against a Mo hop, or a surface hop
                against a subsurface one, would report an "oxygen effect"
                that is really a different reaction.
                """
                if clean_key is None:
                    raise Unavailable(
                        f"{migration.key!r} records no clean counterpart, so an "
                        "oxygen-conditioned shift has no matched reference"
                    )
                clean = self.index.hypotheses.get(clean_key)
                if clean is None:
                    raise Unavailable(
                        f"the recorded clean counterpart {clean_key!r} is not a "
                        "hypothesis of this plan"
                    )
                covered_identity = self.migration_event_identity(migration)
                clean_identity = self.migration_event_identity(clean)
                if covered_identity != clean_identity:
                    differing = [
                        f"{axis}: {a!r} vs {b!r}"
                        for axis, a, b in zip(
                            MIGRATION_EVENT_IDENTITY_AXES,
                            covered_identity,
                            clean_identity,
                            strict=True,
                        )
                        if a != b
                    ]
                    raise Refused(
                        f"{migration.key!r} and its recorded clean counterpart "
                        f"{clean_key!r} are not the same migration event ("
                        + "; ".join(differing)
                        + ")"
                    )
                return clean

            for direction, position in (("forward", 0), ("reverse", 1)):

                def compute(
                    migration: Hypothesis = migration,
                    position: int = position,
                    direction: str = direction,
                    matched_clean: Any = matched_clean,
                ) -> dict[str, Any]:
                    clean_hypothesis = matched_clean()
                    if migration.key not in barriers:
                        raise Unavailable(
                            f"the oxygen-conditioned band {migration.key!r} has no "
                            "barrier from a calculated path"
                        )
                    if clean_hypothesis.key not in barriers:
                        raise Unavailable(
                            f"the matched clean band {clean_hypothesis.key!r} has "
                            "no barrier from a calculated path"
                        )
                    covered = barriers[migration.key]
                    clean = barriers[clean_hypothesis.key]
                    return {
                        "value": covered[0][position] - clean[0][position],
                        "sources": [covered[1], clean[1]],
                        "reference_key": clean_hypothesis.key,
                        "extra": {
                            "direction": direction,
                            "matched_direction": True,
                            "matched_on": list(MIGRATION_EVENT_IDENTITY_AXES),
                        },
                    }

                self.out.attempt(
                    f"v3_oxygen_conditioned_barrier_shift_{direction}_eV",
                    group=group,
                    key=migration.key,
                    scope="pair",
                    compute=compute,
                    environment=migration.environment,
                    **columns,
                )
                for temperature in self.index.temperatures_K:

                    def ratio(
                        migration: Hypothesis = migration,
                        position: int = position,
                        temperature: float = temperature,
                        direction: str = direction,
                        matched_clean: Any = matched_clean,
                    ) -> dict[str, Any]:
                        clean_hypothesis = matched_clean()
                        if clean_hypothesis.key not in barriers:
                            raise Unavailable(
                                f"{migration.key!r} has no matched clean band with a "
                                "calculated barrier"
                            )
                        if migration.key not in barriers:
                            raise Unavailable(
                                f"{migration.key!r} has no calculated barrier"
                            )
                        delta = (
                            barriers[migration.key][0][position]
                            - barriers[clean_hypothesis.key][0][position]
                        )
                        return {
                            "value": _arrhenius(delta, temperature),
                            "sources": [
                                barriers[migration.key][1],
                                barriers[clean_hypothesis.key][1],
                            ],
                            "reference_key": clean_hypothesis.key,
                            "extra": {
                                "direction": direction,
                                "matched_on": list(MIGRATION_EVENT_IDENTITY_AXES),
                            },
                        }

                    self.out.attempt(
                        f"v3_oxygen_conditioned_mobility_ratio_{direction}_T",
                        group=group,
                        key=migration.key,
                        scope="pair",
                        compute=ratio,
                        temperature_K=temperature,
                        environment=migration.environment,
                        **columns,
                    )


def _arrhenius(barrier_eV: float, temperature_K: float) -> float:
    return float(math.exp(-barrier_eV / (BOLTZMANN_eV_per_K * temperature_K)))


@dataclass(frozen=True)
class MigrationGroup:
    """The axes a mobility aggregate may pool over, and no others.

    The frozen contract keeps the PLANNED migration axes: a Ni hop and a Mo
    hop are different events, and a surface_lateral hop and a
    subsurface_to_surface hop are different mechanisms. Pooling them would
    report a "median mobility" for a process that does not exist. Direction
    is carried by the descriptor name itself, so it is an axis of the
    aggregate rather than a field here.
    """

    facet_label: str
    x_label: str
    migrating_species: str
    mechanism: str
    environment: str

    @property
    def parts(self) -> tuple[str, ...]:
        return (
            self.facet_label,
            self.x_label,
            self.migrating_species,
            self.mechanism,
            self.environment,
        )

    @property
    def x_Mo(self) -> float | None:
        return None if self.x_label == "xNA" else float(self.x_label[1:])

    def columns(self) -> dict[str, Any]:
        return {
            "facet_label": self.facet_label,
            "nominal_x_Mo": self.x_Mo,
            "environment": None if self.environment == "clean" else self.environment,
        }


# The axes above, named once, for the extraction manifest and the rows.
MOBILITY_GROUP_AXES: tuple[str, ...] = (
    "facet",
    "composition_x_Mo",
    "migrating_species",
    "mechanism",
    "environment",
    "direction",
)

# What a clean/O-conditioned comparison must additionally agree on: the
# SAME atoms, hopping into the same vacancy, on the same parent.
MIGRATION_EVENT_IDENTITY_AXES: tuple[str, ...] = (
    "facet",
    "composition_x_Mo",
    "layout",
    "migrating_species",
    "vacancy_species",
    "mechanism",
    "migrating_parent_index",
    "vacancy_parent_index",
)


@dataclass(frozen=True)
class StateRef:
    """One relaxed surface state: a hypothesis, or a member of a group."""

    key: str
    hypothesis: Hypothesis
    role: str | None
    root_key: str

    @property
    def is_member(self) -> bool:
        return self.role is not None


class V3SurfaceExtractors(V3Extractors):
    """Bulk metastability, HER-state geometry and environment landscapes."""

    # =====================================================================
    # Group: OMat bulk metastability (6)
    # =====================================================================

    def distorted_hypotheses(self) -> list[Hypothesis]:
        return sorted(
            (
                h
                for h in self.index.hypotheses.values()
                if h.family in ("distorted", "distorted_v3")
            ),
            key=lambda h: h.key,
        )

    def extract_bulk(self) -> None:
        group = G_BULK
        penalties: dict[tuple[str, float], list[tuple[str, float, Rec]]] = defaultdict(
            list
        )
        recoveries: dict[tuple[str, float], list[float]] = defaultdict(list)
        by_mode: dict[tuple[str, float, str], list[float]] = defaultdict(list)

        for distorted in self.distorted_hypotheses():
            columns: dict[str, Any] = {
                "lattice": distorted.lattice,
                "nominal_x_Mo": distorted.x_Mo,
                "distortion_mode": distorted.distortion_mode,
            }

            def penalty(distorted: Hypothesis = distorted) -> dict[str, Any]:
                reference = _strip_node_suffix(distorted.control_hypothesis_key)
                if reference is None:
                    raise Unavailable(
                        f"{distorted.key!r} records no crystalline reference"
                    )
                energy, rec = self.index.energy_of(distorted.key)
                ref_energy, ref_rec = self.index.energy_of(reference)
                atoms = self.index.atoms(rec)
                ref_atoms = self.index.atoms(ref_rec)
                if atoms is None or ref_atoms is None:
                    raise Unavailable(
                        "the distorted cell or its crystalline reference produced "
                        "no structure"
                    )
                self.out.enforce(
                    "v3_E_distortion_penalty_eV_per_atom",
                    MatchContext(distorted.key, atoms, rec.node.task_name),
                    MatchContext(reference, ref_atoms, ref_rec.node.task_name),
                )
                if len(atoms) != len(ref_atoms):
                    raise Refused(
                        f"the distorted cell has {len(atoms)} atoms and its "
                        f"crystalline reference {len(ref_atoms)}; a per-atom "
                        "penalty between cells of different size is meaningless"
                    )
                return {
                    "value": (energy - ref_energy) / len(atoms),
                    "sources": [rec, ref_rec],
                    "reference_key": reference,
                    "task": rec.node.task_name,
                    "extra": {"n_atoms": len(atoms)},
                }

            before = len(self.out.rows)
            self.out.attempt(
                "v3_E_distortion_penalty_eV_per_atom",
                group=group,
                key=distorted.key,
                scope="state",
                compute=penalty,
                **columns,
            )
            row = self.out.rows[before]
            if (
                row.status == "computed"
                and row.value is not None
                and distorted.lattice
                and distorted.x_Mo is not None
            ):
                penalties[(distorted.lattice, distorted.x_Mo)].append(
                    (distorted.key, row.value, self.index.relax(distorted.key))  # type: ignore[arg-type]
                )
                if distorted.distortion_mode:
                    by_mode[
                        (distorted.lattice, distorted.x_Mo, distorted.distortion_mode)
                    ].append(row.value)

            def recoverability(distorted: Hypothesis = distorted) -> dict[str, Any]:
                relaxed, relax_rec = self.index.energy_of(distorted.key)
                imposed, sp_rec = self.index.single_point_energy_of(distorted.key)
                atoms = self.index.atoms(relax_rec)
                if atoms is None:
                    raise Unavailable(f"{distorted.key!r} produced no structure")
                if relax_rec.node.task_name != sp_rec.node.task_name:
                    raise Refused(
                        "the single point and the relaxation of one distorted cell "
                        "are not the same UMA task"
                    )
                return {
                    "value": (imposed - relaxed) / len(atoms),
                    "sources": [relax_rec, sp_rec],
                    "task": relax_rec.node.task_name,
                    "extra": {"n_atoms": len(atoms)},
                }

            before = len(self.out.rows)
            self.out.attempt(
                "v3_E_recoverability_eV_per_atom",
                group=group,
                key=distorted.key,
                scope="state",
                compute=recoverability,
                **columns,
            )
            row = self.out.rows[before]
            if (
                row.status == "computed"
                and row.value is not None
                and distorted.lattice
                and distorted.x_Mo is not None
            ):
                recoveries[(distorted.lattice, distorted.x_Mo)].append(row.value)

        for (lattice, x_Mo), entries in sorted(penalties.items()):
            key = _aggregate_key("bulk_metastability", lattice, f"x{x_Mo:.4f}")
            values = np.asarray([v for _k, v, _r in entries], dtype=float)
            sources = [r for _k, _v, r in entries if r is not None]
            aggregate_columns: dict[str, Any] = {
                "lattice": lattice,
                "nominal_x_Mo": x_Mo,
            }
            self.out.emit(
                "v3_distortion_penalty_mean_eV_per_atom",
                group=group,
                key=key,
                scope="bulk_composition",
                value=float(np.mean(values)),
                sources=sources,
                n_states=len(values),
                task="omat",
                **aggregate_columns,
            )
            self.out.emit(
                "v3_distortion_penalty_spread_eV_per_atom",
                group=group,
                key=key,
                scope="bulk_composition",
                value=float(np.std(values)),
                sources=sources,
                n_states=len(values),
                task="omat",
                **aggregate_columns,
            )
        for (lattice, x_Mo), recovery_values in sorted(recoveries.items()):
            key = _aggregate_key("bulk_metastability", lattice, f"x{x_Mo:.4f}")
            self.out.emit(
                "v3_recoverability_mean_eV_per_atom",
                group=group,
                key=key,
                scope="bulk_composition",
                value=float(np.mean(recovery_values)),
                n_states=len(recovery_values),
                task="omat",
                lattice=lattice,
                nominal_x_Mo=x_Mo,
            )
        for (lattice, x_Mo, mode), mode_values in sorted(by_mode.items()):
            key = _aggregate_key("bulk_metastability", lattice, f"x{x_Mo:.4f}", mode)
            self.out.emit(
                "v3_distortion_penalty_by_mode_eV_per_atom",
                group=group,
                key=key,
                scope="bulk_composition",
                value=float(np.mean(mode_values)),
                descriptor_name=f"v3_distortion_penalty_by_mode_eV_per_atom:{mode}",
                n_states=len(mode_values),
                task="omat",
                lattice=lattice,
                nominal_x_Mo=x_Mo,
                distortion_mode=mode,
            )

    # =====================================================================
    # Surface state bookkeeping shared by the HER and environment groups
    # =====================================================================

    def member_owners(self) -> dict[str, tuple[Hypothesis, str]]:
        if not hasattr(self, "_owners"):
            owners: dict[str, tuple[Hypothesis, str]] = {}
            for hypothesis in self.index.hypotheses.values():
                if hypothesis.family not in (
                    "dry_volmer_pair",
                    "explicit_water_precursor",
                    "vacancy_migration",
                    "oxygen_conditioned_migration",
                ):
                    continue
                for role, member_key in self.index.members(hypothesis.key).items():
                    owners[member_key] = (hypothesis, role)
            self._owners: dict[str, tuple[Hypothesis, str]] = owners
        return self._owners

    def root_of(self, key: str) -> str:
        current = self.index.hypotheses.get(key)
        seen = 0
        while current is not None and current.parent_key and seen < 8:
            current = self.index.hypotheses.get(current.parent_key)
            seen += 1
        return current.key if current is not None else key

    def surface_states(self) -> list[StateRef]:
        """Every relaxed surface state, hypothesis or group member."""
        refs: list[StateRef] = []
        owners = self.member_owners()
        for rec in self.index.by_id.values():
            if rec.node.node_kind not in (
                "surface_root_relax",
                "surface_derived_relax",
                "interface_relax",
            ):
                continue
            key = rec.node.hypothesis_key.rsplit("/", 1)[0]
            if key in self.index.hypotheses:
                hypothesis = self.index.hypotheses[key]
                refs.append(StateRef(key, hypothesis, None, self.root_of(key)))
                continue
            owner = owners.get(key)
            if owner is None:
                continue
            hypothesis, role = owner
            refs.append(StateRef(key, hypothesis, role, self.root_of(hypothesis.key)))
        return sorted(refs, key=lambda r: r.key)

    def control_ref(self, ref: StateRef) -> StateRef | None:
        """The matched parent control of one state, by RECORDED relationship."""
        if ref.is_member:
            control_group = ref.hypothesis.control_hypothesis_key
            if control_group is None:
                return None
            member = self.index.members(control_group).get(str(ref.role))
            control = self.index.hypotheses.get(control_group)
            if member is None or control is None:
                return None
            return StateRef(member, control, ref.role, self.root_of(control_group))
        control_key = ref.hypothesis.control_hypothesis_key or ref.hypothesis.parent_key
        control = self.index.hypotheses.get(control_key or "")
        if control is None:
            return None
        return StateRef(control.key, control, None, self.root_of(control.key))

    def recorded_triad_roles(self, ref: StateRef) -> dict[str, int] | None:
        """The triad atom identity the MATERIALIZER recorded for this member.

        Written by `presage.ordering.materialize.volmer_triad_diagnostics`
        on the joint group's own materialization node, so one lookup covers
        both members of a pair and both of them name the same atoms.
        """
        rec = self.index.materialize(ref.hypothesis.key)
        if rec is None or not rec.ok:
            return None
        roles = rec.diagnostics.get("reactive_triad_roles") or {}
        entry = roles.get(ref.key)
        if not isinstance(entry, dict):
            return None
        return {str(role): int(index) for role, index in entry.items()}

    def triad_of(self, ref: StateRef, atoms: Atoms) -> Triad:
        """The reactive triad of one state, or a refusal.

        Gated on the member's ROLE before anything is read off the
        structure: a state that is not a Volmer reaction endpoint -- a
        clean ordering state, an oxygen-covered state, or the
        `solvated_clean` member of a water packing -- has no triad, and
        the construction-order fallback must never be reached for it.
        """
        from presage.ordering.materialize import REACTIVE_VOLMER_ROLES

        if ref.role is None:
            raise Unavailable(
                f"{ref.key!r} is not a member of a Volmer reaction pair, so "
                "it carries no reactive triad"
            )
        if ref.role not in REACTIVE_VOLMER_ROLES:
            raise Unavailable(
                f"{ref.key!r} has role {ref.role!r}, which is not a Volmer "
                f"reaction endpoint ({sorted(REACTIVE_VOLMER_ROLES)}); it "
                "carries no reactive triad and its trailing (O, H, H) atoms "
                "are spectator water"
            )
        return reactive_triad(
            atoms, self.recorded_triad_roles(ref), member_role=ref.role
        )

    def top_indices(self, ref: StateRef) -> list[int] | None:
        """The root slab's top metal layer, IF it still describes this state."""
        atoms = self.index.relaxed_atoms(ref.key)
        if atoms is None:
            return None
        try:
            layers = self.parent_layers(ref.root_key)
        except Unavailable:
            return None
        return layers.top if layers.applies_to(atoms) else None

    def ordering_locus_indices(self, hypothesis: Hypothesis) -> list[int]:
        """The recorded ordering/swap locus of a state or of its ancestor.

        An environment or Volmer state built ON an ordering state inherits
        that state's locus: metals keep their indices through a swap and
        through an adsorbate append, so the parent's recorded indices
        still name the same atoms here. Walking up is what lets a
        `solvated_clean` member fall back to the CLEAN-STATE operational
        locality rule rather than to a spectator water molecule.
        """
        current: Hypothesis | None = hypothesis
        for _ in range(8):
            if current is None:
                break
            indices = _recorded_swap_indices(current)
            if indices:
                return indices
            current = self.index.hypotheses.get(current.parent_key or "")
        return []

    def active_site_metals(self, ref: StateRef, atoms: Atoms) -> list[int]:
        """Metals coordinating this state's active site.

        The active POINT is the reactive triad's oxygen where the state
        carries one -- and ONLY a Volmer reaction endpoint does; see
        `triad_of` -- and otherwise the centroid of the recorded ordering
        locus, which is the operational clean-state definition. A state
        with neither has no defined active site and the descriptor is left
        undefined rather than centred on the cell, or on a bystander.

        The answer is cached per frozen state key.  This is execution-only
        memoization: it changes neither the active-site definition nor any
        descriptor value, but avoids repeating the O(N_metal^2) nearest
        metal-spacing search for every descriptor emitted for the same state.
        """
        from presage.ordering.geometry import minimum_image_distance

        cached = self._active_sites.get(ref.key)
        if isinstance(cached, Unavailable):
            raise Unavailable(str(cached))
        if cached is not None:
            return cached

        try:
            positions = atoms.get_positions()
            try:
                point = positions[self.triad_of(ref, atoms).oxygen]
            except Unavailable:
                indices = [
                    i
                    for i in self.ordering_locus_indices(ref.hypothesis)
                    if 0 <= i < len(atoms)
                ]
                if not indices:
                    raise Unavailable(
                        f"{ref.key!r} carries neither a reactive triad nor a recorded "
                        "ordering locus, so it has no defined active site"
                    ) from None
                point = np.mean([positions[i] for i in indices], axis=0)
            cutoff = nearest_metal_metal_A(atoms) * self.cutoff_factor
            cell = np.asarray(atoms.get_cell().array, dtype=float)
            resolved = [
                i
                for i in metal_index_list(atoms)
                if minimum_image_distance(cell, point, positions[i]) <= cutoff
            ]
        except Unavailable as exc:
            self._active_sites[ref.key] = exc
            raise

        self._active_sites[ref.key] = resolved
        return resolved

    def her_geometry(
        self, atoms: Atoms, top_indices: Sequence[int] | None, triad: Triad
    ) -> dict[str, float | None]:
        """The nine scalar HER-state quantities, about a GIVEN triad.

        The triad is passed in rather than re-derived so that every caller
        -- a single state, the two members of a reaction pair, an ordered
        state and its matched control -- is demonstrably talking about the
        same recorded atoms.
        """
        symbols = atoms.get_chemical_symbols()
        ni = [i for i, s in enumerate(symbols) if s == "Ni"]
        mo = [i for i, s in enumerate(symbols) if s == "Mo"]
        metals = metal_index_list(atoms)
        hydrogen = triad.transferring_hydrogen
        plane = (
            float(np.mean([atoms.get_positions()[i][2] for i in top_indices]))
            if top_indices
            else None
        )
        positions = atoms.get_positions()
        return {
            "v3_her_H_nearest_Ni_distance_A": min_distance_to(atoms, hydrogen, ni),
            "v3_her_H_nearest_Mo_distance_A": min_distance_to(atoms, hydrogen, mo),
            "v3_her_H_nearest_metal_distance_A": min_distance_to(
                atoms, hydrogen, metals
            ),
            "v3_her_O_nearest_Ni_distance_A": min_distance_to(atoms, triad.oxygen, ni),
            "v3_her_O_nearest_Mo_distance_A": min_distance_to(atoms, triad.oxygen, mo),
            "v3_her_O_nearest_metal_distance_A": min_distance_to(
                atoms, triad.oxygen, metals
            ),
            "v3_her_H_height_above_top_metal_plane_A": (
                None if plane is None else float(positions[hydrogen][2]) - plane
            ),
            "v3_her_O_height_above_top_metal_plane_A": (
                None if plane is None else float(positions[triad.oxygen][2]) - plane
            ),
            "v3_her_volmer_OH_distance_A": triad.oh_distance_A,
        }


def _require_one_transferring_atom(triads: Sequence[Triad], label: str) -> None:
    """Both sides of a paired geometry difference must name the SAME atom.

    Otherwise `g(final) - g(initial)` would subtract the distance of one
    hydrogen from the distance of a different one and report it as a
    change in the reaction coordinate.
    """
    atoms = {t.transferring_hydrogen for t in triads}
    if len(atoms) > 1:
        raise Refused(
            f"the two sides of this comparison ({label}) name different "
            f"transferring hydrogens {sorted(atoms)}; a paired geometry "
            "difference must follow one atom identity"
        )


def _recorded_swap_indices(hypothesis: Hypothesis) -> list[int]:
    structural = hypothesis.structural
    swaps = structural.get("swaps")
    if isinstance(swaps, list):
        return sorted(
            {int(v) for entry in swaps for v in (entry["ni_index"], entry["mo_index"])}
        )
    if "ni_index" in structural and "mo_index" in structural:
        return sorted({int(structural["ni_index"]), int(structural["mo_index"])})
    return []


def _strip_node_suffix(key: str | None) -> str | None:
    if key is None:
        return None
    for suffix in ("/relax", "/single_point", "/initial_sp"):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return key


class V3FullExtractor(V3SurfaceExtractors):
    """The HER-state geometry and environment-conditioned landscape groups."""

    # =====================================================================
    # Group: HER-state local geometry and solvation shifts (13)
    # =====================================================================

    def volmer_groups(self, state_key: str) -> list[Hypothesis]:
        return [
            self.index.hypotheses[k]
            for k in self.index.children(state_key)
            if self.index.hypotheses[k].family == "dry_volmer_pair"
        ]

    def water_groups(self, state_key: str) -> list[Hypothesis]:
        return [
            self.index.hypotheses[k]
            for k in self.index.children(state_key)
            if self.index.hypotheses[k].family == "explicit_water_precursor"
        ]

    def _volmer_delta(
        self, group: Hypothesis, roles: tuple[str, str]
    ) -> tuple[float, list[Rec]]:
        members = self.index.members(group.key)
        missing = set(roles) - set(members)
        if missing:
            raise Unavailable(f"{group.key!r} declares no {sorted(missing)} member")
        initial, initial_rec = self.index.energy_of(members[roles[0]])
        final, final_rec = self.index.energy_of(members[roles[1]])
        return final - initial, [initial_rec, final_rec]

    def extract_her_geometry(self) -> None:
        group = G_INTERFACE
        for ref in self.surface_states():
            if not ref.is_member or not str(ref.role).endswith(
                ("volmer_initial", "volmer_final")
            ):
                continue
            atoms = self.index.relaxed_atoms(ref.key)
            rec = self.index.relax(ref.key)
            columns = _state_columns(ref.hypothesis)
            columns["reaction_role"] = ref.role
            if atoms is None or rec is None:
                for name in HER_GEOMETRY_COMPONENTS:
                    self.out.emit(
                        name,
                        group=group,
                        key=ref.key,
                        scope="state",
                        status="unavailable",
                        reason=f"{ref.key!r} has no successful relaxed structure",
                        **columns,
                    )
                continue
            try:
                geometry = self.her_geometry(
                    atoms, self.top_indices(ref), self.triad_of(ref, atoms)
                )
            except Unavailable as exc:
                for name in HER_GEOMETRY_COMPONENTS:
                    self.out.emit(
                        name,
                        group=group,
                        key=ref.key,
                        scope="state",
                        status="unavailable",
                        reason=str(exc),
                        **columns,
                    )
                continue
            for name, value in geometry.items():
                if value is None:
                    self.out.emit(
                        name,
                        group=group,
                        key=ref.key,
                        scope="state",
                        status="unavailable",
                        reason=(
                            "the as-built top metal layer of this state's root slab "
                            "could not be resolved, so a height above it is undefined"
                        ),
                        **columns,
                    )
                    continue
                self.out.emit(
                    name,
                    group=group,
                    key=ref.key,
                    scope="state",
                    value=value,
                    sources=[rec],
                    task=rec.node.task_name,
                    **columns,
                )

        self._emit_her_pair_deltas()
        self._emit_environment_segregation()
        self._emit_solvated_minus_dry()

    def _emit_her_pair_deltas(self) -> None:
        group = G_INTERFACE
        for hypothesis in sorted(
            (
                h
                for h in self.index.hypotheses.values()
                if h.family in ("dry_volmer_pair", "explicit_water_precursor")
            ),
            key=lambda h: h.key,
        ):
            members = self.index.members(hypothesis.key)
            roles = (
                ("volmer_initial", "volmer_final")
                if hypothesis.family == "dry_volmer_pair"
                else ("solvated_volmer_initial", "solvated_volmer_final")
            )
            columns = _state_columns(hypothesis)
            for component in HER_GEOMETRY_COMPONENTS:

                def compute(
                    roles: tuple[str, str] = roles,
                    members: dict[str, str] = members,
                    component: str = component,
                    hypothesis: Hypothesis = hypothesis,
                ) -> dict[str, Any]:
                    if set(roles) - set(members):
                        raise Unavailable(
                            "this group declares no "
                            f"{sorted(set(roles) - set(members))} member, so a "
                            "final-minus-initial delta has no pair"
                        )
                    values: list[float] = []
                    sources: list[Rec] = []
                    triads: list[Triad] = []
                    for role in roles:
                        rec = self.index.relax(members[role])
                        atoms = self.index.relaxed_atoms(members[role])
                        if rec is None or atoms is None:
                            raise Unavailable(
                                f"the {role} member has no successful relaxed structure"
                            )
                        ref = StateRef(
                            members[role],
                            hypothesis,
                            role,
                            self.root_of(hypothesis.key),
                        )
                        triad = self.triad_of(ref, atoms)
                        triads.append(triad)
                        value = self.her_geometry(atoms, self.top_indices(ref), triad)[
                            component
                        ]
                        if value is None:
                            raise Unavailable(
                                f"{component} is undefined for the {role} member"
                            )
                        values.append(float(value))
                        sources.append(rec)
                    _require_one_transferring_atom(triads, members[roles[0]])
                    left = MatchContext(
                        members[roles[1]],
                        self.index.relaxed_atoms(members[roles[1]]),
                        sources[1].node.task_name,
                        reaction_role=roles[1],
                        volmer_pair_index=hypothesis.pair_index,
                        water_packing_index=hypothesis.packing_index,
                        environment=hypothesis.environment,
                        control_hypothesis_key=hypothesis.control_hypothesis_key,
                    )
                    right = MatchContext(
                        members[roles[0]],
                        self.index.relaxed_atoms(members[roles[0]]),
                        sources[0].node.task_name,
                        reaction_role=roles[1],
                        volmer_pair_index=hypothesis.pair_index,
                        water_packing_index=hypothesis.packing_index,
                        environment=hypothesis.environment,
                        control_hypothesis_key=hypothesis.control_hypothesis_key,
                    )
                    self.out.enforce(
                        "v3_her_geometry_final_minus_initial_delta", left, right
                    )
                    return {
                        "value": values[1] - values[0],
                        "sources": sources,
                        "reference_key": members[roles[0]],
                        "component": component,
                        "extra": {
                            "transferring_hydrogen_index": (
                                triads[0].transferring_hydrogen
                            ),
                            "reactive_triad_source": triads[0].source,
                        },
                    }

                self.out.attempt(
                    "v3_her_geometry_final_minus_initial_delta",
                    group=group,
                    key=hypothesis.key,
                    scope="pair",
                    compute=compute,
                    descriptor_name=(
                        f"v3_her_geometry_final_minus_initial_delta:{component}"
                    ),
                    component=component,
                    volmer_pair_index=hypothesis.pair_index,
                    water_packing_index=hypothesis.packing_index,
                    environment=hypothesis.environment,
                    **columns,
                )

    def _emit_environment_segregation(self) -> None:
        """`v3_dE_seg_O_covered_eV` and `v3_dE_seg_water_eV`, per matched state."""
        group = G_INTERFACE
        for parent in self.root_parents():
            for environment in self.environments_of(parent.key):
                name = (
                    "v3_dE_seg_O_covered_eV"
                    if environment.startswith("O_")
                    else "v3_dE_seg_water_eV"
                )
                try:
                    land = self.environment_landscape(parent, environment)
                except Unavailable as exc:
                    self.out.emit(
                        name,
                        group=group,
                        key=parent.key,
                        scope="parent",
                        status="unavailable",
                        reason=str(exc),
                        environment=environment,
                        **_parent_columns(parent),
                    )
                    continue
                for entry in land.states:
                    self._emit_matched_difference(
                        name,
                        group=group,
                        land=land,
                        entry=entry,
                        value=land.dE(entry),
                    )

    def _emit_matched_difference(
        self,
        contract_name: str,
        *,
        group: str,
        land: Landscape,
        entry: Entry,
        value: float,
        descriptor_name: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        columns = _state_columns(entry.hypothesis)

        def compute() -> dict[str, Any]:
            self.out.enforce(
                contract_name,
                self.match_context(entry),
                self.match_context(land.control),
            )
            return {
                "value": value,
                "sources": [entry.rec, land.control.rec],
                "reference_key": land.control.key,
                "task": entry.rec.node.task_name,
                "extra": extra,
            }

        self.out.attempt(
            contract_name,
            group=group,
            key=entry.key,
            scope="state",
            compute=compute,
            descriptor_name=descriptor_name,
            environment=land.environment,
            **columns,
        )

    def _emit_solvated_minus_dry(self) -> None:
        group = G_INTERFACE
        for water in sorted(
            (
                h
                for h in self.index.hypotheses.values()
                if h.family == "explicit_water_precursor"
            ),
            key=lambda h: h.key,
        ):
            columns = _state_columns(water)

            def compute(water: Hypothesis = water) -> dict[str, Any]:
                solvated, solvated_sources = self._volmer_delta(
                    water, ("solvated_volmer_initial", "solvated_volmer_final")
                )
                state_key = water.parent_key
                if state_key is None:
                    raise Unavailable(
                        f"{water.key!r} records no ordering state to match a dry "
                        "Volmer pair on"
                    )
                candidates = [
                    g
                    for g in self.volmer_groups(state_key)
                    if g.pair_index == water.pair_index
                ]
                if len(candidates) != 1:
                    raise Refused(
                        f"{state_key!r} has {len(candidates)} dry Volmer pairs at "
                        f"pair index {water.pair_index}; a solvated-minus-dry shift "
                        "needs exactly one matched dry pair"
                    )
                dry, dry_sources = self._volmer_delta(
                    candidates[0], ("volmer_initial", "volmer_final")
                )
                return {
                    "value": solvated - dry,
                    "sources": [*solvated_sources, *dry_sources],
                    "reference_key": candidates[0].key,
                    "extra": {
                        "dry_pair_hypothesis_key": candidates[0].key,
                        "volmer_pair_index": water.pair_index,
                        "water_packing_index": water.packing_index,
                    },
                }

            self.out.attempt(
                "v3_ddE_volmer_solvated_minus_dry_eV",
                group=group,
                key=water.key,
                scope="pair",
                compute=compute,
                environment=water.environment,
                volmer_pair_index=water.pair_index,
                water_packing_index=water.packing_index,
                **columns,
            )

    # =====================================================================
    # Group: environment-conditioned landscape and local geometry (27)
    # =====================================================================

    def extract_environment(self) -> None:
        print("[presage] Stage-F environment descriptors: state geometry", flush=True)
        self._emit_state_geometry()
        print("[presage] Stage-F environment descriptors: Volmer shifts", flush=True)
        self._emit_volmer_shifts()
        print(
            "[presage] Stage-F environment descriptors: environment landscapes",
            flush=True,
        )
        self._emit_environment_landscapes()
        print("[presage] Stage-F environment descriptors: complete", flush=True)

    def _emit_state_geometry(self) -> None:
        group = G_ENV
        refs = self.surface_states()
        print(
            f"[presage] environment state geometry: {len(refs)} relaxed states",
            flush=True,
        )
        for state_index, ref in enumerate(refs, start=1):
            if state_index == 1 or state_index % 1000 == 0:
                print(
                    f"[presage] environment state geometry: "
                    f"{state_index}/{len(refs)} states",
                    flush=True,
                )
            rec = self.index.relax(ref.key)
            atoms = self.index.relaxed_atoms(ref.key)
            columns = _state_columns(ref.hypothesis)
            columns["reaction_role"] = ref.role
            names = (
                "v3_active_site_local_NiMo_spacing_A",
                "v3_active_site_local_MoMo_spacing_A",
                "v3_active_site_local_metal_count",
                "v3_active_site_metal_displacement_A",
                "v3_top_layer_metal_areal_density_A2_inv",
                "v3_top_layer_rumpling_std_A",
                "v3_top_layer_rumpling_peak_to_peak_A",
            )
            if rec is None or atoms is None:
                for name in names:
                    self.out.emit(
                        name,
                        group=group,
                        key=ref.key,
                        scope="state",
                        status="unavailable",
                        reason=f"{ref.key!r} has no successful relaxed structure",
                        **columns,
                    )
                continue

            def site(ref: StateRef = ref, atoms: Atoms = atoms) -> list[int]:
                return self.active_site_metals(ref, atoms)

            def spacing(
                species: tuple[str, str],
                ref: StateRef = ref,
                atoms: Atoms = atoms,
                rec: Rec = rec,
            ) -> dict[str, Any]:
                from presage.ordering.geometry import minimum_image_distance

                metals = site(ref, atoms)
                if not metals:
                    raise Unavailable(
                        "no metal coordinates this state's active site within the "
                        "coordination cutoff"
                    )
                symbols = atoms.get_chemical_symbols()
                cell = np.asarray(atoms.get_cell().array, dtype=float)
                positions = atoms.get_positions()
                pairs = [
                    minimum_image_distance(cell, positions[i], positions[j])
                    for index, i in enumerate(metals)
                    for j in metals[index + 1 :]
                    if sorted((symbols[i], symbols[j])) == sorted(species)
                ]
                if not pairs:
                    raise Unavailable(
                        f"no {species[0]}-{species[1]} pair among the "
                        f"{len(metals)} metals coordinating this active site"
                    )
                return {
                    "value": float(np.mean(pairs)),
                    "sources": [rec],
                    "n_states": len(metals),
                }

            self.out.attempt(
                "v3_active_site_local_NiMo_spacing_A",
                group=group,
                key=ref.key,
                scope="state",
                compute=lambda: spacing(("Ni", "Mo")),
                **columns,
            )
            self.out.attempt(
                "v3_active_site_local_MoMo_spacing_A",
                group=group,
                key=ref.key,
                scope="state",
                compute=lambda: spacing(("Mo", "Mo")),
                **columns,
            )
            self.out.attempt(
                "v3_active_site_local_metal_count",
                group=group,
                key=ref.key,
                scope="state",
                compute=lambda rec=rec: {  # type: ignore[misc]
                    "value": float(len(site())),
                    "sources": [rec],
                },
                **columns,
            )

            def displacement(
                ref: StateRef = ref, atoms: Atoms = atoms, rec: Rec = rec
            ) -> dict[str, Any]:
                control = self.control_ref(ref)
                if control is None:
                    raise Unavailable(
                        f"{ref.key!r} records no matched parent control, so a "
                        "relaxed displacement has no reference"
                    )
                control_atoms = self.index.relaxed_atoms(control.key)
                control_rec = self.index.relax(control.key)
                if control_atoms is None or control_rec is None:
                    raise Unavailable(
                        f"the matched control {control.key!r} has no successful "
                        "relaxed structure"
                    )
                metals = site(ref, atoms)
                if not metals:
                    raise Unavailable(
                        "no metal coordinates this state's active site within the "
                        "coordination cutoff, so there is nothing to displace"
                    )
                if metal_index_list(atoms) != metal_index_list(control_atoms):
                    raise Refused(
                        "this state and its matched control do not share a metal "
                        "atom indexing (one of them adds or removes a metal), so "
                        "a per-atom displacement would compare different atoms"
                    )
                delta = np.asarray(
                    [
                        atoms.get_positions()[i] - control_atoms.get_positions()[i]
                        for i in metals
                    ],
                    dtype=float,
                )
                return {
                    "value": float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
                    "sources": [rec, control_rec],
                    "reference_key": control.key,
                    "n_states": len(metals),
                }

            self.out.attempt(
                "v3_active_site_metal_displacement_A",
                group=group,
                key=ref.key,
                scope="state",
                compute=displacement,
                **columns,
            )

            top = self.top_indices(ref)
            if not top:
                for name in (
                    "v3_top_layer_metal_areal_density_A2_inv",
                    "v3_top_layer_rumpling_std_A",
                    "v3_top_layer_rumpling_peak_to_peak_A",
                ):
                    self.out.emit(
                        name,
                        group=group,
                        key=ref.key,
                        scope="state",
                        status="unavailable",
                        reason=(
                            "the as-built top metal layer of this state's root slab "
                            "could not be resolved; it is never re-detected on a "
                            "relaxed, rumpled slab"
                        ),
                        **columns,
                    )
                continue
            area = in_plane_area_A2(atoms)
            std, peak = top_layer_z_stats(atoms, top)
            for name, value in (
                ("v3_top_layer_metal_areal_density_A2_inv", len(top) / area),
                ("v3_top_layer_rumpling_std_A", std),
                ("v3_top_layer_rumpling_peak_to_peak_A", peak),
            ):
                self.out.emit(
                    name,
                    group=group,
                    key=ref.key,
                    scope="state",
                    value=value,
                    sources=[rec],
                    task=rec.node.task_name,
                    n_states=len(top),
                    extra={"in_plane_area_A2": area},
                    **columns,
                )

    def _emit_volmer_shifts(self) -> None:
        group = G_ENV
        for volmer in sorted(
            (
                h
                for h in self.index.hypotheses.values()
                if h.family == "dry_volmer_pair"
            ),
            key=lambda h: h.key,
        ):
            columns = _state_columns(volmer)

            def dry(volmer: Hypothesis = volmer) -> dict[str, Any]:
                value, sources = self._volmer_delta(
                    volmer, ("volmer_initial", "volmer_final")
                )
                return {"value": value, "sources": sources}

            self.out.attempt(
                "v3_dE_volmer_dry_eV",
                group=group,
                key=volmer.key,
                scope="pair",
                compute=dry,
                volmer_pair_index=volmer.pair_index,
                **columns,
            )

            def ordering(volmer: Hypothesis = volmer) -> dict[str, Any]:
                control_key = volmer.control_hypothesis_key
                control = self.index.hypotheses.get(control_key or "")
                if control is None:
                    raise Unavailable(
                        f"{volmer.key!r} records no matched parent-control Volmer "
                        "pair, so an ordering-induced shift has no reference"
                    )
                ordered, ordered_sources = self._volmer_delta(
                    volmer, ("volmer_initial", "volmer_final")
                )
                reference, reference_sources = self._volmer_delta(
                    control, ("volmer_initial", "volmer_final")
                )
                members = self.index.members(volmer.key)
                control_members = self.index.members(control.key)
                for role in ("volmer_initial", "volmer_final"):
                    self.out.enforce(
                        "v3_ddE_volmer_ordering_eV",
                        MatchContext(
                            volmer.key,
                            self.index.relaxed_atoms(members[role]),
                            "oc25",
                            ordering_state_role=volmer.ordering_state_role,
                            control_hypothesis_key=volmer.control_hypothesis_key,
                            environment=volmer.environment,
                            reaction_role=role,
                            volmer_pair_index=volmer.pair_index,
                            water_packing_index=volmer.packing_index,
                        ),
                        MatchContext(
                            control.key,
                            self.index.relaxed_atoms(control_members[role]),
                            "oc25",
                            ordering_state_role=control.ordering_state_role,
                            environment=control.environment,
                            reaction_role=role,
                            volmer_pair_index=control.pair_index,
                            water_packing_index=control.packing_index,
                        ),
                    )
                return {
                    "value": ordered - reference,
                    "sources": [*ordered_sources, *reference_sources],
                    "reference_key": control.key,
                }

            self.out.attempt(
                "v3_ddE_volmer_ordering_eV",
                group=group,
                key=volmer.key,
                scope="pair",
                compute=ordering,
                volmer_pair_index=volmer.pair_index,
                **columns,
            )

            for component in HER_GEOMETRY_COMPONENTS:

                def geometry_delta(
                    volmer: Hypothesis = volmer, component: str = component
                ) -> dict[str, Any]:
                    control_key = volmer.control_hypothesis_key
                    control = self.index.hypotheses.get(control_key or "")
                    if control is None:
                        raise Unavailable(
                            f"{volmer.key!r} records no matched parent control"
                        )
                    members = self.index.members(volmer.key)
                    control_members = self.index.members(control.key)
                    values: list[float] = []
                    sources: list[Rec] = []
                    triads: list[Triad] = []
                    for holder, holder_members in (
                        (volmer, members),
                        (control, control_members),
                    ):
                        role = "volmer_final"
                        member_key = holder_members.get(role)
                        if member_key is None:
                            raise Unavailable(f"{holder.key!r} declares no {role}")
                        atoms = self.index.relaxed_atoms(member_key)
                        rec = self.index.relax(member_key)
                        if atoms is None or rec is None:
                            raise Unavailable(
                                f"{member_key!r} has no successful relaxed structure"
                            )
                        ref = StateRef(
                            member_key, holder, role, self.root_of(holder.key)
                        )
                        triad = self.triad_of(ref, atoms)
                        triads.append(triad)
                        value = self.her_geometry(atoms, self.top_indices(ref), triad)[
                            component
                        ]
                        if value is None:
                            raise Unavailable(
                                f"{component} is undefined for {member_key!r}"
                            )
                        values.append(float(value))
                        sources.append(rec)
                    _require_one_transferring_atom(triads, volmer.key)
                    self.out.enforce(
                        "v3_her_geometry_ordered_minus_parent_delta",
                        MatchContext(
                            volmer.key,
                            self.index.relaxed_atoms(members["volmer_final"]),
                            "oc25",
                            ordering_state_role=volmer.ordering_state_role,
                            control_hypothesis_key=volmer.control_hypothesis_key,
                            environment=volmer.environment,
                            reaction_role="volmer_final",
                            volmer_pair_index=volmer.pair_index,
                            water_packing_index=volmer.packing_index,
                        ),
                        MatchContext(
                            control.key,
                            self.index.relaxed_atoms(control_members["volmer_final"]),
                            "oc25",
                            ordering_state_role=control.ordering_state_role,
                            environment=control.environment,
                            reaction_role="volmer_final",
                            volmer_pair_index=control.pair_index,
                            water_packing_index=control.packing_index,
                        ),
                    )
                    return {
                        "value": values[0] - values[1],
                        "sources": sources,
                        "reference_key": control.key,
                        "component": component,
                    }

                self.out.attempt(
                    "v3_her_geometry_ordered_minus_parent_delta",
                    group=group,
                    key=volmer.key,
                    scope="pair",
                    compute=geometry_delta,
                    descriptor_name=(
                        f"v3_her_geometry_ordered_minus_parent_delta:{component}"
                    ),
                    component=component,
                    volmer_pair_index=volmer.pair_index,
                    **columns,
                )

    def _emit_environment_landscapes(self) -> None:
        group = G_ENV
        for parent in self.root_parents():
            parent_columns = _parent_columns(parent)
            try:
                clean = self.clean_landscape(parent)
            except Unavailable:
                clean = None
            for environment in self.environments_of(parent.key):
                try:
                    land = self.environment_landscape(parent, environment)
                except Unavailable as exc:
                    for name in _ENV_PARENT_SCOPE:
                        self.out.emit(
                            name,
                            group=group,
                            key=parent.key,
                            scope="parent",
                            status="unavailable",
                            reason=str(exc),
                            environment=environment,
                            **parent_columns,
                        )
                    continue
                self._emit_env_per_state(land, clean)
                self._emit_env_statistics(land, clean)
                self._emit_env_thermal(land)

    def _state_of_env(self, entry: Entry) -> str | None:
        """The CLEAN ordering state one environment state was built on."""
        return entry.hypothesis.parent_key

    def _emit_env_per_state(self, land: Landscape, clean: Landscape | None) -> None:
        group = G_ENV
        area = in_plane_area_A2(land.control.atoms)
        clean_by_state = (
            {e.key: clean.dE(e) for e in clean.states} if clean is not None else {}
        )
        for entry in land.states:
            self._emit_matched_difference(
                "v3_dE_order_env_eV",
                group=group,
                land=land,
                entry=entry,
                value=land.dE(entry),
            )
            self._emit_matched_difference(
                "v3_dE_order_per_area_env_eV_per_A2",
                group=group,
                land=land,
                entry=entry,
                value=land.dE(entry) / (2.0 * area),
                extra={"in_plane_area_A2": area, "surfaces_per_slab": 2},
            )
            state_key = self._state_of_env(entry)
            columns = _state_columns(entry.hypothesis)
            if state_key is None or state_key not in clean_by_state:
                for name in (
                    "v3_ddE_order_env_eV",
                    "v3_ddE_seg_O_eV"
                    if (land.environment or "").startswith("O_")
                    else "v3_ddE_seg_water_eV",
                ):
                    self.out.emit(
                        name,
                        group=group,
                        key=entry.key,
                        scope="state",
                        status="unavailable",
                        reason=(
                            "the CLEAN ordering energy of the state this "
                            "environment was built on is not available, so the "
                            "environment-induced shift has no clean baseline"
                        ),
                        environment=land.environment,
                        **columns,
                    )
                continue
            value = land.dE(entry) - clean_by_state[state_key]
            self._emit_matched_difference(
                "v3_ddE_order_env_eV",
                group=group,
                land=land,
                entry=entry,
                value=value,
                extra={"clean_state_hypothesis_key": state_key},
            )
            self._emit_matched_difference(
                "v3_ddE_seg_O_eV"
                if (land.environment or "").startswith("O_")
                else "v3_ddE_seg_water_eV",
                group=group,
                land=land,
                entry=entry,
                value=value,
                extra={"clean_state_hypothesis_key": state_key},
            )

    def _emit_env_statistics(self, land: Landscape, clean: Landscape | None) -> None:
        group = G_ENV
        columns = _parent_columns(land.parent)
        deltas = land.deltas
        area = in_plane_area_A2(land.control.atoms)
        common: dict[str, Any] = {
            "environment": land.environment,
            "n_states": len(deltas),
            "sources": land.sources,
            **columns,
        }
        for measure in _DISPERSION_MEASURES:
            self.out.emit(
                f"v3_ordering_dispersion_{measure}_env_eV",
                group=group,
                key=land.parent.key,
                scope="parent",
                value=DISTRIBUTION_STATS[measure](deltas),
                **common,
            )
        self.out.emit(
            "v3_ordering_range_env_eV",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=float(np.max(deltas) - np.min(deltas)),
            **common,
        )
        self.out.emit(
            "v3_ordering_min_env_eV",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=float(np.min(deltas)),
            **common,
        )
        self.out.emit(
            "v3_ordering_max_env_eV",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=float(np.max(deltas)),
            **common,
        )

        matched = self._matched_clean(land, clean)
        if matched is None:
            for measure in _DISPERSION_MEASURES:
                self.out.emit(
                    "v3_ordering_dispersion_shift_env_eV",
                    group=group,
                    key=land.parent.key,
                    scope="parent",
                    status="unavailable",
                    reason=(
                        "no clean ordering state of this parent matches the "
                        "environment-conditioned set, so a dispersion SHIFT has "
                        "no like-for-like baseline"
                    ),
                    descriptor_name=f"v3_ordering_dispersion_shift_env_eV:{measure}",
                    component=measure,
                    environment=land.environment,
                    **columns,
                )
            for name in (
                "v3_ordering_landscape_area_normalized_dispersion_shift_env_eV_per_A2",
                "v3_ordering_preference_reversal_count_env",
                "v3_ordering_preference_reversal_fraction_env",
            ):
                self.out.emit(
                    name,
                    group=group,
                    key=land.parent.key,
                    scope="parent",
                    status="unavailable",
                    reason=(
                        "no clean ordering state of this parent matches the "
                        "environment-conditioned set"
                    ),
                    environment=land.environment,
                    **columns,
                )
            return
        env_values, clean_values = matched
        for measure in _DISPERSION_MEASURES:
            self.out.emit(
                "v3_ordering_dispersion_shift_env_eV",
                group=group,
                key=land.parent.key,
                scope="parent",
                value=DISTRIBUTION_STATS[measure](env_values)
                - DISTRIBUTION_STATS[measure](clean_values),
                descriptor_name=f"v3_ordering_dispersion_shift_env_eV:{measure}",
                component=measure,
                environment=land.environment,
                n_states=len(env_values),
                sources=land.sources,
                **columns,
            )
        self.out.emit(
            "v3_ordering_landscape_area_normalized_dispersion_shift_env_eV_per_A2",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=(float(np.std(env_values)) - float(np.std(clean_values)))
            / (2.0 * area),
            environment=land.environment,
            n_states=len(env_values),
            sources=land.sources,
            extra={"in_plane_area_A2": area, "surfaces_per_slab": 2},
            **columns,
        )
        reversals = int(np.sum(np.sign(env_values) != np.sign(clean_values)))
        self.out.emit(
            "v3_ordering_preference_reversal_count_env",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=float(reversals),
            environment=land.environment,
            n_states=len(env_values),
            sources=land.sources,
            **columns,
        )
        self.out.emit(
            "v3_ordering_preference_reversal_fraction_env",
            group=group,
            key=land.parent.key,
            scope="parent",
            value=reversals / len(env_values),
            environment=land.environment,
            n_states=len(env_values),
            sources=land.sources,
            **columns,
        )

    def _matched_clean(
        self, land: Landscape, clean: Landscape | None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """The env and clean deltas over exactly the SAME ordering states."""
        if clean is None:
            return None
        clean_by_state = {e.key: clean.dE(e) for e in clean.states}
        pairs = [
            (land.dE(entry), clean_by_state[state])
            for entry in land.states
            if (state := self._state_of_env(entry)) is not None
            and state in clean_by_state
        ]
        if not pairs:
            return None
        return (
            np.asarray([p[0] for p in pairs], dtype=float),
            np.asarray([p[1] for p in pairs], dtype=float),
        )

    def _emit_env_thermal(self, land: Landscape) -> None:
        group = G_ENV
        columns = _parent_columns(land.parent)
        sampled = land.sampled
        energies = [e.energy for e in sampled]
        for temperature in self.index.temperatures_K:
            weights = boltzmann_weights(energies, temperature)
            self.out.emit(
                "v3_sampled_N_eff_env_T",
                group=group,
                key=land.parent.key,
                scope="parent",
                value=effective_state_count(weights),
                sources=land.sources,
                temperature_K=temperature,
                environment=land.environment,
                n_states=len(sampled),
                **columns,
            )
            self.out.emit(
                "v3_sampled_ordering_expectation_env_T_eV",
                group=group,
                key=land.parent.key,
                scope="parent",
                value=float(
                    np.sum(weights * (np.asarray(energies) - float(np.min(energies))))
                ),
                sources=land.sources,
                temperature_K=temperature,
                environment=land.environment,
                n_states=len(sampled),
                **columns,
            )


# --- Column helpers ---------------------------------------------------------


def _parent_columns(parent: Hypothesis) -> dict[str, Any]:
    return {
        "facet_label": parent.facet_label,
        "lattice": parent.lattice,
        "nominal_x_Mo": parent.x_Mo,
    }


def _state_columns(state: Hypothesis) -> dict[str, Any]:
    return {
        "facet_label": state.facet_label,
        "lattice": state.lattice,
        "nominal_x_Mo": state.x_Mo,
        "swap_class": state.swap_class,
    }


_CLEAN_PARENT_SCOPE: tuple[str, ...] = (
    *(f"v3_ordering_dE_relaxed_{stat}_eV" for stat in DISTRIBUTION_STATS),
    "v3_ordering_favorable_fraction",
    "v3_ordering_unfavorable_fraction",
    *(f"v3_class_{c}_dE_relaxed_mean_eV" for c in _SWAP_CLASSES),
    "v3_vertical_ordering_std_eV",
    "v3_lateral_ordering_std_eV",
    "v3_lateral_to_vertical_dispersion_ratio",
    "v3_ordering_landscape_area_normalized_std_eV_per_A2",
    "v3_ordering_landscape_area_normalized_range_eV_per_A2",
    "v3_sampled_N_eff_T",
    "v3_sampled_ordering_energy_expectation_T_eV",
    "v3_sampled_top_layer_Mo_enrichment_T",
    "v3_sampled_depth_profile_T",
    "v3_dE_coop_abs_mean_eV",
)

_ENV_PARENT_SCOPE: tuple[str, ...] = (
    *(f"v3_ordering_dispersion_{m}_env_eV" for m in _DISPERSION_MEASURES),
    "v3_ordering_range_env_eV",
    "v3_ordering_min_env_eV",
    "v3_ordering_max_env_eV",
    "v3_ordering_dispersion_shift_env_eV",
    "v3_ordering_landscape_area_normalized_dispersion_shift_env_eV_per_A2",
    "v3_ordering_preference_reversal_count_env",
    "v3_ordering_preference_reversal_fraction_env",
    "v3_sampled_N_eff_env_T",
    "v3_sampled_ordering_expectation_env_T_eV",
)


# --- The registry: every computable declaration, and who implements it ------

OWNED_BY_GROUP: dict[str, tuple[str, ...]] = {
    G_CLEAN: (
        *_CLEAN_PARENT_SCOPE,
        "v3_dE_relaxed_eV",
        "v3_dE_seg_clean_eV",
        "v3_dE_order_per_area_eV_per_A2",
        "v3_dE_coop_relaxed_eV",
        "v3_within_layout_ordering_variance_eV2",
        "v3_between_layout_ordering_variance_eV2",
    ),
    G_IMPOSED: (
        "v3_dE_imposed_eV",
        "v3_relaxation_recovery_eV",
        "v3_relaxation_recovery_mean_eV",
        "v3_dE_coop_imposed_eV",
    ),
    G_ENDPOINT: ("v3_vacancy_migration_endpoint_asymmetry_eV",),
    G_NEB: (
        "v3_vacancy_migration_forward_barrier_eV",
        "v3_vacancy_migration_reverse_barrier_eV",
        "v3_migration_mobility_forward_proxy_M_T",
        "v3_migration_mobility_reverse_proxy_M_T",
        "v3_migration_mobility_forward_median_T",
        "v3_migration_mobility_reverse_median_T",
        "v3_migration_mobility_forward_min_T",
        "v3_migration_mobility_reverse_min_T",
        "v3_migration_mobility_forward_spread_T",
        "v3_migration_mobility_reverse_spread_T",
        "v3_migration_mobility_forward_rate_limiting_barrier_eV",
        "v3_migration_mobility_reverse_rate_limiting_barrier_eV",
        "v3_oxygen_conditioned_barrier_shift_forward_eV",
        "v3_oxygen_conditioned_barrier_shift_reverse_eV",
        "v3_oxygen_conditioned_mobility_ratio_forward_T",
        "v3_oxygen_conditioned_mobility_ratio_reverse_T",
    ),
    G_BULK: (
        "v3_E_distortion_penalty_eV_per_atom",
        "v3_E_recoverability_eV_per_atom",
        "v3_distortion_penalty_mean_eV_per_atom",
        "v3_distortion_penalty_spread_eV_per_atom",
        "v3_distortion_penalty_by_mode_eV_per_atom",
        "v3_recoverability_mean_eV_per_atom",
    ),
    G_INTERFACE: (
        *HER_GEOMETRY_COMPONENTS,
        "v3_her_geometry_final_minus_initial_delta",
        "v3_dE_seg_O_covered_eV",
        "v3_dE_seg_water_eV",
        "v3_ddE_volmer_solvated_minus_dry_eV",
    ),
    G_ENV: (
        "v3_active_site_local_NiMo_spacing_A",
        "v3_active_site_local_MoMo_spacing_A",
        "v3_active_site_local_metal_count",
        "v3_active_site_metal_displacement_A",
        "v3_top_layer_metal_areal_density_A2_inv",
        "v3_top_layer_rumpling_std_A",
        "v3_top_layer_rumpling_peak_to_peak_A",
        "v3_dE_order_env_eV",
        "v3_ddE_order_env_eV",
        "v3_dE_order_per_area_env_eV_per_A2",
        "v3_ddE_seg_O_eV",
        "v3_ddE_seg_water_eV",
        "v3_dE_volmer_dry_eV",
        "v3_ddE_volmer_ordering_eV",
        "v3_her_geometry_ordered_minus_parent_delta",
        *_ENV_PARENT_SCOPE,
    ),
}

GROUP_RUNNERS: dict[str, str] = {
    G_CLEAN: "extract_clean_landscape",
    G_IMPOSED: "extract_imposed",
    G_ENDPOINT: "extract_endpoint_asymmetry",
    G_NEB: "extract_neb",
    G_BULK: "extract_bulk",
    G_INTERFACE: "extract_her_geometry",
    G_ENV: "extract_environment",
}

DEFAULT_COORDINATION_CUTOFF_FACTOR = 1.2


def implemented_descriptors() -> set[str]:
    return {name for names in OWNED_BY_GROUP.values() for name in names}


def validate_coverage(index: V3Index) -> None:
    """Every computable declaration must have an implementation. Loudly.

    A declared descriptor that quietly produces no rows is impossible to
    tell apart from one whose inputs were missing, so the two are never
    allowed to look the same: an unimplemented declaration stops the
    extraction instead of shrinking the table.
    """
    declared = {
        str(d["name"])
        for d in index.contract["descriptors"]
        if str(d.get("availability", "computed")) == "computed"
    }
    undefined = {
        str(d["name"])
        for d in index.contract["descriptors"]
        if str(d.get("availability")) == "undefined_without_reference"
    }
    implemented = implemented_descriptors()
    missing = sorted(declared - implemented)
    if missing:
        raise V3ExtractionError(
            f"{len(missing)} computable v3 descriptor(s) are declared in the "
            f"frozen contract but have no implementation: {missing}"
        )
    invented = sorted(implemented - declared)
    if invented:
        raise V3ExtractionError(
            f"the extractor implements {len(invented)} descriptor(s) the frozen "
            f"contract does not declare: {invented}"
        )
    overlap = sorted(implemented & undefined)
    if overlap:
        raise V3ExtractionError(
            f"{overlap} are declared undefined_without_reference but the "
            "extractor claims to compute them"
        )
    duplicated = [
        name
        for name, count in Counter(
            name for names in OWNED_BY_GROUP.values() for name in names
        ).items()
        if count > 1
    ]
    if duplicated:
        raise V3ExtractionError(
            f"these descriptors are owned by more than one group: {sorted(duplicated)}"
        )


def plan_declared_groups(index: V3Index) -> dict[str, tuple[str, ...]]:
    """`descriptor_group -> declared names`, from the FROZEN Stage-F nodes."""
    declared: dict[str, tuple[str, ...]] = {}
    for rec in index.by_id.values():
        if rec.node.node_kind != "descriptor_extract":
            continue
        params = rec.node.workflow_params
        declared[str(params["descriptor_group"])] = tuple(
            str(n) for n in params.get("descriptor_names", [])
        )
    return declared


def validate_group_assignment(index: V3Index) -> None:
    """The plan's own Stage-F groups must match what this extractor owns."""
    declared = plan_declared_groups(index)
    for group, names in sorted(declared.items()):
        owned = OWNED_BY_GROUP.get(group)
        if owned is None:
            raise V3ExtractionError(
                f"the frozen plan declares a descriptor group this extractor does "
                f"not implement: {group!r}"
            )
        if set(names) != set(owned):
            raise V3ExtractionError(
                f"descriptor group {group!r} declares {sorted(set(names))} but this "
                f"extractor owns {sorted(set(owned))}"
            )


# --- Entry point ------------------------------------------------------------


def _resolve_surface_config(plan_root: Path, base: Path) -> tuple[Any, float, str]:
    """The inherited PR4 surface config and the frozen coordination cutoff."""
    from presage.ensemble.surface.config import load_surface_ensemble_config
    from presage.ordering.config import load_ordering_config

    manifest = store.read_manifest(plan_root)
    config_path = Path(str(manifest.get("config_path", "")))
    if not config_path.is_absolute():
        config_path = base / config_path
    if not config_path.is_file():
        return None, DEFAULT_COORDINATION_CUTOFF_FACTOR, "default_frozen_value"
    ordering_config = load_ordering_config(config_path)
    surface_path = ordering_config.inherits.surface_ensemble_config
    if not surface_path.is_absolute():
        surface_path = base / surface_path
    surface = (
        load_surface_ensemble_config(surface_path) if surface_path.is_file() else None
    )
    return (
        surface,
        float(ordering_config.single_swaps.coordination_cutoff_factor),
        str(config_path),
    )


def extract_v3_descriptors(
    *,
    plan_root: Path,
    results_root: Path,
    groups: tuple[str, ...] | None = None,
    surface_config: Any = None,
    coordination_cutoff_factor: float | None = None,
    base: Path | None = None,
    aggregate: bool = True,
) -> dict[str, Any]:
    """Extract the frozen v3 contract from whatever v3 results exist.

    `groups` restricts extraction to one Stage-F descriptor group. Each
    group is written as an IMMUTABLE artifact under
    `descriptors_v3/groups/<slug>/`; no group ever reads or rewrites
    another's bytes, so the seven Stage-F nodes can run in any order AND
    concurrently without losing each other's rows or issues.

    `aggregate` then merges every group artifact present into the
    canonical tables. A Stage-F WORKER passes `aggregate=False` -- it is
    the one caller that can run concurrently with another group, and the
    canonical tables are assembled afterwards by the terminal execution
    audit (or by a manual full extraction) instead.
    """
    index = V3Index(plan_root=plan_root, results_root=results_root)
    validate_coverage(index)
    validate_group_assignment(index)

    cutoff_source = "caller"
    if surface_config is None or coordination_cutoff_factor is None:
        resolved, factor, source = _resolve_surface_config(
            plan_root, base or Path.cwd()
        )
        if surface_config is None:
            surface_config = resolved
        if coordination_cutoff_factor is None:
            coordination_cutoff_factor = factor
            cutoff_source = source

    emitter = Emitter(index)
    extractor = V3FullExtractor(
        index=index,
        emitter=emitter,
        surface_config=surface_config,
        coordination_cutoff_factor=coordination_cutoff_factor,
    )
    declared = plan_declared_groups(index)
    selected = tuple(groups) if groups else tuple(sorted(declared or OWNED_BY_GROUP))
    unknown = [g for g in selected if g not in GROUP_RUNNERS]
    if unknown:
        raise V3ExtractionError(f"unknown v3 descriptor group(s): {sorted(unknown)}")
    for group in selected:
        getattr(extractor, GROUP_RUNNERS[group])()

    _emit_undefined(emitter, selected)
    report = _write(
        output_root=results_root / DESCRIPTORS_DIRNAME,
        index=index,
        rows=emitter.rows,
        issues=emitter.issues,
        selected=selected,
        plan_root=plan_root,
        results_root=results_root,
        coordination_cutoff_factor=float(coordination_cutoff_factor),
        cutoff_source=cutoff_source,
        surface_config_available=surface_config is not None,
    )
    if aggregate:
        merged = aggregate_group_artifacts(
            plan_root=plan_root, results_root=results_root
        )
        return {**merged, "groups_extracted_this_pass": sorted(selected)}
    return report


def _emit_undefined(emitter: Emitter, selected: tuple[str, ...]) -> None:
    """The two declared-but-undefined descriptors, recorded as such.

    They are written once, with the clean-landscape group, so the table
    always SAYS they were deliberately not computed rather than leaving a
    reader to infer it from their absence.
    """
    if G_CLEAN not in selected:
        return
    for definition in emitter.index.contract["descriptors"]:
        if str(definition.get("availability")) != "undefined_without_reference":
            continue
        emitter.emit(
            str(definition["name"]),
            group=G_CLEAN,
            key="aggregate/undefined",
            scope="campaign",
            status="unavailable",
            reason=str(definition.get("unavailable_reason") or "declared undefined"),
        )


# --- Writing: immutable per-group artifacts, then one deterministic merge --
#
# THE RACE THIS REMOVES. Several Stage-F descriptor nodes can share one
# execution wave. Whether they also share one array task is BUNDLE SIZE,
# which is execution policy: with `cpu_materialize` bundled they run
# sequentially, with `bundle_size: 1` they run concurrently. A writer that
# read the shared table, filtered its own group out and rewrote the whole
# thing would therefore lose another group's rows whenever the scheduler
# happened to overlap them -- making the descriptor output depend on
# Slurm bundling, which is not allowed to touch results.
#
# So a Stage-F worker writes ONLY its own group's directory and never
# reads or rewrites another group's bytes. One deterministic aggregation
# then merges whatever group artifacts exist, in stable group order, into
# the canonical tables. That merge is a pure function of the group
# artifacts, so the final canonical bytes cannot depend on the order the
# groups happened to run in.
GROUPS_DIRNAME = "groups"
DESCRIPTORS_CSV = "descriptors.csv"
DESCRIPTORS_PARQUET = "descriptors.parquet"
ISSUES_CSV = "extraction_issues.csv"
EXTRACTION_MANIFEST = "extraction_manifest.json"

_SORT_COLUMNS: tuple[str, ...] = (
    "descriptor_group",
    "descriptor_name",
    "hypothesis_key",
    "temperature_K",
    "layer_index",
    "component",
    "reference_hypothesis_key",
)


def group_slug(group: str) -> str:
    """A stable, filesystem-safe directory name for one descriptor group."""
    return re.sub(r"[^0-9A-Za-z._-]+", "_", group)


def _check_slugs_are_unique() -> None:
    slugs = {group_slug(g): g for g in OWNED_BY_GROUP}
    if len(slugs) != len(OWNED_BY_GROUP):  # pragma: no cover - fixed group set
        raise V3ExtractionError(
            "two descriptor groups collapse onto one directory slug; group "
            "artifacts would overwrite each other"
        )


def _atomic_replace(path: Path, write: Callable[[Path], Any]) -> None:
    """Write via a temp file in the same directory, then `os.replace`.

    A reader never sees a half-written table, and a crash leaves either
    the previous file or the new one -- never a truncated one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():  # pragma: no cover - only on a failed write
            tmp.unlink()


def _sorted_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=list(V3DescriptorRow.model_fields))
    columns = [c for c in _SORT_COLUMNS if c in frame.columns]
    return frame.sort_values(columns, na_position="first").reset_index(drop=True)


def _write_tables(root: Path, frame: pd.DataFrame, issue_frame: pd.DataFrame) -> None:
    ordered = _sorted_frame(frame)
    _atomic_replace(root / DESCRIPTORS_CSV, lambda p: ordered.to_csv(p, index=False))
    _atomic_replace(
        root / DESCRIPTORS_PARQUET, lambda p: ordered.to_parquet(p, index=False)
    )
    _atomic_replace(root / ISSUES_CSV, lambda p: issue_frame.to_csv(p, index=False))


# The three data files a group artifact must carry, hashed at write time
# and re-verified at aggregation so "immutable artifact" is an integrity
# statement rather than a directory convention.
ARTIFACT_DATA_FILES: tuple[str, ...] = (
    DESCRIPTORS_CSV,
    DESCRIPTORS_PARQUET,
    ISSUES_CSV,
)


class GroupArtifactRefused(Exception):
    """This group's artifact is not trustworthy and is not merged."""


def _artifact_hashes(directory: Path) -> dict[str, str]:
    from presage.ingest.hashing import sha256_file

    return {
        name: sha256_file(directory / name)
        for name in ARTIFACT_DATA_FILES
        if (directory / name).is_file()
    }


def _load_group_artifact(
    *,
    directory: Path,
    group: str,
    plan_hash: str,
    contract_version: int,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """One group's artifact, or a refusal explaining why it is not usable.

    A group counts as PRESENT only when its artifact is internally
    coherent: the manifest parses and names this very group, it was
    produced against this plan and this contract version, all three data
    files exist with the content hashes the manifest recorded, and every
    row in the table really belongs to this group. Anything short of that
    is refused rather than half-merged, because a canonical table that is
    quietly missing a group's rows is indistinguishable from one where
    that group had nothing to say.
    """
    from presage.ingest.hashing import sha256_file

    manifest_path = directory / EXTRACTION_MANIFEST
    if not manifest_path.is_file():
        raise GroupArtifactRefused(f"no {EXTRACTION_MANIFEST} under {directory}")
    try:
        payload: dict[str, Any] = json.loads(manifest_path.read_text())
    except ValueError as exc:
        raise GroupArtifactRefused(f"unreadable group manifest: {exc}") from exc

    recorded_group = payload.get("descriptor_group")
    if recorded_group != group:
        raise GroupArtifactRefused(
            f"the manifest in {directory.name}/ names descriptor group "
            f"{recorded_group!r}, not {group!r}"
        )
    if payload.get("plan_manifest_sha256") != plan_hash:
        raise GroupArtifactRefused(
            "the group artifact was extracted against a different frozen "
            f"plan ({payload.get('plan_manifest_sha256')} != {plan_hash})"
        )
    if int(payload.get("descriptor_contract_version", -1)) != contract_version:
        raise GroupArtifactRefused(
            "the group artifact was extracted against descriptor contract "
            f"version {payload.get('descriptor_contract_version')}, not "
            f"{contract_version}"
        )
    absent = [n for n in ARTIFACT_DATA_FILES if not (directory / n).is_file()]
    if absent:
        raise GroupArtifactRefused(
            f"the group artifact is missing {absent}; a manifest without its "
            "tables is not a usable artifact"
        )
    expected = payload.get("artifact_sha256")
    if not isinstance(expected, dict) or set(expected) != set(ARTIFACT_DATA_FILES):
        raise GroupArtifactRefused(
            "the group manifest records no content hashes for its data "
            "files, so the artifact cannot be shown to be intact"
        )
    drifted = [
        name
        for name in ARTIFACT_DATA_FILES
        if sha256_file(directory / name) != expected[name]
    ]
    if drifted:
        raise GroupArtifactRefused(
            f"these group artifact files changed after they were written: {drifted}"
        )

    rows = pd.read_csv(directory / DESCRIPTORS_CSV)
    if not rows.empty:
        foreign = sorted(set(rows["descriptor_group"]) - {group})
        if foreign:
            raise GroupArtifactRefused(
                f"the artifact of group {group!r} contains rows belonging to "
                f"{foreign}; a group artifact must hold only its own rows"
            )
    issues = pd.read_csv(directory / ISSUES_CSV)
    return payload, rows, issues


def aggregate_group_artifacts(*, plan_root: Path, results_root: Path) -> dict[str, Any]:
    """Merge every per-group artifact into the canonical tables. ONCE.

    Deterministic by construction: the group directories are read in
    sorted order, each group's rows are concatenated, and the result is
    sorted on a fixed key. Whatever order the Stage-F nodes ran in, the
    same set of group artifacts produces byte-identical canonical output.

    This ASSEMBLES; it computes no descriptor and repairs no science,
    which is why the terminal execution audit is allowed to run it. Every
    group artifact is validated for internal coherence first (see
    `_load_group_artifact`); anything that fails is REFUSED and named,
    never merged and never silently counted as present.
    """
    output_root = results_root / DESCRIPTORS_DIRNAME
    groups_root = output_root / GROUPS_DIRNAME
    plan_hash = store.manifest_sha256(plan_root)
    contract = json.loads((plan_root / store.CONTRACT_JSON).read_text())
    contract_version = int(contract["descriptor_contract_version"])
    declared = sorted(
        {
            str(node.workflow_params["descriptor_group"])
            for node in campaign_store.read_nodes(plan_root)
            if node.node_kind == "descriptor_extract"
        }
    ) or sorted(OWNED_BY_GROUP)

    frames: list[pd.DataFrame] = []
    issue_frames: list[pd.DataFrame] = []
    present: list[str] = []
    refused: dict[str, str] = {}
    group_manifests: dict[str, Any] = {}

    for group in declared:
        directory = groups_root / group_slug(group)
        if not directory.exists():
            # Never ran. Reported as MISSING, which is distinct from a
            # group that ran and produced something untrustworthy.
            continue
        try:
            payload, rows, issues = _load_group_artifact(
                directory=directory,
                group=group,
                plan_hash=plan_hash,
                contract_version=contract_version,
            )
        except GroupArtifactRefused as exc:
            refused[group] = str(exc)
            continue
        if not rows.empty:
            frames.append(rows)
        if not issues.empty:
            issue_frames.append(issues)
        present.append(group)
        group_manifests[group] = payload

    frame = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=list(V3DescriptorRow.model_fields))
    )
    issue_frame = (
        pd.concat(issue_frames, ignore_index=True)
        if issue_frames
        else pd.DataFrame(columns=list(V3ExtractionIssue.model_fields))
    )
    _write_tables(output_root, frame, issue_frame)

    ordered = _sorted_frame(frame)
    status_counts = (
        Counter(str(s) for s in ordered["status"]) if not ordered.empty else {}
    )
    base: dict[str, Any] = next(iter(group_manifests.values()), {})
    manifest: dict[str, Any] = {
        key: value
        for key, value in base.items()
        if key
        not in {
            # Per-GROUP identity and integrity fields: meaningless, and
            # actively misleading, on the merged canonical manifest.
            "descriptor_group",
            "descriptor_group_slug",
            "artifact_sha256",
            "artifact_data_files",
            "groups_extracted_this_pass",
            "n_rows",
            "n_computed",
            "n_unavailable",
            "n_refused",
            "n_issues",
            "by_contract_descriptor",
            "extracted_at",
            "output_root",
        }
    }
    manifest.update(
        {
            "extraction_schema_version": V3_EXTRACTION_SCHEMA_VERSION,
            "descriptor_contract_version": contract_version,
            "aggregated_at": datetime.now(UTC).isoformat(),
            "campaign_kind": "ordering_landscape_v3",
            "plan_root": str(plan_root),
            "plan_manifest_sha256": plan_hash,
            "results_root": str(results_root),
            "aggregation": (
                "deterministic merge of per-group artifacts under "
                f"{DESCRIPTORS_DIRNAME}/{GROUPS_DIRNAME}/; assembles already "
                "computed rows, computes no descriptor and repairs nothing"
            ),
            "groups_declared": declared,
            "groups_present": present,
            "group_artifact_sha256": {
                group: payload.get("artifact_sha256")
                for group, payload in sorted(group_manifests.items())
            },
            "groups_missing": [g for g in declared if g not in present],
            "groups_refused": refused,
            "n_groups_declared": len(declared),
            "n_groups_present": len(present),
            "groups_extracted": present,
            "n_rows": int(len(ordered)),
            "n_computed": int(status_counts.get("computed", 0)),
            "n_unavailable": int(status_counts.get("unavailable", 0)),
            "n_refused": int(status_counts.get("refused", 0)),
            "n_issues": int(len(issue_frame)),
            "by_contract_descriptor": (
                dict(
                    sorted(
                        Counter(
                            str(n) for n in ordered["contract_descriptor_name"]
                        ).items()
                    )
                )
                if not ordered.empty
                else {}
            ),
        }
    )
    _atomic_replace(
        output_root / EXTRACTION_MANIFEST,
        lambda p: p.write_text(json.dumps(manifest, indent=2, sort_keys=True)),
    )
    return {**manifest, "output_root": output_root}


def _write(
    *,
    output_root: Path,
    index: V3Index,
    rows: list[V3DescriptorRow],
    issues: list[V3ExtractionIssue],
    selected: tuple[str, ...],
    plan_root: Path,
    results_root: Path,
    coordination_cutoff_factor: float,
    cutoff_source: str,
    surface_config_available: bool,
) -> dict[str, Any]:
    """Write THIS pass's groups as immutable per-group artifacts.

    Nothing outside `groups/<slug>/` is touched, so two Stage-F workers
    running concurrently cannot lose each other's rows or each other's
    issues. The canonical tables are produced by
    `aggregate_group_artifacts`.
    """
    _check_slugs_are_unique()
    frame = pd.DataFrame([row.model_dump(mode="json") for row in rows])
    issue_frame = pd.DataFrame([issue.model_dump(mode="json") for issue in issues])
    if issue_frame.empty:
        issue_frame = pd.DataFrame(columns=list(V3ExtractionIssue.model_fields))

    written: list[dict[str, Any]] = []
    for group in sorted(selected):
        directory = output_root / GROUPS_DIRNAME / group_slug(group)
        directory.mkdir(parents=True, exist_ok=True)
        rows_here = (
            frame[frame["descriptor_group"] == group]
            if not frame.empty
            else pd.DataFrame(columns=list(V3DescriptorRow.model_fields))
        )
        issues_here = (
            issue_frame[issue_frame.get("descriptor_group", group) == group]
            if "descriptor_group" in issue_frame.columns
            else issue_frame
        )
        # Tables first, THEN the manifest that hashes them: the manifest
        # is the artifact's completion marker, and it can only claim
        # hashes for bytes that are already on disk.
        _write_tables(directory, rows_here, issues_here)
        written.append(
            _group_manifest(
                directory=directory,
                index=index,
                group=group,
                frame=_sorted_frame(rows_here),
                issue_frame=issues_here,
                plan_root=plan_root,
                results_root=results_root,
                coordination_cutoff_factor=coordination_cutoff_factor,
                cutoff_source=cutoff_source,
                surface_config_available=surface_config_available,
            )
        )
    totals: Counter[str] = Counter()
    for entry in written:
        for key in ("n_rows", "n_computed", "n_unavailable", "n_refused"):
            totals[key] += int(entry[key])
    summary: dict[str, Any] = dict(written[0]) if written else {}
    summary.update(
        {
            **{
                key: int(totals[key])
                for key in ("n_rows", "n_computed", "n_unavailable", "n_refused")
            },
            "groups_extracted_this_pass": sorted(selected),
            "groups_extracted": sorted(selected),
            "group_artifact_roots": [str(e["output_root"]) for e in written],
            "output_root": output_root,
        }
    )
    return summary


def _group_manifest(
    *,
    directory: Path,
    index: V3Index,
    group: str,
    frame: pd.DataFrame,
    issue_frame: pd.DataFrame,
    plan_root: Path,
    results_root: Path,
    coordination_cutoff_factor: float,
    cutoff_source: str,
    surface_config_available: bool,
) -> dict[str, Any]:
    status_counts = Counter(str(s) for s in frame["status"]) if not frame.empty else {}
    manifest = {
        "extraction_schema_version": V3_EXTRACTION_SCHEMA_VERSION,
        "descriptor_contract_version": int(
            index.contract["descriptor_contract_version"]
        ),
        "extracted_at": datetime.now(UTC).isoformat(),
        "campaign_kind": "ordering_landscape_v3",
        "plan_root": str(plan_root),
        "plan_manifest_sha256": store.manifest_sha256(plan_root),
        "results_root": str(results_root),
        # This manifest describes ONE group's immutable artifact. The
        # canonical, merged view is written by `aggregate_group_artifacts`,
        # which is the only thing allowed to touch the shared tables.
        "descriptor_group": group,
        "descriptor_group_slug": group_slug(group),
        # Content hashes of the three data files written just above, so
        # aggregation can prove the artifact is the one this manifest
        # describes rather than trusting the directory.
        "artifact_sha256": _artifact_hashes(directory),
        "artifact_data_files": list(ARTIFACT_DATA_FILES),
        "groups_extracted_this_pass": [group],
        "groups_extracted": [group],
        "n_issues": int(len(issue_frame)),
        "n_rows": int(len(frame)),
        "n_computed": int(status_counts.get("computed", 0)),
        "n_unavailable": int(status_counts.get("unavailable", 0)),
        "n_refused": int(status_counts.get("refused", 0)),
        "n_contract_descriptors_declared": len(index.contract["descriptors"]),
        "n_contract_descriptors_implemented": len(implemented_descriptors()),
        "by_contract_descriptor": (
            dict(
                sorted(
                    Counter(str(n) for n in frame["contract_descriptor_name"]).items()
                )
            )
            if not frame.empty
            else {}
        ),
        "thermal_accessibility_temperatures_K": list(index.temperatures_K),
        "sampled_state_set": (
            "the parent control plus that parent's planned SINGLE-swap states, "
            "per parent and per environment. Double swaps are deliberately "
            "excluded: they are planned sparsely, so including them would make "
            "N_eff and the sampled expectations depend on how deeply each "
            "parent happened to be enumerated."
        ),
        # Mobility aggregates pool ONLY within one physically matched group.
        "mobility_group_axes": list(MOBILITY_GROUP_AXES),
        "mobility_pools_migrating_species": False,
        "mobility_pools_mechanisms": False,
        "migration_event_identity_axes": list(MIGRATION_EVENT_IDENTITY_AXES),
        "coordination_cutoff_factor": coordination_cutoff_factor,
        "coordination_cutoff_source": cutoff_source,
        "active_site_definition": (
            "OPERATIONAL LOCALITY, not an experimentally identified catalytic "
            "site: the reactive triad's oxygen where the state is a Volmer "
            "REACTION ENDPOINT, otherwise the centroid of the state's "
            "RECORDED ordering/swap locus (inherited from its ordering "
            "ancestor where the state itself records none), with the metals "
            "inside the declared deterministic coordination cutoff above. A "
            "`solvated_clean` state is NOT a reaction endpoint, so its "
            "spectator water is never taken as an active site. No claim is "
            "made that this is where the measured reaction occurs."
        ),
        "surface_ensemble_config_available": surface_config_available,
        "reactive_triad_identity_rule": TRIAD_IDENTITY_RULE,
        "reactive_triad_roles_allowed": sorted(_reactive_volmer_roles()),
        "reactive_triad_read_from_non_reaction_members": False,
        "transferring_hydrogen_chosen_by_relaxed_distance": False,
        "barrier_source": "calculated_neb_path_image_energies",
        "area_normalization": "(E_ordered - E_parent) / (2 * in-plane cell area)",
        "cross_task_energy_differences_allowed": False,
        "outcome_files_read": False,
        "recipe_bridge_values_computed": False,
        "policy": (
            "Every energy difference is same-task, same-composition, same-cell. "
            "Every environment-conditioned comparison is checked against the "
            "plan's own machine-readable matching_policy before it is formed. "
            "Barriers come from the calculated NEB path. Nothing is fabricated: "
            "a missing input is an `unavailable` row and a failed match is a "
            "`refused` row. The recipe-bridge layer stays DECLARATIVE -- no "
            "bridge value is computed here."
        ),
    }
    _atomic_replace(
        directory / EXTRACTION_MANIFEST,
        lambda p: p.write_text(json.dumps(manifest, indent=2, sort_keys=True)),
    )
    return {**manifest, "output_root": directory}


def _reactive_volmer_roles() -> frozenset[str]:
    from presage.ordering.materialize import REACTIVE_VOLMER_ROLES

    return REACTIVE_VOLMER_ROLES
