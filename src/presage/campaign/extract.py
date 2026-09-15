"""Stage F: extracting the frozen descriptors from completed results.

`presage.campaign.descriptors` declares WHAT may be computed and under what
safety class. This module actually computes it, from the authoritative
on-disk record: the campaign plan, each node's `node_result.json`, the PR2
calculation outputs and the produced production `PortableStructure`s.

THREE RULES, ENFORCED AT EXTRACTION TIME, NOT JUST DECLARED:

1. An OC25 energy is never subtracted from an OMat energy. Every energy
   difference goes through `_require` checks that compare the two source
   nodes' tasks first and REFUSE (a recorded row, not a silent skip) when
   they differ.
2. Same-composition / same-cell requirements are re-verified against the
   actual produced structures, not assumed from the plan.
3. Nothing is fabricated. A descriptor whose inputs did not succeed is
   emitted with `status="unavailable"` and a reason; one whose inputs are
   incompatible is emitted with `status="refused"` and the violation.

Output (long form, one row per descriptor per hypothesis):

    <results_root>/descriptors/
        descriptors.csv
        descriptors.parquet
        extraction_manifest.json
        extraction_issues.csv
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from pydantic import BaseModel, ConfigDict

from presage.campaign import store
from presage.campaign.config import ProductionCampaignConfig
from presage.campaign.descriptors import (
    DESCRIPTOR_CONTRACT_VERSION,
    UNDEFINED_DESCRIPTORS,
    DescriptorDefinition,
    all_descriptors,
)
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.status import NodeResult, read_node_result
from presage.structures.identity import STRUCTURE_ID_PRECISION_A
from presage.structures.model import PortableStructure, portable_to_ase

EXTRACTION_SCHEMA_VERSION = 1
DESCRIPTORS_DIRNAME = "descriptors"

DESCRIPTOR_GROUPS: tuple[str, ...] = ("bulk", "oc25_reference", "surface", "neb")


class DescriptorRow(BaseModel):
    """One extracted (or deliberately unextracted) descriptor value."""

    model_config = ConfigDict(extra="forbid")

    descriptor_name: str
    contract_descriptor_name: str
    descriptor_group: str
    hypothesis_key: str
    status: str  # computed | unavailable | refused
    value: float | None = None
    units: str
    safety_class: str
    task: str | None = None
    stage: str = "F"
    source_node_ids_json: str = "[]"
    source_calculation_ids_json: str = "[]"
    reference_ids_json: str = "[]"
    reference_hypothesis_key: str | None = None
    family: str | None = None
    subtype: str | None = None
    facet_label: str | None = None
    nominal_x_Mo: float | None = None
    reason: str | None = None
    extra_json: str | None = None


class ExtractionIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_code: str
    severity: str
    message: str
    descriptor_name: str | None = None
    hypothesis_key: str | None = None


class _Refused(Exception):
    """A compatibility rule refused this descriptor. Recorded, never hidden."""


@dataclass
class _Record:
    """One plan node joined with whatever result exists on disk."""

    node: WorkflowNodeSpec
    result: NodeResult | None

    @property
    def ok(self) -> bool:
        return self.result is not None and self.result.state == "success"

    @property
    def energy(self) -> float | None:
        return self.result.energy_eV if self.result is not None else None

    @property
    def task(self) -> str | None:
        return self.node.task_name

    @property
    def calculation_id(self) -> str | None:
        return self.result.resolved_calculation_id if self.result else None


class _Index:
    """Plan + results, with lazily loaded production structures."""

    def __init__(self, nodes: list[WorkflowNodeSpec], results_root: Path) -> None:
        self.results_root = results_root
        self.records: dict[str, _Record] = {
            node.node_id: _Record(node, read_node_result(results_root, node.node_id))
            for node in nodes
        }
        self.by_key: dict[str, _Record] = {
            record.node.hypothesis_key: record for record in self.records.values()
        }
        self._atoms: dict[str, Atoms | None] = {}

    def of_kind(self, *kinds: str) -> list[_Record]:
        return [r for r in self.records.values() if r.node.node_kind in kinds]

    def atoms(self, record: _Record) -> Atoms | None:
        """The production structure this node produced, if any."""
        node_id = record.node.node_id
        if node_id in self._atoms:
            return self._atoms[node_id]
        loaded: Atoms | None = None
        result = record.result
        if result is not None and result.produced_structure_ids:
            path = (
                self.results_root
                / "nodes"
                / node_id
                / "structures"
                / f"{result.produced_structure_ids[0]}.json"
            )
            if path.is_file():
                loaded = portable_to_ase(
                    PortableStructure.model_validate_json(path.read_text())
                )
        self._atoms[node_id] = loaded
        return loaded

    def _structure_labels(self, record: _Record) -> dict[str, str]:
        if record.result is None or not record.result.diagnostics_json:
            return {}
        payload = json.loads(record.result.diagnostics_json)
        labels = payload.get("structure_labels") or {}
        return {str(k): str(v) for k, v in labels.items()}

    def start_atoms(self, record: _Record) -> Atoms | None:
        """The structure `record`'s OWN materialization produced FOR IT.

        A materialization node can produce several labelled members at once
        (a dry Volmer initial/final pair, a solvated clean/initial/final
        set): the relaxed child must be compared against its own starting
        geometry, never against whichever member happens to be listed
        first. Mirrors `runner.resolve_node_input`'s label-based lookup so
        the two never disagree about which structure a node consumed.
        """
        materialization = self.materialization_of(record)
        if materialization is None or materialization.result is None:
            return None
        result = materialization.result
        if not result.produced_structure_ids:
            return None
        labels = self._structure_labels(materialization)
        wanted_key = record.node.hypothesis_key.rsplit("/", 1)[0]
        structure_id: str | None = labels.get(wanted_key)
        if structure_id is None and len(result.produced_structure_ids) == 1:
            structure_id = result.produced_structure_ids[0]
        if structure_id is None:
            # A multi-member materialization with no label for this child:
            # never silently guess the first member.
            return None
        path = (
            self.results_root
            / "nodes"
            / materialization.node.node_id
            / "structures"
            / f"{structure_id}.json"
        )
        if not path.is_file():
            return None
        return portable_to_ase(PortableStructure.model_validate_json(path.read_text()))

    def n_atoms(self, record: _Record) -> int | None:
        atoms = self.atoms(record)
        if atoms is not None:
            return len(atoms)
        return record.node.estimated_atoms

    def upstream(self, record: _Record) -> list[_Record]:
        return [
            self.records[node_id]
            for node_id in record.node.upstream_node_ids
            if node_id in self.records
        ]

    def parent_relax(self, record: _Record) -> _Record | None:
        """The relaxed production parent behind a derived relaxation.

        relax -> its materialization -> the parent relaxation that fed it.
        """
        for materialize in self.upstream(record):
            if materialize.node.workflow_kind != "materialize":
                continue
            for parent in self.upstream(materialize):
                if parent.node.node_kind.endswith("_relax"):
                    return parent
        return None

    def materialization_of(self, record: _Record) -> _Record | None:
        for upstream in self.upstream(record):
            if upstream.node.workflow_kind == "materialize":
                return upstream
        return None

    def diagnostics(self, record: _Record) -> dict[str, Any]:
        if record.result is None or not record.result.diagnostics_json:
            return {}
        payload: dict[str, Any] = json.loads(record.result.diagnostics_json)
        return payload


# --- Compatibility guards --------------------------------------------------


def _require_same_task(a: _Record, b: _Record) -> None:
    """THE hard rule: never difference across UMA tasks."""
    if a.task != b.task:
        raise _Refused(
            f"cross-task energy difference refused: {a.node.node_kind} is "
            f"{a.task!r} but {b.node.node_kind} is {b.task!r}. An OC25 energy "
            "is never subtracted from an OMat energy."
        )


def _require_same_composition(a: Atoms | None, b: Atoms | None) -> None:
    if a is None or b is None:
        raise _Refused("a required production structure is missing")
    if sorted(a.get_atomic_numbers()) != sorted(b.get_atomic_numbers()):
        raise _Refused(
            "elemental compositions differ; this descriptor is only defined "
            "between structures of identical composition"
        )


def _require_same_cell(a: Atoms | None, b: Atoms | None) -> None:
    if a is None or b is None:
        raise _Refused("a required production structure is missing")
    if not np.allclose(
        a.get_cell().array,
        b.get_cell().array,
        atol=STRUCTURE_ID_PRECISION_A,
        rtol=0.0,
    ):
        raise _Refused(
            "cells differ by more than the PR2 structure precision; this "
            "descriptor is only defined at fixed cell"
        )


def _require_energies(*records: _Record) -> list[float]:
    values: list[float] = []
    for record in records:
        if not record.ok or record.energy is None:
            raise _Refused(
                f"{record.node.node_kind} ({record.node.hypothesis_key}) has no "
                "successful energy"
            )
        values.append(float(record.energy))
    return values


def _added_stoichiometry(child: Atoms | None, parent: Atoms | None) -> dict[str, int]:
    if child is None or parent is None:
        raise _Refused("a required production structure is missing")
    delta = Counter(child.get_chemical_symbols())
    delta.subtract(Counter(parent.get_chemical_symbols()))
    added = {symbol: count for symbol, count in delta.items() if count}
    if any(count < 0 for count in added.values()):
        raise _Refused(
            f"the derived structure REMOVES atoms ({added}); a raw attachment "
            "energy is only defined for an addition"
        )
    return dict(sorted(added.items()))


# --- Row construction ------------------------------------------------------


class _Emitter:
    def __init__(self) -> None:
        self.rows: list[DescriptorRow] = []
        self.issues: list[ExtractionIssue] = []
        self._definitions = {d.name: d for d in all_descriptors()}

    def definition(self, name: str) -> DescriptorDefinition:
        return self._definitions[name]

    def emit(
        self,
        *,
        contract_name: str,
        group: str,
        record: _Record,
        value: float | None = None,
        status: str = "computed",
        descriptor_name: str | None = None,
        sources: list[_Record] | None = None,
        references: list[str] | None = None,
        reference_key: str | None = None,
        reason: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        definition = self.definition(contract_name)
        node = record.node
        source_records = sources or [record]
        self.rows.append(
            DescriptorRow(
                descriptor_name=descriptor_name or contract_name,
                contract_descriptor_name=contract_name,
                descriptor_group=group,
                hypothesis_key=node.hypothesis_key,
                status=status,
                value=value,
                units=definition.units,
                safety_class=definition.safety_class,
                task=node.task_name,
                source_node_ids_json=json.dumps(
                    sorted(r.node.node_id for r in source_records)
                ),
                source_calculation_ids_json=json.dumps(
                    sorted(r.calculation_id for r in source_records if r.calculation_id)
                ),
                reference_ids_json=json.dumps(sorted(references or [])),
                reference_hypothesis_key=reference_key,
                family=node.family,
                subtype=node.subtype,
                facet_label=node.facet_label,
                nominal_x_Mo=node.nominal_x_Mo,
                reason=reason,
                extra_json=json.dumps(extra, sort_keys=True) if extra else None,
            )
        )

    def attempt(
        self,
        *,
        contract_name: str,
        group: str,
        record: _Record,
        compute: Any,
        descriptor_name: str | None = None,
    ) -> None:
        """Run one descriptor computation, recording refusals as rows.

        A refusal is a FIRST-CLASS result: the reviewer must be able to see
        that a descriptor was deliberately not computed and exactly why.
        """
        try:
            payload = compute()
        except _Refused as exc:
            self.emit(
                contract_name=contract_name,
                group=group,
                record=record,
                status="refused",
                descriptor_name=descriptor_name,
                reason=str(exc),
            )
            return
        if payload is None:
            return
        self.emit(
            contract_name=contract_name,
            group=group,
            record=record,
            descriptor_name=descriptor_name,
            **payload,
        )


# --- Bulk descriptors (OMat) ----------------------------------------------


def _bulk_metadata(bulk_root: Path | None) -> pd.DataFrame | None:
    if bulk_root is None:
        return None
    path = bulk_root / "structures.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path)


def _extract_bulk(index: _Index, emitter: _Emitter, bulk_root: Path | None) -> None:
    group = "bulk"
    relax = {
        str(r.node.source_bulk_structure_id): r
        for r in index.of_kind("bulk_relax")
        if r.node.source_bulk_structure_id
    }
    single_point = {
        str(r.node.source_bulk_structure_id): r
        for r in index.of_kind("bulk_initial_single_point")
        if r.node.source_bulk_structure_id
    }
    melt_post = {
        str(r.node.source_bulk_structure_id): r
        for r in index.of_kind("melt_post_relax")
        if r.node.source_bulk_structure_id
    }
    metadata = _bulk_metadata(bulk_root)
    meta_by_id: dict[str, dict[str, Any]] = {}
    if metadata is not None:
        meta_by_id = {
            str(row["structure_id"]): row for row in metadata.to_dict("records")
        }

    def per_atom(record: _Record) -> float:
        energies = _require_energies(record)
        n = index.n_atoms(record)
        if not n:
            raise _Refused("atom count unavailable for a per-atom descriptor")
        return energies[0] / n

    # A: absolute relaxed energy per atom.
    for structure_id, record in sorted(relax.items()):
        emitter.attempt(
            contract_name="omat_relaxed_energy_eV_per_atom",
            group=group,
            record=record,
            compute=lambda record=record: {"value": per_atom(record)},
        )

        # B: relaxation energy release (same structure, same task).
        sp = single_point.get(structure_id)
        if sp is None:
            continue

        def release(record: _Record = record, sp: _Record = sp) -> dict[str, Any]:
            _require_same_task(sp, record)
            initial, relaxed = _require_energies(sp, record)
            n = index.n_atoms(record)
            if not n:
                raise _Refused("atom count unavailable")
            return {
                "value": (initial - relaxed) / n,
                "sources": [sp, record],
            }

        name = (
            "omat_distortion_recoverability_eV_per_atom"
            if record.node.family == "distorted"
            else "omat_relaxation_release_eV_per_atom"
        )
        emitter.attempt(contract_name=name, group=group, record=record, compute=release)

    # C: elemental mixing proxy against the relaxed OMat endpoints.
    endpoints: dict[str, _Record] = {}
    for structure_id, record in relax.items():
        if record.node.family != "elemental_reference":
            continue
        subtype = str(meta_by_id.get(structure_id, {}).get("subtype", "")) or str(
            record.node.subtype or ""
        )
        if "Ni" in subtype:
            endpoints["Ni"] = record
        elif "Mo" in subtype:
            endpoints["Mo"] = record

    for _structure_id, record in sorted(relax.items()):
        if record.node.family == "elemental_reference":
            continue

        def mixing(record: _Record = record) -> dict[str, Any]:
            if {"Ni", "Mo"} - set(endpoints):
                raise _Refused(
                    "the relaxed OMat elemental endpoints are not both available"
                )
            for endpoint in endpoints.values():
                _require_same_task(endpoint, record)
            e_ni = per_atom(endpoints["Ni"])
            e_mo = per_atom(endpoints["Mo"])
            x = record.node.nominal_x_Mo
            if x is None:
                raise _Refused("composition unknown")
            return {
                "value": per_atom(record) - (1.0 - x) * e_ni - x * e_mo,
                "sources": [record, endpoints["Ni"], endpoints["Mo"]],
                "references": [
                    endpoints["Ni"].node.node_id,
                    endpoints["Mo"].node.node_id,
                ],
                "extra": {
                    "e_Ni_fcc_omat_eV_per_atom": e_ni,
                    "e_Mo_bcc_omat_eV_per_atom": e_mo,
                    "not_a_hull_energy": True,
                },
            }

        emitter.attempt(
            contract_name="omat_elemental_mixing_energy_eV_per_atom",
            group=group,
            record=record,
            compute=mixing,
        )

    _extract_lattice_preference(index, emitter, relax, meta_by_id)
    _extract_reference_relative(index, emitter, relax, melt_post, meta_by_id)


def _grouped_sqs(
    relax: dict[str, _Record], meta_by_id: dict[str, dict[str, Any]]
) -> dict[tuple[str, float], list[_Record]]:
    grouped: dict[tuple[str, float], list[_Record]] = {}
    for structure_id, record in relax.items():
        meta = meta_by_id.get(structure_id)
        if meta is None or str(meta.get("family")) != "sqs":
            continue
        key = (str(meta.get("lattice_family")), round(float(meta["target_x_Mo"]), 8))
        grouped.setdefault(key, []).append(record)
    return grouped


def _extract_lattice_preference(
    index: _Index,
    emitter: _Emitter,
    relax: dict[str, _Record],
    meta_by_id: dict[str, dict[str, Any]],
) -> None:
    """fcc-vs-bcc and ordered-vs-disordered, at one exact composition."""
    group = "bulk"
    if not meta_by_id:
        return
    grouped = _grouped_sqs(relax, meta_by_id)

    def mean_spread(records: list[_Record]) -> tuple[float, float, list[_Record]]:
        values: list[float] = []
        used: list[_Record] = []
        for record in records:
            if not record.ok or record.energy is None:
                continue
            n = index.n_atoms(record)
            if not n:
                continue
            values.append(float(record.energy) / n)
            used.append(record)
        if not values:
            raise _Refused("no successfully relaxed SQS replicate at this composition")
        spread = max(values) - min(values) if len(values) > 1 else 0.0
        return float(np.mean(values)), spread, used

    compositions = {x for (_lattice, x) in grouped}
    for x_Mo in sorted(compositions):
        fcc = grouped.get(("fcc", x_Mo), [])
        bcc = grouped.get(("bcc", x_Mo), [])
        if not fcc or not bcc:
            continue
        anchor = fcc[0]

        def preference(
            fcc: list[_Record] = fcc, bcc: list[_Record] = bcc
        ) -> dict[str, Any]:
            for record in (*fcc, *bcc):
                _require_same_task(fcc[0], record)
            fcc_mean, fcc_spread, fcc_used = mean_spread(fcc)
            bcc_mean, bcc_spread, bcc_used = mean_spread(bcc)
            return {
                "value": fcc_mean - bcc_mean,
                "sources": [*fcc_used, *bcc_used],
                "extra": {
                    "fcc_mean_eV_per_atom": fcc_mean,
                    "fcc_spread_eV_per_atom": fcc_spread,
                    "fcc_replicates_used": len(fcc_used),
                    "bcc_mean_eV_per_atom": bcc_mean,
                    "bcc_spread_eV_per_atom": bcc_spread,
                    "bcc_replicates_used": len(bcc_used),
                },
            }

        emitter.attempt(
            contract_name="omat_fcc_vs_bcc_preference_eV_per_atom",
            group=group,
            record=anchor,
            compute=preference,
        )

    # Ordered vs disordered at the ordered phases' own compositions.
    for structure_id, record in sorted(relax.items()):
        meta = meta_by_id.get(structure_id)
        if meta is None or str(meta.get("family")) != "ordered":
            continue
        x_Mo = round(float(meta["target_x_Mo"]), 8)
        disordered = [r for (lat, x), rs in grouped.items() if x == x_Mo for r in rs]
        if not disordered:
            continue

        def ordered_vs(
            record: _Record = record,
            disordered: list[_Record] = disordered,
            x_Mo: float = x_Mo,
        ) -> dict[str, Any]:
            for other in disordered:
                _require_same_task(record, other)
            mean, spread, used = mean_spread(disordered)
            energies = _require_energies(record)
            n = index.n_atoms(record)
            if not n:
                raise _Refused("atom count unavailable")
            return {
                "value": energies[0] / n - mean,
                "sources": [record, *used],
                "references": [r.node.node_id for r in used],
                "extra": {
                    "disordered_mean_eV_per_atom": mean,
                    "disordered_spread_eV_per_atom": spread,
                    "x_Mo": x_Mo,
                },
            }

        emitter.attempt(
            contract_name="omat_ordered_vs_disordered_preference_eV_per_atom",
            group=group,
            record=record,
            compute=ordered_vs,
        )


def _best_crystalline_reference(
    index: _Index,
    relax: dict[str, _Record],
    meta_by_id: dict[str, dict[str, Any]],
    x_Mo: float,
) -> tuple[_Record, float] | None:
    """Lowest-energy successfully relaxed crystalline hypothesis at x_Mo."""
    best: tuple[_Record, float] | None = None
    for structure_id, record in relax.items():
        meta = meta_by_id.get(structure_id)
        family = str(meta.get("family")) if meta else str(record.node.family or "")
        if family not in ("sqs", "ordered", "elemental_reference"):
            continue
        composition = (
            round(float(meta["target_x_Mo"]), 8)
            if meta
            else (record.node.nominal_x_Mo or -1.0)
        )
        if abs(composition - x_Mo) > 1e-8:
            continue
        if not record.ok or record.energy is None:
            continue
        n = index.n_atoms(record)
        if not n:
            continue
        value = float(record.energy) / n
        if best is None or value < best[1]:
            best = (record, value)
    return best


def _extract_reference_relative(
    index: _Index,
    emitter: _Emitter,
    relax: dict[str, _Record],
    melt_post: dict[str, _Record],
    meta_by_id: dict[str, dict[str, Any]],
) -> None:
    """Distortion penalty and melt-quench excess, vs a named reference."""
    group = "bulk"

    for structure_id, record in sorted(relax.items()):
        meta = meta_by_id.get(structure_id)
        family = str(meta.get("family")) if meta else str(record.node.family or "")
        if family != "distorted":
            continue
        x_Mo = (
            round(float(meta["target_x_Mo"]), 8) if meta else record.node.nominal_x_Mo
        )

        def penalty(record: _Record = record, x_Mo: Any = x_Mo) -> dict[str, Any]:
            if x_Mo is None:
                raise _Refused("composition unknown")
            reference = _best_crystalline_reference(index, relax, meta_by_id, x_Mo)
            if reference is None:
                raise _Refused(
                    f"no successfully relaxed crystalline reference at x_Mo={x_Mo}"
                )
            reference_record, reference_per_atom = reference
            _require_same_task(record, reference_record)
            energies = _require_energies(record)
            n = index.n_atoms(record)
            if not n:
                raise _Refused("atom count unavailable")
            return {
                "value": energies[0] / n - reference_per_atom,
                "sources": [record, reference_record],
                "references": [reference_record.node.node_id],
                "reference_key": reference_record.node.hypothesis_key,
                "extra": {"reference_eV_per_atom": reference_per_atom},
            }

        emitter.attempt(
            contract_name="omat_distortion_relaxation_penalty_eV_per_atom",
            group=group,
            record=record,
            compute=penalty,
        )

    for _structure_id, record in sorted(melt_post.items()):
        x_Mo = record.node.nominal_x_Mo

        def excess(record: _Record = record, x_Mo: Any = x_Mo) -> dict[str, Any]:
            if x_Mo is None:
                raise _Refused("composition unknown")
            reference = _best_crystalline_reference(index, relax, meta_by_id, x_Mo)
            if reference is None:
                raise _Refused(
                    f"no successfully relaxed crystalline reference at x_Mo={x_Mo}"
                )
            reference_record, reference_per_atom = reference
            _require_same_task(record, reference_record)
            energies = _require_energies(record)
            n = index.n_atoms(record)
            if not n:
                raise _Refused("atom count unavailable")
            return {
                "value": energies[0] / n - reference_per_atom,
                "sources": [record, reference_record],
                "references": [reference_record.node.node_id],
                "reference_key": reference_record.node.hypothesis_key,
                "extra": {
                    "selected_crystalline_reference": (
                        reference_record.node.hypothesis_key
                    ),
                    "reference_eV_per_atom": reference_per_atom,
                    "label": "melt_quenched_candidate",
                },
            }

        emitter.attempt(
            contract_name="omat_melt_quench_excess_energy_eV_per_atom",
            group=group,
            record=record,
            compute=excess,
        )


# --- OC25 reference track --------------------------------------------------


def _extract_oc25_reference(index: _Index, emitter: _Emitter) -> None:
    for record in sorted(
        index.of_kind("oc25_bulk_reference_single_point"),
        key=lambda r: r.node.hypothesis_key,
    ):

        def proxy(record: _Record = record) -> dict[str, Any]:
            energies = _require_energies(record)
            n = index.n_atoms(record)
            if not n:
                raise _Refused("atom count unavailable")
            return {"value": energies[0] / n}

        emitter.attempt(
            contract_name="oc25_bulk_reference_proxy_eV_per_atom",
            group="oc25_reference",
            record=record,
            compute=proxy,
        )


def _oc25_elemental_references(index: _Index) -> dict[str, float]:
    """Per-atom OC25 reference energies for Ni and Mo, if available."""
    references: dict[str, float] = {}
    for record in index.of_kind("oc25_bulk_reference_single_point"):
        if record.node.family != "elemental_reference":
            continue
        atoms = index.atoms(record)
        if not record.ok or record.energy is None or atoms is None or not len(atoms):
            continue
        symbols = set(atoms.get_chemical_symbols())
        if len(symbols) != 1:
            continue
        references[symbols.pop()] = float(record.energy) / len(atoms)
    return references


# --- Surface / interface descriptors (OC25) --------------------------------


def _extract_surface(index: _Index, emitter: _Emitter) -> None:
    group = "surface"
    oc25_elemental = _oc25_elemental_references(index)

    relaxations = sorted(
        index.of_kind("surface_root_relax", "surface_derived_relax", "interface_relax"),
        key=lambda r: r.node.hypothesis_key,
    )

    for record in relaxations:
        parent = index.parent_relax(record)
        family = str(record.node.family or "")

        if family == "segregation_variant" and parent is not None:
            emitter.attempt(
                contract_name="oc25_segregation_energy_eV",
                group=group,
                record=record,
                compute=lambda record=record, parent=parent: _parent_difference(
                    index, record, parent, require_same_composition=True
                ),
            )
        if family == "surface_vacancy" and parent is not None:
            emitter.attempt(
                contract_name="oc25_vacancy_formation_proxy_eV",
                group=group,
                record=record,
                compute=lambda record=record, parent=parent: _vacancy_proxy(
                    index, record, parent, oc25_elemental
                ),
            )
        if family == "adsorbate_state" and parent is not None:
            if record.node.reaction_role is None:
                emitter.attempt(
                    contract_name="oc25_raw_attachment_delta_E_eV",
                    group=group,
                    record=record,
                    compute=lambda record=record, parent=parent: _attachment(
                        index, record, parent
                    ),
                )
        if family == "oxygen_covered" and parent is not None:
            emitter.attempt(
                contract_name="oc25_oxygen_coverage_attachment_proxy_eV",
                group=group,
                record=record,
                compute=lambda record=record, parent=parent: _attachment(
                    index, record, parent, oxygen_only=True
                ),
            )
        if record.node.node_kind == "surface_root_relax":
            emitter.attempt(
                contract_name="oc25_elemental_reference_excess_eV_per_A2",
                group=group,
                record=record,
                compute=lambda record=record: _surface_excess(
                    index, record, oc25_elemental
                ),
            )
        _emit_structural(index, emitter, record, group)

    _extract_reaction_pairs(index, emitter, relaxations)


def _parent_difference(
    index: _Index,
    record: _Record,
    parent: _Record,
    *,
    require_same_composition: bool,
) -> dict[str, Any]:
    _require_same_task(record, parent)
    child_atoms = index.atoms(record)
    parent_atoms = index.atoms(parent)
    if require_same_composition:
        _require_same_composition(child_atoms, parent_atoms)
    _require_same_cell(child_atoms, parent_atoms)
    child_energy, parent_energy = _require_energies(record, parent)
    return {
        "value": child_energy - parent_energy,
        "sources": [record, parent],
        "references": [parent.node.node_id],
        "reference_key": parent.node.hypothesis_key,
    }


def _attachment(
    index: _Index, record: _Record, parent: _Record, *, oxygen_only: bool = False
) -> dict[str, Any]:
    """Raw parent-relative attachment energy plus its added stoichiometry.

    Carries an unknown species-dependent reference offset, so the added
    stoichiometry is recorded on every row: only equal additions may be
    compared across surfaces.
    """
    _require_same_task(record, parent)
    child_atoms = index.atoms(record)
    parent_atoms = index.atoms(parent)
    _require_same_cell(child_atoms, parent_atoms)
    added = _added_stoichiometry(child_atoms, parent_atoms)
    if oxygen_only and set(added) - {"O"}:
        raise _Refused(f"an oxygen-coverage state added {added}; expected oxygen only")
    child_energy, parent_energy = _require_energies(record, parent)
    return {
        "value": child_energy - parent_energy,
        "sources": [record, parent],
        "references": [parent.node.node_id],
        "reference_key": parent.node.hypothesis_key,
        "extra": {
            "added_stoichiometry": added,
            "delta_N_O": added.get("O", 0),
            "comparable_only_to": (
                "states with the SAME added stoichiometry; an unknown "
                "species-dependent reference offset does not cancel otherwise"
            ),
        },
    }


def _vacancy_proxy(
    index: _Index,
    record: _Record,
    parent: _Record,
    oc25_elemental: dict[str, float],
) -> dict[str, Any]:
    """E_vac - E_parent + mu(species), mu from the OC25 reference track."""
    _require_same_task(record, parent)
    child_atoms = index.atoms(record)
    parent_atoms = index.atoms(parent)
    _require_same_cell(child_atoms, parent_atoms)
    if child_atoms is None or parent_atoms is None:
        raise _Refused("a required production structure is missing")
    removed = Counter(parent_atoms.get_chemical_symbols())
    removed.subtract(Counter(child_atoms.get_chemical_symbols()))
    species = [symbol for symbol, count in removed.items() if count == 1]
    if len(species) != 1 or sum(removed.values()) != 1:
        raise _Refused(f"expected exactly one removed atom, found {dict(removed)}")
    symbol = species[0]
    if symbol not in oc25_elemental:
        raise _Refused(
            f"no OC25 bulk reference energy for {symbol}; the chemical "
            "potential must come from the OC25 track, never from OMat"
        )
    child_energy, parent_energy = _require_energies(record, parent)
    return {
        "value": child_energy - parent_energy + oc25_elemental[symbol],
        "sources": [record, parent],
        "references": [parent.node.node_id],
        "reference_key": parent.node.hypothesis_key,
        "extra": {
            "removed_species": symbol,
            "mu_species_oc25_proxy_eV": oc25_elemental[symbol],
            "proxy_note": (
                "an elemental reference is not the true chemical potential of "
                "that species in an alloy"
            ),
        },
    }


def _surface_excess(
    index: _Index, record: _Record, oc25_elemental: dict[str, float]
) -> dict[str, Any]:
    """Elemental-reference EXCESS per unit area. Not a surface energy."""
    atoms = index.atoms(record)
    if atoms is None:
        raise _Refused("the relaxed production slab is unavailable")
    counts = Counter(atoms.get_chemical_symbols())
    missing = [s for s in counts if s not in oc25_elemental]
    if missing:
        raise _Refused(
            f"no OC25 elemental reference for {sorted(missing)}; every term of "
            "this proxy must be OC25"
        )
    energies = _require_energies(record)
    cell = atoms.get_cell().array
    area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    if area <= 0:
        raise _Refused("non-positive surface area")
    excess = energies[0] - sum(
        counts[symbol] * oc25_elemental[symbol] for symbol in counts
    )
    return {
        "value": excess / (2.0 * area),
        "sources": [record],
        "extra": {
            "surface_area_A2": area,
            "not_a_surface_energy": (
                "alloy chemical potentials are not uniquely determined by "
                "elemental references"
            ),
        },
    }


def _emit_structural(
    index: _Index, emitter: _Emitter, record: _Record, group: str
) -> None:
    """The compact relaxed-geometry set. No energies, so no reference issue."""
    if not record.ok:
        return
    relaxed = index.atoms(record)
    materialization = index.materialization_of(record)
    # THIS record's own starting structure, by label -- not member [0] of a
    # joint materialization (a dry Volmer pair, a solvated clean/init/final
    # set).
    start = index.start_atoms(record)
    contract = "oc25_relaxed_structural_descriptors"

    if relaxed is not None and start is not None and len(relaxed) == len(start):
        displacement = relaxed.get_positions() - start.get_positions()
        rms = float(np.sqrt(np.mean(np.sum(displacement**2, axis=1))))
        emitter.emit(
            contract_name=contract,
            descriptor_name="oc25_structural_rms_displacement_A",
            group=group,
            record=record,
            value=rms,
            sources=[record, materialization] if materialization else [record],
        )
    if relaxed is not None:
        symbols = relaxed.get_chemical_symbols()
        metals = [s for s in symbols if s in ("Ni", "Mo")]
        if metals:
            emitter.emit(
                contract_name=contract,
                descriptor_name="oc25_structural_total_metal_x_Mo",
                group=group,
                record=record,
                value=metals.count("Mo") / len(metals),
                sources=[record],
            )
    if record.result is not None and record.result.max_force_eV_per_A is not None:
        emitter.emit(
            contract_name=contract,
            descriptor_name="oc25_structural_final_max_force_eV_per_A",
            group=group,
            record=record,
            value=float(record.result.max_force_eV_per_A),
            sources=[record],
            extra={"converged": record.result.converged},
        )


def _extract_reaction_pairs(
    index: _Index, emitter: _Emitter, relaxations: list[_Record]
) -> None:
    """Dry and solvated Volmer reaction energies, pair identity enforced."""
    group = "surface"
    pairs: dict[str, dict[str, _Record]] = {}
    for record in relaxations:
        pair_id = record.node.reaction_pair_id
        role = record.node.reaction_role
        if not pair_id or not role:
            continue
        pairs.setdefault(pair_id, {})[role] = record

    for pair_id, members in sorted(pairs.items()):
        roles = set(members)
        initial_role = next((r for r in roles if r.endswith("_initial")), None)
        final_role = next((r for r in roles if r.endswith("_final")), None)
        solvated = any(r.startswith("solvated") for r in roles)
        contract = (
            "oc25_solvated_volmer_reaction_energy_eV"
            if solvated
            else "oc25_dry_volmer_reaction_energy_eV"
        )
        anchor = members[sorted(members)[0]]

        def reaction(
            members: dict[str, _Record] = members,
            initial_role: Any = initial_role,
            final_role: Any = final_role,
            pair_id: str = pair_id,
        ) -> dict[str, Any]:
            if initial_role is None or final_role is None:
                raise _Refused(
                    f"reaction pair {pair_id} is incomplete: roles {sorted(members)}"
                )
            initial = members[initial_role]
            final = members[final_role]
            if initial.node.reaction_pair_id != final.node.reaction_pair_id:
                raise _Refused("pair members carry different reaction_pair_ids")
            _require_same_task(initial, final)
            initial_atoms = index.atoms(initial)
            final_atoms = index.atoms(final)
            _require_same_composition(initial_atoms, final_atoms)
            _require_same_cell(initial_atoms, final_atoms)
            e_initial, e_final = _require_energies(initial, final)
            return {
                "value": e_final - e_initial,
                "sources": [initial, final],
                "references": [initial.node.node_id],
                "reference_key": initial.node.hypothesis_key,
                "extra": {
                    "reaction_pair_id": pair_id,
                    "initial_role": initial_role,
                    "final_role": final_role,
                    "electronic_energy_only": True,
                },
            }

        emitter.attempt(
            contract_name=contract, group=group, record=anchor, compute=reaction
        )


# --- NEB -------------------------------------------------------------------


def _extract_neb(index: _Index, emitter: _Emitter) -> None:
    for record in sorted(index.of_kind("neb"), key=lambda r: r.node.hypothesis_key):
        diagnostics = index.diagnostics(record)
        for contract, key in (
            ("oc25_dry_volmer_forward_barrier_eV", "forward_barrier_eV"),
            ("oc25_dry_volmer_reverse_barrier_eV", "reverse_barrier_eV"),
        ):

            def barrier(
                record: _Record = record,
                diagnostics: dict[str, Any] = diagnostics,
                key: str = key,
            ) -> dict[str, Any]:
                if record.result is None or record.result.state not in (
                    "success",
                    "not_converged",
                ):
                    raise _Refused("no NEB result to read a barrier from")
                value = diagnostics.get(key)
                if value is None:
                    raise _Refused("the NEB result recorded no barrier")
                return {
                    "value": float(value),
                    "sources": [record],
                    "extra": {
                        "converged": record.result.converged,
                        "barrier_kind": "oc25_electronic_energy_proxy",
                    },
                }

            emitter.attempt(
                contract_name=contract, group="neb", record=record, compute=barrier
            )


# --- Undefined -------------------------------------------------------------


def _emit_undefined(emitter: _Emitter, index: _Index) -> None:
    """Absolute adsorption / CHE quantities stay explicitly undefined."""
    anchor = next(
        (
            r
            for r in index.of_kind("interface_relax")
            if r.node.family == "adsorbate_state"
        ),
        None,
    )
    if anchor is None:
        anchor = next(iter(index.records.values()), None)
    if anchor is None:  # pragma: no cover - an empty plan
        return
    for definition in UNDEFINED_DESCRIPTORS:
        emitter.emit(
            contract_name=definition.name,
            group="surface",
            record=anchor,
            status="unavailable",
            value=None,
            reason=definition.unavailable_reason,
        )


# --- Entry point -----------------------------------------------------------


@dataclass
class _Frames:
    rows: list[DescriptorRow] = field(default_factory=list)
    issues: list[ExtractionIssue] = field(default_factory=list)


def extract_descriptors(
    *,
    plan_root: Path,
    results_root: Path,
    config: ProductionCampaignConfig,
    groups: tuple[str, ...] | None = None,
    bulk_root: Path | None = None,
) -> dict[str, Any]:
    """Extract every frozen descriptor whose inputs actually exist.

    `groups` restricts extraction to one descriptor group (used by the
    per-group Stage-F nodes); the written table is merged across whatever
    groups have been extracted so far.
    """
    nodes = store.read_nodes(plan_root)
    index = _Index(nodes, results_root)
    emitter = _Emitter()
    selected = groups or DESCRIPTOR_GROUPS

    manifest = store.read_manifest(plan_root)
    if bulk_root is None:
        recorded = manifest.get("bulk_ensemble_root")
        if recorded:
            candidate = Path(str(recorded))
            bulk_root = candidate if candidate.is_dir() else None

    if "bulk" in selected:
        _extract_bulk(index, emitter, bulk_root)
    if "oc25_reference" in selected:
        _extract_oc25_reference(index, emitter)
    if "surface" in selected:
        _extract_surface(index, emitter)
        _emit_undefined(emitter, index)
    if "neb" in selected:
        _extract_neb(index, emitter)

    output_root = results_root / DESCRIPTORS_DIRNAME
    return _write(
        output_root=output_root,
        rows=emitter.rows,
        issues=emitter.issues,
        config=config,
        selected=selected,
        plan_root=plan_root,
        results_root=results_root,
    )


def _write(
    *,
    output_root: Path,
    rows: list[DescriptorRow],
    issues: list[ExtractionIssue],
    config: ProductionCampaignConfig,
    selected: tuple[str, ...],
    plan_root: Path,
    results_root: Path,
) -> dict[str, Any]:
    """Merge this extraction into the authoritative descriptor tables."""
    output_root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row.model_dump(mode="json") for row in rows])

    existing_path = output_root / "descriptors.csv"
    if existing_path.is_file() and not frame.empty:
        existing = pd.read_csv(existing_path)
        # A re-extraction of the same group replaces that group's rows.
        existing = existing[~existing["descriptor_group"].isin(selected)]
        frame = pd.concat([existing, frame], ignore_index=True)
    elif frame.empty and existing_path.is_file():
        frame = pd.read_csv(existing_path)

    if frame.empty:
        frame = pd.DataFrame(columns=list(DescriptorRow.model_fields))
    frame = frame.sort_values(["descriptor_group", "descriptor_name", "hypothesis_key"])
    frame.to_csv(output_root / "descriptors.csv", index=False)
    frame.to_parquet(output_root / "descriptors.parquet", index=False)

    issue_frame = pd.DataFrame([issue.model_dump(mode="json") for issue in issues])
    if issue_frame.empty:
        issue_frame = pd.DataFrame(columns=list(ExtractionIssue.model_fields))
    issue_frame.to_csv(output_root / "extraction_issues.csv", index=False)

    status_counts = Counter(str(s) for s in frame["status"]) if not frame.empty else {}
    manifest = {
        "extraction_schema_version": EXTRACTION_SCHEMA_VERSION,
        "descriptor_contract_version": DESCRIPTOR_CONTRACT_VERSION,
        "extracted_at": datetime.now(UTC).isoformat(),
        "campaign_name": config.campaign_name,
        "plan_root": str(plan_root),
        "results_root": str(results_root),
        "groups_extracted": list(selected),
        "n_rows": int(len(frame)),
        "n_computed": int(status_counts.get("computed", 0)),
        "n_unavailable": int(status_counts.get("unavailable", 0)),
        "n_refused": int(status_counts.get("refused", 0)),
        "by_descriptor": (
            dict(sorted(Counter(str(n) for n in frame["descriptor_name"]).items()))
            if not frame.empty
            else {}
        ),
        "cross_task_energy_differences_allowed": False,
        "policy": (
            "No OMat/OC25 subtraction. Same composition, same cell and same "
            "task are re-verified against the produced structures. Absolute "
            "adsorption/CHE quantities remain undefined. Nothing is fabricated."
        ),
    }
    (output_root / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    return {**manifest, "output_root": output_root}
