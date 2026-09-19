"""Layer A of the downstream analysis: a frozen geometry feature basis.

WHAT THIS IS. The production campaign turned a label-blind Ni-Mo hypothesis
ensemble into relaxed atomistic structures. This module turns those
structures into an explicit, reproducible table of DIRECT STRUCTURAL
MEASUREMENTS -- packing, local chemical environment, surface enrichment,
rumpling, reconstruction, adsorbate and explicit-water geometry -- so that
a LATER stage can combine them with synthesis physics.

WHAT THIS IS NOT, and the code is arranged so it cannot become:

* No UMA inference, no checkpoint, no GPU. Nothing here imports a model.
* No energies in the science. `node_result.json` is parsed with the
  ordinary `NodeResult` model, which has an `energy_eV` field, but no code
  path here reads that field: no energy contributes to any feature, and the
  input fingerprint projects it away deliberately. So no descriptor here
  can become an adsorption energy, a CHE limiting potential, or any other
  quantity the descriptor contract leaves undefined.
* No recipe variables. Bath composition, temperature, current, voltage,
  time and charge belong to the NEXT stage and are not read here.
* No experimental outcomes. The curated experiment table, eta_100 and every
  HER performance label stay sealed; the manifest asserts this explicitly.

Eligible rows are the successfully RELAXED hypotheses only. A blocked,
failed, waiting or non-converged node never becomes a geometry row even
when a partial structure happens to sit on disk, and every exclusion is
counted in the manifest.

Output:

    <output_root>/
        geometry_features.csv
        geometry_features.parquet
        geometry_manifest.json
        geometry_issues.csv
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from ase.geometry import find_mic
from pydantic import BaseModel, ConfigDict

from presage.analysis import neighbours as nb
from presage.analysis.features import (
    DIAGNOSTIC_COLUMNS,
    GEOMETRY_CONTRACT_VERSION,
    all_features,
    feature_contract_payload,
)
from presage.campaign import store
from presage.campaign.lineage import (
    AmbiguousStructureSelection,
    StructureSelection,
    StructureUnavailable,
    read_structure,
    select_labelled_structure,
    structure_path,
)
from presage.campaign.nodes import WorkflowNodeSpec, canonical_json
from presage.campaign.status import NodeResult, node_result_path, read_node_result
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.disordered import resolve_layers
from presage.ensemble.surface.layers import (
    LayerDetectionError,
    detect_metal_layers,
    metal_indices,
    second_layer_indices,
    surface_area_A2,
    top_layer_indices,
)
from presage.ingest.hashing import sha256_file
from presage.structures.identity import STRUCTURE_ID_PRECISION_A
from presage.structures.model import PortableStructure

GEOMETRY_SCHEMA_VERSION = 1

FEATURES_CSV = "geometry_features.csv"
FEATURES_PARQUET = "geometry_features.parquet"
MANIFEST_JSON = "geometry_manifest.json"
ISSUES_CSV = "geometry_issues.csv"

# The relaxed atomistic hypotheses. Materializations, single points, the
# lattice resolver, MD and descriptor-extraction nodes are NOT relaxed
# hypotheses and never become rows.
RELAXED_NODE_KINDS: tuple[str, ...] = (
    "bulk_relax",
    "melt_post_relax",
    "surface_root_relax",
    "surface_derived_relax",
    "interface_relax",
)

# The relaxations that carry a slab. A slab's crystallographic layers are
# traced back through these, and STOP at the bulk relaxation that an
# ordered root slab was cut from -- a bulk cell has no surface layers.
SLAB_RELAX_KINDS: tuple[str, ...] = (
    "surface_root_relax",
    "surface_derived_relax",
    "interface_relax",
)

STRUCTURE_CLASS_BY_NODE_KIND: dict[str, str] = {
    "bulk_relax": "bulk",
    "melt_post_relax": "bulk",
    "surface_root_relax": "surface",
    "surface_derived_relax": "surface",
    "interface_relax": "interface",
}

METAL_SPECIES: tuple[str, ...] = ("Ni", "Mo")
TRACKED_NONMETALS: tuple[str, ...] = ("H", "O")

# Calculation modes that relax the CELL. A start/final cell difference is
# then the protocol working as designed, not a data incompatibility, and
# Cartesian displacement is simply undefined (homogeneous strain and
# internal rearrangement are not separable without a convention this PR
# deliberately does not invent).
CELL_RELAXING_MODES: frozenset[str] = frozenset({"relax_cell"})

_MAX_ANCESTRY_DEPTH = 8


class GeometryIssue(BaseModel):
    """A real structural/data problem. Never normal non-applicability."""

    model_config = ConfigDict(extra="forbid")

    issue_code: str
    severity: str  # error | warning
    node_id: str | None = None
    hypothesis_key: str | None = None
    node_kind: str | None = None
    feature_group: str | None = None
    message: str


class GeometryRow(BaseModel):
    """One successfully relaxed hypothesis, measured. Wide by design."""

    model_config = ConfigDict(extra="forbid")

    # --- Provenance -------------------------------------------------
    geometry_schema_version: int = GEOMETRY_SCHEMA_VERSION
    node_id: str
    hypothesis_key: str
    node_kind: str
    stage: str
    workflow_kind: str
    task_name: str | None = None
    structure_class: str
    family: str | None = None
    subtype: str | None = None
    facet_label: str | None = None
    nominal_x_Mo: float | None = None
    reaction_pair_id: str | None = None
    reaction_role: str | None = None
    calculation_mode: str | None = None
    resolved_calculation_id: str | None = None
    final_structure_id: str
    final_structure_selection_rule: str
    start_structure_id: str | None = None
    start_structure_node_id: str | None = None
    start_structure_node_kind: str | None = None
    start_structure_selection_rule: str | None = None
    materialization_node_id: str | None = None
    root_materialization_node_id: str | None = None

    # --- Diagnostics (say WHY a block of cells is null, or HOW it was
    # obtained). NOT part of the scientific feature basis: see
    # `features.DIAGNOSTIC_COLUMNS`. The search radius in particular
    # describes the algorithm, not the material.
    displacement_reference_status: str
    layer_provenance_status: str
    layer_count_source: str | None = None
    metal_neighbour_order_status: str
    metal_neighbour_search_radius_A: float | None = None
    other_species_json: str | None = None

    # --- Cell / periodicity -----------------------------------------
    pbc_a: bool
    pbc_b: bool
    pbc_c: bool

    # --- Composition -------------------------------------------------
    n_atoms: int
    n_metal: int
    n_Ni: int
    n_Mo: int
    n_H: int
    n_O: int
    n_other_species: int
    total_metal_x_Mo: float | None = None

    # --- Bulk packing (3D-periodic all-metal only) -------------------
    cell_volume_A3: float | None = None
    volume_per_metal_atom_A3: float | None = None
    metal_number_density_A3_inv: float | None = None
    surface_area_A2: float | None = None

    # --- Periodic metal neighbour order ------------------------------
    metal_nn_d1_mean_A: float | None = None
    metal_nn_d1_std_A: float | None = None
    metal_nn_d6_mean_A: float | None = None
    metal_nn_d12_mean_A: float | None = None
    metal_first6_mean_distance_A: float | None = None
    metal_first12_mean_distance_A: float | None = None

    # --- k-nearest-neighbour chemistry -------------------------------
    local_x_Mo_nn6_mean: float | None = None
    local_x_Mo_nn6_std: float | None = None
    local_x_Mo_nn12_mean: float | None = None
    local_x_Mo_nn12_std: float | None = None

    # --- Species-resolved nearest neighbours -------------------------
    nearest_Ni_to_Ni_distance_mean_A: float | None = None
    nearest_Ni_to_Ni_distance_min_A: float | None = None
    nearest_Ni_to_Mo_distance_mean_A: float | None = None
    nearest_Ni_to_Mo_distance_min_A: float | None = None
    nearest_Mo_to_Ni_distance_mean_A: float | None = None
    nearest_Mo_to_Ni_distance_min_A: float | None = None
    nearest_Mo_to_Mo_distance_mean_A: float | None = None
    nearest_Mo_to_Mo_distance_min_A: float | None = None

    # --- Surface layers ----------------------------------------------
    intended_metal_layer_count: int | None = None
    resolved_metal_layer_count: int | None = None
    raw_metal_z_levels_at_layer_source: int | None = None
    top_layer_n_metal: int | None = None
    second_layer_n_metal: int | None = None
    top_layer_x_Mo: float | None = None
    second_layer_x_Mo: float | None = None
    top_minus_total_x_Mo: float | None = None
    top_minus_second_x_Mo: float | None = None
    top_layer_metal_areal_density_A2_inv: float | None = None
    top_metal_plane_z_A: float | None = None
    top_layer_rumpling_std_A: float | None = None
    top_layer_rumpling_peak_to_peak_A: float | None = None
    top_to_second_layer_mean_spacing_A: float | None = None

    # --- Top-layer local environment ---------------------------------
    top_layer_nn_d1_mean_A: float | None = None
    top_layer_first6_mean_distance_A: float | None = None
    top_layer_first12_mean_distance_A: float | None = None
    top_layer_local_x_Mo_nn6_mean: float | None = None
    top_layer_local_x_Mo_nn12_mean: float | None = None

    # --- Reconstruction / displacement -------------------------------
    all_atom_rms_displacement_A: float | None = None
    metal_rms_displacement_A: float | None = None
    metal_displacement_p90_A: float | None = None
    metal_max_displacement_A: float | None = None
    nonmetal_rms_displacement_A: float | None = None
    top_layer_metal_rms_displacement_A: float | None = None

    # --- Adsorbate / interface geometry ------------------------------
    H_nearest_metal_mean_A: float | None = None
    H_nearest_metal_min_A: float | None = None
    O_nearest_metal_mean_A: float | None = None
    O_nearest_metal_min_A: float | None = None
    H_nearest_Ni_mean_A: float | None = None
    H_nearest_Mo_mean_A: float | None = None
    O_nearest_Ni_mean_A: float | None = None
    O_nearest_Mo_mean_A: float | None = None
    nearest_OH_distance_mean_A: float | None = None
    nearest_OH_distance_min_A: float | None = None
    nearest_OH_distance_max_A: float | None = None

    # --- Surface-relative geometry -----------------------------------
    H_height_above_top_metal_plane_mean_A: float | None = None
    H_height_above_top_metal_plane_min_A: float | None = None
    O_height_above_top_metal_plane_mean_A: float | None = None
    O_height_above_top_metal_plane_min_A: float | None = None
    H_areal_density_A2_inv: float | None = None
    O_areal_density_A2_inv: float | None = None


# --- Plan + results index --------------------------------------------------


@dataclass
class _Record:
    node: WorkflowNodeSpec
    result: NodeResult | None

    @property
    def ok(self) -> bool:
        return self.result is not None and self.result.state == "success"

    @property
    def state(self) -> str:
        return self.result.state if self.result is not None else "no_node_result"


@dataclass
class _Start:
    """A relaxation's OWN starting structure, and how it was found."""

    atoms: Atoms
    structure_id: str
    producer_node_id: str | None
    producer_node_kind: str | None
    selection_rule: str


class _Index:
    """The plan joined with the results tree. Reads JSON, never a model."""

    def __init__(
        self,
        nodes: list[WorkflowNodeSpec],
        results_root: Path,
        bulk_root: Path | None = None,
    ) -> None:
        self.results_root = results_root
        self.bulk_root = bulk_root
        self.records: dict[str, _Record] = {
            node.node_id: _Record(node, read_node_result(results_root, node.node_id))
            for node in nodes
        }
        self.read_files: dict[str, str] = {}
        # Ancestors are shared by many children (one root slab feeds dozens
        # of derived and interface hypotheses), so each structure is parsed
        # and identity-checked once.
        self._final_cache: dict[str, tuple[str, Atoms, str]] = {}
        self._start_cache: dict[str, _Start] = {}
        self._start_errors: dict[str, Exception] = {}

    def upstream(self, record: _Record) -> list[_Record]:
        return [
            self.records[node_id]
            for node_id in record.node.upstream_node_ids
            if node_id in self.records
        ]

    def materialization_of(self, record: _Record) -> _Record | None:
        for upstream in self.upstream(record):
            if upstream.node.workflow_kind == "materialize":
                return upstream
        return None

    def parent_relax(self, record: _Record) -> _Record | None:
        """relax -> its materialization -> the relaxation that fed it."""
        materialization = self.materialization_of(record)
        if materialization is None:
            return None
        for parent in self.upstream(materialization):
            if parent.node.node_kind.endswith("_relax"):
                return parent
        return None

    # --- Structures --------------------------------------------------

    def _record_file(self, path: Path) -> None:
        try:
            relative = path.relative_to(self.results_root)
        except ValueError:
            return
        self.read_files.setdefault(relative.as_posix(), sha256_file(path))

    def final_structure(self, record: _Record) -> tuple[str, Atoms, str]:
        """The structure THIS node produced for its own hypothesis.

        Resolved by label rather than by position, so the rule is the same
        one the runner and Stage-F extraction use.
        """
        cached = self._final_cache.get(record.node.node_id)
        if cached is not None:
            return cached
        result = record.result
        if result is None:
            raise StructureUnavailable("no node_result.json")
        # A relaxation labels its own output with its own hypothesis key,
        # exactly as a materialization labels each member it produces.
        selection = select_labelled_structure(
            producer_node_id=record.node.node_id,
            producer=result,
            consumer_hypothesis_key=record.node.hypothesis_key,
        )
        if selection is None:
            raise StructureUnavailable(
                f"successful node {record.node.node_kind} produced no structure"
            )
        atoms = read_structure(
            self.results_root, record.node.node_id, selection.structure_id
        )
        self._record_file(
            structure_path(
                self.results_root, record.node.node_id, selection.structure_id
            )
        )
        resolved = (selection.structure_id, atoms, selection.selection_rule)
        self._final_cache[record.node.node_id] = resolved
        return resolved

    def start_structure_expected(self, record: _Record) -> bool:
        """Is a starting structure supposed to be reachable at all?

        Stage-A bulk relaxations read a PR3 ensemble structure that lives
        OUTSIDE the results tree; with no `--bulk-root` there is simply no
        source to read, which is a scope decision rather than a defect.
        """
        if record.node.upstream_node_ids:
            return True
        return self.bulk_root is not None

    def start_structure(self, record: _Record) -> _Start:
        """The structure THIS relaxation actually started from.

        A joint materialization emits several labelled members at once (a
        dry Volmer initial/final pair, a solvated clean/initial/final set);
        the member is selected by hypothesis-key label and NEVER by
        position. Raises rather than guessing when a multi-member producer
        offers no label for this child.
        """
        node_id = record.node.node_id
        cached_start = self._start_cache.get(node_id)
        if cached_start is not None:
            return cached_start
        cached_error = self._start_errors.get(node_id)
        if cached_error is not None:
            raise cached_error
        try:
            resolved = self._resolve_start_structure(record)
        except (StructureUnavailable, AmbiguousStructureSelection) as exc:
            self._start_errors[node_id] = exc
            raise
        self._start_cache[node_id] = resolved
        return resolved

    def _resolve_start_structure(self, record: _Record) -> _Start:
        selections: list[tuple[_Record, StructureSelection]] = []
        for upstream in self.upstream(record):
            if upstream.result is None:
                continue
            selection = select_labelled_structure(
                producer_node_id=upstream.node.node_id,
                producer=upstream.result,
                consumer_hypothesis_key=record.node.hypothesis_key,
            )
            if selection is not None:
                selections.append((upstream, selection))

        labelled = [
            pair for pair in selections
            if pair[1].selection_rule == "hypothesis_key_label"
        ]
        candidates = labelled or selections
        distinct = {pair[1].structure_id for pair in candidates}
        if len(distinct) > 1:
            raise AmbiguousStructureSelection(
                f"{len(distinct)} upstream nodes each offer a different "
                f"starting structure for {record.node.hypothesis_key!r}"
            )
        if candidates:
            producer, selection = candidates[0]
            atoms = read_structure(
                self.results_root, producer.node.node_id, selection.structure_id
            )
            self._record_file(
                structure_path(
                    self.results_root, producer.node.node_id, selection.structure_id
                )
            )
            return _Start(
                atoms=atoms,
                structure_id=selection.structure_id,
                producer_node_id=producer.node.node_id,
                producer_node_kind=producer.node.node_kind,
                selection_rule=selection.selection_rule,
            )

        return self._static_start_structure(record)

    def _static_start_structure(self, record: _Record) -> _Start:
        """A Stage-A input that already existed in the PR3 bulk ensemble."""
        structure_id = record.node.resolved_structure_id
        if not (record.node.input_structure_known_at_plan_time and structure_id):
            raise StructureUnavailable(
                "no upstream node supplies a starting structure and this node "
                "names no statically resolved input structure"
            )
        if self.bulk_root is None:
            raise StructureUnavailable(
                f"the starting structure {structure_id} lives in the PR3 bulk "
                "ensemble, which was not supplied (pass --bulk-root to include "
                "bulk start geometries)"
            )
        path = self.bulk_root / "structures" / f"{structure_id}.json"
        if not path.is_file():
            raise StructureUnavailable(
                f"PR3 structure {structure_id} is not present under the given "
                "bulk ensemble root"
            )
        from presage.structures.model import portable_to_ase

        portable = PortableStructure.model_validate_json(path.read_text())
        return _Start(
            atoms=portable_to_ase(portable),
            structure_id=structure_id,
            producer_node_id=None,
            producer_node_kind="pr3_bulk_ensemble",
            selection_rule="statically_resolved_input_structure",
        )

    # --- Layer provenance --------------------------------------------

    def slab_ancestry(self, record: _Record) -> list[_Record] | None:
        """`[root slab relaxation, ..., record]`, oldest first.

        Follows relax -> its materialization -> the relaxation that fed it,
        and STOPS at the first non-slab parent: an ordered root slab is cut
        from a relaxed BULK cell, and a bulk cell has no surface layers to
        inherit. `None` when the chain exceeds the depth bound, which is a
        malformed DAG rather than something to resolve by guessing.
        """
        chain = [record]
        current = record
        for _ in range(_MAX_ANCESTRY_DEPTH):
            parent = self.parent_relax(current)
            if parent is None or parent.node.node_kind not in SLAB_RELAX_KINDS:
                return list(reversed(chain))
            chain.append(parent)
            current = parent
        return None

    def root_layer_count(self, record: _Record) -> tuple[int | None, str, str | None]:
        """Intended crystallographic metal layer count, from provenance.

        The ROOT slab materialization's frozen recipe declares it as
        `size[2]`. `ordered_root_slab` recipes declare no explicit count --
        pymatgen sizes those slabs by `min_slab_size_A`, and production
        itself resolved their layers by plain z-level detection on the
        pristine slab -- so that convention is reported honestly as
        `detected_metal_z_levels` rather than guessed at.
        """
        chain = self.slab_ancestry(record)
        if chain is None:
            return (None, "slab_ancestry_too_deep", None)
        materialization = self.materialization_of(chain[0])
        if materialization is None:
            return (None, "root_materialization_not_found", None)
        recipe = materialization.node.materialization_recipe or {}
        declared = recipe_layer_count(recipe)
        if declared is not None:
            return (
                declared,
                "root_materialization_recipe_size",
                materialization.node.node_id,
            )
        return (None, "detected_metal_z_levels", materialization.node.node_id)


def recipe_layer_count(recipe: dict[str, Any]) -> int | None:
    """The crystallographic layer count a slab recipe declares, if any."""
    size = recipe.get("size")
    if isinstance(size, list) and len(size) == 3:
        return int(size[2])
    return None


# --- Small numeric helpers -------------------------------------------------


def _mean(values: np.ndarray | None) -> float | None:
    if values is None or not values.size:
        return None
    return float(np.mean(values))


def _std(values: np.ndarray | None) -> float | None:
    """Population standard deviation (ddof=0)."""
    if values is None or not values.size:
        return None
    return float(np.std(values))


def _min(values: np.ndarray | None) -> float | None:
    if values is None or not values.size:
        return None
    return float(np.min(values))


def _rms(vectors: np.ndarray) -> float | None:
    if not vectors.size:
        return None
    return float(np.sqrt(np.mean(np.sum(vectors**2, axis=1))))


def _species_masks(atoms: Atoms) -> dict[str, np.ndarray]:
    symbols = np.array(atoms.get_chemical_symbols())
    masks = {symbol: symbols == symbol for symbol in ("Ni", "Mo", "H", "O")}
    masks["metal"] = masks["Ni"] | masks["Mo"]
    return masks


# --- Feature computation ---------------------------------------------------


@dataclass
class _Builder:
    """Accumulates one row's values plus any genuine problems found."""

    record: _Record
    values: dict[str, Any]
    issues: list[GeometryIssue]

    def issue(self, code: str, message: str, *, group: str, severity: str) -> None:
        self.issues.append(
            GeometryIssue(
                issue_code=code,
                severity=severity,
                node_id=self.record.node.node_id,
                hypothesis_key=self.record.node.hypothesis_key,
                node_kind=self.record.node.node_kind,
                feature_group=group,
                message=message,
            )
        )


def _composition(builder: _Builder, atoms: Atoms) -> dict[str, np.ndarray]:
    masks = _species_masks(atoms)
    counts = Counter(atoms.get_chemical_symbols())
    known = set(METAL_SPECIES) | set(TRACKED_NONMETALS)
    other = {s: int(n) for s, n in sorted(counts.items()) if s not in known}
    n_metal = int(masks["metal"].sum())
    builder.values.update(
        {
            "n_atoms": len(atoms),
            "n_metal": n_metal,
            "n_Ni": int(masks["Ni"].sum()),
            "n_Mo": int(masks["Mo"].sum()),
            "n_H": int(masks["H"].sum()),
            "n_O": int(masks["O"].sum()),
            "n_other_species": int(sum(other.values())),
            "other_species_json": (
                json.dumps(other, sort_keys=True) if other else None
            ),
            "total_metal_x_Mo": (
                float(masks["Mo"].sum()) / n_metal if n_metal else None
            ),
        }
    )
    if other:
        builder.issue(
            "unexpected_species",
            f"structure contains species outside Ni/Mo/H/O: {other}. Metal and "
            "adsorbate features were computed over the recognised species "
            "only; review before using this row.",
            group="composition",
            severity="warning",
        )
    return masks


def _cell_features(
    builder: _Builder, atoms: Atoms, masks: dict[str, np.ndarray]
) -> None:
    pbc = [bool(flag) for flag in atoms.get_pbc()]
    builder.values.update({"pbc_a": pbc[0], "pbc_b": pbc[1], "pbc_c": pbc[2]})

    n_metal = int(masks["metal"].sum())
    all_metal = n_metal == len(atoms) and n_metal > 0
    if all(pbc) and all_metal:
        # A genuinely 3D-periodic, all-metal cell: its volume IS a material
        # volume. A slab's cell volume is mostly vacuum, so no density is
        # reported for one (see docs/geometry_analysis_contract.md).
        volume = float(abs(atoms.get_volume()))
        if volume > 0.0:
            builder.values.update(
                {
                    "cell_volume_A3": volume,
                    "volume_per_metal_atom_A3": volume / n_metal,
                    "metal_number_density_A3_inv": n_metal / volume,
                }
            )
    if pbc[0] and pbc[1] and not pbc[2]:
        area = surface_area_A2(atoms)
        if area > 0.0:
            builder.values["surface_area_A2"] = area


def _metal_neighbour_features(
    builder: _Builder, atoms: Atoms, masks: dict[str, np.ndarray]
) -> nb.NeighbourShells | None:
    """Periodic k-nearest metal-neighbour order and k-NN chemistry."""
    metals = metal_indices(atoms)
    if not metals:
        builder.values["metal_neighbour_order_status"] = "no_metal_atoms"
        return None

    present = [s for s in METAL_SPECIES if bool(masks[s].any())]
    requirement = nb.all_of(
        nb.min_neighbour_count(nb.NEIGHBOUR_ORDER_K),
        nb.covers_members([masks[s] for s in present]),
    )
    shells = nb.neighbour_shells(
        atoms, centres=metals, neighbours=metals, requirement=requirement
    )
    builder.values["metal_neighbour_search_radius_A"] = shells.search_radius_A
    builder.values["metal_neighbour_order_status"] = (
        "determined" if shells.requirement_met else "search_radius_exhausted"
    )
    if not shells.requirement_met:
        builder.issue(
            "insufficient_periodic_metal_neighbours",
            "the deterministic neighbour search reached its maximum radius "
            f"({shells.search_radius_A:.2f} A) without establishing 12 metal "
            "neighbours (and one neighbour of each present metal species) for "
            "every metal centre; the affected order statistics are left null",
            group="metal_neighbour_order",
            severity="error",
        )

    d1 = shells.kth_distances(1)
    builder.values.update(
        {
            "metal_nn_d1_mean_A": _mean(d1),
            "metal_nn_d1_std_A": _std(d1),
            "metal_nn_d6_mean_A": _mean(shells.kth_distances(6)),
            "metal_nn_d12_mean_A": _mean(shells.kth_distances(12)),
            "metal_first6_mean_distance_A": _mean(shells.first_k_means(6)),
            "metal_first12_mean_distance_A": _mean(shells.first_k_means(12)),
        }
    )
    for k in (6, 12):
        fractions = shells.tie_averaged_k_fraction(k, masks["Mo"])
        builder.values[f"local_x_Mo_nn{k}_mean"] = _mean(fractions)
        builder.values[f"local_x_Mo_nn{k}_std"] = _std(fractions)

    for centre in METAL_SPECIES:
        centre_indices = [i for i in metals if masks[centre][i]]
        if not centre_indices:
            continue
        centre_shells = nb.subset_shells(shells, centre_indices)
        for neighbour in METAL_SPECIES:
            if not bool(masks[neighbour].any()):
                continue  # absent species: null, never zero
            distances = centre_shells.nearest_of(masks[neighbour])
            prefix = f"nearest_{centre}_to_{neighbour}_distance"
            builder.values[f"{prefix}_mean_A"] = _mean(distances)
            builder.values[f"{prefix}_min_A"] = _min(distances)
    return shells


@dataclass
class _LayerTracking:
    """Start-structure layer membership, evaluated in the relaxed geometry."""

    top: list[int]
    second: list[int]


# Materializers copy the relaxed parent and then only ADD non-metals or
# REMOVE exactly one metal, so a parent metal position must reappear
# unchanged in the child. This is verified rather than assumed.
_POSITION_MATCH_TOL_A = 1e-6


def _verified_metal_index_map(
    parent_relaxed: Atoms, child_start: Atoms
) -> dict[int, int | None] | None:
    """`parent metal index -> child metal index`, PROVEN by position.

    Every derived materialization builds on a copy of the relaxed parent:
    segregation swaps chemical symbols, a vacancy deletes exactly one metal
    atom, and adsorbate/oxygen/water states append non-metals. In each case
    the surviving metal COORDINATES are carried over untouched, so the
    correspondence can be established by matching positions in order rather
    than by trusting an undocumented ordering convention. `None` when the
    match cannot be made -- the caller then refuses to trace layers instead
    of mapping the wrong atoms.
    """
    parent_metals = metal_indices(parent_relaxed)
    child_metals = metal_indices(child_start)
    parent_positions = parent_relaxed.get_positions()
    child_positions = child_start.get_positions()
    removed_budget = len(parent_metals) - len(child_metals)
    if removed_budget not in (0, 1):
        return None

    mapping: dict[int, int | None] = {}
    cursor = 0
    for parent_index in parent_metals:
        matched = cursor < len(child_metals) and bool(
            np.allclose(
                parent_positions[parent_index],
                child_positions[child_metals[cursor]],
                atol=_POSITION_MATCH_TOL_A,
                rtol=0.0,
            )
        )
        if matched:
            mapping[parent_index] = child_metals[cursor]
            cursor += 1
        elif removed_budget:
            mapping[parent_index] = None
            removed_budget -= 1
        else:
            return None
    if cursor != len(child_metals) or removed_budget:
        return None
    return mapping


def _trace_layers_from_root(
    index: _Index,
    record: _Record,
    *,
    surface_config: SurfaceEnsembleConfig,
    intended: int | None,
) -> tuple[list[list[int]], int, str] | str:
    """Crystallographic layers of the PRISTINE root slab, mapped forward.

    Layer membership is a property of the slab AS BUILT. Resolving it on a
    structure that has already been relaxed is unreliable: a top layer that
    rumples by more than `layer_tolerance_A` splits into several detected
    z-levels, which no equal-group coalescing can put back together. The
    membership is therefore taken from the root slab's own materialized
    (unrelaxed, exactly layered) geometry and carried forward along the
    ancestry by a VERIFIED atom-index map.

    Returns `(layers, raw_z_levels, source_structure_role)` or a failure
    reason string.
    """
    chain = index.slab_ancestry(record)
    if chain is None:
        return "slab_ancestry_too_deep"
    try:
        root_start = index.start_structure(chain[0]).atoms
    except (StructureUnavailable, AmbiguousStructureSelection):
        return "root_start_structure_unavailable"
    try:
        raw_levels = detect_metal_layers(
            root_start, surface_config.constraints.layer_tolerance_A
        )
        layers: list[list[int]] = resolve_layers(
            root_start, surface_config, n_expected=intended
        )
    except LayerDetectionError as exc:
        return f"root_slab_layer_resolution_failed: {exc}"

    previous_start = root_start
    for parent, child in zip(chain, chain[1:], strict=False):
        try:
            parent_relaxed = index.final_structure(parent)[1]
            child_start = index.start_structure(child).atoms
        except (StructureUnavailable, AmbiguousStructureSelection):
            return "ancestor_structure_unavailable"
        if _correspondence_status(parent_relaxed, previous_start) != "matched":
            return "ancestor_relaxation_correspondence_unavailable"
        mapping = _verified_metal_index_map(parent_relaxed, child_start)
        if mapping is None:
            return "unverified_materialization_atom_map"
        layers = [
            [mapping[i] for i in layer if mapping.get(i) is not None]  # type: ignore[misc]
            for layer in layers
        ]
        if any(not layer for layer in layers):
            return "a_crystallographic_layer_vanished_along_the_ancestry"
        previous_start = child_start
    return layers, len(raw_levels), "pristine_root_slab"


def _resolve_layer_membership(
    builder: _Builder,
    *,
    index: _Index,
    record: _Record,
    start: Atoms,
    surface_config: SurfaceEnsembleConfig,
    intended: int | None,
) -> tuple[list[list[int]], int, str] | None:
    """Layers in THIS node's own start-structure indexing, and their route.

    Primary route: the pristine root slab, mapped forward by a verified
    atom-index correspondence. Fallback route: this node's own materialized
    starting structure. The fallback can silently mis-assign an atom that
    rumpled past `layer_tolerance_A` while its parent was relaxing, so the
    route actually used is recorded on every row rather than blended away.
    """
    traced = _trace_layers_from_root(
        index, record, surface_config=surface_config, intended=intended
    )
    if not isinstance(traced, str):
        return traced
    primary_reason = traced
    try:
        raw_levels = detect_metal_layers(
            start, surface_config.constraints.layer_tolerance_A
        )
        layers: list[list[int]] = resolve_layers(
            start, surface_config, n_expected=intended
        )
    except LayerDetectionError as exc:
        builder.issue(
            "surface_layer_resolution_failed",
            "crystallographic layers could not be traced from the pristine "
            f"root slab ({primary_reason}) and could not be resolved on this "
            f"node's own starting structure either ({exc}); every "
            "layer-dependent feature is left null rather than guessed",
            group="surface_layers",
            severity="error",
        )
        return None
    builder.issue(
        "surface_layers_fell_back_to_own_start_structure",
        "crystallographic layers could not be traced from the pristine root "
        f"slab ({primary_reason}), so they were resolved on this node's own "
        "materialized starting structure instead. That structure was built on "
        "an already-relaxed parent, so an atom that rumpled past the "
        "configured layer tolerance may sit in a different layer than it did "
        "as built.",
        group="surface_layers",
        severity="warning",
    )
    return layers, len(raw_levels), "own_start_structure"


def _layer_features(
    builder: _Builder,
    *,
    index: _Index,
    record: _Record,
    relaxed: Atoms,
    start: Atoms | None,
    masks: dict[str, np.ndarray],
    surface_config: SurfaceEnsembleConfig,
    intended: int | None,
    layer_count_source: str,
    correspondence_ok: bool,
) -> _LayerTracking | None:
    """Resolve crystallographic layers ON THE STARTING STRUCTURE.

    Relaxation rumples a surface; re-detecting layers on the relaxed
    geometry could silently reclassify an atom into a different layer. The
    intended membership therefore comes from the materialized starting
    structure and the SAME ATOM INDICES are then measured in the relaxed
    structure.
    """
    if builder.values["structure_class"] == "bulk":
        builder.values["layer_provenance_status"] = "not_applicable_bulk"
        return None
    if start is None or not correspondence_ok:
        builder.values["layer_provenance_status"] = "start_correspondence_unavailable"
        builder.issue(
            "surface_layers_need_start_structure",
            "crystallographic layer membership is taken from this slab's own "
            "materialized starting structure; it was unavailable or did not "
            "correspond atom-for-atom to the relaxed structure, so every "
            "layer-dependent feature is left null rather than re-detected on "
            "the relaxed geometry",
            group="surface_layers",
            severity="error",
        )
        return None
    if layer_count_source in (
        "root_materialization_not_found",
        "slab_ancestry_too_deep",
    ):
        builder.values["layer_provenance_status"] = layer_count_source
        builder.issue(
            layer_count_source,
            "no root slab materialization could be reached from this node, so "
            "neither the intended crystallographic layer count nor the "
            "as-built layer membership is recoverable; refusing to guess",
            group="surface_layers",
            severity="error",
        )
        return None

    builder.values["layer_count_source"] = layer_count_source
    builder.values["intended_metal_layer_count"] = intended
    resolved = _resolve_layer_membership(
        builder,
        index=index,
        record=record,
        start=start,
        surface_config=surface_config,
        intended=intended,
    )
    if resolved is None:
        builder.values["layer_provenance_status"] = "layer_resolution_failed"
        return None
    layers, raw_levels_count, route = resolved
    builder.values["layer_provenance_status"] = f"tracked_from_{route}"
    if layer_count_source == "detected_metal_z_levels":
        # A pymatgen-generated ordered slab declares no crystallographic
        # layer count (it is sized by `min_slab_size_A`), and its z-levels
        # are far finer than an ASE slab's: roughly 16 thin levels rather
        # than 5 close-packed planes. The measurement below is exactly the
        # convention production itself used, but a "top layer" here is a
        # thin sub-level, NOT a close-packed plane. Recorded per row so
        # nobody pools the two populations by accident.
        builder.issue(
            "ordered_root_slab_declares_no_layer_count",
            "this slab descends from an ordered root whose recipe declares no "
            "crystallographic layer count, so layer membership is the detected "
            "metal z-level structure of the pristine slab. Its layers are "
            "thin sub-levels, not close-packed planes: every layer-dependent "
            "column here is NOT comparable with rows whose "
            "layer_count_source is root_materialization_recipe_size.",
            group="surface_layers",
            severity="warning",
        )

    top = top_layer_indices(layers)
    second = second_layer_indices(layers)
    builder.values.update(
        {
            "raw_metal_z_levels_at_layer_source": raw_levels_count,
            "resolved_metal_layer_count": len(layers),
            "top_layer_n_metal": len(top),
            "second_layer_n_metal": len(second) or None,
        }
    )

    z = relaxed.get_positions()[:, 2]
    top_z = z[top]
    mo = masks["Mo"]
    top_x_mo = float(np.mean(mo[top])) if top else None
    second_x_mo = float(np.mean(mo[second])) if second else None
    total_x_mo = builder.values.get("total_metal_x_Mo")
    area = builder.values.get("surface_area_A2")
    builder.values.update(
        {
            "top_layer_x_Mo": top_x_mo,
            "second_layer_x_Mo": second_x_mo,
            "top_minus_total_x_Mo": (
                top_x_mo - total_x_mo
                if top_x_mo is not None and total_x_mo is not None
                else None
            ),
            "top_minus_second_x_Mo": (
                top_x_mo - second_x_mo
                if top_x_mo is not None and second_x_mo is not None
                else None
            ),
            "top_layer_metal_areal_density_A2_inv": (
                len(top) / area if top and area else None
            ),
            "top_metal_plane_z_A": float(np.mean(top_z)) if top else None,
            "top_layer_rumpling_std_A": float(np.std(top_z)) if top else None,
            "top_layer_rumpling_peak_to_peak_A": (
                float(np.max(top_z) - np.min(top_z)) if top else None
            ),
            "top_to_second_layer_mean_spacing_A": (
                float(np.mean(top_z) - np.mean(z[second])) if top and second else None
            ),
        }
    )
    return _LayerTracking(top=top, second=second)


def _top_layer_environment(
    builder: _Builder,
    *,
    shells: nb.NeighbourShells | None,
    tracking: _LayerTracking | None,
    masks: dict[str, np.ndarray],
) -> None:
    if shells is None or tracking is None or not tracking.top:
        return
    top_shells = nb.subset_shells(shells, tracking.top)
    builder.values.update(
        {
            "top_layer_nn_d1_mean_A": _mean(top_shells.kth_distances(1)),
            "top_layer_first6_mean_distance_A": _mean(top_shells.first_k_means(6)),
            "top_layer_first12_mean_distance_A": _mean(top_shells.first_k_means(12)),
            "top_layer_local_x_Mo_nn6_mean": _mean(
                top_shells.tie_averaged_k_fraction(6, masks["Mo"])
            ),
            "top_layer_local_x_Mo_nn12_mean": _mean(
                top_shells.tie_averaged_k_fraction(12, masks["Mo"])
            ),
        }
    )


def _displacement_features(
    builder: _Builder,
    *,
    relaxed: Atoms,
    start: Atoms,
    masks: dict[str, np.ndarray],
    tracking: _LayerTracking | None,
) -> None:
    """Minimum-image start -> final displacement, by atom class.

    The raw coordinate difference is wrong whenever an atom crosses a
    periodic boundary during relaxation: it would report roughly one cell
    vector of motion for an atom that barely moved. The difference is
    therefore folded into the minimum image along the PERIODIC directions
    only, leaving the vacuum direction of a slab untouched.
    """
    delta = relaxed.get_positions() - start.get_positions()
    mic, _lengths = find_mic(delta, relaxed.get_cell(), relaxed.get_pbc())
    metal = np.flatnonzero(masks["metal"])
    nonmetal = np.flatnonzero(~masks["metal"])
    builder.values["all_atom_rms_displacement_A"] = _rms(mic)
    if metal.size:
        magnitudes = np.linalg.norm(mic[metal], axis=1)
        builder.values.update(
            {
                "metal_rms_displacement_A": _rms(mic[metal]),
                "metal_displacement_p90_A": float(np.percentile(magnitudes, 90)),
                "metal_max_displacement_A": float(np.max(magnitudes)),
            }
        )
    if nonmetal.size:
        builder.values["nonmetal_rms_displacement_A"] = _rms(mic[nonmetal])
    if tracking is not None and tracking.top:
        builder.values["top_layer_metal_rms_displacement_A"] = _rms(mic[tracking.top])


def _nonmetal_geometry(
    builder: _Builder, atoms: Atoms, masks: dict[str, np.ndarray]
) -> None:
    """Direct H/O geometry: nearest metal, species-resolved, nearest O-H."""
    metals = metal_indices(atoms)
    present_metals = [s for s in METAL_SPECIES if bool(masks[s].any())]
    exhausted: list[str] = []

    for species in TRACKED_NONMETALS:
        centres = np.flatnonzero(masks[species]).tolist()
        if not centres or not metals:
            continue
        shells = nb.neighbour_shells(
            atoms,
            centres=centres,
            neighbours=metals,
            requirement=nb.all_of(
                nb.min_neighbour_count(1),
                nb.covers_members([masks[s] for s in present_metals]),
            ),
        )
        if not shells.requirement_met:
            exhausted.append(f"{species}->metal")
        nearest = shells.kth_distances(1)
        builder.values[f"{species}_nearest_metal_mean_A"] = _mean(nearest)
        builder.values[f"{species}_nearest_metal_min_A"] = _min(nearest)
        for metal_species in present_metals:
            builder.values[f"{species}_nearest_{metal_species}_mean_A"] = _mean(
                shells.nearest_of(masks[metal_species])
            )

    hydrogens = np.flatnonzero(masks["H"]).tolist()
    oxygens = np.flatnonzero(masks["O"]).tolist()
    if hydrogens and oxygens:
        oh = nb.neighbour_shells(
            atoms,
            centres=hydrogens,
            neighbours=oxygens,
            requirement=nb.min_neighbour_count(1),
        )
        if not oh.requirement_met:
            exhausted.append("H->O")
        nearest = oh.kth_distances(1)
        builder.values.update(
            {
                "nearest_OH_distance_mean_A": _mean(nearest),
                "nearest_OH_distance_min_A": _min(nearest),
                "nearest_OH_distance_max_A": (
                    float(np.max(nearest)) if nearest is not None else None
                ),
            }
        )

    if exhausted:
        builder.issue(
            "insufficient_periodic_nonmetal_neighbours",
            "the deterministic neighbour search reached its maximum radius "
            f"without covering every centre for {sorted(exhausted)}; the "
            "affected distances are left null",
            group="adsorbate_geometry",
            severity="error",
        )


def _surface_relative_geometry(
    builder: _Builder, atoms: Atoms, masks: dict[str, np.ndarray]
) -> None:
    """Heights above the explicitly defined relaxed top metal plane."""
    area = builder.values.get("surface_area_A2")
    for species in TRACKED_NONMETALS:
        count = int(masks[species].sum())
        if count and area:
            builder.values[f"{species}_areal_density_A2_inv"] = count / float(area)

    plane = builder.values.get("top_metal_plane_z_A")
    if plane is None:
        return
    z = atoms.get_positions()[:, 2]
    for species in TRACKED_NONMETALS:
        selected = np.flatnonzero(masks[species])
        if not selected.size:
            continue
        heights = z[selected] - float(plane)
        builder.values.update(
            {
                f"{species}_height_above_top_metal_plane_mean_A": float(
                    np.mean(heights)
                ),
                f"{species}_height_above_top_metal_plane_min_A": float(
                    np.min(heights)
                ),
            }
        )


# --- Start/final correspondence -------------------------------------------


def _correspondence_status(relaxed: Atoms, start: Atoms) -> str:
    """Can these two structures be compared atom-for-atom, as stored?

    PRESAGE deliberately does NOT re-derive a correspondence here: no
    Hungarian assignment, no `StructureMatcher`, no sorting by position. If
    the stored ordering does not already correspond, the honest answer is
    that the displacement is unavailable.
    """
    if len(relaxed) != len(start):
        return "atom_count_mismatch"
    if not np.array_equal(relaxed.get_atomic_numbers(), start.get_atomic_numbers()):
        return "species_order_mismatch"
    if not np.array_equal(relaxed.get_pbc(), start.get_pbc()):
        return "pbc_mismatch"
    if not np.allclose(
        relaxed.get_cell().array,
        start.get_cell().array,
        atol=STRUCTURE_ID_PRECISION_A,
        rtol=0.0,
    ):
        return "cell_changed"
    return "matched"


_CORRESPONDENCE_ISSUE_CODES: dict[str, str] = {
    "atom_count_mismatch": "start_final_atom_count_mismatch",
    "species_order_mismatch": "start_final_species_order_mismatch",
    "pbc_mismatch": "start_final_pbc_mismatch",
}


# --- Row assembly ----------------------------------------------------------


def _resolve_start(
    builder: _Builder, index: _Index, record: _Record
) -> _Start | None:
    """This relaxation's own starting structure, or a recorded reason."""
    try:
        return index.start_structure(record)
    except AmbiguousStructureSelection as exc:
        builder.values["displacement_reference_status"] = "start_structure_ambiguous"
        builder.issue(
            "start_structure_ambiguous_multi_member",
            f"{exc}. A multi-member materialization is never resolved by "
            "position; refusing to guess which member this relaxation started "
            "from.",
            group="reconstruction",
            severity="error",
        )
        return None
    except StructureUnavailable as exc:
        expected = index.start_structure_expected(record)
        builder.values["displacement_reference_status"] = (
            "start_structure_unavailable" if expected else "no_start_structure_source"
        )
        if expected:
            builder.issue(
                "start_structure_unavailable",
                f"this relaxation's own starting structure could not be read: "
                f"{exc}",
                group="reconstruction",
                severity="error",
            )
        return None


def _build_row(
    *,
    index: _Index,
    record: _Record,
    surface_config: SurfaceEnsembleConfig,
    issues: list[GeometryIssue],
) -> GeometryRow | None:
    node = record.node
    builder = _Builder(record=record, values={}, issues=issues)

    try:
        final_id, relaxed, selection_rule = index.final_structure(record)
    except (StructureUnavailable, AmbiguousStructureSelection) as exc:
        builder.issue(
            "final_structure_unavailable",
            f"a successful {node.node_kind} did not yield a readable relaxed "
            f"structure: {exc}",
            group="provenance",
            severity="error",
        )
        return None

    materialization = index.materialization_of(record)
    intended, layer_count_source, root_materialization = index.root_layer_count(record)
    builder.values.update(
        {
            "node_id": node.node_id,
            "hypothesis_key": node.hypothesis_key,
            "node_kind": node.node_kind,
            "stage": node.stage,
            "workflow_kind": node.workflow_kind,
            "task_name": node.task_name,
            "structure_class": STRUCTURE_CLASS_BY_NODE_KIND[node.node_kind],
            "family": node.family,
            "subtype": node.subtype,
            "facet_label": node.facet_label,
            "nominal_x_Mo": node.nominal_x_Mo,
            "reaction_pair_id": node.reaction_pair_id,
            "reaction_role": node.reaction_role,
            "calculation_mode": node.workflow_params.get("calculation_mode"),
            "resolved_calculation_id": (
                record.result.resolved_calculation_id if record.result else None
            ),
            "final_structure_id": final_id,
            "final_structure_selection_rule": selection_rule,
            "materialization_node_id": (
                materialization.node.node_id if materialization else None
            ),
            "root_materialization_node_id": root_materialization,
            "displacement_reference_status": "matched",
            "layer_provenance_status": "pending",
            "metal_neighbour_order_status": "pending",
        }
    )

    masks = _composition(builder, relaxed)
    _cell_features(builder, relaxed, masks)
    shells = _metal_neighbour_features(builder, relaxed, masks)

    start = _resolve_start(builder, index, record)
    correspondence = "matched"
    if start is not None:
        builder.values.update(
            {
                "start_structure_id": start.structure_id,
                "start_structure_node_id": start.producer_node_id,
                "start_structure_node_kind": start.producer_node_kind,
                "start_structure_selection_rule": start.selection_rule,
            }
        )
        correspondence = _correspondence_status(relaxed, start.atoms)
        builder.values["displacement_reference_status"] = correspondence
        issue_code = _CORRESPONDENCE_ISSUE_CODES.get(correspondence)
        if issue_code is not None:
            builder.issue(
                issue_code,
                f"the starting structure and the relaxed structure disagree "
                f"({correspondence}); atom correspondence is never re-derived "
                "by structure matching, so displacement features are left null",
                group="reconstruction",
                severity="error",
            )
        elif correspondence == "cell_changed":
            mode = str(builder.values.get("calculation_mode") or "")
            if mode not in CELL_RELAXING_MODES:
                builder.issue(
                    "start_final_cell_changed_unexpectedly",
                    f"the cell changed during a {mode!r} relaxation, which "
                    "should hold it fixed; displacement features are left null",
                    group="reconstruction",
                    severity="error",
                )

    correspondence_ok = correspondence == "matched" and start is not None
    tracking = _layer_features(
        builder,
        index=index,
        record=record,
        relaxed=relaxed,
        start=start.atoms if start is not None else None,
        masks=masks,
        surface_config=surface_config,
        intended=intended,
        layer_count_source=layer_count_source,
        correspondence_ok=correspondence_ok,
    )
    _top_layer_environment(builder, shells=shells, tracking=tracking, masks=masks)
    if start is not None and correspondence_ok:
        _displacement_features(
            builder,
            relaxed=relaxed,
            start=start.atoms,
            masks=masks,
            tracking=tracking,
        )
    _nonmetal_geometry(builder, relaxed, masks)
    _surface_relative_geometry(builder, relaxed, masks)
    return GeometryRow.model_validate(builder.values)


# --- Runtime input fingerprint --------------------------------------------

# The scientifically relevant projection of a node result. Hostnames,
# Slurm IDs, timestamps and wall times are execution provenance and would
# make a re-run of the same science look like different input; energies are
# deliberately excluded because this stage never reads one.
_NODE_RESULT_FINGERPRINT_FIELDS: tuple[str, ...] = (
    "node_id",
    "hypothesis_key",
    "stage",
    "node_kind",
    "workflow_kind",
    "state",
    "failure_class",
    "resolved_structure_id",
    "resolved_calculation_id",
    "produced_structure_ids",
    "diagnostics_json",
)


def _node_result_fingerprint(result: NodeResult) -> str:
    payload = {
        field_name: getattr(result, field_name)
        for field_name in _NODE_RESULT_FINGERPRINT_FIELDS
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _combine_fingerprints(entries: dict[str, str]) -> str:
    """Order-independent by construction: relative paths, sorted, hashed.

    No absolute path ever enters, so the same results tree fingerprints
    identically on a cluster and on a laptop.
    """
    digest = hashlib.sha256()
    for relative_path, content_hash in sorted(entries.items()):
        digest.update(f"{relative_path}\x00{content_hash}\n".encode())
    return digest.hexdigest()


# --- Entry point -----------------------------------------------------------


class SurfaceConfigMismatchError(RuntimeError):
    """The given surface config is not the one the campaign was built from.

    Layer membership is resolved with `layer_tolerance_A` from this config.
    Running the analysis under a different tolerance than production used
    would silently regroup atoms into different crystallographic layers, so
    the mismatch is refused rather than absorbed.
    """


def _checked_surface_config_path(
    plan_root: Path, surface_config_path: Path | None
) -> Path:
    manifest = store.read_manifest(plan_root)
    recorded_hash = manifest.get("surface_config_sha256")
    recorded_path = manifest.get("surface_config_path")

    path = surface_config_path
    if path is None:
        if not recorded_path:
            raise SurfaceConfigMismatchError(
                "the campaign plan records no surface ensemble config; pass "
                "--surface-config explicitly"
            )
        path = Path(str(recorded_path))
    if not path.is_file():
        raise SurfaceConfigMismatchError(f"surface ensemble config not found: {path}")
    if recorded_hash:
        actual = sha256_file(path)
        if actual != recorded_hash:
            raise SurfaceConfigMismatchError(
                f"the given surface ensemble config ({path}) has "
                f"sha256={actual}, but this campaign was planned and "
                f"materialized with sha256={recorded_hash}. Slab layer "
                "membership is resolved with that config's "
                "`constraints.layer_tolerance_A`; measuring layers under a "
                "different tolerance than production used would silently "
                "change which atoms count as the top layer."
            )
    return path


@dataclass
class _Selection:
    considered: list[_Record]
    emitted: list[_Record]
    excluded: Counter[str]


def _select_nodes(index: _Index) -> _Selection:
    considered = sorted(
        (
            record
            for record in index.records.values()
            if record.node.node_kind in RELAXED_NODE_KINDS
        ),
        key=lambda r: (r.node.hypothesis_key, r.node.node_id),
    )
    emitted: list[_Record] = []
    excluded: Counter[str] = Counter()
    for record in considered:
        if record.ok:
            emitted.append(record)
        else:
            excluded[f"{record.node.node_kind}:{record.state}"] += 1
    return _Selection(considered=considered, emitted=emitted, excluded=excluded)


def extract_geometry_features(
    *,
    plan_root: Path,
    results_root: Path,
    output_root: Path,
    surface_config_path: Path | None = None,
    bulk_root: Path | None = None,
) -> dict[str, Any]:
    """Measure every successfully relaxed hypothesis. CPU only, no model."""
    config_path = _checked_surface_config_path(plan_root, surface_config_path)
    from presage.ensemble.surface.config import load_surface_ensemble_config

    surface_config = load_surface_ensemble_config(config_path)

    nodes = store.read_nodes(plan_root)
    index = _Index(nodes, results_root, bulk_root=bulk_root)
    selection = _select_nodes(index)

    rows: list[GeometryRow] = []
    issues: list[GeometryIssue] = []
    node_fingerprints: dict[str, str] = {}
    for record in selection.considered:
        result = record.result
        if result is not None:
            relative = node_result_path(results_root, record.node.node_id)
            node_fingerprints[relative.relative_to(results_root).as_posix()] = (
                _node_result_fingerprint(result)
            )
    for record in selection.emitted:
        row = _build_row(
            index=index,
            record=record,
            surface_config=surface_config,
            issues=issues,
        )
        if row is not None:
            rows.append(row)

    return _write(
        output_root=output_root,
        rows=rows,
        issues=issues,
        selection=selection,
        index=index,
        plan_root=plan_root,
        surface_config=surface_config,
        surface_config_path=config_path,
        bulk_root=bulk_root,
        node_fingerprints=node_fingerprints,
    )


def _frame(records: list[Any], model: type[BaseModel]) -> pd.DataFrame:
    columns = list(model.model_fields)
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(
        [record.model_dump(mode="json") for record in records], columns=columns
    )


def _write(
    *,
    output_root: Path,
    rows: list[GeometryRow],
    issues: list[GeometryIssue],
    selection: _Selection,
    index: _Index,
    plan_root: Path,
    surface_config: SurfaceEnsembleConfig,
    surface_config_path: Path,
    bulk_root: Path | None,
    node_fingerprints: dict[str, str],
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)

    # The manifest is this directory's completion marker, so an OLD one is
    # removed before the first artifact is replaced. If anything below
    # fails, the half-overwritten directory is left with no marker -- which
    # is exactly what "incomplete, safe to regenerate" has to look like.
    # Same discipline as PR2's `result.json` and the campaign plan manifest.
    (output_root / MANIFEST_JSON).unlink(missing_ok=True)

    frame = _frame(rows, GeometryRow)
    if not frame.empty:
        frame = frame.sort_values(["hypothesis_key", "node_id"], kind="stable")
        frame = frame.reset_index(drop=True)
    frame.to_csv(output_root / FEATURES_CSV, index=False)
    frame.to_parquet(output_root / FEATURES_PARQUET, index=False)

    issue_frame = _frame(
        sorted(issues, key=lambda i: (i.hypothesis_key or "", i.issue_code)),
        GeometryIssue,
    )
    issue_frame.to_csv(output_root / ISSUES_CSV, index=False)

    plan_manifest = store.read_manifest(plan_root)
    by_class = Counter(row.structure_class for row in rows)
    manifest: dict[str, Any] = {
        "geometry_schema_version": GEOMETRY_SCHEMA_VERSION,
        "geometry_contract_version": GEOMETRY_CONTRACT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        # --- Load-bearing anti-leakage flags ---
        "experiment_table_read": False,
        "her_performance_labels_used": False,
        "recipe_variables_used": False,
        "uma_calculations_performed": False,
        "energies_used_in_features": False,
        "energies_used_in_input_fingerprint": False,
        "label_blind": True,
        "policy": (
            "Direct structural measurements on successfully relaxed "
            "production geometries. No model is loaded, no synthesis/recipe "
            "variable is used and no experimental HER outcome is opened. "
            "Energy fields are not accessed or used in feature computation "
            "and are excluded from the geometry input fingerprint (the node "
            "result JSON is parsed with the ordinary NodeResult model, which "
            "carries an energy field; nothing here reads it). A feature that "
            "is undefined for a structure class is null, never zero, and is "
            "not an issue."
        ),
        # --- Provenance ---
        "campaign_name": plan_manifest.get("campaign_name"),
        "campaign_schema_version": plan_manifest.get("campaign_schema_version"),
        "campaign_manifest_sha256": store.manifest_sha256(plan_root),
        "campaign_plan_workflow_nodes_sha256": (
            plan_manifest.get("output_sha256", {}).get(store.NODES_CSV)
        ),
        "campaign_config_sha256": plan_manifest.get("config_sha256"),
        "surface_config_path": surface_config_path.name,
        "surface_config_sha256": sha256_file(surface_config_path),
        "bulk_start_structures_available": bulk_root is not None,
        "runtime_inputs": {
            "n_node_results_fingerprinted": len(node_fingerprints),
            "n_structure_files_read": len(index.read_files),
            "node_results_sha256": _combine_fingerprints(node_fingerprints),
            "structures_sha256": _combine_fingerprints(index.read_files),
            "combined_sha256": _combine_fingerprints(
                {**node_fingerprints, **index.read_files}
            ),
            "note": (
                "Relative paths only, sorted and hashed deterministically. "
                "Node results are projected onto their scientific fields "
                "first, so hostnames, Slurm IDs and timestamps never enter."
            ),
        },
        # --- Node accounting ---
        "eligible_node_kinds": list(RELAXED_NODE_KINDS),
        "n_nodes_in_plan": len(index.records),
        "n_nodes_considered": len(selection.considered),
        "n_rows_emitted": len(rows),
        "n_nodes_excluded": len(selection.considered) - len(rows),
        "excluded_by_node_kind_and_state": dict(sorted(selection.excluded.items())),
        "n_successful_nodes_without_a_row": len(selection.emitted) - len(rows),
        "rows_by_structure_class": dict(sorted(by_class.items())),
        "rows_by_node_kind": dict(
            sorted(Counter(row.node_kind for row in rows).items())
        ),
        "rows_by_family": dict(
            sorted(Counter(str(row.family) for row in rows).items())
        ),
        # --- Status accounting ---
        "displacement_reference_status_counts": dict(
            sorted(Counter(row.displacement_reference_status for row in rows).items())
        ),
        "layer_provenance_status_counts": dict(
            sorted(Counter(row.layer_provenance_status for row in rows).items())
        ),
        "layer_count_source_counts": dict(
            sorted(Counter(str(row.layer_count_source) for row in rows).items())
        ),
        "metal_neighbour_order_status_counts": dict(
            sorted(Counter(row.metal_neighbour_order_status for row in rows).items())
        ),
        # --- Issues ---
        "n_issues": len(issues),
        "issues_by_code": dict(
            sorted(Counter(issue.issue_code for issue in issues).items())
        ),
        "issues_by_severity": dict(
            sorted(Counter(issue.severity for issue in issues).items())
        ),
        # --- Contract ---
        "neighbour_search_policy": {
            "initial_radius_A": nb.NEIGHBOUR_INITIAL_RADIUS_A,
            "expansion_factor": nb.NEIGHBOUR_RADIUS_EXPANSION_FACTOR,
            "max_radius_A": nb.NEIGHBOUR_MAX_RADIUS_A,
            "radii_A": list(nb.search_radii()),
            "neighbour_order_k": nb.NEIGHBOUR_ORDER_K,
            "note": (
                "A numerical collection window, never a chemical bond cutoff. "
                "Only neighbour ORDER is used, so the reported statistics do "
                "not depend on which radius was needed."
            ),
        },
        "surface_layer_policy": {
            "layer_tolerance_A": surface_config.constraints.layer_tolerance_A,
            "primary_membership_source": (
                "the PRISTINE ROOT SLAB: crystallographic metal layers are "
                "resolved on the root materialization's own output, before any "
                "relaxation, where the layers are still exact"
            ),
            "intended_layer_count_source": (
                "the root slab materialization recipe's `size[2]` where it "
                "declares one; an ordered_root_slab recipe declares none "
                "(pymatgen sizes it by min_slab_size_A) and its rows are "
                "labelled layer_count_source=detected_metal_z_levels and carry "
                "a warning issue"
            ),
            "membership_propagation": (
                "those root layer indices are tracked forward through the "
                "ancestry by a VERIFIED metal atom-index correspondence -- each "
                "derived materialization's metal positions must match its "
                "relaxed parent's, atom for atom -- and the resulting indices "
                "are then evaluated in the relaxed structure, so "
                "relaxation-induced rumpling cannot reclassify a layer"
            ),
            "fallback": (
                "own-start resolution (resolve_layers on this node's own "
                "materialized starting structure) is used ONLY when the "
                "verified trace fails; that structure was itself built on an "
                "already-relaxed parent, so those rows are labelled "
                "layer_provenance_status=tracked_from_own_start_structure and "
                "carry a warning issue"
            ),
            "stepped_surfaces": (
                "resolve_layers(..., n_expected=size[2]) coalesces the several "
                "terrace z-levels a stepped surface produces per "
                "crystallographic layer; naive z clustering is never used"
            ),
        },
        "feature_contract": feature_contract_payload(),
        "columns": list(GeometryRow.model_fields),
        "n_feature_columns": len(all_features()),
        "diagnostic_columns": [name for name, _note in DIAGNOSTIC_COLUMNS],
    }
    # The manifest is written LAST and pins the artifacts it describes.
    manifest["output_sha256"] = {
        name: sha256_file(output_root / name)
        for name in (FEATURES_CSV, FEATURES_PARQUET, ISSUES_CSV)
    }
    (output_root / MANIFEST_JSON).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    return {**manifest, "output_root": output_root}
