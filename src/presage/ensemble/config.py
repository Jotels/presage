"""Typed configuration for the PRESAGE bulk Ni-Mo ensemble generator.

Every scientific decision (composition support grid, lattice constants,
SQS settings, ordered-phase prototypes, distortion magnitudes, melt-quench
precursor packing, sanity thresholds) lives in
`configs/bulk_ensemble.yaml` rather than being buried in code, so the
ensemble definition is reviewable as data.

Loading this config never imports icet, pymatgen, ASE, torch, or UMA.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from presage.ensemble.records import LatticeFamily

BULK_ENSEMBLE_CONFIG_SCHEMA_VERSION = 1


class ElementConfig(BaseModel):
    """Starting geometry for an elemental reference.

    These lattice constants are documented STARTING geometries only; UMA
    cell relaxation may adjust them later. They also anchor the atomic
    volume interpolation used to initialize alloy cells.
    """

    model_config = ConfigDict(extra="forbid")

    symbol: str
    lattice: LatticeFamily
    a_A: float


class ElementalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ni: ElementConfig
    mo: ElementConfig


class CompositionSupportConfig(BaseModel):
    """The global composition SUPPORT (not a probability distribution)."""

    model_config = ConfigDict(extra="forbid")

    x_mo_grid: list[float]
    primary_max_x_Mo: float
    deposit_candidate_max_x_Mo: float
    elemental_reference_x_Mo: list[float]
    rationale: str

    @model_validator(mode="after")
    def _check_grid(self) -> CompositionSupportConfig:
        if not self.x_mo_grid:
            raise ValueError("x_mo_grid must not be empty")
        if sorted(self.x_mo_grid) != self.x_mo_grid:
            raise ValueError("x_mo_grid must be sorted ascending")
        if len(set(self.x_mo_grid)) != len(self.x_mo_grid):
            raise ValueError("x_mo_grid must not contain duplicates")
        if any(x < 0.0 or x > 1.0 for x in self.x_mo_grid):
            raise ValueError("x_mo_grid values must lie in [0, 1]")
        return self


class SQSConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fcc_x_Mo: list[float]
    bcc_x_Mo: list[float]
    n_atoms: int
    replicates: int
    pair_cutoff_A: float
    triplet_cutoff_A: float
    n_steps: int
    include_smaller_cells: bool

    @model_validator(mode="after")
    def _check(self) -> SQSConfig:
        if self.n_atoms <= 0:
            raise ValueError("sqs.n_atoms must be positive")
        if self.replicates <= 0:
            raise ValueError("sqs.replicates must be positive")
        if self.triplet_cutoff_A > self.pair_cutoff_A:
            raise ValueError(
                "sqs.triplet_cutoff_A must not exceed sqs.pair_cutoff_A "
                "(icet expects cutoffs in non-increasing cluster order)"
            )
        return self


class OrderedPhaseConfig(BaseModel):
    """A known ordered Ni-Mo intermetallic anchor to recover from the
    locally packaged AFLOW prototype library.

    `aflow_label` is the authoritative lookup key. `species_map` handles
    prototype records stored under their type-representative species
    (e.g. the D0_a prototype is stored as beta-Cu3Ti); it never invents
    coordinates. If a phase cannot be recovered, the generator records an
    explicit issue rather than fabricating or substituting a structure.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    aflow_label: str | None
    strukturbericht: str | None = None
    expected_x_Mo: float
    expected_reduced_formula: str
    expected_space_group_number: int | None = None
    species_map: dict[str, str] = {}
    rescale_to_interpolated_volume: bool = False
    note: str | None = None


class DistortionConfig(BaseModel):
    """Controlled, deterministic off-equilibrium perturbations.

    `volume_compressed` / `volume_expanded` are TOTAL CELL VOLUME scales
    (not linear-axis scales); atomic positions scale with the cell.

    The SQS parent axis is deliberately two fields, not one reinterpreted
    field. `parent_sqs_replicate_index` is the frozen v1 single-parent
    setting and keeps its exact meaning; `parent_sqs_replicate_indices` is
    an OPTIONAL explicit list that replaces it when present. A config that
    omits the list therefore resolves to exactly
    `[parent_sqs_replicate_index]`, so a frozen v1 YAML produces the v1
    parent set unchanged.
    """

    model_config = ConfigDict(extra="forbid")

    parent_sqs_replicate_index: int
    parent_sqs_replicate_indices: list[int] | None = None
    include_ordered_parents: bool
    volume_compressed: float
    volume_expanded: float
    rattle_sigma_A: float
    strain_rattle_sigma_A: float
    strain_matrix: list[list[float]]

    @property
    def resolved_parent_sqs_replicate_indices(self) -> list[int]:
        """The SQS replicate indices the frozen distortion modes apply to.

        Absent the optional list this is `[parent_sqs_replicate_index]` --
        exactly the v1 parent set.
        """
        if self.parent_sqs_replicate_indices is None:
            return [self.parent_sqs_replicate_index]
        return list(self.parent_sqs_replicate_indices)

    @model_validator(mode="after")
    def _check_parent_indices(self) -> DistortionConfig:
        if self.parent_sqs_replicate_index < 0:
            raise ValueError(
                "distortions.parent_sqs_replicate_index must be non-negative"
            )
        explicit = self.parent_sqs_replicate_indices
        if explicit is None:
            return self
        if not explicit:
            raise ValueError(
                "distortions.parent_sqs_replicate_indices must not be empty; "
                "omit the field to fall back to parent_sqs_replicate_index"
            )
        if any(index < 0 for index in explicit):
            raise ValueError(
                "distortions.parent_sqs_replicate_indices must be non-negative"
            )
        if len(set(explicit)) != len(explicit):
            raise ValueError(
                "distortions.parent_sqs_replicate_indices must not contain "
                "duplicates: distorting one SQS parent twice would be an exact "
                "duplicate, not an independent parent"
            )
        return self

    @model_validator(mode="after")
    def _check_strain(self) -> DistortionConfig:
        m = self.strain_matrix
        if len(m) != 3 or any(len(row) != 3 for row in m):
            raise ValueError("distortions.strain_matrix must be 3x3")
        for i in range(3):
            for j in range(3):
                if abs(m[i][j] - m[j][i]) > 1e-12:
                    raise ValueError("distortions.strain_matrix must be symmetric")
        return self


class MeltQuenchPrecursorConfig(BaseModel):
    """Randomized low-overlap starting configurations for LATER melt-quench
    molecular dynamics. These are precursors, never called 'amorphous'."""

    model_config = ConfigDict(extra="forbid")

    x_Mo: list[float]
    n_atoms: int
    replicates: int
    volume_scale: float
    min_distance_A: float
    max_attempts_per_atom: int
    max_restarts: int
    protocol_note: str


class SanityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_pair_distance_floor_A: float
    family_min_pair_distance_A: dict[str, float]
    melt_precursor_distance_tolerance_A: float
    composition_tolerance: float


class BulkEnsembleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    project_seed: int
    elemental: ElementalConfig
    composition_support: CompositionSupportConfig
    sqs: SQSConfig
    ordered_phases: list[OrderedPhaseConfig]
    distortions: DistortionConfig
    melt_quench_precursor: MeltQuenchPrecursorConfig
    sanity: SanityConfig

    @model_validator(mode="after")
    def _check_distortion_parents_exist(self) -> BulkEnsembleConfig:
        """Requested SQS parents must actually be generated.

        The SQS stage emits replicates 0..sqs.replicates-1, so an index
        outside that range would silently distort nothing.
        """
        requested = self.distortions.resolved_parent_sqs_replicate_indices
        out_of_range = [i for i in requested if i >= self.sqs.replicates]
        if out_of_range:
            raise ValueError(
                "distortions requests SQS parent replicate indices "
                f"{out_of_range} but sqs.replicates={self.sqs.replicates} "
                f"generates only indices 0..{self.sqs.replicates - 1}"
            )
        return self

    @model_validator(mode="after")
    def _check_compositions_on_grid(self) -> BulkEnsembleConfig:
        grid = {round(x, 6) for x in self.composition_support.x_mo_grid}
        grid |= {round(x, 6) for x in self.composition_support.elemental_reference_x_Mo}
        requested: list[tuple[str, float]] = []
        requested += [("sqs.fcc_x_Mo", x) for x in self.sqs.fcc_x_Mo]
        requested += [("sqs.bcc_x_Mo", x) for x in self.sqs.bcc_x_Mo]
        requested += [
            ("melt_quench_precursor.x_Mo", x) for x in self.melt_quench_precursor.x_Mo
        ]
        requested += [
            ("ordered_phases.expected_x_Mo", p.expected_x_Mo)
            for p in self.ordered_phases
        ]
        missing = [(k, x) for k, x in requested if round(x, 6) not in grid]
        if missing:
            raise ValueError(
                "every requested composition must lie on the composition "
                f"support grid; off-grid entries: {missing}"
            )
        return self


def _bundled_default_config_path() -> Path:
    with resources.as_file(
        resources.files("presage").joinpath("default_bulk_ensemble.yaml")
    ) as path:
        return path


def resolve_default_bulk_config_path() -> Path:
    """Find configs/bulk_ensemble.yaml, searching upward from the CWD,
    falling back to the copy bundled inside the installed package."""
    here = Path.cwd()
    for candidate_dir in (here, *here.parents):
        candidate = candidate_dir / "configs" / "bulk_ensemble.yaml"
        if candidate.is_file():
            return candidate
    return _bundled_default_config_path()


def load_bulk_ensemble_config(path: Path | None = None) -> BulkEnsembleConfig:
    config_path = path or resolve_default_bulk_config_path()
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text())
    return BulkEnsembleConfig.model_validate(raw)
