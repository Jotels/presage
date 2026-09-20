"""Preview parent surfaces for the v3 ordering landscape.

Parents are built with the SAME frozen PR4 builders production_v2 used
(`build_disordered_candidate`, `build_stepped_candidate`, the ordered
termination generator) and their production hypothesis keys / recipes are
derived through the SAME frozen `presage.campaign.keys` code path, from
synthetic rows carrying exactly the generator payload a PR4 record would
carry. That is not convenience: it is what makes a v3 parent at a
composition v2 already covered hash to the IDENTICAL production node ID, so
the v2 calculation can be reused by identity rather than by resemblance.

Preview geometry is used ONLY to make structural decisions (which atoms
form a swap class, which representative is chosen). Production
rematerializes every recipe on the RELAXED parent, exactly as v2 does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from ase import Atoms

from presage.campaign import keys
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.surface.config import SurfaceEnsembleConfig
from presage.ensemble.surface.disordered import (
    build_disordered_candidate,
    build_stepped_candidate,
    facet_label,
    resolve_layers,
)
from presage.ensemble.surface.generator import MAX_LAYOUT_ATTEMPTS
from presage.ensemble.surface.layers import (
    detect_metal_layers,
    fixed_indices_of,
    metal_indices,
)
from presage.ordering.config import (
    FacetGridConfig,
    OrderedAnchorConfig,
    OrderingLandscapeConfig,
)
from presage.ordering.inputs import InputLedger
from presage.structures.model import portable_from_ase


@dataclass(frozen=True)
class ParentSpec:
    """What a parent IS, independent of any coordinates."""

    tier: str  # core | cross_facet | ordered_anchor
    lattice: str  # fcc | bcc | ordered
    facet_label: str
    miller: tuple[int, int, int]
    x_Mo: float | None
    layout: int
    stepped: bool = False
    ordered_phase: str | None = None
    termination_index: int | None = None

    @property
    def label(self) -> str:
        if self.ordered_phase:
            return f"{self.facet_label}/term{self.termination_index}"
        return f"{self.facet_label}/x{self.x_Mo:.4f}/layout{self.layout}"


@dataclass
class PreviewParent:
    spec: ParentSpec
    atoms: Atoms
    layers: list[list[int]]
    fixed_layer_count: int
    root_key: str
    root_recipe: dict[str, Any]
    preview_structure_id: str
    layout_attempt: int
    n_layers: int
    parent_bulk_structure_id: str | None = None
    config_payload: dict[str, Any] = field(default_factory=dict)

    @property
    def mobile_layers(self) -> list[list[int]]:
        return self.layers[self.fixed_layer_count :]

    @property
    def top(self) -> list[int]:
        return self.mobile_layers[-1] if self.mobile_layers else []

    @property
    def second(self) -> list[int]:
        return self.mobile_layers[-2] if len(self.mobile_layers) >= 2 else []

    @property
    def deeper(self) -> list[int]:
        mobile = self.mobile_layers
        if len(mobile) < 3:
            return []
        return sorted(i for layer in mobile[:-2] for i in layer)

    @property
    def fixed_indices(self) -> list[int]:
        return fixed_indices_of(self.atoms)

    @property
    def n_metal(self) -> int:
        return len(metal_indices(self.atoms))

    def layer_role(self, index: int) -> str:
        if index in self.top:
            return "top"
        if index in self.second:
            return "second"
        if index in self.deeper:
            return "deeper"
        return "fixed"


@dataclass
class ParentBuildIssue:
    code: str
    severity: str
    message: str
    facet_label: str | None = None
    x_Mo: float | None = None


def _disordered_row(
    candidate: Any, lattice: str, fixed_layer_count: int
) -> dict[str, Any]:
    return {
        "family": candidate.family,
        "facet_label": candidate.extra_fields["facet_label"],
        "lattice_family": lattice,
        "generator_config_json": json.dumps(candidate.config_payload),
        "fixed_layer_count": fixed_layer_count,
        "termination_index": None,
        "parent_bulk_structure_id": None,
    }


def _surface_config_for(lattice: str, surface: SurfaceEnsembleConfig) -> Any:
    return surface.disordered_fcc if lattice == "fcc" else surface.disordered_bcc


def build_grid_parents(
    grid: FacetGridConfig,
    *,
    surface: SurfaceEnsembleConfig,
    bulk: BulkEnsembleConfig,
    seen_structure_ids: set[str],
) -> tuple[list[PreviewParent], list[ParentBuildIssue]]:
    """Every independent lateral layout of one facet/composition grid.

    Layout collisions are handled exactly as the v2 generator handles
    them: re-seed with a higher `layout_attempt` until the structure is not
    byte-identical to one already kept, up to `MAX_LAYOUT_ATTEMPTS`. Fewer
    distinct layouts than requested is RECORDED, never padded.
    """
    parents: list[PreviewParent] = []
    issues: list[ParentBuildIssue] = []
    fixed_count = surface.constraints.disordered_fixed_layer_count
    lattice = grid.lattice
    label = grid.facet_label

    for x in grid.x_Mo:
        for layout in range(grid.layouts):
            candidate = None
            attempt_used = 0
            for attempt in range(MAX_LAYOUT_ATTEMPTS):
                try:
                    if grid.stepped:
                        built = build_stepped_candidate(
                            x_Mo=x,
                            state="bulk_like",
                            config=surface,
                            bulk_config=bulk,
                            replicate=layout,
                            layout_attempt=attempt,
                        )
                    else:
                        built = build_disordered_candidate(
                            lattice=lattice,
                            miller=grid.miller,
                            x_Mo=x,
                            replicate=layout,
                            config=surface,
                            bulk_config=bulk,
                            surface_config=_surface_config_for(lattice, surface),
                            layout_attempt=attempt,
                        )
                except Exception as exc:  # noqa: BLE001 - recorded, never hidden
                    issues.append(
                        ParentBuildIssue(
                            "parent_build_failed",
                            "error",
                            f"{label} x_Mo={x} layout {layout}: {exc}",
                            label,
                            x,
                        )
                    )
                    candidate = None
                    break
                structure_id = portable_from_ase(built.atoms).structure_id
                if structure_id not in seen_structure_ids:
                    candidate = built
                    attempt_used = attempt
                    break
            if candidate is None:
                if not any(
                    i.code == "parent_build_failed" and i.x_Mo == x for i in issues
                ):
                    issues.append(
                        ParentBuildIssue(
                            "parent_layout_not_distinct",
                            "warning",
                            f"{label} x_Mo={x}: layout {layout} collided with an "
                            f"earlier layout on every one of {MAX_LAYOUT_ATTEMPTS} "
                            "re-seeds; fewer independent layouts than requested "
                            "were planned and none was fabricated",
                            label,
                            x,
                        )
                    )
                continue

            n_layers = (
                surface.stepped.size[2]
                if grid.stepped
                else _surface_config_for(lattice, surface).size[2]
            )
            layers = resolve_layers(candidate.atoms, surface, n_expected=n_layers)
            structure_id = portable_from_ase(candidate.atoms).structure_id
            seen_structure_ids.add(structure_id)
            row = _disordered_row(candidate, lattice, fixed_count)
            parents.append(
                PreviewParent(
                    spec=ParentSpec(
                        tier=grid.tier,
                        lattice=lattice,
                        facet_label=label,
                        miller=grid.miller,
                        x_Mo=x,
                        layout=layout,
                        stepped=grid.stepped,
                    ),
                    atoms=candidate.atoms,
                    layers=layers,
                    fixed_layer_count=fixed_count,
                    root_key=keys.surface_root_key(row),
                    root_recipe=keys.root_materialization_recipe(row),
                    preview_structure_id=structure_id,
                    layout_attempt=attempt_used,
                    n_layers=n_layers,
                    config_payload=dict(candidate.config_payload),
                )
            )
    return parents, issues


def build_ordered_anchor_parents(
    anchors: list[OrderedAnchorConfig],
    *,
    surface: SurfaceEnsembleConfig,
    bulk_table: pd.DataFrame,
    structures_root: Path,
    ledger: InputLedger,
) -> tuple[list[PreviewParent], list[ParentBuildIssue]]:
    """Ordered Ni3Mo / Ni4Mo anchors cut from the exact PR3 ordered parents.

    Uses the unchanged PR4 ordered-surface machinery. The parent structure
    file is identity-checked: `PortableStructure` refuses a file whose
    content does not hash to the structure ID the v2 bulk table names.
    """
    from pymatgen.io.ase import AseAtomsAdaptor

    from presage.ensemble.surface.io import find_ordered_parent, read_bulk_structure
    from presage.ensemble.surface.ordered import (
        build_ordered_candidate,
        generate_terminations,
    )

    parents: list[PreviewParent] = []
    issues: list[ParentBuildIssue] = []
    phases = {phase.name: phase for phase in surface.ordered.phases}

    for anchor in anchors:
        label = f"{anchor.phase}({facet_label(anchor.miller)})"
        phase = phases.get(anchor.phase)
        if phase is None:
            issues.append(
                ParentBuildIssue(
                    "ordered_phase_not_configured",
                    "error",
                    f"{label}: phase is not in the inherited surface config",
                    label,
                )
            )
            continue
        try:
            parent_id, relative = find_ordered_parent(bulk_table, anchor.phase)
            path = ledger.record(structures_root / relative, "pr3_ordered_parent")
            portable, atoms = read_bulk_structure(path)
            if portable.structure_id != parent_id:
                raise RuntimeError(
                    f"ordered parent file {path} has structure_id "
                    f"{portable.structure_id}, table names {parent_id}"
                )
            structure = AseAtomsAdaptor.get_structure(atoms)
            terminations, term_issues = generate_terminations(
                parent=structure, miller=anchor.miller, phase=phase, config=surface
            )
        except Exception as exc:  # noqa: BLE001 - recorded, never hidden
            issues.append(
                ParentBuildIssue(
                    "ordered_anchor_unavailable", "error", f"{label}: {exc}", label
                )
            )
            continue
        for issue in term_issues:
            issues.append(
                ParentBuildIssue(issue.issue_code, issue.severity, issue.message, label)
            )
        match = [
            t
            for t in terminations
            if t["termination_index"] == anchor.termination_index
        ]
        if not match:
            issues.append(
                ParentBuildIssue(
                    "ordered_termination_unavailable",
                    "warning",
                    f"{label}: termination {anchor.termination_index} could not "
                    "be constructed; anchor omitted",
                    label,
                )
            )
            continue
        candidate = build_ordered_candidate(
            phase=phase,
            miller=anchor.miller,
            termination=match[0],
            parent_bulk_structure_id=parent_id,
            config=surface,
        )
        layers = detect_metal_layers(
            candidate.atoms, surface.constraints.layer_tolerance_A
        )
        fixed_count = int(candidate.extra_fields["fixed_layer_count"])
        row = {
            "family": "clean_slab",
            "facet_label": label,
            "lattice_family": "ordered",
            "generator_config_json": json.dumps(candidate.config_payload),
            "termination_index": anchor.termination_index,
            "parent_bulk_structure_id": parent_id,
            "fixed_layer_count": fixed_count,
        }
        symbols = candidate.atoms.get_chemical_symbols()
        x_total = symbols.count("Mo") / max(1, len(metal_indices(candidate.atoms)))
        parents.append(
            PreviewParent(
                spec=ParentSpec(
                    tier="ordered_anchor",
                    lattice="ordered",
                    facet_label=label,
                    miller=anchor.miller,
                    x_Mo=round(x_total, 6),
                    layout=0,
                    ordered_phase=anchor.phase,
                    termination_index=anchor.termination_index,
                ),
                atoms=candidate.atoms,
                layers=layers,
                fixed_layer_count=fixed_count,
                root_key=keys.surface_root_key(row),
                root_recipe=keys.root_materialization_recipe(row),
                preview_structure_id=portable_from_ase(candidate.atoms).structure_id,
                layout_attempt=0,
                n_layers=len(layers),
                parent_bulk_structure_id=parent_id,
                config_payload=dict(candidate.config_payload),
            )
        )
    return parents, issues


def build_all_parents(
    config: OrderingLandscapeConfig,
    *,
    surface: SurfaceEnsembleConfig,
    bulk: BulkEnsembleConfig,
    bulk_table: pd.DataFrame | None,
    ledger: InputLedger,
) -> tuple[list[PreviewParent], list[ParentBuildIssue]]:
    parents: list[PreviewParent] = []
    issues: list[ParentBuildIssue] = []
    seen: set[str] = set()
    for grid in config.grids:
        built, grid_issues = build_grid_parents(
            grid, surface=surface, bulk=bulk, seen_structure_ids=seen
        )
        parents.extend(built)
        issues.extend(grid_issues)
    if config.ordered_anchors:
        if bulk_table is None:
            issues.append(
                ParentBuildIssue(
                    "ordered_anchors_skipped",
                    "warning",
                    "no v2 bulk table was available, so the ordered anchors could "
                    "not be identity-checked and were omitted",
                )
            )
        else:
            built, anchor_issues = build_ordered_anchor_parents(
                config.ordered_anchors,
                surface=surface,
                bulk_table=bulk_table,
                structures_root=config.reuse.ordered_parent_structures_root,
                ledger=ledger,
            )
            parents.extend(built)
            issues.extend(anchor_issues)
    return parents, issues
