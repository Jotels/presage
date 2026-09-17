"""Fully synthetic fixtures for the v1 coverage audit and v2 planner.

Nothing here generates a real structure, loads a model, or touches the
frozen production_v1 tree: every table is written by hand into `tmp_path`
so a test can pin one hypothesis to `blocked`, another to `waiting`,
another to `not_converged`, and leave one successful hypothesis without a
descriptor -- which is exactly what makes the three denominators
(source / production-successful / descriptor-covered) distinguishable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from presage.ensemble.config import BulkEnsembleConfig, load_bulk_ensemble_config
from presage.ensemble.coverage import (
    BULK_COLUMNS,
    DESCRIPTOR_COLUMNS,
    NODE_COLUMNS,
    SITE_COLUMNS,
    SURFACE_COLUMNS,
)
from presage.ensemble.surface.config import (
    SurfaceEnsembleConfig,
    load_surface_ensemble_config,
)
from presage.ensemble.v2_plan import EnsembleV2PlanConfig, load_v2_plan_config

from .ensemble_helpers import small_config_dict
from .surface_helpers import small_surface_config_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_PLAN_CONFIG_PATH = REPO_ROOT / "configs" / "ensemble_v2_plan.yaml"

# Outcome-like columns a test appends to every input table. None of them
# may reach the audit or the plan.
OUTCOME_COLUMNS: dict[str, Any] = {
    "eta_100": 0.25,
    "activity": 1.0,
    "reward": -3.0,
    "rank": 1,
    "target": 0.5,
    "performance": 99.0,
}


def _bulk_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {name: None for name in BULK_COLUMNS}
    row.update(overrides)
    return row


def _surface_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {name: None for name in SURFACE_COLUMNS}
    row["generator_config_json"] = "{}"
    row["segregation_state"] = "bulk_like"
    row.update(overrides)
    return row


def _payload(**fields: Any) -> str:
    return json.dumps(fields, sort_keys=True)


BULK_ROWS: list[dict[str, Any]] = [
    _bulk_row(
        structure_id="b_sqs_fcc_025_r0",
        family="sqs",
        subtype="fcc_sqs",
        target_x_Mo=0.25,
        lattice_family="fcc",
        sqs_replicate=0,
    ),
    _bulk_row(
        structure_id="b_sqs_fcc_025_r1",
        family="sqs",
        subtype="fcc_sqs",
        target_x_Mo=0.25,
        lattice_family="fcc",
        sqs_replicate=1,
    ),
    _bulk_row(
        structure_id="b_sqs_fcc_050_r0",
        family="sqs",
        subtype="fcc_sqs",
        target_x_Mo=0.50,
        lattice_family="fcc",
        sqs_replicate=0,
    ),
    _bulk_row(
        structure_id="b_sqs_bcc_025_r0",
        family="sqs",
        subtype="bcc_sqs",
        target_x_Mo=0.25,
        lattice_family="bcc",
        sqs_replicate=0,
    ),
    _bulk_row(
        structure_id="b_ordered_ni4mo",
        family="ordered",
        subtype="Ni4Mo",
        target_x_Mo=0.20,
        ordered_phase_name="Ni4Mo",
    ),
    _bulk_row(
        structure_id="b_ordered_ni3mo",
        family="ordered",
        subtype="Ni3Mo",
        target_x_Mo=0.25,
        ordered_phase_name="Ni3Mo",
    ),
    _bulk_row(
        structure_id="b_dist_rattled",
        family="distorted",
        subtype="rattled",
        target_x_Mo=0.25,
        lattice_family="fcc",
        parent_structure_id="b_sqs_fcc_025_r0",
    ),
    _bulk_row(
        structure_id="b_dist_compressed",
        family="distorted",
        subtype="volume_compressed",
        target_x_Mo=0.25,
        lattice_family="fcc",
        parent_structure_id="b_sqs_fcc_025_r0",
    ),
    _bulk_row(
        structure_id="b_melt_025_r0",
        family="melt_quench_precursor",
        subtype="random_packed",
        target_x_Mo=0.25,
        precursor_replicate=0,
    ),
    _bulk_row(
        structure_id="b_elem_ni",
        family="elemental_reference",
        subtype="fcc_Ni",
        target_x_Mo=0.00,
        lattice_family="fcc",
    ),
    _bulk_row(
        structure_id="b_elem_mo",
        family="elemental_reference",
        subtype="bcc_Mo",
        target_x_Mo=1.00,
        lattice_family="bcc",
    ),
]

SURFACE_ROWS: list[dict[str, Any]] = [
    _surface_row(
        structure_id="s_clean_fcc111_025_r0",
        family="clean_slab",
        subtype="bulk_like",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
    _surface_row(
        structure_id="s_clean_fcc111_025_r1",
        family="clean_slab",
        subtype="bulk_like",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        generator_config_json=_payload(replicate=1, x_Mo=0.25, lattice="fcc"),
    ),
    # Pure Ni: no substitutional freedom, so one layout only.
    _surface_row(
        structure_id="s_clean_fcc111_000_r0",
        family="clean_slab",
        subtype="bulk_like",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.00,
        generator_config_json=_payload(replicate=0, x_Mo=0.0, lattice="fcc"),
    ),
    # Pure Mo: a REFERENCE surface, never a deposited-film candidate.
    _surface_row(
        structure_id="s_clean_bcc110_100_r0",
        family="clean_slab",
        subtype="bulk_like",
        facet_label="bcc(110)",
        lattice_family="bcc",
        nominal_parent_x_Mo=1.00,
        generator_config_json=_payload(replicate=0, x_Mo=1.0, lattice="bcc"),
    ),
    _surface_row(
        structure_id="s_seg_fcc111_025_ni_rich_top",
        family="segregation_variant",
        subtype="ni_rich_top",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        segregation_state="ni_rich_top",
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
    # Chemically impossible at this composition: v1 blocked it.
    _surface_row(
        structure_id="s_seg_fcc111_025_mo_rich_top",
        family="segregation_variant",
        subtype="mo_rich_top",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        segregation_state="mo_rich_top",
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
    _surface_row(
        structure_id="s_stepped_fcc211_025",
        family="stepped_surface",
        subtype="bulk_like",
        facet_label="fcc(211)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        generator_config_json=_payload(x_Mo=0.25, lattice="fcc", state="bulk_like"),
    ),
    _surface_row(
        structure_id="s_vac_fcc111_025_Ni",
        family="surface_vacancy",
        subtype="surface_vacancy_Ni",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        defect_type="surface_vacancy",
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
    _surface_row(
        structure_id="s_ads_fcc111_025_H_ontop_Ni",
        family="adsorbate_state",
        subtype="H_ontop_Ni",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        adsorbate_state="H",
        generator_config_json=_payload(
            replicate=0, x_Mo=0.25, lattice="fcc", site_class="ontop_Ni"
        ),
    ),
    _surface_row(
        structure_id="s_ads_fcc111_025_H_ontop_Mo",
        family="adsorbate_state",
        subtype="H_ontop_Mo",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        adsorbate_state="H",
        generator_config_json=_payload(
            replicate=0, x_Mo=0.25, lattice="fcc", site_class="ontop_Mo"
        ),
    ),
    _surface_row(
        structure_id="s_volmer_initial",
        family="adsorbate_state",
        subtype="volmer_initial",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        adsorbate_state="volmer_initial",
        reaction_pair_id="rxn_dry",
        reaction_role="volmer_initial",
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
    _surface_row(
        structure_id="s_volmer_final",
        family="adsorbate_state",
        subtype="volmer_final",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        adsorbate_state="volmer_final",
        reaction_pair_id="rxn_dry",
        reaction_role="volmer_final",
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
    _surface_row(
        structure_id="s_oxy_fcc111_025_low",
        family="oxygen_covered",
        subtype="O_low_coverage",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        adsorbate_state="O_low_coverage",
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
    _surface_row(
        structure_id="s_water_clean",
        family="explicit_water_precursor",
        subtype="solvated_clean",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        adsorbate_state="solvated_clean",
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
    _surface_row(
        structure_id="s_water_volmer_initial",
        family="explicit_water_precursor",
        subtype="solvated_volmer_initial",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        adsorbate_state="solvated_volmer_initial",
        reaction_pair_id="rxn_wet",
        reaction_role="solvated_volmer_initial",
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
    _surface_row(
        structure_id="s_water_volmer_final",
        family="explicit_water_precursor",
        subtype="solvated_volmer_final",
        facet_label="fcc(111)",
        lattice_family="fcc",
        nominal_parent_x_Mo=0.25,
        adsorbate_state="solvated_volmer_final",
        reaction_pair_id="rxn_wet",
        reaction_role="solvated_volmer_final",
        generator_config_json=_payload(replicate=0, x_Mo=0.25, lattice="fcc"),
    ),
]

# structure_id -> the on-disk state of its relaxation node. Everything not
# listed here succeeds.
NON_SUCCESS_RELAX: dict[str, str] = {
    # Blocked upstream: an impossible segregation state.
    "s_seg_fcc111_025_mo_rich_top": "waiting",
    # Ran, did not reach fmax.
    "s_water_volmer_final": "not_converged",
}
BLOCKED_MATERIALIZE: frozenset[str] = frozenset({"s_seg_fcc111_025_mo_rich_top"})

# A successful hypothesis whose descriptor extraction produced nothing
# usable, so descriptor-covered < production-successful.
NO_DESCRIPTOR: frozenset[str] = frozenset({"s_oxy_fcc111_025_low"})

# A planned node with no completion marker at all.
MISSING_MARKER_STRUCTURE = "s_clean_bcc110_100_r0"

# The expected hypothesis-level coverage state of every surface hypothesis
# that does NOT come out successful. Everything else succeeds.
NON_SUCCESS_STRUCTURE_STATES: dict[str, str] = {
    "s_seg_fcc111_025_mo_rich_top": "blocked",
    "s_water_volmer_final": "not_converged",
    MISSING_MARKER_STRUCTURE: "missing",
}


def _node(
    node_id: str,
    hypothesis_key: str,
    *,
    stage: str,
    node_kind: str,
    workflow_kind: str,
    bulk_id: str | None = None,
    surface_id: str | None = None,
    family: str | None = None,
    subtype: str | None = None,
    facet_label: str | None = None,
    x_Mo: float | None = None,
    reaction_pair_id: str | None = None,
    reaction_role: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {name: None for name in NODE_COLUMNS}
    row.update(
        {
            "node_id": node_id,
            "hypothesis_key": hypothesis_key,
            "stage": stage,
            "node_kind": node_kind,
            "workflow_kind": workflow_kind,
            "family": family,
            "subtype": subtype,
            "facet_label": facet_label,
            "nominal_x_Mo": x_Mo,
            "reaction_pair_id": reaction_pair_id,
            "reaction_role": reaction_role,
            "source_bulk_structure_id": bulk_id,
            "preview_surface_structure_id": surface_id,
        }
    )
    return row


def _build_nodes() -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Synthetic workflow nodes plus the on-disk state of each."""
    nodes: list[dict[str, Any]] = []
    states: dict[str, str] = {}

    for row in BULK_ROWS:
        structure_id = str(row["structure_id"])
        node_id = f"n_{structure_id}_relax"
        nodes.append(
            _node(
                node_id,
                f"bulk/{row['family']}/{structure_id}/relax",
                stage="A",
                node_kind="bulk_relax",
                workflow_kind="relaxation",
                bulk_id=structure_id,
                family=str(row["family"]),
                subtype=str(row["subtype"]),
                x_Mo=float(row["target_x_Mo"]),
            )
        )
        states[node_id] = "success"

    for row in SURFACE_ROWS:
        structure_id = str(row["structure_id"])
        base = f"surface/{structure_id}"
        materialize_id = f"n_{structure_id}_materialize"
        relax_id = f"n_{structure_id}_relax"
        common: dict[str, Any] = {
            "surface_id": structure_id,
            "family": str(row["family"]),
            "subtype": str(row["subtype"]),
            "facet_label": str(row["facet_label"]),
            "x_Mo": row["nominal_parent_x_Mo"],
            "reaction_pair_id": row["reaction_pair_id"],
            "reaction_role": row["reaction_role"],
        }
        nodes.append(
            _node(
                materialize_id,
                f"{base}/materialize",
                stage="C",
                node_kind="surface_derived_materialize",
                workflow_kind="materialize",
                **common,
            )
        )
        nodes.append(
            _node(
                relax_id,
                f"{base}/relax",
                stage="E",
                node_kind="interface_relax",
                workflow_kind="relaxation",
                **common,
            )
        )
        states[materialize_id] = (
            "blocked" if structure_id in BLOCKED_MATERIALIZE else "success"
        )
        states[relax_id] = NON_SUCCESS_RELAX.get(structure_id, "success")

    # One planned node whose completion marker never appeared on disk.
    states.pop(f"n_{MISSING_MARKER_STRUCTURE}_relax")

    # NEB follow-ups: one converged, one that ran but did not converge.
    nodes.append(
        _node(
            "n_neb_converged",
            "surface/rxn_dry/neb",
            stage="G",
            node_kind="neb",
            workflow_kind="neb",
            family="dry_volmer_neb",
            subtype="neb",
            facet_label="fcc(111)",
            x_Mo=0.25,
            reaction_pair_id="rxn_dry",
        )
    )
    nodes.append(
        _node(
            "n_neb_not_converged",
            "surface/rxn_dry_b/neb",
            stage="G",
            node_kind="neb",
            workflow_kind="neb",
            family="dry_volmer_neb",
            subtype="neb",
            facet_label="fcc(100)",
            x_Mo=0.25,
            reaction_pair_id="rxn_dry_b",
        )
    )
    states["n_neb_converged"] = "success"
    states["n_neb_not_converged"] = "not_converged"
    return nodes, states


_FAILURE_CLASSES = {
    "success": "none",
    "blocked": "invalid_materialization",
    "waiting": "missing_upstream",
    "not_converged": "not_converged",
    "failed": "execution_error",
}


def _write_node_results(
    results_root: Path, nodes: list[dict[str, Any]], states: dict[str, str]
) -> None:
    for node in nodes:
        node_id = str(node["node_id"])
        if node_id not in states:
            continue
        state = states[node_id]
        directory = results_root / "nodes" / node_id
        directory.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": 1,
            "node_id": node_id,
            "hypothesis_key": str(node["hypothesis_key"]),
            "stage": str(node["stage"]),
            "node_kind": str(node["node_kind"]),
            "workflow_kind": str(node["workflow_kind"]),
            "state": state,
            "failure_class": _FAILURE_CLASSES[state],
        }
        if node["node_kind"] == "neb":
            payload["converged"] = state == "success"
        (directory / "node_result.json").write_text(json.dumps(payload, indent=2))


def _descriptor_rows(nodes: list[dict[str, Any]], states: dict[str, str]) -> list[dict]:
    rows: list[dict[str, Any]] = []
    for node in nodes:
        node_id = str(node["node_id"])
        # Descriptors are extracted from relaxations, never from the
        # CPU-side materialization step.
        if not str(node["node_kind"]).endswith("relax"):
            continue
        if states.get(node_id) != "success":
            continue
        surface_id = node["preview_surface_structure_id"]
        if surface_id in NO_DESCRIPTOR:
            continue
        row: dict[str, Any] = {name: None for name in DESCRIPTOR_COLUMNS}
        row.update(
            {
                "descriptor_name": "oc25_structural_total_metal_x_Mo",
                "descriptor_group": "surface" if surface_id else "bulk",
                "hypothesis_key": str(node["hypothesis_key"]),
                "status": "computed",
                "safety_class": "reference_safe",
            }
        )
        rows.append(row)
    return rows


def _frame(rows: list[dict[str, Any]], columns: tuple[str, ...], extra: bool) -> Any:
    frame = pd.DataFrame(rows, columns=list(columns))
    if extra:
        for name, value in OUTCOME_COLUMNS.items():
            frame[name] = value
    return frame


def write_synthetic_case(
    base: Path, *, with_outcome_columns: bool = False
) -> dict[str, Any]:
    """Write a complete synthetic ensemble/campaign/results tree.

    With `with_outcome_columns=True`, every input table also carries
    `eta_100`, `activity`, `reward`, `rank`, `target` and `performance`
    columns. Neither the audit nor the plan may change because of them.
    """
    bulk_root = base / "ensembles" / "bulk"
    surface_root = base / "ensembles" / "surface"
    campaign_root = base / "campaigns" / "production_v1"
    results_root = base / "runtime" / "results"
    for directory in (bulk_root, surface_root, campaign_root, results_root):
        directory.mkdir(parents=True, exist_ok=True)

    nodes, states = _build_nodes()

    _frame(BULK_ROWS, BULK_COLUMNS, with_outcome_columns).to_csv(
        bulk_root / "structures.csv", index=False
    )
    _frame(SURFACE_ROWS, SURFACE_COLUMNS, with_outcome_columns).to_csv(
        surface_root / "surface_structures.csv", index=False
    )
    _frame(
        [
            {
                "site_id": "site_1",
                "parent_surface_structure_id": "s_clean_fcc111_025_r0",
                "geometric_site_type": "ontop",
                "local_chemistry_class": "ontop_Ni",
            },
            {
                "site_id": "site_2",
                "parent_surface_structure_id": "s_clean_fcc111_025_r0",
                "geometric_site_type": "ontop",
                "local_chemistry_class": "ontop_Mo",
            },
        ],
        SITE_COLUMNS,
        with_outcome_columns,
    ).to_csv(surface_root / "adsorption_sites.csv", index=False)
    _frame(nodes, NODE_COLUMNS, with_outcome_columns).to_csv(
        campaign_root / "workflow_nodes.csv", index=False
    )

    descriptor_dir = results_root / "descriptors"
    descriptor_dir.mkdir(parents=True, exist_ok=True)
    _frame(
        _descriptor_rows(nodes, states), DESCRIPTOR_COLUMNS, with_outcome_columns
    ).to_csv(descriptor_dir / "descriptors.csv", index=False)

    _write_node_results(results_root, nodes, states)

    return {
        "bulk_root": bulk_root,
        "surface_root": surface_root,
        "campaign_root": campaign_root,
        "results_root": results_root,
        "descriptor_table": descriptor_dir / "descriptors.csv",
        "node_states": states,
        "n_bulk_source": len(BULK_ROWS),
        "n_surface_source": len(SURFACE_ROWS),
    }


def write_synthetic_bulk_config(base: Path) -> Path:
    """A bulk config whose supported compositions match the synthetic data."""
    path = base / "bulk_ensemble_coverage.yaml"
    path.write_text(yaml.safe_dump(small_config_dict(), sort_keys=False))
    return path


def write_synthetic_surface_config(base: Path) -> Path:
    """A surface config whose facets/compositions match the synthetic data.

    `disordered_bcc.x_Mo` keeps the pure-Mo endpoint so the planner has a
    reference-only stratum to classify.
    """
    raw = small_surface_config_dict()
    raw["disordered_bcc"].update({"x_Mo": [0.25, 0.5, 1.0], "facets": [[1, 1, 0]]})
    path = base / "surface_ensemble_coverage.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def synthetic_bulk_config(base: Path) -> BulkEnsembleConfig:
    return load_bulk_ensemble_config(write_synthetic_bulk_config(base))


def synthetic_surface_config(base: Path) -> SurfaceEnsembleConfig:
    return load_surface_ensemble_config(write_synthetic_surface_config(base))


def plan_policy() -> EnsembleV2PlanConfig:
    return load_v2_plan_config(V2_PLAN_CONFIG_PATH)
