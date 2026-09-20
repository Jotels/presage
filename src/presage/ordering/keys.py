"""v3 hypothesis keys and materialization recipes.

Two families of identity live here:

* NEW v3 hypotheses (ordering swaps, double swaps, migration endpoints,
  SQS cells for new compositions) get their own keys and recipes.
* INHERITED hypothesis kinds (dry Volmer pairs, oxygen coverage, explicit
  water) are keyed and recipe'd by calling the FROZEN `presage.campaign.keys`
  code on a synthetic PR4-shaped row. That is deliberate: it guarantees a
  v3 Volmer pair on a reused v2 parent is not merely "similar" to the v2
  node but hashes to the identical node ID.
"""

from __future__ import annotations

import json
from typing import Any

from presage.campaign import keys as campaign_keys
from presage.campaign.keys import format_x
from presage.ensemble.composition import canonical_x
from presage.ensemble.surface.records import realization_suffix
from presage.ordering.doubles import DoubleSwap
from presage.ordering.migration import MigrationEvent
from presage.ordering.swaps import SWAP_CLASS_DEFINITIONS, SwapEvent

REPRESENTATIVE_SELECTION = "structural_energy_blind_v3"


# --- New bulk compositions --------------------------------------------------


def sqs_cell_key(*, lattice: str, x_Mo: float, replicate: int) -> str:
    return f"bulk/sqs_v3/{lattice}/{format_x(x_Mo)}/rep{replicate}"


def sqs_cell_recipe(
    *, lattice: str, x_Mo: float, replicate: int, bulk_config: Any
) -> dict[str, Any]:
    """Deterministic instruction for generating one SQS cell later.

    Mirrors `presage.ensemble.sqs.generate_one_sqs` field for field,
    including its SHA256 seed rule, so the materializer reproduces exactly
    the structure the frozen generator would have produced.
    """
    sqs = bulk_config.sqs
    return {
        "kind": "sqs_cell",
        "lattice": lattice,
        "x_Mo": canonical_x(x_Mo),
        "n_atoms": int(sqs.n_atoms),
        "replicate": int(replicate),
        "pair_cutoff_A": float(sqs.pair_cutoff_A),
        "triplet_cutoff_A": float(sqs.triplet_cutoff_A),
        "n_steps": int(sqs.n_steps),
        "include_smaller_cells": bool(sqs.include_smaller_cells),
        "project_seed": int(bulk_config.project_seed),
        "seed_rule": "derive_seed(project_seed, 'sqs', lattice, x_Mo, replicate)",
        "generator": "icet_sqs_simulated_annealing",
    }


def oc25_reference_v3_key(*, lattice: str, x_Mo: float, replicate: int) -> str:
    return f"bulk/oc25_reference_v3/{lattice}/{format_x(x_Mo)}/rep{replicate}"


# --- Metastability / distortion arm ----------------------------------------


def distorted_cell_key(*, lattice: str, x_Mo: float, replicate: int, mode: str) -> str:
    """Key for one frozen distortion mode applied to a NEW v3 SQS cell.

    A v2-covered composition does NOT use this key: its distorted cells
    already exist on disk and are keyed by their PR3 structure ID through
    `campaign.keys.bulk_hypothesis_key`, which is what makes those nodes
    byte-identical to v2's and therefore reusable.
    """
    return f"bulk/distorted_v3/{lattice}/{format_x(x_Mo)}/rep{replicate}/{mode}"


def distortion_amplitude_payload(*, mode: str, bulk_config: Any) -> dict[str, Any]:
    """The amplitude fields of one mode, read from the FROZEN v2 bulk config.

    Mirrors `presage.ensemble.distortions._payload` field for field: v3
    invents no distortion type and no amplitude.
    """
    settings = bulk_config.distortions
    if mode == "volume_compressed":
        return {"volume_scale": float(settings.volume_compressed)}
    if mode == "volume_expanded":
        return {"volume_scale": float(settings.volume_expanded)}
    if mode == "rattled":
        return {"rattle_sigma_A": float(settings.rattle_sigma_A)}
    if mode == "strained_rattled":
        return {
            "strain_matrix": [
                [float(v) for v in row] for row in settings.strain_matrix
            ],
            "rattle_sigma_A": float(settings.strain_rattle_sigma_A),
        }
    raise ValueError(f"unknown distortion mode {mode!r}")


def distortion_recipe(
    *,
    mode: str,
    parent_hypothesis_key: str,
    crystalline_reference_key: str,
    bulk_config: Any,
) -> dict[str, Any]:
    """Frozen instruction for rebuilding one distorted cell.

    Applied to the GENERATED (unrelaxed) SQS parent, exactly as the v2
    distortion stage does -- not to the relaxed cell, which would make the
    penalty a different quantity.
    """
    return {
        "kind": "bulk_distortion",
        "distortion": mode,
        "parent_hypothesis_key": parent_hypothesis_key,
        "crystalline_reference_hypothesis_key": crystalline_reference_key,
        "apply_to": "generated_unrelaxed_sqs_parent",
        "grammar": "frozen_v2_distortion_modes",
        "preserve_composition": True,
        "project_seed": int(bulk_config.project_seed),
        "seed_rule": (
            "derive_seed(project_seed, 'distortion', mode, parent_structure_id)"
        ),
        **distortion_amplitude_payload(mode=mode, bulk_config=bulk_config),
    }


# --- Single and double swaps ------------------------------------------------


def swap_key(
    parent_key: str, event: SwapEvent, *, representative_index: int | None
) -> str:
    """`.../swap:A`, `.../swap:A#rep1`, or `.../swap:A#c12-40` for a
    double-swap component that is not a class representative."""
    if representative_index is None:
        return (
            f"{parent_key}/swap:{event.swap_class}#c{event.ni_index}-{event.mo_index}"
        )
    suffix = f"#rep{representative_index}" if representative_index else ""
    return f"{parent_key}/swap:{event.swap_class}{suffix}"


def swap_recipe(
    event: SwapEvent, *, representative_index: int | None
) -> dict[str, Any]:
    ni_role, mo_role, kind = SWAP_CLASS_DEFINITIONS[event.swap_class]
    recipe: dict[str, Any] = {
        "kind": "ordering_swap",
        "swap_class": event.swap_class,
        "swap_kind": kind,
        "swaps": [event.recipe()],
        "preserve_total_composition": True,
        "preserve_fixed_substrate_chemistry": True,
        "require_recorded_species_at_indices": True,
        "derive_from": "relaxed_production_parent",
        "selection": REPRESENTATIVE_SELECTION,
    }
    if representative_index is not None:
        recipe["representative_index"] = representative_index
    else:
        recipe["role"] = "double_swap_component"
    return recipe


def double_swap_key(parent_key: str, double: DoubleSwap) -> str:
    return f"{parent_key}/dswap:{double.label}"


def double_swap_recipe(
    double: DoubleSwap, *, component_keys: tuple[str, str]
) -> dict[str, Any]:
    return {
        "kind": "ordering_double_swap",
        **double.recipe_payload(),
        "component_hypothesis_keys": list(component_keys),
        "preserve_total_composition": True,
        "preserve_fixed_substrate_chemistry": True,
        "require_recorded_species_at_indices": True,
        "derive_from": "relaxed_production_parent",
        "selection": REPRESENTATIVE_SELECTION,
    }


# --- Migration ------------------------------------------------------------------


def migration_group_key(parent_key: str, event: MigrationEvent) -> str:
    return f"{parent_key}/mig:{event.label}"


def migration_member_key(group_key: str, role: str) -> str:
    return f"{group_key}/{role}"


def migration_pair_recipe(event: MigrationEvent, group_key: str) -> dict[str, Any]:
    members = [
        {
            "hypothesis_key": migration_member_key(group_key, role),
            "kind": "vacancy_migration_endpoint",
            "role": role,
            **event.recipe(),
            "derive_from": "relaxed_production_parent",
        }
        for role in ("migration_initial", "migration_final")
    ]
    return {
        "kind": "vacancy_migration_pair",
        "members": sorted(members, key=lambda m: str(m["hypothesis_key"])),
        "materialize_jointly": True,
        "share_common_cell": True,
        "share_atom_ordering": True,
        "single_moving_atom": True,
    }


def oxygen_migration_group_key(
    parent_key: str, event: MigrationEvent, *, oxygen_state: str
) -> str:
    return f"{parent_key}/mig_O{oxygen_state}:{event.label}"


def oxygen_migration_pair_recipe(
    event: MigrationEvent,
    group_key: str,
    *,
    oxygen_state: str,
    target_coverage_ML: float,
    clean_group_key: str,
) -> dict[str, Any]:
    """Both O-covered endpoints of ONE migration event, from one build.

    The oxygen layer is placed ONCE, on the relaxed parent, before the
    vacancy is formed, and the identical placement is carried into both
    endpoints -- so the only difference between them remains the single
    migrating atom. Sites coordinating the vacancy or the migrating atom
    are excluded so an adsorbate cannot sit on the hop itself and turn the
    barrier into a different reaction coordinate.
    """
    members = [
        {
            "hypothesis_key": migration_member_key(group_key, role),
            "kind": "oxygen_conditioned_migration_endpoint",
            "role": role,
            "oxygen_state": oxygen_state,
            "target_coverage_ML": round(float(target_coverage_ML), 8),
            **event.recipe(),
            "derive_from": "relaxed_production_parent",
        }
        for role in ("migration_initial", "migration_final")
    ]
    return {
        "kind": "oxygen_conditioned_migration_pair",
        "members": sorted(members, key=lambda m: str(m["hypothesis_key"])),
        "materialize_jointly": True,
        "share_common_cell": True,
        "share_atom_ordering": True,
        "share_oxygen_placement": True,
        "single_moving_atom": True,
        "oxygen_state": oxygen_state,
        "target_coverage_ML": round(float(target_coverage_ML), 8),
        "oxygen_placement": "deterministic_greedy_spaced_before_vacancy",
        "exclude_sites_coordinating_parent_indices": sorted(
            {int(event.vacancy_index), int(event.migrating_index)}
        ),
        "move_metal_in_response_to_oxygen": False,
        "clean_counterpart_hypothesis_key": clean_group_key,
    }


# --- Inherited kinds, through the frozen campaign key code ------------------


def _row(family: str, subtype: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "family": family,
        "subtype": subtype,
        "generator_config_json": json.dumps(payload),
        "structure_id": "v3-synthetic-row",
    }


def volmer_member(
    parent_key: str, *, role: str, pair_payload: dict[str, Any], pair_index: int
) -> tuple[str, dict[str, Any]]:
    """(hypothesis key, recipe) of one dry Volmer endpoint, byte-identical
    to what a PR4 record with this payload would have produced."""
    row = _row(
        "adsorbate_state",
        f"{role}{realization_suffix(pair_index=pair_index)}",
        pair_payload,
    )
    return (
        campaign_keys.surface_child_key(parent_key=parent_key, row=row),
        campaign_keys.child_materialization_recipe(row),
    )


def volmer_group_key(parent_key: str, *, pair_index: int) -> str:
    return f"{parent_key}/volmer_pair{realization_suffix(pair_index=pair_index)}"


def joint_recipe(
    kind: str, members: list[dict[str, Any]], *, water: bool
) -> dict[str, Any]:
    """The joint materialization recipe production_v2 writes for a reaction
    pair or a solvent packing, field for field."""
    return {
        "kind": kind,
        "members": sorted(members, key=lambda r: str(r["hypothesis_key"])),
        "materialize_jointly": True,
        "share_common_cell": True,
        "share_nonreactive_substrate_ordering": True,
        "share_spectator_water": water,
    }


def oxygen_member(
    parent_key: str, *, oxygen_state: str, target_coverage_ML: float
) -> tuple[str, dict[str, Any]]:
    row = _row(
        "oxygen_covered",
        f"O_{oxygen_state}_coverage",
        {"oxygen_state": oxygen_state, "target_coverage_ML": target_coverage_ML},
    )
    return (
        campaign_keys.surface_child_key(parent_key=parent_key, row=row),
        campaign_keys.child_materialization_recipe(row),
    )


def water_member(
    parent_key: str,
    *,
    solvent_state: str,
    packing_index: int,
    surface_config: Any,
    pair_payload: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    settings = surface_config.explicit_water
    payload: dict[str, Any] = {
        "solvent_state": solvent_state,
        "target_density_g_cm3": settings.target_density_g_cm3,
        "solvent_thickness_A": settings.solvent_thickness_A,
        "water_packing_index": packing_index,
    }
    if pair_payload is not None:
        payload.update(pair_payload)
    pair_index = int(payload.get("volmer_pair_index", 0) or 0)
    suffix = (
        realization_suffix(pair_index=pair_index, packing_index=packing_index)
        if pair_payload is not None
        else realization_suffix(packing_index=packing_index)
    )
    row = _row("explicit_water_precursor", f"{solvent_state}{suffix}", payload)
    return (
        campaign_keys.surface_child_key(parent_key=parent_key, row=row),
        campaign_keys.child_materialization_recipe(row),
    )


def water_group_key(parent_key: str, *, pair_index: int, packing_index: int) -> str:
    return (
        f"{parent_key}/water_pack"
        f"{realization_suffix(pair_index=pair_index, packing_index=packing_index)}"
    )
