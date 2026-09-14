"""Semantic hypothesis keys and production materialization recipes.

A SEMANTIC HYPOTHESIS KEY is the stable link

    PR4 preview record  ->  production workflow node  ->  production structure

It names the scientific hypothesis ("the Mo-enriched top layer of the
fcc(111) x_Mo=0.20 replicate-0 slab"), never a particular set of
coordinates. That is what lets a production node exist and keep its
identity before the production structure has been computed.

A MATERIALIZATION RECIPE is the frozen instruction set for rebuilding that
hypothesis on top of a RELAXED production parent. It deliberately excludes
every preview-derived coordinate and the PR3-interpolated preview lattice
constant: production geometry comes from relaxed bulk results, so baking a
preview number into the recipe would silently make production identity
depend on preview geometry.

The PR4 preview structure ID is kept only as provenance
(`preview_surface_structure_id`), and is never used as a production
structure ID.
"""

from __future__ import annotations

import json
from typing import Any

from presage.ensemble.composition import canonical_x


def format_x(x_Mo: float) -> str:
    """Composition slug used inside hypothesis keys."""
    return f"x{canonical_x(x_Mo):.4f}"


def bulk_hypothesis_key(*, family: str, structure_id: str) -> str:
    """Key for a PR3 bulk hypothesis.

    PR3 structures already exist and are frozen, so the exact-representation
    structure ID *is* the hypothesis identity here -- unlike the surface
    layer, where production coordinates do not exist yet.
    """
    return f"bulk/{family}/{structure_id}"


def melt_quench_hypothesis_key(structure_id: str) -> str:
    return f"bulk/melt_quench/{structure_id}"


def production_lattice_key(*, lattice: str, x_Mo: float) -> str:
    """Key for the resolved production lattice parameter of one
    (lattice family, exact composition) pair."""
    return f"bulk/production_lattice/{lattice}/{format_x(x_Mo)}"


def oc25_reference_key(structure_id: str) -> str:
    return f"bulk/oc25_reference/{structure_id}"


def _payload(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("generator_config_json")
    if not isinstance(raw, str) or not raw:
        return {}
    parsed: dict[str, Any] = json.loads(raw)
    return parsed


class RecipeError(ValueError):
    """Raised when a PR4 record cannot be turned into a production recipe.

    Never downgraded into a silent substitution: the planner records a
    blocked node and an explicit generation issue instead.
    """


def surface_root_key(row: dict[str, Any]) -> str:
    """Hypothesis key for a root surface (clean slab or stepped slab)."""
    payload = _payload(row)
    family = str(row["family"])
    facet = str(row["facet_label"])

    if family == "stepped_surface":
        return (
            f"surface/root/{facet}/{format_x(float(payload['x_Mo']))}"
            f"/{payload['state']}"
        )
    if str(row["lattice_family"]) == "ordered":
        return f"surface/root/{facet}/term{int(row['termination_index'])}"
    return (
        f"surface/root/{facet}/{format_x(float(payload['x_Mo']))}"
        f"/rep{int(payload['replicate'])}/bulk_like"
    )


def surface_child_key(*, parent_key: str, row: dict[str, Any]) -> str:
    """Hypothesis key for any hypothesis derived from a parent surface."""
    payload = _payload(row)
    family = str(row["family"])
    subtype = str(row["subtype"])

    if family == "segregation_variant":
        state = payload.get("segregation_state") or payload.get("swap_state") or subtype
        return f"{parent_key}/seg:{state}"
    if family == "surface_vacancy":
        species = str(row["removed_species"])
        return f"{parent_key}/vac:{species}"
    if family == "oxygen_covered":
        return f"{parent_key}/ocov:{payload['oxygen_state']}"
    if family == "explicit_water_precursor":
        return f"{parent_key}/water:{payload['solvent_state']}"
    if family == "adsorbate_state":
        if subtype in ("volmer_initial", "volmer_final"):
            return f"{parent_key}/volmer:{subtype}"
        adsorbate = payload.get("adsorbate")
        site_class = payload.get("site_class")
        if adsorbate is None or site_class is None:
            raise RecipeError(
                f"adsorbate_state {row['structure_id']} has no adsorbate/site_class "
                "in its recorded recipe"
            )
        return f"{parent_key}/ads:{adsorbate}@{site_class}"
    raise RecipeError(f"unsupported surface family for a hypothesis key: {family!r}")


def root_materialization_recipe(row: dict[str, Any]) -> dict[str, Any]:
    """Frozen recipe for rebuilding a root surface on production geometry.

    The preview lattice constant is deliberately absent: the production
    build reads its lattice parameter from the relaxed bulk results
    resolved upstream.
    """
    payload = _payload(row)
    family = str(row["family"])

    if family == "stepped_surface":
        return {
            "kind": "stepped_root_slab",
            "lattice": payload["lattice"],
            "miller_index": list(payload["miller_index"]),
            "x_Mo": canonical_x(float(payload["x_Mo"])),
            "size": list(payload["size"]),
            "vacuum_A": float(payload["vacuum_A"]),
            "state": payload["state"],
            "fixed_layer_count": int(row["fixed_layer_count"]),
            "lattice_parameter_source": "production_relaxed_bulk",
        }
    if str(row["lattice_family"]) == "ordered":
        return {
            "kind": "ordered_root_slab",
            "phase": payload["phase"],
            "miller_index": list(payload["miller_index"]),
            "termination_index": int(row["termination_index"]),
            "min_slab_size_A": float(payload["min_slab_size_A"]),
            "min_vacuum_size_A": float(payload["min_vacuum_size_A"]),
            "lateral_repeat": list(payload["lateral_repeat"]),
            "parent_source": "relaxed_pr3_ordered_parent",
        }
    return {
        "kind": "disordered_root_slab",
        "lattice": payload["lattice"],
        "miller_index": list(payload["miller_index"]),
        "x_Mo": canonical_x(float(payload["x_Mo"])),
        "size": list(payload["size"]),
        "vacuum_A": float(payload["vacuum_A"]),
        "replicate": int(payload["replicate"]),
        "layout_attempt": int(payload.get("layout_attempt", 0)),
        "fixed_layer_count": int(row["fixed_layer_count"]),
        "lattice_parameter_source": "production_relaxed_bulk",
    }


def child_materialization_recipe(row: dict[str, Any]) -> dict[str, Any]:
    """Frozen recipe for rebuilding a derived hypothesis on a RELAXED
    production parent."""
    payload = _payload(row)
    family = str(row["family"])
    subtype = str(row["subtype"])

    if family == "segregation_variant":
        state = payload.get("segregation_state") or payload.get("swap_state") or subtype
        return {
            "kind": "segregation_variant",
            "segregation_state": state,
            "preserve_total_composition": True,
            "preserve_fixed_substrate_chemistry": True,
            "derive_from": "relaxed_production_parent",
        }
    if family == "surface_vacancy":
        return {
            "kind": "surface_vacancy",
            "removed_species": str(row["removed_species"]),
            "selection": "deterministic_top_layer_match",
            "substitution_policy": "never_substitute",
            "derive_from": "relaxed_production_parent",
        }
    if family == "oxygen_covered":
        return {
            "kind": "oxygen_coverage",
            "oxygen_state": payload["oxygen_state"],
            "target_coverage_ML": round(float(payload["target_coverage_ML"]), 8),
            "site_selection": "deterministic_greedy_spaced",
            "move_metal_in_response_to_oxygen": False,
            "derive_from": "relaxed_production_parent",
        }
    if family == "explicit_water_precursor":
        return {
            "kind": "explicit_water_precursor",
            "solvent_state": payload["solvent_state"],
            "target_density_g_cm3": round(float(payload["target_density_g_cm3"]), 8),
            "solvent_thickness_A": round(float(payload["solvent_thickness_A"]), 8),
            "repack_around_relaxed_parent": True,
            "equilibrated": False,
            "counterions": None,
            "derive_from": "relaxed_production_parent",
        }
    if family == "adsorbate_state":
        if subtype in ("volmer_initial", "volmer_final"):
            return {
                "kind": "dry_volmer_state",
                "role": subtype,
                "water_site_class": payload["volmer_water_site"],
                "h_site_class": payload["volmer_h_site"],
                "materialize_pair_jointly": True,
                "preserve_reactive_triad_ordering": True,
                "derive_from": "relaxed_production_parent",
            }
        return {
            "kind": "adsorbate_state",
            "adsorbate": payload["adsorbate"],
            "site_class": payload["site_class"],
            "require_exact_site_class_match": True,
            "derive_from": "relaxed_production_parent",
        }
    raise RecipeError(f"unsupported surface family for a recipe: {family!r}")
