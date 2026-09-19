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
from presage.ensemble.surface.records import realization_suffix

# Volmer endpoint roles, as they appear at the head of a record subtype.
# A subtype may now carry a realization suffix (`volmer_final#pair1`), so
# the role is the part before it.
_VOLMER_ROLES = ("volmer_initial", "volmer_final")


def _role(subtype: str) -> str:
    return subtype.split("#", 1)[0]


def _index(payload: dict[str, Any], field: str) -> int:
    """A realization index from a recorded recipe payload.

    Absent means the frozen v1 single realization, which is index 0. A v1
    record therefore resolves to exactly the pre-axis identity and the
    pre-axis materialization.
    """
    value = payload.get(field)
    return 0 if value is None else int(value)


def _axis_fields(**indices: int) -> dict[str, Any]:
    """Realization indices to record in a materialization recipe.

    A ZERO index is OMITTED, not written as 0. A recipe is hashed into the
    production node ID, so writing `index: 0` into a frozen v1 recipe would
    change every v1 node ID and silently invalidate the committed
    production_v1 plan. Omission is therefore load-bearing, not tidiness:
    an absent index reads back as 0 everywhere it is consumed.
    """
    return {name: index for name, index in indices.items() if index}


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
        # A stepped LAYOUT is an independent hypothesis, exactly as a
        # disordered replicate is, so it has to reach the key -- otherwise
        # two distinct layouts of one (x_Mo, state) collapse onto one
        # campaign identity and one of them is silently dropped.
        #
        # The suffix is OMITTED for replicate 0 (and for a frozen v1
        # payload, which carries no `replicate` key at all), so every v1
        # stepped key stays byte-identical. The flat disordered key spells
        # `/rep0` out because it always had it; this one cannot start now
        # without rewriting frozen v1 identity.
        replicate = _index(payload, "replicate")
        tail = f"/rep{replicate}" if replicate else ""
        return (
            f"surface/root/{facet}/{format_x(float(payload['x_Mo']))}"
            f"/{payload['state']}{tail}"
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
        # `solvated_clean` is not a reaction endpoint, so it carries the
        # packing axis alone; the solvated endpoints carry both.
        suffix = realization_suffix(
            pair_index=_index(payload, "volmer_pair_index"),
            packing_index=_index(payload, "water_packing_index"),
        )
        return f"{parent_key}/water:{payload['solvent_state']}{suffix}"
    if family == "adsorbate_state":
        role = _role(subtype)
        if role in _VOLMER_ROLES:
            suffix = realization_suffix(pair_index=_index(payload, "volmer_pair_index"))
            return f"{parent_key}/volmer:{role}{suffix}"
        adsorbate = payload.get("adsorbate")
        site_class = payload.get("site_class")
        if adsorbate is None or site_class is None:
            raise RecipeError(
                f"adsorbate_state {row['structure_id']} has no adsorbate/site_class "
                "in its recorded recipe"
            )
        # The site CLASS still names the hypothesis; the representative
        # index distinguishes two distinct members of that same class.
        suffix = realization_suffix(
            representative_index=_index(payload, "site_representative_index")
        )
        return f"{parent_key}/ads:{adsorbate}@{site_class}{suffix}"
    raise RecipeError(f"unsupported surface family for a hypothesis key: {family!r}")


def water_group_discriminator(row: dict[str, Any]) -> str:
    """What separates two explicit-water materialization groups of one parent.

    A joint water group is exactly ONE solvent packing shared by the states
    built from it. Two packings, or two reaction pairs, are separate solvent
    builds and must not be materialized together. Realization 0 of both axes
    returns the empty string, so a frozen v1 parent still forms the single
    group v1 formed.
    """
    payload = _payload(row)
    return realization_suffix(
        pair_index=_index(payload, "volmer_pair_index"),
        packing_index=_index(payload, "water_packing_index"),
    )


def joint_group_suffix(members: list[dict[str, Any]]) -> str:
    """Realization suffix for a jointly materialized group's hypothesis key.

    Taken from the members that carry a realization index; `solvated_clean`
    carries only the packing axis, so the pair index comes from its
    endpoint siblings. Realization 0 yields the frozen v1 key unchanged.
    """
    pair = max(
        (_index(_payload(member), "volmer_pair_index") for member in members),
        default=0,
    )
    packing = max(
        (_index(_payload(member), "water_packing_index") for member in members),
        default=0,
    )
    return realization_suffix(pair_index=pair, packing_index=packing)


def root_materialization_recipe(row: dict[str, Any]) -> dict[str, Any]:
    """Frozen recipe for rebuilding a root surface on production geometry.

    The preview lattice constant is deliberately absent: the production
    build reads its lattice parameter from the relaxed bulk results
    resolved upstream.
    """
    payload = _payload(row)
    family = str(row["family"])

    if family == "stepped_surface":
        # `replicate` / `layout_attempt` select the LATERAL layout and must
        # be rebuildable, or production would materialize the same slab for
        # two different stepped hypotheses. Both are omitted when zero, so a
        # frozen v1 stepped recipe -- and therefore its node ID -- is
        # unchanged.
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
            **_axis_fields(
                replicate=_index(payload, "replicate"),
                layout_attempt=_index(payload, "layout_attempt"),
            ),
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


def _volmer_site_recipe(payload: dict[str, Any]) -> dict[str, Any]:
    """The frozen identity of ONE Volmer site pair.

    A chemistry class alone stopped being a unique site identity the moment
    a class could hold several distinct representatives, and it was never a
    pair identity once a parent could carry several pairs. Production
    therefore rebuilds the pair from (class, representative index) on both
    sides plus the pair index, instead of re-running the selector and
    always getting pair 0 back.
    """
    return {
        "water_site_class": payload["volmer_water_site"],
        "h_site_class": payload["volmer_h_site"],
        **_axis_fields(
            water_site_representative_index=_index(
                payload, "volmer_water_site_representative_index"
            ),
            h_site_representative_index=_index(
                payload, "volmer_h_site_representative_index"
            ),
            pair_index=_index(payload, "volmer_pair_index"),
        ),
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
        recipe: dict[str, Any] = {
            "kind": "explicit_water_precursor",
            "solvent_state": payload["solvent_state"],
            "target_density_g_cm3": round(float(payload["target_density_g_cm3"]), 8),
            "solvent_thickness_A": round(float(payload["solvent_thickness_A"]), 8),
            "repack_around_relaxed_parent": True,
            "equilibrated": False,
            "counterions": None,
            "derive_from": "relaxed_production_parent",
            # The packing index is part of the RECIPE, not an incidental
            # label: production re-packs around the relaxed parent, and it
            # must re-pack the packing this hypothesis names rather than
            # collapsing every packing onto the v1 seed.
            **_axis_fields(water_packing_index=_index(payload, "water_packing_index")),
        }
        if payload.get("volmer_water_site") is not None:
            recipe.update(_volmer_site_recipe(payload))
        return recipe
    if family == "adsorbate_state":
        role = _role(subtype)
        if role in _VOLMER_ROLES:
            return {
                "kind": "dry_volmer_state",
                "role": role,
                "materialize_pair_jointly": True,
                "preserve_reactive_triad_ordering": True,
                "derive_from": "relaxed_production_parent",
                **_volmer_site_recipe(payload),
            }
        return {
            "kind": "adsorbate_state",
            "adsorbate": payload["adsorbate"],
            "site_class": payload["site_class"],
            # Which representative of that class: absent on a frozen v1
            # record, which resolves to 0, the representative a
            # single-representative catalog retains.
            **_axis_fields(
                site_representative_index=_index(payload, "site_representative_index")
            ),
            "require_exact_site_class_match": True,
            "derive_from": "relaxed_production_parent",
        }
    raise RecipeError(f"unsupported surface family for a recipe: {family!r}")
