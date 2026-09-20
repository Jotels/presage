"""Predeclared v3 RECIPE-BRIDGE descriptors -- NOT atomistic result descriptors.

`presage.ordering.contract.v3_descriptors()` declares quantities computable
ENTIRELY from v3 UMA results (forward/reverse migration barriers, directed
mobility proxies, ordering/HER/geometry/metastability quantities). Those,
and only those, may ever be assigned to a v3 descriptor-extraction workflow
node (`presage.ordering.plan._Planner.plan_descriptors`).

The experiment RECIPE layer separately owns deposition current density `j`,
deposition temperature, deposition time `t` and integrated deposition charge
`Q`. Coupling those to a barrier-derived mobility proxy is a genuinely
different computation: it needs recipe metadata the UMA campaign never
touches, and it is deliberately NOT wired into any v3 workflow node.

Declaring the bridge HERE, now, before a single v3 UMA result exists, is
what keeps it label-blind: the formula and its chosen atomistic basis are
fixed in advance, so it cannot later be invented -- or quietly adjusted --
after inspecting any experimental performance.

`RecipeBridgeDescriptor` is a separate model from
`presage.campaign.descriptors.DescriptorDefinition` on purpose: it has no
`source_node_kinds` (it draws from an already-extracted v3 descriptor VALUE,
not from a workflow node), and it names `recipe_variables` that the UMA
extractor never reads.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

RECIPE_BRIDGE_CONTRACT_VERSION = 1

# The declared representative: v3's process-coupling bridge always uses the
# FORWARD barrier's rate-limiting (max, i.e. most conservative) aggregate.
# Forward (E_forward^double-dagger = max(E_path) - E_initial) is the barrier
# an atom must cross to move AWAY from where deposition just placed it --
# directly the "escape from burial" step the historical burial-vs-mobility
# hypothesis is about. Reverse is not used here: bridging BOTH directions
# would double every coupling below for a choice the recipe layer cannot
# yet distinguish between, which is the "explicitly chosen aggregate"
# the campaign was asked to declare rather than leaving implicit.
BRIDGE_DIRECTION: Literal["forward"] = "forward"
BRIDGE_ATOMISTIC_BASIS = "v3_migration_mobility_forward_rate_limiting_barrier_eV"
BRIDGE_MOBILITY_PROXY = "v3_migration_mobility_forward_proxy_M_T"


class RecipeBridgeDescriptor(BaseModel):
    """One label-blind coupling of a recipe variable to a v3 atomistic
    mobility basis. Declared, never computed, by the UMA descriptor
    extractor -- see the module docstring."""

    model_config = ConfigDict(extra="forbid")

    name: str
    formula: str
    units: str
    notes: str
    # The v3 descriptor (from `presage.ordering.contract.v3_descriptors()`)
    # this bridge is built from. Must resolve to a real, present descriptor
    # name; `validate_recipe_bridge_descriptors` checks this.
    atomistic_basis: str
    # Experiment-recipe variables this descriptor needs. Never a UMA task,
    # never a workflow node kind: the recipe layer supplies these, not any
    # v3 campaign result.
    recipe_variables: tuple[str, ...]
    computed_by: Literal[
        "future_recipe_bridge_extractor_not_the_uma_descriptor_extractor"
    ]
    assigned_to_v3_workflow_node: Literal[False]
    historical_outcome_values_used: Literal[False]


RECIPE_BRIDGE_DESCRIPTORS: tuple[RecipeBridgeDescriptor, ...] = (
    RecipeBridgeDescriptor(
        name="v3_bridge_burial_to_mobility_j_over_M_forward",
        formula=(
            f"j / {BRIDGE_MOBILITY_PROXY}(T_recipe), j = deposition current density"
        ),
        units="mA/cm^2 (dimensionless denominator)",
        notes=(
            "Burial-to-mobility proxy: arrival/burial rate against the "
            "FORWARD, rate-limiting barrier-derived mobility. Replaces the "
            "historical fixed-Ea Arrhenius factor with a calculated one. "
            "Computed later from the frozen v3 atomistic basis and known "
            "recipe variables only -- never from any outcome value."
        ),
        atomistic_basis=BRIDGE_ATOMISTIC_BASIS,
        recipe_variables=("j", "T_recipe"),
        computed_by="future_recipe_bridge_extractor_not_the_uma_descriptor_extractor",
        assigned_to_v3_workflow_node=False,
        historical_outcome_values_used=False,
    ),
    RecipeBridgeDescriptor(
        name="v3_bridge_mobility_opportunity_t_times_M_forward",
        formula=f"t_deposition * {BRIDGE_MOBILITY_PROXY}(T_recipe)",
        units="s (dimensionless factor)",
        notes=(
            "Mobility opportunity accumulated over the deposition time, using "
            "the FORWARD rate-limiting barrier. Not a diffusion length: no "
            "prefactor and no hop distance are asserted."
        ),
        atomistic_basis=BRIDGE_ATOMISTIC_BASIS,
        recipe_variables=("t_deposition", "T_recipe"),
        computed_by="future_recipe_bridge_extractor_not_the_uma_descriptor_extractor",
        assigned_to_v3_workflow_node=False,
        historical_outcome_values_used=False,
    ),
    RecipeBridgeDescriptor(
        name="v3_bridge_charge_dose_coupled_mobility_Q_times_M_forward",
        formula=(
            f"|Q| * {BRIDGE_MOBILITY_PROXY}(T_recipe), Q = integrated deposition charge"
        ),
        units="C (dimensionless factor)",
        notes=(
            "Charge/dose-coupled mobility, the FORWARD-barrier-derived "
            "counterpart of the existing charge-scaled recipe grammar. "
            "Declared once, not crossed with every recipe scalar."
        ),
        atomistic_basis=BRIDGE_ATOMISTIC_BASIS,
        recipe_variables=("Q_deposition", "T_recipe"),
        computed_by="future_recipe_bridge_extractor_not_the_uma_descriptor_extractor",
        assigned_to_v3_workflow_node=False,
        historical_outcome_values_used=False,
    ),
)


def validate_recipe_bridge_descriptors() -> list[str]:
    """Cross-check every bridge against the real atomistic contract.

    Every `atomistic_basis` must name a descriptor that
    `presage.ordering.contract.v3_descriptors()` actually declares, and no
    bridge may claim a node assignment.
    """
    from presage.ordering.contract import v3_descriptors

    known = {d.name for d in v3_descriptors()}
    problems: list[str] = []
    seen: set[str] = set()
    for bridge in RECIPE_BRIDGE_DESCRIPTORS:
        if bridge.name in seen:
            problems.append(f"duplicate recipe-bridge descriptor name: {bridge.name}")
        seen.add(bridge.name)
        if bridge.atomistic_basis not in known:
            problems.append(
                f"{bridge.name}: atomistic_basis {bridge.atomistic_basis!r} is not "
                "a declared v3 descriptor"
            )
        if bridge.assigned_to_v3_workflow_node is not False:
            problems.append(
                f"{bridge.name}: a recipe-bridge descriptor must never be assigned "
                "to a v3 workflow node"
            )
        if bridge.historical_outcome_values_used is not False:
            problems.append(f"{bridge.name}: must not use historical outcome values")
    return problems


def recipe_bridge_payload() -> dict[str, Any]:
    return {
        "recipe_bridge_contract_version": RECIPE_BRIDGE_CONTRACT_VERSION,
        "policy": (
            "Recipe-bridge descriptors couple a v3 atomistic mobility basis to "
            "experiment-recipe variables (j, deposition T, t, Q). They are "
            "predeclared here, before any v3 UMA result exists, so the coupling "
            "cannot later be invented after inspecting performance. They are "
            "computed by a FUTURE recipe-bridge extractor, never by the v3 UMA "
            "descriptor extractor, and are never assigned to any v3 workflow "
            "node's descriptor_names."
        ),
        "declared_direction": BRIDGE_DIRECTION,
        "declared_atomistic_basis": BRIDGE_ATOMISTIC_BASIS,
        "direction_choice_rationale": (
            "The FORWARD barrier (max(E_path) - E_initial) is the barrier an atom "
            "crosses escaping the as-deposited/burial configuration, which is "
            "exactly the burial-vs-mobility question. The rate-limiting (max) "
            "aggregate is used as a single conservative scalar rather than "
            "bridging every directed aggregate to every recipe scalar."
        ),
        "recipe_bridge_descriptors": [
            d.model_dump(mode="json") for d in RECIPE_BRIDGE_DESCRIPTORS
        ],
    }
