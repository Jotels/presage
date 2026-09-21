"""The six v3 materialization recipe kinds, and their fail-closed edges.

Nothing here loads a model or touches a GPU: materialization is CPU-side
by construction. The point of every test below is the same -- a recipe
that cannot be rebuilt EXACTLY as it was frozen must block with a
scientific reason, never emit a different structure under the frozen
hypothesis key.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from ase import Atoms

from presage.campaign.materialize import MaterializationBlocked
from presage.campaign.status import read_node_result
from presage.ordering.materialize import (
    V3_RECIPE_KINDS,
    RecordedSwap,
    _require_recipe_agrees,
    is_v3_recipe,
    materialize_v3_node,
)
from presage.ordering.swaps import SwapApplication, SwapEvent

# --- Every kind is reachable and produces the structures it promises -------


def _recipe_kinds(nodes):
    kinds = {}
    for node in nodes:
        recipe = node.materialization_recipe
        if recipe:
            kinds.setdefault(str(recipe["kind"]), []).append(node)
    return kinds


def test_the_small_plan_exercises_every_v3_recipe_kind(executed_ordering_v3):
    kinds = _recipe_kinds(executed_ordering_v3["nodes"])
    missing = sorted(V3_RECIPE_KINDS - set(kinds))
    assert not missing, f"the execution fixture never exercises {missing}"
    # ... and the frozen v1/v2 kinds it delegates, so both halves are covered.
    for inherited in (
        "disordered_root_slab",
        "ordered_root_slab",
        "stepped_root_slab",
        "dry_volmer_pair",
        "oxygen_coverage",
        "explicit_water_pack",
    ):
        assert inherited in kinds, inherited


def test_every_materialization_node_succeeded_and_labelled_its_members(
    executed_ordering_v3,
):
    results_root = executed_ordering_v3["results_root"]
    joint = 0
    for node in executed_ordering_v3["nodes"]:
        if node.workflow_kind != "materialize":
            continue
        result = read_node_result(results_root, node.node_id)
        assert result is not None and result.state == "success", node.hypothesis_key
        diagnostics = json.loads(result.diagnostics_json)
        labels = diagnostics["structure_labels"]
        if node.node_kind == "production_lattice_resolve":
            assert labels == {}
            continue
        assert labels, node.hypothesis_key
        recipe = node.materialization_recipe or {}
        members = recipe.get("members")
        if members:
            joint += 1
            # Each member of a joint group gets its OWN labelled structure,
            # so a downstream relaxation can never pick up its partner's.
            assert set(labels) == {str(m["hypothesis_key"]) for m in members}
        else:
            own = node.hypothesis_key.rsplit("/", 1)[0]
            assert set(labels) == {own}
    assert joint > 0


def test_migration_endpoints_share_everything_but_one_atom(executed_ordering_v3):
    """The invariant the NEB gate will later re-check, checked at the source."""
    from presage.campaign.runner import read_produced_structure

    results_root = executed_ordering_v3["results_root"]
    checked = 0
    for node in executed_ordering_v3["nodes"]:
        recipe = node.materialization_recipe or {}
        if str(recipe.get("kind", "")) not in (
            "vacancy_migration_pair",
            "oxygen_conditioned_migration_pair",
        ):
            continue
        result = read_node_result(results_root, node.node_id)
        labels = json.loads(result.diagnostics_json)["structure_labels"]
        by_role = {
            str(m["role"]): labels[str(m["hypothesis_key"])] for m in recipe["members"]
        }
        initial = read_produced_structure(
            results_root, node.node_id, by_role["migration_initial"]
        )
        final = read_produced_structure(
            results_root, node.node_id, by_role["migration_final"]
        )
        assert initial.get_chemical_symbols() == final.get_chemical_symbols()
        assert np.allclose(initial.get_cell().array, final.get_cell().array)
        moved = np.flatnonzero(
            np.linalg.norm(initial.get_positions() - final.get_positions(), axis=1)
            > 1e-9
        )
        assert len(moved) == 1, node.hypothesis_key
        checked += 1
    assert checked >= 4


def test_oxygen_conditioned_endpoints_share_one_oxygen_layer_off_the_hop(
    executed_ordering_v3,
):
    results_root = executed_ordering_v3["results_root"]
    checked = 0
    for node in executed_ordering_v3["nodes"]:
        recipe = node.materialization_recipe or {}
        if str(recipe.get("kind", "")) != "oxygen_conditioned_migration_pair":
            continue
        diagnostics = json.loads(
            read_node_result(results_root, node.node_id).diagnostics_json
        )
        assert diagnostics["oxygen_placed_before_vacancy"] is True
        assert diagnostics["oxygen_placement_shared_by_endpoints"] is True
        assert diagnostics["n_oxygen"] >= 1
        assert diagnostics["n_allowed_sites"] <= diagnostics["n_candidate_sites"]
        assert diagnostics["excluded_parent_indices"] == sorted(
            recipe["exclude_sites_coordinating_parent_indices"]
        )
        checked += 1
    assert checked >= 2


def test_swap_materialization_preserves_composition_and_the_frozen_substrate(
    executed_ordering_v3,
):
    from presage.campaign.runner import read_produced_structure
    from presage.ensemble.surface.layers import fixed_indices_of

    results_root = executed_ordering_v3["results_root"]
    by_key = {n.hypothesis_key: n for n in executed_ordering_v3["nodes"]}
    checked = 0
    for node in executed_ordering_v3["nodes"]:
        recipe = node.materialization_recipe or {}
        if str(recipe.get("kind", "")) not in ("ordering_swap", "ordering_double_swap"):
            continue
        parent_relax = by_key[
            [k for k in by_key if by_key[k].node_id in node.upstream_node_ids][0]
        ]
        parent_result = read_node_result(results_root, parent_relax.node_id)
        parent = read_produced_structure(
            results_root,
            parent_relax.node_id,
            parent_result.produced_structure_ids[0],
        )
        result = read_node_result(results_root, node.node_id)
        state = read_produced_structure(
            results_root, node.node_id, result.produced_structure_ids[0]
        )
        assert sorted(state.get_chemical_symbols()) == sorted(
            parent.get_chemical_symbols()
        )
        assert fixed_indices_of(state) == fixed_indices_of(parent)
        swapped = {
            i
            for i, (a, b) in enumerate(
                zip(
                    parent.get_chemical_symbols(),
                    state.get_chemical_symbols(),
                    strict=True,
                )
            )
            if a != b
        }
        assert swapped == {
            int(v)
            for entry in recipe["swaps"]
            for v in (entry["ni_index"], entry["mo_index"])
        }
        checked += 1
    assert checked > 20


# --- Fail closed -----------------------------------------------------------


def _one(nodes, kind):
    for node in nodes:
        recipe = node.materialization_recipe or {}
        if str(recipe.get("kind", "")) == kind:
            return node
    raise AssertionError(f"no {kind} node in the fixture plan")


def _materialize(built, node, results_root, **overrides):
    from presage.campaign.runner import read_produced_structure

    kwargs = {
        "node": node,
        "results_root": results_root,
        "config": built["campaign_config"],
        "surface_config": built["surface_config"],
        "bulk_config": built["bulk_config"],
        "read_structure": read_produced_structure,
        "plan_nodes": {n.node_id: n for n in built["nodes"]},
    }
    kwargs.update(overrides)
    return materialize_v3_node(**kwargs)


def test_a_swap_whose_recorded_species_moved_is_blocked_not_substituted(
    executed_ordering_v3,
):
    node = _one(executed_ordering_v3["nodes"], "ordering_swap")
    recipe = dict(node.materialization_recipe)
    first = recipe["swaps"][0]
    # Point the recipe's "Ni site" at the Mo atom and vice versa: the two
    # indices stay distinct, so this is not caught as a non-disjoint event
    # -- the species check is what has to catch it.
    recipe["swaps"] = [
        {**first, "ni_index": first["mo_index"], "mo_index": first["ni_index"]}
    ]
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="expected \\(Ni, Mo\\)"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_a_swap_index_outside_the_parent_is_blocked(executed_ordering_v3):
    node = _one(executed_ordering_v3["nodes"], "ordering_swap")
    recipe = dict(node.materialization_recipe)
    recipe["swaps"] = [{**recipe["swaps"][0], "ni_index": 10**6}]
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="outside the relaxed parent"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_an_empty_swap_list_is_blocked_rather_than_emitting_the_parent(
    executed_ordering_v3,
):
    node = _one(executed_ordering_v3["nodes"], "ordering_swap")
    recipe = {**node.materialization_recipe, "swaps": []}
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="recorded no swaps"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_a_migration_pair_with_one_endpoint_is_blocked(executed_ordering_v3):
    node = _one(executed_ordering_v3["nodes"], "vacancy_migration_pair")
    recipe = dict(node.materialization_recipe)
    recipe["members"] = recipe["members"][:1]
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="exactly two endpoints"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_a_migration_pair_whose_members_describe_two_events_is_blocked(
    executed_ordering_v3,
):
    node = _one(executed_ordering_v3["nodes"], "vacancy_migration_pair")
    recipe = dict(node.materialization_recipe)
    first, second = recipe["members"]
    recipe["members"] = [
        first,
        {**second, "migrating_parent_index": int(second["migrating_parent_index"]) + 1},
    ]
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="different"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_a_migration_pair_missing_a_role_is_blocked(executed_ordering_v3):
    node = _one(executed_ordering_v3["nodes"], "vacancy_migration_pair")
    recipe = dict(node.materialization_recipe)
    recipe["members"] = [{**m, "role": "migration_initial"} for m in recipe["members"]]
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="must record roles"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_an_sqs_recipe_that_disagrees_with_the_bulk_config_is_blocked(
    executed_ordering_v3,
):
    node = _one(executed_ordering_v3["nodes"], "sqs_cell")
    recipe = {**node.materialization_recipe, "n_steps": 7}
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="disagrees with"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_a_distortion_recipe_that_disagrees_with_the_bulk_config_is_blocked(
    executed_ordering_v3,
):
    node = _one(executed_ordering_v3["nodes"], "bulk_distortion")
    recipe = dict(node.materialization_recipe)
    key = "volume_scale" if "volume_scale" in recipe else "rattle_sigma_A"
    recipe[key] = float(recipe[key]) * 1.5
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="disagrees with"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_a_distortion_applied_to_the_wrong_parent_is_blocked(executed_ordering_v3):
    node = _one(executed_ordering_v3["nodes"], "bulk_distortion")
    recipe = {**node.materialization_recipe, "apply_to": "relaxed_sqs_parent"}
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="this executor does not"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_an_unknown_distortion_mode_is_blocked(executed_ordering_v3):
    node = _one(executed_ordering_v3["nodes"], "bulk_distortion")
    recipe = {**node.materialization_recipe, "distortion": "squashed"}
    tampered = node.model_copy(
        update={"materialization_recipe_json": json.dumps(recipe)}
    )
    with pytest.raises(MaterializationBlocked, match="unknown distortion mode"):
        _materialize(
            executed_ordering_v3, tampered, executed_ordering_v3["results_root"]
        )


def test_an_sqs_cell_without_the_bulk_config_is_blocked_not_guessed(
    executed_ordering_v3,
):
    node = _one(executed_ordering_v3["nodes"], "sqs_cell")
    with pytest.raises(MaterializationBlocked, match="inherited bulk"):
        _materialize(
            executed_ordering_v3,
            node,
            executed_ordering_v3["results_root"],
            bulk_config=None,
        )


def test_a_node_without_a_recipe_is_blocked(executed_ordering_v3):
    node = _one(executed_ordering_v3["nodes"], "ordering_swap")
    stripped = node.model_copy(update={"materialization_recipe_json": None})
    with pytest.raises(MaterializationBlocked, match="no materialization recipe"):
        _materialize(
            executed_ordering_v3, stripped, executed_ordering_v3["results_root"]
        )


# --- Delegation and typing -------------------------------------------------


def test_inherited_kinds_are_delegated_to_the_production_materializer(
    executed_ordering_v3, monkeypatch
):
    """A v1/v2 recipe must go through `produce.materialize_node` unchanged.

    That delegation is what makes a v3 Volmer pair on a reused parent
    rebuild as the identical calculation rather than a v3 lookalike.
    """
    from presage.campaign import produce

    node = _one(executed_ordering_v3["nodes"], "dry_volmer_pair")
    calls: list[str] = []

    def spy(**kwargs):
        calls.append(str(kwargs["node"].hypothesis_key))
        return {}, {"delegated": True}

    monkeypatch.setattr(produce, "materialize_node", spy)
    produced, diagnostics = _materialize(
        executed_ordering_v3, node, executed_ordering_v3["results_root"]
    )
    assert calls == [node.hypothesis_key]
    assert produced == {}
    # The production materializer's own diagnostics are passed through
    # untouched; v3 only ADDS the reactive-triad atom identity on top.
    assert diagnostics["delegated"] is True
    assert set(diagnostics) == {
        "delegated",
        "reactive_triad_identity_rule",
        "reactive_triad_reactive_roles",
        "reactive_triad_roles",
        "reactive_triad_member_roles",
    }
    # The recipe's own member roles drive the gate, and both dry-Volmer
    # members are reaction endpoints.
    assert set(diagnostics["reactive_triad_member_roles"].values()) == {
        "volmer_initial",
        "volmer_final",
    }


def test_is_v3_recipe_is_exactly_the_six_new_kinds():
    assert V3_RECIPE_KINDS == {
        "sqs_cell",
        "bulk_distortion",
        "ordering_swap",
        "ordering_double_swap",
        "vacancy_migration_pair",
        "oxygen_conditioned_migration_pair",
    }
    assert is_v3_recipe({"kind": "ordering_swap"})
    assert not is_v3_recipe({"kind": "dry_volmer_pair"})
    assert not is_v3_recipe(None)


def test_a_recorded_swap_satisfies_the_swap_application_protocol():
    """The executor replays a frozen swap WITHOUT inventing selection data."""
    recorded = RecordedSwap(swap_class="A", ni_index=3, mo_index=7)
    assert isinstance(recorded, SwapApplication)
    assert recorded.atoms == (3, 7)
    event = SwapEvent(
        swap_class="A",
        ni_index=3,
        mo_index=7,
        ni_layer_role="top",
        mo_layer_role="second",
        mo_neighbours_of_ni_site=1,
        mo_neighbours_of_mo_site=2,
        separation_A=2.5,
    )
    assert isinstance(event, SwapApplication)
    # A RecordedSwap deliberately carries NO structural signature: selection
    # happened at planning time and is not re-derived here.
    assert not hasattr(recorded, "separation_A")


def test_apply_swap_events_still_refuses_a_frozen_substrate_atom():
    from presage.ensemble.surface.layers import apply_single_fixatoms
    from presage.ordering.swaps import SwapConstructionError, apply_swap_events

    atoms = Atoms("NiMo", positions=[[0, 0, 0], [2, 0, 0]], cell=np.eye(3) * 10)
    apply_single_fixatoms(atoms, [0])
    with pytest.raises(SwapConstructionError, match="frozen substrate"):
        apply_swap_events(atoms, [RecordedSwap("A", 0, 1)], fixed_indices=[0])


def test_recipe_agreement_accepts_matrices_and_rejects_drift():
    _require_recipe_agrees(
        {"strain_matrix": [[1.0, 0.0], [0.0, 1.0]]},
        {"strain_matrix": [[1.0, 0.0], [0.0, 1.0]]},
        "the config",
    )
    with pytest.raises(MaterializationBlocked, match="the config"):
        _require_recipe_agrees({"n_steps": 10}, {"n_steps": 11}, "the config")
    # A field the recipe does not carry is not invented into a mismatch.
    _require_recipe_agrees({}, {"n_steps": 11}, "the config")


def test_delegated_volmer_groups_gain_a_recorded_reactive_triad(executed_ordering_v3):
    """Delegation is not passive: v3 records WHICH atoms the triad is."""
    from presage.ordering.materialize import TRIAD_ROLE_OFFSETS

    node = _one(executed_ordering_v3["nodes"], "dry_volmer_pair")
    produced, diagnostics = _materialize(
        executed_ordering_v3, node, executed_ordering_v3["results_root"]
    )
    roles = diagnostics["reactive_triad_roles"]
    assert set(roles) == set(produced)
    assert "shared_transferring_hydrogen" in diagnostics
    for member_key, mapping in roles.items():
        atoms = produced[member_key]
        assert set(mapping) == set(TRIAD_ROLE_OFFSETS)
        assert mapping["reactive_oxygen"] == len(atoms) - 3
        assert mapping["hydroxyl_hydrogen"] == len(atoms) - 2
        assert mapping["transferring_hydrogen"] == len(atoms) - 1
        symbols = atoms.get_chemical_symbols()
        assert symbols[mapping["reactive_oxygen"]] == "O"
        assert symbols[mapping["hydroxyl_hydrogen"]] == "H"
        assert symbols[mapping["transferring_hydrogen"]] == "H"


def test_a_structure_breaking_the_triad_order_is_refused_not_guessed():
    import numpy as np
    from ase import Atoms

    from presage.ordering.materialize import (
        TriadContractError,
        reactive_triad_roles,
        volmer_triad_diagnostics,
    )

    cell = np.eye(3) * 12
    good = Atoms(
        "NiOHH",
        positions=[[0, 0, 0], [1, 1, 3], [1, 2, 3], [1, 1, 5]],
        cell=cell,
    )
    assert reactive_triad_roles(good) == {
        "reactive_oxygen": 1,
        "hydroxyl_hydrogen": 2,
        "transferring_hydrogen": 3,
    }
    # H, H, O is the right species set in the WRONG order: refused.
    scrambled = Atoms(
        "NiHHO",
        positions=[[0, 0, 0], [1, 2, 3], [1, 1, 5], [1, 1, 3]],
        cell=cell,
    )
    with pytest.raises(TriadContractError, match="not the \\(O, H, H\\)"):
        reactive_triad_roles(scrambled)
    # A member with no triad is recorded as such, not silently dropped.
    payload = volmer_triad_diagnostics(
        {"a": good, "b": scrambled},
        roles_by_key={"a": "volmer_initial", "b": "volmer_final"},
    )
    assert set(payload["reactive_triad_roles"]) == {"a"}
    assert "b" in payload["reactive_triad_absent"]


def test_a_pair_whose_members_name_different_transferring_atoms_is_blocked():
    import numpy as np
    from ase import Atoms

    from presage.ordering.materialize import volmer_triad_diagnostics

    cell = np.eye(3) * 12
    short = Atoms(
        "NiOHH", positions=[[0, 0, 0], [1, 1, 3], [1, 2, 3], [1, 1, 5]], cell=cell
    )
    longer = Atoms(
        "NiNiOHH",
        positions=[[0, 0, 0], [3, 0, 0], [1, 1, 3], [1, 2, 3], [1, 1, 5]],
        cell=cell,
    )
    with pytest.raises(
        MaterializationBlocked, match="one transferring-hydrogen atom index"
    ):
        volmer_triad_diagnostics(
            {"initial": short, "final": longer},
            roles_by_key={
                "initial": "volmer_initial",
                "final": "volmer_final",
            },
        )


# --- solvated_clean is never a reactive triad ------------------------------


def _water_slab(n_molecules: int, *, reactive: bool):
    """A slab plus `n_molecules` spectator waters, optionally + a triad.

    A CLEAN solvated state ends in an ordinary spectator H2O -- whose last
    three atoms are also (O, H, H). That is the trap this whole gate
    exists for.
    """
    import numpy as np
    from ase import Atoms

    symbols = "NiNi"
    positions = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]
    for i in range(n_molecules):
        base = 6.0 + 3.0 * i
        symbols += "OHH"
        positions += [[1.0, 1.0, base], [1.6, 1.0, base + 0.6], [0.4, 1.0, base + 0.6]]
    if reactive:
        symbols += "OHH"
        positions += [[2.0, 2.0, 4.0], [2.6, 2.0, 4.6], [2.0, 2.0, 6.0]]
    return Atoms(symbols, positions=positions, cell=np.eye(3) * 30)


def test_solvated_clean_is_never_given_a_reactive_triad():
    """Its trailing O,H,H is a SPECTATOR water, not a reaction coordinate."""
    from presage.ordering.materialize import (
        NO_TRIAD_REASON,
        REACTIVE_VOLMER_ROLES,
        reactive_triad_roles,
        volmer_triad_diagnostics,
    )

    clean = _water_slab(2, reactive=False)
    initial = _water_slab(2, reactive=True)
    final = _water_slab(2, reactive=True)

    # The trap: the bare structural rule DOES find an (O, H, H) at the end
    # of the clean state, because a spectator water looks exactly like one.
    assert reactive_triad_roles(clean)["transferring_hydrogen"] == len(clean) - 1

    payload = volmer_triad_diagnostics(
        {
            "k/water:solvated_clean": clean,
            "k/water:solvated_volmer_initial": initial,
            "k/water:solvated_volmer_final": final,
        },
        roles_by_key={
            "k/water:solvated_clean": "solvated_clean",
            "k/water:solvated_volmer_initial": "solvated_volmer_initial",
            "k/water:solvated_volmer_final": "solvated_volmer_final",
        },
    )
    # ... and the ROLE gate is what stops it being recorded as one.
    assert set(payload["reactive_triad_roles"]) == {
        "k/water:solvated_volmer_initial",
        "k/water:solvated_volmer_final",
    }
    absent = payload["reactive_triad_absent"]
    assert "k/water:solvated_clean" in absent
    assert NO_TRIAD_REASON in absent["k/water:solvated_clean"]
    assert "solvated_clean" not in REACTIVE_VOLMER_ROLES
    # The two reactive members still share one transferring atom identity.
    assert payload["shared_transferring_hydrogen"] == len(initial) - 1


def test_only_the_four_reaction_endpoint_roles_carry_a_triad():
    from presage.ordering.materialize import REACTIVE_VOLMER_ROLES

    assert REACTIVE_VOLMER_ROLES == {
        "volmer_initial",
        "volmer_final",
        "solvated_volmer_initial",
        "solvated_volmer_final",
    }


def test_member_roles_reads_both_role_and_solvent_state():
    from presage.ordering.materialize import member_roles

    recipe = {
        "members": [
            {"hypothesis_key": "a", "role": "volmer_initial"},
            {"hypothesis_key": "b", "solvent_state": "solvated_clean"},
            {"hypothesis_key": "c"},
        ]
    }
    assert member_roles(recipe) == {"a": "volmer_initial", "b": "solvated_clean"}


def test_a_member_the_recipe_gives_no_role_gets_no_triad():
    from presage.ordering.materialize import volmer_triad_diagnostics

    payload = volmer_triad_diagnostics(
        {"nameless": _water_slab(1, reactive=True)}, roles_by_key={}
    )
    assert payload["reactive_triad_roles"] == {}
    assert "no role" in payload["reactive_triad_absent"]["nameless"]


def test_the_real_water_packs_record_no_triad_for_solvated_clean(
    executed_ordering_v3,
):
    """On the executed campaign, not merely on a synthetic fixture."""
    from presage.campaign.status import read_node_result

    checked = 0
    for node in executed_ordering_v3["nodes"]:
        recipe = node.materialization_recipe or {}
        if str(recipe.get("kind", "")) != "explicit_water_pack":
            continue
        result = read_node_result(executed_ordering_v3["results_root"], node.node_id)
        diagnostics = json.loads(result.diagnostics_json)
        by_role = {
            str(m.get("solvent_state")): str(m["hypothesis_key"])
            for m in recipe["members"]
        }
        clean_key = by_role["solvated_clean"]
        assert clean_key not in diagnostics["reactive_triad_roles"]
        assert clean_key in diagnostics["reactive_triad_absent"]
        for role in ("solvated_volmer_initial", "solvated_volmer_final"):
            if role in by_role:
                assert by_role[role] in diagnostics["reactive_triad_roles"]
        checked += 1
    assert checked > 0
