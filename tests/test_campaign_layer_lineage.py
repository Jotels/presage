"""As-built layer semantics: the production-v2 derived-materialization fix.

Derived surface hypotheses are built on an ALREADY-RELAXED parent. Asking
`resolve_layers` to re-detect that parent's layers is unsound -- rumpling
splits one crystallographic layer into several z-levels -- and it is what
corrupted part of the production-v2 dry derived branch: `mo_rich_subsurface`
states that actually enriched the TOP plane, `mo_rich_top` states that
barely enriched anything, vacancies carved out of the wrong atom.

These tests build the failure geometry by hand so every number is one a
reader can verify, then assert that the corrected lineage recovers the
PR4-intended five-layer semantics instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from presage.campaign import produce
from presage.campaign.layer_lineage import (
    NO_EXPLICIT_COUNT,
    TRACKED,
    LayerLineageUnavailable,
    resolve_parent_layer_membership,
)
from presage.campaign.lineage import read_structure, verified_metal_index_map
from presage.campaign.materialize import (
    MaterializationBlocked,
    parent_surface_layers,
)
from presage.campaign.nodes import WorkflowNodeSpec
from presage.campaign.runner import ExecutionContext, run_materialize_node
from presage.campaign.status import read_node_result
from presage.ensemble.surface.disordered import resolve_layers
from presage.ensemble.surface.layers import (
    LayerDetectionError,
    detect_metal_layers,
    top_layer_indices,
)
from tests.analysis_helpers import SyntheticCampaign, fcc_like_slab, write_structure

ROOT_KEY = "surface/root/test(100)/x0.4000/rep0/bulk_like"
N_LAYERS = 5
PER_LAYER = 4

# Bottom two layers frozen, exactly as a production slab carries them.
FIXED_INDICES = list(range(2 * PER_LAYER))

# Mo lives in mobile layer 2 only, so "pull Mo up" and "push Mo down one"
# have unambiguous, different answers.
_LAYER_SYMBOLS = [
    ["Ni"] * PER_LAYER,          # 0, frozen
    ["Ni"] * PER_LAYER,          # 1, frozen
    ["Mo"] * PER_LAYER,          # 2, the Mo reservoir
    ["Ni"] * PER_LAYER,          # 3, the intended subsurface
    ["Ni"] * PER_LAYER,          # 4, the intended top plane
]
TOP = list(range(4 * PER_LAYER, 5 * PER_LAYER))     # [16, 17, 18, 19]
SECOND = list(range(3 * PER_LAYER, 4 * PER_LAYER))  # [12..15]


def _pristine_root() -> Atoms:
    atoms = fcc_like_slab(n_layers=N_LAYERS, symbols_per_layer=_LAYER_SYMBOLS)
    atoms.set_constraint(FixAtoms(indices=FIXED_INDICES))
    return atoms


def _rumpled(atoms: Atoms) -> Atoms:
    """Relax the highest-indexed top atom UP, past the layer tolerance.

    Seed-anchored detection then reports SIX z-levels whose outermost one
    holds a single atom -- precisely the shape that made production treat a
    1-atom sliver as "the top layer".
    """
    out = atoms.copy()
    positions = out.get_positions()
    positions[TOP[-1], 2] += 1.0
    out.set_positions(positions)
    return out


def _mo_per_layer(atoms: Atoms, layers: list[list[int]]) -> list[int]:
    symbols = atoms.get_chemical_symbols()
    return [sum(1 for i in layer if symbols[i] == "Mo") for layer in layers]


@pytest.fixture(scope="module")
def rumpled_root(tmp_path_factory):
    """A campaign whose root slab has relaxed into six apparent z-levels."""
    from presage.campaign.config import load_campaign_config
    from tests.campaign_helpers import write_small_campaign_config
    from tests.surface_helpers import write_small_surface_config

    base = tmp_path_factory.mktemp("layer_lineage")
    surface_config_path = write_small_surface_config(base)
    config = load_campaign_config(write_small_campaign_config(base))
    campaign = SyntheticCampaign(base, config)

    pristine = _pristine_root()
    relaxed = _rumpled(pristine)

    root_mat = campaign.add_node(
        hypothesis_key=f"{ROOT_KEY}/materialize",
        stage="C",
        node_kind="surface_root_materialize",
        workflow_kind="materialize",
        materialization_recipe={
            "kind": "disordered_root_slab",
            "size": [2, 2, N_LAYERS],
        },
        family="clean_slab",
        facet_label="test(100)",
    )
    campaign.record(root_mat, produced={ROOT_KEY: pristine})
    root_relax = campaign.add_node(
        hypothesis_key=f"{ROOT_KEY}/relax",
        stage="C",
        node_kind="surface_root_relax",
        workflow_kind="relaxation",
        upstream=[root_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="clean_slab",
        facet_label="test(100)",
    )
    campaign.record(root_relax, produced={ROOT_KEY: relaxed})

    derived: dict[str, WorkflowNodeSpec] = {}
    for label, recipe, family in (
        (
            "seg_subsurface",
            {"kind": "segregation_variant", "segregation_state": "mo_rich_subsurface"},
            "segregation_variant",
        ),
        (
            "seg_top",
            {"kind": "segregation_variant", "segregation_state": "mo_rich_top"},
            "segregation_variant",
        ),
        (
            "vacancy",
            {"kind": "surface_vacancy", "removed_species": "Ni", "selection": "first"},
            "surface_vacancy",
        ),
        (
            "oxygen",
            {
                "kind": "oxygen_coverage",
                "target_coverage_ML": 0.25,
                "oxygen_state": "o_quarter",
                "site_selection": "greedy",
            },
            "oxygen_covered",
        ),
        (
            "adsorbate",
            {
                "kind": "adsorbate_state",
                "adsorbate": "H",
                "site_class": "ontop_Ni",
                "site_representative_index": 0,
            },
            "adsorbate_state",
        ),
    ):
        node = campaign.add_node(
            hypothesis_key=f"{ROOT_KEY}/{label}/materialize",
            stage="D",
            node_kind="surface_derived_materialize",
            workflow_kind="materialize",
            upstream=[root_relax],
            materialization_recipe=recipe,
            family=family,
            facet_label="test(100)",
        )
        derived[label] = node

    campaign.write(surface_config_path=surface_config_path)
    from presage.ensemble.surface.config import load_surface_ensemble_config

    return {
        "campaign": campaign,
        "config": config,
        "surface_config": load_surface_ensemble_config(surface_config_path),
        "plan_nodes": {node.node_id: node for node in campaign.nodes},
        "root_relax": root_relax,
        "root_mat": root_mat,
        "derived": derived,
        "pristine": pristine,
        "relaxed": relaxed,
    }


def _membership(rumpled_root, parent=None, parent_structure_id=None):
    campaign = rumpled_root["campaign"]
    relax = parent or rumpled_root["root_relax"]
    result = read_node_result(campaign.results_root, relax.node_id)
    assert result is not None
    return resolve_parent_layer_membership(
        parent_relax=relax,
        parent_structure_id=parent_structure_id or result.produced_structure_ids[0],
        nodes_by_id=rumpled_root["plan_nodes"],
        results_root=campaign.results_root,
        surface_config=rumpled_root["surface_config"],
    )


def _materialize(rumpled_root, label: str, **overrides: Any):
    campaign = rumpled_root["campaign"]
    return produce.materialize_node(
        node=rumpled_root["derived"][label],
        results_root=campaign.results_root,
        config=rumpled_root["config"],
        surface_config=rumpled_root["surface_config"],
        read_structure=read_structure,
        plan_nodes=rumpled_root["plan_nodes"],
        **overrides,
    )


# --- 1 / 2: pristine recovery and the rumpled regression -------------------


def test_the_relaxed_parent_really_does_defeat_raw_detection(rumpled_root):
    """The premise. Without it the rest of this file proves nothing."""
    config = rumpled_root["surface_config"]
    tolerance = config.constraints.layer_tolerance_A
    raw = detect_metal_layers(rumpled_root["relaxed"], tolerance)
    assert len(raw) == N_LAYERS + 1
    assert len(top_layer_indices(raw)) == 1

    # ...and simply demanding the intended count does NOT rescue it.
    with pytest.raises(LayerDetectionError):
        resolve_layers(rumpled_root["relaxed"], config, n_expected=N_LAYERS)


def test_the_pristine_root_resolves_into_its_declared_layers(rumpled_root):
    layers = resolve_layers(
        rumpled_root["pristine"], rumpled_root["surface_config"], n_expected=N_LAYERS
    )
    assert [sorted(layer) for layer in layers] == [
        list(range(i * PER_LAYER, (i + 1) * PER_LAYER)) for i in range(N_LAYERS)
    ]


def test_layer_lineage_returns_the_as_built_membership_for_a_rumpled_parent(
    rumpled_root,
):
    membership = _membership(rumpled_root)
    assert membership.status == TRACKED
    assert membership.intended_layer_count == N_LAYERS
    assert membership.root_materialization_node_id == rumpled_root["root_mat"].node_id
    assert membership.layers is not None
    assert [sorted(layer) for layer in membership.layers] == [
        list(range(i * PER_LAYER, (i + 1) * PER_LAYER)) for i in range(N_LAYERS)
    ]
    assert sorted(top_layer_indices(membership.layers)) == TOP


# --- 3: the confirmed segregation failure mode -----------------------------


def test_mo_rich_subsurface_no_longer_enriches_the_TOP_plane(rumpled_root):
    """The exact production-v2 inversion, reproduced and then fixed."""
    intended = _membership(rumpled_root).layers
    assert intended is not None

    legacy, _ = _materialize(
        rumpled_root, "seg_subsurface", layer_semantics=produce.LEGACY_DETECTED
    )
    corrected, diagnostics = _materialize(rumpled_root, "seg_subsurface")
    legacy_atoms = legacy[f"{ROOT_KEY}/seg_subsurface"]
    corrected_atoms = corrected[f"{ROOT_KEY}/seg_subsurface"]

    legacy_profile = _mo_per_layer(legacy_atoms, intended)
    corrected_profile = _mo_per_layer(corrected_atoms, intended)

    # Legacy put Mo into the physical TOP plane of a *subsurface* hypothesis.
    assert legacy_profile[-1] > 0
    # Corrected enriches the SUBSURFACE and leaves the top plane Ni.
    assert corrected_profile[-1] == 0
    assert corrected_profile[-2] == PER_LAYER
    assert corrected_profile != legacy_profile
    assert diagnostics["layer_trace_status"] == TRACKED
    assert diagnostics["layer_membership_source"] == "pristine_root_slab"


def test_mo_rich_top_is_no_longer_under_enriched(rumpled_root):
    intended = _membership(rumpled_root).layers
    assert intended is not None
    legacy, _ = _materialize(
        rumpled_root, "seg_top", layer_semantics=produce.LEGACY_DETECTED
    )
    corrected, _ = _materialize(rumpled_root, "seg_top")

    legacy_top = _mo_per_layer(legacy[f"{ROOT_KEY}/seg_top"], intended)[-1]
    corrected_top = _mo_per_layer(corrected[f"{ROOT_KEY}/seg_top"], intended)[-1]
    # Legacy could only reach the 1-atom sliver it mistook for the surface.
    assert legacy_top == 1
    assert corrected_top == PER_LAYER


def test_segregation_still_preserves_composition_and_frozen_chemistry(rumpled_root):
    parent = rumpled_root["relaxed"]
    corrected, _ = _materialize(rumpled_root, "seg_subsurface")
    variant = corrected[f"{ROOT_KEY}/seg_subsurface"]
    assert sorted(variant.get_chemical_symbols()) == sorted(
        parent.get_chemical_symbols()
    )
    frozen_before = [parent.get_chemical_symbols()[i] for i in FIXED_INDICES]
    frozen_after = [variant.get_chemical_symbols()[i] for i in FIXED_INDICES]
    assert frozen_before == frozen_after
    assert np.allclose(variant.get_positions(), parent.get_positions())


# --- 4: vacancy ------------------------------------------------------------


def test_a_vacancy_is_carved_from_the_intended_top_layer(rumpled_root):
    legacy, legacy_diagnostics = _materialize(
        rumpled_root, "vacancy", layer_semantics=produce.LEGACY_DETECTED
    )
    corrected, corrected_diagnostics = _materialize(rumpled_root, "vacancy")

    legacy_removed = legacy_diagnostics["removed_parent_index"]
    corrected_removed = corrected_diagnostics["removed_parent_index"]
    assert legacy_removed != corrected_removed
    # Legacy could only see the raised sliver.
    assert legacy_removed == TOP[-1]
    # Corrected takes the deterministic lowest eligible atom of the real
    # crystallographic top layer.
    assert corrected_removed == TOP[0]
    assert corrected_removed in TOP
    for produced in (legacy, corrected):
        atoms = produced[f"{ROOT_KEY}/vacancy"]
        assert len(atoms) == len(rumpled_root["relaxed"]) - 1


# --- 5-8: how membership survives the ancestry -----------------------------


def test_membership_survives_a_symbol_swap(rumpled_root):
    """Segregation changes species, not positions: the map is the identity."""
    parent = rumpled_root["relaxed"]
    corrected, _ = _materialize(rumpled_root, "seg_subsurface")
    variant = corrected[f"{ROOT_KEY}/seg_subsurface"]
    mapping = verified_metal_index_map(parent, variant)
    assert mapping is not None
    assert all(source == target for source, target in mapping.items())


def test_membership_reindexes_through_one_deletion(rumpled_root):
    parent = rumpled_root["relaxed"]
    corrected, diagnostics = _materialize(rumpled_root, "vacancy")
    child = corrected[f"{ROOT_KEY}/vacancy"]
    mapping = verified_metal_index_map(parent, child)
    assert mapping is not None
    removed = diagnostics["removed_parent_index"]
    assert mapping[removed] is None
    assert sum(1 for value in mapping.values() if value is None) == 1
    # Everything above the hole shifts down by exactly one.
    assert mapping[removed + 1] == removed


def test_membership_survives_appended_nonmetals(rumpled_root):
    parent = rumpled_root["relaxed"]
    corrected, _ = _materialize(rumpled_root, "adsorbate")
    child = corrected[f"{ROOT_KEY}/adsorbate"]
    assert len(child) > len(parent)
    mapping = verified_metal_index_map(parent, child)
    assert mapping is not None
    assert all(source == target for source, target in mapping.items())


def test_a_reordered_child_is_refused_not_guessed(rumpled_root):
    """A materializer that permuted metals would be caught, not trusted."""
    parent = rumpled_root["relaxed"]
    shuffled = parent.copy()
    positions = shuffled.get_positions()
    # Two MOBILE top-layer atoms: swapping frozen ones would be silently
    # undone by the slab's own FixAtoms.
    positions[[TOP[0], TOP[1]]] = positions[[TOP[1], TOP[0]]]
    shuffled.set_positions(positions)
    assert not np.allclose(shuffled.get_positions(), parent.get_positions())
    assert verified_metal_index_map(parent, shuffled) is None


# --- 9-10: refusal rather than fallback ------------------------------------


def test_a_multi_member_root_without_our_label_is_never_resolved_by_member_zero(
    rumpled_root,
):
    from presage.campaign.status import write_node_result

    campaign = rumpled_root["campaign"]
    root_mat = rumpled_root["root_mat"]
    original = read_node_result(campaign.results_root, root_mat.node_id)
    assert original is not None

    other = _pristine_root()
    other.set_positions(other.get_positions() + np.array([0.0, 0.0, 0.05]))
    other_id = write_structure(campaign.results_root, root_mat.node_id, other)
    tampered = original.model_copy(deep=True)
    tampered.produced_structure_ids = sorted(
        {*original.produced_structure_ids, other_id}
    )
    tampered.diagnostics_json = json.dumps(
        {"structure_labels": {"some/other/member": other_id}}, sort_keys=True
    )
    write_node_result(campaign.results_root, tampered)
    try:
        with pytest.raises(LayerLineageUnavailable):
            _membership(rumpled_root)
    finally:
        write_node_result(campaign.results_root, original)
    # Restored.
    assert _membership(rumpled_root).status == TRACKED


def test_an_unverifiable_trace_blocks_instead_of_re_detecting(rumpled_root):
    """The whole point: no silent fallback to the rumpled partition."""
    from presage.campaign.status import write_node_result

    campaign = rumpled_root["campaign"]
    root_relax = rumpled_root["root_relax"]
    original = read_node_result(campaign.results_root, root_relax.node_id)
    assert original is not None

    # A "relaxed" root that lost an atom cannot correspond to its own input.
    broken = rumpled_root["relaxed"].copy()
    del broken[0]
    broken_id = write_structure(campaign.results_root, root_relax.node_id, broken)
    tampered = original.model_copy(deep=True)
    tampered.produced_structure_ids = [broken_id]
    tampered.diagnostics_json = json.dumps(
        {"structure_labels": {ROOT_KEY: broken_id}}, sort_keys=True
    )
    write_node_result(campaign.results_root, tampered)
    try:
        with pytest.raises(MaterializationBlocked) as raised:
            _materialize(rumpled_root, "seg_subsurface")
        message = str(raised.value)
        assert "could not be verified" in message
        assert "rumpled" in message
    finally:
        write_node_result(campaign.results_root, original)


def test_a_derived_node_without_the_frozen_plan_blocks(rumpled_root):
    campaign = rumpled_root["campaign"]
    with pytest.raises(MaterializationBlocked) as raised:
        produce.materialize_node(
            node=rumpled_root["derived"]["seg_subsurface"],
            results_root=campaign.results_root,
            config=rumpled_root["config"],
            surface_config=rumpled_root["surface_config"],
            read_structure=read_structure,
        )
    assert "frozen campaign plan" in str(raised.value)


# --- 12-13: site-based families --------------------------------------------


def test_site_identity_is_preserved_under_the_corrected_layers(rumpled_root):
    """Site enumeration flattens the partition, so it must not drift."""
    legacy, legacy_diagnostics = _materialize(
        rumpled_root, "adsorbate", layer_semantics=produce.LEGACY_DETECTED
    )
    corrected, corrected_diagnostics = _materialize(rumpled_root, "adsorbate")
    assert (
        legacy_diagnostics["production_site_id"]
        == corrected_diagnostics["production_site_id"]
    )
    assert (
        legacy_diagnostics["production_site_class"]
        == corrected_diagnostics["production_site_class"]
    )
    key = f"{ROOT_KEY}/adsorbate"
    assert np.allclose(
        legacy[key].get_positions(), corrected[key].get_positions(), atol=1e-12
    )


def test_oxygen_coverage_counts_against_the_intended_top_layer(rumpled_root):
    """A 1-atom 'top layer' would collapse the requested coverage."""
    _legacy, legacy_diagnostics = _materialize(
        rumpled_root, "oxygen", layer_semantics=produce.LEGACY_DETECTED
    )
    _corrected, corrected_diagnostics = _materialize(rumpled_root, "oxygen")
    assert legacy_diagnostics["n_oxygen"] >= 1
    assert corrected_diagnostics["n_oxygen"] >= 1
    # 0.25 ML of a 4-atom crystallographic layer is 1 oxygen; of a 1-atom
    # sliver the count is clamped to the configured minimum. Whatever the
    # numbers, the corrected one must be derived from the real top layer.
    from presage.ensemble.surface import adsorbates as ads

    expected = ads.oxygen_atom_count(
        0.25, PER_LAYER, rumpled_root["surface_config"].oxygen_coverage.min_oxygen_atoms
    )
    assert corrected_diagnostics["n_oxygen"] == expected


# --- 11: ordered roots -----------------------------------------------------


def test_an_ordered_root_declares_no_layer_count_and_says_so(tmp_path_factory):
    from presage.campaign.config import load_campaign_config
    from presage.ensemble.surface.config import load_surface_ensemble_config
    from tests.campaign_helpers import write_small_campaign_config
    from tests.surface_helpers import write_small_surface_config

    base = tmp_path_factory.mktemp("ordered_root")
    surface_config_path = write_small_surface_config(base)
    config = load_campaign_config(write_small_campaign_config(base))
    campaign = SyntheticCampaign(base, config)
    key = "surface/root/Ni3Mo(111)/term0"

    bulk_relax = campaign.add_node(
        hypothesis_key="bulk/ordered/x0.2500/relax",
        stage="A",
        node_kind="bulk_relax",
        workflow_kind="relaxation",
        family="ordered",
    )
    campaign.record(bulk_relax, produced={"bulk/ordered/x0.2500": _pristine_root()})
    root_mat = campaign.add_node(
        hypothesis_key=f"{key}/materialize",
        stage="C",
        node_kind="surface_root_materialize",
        workflow_kind="materialize",
        upstream=[bulk_relax],
        materialization_recipe={
            "kind": "ordered_root_slab",
            "phase": "Ni3Mo",
            "miller_index": [1, 1, 1],
            "termination_index": 0,
            "min_slab_size_A": 10.0,
        },
        family="ordered",
        facet_label="Ni3Mo(111)",
    )
    campaign.record(root_mat, produced={key: _pristine_root()})
    root_relax = campaign.add_node(
        hypothesis_key=f"{key}/relax",
        stage="C",
        node_kind="surface_root_relax",
        workflow_kind="relaxation",
        upstream=[root_mat],
        workflow_params={"calculation_mode": "relax_positions"},
        family="ordered",
        facet_label="Ni3Mo(111)",
    )
    campaign.record(root_relax, produced={key: _rumpled(_pristine_root())})
    campaign.write(surface_config_path=surface_config_path)

    nodes_by_id = {node.node_id: node for node in campaign.nodes}
    result = read_node_result(campaign.results_root, root_relax.node_id)
    assert result is not None
    membership = resolve_parent_layer_membership(
        parent_relax=root_relax,
        parent_structure_id=result.produced_structure_ids[0],
        nodes_by_id=nodes_by_id,
        results_root=campaign.results_root,
        surface_config=load_surface_ensemble_config(surface_config_path),
    )
    assert membership.status == NO_EXPLICIT_COUNT
    assert membership.layers is None
    assert membership.intended_layer_count is None
    assert membership.root_materialization_node_id == root_mat.node_id
    # No crystallographic count was invented.
    assert membership.diagnostics()["layer_membership_source"] == "unavailable"


# --- The materializer contract itself --------------------------------------


def test_explicit_membership_and_a_count_may_not_compete(rumpled_root):
    atoms = rumpled_root["pristine"]
    config = rumpled_root["surface_config"]
    layers = resolve_layers(atoms, config, n_expected=N_LAYERS)
    with pytest.raises(MaterializationBlocked):
        parent_surface_layers(atoms, config, layers=layers, n_layers=N_LAYERS)


def test_explicit_membership_must_partition_the_metal_atoms(rumpled_root):
    atoms = rumpled_root["pristine"]
    config = rumpled_root["surface_config"]
    layers = resolve_layers(atoms, config, n_expected=N_LAYERS)
    truncated = [layer for layer in layers[:-1]]
    with pytest.raises(MaterializationBlocked):
        parent_surface_layers(atoms, config, layers=truncated, n_layers=None)


def test_explicit_membership_is_used_verbatim(rumpled_root):
    atoms = rumpled_root["relaxed"]
    config = rumpled_root["surface_config"]
    intended = _membership(rumpled_root).layers
    assert intended is not None
    resolved = parent_surface_layers(atoms, config, layers=intended, n_layers=None)
    assert resolved == [list(layer) for layer in intended]
    # ...and it is NOT what re-detection would have said.
    assert resolved != resolve_layers(atoms, config, n_expected=None)


# --- The runner actually supplies the plan ---------------------------------


def test_the_runner_records_the_layer_provenance_in_the_node_result(rumpled_root):
    campaign = rumpled_root["campaign"]
    node = rumpled_root["derived"]["seg_top"]
    context = ExecutionContext(
        results_root=Path(campaign.results_root),
        config=rumpled_root["config"],
        surface_config=rumpled_root["surface_config"],
        force=True,
    )
    result = run_materialize_node(
        node=node, context=context, plan_nodes=rumpled_root["plan_nodes"]
    )
    assert result.state == "success", result.failure_reason
    diagnostics = json.loads(result.diagnostics_json or "{}")
    assert diagnostics["layer_trace_status"] == TRACKED
    assert diagnostics["layer_membership_source"] == "pristine_root_slab"
    assert diagnostics["intended_layer_count"] == N_LAYERS
    assert diagnostics["tracked_layer_sizes"] == [PER_LAYER] * N_LAYERS
    assert diagnostics["root_materialization_node_id"] == rumpled_root[
        "root_mat"
    ].node_id


def test_a_bundle_without_the_plan_blocks_the_derived_node(rumpled_root):
    campaign = rumpled_root["campaign"]
    context = ExecutionContext(
        results_root=Path(campaign.results_root),
        config=rumpled_root["config"],
        surface_config=rumpled_root["surface_config"],
        force=True,
    )
    result = run_materialize_node(
        node=rumpled_root["derived"]["vacancy"], context=context, plan_nodes=None
    )
    assert result.state == "blocked"
    assert result.failure_class == "invalid_materialization"
    assert "frozen campaign plan" in str(result.failure_reason)
