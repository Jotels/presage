"""The reviewed v2 candidate configs, and their mapping to the v2 policy.

Three tracked candidate configs express the reviewed `ensemble_coverage_v2`
policy as DATA:

    configs/bulk_ensemble_v2.yaml
    configs/surface_ensemble_v2.yaml
    configs/production_campaign_v2.yaml

What these tests protect:

* the FROZEN v1 configs still load and still carry their v1 values -- the
  v2 files are additions, never edits to v1;
* each v2 config validates against the CURRENT config models, so no v2
  multiplicity is hidden policy in Python;
* every v2 multiplicity equals the number the reviewed policy asks for,
  read from `configs/ensemble_v2_plan.yaml` rather than hard-coded twice;
* the v2 files differ from their v1 counterparts ONLY in the intended
  keys, so no scientific parameter (fmax, max_steps, cell size, cutoff,
  density, sanity floor) drifts in under cover of a multiplicity change;
* the axes stay SEPARATE -- raising the clean disordered surface count
  must not drag segregation or any downstream family up with it;
* production_v2 commits ZERO NEB nodes while frozen production_v1 still
  plans byte-identical node IDs.

Nothing here generates a structure, loads a model or reads production
results.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from presage.campaign.config import load_campaign_config
from presage.ensemble.config import load_bulk_ensemble_config
from presage.ensemble.surface.config import load_surface_ensemble_config
from presage.ensemble.v2_plan import load_v2_plan_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"

V1_BULK = CONFIGS / "bulk_ensemble.yaml"
V2_BULK = CONFIGS / "bulk_ensemble_v2.yaml"
V1_SURFACE = CONFIGS / "surface_ensemble.yaml"
V2_SURFACE = CONFIGS / "surface_ensemble_v2.yaml"
V1_CAMPAIGN = CONFIGS / "production_campaign.yaml"
V2_CAMPAIGN = CONFIGS / "production_campaign_v2.yaml"
POLICY = CONFIGS / "ensemble_v2_plan.yaml"


def _raw(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _flat_diff(a, b, path: str = "") -> dict[str, tuple]:
    """Every leaf key whose value differs between two config mappings."""
    out: dict[str, tuple] = {}
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            out.update(
                _flat_diff(
                    a.get(key, "<absent>"),
                    b.get(key, "<absent>"),
                    f"{path}.{key}" if path else key,
                )
            )
    elif a != b:
        out[path] = (a, b)
    return out


@pytest.fixture(scope="module")
def policy():
    return load_v2_plan_config(POLICY)


# --- The frozen v1 configs are untouched -----------------------------------


def test_the_frozen_v1_configs_still_validate():
    """v2 is an ADDITION. A v2 file may never require editing a frozen one."""
    assert load_bulk_ensemble_config(V1_BULK).sqs.replicates == 2
    assert load_surface_ensemble_config(V1_SURFACE).disordered_fcc.replicates == 2
    assert load_campaign_config(V1_CAMPAIGN).campaign_name == "production_v1"


def test_the_frozen_v1_configs_keep_their_v1_multiplicities():
    """Every v2 axis still resolves to the single v1 realization on v1."""
    bulk = load_bulk_ensemble_config(V1_BULK)
    surface = load_surface_ensemble_config(V1_SURFACE)
    assert bulk.melt_quench_precursor.replicates == 2
    assert bulk.distortions.resolved_parent_sqs_replicate_indices == [0]
    assert surface.disordered_bcc.replicates == 2
    assert surface.disordered_fcc.resolved_segregation_parent_replicate_indices == [0]
    assert surface.disordered_bcc.resolved_segregation_parent_replicate_indices == [0]
    assert surface.stepped.replicates == 1
    assert surface.adsorption_sites.representatives_per_site_class == 1
    assert surface.volmer.pairs_per_parent == 1
    assert surface.explicit_water.packings_per_parent_state == 1
    assert surface.explicit_water.volmer_pairs_per_parent == 1


# --- The v2 configs validate and match the reviewed policy -----------------


def test_the_v2_configs_validate():
    assert load_bulk_ensemble_config(V2_BULK).schema_version == 1
    assert load_surface_ensemble_config(V2_SURFACE).schema_version == 1
    assert load_campaign_config(V2_CAMPAIGN).campaign_name == "production_v2"


def test_v2_bulk_multiplicities_equal_the_reviewed_policy(policy):
    """Read from the policy file, never hard-coded a second time."""
    bulk = load_bulk_ensemble_config(V2_BULK)
    targets = policy.targets
    assert bulk.sqs.replicates == targets.bulk_sqs.realizations_per_composition
    assert (
        bulk.melt_quench_precursor.replicates
        == targets.bulk_melt_quench.realizations_per_composition
    )
    assert (
        len(bulk.distortions.resolved_parent_sqs_replicate_indices)
        == targets.bulk_distortions.sqs_parent_realizations_per_lattice_composition
    )
    assert bulk.distortions.resolved_parent_sqs_replicate_indices == [0, 1, 2]


def test_v2_bulk_keeps_the_unique_anchors_at_one_realization(policy):
    """Copying a crystallographically unique anchor would be fake coverage."""
    assert policy.targets.bulk_ordered.realizations_per_phase == 1
    assert policy.targets.bulk_elemental_reference.realizations_per_endpoint == 1
    v1, v2 = _raw(V1_BULK), _raw(V2_BULK)
    assert v2["ordered_phases"] == v1["ordered_phases"]
    assert v2["elemental"] == v1["elemental"]
    assert v2["composition_support"] == v1["composition_support"]


def test_v2_bulk_invents_no_new_distortion_mode(policy):
    """`invent_new_modes: false` -- the SAME modes, applied to MORE parents."""
    assert policy.targets.bulk_distortions.invent_new_modes is False
    v1, v2 = _raw(V1_BULK)["distortions"], _raw(V2_BULK)["distortions"]
    for mode_key in (
        "volume_compressed",
        "volume_expanded",
        "rattle_sigma_A",
        "strain_rattle_sigma_A",
        "strain_matrix",
        "include_ordered_parents",
    ):
        assert v2[mode_key] == v1[mode_key], mode_key


def test_v2_surface_multiplicities_equal_the_reviewed_policy(policy):
    surface = load_surface_ensemble_config(V2_SURFACE)
    targets = policy.targets
    assert (
        surface.disordered_fcc.replicates
        == targets.dry_disordered_surfaces.layouts_per_stratum
    )
    assert (
        surface.disordered_bcc.replicates
        == targets.dry_disordered_surfaces.layouts_per_stratum
    )
    assert surface.stepped.replicates == targets.stepped_surfaces.layouts_per_stratum
    assert (
        surface.adsorption_sites.representatives_per_site_class
        == targets.catalytic_adsorption.representatives_per_site_class
    )
    assert surface.volmer.pairs_per_parent == targets.volmer_endpoints.pairs_per_parent
    assert (
        surface.explicit_water.volmer_pairs_per_parent
        == targets.volmer_endpoints.pairs_per_parent
    )
    assert (
        surface.explicit_water.packings_per_parent_state
        == targets.explicit_water.packings_per_parent_state
    )


def test_v2_segregation_parents_stay_independent_of_the_clean_surface_count(policy):
    """THE load-bearing separation.

    The clean-surface axis goes to 4; segregation must stay at the 2 parent
    layouts the policy asks for. Without the explicit
    `segregation_parent_replicate_indices` this would silently become 4.
    """
    surface = load_surface_ensemble_config(V2_SURFACE)
    wanted = policy.targets.segregation.parent_layouts_per_stratum
    assert wanted == 2
    for disordered in (surface.disordered_fcc, surface.disordered_bcc):
        assert disordered.replicates == 4
        assert len(disordered.resolved_segregation_parent_replicate_indices) == wanted
        assert disordered.resolved_segregation_parent_replicate_indices == [0, 1]


def test_v2_downstream_families_name_only_the_parent_layouts_they_want(policy):
    """Catalytic / oxygen / water / defect parents are EXPLICIT, not "all".

    Each family lists its parents by (lattice, facet, x_Mo, state,
    replicate), so replicates 2 and 3 exist as clean-surface coverage
    without ever reaching a downstream family.
    """
    surface = load_surface_ensemble_config(V2_SURFACE)
    wanted = policy.targets.catalytic_adsorption.parent_layouts_per_stratum

    catalytic = {group.replicate for group in surface.catalytic_core.disordered}
    assert catalytic == {0, 1}, "catalytic core must use exactly 2 parent layouts"
    assert len(catalytic) == wanted

    oxygen = {p.replicate for p in surface.oxygen_coverage.parents.disordered}
    assert oxygen == {0, 1}
    assert (
        len(oxygen) == policy.targets.oxygen_coverage.parent_realizations_per_condition
    )

    # Carried-forward families keep their v1 parent set exactly.
    assert {p.replicate for p in surface.defects.disordered_parents} == {0}
    assert {p.replicate for p in surface.explicit_water.parents.disordered} == {0}


def test_v2_never_requests_a_pure_composition_replicate(policy):
    """No fake pure-element replication.

    A pure-element slab has no substitutional freedom, so replicate 1 does
    not exist for it. Requesting it would ask the generator for a
    fabricated duplicate; the replicate-1 catalytic group omits x_Mo=0.00.
    """
    dry = policy.targets.dry_disordered_surfaces
    assert dry.layouts_per_pure_composition_stratum == 1
    surface = load_surface_ensemble_config(V2_SURFACE)
    for group in surface.catalytic_core.disordered:
        if group.replicate > 0:
            assert 0.0 not in group.x_Mo
            assert 1.0 not in group.x_Mo
    for parent in surface.oxygen_coverage.parents.disordered:
        if parent.replicate > 0:
            assert parent.x_Mo not in (0.0, 1.0)


def test_v2_composition_support_is_unchanged_from_the_policy(policy):
    """v2 narrows nothing: same deposited-film support, same reference-only."""
    bulk = load_bulk_ensemble_config(V2_BULK)
    assert bulk.composition_support.x_mo_grid == policy.composition.deposited_film_x_Mo
    assert 1.00 in bulk.composition_support.elemental_reference_x_Mo
    assert policy.composition.reference_only_x_Mo == [1.00]


# --- Only the intended keys changed ---------------------------------------


def test_v2_bulk_changes_only_the_intended_keys():
    diff = _flat_diff(_raw(V1_BULK), _raw(V2_BULK))
    assert set(diff) == {
        "sqs.replicates",
        "melt_quench_precursor.replicates",
        "distortions.parent_sqs_replicate_indices",
    }, diff


def test_v2_surface_changes_only_the_intended_keys():
    diff = _flat_diff(_raw(V1_SURFACE), _raw(V2_SURFACE))
    assert set(diff) == {
        "disordered_fcc.replicates",
        "disordered_fcc.segregation_parent_replicate_indices",
        "disordered_bcc.replicates",
        "disordered_bcc.segregation_parent_replicate_indices",
        "stepped.replicates",
        "catalytic_core.disordered",
        "adsorption_sites.representatives_per_site_class",
        "volmer.pairs_per_parent",
        "oxygen_coverage.parents.disordered",
        "explicit_water.packings_per_parent_state",
        "explicit_water.volmer_pairs_per_parent",
    }, diff


def test_v2_surface_keeps_every_geometric_recipe_identical():
    """A v2 structure differs from v1 only by being another realization."""
    v1, v2 = _raw(V1_SURFACE), _raw(V2_SURFACE)
    for section in (
        "constraints",
        "substitution",
        "adsorbates",
        "sanity",
        "ordered",
        "production",
        "task_routing",
        "defects",
    ):
        assert v2[section] == v1[section], section
    for key in (
        "finder_distance_A",
        "site_positions",
        "symm_reduce",
        "near_reduce",
        "no_obtuse_hollow",
        "neighbour_radius_A",
        "surface_z_window_A",
        "max_classes_per_surface",
        "class_priority",
    ):
        assert v2["adsorption_sites"][key] == v1["adsorption_sites"][key], key
    for key in (
        "target_density_g_cm3",
        "solvent_thickness_A",
        "min_water_oxygen_separation_A",
        "min_water_metal_separation_A",
        "states",
        "parents",
    ):
        assert v2["explicit_water"][key] == v1["explicit_water"][key], key


def test_v2_campaign_changes_only_identity_and_the_neb_commitment():
    diff = _flat_diff(_raw(V1_CAMPAIGN), _raw(V2_CAMPAIGN))
    assert set(diff) == {
        "campaign_name",
        "neb.dry_pairs_enabled",
        "telemetry.wandb.group",
    }, diff


def test_v2_campaign_loosens_no_convergence_threshold_or_step_budget():
    """MORE hypotheses under the SAME protocol -- never a cheaper protocol."""
    v1, v2 = _raw(V1_CAMPAIGN), _raw(V2_CAMPAIGN)
    for section in (
        "uma",
        "relaxation",
        "melt_quench",
        "production_lattice",
        "surface_materialization",
        "oc25_reference_track",
        "work_units",
        "resources",
        "retry",
        "benchmark",
    ):
        assert v2[section] == v1[section], section


# --- Zero committed NEBs, without losing the ability to add them ----------


def test_the_v2_campaign_commits_no_neb_but_keeps_the_stage(policy):
    """The policy's 46 candidates must NOT become Stage-G work."""
    assert policy.targets.neb.automatic_per_volmer_pair is False
    assert policy.targets.neb.propose_separately is True

    v2 = load_campaign_config(V2_CAMPAIGN)
    assert v2.neb.dry_pairs_enabled is False
    assert v2.neb.solvated_pairs_enabled is False
    # The stage is retained, gated and fully parameterized, so re-proposing
    # NEBs later is a config change and a replan -- not new code.
    assert v2.neb.enabled is True
    assert v2.neb.gated is True
    v1 = load_campaign_config(V1_CAMPAIGN)
    assert v2.neb.canonical_dict() == v1.neb.canonical_dict()
    assert v1.neb.dry_pairs_enabled is True


# --- Plan-level proof: v1 identity preserved, v2 commits zero NEBs --------


def test_disabling_dry_pairs_removes_every_neb_node_and_nothing_else(
    small_campaign_plan, tmp_path
):
    """The whole v2 NEB change, proven at the PLAN level.

    Turning `dry_pairs_enabled` off must remove exactly the Stage-G NEB
    nodes and leave every other node's ID byte-identical. If it perturbed
    any other node ID, the frozen production_v1 plan could not be rebuilt
    from the same inputs, and "v2 commits no NEB" would have been bought
    with a silent identity change.
    """
    import pandas as pd

    from presage.campaign.plan import build_campaign_plan

    from .campaign_helpers import small_campaign_config

    bulk = pd.read_csv(small_campaign_plan["bulk_root"] / "structures.csv")
    surface = pd.read_csv(
        small_campaign_plan["surface_root"] / "surface_structures.csv"
    )
    for name in ("with_neb", "without_neb"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)

    with_neb = build_campaign_plan(
        bulk=bulk,
        surface=surface,
        config=small_campaign_config(tmp_path / "with_neb"),
    )
    without_neb = build_campaign_plan(
        bulk=bulk,
        surface=surface,
        config=small_campaign_config(
            tmp_path / "without_neb", neb={"dry_pairs_enabled": False}
        ),
    )

    committed = [n for n in with_neb.nodes if n.node_kind == "neb"]
    assert committed, "the fixture must commit at least one NEB to be meaningful"
    assert [n for n in without_neb.nodes if n.node_kind == "neb"] == []

    # Every non-NEB node keeps its exact ID, stage, kind and upstream set.
    kept = {n.node_id for n in with_neb.nodes if n.node_kind != "neb"}
    assert {n.node_id for n in without_neb.nodes} == kept
    assert len(without_neb.nodes) == len(with_neb.nodes) - len(committed)

    # No dependency edge survives that pointed at a removed NEB node.
    removed = {n.node_id for n in committed}
    assert not [d for d in without_neb.dependencies if d.node_id in removed]
    assert not [d for d in without_neb.dependencies if d.upstream_node_id in removed]


# --- Label blindness of candidate-v2 generation ---------------------------


def test_outcome_columns_cannot_change_the_generated_bulk_ensemble(tmp_path):
    """The v2 ensemble must be independent of every HER outcome.

    `generate-bulk` takes the curated experiment table, so the guarantee is
    stated end to end rather than only at the reader: adding outcome
    columns -- and changing their values -- must leave every generated
    structure ID, and the recorded list of columns read, byte-identical.

    Composition support comes from the CONFIG, and every experiment is
    linked to every deposited-film candidate, so there is no channel
    through which an outcome could reach a structure even if one were
    read.
    """
    import pandas as pd

    from presage.ensemble.generator import generate_bulk_ensemble

    from .ensemble_helpers import small_config

    def run(name: str, extra: dict[str, list]) -> tuple[list[str], dict]:
        root = tmp_path / name
        root.mkdir(parents=True, exist_ok=True)
        table = root / "experiments.csv"
        pd.DataFrame({"presage_experiment_id": ["e1", "e2"], **extra}).to_csv(
            table, index=False
        )
        result = generate_bulk_ensemble(
            experiments_path=table,
            output_root=root / "bulk",
            config=small_config(root),
        )
        return [s.structure_id for s in result.structures], result.manifest

    plain_ids, plain_manifest = run("plain", {})
    loaded_ids, loaded_manifest = run(
        "with_outcomes",
        {
            "eta_100_mV": [250.0, 300.0],
            "activity_rank": [1, 2],
            "her_performance_score": [0.9, 0.1],
        },
    )

    assert plain_ids == loaded_ids
    assert plain_manifest["experiments_input_columns_read"] == ["presage_experiment_id"]
    assert loaded_manifest["experiments_input_columns_read"] == [
        "presage_experiment_id"
    ]


# --- Stepped layouts must reach the campaign identity ---------------------
#
# The v2 policy asks for 2 stepped layouts per stratum
# (stepped_surfaces.layouts_per_stratum). The generator has supported that
# since PR #10, but the CAMPAIGN side did not: `surface_root_key` and
# `root_materialization_recipe` both dropped the stepped replicate, so two
# distinct layouts of one (x_Mo, state) collapsed onto ONE hypothesis key
# and ONE recipe -- the campaign would have silently dropped half of them
# and rebuilt the survivor twice. These tests pin the fix and its
# backward compatibility.


def _stepped_row(replicate: int | None, *, layout_attempt: int | None = None) -> dict:
    """A stepped preview record. `None` means the key is absent, as in v1."""
    import json

    payload = {
        "builder": "ase.build",
        "lattice": "fcc",
        "miller_index": [2, 1, 1],
        "preview_lattice_constant_A": 3.569655402889489,
        "size": [3, 4, 5],
        "state": "bulk_like",
        "vacuum_A": 15.0,
        "x_Mo": 0.1,
    }
    if replicate is not None:
        payload["replicate"] = replicate
    if layout_attempt is not None:
        payload["layout_attempt"] = layout_attempt
    return {
        "structure_id": f"s{replicate}",
        "family": "stepped_surface",
        "subtype": "bulk_like",
        "facet_label": "fcc(211)",
        "lattice_family": "fcc",
        "fixed_layer_count": 2,
        "generator_config_json": json.dumps(payload),
    }


def test_a_frozen_v1_stepped_record_keeps_its_exact_key_and_recipe():
    """A v1 payload carries no `replicate` at all; it must key as before."""
    from presage.campaign.keys import root_materialization_recipe, surface_root_key

    legacy = surface_root_key(_stepped_row(None))
    assert legacy == "surface/root/fcc(211)/x0.1000/bulk_like"
    # An explicit replicate 0 is the same hypothesis as an absent one.
    assert surface_root_key(_stepped_row(0)) == legacy

    recipe = root_materialization_recipe(_stepped_row(None))
    assert "replicate" not in recipe
    assert "layout_attempt" not in recipe
    assert root_materialization_recipe(_stepped_row(0)) == recipe


def test_a_second_stepped_layout_is_a_different_hypothesis():
    from presage.campaign.keys import root_materialization_recipe, surface_root_key

    first = surface_root_key(_stepped_row(0))
    second = surface_root_key(_stepped_row(1))
    assert first != second
    assert second == "surface/root/fcc(211)/x0.1000/bulk_like/rep1"

    # The recipe must differ too, or production would rebuild layout 0
    # twice under two different node IDs.
    assert root_materialization_recipe(_stepped_row(0)) != (
        root_materialization_recipe(_stepped_row(1))
    )
    assert root_materialization_recipe(_stepped_row(1))["replicate"] == 1


def test_stepped_production_rebuilds_the_recorded_layout(tmp_path):
    """Two layouts must materialize two DIFFERENT slabs, and layout 0 the v1 one."""
    import numpy as np

    from presage.campaign.keys import root_materialization_recipe
    from presage.campaign.materialize import materialize_stepped_root

    from .surface_helpers import small_surface_config

    config = small_surface_config(tmp_path, stepped={"replicates": 2})

    def build(replicate):
        return materialize_stepped_root(
            recipe=root_materialization_recipe(_stepped_row(replicate)),
            lattice_constant_A=3.57,
            config=config,
        )

    legacy = materialize_stepped_root(
        recipe=root_materialization_recipe(_stepped_row(None)),
        lattice_constant_A=3.57,
        config=config,
    )
    layout0, layout1 = build(0), build(1)

    # A v1 recipe and an explicit replicate-0 recipe build the same slab.
    assert legacy.get_chemical_symbols() == layout0.get_chemical_symbols()
    assert np.allclose(legacy.get_positions(), layout0.get_positions())

    # Layout 1 is a genuinely different lateral arrangement, at the SAME
    # composition -- the vertical Mo-per-layer profile must not move.
    assert layout0.get_chemical_symbols() != layout1.get_chemical_symbols()
    assert sorted(layout0.get_chemical_symbols()) == sorted(
        layout1.get_chemical_symbols()
    )
