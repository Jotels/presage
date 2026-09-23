#!/usr/bin/env python3
"""Build the one-shot rumpling-response v4 campaign.

This deliberately leaves the frozen v3 planner untouched. It subclasses the
existing planner only to broaden WHICH already-planned A-H ordering states
receive catalytic/environment probes, and to add isolated H*/OH* controls.
Every calculation still uses the frozen v3/v2 node, materialization and UMA
execution machinery.

Scientific choices live in:
  configs/rumpling_response_v4.yaml
  configs/rumpling_response_v4_probe.yaml

Neither file may read outcomes/results; both are recorded by the same
anti-leakage InputLedger used by v3.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from presage.campaign import keys as campaign_keys
from presage.campaign.nodes import WorkflowNodeSpec, build_node
from presage.campaign.plan import CampaignPlan, relax_params
from presage.ordering import keys as ordering_keys
from presage.ordering.caps import CampaignCapExceeded, enforce_caps
from presage.ordering.config import load_ordering_config
from presage.ensemble.surface.disordered import (
    build_disordered_candidate,
    facet_label,
    resolve_layers,
)
from presage.ordering.geometry import pair_distance
from presage.ordering.inputs import ForbiddenInputError, InputLedger
from presage.ordering.parents import ParentSpec, PreviewParent, build_all_parents
from presage.ordering.plan import (
    HypothesisRecord,
    OrderingPlan,
    _Planner,
    load_plan_inputs,
)
from presage.ordering.probes import (
    OrderingState,
    parent_state,
    plan_volmer_pairs,
    volmer_pair_payload,
)
from presage.ordering.reuse import classify_reuse
from presage.ordering.store import OrderingPlanExistsError, write_ordering_plan
from presage.ordering.swaps import apply_swap_events
from presage.structures.model import portable_from_ase


def _resolve(base: Path, path: Path) -> Path:
    return path if path.is_absolute() else base / path


def _load_probe_spec(
    path: Path,
    *,
    ledger: InputLedger,
    base: Path,
) -> dict[str, Any]:
    resolved = _resolve(base, path)
    recorded = ledger.record(resolved, "rumpling_response_v4_probe_config")
    payload = yaml.safe_load(recorded.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not contain a YAML mapping")
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("rumpling-response probe schema_version must be 1")
    return payload


class RumplingResponsePlanner(_Planner):
    """v3 execution semantics with comprehensive A-H interface coverage."""

    def __init__(
        self,
        inputs: Any,
        ledger: InputLedger,
        probe_spec: dict[str, Any],
    ) -> None:
        super().__init__(inputs, ledger)
        self.probe_spec = probe_spec

        self.probe_tiers = set(map(str, probe_spec.get("probe_tiers", ["core"])))
        self.probe_classes = list(
            map(str, probe_spec.get("probe_swap_classes", self.config.single_swaps.classes))
        )
        fallback_rep = int(probe_spec.get("probe_representative_index", 0))
        raw_reps = probe_spec.get("probe_representative_indices_by_class")
        if raw_reps is None:
            self.probe_reps_by_class = {
                swap_class: [fallback_rep] for swap_class in self.probe_classes
            }
        else:
            self.probe_reps_by_class = {
                swap_class: [int(v) for v in raw_reps.get(swap_class, [0])]
                for swap_class in self.probe_classes
            }
        self.include_parent = bool(probe_spec.get("include_parent", True))
        self.environment_all = bool(
            probe_spec.get("environment_on_all_probe_states", True)
        )
        self.single_adsorbates = dict(probe_spec.get("single_adsorbates") or {})
        self.deep_arm = dict(probe_spec.get("deep_slab_arm") or {})
        self.rumpling_energy = dict(probe_spec.get("rumpling_energy_arm") or {})

        bad = [c for c in self.probe_classes if c not in self.config.single_swaps.classes]
        if bad:
            raise ValueError(
                f"probe_swap_classes contains classes absent from single_swaps: {bad}"
            )
        if any(
            rep < 0
            for reps in self.probe_reps_by_class.values()
            for rep in reps
        ):
            raise ValueError("probe representative indices must be >= 0")
        if any(
            len(reps) != len(set(reps))
            for reps in self.probe_reps_by_class.values()
        ):
            raise ValueError("probe representative indices must not repeat")

    def _state_key(self, state: OrderingState) -> str:
        """Resolve the exact representative encoded in a v4 probe role."""
        if state.event is None:
            return state.parent.root_key
        marker = "_r"
        if marker in state.role:
            try:
                representative_index = int(state.role.rsplit(marker, 1)[1])
            except ValueError:
                representative_index = 0
        else:
            representative_index = 0
        from presage.ordering import keys as ordering_keys

        return ordering_keys.swap_key(
            state.parent.root_key,
            state.event,
            representative_index=representative_index,
        )

    def build_deep_slab_parents(self) -> list[PreviewParent]:
        """Build an explicit extended-depth structural arm.

        The inherited production slabs have five metal layers with the bottom
        two fixed.  This arm uses the same deterministic builder and
        substitution rules but a taller frozen recipe, so production can
        rematerialize it on the same relaxed bulk lattice constants.
        """
        spec = self.deep_arm
        if not spec.get("enabled", False):
            return []

        size = tuple(int(v) for v in spec.get("size", [4, 4, 10]))
        if len(size) != 3 or size[2] < 6:
            raise ValueError("deep_slab_arm.size must define at least 6 layers")
        expected = int(spec.get("expected_metal_atoms", size[0] * size[1] * size[2]))
        fixed_count = int(spec.get("fixed_layer_count", 2))
        if fixed_count != int(self.surface.constraints.disordered_fixed_layer_count):
            raise ValueError(
                "deep_slab_arm.fixed_layer_count must match the inherited "
                "surface constraint so preview and production semantics agree"
            )

        layouts = int(spec.get("layouts", 1))
        xs = [float(x) for x in spec.get("x_Mo", [])]
        facets = list(spec.get("facets") or [])
        parents: list[PreviewParent] = []

        for facet in facets:
            lattice = str(facet["lattice"])
            miller = tuple(int(v) for v in facet["miller"])
            if lattice not in ("fcc", "bcc"):
                raise ValueError(f"deep slab lattice must be fcc/bcc, got {lattice!r}")

            base_cfg = (
                self.surface.disordered_fcc
                if lattice == "fcc"
                else self.surface.disordered_bcc
            )
            deep_cfg = base_cfg.model_copy(
                update={
                    "size": size,
                    "expected_metal_atoms": expected,
                }
            )

            for x in xs:
                for layout in range(layouts):
                    candidate = build_disordered_candidate(
                        lattice=lattice,
                        miller=miller,
                        x_Mo=x,
                        replicate=layout,
                        config=self.surface,
                        bulk_config=self.bulk,
                        surface_config=deep_cfg,
                        layout_attempt=0,
                    )
                    layers = resolve_layers(
                        candidate.atoms,
                        self.surface,
                        n_expected=size[2],
                    )
                    sid = portable_from_ase(candidate.atoms).structure_id
                    label = f"{lattice}({facet_label(miller)})"
                    row = {
                        "family": candidate.family,
                        "facet_label": label,
                        "lattice_family": lattice,
                        "generator_config_json": json.dumps(candidate.config_payload),
                        "fixed_layer_count": fixed_count,
                        "termination_index": None,
                        "parent_bulk_structure_id": None,
                    }
                    # Root keys in production_v2 do not encode slab depth.
                    # Prefix this arm explicitly so a 10-layer hypothesis can
                    # never alias the inherited 5-layer root at the same
                    # lattice/facet/composition/layout.
                    root_key = (
                        f"surface/deep10/{label}/x{x:.4f}/"
                        f"rep{layout}/bulk_like"
                    )
                    parents.append(
                        PreviewParent(
                            spec=ParentSpec(
                                tier="depth_arm",
                                lattice=lattice,
                                facet_label=label,
                                miller=miller,
                                x_Mo=x,
                                layout=layout,
                                stepped=False,
                            ),
                            atoms=candidate.atoms,
                            layers=layers,
                            fixed_layer_count=fixed_count,
                            root_key=root_key,
                            root_recipe=campaign_keys.root_materialization_recipe(row),
                            preview_structure_id=sid,
                            layout_attempt=0,
                            n_layers=size[2],
                            config_payload=dict(candidate.config_payload),
                        )
                    )
        return parents

    def plan_depth_resolved_swaps(
        self,
        parent: PreviewParent,
        parent_relax: str,
    ) -> None:
        """Swap every mobile-layer pair explicitly, plus lateral controls.

        Surface depth d=0 is the top metal layer, d=1 the second layer, etc.
        For each pair d1<d2 we retain both Mo-up and Mo-down perturbations.
        Within each layer we also retain lateral Ni/Mo reordering.  When many
        atom pairs realize the same depth/direction hypothesis, the nearest
        and farthest pairs are kept to span local versus nonlocal perturbation.
        """
        if parent.spec.tier != "depth_arm":
            return

        requested = int(
            self.deep_arm.get("representatives_per_layer_pair_direction", 2)
        )
        if requested not in (1, 2):
            raise ValueError(
                "deep_slab_arm currently supports 1 or 2 representatives "
                "(nearest, or nearest+farthest)"
            )

        symbols = parent.atoms.get_chemical_symbols()
        depth_layers = list(reversed(parent.mobile_layers))

        def choose_pairs(
            ni_pool: list[int],
            mo_pool: list[int],
        ) -> list[tuple[int, int, float, str]]:
            pairs = [
                (ni, mo, float(pair_distance(parent.atoms, ni, mo)))
                for ni in ni_pool
                for mo in mo_pool
                if ni != mo and symbols[ni] == "Ni" and symbols[mo] == "Mo"
            ]
            if not pairs:
                return []
            pairs.sort(key=lambda p: (round(p[2], 8), p[0], p[1]))
            chosen = [(pairs[0][0], pairs[0][1], pairs[0][2], "near")]
            if requested == 2:
                far = pairs[-1]
                if far[:2] != pairs[0][:2]:
                    chosen.append((far[0], far[1], far[2], "far"))
            return chosen

        jobs: list[
            tuple[int, int, str, list[tuple[int, int, float, str]]]
        ] = []

        # Lateral chemical ordering at each exact depth.
        for d, layer in enumerate(depth_layers):
            jobs.append((d, d, "lateral", choose_pairs(layer, layer)))

        # Every vertical pair in both directions.
        for shallow in range(len(depth_layers)):
            for deep in range(shallow + 1, len(depth_layers)):
                upper = depth_layers[shallow]
                lower = depth_layers[deep]
                jobs.append(
                    (
                        shallow,
                        deep,
                        "Mo_up",
                        choose_pairs(upper, lower),
                    )
                )
                # For Mo-down, Ni starts deeper and Mo starts shallower.
                jobs.append(
                    (
                        shallow,
                        deep,
                        "Mo_down",
                        choose_pairs(lower, upper),
                    )
                )

        for shallow, deep, direction, reps in jobs:
            if not reps:
                self.omit(
                    "depth_swap_not_constructible",
                    f"{parent.spec.label}: depth d{shallow}-d{deep} "
                    f"{direction} has no valid Ni/Mo pair",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    role=f"d{shallow}_d{deep}_{direction}",
                )
                continue

            for rep_index, (ni, mo, separation, locality) in enumerate(reps):
                class_label = f"depth_d{shallow}_d{deep}_{direction}"
                key = (
                    f"{parent.root_key}/depthswap:"
                    f"d{shallow}-d{deep}:{direction}:r{rep_index}"
                )
                recipe = {
                    "kind": "ordering_swap",
                    "swap_class": class_label,
                    "swap_kind": (
                        "lateral_depth_resolved"
                        if direction == "lateral"
                        else "vertical_depth_resolved"
                    ),
                    "swaps": [
                        {
                            "ni_index": ni,
                            "mo_index": mo,
                            "ni_layer_role": f"surface_depth_{(
                                shallow if direction != 'Mo_down' else deep
                            )}",
                            "mo_layer_role": f"surface_depth_{(
                                deep if direction != 'Mo_down' else shallow
                            )}",
                        }
                    ],
                    "preserve_total_composition": True,
                    "preserve_fixed_substrate_chemistry": True,
                    "require_recorded_species_at_indices": True,
                    "derive_from": "relaxed_production_parent",
                    "selection": "depth_pair_nearest_farthest_v4",
                    "representative_index": rep_index,
                }
                record = self.hypothesis(
                    HypothesisRecord(
                        hypothesis_key=key,
                        tier=parent.spec.tier,
                        purpose="single_swap_landscape",
                        family="ordering_swap",
                        parent_key=parent.root_key,
                        **self._parent_record_fields(parent),
                        swap_class=class_label,
                        swap_kind=recipe["swap_kind"],
                        representative_index=rep_index,
                        role=f"d{shallow}_d{deep}_{direction}_{locality}",
                        control_hypothesis_key=parent.root_key,
                        structural_json=json.dumps(
                            {
                                "surface_depth_shallow": shallow,
                                "surface_depth_deep": deep,
                                "direction": direction,
                                "locality": locality,
                                "ni_index": ni,
                                "mo_index": mo,
                                "pair_separation_A": round(separation, 6),
                            },
                            sort_keys=True,
                        ),
                    )
                )
                self._derived_triplet(
                    key=key,
                    recipe=recipe,
                    parent=parent,
                    parent_relax=parent_relax,
                    record=record,
                    family="ordering_swap",
                    subtype=class_label,
                )

    def comprehensive_probe_states(
        self,
        parent: Any,
        enumerations: dict[str, Any],
    ) -> list[OrderingState]:
        states: list[OrderingState] = []
        if self.include_parent:
            states.append(parent_state(parent))

        for swap_class in self.probe_classes:
            enumeration = enumerations.get(swap_class)
            reps = [] if enumeration is None else list(enumeration.representatives)
            for representative_index in self.probe_reps_by_class[swap_class]:
                if len(reps) <= representative_index:
                    reason = (
                        f"class {swap_class} has {len(reps)} structurally distinct "
                        f"representative(s); probe requested index "
                        f"{representative_index}"
                    )
                    states.append(
                        OrderingState(
                            role=f"swap_{swap_class}_r{representative_index}",
                            parent=parent,
                            event=None,
                            atoms=parent.atoms,
                            preview_structure_id=parent.preview_structure_id,
                            omission_reason=reason,
                        )
                    )
                    continue

                event = reps[representative_index]
                atoms = apply_swap_events(
                    parent.atoms,
                    [event],
                    fixed_indices=parent.fixed_indices,
                )
                states.append(
                    OrderingState(
                        role=f"swap_{swap_class}_r{representative_index}",
                        parent=parent,
                        event=event,
                        atoms=atoms,
                        preview_structure_id=portable_from_ase(atoms).structure_id,
                    )
                )
        return states

    def plan_environment(
        self,
        parent: Any,
        states: list[OrderingState],
    ) -> None:
        """Apply the inherited O/water suite to ALL selected A-H probe states."""
        if not self.environment_all:
            return super().plan_environment(parent, states)
        if not self._in_environment_subset(parent):
            return

        for state in states:
            if state.omission_reason is not None:
                self.omit(
                    "environment_state_unavailable",
                    f"{parent.spec.label}: environment state {state.role} omitted -- "
                    f"{state.omission_reason}",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    role=state.role,
                )
                continue
            state_key = self._state_key(state)
            state_relax = self.state_relax[state_key]
            self._plan_oxygen(parent, state, state_key, state_relax)
            self._plan_water(parent, state, state_key, state_relax)

    def plan_single_adsorbates(
        self,
        parent: Any,
        states: list[OrderingState],
    ) -> None:
        """Add isolated H* and OH* controls at the first Volmer pair's sites."""
        if not self.single_adsorbates.get("enabled", False):
            return

        pair_index = int(self.single_adsorbates.get("volmer_pair_index", 0))
        species = dict(self.single_adsorbates.get("species") or {})
        if not species:
            return

        protocol = self.campaign_config.relaxation.surface_relax

        for state in states:
            if state.omission_reason is not None:
                continue

            state_key = self._state_key(state)
            state_relax = self.state_relax[state_key]
            pair_plan = plan_volmer_pairs(
                state,
                surface=self.surface,
                max_pairs=pair_index + 1,
            )
            if not pair_plan.available or len(pair_plan.pairs) <= pair_index:
                self.omit(
                    "single_adsorbate_site_unavailable",
                    f"{parent.spec.label} state {state.role}: no Volmer pair "
                    f"{pair_index} from which to define isolated H/OH sites",
                    facet_label=parent.spec.facet_label,
                    x_Mo=parent.spec.x_Mo,
                    role=state.role,
                )
                continue

            water_site, h_site = pair_plan.pairs[pair_index]
            site_by_role = {
                "water_site": water_site,
                "h_site": h_site,
            }

            for adsorbate, site_role in species.items():
                if site_role not in site_by_role:
                    raise ValueError(
                        f"single adsorbate {adsorbate}: unknown site role {site_role!r}"
                    )
                site = site_by_role[site_role]
                rep = int(site.representative_index)
                key = (
                    f"{state_key}/single_ads:{adsorbate}@"
                    f"{site.local_chemistry_class}:r{rep}"
                )
                recipe = {
                    "kind": "adsorbate_state",
                    "adsorbate": str(adsorbate),
                    "site_class": site.local_chemistry_class,
                    "site_representative_index": rep,
                    "require_exact_site_class_match": True,
                    "derive_from": "relaxed_production_parent",
                }
                record = self.hypothesis(
                    HypothesisRecord(
                        hypothesis_key=key,
                        tier=parent.spec.tier,
                        purpose="dry_volmer_probe",
                        family="adsorbate_state",
                        parent_key=state_key,
                        **self._parent_record_fields(parent),
                        swap_class=state.swap_class,
                        ordering_state_role=state.role,
                        environment=f"single_{adsorbate}",
                        pair_index=pair_index,
                        structural_json=json.dumps(
                            {
                                "adsorbate": str(adsorbate),
                                "site_role": site_role,
                                "site_class": site.local_chemistry_class,
                                "site_representative_index": rep,
                                "volmer_pair_index": pair_index,
                            },
                            sort_keys=True,
                        ),
                    )
                )
                common = self._provenance(
                    parent,
                    family="adsorbate_state",
                    subtype=f"single_{adsorbate}",
                    estimated_atoms=len(state.atoms) + (2 if adsorbate == "OH" else 1),
                )
                materialize = self.add(
                    build_node(
                        hypothesis_key=f"{key}/materialize",
                        stage="E",
                        node_kind="interface_materialize",
                        workflow_kind="materialize",
                        upstream_node_ids=[state_relax],
                        workflow_params={
                            "substitution_policy": self.substitution,
                            "require_exact_site_class_match": True,
                        },
                        materialization_recipe=recipe,
                        **common,
                    ),
                    record=record,
                )
                self.add(
                    build_node(
                        hypothesis_key=f"{key}/relax",
                        stage="E",
                        node_kind="interface_relax",
                        workflow_kind="relaxation",
                        upstream_node_ids=[materialize.node_id],
                        workflow_params=relax_params(protocol),
                        checkpoint=self.uma.checkpoint,
                        task_name=self.uma.interface_task,
                        **common,
                    ),
                    record=record,
                )

    @staticmethod
    def _state_rep_index(state: OrderingState) -> int:
        if state.event is None:
            return 0
        marker = "_r"
        if marker not in state.role:
            return 0
        try:
            return int(state.role.rsplit(marker, 1)[1])
        except ValueError:
            return 0

    def _state_in_reference_scope(
        self,
        state: OrderingState,
        state_spec: dict[str, Any],
    ) -> bool:
        if state.event is None:
            return "parent" in state_spec
        swap_class = str(state.event.swap_class)
        wanted = [int(v) for v in state_spec.get(swap_class, [])]
        return self._state_rep_index(state) in wanted

    def _planned_node(
        self,
        hypothesis_key: str,
    ) -> WorkflowNodeSpec | None:
        matches = [
            node
            for node in self.builder.nodes
            if node.hypothesis_key == hypothesis_key
        ]
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError(
                f"expected one node for {hypothesis_key!r}, found {len(matches)}"
            )
        return matches[0]

    def _rumpling_source_keys(
        self,
        state: OrderingState,
        contexts: list[str],
    ) -> dict[str, str]:
        state_key = self._state_key(state)
        out: dict[str, str] = {}

        if "clean" in contexts:
            out["clean"] = state_key

        pair_contexts = {
            "dry_volmer_initial_pair0",
            "dry_volmer_final_pair0",
            "isolated_H_pair0",
            "isolated_OH_pair0",
            "solvated_volmer_initial_pair0_pack0",
            "solvated_volmer_final_pair0_pack0",
        }
        pair_payload: dict[str, Any] | None = None
        water_site = None
        h_site = None
        if pair_contexts.intersection(contexts):
            pair_plan = plan_volmer_pairs(
                state,
                surface=self.surface,
                max_pairs=1,
            )
            if pair_plan.available and pair_plan.pairs:
                water_site, h_site = pair_plan.pairs[0]
                pair_payload = volmer_pair_payload(
                    water_site,
                    h_site,
                    pair_index=0,
                )

        if pair_payload is not None:
            role_by_context = {
                "dry_volmer_initial_pair0": "volmer_initial",
                "dry_volmer_final_pair0": "volmer_final",
            }
            for context, role in role_by_context.items():
                if context not in contexts:
                    continue
                key, _recipe = ordering_keys.volmer_member(
                    state_key,
                    role=role,
                    pair_payload=pair_payload,
                    pair_index=0,
                )
                out[context] = key

            if "isolated_H_pair0" in contexts and h_site is not None:
                out["isolated_H_pair0"] = (
                    f"{state_key}/single_ads:H@"
                    f"{h_site.local_chemistry_class}:"
                    f"r{int(h_site.representative_index)}"
                )
            if "isolated_OH_pair0" in contexts and water_site is not None:
                out["isolated_OH_pair0"] = (
                    f"{state_key}/single_ads:OH@"
                    f"{water_site.local_chemistry_class}:"
                    f"r{int(water_site.representative_index)}"
                )

        for oxygen_state in ("low", "high"):
            context = f"oxygen_{oxygen_state}"
            if context not in contexts:
                continue
            fraction = self.surface.oxygen_coverage.states[oxygen_state]
            key, _recipe = ordering_keys.oxygen_member(
                state_key,
                oxygen_state=oxygen_state,
                target_coverage_ML=fraction,
            )
            out[context] = key

        if "solvated_clean_pack0" in contexts:
            key, _recipe = ordering_keys.water_member(
                state_key,
                solvent_state="solvated_clean",
                packing_index=0,
                surface_config=self.surface,
                pair_payload=None,
            )
            out["solvated_clean_pack0"] = key

        if pair_payload is not None:
            wet_roles = {
                "solvated_volmer_initial_pair0_pack0":
                    "solvated_volmer_initial",
                "solvated_volmer_final_pair0_pack0":
                    "solvated_volmer_final",
            }
            for context, role in wet_roles.items():
                if context not in contexts:
                    continue
                key, _recipe = ordering_keys.water_member(
                    state_key,
                    solvent_state=role,
                    packing_index=0,
                    surface_config=self.surface,
                    pair_payload=pair_payload,
                )
                out[context] = key

        return out

    @staticmethod
    def _amplitude_tag(amplitude: float) -> str:
        return f"{amplitude:.3f}".rstrip("0").rstrip(".").replace(".", "p")

    def _plan_one_rumpling_reference(
        self,
        parent: Any,
        state: OrderingState,
        *,
        context: str,
        source_key: str,
        amplitude: float,
    ) -> None:
        source_relax_key = f"{source_key}/relax"
        source_node = self._planned_node(source_relax_key)
        if source_node is None:
            self.omit(
                "rumpling_reference_source_missing",
                f"{parent.spec.label} state {state.role}: {context} source "
                f"{source_relax_key!r} is not planned",
                facet_label=parent.spec.facet_label,
                x_Mo=parent.spec.x_Mo,
                role=state.role,
            )
            return
        if source_node.workflow_kind != "relaxation":
            raise ValueError(
                f"rumpling reference source {source_relax_key!r} is not a relaxation"
            )

        tag = self._amplitude_tag(amplitude)
        key = f"{source_key}/rumpling_ref:a{tag}"
        recipe = {
            "kind": "rumpling_amplitude_reference",
            "rumpling_amplitude": float(amplitude),
            "source_hypothesis_key": source_key,
            "source_context": context,
            "top_layer_definition": "root_tracked_crystallographic_membership",
            "constraint": "top_metal_z_only",
            "allow_top_xy_relaxation": True,
            "allow_subsurface_relaxation": True,
            "allow_adsorbate_solvent_relaxation": True,
        }
        record = self.hypothesis(
            HypothesisRecord(
                hypothesis_key=key,
                tier=parent.spec.tier,
                purpose="rumpling_energy_reference",
                family="rumpling_energy_reference",
                parent_key=source_key,
                **self._parent_record_fields(parent),
                swap_class=state.swap_class,
                ordering_state_role=state.role,
                control_hypothesis_key=source_key,
                environment=context,
                role=f"rumpling_amplitude_{amplitude:.3f}",
                structural_json=json.dumps(
                    {
                        "rumpling_amplitude": float(amplitude),
                        "source_context": context,
                        "source_hypothesis_key": source_key,
                        "constraint": "top_metal_z_only",
                    },
                    sort_keys=True,
                ),
            )
        )

        estimated_atoms = source_node.estimated_atoms
        if estimated_atoms is None:
            estimated_atoms = len(state.atoms)

        common = self._provenance(
            parent,
            family="rumpling_energy_reference",
            subtype=f"{context}_a{tag}",
            estimated_atoms=int(estimated_atoms),
        )
        interface = source_node.node_kind == "interface_relax"
        materialize = self.add(
            build_node(
                hypothesis_key=f"{key}/materialize",
                stage="E",
                node_kind=(
                    "interface_materialize"
                    if interface
                    else "surface_derived_materialize"
                ),
                workflow_kind="materialize",
                upstream_node_ids=[source_node.node_id],
                workflow_params={
                    "substitution_policy": self.substitution,
                    "rumpling_reference": True,
                },
                materialization_recipe=recipe,
                notes=(
                    "copy the fully relaxed source, rescale tracked top-metal "
                    "z deviations about their mean plane, then constrain only "
                    "those top-metal z coordinates"
                ),
                **common,
            ),
            record=record,
        )
        protocol = self.campaign_config.relaxation.surface_relax
        self.add(
            build_node(
                hypothesis_key=f"{key}/relax",
                stage="E",
                node_kind=(
                    "interface_relax" if interface else "surface_derived_relax"
                ),
                workflow_kind="relaxation",
                upstream_node_ids=[materialize.node_id],
                workflow_params=relax_params(protocol),
                checkpoint=self.uma.checkpoint,
                task_name=self.uma.interface_task,
                notes=(
                    "constrained top-z relaxation; compare energy with the "
                    "unconstrained source state"
                ),
                **common,
            ),
            record=record,
        )

    def _plan_reference_scope(
        self,
        parent: Any,
        states: list[OrderingState],
        scope: dict[str, Any],
        *,
        default_amplitudes: list[float],
    ) -> None:
        layouts = {int(v) for v in scope.get("layouts", [])}
        if layouts and int(parent.spec.layout) not in layouts:
            return

        xs = scope.get("x_Mo")
        if xs is not None:
            wanted_x = {round(float(v), 8) for v in xs}
            if round(float(parent.spec.x_Mo), 8) not in wanted_x:
                return

        state_spec = dict(scope.get("states") or {})
        contexts = [str(v) for v in scope.get("contexts", [])]
        amplitudes = [
            float(v)
            for v in scope.get("amplitudes", default_amplitudes)
        ]

        for state in states:
            if state.omission_reason is not None:
                continue
            if not self._state_in_reference_scope(state, state_spec):
                continue
            sources = self._rumpling_source_keys(state, contexts)
            for context in contexts:
                source_key = sources.get(context)
                if source_key is None:
                    self.omit(
                        "rumpling_reference_context_unavailable",
                        f"{parent.spec.label} state {state.role}: no source "
                        f"for constrained context {context}",
                        facet_label=parent.spec.facet_label,
                        x_Mo=parent.spec.x_Mo,
                        role=state.role,
                    )
                    continue
                for amplitude in amplitudes:
                    self._plan_one_rumpling_reference(
                        parent,
                        state,
                        context=context,
                        source_key=source_key,
                        amplitude=amplitude,
                    )

    def plan_rumpling_energy_references(
        self,
        parent: Any,
        states: list[OrderingState],
    ) -> None:
        cfg = self.rumpling_energy
        if not cfg.get("enabled", False):
            return
        amplitudes = [float(v) for v in cfg.get("amplitudes", [0.0])]
        if any(not 0.0 <= value < 1.0 for value in amplitudes):
            raise ValueError(
                "rumpling reference amplitudes must lie in [0,1); "
                "amplitude 1 is the already-existing unconstrained state"
            )

        dense = dict(cfg.get("dense_dry") or {})
        if dense:
            self._plan_reference_scope(
                parent,
                states,
                dense,
                default_amplitudes=amplitudes,
            )

        environment = dict(cfg.get("environment") or {})
        if environment:
            self._plan_reference_scope(
                parent,
                states,
                environment,
                default_amplitudes=amplitudes,
            )

    def run(self) -> OrderingPlan:
        """Base v3 run, changing only the Stage-E state coverage."""
        parents, parent_issues = build_all_parents(
            self.config,
            surface=self.surface,
            bulk=self.bulk,
            bulk_table=self.inputs.v2_bulk_table,
            ledger=self.ledger,
        )
        for issue in parent_issues:
            self.builder.issue(
                issue.code,
                issue.severity,
                issue.message,
                details={"facet_label": issue.facet_label, "x_Mo": issue.x_Mo},
            )
            if issue.severity != "info":
                self.omissions.append(
                    {
                        "code": issue.code,
                        "message": issue.message,
                        "facet_label": issue.facet_label,
                    }
                )
        parents.extend(self.build_deep_slab_parents())
        parents.sort(key=lambda p: p.root_key)

        upstream_for = self.plan_bulk(parents)
        relax_by_key = self.plan_roots(parents, upstream_for)

        committed_nebs = 0
        for parent in parents:
            parent_relax = relax_by_key.get(parent.root_key)
            if parent_relax is None:
                continue

            enumerations = self.plan_single_swaps(parent, parent_relax)
            self.plan_double_swaps(parent, parent_relax, enumerations)
            self.plan_depth_resolved_swaps(parent, parent_relax)

            if parent.spec.tier in self.probe_tiers:
                states = self.comprehensive_probe_states(parent, enumerations)
                self.plan_volmer_on_states(parent, states)
                self.plan_single_adsorbates(parent, states)
                self.plan_environment(parent, states)
                self.plan_rumpling_energy_references(parent, states)

            committed_nebs += self.plan_migration(parent, parent_relax)

        committed_nebs += self.plan_oxygen_conditioned_migration(
            clean_nebs=committed_nebs
        )
        if committed_nebs > self.config.migration.max_committed_nebs:
            raise CampaignCapExceeded(
                f"REFUSING: {committed_nebs} migration NEBs exceed "
                f"migration.max_committed_nebs="
                f"{self.config.migration.max_committed_nebs}"
            )

        self.plan_descriptors()

        nodes = self.builder.nodes
        caps = enforce_caps(
            nodes,
            n_hypotheses=len(self.hypotheses),
            caps=self.config.caps,
        )
        reuse = classify_reuse(nodes, self.inputs.v2_reference)

        for provenance in self.provenance:
            decision = reuse.decisions.get(provenance.node_id)
            if decision is not None:
                provenance.reused_from_v2 = decision.reused
                provenance.similar_not_identical_to_v2 = (
                    decision.similar_not_identical
                )

        for node in nodes:
            decision = reuse.decisions.get(node.node_id)
            if decision is not None and decision.similar_not_identical:
                self.builder.issue(
                    "v2_similar_not_identical",
                    "warning",
                    f"{node.hypothesis_key}: a v2 node shares this hypothesis key "
                    "but not this node ID; planned as NEW work, not reused",
                    node=node,
                )

        errors = [i for i in self.builder.issues if i.severity == "error"]
        campaign = CampaignPlan(
            nodes=nodes,
            dependencies=self.builder.dependencies,
            issues=self.builder.issues,
        )
        campaign.manifest = {
            "n_errors": len(errors),
            "purpose_counts": dict(
                Counter(p.purpose for p in self.provenance)
            ),
        }

        return OrderingPlan(
            campaign=campaign,
            hypotheses=list(self.hypotheses.values()),
            provenance=self.provenance,
            reuse=reuse,
            caps=caps,
            inputs=self.inputs,
            ledger=self.ledger,
            omissions=self.omissions,
            parents=parents,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rumpling_response_v4.yaml"),
    )
    parser.add_argument(
        "--probe-config",
        type=Path,
        default=Path("configs/rumpling_response_v4_probe.yaml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )
    args = parser.parse_args()

    base = Path.cwd()
    config_path = _resolve(base, args.config)
    if not config_path.is_file():
        raise SystemExit(f"config not found: {config_path}")

    config = load_ordering_config(config_path)
    ledger = InputLedger(
        tuple(config.anti_leakage.forbidden_input_path_fragments)
    )

    try:
        probe_spec = _load_probe_spec(
            args.probe_config,
            ledger=ledger,
            base=base,
        )
        inputs = load_plan_inputs(
            config,
            ledger=ledger,
            base=base,
        )
        plan = RumplingResponsePlanner(
            inputs,
            ledger,
            probe_spec,
        ).run()
        manifest = write_ordering_plan(
            root=args.output,
            plan=plan,
            config_path=config_path,
            force=args.force,
        )
    except (
        CampaignCapExceeded,
        ForbiddenInputError,
        FileNotFoundError,
        OrderingPlanExistsError,
        ValueError,
    ) as exc:
        raise SystemExit(f"rumpling-response v4 planning refused: {exc}") from exc

    counts = manifest["counts"]
    caps = manifest["caps"]

    print("PRESAGE rumpling-response v4 plan")
    print("=================================")
    print(f"nodes:                 {manifest['n_nodes']}")
    print(f"hypotheses:            {manifest['n_hypotheses']}")
    print(
        f"GPU nodes:             {caps['n_gpu_nodes']} / "
        f"{caps['limits']['max_total_gpu_nodes']} cap"
    )
    print(f"reused v2 nodes:       {manifest['reuse']['n_reused_nodes']}")
    print(f"new GPU nodes:         {counts['total_gpu_nodes_new']}")
    print(f"issues:                {manifest['n_issues']}")
    print(f"output root:           {args.output}")
    print()
    print(
        "Planning read no outcomes/results and ran no UMA calculation. "
        "The probe companion YAML is recorded in inputs_read with its SHA256."
    )


if __name__ == "__main__":
    main()
