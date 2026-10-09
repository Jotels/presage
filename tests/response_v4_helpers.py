"""Synthetic v4 runtime for the response-descriptor library tests.

Builds a miniature but schema-faithful plan + results tree: 2x2x5 fcc(111)
slabs (4 metals per layer, bottom two layers fixed) labelled as fcc(111) and
bcc(110) roots at x_Mo = 0.5, layouts 0 and 1. Each root carries a clean
parent, class E/H single swaps, isolated OH* on parent/E/H, and clean
constrained-rumpling references (a = 0, 0.5) for the parent. Every
structure is a real PortableStructure with its canonical structure_id.

`mutate` hooks let a test break exactly one matching condition.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms, FixCartesian

from presage.ingest.hashing import sha256_file
from presage.structures.model import portable_from_ase

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "rumpling_response_v4.yaml"
SURFACE = REPO / "configs" / "surface_ensemble_v2.yaml"

FIXED = list(range(8))
TOP = [16, 17, 18, 19]
SECOND = [12, 13, 14, 15]
DEEPER = [8, 9, 10, 11]
MO_SITES = (9, 13, 17)

E_SOURCE = -100.0
F0 = 0.64
F05 = 0.16
F0_OH = 0.4


def _nid(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def pristine_slab() -> Atoms:
    atoms = fcc111("Ni", size=(2, 2, 5), a=3.52, vacuum=10.0)
    order = np.argsort(atoms.positions[:, 2], kind="stable")
    atoms = atoms[order]
    symbols = atoms.get_chemical_symbols()
    for i in MO_SITES:
        symbols[i] = "Mo"
    atoms.set_chemical_symbols(symbols)
    atoms.set_pbc([True, True, False])
    atoms.set_constraint(FixAtoms(indices=FIXED))
    return atoms


def relaxed(atoms: Atoms, seed: float) -> Atoms:
    out = atoms.copy()
    pos = out.get_positions()
    for i in range(8, 20):
        pos[i, 2] += 0.05 * np.sin(seed + 1.7 * i)
        pos[i, 0] += 0.01 * np.cos(seed + i)
    out.set_positions(pos)
    return out


def swapped(atoms: Atoms, ni: int, mo: int) -> Atoms:
    out = atoms.copy()
    symbols = out.get_chemical_symbols()
    assert symbols[ni] == "Ni" and symbols[mo] == "Mo"
    symbols[ni], symbols[mo] = "Mo", "Ni"
    out.set_chemical_symbols(symbols)
    return out


def with_oh(atoms: Atoms) -> Atoms:
    out = atoms.copy()
    top = out.positions[TOP]
    o = top[0] + np.array([0.0, 0.0, 1.9])
    h = o + np.array([0.0, 0.0, 0.97])
    out += Atoms("OH", positions=[o, h])
    out.set_constraint(FixAtoms(indices=FIXED))
    return out


def constrained(source: Atoms, amplitude: float) -> Atoms:
    out = source.copy()
    z = out.positions[TOP, 2].copy()
    out.positions[TOP, 2] = z.mean() + amplitude * (z - z.mean())
    out.set_constraint(
        [FixAtoms(indices=FIXED), FixCartesian(TOP, mask=(False, False, True))]
    )
    return out


@dataclass
class Fixture:
    runtime: Path
    roots: list[str]
    node_ids: dict[str, str] = field(default_factory=dict)


@dataclass
class _Node:
    key: str
    kind: str
    workflow: str
    family: str
    task: str | None
    atoms: Atoms | None
    state: str = "success"
    converged: bool | None = True
    energy: float | None = None
    recipe: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None
    exec_task: str | None = None
    exec_checkpoint: str = "uma-s-1p2p1"


Mutator = Callable[[str, _Node], None]


def build_runtime(
    tmp: Path,
    *,
    facets: tuple[str, ...] = ("fcc(111)", "bcc(110)"),
    layouts: tuple[int, ...] = (0, 1),
    mutate: Mutator | None = None,
) -> Fixture:
    runtime = tmp / "runtime_v4"
    plan = runtime / "plan"
    results = runtime / "results" / "nodes"
    plan.mkdir(parents=True)
    results.mkdir(parents=True)
    nodes: list[_Node] = []
    hyps: list[dict[str, Any]] = []
    roots: list[str] = []
    base = pristine_slab()

    for facet in facets:
        lattice = facet.split("(")[0]
        for layout in layouts:
            root = f"surface/root/{facet}/x0.5000/rep{layout}/bulk_like"
            roots.append(root)
            meta = {
                "tier": "core",
                "facet_label": facet,
                "lattice": lattice,
                "x_Mo": 0.5,
                "layout": layout,
            }
            hyps.append(
                {
                    "hypothesis_key": root,
                    "family": "clean_slab",
                    "purpose": "parent_surface",
                    "parent_key": None,
                    "structural_json": None,
                    **meta,
                }
            )
            seed = 0.3 * layout + (1.0 if lattice == "bcc" else 0.0)
            parent = relaxed(base, seed)
            nodes.append(
                _Node(
                    f"{root}/materialize",
                    "surface_root_materialize",
                    "materialize",
                    "clean_slab",
                    None,
                    base,
                    converged=None,
                    recipe={"kind": "root", "size": [2, 2, 5]},
                )
            )
            nodes.append(
                _Node(
                    f"{root}/relax",
                    "surface_root_relax",
                    "relaxation",
                    "clean_slab",
                    "oc25",
                    parent,
                    energy=E_SOURCE,
                )
            )
            states = {"parent": (root, parent)}
            for cls, (ni, mo), shift in (("E", (12, 9), 0.11), ("H", (14, 13), 0.23)):
                key = f"{root}/swap:{cls}"
                atoms = relaxed(swapped(base, ni, mo), seed + shift)
                hyps.append(
                    {
                        "hypothesis_key": key,
                        "family": "ordering_swap",
                        "purpose": "single_swap_landscape",
                        "parent_key": root,
                        "swap_class": cls,
                        "representative_index": 0,
                        "structural_json": json.dumps({"ni_index": ni, "mo_index": mo}),
                        **meta,
                    }
                )
                nodes.append(
                    _Node(
                        f"{key}/relax",
                        "surface_derived_relax",
                        "relaxation",
                        "ordering_swap",
                        "oc25",
                        atoms,
                        energy=E_SOURCE + 0.1,
                    )
                )
                states[f"{cls}#r0"] = (key, atoms)
            for sid, (skey, satoms) in states.items():
                oh = relaxed(with_oh(satoms), seed + 0.5)
                oh.positions[:20, 0:2] = satoms.positions[:20, 0:2]
                oh_key = f"{skey}/single_ads:OH@ontop_Ni:r0"
                nodes.append(
                    _Node(
                        f"{oh_key}/relax",
                        "interface_relax",
                        "relaxation",
                        "adsorbate_state",
                        "oc25",
                        oh,
                        energy=E_SOURCE - 5.0,
                    )
                )
                if sid != "parent":
                    continue
                ref = constrained(oh, 0.0)
                diag = {
                    "relaxed_parent_structure_id": portable_from_ase(oh).structure_id,
                    "top_layer_indices": TOP,
                    "rumpling_amplitude": 0.0,
                }
                nodes.append(
                    _Node(
                        f"{oh_key}/rumpling_ref:a0/materialize",
                        "interface_materialize",
                        "materialize",
                        "rumpling_energy_reference",
                        None,
                        ref,
                        converged=None,
                        diagnostics=diag,
                        recipe={"kind": "rumpling_amplitude_reference"},
                    )
                )
                nodes.append(
                    _Node(
                        f"{oh_key}/rumpling_ref:a0/relax",
                        "interface_relax",
                        "relaxation",
                        "rumpling_energy_reference",
                        "oc25",
                        ref,
                        energy=E_SOURCE - 5.0 + F0_OH,
                    )
                )
            for amp, f, tag in ((0.0, F0, "a0"), (0.5, F05, "a0p5")):
                key = f"{root}/rumpling_ref:{tag}"
                ref = constrained(parent, amp)
                psid = portable_from_ase(parent).structure_id
                diag = {
                    "relaxed_parent_structure_id": psid,
                    "top_layer_indices": TOP,
                    "rumpling_amplitude": amp,
                    "source_top_layer_rumpling_std_A": float(
                        np.std(parent.positions[TOP, 2])
                    ),
                    "imposed_top_layer_rumpling_std_A": float(
                        np.std(ref.positions[TOP, 2])
                    ),
                }
                nodes.append(
                    _Node(
                        f"{key}/materialize",
                        "surface_derived_materialize",
                        "materialize",
                        "rumpling_energy_reference",
                        None,
                        ref,
                        converged=None,
                        diagnostics=diag,
                        recipe={"kind": "rumpling_amplitude_reference"},
                    )
                )
                nodes.append(
                    _Node(
                        f"{key}/relax",
                        "surface_derived_relax",
                        "relaxation",
                        "rumpling_energy_reference",
                        "oc25",
                        ref,
                        energy=E_SOURCE + f,
                    )
                )
    if mutate is not None:
        for node in nodes:
            mutate(node.key, node)
    fixture = Fixture(runtime=runtime, roots=roots)
    _write(plan, results, nodes, hyps, fixture)
    return fixture


def _write(
    plan: Path,
    results: Path,
    nodes: list[_Node],
    hyps: list[dict[str, Any]],
    fixture: Fixture,
) -> None:
    rows = []
    for node in nodes:
        nid = _nid(node.key)
        fixture.node_ids[node.key] = nid
        rows.append(
            {
                "node_id": nid,
                "hypothesis_key": node.key,
                "stage": "X",
                "node_kind": node.kind,
                "workflow_kind": node.workflow,
                "task_name": node.task,
                "checkpoint": "uma-s-1p2p1" if node.task else None,
                "family": node.family,
                "subtype": None,
                "facet_label": None,
                "nominal_x_Mo": 0.5,
                "materialization_recipe_json": json.dumps(node.recipe)
                if node.recipe
                else None,
                "upstream_node_ids": "[]",
            }
        )
        ndir = results / nid
        (ndir / "structures").mkdir(parents=True)
        produced: list[str] = []
        calc_id = None
        if node.atoms is not None and node.state == "success":
            ps = portable_from_ase(node.atoms)
            (ndir / "structures" / f"{ps.structure_id}.json").write_text(
                ps.model_dump_json()
            )
            produced = [ps.structure_id]
        if node.workflow == "relaxation" and node.state == "success":
            calc_id = _nid("calc:" + node.key)
            cdir = ndir / "calculation" / calc_id
            cdir.mkdir(parents=True)
            (cdir / "spec.json").write_text(
                json.dumps(
                    {
                        "task_name": node.exec_task or node.task,
                        "checkpoint": node.exec_checkpoint,
                        "calculation_mode": "relax_positions",
                        "fmax_eV_per_A": 0.05,
                        "structure_id": "x",
                    }
                )
            )
        (ndir / "node_result.json").write_text(
            json.dumps(
                {
                    "node_id": nid,
                    "hypothesis_key": node.key,
                    "state": node.state,
                    "failure_class": "none" if node.state == "success" else node.state,
                    "failure_reason": None,
                    "converged": node.converged,
                    "energy_eV": node.energy,
                    "max_force_eV_per_A": 0.01,
                    "optimizer_steps": 10,
                    "produced_structure_ids": produced,
                    "resolved_calculation_id": calc_id,
                    "diagnostics_json": json.dumps(node.diagnostics)
                    if node.diagnostics
                    else None,
                }
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_parquet(plan / "workflow_nodes.parquet", index=False)
    hyp = pd.DataFrame(hyps)
    for col in ("swap_class", "representative_index", "structural_json", "parent_key"):
        if col not in hyp.columns:
            hyp[col] = None
    hyp.to_csv(plan / "hypotheses.csv", index=False)
    manifest = {
        "config_path": str(CONFIG),
        "config_sha256": sha256_file(CONFIG),
        "inherited_config_sha256": {"surface_ensemble_config": sha256_file(SURFACE)},
        "output_sha256": {
            "workflow_nodes.parquet": sha256_file(plan / "workflow_nodes.parquet"),
            "hypotheses.csv": sha256_file(plan / "hypotheses.csv"),
        },
    }
    (plan / "campaign_manifest.json").write_text(json.dumps(manifest))
