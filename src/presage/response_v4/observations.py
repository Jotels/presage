"""Matched observations: the only place two structures or energies meet.

Three observation families, each row carrying an explicit status
(`computed`, `unavailable`, `refused`) and a reason:

ordering   clean single-swap / deep-arm state S vs its clean parent P.
           Required: same root; metals at indices 0..N-1 in both; the two
           structures differ in species at EXACTLY the recorded swap indices
           (Ni<->Mo as recorded); identical cell.
context    state X in a context (H*, OH*, H2O*, H*+OH*, O, water) vs the
           SAME state X clean. Required: same root; identical metal species
           index for index; identical in-plane cell. Geometry only -- no
           energy is ever differenced here.
energy     constrained top-metal-z reference (a = 0 or 0.5) vs its own
           unconstrained source. Required: both converged; identical
           executed UMA task AND checkpoint (read from each calculation's
           spec.json, not the plan); identical atoms index for index;
           identical full cell; the reference's recorded source structure
           is the source's produced structure; its recorded top layer is
           our root-tracked top layer; its FixCartesian(z) acts on exactly
           that layer; and every constrained z sits at its imposed height.

A missing or non-converged input is `unavailable`; a failed match is
`refused`. Nothing is imputed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from presage.response_v4.contract import (
    ANCHOR_OH_BOND_A,
    CELL_ATOL_A,
    CONSTRAINED_Z_ATOL_A,
    MAX_ANCHOR_LATERAL_SHIFT_A,
    MO_NUMBER,
    NI_NUMBER,
    SHELL_FACTOR,
)
from presage.response_v4.metrics import (
    anchor_indices,
    context_field_metrics,
    inplane_mic_displacements,
    nearest_metal_distance,
    nonmetal_formula,
    ordering_field_metrics,
    same_cell,
    same_inplane_cell,
    state_metrics,
)
from presage.response_v4.structures import RootLayers, Structure

NAN = float("nan")


class Unavailable(Exception):
    pass


class Refused(Exception):
    pass


@dataclass
class Inputs:
    relax: pd.DataFrame  # usable/unusable relax nodes, indexed by state_key
    materialize: pd.DataFrame  # rumpling-ref materialize nodes by state_key
    structures: dict[str, Structure]
    layers: dict[str, RootLayers]
    layer_errors: dict[str, str]
    hypotheses: pd.DataFrame


def _rec(inputs: Inputs, state_key: str) -> pd.Series:
    if state_key not in inputs.relax.index:
        raise Unavailable(f"{state_key!r} has no planned relaxation in scope")
    return inputs.relax.loc[state_key]


def _usable_structure(inputs: Inputs, state_key: str) -> tuple[pd.Series, Structure]:
    rec = _rec(inputs, state_key)
    if not bool(rec["usable"]):
        raise Unavailable(f"{state_key!r}: {rec['status_reason']}")
    s = inputs.structures.get(str(rec["node_id"]))
    if s is None:
        raise Unavailable(f"{state_key!r}: relaxed structure not on disk")
    return rec, s


def _layers(inputs: Inputs, root_key: str) -> RootLayers:
    layers = inputs.layers.get(root_key)
    if layers is None:
        raise Unavailable(
            f"root layers of {root_key!r} unresolved: "
            f"{inputs.layer_errors.get(root_key, 'root not usable')}"
        )
    return layers


def _check_prefix(s: Structure, layers: RootLayers, label: str) -> None:
    if not s.metals_are_prefix(layers.n_metals):
        raise Refused(
            f"{label}: metal indexing differs from the root slab "
            f"({layers.n_metals} metals expected at indices 0..N-1)"
        )


# --- state metrics --------------------------------------------------------------


def compute_state_metrics(inputs: Inputs) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for state_key, rec in inputs.relax.iterrows():
        base = {
            "state_key": state_key,
            "node_id": rec["node_id"],
            "root_key": rec["root_key"],
            "state_id": rec["state_id"],
            "context_id": rec["context_id"],
            "amplitude": rec["amplitude"],
        }
        try:
            _, s = _usable_structure(inputs, str(state_key))
            layers = _layers(inputs, str(rec["root_key"]))
            _check_prefix(s, layers, str(state_key))
            m: dict[str, Any] = dict(
                state_metrics(
                    s.positions, s.numbers, layers.layers_top_down, max_depth=3
                )
            )
            m["nonmetal_formula"] = nonmetal_formula(s.numbers)
            m["n_top"] = float(len(layers.top))
            rows.append({**base, "status": "computed", "reason": "", **m})
        except (Unavailable, Refused) as exc:
            status = "refused" if isinstance(exc, Refused) else "unavailable"
            rows.append({**base, "status": status, "reason": str(exc)})
    return pd.DataFrame(rows)


# --- ordering contrasts ----------------------------------------------------------


def _swap_indices(inputs: Inputs, state_key: str) -> tuple[int, int]:
    hyp = inputs.hypotheses
    if state_key not in hyp.index:
        raise Unavailable(f"{state_key!r} has no hypothesis record")
    raw = hyp.loc[state_key, "structural_json"]
    if not isinstance(raw, str):
        raise Unavailable(f"{state_key!r} records no swap indices")
    payload = json.loads(raw)
    return int(payload["ni_index"]), int(payload["mo_index"])


def ordering_observation(
    inputs: Inputs, state_key: str, shell_radius: dict[str, float]
) -> dict[str, Any]:
    rec = _rec(inputs, state_key)
    root = str(rec["root_key"])
    layers = _layers(inputs, root)
    _, s = _usable_structure(inputs, state_key)
    prec, p = _usable_structure(inputs, root)
    _check_prefix(s, layers, state_key)
    _check_prefix(p, layers, root)
    ni, mo = _swap_indices(inputs, state_key)
    n = layers.n_metals
    diff = sorted(int(i) for i in np.where(s.numbers[:n] != p.numbers[:n])[0])
    if diff != sorted({ni, mo}):
        raise Refused(
            f"{state_key}: species differ from the parent at {diff}, recorded swap "
            f"is ni={ni}, mo={mo}"
        )
    if not (
        p.numbers[ni] == NI_NUMBER
        and p.numbers[mo] == MO_NUMBER
        and s.numbers[ni] == MO_NUMBER
        and s.numbers[mo] == NI_NUMBER
    ):
        raise Refused(f"{state_key}: recorded Ni/Mo exchange not realized")
    if not same_cell(s.cell, p.cell, CELL_ATOL_A):
        raise Refused(f"{state_key}: cell differs from the parent's")
    ms = state_metrics(s.positions, s.numbers, layers.layers_top_down)
    mp = state_metrics(p.positions, p.numbers, layers.layers_top_down)
    field = ordering_field_metrics(
        pos_state=s.positions,
        pos_parent=p.positions,
        cell=p.cell,
        layers_top_down=layers.layers_top_down,
        swapped=[ni, mo],
        shell_radius=shell_radius[root],
    )
    out: dict[str, Any] = {
        "dsigma_top": ms["sigma_top"] - mp["sigma_top"],
        "dptp_top": ms["ptp_top"] - mp["ptp_top"],
        "dprot_top": ms["prot_top"] - mp["prot_top"],
        "dd12": ms["d12"] - mp["d12"],
        "dsigma_L1": ms["sigma_L1"] - mp["sigma_L1"],
        "sigma_top_state": ms["sigma_top"],
        "sigma_top_parent": mp["sigma_top"],
        "swap_ni_index": ni,
        "swap_mo_index": mo,
        "swap_ni_depth": _depth_of(layers, ni),
        "swap_mo_depth": _depth_of(layers, mo),
        "parent_node_id": prec["node_id"],
        **field,
    }
    return out


def _depth_of(layers: RootLayers, index: int) -> int:
    for d, layer in enumerate(layers.layers_top_down):
        if index in layer:
            return d
    return -1


# --- context responses ---------------------------------------------------------


def _anchor(s: Structure, n_metals: int, context: str) -> np.ndarray | None:
    extra = np.arange(n_metals, len(s.numbers))
    if context == "single_H":
        hs = [i for i in extra if s.numbers[i] == 1]
        return s.positions[hs[0]] if len(hs) == 1 else None
    if context == "single_OH":
        os_ = [i for i in extra if s.numbers[i] == 8]
        return s.positions[os_[0]] if len(os_) == 1 else None
    return None


def context_observation(
    inputs: Inputs, state_key: str, shell_radius: dict[str, float]
) -> dict[str, Any]:
    rec = _rec(inputs, state_key)
    root = str(rec["root_key"])
    clean_key = str(rec["ordering_key"])
    layers = _layers(inputs, root)
    _, s = _usable_structure(inputs, state_key)
    crec, c = _usable_structure(inputs, clean_key)
    _check_prefix(s, layers, state_key)
    _check_prefix(c, layers, clean_key)
    n = layers.n_metals
    if not np.array_equal(s.numbers[:n], c.numbers[:n]):
        raise Refused(f"{state_key}: metal species differ from its clean state")
    if not same_inplane_cell(s.cell, c.cell, CELL_ATOL_A):
        raise Refused(f"{state_key}: in-plane cell differs from its clean state")
    ms = state_metrics(s.positions, s.numbers, layers.layers_top_down)
    mc = state_metrics(c.positions, c.numbers, layers.layers_top_down)
    context = str(rec["context"])
    anchor = _anchor(s, n, context)
    field = context_field_metrics(
        pos_ctx=s.positions,
        pos_clean=c.positions,
        cell=c.cell,
        top=layers.top,
        anchor_xy=None if anchor is None else anchor[:2],
        shell_radius=shell_radius[root],
    )
    if context in ("single_H", "single_OH") and anchor is None:
        field["local_lift"] = NAN
    return {
        "dsigma_top": ms["sigma_top"] - mc["sigma_top"],
        "dptp_top": ms["ptp_top"] - mc["ptp_top"],
        "dprot_top": ms["prot_top"] - mc["prot_top"],
        "dsigma_L1": ms["sigma_L1"] - mc["sigma_L1"],
        "sigma_top_ctx": ms["sigma_top"],
        "sigma_top_clean": mc["sigma_top"],
        "nonmetal_formula": nonmetal_formula(s.numbers),
        "clean_node_id": crec["node_id"],
        **field,
    }


def site_signature(inputs: Inputs, rec: pd.Series) -> str:
    """Adsorption-site identity used to match ordered vs parent contexts."""
    context = str(rec["context"])
    if context in ("single_H", "single_OH"):
        return f"{context}@{rec['site_class']}:r{int(rec['site_representative'])}"
    if context in (
        "volmer_initial",
        "volmer_final",
        "water_volmer_initial",
        "water_volmer_final",
    ):
        pair = int(rec["pair_index"] or 0)
        group = f"{rec['ordering_key']}/volmer_pair" + (f"#pair{pair}" if pair else "")
        hyp = inputs.hypotheses
        if group not in hyp.index or not isinstance(
            hyp.loc[group, "structural_json"], str
        ):
            return "volmer_sites:unrecorded"
        p = json.loads(hyp.loc[group, "structural_json"])
        return (
            f"water={p.get('volmer_water_site')}:"
            f"{p.get('volmer_water_site_representative_index')}|"
            f"h={p.get('volmer_h_site')}:{p.get('volmer_h_site_representative_index')}"
        )
    return ""


# --- constrained-rumpling energies ---------------------------------------------


def energy_observation(inputs: Inputs, state_key: str) -> dict[str, Any]:
    rec = _rec(inputs, state_key)
    root = str(rec["root_key"])
    amplitude = float(rec["amplitude"])
    source_key = str(rec["source_state_key"])
    layers = _layers(inputs, root)
    rrec, r = _usable_structure(inputs, state_key)
    srec, s = _usable_structure(inputs, source_key)

    task_r, task_s = rrec["exec_task"], srec["exec_task"]
    ck_r, ck_s = rrec["exec_checkpoint"], srec["exec_checkpoint"]
    if not isinstance(task_r, str) or not isinstance(task_s, str):
        raise Unavailable("executed UMA task not recorded for both calculations")
    if task_r != task_s:
        raise Refused(f"cross-task energy difference refused: {task_r} vs {task_s}")
    if task_r != rrec["plan_task"] or task_s != srec["plan_task"]:
        raise Refused("executed task differs from the frozen plan task")
    if ck_r != ck_s:
        raise Refused(f"checkpoints differ: {ck_r} vs {ck_s}")
    if not np.array_equal(r.numbers, s.numbers):
        raise Refused("reference and source differ in atoms (composition/order)")
    if not same_cell(r.cell, s.cell, CELL_ATOL_A):
        raise Refused("reference and source cells differ")
    _check_prefix(s, layers, source_key)

    if state_key not in inputs.materialize.index:
        raise Unavailable("reference materialization not in scope")
    mrec = inputs.materialize.loc[state_key]
    if not bool(mrec["usable"]):
        raise Unavailable(f"reference materialization: {mrec['status_reason']}")
    diag = json.loads(mrec["diagnostics_json"] or "{}")
    top = list(layers.top)
    if diag.get("relaxed_parent_structure_id") != s.structure_id:
        raise Refused("reference was not built from this source's relaxed structure")
    if [int(i) for i in diag.get("top_layer_indices", [])] != top:
        raise Refused(
            "recorded constrained layer differs from the root-tracked top layer"
        )
    if abs(float(diag.get("rumpling_amplitude", -1.0)) - amplitude) > 1e-12:
        raise Refused("recorded amplitude differs from the key's amplitude")
    if sorted(r.fixcart_indices) != sorted(top) or r.fixcart_mask != (
        False,
        False,
        True,
    ):
        raise Refused("FixCartesian(z) does not act on exactly the top layer")

    z_src = s.positions[top, 2]
    imposed = z_src.mean() + amplitude * (z_src - z_src.mean())
    dev = float(np.max(np.abs(r.positions[top, 2] - imposed)))
    if dev > CONSTRAINED_Z_ATOL_A:
        raise Refused(f"constrained z drifted {dev:.2e} A from the imposed heights")

    anchors = anchor_indices(s.numbers, s.positions, ANCHOR_OH_BOND_A)
    shift = (
        float(
            np.max(
                inplane_mic_displacements(
                    s.cell, r.positions[anchors], s.positions[anchors]
                )
            )
        )
        if anchors
        else 0.0
    )
    if shift > MAX_ANCHOR_LATERAL_SHIFT_A:
        raise Refused(
            "non-metal configuration changed during the constrained relaxation: "
            f"an anchor atom moved {shift:.2f} A laterally "
            f"(> {MAX_ANCHOR_LATERAL_SHIFT_A} A)"
        )
    metals = np.arange(layers.n_metals)
    metal_shift = float(
        np.max(np.linalg.norm(r.positions[metals] - s.positions[metals], axis=1))
    )

    e_r, e_s = float(rrec["energy_eV"]), float(srec["energy_eV"])
    sigma_src = float(np.std(z_src))
    f = e_r - e_s
    return {
        "f_eV": f,
        "f_per_top_atom_eV": f / len(top),
        "E_ref_eV": e_r,
        "E_source_eV": e_s,
        "sigma_source_A": sigma_src,
        "sigma_realized_A": float(np.std(r.positions[top, 2])),
        "sigma_imposed_recorded_A": float(
            diag.get("imposed_top_layer_rumpling_std_A", NAN)
        ),
        "sigma_source_recorded_A": float(
            diag.get("source_top_layer_rumpling_std_A", NAN)
        ),
        "max_constrained_z_deviation_A": dev,
        "n_anchor_atoms": len(anchors),
        "max_anchor_lateral_shift_A": shift,
        "max_metal_displacement_A": metal_shift,
        "n_top": len(top),
        "task": task_r,
        "checkpoint": ck_r,
        "source_node_id": srec["node_id"],
        "negative_f": bool(f < 0),
    }


# --- drivers -------------------------------------------------------------------


def _attempt(fn: Any, *args: Any) -> tuple[str, str, dict[str, Any]]:
    try:
        return "computed", "", fn(*args)
    except Refused as exc:
        return "refused", str(exc), {}
    except Unavailable as exc:
        return "unavailable", str(exc), {}


def shell_radii(inputs: Inputs) -> dict[str, float]:
    out: dict[str, float] = {}
    for root in inputs.layers:
        try:
            _, p = _usable_structure(inputs, root)
        except Unavailable:
            continue
        out[root] = SHELL_FACTOR * nearest_metal_distance(
            p.positions, p.numbers, p.cell
        )
    return out


def build_observations(inputs: Inputs) -> dict[str, pd.DataFrame]:
    radii = shell_radii(inputs)
    order_rows: list[dict[str, Any]] = []
    ctx_rows: list[dict[str, Any]] = []
    energy_rows: list[dict[str, Any]] = []
    meta_cols = [
        "node_id",
        "root_key",
        "tier",
        "facet_label",
        "x_Mo",
        "layout",
        "ordering",
        "ordering_key",
        "state_id",
        "swap_class",
        "representative",
        "depth_shallow",
        "depth_deep",
        "depth_direction",
        "context",
        "context_id",
        "pair_index",
        "packing_index",
        "site_class",
        "site_representative",
        "amplitude",
        "source_state_key",
    ]
    for state_key, rec in inputs.relax.iterrows():
        key = str(state_key)
        meta = {"state_key": key, **{c: rec[c] for c in meta_cols}}
        amplitude = float(rec["amplitude"])
        if amplitude < 1.0:
            status, reason, vals = _attempt(energy_observation, inputs, key)
            energy_rows.append({**meta, "status": status, "reason": reason, **vals})
            continue
        if rec["context"] == "clean":
            if rec["ordering"] in ("swap", "depthswap"):
                if rec["root_key"] not in radii:
                    status, reason, vals = (
                        "unavailable",
                        "parent/root layers unusable",
                        {},
                    )
                else:
                    status, reason, vals = _attempt(
                        ordering_observation, inputs, key, radii
                    )
                order_rows.append({**meta, "status": status, "reason": reason, **vals})
            continue
        if rec["root_key"] not in radii:
            status, reason, vals = ("unavailable", "parent/root layers unusable", {})
        else:
            status, reason, vals = _attempt(context_observation, inputs, key, radii)
        ctx_rows.append(
            {
                **meta,
                "site_signature": site_signature(inputs, rec),
                "status": status,
                "reason": reason,
                **vals,
            }
        )
    return {
        "ordering": pd.DataFrame(order_rows),
        "context": pd.DataFrame(ctx_rows),
        "energy": pd.DataFrame(energy_rows),
        "shell_radius": pd.DataFrame(
            sorted(radii.items()), columns=["root_key", "shell_radius_A"]
        ),
    }
