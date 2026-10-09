"""Pure geometry for the v4 response library (numpy only, no I/O).

Conventions
-----------
* Rumpling of a layer = POPULATION standard deviation of Cartesian z over
  the layer's root-tracked metal indices (identical to the v3 contract's
  `v3_top_layer_rumpling_std_A`).
* Corrugation field between two index-matched structures X, Y on layer L:
  dz~_i = (z_i(X) - <z>_L(X)) - (z_i(Y) - <z>_L(Y)). Removing each layer's
  own mean height isolates the change of corrugation from a rigid shift.
* In-plane distances are minimum-image distances in the (a, b) plane of the
  slab cell, searched over the 3x3 neighbouring images (exact for oblique
  2D cells such as hexagonal fcc(111)).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from presage.response_v4.contract import (
    FIELD_EPS_A,
    METAL_NUMBERS,
    MIN_RATIO_DENOMINATOR_A,
    MO_NUMBER,
    NI_NUMBER,
)

NAN = float("nan")


def layer_z(positions: np.ndarray, layer: Sequence[int]) -> np.ndarray:
    return np.asarray(positions[list(layer), 2], dtype=float)


def rumpling(z: np.ndarray) -> tuple[float, float]:
    if len(z) == 0:
        return NAN, NAN
    return float(np.std(z)), float(np.max(z) - np.min(z))


def species_heights(z: np.ndarray, numbers: np.ndarray) -> dict[str, float]:
    """Species-resolved heights of one layer about the layer mean plane."""
    mean = float(np.mean(z)) if len(z) else NAN
    out: dict[str, float] = {
        "n_Ni": float(np.sum(numbers == NI_NUMBER)),
        "n_Mo": float(np.sum(numbers == MO_NUMBER)),
    }
    for label, number in (("Ni", NI_NUMBER), ("Mo", MO_NUMBER)):
        sel = z[numbers == number]
        if len(sel):
            dev = sel - mean
            out[f"offset_{label}"] = float(np.mean(dev))
            out[f"rms_{label}"] = float(np.sqrt(np.mean(dev**2)))
        else:
            out[f"offset_{label}"] = NAN
            out[f"rms_{label}"] = NAN
    out["prot"] = (
        out["offset_Mo"] - out["offset_Ni"]
        if np.isfinite(out["offset_Mo"]) and np.isfinite(out["offset_Ni"])
        else NAN
    )
    return out


def state_metrics(
    positions: np.ndarray,
    numbers: np.ndarray,
    layers_top_down: Sequence[Sequence[int]],
    *,
    max_depth: int = 3,
) -> dict[str, float]:
    """Per-structure layer metrics (top layer is depth 0)."""
    out: dict[str, float] = {}
    means: list[float] = []
    for depth, layer in enumerate(layers_top_down[:max_depth]):
        z = layer_z(positions, layer)
        std, ptp = rumpling(z)
        out[f"sigma_L{depth}"] = std
        out[f"ptp_L{depth}"] = ptp
        means.append(float(np.mean(z)))
        out[f"meanz_L{depth}"] = means[-1]
    top = list(layers_top_down[0])
    sp = species_heights(layer_z(positions, top), numbers[top])
    out["sigma_top"] = out["sigma_L0"]
    out["ptp_top"] = out["ptp_L0"]
    out["prot_top"] = sp["prot"]
    out["n_top_Ni"] = sp["n_Ni"]
    out["n_top_Mo"] = sp["n_Mo"]
    out["rms_top_Ni"] = sp["rms_Ni"]
    out["rms_top_Mo"] = sp["rms_Mo"]
    out["d12"] = means[0] - means[1] if len(means) > 1 else NAN
    out["d23"] = means[1] - means[2] if len(means) > 2 else NAN
    return out


def corrugation_field(
    pos_x: np.ndarray, pos_y: np.ndarray, layer: Sequence[int]
) -> np.ndarray:
    idx = list(layer)
    zx = pos_x[idx, 2]
    zy = pos_y[idx, 2]
    return np.asarray((zx - zx.mean()) - (zy - zy.mean()), dtype=float)


def inplane_mic_distances(
    cell: np.ndarray, points: np.ndarray, origin: np.ndarray
) -> np.ndarray:
    """Minimum-image in-plane distance from `origin` (xy) to each point (xy)."""
    a = np.asarray(cell[0, :2], dtype=float)
    b = np.asarray(cell[1, :2], dtype=float)
    basis = np.vstack([a, b])  # rows a, b
    inv = np.linalg.inv(basis.T)
    d = np.asarray(points, dtype=float)[:, :2] - np.asarray(origin, dtype=float)[:2]
    frac = d @ inv.T
    frac -= np.round(frac)
    best = np.full(len(d), np.inf)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            shifted = (frac + np.array([i, j])) @ basis
            best = np.minimum(best, np.linalg.norm(shifted, axis=1))
    return best


def inplane_mic_displacements(
    cell: np.ndarray, pos_a: np.ndarray, pos_b: np.ndarray
) -> np.ndarray:
    """Per-atom minimum-image in-plane displacement |xy_a - xy_b|."""
    a = np.asarray(cell[0, :2], dtype=float)
    b = np.asarray(cell[1, :2], dtype=float)
    basis = np.vstack([a, b])
    inv = np.linalg.inv(basis.T)
    d = np.asarray(pos_a, dtype=float)[:, :2] - np.asarray(pos_b, dtype=float)[:, :2]
    frac = d @ inv.T
    frac -= np.round(frac)
    best = np.full(len(d), np.inf)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            shifted = (frac + np.array([i, j])) @ basis
            best = np.minimum(best, np.linalg.norm(shifted, axis=1))
    return best


def anchor_indices(
    numbers: np.ndarray, positions: np.ndarray, oh_bond: float
) -> list[int]:
    """Non-metal anchors: every O, and every H not bonded (< oh_bond) to an O."""
    nonmetal = np.where(~np.isin(numbers, METAL_NUMBERS))[0]
    oxygens = [int(i) for i in nonmetal if numbers[i] == 8]
    anchors = list(oxygens)
    for i in nonmetal:
        if numbers[i] != 1:
            continue
        if (
            oxygens
            and float(np.min(np.linalg.norm(positions[oxygens] - positions[i], axis=1)))
            <= oh_bond
        ):
            continue
        anchors.append(int(i))
    return sorted(anchors)


def inplane_mic_centroid(cell: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Centroid of a few xy points, unwrapped about the first point."""
    pts = np.asarray(points, dtype=float)[:, :2]
    a = np.asarray(cell[0, :2], dtype=float)
    b = np.asarray(cell[1, :2], dtype=float)
    basis = np.vstack([a, b])
    inv = np.linalg.inv(basis.T)
    ref = pts[0]
    frac = (pts - ref) @ inv.T
    frac -= np.round(frac)
    unwrapped = ref + frac @ basis
    return np.asarray(unwrapped.mean(axis=0), dtype=float)


def nearest_metal_distance(
    positions: np.ndarray, numbers: np.ndarray, cell: np.ndarray
) -> float:
    """Nearest metal-metal distance with in-plane periodic images (pbc x, y)."""
    metals = np.where(np.isin(numbers, METAL_NUMBERS))[0]
    pos = positions[metals]
    a = cell[0]
    b = cell[1]
    best = np.inf
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            shift = i * a + j * b
            diff = pos[:, None, :] - (pos[None, :, :] + shift)
            dist = np.linalg.norm(diff, axis=2)
            if i == 0 and j == 0:
                np.fill_diagonal(dist, np.inf)
            best = min(best, float(dist.min()))
    return best


def _rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(v**2))) if len(v) else NAN


def ordering_field_metrics(
    *,
    pos_state: np.ndarray,
    pos_parent: np.ndarray,
    cell: np.ndarray,
    layers_top_down: Sequence[Sequence[int]],
    swapped: Sequence[int],
    shell_radius: float,
) -> dict[str, float]:
    """Displacement-field summaries of an ordering state vs its parent."""
    swapped_set = set(int(i) for i in swapped)
    out: dict[str, float] = {}
    locus = inplane_mic_centroid(cell, pos_parent[sorted(swapped_set)])
    rms_by_depth: dict[int, float] = {}
    for depth in range(min(3, len(layers_top_down))):
        layer = list(layers_top_down[depth])
        field = corrugation_field(pos_state, pos_parent, layer)
        keep = np.array([i not in swapped_set for i in layer])
        rms_by_depth[depth] = _rms(field[keep])
        out[f"field_rms_L{depth}"] = rms_by_depth[depth]
        if depth == 0:
            top = np.asarray(layer)
            self_sites = ~keep
            out["self_lift_top"] = (
                float(np.mean(field[self_sites])) if self_sites.any() else NAN
            )
            f = field[keep]
            r = inplane_mic_distances(cell, pos_parent[top[keep]], locus)
            total = float(np.sum(np.abs(f)))
            sq = float(np.sum(f**2))
            if total < FIELD_EPS_A:
                out["response_radius_top"] = NAN
                out["local_fraction_top"] = NAN
            else:
                out["response_radius_top"] = float(np.sum(np.abs(f) * r) / total)
                out["local_fraction_top"] = (
                    float(np.sum(f[r <= shell_radius] ** 2) / sq) if sq > 0 else NAN
                )
            out["n_field_top"] = float(keep.sum())
            out["n_shell_top"] = float(np.sum(r <= shell_radius))
    out["field_rms_top"] = rms_by_depth.get(0, NAN)
    top_rms = rms_by_depth.get(0, NAN)
    l1_rms = rms_by_depth.get(1, NAN)
    out["transmission_up"] = (
        top_rms / l1_rms
        if np.isfinite(l1_rms) and l1_rms >= MIN_RATIO_DENOMINATOR_A
        else NAN
    )
    out["transmission_down"] = (
        l1_rms / top_rms
        if np.isfinite(top_rms) and top_rms >= MIN_RATIO_DENOMINATOR_A
        else NAN
    )
    return out


def context_field_metrics(
    *,
    pos_ctx: np.ndarray,
    pos_clean: np.ndarray,
    cell: np.ndarray,
    top: Sequence[int],
    anchor_xy: np.ndarray | None,
    shell_radius: float,
) -> dict[str, float]:
    field = corrugation_field(pos_ctx, pos_clean, top)
    out: dict[str, Any] = {"field_rms_top": _rms(field)}
    if anchor_xy is None:
        out["local_lift"] = NAN
        out["n_shell"] = NAN
    else:
        r = inplane_mic_distances(cell, pos_clean[list(top)], anchor_xy)
        sel = r <= shell_radius
        out["local_lift"] = float(np.mean(field[sel])) if sel.any() else NAN
        out["n_shell"] = float(sel.sum())
    return out


def nonmetal_formula(numbers: np.ndarray) -> str:
    """Canonical count string of the non-metal atoms (environment stoichiometry)."""
    extra = numbers[~np.isin(numbers, METAL_NUMBERS)]
    if len(extra) == 0:
        return ""
    vals, counts = np.unique(extra, return_counts=True)
    return ",".join(f"{int(v)}:{int(c)}" for v, c in zip(vals, counts, strict=True))


def same_inplane_cell(c1: np.ndarray, c2: np.ndarray, atol: float) -> bool:
    return bool(np.allclose(c1[:2, :], c2[:2, :], atol=atol))


def same_cell(c1: np.ndarray, c2: np.ndarray, atol: float) -> bool:
    return bool(np.allclose(c1, c2, atol=atol))
