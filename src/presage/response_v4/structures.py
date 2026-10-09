"""Compact structure cache and root-tracked crystallographic layers.

Structures are read once from `results/nodes/<id>/structures/<sid>.json`
into plain numpy arrays. Layer membership is resolved ONCE per root on the
pristine root materialization with the frozen surface config, exactly as
`presage.ordering.extract.Extractor.parent_layers` does it, and is carried
to every state of that root by atom index (a swap changes two symbols; an
adsorbate, oxygen or water appends after the metals). It is never
re-detected on a relaxed, rumpled slab.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms

from presage.response_v4.contract import METAL_NUMBERS
from presage.response_v4.guard import read_bytes_checked


@dataclass
class Structure:
    node_id: str
    structure_id: str
    numbers: np.ndarray  # (n,) int
    positions: np.ndarray  # (n, 3) float
    cell: np.ndarray  # (3, 3) float
    fixed_atoms: tuple[int, ...]
    fixcart_indices: tuple[int, ...]
    fixcart_mask: tuple[bool, bool, bool] | None

    @property
    def n_metals(self) -> int:
        return int(np.isin(self.numbers, METAL_NUMBERS).sum())

    def metals_are_prefix(self, n_metals: int) -> bool:
        """Metals occupy exactly indices 0..n_metals-1 (root indexing kept)."""
        is_metal = np.isin(self.numbers, METAL_NUMBERS)
        return bool(
            len(self.numbers) >= n_metals
            and is_metal[:n_metals].all()
            and not is_metal[n_metals:].any()
        )


def _parse_structure(node_id: str, structure_id: str, data: bytes) -> dict[str, Any]:
    payload = json.loads(data)
    if payload.get("structure_id") != structure_id:
        raise ValueError(f"{node_id}: structure file id mismatch for {structure_id}")
    fixed: list[int] = []
    fc_idx: list[int] = []
    fc_mask: list[bool] | None = None
    for c in payload.get("constraints") or []:
        if c.get("type") == "FixAtoms":
            fixed.extend(int(i) for i in c["indices"])
        elif c.get("type") == "FixCartesian":
            if fc_mask is not None and list(c["mask"]) != fc_mask:
                raise ValueError(f"{node_id}: several FixCartesian masks")
            fc_idx.extend(int(i) for i in c["indices"])
            fc_mask = [bool(v) for v in c["mask"]]
        else:
            raise ValueError(f"{node_id}: unsupported constraint {c.get('type')}")
    return {
        "node_id": node_id,
        "structure_id": structure_id,
        "numbers": [int(z) for z in payload["atomic_numbers"]],
        "positions": [float(v) for row in payload["positions_A"] for v in row],
        "cell": [float(v) for row in payload["cell_A"] for v in row],
        "fixed_atoms": sorted(set(fixed)),
        "fixcart_indices": sorted(set(fc_idx)),
        "fixcart_mask": fc_mask,
    }


def _read_one(args: tuple[str, str, str]) -> dict[str, Any]:
    results_root, node_id, structure_id = args
    path = (
        Path(results_root) / "nodes" / node_id / "structures" / f"{structure_id}.json"
    )
    data, sha = read_bytes_checked(path)
    out = _parse_structure(node_id, structure_id, data)
    out["structure_sha256"] = sha
    return out


def read_structures(
    results_root: Path,
    pairs: list[tuple[str, str]],
    *,
    workers: int,
    chunksize: int = 128,
) -> pd.DataFrame:
    args = [(str(results_root), n, s) for n, s in pairs]
    if workers <= 1:
        rows = [_read_one(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_read_one, args, chunksize=chunksize))
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(
            columns=[
                "node_id",
                "structure_id",
                "numbers",
                "positions",
                "cell",
                "fixed_atoms",
                "fixcart_indices",
                "fixcart_mask",
                "structure_sha256",
            ]
        )
    return frame.sort_values("node_id").reset_index(drop=True)


def structures_from_frame(frame: pd.DataFrame) -> dict[str, Structure]:
    out: dict[str, Structure] = {}
    for r in frame.itertuples(index=False):
        numbers = np.asarray(r.numbers, dtype=int)
        mask = r.fixcart_mask
        out[str(r.node_id)] = Structure(
            node_id=str(r.node_id),
            structure_id=str(r.structure_id),
            numbers=numbers,
            positions=np.asarray(r.positions, dtype=float).reshape(len(numbers), 3),
            cell=np.asarray(r.cell, dtype=float).reshape(3, 3),
            fixed_atoms=tuple(int(i) for i in r.fixed_atoms),
            fixcart_indices=tuple(int(i) for i in r.fixcart_indices),
            fixcart_mask=None
            if mask is None or (not isinstance(mask, list | np.ndarray))
            else (bool(mask[0]), bool(mask[1]), bool(mask[2])),
        )
    return out


# --- layers -------------------------------------------------------------------


@dataclass(frozen=True)
class RootLayers:
    """Layers of one root slab, TOP FIRST (depth 0 = outermost metal layer)."""

    root_key: str
    layers_top_down: tuple[tuple[int, ...], ...]
    fixed: frozenset[int]
    n_metals: int
    n_declared_layers: int

    @property
    def top(self) -> tuple[int, ...]:
        return self.layers_top_down[0]

    def layer(self, depth: int) -> tuple[int, ...]:
        return self.layers_top_down[depth]

    @property
    def n_layers(self) -> int:
        return len(self.layers_top_down)

    def mobile_depths(self) -> list[int]:
        return [
            d
            for d, layer in enumerate(self.layers_top_down)
            if any(i not in self.fixed for i in layer)
        ]

    def payload(self) -> dict[str, Any]:
        return {
            "root_key": self.root_key,
            "layers_top_down": [list(layer) for layer in self.layers_top_down],
            "fixed": sorted(self.fixed),
            "n_metals": self.n_metals,
            "n_declared_layers": self.n_declared_layers,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> RootLayers:
        return cls(
            root_key=str(payload["root_key"]),
            layers_top_down=tuple(
                tuple(int(i) for i in layer) for layer in payload["layers_top_down"]
            ),
            fixed=frozenset(int(i) for i in payload["fixed"]),
            n_metals=int(payload["n_metals"]),
            n_declared_layers=int(payload["n_declared_layers"]),
        )


class LayerUnavailable(RuntimeError):
    pass


def resolve_root_layers(
    *,
    root_key: str,
    recipe: dict[str, Any],
    pristine: Structure,
    relaxed: Structure,
    surface_config: Any,
) -> RootLayers:
    """Mirror of the v3 extractor's `parent_layers` (pristine root only)."""
    from presage.ensemble.surface.disordered import resolve_layers
    from presage.ensemble.surface.layers import LayerDetectionError

    size = recipe.get("size")
    if not (isinstance(size, list) and len(size) == 3):
        raise LayerUnavailable(
            f"{root_key}: root recipe declares no explicit layer count"
        )
    if list(pristine.numbers) != list(relaxed.numbers):
        raise LayerUnavailable(
            f"{root_key}: relaxed root does not match its pristine slab index for index"
        )
    atoms = Atoms(
        numbers=pristine.numbers,
        positions=pristine.positions,
        cell=pristine.cell,
        pbc=[True, True, False],
    )
    try:
        bottom_up = [
            [int(i) for i in layer]
            for layer in resolve_layers(atoms, surface_config, n_expected=int(size[2]))
        ]
    except LayerDetectionError as exc:
        raise LayerUnavailable(f"{root_key}: {exc}") from exc
    if len(bottom_up) != int(size[2]):
        raise LayerUnavailable(
            f"{root_key}: resolved {len(bottom_up)} layers, declared {size[2]}"
        )
    n_metals = int(np.isin(pristine.numbers, METAL_NUMBERS).sum())
    members = sorted(i for layer in bottom_up for i in layer)
    if members != list(range(n_metals)):
        raise LayerUnavailable(f"{root_key}: layers do not partition the metals")
    return RootLayers(
        root_key=root_key,
        layers_top_down=tuple(tuple(layer) for layer in reversed(bottom_up)),
        fixed=frozenset(relaxed.fixed_atoms),
        n_metals=n_metals,
        n_declared_layers=int(size[2]),
    )
