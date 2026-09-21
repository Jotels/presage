"""Helpers for v3 ordering-landscape EXECUTION tests.

Tests here never load the real UMA checkpoint, never touch a GPU, never
call `sbatch`, never read `.presage_runtime`, and never open any HER
outcome. One deterministic fake calculator stands in for the predictor,
exactly as one array task would reuse one loaded predictor across its
bundle.

The v3 plan inherits the FROZEN production_v2 protocol configs by path, so
an execution test has to inherit shrunk copies instead: a production
relaxation would never converge against a fake harmonic potential, and a
production SQS anneal would take minutes per cell. Only EXECUTION
parameters are shrunk (fmax, step counts, NEB images, SQS anneal length);
every scientific rule -- the grids, the swap selection, the recipes, the
contract -- is the shipped one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.fd import calculate_numerical_stress

from tests.ordering_helpers import REPO_ROOT, build_small_plan

# A species-dependent linear field, in eV/Angstrom, felt by Mo and not by
# Ni. Without it a position-only fake potential is CHEMICALLY BLIND: a swap
# exchanges two symbols without moving anything, so every ordering energy
# would come out exactly zero and a descriptor test would pass on a
# degenerate landscape. The direction is deliberately off-axis so a lateral
# swap (same layer, different x) also changes the energy.
_MO_FIELD = np.array([0.37, 0.11, 1.0])
_MO_COUPLING = 0.05


class FakeOrderingCalculator(Calculator):
    """A deterministic, CHEMICALLY AWARE stand-in for the UMA predictor.

    Harmonic in positions and in cell volume, exactly like
    `tests.calc_helpers.FakeHarmonicCalculator`, plus a linear field that
    couples to Mo only. That extra term is what makes a Ni<->Mo swap change
    the energy at all, so the ordering landscape these tests extract
    descriptors from is non-degenerate. It is conservative by construction
    (the force is the exact negative gradient), so relaxations and NEB
    bands behave.

    It is not physics. It is a well-posed toy energy surface that responds
    to chemical ordering, which is the only property these tests need.
    """

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self, k: float = 0.5, kv: float = 0.01, v0_per_atom: float = 12.0
    ) -> None:
        super().__init__()
        self.k = k
        self.kv = kv
        self.v0_per_atom = v0_per_atom

    def _mo_mask(self, atoms: Any) -> np.ndarray:
        return np.asarray(
            [1.0 if s == "Mo" else 0.0 for s in atoms.get_chemical_symbols()],
            dtype=float,
        )

    def calculate(
        self,
        atoms: Any = None,
        properties: Any = None,
        system_changes: Any = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        positions = self.atoms.get_positions()
        centered = positions - positions.mean(axis=0)
        mask = self._mo_mask(self.atoms)
        energy = 0.5 * self.k * float(np.sum(centered**2))
        energy += _MO_COUPLING * float(mask @ (positions @ _MO_FIELD))
        if self.atoms.pbc.any():
            volume = self.atoms.get_volume()
            target = self.v0_per_atom * len(self.atoms)
            energy += 0.5 * self.kv * (volume - target) ** 2
        forces = -self.k * centered - _MO_COUPLING * np.outer(mask, _MO_FIELD)
        self.results = {"energy": energy, "forces": forces}
        if self.atoms.pbc.any() and (properties is None or "stress" in properties):
            probe = self.atoms.copy()
            probe.calc = FakeOrderingCalculator(
                k=self.k, kv=self.kv, v0_per_atom=self.v0_per_atom
            )
            self.results["stress"] = calculate_numerical_stress(
                probe, force_consistent=False
            )


def fake_v3_pool() -> Any:
    """A `CalculatorPool` of chemically aware fakes. No model, no GPU."""
    from presage.campaign.runner import CalculatorPool

    return CalculatorPool(
        lambda task_name: FakeOrderingCalculator(),
        resolved_device="cpu",
        checkpoint="fake-v3-checkpoint",
    )


V2_CAMPAIGN_CONFIG = REPO_ROOT / "configs" / "production_campaign_v2.yaml"
V2_BULK_CONFIG = REPO_ROOT / "configs" / "bulk_ensemble_v2.yaml"
V1_BULK_ENSEMBLE = REPO_ROOT / "data" / "ensembles" / "bulk"


def write_execution_campaign_config(base: Path) -> Path:
    """The v2 campaign protocol with execution parameters shrunk.

    `fmax` is deliberately enormous: the fake harmonic calculator has real
    but tiny forces, so a production fmax would leave every relaxation
    `not_converged` and nothing downstream would ever get a successful
    parent. These tests exercise the DAG plumbing, the materialization
    chain and the failure semantics -- not optimizer quality.
    """
    raw = yaml.safe_load(V2_CAMPAIGN_CONFIG.read_text())
    for protocol in raw["relaxation"].values():
        protocol["fmax_eV_per_A"] = 1000.0
        protocol["max_steps"] = 3
    raw["neb"].update({"n_images_total": 3})
    raw["neb"]["preclimb"].update({"max_steps": 2, "fmax_eV_per_A": 1000.0})
    raw["neb"]["climbing"].update({"max_steps": 2, "fmax_eV_per_A": 1000.0})
    path = base / "production_campaign_v3_execution.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def write_execution_bulk_config(base: Path) -> Path:
    """The v2 bulk ensemble config with the SQS anneal shortened."""
    raw = yaml.safe_load(V2_BULK_CONFIG.read_text())
    raw["sqs"]["n_steps"] = 200
    path = base / "bulk_ensemble_v3_execution.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def execution_overrides(base: Path) -> dict[str, Any]:
    """Config overrides that make a small v3 plan executable with fakes."""
    return {
        "inherits": {
            "production_campaign_config": str(write_execution_campaign_config(base)),
            "bulk_ensemble_config": str(write_execution_bulk_config(base)),
        }
    }


def build_executable_plan(base: Path, **overrides: Any) -> dict[str, Any]:
    """Build AND write a small, executable v3 plan."""
    from presage.ordering.store import write_ordering_plan

    base.mkdir(parents=True, exist_ok=True)
    merged = execution_overrides(base)
    merged.update(overrides)
    work = base / "build"
    work.mkdir(parents=True, exist_ok=True)
    plan, config_path, ledger = build_small_plan(work, **merged)
    plan_root = base / "plan"
    manifest = write_ordering_plan(
        root=plan_root, plan=plan, config_path=config_path, force=True
    )
    return {
        "plan": plan,
        "plan_root": plan_root,
        "config_path": config_path,
        "manifest": manifest,
        "nodes": plan.nodes,
        "campaign_config": plan.inputs.campaign_config,
        "surface_config": plan.inputs.surface,
        "bulk_config": plan.inputs.bulk,
        "ledger": ledger,
    }


def v3_context(built: dict[str, Any], results_root: Path, **kwargs: Any) -> Any:
    from presage.campaign.runner import ExecutionContext

    settings: dict[str, Any] = {
        "results_root": results_root,
        "config": built["campaign_config"],
        "surface_config": built["surface_config"],
        "bulk_root": V1_BULK_ENSEMBLE,
        "bundle_id": "test-v3-bundle",
        "resource_class": "test-class",
    }
    settings.update(kwargs)
    return ExecutionContext(**settings)


def run_all_v3_waves(
    *,
    built: dict[str, Any],
    context: Any,
    pool: Any,
    nodes: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Execute every node in topological wave order, like a real launch."""
    from presage.campaign.slurm import execution_waves
    from presage.ordering.execution import execute_v3_bundle

    plan_nodes = {n.node_id: n for n in built["nodes"]}
    selected = nodes if nodes is not None else built["nodes"]
    waves = execution_waves(built["nodes"])
    grouped: dict[int, list[Any]] = {}
    for node in selected:
        grouped.setdefault(waves[node.node_id], []).append(node)
    return [
        execute_v3_bundle(
            nodes=grouped[wave],
            context=context,
            pool=pool,
            plan_root=built["plan_root"],
            plan_nodes=plan_nodes,
            bulk_config=built["bulk_config"],
        )
        for wave in sorted(grouped)
    ]


def execute_small_v3(base: Path) -> dict[str, Any]:
    """A complete small v3 campaign, executed end to end with fakes.

    Includes the terminal ASSEMBLY step. Each Stage-F node writes only its
    own immutable group artifact -- that is what makes concurrent
    descriptor groups safe -- so the canonical tables exist only once
    something merges them. In a real campaign that is the final
    `execution-audit` job; here it is the same function, called the same
    way, so the fixture reflects the state a finished campaign leaves.
    """
    from presage.ordering.extract import aggregate_group_artifacts

    built = build_executable_plan(base)
    results_root = base / "results"
    pool = fake_v3_pool()
    context = v3_context(built, results_root)
    summaries = run_all_v3_waves(built=built, context=context, pool=pool)
    aggregated = aggregate_group_artifacts(
        plan_root=built["plan_root"], results_root=results_root
    )
    return {
        **built,
        "results_root": results_root,
        "context": context,
        "pool": pool,
        "summaries": summaries,
        "aggregated_descriptors": aggregated,
    }


def slurm_profile_for_v3(base: Path, **overrides: Any) -> Path:
    """The shipped v3 example profile with the required fields filled in."""
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "slurm_ordering_v3.example.yaml").read_text()
    )
    raw["cluster"]["partition"] = "testgpu"
    raw["cluster"]["account"] = "test-account"
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key].update(value)
        else:
            raw[key] = value
    path = base / "slurm_ordering_v3_test.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path
