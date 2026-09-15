"""Small cluster benchmark plan for GPU-hour calibration.

The benchmark exists for exactly one purpose: to measure how long a force
evaluation actually takes on the target GPU, so `presage campaign estimate`
can turn its deterministic work-unit upper bound into an approximate
GPU-hour figure instead of refusing to give one.

It is deliberately tiny -- a handful of single points, a few optimizer
steps, a few dozen MD steps, a couple of NEB steps -- and it selects
representative structures across the campaign's real size range:

    OMat ~40-atom crystalline cell
    OMat 60-atom randomized melt precursor
    OC25 ~80-atom slab
    OC25 ~130-atom explicit-water interface

BENCHMARK OUTPUT IS NOT PRODUCTION. It is written to its own tree, every
record is stamped `is_benchmark: true` with a warning string, and the step
counts are far below the production protocol, so a benchmark directory can
never be mistaken for (or merged into) production results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from presage.campaign.config import ProductionCampaignConfig

BENCHMARK_PLAN_FILENAME = "benchmark_plan.json"
BENCHMARK_RESULTS_FILENAME = "benchmark_results.json"

BENCHMARK_WARNING = (
    "BENCHMARK ONLY -- truncated step counts, not a production calculation. "
    "These numbers exist solely to calibrate a GPU-hour estimate and must "
    "never be used as a scientific result or merged into production output."
)


def _closest_by_atoms(frame: pd.DataFrame, target_atoms: int) -> dict[str, Any] | None:
    if frame.empty:
        return None
    rows: list[dict[str, Any]] = list(frame.to_dict("records"))
    best: dict[str, Any] = min(
        rows,
        key=lambda r: (abs(int(r["n_atoms"]) - target_atoms), str(r["structure_id"])),
    )
    return best


def build_benchmark_plan(
    *,
    config: ProductionCampaignConfig,
    bulk: pd.DataFrame,
    surface: pd.DataFrame,
    bulk_root: Path,
    surface_root: Path,
) -> dict[str, Any]:
    """Select representative structures and freeze the truncated protocol."""
    benchmark = config.benchmark
    selections: list[dict[str, Any]] = []
    missing: list[str] = []

    for target in benchmark.targets:
        if target.task == config.uma.bulk_task:
            frame = bulk[bulk["family"] == target.family]
            source_root = bulk_root
            path_column = "structure_json_relative_path"
        else:
            frame = surface[surface["family"] == target.family]
            source_root = surface_root
            path_column = "structure_json_relative_path"

        row = _closest_by_atoms(frame, target.target_atoms)
        if row is None:
            missing.append(target.label)
            continue

        # MD is only meaningful for the melt precursor family; NEB is
        # measured separately because a band is many images at once.
        workflows = ["single_point", "relaxation"]
        if target.family == "melt_quench_precursor":
            workflows.append("melt_quench_md")

        selections.append(
            {
                "label": target.label,
                "task": target.task,
                "family": target.family,
                "target_atoms": target.target_atoms,
                "structure_id": str(row["structure_id"]),
                "n_atoms": int(row["n_atoms"]),
                "structure_json": str(Path(source_root) / str(row[path_column])),
                "workflows": workflows,
                "single_point_repeats": benchmark.single_point_repeats,
                "relaxation_steps": benchmark.relaxation_steps,
                "md_steps": benchmark.md_steps,
                "is_benchmark": True,
            }
        )

    return {
        "benchmark_plan_version": 1,
        "campaign_name": config.campaign_name,
        "checkpoint": config.uma.checkpoint,
        "inference_settings": config.uma.inference_settings,
        "is_benchmark": True,
        "warning": BENCHMARK_WARNING,
        "protocol": {
            "single_point_repeats": benchmark.single_point_repeats,
            "relaxation_steps": benchmark.relaxation_steps,
            "md_steps": benchmark.md_steps,
            "neb_steps": benchmark.neb_steps,
            "note": (
                "Truncated on purpose. Production uses "
                f"{config.relaxation.bulk_relax.max_steps} relaxation steps and "
                f"{config.melt_quench.total_steps} MD steps."
            ),
        },
        "n_selected": len(selections),
        "missing_targets": missing,
        "selections": selections,
        "results_contract": {
            "file": BENCHMARK_RESULTS_FILENAME,
            "measurements": [
                {
                    "label": "<target label>",
                    "task": "omat | oc25",
                    "workflow": "single_point | relaxation | melt_quench_md | neb",
                    "n_atoms": "<int>",
                    "force_evaluations": "<int actually performed>",
                    "wall_time_s": "<float measured on the target GPU>",
                }
            ],
            "note": (
                "Produced by running the benchmark on the cluster. "
                "`presage campaign estimate --benchmark-root <dir>` reads this "
                "to calibrate an approximate GPU-hour figure."
            ),
        },
    }


def write_benchmark_plan(output_root: Path, plan: dict[str, Any]) -> Path:
    """Write the plan into its OWN tree, clearly marked as a benchmark."""
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / BENCHMARK_PLAN_FILENAME
    path.write_text(json.dumps(plan, indent=2, sort_keys=True))
    (output_root / "README.txt").write_text(
        "PRESAGE benchmark tree\n"
        "======================\n\n"
        f"{BENCHMARK_WARNING}\n\n"
        "This directory is runtime output and is not source-controlled.\n"
    )
    return path


def read_benchmark_plan(output_root: Path) -> dict[str, Any] | None:
    path = output_root / BENCHMARK_PLAN_FILENAME
    if not path.is_file():
        return None
    payload: dict[str, Any] = json.loads(path.read_text())
    return payload


def is_benchmark_tree(path: Path) -> bool:
    """True when a directory is a benchmark tree rather than production."""
    plan = path / BENCHMARK_PLAN_FILENAME
    if not plan.is_file():
        return False
    try:
        return bool(json.loads(plan.read_text()).get("is_benchmark"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover
        return False


# --- Executing the benchmark ----------------------------------------------


def _force_evaluations(workflow: str, *, repeats: int, steps: int) -> int:
    """Force evaluations actually performed by one truncated measurement.

    Derived from the protocol rather than by instrumenting ASE: a single
    point is one evaluation per repeat, an optimizer step is one, and an MD
    step is one. Stated here so the estimate's calibration can be argued
    with rather than trusted.
    """
    if workflow == "single_point":
        return repeats
    if workflow == "relaxation":
        # `steps` optimizer steps plus the initial force evaluation.
        return steps + 1
    return steps


def run_benchmark(
    *,
    benchmark_root: Path,
    output_root: Path,
    config: ProductionCampaignConfig,
    pool: Any,
) -> dict[str, Any]:
    """Execute the truncated benchmark and write `benchmark_results.json`.

    Uses the same predictor pool as production (one loaded checkpoint,
    sequential evaluation) but only the truncated protocols, and writes
    into the benchmark tree only. `pool` is injected so tests can drive
    this with fake calculators.
    """
    import time

    from ase.optimize import FIRE

    from presage.campaign.md import run_melt_quench
    from presage.campaign.workflows import melt_quench_spec_from_config
    from presage.structures.model import PortableStructure, portable_to_ase

    plan = read_benchmark_plan(benchmark_root)
    if plan is None:
        raise FileNotFoundError(
            f"no {BENCHMARK_PLAN_FILENAME} under {benchmark_root}; run "
            "`presage campaign benchmark-build` first"
        )

    measurements: list[dict[str, Any]] = []
    for selection in plan["selections"]:
        path = Path(str(selection["structure_json"]))
        if not path.is_file():
            continue
        atoms = portable_to_ase(PortableStructure.model_validate_json(path.read_text()))
        task = str(selection["task"])
        repeats = int(selection["single_point_repeats"])
        relax_steps = int(selection["relaxation_steps"])
        md_steps = int(selection["md_steps"])

        def record(
            workflow: str,
            seconds: float,
            evaluations: int,
            *,
            label: str = str(selection["label"]),
            task: str = task,
            n_atoms: int = len(atoms),
        ) -> None:
            measurements.append(
                {
                    "label": label,
                    "task": task,
                    "workflow": workflow,
                    "n_atoms": int(n_atoms),
                    "force_evaluations": evaluations,
                    "wall_time_s": round(float(seconds), 6),
                    "is_benchmark": True,
                }
            )

        for workflow in selection["workflows"]:
            probe = atoms.copy()
            probe.calc = pool.get(task)
            started = time.perf_counter()
            if workflow == "single_point":
                for _ in range(repeats):
                    probe.get_potential_energy()
                    probe.get_forces()
                record(
                    workflow,
                    time.perf_counter() - started,
                    _force_evaluations(workflow, repeats=repeats, steps=0),
                )
            elif workflow == "relaxation":
                optimizer = FIRE(probe, logfile=None)
                optimizer.run(fmax=1e-9, steps=relax_steps)
                record(
                    workflow,
                    time.perf_counter() - started,
                    _force_evaluations(
                        workflow,
                        repeats=0,
                        steps=int(optimizer.get_number_of_steps()),
                    ),
                )
            elif workflow == "melt_quench_md":
                spec = melt_quench_spec_from_config(
                    config=config.melt_quench,
                    input_structure_id=str(selection["structure_id"]),
                    checkpoint=config.uma.checkpoint,
                    inference_settings=config.uma.inference_settings,
                    velocity_seed=1,
                )
                outcome = run_melt_quench(
                    atoms=atoms,
                    spec=spec,
                    calculator=pool.get(task),
                    directory=output_root / "md" / str(selection["label"]),
                    max_steps_this_run=md_steps,
                )
                record(
                    workflow,
                    time.perf_counter() - started,
                    _force_evaluations(workflow, repeats=0, steps=outcome.steps_run),
                )

    output_root.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "benchmark_results_version": 1,
        "is_benchmark": True,
        "warning": BENCHMARK_WARNING,
        "campaign_name": config.campaign_name,
        "checkpoint": config.uma.checkpoint,
        "benchmark_root": str(benchmark_root),
        "protocol": plan["protocol"],
        "measurements": measurements,
    }
    results_path = output_root / BENCHMARK_RESULTS_FILENAME
    results_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return {**payload, "results_path": results_path}
