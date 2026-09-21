"""Synthetic legacy CatBot fixtures. Tests never depend on the real
catbot_legacy_data directory."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

DEPOSITION_CSV_COLUMNS = [
    "Step name",
    "Step number",
    "Timestamp",
    "Working Electrode Voltage [V]",
    "Current [A]",
    "Frequency [Hz]",
    "Re_Z",
    "Im_Z",
    "Absolute timestamp",
    "Scan rate",
]


def _csv_row(**kwargs: object) -> str:
    row = {c: "" for c in DEPOSITION_CSV_COLUMNS}
    row.update(kwargs)
    return ",".join(str(row[c]) for c in DEPOSITION_CSV_COLUMNS)


def make_parameter_dict(
    *,
    deposition_time_s: float = 600.0,
    deposition_t_k: float = 56.0,
    testing_t_k: float = 80.0,
    experiment_cycle_number: int = 2,
    roll_while_depositing: str = "True",
    experiment_start_time: str = "25.05.2025 at 22:29",
    include_core_keys: bool = True,
) -> dict:
    inner: dict[str, object] = {
        "deposition_current_density_cm2": 85.4,
        "Concentrations [mol/L]": {
            "NiSO4": 0.042,
            "Na2Mo": 0.148,
            "H2SO4": 0.06,
        },
        "KOH concentration [wt %]": 30,
        "HCl dipping time [s]": 900,
        "HCl concentration [mol/L]": 3,
        "general comment": "synthetic test experiment",
        "wire type": "Ni 99.8 %",
        "KOH batch": "synthetic batch",
        "Deposition batch": "synthetic deposition batch",
        "KOH filling volume": 10.9,
        "Deposition filling volume": 15,
        "Retained electrolyte": "False",
        "Experiment start time": experiment_start_time,
        "Experiment cycle number": experiment_cycle_number,
        "Roll while depositing": roll_while_depositing,
        "Protocol": "testing_protocol_Ni_Mo",
        "Wire rolling sequence": "synthetic rolling sequence",
        "Reference shift vs RHE [mV]": 0,
        "Pumped volumes [ml]": {"NiSO4": {"amount ml": 1.5, "Pump": 6}},
    }
    if include_core_keys:
        inner["deposition_time_s"] = deposition_time_s
        inner["Deposition_T_K"] = deposition_t_k
        inner["Testing_T_K"] = testing_t_k
    wrapper_key = f"synthetic_{experiment_start_time}_parameter_dict_wrapper_key.csv"
    return {wrapper_key: inner}


def write_deposition_csv(
    path: Path,
    *,
    n_cc_rows: int = 100,
    dt_s: float = 2.0,
    start_abs: str = "25_05_2025 22:54:28",
    current_a: float = -0.0832,
    voltage_start: float = 0.35,
    voltage_end: float = 0.67,
) -> None:
    lines = [",".join(DEPOSITION_CSV_COLUMNS)]
    # A few Open Circuit Potential rows before the deposition step.
    for i in range(3):
        lines.append(
            _csv_row(
                **{
                    "Step name": "Open Circuit Potential",
                    "Step number": 1,
                    "Timestamp": 2.0 * (i + 1),
                    "Working Electrode Voltage [V]": 0.34,
                    "Current [A]": 0.0,
                    "Frequency [Hz]": 0,
                    "Re_Z": 0,
                    "Im_Z": 0,
                    "Absolute timestamp": start_abs,
                    "Scan rate": 0.0,
                }
            )
        )
    import datetime as _dt

    start_dt = _dt.datetime.strptime(start_abs, "%d_%m_%Y %H:%M:%S")
    base_timestamp = 11.0
    for i in range(n_cc_rows):
        frac = i / max(1, n_cc_rows - 1)
        voltage = voltage_start + frac * (voltage_end - voltage_start)
        ts = base_timestamp + i * dt_s
        abs_ts = start_dt + _dt.timedelta(seconds=i * dt_s)
        lines.append(
            _csv_row(
                **{
                    "Step name": "Constant Current",
                    "Step number": 2,
                    "Timestamp": ts,
                    "Working Electrode Voltage [V]": voltage,
                    "Current [A]": current_a,
                    "Frequency [Hz]": 0,
                    "Re_Z": 0,
                    "Im_Z": 0,
                    "Absolute timestamp": abs_ts.strftime("%d_%m_%Y %H:%M:%S"),
                    "Scan rate": 0.0,
                }
            )
        )
    path.write_text("\n".join(lines) + "\n")


def write_testing_csv(
    path: Path, *, start_abs: str = "25_05_2025 23:20:22", n_rows: int = 20
) -> None:
    import datetime as _dt

    start_dt = _dt.datetime.strptime(start_abs, "%d_%m_%Y %H:%M:%S")
    lines = [",".join(DEPOSITION_CSV_COLUMNS)]
    steps = (
        ["Open Circuit Potential"] * 5
        + ["Galvanostatic EIS"] * 3
        + ["Potential Linear Sweep"] * 4
        + ["Cyclic Voltammetry"] * (n_rows - 12)
    )
    for i, step in enumerate(steps):
        abs_ts = start_dt + _dt.timedelta(seconds=2 * i)
        lines.append(
            _csv_row(
                **{
                    "Step name": step,
                    "Step number": 1,
                    "Timestamp": 2.0 * (i + 1),
                    "Working Electrode Voltage [V]": 0.7,
                    "Current [A]": 0.0,
                    "Frequency [Hz]": 0,
                    "Re_Z": 0,
                    "Im_Z": 0,
                    "Absolute timestamp": abs_ts.strftime("%d_%m_%Y %H:%M:%S"),
                    "Scan rate": 0.0,
                }
            )
        )
    path.write_text("\n".join(lines) + "\n")


def write_temperature_json(
    path: Path,
    *,
    start_abs: str = "25_05_2025 22:54:28",
    n_points: int = 200,
    dt_s: float = 2.0,
) -> None:
    import datetime as _dt

    start_dt = _dt.datetime.strptime(start_abs, "%d_%m_%Y %H:%M:%S")
    exact_time = []
    temp_electrolyte = []
    temp_koh = []
    temp_copper_dep = []
    temp_copper_test = []
    heating_dep = []
    heating_test = []
    time_s = []
    for i in range(n_points):
        t = start_dt + _dt.timedelta(seconds=i * dt_s)
        exact_time.append(t.strftime("%d_%m_%Y %H:%M:%S"))
        temp_electrolyte.append(23.0 + 0.01 * i)
        temp_koh.append(23.4)
        temp_copper_dep.append(24.31)
        temp_copper_test.append(24.31)
        heating_dep.append(255.0)
        heating_test.append(255.0)
        time_s.append(float(i * dt_s))
    data = {
        "Temp KOH": temp_koh,
        "Temp Copper holder test": temp_copper_test,
        "Temp Electrolyte": temp_electrolyte,
        "Temp Copper holder dep": temp_copper_dep,
        "Heating power dep": heating_dep,
        "Heating power test": heating_test,
        "Time (s)": time_s,
        "Exact time": exact_time,
    }
    path.write_text(json.dumps(data))


ExperimentBuilder = Callable[..., Path]


@pytest.fixture
def legacy_root_factory(tmp_path: Path) -> Callable[[], Path]:
    def _factory() -> Path:
        root = tmp_path / "catbot_legacy_data"
        root.mkdir()
        return root

    return _factory


def build_full_experiment(
    campaign_dir: Path,
    folder_name: str,
    *,
    deposition_time_s: float = 600.0,
    n_cc_rows: int = 100,
    dt_s: float = 2.0,
    include_deposition: bool = True,
    include_testing: bool = True,
    include_temperature: bool = True,
    include_parameters: bool = True,
    malformed_parameters: bool = False,
    param_kwargs: dict | None = None,
) -> Path:
    """Build one synthetic experiment directory under `campaign_dir`."""
    exp_dir = campaign_dir / folder_name
    exp_dir.mkdir(parents=True)

    param_kwargs = param_kwargs or {}
    start_abs = param_kwargs.get("experiment_start_time_abs", "25_05_2025 22:54:28")

    if malformed_parameters:
        (exp_dir / f"Exp_{folder_name}_parameter_dict.json").write_text("{not json")
    elif include_parameters:
        param_dict = make_parameter_dict(
            deposition_time_s=deposition_time_s,
            **{
                k: v
                for k, v in param_kwargs.items()
                if k != "experiment_start_time_abs"
            },
        )
        (exp_dir / f"Exp_{folder_name}_parameter_dict.json").write_text(
            json.dumps(param_dict)
        )

    if include_deposition:
        write_deposition_csv(
            exp_dir / f"Ni_Mo_optdep_data_{folder_name}.csv",
            n_cc_rows=n_cc_rows,
            dt_s=dt_s,
            start_abs=start_abs,
        )
    if include_testing:
        write_testing_csv(exp_dir / f"Testing_data_{folder_name}.csv")
    if include_temperature:
        write_temperature_json(
            exp_dir / "temperature_data.json",
            start_abs=start_abs,
            n_points=max(200, n_cc_rows + 20),
            dt_s=dt_s,
        )
    return exp_dir


@pytest.fixture(scope="session")
def small_bulk_ensemble(tmp_path_factory):
    """A tiny but complete generated bulk ensemble, shared across tests.

    Deliberately far smaller than the production ensemble: tests must never
    run production-size SQS generation.
    """
    from presage.ensemble.generator import generate_bulk_ensemble
    from tests.ensemble_helpers import small_config, write_experiments_csv

    base = tmp_path_factory.mktemp("bulk_ensemble")
    config_path = base / "bulk_ensemble_small.yaml"
    config = small_config(base)
    experiments = write_experiments_csv(
        base, ["S1_aaa0001", "S2_bbb0002", "S3_ccc0003"]
    )
    root = base / "bulk"
    result = generate_bulk_ensemble(
        experiments_path=experiments,
        output_root=root,
        config=config,
        config_path=config_path if config_path.is_file() else None,
        force=True,
    )
    return {
        "root": root,
        "config": config,
        "config_path": config_path,
        "result": result,
        "experiments_path": experiments,
    }


@pytest.fixture(scope="session")
def small_surface_ensemble(small_bulk_ensemble, tmp_path_factory):
    """A tiny but complete generated surface/interface ensemble.

    Built on the small bulk ensemble, at slab sizes far below production so
    the suite never runs production-scale generation.
    """
    from presage.ensemble.surface.generator import generate_surface_ensemble
    from tests.ensemble_helpers import PRODUCTION_CONFIG_PATH as BULK_CONFIG_PATH
    from tests.surface_helpers import small_surface_config, write_small_surface_config

    base = tmp_path_factory.mktemp("surface_ensemble")
    config_path = write_small_surface_config(base)
    config = small_surface_config(base)
    root = base / "surface"
    result = generate_surface_ensemble(
        bulk_root=small_bulk_ensemble["root"],
        output_root=root,
        config=config,
        bulk_config=small_bulk_ensemble["config"],
        config_path=config_path,
        bulk_config_path=BULK_CONFIG_PATH,
        force=True,
    )
    return {
        "root": root,
        "config": config,
        "config_path": config_path,
        "bulk_root": small_bulk_ensemble["root"],
        "result": result,
    }


@pytest.fixture(scope="session")
def small_campaign_plan(small_bulk_ensemble, small_surface_ensemble, tmp_path_factory):
    """A complete campaign plan over the small PR3/PR4 test ensembles.

    Never loads a model, never touches a GPU, and never opens the curated
    experiment table.
    """
    from presage.campaign import store
    from presage.campaign.config import load_campaign_config
    from tests.campaign_helpers import plan_from_ensembles, write_small_campaign_config

    base = tmp_path_factory.mktemp("campaign_plan")
    config_path = write_small_campaign_config(base)
    config = load_campaign_config(config_path)
    plan = plan_from_ensembles(
        bulk_root=small_bulk_ensemble["root"],
        surface_root=small_surface_ensemble["root"],
        config=config,
    )
    root = base / "campaign"
    manifest = store.write_campaign_plan(
        root=root,
        plan=plan,
        config=config,
        config_path=config_path,
        bulk_root=small_bulk_ensemble["root"],
        surface_root=small_surface_ensemble["root"],
        surface_config_path=small_surface_ensemble["config_path"],
        force=True,
    )
    return {
        "root": root,
        "plan": plan,
        "config": config,
        "config_path": config_path,
        "manifest": manifest,
        "bulk_root": small_bulk_ensemble["root"],
        "surface_root": small_surface_ensemble["root"],
        "surface_config_path": small_surface_ensemble["config_path"],
    }


@pytest.fixture(scope="session")
def executed_campaign(small_bulk_ensemble, small_surface_ensemble, tmp_path_factory):
    """A small campaign actually EXECUTED end to end with fake calculators.

    No network, no Hugging Face, no real UMA, no GPU, no Slurm: one
    `CalculatorPool` backed by a deterministic fake is reused across every
    wave, exactly as one array task reuses one predictor.
    """
    from presage.campaign import store
    from presage.campaign.config import load_campaign_config
    from presage.campaign.runner import ExecutionContext
    from tests.campaign_helpers import (
        fake_pool,
        plan_from_ensembles,
        run_all_waves,
        write_execution_campaign_config,
    )

    base = tmp_path_factory.mktemp("executed_campaign")
    config_path = write_execution_campaign_config(base)
    config = load_campaign_config(config_path)
    plan = plan_from_ensembles(
        bulk_root=small_bulk_ensemble["root"],
        surface_root=small_surface_ensemble["root"],
        config=config,
    )
    plan_root = base / "campaign"
    store.write_campaign_plan(
        root=plan_root,
        plan=plan,
        config=config,
        config_path=config_path,
        bulk_root=small_bulk_ensemble["root"],
        surface_root=small_surface_ensemble["root"],
        surface_config_path=small_surface_ensemble["config_path"],
        force=True,
    )

    results_root = base / "results"
    pool = fake_pool()
    context = ExecutionContext(
        results_root=results_root,
        config=config,
        surface_config=small_surface_ensemble["config"],
        bulk_root=small_bulk_ensemble["root"],
        bundle_id="test-bundle",
        resource_class="test-class",
    )
    nodes = store.read_nodes(plan_root)
    summaries = run_all_waves(
        nodes=nodes, context=context, pool=pool, plan_root=plan_root
    )
    return {
        "plan_root": plan_root,
        "results_root": results_root,
        "config": config,
        "config_path": config_path,
        "nodes": nodes,
        "pool": pool,
        "context": context,
        "summaries": summaries,
        "bulk_root": small_bulk_ensemble["root"],
        "surface_root": small_surface_ensemble["root"],
    }


@pytest.fixture(scope="session")
def executed_ordering_v3(tmp_path_factory):
    """A small but COMPLETE v3 ordering campaign, executed end to end.

    No network, no Hugging Face, no real UMA, no GPU, no Slurm, and no
    `.presage_runtime`. One chemically aware fake calculator is reused
    across every wave, exactly as one array task reuses one loaded
    predictor, and the descriptor tables are extracted from the results it
    produced.

    Session-scoped on purpose: it is the only fixture in the suite that
    runs a whole campaign, and several modules assert against it.
    """
    from tests.ordering_execution_helpers import execute_small_v3

    return execute_small_v3(tmp_path_factory.mktemp("ordering_v3"))
