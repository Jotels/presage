"""Configuration models and loading for PRESAGE.

UMA configuration here is data only: values describing which checkpoint and
tasks a future run would use. Loading this config MUST NOT import, download,
authenticate to, or instantiate UMA in any way.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from presage.literals import DeviceRequest, InferenceSettingName, OptimizerName


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    seed: int


class RelaxationConfig(BaseModel):
    """Default ASE relaxation settings for UMA relax runs.

    `optimizer` is validated against `OptimizerName`, the calculation
    engine's actual set of supported optimizers (`presage.calc.engine`) --
    not an arbitrary config string -- so an unsupported optimizer is
    rejected at config-load time.
    """

    model_config = ConfigDict(extra="forbid")

    optimizer: OptimizerName
    fmax_eV_per_A: float
    max_steps: int


class UMAConfig(BaseModel):
    """UMA execution configuration: checkpoint, tasks, device, inference
    settings, and default relaxation parameters. Loading/validating this
    config never imports, downloads, authenticates to, or instantiates
    UMA -- that only happens when `presage.uma.provider` is used.

    `device` and `inference_settings` are Literal-typed and therefore
    rejected at config-load time if invalid (e.g. "mps"). `bulk_task` /
    `interface_task` remain plain strings deliberately -- UMA task names
    are extensible and PRESAGE does not want to hardcode an exhaustive
    enum here that would need updating for every future task.
    """

    model_config = ConfigDict(extra="forbid")

    checkpoint: str
    bulk_task: str
    interface_task: str
    device: DeviceRequest
    inference_settings: InferenceSettingName
    relaxation: RelaxationConfig


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    legacy_root: Path
    processed_dir: Path


class StructuresConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generators: list[str]


class PresageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig
    uma: UMAConfig
    data: DataConfig
    structures: StructuresConfig


def _bundled_default_config_path() -> Path:
    with resources.as_file(
        resources.files("presage").joinpath("default_config.yaml")
    ) as path:
        return path


def resolve_default_config_path() -> Path:
    """Find configs/default.yaml, searching upward from the CWD, falling back
    to the copy bundled inside the installed package."""
    here = Path.cwd()
    for candidate_dir in (here, *here.parents):
        candidate = candidate_dir / "configs" / "default.yaml"
        if candidate.is_file():
            return candidate
    return _bundled_default_config_path()


def load_config(path: Path | None = None) -> PresageConfig:
    config_path = path or resolve_default_config_path()
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text())
    return PresageConfig.model_validate(raw)
