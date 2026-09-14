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


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    seed: int


class RelaxationConfig(BaseModel):
    """Default ASE relaxation settings for UMA relax runs."""

    model_config = ConfigDict(extra="forbid")

    optimizer: str
    fmax_eV_per_A: float
    max_steps: int


class UMAConfig(BaseModel):
    """UMA execution configuration: checkpoint, tasks, device, inference
    settings, and default relaxation parameters. Loading/validating this
    config never imports, downloads, authenticates to, or instantiates
    UMA -- that only happens when `presage.uma.provider` is used."""

    model_config = ConfigDict(extra="forbid")

    checkpoint: str
    bulk_task: str
    interface_task: str
    device: str
    inference_settings: str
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
