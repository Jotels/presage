"""Discovery of legacy CatBot campaigns and experiment directories.

Only unzipped campaign directory trees are parsed. Campaign ZIP archives
sitting alongside the unzipped directories are ignored on purpose, to avoid
duplicate ingestion of the same experiments.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

CANONICAL_CAMPAIGNS = (
    "Strategy_1_UCB_beta_1",
    "Strategy_2_UCB_beta_5",
    "Strategy_3_Hybrid",
)

_CAMPAIGN_SHORT_CODES = {
    "Strategy_1_UCB_beta_1": "S1",
    "Strategy_2_UCB_beta_5": "S2",
    "Strategy_3_Hybrid": "S3",
}

_CAMPAIGN_NAME_PATTERN = re.compile(r"^Strategy_\d+")

_IGNORED_DIR_NAMES = {"__MACOSX"}
_PARAMETER_GLOB = "*parameter_dict.json"


@dataclass(frozen=True)
class DiscoveredExperiment:
    campaign: str
    path: Path
    source_relative_path: str
    legacy_folder_name: str


def _is_ignored_dir(name: str) -> bool:
    return name in _IGNORED_DIR_NAMES or name.startswith(".")


def _is_appledouble(name: str) -> bool:
    return name.startswith("._")


def discover_campaign_dirs(root: Path) -> list[Path]:
    """Top-level unzipped campaign directories directly under `root`."""
    if not root.is_dir():
        return []
    campaign_dirs = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        if _is_ignored_dir(entry.name):
            continue
        if entry.name in CANONICAL_CAMPAIGNS or _CAMPAIGN_NAME_PATTERN.match(
            entry.name
        ):
            campaign_dirs.append(entry)
    return campaign_dirs


def canonical_campaign_name(campaign_dir_name: str) -> str:
    return campaign_dir_name


def discover_experiments_in_campaign(
    campaign_dir: Path, root: Path
) -> list[DiscoveredExperiment]:
    """Recursively find experiment directories under a campaign directory.

    An experiment directory is any directory (at any depth, so double
    nesting like ``Campaign/Campaign/<exp>`` is handled without relying on
    a fixed nesting depth) that directly contains at least one
    ``*parameter_dict.json`` file. ZIP archives, ``__MACOSX``, dotfiles, and
    AppleDouble ``._*`` files are ignored while walking.
    """
    campaign = canonical_campaign_name(campaign_dir.name)
    experiments: list[DiscoveredExperiment] = []

    def _walk(directory: Path) -> None:
        try:
            children = sorted(directory.iterdir())
        except OSError:
            return
        subdirs = []
        has_parameter_file = False
        for child in children:
            if child.is_dir():
                if not _is_ignored_dir(child.name):
                    subdirs.append(child)
            elif child.is_file():
                if child.name.endswith("parameter_dict.json") and not _is_appledouble(
                    child.name
                ):
                    has_parameter_file = True
        if has_parameter_file:
            rel = directory.relative_to(root).as_posix()
            experiments.append(
                DiscoveredExperiment(
                    campaign=campaign,
                    path=directory,
                    source_relative_path=rel,
                    legacy_folder_name=directory.name,
                )
            )
        for subdir in subdirs:
            _walk(subdir)

    _walk(campaign_dir)
    return experiments


def parameter_dict_candidates(experiment_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in experiment_dir.glob(_PARAMETER_GLOB)
        if p.is_file() and not _is_appledouble(p.name)
    )


def generate_presage_experiment_id(campaign: str, source_relative_path: str) -> str:
    """Deterministic, stable ID from campaign + source-relative path.

    Never based on row position in a DataFrame.
    """
    short_code = _CAMPAIGN_SHORT_CODES.get(campaign, "SX")
    digest = hashlib.sha1(f"{campaign}/{source_relative_path}".encode()).hexdigest()
    return f"{short_code}_{digest[:12]}"
