"""Orchestration of the PRESAGE bulk Ni-Mo ensemble generation.

Reads ONLY the `presage_experiment_id` column from the curated PR1
experiment table (explicit column projection), so no HER performance
target -- and indeed no bath chemistry -- is ever loaded here. The
composition support is global and identical for every experiment.

Writes the PR3 output contract under a caller-supplied root:

    composition_hypotheses.{csv,parquet}
    experiment_composition_support.{csv,parquet}
    structures.{csv,parquet}
    generation_issues.csv
    structures/<structure_id>.{json,extxyz}
    generation_manifest.json        # written LAST, completion marker
"""

from __future__ import annotations

import json
import platform
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from presage.calc.io import assert_safe_output_root
from presage.ensemble.candidate import GeneratedStructure
from presage.ensemble.composition import (
    build_composition_support,
    build_experiment_support,
    canonical_x,
    hypothesis_by_x,
)
from presage.ensemble.config import BulkEnsembleConfig
from presage.ensemble.distortions import generate_distortions_for_parent
from presage.ensemble.elemental import generate_elemental_references
from presage.ensemble.melt import generate_melt_precursors
from presage.ensemble.ordered import recover_ordered_phases
from presage.ensemble.records import (
    GENERATION_SCHEMA_VERSION,
    BulkStructureRecord,
    CompositionHypothesis,
    ExperimentCompositionSupport,
    GenerationIssue,
)
from presage.ensemble.sqs import generate_sqs_ensemble
from presage.ensemble.store import (
    STRUCTURES_DIRNAME,
    structures_dir,
    write_structure,
)
from presage.ensemble.validate import (
    min_periodic_pair_distance_A,
    realized_x_Mo,
    species_counts,
    validate_structure,
)
from presage.ingest.hashing import sha256_file
from presage.structures.model import portable_from_ase

EXPERIMENT_ID_COLUMN = "presage_experiment_id"
MANIFEST_FILENAME = "generation_manifest.json"

_TABLE_FILES = (
    "composition_hypotheses.csv",
    "composition_hypotheses.parquet",
    "experiment_composition_support.csv",
    "experiment_composition_support.parquet",
    "structures.csv",
    "structures.parquet",
    "generation_issues.csv",
)


class BulkEnsembleExistsError(RuntimeError):
    """Raised when a completed ensemble already exists and force is unset."""


@dataclass
class BulkEnsembleResult:
    hypotheses: list[CompositionHypothesis] = field(default_factory=list)
    experiment_support: list[ExperimentCompositionSupport] = field(default_factory=list)
    structures: list[BulkStructureRecord] = field(default_factory=list)
    issues: list[GenerationIssue] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)
    experiment_ids: list[str] = field(default_factory=list)


# --- Input ------------------------------------------------------------------


def load_experiment_ids(path: Path) -> list[str]:
    """Load curated experiment IDs and NOTHING else.

    Column projection is deliberate and load-bearing: PR3 must remain
    independent of retrospective HER performance outcomes, so the only
    column ever read from the PR1 table is the experiment identifier.
    """
    if path.suffix == ".parquet":
        table = pq.read_table(path, columns=[EXPERIMENT_ID_COLUMN])
        values = table.column(EXPERIMENT_ID_COLUMN).to_pylist()
    elif path.suffix == ".csv":
        frame = pd.read_csv(path, usecols=[EXPERIMENT_ID_COLUMN])
        values = frame[EXPERIMENT_ID_COLUMN].tolist()
    else:
        raise ValueError(f"unsupported experiments file type: {path.suffix!r}")
    return [str(v) for v in values if v is not None]


# --- Generation -------------------------------------------------------------


def _package_versions() -> dict[str, str]:
    from importlib import metadata as importlib_metadata

    versions: dict[str, str] = {"python": platform.python_version()}
    for distribution in (
        "presage",
        "ase",
        "icet",
        "pymatgen",
        "pymatgen-core",
        "numpy",
        "pandas",
    ):
        try:
            versions[distribution] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:  # pragma: no cover
            versions[distribution] = "unknown"
    return versions


def _build_record(
    *,
    generated: GeneratedStructure,
    root: Path,
    hypothesis_index: dict[float, CompositionHypothesis],
    created_at: datetime,
) -> BulkStructureRecord:
    portable, json_rel, extxyz_rel, json_sha, extxyz_sha = write_structure(
        root, generated.atoms
    )
    atoms = generated.atoms
    n_ni, n_mo = species_counts(atoms)
    volume = float(atoms.get_volume())
    x_target = canonical_x(generated.target_x_Mo)
    hypothesis = hypothesis_index[x_target]

    extra = {
        key: value for key, value in generated.extra_fields.items() if value is not None
    }
    return BulkStructureRecord(
        structure_id=portable.structure_id,
        composition_hypothesis_id=hypothesis.composition_hypothesis_id,
        family=generated.family,
        subtype=generated.subtype,
        parent_structure_id=generated.parent_structure_id,
        target_x_Mo=x_target,
        realized_x_Mo=realized_x_Mo(atoms),
        n_Ni=n_ni,
        n_Mo=n_mo,
        n_atoms=len(atoms),
        formula=portable.formula,
        generator_name=generated.generator_name,
        generator_version=generated.generator_version,
        seed=generated.seed,
        config_json=json.dumps(generated.config_payload, sort_keys=True, default=str),
        source_metadata_json=(
            json.dumps(generated.source_metadata, sort_keys=True, default=str)
            if generated.source_metadata is not None
            else None
        ),
        created_at=created_at,
        cell_volume_A3=volume,
        volume_per_atom_A3=volume / len(atoms),
        min_periodic_pair_distance_A=min_periodic_pair_distance_A(atoms),
        pbc_all_periodic=bool(all(atoms.get_pbc())),
        has_constraints=bool(atoms.constraints),
        structure_json_relative_path=json_rel,
        extxyz_relative_path=extxyz_rel,
        structure_json_sha256=json_sha,
        extxyz_sha256=extxyz_sha,
        **extra,
    )


class _StructureCollector:
    """Validates, de-duplicates, writes, and records generated structures."""

    def __init__(
        self,
        *,
        root: Path,
        config: BulkEnsembleConfig,
        hypothesis_index: dict[float, CompositionHypothesis],
        created_at: datetime,
    ) -> None:
        self.root = root
        self.config = config
        self.hypothesis_index = hypothesis_index
        self.created_at = created_at
        self.records: list[BulkStructureRecord] = []
        self.issues: list[GenerationIssue] = []
        self.accepted: dict[str, GeneratedStructure] = {}
        self._seen: set[str] = set()

    def add(self, generated: GeneratedStructure) -> str | None:
        """Validate and persist one structure; returns its ID, or None if
        it was rejected or was an exact duplicate."""
        x_target = canonical_x(generated.target_x_Mo)
        if x_target not in self.hypothesis_index:
            self.issues.append(
                GenerationIssue(
                    issue_code="composition_hypothesis_missing",
                    severity="error",
                    message=(
                        f"no composition hypothesis on the support grid for "
                        f"x_Mo={x_target}; structure omitted"
                    ),
                    family=generated.family,
                    subtype=generated.subtype,
                    x_Mo=x_target,
                )
            )
            return None

        structure_id = portable_from_ase(generated.atoms).structure_id

        issues = validate_structure(
            atoms=generated.atoms,
            family=generated.family,
            subtype=generated.subtype,
            target_x_Mo=generated.target_x_Mo,
            config=self.config,
            structure_id=structure_id,
        )
        if issues:
            self.issues.extend(issues)
            return None

        if structure_id in self._seen:
            self.issues.append(
                GenerationIssue(
                    issue_code="duplicate_structure_id",
                    severity="warning",
                    message=(
                        "generation produced an exact duplicate of an existing "
                        "structure; the duplicate was dropped (PR3 removes exact "
                        "representation duplicates only, never symmetry-related "
                        "hypotheses)"
                    ),
                    family=generated.family,
                    subtype=generated.subtype,
                    x_Mo=x_target,
                    structure_id=structure_id,
                    details_json=json.dumps(
                        {
                            "generator_name": generated.generator_name,
                            "seed": generated.seed,
                            "parent_structure_id": generated.parent_structure_id,
                        },
                        sort_keys=True,
                    ),
                )
            )
            return None

        record = _build_record(
            generated=generated,
            root=self.root,
            hypothesis_index=self.hypothesis_index,
            created_at=self.created_at,
        )
        self._seen.add(structure_id)
        self.records.append(record)
        self.accepted[structure_id] = generated
        return structure_id


def _distortion_parents(
    sqs_ids: list[tuple[str, GeneratedStructure]],
    ordered_ids: list[tuple[str, GeneratedStructure]],
    config: BulkEnsembleConfig,
) -> list[tuple[str, GeneratedStructure]]:
    """The crystalline parents the frozen distortion modes are applied to.

    The SQS parent axis may list several replicate indices, so the same
    frozen modes are applied to several INDEPENDENT disordered parents per
    lattice/composition. Ordered anchors are crystallographically unique:
    they are appended exactly once and are deliberately NOT multiplied by
    the number of SQS parents.
    """
    replicates = set(config.distortions.resolved_parent_sqs_replicate_indices)
    parents = [
        (sid, gen)
        for sid, gen in sqs_ids
        if gen.extra_fields.get("sqs_replicate") in replicates
    ]
    if config.distortions.include_ordered_parents:
        parents += ordered_ids
    return parents


def generate_bulk_ensemble(
    *,
    experiments_path: Path,
    output_root: Path,
    config: BulkEnsembleConfig,
    config_path: Path | None = None,
    force: bool = False,
    progress: Any | None = None,
) -> BulkEnsembleResult:
    """Generate the full bulk ensemble and write the PR3 output contract."""
    assert_safe_output_root(output_root)
    _prepare_output_root(output_root, force=force)

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    created_at = datetime.now(UTC)
    experiment_ids = load_experiment_ids(experiments_path)
    hypotheses = build_composition_support(config)
    experiment_support = build_experiment_support(experiment_ids, hypotheses, config)
    index = hypothesis_by_x(hypotheses)

    collector = _StructureCollector(
        root=output_root,
        config=config,
        hypothesis_index=index,
        created_at=created_at,
    )

    report("elemental references")
    for generated in generate_elemental_references(config):
        collector.add(generated)

    report("SQS solid solutions (this is the slow step)")
    sqs_ids: list[tuple[str, GeneratedStructure]] = []
    for generated in generate_sqs_ensemble(config):
        structure_id = collector.add(generated)
        if structure_id is not None:
            sqs_ids.append((structure_id, generated))
        report(
            f"  sqs {generated.subtype} x_Mo={generated.target_x_Mo:.2f} "
            f"replicate={generated.extra_fields.get('sqs_replicate')} "
            f"({generated.extra_fields.get('sqs_generation_seconds')} s)"
        )

    report("ordered intermetallic anchors")
    ordered_structures, ordered_issues = recover_ordered_phases(config)
    collector.issues.extend(ordered_issues)
    ordered_ids: list[tuple[str, GeneratedStructure]] = []
    for generated in ordered_structures:
        structure_id = collector.add(generated)
        if structure_id is not None:
            ordered_ids.append((structure_id, generated))

    report("distorted / nonequilibrium variants")
    for parent_id, parent in _distortion_parents(sqs_ids, ordered_ids, config):
        for generated in generate_distortions_for_parent(
            parent=parent, parent_structure_id=parent_id, config=config
        ):
            collector.add(generated)

    report("melt-quench precursors")
    melt_structures, melt_issues = generate_melt_precursors(config)
    collector.issues.extend(melt_issues)
    for generated in melt_structures:
        collector.add(generated)

    result = BulkEnsembleResult(
        hypotheses=hypotheses,
        experiment_support=experiment_support,
        structures=collector.records,
        issues=collector.issues,
        experiment_ids=experiment_ids,
    )

    report("writing tables and manifest")
    result.manifest = _write_outputs(
        result=result,
        output_root=output_root,
        experiments_path=experiments_path,
        config_path=config_path,
        config=config,
        created_at=created_at,
    )
    return result


# --- Output -----------------------------------------------------------------


def manifest_path(root: Path) -> Path:
    return root / MANIFEST_FILENAME


def _prepare_output_root(root: Path, *, force: bool) -> None:
    if manifest_path(root).is_file() and not force:
        raise BulkEnsembleExistsError(
            f"a completed bulk ensemble already exists at {root} "
            "(generation_manifest.json present). Pass --force to regenerate."
        )
    if root.exists():
        # Remove only PRESAGE-generated artifacts, never unrelated content.
        if structures_dir(root).exists():
            shutil.rmtree(structures_dir(root))
        for name in (*_TABLE_FILES, MANIFEST_FILENAME):
            target = root / name
            if target.is_file():
                target.unlink()
    root.mkdir(parents=True, exist_ok=True)


def _portable_path(path: Path) -> str:
    """Record paths relative to the working directory when possible.

    The manifest and the generated manifest document are source-controlled,
    so an absolute machine-specific path would leak a local home directory
    and produce spurious diffs when regenerated elsewhere. The authoritative
    identity of an input is its SHA256, which is path-independent.
    """
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _frame(records: list[Any], model: type[Any]) -> pd.DataFrame:
    columns = list(model.model_fields)
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([r.model_dump() for r in records], columns=columns)


def _write_outputs(
    *,
    result: BulkEnsembleResult,
    output_root: Path,
    experiments_path: Path,
    config_path: Path | None,
    config: BulkEnsembleConfig,
    created_at: datetime,
) -> dict[str, Any]:
    hypotheses_frame = _frame(result.hypotheses, CompositionHypothesis)
    support_frame = _frame(result.experiment_support, ExperimentCompositionSupport)
    structures_frame = _frame(result.structures, BulkStructureRecord)
    issues_frame = _frame(result.issues, GenerationIssue)

    hypotheses_frame.to_csv(output_root / "composition_hypotheses.csv", index=False)
    hypotheses_frame.to_parquet(
        output_root / "composition_hypotheses.parquet", index=False
    )
    support_frame.to_csv(
        output_root / "experiment_composition_support.csv", index=False
    )
    support_frame.to_parquet(
        output_root / "experiment_composition_support.parquet", index=False
    )
    structures_frame.to_csv(output_root / "structures.csv", index=False)
    structures_frame.to_parquet(output_root / "structures.parquet", index=False)
    issues_frame.to_csv(output_root / "generation_issues.csv", index=False)

    families = Counter(r.family for r in result.structures)
    issue_codes = Counter(i.issue_code for i in result.issues)
    by_x = Counter(f"{r.target_x_Mo:.2f}" for r in result.structures)

    manifest: dict[str, Any] = {
        "generation_schema_version": GENERATION_SCHEMA_VERSION,
        "generated_at": created_at.isoformat(),
        "project_seed": config.project_seed,
        "config_path": (
            _portable_path(config_path) if config_path is not None else None
        ),
        "config_sha256": sha256_file(config_path) if config_path is not None else None,
        "config_schema_version": config.schema_version,
        "experiments_input_path": _portable_path(experiments_path),
        "experiments_input_sha256": sha256_file(experiments_path),
        "experiments_input_columns_read": [EXPERIMENT_ID_COLUMN],
        "n_experiments": len(result.experiment_ids),
        "n_composition_hypotheses": len(result.hypotheses),
        "n_deposit_candidate_compositions": sum(
            1 for h in result.hypotheses if h.is_deposit_candidate
        ),
        "n_experiment_composition_links": len(result.experiment_support),
        "n_structures": len(result.structures),
        "structures_by_family": dict(sorted(families.items())),
        "structures_by_target_x_Mo": dict(sorted(by_x.items())),
        "n_issues": len(result.issues),
        "issues_by_code": dict(sorted(issue_codes.items())),
        "package_versions": _package_versions(),
        "no_her_performance_labels_used": True,
        "composition_weighting_status": "unweighted",
        "uma_calculations_performed": False,
        "structures_dir": STRUCTURES_DIRNAME,
    }
    manifest["output_sha256"] = {
        name: sha256_file(output_root / name)
        for name in _TABLE_FILES
        if (output_root / name).is_file()
    }

    # Written last: the manifest is the completion marker for the contract.
    manifest_path(output_root).write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    return manifest
