# PRESAGE UMA Execution Contract

This document describes the local UMA calculation execution layer added in
PR2 (`src/presage/structures/`, `src/presage/calc/`, `src/presage/uma/`):
how structures and calculations are identified, what a calculation
produces, and the scientific boundaries of UMA task names. It does not
implement any downstream science (structure generation, descriptors,
formation energies, scoring) -- that is explicitly out of scope; see
"Scope" below.

## FAIR Chemistry / UMA API used

```python
from fairchem.core import pretrained_mlip, FAIRChemCalculator

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1",
    device=...,  # "cpu" or "cuda"
    inference_settings=...,  # "default" | "batch" | "turbo"
)
calculator = FAIRChemCalculator(predictor, task_name="omat")
```

PRESAGE's checkpoint is **`uma-s-1p2p1`** (the patched UMA-S 1.2.1
checkpoint) -- not `uma-s-1p2`, which some FAIR documentation examples
still show. This is intentional; do not "correct" it.

## Task semantics -- read before comparing energies across tasks

UMA tasks correspond to **different DFT/training domains and levels of
theory**, not just different structure types passed through the same
physics:

- `omat` -- the inorganic bulk/materials task (OMat24-trained regime).
- `oc25` -- the electrochemical catalyst/interface task (OC25-trained
  regime). PR2 wires up task selection for `oc25` but does not run any
  OC25 science calculation.

**Energies computed under different UMA tasks must never be casually
subtracted from each other.** A formation energy, surface energy, or any
other differenced quantity must use internally consistent task/reference
calculations -- e.g. all-`omat` or all-`oc25`, not a mix.

**OMat/UMA total energies are not directly interchangeable with Materials
Project (MP) energies or references.** UMA/OMat24 and MP use different DFT
settings (pseudopotentials, +U corrections, exchange-correlation
functional details); do not substitute one for the other without an
explicit, documented reference-energy reconciliation.

Any future formation energy / energy-above-hull / convex-hull quantity
will need an explicitly chosen UMA/OMat-compatible reference scheme
(elemental references computed with the same checkpoint and task, a
documented correction scheme, etc.). **PR2 does not implement formation
energies or hull calculations** -- that reference scheme is a deliberate
future design decision, not an oversight.

## Structure identity

A structure ID is the SHA256 digest of a canonical JSON serialization of:

- ordered atomic numbers (species, in the given order)
- positions (Angstrom)
- the 3x3 cell (Angstrom)
- PBC flags
- supported constraints (currently only `FixAtoms`, by atom-index set)

Floating-point values are rounded to a fixed precision
(`STRUCTURE_ID_PRECISION_A = 1e-8` Angstrom,
`src/presage/structures/identity.py`) before hashing, so float-repr noise
never changes an ID.

**This is an exact-representation ID, not a symmetry/deduplication
fingerprint.** Two structures that are crystallographically equivalent but
differ by atom reordering, a rigid translation, or a symmetry-equivalent
cell choice are *not* required to share a structure ID, and generally will
not. Deduplicating physically-equivalent-but-differently-represented
structures is a distinct problem left to a later PR (e.g. a symmetry-aware
fingerprint built on top of this exact ID).

Only `ase.constraints.FixAtoms` is supported. Any other constraint type
raises `UnsupportedConstraintError` rather than being silently dropped --
this matters because later surface-slab structures will likely fix bottom
layers, and a silently-dropped constraint would corrupt that physics
without any visible error.

## Calculation identity

A `CalculationSpec` (`src/presage/calc/spec.py`) captures exactly the
scientifically relevant inputs: schema version, structure ID, checkpoint,
task name, calculation mode, inference settings, optimizer, `fmax_eV_per_A`,
and `max_steps`. Its `calculation_id` is the SHA256 digest of a canonical
JSON serialization of those fields.

**Execution device (CPU vs. CUDA) is deliberately excluded from
`CalculationSpec`, and therefore never changes `calculation_id`.** The
scientific calculation is the same regardless of which hardware runs it;
device is recorded as execution provenance on the `CalculationResult`
(`requested_device`, `resolved_device`), not as part of scientific
identity. Output directory, timestamp, and hostname are excluded from
identity for the same reason -- they are not scientific inputs.

The calculation ID *does* change if any of the following change: structure,
checkpoint, task, calculation mode, inference settings (since
`inference_settings` can alter numerical inference, e.g. `turbo`'s TF32),
`fmax_eV_per_A`, optimizer, or `max_steps`.

## Calculation modes

- `single_point` -- no geometry optimization; energy, forces, and stress
  (where the calculator supports it) at the given structure.
- `relax_positions` -- fixed simulation cell; optimize atomic positions
  only; honors `FixAtoms`.
- `relax_cell` -- optimize positions and cell together, via ASE's
  `FrechetCellFilter`; honors `FixAtoms`.

The default/only supported optimizer in PR2 is ASE `LBFGS` (the currently
installed ASE, 3.29.0, has no specific reason to prefer `FIRE`; `FIRE` is
also wired up as a named option but not the PRESAGE default). No custom
optimization algorithm is implemented.

## Units

- positions / cell: **Angstrom**
- energy: **eV**
- forces: **eV/Angstrom**
- stress: **eV/Angstrom^3**, ASE's conventional 6-component Voigt ordering:
  `(xx, yy, zz, yz, xz, xy)`
- volume: **Angstrom^3**
- time: **seconds**

No implicit energy-scale conversions are performed anywhere in this layer.

## Device policy

- Local Mac execution: **CPU only**.
- Future HPC execution: **CUDA**.
- `auto` selects CUDA if `torch.cuda.is_available()`, else CPU.
- **Apple MPS/Metal is intentionally not supported or advertised.**
  Explicitly requesting `cuda` on a machine without CUDA raises a clear
  `DeviceUnavailableError` rather than silently falling back to MPS or CPU.

## Inference settings

FAIR's built-in named presets are used as-is (`default`, `batch`, `turbo`);
PRESAGE does not construct a custom `InferenceSettings` object in PR2.
PRESAGE's configuration default is **`batch`**, because later structure
ensembles will be heterogeneous in composition (and potentially task),
and `batch` keeps FAIR's MOLE experts unmerged for that case. `turbo`
enables TF32 (FAIR's own tradeoff, not something PRESAGE adds); `default`
and `batch` do not.

## Output directory contract

```
<output_root>/<calculation_id>/
    spec.json              # CalculationSpec (authoritative)
    input_structure.json   # PortableStructure, input (authoritative)
    input.extxyz           # convenience/interop only
    result.json             # CalculationResult (authoritative)
    final_structure.json    # PortableStructure, final (authoritative; if any)
    final.extxyz             # convenience/interop only
    trajectory.extxyz        # relaxations only; convenience/interop only
```

The `.json` files are the authoritative record; `.extxyz` files are
human-readable/interoperable convenience artifacts and are never relied on
as the sole source of truth for reconstruction.

If `<output_root>/<calculation_id>/result.json` already exists, PRESAGE
refuses to overwrite it unless `force=True` (CLI: `--force`) is passed.
Failed calculations are written the same way as successful ones (status
`"failed"`, with `error_type`/`error_message` populated and no fabricated
scientific outputs) so a single failure never corrupts or blocks unrelated
calculations.

PRESAGE refuses to write calculation outputs anywhere under a directory
named `catbot_legacy_data` (`presage.calc.io.assert_safe_output_root`).

## Scope

PR2 is the execution contract, not the science built on top of it. It
deliberately does **not** implement: bath-to-solid composition mapping,
SQS/ordered/amorphous structure generation, surfaces, defects, adsorbates,
descriptor calculations, formation energies, energy-above-hull, scoring,
retrospective eta_100 evaluation, Bayesian optimization, or HPC/Slurm
scripts. Those are later PRs, built on top of `CalculationSpec` /
`CalculationResult` / the output directory contract defined here.
