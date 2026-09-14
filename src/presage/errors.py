"""Shared PRESAGE exception types used across the structure, calculation,
and UMA execution layers."""

from __future__ import annotations


class PresageError(Exception):
    """Base class for PRESAGE-specific errors."""


class UnsupportedConstraintError(PresageError):
    """Raised when an ASE Atoms object carries a constraint type PRESAGE's
    structure representation does not support (only ``FixAtoms`` is
    supported in PR2). PRESAGE never silently discards constraints."""


class CalculationAlreadyExistsError(PresageError):
    """Raised when writing calculation outputs would overwrite a completed
    result for the same calculation ID without ``force=True``."""


class UnsafeOutputRootError(PresageError):
    """Raised when an output root would write into the read-only legacy
    CatBot data tree."""


class DeviceUnavailableError(PresageError):
    """Raised when an explicitly requested execution device (e.g. CUDA) is
    not available on the current machine."""


class InvalidDeviceError(PresageError):
    """Raised when a device request is not one of "cpu", "cuda", "auto" --
    in particular, Apple MPS/Metal or any other arbitrary string. Runtime
    validation, not just a type hint: callers may pass an unchecked string
    (e.g. from the CLI or a future batch driver)."""


class InvalidInferenceSettingsError(PresageError):
    """Raised when an inference-settings name is not one of FAIR's named
    presets ("default", "batch", "turbo")."""


class CalculationIntegrityError(PresageError):
    """Raised when objects that must refer to the same scientific
    calculation/structure do not actually agree -- e.g. a `CalculationSpec`
    built from one structure is about to be executed against a different
    `Atoms` object, or a `CalculationResult` being serialized does not
    match the `CalculationSpec`/structures it is being written alongside.
    This is a provenance/programming integrity error, not a scientific
    model failure, and is never downgraded into a `status="failed"`
    `CalculationResult`."""
