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
