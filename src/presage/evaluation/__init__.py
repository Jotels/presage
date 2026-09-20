"""Retrospective evaluation of the frozen PRESAGE descriptor library.

The only place in the project where an experimental outcome is read. It
imports nothing from the descriptor-construction modules and is imported by
none of them, so the "descriptors were frozen before outcomes" claim is a
property of the import graph, not just of the commit order.
"""

from __future__ import annotations

from presage.evaluation.outcomes import (
    Eta100Semantics,
    OutcomeSemanticsUndetermined,
    extract_outcomes,
)
from presage.evaluation.report import (
    FrozenInputError,
    load_evaluation_config,
    run_evaluation,
)

__all__ = [
    "Eta100Semantics",
    "FrozenInputError",
    "OutcomeSemanticsUndetermined",
    "extract_outcomes",
    "load_evaluation_config",
    "run_evaluation",
]
