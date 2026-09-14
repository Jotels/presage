"""Shared Literal type aliases for UMA execution configuration.

Deliberately dependency-free (no torch/fairchem/ASE imports) so
`presage.config` can use these types for typed validation without pulling
heavy scientific libraries into a plain `config-show` invocation.

`OptimizerName` here is the single source of truth for which optimizers
the calculation engine (`presage.calc.engine`) actually implements --
`presage.config.RelaxationConfig.optimizer` reuses it so an invalid
configured optimizer is rejected at config-load time rather than at first
use.
"""

from __future__ import annotations

from typing import Literal

DeviceRequest = Literal["cpu", "cuda", "auto"]
ResolvedDevice = Literal["cpu", "cuda"]

InferenceSettingName = Literal["default", "batch", "turbo"]

# Must match presage.calc.engine._OPTIMIZER_CLASSES exactly.
OptimizerName = Literal["LBFGS", "FIRE"]
