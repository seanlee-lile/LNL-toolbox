"""Generic per-batch sample-selection components."""

from lnl_toolbox._optional import require_torch as _require_torch

_require_torch()

from .base import (
    SelectionInput,
    SelectionResult,
    Selector,
    validate_selection_input,
    validate_selection_result,
)
from .basic import AllSelector, SmallLossSelector
from .history import (
    IndexedHistory,
    IndexedTensorHistory,
    LossHistory,
    SelectionHistory,
)
from .schedules import (
    ConstantKeepRateSchedule,
    KeepRateSchedule,
    LinearKeepRateSchedule,
    build_keep_rate_schedule,
)

__all__ = [
    "AllSelector",
    "ConstantKeepRateSchedule",
    "KeepRateSchedule",
    "IndexedHistory",
    "IndexedTensorHistory",
    "LossHistory",
    "LinearKeepRateSchedule",
    "SelectionInput",
    "SelectionResult",
    "SelectionHistory",
    "Selector",
    "SmallLossSelector",
    "build_keep_rate_schedule",
    "validate_selection_input",
    "validate_selection_result",
]
