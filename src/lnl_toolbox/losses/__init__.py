from importlib import import_module
from importlib.util import find_spec

from .numpy_losses import cross_entropy, generalized_cross_entropy
from lnl_toolbox._optional import require_torch

__all__ = ["cross_entropy", "generalized_cross_entropy"]
_TORCH_EXPORTS = (
    "CrossEntropyLoss", "GeneralizedCrossEntropyLoss", "NormalizedCrossEntropyLoss",
    "MeanAbsoluteErrorLoss", "ReverseCrossEntropyLoss", "ActivePassiveLoss",
    "validate_per_sample_loss", "loss_for_all_targets",
)
# Preserve the existing wildcard surface without loading Torch for NumPy users.
if find_spec("torch") is not None:
    __all__ += list(_TORCH_EXPORTS)


def __getattr__(name):
    if name not in _TORCH_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    require_torch()
    value = getattr(import_module(".torch_losses", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_TORCH_EXPORTS))
