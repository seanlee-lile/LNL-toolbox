"""Extensible research toolbox with optional noisy-label-learning plugins."""

from importlib import import_module

_EXPORTS = {
    "Batch": ".core",
    "ExperimentContext": ".core",
    "RunState": ".core",
    "StepResult": ".core",
    "Registry": ".registry",
}
__all__ = list(_EXPORTS)
__version__ = "0.1.0"


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())
