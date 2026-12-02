"""Dependency diagnostics for the Python library's training entry points."""

from importlib import import_module


def require_torch():
    try:
        return import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise ImportError(
            "This LNL Toolbox API requires PyTorch. Install the training extra "
            "('lnl-toolbox[train]' or '.[train]' from a checkout)."
        ) from exc
