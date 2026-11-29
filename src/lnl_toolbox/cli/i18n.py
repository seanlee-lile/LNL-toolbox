"""Persistent language preference for guided terminal commands."""

from __future__ import annotations

from contextvars import ContextVar
import os
from pathlib import Path


_active_language = ContextVar("lnl_cli_language", default=None)


def preference_path() -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "lnl-toolbox" / "language"


def save_language(value: str) -> None:
    if value not in {"zh", "en"}:
        raise ValueError("language must be zh or en")
    path = preference_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value + "\n", encoding="utf-8")


def text(zh: str, en: str) -> str:
    value = _active_language.get()
    if value is None:
        try:
            value = preference_path().read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            value = "zh"
    return en if value == "en" else zh


def select_language(value: str | None):
    return _active_language.set(value)


def reset_language(token) -> None:
    _active_language.reset(token)
