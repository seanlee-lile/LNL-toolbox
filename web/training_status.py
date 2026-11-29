"""Read-only, best-effort training status for the local Web console."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml


@dataclass(frozen=True)
class TrainingContext:
    """Location and bounded identity inferred from one CLI argv."""

    run_dir: Path | None
    config_path: Path | None
    command_kind: str
    total_epochs: int | None
    total_steps: int | None = None


@dataclass(frozen=True)
class TrainingSnapshot:
    """A display-only view; it never controls the child training process."""

    state: str
    stage: str | None
    completed_epoch: int | None
    total_epochs: int | None
    source: str
    metrics: tuple[dict[str, Any], ...] = ()
    warning: str | None = None
    completed_step: int | None = None
    total_steps: int | None = None
    epoch_seconds: float | None = None
    eta_seconds: float | None = None
    estimated_total_seconds: float | None = None
    displayed_accuracy: float | None = None
    accuracy_split: str | None = None
    budget_scope: str | None = None
    fold_number: int | None = None
    total_folds: int | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["metrics"] = list(self.metrics)
        return value


def _option_value(command: Sequence[str], option: str) -> str | None:
    try:
        index = list(command).index(option)
    except ValueError:
        return None
    return command[index + 1] if index + 1 < len(command) else None


def _resolve_path(value: str | None, root: Path) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def _read_training_budget(config_path: Path | None) -> tuple[int | None, int | None]:
    if config_path is None or not config_path.is_file():
        return None, None
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None, None
    if not isinstance(raw, dict):
        return None, None
    trainer = raw.get("trainer")
    if isinstance(trainer, dict) and isinstance(trainer.get("max_steps"), int) and trainer["max_steps"] > 0:
        return None, trainer["max_steps"]
    if isinstance(trainer, dict) and isinstance(trainer.get("epochs"), int):
        return int(trainer["epochs"]), None
    # Multi-stage runners reuse ``epoch`` for each stage.  A single combined
    # total would make e.g. DivideMix main epoch 1 appear as 1/310, so it is
    # deliberately omitted until a runner publishes a stage-aware contract.
    return None, None


def infer_training_context(command: Sequence[str], root: str | Path) -> TrainingContext | None:
    """Infer only safe, explicit run locations from ``lnl run``/``resume``."""

    values = list(command)
    root_path = Path(root)
    if "resume" in values:
        index = values.index("resume")
        run_dir = _resolve_path(values[index + 1] if index + 1 < len(values) else None, root_path)
        return TrainingContext(run_dir=run_dir, config_path=None, command_kind="resume", total_epochs=None)
    if "run" not in values:
        return None
    config_path = _resolve_path(_option_value(values, "--config"), root_path)
    run_index = values.index("run")
    if config_path is None and run_index + 1 < len(values):
        candidate = values[run_index + 1]
        if not candidate.startswith("-"):
            config_path = _resolve_path(candidate, root_path)
    output_dir = _resolve_path(_option_value(values, "--output-dir"), root_path)
    total_epochs, total_steps = _read_training_budget(config_path)
    override = _option_value(values, "--epochs")
    if override is not None:
        try:
            total_epochs = int(override)
        except ValueError:
            pass
    return TrainingContext(
        run_dir=output_dir,
        config_path=config_path,
        command_kind="run",
        total_epochs=total_epochs,
        total_steps=total_steps,
    )


def _metric_rows(path: Path | None) -> tuple[list[dict[str, Any]], str | None]:
    if path is None:
        return [], None
    metrics_path = path / "metrics.jsonl"
    if not metrics_path.is_file():
        return [], None
    rows: list[dict[str, Any]] = []
    try:
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    except OSError as exc:
        return [], str(exc)
    return rows[-100:], None


def _structured_stdout(lines: Iterable[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("event"), str):
            rows.append(row)
    return rows[-100:]


def _stage(row: dict[str, Any]) -> str | None:
    phase = row.get("stage") or row.get("phase")
    if isinstance(phase, str) and phase:
        return phase
    event = row.get("event")
    if event == "warmup":
        return "warmup"
    if event == "epoch":
        return "main"
    if event == "final":
        return "completed"
    return str(event) if isinstance(event, str) else None


def training_snapshot(
    context: TrainingContext | None,
    *,
    lines: Iterable[str],
    running: bool,
    returncode: int | None,
    cancel_requested: bool,
) -> TrainingSnapshot | None:
    if context is None:
        return None
    rows, warning = _metric_rows(context.run_dir)
    stdout_rows = _structured_stdout(lines)
    source = "metrics" if rows else "stdout"
    if not rows:
        rows = stdout_rows
    latest = rows[-1] if rows else {}
    if not running and latest.get("event") == "final":
        latest = next(
            (row for row in reversed(rows[:-1])
             if isinstance(row.get("stage_epoch", row.get("epoch")), int)),
            latest,
        )
    progress = stdout_rows[-1] if stdout_rows else {}
    if (running and "stage_epoch" in progress
            and progress.get("epoch") == latest.get("epoch")
            and all(progress.get(key) == latest.get(key) for key in ("phase", "arm"))
            and (progress.get("event") == latest.get("event") or "event" not in latest)
            and (not latest.get("stage") or progress.get("stage") == latest["stage"])):
        latest = {**latest, **progress}
    stage = _stage(latest)
    epoch = latest.get("stage_epoch", latest.get("epoch"))
    if type(epoch) is int and "stage_epoch" not in latest and (
        latest.get("event") in {"stage1_epoch", "main_epoch", "diffusion_epoch"}
        or latest.get("phase") == "final_training"
    ):
        epoch += 1
    completed_epoch = epoch if type(epoch) is int and epoch > 0 else None
    completed_step = next((row["global_step"] for row in reversed(rows) if isinstance(row.get("global_step"), int)), None)
    if running:
        state = "running"
    elif cancel_requested:
        state = "cancelled"
    elif returncode == 0:
        state = "completed"
    elif returncode is not None:
        state = "failed"
    else:
        state = "starting"
    def finite(value: Any) -> float | None:
        if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
        return None

    seconds = finite(latest.get("epoch_seconds"))
    stated_total = latest.get("total_epochs")
    total = stated_total if isinstance(stated_total, int) and stated_total > 0 else context.total_epochs
    stage_epoch = latest.get("stage_epoch")
    eta = (
        seconds * (total - stage_epoch)
        if running and seconds is not None and seconds > 0 and isinstance(total, int)
        and isinstance(stage_epoch, int) and 0 < stage_epoch < total
        else None
    )
    estimated_total = None
    steps_per_epoch = latest.get("epoch_steps")
    total_steps = latest.get("total_steps", context.total_steps)
    if seconds is not None and seconds > 0:
        if type(total_steps) is int and total_steps > 0 and type(steps_per_epoch) is int and steps_per_epoch > 0:
            estimated_total = seconds * total_steps / steps_per_epoch
        elif total_steps is None and type(total) is int and total > 0:
            estimated_total = seconds * total
    accuracy_split, accuracy = None, None
    for split in ("clean_validation", "noisy_validation", "validation", "test"):
        accuracy = finite(latest.get(split + "_accuracy"))
        if accuracy is not None:
            selection = latest.get("selection_split")
            accuracy_split = (selection if split == "validation" and selection in
                              {"clean_validation", "noisy_validation"} else split)
            break
    if accuracy is None:
        accuracy = finite(latest.get("revised_noisy_validation_accuracy"))
        if accuracy is not None:
            accuracy_split = "noisy_validation"
    return TrainingSnapshot(
        state=state,
        stage=stage,
        completed_epoch=completed_epoch,
        total_epochs=total,
        source=source if rows else "process",
        metrics=tuple(rows),
        warning=warning,
        completed_step=completed_step,
        total_steps=context.total_steps,
        epoch_seconds=seconds,
        eta_seconds=eta,
        estimated_total_seconds=estimated_total,
        displayed_accuracy=accuracy,
        accuracy_split=accuracy_split,
        budget_scope="stage" if type(stated_total) is int and type(stage_epoch) is int else
                     "run" if context.total_epochs is not None or context.total_steps is not None else None,
        fold_number=(latest["fold_index"] + 1 if type(latest.get("fold_index")) is int else None),
        total_folds=latest.get("total_folds"),
    )
