from __future__ import annotations

"""Dedicated, resumable MC-LDCE lifecycle."""

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
import yaml

from lnl_toolbox.data import DataRequirements, DataRole
from lnl_toolbox.algorithms.mc_ldce import MCLDCEObjective
from lnl_toolbox.algorithms.pcse.volmin import (
    PaperVolMinTransition,
    build_paper_volmin_optimizer,
    paper_volmin_objective,
    validate_paper_volmin_transition,
)
from lnl_toolbox.estimators.mc_ldce import MCLDCEEstimator
from lnl_toolbox.evaluation.classification import evaluate_classification
from lnl_toolbox.losses.torch_losses import CrossEntropyLoss
from lnl_toolbox.models.feature_output import forward_with_features
from lnl_toolbox.noise.statistics import StatisticArtifact
from lnl_toolbox.noise.transition import TransitionArtifact
from lnl_toolbox.runtime import resolve_device, seed_everything
from lnl_toolbox.training.checkpoint import atomic_save, capture_rng_state, read_checkpoint, restore_rng_state
from lnl_toolbox.training.data_service import prepare_experiment_data
from lnl_toolbox.training.experiment import bind_model_input, build_optimizer, build_scheduler
from lnl_toolbox.training.progress import standardize_epoch_row, write_training_curves_svg
from lnl_toolbox.training.reproduction_data import build_reproduction_model
from lnl_toolbox.training.snapshots import FeatureSnapshot, collect_feature_snapshot


def _directory(config, output_dir, resume) -> Path:
    path = Path(resume).resolve().parent if resume else Path(output_dir or Path(config.get("output_root", "artifacts/runs")) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_epoch_metrics(rows: list[dict[str, Any]], path: Path) -> None:
    """Rewrite the complete epoch history for live WebUI reads and resume."""

    transition_rows = []
    if path.is_file():
        transition_rows = [row for line in path.read_text(encoding="utf-8").splitlines()
                           if line.strip() and (row := json.loads(line)).get("event") == "transition_epoch"]
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in transition_rows + rows),
        encoding="utf-8",
    )


def _transition(config, snapshot_hash: str) -> TransitionArtifact:
    value = dict(config["transition"])
    if value.get("artifact"):
        return TransitionArtifact.load(value["artifact"])
    if "matrix" not in value:
        raise ValueError("MC-LDCE requires transition.artifact or transition.matrix")
    return TransitionArtifact(value["matrix"], str(value.get("estimator", "known")), snapshot_hash, {"configured": True})


_LIFECYCLE_VERSION = 3


def _lifecycle(config: dict[str, Any]) -> dict[str, Any]:
    value = dict(config.get("mc_ldce", {}))
    version = int(value.get("lifecycle_version", _LIFECYCLE_VERSION))
    feature_mode = str(value.get("feature_mode", "joint")).lower()
    transition_model = str(value.get("transition_model", "separate")).lower()
    classifier_bias = bool(value.get("classifier_bias", False))
    if version != _LIFECYCLE_VERSION:
        raise ValueError(f"unsupported MC-LDCE lifecycle version: {version}")
    if feature_mode != "joint":
        raise ValueError("MC-LDCE requires joint CNN and centroid-risk training")
    if transition_model != "separate":
        raise ValueError("MC-LDCE requires a separate transition estimator model")
    if classifier_bias:
        raise ValueError("MC-LDCE paper objective requires classifier_bias=false")
    return {
        "lifecycle_version": version,
        "feature_mode": feature_mode,
        "transition_model": transition_model,
        "classifier_bias": classifier_bias,
    }


def _prepare_classifier(model: nn.Module) -> None:
    from lnl_toolbox.models.feature_output import _torchvision_resnet_classifier

    head_name = "classifier"
    classifier = getattr(model, head_name, None)
    if not isinstance(classifier, nn.Linear):
        head_name = "fc"
        classifier = _torchvision_resnet_classifier(model)
    if not isinstance(classifier, nn.Linear):
        raise TypeError("MC-LDCE requires a direct linear classifier")
    if classifier.bias is not None:
        replacement = nn.Linear(
            classifier.in_features,
            classifier.out_features,
            bias=False,
            device=classifier.weight.device,
            dtype=classifier.weight.dtype,
        )
        setattr(model, head_name, replacement)
    for parameter in model.parameters():
        parameter.requires_grad_(True)


def _estimate_volmin(config, model, loader, device, validation_loader=None, run_dir=None):
    value = dict(config["transition"])
    parameterization = dict(value["parameterization"])
    transition_model = PaperVolMinTransition(
        int(value["num_classes"]),
        initial_weight=float(parameterization["initial_weight"]),
        seed=int(parameterization["seed"]),
    ).to(device)
    optimizer = build_paper_volmin_optimizer(model, transition_model, value["optimizer"])
    scheduler_config = dict(value.get("scheduler", {}) or {})
    scheduler = None
    if str(scheduler_config.get("name", "none")).lower() == "multistep":
        scheduler = build_scheduler(optimizer, scheduler_config, int(value["epochs"]))
    elif str(scheduler_config.get("name", "none")).lower() != "none":
        raise ValueError("paper VolMin transition scheduler must be none or multistep")
    latest = {}
    from lnl_toolbox.training.early_stopping import StageEarlyStopping, forward_validation
    stopping = StageEarlyStopping(config, "transition.early_stopping", "validation_loss", mode="min", run_dir=run_dir)
    completed = 0
    for epoch in range(int(value["epochs"])):
        epoch_started = perf_counter()
        model.train()
        totals = {}
        samples = 0
        for batch in loader:
            logits = model(batch["input"].to(device)).to(torch.float64)
            objective, latest = paper_volmin_objective(
                logits, batch["target"].to(device), transition_model.matrix(),
                lambda_volume=float(value["lambda_volume"]),
                determinant_tolerance=float(value.get("determinant_tolerance", 1e-8)),
                condition_limit=float(value.get("condition_limit", 1e8)),
            )
            optimizer.zero_grad(set_to_none=True); objective.backward(); optimizer.step()
            count = int(batch["target"].numel())
            samples += count
            for key, metric in latest.items():
                totals[key] = totals.get(key, 0.0) + float(metric) * count
        if not samples:
            raise ValueError("MC-LDCE transition loader is empty")
        latest = {key: metric / samples for key, metric in totals.items()}
        if scheduler is not None:
            scheduler.step()
        completed = epoch + 1
        row = {"event": "transition_epoch", "stage": "transition", "epoch": completed,
               **latest, "transition_matrix": transition_model.matrix().detach().cpu().tolist(),
               "classifier_weight_decay": float(optimizer.param_groups[0]["weight_decay"]),
               "transition_weight_decay": float(optimizer.param_groups[1]["weight_decay"])}
        if run_dir is not None:
            with (Path(run_dir) / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        print(json.dumps({
            **row, "stage_epoch": completed, "total_epochs": int(value["epochs"]),
            "epoch_seconds": perf_counter() - epoch_started,
        }), flush=True)
        if stopping.enabled:
            validation = forward_validation(model, transition_model, validation_loader, device)
            if stopping.observe({"epoch": completed, **validation},
                                {"model": model, "transition": transition_model, "optimizer": optimizer}):
                break
    stopping.restore_best({"model": model, "transition": transition_model})
    matrix = transition_model.matrix()
    _, diagnostics = validate_paper_volmin_transition(
        matrix,
        determinant_tolerance=float(value.get("determinant_tolerance", 1e-8)),
        condition_limit=float(value.get("condition_limit", 1e8)),
    )
    return matrix.detach().cpu().numpy(), {
        "epochs": completed,
        "optimizer": dict(value["optimizer"]),
        "transition_weight_decay": 0.0,
        "scheduler": scheduler_config,
        "parameterization": parameterization,
        **latest,
        "determinant": diagnostics.determinant,
        "condition_number": diagnostics.condition_number,
    }


def run_mc_ldce_experiment(
    config: dict[str, Any], output_dir=None, resume=None, *,
    requirements: DataRequirements | None = None,
) -> Path:
    config = deepcopy(config)
    seed = int(config.get("seed", 1))
    seed_everything(seed)
    device = resolve_device(str(config.get("trainer", {}).get("device", "auto")))
    run_dir = _directory(config, output_dir, resume)
    if requirements is None:
        from lnl_toolbox.training.runners import resolve_data_requirements
        requirements = resolve_data_requirements(config, expected_runner="mc_ldce")
    prepared = prepare_experiment_data(
        config,
        requirements=requirements,
        run_dir=run_dir,
        seed=seed,
    )
    for section, values in (
        ("data", config["data"]),
        ("model", config["model"]),
        ("transition", config["transition"]),
        ("transition.model", config["transition"].get("model") or {}),
    ):
        for field in ("num_classes", "num_outputs"):
            if field in values and values[field] != prepared.num_classes:
                raise ValueError(
                    f"MC-LDCE {section}.{field}={values[field]!r} does not match "
                    f"the prepared dataset's {prepared.num_classes} classes"
                )
    supplied_transition = None
    transition_config = config["transition"]
    if resume is None and str(transition_config.get("estimator", "")).lower() != "paper_volmin":
        if transition_config.get("artifact"):
            supplied_transition = TransitionArtifact.load(transition_config["artifact"])
        elif "matrix" not in transition_config:
            raise ValueError("MC-LDCE requires transition.artifact or transition.matrix")
        matrix_shape = (
            supplied_transition.matrix.shape if supplied_transition is not None
            else np.asarray(transition_config["matrix"]).shape
        )
        if matrix_shape != (prepared.num_classes, prepared.num_classes):
            raise ValueError(f"MC-LDCE transition matrix shape {matrix_shape} does not match "
                             f"the prepared dataset's {prepared.num_classes} classes")
    prepared.loader_config = {**prepared.loader_config, "persistent_workers": True}
    train_loader = prepared.loader(DataRole.TRAIN, stream=21)
    snapshot_loader = prepared.loader(DataRole.TRAIN_EVAL, stream=22, shuffle=False)
    validation_loader = (
        prepared.loader(DataRole.CLEAN_VALIDATION, stream=23, shuffle=False)
        if DataRole.CLEAN_VALIDATION in prepared.available_roles
        else None
    )
    test_loader = prepared.loader(DataRole.TEST, stream=24, shuffle=False)
    lifecycle = _lifecycle(config)
    model = build_reproduction_model(
        bind_model_input(config["model"], prepared.input_spec),
        config["data"], prepared.num_classes,
    ).to(device)
    epochs = int(config["trainer"]["epochs"])
    criterion = CrossEntropyLoss().to(device)
    start_epoch = 0
    rows = []
    statistic = None
    if resume:
        payload = read_checkpoint(resume, device)
        if payload.get("method") != "mc_ldce" or payload.get("config") != config:
            raise ValueError("MC-LDCE resume identity mismatch")
        if payload.get("lifecycle_version") != _LIFECYCLE_VERSION:
            raise ValueError("MC-LDCE checkpoint predates joint CNN lifecycle")
        _prepare_classifier(model)
    elif str(config["transition"].get("estimator", "")).lower() == "paper_volmin":
        estimator_model = build_reproduction_model(
            bind_model_input(
                dict(config["transition"].get("model", {"name": "resnet18"})),
                prepared.input_spec,
            ),
            config["data"],
            prepared.num_classes,
        ).to(device)
        matrix, transition_metadata = _estimate_volmin(
            config, estimator_model, train_loader, device, validation_loader, run_dir
        )
        del estimator_model
        _prepare_classifier(model)
    else:
        warmup_epochs = int(config.get("warmup", {}).get("epochs", 0))
        warmup_optimizer = build_optimizer(model, config["optimizer"])
        from lnl_toolbox.training.early_stopping import StageEarlyStopping
        warmup_stopping = StageEarlyStopping(config, "warmup.early_stopping", "validation_accuracy", run_dir=run_dir)
        for warmup_epoch in range(warmup_epochs):
            model.train()
            for batch in train_loader:
                inputs, targets = batch["input"].to(device), batch["target"].to(device)
                loss = criterion(model(inputs), targets).mean()
                warmup_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                warmup_optimizer.step()
            if warmup_stopping.enabled:
                if validation_loader is None:
                    raise ValueError("warmup.early_stopping requires a validation split")
                score = evaluate_classification(model, validation_loader, criterion, device)
                if warmup_stopping.observe({"epoch": warmup_epoch + 1, "validation_accuracy": score["accuracy"]},
                                           {"model": model, "optimizer": warmup_optimizer}):
                    break
        warmup_stopping.restore_best({"model": model})
        _prepare_classifier(model)
    optimizer = build_optimizer(model, config["optimizer"])
    scheduler_config = dict(config.get("scheduler", {}) or {})
    scheduler = (
        None if str(scheduler_config.get("name", "none")).lower() == "linear_after"
        else build_scheduler(optimizer, scheduler_config, epochs)
    )
    if resume:
        model.load_state_dict(payload["model"]); optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None: scheduler.load_state_dict(payload["scheduler"])
        restore_rng_state(payload["rng_state"])
        start_epoch = int(payload["completed_epoch"]) + 1
        rows = list(payload.get("metrics", []))
        statistic = StatisticArtifact.load(run_dir / "statistic_artifact.npz")
        if statistic.artifact_hash != payload["statistic_hash"]:
            raise ValueError("MC-LDCE statistic resume mismatch")
    if statistic is None:
        snapshot = collect_feature_snapshot(model, snapshot_loader, device, dataset=prepared.dataset, split="train", feature_extractor=lambda current, inputs: forward_with_features(current, inputs).features)
        if str(config["transition"].get("estimator", "")).lower() == "paper_volmin":
            transition = TransitionArtifact(
                matrix,
                "paper_volmin",
                snapshot.snapshot_hash,
                transition_metadata,
            )
        else:
            transition = supplied_transition if supplied_transition is not None else _transition(config, snapshot.snapshot_hash)
        statistic = MCLDCEEstimator(**dict(config.get("statistics", {}))).estimate(snapshot, transition)
        snapshot.save(run_dir / "feature_snapshot.npz"); transition.save(run_dir / "transition_artifact.npz"); statistic.save(run_dir / "statistic_artifact.npz")
    objective = MCLDCEObjective(statistic)
    base_learning_rate = float(config["optimizer"]["lr"])
    decay_start = int(config.get("scheduler", {}).get("decay_start", epochs))
    metrics_path = run_dir / "metrics.jsonl"
    _write_epoch_metrics(rows, metrics_path)
    from lnl_toolbox.training.early_stopping import StageEarlyStopping
    stopping = StageEarlyStopping(config, "trainer.early_stopping", "validation_accuracy", run_dir=run_dir)
    stopping.replay(rows, completed=start_epoch)
    for epoch in range(start_epoch, epochs):
        if stopping.stopped:
            break
        epoch_started = perf_counter()
        if str(config.get("scheduler", {}).get("name", "none")).lower() == "linear_after":
            factor = 1.0 if epoch < decay_start else max(
                0.0, (epochs - epoch) / max(1, epochs - decay_start)
            )
            for group in optimizer.param_groups:
                group["lr"] = base_learning_rate * factor
        model.train(); total = correct = 0; loss_sum = 0.0
        for batch in train_loader:
            inputs, targets, indices = batch["input"].to(device), batch["target"].to(device), batch["index"].to(device)
            output = forward_with_features(model, inputs)
            loss = objective.compute(model=model, logits=output.logits, features=output.features, noisy_targets=targets, sample_indices=indices, base_loss=criterion, metadata={})
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            count = targets.numel(); total += count; loss_sum += float(loss.detach()) * count; correct += int(output.logits.argmax(1).eq(targets).sum())
        test = evaluate_classification(model, test_loader, criterion, device)
        row_values = {"epoch": epoch + 1, "train_loss": loss_sum / total, "train_accuracy": correct / total, "test_loss": test["loss"], "test_accuracy": test["accuracy"], "learning_rate": optimizer.param_groups[0]["lr"], "method": "mc_ldce"}
        if validation_loader is not None:
            validation = evaluate_classification(model, validation_loader, criterion, device)
            row_values.update({"validation_loss": validation["loss"], "validation_accuracy": validation["accuracy"]})
        row = standardize_epoch_row(row_values, require_validation=validation_loader is not None)
        rows.append(row)
        _write_epoch_metrics(rows, metrics_path)
        print(json.dumps({
            **row, "event": "epoch", "stage": "joint",
            "stage_epoch": epoch + 1, "total_epochs": epochs,
            "epoch_seconds": perf_counter() - epoch_started,
            **({"clean_validation_accuracy": validation["accuracy"]} if validation_loader is not None else {}),
        }), flush=True)
        if scheduler is not None: scheduler.step()
        atomic_save({"method": "mc_ldce", "lifecycle_version": lifecycle["lifecycle_version"], "config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": None if scheduler is None else scheduler.state_dict(), "completed_epoch": epoch, "metrics": rows, "statistic_hash": statistic.artifact_hash, "rng_state": capture_rng_state()}, run_dir / "last.pt")
        if stopping.observe(row, {"model": model, "optimizer": optimizer, "scheduler": scheduler}):
            break
    stopping.restore_best({"model": model})
    final_test = evaluate_classification(model, test_loader, criterion, device)
    final = {"event": "final", "method": "mc_ldce", "completed_epochs": len(rows),
             "test_loss": final_test["loss"], "test_accuracy": final_test["accuracy"],
             "selection_split": "validation" if stopping.enabled else None,
             "best_selection_accuracy": stopping.counter.best if stopping.enabled else None,
             "test_checkpoint": "trainer_early_stopping_best.pt" if stopping.enabled else "last.pt"}
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(final) + "\n")
    (run_dir / "final_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    if rows: write_training_curves_svg(rows, run_dir / "training_curves.svg")
    if rows:
        tail = rows[-10:]
        (run_dir / "summary.json").write_text(json.dumps({
            "method": "mc_ldce",
            "evaluation": "mean test accuracy over final up to 10 epochs of this run",
            "epochs_averaged": len(tail),
            "test_accuracy_mean": sum(row["test_accuracy"] for row in tail) / len(tail),
        }, indent=2), encoding="utf-8")
    return run_dir


__all__ = ["run_mc_ldce_experiment"]
