from __future__ import annotations

"""Standalone, modular SED+FINE experiment lifecycle."""

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from lnl_toolbox.algorithms.fine import FINERegularizer
from lnl_toolbox.data import DataRequirements, DataRole
from lnl_toolbox.evaluation.classification import evaluate_classification
from lnl_toolbox.losses.torch_losses import CrossEntropyLoss
from lnl_toolbox.models.fine_cnn import FineSevenCNN
from lnl_toolbox.runtime import resolve_device, seed_everything
from lnl_toolbox.selectors.sed import (
    SelfAdaptiveClassSelector,
    SelfAdaptiveConfidenceReweighting,
)
from lnl_toolbox.training.checkpoint import (
    atomic_save,
    capture_rng_state,
    read_checkpoint,
    restore_rng_state,
)
from lnl_toolbox.training.experiment import build_model, build_optimizer
from lnl_toolbox.training.data_service import prepare_experiment_data
from lnl_toolbox.training.model_ema import ModelEMA
from lnl_toolbox.training.noisy_labels import (
    checkpoint_noise_metadata,
    effective_subset_actual_rate,
    noise_mode,
)
from lnl_toolbox.training.progress import standardize_epoch_row, write_training_curves_svg


def _build_fine_model(config: Mapping[str, Any], num_classes: int):
    """Build the standalone paper model without extending the main runner."""

    if str(config.get("name", "")).strip().lower() == "fine_seven_cnn":
        return FineSevenCNN(
            num_classes,
            base_width=int(config.get("base_width", 128)),
            dropout=float(config.get("dropout", 0.25)),
        )
    return build_model(config, num_classes)


@torch.inference_mode()
def _epoch_predictions(model, ema_model, loader, device, positions: Mapping[int, int], classes: int):
    # The official robust stage performs this no-grad snapshot while both
    # networks are still in train mode.  In particular, BatchNorm buffers are
    # allowed to follow the source implementation during the snapshot pass.
    model.train()
    ema_model.train()
    size = len(positions)
    probabilities = torch.zeros((size, classes), device=device)
    ema_probabilities = torch.zeros_like(probabilities)
    targets = torch.zeros(size, dtype=torch.long, device=device)
    for batch in loader:
        inputs = batch["input"].to(device, non_blocking=True)
        indices = [positions[int(value)] for value in batch["index"]]
        rows = torch.as_tensor(indices, dtype=torch.long, device=device)
        probabilities[rows] = torch.softmax(model(inputs), dim=1)
        ema_probabilities[rows] = torch.softmax(ema_model(inputs), dim=1)
        targets[rows] = batch["target"].to(device, non_blocking=True)
    return probabilities, ema_probabilities, targets


def _confidence_penalty(logits: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=1).clamp_min(1e-12)
    return (probabilities * probabilities.log()).sum(dim=1).mean()


def _train_warmup(model, ema, optimizer, loader, device) -> tuple[float, float]:
    model.train()
    loss_sum = correct = samples = 0.0
    for batch in loader:
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits, targets) + _confidence_penalty(logits)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ema.update(model)
        count = targets.numel()
        loss_sum += float(loss.detach()) * count
        correct += float(logits.argmax(1).eq(targets).sum())
        samples += count
    return loss_sum / samples, correct / samples


def _train_robust(
    model,
    ema,
    optimizer,
    loader,
    device,
    *,
    clean_by_index: Mapping[int, bool],
    pseudo_by_index: Mapping[int, int],
    weight_by_index: Mapping[int, float],
    regularizer: FINERegularizer,
    alpha: float,
) -> tuple[float, float]:
    model.train()
    loss_sum = correct = samples = 0.0
    for batch in loader:
        weak = batch["input"].to(device, non_blocking=True)
        strong = batch["strong_input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        indices = [int(value) for value in batch["index"]]
        clean = torch.as_tensor(
            [clean_by_index[index] for index in indices], dtype=torch.bool, device=device
        )
        pseudo = torch.as_tensor(
            [pseudo_by_index[index] for index in indices], dtype=torch.long, device=device
        )
        weights = torch.as_tensor(
            [weight_by_index[index] for index in indices], dtype=torch.float32, device=device
        )
        logits = model(weak)
        strong_logits = model(strong)
        clean_loss = (
            F.cross_entropy(logits[clean], targets[clean])
            if bool(clean.any())
            else logits.sum() * 0.0
        )
        ssl_loss = (F.cross_entropy(strong_logits, pseudo, reduction="none") * weights).mean()
        fine_loss = regularizer(
            logits,
            targets,
            rejected_mask=~clean,
            pseudo_labels=pseudo,
        )
        loss = clean_loss + float(alpha) * ssl_loss + fine_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ema.update(model)
        count = targets.numel()
        loss_sum += float(loss.detach()) * count
        correct += float(logits.argmax(1).eq(targets).sum())
        samples += count
    return loss_sum / samples, correct / samples


def run_fine_experiment(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    resume: str | Path | None = None,
    *,
    requirements: DataRequirements | None = None,
) -> Path:
    """Run the official warm-up -> SED/SCR -> FINE lifecycle."""

    config = deepcopy(config)
    seed = int(config.get("seed", 123))
    seed_everything(seed)
    device = resolve_device(str(config["trainer"].get("device", "auto")))
    run_dir = (
        Path(resume).resolve().parent
        if resume is not None
        else Path(output_dir or Path(config.get("output_root", "artifacts/runs")) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = None if resume is None else read_checkpoint(resume, "cpu")
    if checkpoint is not None and checkpoint.get("config") != config:
        raise ValueError("FINE resume configuration mismatch")
    if requirements is None:
        from lnl_toolbox.training.runners import resolve_data_requirements

        requirements = resolve_data_requirements(config, expected_runner="fine")

    prepared = prepare_experiment_data(
        config,
        requirements=requirements,
        run_dir=run_dir,
        seed=seed,
        checkpoint_payload=checkpoint,
    )
    prepared.enable_loader_reuse()
    num_classes = prepared.num_classes
    manifest, manifest_path = prepared.manifest, prepared.manifest_path
    noise_metadata = None
    if manifest is not None:
        assert manifest_path is not None
        noise_metadata = checkpoint_noise_metadata(
            manifest,
            manifest_path,
            run_dir,
            effective_subset_actual_rate(manifest, prepared.train_indices),
            mode=noise_mode(config),
        )
    loader_config = config["loader"]
    target_map = {
        int(index): int(target)
        for index, target in zip(prepared.train_indices, prepared.noisy_targets)
    }
    snapshot_dataset = prepared.dynamic_dataset(
        prepared.train_indices,
        views=("weak",),
        targets_by_index=target_map,
        training=True,
    )
    evaluation_batch_size = int(
        config.get("evaluation", {}).get("batch_size", loader_config["batch_size"])
    )
    test_loader = prepared.loader(DataRole.TEST, shuffle=False, batch_size=evaluation_batch_size)
    validation_loader = (
        prepared.validation_loader(shuffle=False, batch_size=evaluation_batch_size)
        if {
            DataRole.CLEAN_VALIDATION,
            DataRole.NOISY_VALIDATION,
        }.intersection(prepared.available_roles)
        else None
    )

    model_config = dict(config["model"])
    if str(model_config.get("name", "")).lower() == "feature_mlp" and "input_dim" not in model_config:
        if prepared.input_spec.feature_dim is None:
            raise ValueError("FINE feature_mlp requires a known feature dimension")
        model_config["input_dim"] = prepared.input_spec.feature_dim
    model = _build_fine_model(model_config, num_classes).to(device)
    optimizer_config = dict(config["optimizer"])
    fine_config = config["fine"]
    warmup_epochs = int(fine_config["warmup_epochs"])
    epochs = int(config["trainer"]["epochs"])
    if not 0 <= warmup_epochs <= epochs:
        raise ValueError("FINE warmup_epochs must be in [0, epochs]")
    optimizer_config["lr"] = float(fine_config.get("warmup_lr", optimizer_config["lr"]))
    optimizer = build_optimizer(model, optimizer_config)
    ema = ModelEMA(
        model,
        float(fine_config.get("ema_momentum", 0.95)),
        update_buffers=False,
    )
    ema.model.to(device)
    # ModelEMA intentionally defaults to eval mode for generic teacher use;
    # FINE's official ``model_ema`` remains in train mode during snapshots.
    ema.model.train()
    scs = SelfAdaptiveClassSelector(
        num_classes,
        float(fine_config.get("momentum_scs", 0.999)),
        quantile=float(fine_config.get("quantile", 0.8)) if fine_config.get("use_quantile", True) else None,
        maximum_threshold=float(fine_config.get("maximum_threshold", 0.95)) if fine_config.get("clip_threshold", True) else None,
    )
    scr = SelfAdaptiveConfidenceReweighting(
        num_classes, float(fine_config.get("momentum_scr", 0.99))
    )
    regularizer = FINERegularizer(
        beta=float(fine_config.get("beta", 0.001)),
        gamma=float(fine_config.get("gamma", 0.1)),
        probability_floor=float(fine_config.get("probability_floor", 1e-7)),
        seed=seed,
    )
    scheduler = None
    start_epoch = 0
    rows: list[dict[str, Any]] = []
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        ema.load_state_dict(checkpoint["ema"])
        scs.load_state_dict(checkpoint["scs"])
        scr.load_state_dict(checkpoint["scr"])
        regularizer.load_state_dict(checkpoint["regularizer"])
        restore_rng_state(checkpoint["rng_state"])
        start_epoch = int(checkpoint.get("schedule_epoch", checkpoint["completed_epoch"])) + 1
        rows = list(checkpoint.get("metrics", []))

    criterion = CrossEntropyLoss().to(device)
    positions = {int(index): position for position, index in enumerate(prepared.train_indices)}
    metrics_path = run_dir / "metrics.jsonl"
    if start_epoch >= warmup_epochs:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs - warmup_epochs),
            eta_min=float(config.get("scheduler", {}).get("eta_min", 5e-4)),
        )
        if checkpoint is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
    from lnl_toolbox.training.early_stopping import StageEarlyStopping, stage_epochs
    warmup_stopping = StageEarlyStopping(config, "fine.warmup_early_stopping", "validation_accuracy", run_dir=run_dir)
    main_stopping = StageEarlyStopping(config, "trainer.early_stopping", "validation_accuracy", run_dir=run_dir)
    if (warmup_stopping.enabled or main_stopping.enabled) and validation_loader is None:
        raise ValueError("FINE stage early stopping requires a validation split")
    warmup_stopping.replay(rows, phase="warmup")
    main_stopping.replay(rows, phase="robust")
    components = {"model": model, "ema": ema, "optimizer": optimizer}
    if warmup_stopping.stopped and start_epoch < warmup_epochs:
        warmup_stopping.restore_best(components)
    # Snapshot forwards use train-mode BatchNorm, as in the author's shuffled
    # train loader. Keep every sample and resolve predictions by stable index.
    snapshot_loader = prepared.loader_for_dataset(
        snapshot_dataset, shuffle=True, drop_last=False, stream=1000,
    )
    for epoch in stage_epochs(start_epoch, epochs, warmup_epochs, warmup_stopping, main_stopping):
        train_loader = prepared.loader(DataRole.TRAIN, epoch=epoch)
        snapshot_loader.generator.manual_seed(seed + epoch + 1000)
        if epoch == warmup_epochs:
            warmup_stopping.restore_best(components)
            for group in optimizer.param_groups:
                group["lr"] = float(config["optimizer"]["lr"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, epochs - warmup_epochs),
                eta_min=float(config.get("scheduler", {}).get("eta_min", 5e-4)),
            )
        if epoch < warmup_epochs:
            train_loss, train_accuracy = _train_warmup(model, ema, optimizer, train_loader, device)
            clean_ratio = 1.0
        else:
            probabilities, ema_probabilities, snapshot_targets = _epoch_predictions(
                model, ema.model, snapshot_loader, device, positions, num_classes
            )
            clean_mask = scs.select_epoch(probabilities, snapshot_targets)
            weights = scr.weights(ema_probabilities)
            pseudo = ema_probabilities.argmax(dim=1)
            clean_by_index = {index: bool(clean_mask[position]) for index, position in positions.items()}
            pseudo_by_index = {index: int(pseudo[position]) for index, position in positions.items()}
            weight_by_index = {index: float(weights[position]) for index, position in positions.items()}
            train_loss, train_accuracy = _train_robust(
                model,
                ema,
                optimizer,
                train_loader,
                device,
                clean_by_index=clean_by_index,
                pseudo_by_index=pseudo_by_index,
                weight_by_index=weight_by_index,
                regularizer=regularizer,
                alpha=float(fine_config.get("alpha", 1.0)),
            )
            clean_ratio = float(clean_mask.float().mean())
        row_values = {
            "epoch": len(rows) + 1, "schedule_epoch": epoch,
            "phase": "warmup" if epoch < warmup_epochs else "robust",
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "selected_ratio": clean_ratio,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        if validation_loader is not None:
            validation = evaluate_classification(model, validation_loader, criterion, device)
            row_values.update({
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
            })
        # Report each epoch for the paper's last-ten mean, never for selection.
        test = evaluate_classification(model, test_loader, criterion, device)
        row_values.update({"test_loss": test["loss"], "test_accuracy": test["accuracy"]})
        row = standardize_epoch_row(
            row_values, require_validation=validation_loader is not None
        )
        rows.append(row)
        metrics_path.write_text(
            "".join(json.dumps(value, sort_keys=True) + "\n" for value in rows),
            encoding="utf-8",
        )
        from lnl_toolbox.training.progress import emit_epoch_progress
        emit_epoch_progress(row, stage=row["phase"], epoch=epoch + 1 if epoch < warmup_epochs else epoch - warmup_epochs + 1,
                            total=warmup_epochs if epoch < warmup_epochs else epochs - warmup_epochs)
        if scheduler is not None:
            scheduler.step()
        atomic_save({
            "format_version": 1,
            "method": "fine_sed",
            "config": config,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "ema": ema.state_dict(),
            "scs": scs.state_dict(),
            "scr": scr.state_dict(),
            "regularizer": regularizer.state_dict(),
            "completed_epoch": len(rows) - 1, "schedule_epoch": epoch,
            "metrics": rows,
            "rng_state": capture_rng_state(),
            "noise": noise_metadata,
        }, run_dir / "last.pt")
        stopping = warmup_stopping if epoch < warmup_epochs else main_stopping
        stopping.observe(row, components)
    main_stopping.restore_best(components)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    if rows:
        write_training_curves_svg(rows, run_dir / "training_curves.svg")
    if not rows:
        raise ValueError("FINE requires at least one completed epoch for reporting")
    selected_best = main_stopping.enabled and main_stopping.counter.best is not None
    final_test = (
        evaluate_classification(model, test_loader, criterion, device)
        if selected_best
        else {"loss": rows[-1]["test_loss"], "accuracy": rows[-1]["test_accuracy"]}
    )
    tail = rows[-10:]
    final_row = {
        "event": "final",
        "completed_epochs": len(rows),
        "test_loss": final_test["loss"],
        "test_accuracy": final_test["accuracy"],
        "last_10_test_accuracy": sum(row["test_accuracy"] for row in tail) / len(tail),
        "epochs_averaged": len(tail),
        "selection_split": "validation" if selected_best else "none",
        "test_selection_leakage": False,
        "method": "fine_sed",
    }
    metrics_path.write_text(
        "".join(
            json.dumps(value, sort_keys=True) + "\n"
            for value in [*rows, final_row]
        ),
        encoding="utf-8",
    )
    return run_dir


__all__ = ["run_fine_experiment"]
