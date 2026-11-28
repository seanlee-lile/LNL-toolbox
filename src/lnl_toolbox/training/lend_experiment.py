from __future__ import annotations

"""CIFAR assembly and strict epoch-boundary lifecycle for LEND."""

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Mapping

import torch
import numpy as np
import yaml

from lnl_toolbox.algorithms.lend import LENDAlgorithm, LENDConfig
from lnl_toolbox.core import Batch, ExperimentContext, RunState
from lnl_toolbox.data import DataRequirements, DataRole
from lnl_toolbox.losses.torch_losses import validate_per_sample_loss
from lnl_toolbox.models.feature_output import forward_with_features
from lnl_toolbox.plugins.builtin import build_builtin_loss
from lnl_toolbox.runtime import resolve_device, seed_everything
from lnl_toolbox.training.checkpoint import (
    capture_rng_state, load_checkpoint, read_checkpoint, restore_rng_state, save_checkpoint,
)
from lnl_toolbox.training.experiment import (
    _environment, _resolved_noise_config,
    bind_model_input, build_model, build_optimizer, build_scheduler,
)
from lnl_toolbox.training.data_service import prepare_experiment_data
from lnl_toolbox.training.noisy_labels import (
    checkpoint_noise_metadata, effective_subset_actual_rate, noise_mode,
)


@torch.inference_mode()
def _evaluate(model, loader, criterion, device: torch.device) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    samples = 0
    for raw in loader:
        inputs = raw["input"].to(device, non_blocking=True)
        targets = raw["target"].to(device, non_blocking=True)
        logits = model(inputs)
        count = int(targets.numel())
        per_sample = validate_per_sample_loss(criterion(logits, targets), count)
        loss_sum += float(per_sample.sum().item())
        correct += int((logits.argmax(1) == targets).sum().item())
        samples += count
    if samples == 0:
        raise RuntimeError("LEND evaluation split is empty")
    return {"loss": loss_sum / samples, "accuracy": correct / samples,
            "samples": float(samples)}


def _evaluate_test_curve(model, loader, criterion, device: torch.device) -> dict[str, float]:
    """Record test metrics without advancing training or loader random state."""
    rng = capture_rng_state()
    generator = getattr(loader, "generator", None)
    loader_rng = None if generator is None else generator.get_state()
    was_training = model.training
    try:
        return _evaluate(model, loader, criterion, device)
    finally:
        restore_rng_state(rng)
        if generator is not None:
            generator.set_state(loader_rng)
        model.train(was_training)


def _resume_noise_spec(noise: Mapping[str, Any]) -> dict[str, Any]:
    keys = {"name", "rate", "seed", "sampling", "rng", "manifest",
            "manifest_sha256", "manifest_filename", "validation_targets"}
    return {key: noise[key] for key in keys if key in noise}


def _validate_resume_config(current: Mapping[str, Any], saved: Mapping[str, Any]) -> None:
    if LENDConfig.from_mapping(current).identity() != LENDConfig.from_mapping(saved).identity():
        raise ValueError("Resume configuration changed LEND settings")
    for key in ("seed", "data", "model", "loss", "optimizer", "scheduler", "loader", "evaluation"):
        if current.get(key) != saved.get(key):
            raise ValueError(f"Resume configuration changed {key}")
    current_trainer = dict(current.get("trainer", {}))
    saved_trainer = dict(saved.get("trainer", {}))
    if current_trainer != saved_trainer:
        raise ValueError("Resume configuration changed trainer settings")
    if _resume_noise_spec(current["noise"]) != _resume_noise_spec(saved["noise"]):
        raise ValueError("Resume configuration changed noise settings")
    if LENDConfig.from_mapping(current).epochs < LENDConfig.from_mapping(saved).epochs:
        raise ValueError("LEND resume cannot reduce the epoch target")


def _weight_diagnostics(weights: torch.Tensor, targets: torch.Tensor,
                        num_classes: int) -> dict[str, Any]:
    """Epoch-wide detached statistics, not averages of batch quantiles."""
    weights = weights.detach().cpu().to(torch.float64)
    targets = targets.detach().cpu().to(torch.int64)
    quantiles = torch.quantile(weights, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=weights.dtype))
    classwise = torch.zeros(num_classes, dtype=weights.dtype).scatter_add_(0, targets, weights)
    return {
        "sample_weight_mean": float(weights.mean()),
        "sample_weight_median": float(quantiles[2]),
        "sample_weight_min": float(weights.min()),
        "sample_weight_max": float(weights.max()),
        "weight_quantiles": dict(zip(("p10", "p25", "p50", "p75", "p90"), quantiles.tolist())),
        "effective_weight_sum": float(weights.sum()),
        "classwise_weight_sum": classwise.tolist(),
    }


def run_lend_experiment(config: dict[str, Any], output_dir: str | Path | None = None,
                        resume: str | Path | None = None, *,
                        requirements: DataRequirements | None = None) -> Path:
    """Run the paper-oriented, online LEND workflow."""

    config = deepcopy(config)
    if str(config.get("evaluation", {}).get("selection_split", "validation")).lower() == "none":
        # No validation labels are consumed; canonicalize before resume identity checks.
        config["noise"]["validation_targets"] = "none"
    method_config = LENDConfig.from_mapping(config)
    config["lend"]["implementation_variant"] = method_config.implementation_variant
    config["lend"]["implementation_metadata"] = method_config.implementation_metadata()
    author = method_config.implementation_variant == "author_release"
    seed = int(config.get("seed", 1))
    epochs = method_config.epochs
    seed_everything(seed)
    device = resolve_device(config.get("trainer", {}).get("device", "auto"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if resume is not None:
        run_dir = Path(resume).resolve().parent
    elif output_dir is not None:
        run_dir = Path(output_dir).resolve()
    else:
        run_dir = Path(config.get("output_root", "artifacts/runs")) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = None
    if resume is not None:
        checkpoint_payload = read_checkpoint(resume, "cpu")
        saved_config = checkpoint_payload.get("config")
        if not isinstance(saved_config, Mapping):
            raise ValueError("LEND checkpoint is missing resolved config")
        _validate_resume_config(config, saved_config)

    data_config = config["data"]
    validation_size = int(data_config.get("validation_size", 0))
    selection_split = str(config.get("evaluation", {}).get("selection_split", "validation")).lower()
    if selection_split not in {"validation", "none"}:
        raise ValueError("LEND selection_split must be validation or none; test-based selection is forbidden")
    uses_validation = selection_split == "validation"
    if uses_validation and validation_size <= 0:
        raise ValueError("LEND requires a non-empty noisy validation split")
    if not uses_validation and validation_size != 0:
        raise ValueError("LEND final-epoch reporting requires validation_size=0")
    if not uses_validation and config.get("lend", {}).get("training", {}).get("early_stopping", False):
        raise ValueError("LEND validation early stopping requires a validation split")
    if uses_validation and str(config["noise"].get("validation_targets", "")).lower() != "noisy":
        raise ValueError("LEND best-checkpoint selection requires noisy validation targets")
    if requirements is None:
        from lnl_toolbox.training.runners import resolve_data_requirements
        requirements = resolve_data_requirements(config, expected_runner="lend")
    prepared = prepare_experiment_data(
        config,
        requirements=requirements,
        run_dir=run_dir, seed=seed, checkpoint_payload=checkpoint_payload,
    )
    prepared.loader_config = {**prepared.loader_config, "persistent_workers": True}
    train_loader = prepared.loader(DataRole.TRAIN)
    dataset_name, num_classes = prepared.dataset, prepared.num_classes
    manifest, manifest_path = prepared.manifest, prepared.manifest_path
    if manifest is None or manifest_path is None:
        raise ValueError("LEND requires a noisy-label manifest")
    batch_size = int(config["loader"]["batch_size"])
    drop_last = bool(config["loader"].get("drop_last", False))
    remainder = len(prepared.train_indices) % batch_size
    if len(prepared.train_indices) <= method_config.k or (not drop_last and 0 < remainder <= method_config.k):
        raise ValueError("LEND final partial training batch must satisfy B > k")
    validation_loader = prepared.loader(DataRole.NOISY_VALIDATION, shuffle=False) if uses_validation else None
    test_loader = prepared.loader(DataRole.TEST, shuffle=False)
    effective_rate = effective_subset_actual_rate(manifest, prepared.train_indices)
    effective_validation_rate = prepared.realized_noise_rate(DataRole.NOISY_VALIDATION) if uses_validation else None
    noise_metadata = checkpoint_noise_metadata(
        manifest, manifest_path, run_dir, effective_rate, mode=noise_mode(config),
        validation_targets="noisy" if uses_validation else "none", effective_validation_rate=effective_validation_rate,
    )
    config["noise"] = _resolved_noise_config(config["noise"], noise_metadata)

    model = build_model(bind_model_input(config["model"], prepared.input_spec), num_classes)
    if not callable(getattr(model, "forward_with_features", None)):
        raise ValueError("LEND model must support forward_with_features()")
    # Runtime shape proof before any training or checkpoint mutation.
    probe_loader = prepared.loader(DataRole.TRAIN, shuffle=False,
                                   batch_size=min(batch_size, len(prepared.train_indices)))
    probe = next(iter(probe_loader))
    model.to(device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        probe_output = forward_with_features(model, probe["input"].to(device))
    model.train(was_training)
    if probe_output.features.ndim != 2 or probe_output.features.shape[0] != probe["input"].shape[0]:
        raise ValueError("LEND model embedding must have shape [B,D]")
    optimizer = build_optimizer(model, config["optimizer"])
    scheduler = build_scheduler(optimizer, config.get("scheduler"), epochs)
    criterion = build_builtin_loss({"name": "ce"}).to(device)
    algorithm = LENDAlgorithm(
        model=model, optimizer=optimizer, loss=criterion, device=device,
        method_config=method_config,
        canonical_global_indices=torch.as_tensor(prepared.train_indices, dtype=torch.int64),
        num_classes=num_classes,
    )
    algorithm.setup(ExperimentContext(run_dir, config, seed))
    state = RunState(phase="training")
    completed_epoch = best_epoch = -1
    best_accuracy = float("-inf") if uses_validation else None
    if resume is not None:
        state, completed_epoch, checkpoint_payload = load_checkpoint(
            resume, algorithm, device, scheduler=scheduler
        )
        history = algorithm.private_state.history
        if bool(history.initialized.any()) and int(history.last_updated_epoch.max()) > completed_epoch:
            raise ValueError("LEND history contains updates beyond the completed epoch")
        best_epoch = int(checkpoint_payload["best_epoch"])
        best_accuracy = float(checkpoint_payload["best_validation_accuracy"]) if uses_validation else None
        if completed_epoch + 1 >= epochs:
            return run_dir

    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (run_dir / "environment.json").write_text(json.dumps(_environment(seed, device), indent=2), encoding="utf-8")
    (run_dir / "noise_summary.json").write_text(json.dumps(noise_metadata, indent=2), encoding="utf-8")
    corruption = {int(index): bool(value) for index, value in zip(manifest.global_indices, [] if manifest.clean_targets is None else manifest.corruption_mask)}
    clean_target = {int(index): int(value) for index, value in zip(manifest.global_indices, [] if manifest.clean_targets is None else manifest.clean_targets)}
    metrics_path = run_dir / "metrics.jsonl"
    from lnl_toolbox.training.early_stopping import StageEarlyStopping
    stopping = StageEarlyStopping(config, "lend.training.early_stopping", "validation_accuracy", run_dir=run_dir)
    stopping.replay_file(metrics_path, event="epoch", completed=completed_epoch + 1)
    actual_epochs = completed_epoch + 1
    with metrics_path.open("a", encoding="utf-8") as metrics_file:
        for epoch in range(completed_epoch + 1, epochs):
            if stopping.stopped:
                break
            state.cycle = epoch
            algorithm.on_cycle_start(state)
            totals: dict[str, float] = {}
            samples = selected_total = oracle_clean_selected = 0.0
            oracle_clean_observed = oracle_diluted_correct = 0.0
            oracle_current_correct = neighbor_correct = neighbor_count = 0
            label_counts = np.zeros(num_classes, dtype=np.int64)
            classwise_selected = np.zeros(num_classes, dtype=np.int64)
            epoch_weights, epoch_targets = [], []
            fallback_batches = 0
            train_loader.generator.manual_seed(prepared.seed + epoch)
            for raw_batch in train_loader:
                result = algorithm.step(Batch(raw_batch), state)
                count = result.metrics["samples"]
                samples += count
                selected = result.metrics.get("selected_samples", 0.0)
                selected_total += selected
                if author:
                    epoch_weights.append(result.metadata["sample_weights"])
                    epoch_targets.append(raw_batch["target"].detach().cpu())
                    fallback_batches += int(result.metrics["propagation_fallback"])
                else:
                    classwise_selected += np.bincount(
                        raw_batch["target"].detach().cpu()[result.metadata["selected_mask"]].numpy(),
                        minlength=num_classes,
                    )
                    oracle_clean_selected += sum(
                        not corruption[int(index)] for index in result.metadata["selected_indices"].tolist()
                        if corruption
                    )
                batch_indices = result.metadata["batch_indices"].tolist()
                oracle_clean_observed += sum(not corruption[int(index)] for index in batch_indices if corruption)
                history_predictions = result.metadata["history_values"].argmax(dim=1).tolist()
                label_counts += np.bincount(history_predictions, minlength=num_classes)
                if clean_target:
                    clean_batch = torch.tensor([clean_target[int(index)] for index in batch_indices])
                    current_predictions = result.metadata["diluted_labels"].argmax(dim=1)
                    oracle_current_correct += int((current_predictions == clean_batch).sum())
                    neighbor_mask = result.metadata["neighbor_mask"]
                    neighbor_count += int(neighbor_mask.sum())
                    neighbor_correct += int((neighbor_mask & (clean_batch[:, None] == clean_batch[None, :])).sum())
                oracle_diluted_correct += sum(
                    prediction == clean_target[int(index)]
                    for prediction, index in zip(history_predictions, batch_indices)
                    if clean_target
                )
                for key, value in result.metrics.items():
                    if key in {"samples", "selected_samples", "optimizer_steps", "empty_selection_batches", "propagation_fallback"}:
                        continue
                    if key in {"selected_train_loss_sum", "selected_train_objective", "weighted_loss_sum", "weighted_objective"}:
                        totals[key] = totals.get(key, 0.0) + value
                    else:
                        totals[key] = totals.get(key, 0.0) + value * count
            algorithm.on_cycle_end(state)
            validation = _evaluate(model, validation_loader, criterion, device) if uses_validation else None
            test_curve = _evaluate_test_curve(model, test_loader, criterion, device)
            learning_rate = float(optimizer.param_groups[0]["lr"])
            if scheduler is not None:
                scheduler.step()
            improved = uses_validation and validation["accuracy"] > best_accuracy
            if improved:
                best_accuracy, best_epoch = validation["accuracy"], epoch
            row = {
                "event": "epoch", "epoch": epoch + 1,
                "implementation_variant": method_config.implementation_variant,
                "implementation_metadata": method_config.implementation_metadata(),
                "global_batch_step": state.step,
                "optimizer_steps": algorithm.private_state.optimizer_steps,
                "learning_rate": learning_rate,
                "selected_samples": selected_total,
                "selected_ratio": selected_total / samples,
                "empty_selection_batches": algorithm.private_state.empty_selection_batches,
                "oracle_selection_precision": (
                    (oracle_clean_selected / selected_total if selected_total else 0.0) if corruption else None
                ),
                "oracle_selection_recall": (
                    (oracle_clean_selected / oracle_clean_observed
                    if oracle_clean_observed else 0.0) if corruption else None
                ),
                "oracle_diluted_label_accuracy": oracle_diluted_correct / samples if clean_target else None,
                "oracle_current_dilution_accuracy": oracle_current_correct / samples if clean_target else None,
                "oracle_neighbor_purity": neighbor_correct / neighbor_count if neighbor_count else None,
                "history_label_counts": label_counts.tolist(),
                "history_largest_class_fraction": float(label_counts.max() / samples),
                "test_accuracy": test_curve["accuracy"],
                "test_loss": test_curve["loss"],
                "validation_accuracy": validation["accuracy"] if uses_validation else None,
                "best_validation_accuracy": best_accuracy,
            }
            if author:
                for key in ("selected_samples", "selected_ratio", "oracle_selection_precision", "oracle_selection_recall"):
                    row.pop(key)
                row.update(_weight_diagnostics(torch.cat(epoch_weights), torch.cat(epoch_targets), num_classes))
                row["propagation_fallback_batches"] = fallback_batches
            else:
                row["classwise_selected_counts"] = classwise_selected.tolist()
            for key, value in totals.items():
                row["train_" + key] = (
                    value if key in {"selected_train_loss_sum", "selected_train_objective", "weighted_loss_sum", "weighted_objective"} else value / samples
                )
            kwargs = {
                "best_epoch": best_epoch,
                "best_validation_accuracy": best_accuracy,
                "selection_split": selection_split,
                "best_selection_accuracy": best_accuracy,
                "noise": noise_metadata,
            }
            save_checkpoint(run_dir / "last.pt", algorithm, state, epoch, config,
                            scheduler=scheduler, **kwargs)
            if improved:
                save_checkpoint(run_dir / "best.pt", algorithm, state, epoch, config,
                                scheduler=scheduler, **kwargs)
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()
            from lnl_toolbox.training.progress import emit_epoch_progress
            emit_epoch_progress(row, stage="main", epoch=epoch + 1, total=epochs)
            actual_epochs = epoch + 1
            if stopping.update(row):
                break
        final_model_state = deepcopy(model.state_dict())
        if uses_validation:
            best_payload = read_checkpoint(run_dir / "best.pt", device)
            model.load_state_dict(best_payload["model"])
        test = _evaluate_test_curve(model, test_loader, criterion, device)
        model.load_state_dict(final_model_state)
        algorithm.on_run_end(state)
        final = {
            "event": "final", "completed_epochs": actual_epochs,
            "implementation_variant": method_config.implementation_variant,
            "implementation_metadata": method_config.implementation_metadata(),
            "global_batch_step": state.step,
            "optimizer_steps": algorithm.private_state.optimizer_steps,
            "best_epoch": best_epoch + 1 if uses_validation else None,
            "reported_epoch": best_epoch + 1 if uses_validation else actual_epochs,
            "selection_split": selection_split,
            "reporting_rule": "noisy_validation_selected" if uses_validation else "final_epoch",
            "best_validation_accuracy": best_accuracy,
            "clean_test_accuracy": test["accuracy"],
            "fidelity": "paper_oriented",
            "noise": noise_metadata,
        }
        if device.type == "cuda":
            final["max_cuda_memory_mb"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        metrics_file.write(json.dumps(final) + "\n")
        print(json.dumps(final), flush=True)
    save_checkpoint(
        run_dir / "last.pt", algorithm, state, actual_epochs - 1, config,
        scheduler=scheduler, best_epoch=best_epoch,
        best_validation_accuracy=best_accuracy, selection_split=selection_split,
        best_selection_accuracy=best_accuracy, noise=noise_metadata,
        component_states={"lend_completion": {"completed": True}},
    )
    (run_dir / "final_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    algorithm.close()
    return run_dir


__all__ = ["run_lend_experiment"]
