from __future__ import annotations

"""Unified clean/noisy supervised CIFAR experiment runner."""

from copy import deepcopy
from datetime import datetime
import json
import math
import platform
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
import yaml

from lnl_toolbox.algorithms.supervised import SupervisedClassificationAlgorithm
from lnl_toolbox.core import Batch, ExperimentContext, RunState
from lnl_toolbox.core.hyperparameters import resolve_parameter_sampling
from lnl_toolbox.data import DataRequirements, DataRole
from lnl_toolbox.evaluation.classification import evaluate_classification
from lnl_toolbox.models.cifar_resnet import (
    cifar_resnet14,
    cifar_resnet32,
    cifar_resnet_depth,
    cifar_resnet18,
    cifar_resnet34,
    cifar_resnet50,
    cifar_resnet101,
    preact_resnet18,
)
from lnl_toolbox.models.cifar_cnn import CNN8, CNN9
from lnl_toolbox.models.tiny_cnn import TinyCNN
from lnl_toolbox.models.mentor_wide_resnet import MentorWideResNet101
from lnl_toolbox.plugins.builtin import (
    build_builtin_pipeline,
    build_builtin_loss,
    build_builtin_parameter_update_policy,
    build_builtin_selector,
)
from lnl_toolbox.runtime import resolve_device, seed_everything
from lnl_toolbox.training.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from lnl_toolbox.training.data_service import prepare_experiment_data
from lnl_toolbox.training.early_stopping import EarlyStopping
from lnl_toolbox.training.noisy_labels import (
    checkpoint_noise_metadata,
    effective_subset_actual_rate,
    noise_mode,
    prepare_noise_manifest,
)
from lnl_toolbox.training.progress import (
    TerminalTrainingProgress,
    write_training_curves_svg,
)


def _selected_loss_mean(loss_sum: float, selected_samples: float) -> float:
    """An empty selection contributes zero loss, not an undefined average."""
    return loss_sum / selected_samples if selected_samples > 0 else 0.0


def build_model(config: Mapping[str, Any], num_classes: int) -> nn.Module:
    name = str(config.get("name", "preact_resnet18")).lower()
    variant = str(config.get("variant", "standard")).lower()
    raw_weights = config.get("weights", "none")
    weights_name = "none" if raw_weights is None else str(raw_weights).strip().lower()
    if name in {"resnet18", "resnet34", "resnet50", "resnet101"} and variant not in {"standard", "imagenet_standard"}:
        raise ValueError(f"Unsupported {name} variant: {variant}")
    if name in {"resnet18", "resnet34", "resnet50", "resnet101"} and variant == "imagenet_standard":
        # Author Dual-T uses the standard 7x7/stride-2 stem with max pooling.
        # Explicit opt-in leaves the existing CIFAR networks unchanged.
        from torchvision import models
        if int(config.get("base_width", 64)) != 64:
            raise ValueError("imagenet_standard ResNet requires base_width=64")
        channels = int(config.get("input_channels", 3))
        if weights_name not in {"none", "imagenet1k_v1", "imagenet1k_v2"}:
            raise ValueError(f"Unsupported {name} weights: {raw_weights}")
        if weights_name != "none" and channels != 3:
            raise ValueError("ImageNet pretrained weights require three input channels")
        if weights_name == "none":
            model = getattr(models, name)(weights=None, num_classes=num_classes)
        else:
            weight_enum = models.get_model_weights(name)
            weights = getattr(weight_enum, weights_name.upper(), None)
            if weights is None:
                raise ValueError(f"{name} does not provide {weights_name} weights")
            # Load the original 1000-class head before replacing it: torchvision
            # validates num_classes against the pretrained weight metadata.
            model = getattr(models, name)(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        if channels != 3:
            model.conv1 = nn.Conv2d(channels, 64, 7, stride=2, padding=3, bias=False)
            nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        return model
    if weights_name != "none":
        raise ValueError(f"{name} with variant {variant} does not support pretrained weights")
    if name == "feature_mlp":
        input_dim = int(config.get("input_dim", 0))
        hidden_width = int(config.get("hidden_width", 16))
        if input_dim <= 0 or hidden_width <= 0:
            raise ValueError("feature_mlp requires positive input_dim and hidden_width")
        return nn.Sequential(
            nn.Linear(input_dim, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, num_classes),
        )
    if name == "tiny_cnn":
        return TinyCNN(
            num_classes,
            int(config.get("width", 64)),
            int(config.get("input_channels", 3)),
        )
    if name == "mentor_wide_resnet":
        return MentorWideResNet101(
            num_classes,
            num_residual_units=int(config.get("num_residual_units", 9)),
            leakiness=float(config.get("leakiness", 0.1)),
            width_multiplier=float(config.get("width_multiplier", 1.0)),
            weight_decay=float(config.get("weight_decay", 0.0002)),
        )
    if name == "cnn8":
        return CNN8(num_classes)
    if name == "cnn9":
        return CNN9(
            num_classes, batch_norm_momentum=float(config.get("batch_norm_momentum", 0.999))
        )
    if name == "resnet14":
        return cifar_resnet14(
            num_classes,
            int(config.get("base_width", 16)),
            input_channels=int(config.get("input_channels", 3)),
        )
    if name == "wide_resnet28_10":
        from lnl_toolbox.models.wide_resnet import WideResNet28
        return WideResNet28(num_classes, int(config.get("width_multiplier", 10)), float(config.get("dropout", 0.3)))
    if name == "cifar_six_conv":
        from lnl_toolbox.models.cifar_six_conv import CifarSixConvNet
        return CifarSixConvNet(num_classes, batch_norm_momentum=float(config.get("batch_norm_momentum", 0.1)))
    if name == "resnet44":
        return cifar_resnet_depth(44, num_classes, int(config.get("base_width", 16)), input_channels=int(config.get("input_channels", 3)), variant=str(config.get("variant", "standard")))
    if name == "resnet32":
        return cifar_resnet32(
            num_classes,
            int(config.get("base_width", 16)),
            input_channels=int(config.get("input_channels", 3)),
            variant=str(config.get("variant", "standard")),
        )
    if name == "resnet18":
        return cifar_resnet18(
            num_classes,
            int(config.get("base_width", 64)),
            initialization=str(config.get("initialization", "kaiming")),
            stem_padding=int(config.get("stem_padding", 1)),
            input_channels=int(config.get("input_channels", 3)),
        )
    if name == "resnet34":
        return cifar_resnet34(
            num_classes,
            int(config.get("base_width", 64)),
            initialization=str(config.get("initialization", "kaiming")),
            stem_padding=int(config.get("stem_padding", 1)),
            input_channels=int(config.get("input_channels", 3)),
        )
    if name == "resnet50":
        return cifar_resnet50(
            num_classes,
            int(config.get("base_width", 64)),
            stem_padding=int(config.get("stem_padding", 1)),
            initialization=str(config.get("initialization", "kaiming")),
            input_channels=int(config.get("input_channels", 3)),
        )
    if name == "resnet101":
        return cifar_resnet101(
            num_classes,
            int(config.get("base_width", 64)),
            stem_padding=int(config.get("stem_padding", 1)),
            initialization=str(config.get("initialization", "kaiming")),
            input_channels=int(config.get("input_channels", 3)),
        )
    if name == "preact_resnet18":
        return preact_resnet18(
            num_classes,
            int(config.get("base_width", 64)),
            input_channels=int(config.get("input_channels", 3)),
            variant=str(config.get("variant", "standard")),
        )
    raise ValueError(f"Unsupported model: {name}")


def bind_model_input(config: Mapping[str, Any], input_spec: Any) -> dict[str, Any]:
    """Bind dataset-derived dimensions without making model code dataset-aware."""

    resolved = deepcopy(dict(config))
    name = str(resolved.get("name", "preact_resnet18")).lower()
    if name == "feature_mlp" and "input_dim" not in resolved:
        if input_spec.feature_dim is None:
            raise ValueError("feature_mlp requires tabular input with a known feature_dim")
        resolved["input_dim"] = int(input_spec.feature_dim)
    if input_spec.channels is not None:
        resolved.setdefault("input_channels", int(input_spec.channels))
    return resolved


def build_optimizer(model: nn.Module, config: Mapping[str, Any]):
    name = str(config.get("name", "sgd")).lower()
    common = {
        "lr": float(config["lr"]),
        "weight_decay": float(config.get("weight_decay", 0.0)),
    }
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            momentum=float(config.get("momentum", 0.9)),
            nesterov=bool(config.get("nesterov", False)),
            **common,
        )
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), **common)
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            betas=(
                float(config.get("beta1", 0.9)),
                float(config.get("beta2", 0.999)),
            ),
            eps=float(config.get("eps", 1e-8)),
            **common,
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def apply_epoch_beta1(optimizer, config: Mapping[str, Any] | None, epoch: int) -> None:
    """Apply an optional Adam beta1 phase without overriding learning rates."""
    if not config or str(config.get("name", "none")).lower() == "none":
        return
    if not {"beta1_before", "beta1_after"}.intersection(config):
        return
    if not {"start_epoch", "beta1_before", "beta1_after"}.issubset(config):
        raise ValueError("Adam beta1 phases require start_epoch, beta1_before and beta1_after")
    before, after = float(config["beta1_before"]), float(config["beta1_after"])
    if any(not math.isfinite(value) or not 0.0 <= value < 1.0 for value in (before, after)):
        raise ValueError("Adam beta1 values must be finite and in [0, 1)")
    beta1 = before if epoch < int(config["start_epoch"]) else after
    for group in optimizer.param_groups:
        if "betas" not in group:
            raise ValueError("Adam beta1 phases require an Adam optimizer")
        group["betas"] = (beta1, group["betas"][1])


def build_scheduler(optimizer, config: Mapping[str, Any] | None, epochs: int):
    if not config or str(config.get("name", "none")).lower() == "none":
        return None
    name = str(config["name"]).lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(config.get("t_max", epochs)),
            eta_min=float(config.get("eta_min", 0.0)),
        )
    if name == "multistep":
        explicit_values = config.get("lr_values")
        if explicit_values is not None:
            milestones = [int(value) for value in config["milestones"]]
            values = [float(value) for value in explicit_values]
            if len(values) != len(milestones) or milestones != sorted(set(milestones)) or any(
                milestone <= 0 for milestone in milestones
            ):
                raise ValueError("multistep lr_values must match sorted, unique milestones")
            if len(optimizer.param_groups) != 1:
                raise ValueError("explicit multistep lr_values require one optimizer parameter group")
            base_lr = float(optimizer.param_groups[0]["lr"])
            if not math.isfinite(base_lr) or base_lr <= 0 or any(
                not math.isfinite(value) or value <= 0 for value in values
            ):
                raise ValueError("explicit multistep learning rates must be positive and finite")

            def multiplier(epoch: int) -> float:
                stage = sum(epoch >= milestone for milestone in milestones)
                return (base_lr if stage == 0 else values[stage - 1]) / base_lr

            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=multiplier)
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[int(value) for value in config["milestones"]],
            gamma=float(config.get("gamma", 0.1)),
        )
    if name == "linear_after":
        start = int(config["start_epoch"])
        end = int(config.get("end_epoch", epochs))
        if not 0 <= start < end <= epochs:
            raise ValueError(
                "linear_after requires 0 <= start_epoch < end_epoch <= epochs"
            )

        def multiplier(epoch: int) -> float:
            if epoch <= start:
                return 1.0
            return max(0.0, float(end - epoch) / float(end - start))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=multiplier)
    raise ValueError(f"Unsupported scheduler: {name}")


class AlphaScaledScheduler:
    """Reusable scheduler matching the official CAL alpha-coupled LR rule."""

    def __init__(self, optimizer, config: Mapping[str, Any]):
        self.optimizer = optimizer
        self.name = str(config.get("name", "none")).lower()
        self.gamma = float(config.get("gamma", 0.1))
        self.milestones = tuple(int(value) for value in config.get("milestones", []))
        self.lr_values = config.get("lr_values")
        self.step_size = int(config.get("step_size", 1))
        self.last_epoch = -1
        self.alpha = 0.0
        self.record_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        if self.name not in {"step", "multistep"}:
            raise ValueError("alpha-scaled scheduler supports step or multistep")
        if self.name == "step" and self.step_size <= 0:
            raise ValueError("alpha-scaled step_size must be positive")
        if self.name == "multistep" and list(self.milestones) != sorted(self.milestones):
            raise ValueError("alpha-scaled milestones must be sorted")
        if self.lr_values is not None:
            values = [float(value) for value in self.lr_values]
            if (self.name != "multistep" or len(values) != len(self.milestones)
                    or list(self.milestones) != sorted(set(self.milestones))
                    or len(optimizer.param_groups) != 1
                    or any(not math.isfinite(value) or value <= 0 for value in values)):
                raise ValueError("alpha-scaled lr_values require one positive rate per distinct milestone and one optimizer group")
            self.lr_values = tuple(values)

    def step(self, alpha: float = 0.0) -> None:
        self.last_epoch += 1
        if self.name == "step" and self.last_epoch > 0 and self.last_epoch % self.step_size == 0:
            self.record_lrs = [value * self.gamma for value in self.record_lrs]
        if self.name == "multistep" and self.last_epoch in self.milestones:
            self.record_lrs = ([self.lr_values[self.milestones.index(self.last_epoch)]]
                               if self.lr_values is not None else
                               [value * self.gamma for value in self.record_lrs])
        self.alpha = float(alpha)
        if not math.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError("alpha-scaled scheduler alpha must be finite and non-negative")
        for group, raw_lr in zip(self.optimizer.param_groups, self.record_lrs):
            group["lr"] = raw_lr / (1.0 + self.alpha)

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "gamma": self.gamma,
            "milestones": self.milestones,
            "step_size": self.step_size,
            "last_epoch": self.last_epoch,
            "alpha": self.alpha,
            "record_lrs": list(self.record_lrs),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.last_epoch = int(state["last_epoch"])
        self.alpha = float(state["alpha"])
        self.record_lrs = [float(value) for value in state["record_lrs"]]
        for group, raw_lr in zip(self.optimizer.param_groups, self.record_lrs):
            group["lr"] = raw_lr / (1.0 + self.alpha)


def build_alpha_scaled_scheduler(optimizer, config: Mapping[str, Any] | None):
    if not config or str(config.get("name", "none")).lower() == "none":
        return None
    return AlphaScaledScheduler(optimizer, config)


def _environment(seed: int, device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "seed": seed,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def _normalized_resume_value(config: Mapping[str, Any], key: str) -> Any:
    if key == "loss":
        return dict(config.get("loss", {"name": "ce"}))
    if key == "scheduler":
        return dict(config.get("scheduler", {"name": "none"}) or {"name": "none"})
    if key == "selector":
        return dict(config.get("selector", {"name": "all"}) or {"name": "all"})
    if key == "parameter_update":
        return dict(
            config.get("parameter_update", {"name": "standard"})
            or {"name": "standard"}
        )
    if key == "pipeline":
        return dict(config.get("pipeline", {}) or {})
    if key == "early_stopping":
        return dict(config.get("early_stopping", {}) or {})
    if key == "parameter_record":
        return dict(config.get("parameter_record", {}) or {})
    return config.get(key)


def _validate_resume_config(current: Mapping[str, Any], saved: Mapping[str, Any]) -> None:
    for key in (
        "seed",
        "model",
        "loss",
        "optimizer",
        "scheduler",
        "selector",
        "parameter_update",
        "pipeline",
        "early_stopping",
        "parameter_record",
    ):
        if _normalized_resume_value(current, key) != _normalized_resume_value(saved, key):
            raise ValueError(f"Resume configuration changed {key}")
    current_dataset = str(current.get("data", {}).get("name", "cifar10")).lower()
    saved_dataset = str(saved.get("data", {}).get("name", "cifar10")).lower()
    if current_dataset != saved_dataset:
        raise ValueError("Resume configuration changed data.name")
    current_preprocessing = str(
        current.get("data", {}).get("preprocessing", "standard")
    ).lower()
    saved_preprocessing = str(
        saved.get("data", {}).get("preprocessing", "standard")
    ).lower()
    if current_preprocessing != saved_preprocessing:
        raise ValueError("Resume configuration changed data.preprocessing")
    for key, default in (
        (
            "validation_split",
            {"strategy": "stratified", "rng": "default_rng"},
        ),
        ("normalization", None),
    ):
        current_value = current.get("data", {}).get(key, default)
        saved_value = saved.get("data", {}).get(key, default)
        if current_value != saved_value:
            raise ValueError(f"Resume configuration changed data.{key}")
    current_validation_targets = str(
        current.get("noise", {}).get("validation_targets", "clean")
    ).lower()
    saved_validation_targets = str(
        saved.get("noise", {}).get("validation_targets", "clean")
    ).lower()
    if current_validation_targets != saved_validation_targets:
        raise ValueError("Resume configuration changed noise.validation_targets")
    current_selection = dict(current.get("evaluation", {}) or {}).get(
        "selection_split", "validation"
    )
    saved_selection = dict(saved.get("evaluation", {}) or {}).get(
        "selection_split", "validation"
    )
    if str(current_selection).lower() != str(saved_selection).lower():
        raise ValueError("Resume configuration changed evaluation.selection_split")
    current_report = (current.get("evaluation", {}) or {}).get("report_checkpoint", "best")
    saved_report = (saved.get("evaluation", {}) or {}).get("report_checkpoint", "best")
    if current_report != saved_report:
        raise ValueError("Resume configuration changed evaluation.report_checkpoint")


def _resolve_dss_epoch_contract(
    config: dict[str, Any],
    epochs: int,
) -> None:
    """Bind DSS history horizon to the final trainer epoch budget."""

    pipeline = config.get("pipeline")
    if not isinstance(pipeline, Mapping):
        return
    objective = pipeline.get("objective_consumer")
    if not isinstance(objective, Mapping):
        return
    if str(objective.get("name", "")).strip().lower() != "dss":
        return
    required_components = (
        ("loss", "ce"),
        ("selector", "all"),
        ("parameter_update", "standard"),
    )
    for section, required_name in required_components:
        section_config = config.get(section, {"name": required_name})
        if not isinstance(section_config, Mapping):
            raise TypeError(f"{section} configuration must be a mapping")
        actual_name = str(
            section_config.get("name", required_name)
        ).strip().lower()
        if actual_name != required_name:
            raise ValueError(
                f"DSS requires {section}.name={required_name!r}; "
                f"found {actual_name!r}"
            )
    configured = objective.get("total_epochs")
    if configured is not None and int(configured) != epochs:
        raise ValueError(
            "DSS total_epochs must equal the resolved trainer.epochs"
        )
    resolved_pipeline = dict(pipeline)
    resolved_objective = dict(objective)
    resolved_objective["total_epochs"] = epochs
    resolved_pipeline["objective_consumer"] = resolved_objective
    config["pipeline"] = resolved_pipeline


def _resolved_noise_config(
    original: Mapping[str, Any], metadata: Mapping[str, Any]
) -> dict[str, Any]:
    resolved = dict(original)
    resolved.update({
        "mode": metadata["mode"],
        "run_manifest": metadata["manifest_path"],
        "run_manifest_sha256": metadata["manifest_sha256"],
        "mapping_hash": metadata["mapping_hash"],
        "actual_rate": metadata["manifest_actual_rate"],
        "effective_train_subset_actual_rate": metadata[
            "effective_train_subset_actual_rate"
        ],
        "validation_targets": metadata["validation_targets"],
        "effective_validation_subset_actual_rate": metadata[
            "effective_validation_subset_actual_rate"
        ],
    })
    if "source_manifest_sha256" in metadata:
        resolved["source_manifest_sha256"] = metadata["source_manifest_sha256"]
    return resolved


def _validate_supervised_config(config: Mapping[str, Any]) -> None:
    if "transition_estimator" in config:
        raise ValueError(
            "field 'transition_estimator' is not connected; use "
            "pipeline.transition_estimator"
        )
    pipeline_config = config.get("pipeline", {}) or {}
    if not isinstance(pipeline_config, Mapping):
        raise TypeError("pipeline configuration must be a mapping")
    early_stopping_config = config.get("early_stopping", {}) or {}
    if early_stopping_config not in (False, None) and not isinstance(early_stopping_config, Mapping):
        raise TypeError("early_stopping configuration must be a mapping or false")
    update_config = config.get("parameter_update", {"name": "standard"})
    if not isinstance(update_config, Mapping):
        raise TypeError("parameter_update configuration must be a mapping")
    noise_config = config.get("noise") or {}
    if not isinstance(noise_config, Mapping):
        raise TypeError("noise configuration must be a mapping")
    if str(update_config.get("name", "standard")).strip().lower() == "cdr":
        optimizer_config = config.get("optimizer")
        if not isinstance(optimizer_config, Mapping):
            raise TypeError("CDR optimizer configuration must be a mapping")
        optimizer_name = str(
            optimizer_config.get("name", "sgd")
        ).strip().lower()
        if optimizer_name != "sgd":
            raise ValueError("CDR requires optimizer.name='sgd'")
        compatibility_mode = str(
            update_config.get("compatibility_mode", "paper")
        ).strip().lower()
        if compatibility_mode not in {"paper", "official_code"}:
            raise ValueError(
                "CDR compatibility_mode must be 'paper' or 'official_code'"
            )
        if compatibility_mode == "paper":
            momentum = float(optimizer_config.get("momentum", 0.9))
            if momentum != 0.0:
                raise ValueError(
                    "CDR paper mode requires SGD momentum=0 so that "
                    "non-critical parameters receive only the explicit "
                    "L1 update"
                )
            weight_decay = float(optimizer_config.get("weight_decay", 0.0))
            if weight_decay != 0.0:
                raise ValueError(
                    "CDR paper mode requires optimizer weight_decay=0; "
                    "use parameter_update.l1_decay for Eq. (5)-(6)"
                )
    validation_targets = str(
        noise_config.get("validation_targets", "clean")
    ).strip().lower()
    if validation_targets not in {"clean", "noisy"}:
        raise ValueError("noise.validation_targets must be 'clean' or 'noisy'")
    if validation_targets == "noisy" and noise_mode(config) == "clean":
        raise ValueError("Noisy validation targets require an enabled noise source")
    evaluation = config.get("evaluation", {}) or {}
    if not isinstance(evaluation, Mapping):
        raise TypeError("evaluation configuration must be a mapping")
    selection_split = str(evaluation.get("selection_split", "validation")).lower()
    if selection_split not in {"validation", "test"}:
        raise ValueError("evaluation.selection_split must be 'validation' or 'test'")
    if evaluation.get("selection_metric", "accuracy") not in {"accuracy", "loss"}:
        raise ValueError("evaluation.selection_metric must be accuracy or loss")
    if evaluation.get("corrected_loss", False) and not pipeline_config.get("risk_corrector"):
        raise ValueError("Corrected validation loss requires a pipeline risk corrector")
    report_checkpoint = str(evaluation.get("report_checkpoint", "best"))
    if report_checkpoint not in {"best", "last"}:
        raise ValueError("evaluation.report_checkpoint must be best or last")
    if report_checkpoint == "last" and selection_split == "test" and config.get("early_stopping") not in (None, False):
        raise ValueError("Test monitoring must not control early stopping")
    if report_checkpoint == "best" and selection_split == "test" and not bool(evaluation.get("allow_test_selection", False)):
        raise ValueError("test selection requires evaluation.allow_test_selection=true")


def run_supervised_experiment(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    resume: str | Path | None = None,
    *,
    requirements: DataRequirements | None = None,
) -> Path:
    """Run one reproducible clean or noisy-label supervised experiment."""

    config = deepcopy(config)
    config, parameter_record = resolve_parameter_sampling(config)
    config.setdefault("loss", {"name": "ce"})
    config.setdefault("parameter_update", {"name": "standard"})
    _validate_supervised_config(config)
    config.setdefault("selector", {"name": "all"})
    if requirements is None:
        from lnl_toolbox.training.runners import resolve_data_requirements

        requirements = resolve_data_requirements(config, expected_runner="supervised")
    pipeline_config = config.get("pipeline", {}) or {}
    if pipeline_config.get("pretraining_protocol") == "loss_correction" and (pipeline_config.get("transition_estimator", {}) or {}).get("name") == "anchor":
        from dataclasses import replace

        requirements = replace(requirements, roles=requirements.roles | {DataRole.TRAIN_EVAL})
    seed = int(config.get("seed", 1))
    epochs = int(config["trainer"]["epochs"])
    _resolve_dss_epoch_contract(config, epochs)
    seed_everything(seed)
    device = resolve_device(config["trainer"].get("device", "auto"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if resume is not None:
        run_dir = Path(resume).resolve().parent
    elif output_dir is not None:
        run_dir = Path(output_dir).resolve()
    else:
        run_dir = Path(config.get("output_root", "artifacts/runs")) / datetime.now().strftime(
            "%Y%m%d-%H%M%S"
        )
    run_dir = run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_payload = None
    if resume is not None:
        checkpoint_payload = read_checkpoint(resume, "cpu")
        saved_config = checkpoint_payload.get("config")
        if not isinstance(saved_config, Mapping):
            raise ValueError("Checkpoint is missing its resolved configuration")
        _validate_resume_config(config, saved_config)
        if parameter_record is not None and saved_config.get("parameter_record") != parameter_record.to_dict():
            raise ValueError("Resume parameter sampling record changed")

    noise_config = config.get("noise") or {}
    validation_target_source = str(
        noise_config.get("validation_targets", "clean")
    ).strip().lower()
    prepared = prepare_experiment_data(
        config,
        requirements=requirements,
        run_dir=run_dir,
        seed=seed,
        checkpoint_payload=checkpoint_payload,
    )
    record_loading_speed = str((config.get("loss") or {}).get("name", "")) == "apl" or str(
        (config.get("pipeline") or {}).get("pretraining_protocol", "")
    ) == "loss_correction"
    record_loading_speed = record_loading_speed or str(
        (config.get("parameter_update") or {}).get("name", "")
    ) == "cdr"
    if (str((config.get("loss") or {}).get("name", "")) == "gce"
            or (config.get("pipeline", {}).get("weight_provider") or {}).get("name") == "mentornet"
            or (config.get("pipeline", {}).get("objective_consumer") or {}).get("name") == "dss"):
        prepared.enable_loader_reuse()
    dataset_name = prepared.dataset
    num_classes = prepared.num_classes
    manifest, manifest_path = prepared.manifest, prepared.manifest_path
    noise_metadata = None
    if manifest is not None and manifest_path is not None:
        effective_rate = effective_subset_actual_rate(manifest, prepared.train_indices)
        effective_validation_rate = (
            prepared.realized_noise_rate(DataRole.NOISY_VALIDATION)
            if validation_target_source == "noisy" and DataRole.NOISY_VALIDATION in requirements.roles
            else None
        )
        metadata_mode = (
            "real_world" if manifest.noise_type == "real_world" else noise_mode(config)
        )
        noise_metadata = checkpoint_noise_metadata(
            manifest,
            manifest_path,
            run_dir,
            effective_rate,
            mode=metadata_mode,
            validation_targets=validation_target_source,
            effective_validation_rate=effective_validation_rate,
        )
        config["noise"] = _resolved_noise_config(noise_config, noise_metadata)
    train_loader = prepared.loader(DataRole.TRAIN)
    validation_loader = (
        prepared.validation_loader(shuffle=False)
        if requirements.roles & {DataRole.CLEAN_VALIDATION, DataRole.NOISY_VALIDATION}
        else None
    )
    test_loader = prepared.loader(DataRole.TEST, shuffle=False)
    evaluation_config = config.get("evaluation", {}) or {}
    selection_split = str(evaluation_config.get("selection_split", "validation")).lower()
    selection_criterion = build_builtin_loss(
        evaluation_config.get("loss", {"name": "ce"})
    ).to(device)
    selection_loader = test_loader if selection_split == "test" else validation_loader

    model_config = bind_model_input(config["model"], prepared.input_spec)
    model = build_model(model_config, num_classes)
    criterion = build_builtin_loss(config["loss"]).to(device)
    selector = build_builtin_selector(config["selector"])
    update_policy = build_builtin_parameter_update_policy(
        config["parameter_update"]
    )
    optimizer = build_optimizer(model, config["optimizer"])
    pipeline_config = config.get("pipeline")
    dss_ids = None
    objective_config = (pipeline_config or {}).get("objective_consumer") or {}
    if str(objective_config.get("name", "")).strip().lower() == "dss":
        source_ids = np.sort(prepared.train_split.global_indices)
        capacity = int(objective_config.get("num_samples", source_ids.size))
        if not np.array_equal(source_ids, np.arange(source_ids.size)) or (
            prepared.train_indices.size and int(prepared.train_indices.max()) >= capacity
        ):
            dss_ids = torch.as_tensor(prepared.train_indices, dtype=torch.long)
            pipeline_config = {
                **pipeline_config,
                "objective_consumer": {**objective_config, "num_samples": dss_ids.numel()},
            }
    pipeline = build_builtin_pipeline(pipeline_config)
    if dss_ids is not None:
        pipeline.objective_consumer.bind_sample_ids(dss_ids)
    from lnl_toolbox.noise.estimators import AnchorTransitionEstimator

    estimated_correction = (
        pipeline.pretraining_protocol == "loss_correction"
        and isinstance(pipeline.transition_estimator, AnchorTransitionEstimator)
        and pipeline.risk_corrector is not None
    )
    pipeline_compatibility_warnings: list[str] = []
    if resume is not None:
        assert checkpoint_payload is not None
        pipeline_compatibility_warnings = pipeline.restore_for_resume(
            run_dir,
            checkpoint_state=checkpoint_payload.get("pipeline"),
            component_states=checkpoint_payload.get("component_states"),
            dataset=dataset_name,
            split="train",
        )
    else:
        preparation_options = {}
        if pipeline.early_stopping:
            preparation_options["validation_loader"] = validation_loader
        if estimated_correction:
            from itertools import chain

            # Deterministic transforms and observed labels for the entire training pool.
            class EstimationLoader:
                def __iter__(self):
                    return chain(iter(prepared.loader(DataRole.TRAIN_EVAL, shuffle=False)), iter(validation_loader))

            preparation_options = {
                "validation_loader": validation_loader,
                "snapshot_loader": EstimationLoader(),
                "warmup_loader": lambda epoch: prepared.loader(DataRole.TRAIN, epoch=epoch),
                "warmup_scheduler": build_scheduler(optimizer, config.get("scheduler"), pipeline.warmup_epochs),
                "checkpoint_identity": {key: config.get(key) for key in ("seed", "data", "noise", "model", "optimizer", "scheduler")},
            }
        pipeline.prepare(
            model=model,
            optimizer=optimizer,
            loader=train_loader,
            device=device,
            dataset=dataset_name,
            split="train",
            run_dir=run_dir,
            **preparation_options,
        )
        if estimated_correction:
            # The author rebuilds the classifier after estimating T.
            model = build_model(model_config, num_classes).to(device)
            optimizer = build_optimizer(model, config["optimizer"])
            print(json.dumps({"event": "transition_estimated", "stage": "correction_training",
                              "estimation_samples": pipeline.artifacts.snapshot.num_samples}), flush=True)
    if evaluation_config.get("corrected_loss", False):
        base_selection_criterion = selection_criterion

        def selection_criterion(logits, targets):
            return pipeline.risk_corrector.per_sample_risk(
                logits=logits, noisy_targets=targets, base_loss=base_selection_criterion,
                transition=pipeline.artifacts.transition,
            )
    scheduler = build_scheduler(optimizer, config.get("scheduler"), epochs)
    algorithm = SupervisedClassificationAlgorithm(
        model,
        optimizer,
        criterion,
        device,
        selector=selector,
        update_policy=update_policy,
        risk_corrector=pipeline.risk_corrector,
        transition=pipeline.artifacts.transition,
        weight_provider=pipeline.weight_provider,
        objective_consumer=pipeline.objective_consumer,
    )
    algorithm.setup(ExperimentContext(run_dir, config, seed))
    state = RunState(phase="train")
    from lnl_toolbox.training.early_stopping import StageEarlyStopping
    stop_on_loss = evaluation_config.get("selection_metric", "accuracy") == "loss"
    stage_stopping = StageEarlyStopping(config, "trainer.early_stopping",
                                       "validation_loss" if stop_on_loss else "validation_accuracy",
                                       mode="min" if stop_on_loss else "max", run_dir=run_dir)
    early_stopping = (None if "early_stopping" in config.get("trainer", {})
                      else EarlyStopping.from_config(config.get("early_stopping")))
    completed_epoch = -1
    last_completed_epoch = completed_epoch
    best_epoch = -1
    best_accuracy = float("-inf")
    best_selection_accuracy = float("-inf")
    selection_metric = str(evaluation_config.get("selection_metric", "accuracy"))
    report_checkpoint = str(evaluation_config.get("report_checkpoint", "best"))
    best_selection_loss = float("inf")
    compatibility_warnings: list[str] = list(
        pipeline_compatibility_warnings
    )
    if resume is not None:
        state, completed_epoch, checkpoint_payload = load_checkpoint(
            resume, algorithm, device, scheduler=scheduler
        )
        last_completed_epoch = completed_epoch
        best_epoch = int(checkpoint_payload["best_epoch"])
        best_accuracy = float(checkpoint_payload.get("best_validation_accuracy", float("-inf")))
        best_selection_accuracy = float(
            checkpoint_payload.get("best_selection_accuracy", best_accuracy)
        )
        best_selection_loss = float(pipeline.state.metadata.get("best_selection_loss", float("inf")))
        compatibility_warnings.extend(
            checkpoint_payload.get("_compatibility_warnings", [])
        )
        if early_stopping is not None and checkpoint_payload.get("early_stopping") is not None:
            early_stopping.load_state_dict(checkpoint_payload["early_stopping"])

    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    if parameter_record is not None:
        (run_dir / "parameter_record.json").write_text(
            json.dumps(parameter_record.to_dict(), indent=2), encoding="utf-8"
        )
    (run_dir / "environment.json").write_text(
        json.dumps(_environment(seed, device), indent=2), encoding="utf-8"
    )
    if noise_metadata is not None:
        (run_dir / "noise_summary.json").write_text(
            json.dumps(noise_metadata, indent=2), encoding="utf-8"
        )

    algorithm.on_run_start(state)
    metrics_path = run_dir / "metrics.jsonl"
    curve_rows: list[dict[str, Any]] = []
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            value = json.loads(line)
            if value.get("event") == "epoch":
                curve_rows.append(value)
    progress_config = config["trainer"].get("progress", {})
    if isinstance(progress_config, bool):
        progress_config = {"enabled": progress_config}
    if not isinstance(progress_config, Mapping):
        raise TypeError("trainer.progress must be a boolean or mapping")
    progress_enabled = bool(progress_config.get("enabled", False))
    progress_interval = int(progress_config.get("update_interval", 20))
    curves_enabled = bool(progress_config.get("curves", progress_enabled))
    stage_stopping.replay(curve_rows, completed=completed_epoch + 1)
    consumer_config = (config.get("pipeline") or {}).get("objective_consumer") or {}
    dss_warmup = int(consumer_config.get("warmup_epochs", 0)) if consumer_config.get("name") == "dss" else 0
    warmup_stopping = StageEarlyStopping(config, "pipeline.objective_consumer.warmup_early_stopping",
                                        "validation_accuracy", run_dir=run_dir)
    if dss_warmup:
        warmup_stopping.replay([row for row in curve_rows if row.get("phase", "warmup" if row["epoch"] <= dss_warmup else "main") == "warmup"])
        stage_stopping = StageEarlyStopping(config, "trainer.early_stopping",
                                           "validation_loss" if stop_on_loss else "validation_accuracy",
                                           mode="min" if stop_on_loss else "max", run_dir=run_dir)
        stage_stopping.replay([row for row in curve_rows if row.get("phase", "warmup" if row["epoch"] <= dss_warmup else "main") == "main"])
    if stage_stopping.enabled and selection_split != "validation":
        raise ValueError("trainer.early_stopping requires validation model selection")
    if dss_warmup and warmup_stopping.stopped:
        selector_state = pipeline.objective_consumer.selector
        if selector_state.current_epoch + 1 < dss_warmup and not getattr(selector_state, "warmup_finished", False):
            warmup_stopping.restore_best({"model": model, "optimizer": optimizer, "scheduler": scheduler})
            selector_state.warmup_finished = True
            selector_state.on_cycle_end(selector_state.current_epoch)
    with metrics_path.open("a", encoding="utf-8") as metrics_file:
        if compatibility_warnings:
            metrics_file.write(json.dumps({
                "event": "checkpoint_compatibility",
                "warnings": compatibility_warnings,
            }) + "\n")
            metrics_file.flush()
        for epoch in range(completed_epoch + 1, epochs):
            if stage_stopping.stopped:
                break
            epoch_started = time.perf_counter()
            dss_in_warmup = bool(dss_warmup and epoch < dss_warmup and not warmup_stopping.stopped)
            if dss_warmup and not dss_in_warmup:
                main_rows = [item for item in curve_rows if item.get("phase", "warmup" if item["epoch"] <= dss_warmup else "main") == "main"]
                if len(main_rows) >= epochs - dss_warmup:
                    break
            if pipeline.pretraining_protocol == "loss_correction" or report_checkpoint == "last":
                train_loader = prepared.loader(DataRole.TRAIN, epoch=epoch)
            state.cycle = epoch
            algorithm.on_cycle_start(state)
            loss_sum = 0.0
            all_sample_loss_sum = 0.0
            correct_weighted = 0.0
            samples = 0.0
            selected_samples = 0.0
            update_metric_sums: dict[str, float] = {}
            update_metric_steps = 0
            learning_rate = float(optimizer.param_groups[0]["lr"])
            progress = TerminalTrainingProgress(
                epoch=epoch + 1,
                total_epochs=epochs,
                total_batches=len(train_loader),
                update_interval=progress_interval,
                enabled=progress_enabled,
            )
            for batch_number, raw_batch in enumerate(train_loader, start=1):
                result = algorithm.step(Batch(raw_batch), state)
                count = result.metrics["samples"]
                selected_count = result.metrics["selected_samples"]
                loss_sum += result.metrics["loss"] * selected_count
                all_sample_loss_sum += result.metrics["all_sample_loss"] * count
                correct_weighted += result.metrics["accuracy"] * count
                samples += count
                selected_samples += selected_count
                update_metrics = {
                    key: float(value)
                    for key, value in result.metrics.items()
                    if key.startswith("update_")
                }
                if update_metrics:
                    update_metric_steps += 1
                    for key, value in update_metrics.items():
                        update_metric_sums[key] = (
                            update_metric_sums.get(key, 0.0) + value
                        )
                progress.update(
                    batch_number,
                    loss=_selected_loss_mean(loss_sum, selected_samples),
                    accuracy=correct_weighted / samples,
                )
            algorithm.on_cycle_end(state)
            validation = None
            if selection_split == "validation":
                validation = evaluate_classification(
                    model, validation_loader, selection_criterion, device
                )
                selection = validation
            else:
                selection = evaluate_classification(
                    model, selection_loader, selection_criterion, device
                )
            if scheduler is not None:
                scheduler.step()
            row = {
                "event": "epoch",
                "epoch": epoch + 1,
                "global_step": state.step,
                "learning_rate": learning_rate,
                "train_loss": _selected_loss_mean(loss_sum, selected_samples),
                "train_all_sample_loss": all_sample_loss_sum / samples,
                "train_accuracy": correct_weighted / samples,
                "selected_samples": selected_samples,
                "selected_ratio": selected_samples / samples,
                "selection_split": selection_split,
                "selection_loss": selection["loss"],
                "selection_accuracy": selection["accuracy"],
            }
            if dss_warmup:
                row["phase"] = "warmup" if dss_in_warmup else "main"
            if record_loading_speed:
                row["epoch_seconds"] = time.perf_counter() - epoch_started
            if validation is not None:
                row.update({
                    "validation_loss": validation["loss"],
                    "validation_accuracy": validation["accuracy"],
                })
            if update_metric_steps:
                row.update({
                    f"train_{key}": value / update_metric_steps
                    for key, value in update_metric_sums.items()
                })
            state.metrics = {
                key: float(value)
                for key, value in row.items()
                if isinstance(value, float)
            }
            improved = (report_checkpoint == "best" or stage_stopping.enabled) and (
                selection["loss"] < best_selection_loss if selection_metric == "loss"
                else selection["accuracy"] > best_selection_accuracy
            )
            if improved:
                best_selection_loss = selection["loss"]
                pipeline.state.metadata["best_selection_loss"] = best_selection_loss
                best_selection_accuracy = selection["accuracy"]
                best_accuracy = best_selection_accuracy
                best_epoch = epoch
            if early_stopping is not None:
                early_stopping.update(row)
            last_completed_epoch = epoch
            checkpoint_kwargs = {
                "scheduler": scheduler,
                "best_epoch": best_epoch,
                "best_validation_accuracy": best_accuracy,
                "selection_split": selection_split,
                "best_selection_accuracy": best_selection_accuracy,
                "noise": noise_metadata,
                "pipeline": pipeline.state_dict(),
                "component_states": pipeline.component_state_dict(),
                "early_stopping": None if early_stopping is None else early_stopping.state_dict(),
                "parameter_record": None if parameter_record is None else parameter_record.to_dict(),
            }
            save_checkpoint(
                run_dir / "last.pt",
                algorithm,
                state,
                epoch,
                config,
                **checkpoint_kwargs,
            )
            if improved:
                save_checkpoint(
                    run_dir / "best.pt",
                    algorithm,
                    state,
                    epoch,
                    config,
                    **checkpoint_kwargs,
                )
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()
            curve_rows.append(row)
            if curves_enabled:
                curve_rows_for_svg = [
                    {
                        **curve_row,
                        "validation_loss": curve_row.get(
                            "validation_loss", curve_row["selection_loss"]
                        ),
                        "validation_accuracy": curve_row.get(
                            "validation_accuracy", curve_row["selection_accuracy"]
                        ),
                    }
                    for curve_row in curve_rows
                ]
                write_training_curves_svg(
                    curve_rows_for_svg, run_dir / "training_curves.svg"
                )
            print(json.dumps({
                **row, "stage_epoch": epoch + 1, "total_epochs": epochs,
                "epoch_seconds": time.perf_counter() - epoch_started,
                **({f"{validation_target_source}_validation_accuracy": validation["accuracy"]}
                   if validation is not None and validation_target_source in {"clean", "noisy"}
                   else {}),
            }), flush=True)
            active_stopping = warmup_stopping if dss_in_warmup else stage_stopping
            if active_stopping.observe(row, {"model": model, "optimizer": optimizer, "scheduler": scheduler}):
                if dss_in_warmup:
                    selector_state = pipeline.objective_consumer.selector
                    if epoch + 1 < dss_warmup:
                        selector_state.warmup_finished = True
                        selector_state.on_cycle_end(epoch)
                    pipeline.state.metadata["warmup_early_stopped"] = True
                    continue
                state.stopped = True
                break
            if early_stopping is not None and early_stopping.stopped and not dss_in_warmup:
                state.stopped = True
                break

        best_path = run_dir / ("last.pt" if report_checkpoint == "last" and not stage_stopping.enabled else "best.pt")
        if stage_stopping.enabled and stage_stopping.counter.best is not None:
            best_path = run_dir / (stage_stopping.path.replace(".", "_") + "_best.pt")
        if not best_path.is_file():
            raise RuntimeError(
                f"No {report_checkpoint} checkpoint exists; increase the total epoch target when resuming"
            )
        best_payload = read_checkpoint(best_path, device)
        model.load_state_dict(best_payload["model"])
        test = evaluate_classification(
            model, test_loader,
            selection_criterion if selection_split == "test" else criterion,
            device,
        )
        final: dict[str, Any] = {
            "event": "final",
            "completed_epochs": last_completed_epoch + 1,
            "global_step": state.step,
            "best_epoch": best_epoch + 1,
            "best_validation_accuracy": best_accuracy,
            "selection_split": selection_split,
            "best_selection_accuracy": best_selection_accuracy,
            "test_selection_leakage": report_checkpoint == "best" and selection_split == "test",
            "selection_metric": selection_metric,
            "best_selection_loss": best_selection_loss,
            "test_checkpoint": best_path.name,
            "test_loss": test["loss"],
            "test_accuracy": test["accuracy"],
        }
        if report_checkpoint == "last" and not stage_stopping.enabled:
            final.update({
                "report_epoch": last_completed_epoch + 1,
                "best_epoch": None, "best_validation_accuracy": None,
                "best_selection_accuracy": None, "best_selection_loss": None,
                "selection_metric": None, "selection_split": None,
            })
        if noise_metadata is not None:
            final["noise"] = noise_metadata
        if device.type == "cuda":
            final["max_cuda_memory_mb"] = torch.cuda.max_memory_allocated(device) / (
                1024 ** 2
            )
        metrics_file.write(json.dumps(final) + "\n")
        print(json.dumps(final), flush=True)
    (run_dir / "final_metrics.json").write_text(
        json.dumps(final, indent=2), encoding="utf-8"
    )
    algorithm.on_run_end(state)
    algorithm.close()
    return run_dir


def run_experiment(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    resume: str | Path | None = None,
) -> Path:
    """Public Python API with the same result contract as the CLI."""

    from lnl_toolbox.training.service import ExperimentService

    return ExperimentService().run(config, output_dir, resume)
