from __future__ import annotations

"""Opt-in model output contract for consumers of learned features."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class FeatureOutput:
    """Logits and a two-dimensional representation from one forward pass."""

    logits: Tensor
    features: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.logits, Tensor) or not isinstance(
            self.features,
            Tensor,
        ):
            raise TypeError("FeatureOutput values must be tensors")
        if self.logits.ndim != 2 or self.features.ndim != 2:
            raise ValueError(
                "FeatureOutput tensors must have shape [B, D]"
            )
        if self.logits.shape[0] != self.features.shape[0]:
            raise ValueError(
                "FeatureOutput logits and features must share batch size"
            )
        if self.logits.device != self.features.device:
            raise ValueError(
                "FeatureOutput logits and features must share a device"
            )
        if not bool(torch.isfinite(self.logits).all()) or not bool(
            torch.isfinite(self.features).all()
        ):
            raise ValueError("FeatureOutput tensors must be finite")


def forward_with_features(
    model: nn.Module,
    inputs: Tensor,
) -> FeatureOutput:
    """Call the explicit feature API without changing ordinary ``forward``."""

    method = getattr(model, "forward_with_features", None)
    if not callable(method):
        if _torchvision_resnet_classifier(model) is not None:
            values = model.maxpool(model.relu(model.bn1(model.conv1(inputs))))
            values = model.layer4(model.layer3(model.layer2(model.layer1(values))))
            features = torch.flatten(model.avgpool(values), 1)
            return FeatureOutput(model.fc(features), features)
        raise TypeError(
            f"model {type(model).__name__} does not expose "
            "forward_with_features()"
        )
    output: Any = method(inputs)
    if isinstance(output, FeatureOutput):
        return output
    if isinstance(output, dict) and {
        "logits",
        "features",
    }.issubset(output):
        return FeatureOutput(output["logits"], output["features"])
    if isinstance(output, (tuple, list)) and len(output) == 2:
        return FeatureOutput(output[0], output[1])
    raise TypeError(
        "forward_with_features() must return FeatureOutput or "
        "(logits, features)"
    )


def _torchvision_resnet_classifier(model: nn.Module) -> nn.Linear | None:
    if type(model).__module__ == "torchvision.models.resnet":
        classifier = getattr(model, "fc", None)
        if isinstance(classifier, nn.Linear):
            return classifier
    return None


def classifier_parameters(model: nn.Module) -> tuple[Tensor, Tensor | None]:
    """Return the final linear classifier through a model-neutral contract."""

    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, nn.Linear):
        return classifier.weight, classifier.bias
    if isinstance(classifier, nn.Sequential):
        for module in reversed(tuple(classifier)):
            if isinstance(module, nn.Linear):
                return module.weight, module.bias
    classifier = _torchvision_resnet_classifier(model)
    if classifier is not None:
        return classifier.weight, classifier.bias
    raise TypeError(
        f"model {type(model).__name__} has no discoverable linear classifier"
    )


def validate_objective(value: Tensor) -> Tensor:
    """Validate the scalar, differentiable objective consumer contract."""

    if not torch.is_tensor(value) or value.ndim != 0:
        raise ValueError("objective consumer must return a scalar tensor")
    if not value.requires_grad:
        raise ValueError("objective consumer output must require gradients")
    if not bool(torch.isfinite(value.detach()).item()):
        raise ValueError("objective consumer output must be finite")
    return value


__all__ = [
    "FeatureOutput",
    "classifier_parameters",
    "forward_with_features",
    "validate_objective",
]
