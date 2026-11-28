"""DSS objective consumer: BASE + MDA + matching + CCS."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from typing import Any

import torch
from torch import Tensor

from lnl_toolbox.core.objectives import ObjectiveResult
from lnl_toolbox.selectors.dss import DSSSelectorState

from .masked_risk import candidate_masked_cross_entropy


class DSSObjective:
    """Own the DSS batch-mean masked classification objective."""

    def __init__(
        self,
        num_samples: int,
        num_classes: int,
        total_epochs: int,
        *,
        warmup_epochs: int = 30,
        alpha: float = 0.10,
        prior_decay: float = 0.99,
        mda: bool = True,
        ccs: bool = True,
    ) -> None:
        self._sample_ids: Tensor | None = None
        self._sample_ids_digest: str | None = None
        self.selector = DSSSelectorState(
            num_samples,
            num_classes,
            total_epochs,
            warmup_epochs=warmup_epochs,
            alpha=alpha,
            prior_decay=prior_decay,
            mda=mda,
            ccs=ccs,
        )

    def bind_sample_ids(self, sample_ids: Tensor) -> None:
        ids = torch.as_tensor(sample_ids, dtype=torch.long, device="cpu")
        if ids.ndim != 1 or ids.numel() != self.selector.num_samples:
            raise ValueError("DSS sample ID count does not match selector state")
        ids = ids.sort().values
        if ids.unique_consecutive().numel() != ids.numel():
            raise ValueError("DSS sample IDs must be unique")
        self._sample_ids = ids
        self._sample_ids_digest = hashlib.sha256(
            ids.numpy().astype("<i8", copy=False).tobytes()
        ).hexdigest()

    def on_cycle_start(self, state: Any) -> None:
        self.selector.on_cycle_start(int(state.cycle))

    def on_cycle_end(self, state: Any) -> None:
        self.selector.on_cycle_end(int(state.cycle))

    def compute(
        self,
        *,
        logits: Tensor,
        noisy_targets: Tensor,
        sample_indices: Tensor,
        base_loss: Any,
        metadata: Mapping[str, Any],
    ) -> ObjectiveResult:
        del base_loss
        epoch = int(metadata["epoch"])
        if self._sample_ids is not None:
            ids = sample_indices.detach().to(device="cpu", dtype=torch.long).contiguous()
            slots = torch.searchsorted(self._sample_ids, ids)
            if bool((slots >= self._sample_ids.numel()).any()) or not torch.equal(self._sample_ids[slots], ids):
                raise ValueError("DSS batch contains a sample ID outside its training split")
            sample_indices = slots
        selected_cpu, excluded_cpu = self.selector.masks(
            sample_indices, noisy_targets
        )
        probabilities = logits.softmax(dim=1).detach()
        self.selector.observe(
            sample_indices, noisy_targets, probabilities, epoch
        )
        selected = selected_cpu.to(logits.device)
        excluded = excluded_cpu.to(logits.device)
        per_sample = candidate_masked_cross_entropy(
            logits, noisy_targets, excluded
        )
        objective = (per_sample * selected.to(per_sample.dtype)).mean()
        reporting_loss = (
            per_sample[selected].mean()
            if bool(selected.any())
            else per_sample.detach().sum() * 0.0
        )
        return ObjectiveResult(
            objective=objective,
            selected_mask=selected,
            reporting_loss=reporting_loss,
            metrics={
                "excluded_class_ratio": float(excluded.float().mean().item()),
            },
        )

    def state_dict(self) -> dict[str, Any]:
        state = {"selector": self.selector.state_dict()}
        if self._sample_ids_digest is not None:
            state["sample_ids_digest"] = self._sample_ids_digest
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("sample_ids_digest") != self._sample_ids_digest:
            raise ValueError("DSS checkpoint sample ID mapping mismatch")
        selector_state = state.get("selector")
        if not isinstance(selector_state, Mapping):
            raise ValueError("DSS objective state is missing selector state")
        self.selector.load_state_dict(selector_state)


__all__ = ["DSSObjective"]
