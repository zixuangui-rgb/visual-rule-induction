"""A narrow latent-successor service and five-action planner with no exact bypass."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from .contracts import ContractError, ModelOutputError
from .model import ACTION_COUNT, RuleConditionedActionPredictor, StateValue


@dataclass(frozen=True, slots=True)
class SuccessorBatch:
    latents: torch.Tensor
    predictor_receipts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PlannerDecision:
    chosen_action_index: int
    scores: tuple[float, ...]
    predictor_receipts: tuple[str, ...]
    successor_latents: torch.Tensor


def freeze_module(module: torch.nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def _require_frozen(module: torch.nn.Module, label: str) -> None:
    if module.training or any(parameter.requires_grad for parameter in module.parameters()):
        raise ContractError(f"{label} must be eval-mode and frozen during planning")


class BoundLatentSuccessor:
    """Bind the oracle rule inside the predictor boundary, outside the planner."""

    def __init__(
        self,
        predictor: RuleConditionedActionPredictor,
        current_vjepa_latent: torch.Tensor,
        typed_rule_condition: int,
        *,
        residual_scale: float,
    ) -> None:
        _require_frozen(predictor, "predictor")
        if current_vjepa_latent.ndim != 3 or current_vjepa_latent.shape[0] != 1:
            raise ContractError("bound successor requires one [1,49,768] current latent")
        if typed_rule_condition not in (0, 1, 2):
            raise ContractError("bound successor received an unknown rule condition")
        if not float(residual_scale) > 0:
            raise ContractError("residual_scale must be positive")
        self._predictor = predictor
        self._current = current_vjepa_latent
        self._rule_id = typed_rule_condition
        self._scale = float(residual_scale)
        self.calls = 0

    def predict_all(self) -> SuccessorBatch:
        actions = torch.arange(ACTION_COUNT, device=self._current.device)
        current = self._current.expand(ACTION_COUNT, -1, -1)
        rules = torch.full(
            (ACTION_COUNT,), self._rule_id, dtype=torch.long, device=self._current.device
        )
        with torch.inference_mode():
            predicted = self._predictor.predict_next(current, actions, rules, self._scale)
        if predicted.shape != current.shape:
            raise ContractError("predictor changed the registered successor-latent shape")
        if not torch.isfinite(predicted).all():
            raise ModelOutputError("predictor produced a non-finite successor latent")
        self.calls += ACTION_COUNT
        receipts = []
        for action, latent in enumerate(predicted):
            digest = hashlib.sha256()
            digest.update(str(action).encode("ascii"))
            digest.update(latent.detach().cpu().contiguous().numpy().tobytes())
            receipts.append(digest.hexdigest())
        return SuccessorBatch(predicted, tuple(receipts))


def choose_first_action(successor: BoundLatentSuccessor, value: StateValue) -> PlannerDecision:
    """Choose from five predicted successors; registered order resolves exact ties."""

    _require_frozen(value, "Value")
    batch = successor.predict_all()
    if batch.latents.shape[0] != ACTION_COUNT or len(batch.predictor_receipts) != ACTION_COUNT:
        raise ContractError("planner did not receive one successor receipt per action")
    with torch.inference_mode():
        scores = value(batch.latents)
    if scores.shape != (ACTION_COUNT,):
        raise ContractError("Value changed the registered five-score output shape")
    if not torch.isfinite(scores).all():
        raise ModelOutputError("Value produced a non-finite action score")
    chosen = int(torch.argmax(scores).item())
    return PlannerDecision(
        chosen_action_index=chosen,
        scores=tuple(float(item) for item in scores.detach().cpu().tolist()),
        predictor_receipts=batch.predictor_receipts,
        successor_latents=batch.latents,
    )


__all__ = [
    "BoundLatentSuccessor",
    "PlannerDecision",
    "SuccessorBatch",
    "choose_first_action",
    "freeze_module",
]
