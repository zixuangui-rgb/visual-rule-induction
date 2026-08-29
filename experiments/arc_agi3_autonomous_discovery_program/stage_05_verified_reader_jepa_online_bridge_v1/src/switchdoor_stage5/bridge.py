"""Frozen typed-rule token to paired Stage 4B predictor/readout adapter."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from switchdoor_ab.contracts import TypedRule

from .belief import VerifiedRuleToken
from .config import load_config
from .contracts import ContractError, InfrastructureError, ModelOutputError


@dataclass(frozen=True, slots=True)
class ActionPredictionReceipt:
    action_index: int
    action: str
    predicted_successor_sha256: str | None
    score: float | None


@dataclass(frozen=True, slots=True)
class DecisionReceipt:
    schema: str
    stack_id: str
    predictor_route: str
    rule_input: str
    rule_input_source: str
    chosen_action_index: int | None
    chosen_action: str | None
    action_predictions: tuple[ActionPredictionReceipt, ...]
    model_output_status: str
    optimizer_updates: int
    prediction_written_to_fact_or_belief: bool

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["action_predictions"] = [asdict(item) for item in self.action_predictions]
        return value


def route_for_token(token: VerifiedRuleToken) -> tuple[str, int]:
    rule_ids = load_config()["jepa"]["rule_ids"]
    if token.mapping is TypedRule.UNKNOWN:
        return "rule_blind_jepa", int(rule_ids["blind_constant"])
    if token.mapping is TypedRule.SAME_COLOR:
        return "oracle_rule_jepa", int(rule_ids["same_color"])
    if token.mapping is TypedRule.CROSS_COLOR:
        return "oracle_rule_jepa", int(rule_ids["cross_color"])
    raise ContractError("unregistered typed rule")


class FrozenJepaDecisionBridge:
    """No private mapping argument exists; routing depends only on the typed token."""

    def __init__(
        self,
        *,
        stack_id: str,
        oracle_predictor: torch.nn.Module,
        oracle_residual_scale: float,
        blind_predictor: torch.nn.Module,
        blind_residual_scale: float,
        readout: torch.nn.Module,
    ) -> None:
        if (
            not math.isfinite(oracle_residual_scale)
            or not math.isfinite(blind_residual_scale)
            or oracle_residual_scale <= 0
            or blind_residual_scale <= 0
        ):
            raise ContractError("residual scales must be positive")
        self.stack_id = stack_id
        self.oracle_predictor = oracle_predictor
        self.oracle_residual_scale = float(oracle_residual_scale)
        self.blind_predictor = blind_predictor
        self.blind_residual_scale = float(blind_residual_scale)
        self.readout = readout
        for model in (oracle_predictor, blind_predictor, readout):
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            if model.training or any(parameter.requires_grad for parameter in model.parameters()):
                raise ContractError("JEPA decision bridge requires frozen modules")

    @staticmethod
    def _tensor_sha256(value: torch.Tensor) -> str:
        return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    def decide(self, current_latent: torch.Tensor, token: VerifiedRuleToken) -> DecisionReceipt:
        if current_latent.ndim == 2:
            current_latent = current_latent.unsqueeze(0)
        if tuple(current_latent.shape) != (1, 49, 768) or not torch.isfinite(current_latent).all():
            raise ContractError("current latent must be finite [1,49,768]")
        route, rule_id = route_for_token(token)
        predictor = self.oracle_predictor if route == "oracle_rule_jepa" else self.blind_predictor
        scale = (
            self.oracle_residual_scale if route == "oracle_rule_jepa" else self.blind_residual_scale
        )
        device = next(predictor.parameters()).device
        current = current_latent.to(device)
        expanded = current.expand(5, -1, -1)
        actions = torch.arange(5, dtype=torch.long, device=device)
        rules = torch.full((5,), rule_id, dtype=torch.long, device=device)
        action_names = tuple(load_config()["jepa"]["action_order"])
        try:
            with torch.inference_mode():
                predicted = predictor.predict_next(expanded, actions, rules, scale)  # type: ignore[attr-defined]
                if not isinstance(predicted, torch.Tensor):
                    raise ModelOutputError("JEPA predictor returned a non-tensor")
                if tuple(predicted.shape) != (5, 49, 768):
                    raise ModelOutputError("JEPA predictor shape changed")
                if not torch.isfinite(predicted).all():
                    raise ModelOutputError("JEPA predictor produced non-finite output")
                scores = self.readout(predicted)
            if not isinstance(scores, torch.Tensor):
                raise ModelOutputError("JEPA readout returned a non-tensor")
            if tuple(scores.shape) != (5,):
                raise ModelOutputError("JEPA readout shape changed")
            if not torch.isfinite(scores).all():
                raise ModelOutputError("JEPA readout produced non-finite output")
            chosen = int(torch.argmax(scores).item())
            receipts = tuple(
                ActionPredictionReceipt(
                    index,
                    str(action_names[index]),
                    self._tensor_sha256(predicted[index]),
                    float(scores[index].detach().cpu()),
                )
                for index in range(5)
            )
            return DecisionReceipt(
                schema="switchdoor-stage5-jepa-decision-v1",
                stack_id=self.stack_id,
                predictor_route=route,
                rule_input=token.mapping.value,
                rule_input_source=token.provenance,
                chosen_action_index=chosen,
                chosen_action=str(action_names[chosen]),
                action_predictions=receipts,
                model_output_status="ok",
                optimizer_updates=0,
                prediction_written_to_fact_or_belief=False,
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise InfrastructureError("JEPA inference exhausted accelerator memory") from exc
        except RuntimeError as exc:
            detail = str(exc).lower()
            infrastructure_markers = (
                "out of memory",
                "cuda",
                "mps",
                "device",
                "cublas",
                "cudnn",
                "backend",
            )
            if any(marker in detail for marker in infrastructure_markers):
                raise InfrastructureError("JEPA inference backend failed") from exc
            return self._invalid_receipt(route, token, action_names)
        except (AttributeError, IndexError, ModelOutputError, OverflowError, TypeError, ValueError):
            return self._invalid_receipt(route, token, action_names)

    def _invalid_receipt(
        self, route: str, token: VerifiedRuleToken, action_names: tuple[str, ...]
    ) -> DecisionReceipt:
        """Retain attributable model/output failures in the fixed denominator."""

        return DecisionReceipt(
            schema="switchdoor-stage5-jepa-decision-v1",
            stack_id=self.stack_id,
            predictor_route=route,
            rule_input=token.mapping.value,
            rule_input_source=token.provenance,
            chosen_action_index=None,
            chosen_action=None,
            action_predictions=tuple(
                ActionPredictionReceipt(index, str(action_names[index]), None, None)
                for index in range(5)
            ),
            model_output_status="invalid_model_output",
            optimizer_updates=0,
            prediction_written_to_fact_or_belief=False,
        )


__all__ = [
    "ActionPredictionReceipt",
    "DecisionReceipt",
    "FrozenJepaDecisionBridge",
    "route_for_token",
]
