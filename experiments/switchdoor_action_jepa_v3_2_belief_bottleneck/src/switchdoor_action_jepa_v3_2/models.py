from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .config import ContractError

LATENT_TOKENS = 49
LATENT_DIM = 768
ACTION_COUNT = 5
TARGET_COUNT = 2
TARGET_GREEN = 0
TARGET_BLUE = 1


def _check_latent(latent: torch.Tensor, *, name: str = "latent") -> None:
    if latent.ndim < 3 or tuple(latent.shape[-2:]) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError(f"{name} must end in [49,768]")
    if not torch.is_floating_point(latent):
        raise ContractError(f"{name} must be floating point")


def _check_action(action: torch.Tensor, *, batch_size: int) -> None:
    if tuple(action.shape) != (batch_size,):
        raise ContractError("action must have shape [B]")
    if torch.is_floating_point(action) or action.dtype == torch.bool:
        raise ContractError("action must be an integer tensor")
    if bool(((action < 0) | (action >= ACTION_COUNT)).any()):
        raise ContractError("action is outside [0,5)")


class StateAdapter(nn.Module):
    """Spatial adapter used by the frozen V3.1 ActionPredictor and V3.2 heads."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        heads = int(model_config["attention_heads"])
        feedforward = int(model_config["feedforward_dim"])
        layers = int(model_config["transformer_layers"])
        dropout = float(model_config["dropout"])
        self.hidden_dim = hidden
        self.input = nn.Sequential(nn.LayerNorm(LATENT_DIM), nn.Linear(LATENT_DIM, hidden))
        self.position = nn.Parameter(torch.zeros(1, LATENT_TOKENS, hidden))
        block = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial = nn.TransformerEncoder(
            block,
            num_layers=layers,
            norm=nn.LayerNorm(hidden),
        )
        nn.init.normal_(self.position, std=0.02)

    def forward(
        self,
        latent: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _check_latent(latent)
        if latent.ndim != 3:
            raise ContractError("StateAdapter latent must have shape [B,49,768]")
        value = self.input(latent.float()) + self.position
        if condition is not None:
            expected = (latent.shape[0], self.hidden_dim)
            if tuple(condition.shape) != expected:
                raise ContractError("state condition must have shape [B,H]")
            value = value + condition.float().unsqueeze(1)
        return self.spatial(value)


class ActionPredictor(nn.Module):
    """Exact V3.1 predictor architecture; V3.2 only loads and freezes it."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        action_dim = int(model_config["action_embedding_dim"])
        self.state = StateAdapter(model_config)
        self.action = nn.Embedding(ACTION_COUNT, action_dim)
        self.condition = nn.Sequential(
            nn.Linear(action_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.output = nn.Linear(hidden, LATENT_DIM)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        _check_latent(latent)
        if latent.ndim != 3:
            raise ContractError("predictor latent must have shape [B,49,768]")
        _check_action(action, batch_size=latent.shape[0])
        hidden = self.state(latent, self.condition(self.action(action.long())))
        return self.output(hidden)

    def predict_next(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        scale = float(residual_scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ContractError("residual_scale must be finite and positive")
        return latent.float() + self(latent, action) * scale


class BeliefHead(nn.Module):
    """Read one real L1 WIN successor and predict green/blue belief logits."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        heads = int(model_config.get("belief_attention_heads", model_config["attention_heads"]))
        dropout = float(model_config["dropout"])
        self.spatial = StateAdapter(model_config)
        self.query = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pool = nn.MultiheadAttention(
            hidden,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, TARGET_COUNT),
        )
        nn.init.normal_(self.query, std=0.02)

    def forward(self, win_successor_latent: torch.Tensor) -> torch.Tensor:
        _check_latent(win_successor_latent, name="win_successor_latent")
        if win_successor_latent.ndim != 3:
            raise ContractError("BeliefHead expects win_successor_latent [B,49,768]")
        tokens = self.spatial(win_successor_latent)
        query = self.query.expand(tokens.shape[0], -1, -1)
        pooled, _weights = self.pool(query, tokens, tokens, need_weights=False)
        logits = self.output(pooled[:, 0])
        if tuple(logits.shape) != (tokens.shape[0], TARGET_COUNT):
            raise ContractError("BeliefHead must return logits [B,2]")
        return logits


class DualTargetValue(nn.Module):
    """Score one candidate successor for green and blue, without history input."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        self.spatial = StateAdapter(model_config)
        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, TARGET_COUNT),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, successor_latent: torch.Tensor) -> torch.Tensor:
        _check_latent(successor_latent, name="successor_latent")
        if successor_latent.ndim != 3:
            raise ContractError("DualTargetValue expects successor_latent [B,49,768]")
        scores = self.output(self.spatial(successor_latent).mean(dim=1))
        if tuple(scores.shape) != (successor_latent.shape[0], TARGET_COUNT):
            raise ContractError("DualTargetValue must return scores [B,2]")
        return scores


def candidate_successors(
    predictor: ActionPredictor,
    current_latent: torch.Tensor,
    *,
    residual_scale: float,
) -> torch.Tensor:
    """Predict all five ordered action successors: [B,5,49,768]."""

    _check_latent(current_latent, name="current_latent")
    if current_latent.ndim != 3:
        raise ContractError("candidate_successors expects current_latent [B,49,768]")
    batch = current_latent.shape[0]
    expanded = (
        current_latent[:, None]
        .expand(-1, ACTION_COUNT, -1, -1)
        .reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)
    )
    actions = (
        torch.arange(ACTION_COUNT, device=current_latent.device)
        .unsqueeze(0)
        .expand(batch, -1)
        .reshape(-1)
    )
    return predictor.predict_next(expanded, actions, residual_scale).reshape(
        batch,
        ACTION_COUNT,
        LATENT_TOKENS,
        LATENT_DIM,
    )


def dual_target_action_values(
    value: DualTargetValue,
    successors: torch.Tensor,
) -> torch.Tensor:
    """Score candidate successors and preserve [green, blue] column order."""

    _check_latent(successors, name="successors")
    if successors.ndim != 4 or successors.shape[1] != ACTION_COUNT:
        raise ContractError("successors must have shape [B,5,49,768]")
    batch = successors.shape[0]
    return value(successors.reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)).reshape(
        batch, ACTION_COUNT, TARGET_COUNT
    )


def weighted_action_scores(
    target_values: torch.Tensor,
    belief: torch.Tensor,
) -> torch.Tensor:
    """Combine [Vgreen,Vblue] with a probability belief over the two targets."""

    if target_values.ndim != 3 or tuple(target_values.shape[1:]) != (
        ACTION_COUNT,
        TARGET_COUNT,
    ):
        raise ContractError("target_values must have shape [B,5,2]")
    if not torch.is_floating_point(target_values) or not bool(torch.isfinite(target_values).all()):
        raise ContractError("target_values must be finite floating point")
    if tuple(belief.shape) != (target_values.shape[0], TARGET_COUNT):
        raise ContractError("belief must have shape [B,2]")
    if not torch.is_floating_point(belief) or not bool(torch.isfinite(belief).all()):
        raise ContractError("belief must be finite floating-point probabilities")
    if bool((belief < 0).any()) or not bool(
        torch.isclose(
            belief.sum(dim=1),
            torch.ones(belief.shape[0], device=belief.device, dtype=belief.dtype),
            atol=1e-5,
            rtol=1e-5,
        ).all()
    ):
        raise ContractError("belief rows must be non-negative and sum to one")
    return (target_values * belief[:, None, :]).sum(dim=-1)


def belief_weighted_action_scores(
    predictor: ActionPredictor,
    value: DualTargetValue,
    current_latent: torch.Tensor,
    belief: torch.Tensor,
    *,
    residual_scale: float,
) -> torch.Tensor:
    successors = candidate_successors(
        predictor,
        current_latent,
        residual_scale=residual_scale,
    )
    return weighted_action_scores(dual_target_action_values(value, successors), belief)


def parameter_count(module: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )


def architecture_identity(
    model_config: Mapping[str, Any],
    *,
    belief_head: BeliefHead,
    dual_value: DualTargetValue,
    predictor: ActionPredictor,
) -> dict[str, Any]:
    return {
        "contract": "action-jepa-v3.2-explicit-belief-models-v1",
        "latent_shape": [LATENT_TOKENS, LATENT_DIM],
        "action_count": ACTION_COUNT,
        "target_order": ["green", "blue"],
        "belief_input": "final_real_l1_win_successor_tokens",
        "value_input": "one_candidate_successor_only",
        "model_config": dict(model_config),
        "parameter_counts": {
            "belief_head": parameter_count(belief_head),
            "dual_value": parameter_count(dual_value),
            "external_frozen_predictor": parameter_count(predictor),
        },
    }
