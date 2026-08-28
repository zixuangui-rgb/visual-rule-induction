"""Trainable predictor and latent-only value bridge."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .contracts import ContractError

LATENT_TOKENS = 49
LATENT_DIM = 768
ACTION_COUNT = 5
RULE_CONDITION_COUNT = 3


def _check_latent(latent: torch.Tensor) -> None:
    if latent.ndim != 3 or tuple(latent.shape[1:]) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError("latent must have shape [B,49,768]")
    if not torch.is_floating_point(latent) or not torch.isfinite(latent).all():
        raise ContractError("latent must be finite floating point")


def _check_ids(value: torch.Tensor, *, batch: int, count: int, label: str) -> None:
    if value.ndim != 1 or value.shape[0] != batch:
        raise ContractError(f"{label} must have shape [B]")
    if torch.is_floating_point(value) or bool(((value < 0) | (value >= count)).any()):
        raise ContractError(f"{label} contains an out-of-range identity")


class StateAdapter(nn.Module):
    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        heads = int(model_config["attention_heads"])
        feedforward = int(model_config["feedforward_dim"])
        layers = int(model_config["transformer_layers"])
        dropout = float(model_config["dropout"])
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
        self.spatial = nn.TransformerEncoder(block, num_layers=layers, norm=nn.LayerNorm(hidden))
        nn.init.normal_(self.position, std=0.02)

    def forward(self, latent: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        _check_latent(latent)
        hidden = self.input(latent.float()) + self.position
        if condition is not None:
            if condition.ndim != 2 or condition.shape != (latent.shape[0], hidden.shape[-1]):
                raise ContractError("state condition must have shape [B,H]")
            hidden = hidden + condition.unsqueeze(1)
        return self.spatial(hidden)


class RuleConditionedActionPredictor(nn.Module):
    """Jointly fuse current spatial latent, action and typed-rule condition."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        action_dim = int(model_config["action_embedding_dim"])
        rule_dim = int(model_config["rule_embedding_dim"])
        self.state = StateAdapter(model_config)
        self.action = nn.Embedding(ACTION_COUNT, action_dim)
        self.rule = nn.Embedding(RULE_CONDITION_COUNT, rule_dim)
        self.condition = nn.Sequential(
            nn.Linear(action_dim + rule_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.output = nn.Linear(hidden, LATENT_DIM)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        current_vjepa_latent: torch.Tensor,
        candidate_action: torch.Tensor,
        typed_rule_condition: torch.Tensor,
    ) -> torch.Tensor:
        _check_latent(current_vjepa_latent)
        batch = current_vjepa_latent.shape[0]
        _check_ids(candidate_action, batch=batch, count=ACTION_COUNT, label="candidate_action")
        _check_ids(
            typed_rule_condition,
            batch=batch,
            count=RULE_CONDITION_COUNT,
            label="typed_rule_condition",
        )
        condition = self.condition(
            torch.cat(
                (
                    self.action(candidate_action.long()),
                    self.rule(typed_rule_condition.long()),
                ),
                dim=-1,
            )
        )
        return self.output(self.state(current_vjepa_latent, condition))

    def predict_next(
        self,
        current_vjepa_latent: torch.Tensor,
        candidate_action: torch.Tensor,
        typed_rule_condition: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        if not float(residual_scale) > 0:
            raise ContractError("residual_scale must be positive")
        residual = self(
            current_vjepa_latent,
            candidate_action,
            typed_rule_condition,
        )
        return current_vjepa_latent.float() + residual * float(residual_scale)


class StateValue(nn.Module):
    """A rule/action/private-state-free readout over one successor latent."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        self.state = StateAdapter(model_config)
        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, successor_vjepa_latent: torch.Tensor) -> torch.Tensor:
        return self.output(self.state(successor_vjepa_latent).mean(dim=1)).squeeze(-1)


def score_all_actions(
    predictor: RuleConditionedActionPredictor,
    value: StateValue,
    current_vjepa_latent: torch.Tensor,
    typed_rule_condition: torch.Tensor,
    *,
    residual_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call the predictor once for every action and return latents plus values."""

    _check_latent(current_vjepa_latent)
    batch = current_vjepa_latent.shape[0]
    _check_ids(
        typed_rule_condition,
        batch=batch,
        count=RULE_CONDITION_COUNT,
        label="typed_rule_condition",
    )
    expanded = current_vjepa_latent[:, None].expand(-1, ACTION_COUNT, -1, -1).reshape(
        batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM
    )
    actions = torch.arange(ACTION_COUNT, device=current_vjepa_latent.device)[None].expand(
        batch, -1
    )
    rules = typed_rule_condition[:, None].expand(-1, ACTION_COUNT)
    predicted = predictor.predict_next(
        expanded,
        actions.reshape(-1),
        rules.reshape(-1),
        residual_scale,
    ).reshape(batch, ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)
    scores = value(predicted.reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)).reshape(
        batch, ACTION_COUNT
    )
    return predicted, scores


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Hash tensor names and values without depending on torch serialization bytes."""

    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ContractError("model_state must map string names to tensors")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        digest.update(b"\n")
    return digest.hexdigest()


__all__ = [
    "ACTION_COUNT",
    "LATENT_DIM",
    "LATENT_TOKENS",
    "RULE_CONDITION_COUNT",
    "RuleConditionedActionPredictor",
    "StateAdapter",
    "StateValue",
    "parameter_count",
    "score_all_actions",
    "state_dict_sha256",
]
