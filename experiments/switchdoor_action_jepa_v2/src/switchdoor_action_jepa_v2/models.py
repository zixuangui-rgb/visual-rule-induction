from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .config import ContractError

LATENT_TOKENS = 49
LATENT_DIM = 768
ACTION_COUNT = 5


def _check_latent(latent: torch.Tensor) -> None:
    if latent.ndim != 3 or tuple(latent.shape[1:]) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError("latent must have shape [B,49,768]")
    if not torch.is_floating_point(latent):
        raise ContractError("latent must be floating point")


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

    def forward(
        self,
        latent: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _check_latent(latent)
        value = self.input(latent.float()) + self.position
        if condition is not None:
            if condition.ndim != 2 or condition.shape != (latent.shape[0], value.shape[-1]):
                raise ContractError("state condition must have shape [B,H]")
            value = value + condition.unsqueeze(1)
        return self.spatial(value)


class ActionPredictor(nn.Module):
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
        if action.ndim != 1 or action.shape[0] != latent.shape[0]:
            raise ContractError("action must have shape [B]")
        action_value = self.action(action.long())
        hidden = self.state(latent, self.condition(action_value))
        return self.output(hidden)

    def predict_next(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        if not float(residual_scale) > 0:
            raise ContractError("residual scale must be positive")
        return latent.float() + self(latent, action) * float(residual_scale)


class StateValue(nn.Module):
    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        self.state = StateAdapter(model_config)
        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.output(self.state(latent).mean(dim=1)).squeeze(-1)


class MatchedDirectQ(nn.Module):
    """Direct action scorer with predictor-matched early action fusion and capacity."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["matched_q_hidden_dim"])
        action_dim = int(model_config["action_embedding_dim"])
        heads = int(model_config["matched_q_attention_heads"])
        feedforward = int(model_config["matched_q_feedforward_dim"])
        layers = int(model_config["matched_q_transformer_layers"])
        dropout = float(model_config["dropout"])
        self.input = nn.Sequential(nn.LayerNorm(LATENT_DIM), nn.Linear(LATENT_DIM, hidden))
        self.position = nn.Parameter(torch.zeros(1, LATENT_TOKENS, hidden))
        self.action = nn.Embedding(ACTION_COUNT, action_dim)
        self.condition = nn.Sequential(
            nn.Linear(action_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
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
        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.normal_(self.position, std=0.02)
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, latent: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        _check_latent(latent)
        if action is not None:
            if action.ndim != 1 or action.shape[0] != latent.shape[0]:
                raise ContractError("action must have shape [B]")
            value = self.input(latent.float()) + self.position
            value = value + self.condition(self.action(action.long())).unsqueeze(1)
            return self.output(self.spatial(value).mean(dim=1)).squeeze(-1)
        actions = torch.arange(ACTION_COUNT, device=latent.device)
        batch = latent.shape[0]
        expanded = (
            latent[:, None, :, :]
            .expand(-1, ACTION_COUNT, -1, -1)
            .reshape(
                batch * ACTION_COUNT,
                LATENT_TOKENS,
                LATENT_DIM,
            )
        )
        expanded_actions = actions[None, :].expand(batch, -1).reshape(-1)
        return self(expanded, expanded_actions).reshape(batch, ACTION_COUNT)


def jepa_action_scores(
    predictor: ActionPredictor,
    value: StateValue,
    latent: torch.Tensor,
    *,
    residual_scale: float,
) -> torch.Tensor:
    _check_latent(latent)
    batch = latent.shape[0]
    expanded = (
        latent[:, None, :, :]
        .expand(-1, ACTION_COUNT, -1, -1)
        .reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)
    )
    actions = (
        torch.arange(ACTION_COUNT, device=latent.device)[None, :].expand(batch, -1).reshape(-1)
    )
    predicted = predictor.predict_next(expanded, actions, residual_scale)
    return value(predicted).reshape(batch, ACTION_COUNT)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
