"""Registered predictor, scalar-readout and direct-policy model families."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from switchdoor_stage4.model import (
    ACTION_COUNT,
    LATENT_DIM,
    LATENT_TOKENS,
    RULE_CONDITION_COUNT,
    RuleConditionedActionPredictor,
    StateAdapter,
    StateValue,
    parameter_count,
    state_dict_sha256,
)
from torch import nn

from .config import predictor_candidate
from .contracts import ContractError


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


class _PredictNextMixin:
    def predict_next(
        self,
        current_vjepa_latent: torch.Tensor,
        candidate_action: torch.Tensor,
        typed_rule_condition: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        if not float(residual_scale) > 0:
            raise ContractError("residual_scale must be positive")
        residual = self(  # type: ignore[misc]
            current_vjepa_latent,
            candidate_action,
            typed_rule_condition,
        )
        return current_vjepa_latent.float() + residual * float(residual_scale)


def _encoder_layer(config: Mapping[str, Any]) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        d_model=int(config["hidden_dim"]),
        nhead=int(config["attention_heads"]),
        dim_feedforward=int(config["feedforward_dim"]),
        dropout=float(config["dropout"]),
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class ConditionTokenPredictor(_PredictNextMixin, nn.Module):
    """Keep action and rule as independent global tokens throughout attention."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(config["hidden_dim"])
        self.input = nn.Sequential(nn.LayerNorm(LATENT_DIM), nn.Linear(LATENT_DIM, hidden))
        self.spatial_position = nn.Parameter(torch.zeros(1, LATENT_TOKENS, hidden))
        self.action = nn.Embedding(ACTION_COUNT, hidden)
        self.rule = nn.Embedding(RULE_CONDITION_COUNT, hidden)
        self.token_type = nn.Parameter(torch.zeros(1, 2, hidden))
        self.transformer = nn.TransformerEncoder(
            _encoder_layer(config),
            num_layers=int(config["transformer_layers"]),
            norm=nn.LayerNorm(hidden),
        )
        self.output = nn.Linear(hidden, LATENT_DIM)
        nn.init.normal_(self.spatial_position, std=0.02)
        nn.init.normal_(self.token_type, std=0.02)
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
        spatial = self.input(current_vjepa_latent.float()) + self.spatial_position
        conditions = (
            torch.stack(
                (
                    self.action(candidate_action.long()),
                    self.rule(typed_rule_condition.long()),
                ),
                dim=1,
            )
            + self.token_type
        )
        hidden = self.transformer(torch.cat((spatial, conditions), dim=1))
        return self.output(hidden[:, :LATENT_TOKENS])


class FiLMPredictor(_PredictNextMixin, nn.Module):
    """Apply bounded action/rule FiLM after every spatial transformer block."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(config["hidden_dim"])
        layers = int(config["transformer_layers"])
        self.input = nn.Sequential(nn.LayerNorm(LATENT_DIM), nn.Linear(LATENT_DIM, hidden))
        self.position = nn.Parameter(torch.zeros(1, LATENT_TOKENS, hidden))
        self.action = nn.Embedding(ACTION_COUNT, int(config["action_embedding_dim"]))
        self.rule = nn.Embedding(RULE_CONDITION_COUNT, int(config["rule_embedding_dim"]))
        condition_dim = int(config["action_embedding_dim"]) + int(config["rule_embedding_dim"])
        self.condition = nn.Sequential(
            nn.Linear(condition_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, layers * hidden * 2),
        )
        self.blocks = nn.ModuleList(_encoder_layer(config) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.final_norm = nn.LayerNorm(hidden)
        self.output = nn.Linear(hidden, LATENT_DIM)
        nn.init.normal_(self.position, std=0.02)
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)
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
        raw = torch.cat(
            (
                self.action(candidate_action.long()),
                self.rule(typed_rule_condition.long()),
            ),
            dim=-1,
        )
        film = self.condition(raw).reshape(batch, len(self.blocks), 2, -1)
        hidden = self.input(current_vjepa_latent.float()) + self.position
        for index, (block, norm) in enumerate(zip(self.blocks, self.norms, strict=True)):
            hidden = block(hidden)
            scale = 0.1 * torch.tanh(film[:, index, 0]).unsqueeze(1)
            shift = film[:, index, 1].unsqueeze(1)
            hidden = norm(hidden * (1.0 + scale) + shift)
        return self.output(self.final_norm(hidden))


class DirectPolicy(nn.Module):
    """Non-JEPA diagnostic: current latent plus typed rule to five action logits."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(config["hidden_dim"])
        self.state = StateAdapter(config)
        self.rule = nn.Embedding(RULE_CONDITION_COUNT, int(config["rule_embedding_dim"]))
        self.condition = nn.Sequential(
            nn.Linear(int(config["rule_embedding_dim"]), hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.output = nn.Linear(hidden, ACTION_COUNT)

    def forward(
        self, current_vjepa_latent: torch.Tensor, typed_rule_condition: torch.Tensor
    ) -> torch.Tensor:
        _check_latent(current_vjepa_latent)
        batch = current_vjepa_latent.shape[0]
        _check_ids(
            typed_rule_condition,
            batch=batch,
            count=RULE_CONDITION_COUNT,
            label="typed_rule_condition",
        )
        condition = self.condition(self.rule(typed_rule_condition.long()))
        return self.output(self.state(current_vjepa_latent, condition).mean(dim=1))


def build_predictor(candidate_id: str, config: Mapping[str, Any]) -> nn.Module:
    architecture = predictor_candidate(candidate_id)["architecture"]
    if architecture == "broadcast_add":
        return RuleConditionedActionPredictor(config)
    if architecture == "separate_action_and_rule_tokens":
        return ConditionTokenPredictor(config)
    if architecture == "per_transformer_block_action_rule_film":
        return FiLMPredictor(config)
    raise ContractError(f"unknown predictor architecture: {architecture}")


def build_readout(config: Mapping[str, Any]) -> StateValue:
    """All readout candidates deliberately share this deployment architecture."""

    return StateValue(config)


__all__ = [
    "ConditionTokenPredictor",
    "DirectPolicy",
    "FiLMPredictor",
    "build_predictor",
    "build_readout",
    "parameter_count",
    "state_dict_sha256",
]
