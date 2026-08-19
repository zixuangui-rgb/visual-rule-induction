"""Minimal state-dict-compatible definition of the frozen J2f Predictor.

This module deliberately contains no checkpoint discovery. R1 binds checkpoint
locations at runtime in :mod:`switchdoor_r1.sources` and verifies their identity
before constructing this model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

LATENT_TOKENS = 49
LATENT_DIM = 768
CONTEXT_DIM = 128
ACTION_COUNT = 5


@dataclass(frozen=True)
class J2PredictorConfig:
    d_model: int = CONTEXT_DIM
    history_patch_dim: int = 24
    transformer_layers: int = 2
    attention_heads: int = 4
    feedforward_dim: int = 256
    dropout: float = 0.0
    action_embedding_dim: int = 32
    action_vocabulary_size: int = ACTION_COUNT

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> J2PredictorConfig:
        expected = {
            "d_model",
            "history_patch_dim",
            "transformer_layers",
            "attention_heads",
            "feedforward_dim",
            "dropout",
            "action_embedding_dim",
            "action_vocabulary_size",
        }
        missing = expected - set(value)
        if missing:
            raise ValueError(f"predictor config is missing fields: {sorted(missing)}")
        return cls(**{key: value[key] for key in expected})


class FrameSummaryEncoder(nn.Module):
    def __init__(self, d_model: int, patch_dim: int):
        super().__init__()
        self.patch = nn.Sequential(
            nn.LayerNorm(LATENT_DIM),
            nn.Linear(LATENT_DIM, patch_dim),
            nn.GELU(),
        )
        self.summary = nn.Sequential(
            nn.Linear(LATENT_TOKENS * patch_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if tuple(value.shape[-2:]) != (LATENT_TOKENS, LATENT_DIM):
            raise ValueError("latent frame must end in [49,768]")
        return self.summary(self.patch(value.float()).flatten(start_dim=-2))


class NextLatentPredictor(nn.Module):
    """History-conditioned spatial residual predictor used by J2f."""

    def __init__(self, config: J2PredictorConfig | Mapping[str, Any]):
        super().__init__()
        if not isinstance(config, J2PredictorConfig):
            config = J2PredictorConfig.from_mapping(config)
        d_model = int(config.d_model)
        action_dim = int(config.action_embedding_dim)
        layers = int(config.transformer_layers)
        heads = int(config.attention_heads)
        feedforward = int(config.feedforward_dim)
        dropout = float(config.dropout)

        self.frame_summary = FrameSummaryEncoder(
            d_model,
            int(config.history_patch_dim),
        )
        self.action_embedding = nn.Embedding(
            int(config.action_vocabulary_size),
            action_dim,
        )
        self.transition = nn.Sequential(
            nn.Linear(d_model * 3 + action_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        history_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.history_encoder = nn.TransformerEncoder(
            history_layer,
            num_layers=layers,
            norm=nn.LayerNorm(d_model),
        )
        self.rule_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.history_position = nn.Parameter(torch.zeros(1, 3, d_model))

        self.current_patch = nn.Sequential(
            nn.LayerNorm(LATENT_DIM),
            nn.Linear(LATENT_DIM, d_model),
        )
        self.spatial_position = nn.Parameter(torch.zeros(1, LATENT_TOKENS, d_model))
        self.condition = nn.Sequential(
            nn.Linear(d_model + action_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        spatial_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial_encoder = nn.TransformerEncoder(
            spatial_layer,
            num_layers=layers,
            norm=nn.LayerNorm(d_model),
        )
        self.output = nn.Linear(d_model, LATENT_DIM)
        nn.init.normal_(self.rule_token, std=0.02)
        nn.init.normal_(self.history_position, std=0.02)
        nn.init.normal_(self.spatial_position, std=0.02)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def encode_history(
        self,
        support_before: torch.Tensor,
        support_action: torch.Tensor,
        support_after: torch.Tensor,
        history_valid: torch.Tensor,
    ) -> torch.Tensor:
        if support_before.shape != support_after.shape:
            raise ValueError("support before/after shapes differ")
        if support_before.ndim != 4 or tuple(support_before.shape[1:]) != (
            2,
            LATENT_TOKENS,
            LATENT_DIM,
        ):
            raise ValueError("support latents must have shape [B,2,49,768]")
        if tuple(support_action.shape) != tuple(support_before.shape[:2]):
            raise ValueError("support action shape differs")
        if tuple(history_valid.shape) != tuple(support_before.shape[:2]):
            raise ValueError("history_valid shape differs")
        batch = support_before.shape[0]
        before = self.frame_summary(support_before.flatten(0, 1)).reshape(
            batch,
            2,
            -1,
        )
        after = self.frame_summary(support_after.flatten(0, 1)).reshape(
            batch,
            2,
            -1,
        )
        action = self.action_embedding(support_action.long())
        transition = self.transition(torch.cat((before, action, after, after - before), dim=-1))
        valid = history_valid.bool()
        transition = transition.masked_fill(~valid.unsqueeze(-1), 0.0)
        sequence = torch.cat(
            (self.rule_token.expand(batch, -1, -1), transition),
            dim=1,
        )
        sequence = sequence + self.history_position
        padding = torch.cat(
            (
                torch.zeros(
                    batch,
                    1,
                    dtype=torch.bool,
                    device=history_valid.device,
                ),
                ~valid,
            ),
            dim=1,
        )
        encoded = self.history_encoder(
            sequence,
            src_key_padding_mask=padding,
        )
        return encoded[:, 0]

    def predict_normalized_delta(
        self,
        history_context: torch.Tensor,
        current: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        if current.ndim != 3 or tuple(current.shape[1:]) != (
            LATENT_TOKENS,
            LATENT_DIM,
        ):
            raise ValueError("current latent must have shape [B,49,768]")
        batch = current.shape[0]
        if tuple(history_context.shape) != (batch, CONTEXT_DIM):
            raise ValueError("history context must have shape [B,128]")
        if tuple(action.shape) != (batch,):
            raise ValueError("action must have shape [B]")
        if action.dtype == torch.bool or action.is_floating_point():
            raise ValueError("action must use an integer dtype")
        if bool(((action < 0) | (action >= ACTION_COUNT)).any()):
            raise ValueError("action is outside the five-action vocabulary")
        action_value = self.action_embedding(action.long())
        condition = self.condition(torch.cat((history_context, action_value), dim=-1))
        patches = (
            self.current_patch(current.float()) + self.spatial_position + condition.unsqueeze(1)
        )
        return self.output(self.spatial_encoder(patches))

    def predict_next(
        self,
        history_context: torch.Tensor,
        current: torch.Tensor,
        action: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        return current.float() + self.predict_normalized_delta(
            history_context,
            current,
            action,
        ) * float(residual_scale)


def predictor_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
