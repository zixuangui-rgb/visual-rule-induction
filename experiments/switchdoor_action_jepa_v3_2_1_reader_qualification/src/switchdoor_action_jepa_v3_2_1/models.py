from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .config import ContractError

LATENT_DIM = 768
POOLED_TOKENS = 49
NATIVE_TOKENS = 576
LATENT_TOKENS = POOLED_TOKENS  # Frozen V3.2 controller contract.
ACTION_COUNT = 5
TARGET_COUNT = 2
TARGET_GREEN = 0
TARGET_BLUE = 1

READER_IDS = ("t7_repaired", "l7", "l24")
READER_TOKEN_COUNTS = {
    "t7_repaired": POOLED_TOKENS,
    "l7": POOLED_TOKENS,
    "l24": NATIVE_TOKENS,
}


def _check_latent(
    latent: torch.Tensor,
    *,
    name: str = "latent",
    token_count: int = POOLED_TOKENS,
) -> None:
    if latent.ndim < 3 or tuple(latent.shape[-2:]) != (token_count, LATENT_DIM):
        raise ContractError(f"{name} must end in [{token_count},{LATENT_DIM}]")
    if not torch.is_floating_point(latent):
        raise ContractError(f"{name} must be floating point")
    if not bool(torch.isfinite(latent).all()):
        raise ContractError(f"{name} must be finite")


def _check_action(action: torch.Tensor, *, batch_size: int) -> None:
    if tuple(action.shape) != (batch_size,):
        raise ContractError("action must have shape [B]")
    if torch.is_floating_point(action) or action.dtype == torch.bool:
        raise ContractError("action must be an integer tensor")
    if bool(((action < 0) | (action >= ACTION_COUNT)).any()):
        raise ContractError("action is outside [0,5)")


class StateAdapter(nn.Module):
    """Exact spatial adapter used by the frozen V3.2 controller and T7 reader."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        heads = int(model_config["attention_heads"])
        feedforward = int(model_config["feedforward_dim"])
        layers = int(model_config["transformer_layers"])
        dropout = float(model_config["dropout"])
        self.hidden_dim = hidden
        self.input = nn.Sequential(nn.LayerNorm(LATENT_DIM), nn.Linear(LATENT_DIM, hidden))
        self.position = nn.Parameter(torch.zeros(1, POOLED_TOKENS, hidden))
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
    """Exact V3.2/V3.1 predictor architecture; V3.2.1 only freezes it."""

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


class T7BeliefReader(nn.Module):
    """The exact V3.2 BeliefHead architecture on pooled 7x7 tokens."""

    expected_token_count = POOLED_TOKENS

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

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _check_latent(tokens, name="tokens_7x7", token_count=self.expected_token_count)
        if tokens.ndim != 3:
            raise ContractError("T7 reader expects tokens [B,49,768]")
        hidden = self.spatial(tokens)
        query = self.query.expand(hidden.shape[0], -1, -1)
        pooled, _weights = self.pool(query, hidden, hidden, need_weights=False)
        logits = self.output(pooled[:, 0])
        if tuple(logits.shape) != (tokens.shape[0], TARGET_COUNT):
            raise ContractError("T7 reader must return logits [B,2]")
        return logits


# Exact state-dict-compatible name used by the V3.2 source checkpoint.
BeliefHead = T7BeliefReader


class LightweightContentAttentionReader(nn.Module):
    """Position-free content reader shared by L7 and L24.

    The token count is a non-parameter contract. Consequently L7 and L24 have
    identical parameter names, shapes, counts and initialization distributions;
    only the number of frozen V-JEPA tokens presented to the reader differs.
    """

    def __init__(
        self,
        model_config: Mapping[str, Any],
        *,
        token_count: int,
        token_hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        if token_count not in (POOLED_TOKENS, NATIVE_TOKENS):
            raise ContractError("lightweight reader token_count must be 49 or 576")
        hidden = int(token_hidden_dim)
        if hidden < 2:
            raise ContractError("reader token_hidden_dim must be at least two")
        self.expected_token_count = int(token_count)
        self.input = nn.Sequential(
            nn.LayerNorm(LATENT_DIM),
            nn.Linear(LATENT_DIM, hidden),
            nn.GELU(),
        )
        self.content_score = nn.Linear(hidden, 1)
        self.output = nn.Linear(hidden, TARGET_COUNT)

    def encode(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _check_latent(
            tokens,
            name="reader tokens",
            token_count=self.expected_token_count,
        )
        if tokens.ndim != 3:
            raise ContractError("lightweight reader expects tokens [B,N,768]")
        hidden = self.input(tokens.float())
        attention = self.content_score(hidden).squeeze(-1).softmax(dim=1)
        pooled = torch.sum(hidden * attention.unsqueeze(-1), dim=1)
        return pooled, attention

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pooled, _attention = self.encode(tokens)
        logits = self.output(pooled)
        if tuple(logits.shape) != (tokens.shape[0], TARGET_COUNT):
            raise ContractError("lightweight reader must return logits [B,2]")
        return logits


class DualTargetValue(nn.Module):
    """Exact V3.2 DualTargetValue architecture; V3.2.1 never trains it."""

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


def build_reader(
    reader_id: str,
    model_config: Mapping[str, Any],
    reader_spec: Mapping[str, Any] | None = None,
) -> nn.Module:
    if reader_id not in READER_IDS:
        raise ContractError(f"unknown reader_id: {reader_id}")
    spec = {} if reader_spec is None else dict(reader_spec)
    configured_grid = spec.get("token_grid")
    expected_grid = [7, 7] if reader_id != "l24" else [24, 24]
    if configured_grid is not None and list(configured_grid) != expected_grid:
        raise ContractError(f"{reader_id} token_grid must be {expected_grid}")
    configured_kind = spec.get("kind")
    if reader_id == "t7_repaired":
        allowed = {
            None,
            "t7",
            "original_belief_head",
            "transformer_attention",
            "v3_2_transformer_attention",
        }
        if configured_kind not in allowed:
            raise ContractError("t7_repaired kind differs from the original BeliefHead")
        return T7BeliefReader(model_config)
    allowed = {None, "lightweight_content_attention", "content_attention"}
    if configured_kind not in allowed:
        raise ContractError(f"{reader_id} must use lightweight content attention")
    return LightweightContentAttentionReader(
        model_config,
        token_count=READER_TOKEN_COUNTS[reader_id],
        token_hidden_dim=int(spec.get("token_hidden_dim", 32)),
    )


def reader_token_key(reader_id: str) -> str:
    if reader_id not in READER_IDS:
        raise ContractError(f"unknown reader_id: {reader_id}")
    return "tokens_24x24" if reader_id == "l24" else "tokens_7x7"


def candidate_successors(
    predictor: ActionPredictor,
    current_latent: torch.Tensor,
    *,
    residual_scale: float,
) -> torch.Tensor:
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
    _check_latent(successors, name="successors")
    if successors.ndim != 4 or successors.shape[1] != ACTION_COUNT:
        raise ContractError("successors must have shape [B,5,49,768]")
    batch = successors.shape[0]
    return value(successors.reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)).reshape(
        batch,
        ACTION_COUNT,
        TARGET_COUNT,
    )


def weighted_action_scores(
    target_values: torch.Tensor,
    belief: torch.Tensor,
) -> torch.Tensor:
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
    scores = (target_values * belief[:, None, :]).sum(dim=-1)
    if not bool(torch.isfinite(scores).all()):
        raise ContractError("weighted action scores must be finite")
    return scores


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def parameter_shape_identity(module: nn.Module) -> dict[str, list[int]]:
    return {name: list(parameter.shape) for name, parameter in module.named_parameters()}


def reader_architecture_identity(reader_id: str, reader: nn.Module) -> dict[str, Any]:
    return {
        "reader_id": reader_id,
        "class": type(reader).__name__,
        "token_count": READER_TOKEN_COUNTS[reader_id],
        "parameter_count": parameter_count(reader),
        "parameter_shapes": parameter_shape_identity(reader),
    }
