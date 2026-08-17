from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from .config import ContractError

LATENT_DIM = 768
LATENT_TOKENS = 49
ACTION_COUNT = 5
TARGET_COUNT = 2


def _check_latent(latent: torch.Tensor, *, name: str = "latent") -> None:
    if latent.ndim < 3 or tuple(latent.shape[-2:]) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError(f"{name} must end in [49,768]")
    if not torch.is_floating_point(latent) or not bool(torch.isfinite(latent).all()):
        raise ContractError(f"{name} must be finite floating point")


def _check_action(action: torch.Tensor, *, batch_size: int) -> None:
    if tuple(action.shape) != (batch_size,):
        raise ContractError("action must have shape [B]")
    if torch.is_floating_point(action) or action.dtype == torch.bool:
        raise ContractError("action must be an integer tensor")
    if bool(((action < 0) | (action >= ACTION_COUNT)).any()):
        raise ContractError("action is outside [0,5)")


class StateAdapter(nn.Module):
    """Exact spatial adapter inherited from V3.2/V3.2.1."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        self.hidden_dim = hidden
        self.input = nn.Sequential(nn.LayerNorm(LATENT_DIM), nn.Linear(LATENT_DIM, hidden))
        self.position = nn.Parameter(torch.zeros(1, LATENT_TOKENS, hidden))
        block = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=int(model_config["attention_heads"]),
            dim_feedforward=int(model_config["feedforward_dim"]),
            dropout=float(model_config["dropout"]),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial = nn.TransformerEncoder(
            block,
            num_layers=int(model_config["transformer_layers"]),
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
            if tuple(condition.shape) != (latent.shape[0], self.hidden_dim):
                raise ContractError("state condition must have shape [B,H]")
            value = value + condition.float().unsqueeze(1)
        return self.spatial(value)


class ActionPredictor(nn.Module):
    """Exact frozen ActionPredictor architecture from V3.2."""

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
    """Exact frozen V3.2.1 t7_repaired winner architecture."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        heads = int(model_config.get("belief_attention_heads", model_config["attention_heads"]))
        dropout = float(model_config["dropout"])
        self.spatial = StateAdapter(model_config)
        self.query = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pool = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.output = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, TARGET_COUNT),
        )
        nn.init.normal_(self.query, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _check_latent(tokens, name="reader tokens")
        if tokens.ndim != 3:
            raise ContractError("T7 reader expects tokens [B,49,768]")
        hidden = self.spatial(tokens)
        query = self.query.expand(hidden.shape[0], -1, -1)
        pooled, _weights = self.pool(query, hidden, hidden, need_weights=False)
        logits = self.output(pooled[:, 0])
        if tuple(logits.shape) != (tokens.shape[0], TARGET_COUNT):
            raise ContractError("T7 reader must return logits [B,2]")
        return logits


class DualTargetValue(nn.Module):
    """Exact frozen DualTargetValue architecture from V3.2."""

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


def weighted_action_scores(target_values: torch.Tensor, belief: torch.Tensor) -> torch.Tensor:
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
    return torch.sum(target_values * belief[:, None, :], dim=-1)


def _score_vector(scores: torch.Tensor | Sequence[float]) -> list[float]:
    if isinstance(scores, torch.Tensor):
        if scores.ndim != 1 or scores.numel() != ACTION_COUNT:
            raise ContractError("controller scores must have shape [5]")
        if not torch.is_floating_point(scores) or not bool(torch.isfinite(scores).all()):
            raise ContractError("controller scores must be finite floating point")
        return [float(value) for value in scores.detach().cpu()]
    values = [float(value) for value in scores]
    if len(values) != ACTION_COUNT or any(not math.isfinite(value) for value in values):
        raise ContractError("controller scores must contain five finite values")
    return values


class GreedyController:
    """Registered V3.2.1 argmax, with action-order tie breaking."""

    controller_id = "greedy"

    def select(self, frame_id: str, scores: torch.Tensor | Sequence[float]) -> int:
        if not frame_id:
            raise ContractError("controller frame_id cannot be empty")
        values = _score_vector(scores)
        return max(range(ACTION_COUNT), key=lambda action: values[action])

    def record_executed(self, frame_id: str, action: int) -> None:
        if not frame_id or action not in range(ACTION_COUNT):
            raise ContractError("invalid executed action receipt")

    def counts(self, frame_id: str) -> tuple[int, ...]:
        if not frame_id:
            raise ContractError("controller frame_id cannot be empty")
        return (0,) * ACTION_COUNT


class CycleAwareController:
    """Per-episode count memory over exact current real RGB frame identities.

    At a state, actions with the minimum real execution count are eligible. The
    highest frozen score wins within that set; exact score ties use action order.
    Candidate successor frames are never keys and selection itself never updates
    memory. The caller records only an action that was actually executed.
    """

    controller_id = "cycle_aware"

    def __init__(self) -> None:
        self._counts: defaultdict[str, list[int]] = defaultdict(lambda: [0] * ACTION_COUNT)

    def select(self, frame_id: str, scores: torch.Tensor | Sequence[float]) -> int:
        if not frame_id:
            raise ContractError("controller frame_id cannot be empty")
        values = _score_vector(scores)
        counts = self._counts[frame_id]
        minimum = min(counts)
        eligible = [action for action in range(ACTION_COUNT) if counts[action] == minimum]
        return max(eligible, key=lambda action: values[action])

    def record_executed(self, frame_id: str, action: int) -> None:
        if not frame_id or action not in range(ACTION_COUNT):
            raise ContractError("invalid executed action receipt")
        self._counts[frame_id][action] += 1

    def counts(self, frame_id: str) -> tuple[int, ...]:
        if not frame_id:
            raise ContractError("controller frame_id cannot be empty")
        return tuple(self._counts[frame_id])


def build_controller(controller_id: str) -> GreedyController | CycleAwareController:
    if controller_id == "greedy":
        return GreedyController()
    if controller_id == "cycle_aware":
        return CycleAwareController()
    raise ContractError(f"unknown controller: {controller_id}")


def state_dict_sha256(state: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ContractError("checkpoint state contains a non-tensor value")
        tensor = value.detach().cpu().contiguous()
        if (torch.is_floating_point(tensor) or torch.is_complex(tensor)) and not bool(
            torch.isfinite(tensor).all()
        ):
            raise ContractError("checkpoint state contains a non-finite tensor")
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())
