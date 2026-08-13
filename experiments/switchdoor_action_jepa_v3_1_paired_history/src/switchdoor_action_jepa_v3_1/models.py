from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .config import ContractError

LATENT_TOKENS = 49
LATENT_DIM = 768
ACTION_COUNT = 5
STATUS_COUNT = 2


def _check_latent(latent: torch.Tensor, *, name: str = "latent") -> None:
    if latent.ndim < 3 or tuple(latent.shape[-2:]) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError(f"{name} must end in [49,768]")
    if not torch.is_floating_point(latent):
        raise ContractError(f"{name} must be floating point")


def _check_index(value: torch.Tensor, *, upper: int, name: str) -> None:
    if torch.is_floating_point(value) or value.dtype == torch.bool:
        raise ContractError(f"{name} must be an integer tensor")
    if bool(((value < 0) | (value >= upper)).any()):
        raise ContractError(f"{name} is outside [0,{upper})")


class StateAdapter(nn.Module):
    """The v3 spatial adapter, retained unchanged for controlled comparison."""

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
        self.spatial = nn.TransformerEncoder(block, num_layers=layers, norm=nn.LayerNorm(hidden))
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
    """History-independent one-step JEPA shared by every arm of a seed."""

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
        if latent.ndim != 3 or tuple(action.shape) != (latent.shape[0],):
            raise ContractError("predictor expects latent [B,49,768] and action [B]")
        _check_index(action, upper=ACTION_COUNT, name="action")
        hidden = self.state(latent, self.condition(self.action(action.long())))
        return self.output(hidden)

    def predict_next(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        if not float(residual_scale) > 0:
            raise ContractError("residual_scale must be positive")
        return latent.float() + self(latent, action) * float(residual_scale)


class EventEncoder(nn.Module):
    """Encode one real support transition for the GRU arms."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        event_dim = int(model_config["event_dim"])
        action_dim = int(model_config["action_embedding_dim"])
        status_dim = int(model_config.get("status_embedding_dim", action_dim))
        hidden = max(2 * event_dim, 256)
        self.event_dim = event_dim
        self.current_norm = nn.LayerNorm(LATENT_DIM)
        self.next_norm = nn.LayerNorm(LATENT_DIM)
        self.action = nn.Embedding(ACTION_COUNT, action_dim)
        self.status = nn.Embedding(STATUS_COUNT, status_dim)
        self.output = nn.Sequential(
            nn.Linear(2 * LATENT_DIM + action_dim + status_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, event_dim),
        )

    def forward(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
        next_latent: torch.Tensor,
        status: torch.Tensor,
    ) -> torch.Tensor:
        _check_latent(latent)
        _check_latent(next_latent, name="next_latent")
        if latent.shape != next_latent.shape:
            raise ContractError("event current and next latent shapes differ")
        prefix = latent.shape[:-2]
        if tuple(action.shape) != prefix or tuple(status.shape) != prefix:
            raise ContractError("event action and status must match the latent prefix")
        _check_index(action, upper=ACTION_COUNT, name="action")
        _check_index(status, upper=STATUS_COUNT, name="status")
        current = self.current_norm(latent.float().mean(dim=-2))
        successor = self.next_norm(next_latent.float().mean(dim=-2))
        return self.output(
            torch.cat(
                (current, successor, self.action(action.long()), self.status(status.long())),
                dim=-1,
            )
        )


class HistoryEncoder(nn.Module):
    """Compress an ordered sequence of real support events into one context."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        event_dim = int(model_config["event_dim"])
        self.memory_dim = int(model_config["memory_dim"])
        self.gru = nn.GRU(event_dim, self.memory_dim, num_layers=1, batch_first=True)

    def forward(self, events: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if events.ndim != 3 or events.shape[-1] != self.gru.input_size:
            raise ContractError("events must have shape [B,T,event_dim]")
        if tuple(lengths.shape) != (events.shape[0],):
            raise ContractError("history lengths must have shape [B]")
        if torch.is_floating_point(lengths) or lengths.dtype == torch.bool:
            raise ContractError("history lengths must be integer")
        if bool(((lengths < 1) | (lengths > events.shape[1])).any()):
            raise ContractError("history lengths must lie in [1,T]")
        packed = pack_padded_sequence(
            events,
            lengths.detach().to(device="cpu", dtype=torch.long),
            batch_first=True,
            enforce_sorted=False,
        )
        _output, final = self.gru(packed)
        return final[0]

    def zero_context(
        self,
        batch_size: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if batch_size <= 0:
            raise ContractError("batch_size must be positive")
        return torch.zeros(batch_size, self.memory_dim, device=device, dtype=dtype)


class HistoryValue(nn.Module):
    """The v3 context-conditioned successor value, unchanged in A0 and A1."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        self.memory_dim = int(model_config["memory_dim"])
        self.context = nn.Sequential(
            nn.LayerNorm(self.memory_dim),
            nn.Linear(self.memory_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.state = StateAdapter(model_config)
        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, latent: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        _check_latent(latent)
        if latent.ndim != 3 or tuple(context.shape) != (latent.shape[0], self.memory_dim):
            raise ContractError("HistoryValue expects latent [B,49,768] and context [B,M]")
        spatial = self.state(latent, self.context(context.float()))
        return self.output(spatial.mean(dim=1)).squeeze(-1)


class EvidenceMemoryEncoder(nn.Module):
    """Preserve all patches from the final real WIN observation as evidence."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        self.hidden_dim = hidden
        self.input = nn.Sequential(nn.LayerNorm(LATENT_DIM), nn.Linear(LATENT_DIM, hidden))
        self.position = nn.Parameter(torch.zeros(1, LATENT_TOKENS, hidden))
        self.norm = nn.LayerNorm(hidden)
        nn.init.normal_(self.position, std=0.02)

    def forward(
        self,
        support_next_latent: torch.Tensor,
        support_status: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        _check_latent(support_next_latent, name="support_next_latent")
        if support_next_latent.ndim != 4:
            raise ContractError("evidence support must have shape [B,T,49,768]")
        batch, steps = support_next_latent.shape[:2]
        if tuple(support_status.shape) != (batch, steps):
            raise ContractError("support_status must have shape [B,T]")
        if tuple(lengths.shape) != (batch,):
            raise ContractError("history lengths must have shape [B]")
        _check_index(support_status, upper=STATUS_COUNT, name="support_status")
        if torch.is_floating_point(lengths) or lengths.dtype == torch.bool:
            raise ContractError("history lengths must be integer")
        if bool(((lengths < 1) | (lengths > steps)).any()):
            raise ContractError("history lengths must lie in [1,T]")
        indices = lengths.long() - 1
        batch_indices = torch.arange(batch, device=support_next_latent.device)
        if bool((support_status[batch_indices, indices] != 1).any()):
            raise ContractError("the final real support transition must be WIN")
        valid = torch.arange(steps, device=lengths.device)[None] < lengths[:, None]
        if bool(((support_status == 1) & valid).sum(dim=1).ne(1).any()):
            raise ContractError("each real support must contain exactly one WIN")
        win_latent = support_next_latent[batch_indices, indices].float()
        return self.norm(self.input(win_latent) + self.position)

    def zero_evidence(
        self,
        batch_size: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if batch_size <= 0:
            raise ContractError("batch_size must be positive")
        return torch.zeros(
            batch_size,
            LATENT_TOKENS,
            self.hidden_dim,
            device=device,
            dtype=dtype,
        )


class EvidenceValue(nn.Module):
    """Score a candidate successor by cross-attending to preserved WIN patches."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        heads = int(model_config.get("evidence_attention_heads", model_config["attention_heads"]))
        dropout = float(model_config["dropout"])
        if int(model_config.get("evidence_layers", 1)) != 1:
            raise ContractError(
                "the registered evidence module has exactly one cross-attention layer"
            )
        self.hidden_dim = hidden
        self.candidate = StateAdapter(model_config)
        self.cross_attention = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(hidden)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden, int(model_config["feedforward_dim"])),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(model_config["feedforward_dim"]), hidden),
        )
        self.output_norm = nn.LayerNorm(hidden)
        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, latent: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        _check_latent(latent)
        if latent.ndim != 3:
            raise ContractError("EvidenceValue latent must have shape [B,49,768]")
        if evidence.ndim != 3 or evidence.shape[0] != latent.shape[0]:
            raise ContractError("evidence must have shape [B,K,H]")
        if evidence.shape[-1] != self.hidden_dim or evidence.shape[1] < 1:
            raise ContractError("evidence has the wrong hidden size or no tokens")
        candidate = self.candidate(latent)
        attended, _weights = self.cross_attention(
            self.cross_norm(candidate), evidence.float(), evidence.float(), need_weights=False
        )
        fused = candidate + attended
        fused = self.output_norm(fused + self.feedforward(self.cross_norm(fused)))
        return self.output(fused.mean(dim=1)).squeeze(-1)


class NoHistoryValue(nn.Module):
    """Matched state-only control that cannot receive support information."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        state_config = dict(model_config)
        state_config["transformer_layers"] = int(
            model_config.get("no_history_transformer_layers", 6)
        )
        self.state = StateAdapter(state_config)
        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        _check_latent(latent)
        if latent.ndim != 3:
            raise ContractError("NoHistoryValue latent must have shape [B,49,768]")
        return self.output(self.state(latent).mean(dim=1)).squeeze(-1)


def encode_support_context(
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    latent: torch.Tensor,
    action: torch.Tensor,
    next_latent: torch.Tensor,
    status: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    return history_encoder(
        event_encoder(latent, action, next_latent, status),
        lengths,
    )


def _candidate_successors(
    predictor: ActionPredictor,
    latent: torch.Tensor,
    *,
    residual_scale: float,
) -> torch.Tensor:
    _check_latent(latent)
    if latent.ndim != 3:
        raise ContractError("candidate scoring expects latent [B,49,768]")
    batch = latent.shape[0]
    expanded = (
        latent[:, None]
        .expand(-1, ACTION_COUNT, -1, -1)
        .reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)
    )
    actions = torch.arange(ACTION_COUNT, device=latent.device)[None].expand(batch, -1).reshape(-1)
    return predictor.predict_next(expanded, actions, residual_scale).reshape(
        batch, ACTION_COUNT, LATENT_TOKENS, LATENT_DIM
    )


def history_jepa_action_scores(
    predictor: ActionPredictor,
    value: HistoryValue,
    latent: torch.Tensor,
    context: torch.Tensor,
    *,
    residual_scale: float,
) -> torch.Tensor:
    successors = _candidate_successors(predictor, latent, residual_scale=residual_scale)
    batch = latent.shape[0]
    if tuple(context.shape) != (batch, value.memory_dim):
        raise ContractError("action scoring context shape differs from the latent batch")
    expanded_context = (
        context[:, None].expand(-1, ACTION_COUNT, -1).reshape(batch * ACTION_COUNT, -1)
    )
    return value(
        successors.reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM),
        expanded_context,
    ).reshape(batch, ACTION_COUNT)


def evidence_jepa_action_scores(
    predictor: ActionPredictor,
    value: EvidenceValue,
    latent: torch.Tensor,
    evidence: torch.Tensor,
    *,
    residual_scale: float,
) -> torch.Tensor:
    successors = _candidate_successors(predictor, latent, residual_scale=residual_scale)
    batch = latent.shape[0]
    if evidence.ndim != 3 or evidence.shape[0] != batch:
        raise ContractError("action scoring evidence shape differs from the latent batch")
    expanded_evidence = (
        evidence[:, None]
        .expand(-1, ACTION_COUNT, -1, -1)
        .reshape(batch * ACTION_COUNT, evidence.shape[1], evidence.shape[2])
    )
    return value(
        successors.reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM),
        expanded_evidence,
    ).reshape(batch, ACTION_COUNT)


def no_history_jepa_action_scores(
    predictor: ActionPredictor,
    value: NoHistoryValue,
    latent: torch.Tensor,
    *,
    residual_scale: float,
) -> torch.Tensor:
    successors = _candidate_successors(predictor, latent, residual_scale=residual_scale)
    batch = latent.shape[0]
    return value(successors.reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)).reshape(
        batch, ACTION_COUNT
    )


def parameter_count(model: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def architecture_identity(
    model_config: Mapping[str, Any],
    *,
    arm_id: str,
    modules: Mapping[str, nn.Module],
) -> dict[str, Any]:
    return {
        "contract": "action-jepa-v3.1-paired-history-models-v1",
        "arm_id": arm_id,
        "latent_shape": [LATENT_TOKENS, LATENT_DIM],
        "action_count": ACTION_COUNT,
        "predictor_context": False,
        "model_config": dict(model_config),
        "parameter_counts": {name: parameter_count(module) for name, module in modules.items()},
    }
