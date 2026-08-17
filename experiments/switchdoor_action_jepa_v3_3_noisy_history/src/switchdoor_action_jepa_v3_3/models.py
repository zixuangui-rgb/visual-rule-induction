from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .config import ContractError

LATENT_TOKENS = 49
LATENT_DIM = 768
ACTION_COUNT = 5
STATUS_COUNT = 2
TARGET_COUNT = 2
TARGET_GREEN = 0
TARGET_BLUE = 1


def _check_latent(latent: torch.Tensor, *, name: str = "latent") -> None:
    if latent.ndim < 3 or tuple(latent.shape[-2:]) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError(f"{name} must end in [49,768]")
    if not torch.is_floating_point(latent) or not bool(torch.isfinite(latent).all()):
        raise ContractError(f"{name} must be finite floating point")


def _check_index(value: torch.Tensor, *, upper: int, name: str) -> None:
    if torch.is_floating_point(value) or value.dtype == torch.bool:
        raise ContractError(f"{name} must be an integer tensor")
    if bool(((value < 0) | (value >= upper)).any()):
        raise ContractError(f"{name} is outside [0,{upper})")


def _check_action(action: torch.Tensor, *, batch_size: int) -> None:
    if tuple(action.shape) != (batch_size,):
        raise ContractError("action must have shape [B]")
    _check_index(action, upper=ACTION_COUNT, name="action")


class StateAdapter(nn.Module):
    """Exact V3.2 spatial adapter, retained for strict state-dict compatibility."""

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
    """Exact V3.2 ActionPredictor; V3.3 only loads and freezes it."""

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
    """Exact frozen V3.2.1 ``t7_repaired`` winner architecture.

    Its public interface is deliberately only the two-logit readout.
    V3.3 never exposes or reuses the failed V3.2 BeliefHead hidden feature.
    """

    expected_token_count = LATENT_TOKENS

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
    """Exact V3.2 dual-target value architecture; frozen throughout V3.3."""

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


class HistoryBeliefHead(nn.Module):
    """Read ordered real events from the qualified two-logit interface.

    ``reader_logits`` are the frozen seed-matched T7 outputs for *every* real
    successor frame.  Non-WIN outputs are intentionally unqualified interference;
    ``win_gated`` describes their influence but does not qualify a filtering
    mechanism.  ``evidence_mask`` removes
    only directional target evidence by replacing each pair ``[g,b]`` with
    ``[m,m]`` where ``m=(g+b)/2`` before action/status fusion.  This retains the
    event's common-mode logit value, action, status, ordering and valid length.
    """

    def __init__(
        self,
        model_config: Mapping[str, Any],
        *,
        successor_feature_dim: int = TARGET_COUNT,
    ) -> None:
        super().__init__()
        action_dim = int(model_config["action_embedding_dim"])
        status_dim = int(model_config["status_embedding_dim"])
        event_dim = int(model_config["event_dim"])
        memory_dim = int(model_config["memory_dim"])
        dropout = float(model_config.get("dropout", 0.0))
        if int(model_config.get("gru_layers", 1)) != 1:
            raise ContractError("the registered history model uses one GRU layer")
        if successor_feature_dim != TARGET_COUNT:
            raise ContractError("V3.3 history evidence is exactly two frozen T7 logits")
        if int(model_config.get("successor_feature_dim", successor_feature_dim)) != int(
            successor_feature_dim
        ):
            raise ContractError("registered history reader-logit dimension must be two")
        self.successor_feature_dim = int(successor_feature_dim)
        self.event_dim = event_dim
        self.memory_dim = memory_dim
        self.action = nn.Embedding(ACTION_COUNT, action_dim)
        self.status = nn.Embedding(STATUS_COUNT, status_dim)
        self.event = nn.Sequential(
            nn.LayerNorm(self.successor_feature_dim + action_dim + status_dim),
            nn.Linear(self.successor_feature_dim + action_dim + status_dim, event_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(event_dim),
        )
        self.history = nn.GRU(event_dim, memory_dim, num_layers=1, batch_first=True)
        self.output = nn.Sequential(
            nn.LayerNorm(memory_dim),
            nn.Linear(memory_dim, memory_dim // 2),
            nn.GELU(),
            nn.Linear(memory_dim // 2, TARGET_COUNT),
        )

    def encode_events(
        self,
        reader_logits: torch.Tensor,
        action: torch.Tensor,
        status: torch.Tensor,
        *,
        evidence_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if reader_logits.ndim != 3:
            raise ContractError("reader_logits must have shape [B,T,2]")
        batch, steps, feature_dim = reader_logits.shape
        if feature_dim != self.successor_feature_dim:
            raise ContractError("reader_logits have the wrong target dimension")
        if not torch.is_floating_point(reader_logits):
            raise ContractError("reader_logits must be floating point")
        if not bool(torch.isfinite(reader_logits).all()):
            raise ContractError("reader_logits must be finite")
        if tuple(action.shape) != (batch, steps) or tuple(status.shape) != (batch, steps):
            raise ContractError("history action/status must have shape [B,T]")
        _check_index(action, upper=ACTION_COUNT, name="history action")
        _check_index(status, upper=STATUS_COUNT, name="history status")
        masked_logits = reader_logits.detach().float()
        if evidence_mask is not None:
            if tuple(evidence_mask.shape) != (batch, steps) or evidence_mask.dtype != torch.bool:
                raise ContractError("evidence_mask must be bool [B,T]")
            common_mode = masked_logits.mean(dim=-1, keepdim=True).expand_as(masked_logits)
            masked_logits = torch.where(
                evidence_mask.unsqueeze(-1),
                common_mode,
                masked_logits,
            )
        events = self.event(
            torch.cat(
                (
                    masked_logits,
                    self.action(action.long()),
                    self.status(status.long()),
                ),
                dim=-1,
            )
        )
        return events

    def forward(
        self,
        reader_logits: torch.Tensor,
        action: torch.Tensor,
        status: torch.Tensor,
        lengths: torch.Tensor,
        *,
        evidence_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        events = self.encode_events(
            reader_logits,
            action,
            status,
            evidence_mask=evidence_mask,
        )
        if tuple(lengths.shape) != (events.shape[0],):
            raise ContractError("history lengths must have shape [B]")
        if torch.is_floating_point(lengths) or lengths.dtype == torch.bool:
            raise ContractError("history lengths must be an integer tensor")
        if bool(((lengths < 1) | (lengths > events.shape[1])).any()):
            raise ContractError("history lengths must lie in [1,T]")
        packed = pack_padded_sequence(
            events,
            lengths.detach().to(device="cpu", dtype=torch.long),
            batch_first=True,
            enforce_sorted=False,
        )
        _sequence, final = self.history(packed)
        logits = self.output(final[0])
        if tuple(logits.shape) != (events.shape[0], TARGET_COUNT):
            raise ContractError("HistoryBeliefHead must return logits [B,2]")
        return logits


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


class CycleAwareController:
    """Exact qualified V3.2.2 per-episode action-count controller.

    Memory keys are exact current real RGB frame identities.  Only a successfully
    executed real action is recorded.  Callers must create one instance per
    episode; selection itself never mutates the count memory.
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


def cycle_aware_controller_identity() -> dict[str, Any]:
    return {
        "controller_id": CycleAwareController.controller_id,
        "state_identity": "exact frame ID of the current real RGB",
        "per_state_memory": "execution count for each registered action",
        "selection": (
            "restrict to actions with the minimum execution count at the current "
            "frame ID, then select the highest action score"
        ),
        "score_tie_break": "first action in registered action order",
        "count_update": (
            "increment only the action actually executed in the real environment, after selection"
        ),
        "predicted_event_writes": False,
        "reset": "empty memory at the start of every episode, condition and successor mode",
        "learned_parameters_or_hyperparameters": False,
    }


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
    history_model_config: Mapping[str, Any],
    *,
    history_belief_head: HistoryBeliefHead,
    t7_reader: T7BeliefReader,
    dual_value: DualTargetValue,
    predictor: ActionPredictor,
) -> dict[str, Any]:
    return {
        "contract": "action-jepa-v3.3-noisy-history-models-v2",
        "latent_shape": [LATENT_TOKENS, LATENT_DIM],
        "action_count": ACTION_COUNT,
        "status_order": ["CONTINUE", "WIN"],
        "target_order": ["green", "blue"],
        "history_event_input": "frozen_v3.2.1_t7_two_logits_plus_action_status",
        "non_win_reader_semantics": "frozen_unqualified_interference",
        "masked_reader_logits": "per_event_[m,m]_where_m_is_mean_of_green_blue_logits",
        "mask_preserves_reader_common_mode": True,
        "mask_preserves_action_status_order_and_length": True,
        "controller": cycle_aware_controller_identity(),
        "history_model_config": dict(history_model_config),
        "parameter_counts": {
            "history_belief_head": parameter_count(history_belief_head),
            "external_v3_2_1_t7_reader": parameter_count(t7_reader),
            "external_v3_2_dual_value": parameter_count(dual_value),
            "external_v3_2_predictor": parameter_count(predictor),
        },
    }
