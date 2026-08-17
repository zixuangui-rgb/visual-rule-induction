from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .config import ContractError

LATENT_TOKENS = 49
LATENT_DIM = 768
ACTION_COUNT = 5
EVENT_ACTION_COUNT = 6
NO_ACTION = 5
STATUS_COUNT = 2
TARGET_COUNT = 2
BELIEF_COUNT = 3
INTENT_COUNT = 2
TARGET_GREEN = 0
TARGET_BLUE = 1
BELIEF_UNKNOWN = 2
INTENT_GREEN = 0
INTENT_BLUE = 1
EVENT_TYPES = (
    "move",
    "blocked_move",
    "no_effect_interact",
    "button_opened_door",
    "wrong_goal_continue",
    "correct_goal_win",
)

V33_CHECKPOINT_SCHEMA = "switchdoor-action-jepa-v3-3-v2"
V33_PROTOCOL_ID = "switchdoor-action-jepa-v3-3-noisy-cross-level-belief"
V33_SCIENTIFIC_CONFIG_SHA256 = "c13c622ad2e0b18b7df19bba9bae1c5ebef9445775b61626729b39942a572cd5"
V4_CHECKPOINT_SCHEMA = "switchdoor-action-jepa-v4-metaexploration-v1"


def _finite_float(value: torch.Tensor, *, name: str) -> None:
    if not torch.is_floating_point(value) or not bool(torch.isfinite(value).all()):
        raise ContractError(f"{name} must be finite floating point")


def _check_index(value: torch.Tensor, *, upper: int, name: str) -> None:
    if torch.is_floating_point(value) or value.dtype == torch.bool:
        raise ContractError(f"{name} must be an integer tensor")
    if bool(((value < 0) | (value >= upper)).any()):
        raise ContractError(f"{name} is outside [0,{upper})")


def _check_latent(latent: torch.Tensor, *, name: str = "latent") -> None:
    if latent.ndim < 3 or tuple(latent.shape[-2:]) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError(f"{name} must end in [49,768]")
    _finite_float(latent, name=name)


def _require_frozen_eval(module: nn.Module, *, name: str) -> None:
    if module.training or any(parameter.requires_grad for parameter in module.parameters()):
        raise ContractError(f"{name} must remain frozen and in eval mode")


def _check_lengths(lengths: torch.Tensor, *, batch: int, steps: int) -> None:
    if tuple(lengths.shape) != (batch,):
        raise ContractError("lengths must have shape [B]")
    _check_index(lengths, upper=steps + 1, name="lengths")
    if bool((lengths < 1).any()):
        raise ContractError("all training sequences must contain a real event")


def _check_observation_count(value: torch.Tensor, *, batch: int) -> None:
    if (
        tuple(value.shape) != (batch,)
        or torch.is_floating_point(value)
        or value.dtype == torch.bool
        or bool((value < 0).any())
    ):
        raise ContractError("real_observation_count must be non-negative integer [B]")


def sequence_mask(lengths: torch.Tensor, *, steps: int | None = None) -> torch.Tensor:
    if lengths.ndim != 1 or torch.is_floating_point(lengths) or lengths.dtype == torch.bool:
        raise ContractError("lengths must be a one-dimensional integer tensor")
    maximum = int(lengths.max()) if steps is None else int(steps)
    if maximum < 1 or bool(((lengths < 1) | (lengths > maximum)).any()):
        raise ContractError("lengths lie outside the padded sequence")
    return torch.arange(maximum, device=lengths.device)[None, :] < lengths[:, None]


# ---------------------------------------------------------------------------
# Exact V3.3 source architectures. They are loaded and frozen, never optimized.
# ---------------------------------------------------------------------------


class StateAdapter(nn.Module):
    """Exact V3.2/V3.3 spatial adapter for strict state-dict compatibility."""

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
    """Exact frozen ActionPredictor inherited through V3.3."""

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
        scale = float(residual_scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ContractError("residual_scale must be finite and positive")
        return latent.float() + self(latent, action) * scale


class T7BeliefReader(nn.Module):
    """Exact frozen V3.2.1 ``t7_repaired`` winner inherited through V3.3."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(model_config["hidden_dim"])
        heads = int(model_config.get("belief_attention_heads", model_config["attention_heads"]))
        self.spatial = StateAdapter(model_config)
        self.query = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pool = nn.MultiheadAttention(
            hidden,
            heads,
            dropout=float(model_config["dropout"]),
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, TARGET_COUNT),
        )
        nn.init.normal_(self.query, std=0.02)

    def encode_frame(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return the frozen 128-d pooled T7 state without adding parameters."""

        _check_latent(tokens, name="reader tokens")
        if tokens.ndim != 3:
            raise ContractError("T7 reader expects tokens [B,49,768]")
        hidden = self.spatial(tokens)
        query = self.query.expand(hidden.shape[0], -1, -1)
        pooled, _weights = self.pool(query, hidden, hidden, need_weights=False)
        result = pooled[:, 0]
        if result.ndim != 2:
            raise ContractError("T7 pooled frame feature must have shape [B,H]")
        return result

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        logits = self.output(self.encode_frame(tokens))
        if tuple(logits.shape) != (tokens.shape[0], TARGET_COUNT):
            raise ContractError("T7 reader must return logits [B,2]")
        return logits


class DualTargetValue(nn.Module):
    """Exact frozen DualTargetValue inherited through V3.3."""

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
    """Exact frozen V3.3 real-event HistoryBeliefHead."""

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
        if successor_feature_dim != TARGET_COUNT or int(model_config.get("gru_layers", 1)) != 1:
            raise ContractError("V3.3 history source expects two logits and one GRU layer")
        self.successor_feature_dim = successor_feature_dim
        self.action = nn.Embedding(ACTION_COUNT, action_dim)
        self.status = nn.Embedding(STATUS_COUNT, status_dim)
        self.event = nn.Sequential(
            nn.LayerNorm(successor_feature_dim + action_dim + status_dim),
            nn.Linear(successor_feature_dim + action_dim + status_dim, event_dim),
            nn.GELU(),
            nn.Dropout(float(model_config.get("dropout", 0.0))),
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
        if reader_logits.ndim != 3 or reader_logits.shape[-1] != TARGET_COUNT:
            raise ContractError("reader_logits must have shape [B,T,2]")
        _finite_float(reader_logits, name="reader_logits")
        batch, steps = reader_logits.shape[:2]
        if tuple(action.shape) != (batch, steps) or tuple(status.shape) != (batch, steps):
            raise ContractError("history action/status must have shape [B,T]")
        _check_index(action, upper=ACTION_COUNT, name="history action")
        _check_index(status, upper=STATUS_COUNT, name="history status")
        logits = reader_logits.detach().float()
        if evidence_mask is not None:
            if tuple(evidence_mask.shape) != (batch, steps) or evidence_mask.dtype != torch.bool:
                raise ContractError("evidence_mask must be bool [B,T]")
            common = logits.mean(dim=-1, keepdim=True).expand_as(logits)
            logits = torch.where(evidence_mask.unsqueeze(-1), common, logits)
        return self.event(
            torch.cat((logits, self.action(action.long()), self.status(status.long())), dim=-1)
        )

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
        _check_lengths(lengths, batch=events.shape[0], steps=events.shape[1])
        packed = pack_padded_sequence(
            events,
            lengths.detach().cpu().long(),
            batch_first=True,
            enforce_sorted=False,
        )
        _sequence, final = self.history(packed)
        logits = self.output(final[0])
        if tuple(logits.shape) != (events.shape[0], TARGET_COUNT):
            raise ContractError("HistoryBeliefHead must return logits [B,2]")
        return logits


def _score_vector(scores: torch.Tensor | Sequence[float]) -> list[float]:
    values = (
        [float(value) for value in scores.detach().cpu()]
        if isinstance(scores, torch.Tensor)
        else [float(value) for value in scores]
    )
    if len(values) != ACTION_COUNT or any(not math.isfinite(value) for value in values):
        raise ContractError("controller scores must contain five finite values")
    return values


class CycleAwareController:
    """Exact qualified V3.2.2 controller inherited through V3.3."""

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
    _require_frozen_eval(predictor, name="candidate predictor")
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
    with torch.no_grad():
        predicted = predictor.predict_next(expanded, actions, residual_scale)
    return predicted.detach().reshape(batch, ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)


def dual_target_action_values(
    value: DualTargetValue,
    successors: torch.Tensor,
) -> torch.Tensor:
    _require_frozen_eval(value, name="dual-target value")
    _check_latent(successors, name="successors")
    if successors.ndim != 4 or successors.shape[1] != ACTION_COUNT:
        raise ContractError("successors must have shape [B,5,49,768]")
    batch = successors.shape[0]
    with torch.no_grad():
        result = value(successors.detach().reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM))
    return result.detach().reshape(batch, ACTION_COUNT, TARGET_COUNT)


def weighted_action_scores(target_values: torch.Tensor, belief: torch.Tensor) -> torch.Tensor:
    if target_values.ndim != 3 or tuple(target_values.shape[1:]) != (
        ACTION_COUNT,
        TARGET_COUNT,
    ):
        raise ContractError("target_values must have shape [B,5,2]")
    _finite_float(target_values, name="target_values")
    if tuple(belief.shape) != (target_values.shape[0], TARGET_COUNT):
        raise ContractError("belief must have shape [B,2]")
    _finite_float(belief, name="belief")
    if bool((belief < 0).any()) or not bool(
        torch.isclose(
            belief.sum(dim=-1),
            torch.ones(belief.shape[0], device=belief.device, dtype=belief.dtype),
            atol=1e-5,
            rtol=1e-5,
        ).all()
    ):
        raise ContractError("belief rows must be non-negative and sum to one")
    return (target_values.detach() * belief[:, None, :]).sum(dim=-1)


def frozen_real_event_features(
    reader: T7BeliefReader,
    after_latent: torch.Tensor,
    *,
    before_latent: torch.Tensor | None,
) -> torch.Tensor:
    """Build the registered detached ``[absolute_after, delta]`` feature.

    ``before_latent=None`` denotes a real LEVEL_START observation and therefore
    uses an exact zero delta.  This helper never changes or differentiates T7.
    """

    _require_frozen_eval(reader, name="real-event T7 reader")
    _check_latent(after_latent, name="after_latent")
    if after_latent.ndim != 3:
        raise ContractError("after_latent must have shape [B,49,768]")
    if before_latent is not None:
        _check_latent(before_latent, name="before_latent")
        if tuple(before_latent.shape) != tuple(after_latent.shape):
            raise ContractError("before/after latents must have identical shapes")
    with torch.no_grad():
        after = reader.encode_frame(after_latent).detach().float()
        before = (
            after if before_latent is None else reader.encode_frame(before_latent).detach().float()
        )
    if after.shape[-1] != 128:
        raise ContractError("registered T7 pooled hidden dimension must be 128")
    feature = torch.cat((after, after - before), dim=-1).detach()
    if tuple(feature.shape) != (after_latent.shape[0], 256):
        raise ContractError("real event feature must have shape [B,256]")
    _finite_float(feature, name="real event feature")
    return feature


# ---------------------------------------------------------------------------
# V4 MetaExplorer: the only trainable model family in this experiment.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventEncoding:
    embedding: torch.Tensor
    logits: torch.Tensor


@dataclass(frozen=True)
class ExplorerState:
    memory: torch.Tensor
    real_observation_count: torch.Tensor


@dataclass(frozen=True)
class OnlineStepOutput:
    event_logits: torch.Tensor
    belief_logits: torch.Tensor
    state: ExplorerState


@dataclass(frozen=True)
class MetaExplorerOutput:
    event_logits: torch.Tensor
    belief_logits: torch.Tensor
    intent_q: torch.Tensor
    memory: torch.Tensor
    valid_mask: torch.Tensor


class DeltaEventEncoder(nn.Module):
    """Turn one compressed *real* transition into a trainable event token.

    ``real_event_features`` are produced by the frozen V-JEPA/T7 adapter.  The
    detach is intentional: no V4 gradient may enter the source feature stack.
    """

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        feature_dim = int(model_config["real_event_feature_dim"])
        action_dim = int(model_config["primitive_action_embedding_dim"])
        status_dim = int(model_config["status_embedding_dim"])
        boundary_dim = int(model_config["level_boundary_embedding_dim"])
        event_dim = int(model_config["event_dim"])
        class_count = int(model_config["event_class_count"])
        if min(feature_dim, action_dim, status_dim, boundary_dim, event_dim, class_count) < 1:
            raise ContractError("MetaExplorer model dimensions must be positive")
        self.feature_dim = feature_dim
        self.event_dim = event_dim
        self.event_class_count = class_count
        self.action = nn.Embedding(EVENT_ACTION_COUNT, action_dim)
        self.status = nn.Embedding(STATUS_COUNT, status_dim)
        self.level_boundary = nn.Embedding(2, boundary_dim)
        fused_dim = feature_dim + action_dim + status_dim + boundary_dim
        self.fuse = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, event_dim * 2),
            nn.GELU(),
            nn.Dropout(float(model_config["dropout"])),
            nn.Linear(event_dim * 2, event_dim),
            nn.GELU(),
            nn.LayerNorm(event_dim),
        )
        self.event_output = nn.Linear(event_dim, class_count)

    def forward(
        self,
        real_event_features: torch.Tensor,
        primitive_actions: torch.Tensor,
        statuses: torch.Tensor,
        level_boundaries: torch.Tensor,
    ) -> EventEncoding:
        if real_event_features.ndim != 3 or real_event_features.shape[-1] != self.feature_dim:
            raise ContractError(f"real_event_features must have shape [B,T,{self.feature_dim}]")
        _finite_float(real_event_features, name="real_event_features")
        batch, steps = real_event_features.shape[:2]
        for value, upper, name in (
            (primitive_actions, EVENT_ACTION_COUNT, "primitive_actions"),
            (statuses, STATUS_COUNT, "statuses"),
            (level_boundaries, 2, "level_boundaries"),
        ):
            if tuple(value.shape) != (batch, steps):
                raise ContractError(f"{name} must have shape [B,T]")
            _check_index(value, upper=upper, name=name)
        embedding = self.fuse(
            torch.cat(
                (
                    real_event_features.detach().float(),
                    self.action(primitive_actions.long()),
                    self.status(statuses.long()),
                    self.level_boundary(level_boundaries.long()),
                ),
                dim=-1,
            )
        )
        logits = self.event_output(embedding)
        if tuple(logits.shape) != (batch, steps, self.event_class_count):
            raise ContractError("DeltaEventEncoder returned malformed event logits")
        return EventEncoding(embedding=embedding, logits=logits)


class OnlineBeliefCalibrator(nn.Module):
    """Maintain green/blue/unknown belief from ordered real events only."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        event_dim = int(model_config["event_dim"])
        memory_dim = int(model_config["memory_dim"])
        if int(model_config.get("gru_layers", 1)) != 1:
            raise ContractError("registered MetaExplorer uses one GRU layer")
        self.memory_dim = memory_dim
        self.initial_memory = nn.Parameter(torch.zeros(1, 1, memory_dim))
        self.history = nn.GRU(event_dim, memory_dim, num_layers=1, batch_first=True)
        self.output = nn.Sequential(
            nn.LayerNorm(memory_dim),
            nn.Linear(memory_dim, memory_dim),
            nn.GELU(),
            nn.Linear(memory_dim, BELIEF_COUNT),
        )
        nn.init.normal_(self.initial_memory, std=0.02)

    def initial_state(self, batch_size: int, *, device: torch.device) -> ExplorerState:
        if batch_size < 1:
            raise ContractError("initial state batch_size must be positive")
        return ExplorerState(
            memory=self.initial_memory.to(device).expand(-1, batch_size, -1),
            real_observation_count=torch.zeros(batch_size, dtype=torch.long, device=device),
        )

    def prior_logits(self, batch_size: int, *, device: torch.device) -> torch.Tensor:
        if batch_size < 1:
            raise ContractError("cold-start batch_size must be positive")
        minimum = torch.finfo(torch.float32).min
        return torch.tensor(
            [minimum, minimum, 0.0],
            dtype=torch.float32,
            device=device,
        )[None].expand(batch_size, -1)

    def forward(
        self,
        real_event_embeddings: torch.Tensor,
        lengths: torch.Tensor,
        *,
        initial_state: ExplorerState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, ExplorerState]:
        if real_event_embeddings.ndim != 3:
            raise ContractError("real_event_embeddings must have shape [B,T,E]")
        _finite_float(real_event_embeddings, name="real_event_embeddings")
        batch, steps = real_event_embeddings.shape[:2]
        _check_lengths(lengths, batch=batch, steps=steps)
        state = (
            self.initial_state(batch, device=real_event_embeddings.device)
            if initial_state is None
            else initial_state
        )
        if tuple(state.memory.shape) != (1, batch, self.memory_dim):
            raise ContractError("initial explorer state must have shape [1,B,H]")
        _check_observation_count(state.real_observation_count, batch=batch)
        if (
            state.memory.device != real_event_embeddings.device
            or state.real_observation_count.device != real_event_embeddings.device
        ):
            raise ContractError("initial explorer state must share the event device")
        _finite_float(state.memory, name="initial explorer state")
        packed = pack_padded_sequence(
            real_event_embeddings,
            lengths.detach().cpu().long(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_memory, final = self.history(packed, state.memory)
        memory, _ = pad_packed_sequence(
            packed_memory,
            batch_first=True,
            total_length=steps,
        )
        logits = self.output(memory)
        return (
            memory,
            logits,
            ExplorerState(
                memory=final,
                real_observation_count=state.real_observation_count
                + lengths.to(
                    device=state.real_observation_count.device,
                    dtype=torch.long,
                ),
            ),
        )

    def step(
        self,
        real_event_embedding: torch.Tensor,
        state: ExplorerState,
    ) -> tuple[torch.Tensor, torch.Tensor, ExplorerState]:
        if real_event_embedding.ndim != 2:
            raise ContractError("one real event embedding must have shape [B,E]")
        _finite_float(real_event_embedding, name="real_event_embedding")
        if tuple(state.memory.shape) != (
            1,
            real_event_embedding.shape[0],
            self.memory_dim,
        ):
            raise ContractError("online explorer state has the wrong shape")
        _check_observation_count(
            state.real_observation_count,
            batch=real_event_embedding.shape[0],
        )
        if (
            state.memory.device != real_event_embedding.device
            or state.real_observation_count.device != real_event_embedding.device
        ):
            raise ContractError("online explorer state must share the event device")
        memory, final = self.history(real_event_embedding[:, None], state.memory)
        current = memory[:, 0]
        return (
            current,
            self.output(current),
            ExplorerState(
                memory=final,
                real_observation_count=state.real_observation_count + 1,
            ),
        )


class ExperimentSelector(nn.Module):
    """Produce larger-is-better intent preferences without updating memory.

    KL and optimal-set imitation identify ordering, not an absolute expected
    primitive-action scale.  The exact negative-cost values remain teacher-only
    supervision.
    """

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        memory_dim = int(model_config["memory_dim"])
        candidate_dim = int(model_config["candidate_feature_dim"])
        intent_dim = int(model_config["intent_embedding_dim"])
        hidden = int(model_config["selector_hidden_dim"])
        if intent_dim != 16 or hidden != 256:
            raise ContractError("registered selector dimensions must remain 16 and 256")
        self.memory_dim = memory_dim
        self.candidate_dim = candidate_dim
        self.intent = nn.Embedding(INTENT_COUNT, intent_dim)
        input_dim = memory_dim + BELIEF_COUNT + candidate_dim + intent_dim
        self.score = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(model_config["dropout"])),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        memory: torch.Tensor,
        belief_logits: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> torch.Tensor:
        if memory.ndim not in (2, 3):
            raise ContractError("selector memory must be [B,H] or [B,T,H]")
        squeeze_time = memory.ndim == 2
        if squeeze_time:
            memory = memory[:, None]
            belief_logits = belief_logits[:, None]
            candidate_features = candidate_features[:, None]
        batch, steps = memory.shape[:2]
        if memory.shape[-1] != self.memory_dim:
            raise ContractError("selector memory has the wrong hidden dimension")
        if tuple(belief_logits.shape) != (batch, steps, BELIEF_COUNT):
            raise ContractError("belief_logits must align as [B,T,3]")
        if tuple(candidate_features.shape) != (
            batch,
            steps,
            INTENT_COUNT,
            self.candidate_dim,
        ):
            raise ContractError(f"candidate_features must be [B,T,2,{self.candidate_dim}]")
        for value, name in (
            (memory, "selector memory"),
            (belief_logits, "selector belief_logits"),
            (candidate_features, "candidate_features"),
        ):
            _finite_float(value, name=name)
        intent_ids = torch.arange(INTENT_COUNT, device=memory.device)
        intent = self.intent(intent_ids)[None, None].expand(batch, steps, -1, -1)
        belief = belief_logits.softmax(dim=-1)[:, :, None].expand(-1, -1, INTENT_COUNT, -1)
        memory_per_intent = memory[:, :, None].expand(-1, -1, INTENT_COUNT, -1)
        values = torch.cat(
            (memory_per_intent, belief, candidate_features.detach().float(), intent),
            dim=-1,
        )
        q = self.score(values).squeeze(-1)
        if not bool(torch.isfinite(q).all()):
            raise ContractError("ExperimentSelector produced non-finite preference logits")
        return q[:, 0] if squeeze_time else q


class MetaExplorer(nn.Module):
    """Trainable V4 event reader, online belief and high-level selector."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        self.model_config = dict(model_config)
        self.delta_event_encoder = DeltaEventEncoder(model_config)
        self.online_belief_calibrator = OnlineBeliefCalibrator(model_config)
        self.experiment_selector = ExperimentSelector(model_config)

    def forward(
        self,
        real_event_features: torch.Tensor,
        primitive_actions: torch.Tensor,
        statuses: torch.Tensor,
        level_boundaries: torch.Tensor,
        lengths: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> MetaExplorerOutput:
        events = self.delta_event_encoder(
            real_event_features,
            primitive_actions,
            statuses,
            level_boundaries,
        )
        memory, belief_logits, state = self.online_belief_calibrator(
            events.embedding,
            lengths,
        )
        intent_q = self.experiment_selector(memory, belief_logits, candidate_features)
        valid = sequence_mask(lengths, steps=real_event_features.shape[1])
        return MetaExplorerOutput(
            event_logits=events.logits,
            belief_logits=belief_logits,
            intent_q=intent_q,
            memory=state.memory,
            valid_mask=valid,
        )

    def initial_state(self, batch_size: int, *, device: torch.device) -> ExplorerState:
        return self.online_belief_calibrator.initial_state(batch_size, device=device)

    def initial_belief_logits(self, batch_size: int, *, device: torch.device) -> torch.Tensor:
        return self.online_belief_calibrator.prior_logits(batch_size, device=device)

    def cold_start_belief(self, batch_size: int, *, device: torch.device) -> torch.Tensor:
        """Return the registered [green=0, blue=0, unknown=1] semantic state."""

        if batch_size < 1:
            raise ContractError("cold-start batch_size must be positive")
        return torch.tensor(
            [0.0, 0.0, 1.0],
            dtype=torch.float32,
            device=device,
        )[None].expand(batch_size, -1)

    def step_real_event(
        self,
        real_event_features: torch.Tensor,
        primitive_actions: torch.Tensor,
        statuses: torch.Tensor,
        level_boundaries: torch.Tensor,
        state: ExplorerState,
    ) -> OnlineStepOutput:
        if real_event_features.ndim != 2:
            raise ContractError("online real_event_features must have shape [B,F]")
        batch = real_event_features.shape[0]
        _check_observation_count(state.real_observation_count, batch=batch)
        if any(
            tuple(value.shape) != (batch,)
            for value in (
                primitive_actions,
                statuses,
                level_boundaries,
            )
        ):
            raise ContractError("online action/status/boundary must have shape [B]")
        initial = state.real_observation_count == 0
        if bool(
            (
                initial
                & ((primitive_actions != NO_ACTION) | (statuses != 0) | (level_boundaries != 1))
            ).any()
        ):
            raise ContractError("the first high-level update must be a real LEVEL_START token")
        no_action = primitive_actions == NO_ACTION
        if bool((no_action & ((statuses != 0) | (level_boundaries != 1))).any()):
            raise ContractError("NO_ACTION is reserved for real LEVEL_START observations")
        if bool(((level_boundaries == 1) != no_action).any()):
            raise ContractError("every online level boundary must be exactly one LEVEL_START token")
        if real_event_features.shape[-1] != 256 or bool(
            (real_event_features[no_action, 128:] != 0).any()
        ):
            raise ContractError(
                "real LEVEL_START features must be [absolute_current, exact_zero_delta]"
            )
        events = self.delta_event_encoder(
            real_event_features[:, None],
            primitive_actions[:, None],
            statuses[:, None],
            level_boundaries[:, None],
        )
        _memory, belief, next_state = self.online_belief_calibrator.step(
            events.embedding[:, 0],
            state,
        )
        return OnlineStepOutput(
            event_logits=events.logits[:, 0],
            belief_logits=belief,
            state=next_state,
        )

    def observe_initial(
        self,
        real_initial_features: torch.Tensor,
        state: ExplorerState,
    ) -> OnlineStepOutput:
        """Write one real LEVEL_START observation before the first intent.

        This is an internal observation token, not an environment action and not
        a member of the six transition-event auxiliary classes.
        """

        if real_initial_features.ndim != 2:
            raise ContractError("real_initial_features must have shape [B,F]")
        batch = real_initial_features.shape[0]
        device = real_initial_features.device
        return self.step_real_event(
            real_initial_features,
            torch.full((batch,), NO_ACTION, dtype=torch.long, device=device),
            torch.zeros(batch, dtype=torch.long, device=device),
            torch.ones(batch, dtype=torch.long, device=device),
            state,
        )

    def select_intent(
        self,
        state: ExplorerState,
        belief_logits: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> torch.Tensor:
        if belief_logits.ndim != 2:
            raise ContractError("online belief_logits must have shape [B,3]")
        batch = belief_logits.shape[0]
        _check_observation_count(state.real_observation_count, batch=batch)
        memory_dim = self.online_belief_calibrator.memory_dim
        if tuple(state.memory.shape) != (1, batch, memory_dim):
            raise ContractError("online explorer state must have shape [1,B,H]")
        if (
            state.memory.device != belief_logits.device
            or state.real_observation_count.device != belief_logits.device
        ):
            raise ContractError("online explorer state and belief must share a device")
        if bool((state.real_observation_count < 1).any()):
            raise ContractError(
                "intent selection requires a preceding real LEVEL_START observation"
            )
        return self.experiment_selector(state.memory[0], belief_logits, candidate_features)


# ---------------------------------------------------------------------------
# Scientific source identity and freeze guards.
# ---------------------------------------------------------------------------


def parameter_count(module: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )


def v33_architecture_identity(
    history_model_config: Mapping[str, Any],
    *,
    history_belief_head: HistoryBeliefHead,
    t7_reader: T7BeliefReader,
    dual_value: DualTargetValue,
    predictor: ActionPredictor,
) -> dict[str, Any]:
    """Recompute the exact V3.3 architecture receipt after strict loading."""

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


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ContractError("model state_dict contains a non-tensor value")
        tensor = value.detach().cpu().contiguous()
        if (torch.is_floating_point(tensor) or torch.is_complex(tensor)) and not bool(
            torch.isfinite(tensor).all()
        ):
            raise ContractError("model state_dict contains a non-finite tensor")
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def freeze_source_modules(modules: Mapping[str, nn.Module]) -> dict[str, str]:
    if not modules:
        raise ContractError("frozen source module mapping cannot be empty")
    hashes: dict[str, str] = {}
    for name, module in modules.items():
        if not isinstance(name, str) or not name or not isinstance(module, nn.Module):
            raise ContractError("frozen source module mapping is malformed")
        module.eval().requires_grad_(False)
        if any(parameter.requires_grad for parameter in module.parameters()):
            raise ContractError(f"frozen source module {name} remained trainable")
        hashes[name] = state_dict_sha256(module.state_dict())
    return hashes


@dataclass(frozen=True)
class FrozenSourceGuard:
    modules: Mapping[str, nn.Module]
    state_sha256: Mapping[str, str]

    @classmethod
    def capture(cls, modules: Mapping[str, nn.Module]) -> FrozenSourceGuard:
        return cls(modules=dict(modules), state_sha256=freeze_source_modules(modules))

    def assert_unchanged(self) -> dict[str, str]:
        current = {
            name: state_dict_sha256(module.state_dict()) for name, module in self.modules.items()
        }
        if current != dict(self.state_sha256):
            raise ContractError("a frozen V-JEPA/V3.3 source module changed")
        if any(
            parameter.requires_grad
            for module in self.modules.values()
            for parameter in module.parameters()
        ):
            raise ContractError("a frozen source parameter became trainable")
        if any(module.training for module in self.modules.values()):
            raise ContractError("a frozen source module left eval mode")
        return current


def validate_v33_checkpoint_payload(
    payload: Mapping[str, Any],
    *,
    seed: int,
    expected_scientific_config_sha256: str = V33_SCIENTIFIC_CONFIG_SHA256,
) -> dict[str, Any]:
    """Validate the compact V3.3 binding without relying on server paths."""

    expected = {
        "checkpoint_schema": V33_CHECKPOINT_SCHEMA,
        "protocol_id": V33_PROTOCOL_ID,
        "seed": int(seed),
        "scientific_config_sha256": expected_scientific_config_sha256,
        "checkpoint_selection": "fixed_final_registered_epoch",
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ContractError("V3.3 checkpoint scientific identity differs")
    states = {
        name: payload.get(name)
        for name in ("predictor", "t7_reader", "dual_value", "history_belief_head")
    }
    if any(not isinstance(state, Mapping) or not state for state in states.values()):
        raise ContractError("V3.3 checkpoint lacks a required source state")
    state_hashes = {
        name: state_dict_sha256(state)  # type: ignore[arg-type]
        for name, state in states.items()
    }
    for key in (
        "encoder_identity",
        "external_v32_identity",
        "external_v321_reader_identity",
        "external_v322_qualification_identity",
        "model_identity",
        "history_model_config",
    ):
        if not isinstance(payload.get(key), Mapping):
            raise ContractError(f"V3.3 checkpoint lacks source identity field {key}")
    controller = payload["controller_identity"]
    registered_controller = cycle_aware_controller_identity()
    if dict(controller) != registered_controller:  # type: ignore[arg-type]
        raise ContractError("V3.3 checkpoint lacks the exact qualified cycle-aware controller")
    residual_scale = float(payload.get("residual_scale", float("nan")))
    if not math.isfinite(residual_scale) or residual_scale <= 0:
        raise ContractError("V3.3 checkpoint has an invalid residual scale")
    external_v32 = payload["external_v32_identity"]
    external_t7 = payload["external_v321_reader_identity"]
    predecessor_hashes = external_v32.get("state_sha256")  # type: ignore[union-attr]
    if (
        not isinstance(predecessor_hashes, Mapping)
        or predecessor_hashes.get("predictor") != state_hashes["predictor"]
        or predecessor_hashes.get("dual_value") != state_hashes["dual_value"]
        or external_t7.get("state_sha256") != state_hashes["t7_reader"]  # type: ignore[union-attr]
        or external_t7.get("external_v32_identity") != external_v32  # type: ignore[union-attr]
        or float(external_t7.get("residual_scale", float("nan"))) != residual_scale  # type: ignore[union-attr]
    ):
        raise ContractError("V3.3 checkpoint states do not match predecessor provenance")
    model_identity = payload["model_identity"]
    parameter_counts = model_identity.get("parameter_counts")  # type: ignore[union-attr]
    actual_counts = {
        "history_belief_head": sum(
            value.numel() for value in states["history_belief_head"].values()
        ),  # type: ignore[union-attr]
        "external_v3_2_1_t7_reader": sum(value.numel() for value in states["t7_reader"].values()),  # type: ignore[union-attr]
        "external_v3_2_dual_value": sum(value.numel() for value in states["dual_value"].values()),  # type: ignore[union-attr]
        "external_v3_2_predictor": sum(value.numel() for value in states["predictor"].values()),  # type: ignore[union-attr]
    }
    if (
        model_identity.get("contract") != "action-jepa-v3.3-noisy-history-models-v2"  # type: ignore[union-attr]
        or model_identity.get("controller") != registered_controller  # type: ignore[union-attr]
        or model_identity.get("history_model_config") != payload["history_model_config"]  # type: ignore[union-attr]
        or parameter_counts != actual_counts
    ):
        raise ContractError("V3.3 checkpoint architecture identity does not match its states")
    return {
        **expected,
        "state_sha256": state_hashes,
        "encoder_identity": dict(payload["encoder_identity"]),
        "external_v32_identity": dict(payload["external_v32_identity"]),
        "external_v321_reader_identity": dict(payload["external_v321_reader_identity"]),
        "external_v322_qualification_identity": dict(
            payload["external_v322_qualification_identity"]
        ),
        "controller_identity": dict(controller),
        "model_identity": dict(payload["model_identity"]),
        "history_model_config": dict(payload["history_model_config"]),
        "residual_scale": residual_scale,
    }


def load_v33_source_states(
    payload: Mapping[str, Any],
    modules: Mapping[str, nn.Module],
) -> FrozenSourceGuard:
    required = ("predictor", "t7_reader", "dual_value", "history_belief_head")
    if set(modules) != set(required):
        raise ContractError("V3.3 source modules must be predictor/T7/value/history exactly")
    for name in required:
        state = payload.get(name)
        if not isinstance(state, Mapping):
            raise ContractError(f"V3.3 checkpoint lacks {name}")
        modules[name].load_state_dict(state, strict=True)  # type: ignore[arg-type]
    return FrozenSourceGuard.capture(modules)


def metaexplorer_identity(model: MetaExplorer) -> dict[str, Any]:
    return {
        "contract": "switchdoor-v4-metaexplorer-v1",
        "belief_order": ["green", "blue", "unknown"],
        "intent_order": ["GO_GREEN", "GO_BLUE"],
        "event_order": list(EVENT_TYPES),
        "event_action_index": {
            "MOVE_UP": 0,
            "MOVE_DOWN": 1,
            "MOVE_LEFT": 2,
            "MOVE_RIGHT": 3,
            "INTERACT": 4,
            "NO_ACTION": 5,
        },
        "intent_q_semantics": (
            "student preference logits distilled from the teacher's negative-cost ordering; "
            "larger is better, while absolute values are not calibrated action-cost estimates"
        ),
        "history_source": "ordered compressed features from executed real transitions only",
        "level_start_source": (
            "one real initial-RGB observation token before each level; NO_ACTION and no "
            "primitive-step charge"
        ),
        "predicted_candidate_role": "detached selector input only; never a history update",
        "real_event_feature": (
            "detached concat of frozen T7 pooled h_after and h_after-h_before; LEVEL_START "
            "uses h_current and zero delta"
        ),
        "model_config": dict(model.model_config),
        "parameter_counts": {
            "delta_event_encoder": parameter_count(model.delta_event_encoder),
            "online_belief_calibrator": parameter_count(model.online_belief_calibrator),
            "experiment_selector": parameter_count(model.experiment_selector),
            "total_trainable": parameter_count(model),
        },
    }
