"""Frozen J2f architecture and non-recursive five-action branch generation."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - installed on the execution server
    raise RuntimeError("the frozen J2f predictor requires PyTorch") from exc

from . import ACTION_TO_INDEX, CANONICAL_ACTIONS, ContractError


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class FrameSummaryEncoder(nn.Module):
    """Exact frame summary used by the frozen J2f checkpoints."""

    def __init__(self, d_model: int, patch_dim: int):
        super().__init__()
        self.patch = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, patch_dim),
            nn.GELU(),
        )
        self.summary = nn.Sequential(
            nn.Linear(49 * patch_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, value: Any) -> Any:
        if tuple(value.shape[-2:]) != (49, 768):
            raise ContractError("latent frame must end in [49,768]")
        return self.summary(self.patch(value.float()).flatten(start_dim=-2))


class NextLatentPredictor(nn.Module):
    """State-dict-compatible action- and history-conditioned J2f predictor."""

    def __init__(self, model: Mapping[str, Any]):
        super().__init__()
        d_model = int(model["d_model"])
        action_dim = int(model["action_embedding_dim"])
        layers = int(model["transformer_layers"])
        heads = int(model["attention_heads"])
        feedforward = int(model["feedforward_dim"])
        dropout = float(model["dropout"])
        if int(model["action_vocabulary_size"]) != len(CANONICAL_ACTIONS):
            raise ContractError("J2f action vocabulary must be the five J8 actions")

        self.frame_summary = FrameSummaryEncoder(d_model, int(model["history_patch_dim"]))
        self.action_embedding = nn.Embedding(len(CANONICAL_ACTIONS), action_dim)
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
            nn.LayerNorm(768),
            nn.Linear(768, d_model),
        )
        self.spatial_position = nn.Parameter(torch.zeros(1, 49, d_model))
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
        self.output = nn.Linear(d_model, 768)
        nn.init.normal_(self.rule_token, std=0.02)
        nn.init.normal_(self.history_position, std=0.02)
        nn.init.normal_(self.spatial_position, std=0.02)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def encode_history(
        self,
        support_before: Any,
        support_action: Any,
        support_after: Any,
        history_valid: Any,
    ) -> Any:
        if support_before.shape != support_after.shape or support_before.shape[1] != 2:
            raise ContractError("J2f requires two aligned support transitions")
        if tuple(support_action.shape) != tuple(support_before.shape[:2]):
            raise ContractError("support action shape differs")
        if tuple(history_valid.shape) != tuple(support_before.shape[:2]):
            raise ContractError("history-valid shape differs")
        batch = support_before.shape[0]
        before = self.frame_summary(support_before.flatten(0, 1)).reshape(batch, 2, -1)
        after = self.frame_summary(support_after.flatten(0, 1)).reshape(batch, 2, -1)
        action = self.action_embedding(support_action.long())
        transition = self.transition(torch.cat((before, action, after, after - before), dim=-1))
        valid = history_valid.bool()
        transition = transition.masked_fill(~valid.unsqueeze(-1), 0.0)
        sequence = torch.cat((self.rule_token.expand(batch, -1, -1), transition), dim=1)
        sequence = sequence + self.history_position
        padding = torch.cat(
            (
                torch.zeros(batch, 1, dtype=torch.bool, device=history_valid.device),
                ~valid,
            ),
            dim=1,
        )
        return self.history_encoder(sequence, src_key_padding_mask=padding)[:, 0]

    def predict_normalized_delta(self, history_context: Any, current: Any, action: Any) -> Any:
        if tuple(current.shape[-2:]) != (49, 768):
            raise ContractError("current latent must end in [49,768]")
        if current.shape[0] != history_context.shape[0]:
            raise ContractError("history/current batch differs")
        action_value = self.action_embedding(action.long())
        condition = self.condition(torch.cat((history_context, action_value), dim=-1))
        patches = self.current_patch(current.float())
        patches = patches + self.spatial_position + condition.unsqueeze(1)
        return self.output(self.spatial_encoder(patches))

    def predict_next(
        self, history_context: Any, current: Any, action: Any, residual_scale: float
    ) -> Any:
        return current.float() + self.predict_normalized_delta(
            history_context, current, action
        ) * float(residual_scale)


def encode_support_context(
    predictor: NextLatentPredictor,
    support_frames: Any,
    support_actions: Sequence[str],
) -> Any:
    """Encode H0,a0,H1,a1,H2 with history explicitly enabled."""

    if tuple(support_frames.shape[-3:]) != (3, 49, 768):
        raise ContractError("support_frames must be [B,3,49,768]")
    if len(support_actions) != 2:
        raise ContractError("support history must contain exactly two actions")
    try:
        indices = [ACTION_TO_INDEX[str(action)] for action in support_actions]
    except KeyError as exc:
        raise ContractError(f"unknown support action: {exc.args[0]}") from exc
    batch = int(support_frames.shape[0])
    actions = torch.tensor(indices, dtype=torch.long, device=support_frames.device)
    actions = actions.unsqueeze(0).expand(batch, -1)
    valid = torch.ones((batch, 2), dtype=torch.bool, device=support_frames.device)
    return predictor.encode_history(
        support_frames[:, :2],
        actions,
        support_frames[:, 1:],
        valid,
    )


def predict_five_action_branches(
    predictor: NextLatentPredictor,
    history_context: Any,
    observed_current: Any,
    *,
    residual_scale: float,
) -> dict[str, Any]:
    """Predict all five branches independently from the same observed ``z_t``.

    This is deliberately *not* a rollout.  No branch consumes any other branch,
    and the complete support context is reused for every action.
    """

    if observed_current.ndim != 3 or tuple(observed_current.shape[-2:]) != (49, 768):
        raise ContractError("observed_current must be [B,49,768]")
    if history_context.shape[0] != observed_current.shape[0]:
        raise ContractError("support context and current batch differ")
    branches: dict[str, Any] = {}
    for action in CANONICAL_ACTIONS:
        action_tensor = torch.full(
            (observed_current.shape[0],),
            ACTION_TO_INDEX[action],
            dtype=torch.long,
            device=observed_current.device,
        )
        value = predictor.predict_next(
            history_context,
            observed_current,
            action_tensor,
            residual_scale,
        )
        if value.shape != observed_current.shape or not torch.isfinite(value).all():
            raise ContractError(f"J2f produced an invalid {action} branch")
        branches[action] = value
    return branches


def repeat_current_branches(observed_current: Any) -> dict[str, Any]:
    """Negative-control arm: attach five identical copies of observed ``z_t``."""

    if observed_current.ndim != 3 or tuple(observed_current.shape[-2:]) != (49, 768):
        raise ContractError("observed_current must be [B,49,768]")
    return {action: observed_current.clone() for action in CANONICAL_ACTIONS}


def load_frozen_predictor(
    checkpoint_path: str | Path,
    architecture: Mapping[str, Any],
    *,
    device: Any,
    expected_sha256: str | None = None,
    expected_seed: int | None = None,
    expected_parameter_count: int | None = None,
    expected_protocol_id: str | None = None,
) -> tuple[NextLatentPredictor, dict[str, Any]]:
    """Load and freeze one J2f checkpoint; weight files remain runtime inputs."""

    path = Path(checkpoint_path)
    if not path.is_file():
        raise ContractError(f"J2f checkpoint does not exist: {path}")
    actual_sha = _sha256(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ContractError("J2f checkpoint SHA-256 differs")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ContractError("J2f checkpoint is not a mapping")
    if checkpoint.get("history") is not True:
        raise ContractError("J2f checkpoint must have history conditioning enabled")
    if checkpoint.get("condition") != "history":
        raise ContractError("J2f checkpoint condition must be history")
    if (
        expected_protocol_id is not None
        and checkpoint.get("protocol_id") != expected_protocol_id
    ):
        raise ContractError("J2f checkpoint protocol differs")
    if expected_seed is not None and int(checkpoint.get("seed", -1)) != expected_seed:
        raise ContractError("J2f checkpoint seed differs")
    residual_scale = float(checkpoint.get("residual_scale", float("nan")))
    if not math.isfinite(residual_scale) or residual_scale <= 0:
        raise ContractError("J2f residual_scale is invalid")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ContractError("J2f checkpoint lacks model_state_dict")
    predictor = NextLatentPredictor(architecture)
    result = predictor.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("J2f checkpoint did not load strictly")
    parameter_count = sum(parameter.numel() for parameter in predictor.parameters())
    if expected_parameter_count is not None and parameter_count != expected_parameter_count:
        raise ContractError("J2f predictor parameter count differs")
    predictor.to(device).eval()
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)
    return predictor, {
        "checkpoint_sha256": actual_sha,
        "seed": checkpoint.get("seed"),
        "residual_scale": residual_scale,
        "parameter_count": parameter_count,
        "history": True,
        "action_to_index": dict(ACTION_TO_INDEX),
    }


__all__ = [
    "FrameSummaryEncoder",
    "NextLatentPredictor",
    "encode_support_context",
    "load_frozen_predictor",
    "predict_five_action_branches",
    "repeat_current_branches",
]
