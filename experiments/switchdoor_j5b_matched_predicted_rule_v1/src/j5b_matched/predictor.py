from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .common import ContractError, sha256_file


ACTION_INDEX = {
    "move_up": 0,
    "move_down": 1,
    "move_left": 2,
    "move_right": 3,
    "interact": 4,
}


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("predictor inference requires torch") from exc
    return torch


def model_classes() -> tuple[Any, Any]:
    torch = _torch()
    nn = torch.nn

    class FrameSummaryEncoder(nn.Module):
        def __init__(self, d_model: int, patch_dim: int):
            super().__init__()
            self.patch = nn.Sequential(
                nn.LayerNorm(768), nn.Linear(768, patch_dim), nn.GELU()
            )
            self.summary = nn.Sequential(
                nn.Linear(49 * patch_dim, d_model), nn.GELU(), nn.LayerNorm(d_model)
            )

        def forward(self, value: Any) -> Any:
            if tuple(value.shape[-2:]) != (49, 768):
                raise ContractError("latent frame must end in [49,768]")
            return self.summary(self.patch(value.float()).flatten(start_dim=-2))

    class NextLatentPredictor(nn.Module):
        """Frozen J2f history-conditioned spatial residual predictor."""

        def __init__(self, model: Mapping[str, Any]):
            super().__init__()
            d_model = int(model["d_model"])
            action_dim = int(model["action_embedding_dim"])
            layers = int(model["transformer_layers"])
            heads = int(model["attention_heads"])
            feedforward = int(model["feedforward_dim"])
            dropout = float(model["dropout"])
            self.frame_summary = FrameSummaryEncoder(
                d_model, int(model["history_patch_dim"])
            )
            self.action_embedding = nn.Embedding(
                int(model["action_vocabulary_size"]), action_dim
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
                history_layer, num_layers=layers, norm=nn.LayerNorm(d_model)
            )
            self.rule_token = nn.Parameter(torch.zeros(1, 1, d_model))
            self.history_position = nn.Parameter(torch.zeros(1, 3, d_model))
            self.current_patch = nn.Sequential(
                nn.LayerNorm(768), nn.Linear(768, d_model)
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
                spatial_layer, num_layers=layers, norm=nn.LayerNorm(d_model)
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
            if support_before.shape != support_after.shape:
                raise ContractError("support before/after shapes differ")
            if support_before.shape[1] != 2:
                raise ContractError("predictor requires exactly two support transitions")
            if tuple(support_action.shape) != tuple(support_before.shape[:2]):
                raise ContractError("support action shape differs")
            if tuple(history_valid.shape) != tuple(support_before.shape[:2]):
                raise ContractError("history-valid shape differs")
            batch = support_before.shape[0]
            before = self.frame_summary(support_before.flatten(0, 1)).reshape(
                batch, 2, -1
            )
            after = self.frame_summary(support_after.flatten(0, 1)).reshape(
                batch, 2, -1
            )
            action = self.action_embedding(support_action.long())
            transition = self.transition(
                torch.cat((before, action, after, after - before), dim=-1)
            )
            valid = history_valid.bool()
            transition = transition.masked_fill(~valid.unsqueeze(-1), 0.0)
            sequence = torch.cat(
                (self.rule_token.expand(batch, -1, -1), transition), dim=1
            )
            sequence = sequence + self.history_position
            padding = torch.cat(
                (
                    torch.zeros(
                        batch, 1, dtype=torch.bool, device=history_valid.device
                    ),
                    ~valid,
                ),
                dim=1,
            )
            return self.history_encoder(
                sequence, src_key_padding_mask=padding
            )[:, 0]

        def predict_normalized_delta(
            self, history_context: Any, current: Any, action: Any
        ) -> Any:
            if tuple(current.shape[-2:]) != (49, 768):
                raise ContractError("current latent must end in [49,768]")
            action_value = self.action_embedding(action.long())
            condition = self.condition(
                torch.cat((history_context, action_value), dim=-1)
            )
            patches = (
                self.current_patch(current.float())
                + self.spatial_position
                + condition.unsqueeze(1)
            )
            return self.output(self.spatial_encoder(patches))

        def predict_next(
            self,
            history_context: Any,
            current: Any,
            action: Any,
            residual_scale: float,
        ) -> Any:
            return current.float() + self.predict_normalized_delta(
                history_context, current, action
            ) * float(residual_scale)

    return FrameSummaryEncoder, NextLatentPredictor


def load_predictor(
    checkpoint_path: str | Path,
    *,
    expected_sha256: str,
    model_config: Mapping[str, Any],
    device: str,
) -> tuple[Any, float]:
    torch = _torch()
    path = Path(checkpoint_path)
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise ContractError(f"predictor checkpoint identity differs: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ContractError("predictor checkpoint must be a mapping")
    _, predictor_class = model_classes()
    model = predictor_class(model_config)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ContractError("predictor checkpoint lacks model_state_dict")
    loaded = model.load_state_dict(state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise ContractError("predictor checkpoint did not strict-load")
    parameter_count = sum(value.numel() for value in model.parameters())
    if checkpoint.get("parameter_count") != parameter_count:
        raise ContractError("predictor parameter count differs")
    residual_scale = checkpoint.get("residual_scale")
    if isinstance(residual_scale, bool) or not isinstance(residual_scale, (int, float)):
        raise ContractError("predictor residual_scale is missing")
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, float(residual_scale)


def predict_two_step(
    model: Any,
    context: Any,
    current: Any,
    *,
    residual_scale: float,
    action_index: int = ACTION_INDEX["interact"],
) -> tuple[Any, Any]:
    torch = _torch()
    action = torch.full(
        (current.shape[0],),
        int(action_index),
        dtype=torch.long,
        device=current.device,
    )
    first = model.predict_next(context, current, action, residual_scale)
    second = model.predict_next(context, first, action, residual_scale)
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise ContractError("predictor produced non-finite two-step latents")
    return first, second
