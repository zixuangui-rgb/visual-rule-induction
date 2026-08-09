from __future__ import annotations

from collections.abc import Mapping
from typing import Any

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - server dependency
    raise RuntimeError("the frozen J2f predictor requires PyTorch") from exc

from .common import ContractError


class FrameSummaryEncoder(nn.Module):
    """Exact architecture used by the frozen J2a/J2f checkpoints."""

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
    """Vendored, state-dict-compatible J2f history-conditioned predictor."""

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
        transition = self.transition(
            torch.cat((before, action, after, after - before), dim=-1)
        )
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

    def predict_normalized_delta(
        self, history_context: Any, current: Any, action: Any
    ) -> Any:
        if tuple(current.shape[-2:]) != (49, 768):
            raise ContractError("current latent must end in [49,768]")
        if current.shape[0] != history_context.shape[0]:
            raise ContractError("history/current batch differs")
        action_value = self.action_embedding(action.long())
        condition = self.condition(torch.cat((history_context, action_value), dim=-1))
        patches = (
            self.current_patch(current.float())
            + self.spatial_position
            + condition.unsqueeze(1)
        )
        return self.output(self.spatial_encoder(patches))

    def predict_next(
        self, history_context: Any, current: Any, action: Any, residual_scale: float
    ) -> Any:
        return current.float() + self.predict_normalized_delta(
            history_context, current, action
        ) * float(residual_scale)
