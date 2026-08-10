from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .errors import ContractError

ACTION_NAMES = (
    "START",
    "MOVE_UP",
    "MOVE_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "INTERACT",
)

try:  # Keep pure contract/scoring imports usable without a server torch install.
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only in a minimal environment
    torch = None
    nn = None


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError("the optional global16 projector requires PyTorch")


def fixed_sinusoidal_encoding(length: int, width: int) -> Any:
    _require_torch()
    if length <= 0 or width <= 0:
        raise ValueError("sinusoidal encoding dimensions must be positive")
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    even_width = (width + 1) // 2
    exponent = torch.arange(even_width, dtype=torch.float32)
    exponent *= -math.log(10_000.0) / max(1, even_width - 1)
    angles = positions * torch.exp(exponent).unsqueeze(0)
    table = torch.zeros(length, width, dtype=torch.float32)
    table[:, 0::2] = torch.sin(angles[:, : table[:, 0::2].shape[1]])
    table[:, 1::2] = torch.cos(angles[:, : table[:, 1::2].shape[1]])
    return table


if nn is not None:

    class Global16Projector(nn.Module):
        """Common 49-to-16 learned-query reference; method heads stay external."""

        def __init__(
            self,
            *,
            llm_hidden_size: int,
            latent_dim: int = 768,
            soft_tokens_per_frame: int = 16,
            attention_heads: int = 8,
            mlp_width: int = 2048,
            dropout: float = 0.0,
            patch_count: int = 49,
            max_history_frames: int = 11,
            action_names: Sequence[str] = ACTION_NAMES,
        ) -> None:
            super().__init__()
            if (
                min(
                    llm_hidden_size,
                    latent_dim,
                    soft_tokens_per_frame,
                    attention_heads,
                    mlp_width,
                    patch_count,
                    max_history_frames,
                )
                <= 0
            ):
                raise ValueError("projector dimensions must be positive")
            if latent_dim % attention_heads:
                raise ValueError("latent_dim must be divisible by attention_heads")
            normalized_actions = tuple(str(value) for value in action_names)
            if normalized_actions != ACTION_NAMES:
                raise ValueError("incoming-action vocabulary differs from the suite")
            self.latent_dim = latent_dim
            self.llm_hidden_size = llm_hidden_size
            self.soft_tokens_per_frame = soft_tokens_per_frame
            self.patch_count = patch_count
            self.max_history_frames = max_history_frames
            self.action_to_id = {
                action: index for index, action in enumerate(normalized_actions)
            }
            self.patch_position = nn.Parameter(torch.empty(1, patch_count, latent_dim))
            self.query_tokens = nn.Parameter(
                torch.empty(1, soft_tokens_per_frame, latent_dim)
            )
            self.patch_norm = nn.LayerNorm(latent_dim)
            self.attention = nn.MultiheadAttention(
                latent_dim, attention_heads, dropout=dropout, batch_first=True
            )
            self.query_norm = nn.LayerNorm(latent_dim)
            self.mlp = nn.Sequential(
                nn.Linear(latent_dim, mlp_width),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_width, llm_hidden_size),
            )
            self.output_norm = nn.LayerNorm(llm_hidden_size)
            self.register_buffer(
                "time_encoding",
                fixed_sinusoidal_encoding(max_history_frames, llm_hidden_size),
                persistent=True,
            )
            self.action_embedding = nn.Embedding(
                len(normalized_actions), llm_hidden_size
            )
            self.reset_parameters()

        def reset_parameters(self) -> None:
            nn.init.normal_(self.patch_position, mean=0.0, std=0.02)
            nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
            nn.init.normal_(self.action_embedding.weight, mean=0.0, std=0.02)
            for module in self.mlp:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        def base_tokens(self, frames: Any) -> Any:
            if not isinstance(frames, torch.Tensor) or frames.ndim != 3:
                raise ContractError("frames must be a tensor shaped [N,49,768]")
            if tuple(frames.shape[1:]) != (self.patch_count, self.latent_dim):
                raise ContractError("frame latent shape differs")
            if not torch.isfinite(frames).all():
                raise ContractError("frames contain non-finite values")
            patches = self.patch_norm(
                frames.to(dtype=self.patch_norm.weight.dtype) + self.patch_position
            )
            queries = self.query_tokens.expand(frames.shape[0], -1, -1)
            pooled, _ = self.attention(queries, patches, patches, need_weights=False)
            result = self.output_norm(self.mlp(self.query_norm(pooled + queries)))
            if not torch.isfinite(result).all():
                raise ContractError("global16 projector produced non-finite tokens")
            return result

        def forward(
            self,
            frames: Any,
            *,
            frame_indices: Sequence[int] | Any,
            incoming_actions: Sequence[str] | Any,
            return_base: bool = False,
        ) -> Any:
            base = self.base_tokens(frames)
            count = int(base.shape[0])
            device = base.device
            frame_ids = torch.as_tensor(frame_indices, dtype=torch.long, device=device)
            if (
                frame_ids.ndim != 1
                or frame_ids.numel() != count
                or (frame_ids.numel() and int(frame_ids.min()) < 0)
                or (
                    frame_ids.numel()
                    and int(frame_ids.max()) >= self.max_history_frames
                )
            ):
                raise ContractError("one valid frame index is required per frame")
            if isinstance(incoming_actions, torch.Tensor):
                action_ids = incoming_actions.to(device=device, dtype=torch.long)
            else:
                try:
                    action_ids = torch.tensor(
                        [self.action_to_id[str(value)] for value in incoming_actions],
                        device=device,
                        dtype=torch.long,
                    )
                except KeyError as exc:
                    raise ContractError(
                        f"unsupported incoming action: {exc.args[0]}"
                    ) from exc
            if action_ids.ndim != 1 or action_ids.numel() != count:
                raise ContractError("one incoming action is required per frame")
            context = self.time_encoding.index_select(0, frame_ids).to(
                device=device, dtype=base.dtype
            )
            context += self.action_embedding(action_ids).to(dtype=base.dtype)
            conditioned = base + context.unsqueeze(1)
            if not torch.isfinite(conditioned).all():
                raise ContractError("time/action conditioned tokens are non-finite")
            return (conditioned, base) if return_base else conditioned

else:

    class Global16Projector:  # pragma: no cover - minimal no-torch environment
        def __init__(self, **_: Any) -> None:
            _require_torch()


def build_global16_projector(
    llm_hidden_size: int, config: Mapping[str, Any]
) -> Global16Projector:
    spec = config["global16_reference"]
    return Global16Projector(
        llm_hidden_size=llm_hidden_size,
        latent_dim=int(spec["input_dim"]),
        soft_tokens_per_frame=int(spec["soft_tokens_per_frame"]),
        attention_heads=int(spec["attention_heads"]),
        mlp_width=int(spec["mlp_width"]),
        dropout=float(spec["dropout"]),
        patch_count=int(spec["input_tokens_per_frame"]),
        max_history_frames=int(config["data"]["history_contract"]["maximum_frames"]),
    )
