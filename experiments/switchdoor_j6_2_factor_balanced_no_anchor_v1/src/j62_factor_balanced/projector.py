from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - installed on the execution server
    raise RuntimeError("projector requires PyTorch") from exc


ACTION_NAMES = (
    "START",
    "MOVE_UP",
    "MOVE_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "INTERACT",
)


def fixed_sinusoidal_encoding(length: int, width: int) -> Any:
    """Return a deterministic absolute-time table shaped ``[length, width]``."""

    if length <= 0 or width <= 0:
        raise ValueError("sinusoidal encoding dimensions must be positive")
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    even_width = (width + 1) // 2
    exponent = torch.arange(even_width, dtype=torch.float32)
    exponent = exponent * (-math.log(10_000.0) / max(1, even_width - 1))
    angles = positions * torch.exp(exponent).unsqueeze(0)
    table = torch.zeros(length, width, dtype=torch.float32)
    table[:, 0::2] = torch.sin(angles[:, : table[:, 0::2].shape[1]])
    table[:, 1::2] = torch.cos(angles[:, : table[:, 1::2].shape[1]])
    return table


class LatentResamplerProjector(nn.Module):
    """Map each frozen JEPA frame to the LLM soft-prefix space.

    Every observed ``[49, latent_dim]`` frame is independently resampled to K
    learned query tokens and lifted to the language-model width.  Absolute frame
    time and the *incoming* action are then added to every token in that frame.
    There is deliberately no state head, predictor, or temporal transformer in
    J6.2; Stage A and Stage B both supervise these same tokens through the frozen
    language model.
    """

    def __init__(
        self,
        *,
        latent_dim: int,
        llm_hidden_size: int,
        soft_tokens_per_frame: int,
        attention_heads: int,
        mlp_width: int,
        dropout: float = 0.0,
        patch_count: int = 49,
        max_history_frames: int = 11,
        action_names: Sequence[str] = ACTION_NAMES,
        use_time_action_context: bool = True,
    ) -> None:
        super().__init__()
        if min(
            latent_dim,
            llm_hidden_size,
            soft_tokens_per_frame,
            attention_heads,
            mlp_width,
            patch_count,
            max_history_frames,
        ) <= 0:
            raise ValueError("projector dimensions must be positive")
        if latent_dim % attention_heads:
            raise ValueError("latent_dim must be divisible by attention_heads")
        normalized_actions = tuple(str(value) for value in action_names)
        if not normalized_actions or normalized_actions[0] != "START":
            raise ValueError("action_names must begin with START")
        if len(set(normalized_actions)) != len(normalized_actions):
            raise ValueError("action_names must be unique")

        self.latent_dim = latent_dim
        self.llm_hidden_size = llm_hidden_size
        self.soft_tokens_per_frame = soft_tokens_per_frame
        self.patch_count = patch_count
        self.max_history_frames = max_history_frames
        self.action_names = normalized_actions
        self.action_to_id = {
            action: index for index, action in enumerate(self.action_names)
        }
        self.use_time_action_context = bool(use_time_action_context)

        self.patch_position = nn.Parameter(torch.empty(1, patch_count, latent_dim))
        self.query_tokens = nn.Parameter(
            torch.empty(1, soft_tokens_per_frame, latent_dim)
        )
        self.patch_norm = nn.LayerNorm(latent_dim)
        self.attention = nn.MultiheadAttention(
            latent_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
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
        self.action_embedding = nn.Embedding(len(self.action_names), llm_hidden_size)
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
        """Map independent ``[N,49,768]`` frames to ``[N,K,D_llm]``."""

        if not isinstance(frames, torch.Tensor) or frames.ndim != 3:
            raise ValueError("frames must be one tensor shaped [N,49,768]")
        if tuple(frames.shape[1:]) != (self.patch_count, self.latent_dim):
            raise ValueError(
                "frames must have trailing shape "
                f"{(self.patch_count, self.latent_dim)}"
            )
        if not torch.isfinite(frames).all():
            raise ValueError("frames contain non-finite values")
        dtype = self.patch_norm.weight.dtype
        patches = self.patch_norm(frames.to(dtype=dtype) + self.patch_position)
        queries = self.query_tokens.expand(frames.shape[0], -1, -1)
        pooled, _ = self.attention(
            queries,
            patches,
            patches,
            need_weights=False,
        )
        lifted = self.mlp(self.query_norm(pooled + queries))
        result = self.output_norm(lifted)
        if not torch.isfinite(result).all():
            raise ValueError("projector produced non-finite base soft tokens")
        return result

    def encode_action_ids(self, values: Sequence[str] | Any, *, device: Any) -> Any:
        if isinstance(values, torch.Tensor):
            result = values.to(device=device, dtype=torch.long)
        else:
            try:
                result = torch.tensor(
                    [self.action_to_id[str(value)] for value in values],
                    dtype=torch.long,
                    device=device,
                )
            except KeyError as exc:
                raise ValueError(f"unsupported incoming action: {exc.args[0]}") from exc
        if result.ndim != 1:
            raise ValueError("incoming actions must be a one-dimensional sequence")
        if result.numel() and (
            int(result.min().item()) < 0
            or int(result.max().item()) >= len(self.action_names)
        ):
            raise ValueError("incoming action ID lies outside the registered vocabulary")
        return result

    def add_time_action_context(
        self,
        base: Any,
        *,
        frame_indices: Sequence[int] | Any | None,
        incoming_actions: Sequence[str] | Any | None,
    ) -> Any:
        """Add explicit frame time and the action that produced each frame."""

        if not isinstance(base, torch.Tensor) or base.ndim != 3:
            raise ValueError("base tokens must have shape [N,K,D_llm]")
        expected = (self.soft_tokens_per_frame, self.llm_hidden_size)
        if tuple(base.shape[1:]) != expected:
            raise ValueError(f"base tokens must have trailing shape {expected}")
        if not self.use_time_action_context:
            return base
        count = int(base.shape[0])
        device = base.device
        if frame_indices is None:
            frame_ids = torch.zeros(count, dtype=torch.long, device=device)
        elif isinstance(frame_indices, torch.Tensor):
            frame_ids = frame_indices.to(device=device, dtype=torch.long)
        else:
            frame_ids = torch.tensor(frame_indices, dtype=torch.long, device=device)
        if frame_ids.ndim != 1 or frame_ids.numel() != count:
            raise ValueError("one frame index is required per projected frame")
        if frame_ids.numel() and (
            int(frame_ids.min().item()) < 0
            or int(frame_ids.max().item()) >= self.max_history_frames
        ):
            raise ValueError("frame index exceeds the registered history range")
        actions: Sequence[str] | Any = (
            ("START",) * count if incoming_actions is None else incoming_actions
        )
        action_ids = self.encode_action_ids(actions, device=device)
        if action_ids.numel() != count:
            raise ValueError("one incoming action is required per projected frame")
        context = self.time_encoding.index_select(0, frame_ids).to(
            device=device, dtype=base.dtype
        )
        context = context + self.action_embedding(action_ids).to(dtype=base.dtype)
        result = base + context.unsqueeze(1)
        if not torch.isfinite(result).all():
            raise ValueError("time/action-conditioned soft tokens are non-finite")
        return result

    def forward(
        self,
        frames: Any,
        *,
        frame_indices: Sequence[int] | Any | None = None,
        incoming_actions: Sequence[str] | Any | None = None,
        return_base: bool = False,
    ) -> Any:
        base = self.base_tokens(frames)
        conditioned = self.add_time_action_context(
            base,
            frame_indices=frame_indices,
            incoming_actions=incoming_actions,
        )
        return (conditioned, base) if return_base else conditioned
