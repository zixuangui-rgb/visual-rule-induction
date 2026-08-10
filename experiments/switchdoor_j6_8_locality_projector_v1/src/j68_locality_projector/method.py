from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("J6.8 method components require PyTorch") from exc

ACTION_NAMES = (
    "START",
    "MOVE_UP",
    "MOVE_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "INTERACT",
)


def fixed_sinusoidal_encoding(length: int, width: int) -> Any:
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    even_width = (width + 1) // 2
    exponent = torch.arange(even_width, dtype=torch.float32)
    exponent *= -math.log(10_000.0) / max(1, even_width - 1)
    angles = positions * torch.exp(exponent).unsqueeze(0)
    table = torch.zeros(length, width, dtype=torch.float32)
    table[:, 0::2] = torch.sin(angles[:, : table[:, 0::2].shape[1]])
    table[:, 1::2] = torch.cos(angles[:, : table[:, 1::2].shape[1]])
    return table


def fixed_locality_bias(*, sigma: float = 1.0 / 3.0) -> Any:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    q_axis = torch.linspace(0.0, 1.0, 4)
    p_axis = torch.linspace(0.0, 1.0, 7)
    q_y, q_x = torch.meshgrid(q_axis, q_axis, indexing="ij")
    p_y, p_x = torch.meshgrid(p_axis, p_axis, indexing="ij")
    query = torch.stack((q_y.reshape(-1), q_x.reshape(-1)), dim=-1)
    patch = torch.stack((p_y.reshape(-1), p_x.reshape(-1)), dim=-1)
    squared_distance = (query[:, None, :] - patch[None, :, :]).square().sum(dim=-1)
    return -squared_distance / (2.0 * sigma**2)


def locality_neighborhood_mask(*, radius: float = 1.0 / 3.0) -> Any:
    """Return the registered 4x4-query by 7x7-patch diagnostic neighborhood."""

    if radius <= 0:
        raise ValueError("locality diagnostic radius must be positive")
    q_axis = torch.linspace(0.0, 1.0, 4)
    p_axis = torch.linspace(0.0, 1.0, 7)
    q_y, q_x = torch.meshgrid(q_axis, q_axis, indexing="ij")
    p_y, p_x = torch.meshgrid(p_axis, p_axis, indexing="ij")
    query = torch.stack((q_y.reshape(-1), q_x.reshape(-1)), dim=-1)
    patch = torch.stack((p_y.reshape(-1), p_x.reshape(-1)), dim=-1)
    distance = (query[:, None, :] - patch[None, :, :]).square().sum(dim=-1).sqrt()
    return distance <= radius


def attention_locality_mass(
    attention_weights: Any, *, radius: float = 1.0 / 3.0
) -> Any:
    """Per-frame near-region mass, averaged over heads and ordered queries."""

    if (
        not isinstance(attention_weights, torch.Tensor)
        or attention_weights.ndim != 4
        or tuple(attention_weights.shape[-2:]) != (16, 49)
    ):
        raise ValueError("attention weights must have shape [N,H,16,49]")
    if (
        not torch.isfinite(attention_weights).all()
        or (attention_weights < 0).any()
        or not torch.allclose(
            attention_weights.sum(dim=-1),
            torch.ones_like(attention_weights[..., 0]),
            atol=1e-4,
            rtol=1e-4,
        )
    ):
        raise ValueError("attention weights are not finite probabilities")
    mask = locality_neighborhood_mask(radius=radius).to(attention_weights.device)
    return (attention_weights * mask).sum(dim=-1).mean(dim=(1, 2))


def soft_token_pairwise_cosine(base_tokens: Any) -> Any:
    """Per-frame off-diagonal mean cosine for the 16 pre-context tokens."""

    if (
        not isinstance(base_tokens, torch.Tensor)
        or base_tokens.ndim != 3
        or base_tokens.shape[1] != 16
        or base_tokens.shape[2] <= 0
        or not torch.isfinite(base_tokens).all()
    ):
        raise ValueError("base tokens must be finite [N,16,D] tensors")
    normalized = F.normalize(base_tokens.float(), dim=-1)
    similarity = normalized @ normalized.transpose(1, 2)
    off_diagonal = ~torch.eye(16, dtype=torch.bool, device=base_tokens.device)
    return similarity[:, off_diagonal].mean(dim=-1)


class Local16SoftGridProjector(nn.Module):
    """Parameter-matched global16 counterpart with a fixed soft locality prior."""

    def __init__(
        self,
        *,
        latent_dim: int,
        llm_hidden_size: int,
        soft_tokens_per_frame: int = 16,
        attention_heads: int = 8,
        mlp_width: int = 2048,
        dropout: float = 0.0,
        patch_count: int = 49,
        max_history_frames: int = 11,
        action_names: Sequence[str] = ACTION_NAMES,
        locality_sigma: float = 1.0 / 3.0,
    ) -> None:
        super().__init__()
        if patch_count != 49 or soft_tokens_per_frame != 16:
            raise ValueError("J6.8 locality geometry is fixed at 49->16")
        if latent_dim % attention_heads:
            raise ValueError("latent_dim must be divisible by attention_heads")
        names = tuple(action_names)
        if not names or names[0] != "START" or len(set(names)) != len(names):
            raise ValueError("action vocabulary must be unique and begin with START")
        self.latent_dim = latent_dim
        self.llm_hidden_size = llm_hidden_size
        self.soft_tokens_per_frame = soft_tokens_per_frame
        self.patch_count = patch_count
        self.max_history_frames = max_history_frames
        self.action_names = names
        self.action_to_id = {name: index for index, name in enumerate(names)}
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
        self.action_embedding = nn.Embedding(len(names), llm_hidden_size)
        self.register_buffer(
            "time_encoding",
            fixed_sinusoidal_encoding(max_history_frames, llm_hidden_size),
            persistent=True,
        )
        self.register_buffer(
            "locality_bias", fixed_locality_bias(sigma=locality_sigma), persistent=True
        )
        nn.init.normal_(self.patch_position, mean=0.0, std=0.02)
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        nn.init.normal_(self.action_embedding.weight, mean=0.0, std=0.02)

    def base_tokens(self, frames: Any, *, return_attention: bool = False) -> Any:
        if not isinstance(frames, torch.Tensor) or frames.ndim != 3:
            raise ValueError("frames must have shape [N,49,768]")
        if tuple(frames.shape[1:]) != (self.patch_count, self.latent_dim):
            raise ValueError("frames differ from the 49-token input contract")
        if not torch.isfinite(frames).all():
            raise ValueError("frames contain non-finite values")
        dtype = self.patch_norm.weight.dtype
        patches = self.patch_norm(frames.to(dtype=dtype) + self.patch_position)
        queries = self.query_tokens.expand(frames.shape[0], -1, -1)
        pooled, weights = self.attention(
            queries,
            patches,
            patches,
            attn_mask=self.locality_bias.to(dtype=patches.dtype, device=patches.device),
            need_weights=return_attention,
            average_attn_weights=False,
        )
        result = self.output_norm(self.mlp(self.query_norm(pooled + queries)))
        if not torch.isfinite(result).all():
            raise ValueError("locality projector produced non-finite tokens")
        return (result, weights) if return_attention else result

    def forward(
        self,
        frames: Any,
        *,
        frame_indices: Sequence[int] | Any,
        incoming_actions: Sequence[str] | Any,
        return_base: bool = False,
    ) -> Any:
        base = self.base_tokens(frames)
        device = base.device
        frame_ids = torch.as_tensor(frame_indices, dtype=torch.long, device=device)
        if frame_ids.ndim != 1 or frame_ids.numel() != base.shape[0]:
            raise ValueError("one frame index is required per frame")
        if frame_ids.numel() and (
            int(frame_ids.min()) < 0 or int(frame_ids.max()) >= self.max_history_frames
        ):
            raise ValueError("frame index lies outside registered history")
        if isinstance(incoming_actions, torch.Tensor):
            action_ids = incoming_actions.to(device=device, dtype=torch.long)
        else:
            try:
                action_ids = torch.tensor(
                    [self.action_to_id[str(value)] for value in incoming_actions],
                    dtype=torch.long,
                    device=device,
                )
            except KeyError as exc:
                raise ValueError(f"unknown incoming action: {exc.args[0]}") from exc
        if action_ids.ndim != 1 or action_ids.numel() != base.shape[0]:
            raise ValueError("one incoming action is required per frame")
        context = self.time_encoding.index_select(0, frame_ids).to(base)
        context = context + self.action_embedding(action_ids).to(dtype=base.dtype)
        conditioned = base + context.unsqueeze(1)
        return (conditioned, base) if return_base else conditioned


def trainable_parameter_signature(module: Any) -> dict[str, tuple[int, ...]]:
    return {
        name: tuple(parameter.shape)
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    }


def copy_paired_initialization(global16: Any, local16: Any) -> None:
    """Copy every trainable tensor and fail if parameter matching is imperfect."""

    source = dict(global16.named_parameters())
    target = dict(local16.named_parameters())
    if {name: tuple(value.shape) for name, value in source.items()} != {
        name: tuple(value.shape) for name, value in target.items()
    }:
        raise ValueError("global16 and local16 trainable parameter signatures differ")
    with torch.no_grad():
        for name, parameter in target.items():
            parameter.copy_(source[name])
