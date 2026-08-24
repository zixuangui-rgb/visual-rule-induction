"""Trainable bridge from frozen V-JEPA frames to Qwen soft tokens."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .models import LATENT_SHAPE, ContractError

try:  # Optional on the authoring machine; required on the execution server.
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - dependency-light contract checks
    torch = None
    nn = None


_ModuleBase = nn.Module if nn is not None else object


class LatentResamplerProjector(_ModuleBase):
    """Resample one ``[49,768]`` frozen frame into fixed-width soft tokens."""

    def __init__(
        self,
        *,
        llm_hidden_size: int,
        latent_dim: int = LATENT_SHAPE[1],
        patch_count: int = LATENT_SHAPE[0],
        soft_tokens_per_frame: int = 4,
        attention_heads: int = 8,
        mlp_width: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        if torch is None or nn is None:
            raise RuntimeError("latent projector execution requires PyTorch")
        super().__init__()
        dimensions = (
            llm_hidden_size,
            latent_dim,
            patch_count,
            soft_tokens_per_frame,
            attention_heads,
            mlp_width,
        )
        if any(int(value) <= 0 for value in dimensions):
            raise ContractError("all projector dimensions must be positive")
        if int(latent_dim) % int(attention_heads):
            raise ContractError("latent_dim must be divisible by attention_heads")
        if (int(patch_count), int(latent_dim)) != LATENT_SHAPE:
            raise ContractError(f"formal Stage 2 JEPA latent shape is fixed at {LATENT_SHAPE}")
        if not 0.0 <= float(dropout) < 1.0:
            raise ContractError("projector dropout must be in [0,1)")
        self.llm_hidden_size = int(llm_hidden_size)
        self.latent_dim = int(latent_dim)
        self.patch_count = int(patch_count)
        self.soft_tokens_per_frame = int(soft_tokens_per_frame)
        self.patch_position = nn.Parameter(torch.empty(1, patch_count, latent_dim))
        self.query_tokens = nn.Parameter(torch.empty(1, soft_tokens_per_frame, latent_dim))
        self.patch_norm = nn.LayerNorm(latent_dim)
        self.query_norm = nn.LayerNorm(latent_dim)
        self.attention = nn.MultiheadAttention(
            latent_dim,
            attention_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, mlp_width),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(mlp_width, llm_hidden_size),
        )
        self.output_norm = nn.LayerNorm(llm_hidden_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.patch_position, mean=0.0, std=0.02)
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, frames: Any) -> Any:
        if not isinstance(frames, torch.Tensor) or frames.ndim != 3:
            raise ContractError("projector input must be a tensor shaped [N,49,768]")
        if tuple(frames.shape[1:]) != LATENT_SHAPE:
            raise ContractError(
                f"projector input trailing shape {tuple(frames.shape[1:])} != {LATENT_SHAPE}"
            )
        if not torch.isfinite(frames).all():
            raise ContractError("projector input contains non-finite values")
        dtype = self.patch_norm.weight.dtype
        patches = self.patch_norm(
            frames.to(device=self.patch_position.device, dtype=dtype) + self.patch_position
        )
        queries = self.query_tokens.expand(frames.shape[0], -1, -1)
        pooled, _ = self.attention(queries, patches, patches, need_weights=False)
        result = self.output_norm(self.mlp(self.query_norm(pooled + queries)))
        if tuple(result.shape) != (
            int(frames.shape[0]),
            self.soft_tokens_per_frame,
            self.llm_hidden_size,
        ):
            raise ContractError("projector returned an unexpected tensor shape")
        if not torch.isfinite(result).all():
            raise ContractError("projector returned non-finite soft tokens")
        return result


def load_projector_checkpoint(
    projector: LatentResamplerProjector,
    checkpoint_path: str | Path,
    *,
    state_key: str | None = None,
) -> dict[str, Any]:
    """Strict optional initialization without prescribing a server directory."""

    if torch is None:
        raise RuntimeError("loading projector weights requires PyTorch")
    source = Path(checkpoint_path)
    if not source.is_file():
        raise ContractError(f"projector checkpoint does not exist: {source}")
    try:
        state = torch.load(source, map_location="cpu", weights_only=True)
    except TypeError:  # Older server PyTorch; safe because the path is operator supplied.
        state = torch.load(source, map_location="cpu")
    if state_key is not None:
        if not isinstance(state, Mapping) or state_key not in state:
            raise ContractError(f"projector checkpoint lacks state key {state_key!r}")
        state = state[state_key]
    if not isinstance(state, Mapping):
        raise ContractError("projector checkpoint is not a state_dict")
    result = projector.load_state_dict(dict(state), strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("projector checkpoint did not load strictly")
    return {
        "path": str(source),
        "parameter_count": sum(parameter.numel() for parameter in projector.parameters()),
        "latent_shape": list(LATENT_SHAPE),
        "soft_tokens_per_frame": projector.soft_tokens_per_frame,
        "llm_hidden_size": projector.llm_hidden_size,
    }


__all__ = ["LatentResamplerProjector", "load_projector_checkpoint"]
