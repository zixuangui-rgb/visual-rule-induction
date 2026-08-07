from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - exercised on the server
    raise RuntimeError("projector requires PyTorch") from exc


class LatentResamplerProjector(nn.Module):
    """Shared per-frame 49-token resampler followed by an LLM-width projector."""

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
    ) -> None:
        super().__init__()
        if latent_dim <= 0 or llm_hidden_size <= 0 or soft_tokens_per_frame <= 0:
            raise ValueError("projector dimensions must be positive")
        if latent_dim % attention_heads:
            raise ValueError("latent_dim must be divisible by attention_heads")
        self.latent_dim = latent_dim
        self.llm_hidden_size = llm_hidden_size
        self.soft_tokens_per_frame = soft_tokens_per_frame
        self.patch_count = patch_count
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
            raise ValueError("frames must be one tensor shaped [N,49,768]")
        if tuple(frames.shape[1:]) != (self.patch_count, self.latent_dim):
            raise ValueError(
                f"frames must have trailing shape {(self.patch_count, self.latent_dim)}"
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
        projected = self.mlp(self.query_norm(pooled + queries))
        result = self.output_norm(projected)
        if not torch.isfinite(result).all():
            raise ValueError("projector produced non-finite soft tokens")
        return result
