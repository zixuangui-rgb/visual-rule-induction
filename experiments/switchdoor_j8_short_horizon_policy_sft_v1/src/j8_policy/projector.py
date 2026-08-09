"""J6-compatible latent resampler used as the J8 trainable bridge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - installed on the execution server
    raise RuntimeError("J8 projector requires PyTorch") from exc

from . import ContractError


class LatentResamplerProjector(nn.Module):
    """Pool each frozen JEPA frame into a fixed number of LLM-width soft tokens.

    The parameter names and tensor shapes intentionally match the J6 projector,
    so a selected J6 ``projector.pt`` is a strict initialization rather than a
    loosely translated checkpoint.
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
    ) -> None:
        super().__init__()
        dimensions = (
            latent_dim,
            llm_hidden_size,
            soft_tokens_per_frame,
            attention_heads,
            mlp_width,
            patch_count,
        )
        if any(int(value) <= 0 for value in dimensions):
            raise ContractError("all projector dimensions must be positive")
        if latent_dim % attention_heads:
            raise ContractError("latent_dim must be divisible by attention_heads")
        self.latent_dim = int(latent_dim)
        self.llm_hidden_size = int(llm_hidden_size)
        self.soft_tokens_per_frame = int(soft_tokens_per_frame)
        self.patch_count = int(patch_count)
        self.patch_position = nn.Parameter(torch.empty(1, patch_count, latent_dim))
        self.query_tokens = nn.Parameter(torch.empty(1, soft_tokens_per_frame, latent_dim))
        self.patch_norm = nn.LayerNorm(latent_dim)
        self.attention = nn.MultiheadAttention(
            latent_dim,
            attention_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.query_norm = nn.LayerNorm(latent_dim)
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
            raise ContractError("frames must be one tensor shaped [N,49,latent_dim]")
        if tuple(frames.shape[1:]) != (self.patch_count, self.latent_dim):
            raise ContractError(
                "frame trailing shape differs: "
                f"{tuple(frames.shape[1:])} != {(self.patch_count, self.latent_dim)}"
            )
        if not torch.isfinite(frames).all():
            raise ContractError("projector input contains non-finite values")
        dtype = self.patch_norm.weight.dtype
        patches = self.patch_norm(frames.to(dtype=dtype) + self.patch_position)
        queries = self.query_tokens.expand(frames.shape[0], -1, -1)
        pooled, _ = self.attention(queries, patches, patches, need_weights=False)
        result = self.output_norm(self.mlp(self.query_norm(pooled + queries)))
        if not torch.isfinite(result).all():
            raise ContractError("projector produced non-finite soft tokens")
        return result


def load_j6_projector_checkpoint(
    projector: LatentResamplerProjector,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Strictly load the frozen J6 starting point into a J8 projector."""

    source = Path(checkpoint_path)
    if not source.is_file():
        raise ContractError(f"J6 projector checkpoint does not exist: {source}")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ContractError("J6 projector checkpoint is not a state_dict")
    result = projector.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("J6 projector checkpoint did not load strictly")
    return {
        "path": str(source),
        "parameters": sum(parameter.numel() for parameter in projector.parameters()),
    }


__all__ = ["LatentResamplerProjector", "load_j6_projector_checkpoint"]
