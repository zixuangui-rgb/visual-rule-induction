from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - server dependency
    raise RuntimeError("projector requires PyTorch") from exc

from .common import ContractError, read_json, sha256_file

ACTION_NAMES = (
    "START",
    "MOVE_UP",
    "MOVE_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "INTERACT",
)


def projector_artifact_path(path: str | Path) -> Path:
    supplied = Path(path)
    return supplied / "projector.pt" if supplied.is_dir() else supplied


def fixed_sinusoidal_encoding(length: int, width: int) -> Any:
    if length <= 0 or width <= 0:
        raise ValueError("sinusoidal encoding dimensions must be positive")
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    half = (width + 1) // 2
    exponent = torch.arange(half, dtype=torch.float32)
    exponent *= -math.log(10_000.0) / max(1, half - 1)
    angles = positions * torch.exp(exponent).unsqueeze(0)
    table = torch.zeros(length, width, dtype=torch.float32)
    table[:, 0::2] = torch.sin(angles[:, : table[:, 0::2].shape[1]])
    table[:, 1::2] = torch.cos(angles[:, : table[:, 1::2].shape[1]])
    return table


class LatentResamplerProjector(nn.Module):
    """Per-frame 49->16 resampler followed by explicit time/action context."""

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
    ) -> None:
        super().__init__()
        if latent_dim % attention_heads:
            raise ValueError("latent_dim must be divisible by attention_heads")
        if (
            min(
                latent_dim,
                llm_hidden_size,
                soft_tokens_per_frame,
                attention_heads,
                mlp_width,
                patch_count,
                max_history_frames,
            )
            <= 0
        ):
            raise ValueError("projector dimensions must be positive")
        self.latent_dim = latent_dim
        self.llm_hidden_size = llm_hidden_size
        self.soft_tokens_per_frame = soft_tokens_per_frame
        self.patch_count = patch_count
        self.max_history_frames = max_history_frames
        self.action_names = tuple(action_names)
        self.action_to_id = {
            action: index for index, action in enumerate(self.action_names)
        }
        if self.action_names[0] != "START" or len(self.action_to_id) != len(
            self.action_names
        ):
            raise ValueError("action vocabulary must be unique and begin with START")

        self.patch_position = nn.Parameter(torch.empty(1, patch_count, latent_dim))
        self.query_tokens = nn.Parameter(
            torch.empty(1, soft_tokens_per_frame, latent_dim)
        )
        self.patch_norm = nn.LayerNorm(latent_dim)
        self.query_norm = nn.LayerNorm(latent_dim)
        self.attention = nn.MultiheadAttention(
            latent_dim, attention_heads, dropout=dropout, batch_first=True
        )
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, mlp_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_width, llm_hidden_size),
        )
        self.output_norm = nn.LayerNorm(llm_hidden_size)
        self.action_embedding = nn.Embedding(len(self.action_names), llm_hidden_size)
        self.register_buffer(
            "time_encoding",
            fixed_sinusoidal_encoding(max_history_frames, llm_hidden_size),
            persistent=True,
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
            raise ContractError("frame latent shape differs from projector contract")
        if not torch.isfinite(frames).all():
            raise ContractError("frame latent contains non-finite values")
        dtype = self.patch_norm.weight.dtype
        patches = self.patch_norm(frames.to(dtype=dtype) + self.patch_position)
        queries = self.query_tokens.expand(frames.shape[0], -1, -1)
        pooled, _ = self.attention(queries, patches, patches, need_weights=False)
        result = self.output_norm(self.mlp(self.query_norm(pooled + queries)))
        if not torch.isfinite(result).all():
            raise ContractError("projector produced non-finite soft tokens")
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
        device = base.device
        frame_ids = torch.as_tensor(frame_indices, dtype=torch.long, device=device)
        if frame_ids.ndim != 1 or frame_ids.numel() != base.shape[0]:
            raise ContractError("one frame index is required per frame")
        if frame_ids.numel() and (
            int(frame_ids.min()) < 0 or int(frame_ids.max()) >= self.max_history_frames
        ):
            raise ContractError("frame index exceeds registered history length")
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
                raise ContractError(f"unsupported action: {exc.args[0]}") from exc
        if action_ids.ndim != 1 or action_ids.numel() != base.shape[0]:
            raise ContractError("one incoming action is required per frame")
        context = self.time_encoding.index_select(0, frame_ids).to(
            device=device, dtype=base.dtype
        )
        context = context + self.action_embedding(action_ids).to(dtype=base.dtype)
        conditioned = base + context.unsqueeze(1)
        return (conditioned, base) if return_base else conditioned


def build_projector(
    config: Mapping[str, Any], llm_hidden_size: int
) -> LatentResamplerProjector:
    item = config["projector"]
    return LatentResamplerProjector(
        latent_dim=int(item["latent_dim"]),
        llm_hidden_size=llm_hidden_size,
        soft_tokens_per_frame=int(item["soft_tokens_per_frame"]),
        attention_heads=int(item["attention_heads"]),
        mlp_width=int(item["mlp_width"]),
        dropout=float(item["dropout"]),
        patch_count=int(item["patch_count"]),
        max_history_frames=int(item["max_history_frames"]),
    )


def load_projector_checkpoint(
    projector: LatentResamplerProjector,
    path: str | Path,
    *,
    expected_stage: str | None = None,
) -> dict[str, Any]:
    source = projector_artifact_path(path)
    try:
        value = torch.load(source, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError) as exc:
        raise ContractError(f"could not load projector checkpoint: {source}") from exc
    if not isinstance(value, Mapping):
        raise ContractError("projector checkpoint schema differs")
    if isinstance(value.get("projector_state_dict"), Mapping):
        state = value["projector_state_dict"]
        metadata = value.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ContractError("projector checkpoint lacks metadata")
        if (
            metadata.get("soft_tokens_per_frame") != projector.soft_tokens_per_frame
            or metadata.get("latent_dim") != projector.latent_dim
            or metadata.get("llm_hidden_size") != projector.llm_hidden_size
        ):
            raise ContractError("projector checkpoint architecture differs")
    else:
        # J6.2 stores a plain state_dict beside training_meta.json. Supporting
        # that native artifact avoids converting or silently reinitializing P0.
        state = value
        metadata_path = source.parent / "training_meta.json"
        if not metadata_path.is_file():
            raise ContractError("plain projector state_dict lacks training metadata")
        metadata = read_json(metadata_path)
    if expected_stage is not None and metadata.get("stage") != expected_stage:
        raise ContractError("projector checkpoint stage differs")
    projector.load_state_dict(state, strict=True)
    if any(not torch.isfinite(parameter).all() for parameter in projector.parameters()):
        raise ContractError("projector checkpoint contains non-finite parameters")
    return {
        **dict(metadata),
        "soft_tokens_per_frame": projector.soft_tokens_per_frame,
        "latent_dim": projector.latent_dim,
        "llm_hidden_size": projector.llm_hidden_size,
        "artifact_sha256": sha256_file(source),
    }


def save_projector_checkpoint(
    projector: LatentResamplerProjector,
    path: str | Path,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    complete = {
        **dict(metadata),
        "soft_tokens_per_frame": projector.soft_tokens_per_frame,
        "latent_dim": projector.latent_dim,
        "llm_hidden_size": projector.llm_hidden_size,
    }
    torch.save(
        {"metadata": complete, "projector_state_dict": projector.state_dict()},
        destination,
    )
    return {**complete, "artifact_sha256": sha256_file(destination)}
