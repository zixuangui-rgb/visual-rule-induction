from __future__ import annotations

from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError as exc:  # pragma: no cover - installed on execution server
    raise RuntimeError("J6.6 method components require PyTorch") from exc


class LatentReconstructionDecoder(nn.Module):
    """Reconstruct raw JEPA tokens using only pre-context projector tokens."""

    def __init__(
        self,
        *,
        llm_hidden_size: int,
        latent_dim: int = 768,
        input_tokens: int = 16,
        output_tokens: int = 49,
        attention_heads: int = 8,
        mlp_width: int = 2048,
    ) -> None:
        super().__init__()
        if (
            min(
                llm_hidden_size,
                latent_dim,
                input_tokens,
                output_tokens,
                attention_heads,
                mlp_width,
            )
            <= 0
        ):
            raise ValueError("decoder dimensions must be positive")
        if latent_dim % attention_heads:
            raise ValueError("latent_dim must be divisible by attention_heads")
        self.llm_hidden_size = llm_hidden_size
        self.latent_dim = latent_dim
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.memory_norm = nn.LayerNorm(llm_hidden_size)
        self.memory_projection = nn.Linear(llm_hidden_size, latent_dim)
        self.output_queries = nn.Parameter(torch.empty(1, output_tokens, latent_dim))
        self.attention = nn.MultiheadAttention(
            latent_dim, attention_heads, batch_first=True
        )
        self.query_norm = nn.LayerNorm(latent_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(latent_dim, mlp_width),
            nn.GELU(),
            nn.Linear(mlp_width, latent_dim),
        )
        nn.init.normal_(self.output_queries, mean=0.0, std=0.02)

    def forward(self, base_tokens: Any) -> Any:
        if not isinstance(base_tokens, torch.Tensor) or base_tokens.ndim != 3:
            raise ValueError("base_tokens must have shape [B,16,D_llm]")
        if tuple(base_tokens.shape[1:]) != (
            self.input_tokens,
            self.llm_hidden_size,
        ):
            raise ValueError("base tokens differ from the decoder input contract")
        if not torch.isfinite(base_tokens).all():
            raise ValueError("base tokens contain non-finite values")
        memory = self.memory_projection(self.memory_norm(base_tokens))
        queries = self.output_queries.expand(base_tokens.shape[0], -1, -1)
        decoded, _ = self.attention(queries, memory, memory, need_weights=False)
        result = self.output_mlp(self.query_norm(decoded + queries))
        if tuple(result.shape[1:]) != (self.output_tokens, self.latent_dim):
            raise RuntimeError("decoder produced the wrong shape")
        if not torch.isfinite(result).all():
            raise ValueError("decoder output is non-finite")
        return result


def normalized_latent_reconstruction_loss(
    prediction: Any,
    target: Any,
    *,
    mse_weight: float = 0.5,
    cosine_weight: float = 0.5,
    frame_weights: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Return the registered loss and detached diagnostics.

    The target is detached inside this function so the frozen latent source can
    never receive gradients through the auxiliary objective.
    """

    if not isinstance(prediction, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("prediction and target must be tensors")
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("prediction and target must share shape [B,49,768]")
    if (
        abs(mse_weight + cosine_weight - 1.0) > 1e-9
        or min(mse_weight, cosine_weight) < 0
    ):
        raise ValueError(
            "registered reconstruction weights must be nonnegative and sum to one"
        )
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("reconstruction tensors must be finite")
    # Compute the auxiliary objective in fp32 even when the model uses bf16/fp16.
    # The cast preserves gradients to the projector/decoder while avoiding a
    # precision-dependent scientific objective.
    stable_prediction = prediction.float()
    fixed_target = target.detach().to(device=prediction.device, dtype=torch.float32)
    pred_norm = F.layer_norm(stable_prediction, (prediction.shape[-1],))
    target_norm = F.layer_norm(fixed_target, (fixed_target.shape[-1],))
    squared_error = (pred_norm - target_norm).square()
    per_frame_mse = squared_error.mean(dim=(1, 2))
    per_frame_cosine = F.cosine_similarity(pred_norm, target_norm, dim=-1).mean(dim=-1)
    if frame_weights is None:
        mse = per_frame_mse.mean()
        cosine = per_frame_cosine.mean()
    else:
        if (
            not isinstance(frame_weights, torch.Tensor)
            or frame_weights.shape != per_frame_mse.shape
            or not torch.isfinite(frame_weights).all()
            or (frame_weights < 0).any()
            or not bool(frame_weights.sum() > 0)
        ):
            raise ValueError("frame weights must be finite nonnegative [B]")
        weights = frame_weights.detach().to(per_frame_mse)
        mse = (per_frame_mse * weights).sum() / weights.sum()
        cosine = (per_frame_cosine * weights).sum() / weights.sum()
    cosine_distance = 1.0 - cosine
    loss = mse_weight * mse + cosine_weight * cosine_distance
    diagnostics = {
        "normalized_mse": mse.detach(),
        "mean_patch_cosine": cosine.detach(),
        "squared_error_sum": squared_error.sum().detach(),
        "target_sum": target_norm.sum().detach(),
        "target_squared_sum": target_norm.square().sum().detach(),
        "element_count": target_norm.numel(),
    }
    return loss, diagnostics


def aggregate_reconstruction_statistics(
    rows: list[dict[str, Any]],
) -> dict[str, float | int]:
    """Aggregate additive batch receipts before computing dataset-level R²."""

    if not rows:
        raise ValueError("at least one reconstruction receipt is required")
    count = sum(int(row["element_count"]) for row in rows)
    if count <= 0:
        raise ValueError("reconstruction element count must be positive")
    squared_error = sum(float(row["squared_error_sum"]) for row in rows)
    target_sum = sum(float(row["target_sum"]) for row in rows)
    target_squared_sum = sum(float(row["target_squared_sum"]) for row in rows)
    total_variation = target_squared_sum - target_sum**2 / count
    if total_variation <= 0:
        raise ValueError("dataset target variance must be positive")
    return {
        "dataset_aggregated_variance_normalized_r2": 1.0
        - squared_error / total_variation,
        "squared_error_sum": squared_error,
        "target_sum": target_sum,
        "target_squared_sum": target_squared_sum,
        "element_count": count,
    }


def alignment_objective(
    alignment_loss: Any, reconstruction_loss: Any, *, weight: float = 0.1
) -> Any:
    if weight != 0.1:
        raise ValueError("J6.6 reconstruction weight is frozen at 0.1")
    if (
        not torch.isfinite(alignment_loss).all()
        or not torch.isfinite(reconstruction_loss).all()
    ):
        raise ValueError("alignment objectives must be finite")
    return alignment_loss + weight * reconstruction_loss
