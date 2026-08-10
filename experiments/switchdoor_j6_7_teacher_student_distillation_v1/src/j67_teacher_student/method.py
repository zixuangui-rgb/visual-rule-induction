from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("J6.7 method components require PyTorch") from exc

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


class Direct49Projector(nn.Module):
    """Lift all ordered JEPA patches without token compression."""

    def __init__(
        self,
        *,
        latent_dim: int,
        llm_hidden_size: int,
        mlp_width: int,
        patch_count: int = 49,
        max_history_frames: int = 11,
        action_names: Sequence[str] = ACTION_NAMES,
    ) -> None:
        super().__init__()
        if (
            min(latent_dim, llm_hidden_size, mlp_width, patch_count, max_history_frames)
            <= 0
        ):
            raise ValueError("projector dimensions must be positive")
        names = tuple(action_names)
        if not names or names[0] != "START" or len(set(names)) != len(names):
            raise ValueError("action vocabulary must be unique and start with START")
        self.latent_dim = latent_dim
        self.llm_hidden_size = llm_hidden_size
        self.patch_count = patch_count
        self.max_history_frames = max_history_frames
        self.action_names = names
        self.action_to_id = {name: index for index, name in enumerate(names)}
        self.patch_position = nn.Parameter(torch.empty(1, patch_count, latent_dim))
        self.patch_norm = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, mlp_width),
            nn.GELU(),
            nn.Linear(mlp_width, llm_hidden_size),
        )
        self.output_norm = nn.LayerNorm(llm_hidden_size)
        self.action_embedding = nn.Embedding(len(names), llm_hidden_size)
        self.register_buffer(
            "time_encoding",
            fixed_sinusoidal_encoding(max_history_frames, llm_hidden_size),
            persistent=True,
        )
        nn.init.normal_(self.patch_position, mean=0.0, std=0.02)
        nn.init.normal_(self.action_embedding.weight, mean=0.0, std=0.02)

    def base_tokens(self, frames: Any) -> Any:
        if not isinstance(frames, torch.Tensor) or frames.ndim != 3:
            raise ValueError("frames must have shape [N,49,768]")
        if tuple(frames.shape[1:]) != (self.patch_count, self.latent_dim):
            raise ValueError("frames differ from the direct49 input contract")
        if not torch.isfinite(frames).all():
            raise ValueError("frames contain non-finite values")
        dtype = self.patch_norm.weight.dtype
        result = self.output_norm(
            self.mlp(self.patch_norm(frames.to(dtype=dtype) + self.patch_position))
        )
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
        time_indices = torch.as_tensor(frame_indices, dtype=torch.long, device=device)
        if time_indices.ndim != 1 or time_indices.numel() != base.shape[0]:
            raise ValueError("one frame index is required per frame")
        if time_indices.numel() and (
            int(time_indices.min()) < 0
            or int(time_indices.max()) >= self.max_history_frames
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
        context = self.time_encoding.index_select(0, time_indices).to(base)
        context = context + self.action_embedding(action_ids).to(dtype=base.dtype)
        conditioned = base + context.unsqueeze(1)
        return (conditioned, base) if return_base else conditioned


def observable_candidate_kl_loss(
    student_logits: Any,
    teacher_logits: Any,
    *,
    candidate_mask: Any | None = None,
    sample_weights: Any | None = None,
    temperature: float = 2.0,
) -> Any:
    if temperature != 2.0:
        raise ValueError("J6.7 temperature is frozen at 2.0")
    if not isinstance(student_logits, torch.Tensor) or not isinstance(
        teacher_logits, torch.Tensor
    ):
        raise TypeError("candidate logits must be tensors")
    if (
        student_logits.shape != teacher_logits.shape
        or student_logits.ndim != 2
        or student_logits.shape[-1] < 2
    ):
        raise ValueError("candidate logits must share shape [B,C] with C>=2")
    if (
        not torch.isfinite(student_logits).all()
        or not torch.isfinite(teacher_logits).all()
    ):
        raise ValueError("candidate logits must be finite")
    if candidate_mask is None:
        mask = torch.ones_like(student_logits, dtype=torch.bool)
    else:
        if (
            not isinstance(candidate_mask, torch.Tensor)
            or candidate_mask.shape != student_logits.shape
        ):
            raise ValueError("candidate mask must share shape [B,C]")
        mask = candidate_mask.to(device=student_logits.device, dtype=torch.bool)
    if (mask.sum(dim=-1) < 2).any():
        raise ValueError(
            "each observable task needs at least two registered candidates"
        )
    fixed_teacher = teacher_logits.detach().to(student_logits)
    negative_infinity = torch.tensor(
        float("-inf"), device=student_logits.device, dtype=student_logits.dtype
    )
    student_scaled = (student_logits / temperature).masked_fill(
        ~mask, negative_infinity
    )
    teacher_scaled = (fixed_teacher / temperature).masked_fill(~mask, negative_infinity)
    student_log_probability = F.log_softmax(student_scaled, dim=-1)
    teacher_log_probability = F.log_softmax(teacher_scaled, dim=-1)
    teacher_probability = teacher_log_probability.exp()
    log_ratio = torch.where(
        mask,
        teacher_log_probability - student_log_probability,
        torch.zeros_like(student_log_probability),
    )
    per_sample = (teacher_probability * log_ratio).sum(dim=-1) * temperature**2
    if sample_weights is None:
        result = per_sample.mean()
    else:
        if (
            not isinstance(sample_weights, torch.Tensor)
            or sample_weights.shape != per_sample.shape
            or not torch.isfinite(sample_weights).all()
            or (sample_weights < 0).any()
            or not bool(sample_weights.sum() > 0)
        ):
            raise ValueError("candidate sample weights must be finite nonnegative [B]")
        weights = sample_weights.detach().to(per_sample)
        result = (per_sample * weights).sum() / weights.sum()
    if not torch.isfinite(result):
        raise ValueError("observable candidate KL is non-finite")
    return result


def observable_value_hidden_loss(
    student: Any,
    teacher: Any,
    *,
    span_weights: Any | None = None,
) -> Any:
    """Cosine loss over paired, pre-gathered gold observable value spans."""

    if not isinstance(student, torch.Tensor) or not isinstance(teacher, torch.Tensor):
        raise TypeError("hidden states must be tensors")
    if student.shape != teacher.shape or student.ndim != 2 or min(student.shape) <= 0:
        raise ValueError("hidden states must share shape [N_value_spans,D]")
    if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():
        raise ValueError("hidden states must be finite")
    fixed_teacher = teacher.detach().to(student)
    per_span = 1.0 - F.cosine_similarity(student, fixed_teacher, dim=-1)
    if span_weights is None:
        return per_span.mean()
    if (
        not isinstance(span_weights, torch.Tensor)
        or span_weights.shape != per_span.shape
        or not torch.isfinite(span_weights).all()
        or (span_weights < 0).any()
        or not bool(span_weights.sum() > 0)
    ):
        raise ValueError(
            "hidden span weights must be finite nonnegative [N_value_spans]"
        )
    weights = span_weights.detach().to(per_span)
    return (per_span * weights).sum() / weights.sum()


def student_alignment_objective(
    observable_alignment_loss: Any, candidate_kl: Any, hidden_loss: Any
) -> Any:
    values = (observable_alignment_loss, candidate_kl, hidden_loss)
    if any(
        not isinstance(value, torch.Tensor) or not torch.isfinite(value).all()
        for value in values
    ):
        raise ValueError("student loss components must be finite tensors")
    return observable_alignment_loss + candidate_kl + 0.1 * hidden_loss
