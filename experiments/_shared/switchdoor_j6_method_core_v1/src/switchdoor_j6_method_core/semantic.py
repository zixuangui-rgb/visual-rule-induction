from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .errors import ContractError


def _normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    if not weights:
        raise ContractError("semantic field weights are empty")
    normalized = {str(field): float(value) for field, value in weights.items()}
    if any(not math.isfinite(value) or value <= 0 for value in normalized.values()):
        raise ContractError("semantic field weights must be finite and positive")
    total = sum(normalized.values())
    return {field: value / total for field, value in normalized.items()}


def value_character_spans(
    text: str, fields: Sequence[str]
) -> dict[str, tuple[int, int]]:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ContractError("semantic target must be a JSON object") from exc
    if (
        not isinstance(value, dict)
        or set(value) != set(fields)
        or any(
            not isinstance(key, str) or not isinstance(item, str)
            for key, item in value.items()
        )
    ):
        raise ContractError("semantic target fields/values differ")
    spans: dict[str, tuple[int, int]] = {}
    for field in fields:
        key_literal = json.dumps(field, ensure_ascii=False, separators=(",", ":"))
        item = value[field]
        value_literal = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
        if value_literal[1:-1] != item:
            raise ContractError("escaped semantic values are unsupported")
        needle = f"{key_literal}:{value_literal}"
        start = text.find(needle)
        if start < 0 or text.find(needle, start + 1) >= 0:
            raise ContractError("target must contain every semantic field exactly once")
        begin = start + len(key_literal) + 2
        spans[field] = (begin, begin + len(item))
    return spans


def exact_value_token_mask(
    offsets: Sequence[tuple[int, int]],
    span: tuple[int, int],
    *,
    field: str,
) -> list[bool]:
    begin, end = span
    overlaps = [left < end and right > begin for left, right in offsets]
    result = [
        overlap and begin <= left < right <= end
        for overlap, (left, right) in zip(overlaps, offsets, strict=True)
    ]
    if any(
        overlap and not active for overlap, active in zip(overlaps, result, strict=True)
    ):
        raise ContractError(f"a tokenizer token crosses the {field} value boundary")
    if not any(result):
        raise ContractError(f"tokenizer produced no token for semantic field {field}")
    return result


def weighted_semantic_cross_entropy(
    logits: Any,
    labels_by_field: Mapping[str, Any],
    field_weights: Mapping[str, float],
) -> dict[str, Any]:
    """Autoregressive CE: mean tokens per sample, then samples, then fields."""

    try:
        import torch
        from torch.nn import functional
    except ImportError as exc:  # pragma: no cover - optional server dependency
        raise RuntimeError("semantic cross entropy requires PyTorch") from exc
    weights = _normalize_weights(field_weights)
    if set(labels_by_field) != set(weights):
        raise ContractError("semantic labels and field weights differ")
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise ContractError("semantic logits must have shape [B,L,V]")
    shifted_logits = logits[:, :-1, :].float()
    losses: dict[str, Any] = {}
    for field in weights:
        labels = labels_by_field[field]
        if not isinstance(labels, torch.Tensor) or labels.shape != logits.shape[:2]:
            raise ContractError(f"semantic labels have the wrong shape for {field}")
        shifted_labels = labels[:, 1:].to(device=logits.device, dtype=torch.long)
        mask = shifted_labels != -100
        if (mask.sum(dim=1) <= 0).any():
            raise ContractError(f"a sample has no scored tokens for {field}")
        safe = shifted_labels.masked_fill(~mask, 0)
        per_token = functional.cross_entropy(
            shifted_logits.transpose(1, 2), safe, reduction="none"
        )
        per_sample = (per_token * mask).sum(dim=1) / mask.sum(dim=1)
        losses[field] = per_sample.mean()
        if not torch.isfinite(losses[field]):
            raise ContractError(f"semantic loss is non-finite for {field}")
    total = sum(weights[field] * losses[field] for field in weights)
    if not torch.isfinite(total):
        raise ContractError("weighted semantic loss is non-finite")
    return {"total": total, "field_losses": losses, "field_weights": weights}


def factor_balanced_candidate_score(
    field_token_log_likelihoods: Mapping[str, Sequence[float]],
    field_weights: Mapping[str, float],
) -> float:
    weights = _normalize_weights(field_weights)
    if set(field_token_log_likelihoods) != set(weights):
        raise ContractError("candidate field scores and weights differ")
    result = 0.0
    for field, weight in weights.items():
        values = [float(value) for value in field_token_log_likelihoods[field]]
        if not values or any(not math.isfinite(value) for value in values):
            raise ContractError(f"candidate has invalid token scores for {field}")
        result += weight * (sum(values) / len(values))
    if not math.isfinite(result):
        raise ContractError("candidate score is non-finite")
    return result
