"""Frozen target encoder, train-only atom head and J6.5 loss."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .core_adapter import shared_core

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - server/test extra
    raise RuntimeError("J6.5 objectives require PyTorch") from exc


class ObjectiveError(ValueError):
    pass


def exact_value_span_mask(
    offset_mapping: Any,
    character_spans: Sequence[tuple[int, int]],
    attention_mask: Any,
) -> Any:
    """Select tokens whose character offsets overlap the registered value span."""

    if offset_mapping.ndim != 3 or offset_mapping.shape[-1] != 2:
        raise ObjectiveError("offset_mapping must have shape [B,L,2]")
    if attention_mask.shape != offset_mapping.shape[:2]:
        raise ObjectiveError("attention mask and offsets must align")
    if len(character_spans) != offset_mapping.shape[0]:
        raise ObjectiveError("one character span is required per target")
    starts, ends = offset_mapping[..., 0], offset_mapping[..., 1]
    result = torch.zeros_like(attention_mask, dtype=torch.bool)
    for index, (span_start, span_end) in enumerate(character_spans):
        if not 0 <= span_start < span_end:
            raise ObjectiveError("target character spans must be non-empty")
        selected = (
            (ends[index] > span_start)
            & (starts[index] < span_end)
            & (ends[index] > starts[index])
            & attention_mask[index].bool()
        )
        if not bool(selected.any()):
            raise ObjectiveError("tokenizer offsets do not cover the target value span")
        covered_start = int(starts[index][selected].min())
        covered_end = int(ends[index][selected].max())
        if covered_start > span_start or covered_end < span_end:
            raise ObjectiveError("selected tokens do not cover the entire target value")
        result[index] = selected
    return result


def pool_frozen_semantic_targets(
    hidden_states: Sequence[Any],
    *,
    layer_index: int,
    span_mask: Any,
) -> Any:
    if layer_index != -2:
        raise ObjectiveError("J6.5 freezes semantic targets at hidden_states[-2]")
    if len(hidden_states) < 3:
        raise ObjectiveError("language model did not expose enough hidden-state layers")
    values = hidden_states[layer_index].detach()
    if values.ndim != 3 or span_mask.shape != values.shape[:2]:
        raise ObjectiveError("hidden states and semantic span mask do not align")
    weights = span_mask.to(values.dtype).unsqueeze(-1)
    counts = weights.sum(dim=1)
    if bool((counts == 0).any()):
        raise ObjectiveError("empty semantic value span")
    pooled = (values * weights).sum(dim=1) / counts
    return F.normalize(pooled.float(), dim=-1).detach()


class SemanticAtomHead(nn.Module):
    """Field query over the visual tokens selected by an atom's evidence scope."""

    def __init__(
        self, hidden_size: int, field_count: int, attention_heads: int = 8
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or field_count <= 0 or hidden_size % attention_heads:
            raise ValueError("invalid semantic-head dimensions")
        self.field_queries = nn.Embedding(field_count, hidden_size)
        self.input_norm = nn.LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(
            hidden_size, attention_heads, batch_first=True, dropout=0.0
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )

    def forward(self, evidence_visual_tokens: Any, field_ids: Any) -> Any:
        if evidence_visual_tokens.ndim != 3:
            raise ObjectiveError("atom evidence tokens must have shape [N,K,D]")
        if field_ids.ndim != 1 or field_ids.shape[0] != evidence_visual_tokens.shape[0]:
            raise ObjectiveError("one field ID is required per atom")
        context = self.input_norm(evidence_visual_tokens)
        query = self.field_queries(field_ids).unsqueeze(1)
        attended, _ = self.attention(query, context, context, need_weights=False)
        return F.normalize(self.output(attended[:, 0]).float(), dim=-1)


def root_family_balanced_cosine_loss(
    predictions: Any,
    targets: Any,
    *,
    record_keys: Sequence[str],
    loss_weights: Any,
) -> Any:
    """Mean atoms within a record, then apply the core's root-family record weight."""
    if predictions.shape != targets.shape or predictions.ndim != 2:
        raise ObjectiveError("semantic predictions and targets must match [N,D]")
    if len(record_keys) != predictions.shape[0] or any(
        not isinstance(key, str) or not key for key in record_keys
    ):
        raise ObjectiveError("one opaque core record key is required per atom")
    weights = torch.as_tensor(
        loss_weights, dtype=torch.float32, device=predictions.device
    ).detach()
    if (
        weights.ndim != 1
        or weights.shape[0] != predictions.shape[0]
        or not bool(torch.isfinite(weights).all())
        or bool((weights < 0).any())
    ):
        raise ObjectiveError("core record loss weights must align with atoms")
    atom_losses = 1.0 - F.cosine_similarity(
        predictions.float(), targets.detach().float(), dim=-1
    )
    record_losses: list[Any] = []
    record_weights: list[Any] = []
    for record_key in sorted(set(record_keys)):
        indices = [index for index, key in enumerate(record_keys) if key == record_key]
        selected_weights = weights[indices]
        if not bool((selected_weights == selected_weights[0]).all()):
            raise ObjectiveError(
                "atoms from one record received different core weights"
            )
        record_losses.append(atom_losses[indices].mean())
        record_weights.append(selected_weights[0])
    if not record_losses:
        raise ObjectiveError("semantic batch is empty")
    normalized = torch.stack(record_weights)
    if not bool(normalized.sum() > 0):
        raise ObjectiveError("semantic record weights sum to zero")
    normalized = normalized / normalized.sum()
    return (torch.stack(record_losses) * normalized).sum()


def semantic_diagnostics(
    predictions: Any,
    targets: Any,
    *,
    fields: Sequence[str],
) -> dict[str, Any]:
    """Report target agreement and collapse-sensitive within-field variance."""

    if predictions.shape != targets.shape or predictions.ndim != 2:
        raise ObjectiveError("semantic diagnostic inputs must match [N,D]")
    if len(fields) != predictions.shape[0] or not fields:
        raise ObjectiveError("semantic diagnostic fields must align")
    cosine = F.cosine_similarity(predictions.float(), targets.float(), dim=-1)
    by_field: dict[str, float] = {}
    variance: dict[str, float] = {}
    for field in sorted(set(fields)):
        indices = [index for index, value in enumerate(fields) if value == field]
        values = predictions[indices].float()
        by_field[field] = float(cosine[indices].mean())
        variance[field] = float(values.var(dim=0, unbiased=False).mean())
    return {
        "semantic_atom_cosine_macro": sum(by_field.values()) / len(by_field),
        "semantic_atom_cosine_by_field": by_field,
        "semantic_prediction_variance_by_field": variance,
    }


class J65AlignmentObjective(nn.Module):
    def __init__(self, config: Mapping[str, Any], arm: str, hidden_size: int) -> None:
        super().__init__()
        if arm not in config["arms"]:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.weights = dict(config["arms"][arm])
        self.fields = tuple(shared_core().OBSERVABLE_ATOM_FIELDS)
        self.field_to_id = {field: index for index, field in enumerate(self.fields)}
        self.head = (
            SemanticAtomHead(
                hidden_size,
                len(self.fields),
                int(config["semantic_head"]["attention_heads"]),
            )
            if arm == "generation_plus_semantic_embedding"
            else None
        )

    @property
    def exportable_state_keys(self) -> tuple[str, ...]:
        return ()

    def forward(
        self,
        generation_loss: Any,
        *,
        evidence_visual_tokens: Any | None = None,
        semantic_targets: Any | None = None,
        atom_fields: Sequence[str] | None = None,
        record_keys: Sequence[str] | None = None,
        loss_weights: Any | None = None,
    ) -> dict[str, Any]:
        if generation_loss.ndim != 0 or not bool(torch.isfinite(generation_loss)):
            raise ObjectiveError("generation loss must be one finite scalar")
        if self.head is None:
            return {
                "loss": generation_loss,
                "generation_loss": generation_loss.detach(),
                "semantic_embedding_loss": generation_loss.detach().new_zeros(()),
            }
        if any(
            item is None
            for item in (
                evidence_visual_tokens,
                semantic_targets,
                atom_fields,
                record_keys,
                loss_weights,
            )
        ):
            raise ObjectiveError(
                "the treatment arm requires complete semantic atom inputs"
            )
        assert atom_fields is not None and record_keys is not None
        try:
            field_ids = torch.tensor(
                [self.field_to_id[field] for field in atom_fields],
                dtype=torch.long,
                device=evidence_visual_tokens.device,
            )
        except KeyError as exc:
            raise ObjectiveError(f"unknown semantic atom field: {exc.args[0]}") from exc
        predictions = self.head(evidence_visual_tokens, field_ids)
        semantic_loss = root_family_balanced_cosine_loss(
            predictions,
            semantic_targets,
            record_keys=record_keys,
            loss_weights=loss_weights,
        )
        total = (
            float(self.weights["generation_loss_weight"]) * generation_loss
            + float(self.weights["semantic_embedding_loss_weight"]) * semantic_loss
        )
        if not bool(torch.isfinite(total)):
            raise ObjectiveError("combined alignment loss is non-finite")
        return {
            "loss": total,
            "generation_loss": generation_loss.detach(),
            "semantic_embedding_loss": semantic_loss.detach(),
            "semantic_predictions": predictions.detach(),
            "semantic_targets": semantic_targets.detach(),
            "atom_fields": tuple(atom_fields),
        }
