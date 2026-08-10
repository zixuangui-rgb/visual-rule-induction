"""Train-only ITC/ITM heads and the registered J6.4 objective."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - server/test extra
    raise RuntimeError("J6.4 objectives require PyTorch") from exc


class ObjectiveError(ValueError):
    """A batch cannot express the registered paired objective."""


def pool_frozen_text_embeddings(
    hidden_states: Sequence[Any], *, layer_index: int, target_token_mask: Any
) -> Any:
    """Pool only canonical observable target tokens with no gradient to the LLM."""

    if layer_index != -2 or len(hidden_states) < 3:
        raise ObjectiveError("J6.4 text embeddings require hidden_states[-2]")
    values = hidden_states[layer_index].detach()
    if values.ndim != 3 or target_token_mask.shape != values.shape[:2]:
        raise ObjectiveError("hidden states and target-token mask do not align")
    weights = target_token_mask.to(values.dtype).unsqueeze(-1)
    counts = weights.sum(dim=1)
    if bool((counts == 0).any()):
        raise ObjectiveError("ITC/ITM text target has no canonical target token")
    return F.normalize(
        ((values * weights).sum(dim=1) / counts).float(), dim=-1
    ).detach()


def multi_positive_mask(keys: Sequence[str], *, device: Any = None) -> Any:
    if not keys or any(not isinstance(key, str) or not key for key in keys):
        raise ObjectiveError("semantic keys must be non-empty strings")
    return torch.tensor(
        [[left == right for right in keys] for left in keys],
        dtype=torch.bool,
        device=device,
    )


def _normalized_record_weights(weights: Any, size: int, *, device: Any) -> Any:
    value = torch.as_tensor(weights, dtype=torch.float32, device=device).detach()
    if (
        value.ndim != 1
        or value.shape[0] != size
        or not bool(torch.isfinite(value).all())
        or bool((value < 0).any())
        or not bool(value.sum() > 0)
    ):
        raise ObjectiveError("core record loss weights are invalid")
    return value / value.sum()


def _directional_multi_positive_nce(
    logits: Any, positives: Any, anchor_weights: Any
) -> Any:
    if (
        logits.ndim != 2
        or positives.shape != logits.shape
        or positives.dtype != torch.bool
    ):
        raise ObjectiveError("logits and positive mask must be aligned matrices")
    if not bool(positives.any(dim=1).all()):
        raise ObjectiveError("every anchor must have at least one positive")
    weights = _normalized_record_weights(
        anchor_weights, logits.shape[0], device=logits.device
    )
    positive_logits = logits.masked_fill(~positives, float("-inf"))
    per_anchor = -(
        torch.logsumexp(positive_logits, dim=1) - torch.logsumexp(logits, dim=1)
    )
    return (per_anchor * weights).sum()


def symmetric_multi_positive_info_nce(
    visual: Any,
    text: Any,
    positives: Any,
    *,
    temperature: float,
    anchor_weights: Any | None = None,
) -> Any:
    if visual.ndim != 2 or text.ndim != 2 or visual.shape != text.shape:
        raise ObjectiveError(
            "visual and text embeddings must have matching [B,D] shapes"
        )
    if not 0.0 < temperature <= 1.0:
        raise ObjectiveError("temperature must lie in (0,1]")
    visual = F.normalize(visual.float(), dim=-1)
    text = F.normalize(text.float(), dim=-1)
    logits = visual @ text.transpose(0, 1) / temperature
    if anchor_weights is None:
        anchor_weights = torch.ones(logits.shape[0], device=logits.device)
    return 0.5 * (
        _directional_multi_positive_nce(logits, positives, anchor_weights)
        + _directional_multi_positive_nce(
            logits.transpose(0, 1), positives.transpose(0, 1), anchor_weights
        )
    )


def record_weighted_itm_loss(
    positive_logits: Any, negative_logits: Any, record_weights: Any
) -> Any:
    if (
        positive_logits.ndim != 1
        or negative_logits.shape != positive_logits.shape
        or positive_logits.numel() == 0
    ):
        raise ObjectiveError("ITM logits must be paired non-empty vectors")
    weights = _normalized_record_weights(
        record_weights, positive_logits.shape[0], device=positive_logits.device
    )
    positive_loss = F.binary_cross_entropy_with_logits(
        positive_logits, torch.ones_like(positive_logits), reduction="none"
    )
    negative_loss = F.binary_cross_entropy_with_logits(
        negative_logits, torch.zeros_like(negative_logits), reduction="none"
    )
    return 0.5 * ((positive_loss * weights).sum() + (negative_loss * weights).sum())


def multi_positive_recall_at_one(visual: Any, text: Any, positives: Any) -> float:
    """Symmetric retrieval recall; ties follow deterministic lowest-index argmax."""

    if (
        visual.shape != text.shape
        or visual.ndim != 2
        or positives.shape
        != (
            visual.shape[0],
            text.shape[0],
        )
    ):
        raise ObjectiveError("retrieval diagnostic shapes differ")
    scores = F.normalize(visual.float(), dim=-1) @ F.normalize(
        text.float(), dim=-1
    ).transpose(0, 1)
    image_hits = positives[
        torch.arange(scores.shape[0], device=scores.device), scores.argmax(dim=1)
    ]
    text_hits = positives.transpose(0, 1)[
        torch.arange(scores.shape[1], device=scores.device),
        scores.transpose(0, 1).argmax(dim=1),
    ]
    return float(0.5 * (image_hits.float().mean() + text_hits.float().mean()))


def itm_balanced_accuracy(positive_logits: Any, negative_logits: Any) -> float:
    if positive_logits.ndim != 1 or negative_logits.ndim != 1:
        raise ObjectiveError("ITM diagnostic logits must be vectors")
    if positive_logits.numel() == 0 or negative_logits.numel() == 0:
        raise ObjectiveError("ITM diagnostic needs both classes")
    true_positive = (positive_logits >= 0).float().mean()
    true_negative = (negative_logits < 0).float().mean()
    return float(0.5 * (true_positive + true_negative))


class MultiObjectiveHeads(nn.Module):
    """Auxiliary heads that are never exported with the aligned projector."""

    def __init__(self, hidden_size: int, projection_dim: int = 512) -> None:
        super().__init__()
        if hidden_size <= 0 or projection_dim <= 0:
            raise ValueError("head dimensions must be positive")
        self.visual_projection = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, projection_dim)
        )
        self.text_projection = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, projection_dim)
        )
        self.itm = nn.Sequential(
            nn.LayerNorm(projection_dim * 4),
            nn.Linear(projection_dim * 4, projection_dim),
            nn.GELU(),
            nn.Linear(projection_dim, 1),
        )

    def encode_visual(self, projected_tokens: Any) -> Any:
        if projected_tokens.ndim != 3:
            raise ObjectiveError("projected tokens must have shape [B,N,D]")
        return self.visual_projection(projected_tokens.mean(dim=1))

    def encode_text(self, frozen_text_embeddings: Any) -> Any:
        if frozen_text_embeddings.ndim != 2:
            raise ObjectiveError("text embeddings must have shape [B,D]")
        return self.text_projection(frozen_text_embeddings.detach())

    def itm_logits(self, visual: Any, text: Any) -> Any:
        if visual.shape != text.shape or visual.ndim != 2:
            raise ObjectiveError("ITM inputs must have matching [B,D] shapes")
        features = torch.cat(
            (visual, text, torch.abs(visual - text), visual * text), dim=-1
        )
        return self.itm(features).squeeze(-1)


class J64AlignmentObjective(nn.Module):
    """Add the registered auxiliary objectives to a backend generation loss."""

    def __init__(self, config: Mapping[str, Any], arm: str, hidden_size: int) -> None:
        super().__init__()
        if arm not in config["arms"]:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.weights = dict(config["arms"][arm])
        self.temperature = float(config["multi_positive_itc"]["temperature"])
        self.heads = (
            MultiObjectiveHeads(
                hidden_size,
                int(config["multi_positive_itc"]["projection_dim"]),
            )
            if arm == "generation_plus_itc_itm"
            else None
        )

    @property
    def exportable_state_keys(self) -> tuple[str, ...]:
        """Heads are intentionally absent from the projector export contract."""

        return ()

    def forward(
        self,
        generation_loss: Any,
        *,
        projected_tokens: Any | None = None,
        positive_text_embeddings: Any | None = None,
        negative_text_embeddings: Any | None = None,
        semantic_keys: Sequence[str] | None = None,
        loss_weights: Any | None = None,
    ) -> dict[str, Any]:
        if generation_loss.ndim != 0 or not bool(torch.isfinite(generation_loss)):
            raise ObjectiveError("generation loss must be one finite scalar")
        if self.heads is None:
            return {
                "loss": generation_loss,
                "generation_loss": generation_loss.detach(),
                "itc_loss": generation_loss.detach().new_zeros(()),
                "itm_loss": generation_loss.detach().new_zeros(()),
            }
        if (
            projected_tokens is None
            or positive_text_embeddings is None
            or negative_text_embeddings is None
            or semantic_keys is None
            or loss_weights is None
        ):
            raise ObjectiveError(
                "the treatment arm requires visual/text pairs and keys"
            )
        visual = self.heads.encode_visual(projected_tokens)
        positive = self.heads.encode_text(positive_text_embeddings)
        negative = self.heads.encode_text(negative_text_embeddings)
        if visual.shape != positive.shape or visual.shape != negative.shape:
            raise ObjectiveError("visual, positive and negative embeddings must align")
        positives = multi_positive_mask(semantic_keys, device=visual.device)
        itc_loss = symmetric_multi_positive_info_nce(
            visual,
            positive,
            positives,
            temperature=self.temperature,
            anchor_weights=loss_weights,
        )
        pos_logits = self.heads.itm_logits(visual, positive)
        neg_logits = self.heads.itm_logits(visual, negative)
        itm_loss = record_weighted_itm_loss(pos_logits, neg_logits, loss_weights)
        retrieval = multi_positive_recall_at_one(visual, positive, positives)
        balanced_accuracy = itm_balanced_accuracy(pos_logits, neg_logits)
        hard_negative_accuracy = float((pos_logits > neg_logits).float().mean())
        total = (
            float(self.weights["generation_loss_weight"]) * generation_loss
            + float(self.weights["itc_loss_weight"]) * itc_loss
            + float(self.weights["itm_loss_weight"]) * itm_loss
        )
        if not bool(torch.isfinite(total)):
            raise ObjectiveError("combined alignment loss is non-finite")
        return {
            "loss": total,
            "generation_loss": generation_loss.detach(),
            "itc_loss": itc_loss.detach(),
            "itm_loss": itm_loss.detach(),
            "itc_retrieval_recall_at_1": retrieval,
            "itm_balanced_accuracy": balanced_accuracy,
            "hard_negative_accuracy": hard_negative_accuracy,
        }
