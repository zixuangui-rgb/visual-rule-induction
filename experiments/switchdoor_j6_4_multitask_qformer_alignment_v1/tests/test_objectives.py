from __future__ import annotations

import torch

from j64_multitask_alignment.config import load_config
from j64_multitask_alignment.objectives import (
    J64AlignmentObjective,
    multi_positive_mask,
    pool_frozen_text_embeddings,
    record_weighted_itm_loss,
    symmetric_multi_positive_info_nce,
)


def test_multi_positive_mask_keeps_equivalent_texts_positive() -> None:
    mask = multi_positive_mask(["same", "same", "different"])
    assert mask.tolist() == [
        [True, True, False],
        [True, True, False],
        [False, False, True],
    ]
    embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    loss = symmetric_multi_positive_info_nce(
        embeddings, embeddings, mask, temperature=0.07
    )
    assert torch.isfinite(loss)
    assert loss.item() < 1e-4


def test_frozen_text_pool_uses_penultimate_target_tokens() -> None:
    layers = [torch.zeros(1, 3, 2) for _ in range(4)]
    layers[-2] = torch.tensor(
        [[[1.0, 0.0], [0.0, 2.0], [9.0, 9.0]]], requires_grad=True
    )
    pooled = pool_frozen_text_embeddings(
        layers, layer_index=-2, target_token_mask=torch.tensor([[1, 1, 0]])
    )
    expected = torch.tensor([[0.4472136, 0.8944272]])
    assert torch.allclose(pooled, expected)
    assert pooled.requires_grad is False


def test_itc_and_itm_use_core_record_weights_not_raw_batch_mean() -> None:
    visual = torch.tensor([[1.0, 0.0], [0.3, 1.0], [-1.0, 0.0]])
    text = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    positives = torch.eye(3, dtype=torch.bool)
    weights = torch.tensor([0.8, 0.1, 0.1])
    weighted = symmetric_multi_positive_info_nce(
        visual,
        text,
        positives,
        temperature=0.5,
        anchor_weights=weights,
    )
    uniform = symmetric_multi_positive_info_nce(
        visual, text, positives, temperature=0.5
    )
    assert not torch.allclose(weighted, uniform)

    positive_logits = torch.tensor([4.0, -4.0, 4.0])
    negative_logits = torch.tensor([-4.0, 4.0, -4.0])
    itm = record_weighted_itm_loss(positive_logits, negative_logits, weights)
    per_record = 0.5 * (
        torch.nn.functional.binary_cross_entropy_with_logits(
            positive_logits, torch.ones_like(positive_logits), reduction="none"
        )
        + torch.nn.functional.binary_cross_entropy_with_logits(
            negative_logits, torch.zeros_like(negative_logits), reduction="none"
        )
    )
    assert torch.allclose(itm, (per_record * weights).sum())


def test_control_has_no_auxiliary_heads_or_loss() -> None:
    objective = J64AlignmentObjective(load_config(), "generation_only", 8)
    generation = torch.tensor(2.0, requires_grad=True)
    result = objective(generation)
    assert objective.heads is None
    assert objective.exportable_state_keys == ()
    assert result["loss"] is generation
    assert result["itc_loss"].item() == 0.0


def test_treatment_updates_visual_path_but_not_frozen_text_inputs() -> None:
    torch.manual_seed(7)
    objective = J64AlignmentObjective(
        load_config(), "generation_plus_itc_itm", hidden_size=8
    )
    visual = torch.randn(3, 16, 8, requires_grad=True)
    positive = torch.randn(3, 8, requires_grad=True)
    negative = torch.randn(3, 8, requires_grad=True)
    result = objective(
        torch.tensor(1.0, requires_grad=True),
        projected_tokens=visual,
        positive_text_embeddings=positive,
        negative_text_embeddings=negative,
        semantic_keys=["a", "a", "b"],
        loss_weights=torch.tensor([0.2, 0.3, 0.5]),
    )
    result["loss"].backward()
    assert visual.grad is not None and torch.isfinite(visual.grad).all()
    assert positive.grad is None
    assert negative.grad is None
    assert objective.exportable_state_keys == ()
