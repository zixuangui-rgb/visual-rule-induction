from __future__ import annotations

import torch

from j65_semantic_alignment.config import load_config
from j65_semantic_alignment.objectives import (
    J65AlignmentObjective,
    exact_value_span_mask,
    pool_frozen_semantic_targets,
    root_family_balanced_cosine_loss,
)


def test_exact_span_pooling_uses_penultimate_layer_and_stop_gradient() -> None:
    offsets = torch.tensor([[[0, 0], [0, 5], [6, 10], [0, 0]]])
    attention = torch.tensor([[1, 1, 1, 0]])
    mask = exact_value_span_mask(offsets, [(6, 10)], attention)
    assert mask.tolist() == [[False, False, True, False]]
    layers = [torch.zeros(1, 4, 3) for _ in range(4)]
    layers[-2] = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]],
        requires_grad=True,
    )
    target = pool_frozen_semantic_targets(layers, layer_index=-2, span_mask=mask)
    assert torch.allclose(target, torch.tensor([[0.6, 0.8, 0.0]]))
    assert target.requires_grad is False


def test_root_family_balancing_prevents_atom_count_weighting() -> None:
    predictions = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    loss = root_family_balanced_cosine_loss(
        predictions,
        targets,
        record_keys=["record_a", "record_a", "record_a", "record_b"],
        loss_weights=torch.tensor([0.75, 0.75, 0.75, 0.25]),
    )
    assert torch.allclose(loss, torch.tensor(1.0))


def test_treatment_gradients_do_not_reach_semantic_target() -> None:
    torch.manual_seed(11)
    objective = J65AlignmentObjective(
        load_config(), "generation_plus_semantic_embedding", hidden_size=8
    )
    visual = torch.randn(2, 16, 8, requires_grad=True)
    target = torch.randn(2, 8, requires_grad=True)
    result = objective(
        torch.tensor(1.0, requires_grad=True),
        evidence_visual_tokens=visual,
        semantic_targets=target,
        atom_fields=["red_door", "blue_door"],
        record_keys=["record_a", "record_b"],
        loss_weights=torch.tensor([0.5, 0.5]),
    )
    result["loss"].backward()
    assert visual.grad is not None and torch.isfinite(visual.grad).all()
    assert target.grad is None
    assert objective.exportable_state_keys == ()
