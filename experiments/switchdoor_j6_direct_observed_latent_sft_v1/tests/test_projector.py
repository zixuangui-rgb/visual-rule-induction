from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")

from j6_direct_latent.projector import LatentResamplerProjector
from j6_direct_latent.soft_prefix import FRAME_PLACEHOLDER, rule_user_content


def test_projector_shape_finiteness_and_gradient() -> None:
    projector = LatentResamplerProjector(
        latent_dim=8,
        llm_hidden_size=12,
        soft_tokens_per_frame=4,
        attention_heads=2,
        mlp_width=16,
        patch_count=7,
    )
    frames = torch.randn(3, 7, 8)
    output = projector(frames)
    assert output.shape == (3, 4, 12)
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert all(parameter.grad is not None for parameter in projector.parameters())


def test_rule_scaffold_has_exactly_three_frame_slots() -> None:
    text = rule_user_content(["INTERACT", "INTERACT"], 3)
    assert text.count(FRAME_PLACEHOLDER) == 3
    assert text.count("INTERACT") == 2
