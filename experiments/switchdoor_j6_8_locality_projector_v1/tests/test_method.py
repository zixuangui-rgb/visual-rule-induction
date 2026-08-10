from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from j68_locality_projector.method import (
    Local16SoftGridProjector,
    attention_locality_mass,
    copy_paired_initialization,
    fixed_locality_bias,
    locality_neighborhood_mask,
    soft_token_pairwise_cosine,
    trainable_parameter_signature,
)


def test_bias_is_soft_finite_and_row_major() -> None:
    bias = fixed_locality_bias()
    assert bias.shape == (16, 49)
    assert torch.isfinite(bias).all()
    assert int(bias[0].argmax()) == 0
    assert int(bias[-1].argmax()) == 48
    assert (bias < 0).any()


def test_local_projector_reads_full_grid_and_outputs_16_tokens() -> None:
    model = Local16SoftGridProjector(
        latent_dim=32, llm_hidden_size=48, attention_heads=4, mlp_width=64
    )
    frames = torch.randn(2, 49, 32)
    base, attention = model.base_tokens(frames, return_attention=True)
    assert base.shape == (2, 16, 48)
    assert attention.shape[-2:] == (16, 49)
    assert (attention > 0).all()


def test_registered_locality_diagnostics_are_per_frame_and_finite() -> None:
    mask = locality_neighborhood_mask()
    assert mask.shape == (16, 49)
    attention = torch.full((2, 3, 16, 49), 1.0 / 49.0)
    mass = attention_locality_mass(attention)
    assert mass.shape == (2,)
    assert torch.isfinite(mass).all()

    tokens = torch.randn(2, 16, 24)
    cosine = soft_token_pairwise_cosine(tokens)
    assert cosine.shape == (2,)
    assert torch.isfinite(cosine).all()


def test_pair_initialization_requires_exact_parameter_match() -> None:
    first = Local16SoftGridProjector(
        latent_dim=32, llm_hidden_size=48, attention_heads=4, mlp_width=64
    )
    second = Local16SoftGridProjector(
        latent_dim=32, llm_hidden_size=48, attention_heads=4, mlp_width=64
    )
    copy_paired_initialization(first, second)
    assert trainable_parameter_signature(first) == trainable_parameter_signature(second)
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(left, right)


def test_time_and_action_context_is_added_after_base_tokens() -> None:
    model = Local16SoftGridProjector(
        latent_dim=32, llm_hidden_size=48, attention_heads=4, mlp_width=64
    )
    frames = torch.randn(2, 49, 32)
    conditioned, base = model(
        frames,
        frame_indices=[0, 1],
        incoming_actions=["START", "INTERACT"],
        return_base=True,
    )
    assert conditioned.shape == base.shape == (2, 16, 48)
    assert not torch.equal(conditioned, base)
