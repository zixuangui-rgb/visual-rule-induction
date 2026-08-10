from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from j63_broad_alignment.common import write_json
from j63_broad_alignment.projector import (
    LatentResamplerProjector,
    load_projector_checkpoint,
)


def test_projector_preserves_frame_blocks_and_adds_context() -> None:
    model = LatentResamplerProjector(
        latent_dim=16,
        llm_hidden_size=24,
        soft_tokens_per_frame=16,
        attention_heads=4,
        mlp_width=32,
        patch_count=49,
        max_history_frames=11,
    )
    frames = torch.randn(3, 49, 16)
    conditioned, base = model(
        frames,
        frame_indices=[0, 1, 2],
        incoming_actions=["START", "MOVE_UP", "INTERACT"],
        return_base=True,
    )
    assert base.shape == (3, 16, 24)
    assert conditioned.shape == base.shape
    assert not torch.equal(conditioned, base)


def test_projector_rejects_wrong_latent_shape() -> None:
    model = LatentResamplerProjector(
        latent_dim=16,
        llm_hidden_size=24,
        soft_tokens_per_frame=16,
        attention_heads=4,
        mlp_width=32,
    )
    with pytest.raises(ValueError):
        model.base_tokens(torch.randn(1, 48, 16))


def test_loader_accepts_native_j62_plain_state_dict(tmp_path) -> None:
    source = LatentResamplerProjector(
        latent_dim=16,
        llm_hidden_size=24,
        soft_tokens_per_frame=16,
        attention_heads=4,
        mlp_width=32,
    )
    checkpoint = tmp_path / "j62"
    checkpoint.mkdir()
    torch.save(source.state_dict(), checkpoint / "projector.pt")
    write_json(
        checkpoint / "training_meta.json",
        {"stage": "a", "state_prealignment": True, "model": {"hidden_size": 24}},
    )
    target = LatentResamplerProjector(
        latent_dim=16,
        llm_hidden_size=24,
        soft_tokens_per_frame=16,
        attention_heads=4,
        mlp_width=32,
    )
    metadata = load_projector_checkpoint(target, checkpoint)
    assert metadata["stage"] == "a"
    for left, right in zip(source.parameters(), target.parameters(), strict=True):
        assert torch.equal(left, right)
