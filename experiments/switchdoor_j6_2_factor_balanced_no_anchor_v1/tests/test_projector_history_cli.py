from __future__ import annotations

from pathlib import Path

import pytest

from j62_factor_balanced.cli import build_parser, dispatch

torch = pytest.importorskip("torch")
from j62_factor_balanced.projector import LatentResamplerProjector
from j62_factor_balanced.soft_prefix import FRAME_PLACEHOLDER, rule_user_content

ROOT = Path(__file__).resolve().parents[1]


def test_long_history_prompt_contains_every_frame_and_action() -> None:
    actions = (
        "MOVE_UP",
        "INTERACT",
        "INTERACT",
        "MOVE_RIGHT",
        "MOVE_LEFT",
        "INTERACT",
        "INTERACT",
    )
    prompt = rule_user_content(actions, frame_count=8)
    assert prompt.count(FRAME_PLACEHOLDER) == 8
    for index, action in enumerate(actions):
        assert f"Action H{index}->H{index + 1}: {action}" in prompt


def test_projector_is_49_to_16_with_time_action_and_gradient() -> None:
    torch.manual_seed(3)
    projector = LatentResamplerProjector(
        latent_dim=8,
        llm_hidden_size=16,
        soft_tokens_per_frame=16,
        attention_heads=2,
        mlp_width=24,
        patch_count=49,
        max_history_frames=11,
    )
    frames = torch.randn(3, 49, 8)
    conditioned, base = projector(
        frames,
        frame_indices=(0, 1, 2),
        incoming_actions=("START", "MOVE_UP", "INTERACT"),
        return_base=True,
    )
    assert conditioned.shape == (3, 16, 16)
    assert base.shape == (3, 16, 16)
    assert not torch.equal(conditioned, base)
    loss = base.square().mean()
    loss.backward()
    assert projector.query_tokens.grad is not None


def test_cli_validate_config_smoke() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["validate-config", "--config", str(ROOT / "config" / "experiment.json")]
    )
    result = dispatch(args)
    assert result["valid"] is True
    assert result["protocol_id"].startswith("switchdoor-j6-2")
