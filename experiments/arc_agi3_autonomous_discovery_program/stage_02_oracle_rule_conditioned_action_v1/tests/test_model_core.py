from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from switchdoor_stage2_action.config import ContractError
from switchdoor_stage2_action.contracts import GoalSpec
from switchdoor_stage2_action.models import (
    CompactThreeStreamActionScorer,
    TransitionRule,
)
from switchdoor_stage2_action.soft_prefix import PolicyPrefixSample, policy_user_content
from switchdoor_stage2_action.training import (
    apply_recipe,
    build_rule_derangement,
    root_blocked_schedule,
    root_macro_weights,
)


def _sample() -> PolicyPrefixSample:
    frame = np.zeros((49, 768), dtype=np.float32)
    return PolicyPrefixSample(
        sample_id="private_sample_id",
        system_prompt="Select one action.",
        history_latents=(frame, frame.copy()),
        history_actions=("INTERACT",),
        history_statuses=("active",),
        transition_rule=TransitionRule("same_color", "open_only"),
        goal_spec=GoalSpec(),
        optimal_actions=("MOVE_UP",),
    )


def test_prompt_contains_public_history_not_metadata_or_labels() -> None:
    sample = _sample()
    rendered = policy_user_content(sample)
    assert "private_sample_id" not in rendered
    assert "C0" not in rendered
    assert rendered.count("<|stage2_jepa_frame|>") == 2
    assert "same_color" in rendered and "open_only" in rendered


def test_registered_recipe_ablations_preserve_shape_and_mask_only_their_stream() -> None:
    sample = _sample()
    blind = apply_recipe(sample, "qwen_rule_blind")
    assert blind.transition_rule.is_blind
    history = apply_recipe(sample, "qwen_history_blind")
    assert len(history.history_latents) == 1
    assert history.history_actions == ()
    assert history.history_statuses == ()
    assert np.count_nonzero(history.history_latents[0]) == 0
    assert history.history_latents[-1] is sample.history_latents[-1]
    visual = apply_recipe(sample, "qwen_visual_blind")
    assert all(np.count_nonzero(frame) == 0 for frame in visual.history_latents)
    assert visual.history_actions == sample.history_actions


def test_rule_derangement_and_root_schedule_are_deterministic() -> None:
    rules = [
        TransitionRule("same_color", "open_only"),
        TransitionRule("same_color", "toggle"),
        TransitionRule("cross_color", "open_only"),
        TransitionRule("cross_color", "toggle"),
    ]
    shuffled = build_rule_derangement(rules, seed=7)
    assert sorted(tuple(sorted(rule.as_dict().items())) for rule in shuffled) == sorted(
        tuple(sorted(rule.as_dict().items())) for rule in rules
    )
    assert all(left != right for left, right in zip(rules, shuffled, strict=True))
    schedule = root_blocked_schedule(["a", "a", "b", "b"], seed=3, epochs=2)
    assert schedule == root_blocked_schedule(["a", "a", "b", "b"], seed=3, epochs=2)
    assert root_macro_weights(["a", "a", "b", "b"]) == (1.0, 1.0, 1.0, 1.0)


def test_compact_policy_scores_five_actions_and_marginal_loss_is_finite() -> None:
    model = CompactThreeStreamActionScorer(hidden_size=32, attention_heads=4)
    sample = _sample()
    scores = model.score_candidates(sample)
    assert set(scores) == {
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    }
    loss = model.optimal_set_marginal_loss((sample,), sample_weights=(1.0,))
    assert torch.isfinite(loss)
    with pytest.raises(ContractError):
        PolicyPrefixSample(**{**sample.__dict__, "history_statuses": ("CONTINUE",)}).validate()
