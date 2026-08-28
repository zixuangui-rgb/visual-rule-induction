from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from switchdoor_stage4.planner import BoundLatentSuccessor, choose_first_action, freeze_module


class SpyPredictor(nn.Module):
    def __init__(self, winner_by_rule: dict[int, int]) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.0))
        self.winner_by_rule = winner_by_rule
        self.seen_actions: list[int] = []

    def predict_next(self, current, actions, rules, residual_scale):
        self.seen_actions.extend(int(item) for item in actions.tolist())
        result = torch.zeros_like(current)
        for index, (action, rule) in enumerate(zip(actions.tolist(), rules.tolist(), strict=True)):
            result[index, 0, 0] = float(action == self.winner_by_rule[int(rule)])
        return result


class FirstScalarValue(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.0))

    def forward(self, latent):
        return latent[:, 0, 0]


def test_planner_requires_all_five_predictor_calls_and_rule_is_mediated() -> None:
    predictor = SpyPredictor({0: 4, 1: 2, 2: 0})
    value = FirstScalarValue()
    freeze_module(predictor)
    freeze_module(value)
    current = torch.zeros(1, 49, 768)
    same = choose_first_action(BoundLatentSuccessor(predictor, current, 0, residual_scale=1), value)
    cross = choose_first_action(BoundLatentSuccessor(predictor, current, 1, residual_scale=1), value)
    assert same.chosen_action_index == 4
    assert cross.chosen_action_index == 2
    assert predictor.seen_actions == list(range(5)) * 2
    assert len(same.predictor_receipts) == 5


def test_planner_module_has_no_exact_environment_import() -> None:
    source = Path(__file__).parents[1] / "src" / "switchdoor_stage4" / "planner.py"
    text = source.read_text(encoding="utf-8")
    assert "switchdoor_three_level" not in text
    assert "WorldState" not in text
