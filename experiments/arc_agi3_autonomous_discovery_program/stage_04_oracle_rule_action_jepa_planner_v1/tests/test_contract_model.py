from __future__ import annotations

import copy

import pytest
import torch

from switchdoor_stage4.config import load_config
from switchdoor_stage4.contracts import ContractError, TypedRule
from switchdoor_stage4.model import (
    RuleConditionedActionPredictor,
    StateValue,
    parameter_count,
)


def test_typed_rule_is_closed_and_query_independent() -> None:
    same = TypedRule.from_dict(
        {"switch_mapping": "same_color", "door_response": "open_only"}
    )
    assert same.model_id("oracle_rule_jepa") == 0
    assert same.model_id("rule_blind_jepa") == 2
    with pytest.raises(ContractError):
        TypedRule.from_dict(
            {
                "switch_mapping": "same_color",
                "door_response": "open_only",
                "gold_effect": "open_red",
            }
        )


def test_predictor_shape_zero_init_and_arm_capacity_parity() -> None:
    config = load_config()["predictor"]
    torch.manual_seed(7)
    full = RuleConditionedActionPredictor(config)
    state = copy.deepcopy(full.state_dict())
    blind = RuleConditionedActionPredictor(config)
    blind.load_state_dict(state, strict=True)
    assert parameter_count(full) == parameter_count(blind)
    latent = torch.randn(2, 49, 768)
    actions = torch.tensor([0, 4])
    rules = torch.tensor([0, 1])
    assert torch.equal(full(latent, actions, rules), torch.zeros_like(latent))
    assert torch.equal(full.predict_next(latent, actions, rules, 0.5), latent)
    with pytest.raises(TypeError):
        full(latent, actions, rules, gold_effect=torch.tensor([1, 0]))


def test_only_predictor_updates_in_a_predictor_step() -> None:
    config = load_config()["predictor"]
    predictor = RuleConditionedActionPredictor(config)
    value = StateValue(config)
    before_value = copy.deepcopy(value.state_dict())
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=1e-3)
    latent = torch.randn(2, 49, 768)
    loss = predictor(latent, torch.tensor([0, 1]), torch.tensor([0, 1])).sum()
    loss.backward()
    optimizer.step()
    assert all(torch.equal(before_value[key], value.state_dict()[key]) for key in before_value)
