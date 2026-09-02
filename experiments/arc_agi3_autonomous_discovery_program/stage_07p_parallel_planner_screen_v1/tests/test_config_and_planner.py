from __future__ import annotations

from itertools import chain, product

import pytest

from switchdoor_stage7p.config import load_config, method_specs
from switchdoor_stage7p.contracts import ContractError
from switchdoor_stage7p.planner import (
    BudgetedEvaluator,
    ModelOutputError,
    NodeBudgetExceeded,
    NodeValue,
    SharedNodeCache,
    plan_action,
)


def provider(sequence: tuple[int, ...]) -> NodeValue:
    value = float(sequence[0]) + 0.01 * sum(sequence[1:])
    return NodeValue(sequence, (value, value + 0.1, value + 0.2, value + 0.3))


def test_config_freezes_small_three_stage_funnel() -> None:
    config = load_config()
    assert config["population"]["selection"]["snapshot_count"] == 2_048
    assert config["live_selection"]["episode_rows"] == 896
    assert config["confirmation"]["episode_rows"] == 1_728
    assert len(method_specs()) == 9
    assert max(row["max_nodes"] for row in method_specs().values()) == 160
    assert config["statistics"]["independent_unit"] == "canonical_l2_l3_composite_root"
    assert "score" in config["upstream"]["forbidden_stage7b_artifacts"]


@pytest.mark.parametrize(
    ("method_id", "expected_nodes"),
    [
        ("legacy_d2_mean4", 30),
        ("exhaustive_h3_mean4", 155),
        ("risk_h3", 155),
        ("cross_eval_h3", 155),
        ("beam_h6_b160", 150),
        ("best_first_h12_b160", 160),
        ("uct_h12_b160", 160),
        ("random_shooting_h5_b160", 160),
        ("categorical_cem_h5_b160", 160),
    ],
)
def test_all_registered_methods_respect_budget_and_rank_all_actions(
    method_id: str, expected_nodes: int
) -> None:
    first = plan_action(method_id, provider, seed=41)
    second = plan_action(method_id, provider, seed=41)
    assert first == second
    assert first.selected_action == 0
    assert sorted(first.ranked_actions) == list(range(5))
    assert first.logical_node_count == expected_nodes
    assert first.logical_node_count <= method_specs()[method_id]["max_nodes"]


def test_shared_physical_cache_never_grants_free_logical_budget() -> None:
    calls = 0

    def counted(sequence: tuple[int, ...]) -> NodeValue:
        nonlocal calls
        calls += 1
        return provider(sequence)

    cache = SharedNodeCache(counted)
    first = BudgetedEvaluator(cache, 2)
    second = BudgetedEvaluator(cache, 2)
    assert first.evaluate((0,)) == second.evaluate((0,))
    assert calls == 1
    assert first.logical_node_count == second.logical_node_count == 1
    first.evaluate((0,))
    assert first.logical_node_count == 1
    assert not hasattr(cache, "values")


def test_budget_rejects_node_161_before_provider_access() -> None:
    calls = 0

    def counted(sequence: tuple[int, ...]) -> NodeValue:
        nonlocal calls
        calls += 1
        return provider(sequence)

    evaluator = BudgetedEvaluator(SharedNodeCache(counted), 160)
    sequences = chain.from_iterable(product(range(5), repeat=depth) for depth in range(1, 5))
    for sequence in list(sequences)[:160]:
        evaluator.evaluate(tuple(sequence))
    assert calls == 160
    with pytest.raises(NodeBudgetExceeded):
        evaluator.evaluate((4, 4, 4, 4))
    assert calls == 160


def test_model_output_failure_uses_action_zero_and_stays_serializable() -> None:
    def broken(_sequence: tuple[int, ...]) -> NodeValue:
        raise ModelOutputError("non-finite output")

    result = plan_action("legacy_d2_mean4", broken)
    receipt = result.to_receipt()
    assert result.selected_action == 0
    assert result.model_output_failure
    assert receipt["first_action_scores"] == [None] * 5
    assert receipt["fallback_action_used"]


def test_unregistered_method_is_a_contract_error() -> None:
    with pytest.raises(ContractError):
        plan_action("latest_best_planner", provider)
