from __future__ import annotations

import time

import pytest

from switchdoor_stage7p.planner import ModelOutputError, NodeValue, SharedNodeCache, plan_action


def test_shared_physical_cache_memoizes_model_failure_for_fair_comparison() -> None:
    calls = 0

    def unstable_provider(sequence: tuple[int, ...]) -> NodeValue:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ModelOutputError("malformed frozen output")
        return NodeValue(sequence, (0.0,) * 4)

    cache = SharedNodeCache(unstable_provider)
    with pytest.raises(ModelOutputError, match="malformed"):
        cache.get((0,))
    with pytest.raises(ModelOutputError, match="malformed"):
        cache.get((0,))
    assert calls == 1
    assert cache.physical_misses == 1


def test_head_disagreement_penalty_can_reverse_mean4_choice() -> None:
    def provider(sequence: tuple[int, ...]) -> NodeValue:
        if len(sequence) > 1:
            costs = (100.0,) * 4
        elif sequence[0] == 0:
            costs = (-10.0, 10.0, -10.0, 10.0)
        elif sequence[0] == 1:
            costs = (1.0,) * 4
        else:
            costs = (20.0,) * 4
        return NodeValue(sequence, costs)

    assert plan_action("exhaustive_h3_mean4", provider).selected_action == 0
    assert plan_action("risk_h3", provider).selected_action == 1


def test_leave_one_head_out_cross_evaluation_can_reverse_mean4_choice() -> None:
    def provider(sequence: tuple[int, ...]) -> NodeValue:
        if sequence[0] == 0 and len(sequence) == 2 and sequence[1] < 4:
            costs = [10.0] * 4
            costs[sequence[1]] = -100.0
            return NodeValue(sequence, tuple(costs))  # type: ignore[arg-type]
        if sequence[0] == 0 and len(sequence) == 1:
            return NodeValue(sequence, (3.0,) * 4)
        if sequence[0] == 1 and len(sequence) == 1:
            return NodeValue(sequence, (0.0,) * 4)
        return NodeValue(sequence, (100.0,) * 4)

    assert plan_action("exhaustive_h3_mean4", provider).selected_action == 0
    assert plan_action("cross_eval_h3", provider).selected_action == 1


def test_beam_and_best_first_have_distinct_registered_deep_query_patterns() -> None:
    traces: dict[str, list[tuple[int, ...]]] = {}
    for method_id in ("beam_h6_b160", "best_first_h12_b160"):
        observed: list[tuple[int, ...]] = []

        def provider(
            sequence: tuple[int, ...], sink: list[tuple[int, ...]] = observed
        ) -> NodeValue:
            sink.append(sequence)
            value = -10.0 * len(sequence) + float(sum(sequence)) * 0.001
            return NodeValue(sequence, (value,) * 4)

        plan_action(method_id, provider)
        traces[method_id] = observed
    assert traces["beam_h6_b160"] != traces["best_first_h12_b160"]
    assert max(map(len, traces["beam_h6_b160"])) <= 6
    assert max(map(len, traces["best_first_h12_b160"])) > 6


@pytest.mark.parametrize(
    "method_id", ["uct_h12_b160", "random_shooting_h5_b160", "categorical_cem_h5_b160"]
)
def test_stochastic_search_is_seed_reproducible_and_prefix_closed(method_id: str) -> None:
    def run(seed: int) -> list[tuple[int, ...]]:
        observed: list[tuple[int, ...]] = []

        def provider(sequence: tuple[int, ...]) -> NodeValue:
            observed.append(sequence)
            value = float(sum(sequence)) - 0.1 * len(sequence)
            return NodeValue(sequence, (value, value + 0.01, value + 0.02, value + 0.03))

        plan_action(method_id, provider, seed=seed)
        return observed

    first = run(11)
    assert first == run(11)
    assert first != run(12)
    observed = set(first)
    assert all(
        sequence[:depth] in observed for sequence in first for depth in range(1, len(sequence))
    )


def test_uct_saturated_deep_tree_returns_without_no_progress_loop() -> None:
    def provider(sequence: tuple[int, ...]) -> NodeValue:
        value = -100.0 * len(sequence)
        return NodeValue(sequence, (value,) * 4)

    started = time.monotonic()
    result = plan_action("uct_h12_b160", provider, seed=99)
    assert result.logical_node_count == 160
    assert time.monotonic() - started < 2.0


def test_infrastructure_runtime_error_is_not_relabelled_as_model_output_failure() -> None:
    def provider(_sequence: tuple[int, ...]) -> NodeValue:
        raise RuntimeError("simulated infrastructure interruption")

    with pytest.raises(RuntimeError, match="infrastructure"):
        plan_action("legacy_d2_mean4", provider)
