from __future__ import annotations

from switchdoor_stage7p.online import (
    AspirationHistoryState,
    OnlineErrorGateState,
    RealActionObservation,
    decide_aspiration_history,
    decide_online_error_gate,
)
from switchdoor_stage7p.planner import NodeValue


def provider(sequence: tuple[int, ...]) -> NodeValue:
    value = float(sequence[0])
    return NodeValue(sequence, (value, value, value, value))


def test_online_gate_first_decision_is_h1_and_only_real_feedback_opens_h3() -> None:
    state = OnlineErrorGateState()
    assert decide_online_error_gate(provider, state).logical_node_count == 5
    state.observe_real_transition(0.1)
    assert decide_online_error_gate(provider, state).logical_node_count == 5
    state.observe_real_transition(1.0)
    assert decide_online_error_gate(provider, state).logical_node_count == 155


def test_aspiration_history_masks_only_proven_real_self_loop() -> None:
    current = "a" * 64
    state = AspirationHistoryState()
    assert (
        decide_aspiration_history(
            provider, state, current_observation_sha256=current
        ).selected_action
        == 0
    )
    state.observe_real_transition(RealActionObservation(current, 0, current, 3.0))
    guarded = decide_aspiration_history(provider, state, current_observation_sha256=current)
    assert guarded.selected_action == 1
    assert guarded.logical_node_count == 155
