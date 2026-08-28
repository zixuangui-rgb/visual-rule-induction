"""Scientific-contract tests for the J0.5 visual-to-oracle bridge.

These tests deliberately use tiny fake observers.  They test the information
boundary and closed-loop bookkeeping without importing or running V-JEPA.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import switchdoor_bridge.bridge as bridge_module  # noqa: E402
from switchdoor_bridge.adapters import (  # noqa: E402
    RenderedObservation,
    VisualStateError,
    prediction_to_oracle_state,
    true_seven_fields,
)
from switchdoor_bridge.bridge import (  # noqa: E402
    PerceptionSession,
    run_visual_full_rule,
    run_visual_state_only,
)
from switchdoor_oracle.model import (  # noqa: E402
    RULES,
    Action,
    WorldSpec,
    WorldState,
    initial_state,
    state_to_dict,
    step,
)
from switchdoor_oracle.planner import shortest_plan  # noqa: E402
from switchdoor_oracle.scenarios import make_scenarios  # noqa: E402


SEED = 2026072901


def _prediction(
    spec: WorldSpec,
    state: WorldState,
    **overrides: Any,
) -> dict[str, Any]:
    value: dict[str, Any] = dict(true_seven_fields(spec, state))
    value.update(overrides)
    return value


def _encoded_render(
    spec: WorldSpec,
    state: WorldState,
    *,
    renderer: str = "salient",
    resolution: int = 896,
) -> RenderedObservation:
    del spec, renderer, resolution
    return RenderedObservation(
        png=json.dumps(state_to_dict(state), sort_keys=True).encode("utf-8"),
        raw_rgb=b"",
    )


class EncodedIdentityObserver:
    """Perfect test observer that decodes only the fake rendered bytes."""

    def __init__(self, spec: WorldSpec, seed: int = SEED):
        self.spec = spec
        self.seed = seed
        self.calls = 0

    def predict(self, image: bytes) -> dict[int, dict[str, int]]:
        self.calls += 1
        payload = json.loads(image.decode("utf-8"))
        agent = tuple(payload["agent"])
        state = WorldState(
            agent=agent,
            red_door_open=bool(payload["red_door_open"]),
            blue_door_open=bool(payload["blue_door_open"]),
            terminated=bool(payload["terminated"]),
        )
        return {self.seed: _prediction(self.spec, state)}


class TerminalBlindObserver(EncodedIdentityObserver):
    """Identity everywhere except that it misses the final goal location."""

    def predict(self, image: bytes) -> dict[int, dict[str, int]]:
        result = super().predict(image)
        payload = json.loads(image.decode("utf-8"))
        if bool(payload["terminated"]):
            result[self.seed]["agent_position"] = (
                self.spec.agent_start[0] * self.spec.grid_size
                + self.spec.agent_start[1]
            )
        return result


class ScriptedObserver:
    def __init__(
        self,
        predictions: list[dict[str, Any]],
        seed: int = SEED,
    ):
        self.predictions = predictions
        self.seed = seed
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def predict(self, *args: Any, **kwargs: Any) -> dict[int, dict[str, Any]]:
        self.calls.append((args, kwargs))
        index = len(self.calls) - 1
        return {self.seed: dict(self.predictions[index])}


def _adjacent_goal_spec() -> WorldSpec:
    grid_size = 7
    walls = {
        (row, col)
        for row in range(grid_size)
        for col in range(grid_size)
        if row in {0, grid_size - 1} or col in {0, grid_size - 1}
    }
    spec = WorldSpec(
        grid_size=grid_size,
        walls=frozenset(walls),
        red_switch=(2, 2),
        blue_switch=(2, 4),
        red_door=(3, 2),
        blue_door=(3, 4),
        goal=(5, 3),
        agent_start=(4, 3),
    )
    spec.validate()
    return spec


def test_one_observer_call_per_step_and_pixels_only_information_boundary() -> None:
    spec = make_scenarios()["canonical"].spec
    prediction = _prediction(spec, initial_state(spec))
    observer = ScriptedObserver([prediction, prediction])
    session = PerceptionSession(spec, RULES[0], observer, SEED)

    def sentinel_render(
        spec_arg: WorldSpec,
        state_arg: WorldState,
        **kwargs: Any,
    ) -> RenderedObservation:
        del spec_arg, state_arg, kwargs
        return RenderedObservation(png=b"pixels-only", raw_rgb=b"not-forwarded")

    with patch.object(
        bridge_module,
        "render_true_observation",
        sentinel_render,
    ):
        first = session.observe()
        assert session.observe() is first
        assert session.state == first.oracle_state
        assert observer.calls == [((b"pixels-only",), {})]

        session.act(Action.INTERACT)
        assert session.observe() is session.observe()
        assert observer.calls == [
            ((b"pixels-only",), {}),
            ((b"pixels-only",), {}),
        ]


def test_static_probe_predictions_are_ignored_by_dynamic_adapter() -> None:
    spec = make_scenarios()["canonical"].spec
    state = initial_state(spec)
    predictions = _prediction(
        spec,
        state,
        red_switch_position="ground-truth-looking-but-invalid",
        blue_switch_position=-999,
        red_door_position={"row": 3, "col": 2},
        blue_door_position=None,
    )

    adapted = prediction_to_oracle_state(
        spec,
        predictions,
        public_terminated=False,
    )
    assert adapted == state


def test_invalid_visual_state_is_recorded_not_repaired_or_dropped() -> None:
    spec = make_scenarios()["canonical"].spec
    invalid = _prediction(
        spec,
        initial_state(spec),
        agent_position=0,
    )
    observer = ScriptedObserver([invalid])
    session = PerceptionSession(spec, RULES[0], observer, SEED)

    record = session.observe()
    assert not record.valid
    assert record.invalid_reason == "invalid_visual_state"
    assert record.predicted["agent_position"] == 0
    assert record.oracle_state is None
    with pytest.raises(VisualStateError):
        _ = session.state

    result = run_visual_full_rule(
        session,
        RULES[0],
        root_id="root-invalid",
        max_actions=64,
    )
    assert not result.task_success
    assert result.failure_reason == "invalid_visual_state"
    assert result.observer_calls == 1
    assert result.total_actions == 0


def test_true_environment_scores_success_even_if_terminal_probe_is_wrong() -> None:
    spec = make_scenarios()["canonical"].spec
    observer = TerminalBlindObserver(spec)
    session = PerceptionSession(spec, RULES[0], observer, SEED)

    with patch.object(
        bridge_module,
        "render_true_observation",
        _encoded_render,
    ):
        result = run_visual_full_rule(
            session,
            RULES[0],
            root_id="root-terminal-score",
            max_actions=64,
        )

    assert result.task_success
    assert result.failure_reason is None
    assert result.terminal_observation is not None
    assert not result.terminal_observation.valid
    assert result.terminal_observation.invalid_reason == "missed_visual_terminal"


def test_visual_full_rule_does_not_add_a_rule_consistency_failure_gate() -> None:
    """Known-rule control should replan from valid visual states, not infer."""

    spec = make_scenarios()["canonical"].spec
    rule = RULES[0]
    start = initial_state(spec)
    plan = shortest_plan(spec, start, rule)
    assert plan
    after = step(spec, start, plan[0], rule)
    altered = _prediction(spec, after)
    if after.agent == spec.red_door:
        altered["blue_door_state"] = int(not after.blue_door_open)
    else:
        altered["red_door_state"] = int(not after.red_door_open)
    observer = ScriptedObserver(
        [_prediction(spec, start), altered],
    )
    session = PerceptionSession(spec, rule, observer, SEED)

    result = run_visual_full_rule(
        session,
        rule,
        root_id="root-known-rule",
        max_actions=1,
    )

    # With one permitted action, a non-terminal run should stop only at the
    # action budget.  "inconsistent_observation" would mean the known-rule
    # control silently performed an extra candidate-rule check.
    assert result.failure_reason == "max_actions_exceeded"
    assert result.total_actions == 1


def test_visual_state_only_updates_candidates_and_succeeds_with_identity() -> None:
    spec = make_scenarios()["canonical"].spec

    with patch.object(
        bridge_module,
        "render_true_observation",
        _encoded_render,
    ):
        for rule in RULES:
            observer = EncodedIdentityObserver(spec)
            result = run_visual_state_only(
                PerceptionSession(spec, rule, observer, SEED),
                rule,
                root_id=f"root-{rule.rule_id}",
                search_horizon=5,
                max_actions=64,
            )
            assert result.task_success
            assert result.rule_exact
            assert result.joint_success
            assert result.inferred_rule_id == rule.rule_id
            assert result.observer_calls == result.total_actions + 1
            identify_events = [
                event for event in result.trace if event.phase == "identify"
            ]
            assert identify_events
            for event in identify_events:
                assert set(event.candidates_after) <= set(
                    event.candidates_before
                )
                assert event.candidates_after


def test_terminal_before_identification_has_explicit_failure_reason() -> None:
    """A public WIN is task success, but it is not hidden-rule success."""

    spec = _adjacent_goal_spec()
    predicted_nonterminal = WorldState(agent=(1, 1))
    observer = ScriptedObserver(
        [
            _prediction(spec, predicted_nonterminal),
            _prediction(spec, predicted_nonterminal),
        ]
    )
    session = PerceptionSession(spec, RULES[0], observer, SEED)

    result = run_visual_state_only(
        session,
        RULES[0],
        root_id="root-terminal-before-id",
        search_horizon=5,
        max_actions=64,
    )

    assert result.task_success
    assert not result.rule_exact
    assert not result.joint_success
    assert result.inferred_rule_id is None
    assert result.failure_reason == "goal_reached_before_rule_identification"
