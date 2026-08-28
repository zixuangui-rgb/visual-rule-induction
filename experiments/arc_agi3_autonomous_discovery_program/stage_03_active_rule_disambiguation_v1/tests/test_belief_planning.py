from __future__ import annotations

from dataclasses import dataclass

import pytest
from switchdoor_ab.contracts import DoorEffect, Event, TypedRule
from switchdoor_ab.environment import SpecEpisodeEnv
from switchdoor_ab.experiment_b import ExactNextControl
from switchdoor_ab.parser import PublicRGBParser
from switchdoor_ab.planning import movement_plan
from switchdoor_three_level.model import SwitchMapping

from switchdoor_stage3.belief import KNOWN_RULES, HypothesisBelief
from switchdoor_stage3.planning import (
    PredictorRuntimeError,
    assess_red_probe,
    predictor_backed_plan,
)
from switchdoor_stage3.topology import build_stage3_registry, materialize_stage3_root


def _informative(rule: TypedRule) -> Event:
    return Event(
        event_id=f"event-{rule.value}",
        action="INTERACT",
        agent_on_switch="red",
        observed_door_change=(
            DoorEffect.OPEN_RED if rule is TypedRule.SAME_COLOR else DoorEffect.OPEN_BLUE
        ),
        status="CONTINUE",
        movement_changed=False,
    )


def test_set_belief_only_changes_from_real_event() -> None:
    active = HypothesisBelief.active()
    assert active.candidates == KNOWN_RULES
    assert active.singleton is None
    assert active.update_from_real_event(_informative(TypedRule.CROSS_COLOR))
    assert active.singleton is TypedRule.CROSS_COLOR
    assert active.real_updates == 1

    reactive = HypothesisBelief.reactive(TypedRule.SAME_COLOR)
    assert reactive.planning_rule is TypedRule.SAME_COLOR
    reactive.update_from_real_event(_informative(TypedRule.CROSS_COLOR))
    assert reactive.planning_rule is TypedRule.CROSS_COLOR


def test_exact_predictor_marks_diagnostic_probe_informative() -> None:
    root = materialize_stage3_root(build_stage3_registry()[0])
    env = SpecEpisodeEnv(tuple(level.spec for level in root.levels))
    parser = PublicRGBParser.registered()
    observation = env.reset(SwitchMapping.SAME_COLOR)
    frame = parser.parse_initial(observation.rgb_frame)
    route = movement_plan(frame.layout.spec, frame.state, frame.layout.spec.red_switch)
    assert route
    for action in route:
        result = env.step(action)
        observation = result.observation
        frame = parser.parse(observation.rgb_frame, frame.layout)
    assessment = assess_red_probe(frame, ExactNextControl())
    assert assessment.informative
    assert [request.prediction for request in assessment.requests] == ["OPEN_RED", "OPEN_BLUE"]


@dataclass
class InvalidPredictor:
    def predict(self, _inputs: object) -> object:
        return object()


@dataclass
class ExplodingPredictor:
    def predict(self, _inputs: object) -> object:
        raise RuntimeError("boom")


def test_invalid_probe_is_retained_but_runtime_failure_is_infrastructure() -> None:
    root = materialize_stage3_root(build_stage3_registry()[0])
    env = SpecEpisodeEnv(tuple(level.spec for level in root.levels))
    parser = PublicRGBParser.registered()
    observation = env.reset(SwitchMapping.CROSS_COLOR)
    frame = parser.parse_initial(observation.rgb_frame)
    route = movement_plan(frame.layout.spec, frame.state, frame.layout.spec.red_switch)
    assert route
    for action in route:
        result = env.step(action)
        observation = result.observation
        frame = parser.parse(observation.rgb_frame, frame.layout)
    assessment = assess_red_probe(frame, InvalidPredictor())  # type: ignore[arg-type]
    assert not assessment.informative
    assert all(request.outcome == "INVALID_OUTPUT" for request in assessment.requests)
    with pytest.raises(PredictorRuntimeError):
        assess_red_probe(frame, ExplodingPredictor())  # type: ignore[arg-type]


def test_predictor_backed_plan_uses_public_frame_and_known_rule() -> None:
    root = materialize_stage3_root(build_stage3_registry()[0])
    env = SpecEpisodeEnv(tuple(level.spec for level in root.levels))
    parser = PublicRGBParser.registered()
    observation = env.reset(SwitchMapping.SAME_COLOR)
    frame = parser.parse_initial(observation.rgb_frame)
    route = movement_plan(frame.layout.spec, frame.state, frame.layout.spec.goal)
    assert route
    for action in route:
        result = env.step(action)
        observation = result.observation
    execution_observation = env.advance_level()
    execution_frame = parser.parse_initial(execution_observation.rgb_frame)
    plan = predictor_backed_plan(execution_frame, TypedRule.SAME_COLOR, ExactNextControl())
    assert plan.plan
    assert plan.requests
