"""Public-state planning and two-hypothesis diagnostic assessment."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from switchdoor_ab.contracts import ContractError, Event, TypedRule
from switchdoor_ab.experiment_b import (
    Consequence,
    Predictor,
    PredictorInput,
    predictor_input_from_parsed_frame,
)
from switchdoor_ab.parser import ParsedFrame
from switchdoor_ab.planning import choose_action
from switchdoor_three_level.model import (
    ACTIONS,
    Action,
    Color,
    Rule,
    SwitchMapping,
    WorldState,
    step,
)


class PredictorRuntimeError(RuntimeError):
    """A predictor call failed as infrastructure rather than a semantic output."""


@dataclass(frozen=True, slots=True)
class PredictorRequest:
    call_site: str
    serialized_input: dict[str, Any]
    outcome: str
    prediction: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_site": self.call_site,
            "serialized_input": self.serialized_input,
            "outcome": self.outcome,
            "prediction": self.prediction,
        }


@dataclass(frozen=True, slots=True)
class PlanResult:
    plan: tuple[Action, ...] | None
    requests: tuple[PredictorRequest, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class ProbeAssessment:
    informative: bool
    requests: tuple[PredictorRequest, PredictorRequest]
    reason: str


def _serialize(inputs: PredictorInput) -> dict[str, Any]:
    return {
        "switch_color": inputs.switch_color.value,
        "red_door_open": inputs.red_door_open,
        "blue_door_open": inputs.blue_door_open,
        "action": inputs.action.value,
        "typed_rule": inputs.typed_rule.value,
    }


def _query(
    frame: ParsedFrame,
    action: Action,
    rule: TypedRule,
    predictor: Predictor,
    *,
    call_site: str,
) -> tuple[Consequence | None, PredictorRequest]:
    inputs = predictor_input_from_parsed_frame(frame, action=action, typed_rule=rule)
    serialized = _serialize(inputs)
    try:
        prediction = predictor.predict(inputs)
    except Exception as error:
        raise PredictorRuntimeError(
            f"predictor call failed at {call_site}: {type(error).__name__}"
        ) from error
    if not isinstance(prediction, Consequence):
        return None, PredictorRequest(call_site, serialized, "INVALID_OUTPUT", None)
    return prediction, PredictorRequest(call_site, serialized, "OK", prediction.value)


def assess_red_probe(frame: ParsedFrame, predictor: Predictor) -> ProbeAssessment:
    """Ask both frozen hypotheses at one identical public state; never update belief."""

    if frame.layout.spec.switch_at(frame.state.agent) is None:
        raise ContractError("diagnostic assessment requires the agent to stand on a switch")
    values: list[Consequence | None] = []
    requests: list[PredictorRequest] = []
    for rule in (TypedRule.SAME_COLOR, TypedRule.CROSS_COLOR):
        prediction, request = _query(
            frame,
            Action.INTERACT,
            rule,
            predictor,
            call_site="diagnostic_probe",
        )
        values.append(prediction)
        requests.append(request)
    if any(value is None for value in values):
        return ProbeAssessment(False, (requests[0], requests[1]), "INVALID_PREDICTION")
    return ProbeAssessment(
        informative=values[0] is not values[1],
        requests=(requests[0], requests[1]),
        reason="PREDICTED_EFFECTS_DIFFER"
        if values[0] is not values[1]
        else "NO_PREDICTED_DIFFERENCE",
    )


def _apply_effect(state: WorldState, effect: Consequence) -> WorldState:
    if effect is Consequence.OPEN_RED:
        return state.with_door_open(Color.RED)
    if effect is Consequence.OPEN_BLUE:
        return state.with_door_open(Color.BLUE)
    return state


def predictor_backed_plan(
    frame: ParsedFrame,
    rule: TypedRule,
    predictor: Predictor,
) -> PlanResult:
    """BFS over public movement and frozen predicted INTERACT consequences."""

    if rule not in {TypedRule.SAME_COLOR, TypedRule.CROSS_COLOR}:
        raise ContractError("predictor-backed planning requires one known typed rule")
    spec = frame.layout.spec
    queue: deque[tuple[WorldState, tuple[Action, ...]]] = deque([(frame.state, ())])
    seen = {frame.state}
    requests: list[PredictorRequest] = []
    arbitrary_rule = Rule(SwitchMapping.SAME_COLOR)
    while queue:
        state, path = queue.popleft()
        if state.terminated:
            return PlanResult(path, tuple(requests), "PLAN_FOUND")
        imagined_frame = ParsedFrame(frame.layout, state)
        for action in ACTIONS:
            if action is Action.INTERACT:
                effect, request = _query(
                    imagined_frame,
                    action,
                    rule,
                    predictor,
                    call_site="execution_bfs",
                )
                requests.append(request)
                if effect is None:
                    return PlanResult(None, tuple(requests), "INVALID_PREDICTOR_OUTPUT")
                candidate = _apply_effect(state, effect)
            else:
                candidate = step(spec, state, action, arbitrary_rule)
            if candidate == state or candidate in seen:
                continue
            seen.add(candidate)
            queue.append((candidate, path + (action,)))
    return PlanResult(None, tuple(requests), "NO_PLAN")


def public_fallback_action(
    frame: ParsedFrame,
    level_events: Sequence[Event],
) -> Action:
    """Registered rule-free red-then-blue controller for semantic model failures."""

    return choose_action(
        frame.layout.spec,
        frame.state,
        TypedRule.UNKNOWN,
        level_events,
    )


__all__ = [
    "PlanResult",
    "PredictorRequest",
    "PredictorRuntimeError",
    "ProbeAssessment",
    "assess_red_probe",
    "predictor_backed_plan",
    "public_fallback_action",
]
