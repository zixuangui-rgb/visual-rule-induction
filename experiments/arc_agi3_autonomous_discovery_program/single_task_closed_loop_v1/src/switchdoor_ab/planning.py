"""Fixed public-state planning used in both experiments."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from switchdoor_three_level.model import (
    ACTIONS,
    MOVE_DELTAS,
    Action,
    Color,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    step,
)

from .contracts import ContractError, Event, TypedRule


def _rule(value: TypedRule) -> Rule:
    if value is TypedRule.UNKNOWN:
        raise ContractError("UNKNOWN cannot be compiled as an exact rule")
    mapping = (
        SwitchMapping.SAME_COLOR if value is TypedRule.SAME_COLOR else SwitchMapping.CROSS_COLOR
    )
    return Rule(mapping)


def shortest_plan_from_state(
    spec: WorldSpec,
    state: WorldState,
    mapping: TypedRule,
) -> tuple[Action, ...] | None:
    """Exact BFS from a publicly parsed state under one typed rule."""

    compiled = _rule(mapping)
    queue: deque[tuple[WorldState, tuple[Action, ...]]] = deque([(state, ())])
    seen = {state}
    while queue:
        current, path = queue.popleft()
        if current.terminated:
            return path
        for action in ACTIONS:
            candidate = step(spec, current, action, compiled)
            if candidate == current or candidate in seen:
                continue
            seen.add(candidate)
            queue.append((candidate, path + (action,)))
    return None


def movement_plan(
    spec: WorldSpec,
    state: WorldState,
    target: tuple[int, int],
) -> tuple[Action, ...] | None:
    """Plan with currently visible geometry only; no hidden-rule assumption."""

    if state.agent == target:
        return ()
    queue: deque[tuple[WorldState, tuple[Action, ...]]] = deque([(state, ())])
    seen = {state.agent}
    arbitrary_rule = Rule(SwitchMapping.SAME_COLOR)

    def public_geometry_step(current: WorldState, action: Action) -> WorldState:
        return step(spec, current, action, arbitrary_rule)

    while queue:
        current, path = queue.popleft()
        for action in MOVE_DELTAS:
            candidate = public_geometry_step(current, action)
            if candidate.agent == current.agent or candidate.agent in seen:
                continue
            if candidate.agent == target:
                return path + (action,)
            seen.add(candidate.agent)
            queue.append((candidate, path + (action,)))
    return None


def choose_action(
    spec: WorldSpec,
    state: WorldState,
    belief: TypedRule,
    events: Iterable[Event],
    *,
    required_first_switch: Color | None = None,
) -> Action:
    """Choose one action with a registered deterministic UNKNOWN fallback."""

    if state.terminated:
        raise ContractError("planner cannot act in a terminal state")
    if required_first_switch is not None and not isinstance(required_first_switch, Color):
        raise ContractError("required_first_switch must be a registered Color or null")
    observed_events = tuple(events)
    if required_first_switch is not None and not any(
        event.informative and event.agent_on_switch == required_first_switch.value
        for event in observed_events
    ):
        target = spec.red_switch if required_first_switch is Color.RED else spec.blue_switch
        route = movement_plan(spec, state, target)
        if route is None:
            raise ContractError(
                f"registered discovery policy cannot reach {required_first_switch.value} switch"
            )
        return Action.INTERACT if not route else route[0]
    if belief is not TypedRule.UNKNOWN:
        plan = shortest_plan_from_state(spec, state, belief)
        if not plan:
            raise ContractError("known-rule planner found no successful action")
        return plan[0]

    # UNKNOWN does not silently default to a rule.  First exploit any route that
    # is already visibly open; otherwise probe red then blue with real feedback.
    direct = movement_plan(spec, state, spec.goal)
    if direct is not None:
        if not direct:
            raise ContractError("terminal state and goal position disagree")
        return direct[0]

    attempted = {
        event.agent_on_switch
        for event in observed_events
        if event.action == Action.INTERACT.value and event.agent_on_switch is not None
    }
    for color, target in (("red", spec.red_switch), ("blue", spec.blue_switch)):
        if color in attempted:
            continue
        route = movement_plan(spec, state, target)
        if route is None:
            raise ContractError(f"UNKNOWN policy cannot reach the {color} switch")
        return Action.INTERACT if not route else route[0]
    raise ContractError("UNKNOWN policy exhausted both probes without a visible route")
