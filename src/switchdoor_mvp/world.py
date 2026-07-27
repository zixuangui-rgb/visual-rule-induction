"""Deterministic Switch-Door reference executor and exhaustive rule oracle."""

from __future__ import annotations

from typing import Iterable, Sequence

from .contracts import (
    ACTION_DELTA,
    ALL_RULES,
    Action,
    Color,
    DoorResponse,
    Position,
    RuleConfig,
    WorldSpec,
    WorldState,
)


def initial_state(spec: WorldSpec) -> WorldState:
    return WorldState(agent=spec.agent_start)


def _movement_target(state: WorldState, action: Action) -> Position | None:
    delta = ACTION_DELTA[action]
    row = state.agent.row + delta[0]
    col = state.agent.col + delta[1]
    if not 0 <= row < 7 or not 0 <= col < 7:
        return None
    return Position(row=row, col=col)


def step(
    spec: WorldSpec,
    state: WorldState,
    action: Action,
    rule: RuleConfig,
) -> WorldState:
    """Apply exactly one deterministic action.

    `INTERACT` affects only a switch under the agent. Closed doors, walls, and
    the boundary block movement. Actions after termination are exact no-ops.
    """

    if state.terminated:
        return state

    if action in ACTION_DELTA:
        target = _movement_target(state, action)
        if target is None or target in spec.walls:
            return state
        door_color = spec.door_at(target)
        if door_color is not None and not state.door_open(door_color):
            return state
        return WorldState(
            agent=target,
            red_door_open=state.red_door_open,
            blue_door_open=state.blue_door_open,
            terminated=target == spec.goal,
        )

    if action is not Action.INTERACT:
        raise ValueError(f"unsupported action: {action!r}")
    switch_color = spec.switch_at(state.agent)
    if switch_color is None:
        return state
    target_color = rule.target_door(switch_color)
    current = state.door_open(target_color)
    next_open = (
        True
        if rule.door_response is DoorResponse.OPEN_ONLY
        else not current
    )
    return state.with_door(target_color, next_open)


def execute(
    spec: WorldSpec,
    actions: Iterable[Action],
    rule: RuleConfig,
    *,
    start: WorldState | None = None,
) -> tuple[WorldState, ...]:
    current = start or initial_state(spec)
    states = [current]
    for action in actions:
        current = step(spec, current, action, rule)
        states.append(current)
    return tuple(states)


def replay_matches(
    spec: WorldSpec,
    actions: Sequence[Action],
    observed_states: Sequence[WorldState],
    candidate_rule: RuleConfig,
) -> bool:
    if len(observed_states) != len(actions) + 1:
        return False
    return execute(
        spec,
        actions,
        candidate_rule,
        start=observed_states[0],
    ) == tuple(observed_states)


def compatible_rules(
    spec: WorldSpec,
    actions: Sequence[Action],
    observed_states: Sequence[WorldState],
) -> tuple[RuleConfig, ...]:
    return tuple(
        rule
        for rule in ALL_RULES
        if replay_matches(spec, actions, observed_states, rule)
    )


def state_signature(state: WorldState) -> tuple[int, int, bool, bool, bool]:
    return (
        state.agent.row,
        state.agent.col,
        state.red_door_open,
        state.blue_door_open,
        state.terminated,
    )


def door_signature(state: WorldState) -> tuple[bool, bool]:
    return state.red_door_open, state.blue_door_open


def reachable_when_doors_open(spec: WorldSpec) -> bool:
    """Check that the goal is reachable when both doors are open."""

    start = spec.agent_start
    frontier = [start]
    seen = {start}
    while frontier:
        current = frontier.pop()
        if current == spec.goal:
            return True
        for delta in ACTION_DELTA.values():
            row = current.row + delta[0]
            col = current.col + delta[1]
            if not 0 <= row < 7 or not 0 <= col < 7:
                continue
            candidate = Position(row, col)
            if candidate in seen or candidate in spec.walls:
                continue
            seen.add(candidate)
            frontier.append(candidate)
    return False


def reachable_states(
    spec: WorldSpec,
    rule: RuleConfig,
) -> frozenset[WorldState]:
    """Enumerate the exact finite state space reachable from the canonical start."""

    start = initial_state(spec)
    frontier = [start]
    seen = {start}
    actions = tuple(Action)
    while frontier:
        current = frontier.pop()
        for action in actions:
            candidate = step(spec, current, action, rule)
            if candidate in seen:
                continue
            seen.add(candidate)
            frontier.append(candidate)
    return frozenset(seen)


def rule_behavior_signature(
    spec: WorldSpec,
    rule: RuleConfig,
    probes: Iterable[tuple[WorldState, Action]],
) -> tuple[tuple[int, int, bool, bool, bool], ...]:
    return tuple(
        state_signature(step(spec, before, action, rule))
        for before, action in probes
    )


def switch_position(spec: WorldSpec, color: Color) -> Position:
    return spec.switch_map[color]
