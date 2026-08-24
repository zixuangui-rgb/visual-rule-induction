"""Exact task planning on top of the shared SwitchDoor physics."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from visual_rule_baseline.core import (
    ALL_RULES,
    Action,
    Color,
    DoorResponse,
    RuleConfig,
    SwitchMapping,
    WorldSpec,
    WorldState,
    step,
    validate_state_for_spec,
)

from .contracts import ACTION_ORDER, ContractError, GoalSpec


@dataclass(frozen=True, slots=True)
class TaskState:
    """World state plus progress exactly reconstructible from public history."""

    world: WorldState
    red_interactions: int = 0
    blue_interactions: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.world, WorldState):
            raise ContractError("TaskState.world must be a WorldState")
        for label, value in (
            ("red_interactions", self.red_interactions),
            ("blue_interactions", self.blue_interactions),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContractError(f"{label} must be a non-negative integer")

    @property
    def total_interactions(self) -> int:
        return self.red_interactions + self.blue_interactions

    def to_private_dict(self) -> dict[str, Any]:
        return {
            "world": self.world.to_dict(),
            "switch_interactions": {
                "red": self.red_interactions,
                "blue": self.blue_interactions,
            },
        }


def initial_task_state(spec: WorldSpec) -> TaskState:
    state = WorldState(agent=spec.agent_start)
    validate_state_for_spec(spec, state)
    return TaskState(state)


def mapping_flip(rule: RuleConfig) -> RuleConfig:
    return RuleConfig.from_public_mapping(
        {
            "switch_mapping": (
                SwitchMapping.CROSS_COLOR.value
                if rule.switch_mapping is SwitchMapping.SAME_COLOR
                else SwitchMapping.SAME_COLOR.value
            ),
            "door_response": rule.door_response.value,
        }
    )


def response_flip(rule: RuleConfig) -> RuleConfig:
    return RuleConfig.from_public_mapping(
        {
            "switch_mapping": rule.switch_mapping.value,
            "door_response": (
                DoorResponse.TOGGLE.value
                if rule.door_response is DoorResponse.OPEN_ONLY
                else DoorResponse.OPEN_ONLY.value
            ),
        }
    )


def _count_cap(goal: GoalSpec, color: Color) -> int:
    if goal.exact_total_switch_interactions is not None:
        # exact + 1 is an absorbing "too many" sentinel.
        return goal.exact_total_switch_interactions + 1
    return goal.minimum_red_interactions if color is Color.RED else goal.minimum_blue_interactions


def task_step(
    spec: WorldSpec,
    current: TaskState,
    action: Action,
    rule: RuleConfig,
    goal: GoalSpec,
) -> TaskState:
    """Apply one action; all physical effects are delegated to shared ``step``."""

    if rule not in ALL_RULES or not isinstance(action, Action):
        raise ContractError("task_step received a non-canonical rule or action")
    validate_state_for_spec(spec, current.world)
    red = current.red_interactions
    blue = current.blue_interactions
    if not current.world.terminated and action is Action.INTERACT:
        switch = spec.switch_at(current.world.agent)
        if switch is Color.RED:
            red = min(red + 1, _count_cap(goal, Color.RED))
        elif switch is Color.BLUE:
            blue = min(blue + 1, _count_cap(goal, Color.BLUE))
    return TaskState(
        world=step(spec, current.world, action, rule),
        red_interactions=red,
        blue_interactions=blue,
    )


def task_success(state: TaskState, goal: GoalSpec) -> bool:
    if not state.world.terminated:
        return False
    if state.red_interactions < goal.minimum_red_interactions:
        return False
    if state.blue_interactions < goal.minimum_blue_interactions:
        return False
    if (
        goal.exact_total_switch_interactions is not None
        and state.total_interactions != goal.exact_total_switch_interactions
    ):
        return False
    if goal.require_red_open is not None and state.world.red_door_open is not goal.require_red_open:
        return False
    return not (
        goal.require_blue_open is not None
        and state.world.blue_door_open is not goal.require_blue_open
    )


def replay_task(
    spec: WorldSpec,
    goal: GoalSpec,
    rule: RuleConfig,
    actions: Sequence[Action | str],
    *,
    start: TaskState | None = None,
) -> tuple[TaskState, ...]:
    current = initial_task_state(spec) if start is None else start
    validate_state_for_spec(spec, current.world)
    states = [current]
    for raw_action in actions:
        try:
            action = raw_action if isinstance(raw_action, Action) else Action(raw_action)
        except (TypeError, ValueError) as exc:
            raise ContractError(f"unsupported action: {raw_action!r}") from exc
        current = task_step(spec, current, action, rule, goal)
        states.append(current)
    return tuple(states)


def public_statuses(states: Sequence[TaskState]) -> tuple[str, ...]:
    if not states:
        raise ContractError("a task trace cannot be empty")
    return tuple("terminated" if state.world.terminated else "active" for state in states[1:])


def shortest_task_plan(
    spec: WorldSpec,
    goal: GoalSpec,
    rule: RuleConfig,
    *,
    start: TaskState | None = None,
    max_actions: int = 64,
    action_order: Sequence[Action] = ACTION_ORDER,
) -> tuple[Action, ...] | None:
    if rule not in ALL_RULES:
        raise ContractError("planner rule must be one of the canonical C0--C3 objects")
    if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 0:
        raise ContractError("max_actions must be a non-negative integer")
    initial = initial_task_state(spec) if start is None else start
    validate_state_for_spec(spec, initial.world)
    return _shortest_task_plan_cached(
        spec,
        goal,
        rule,
        initial,
        max_actions,
        tuple(action_order),
    )


@lru_cache(maxsize=131_072)
def _shortest_task_plan_cached(
    spec: WorldSpec,
    goal: GoalSpec,
    rule: RuleConfig,
    initial: TaskState,
    max_actions: int,
    action_order: tuple[Action, ...],
) -> tuple[Action, ...] | None:
    if task_success(initial, goal):
        return ()
    if max_actions == 0:
        return None
    frontier: deque[TaskState] = deque((initial,))
    predecessor: dict[TaskState, tuple[TaskState, Action] | None] = {initial: None}
    depth: dict[TaskState, int] = {initial: 0}
    while frontier:
        current = frontier.popleft()
        if depth[current] >= max_actions or current.world.terminated:
            continue
        for action in action_order:
            successor = task_step(spec, current, action, rule, goal)
            if successor in predecessor:
                continue
            predecessor[successor] = (current, action)
            depth[successor] = depth[current] + 1
            if task_success(successor, goal):
                result: list[Action] = []
                cursor = successor
                while predecessor[cursor] is not None:
                    previous, used = predecessor[cursor]  # type: ignore[misc]
                    result.append(used)
                    cursor = previous
                return tuple(reversed(result))
            frontier.append(successor)
    return None


def action_recovery_cost(
    spec: WorldSpec,
    goal: GoalSpec,
    rule: RuleConfig,
    *,
    start: TaskState,
    action: Action,
    max_actions: int = 64,
) -> int | None:
    """Return ``1 +`` exact recovery cost after one chosen action."""

    if max_actions < 1:
        raise ContractError("action recovery requires max_actions >= 1")
    successor = task_step(spec, start, action, rule, goal)
    if task_success(successor, goal):
        return 1
    remainder = shortest_task_plan(
        spec,
        goal,
        rule,
        start=successor,
        max_actions=max_actions - 1,
    )
    return None if remainder is None else 1 + len(remainder)


def action_value_table(
    spec: WorldSpec,
    goal: GoalSpec,
    rule: RuleConfig,
    *,
    start: TaskState,
    max_actions: int = 64,
) -> dict[Action, int | None]:
    return {
        action: action_recovery_cost(
            spec,
            goal,
            rule,
            start=start,
            action=action,
            max_actions=max_actions,
        )
        for action in ACTION_ORDER
    }


def optimal_first_action_set(
    spec: WorldSpec,
    goal: GoalSpec,
    rule: RuleConfig,
    *,
    start: TaskState,
    max_actions: int = 64,
) -> tuple[Action, ...]:
    """Return every optimal next action; never impose a BFS tie-break label."""

    plan = shortest_task_plan(
        spec,
        goal,
        rule,
        start=start,
        max_actions=max_actions,
    )
    if plan is None or not plan:
        return ()
    optimum = len(plan)
    values = action_value_table(
        spec,
        goal,
        rule,
        start=start,
        max_actions=max_actions,
    )
    return tuple(action for action in ACTION_ORDER if values[action] == optimum)


def action_regret(
    spec: WorldSpec,
    goal: GoalSpec,
    rule: RuleConfig,
    *,
    start: TaskState,
    action: Action,
    max_actions: int = 64,
) -> int | None:
    """Return one-step recovery regret, or ``None`` if recovery is impossible."""

    optimal = shortest_task_plan(
        spec,
        goal,
        rule,
        start=start,
        max_actions=max_actions,
    )
    if optimal is None or not optimal:
        raise ContractError("action regret requires a solvable non-terminal decision")
    chosen_cost = action_recovery_cost(
        spec,
        goal,
        rule,
        start=start,
        action=action,
        max_actions=max_actions,
    )
    return None if chosen_cost is None else chosen_cost - len(optimal)


def reachable_prefixes(
    spec: WorldSpec,
    goal: GoalSpec,
    rule: RuleConfig,
    *,
    max_actions: int,
) -> dict[TaskState, tuple[Action, ...]]:
    """Return one shortest public-history prefix for every reachable TaskState."""

    initial = initial_task_state(spec)
    result = {initial: ()}
    frontier: deque[TaskState] = deque((initial,))
    while frontier:
        current = frontier.popleft()
        prefix = result[current]
        if len(prefix) >= max_actions or current.world.terminated:
            continue
        for action in ACTION_ORDER:
            successor = task_step(spec, current, action, rule, goal)
            if successor in result:
                continue
            result[successor] = (*prefix, action)
            frontier.append(successor)
    return result


__all__ = [
    "TaskState",
    "action_recovery_cost",
    "action_regret",
    "action_value_table",
    "initial_task_state",
    "mapping_flip",
    "optimal_first_action_set",
    "public_statuses",
    "reachable_prefixes",
    "replay_task",
    "response_flip",
    "shortest_task_plan",
    "task_step",
    "task_success",
]
