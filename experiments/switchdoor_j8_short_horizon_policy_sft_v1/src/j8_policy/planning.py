from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .common import ContractError, require_exact_keys
from .domain import (
    ACTION_ORDER,
    ALL_RULES,
    Action,
    Color,
    RuleConfig,
    WorldSpec,
    WorldState,
    mapping_flip,
    parse_action,
    parse_state,
    response_flip,
    step,
)

ROLES = ("mapping_critical", "response_critical")
MOVE_ACTIONS = frozenset(ACTION_ORDER[:-1])


@dataclass(frozen=True, slots=True)
class TaskSpec:
    role: str
    start: WorldState
    minimum_red_interactions: int = 0
    minimum_blue_interactions: int = 0
    require_red_open: bool | None = None
    require_blue_open: bool | None = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError("unsupported task role")
        for value in (
            self.minimum_red_interactions,
            self.minimum_blue_interactions,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("minimum interactions must be non-negative integers")
        for value in (self.require_red_open, self.require_blue_open):
            if value is not None and not isinstance(value, bool):
                raise ValueError("required door state must be boolean or null")
        if self.role == "mapping_critical" and (
            self.minimum_red_interactions
            or self.minimum_blue_interactions
            or self.require_red_open is not None
            or self.require_blue_open is not None
        ):
            raise ValueError("mapping task must isolate goal reachability")
        if self.role == "response_critical" and (
            self.minimum_red_interactions != 2
            or self.minimum_blue_interactions != 2
            or self.require_red_open is not True
            or self.require_blue_open is not True
        ):
            raise ValueError("response task contract differs")

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "start": self.start.to_dict(),
            "minimum_switch_interactions": {
                "red": self.minimum_red_interactions,
                "blue": self.minimum_blue_interactions,
            },
            "required_final_doors": {
                "red": self.require_red_open,
                "blue": self.require_blue_open,
            },
            "must_reach_goal": True,
        }

    def public_objective(self) -> dict[str, Any]:
        """Return the fixed objective, never the current hidden counters."""

        return {
            "must_reach_goal": True,
            "minimum_switch_interactions": {
                "red": self.minimum_red_interactions,
                "blue": self.minimum_blue_interactions,
            },
            "required_final_doors": {
                "red": self.require_red_open,
                "blue": self.require_blue_open,
            },
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> TaskSpec:
        require_exact_keys(
            value,
            {
                "role",
                "start",
                "minimum_switch_interactions",
                "required_final_doors",
                "must_reach_goal",
            },
            label="task spec",
        )
        interactions = value["minimum_switch_interactions"]
        doors = value["required_final_doors"]
        if (
            value["must_reach_goal"] is not True
            or not isinstance(interactions, Mapping)
            or set(interactions) != {"red", "blue"}
            or not isinstance(doors, Mapping)
            or set(doors) != {"red", "blue"}
            or not isinstance(value["start"], Mapping)
        ):
            raise ContractError("serialized task spec differs")
        return cls(
            role=str(value["role"]),
            start=parse_state(value["start"]),
            minimum_red_interactions=int(interactions["red"]),
            minimum_blue_interactions=int(interactions["blue"]),
            require_red_open=doors["red"],
            require_blue_open=doors["blue"],
        )


@dataclass(frozen=True, slots=True)
class TaskState:
    world: WorldState
    red_interactions: int = 0
    blue_interactions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "world": self.world.to_dict(),
            "switch_interactions": {
                "red": self.red_interactions,
                "blue": self.blue_interactions,
            },
        }


def initial_task_state(task: TaskSpec) -> TaskState:
    return TaskState(task.start)


def task_step(
    spec: WorldSpec,
    current: TaskState,
    action: Action,
    rule: RuleConfig,
    task: TaskSpec,
) -> TaskState:
    red, blue = current.red_interactions, current.blue_interactions
    if action is Action.INTERACT:
        switch = spec.switch_at(current.world.agent)
        if switch is Color.RED:
            red = min(red + 1, task.minimum_red_interactions)
        elif switch is Color.BLUE:
            blue = min(blue + 1, task.minimum_blue_interactions)
    return TaskState(
        world=step(spec, current.world, action, rule),
        red_interactions=red,
        blue_interactions=blue,
    )


def task_success(current: TaskState, task: TaskSpec) -> bool:
    if not current.world.terminated:
        return False
    if current.red_interactions < task.minimum_red_interactions:
        return False
    if current.blue_interactions < task.minimum_blue_interactions:
        return False
    if (
        task.require_red_open is not None
        and current.world.red_door_open is not task.require_red_open
    ):
        return False
    return not (
        task.require_blue_open is not None
        and current.world.blue_door_open is not task.require_blue_open
    )


def replay_task(
    spec: WorldSpec,
    task: TaskSpec,
    rule: RuleConfig,
    actions: Sequence[Action | str],
    *,
    start: TaskState | None = None,
) -> tuple[TaskState, ...]:
    current = initial_task_state(task) if start is None else start
    states = [current]
    for raw_action in actions:
        current = task_step(spec, current, parse_action(raw_action), rule, task)
        states.append(current)
    return tuple(states)


def shortest_task_plan(
    spec: WorldSpec,
    task: TaskSpec,
    rule: RuleConfig,
    *,
    start: TaskState | None = None,
    max_actions: int = 32,
    action_order: Sequence[Action] = ACTION_ORDER,
) -> tuple[Action, ...] | None:
    if rule not in ALL_RULES or max_actions <= 0:
        raise ValueError("invalid planner rule or action cap")
    initial = initial_task_state(task) if start is None else start
    return _shortest_task_plan_cached(
        spec, task, rule, initial, max_actions, tuple(action_order)
    )


@lru_cache(maxsize=32_768)
def _shortest_task_plan_cached(
    spec: WorldSpec,
    task: TaskSpec,
    rule: RuleConfig,
    initial: TaskState,
    max_actions: int,
    action_order: tuple[Action, ...],
) -> tuple[Action, ...] | None:
    if task_success(initial, task):
        return ()
    frontier: deque[TaskState] = deque((initial,))
    predecessor: dict[TaskState, tuple[TaskState, Action] | None] = {initial: None}
    depth = {initial: 0}
    while frontier:
        current = frontier.popleft()
        if depth[current] >= max_actions or current.world.terminated:
            continue
        for action in action_order:
            successor = task_step(spec, current, action, rule, task)
            if successor in predecessor:
                continue
            predecessor[successor] = (current, action)
            depth[successor] = depth[current] + 1
            if task_success(successor, task):
                result: list[Action] = []
                cursor = successor
                while predecessor[cursor] is not None:
                    previous, used = predecessor[cursor]  # type: ignore[misc]
                    result.append(used)
                    cursor = previous
                return tuple(reversed(result))
            frontier.append(successor)
    return None


def optimal_first_action_set(
    spec: WorldSpec,
    task: TaskSpec,
    rule: RuleConfig,
    *,
    start: TaskState,
    max_actions: int = 32,
) -> tuple[Action, ...]:
    plan = shortest_task_plan(spec, task, rule, start=start, max_actions=max_actions)
    if plan is None or not plan:
        return ()
    optimum = len(plan)
    result: list[Action] = []
    for action in ACTION_ORDER:
        successor = task_step(spec, start, action, rule, task)
        if successor == start:
            continue
        if task_success(successor, task):
            remainder: tuple[Action, ...] | None = ()
        else:
            remainder = shortest_task_plan(
                spec,
                task,
                rule,
                start=successor,
                max_actions=max_actions - 1,
            )
        if remainder is not None and 1 + len(remainder) == optimum:
            result.append(action)
    return tuple(result)


def reachable_histories(
    spec: WorldSpec,
    task: TaskSpec,
    rule: RuleConfig,
    *,
    max_actions: int,
) -> dict[TaskState, tuple[Action, ...]]:
    initial = initial_task_state(task)
    result = {initial: ()}
    frontier: deque[TaskState] = deque((initial,))
    while frontier:
        current = frontier.popleft()
        prefix = result[current]
        if len(prefix) >= max_actions or current.world.terminated:
            continue
        for action in ACTION_ORDER:
            successor = task_step(spec, current, action, rule, task)
            if successor in result:
                continue
            result[successor] = (*prefix, action)
            frontier.append(successor)
    return result


def factor_edges(role: str) -> tuple[tuple[str, str], ...]:
    if role == "mapping_critical":
        return (("C0", "C2"), ("C1", "C3"))
    if role == "response_critical":
        return (("C0", "C1"), ("C2", "C3"))
    raise ValueError("unsupported task role")


def factor_discriminative_probe(
    spec: WorldSpec,
    task: TaskSpec,
    *,
    max_actions: int = 16,
) -> dict[str, Any]:
    """Audit factor relevance, using the strongest realizable matched-state test."""

    from .domain import rule_from_id

    if task.role == "response_critical":
        initial = initial_task_state(task)
        edges: list[dict[str, Any]] = []
        for left_id, right_id in factor_edges(task.role):
            left, right = rule_from_id(left_id), rule_from_id(right_id)
            left_plan = shortest_task_plan(spec, task, left, max_actions=max_actions)
            right_plan = shortest_task_plan(spec, task, right, max_actions=max_actions)
            if left_plan is None or right_plan is None:
                raise ContractError("response fallback quartet lacks a planner path")
            edges.append(
                {
                    "left_rule_id": left_id,
                    "right_rule_id": right_id,
                    "matched_initial_task_state": initial.to_dict(),
                    "left_optimal_first_actions": [
                        value.value
                        for value in optimal_first_action_set(
                            spec, task, left, start=initial, max_actions=max_actions
                        )
                    ],
                    "right_optimal_first_actions": [
                        value.value
                        for value in optimal_first_action_set(
                            spec, task, right, start=initial, max_actions=max_actions
                        )
                    ],
                    "left_gold_actions": len(left_plan),
                    "right_gold_actions": len(right_plan),
                }
            )
        return {
            "mode": "matched_initial_state_fallback",
            "optimal_first_action_difference_required": False,
            "reason": (
                "open_only and toggle diverge after interaction through visible door "
                "state; their next optimal action need not differ at a common TaskState"
            ),
            "edges": edges,
        }

    candidates: list[tuple[tuple[int, str], dict[str, Any]]] = []
    for left_id, right_id in factor_edges(task.role):
        left, right = rule_from_id(left_id), rule_from_id(right_id)
        left_states = reachable_histories(spec, task, left, max_actions=max_actions)
        right_states = reachable_histories(spec, task, right, max_actions=max_actions)
        common = set(left_states) & set(right_states)
        ordered = sorted(
            common,
            key=lambda state: (
                max(len(left_states[state]), len(right_states[state])),
                len(left_states[state]) + len(right_states[state]),
                str(state.to_dict()),
            ),
        )
        for state in ordered:
            if state.world.terminated:
                continue
            left_actions = optimal_first_action_set(
                spec, task, left, start=state, max_actions=max_actions
            )
            right_actions = optimal_first_action_set(
                spec, task, right, start=state, max_actions=max_actions
            )
            if left_actions and right_actions and set(left_actions) != set(right_actions):
                payload = {
                    "mode": "matched_task_state_optimal_action",
                    "optimal_first_action_difference_required": True,
                    "left_rule_id": left_id,
                    "right_rule_id": right_id,
                    "matched_task_state": state.to_dict(),
                    "left_prefix_actions": [value.value for value in left_states[state]],
                    "right_prefix_actions": [value.value for value in right_states[state]],
                    "left_optimal_first_actions": [value.value for value in left_actions],
                    "right_optimal_first_actions": [value.value for value in right_actions],
                }
                rank = max(len(left_states[state]), len(right_states[state]))
                candidates.append(((rank, f"{left_id}:{right_id}"), payload))
                break
    if not candidates:
        raise ContractError(
            f"{task.role} has no matched state with factor-dependent optimal action"
        )
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def factor_transfer_audit(
    spec: WorldSpec,
    task: TaskSpec,
    *,
    max_actions: int = 16,
) -> dict[str, Any]:
    """Require operational sensitivity without assuming symmetric rule effects.

    ``open_only`` dominates ``toggle`` for some objectives: a three-interaction
    toggle plan can still succeed under open-only, while the reverse transfer
    fails.  Requiring both directions to fail would therefore reject every
    valid response quartet.  Each registered factor edge instead needs at least
    one failing transfer direction, which is recorded explicitly.
    """

    from .domain import rule_from_id

    edges: list[dict[str, Any]] = []
    for left_id, right_id in factor_edges(task.role):
        left, right = rule_from_id(left_id), rule_from_id(right_id)
        left_plan = shortest_task_plan(spec, task, left, max_actions=max_actions)
        right_plan = shortest_task_plan(spec, task, right, max_actions=max_actions)
        if left_plan is None or right_plan is None:
            raise ContractError("factor transfer edge lacks a planner path")
        left_under_right = task_success(replay_task(spec, task, right, left_plan)[-1], task)
        right_under_left = task_success(replay_task(spec, task, left, right_plan)[-1], task)
        if left_under_right and right_under_left:
            raise ContractError("factor edge has no failing gold-plan transfer")
        edges.append(
            {
                "left_rule_id": left_id,
                "right_rule_id": right_id,
                "left_gold_plan_under_right_rule_success": left_under_right,
                "right_gold_plan_under_left_rule_success": right_under_left,
                "at_least_one_direction_fails": True,
            }
        )
    return {"role": task.role, "edges": edges}


def selected_decision_indices(
    spec: WorldSpec,
    task: TaskSpec,
    rule: RuleConfig,
    plan: Sequence[Action],
    *,
    max_actions: int = 32,
) -> dict[str, int]:
    if not plan:
        raise ContractError("cannot select decisions from an empty plan")
    states = replay_task(spec, task, rule, plan)
    flip = mapping_flip(rule) if task.role == "mapping_critical" else response_flip(rule)

    def pick(kind: str) -> int:
        eligible: list[int] = []
        gold_sets: dict[int, tuple[Action, ...]] = {}
        for index, action in enumerate(plan):
            if (action in MOVE_ACTIONS) != (kind == "move"):
                continue
            gold_set = optimal_first_action_set(
                spec, task, rule, start=states[index], max_actions=max_actions
            )
            gold_sets[index] = gold_set
            # A registered classification target must be identifiable from the
            # task, not an arbitrary tie-break made by the deterministic BFS.
            if gold_set == (action,):
                eligible.append(index)
        if not eligible:
            raise ContractError(
                f"gold path has no {kind} decision with one unique optimal action"
            )
        ranked: list[tuple[int, int]] = []
        for index in eligible:
            current = states[index]
            gold_set = gold_sets[index]
            flip_set = optimal_first_action_set(
                spec, task, flip, start=current, max_actions=max_actions
            )
            discriminative = bool(
                gold_set
                and flip_set
                and set(gold_set) != set(flip_set)
                and plan[index] not in set(flip_set)
            )
            ranked.append((0 if discriminative else 1, index))
        return min(ranked)[1]

    result = {"move": pick("move"), "interact": pick("interact")}
    if result["move"] == result["interact"]:
        raise AssertionError("MOVE and INTERACT decisions cannot share an index")
    return result


def validate_task_for_rule(
    spec: WorldSpec,
    task: TaskSpec,
    rule: RuleConfig,
    *,
    min_actions: int = 4,
    max_actions: int = 16,
) -> dict[str, Any]:
    plan = shortest_task_plan(spec, task, rule, max_actions=max_actions)
    if plan is None or not min_actions <= len(plan) <= max_actions:
        raise ContractError("gold path length lies outside the registered range")
    if Action.INTERACT not in plan or not any(action in MOVE_ACTIONS for action in plan):
        raise ContractError("gold path must contain MOVE and INTERACT")
    states = replay_task(spec, task, rule, plan)
    if not task_success(states[-1], task):
        raise ContractError("gold path does not satisfy the task")
    flipped = mapping_flip(rule) if task.role == "mapping_critical" else response_flip(rule)
    flip_plan = shortest_task_plan(spec, task, flipped, max_actions=max_actions)
    if flip_plan is None:
        raise ContractError("factor-flipped rule lacks a planner path")
    executed = replay_task(spec, task, rule, flip_plan)
    factor_flip_success = task_success(executed[-1], task)
    neutral_rule = (
        response_flip(rule) if task.role == "mapping_critical" else mapping_flip(rule)
    )
    neutral_plan = shortest_task_plan(spec, task, neutral_rule, max_actions=max_actions)
    if neutral_plan is None:
        raise ContractError("other-field flip lacks a planner path")
    neutral_executed = replay_task(spec, task, rule, neutral_plan)
    if not task_success(neutral_executed[-1], task) or len(neutral_plan) != len(plan):
        raise ContractError("task is not neutral to its non-target rule field")
    return {
        "gold_plan": [action.value for action in plan],
        "gold_shortest_actions": len(plan),
        "factor_flip_rule_id": flipped.config_id.value,
        "factor_flip_plan": [action.value for action in flip_plan],
        "factor_flip_objective_success": factor_flip_success,
        "other_field_flip_rule_id": neutral_rule.config_id.value,
        "other_field_flip_plan": [action.value for action in neutral_plan],
        "other_field_flip_operational_success": True,
        "decision_indices": selected_decision_indices(
            spec, task, rule, plan, max_actions=max_actions
        ),
    }
