from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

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
)

from .common import ContractError


ACTION_ORDER: tuple[Action, ...] = (
    Action.MOVE_UP,
    Action.MOVE_DOWN,
    Action.MOVE_LEFT,
    Action.MOVE_RIGHT,
    Action.INTERACT,
)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """A scorer-visible control objective; it never enters the LLM prompt."""

    role: str
    start: WorldState
    minimum_red_interactions: int
    minimum_blue_interactions: int
    require_red_open: bool | None
    require_blue_open: bool | None

    def __post_init__(self) -> None:
        if self.role not in {"mapping_critical", "response_critical"}:
            raise ValueError("unsupported functional task role")
        for label, value in (
            ("minimum_red_interactions", self.minimum_red_interactions),
            ("minimum_blue_interactions", self.minimum_blue_interactions),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} must be a non-negative integer")
        for label, value in (
            ("require_red_open", self.require_red_open),
            ("require_blue_open", self.require_blue_open),
        ):
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{label} must be boolean or null")
        if self.role == "mapping_critical" and (
            self.minimum_red_interactions != 0
            or self.minimum_blue_interactions != 0
            or self.require_red_open is not None
            or self.require_blue_open is not None
        ):
            raise ValueError("mapping task must isolate ordinary goal reachability")
        if self.role == "response_critical" and (
            self.minimum_red_interactions != 2
            or self.minimum_blue_interactions != 2
            or self.require_red_open is not True
            or self.require_blue_open is not True
        ):
            raise ValueError("response task must use the frozen symmetric objective")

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
            "must_reach_spatial_goal": True,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TaskSpec":
        if set(value) != {
            "role",
            "start",
            "minimum_switch_interactions",
            "required_final_doors",
            "must_reach_spatial_goal",
        }:
            raise ValueError("task spec fields differ")
        interactions = value["minimum_switch_interactions"]
        doors = value["required_final_doors"]
        start = value["start"]
        if (
            value["must_reach_spatial_goal"] is not True
            or not isinstance(interactions, Mapping)
            or set(interactions) != {"red", "blue"}
            or not isinstance(doors, Mapping)
            or set(doors) != {"red", "blue"}
            or not isinstance(start, Mapping)
        ):
            raise ValueError("task spec nested fields differ")
        return cls(
            role=str(value["role"]),
            start=WorldState.from_mapping(start),
            minimum_red_interactions=interactions["red"],
            minimum_blue_interactions=interactions["blue"],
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


@dataclass(frozen=True, slots=True)
class RolloutResult:
    mode: str
    supplied_rule: RuleConfig
    objective_success: bool
    operational_success: bool
    executed_actions: tuple[Action, ...]
    final_state: TaskState
    trace: tuple[dict[str, Any], ...]
    gold_shortest_actions: int
    failure_reason: str | None

    @property
    def action_regret(self) -> int | None:
        # A shorter failed trace is not a better plan. Regret is therefore
        # defined only after the public objective has actually been reached.
        if not self.objective_success:
            return None
        return len(self.executed_actions) - self.gold_shortest_actions

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "supplied_rule": self.supplied_rule.public_dict(),
            "objective_success": self.objective_success,
            "operational_success": self.operational_success,
            "executed_actions": [action.value for action in self.executed_actions],
            "executed_action_count": len(self.executed_actions),
            "gold_shortest_action_count": self.gold_shortest_actions,
            "action_regret_vs_gold_shortest": self.action_regret,
            "final_state": self.final_state.to_dict(),
            "failure_reason": self.failure_reason,
            "trace": list(self.trace),
        }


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


def _increment_interaction(
    spec: WorldSpec, before: TaskState, action: Action, task: TaskSpec
) -> tuple[int, int]:
    red = before.red_interactions
    blue = before.blue_interactions
    if action is Action.INTERACT:
        switch = spec.switch_at(before.world.agent)
        if switch is Color.RED:
            red = min(red + 1, task.minimum_red_interactions)
        elif switch is Color.BLUE:
            blue = min(blue + 1, task.minimum_blue_interactions)
    return red, blue


def task_step(
    spec: WorldSpec,
    current: TaskState,
    action: Action,
    rule: RuleConfig,
    task: TaskSpec,
) -> TaskState:
    red, blue = _increment_interaction(spec, current, action, task)
    return TaskState(
        world=step(spec, current.world, action, rule),
        red_interactions=red,
        blue_interactions=blue,
    )


def task_success(state: TaskState, task: TaskSpec) -> bool:
    if not state.world.terminated:
        return False
    if state.red_interactions < task.minimum_red_interactions:
        return False
    if state.blue_interactions < task.minimum_blue_interactions:
        return False
    if (
        task.require_red_open is not None
        and state.world.red_door_open is not task.require_red_open
    ):
        return False
    if (
        task.require_blue_open is not None
        and state.world.blue_door_open is not task.require_blue_open
    ):
        return False
    return True


def shortest_task_plan(
    spec: WorldSpec,
    task: TaskSpec,
    supplied_rule: RuleConfig,
    *,
    start: TaskState | None = None,
    action_order: Sequence[Action] = ACTION_ORDER,
    max_actions: int = 64,
) -> tuple[Action, ...] | None:
    if supplied_rule not in ALL_RULES:
        raise ValueError("supplied rule must be one of C0-C3")
    if max_actions <= 0:
        raise ValueError("max_actions must be positive")
    initial = start or TaskState(task.start)
    if task_success(initial, task):
        return ()
    frontier: deque[TaskState] = deque([initial])
    predecessor: dict[TaskState, tuple[TaskState, Action] | None] = {
        initial: None
    }
    depth: dict[TaskState, int] = {initial: 0}
    while frontier:
        current = frontier.popleft()
        current_depth = depth[current]
        if current_depth >= max_actions or current.world.terminated:
            continue
        for action in action_order:
            successor = task_step(spec, current, action, supplied_rule, task)
            if successor in predecessor:
                continue
            predecessor[successor] = (current, action)
            depth[successor] = current_depth + 1
            if task_success(successor, task):
                actions: list[Action] = []
                cursor = successor
                while predecessor[cursor] is not None:
                    previous, used = predecessor[cursor]  # type: ignore[misc]
                    actions.append(used)
                    cursor = previous
                actions.reverse()
                return tuple(actions)
            frontier.append(successor)
    return None


def _execute_actions(
    spec: WorldSpec,
    task: TaskSpec,
    true_rule: RuleConfig,
    actions: Sequence[Action],
    *,
    safety_cap: int,
) -> tuple[TaskState, tuple[dict[str, Any], ...], str | None]:
    current = TaskState(task.start)
    trace: list[dict[str, Any]] = []
    if len(actions) > safety_cap:
        return current, (), "supplied_plan_exceeds_safety_cap"
    for index, action in enumerate(actions):
        before = current
        current = task_step(spec, before, action, true_rule, task)
        trace.append(
            {
                "action_index": index,
                "action": action.value,
                "state_before": before.to_dict(),
                "state_after": current.to_dict(),
            }
        )
        if current.world.terminated and index + 1 < len(actions):
            return current, tuple(trace), "plan_continues_after_environment_termination"
    return current, tuple(trace), None


def run_committed_plan(
    spec: WorldSpec,
    task: TaskSpec,
    *,
    true_rule: RuleConfig,
    supplied_rule: RuleConfig,
    gold_shortest_actions: int,
    safety_cap: int,
) -> RolloutResult:
    plan = shortest_task_plan(
        spec,
        task,
        supplied_rule,
        max_actions=safety_cap,
    )
    if plan is None:
        final = TaskState(task.start)
        return RolloutResult(
            mode="commit_once_then_execute_in_true_environment",
            supplied_rule=supplied_rule,
            objective_success=False,
            operational_success=False,
            executed_actions=(),
            final_state=final,
            trace=(),
            gold_shortest_actions=gold_shortest_actions,
            failure_reason="no_plan_under_supplied_rule",
        )
    final, trace, execution_failure = _execute_actions(
        spec,
        task,
        true_rule,
        plan,
        safety_cap=safety_cap,
    )
    objective = task_success(final, task)
    operational = bool(
        objective
        and execution_failure is None
        and len(plan) == gold_shortest_actions
    )
    failure = execution_failure
    if failure is None and not objective:
        failure = "public_objective_not_reached"
    elif failure is None and len(plan) != gold_shortest_actions:
        failure = "nonoptimal_action_count"
    return RolloutResult(
        mode="commit_once_then_execute_in_true_environment",
        supplied_rule=supplied_rule,
        objective_success=objective,
        operational_success=operational,
        executed_actions=tuple(plan),
        final_state=final,
        trace=trace,
        gold_shortest_actions=gold_shortest_actions,
        failure_reason=failure,
    )


def run_receding_horizon(
    spec: WorldSpec,
    task: TaskSpec,
    *,
    true_rule: RuleConfig,
    supplied_rule: RuleConfig,
    gold_shortest_actions: int,
    safety_cap: int,
) -> RolloutResult:
    current = TaskState(task.start)
    actions: list[Action] = []
    trace: list[dict[str, Any]] = []
    failure: str | None = None
    while not task_success(current, task) and len(actions) < safety_cap:
        plan = shortest_task_plan(
            spec,
            task,
            supplied_rule,
            start=current,
            max_actions=safety_cap - len(actions),
        )
        if plan is None or not plan:
            failure = "no_replan_under_frozen_supplied_rule"
            break
        action = plan[0]
        before = current
        current = task_step(spec, current, action, true_rule, task)
        actions.append(action)
        trace.append(
            {
                "action_index": len(actions) - 1,
                "action": action.value,
                "state_before": before.to_dict(),
                "state_after": current.to_dict(),
            }
        )
        if current.world.terminated and not task_success(current, task):
            failure = "environment_terminated_before_public_objective"
            break
    objective = task_success(current, task)
    if not objective and failure is None:
        failure = "safety_action_cap_reached"
    return RolloutResult(
        mode="replan_each_step_with_frozen_rule",
        supplied_rule=supplied_rule,
        objective_success=objective,
        operational_success=bool(objective and len(actions) == gold_shortest_actions),
        executed_actions=tuple(actions),
        final_state=current,
        trace=tuple(trace),
        gold_shortest_actions=gold_shortest_actions,
        failure_reason=failure,
    )


def validate_gold_and_flip(
    spec: WorldSpec,
    task: TaskSpec,
    true_rule: RuleConfig,
    *,
    safety_cap: int,
) -> dict[str, Any]:
    gold = shortest_task_plan(spec, task, true_rule, max_actions=safety_cap)
    if gold is None or not gold:
        raise ContractError("gold task has no non-empty plan within the safety cap")
    gold_run = run_committed_plan(
        spec,
        task,
        true_rule=true_rule,
        supplied_rule=true_rule,
        gold_shortest_actions=len(gold),
        safety_cap=safety_cap,
    )
    if not gold_run.operational_success:
        raise ContractError("gold rule does not pass its own operational task")
    flipped = mapping_flip(true_rule) if task.role == "mapping_critical" else response_flip(true_rule)
    flip_run = run_committed_plan(
        spec,
        task,
        true_rule=true_rule,
        supplied_rule=flipped,
        gold_shortest_actions=len(gold),
        safety_cap=safety_cap,
    )
    if flip_run.operational_success:
        raise ContractError(f"{task.role} is not discriminative under its one-field flip")
    if not any(action in {Action.MOVE_UP, Action.MOVE_DOWN, Action.MOVE_LEFT, Action.MOVE_RIGHT} for action in gold):
        raise ContractError("gold task contains no movement")
    if Action.INTERACT not in gold:
        raise ContractError("gold task contains no interaction")
    return {
        "gold_shortest_actions": len(gold),
        "gold_plan": [action.value for action in gold],
        "flip_rule": flipped.public_dict(),
        "flip_objective_success": flip_run.objective_success,
        "flip_action_count": len(flip_run.executed_actions),
        "flip_failure_reason": flip_run.failure_reason,
    }
