from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .belief import (
    ExperimentChoice,
    choose_informative_plan,
    update_candidates,
)
from .model import (
    RULES,
    Action,
    Rule,
    WorldSpec,
    WorldState,
    state_to_dict,
)
from .planner import shortest_plan


class SymbolicEnvironment(Protocol):
    """Only the state/spec/action surface that an Oracle is allowed to use."""

    spec: WorldSpec

    @property
    def state(self) -> WorldState: ...

    def act(self, action: Action) -> WorldState: ...


@dataclass(frozen=True)
class TraceEvent:
    action_index: int
    phase: str
    action: Action
    state_before: WorldState
    state_after: WorldState
    candidates_before: tuple[str, ...]
    candidates_after: tuple[str, ...]
    proposed_experiment: tuple[Action, ...] | None = None
    predicted_outcome_groups: tuple[tuple[str, ...], ...] | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "action_index": self.action_index,
            "phase": self.phase,
            "action": self.action.value,
            "state_before": state_to_dict(self.state_before),
            "state_after": state_to_dict(self.state_after),
            "candidates_before": list(self.candidates_before),
            "candidates_after": list(self.candidates_after),
        }
        if self.proposed_experiment is not None:
            result["proposed_experiment"] = [
                action.value for action in self.proposed_experiment
            ]
        if self.predicted_outcome_groups is not None:
            result["predicted_outcome_groups"] = [
                list(group) for group in self.predicted_outcome_groups
            ]
        return result


@dataclass(frozen=True)
class OracleRun:
    condition: str
    success: bool
    inferred_rule_id: str | None
    identification_actions: int
    goal_actions: int
    trace: tuple[TraceEvent, ...]
    failure_reason: str | None = None

    @property
    def total_actions(self) -> int:
        return self.identification_actions + self.goal_actions

    def to_dict(self, include_trace: bool = False) -> dict[str, object]:
        result: dict[str, object] = {
            "condition": self.condition,
            "success": self.success,
            "inferred_rule_id": self.inferred_rule_id,
            "identification_actions": self.identification_actions,
            "goal_actions": self.goal_actions,
            "total_actions": self.total_actions,
            "failure_reason": self.failure_reason,
        }
        if include_trace:
            result["trace"] = [event.to_dict() for event in self.trace]
        return result


def _budget_failure(
    condition: str,
    inferred_rule_id: str | None,
    identification_actions: int,
    goal_actions: int,
    trace: list[TraceEvent],
) -> OracleRun:
    return OracleRun(
        condition=condition,
        success=False,
        inferred_rule_id=inferred_rule_id,
        identification_actions=identification_actions,
        goal_actions=goal_actions,
        trace=tuple(trace),
        failure_reason="max_actions_exceeded",
    )


def run_full_rule_oracle(
    environment: SymbolicEnvironment,
    known_rule: Rule,
    max_actions: int,
) -> OracleRun:
    """Planner-only control: exact state and true rule are both given."""

    trace: list[TraceEvent] = []
    goal_actions = 0
    while not environment.state.terminated:
        if goal_actions >= max_actions:
            return _budget_failure(
                "full_rule_oracle", known_rule.rule_id, 0, goal_actions, trace
            )
        plan = shortest_plan(environment.spec, environment.state, known_rule)
        if plan is None or not plan:
            raise RuntimeError(
                "validated scenario became unsolvable for the full-rule Oracle"
            )
        before = environment.state
        after = environment.act(plan[0])
        update_candidates(
            environment.spec,
            before,
            plan[0],
            after,
            (known_rule,),
        )
        goal_actions += 1
        trace.append(
            TraceEvent(
                action_index=goal_actions,
                phase="goal",
                action=plan[0],
                state_before=before,
                state_after=after,
                candidates_before=(known_rule.rule_id,),
                candidates_after=(known_rule.rule_id,),
            )
        )

    return OracleRun(
        condition="full_rule_oracle",
        success=True,
        inferred_rule_id=known_rule.rule_id,
        identification_actions=0,
        goal_actions=goal_actions,
        trace=tuple(trace),
    )


def run_state_only_oracle(
    environment: SymbolicEnvironment,
    search_horizon: int,
    max_actions: int,
) -> OracleRun:
    """Exact symbolic state, but no access to the environment's hidden rule."""

    candidates = RULES
    trace: list[TraceEvent] = []
    identification_actions = 0
    goal_actions = 0

    while len(candidates) > 1:
        if identification_actions + goal_actions >= max_actions:
            return _budget_failure(
                "state_only_oracle",
                None,
                identification_actions,
                goal_actions,
                trace,
            )

        choice: ExperimentChoice = choose_informative_plan(
            environment.spec,
            environment.state,
            candidates,
            search_horizon,
        )
        action = choice.actions[0]
        before = environment.state
        after = environment.act(action)
        updated = update_candidates(
            environment.spec,
            before,
            action,
            after,
            candidates,
        )
        identification_actions += 1
        trace.append(
            TraceEvent(
                action_index=identification_actions,
                phase="identify",
                action=action,
                state_before=before,
                state_after=after,
                candidates_before=tuple(rule.rule_id for rule in candidates),
                candidates_after=tuple(rule.rule_id for rule in updated),
                proposed_experiment=choice.actions,
                predicted_outcome_groups=choice.outcome_groups,
            )
        )
        candidates = updated

    inferred_rule = candidates[0]
    while not environment.state.terminated:
        if identification_actions + goal_actions >= max_actions:
            return _budget_failure(
                "state_only_oracle",
                inferred_rule.rule_id,
                identification_actions,
                goal_actions,
                trace,
            )

        plan = shortest_plan(
            environment.spec,
            environment.state,
            inferred_rule,
        )
        if plan is None or not plan:
            raise RuntimeError(
                "state-only Oracle inferred a rule with no plan to the goal"
            )
        action = plan[0]
        before = environment.state
        after = environment.act(action)
        verified = update_candidates(
            environment.spec,
            before,
            action,
            after,
            (inferred_rule,),
        )
        goal_actions += 1
        trace.append(
            TraceEvent(
                action_index=identification_actions + goal_actions,
                phase="goal",
                action=action,
                state_before=before,
                state_after=after,
                candidates_before=(inferred_rule.rule_id,),
                candidates_after=tuple(rule.rule_id for rule in verified),
            )
        )

    return OracleRun(
        condition="state_only_oracle",
        success=True,
        inferred_rule_id=inferred_rule.rule_id,
        identification_actions=identification_actions,
        goal_actions=goal_actions,
        trace=tuple(trace),
    )
