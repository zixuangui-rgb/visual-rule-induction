from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from switchdoor_oracle.belief import (
    InconsistentObservation,
    UnidentifiableRule,
    choose_informative_plan,
    update_candidates,
)
from switchdoor_oracle.model import (
    RULES,
    Action,
    HiddenRuleEnvironment,
    Rule,
    WorldSpec,
    WorldState,
    state_to_dict,
)
from switchdoor_oracle.planner import shortest_plan

from .adapters import (
    VisualStateError,
    dynamic_correctness,
    prediction_to_oracle_state,
    render_true_observation,
    seven_field_correctness,
    switch_context,
    true_seven_fields,
)
from .io_utils import sha256_bytes


class MultiSeedObserver(Protocol):
    def predict(self, image: bytes) -> dict[int, dict[str, int]]: ...


@dataclass(frozen=True)
class ObservationRecord:
    step_index: int
    seed: int
    png_sha256: str
    predicted: dict[str, int]
    truth: dict[str, int]
    dynamic_correct: dict[str, bool]
    seven_field_correct: dict[str, bool]
    context: str
    valid: bool
    invalid_reason: str | None
    invalid_message: str | None
    oracle_state: WorldState | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "seed": self.seed,
            "png_sha256": self.png_sha256,
            "predicted": self.predicted,
            "truth": self.truth,
            "dynamic_correct": self.dynamic_correct,
            "seven_field_correct": self.seven_field_correct,
            "context": self.context,
            "valid": self.valid,
            "invalid_reason": self.invalid_reason,
            "invalid_message": self.invalid_message,
            "oracle_state": (
                None
                if self.oracle_state is None
                else state_to_dict(self.oracle_state)
            ),
        }


class PerceptionSession:
    """True environment plus one seed-specific cached visual observation."""

    def __init__(
        self,
        spec: WorldSpec,
        hidden_rule: Rule,
        observer: MultiSeedObserver,
        seed: int,
        *,
        renderer: str = "salient",
        resolution: int = 896,
    ):
        self.spec = spec
        self._true_environment = HiddenRuleEnvironment(spec, hidden_rule)
        self._observer = observer
        self.seed = seed
        self.renderer = renderer
        self.resolution = resolution
        self._cached_step: int | None = None
        self._cached_record: ObservationRecord | None = None
        self._previous_true_state: WorldState | None = None
        self.observer_calls = 0

    @property
    def true_state_for_scoring(self) -> WorldState:
        return self._true_environment.state

    @property
    def true_terminated(self) -> bool:
        return self._true_environment.state.terminated

    @property
    def step_count(self) -> int:
        return self._true_environment.step_count

    def observe(self) -> ObservationRecord:
        if (
            self._cached_step == self.step_count
            and self._cached_record is not None
        ):
            return self._cached_record

        true_state = self._true_environment.state
        rendered = render_true_observation(
            self.spec,
            true_state,
            renderer=self.renderer,
            resolution=self.resolution,
        )
        all_predictions = self._observer.predict(rendered.png)
        self.observer_calls += 1
        if self.seed not in all_predictions:
            raise RuntimeError(f"observer omitted required seed {self.seed}")
        predicted = dict(all_predictions[self.seed])
        truth = true_seven_fields(self.spec, true_state)
        dynamic = dynamic_correctness(self.spec, true_state, predicted)
        seven = seven_field_correctness(self.spec, true_state, predicted)
        context = switch_context(
            self.spec,
            true_state,
            self._previous_true_state,
        )
        try:
            oracle_state = prediction_to_oracle_state(
                self.spec,
                predicted,
                public_terminated=true_state.terminated,
            )
            valid = True
            invalid_reason = None
            invalid_message = None
        except VisualStateError as exc:
            oracle_state = None
            valid = False
            invalid_reason = exc.reason
            invalid_message = str(exc)

        record = ObservationRecord(
            step_index=self.step_count,
            seed=self.seed,
            png_sha256=sha256_bytes(rendered.png),
            predicted=predicted,
            truth=truth,
            dynamic_correct=dynamic,
            seven_field_correct=seven,
            context=context,
            valid=valid,
            invalid_reason=invalid_reason,
            invalid_message=invalid_message,
            oracle_state=oracle_state,
        )
        self._cached_step = self.step_count
        self._cached_record = record
        return record

    @property
    def state(self) -> WorldState:
        record = self.observe()
        if not record.valid or record.oracle_state is None:
            raise VisualStateError(
                record.invalid_reason or "invalid_visual_state",
                record.invalid_message or "visual state is invalid",
            )
        return record.oracle_state

    def act(self, action: Action) -> ObservationRecord:
        self._previous_true_state = self._true_environment.state
        self._true_environment.act(action)
        self._cached_step = None
        self._cached_record = None
        return self.observe()


@dataclass(frozen=True)
class VisualTraceEvent:
    action_index: int
    phase: str
    action: str
    candidates_before: tuple[str, ...]
    candidates_after: tuple[str, ...]
    observed_before: ObservationRecord
    observed_after: ObservationRecord
    true_before: dict[str, object]
    true_after: dict[str, object]
    transition_consistent: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_index": self.action_index,
            "phase": self.phase,
            "action": self.action,
            "candidates_before": list(self.candidates_before),
            "candidates_after": list(self.candidates_after),
            "observed_before": self.observed_before.to_dict(),
            "observed_after": self.observed_after.to_dict(),
            "true_before": self.true_before,
            "true_after": self.true_after,
            "transition_consistent": self.transition_consistent,
        }


@dataclass(frozen=True)
class VisualRunResult:
    condition: str
    root_id: str
    actual_rule_id: str
    seed: int
    task_success: bool
    inferred_rule_id: str | None
    rule_exact: bool | None
    joint_success: bool | None
    identification_actions: int
    goal_actions: int
    failure_reason: str | None
    observer_calls: int
    trace: tuple[VisualTraceEvent, ...]
    terminal_observation: ObservationRecord | None = None

    @property
    def total_actions(self) -> int:
        return self.identification_actions + self.goal_actions

    def to_dict(self, *, include_trace: bool = True) -> dict[str, Any]:
        value: dict[str, Any] = {
            "condition": self.condition,
            "root_id": self.root_id,
            "actual_rule_id": self.actual_rule_id,
            "seed": self.seed,
            "task_success": self.task_success,
            "inferred_rule_id": self.inferred_rule_id,
            "rule_exact": self.rule_exact,
            "joint_success": self.joint_success,
            "identification_actions": self.identification_actions,
            "goal_actions": self.goal_actions,
            "total_actions": self.total_actions,
            "failure_reason": self.failure_reason,
            "observer_calls": self.observer_calls,
            "terminal_observation": (
                None
                if self.terminal_observation is None
                else self.terminal_observation.to_dict()
            ),
        }
        if include_trace:
            value["trace"] = [event.to_dict() for event in self.trace]
        return value


def _failure(
    *,
    condition: str,
    root_id: str,
    actual_rule: Rule,
    session: PerceptionSession,
    inferred_rule_id: str | None,
    identification_actions: int,
    goal_actions: int,
    failure_reason: str,
    trace: list[VisualTraceEvent],
    rule_is_inferred: bool,
) -> VisualRunResult:
    task_success = session.true_terminated
    rule_exact = (
        inferred_rule_id == actual_rule.rule_id if rule_is_inferred else None
    )
    return VisualRunResult(
        condition=condition,
        root_id=root_id,
        actual_rule_id=actual_rule.rule_id,
        seed=session.seed,
        task_success=task_success,
        inferred_rule_id=inferred_rule_id,
        rule_exact=rule_exact,
        joint_success=(
            task_success and bool(rule_exact) if rule_is_inferred else None
        ),
        identification_actions=identification_actions,
        goal_actions=goal_actions,
        failure_reason=failure_reason,
        observer_calls=session.observer_calls,
        trace=tuple(trace),
        terminal_observation=(
            session.observe() if session.true_terminated else None
        ),
    )


def _current_state_or_failure(
    session: PerceptionSession,
) -> tuple[WorldState | None, str | None]:
    try:
        return session.state, None
    except VisualStateError as exc:
        return None, exc.reason


def run_visual_full_rule(
    session: PerceptionSession,
    known_rule: Rule,
    *,
    root_id: str,
    max_actions: int,
) -> VisualRunResult:
    condition = "visual_full_rule"
    trace: list[VisualTraceEvent] = []
    goal_actions = 0

    while not session.true_terminated:
        if goal_actions >= max_actions:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=known_rule,
                session=session,
                inferred_rule_id=None,
                identification_actions=0,
                goal_actions=goal_actions,
                failure_reason="max_actions_exceeded",
                trace=trace,
                rule_is_inferred=False,
            )
        before, invalid = _current_state_or_failure(session)
        if before is None:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=known_rule,
                session=session,
                inferred_rule_id=None,
                identification_actions=0,
                goal_actions=goal_actions,
                failure_reason=invalid or "invalid_visual_state",
                trace=trace,
                rule_is_inferred=False,
            )
        plan = shortest_plan(session.spec, before, known_rule)
        if not plan:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=known_rule,
                session=session,
                inferred_rule_id=None,
                identification_actions=0,
                goal_actions=goal_actions,
                failure_reason="no_plan_from_observed_state",
                trace=trace,
                rule_is_inferred=False,
            )
        action = plan[0]
        before_record = session.observe()
        true_before = state_to_dict(session.true_state_for_scoring)
        after_record = session.act(action)
        goal_actions += 1
        true_after = state_to_dict(session.true_state_for_scoring)
        candidates_after = (known_rule.rule_id,)
        transition_consistent: bool | None = None
        if not session.true_terminated:
            if not after_record.valid or after_record.oracle_state is None:
                trace.append(
                    VisualTraceEvent(
                        action_index=goal_actions,
                        phase="goal",
                        action=action.value,
                        candidates_before=(known_rule.rule_id,),
                        candidates_after=(),
                        observed_before=before_record,
                        observed_after=after_record,
                        true_before=true_before,
                        true_after=true_after,
                        transition_consistent=None,
                    )
                )
                return _failure(
                    condition=condition,
                    root_id=root_id,
                    actual_rule=known_rule,
                    session=session,
                    inferred_rule_id=None,
                    identification_actions=0,
                    goal_actions=goal_actions,
                    failure_reason=(
                        after_record.invalid_reason
                        or "invalid_visual_state"
                    ),
                    trace=trace,
                    rule_is_inferred=False,
                )
            try:
                update_candidates(
                    session.spec,
                    before,
                    action,
                    after_record.oracle_state,
                    (known_rule,),
                )
                transition_consistent = True
            except InconsistentObservation:
                # This is a diagnostic only in the true-rule condition.  The
                # condition is intended to isolate visual state -> planning;
                # it must not acquire the hidden-rule candidate deletion
                # policy that defines the state-only condition.
                transition_consistent = False
        trace.append(
            VisualTraceEvent(
                action_index=goal_actions,
                phase="goal",
                action=action.value,
                candidates_before=(known_rule.rule_id,),
                candidates_after=candidates_after,
                observed_before=before_record,
                observed_after=after_record,
                true_before=true_before,
                true_after=true_after,
                transition_consistent=transition_consistent,
            )
        )

    return VisualRunResult(
        condition=condition,
        root_id=root_id,
        actual_rule_id=known_rule.rule_id,
        seed=session.seed,
        task_success=True,
        inferred_rule_id=None,
        rule_exact=None,
        joint_success=None,
        identification_actions=0,
        goal_actions=goal_actions,
        failure_reason=None,
        observer_calls=session.observer_calls,
        trace=tuple(trace),
        terminal_observation=session.observe(),
    )


def run_visual_state_only(
    session: PerceptionSession,
    actual_rule: Rule,
    *,
    root_id: str,
    search_horizon: int,
    max_actions: int,
) -> VisualRunResult:
    condition = "visual_state_only"
    candidates = RULES
    trace: list[VisualTraceEvent] = []
    identification_actions = 0
    goal_actions = 0

    while len(candidates) > 1 and not session.true_terminated:
        if identification_actions + goal_actions >= max_actions:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=actual_rule,
                session=session,
                inferred_rule_id=None,
                identification_actions=identification_actions,
                goal_actions=goal_actions,
                failure_reason="max_actions_exceeded",
                trace=trace,
                rule_is_inferred=True,
            )
        before, invalid = _current_state_or_failure(session)
        if before is None:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=actual_rule,
                session=session,
                inferred_rule_id=None,
                identification_actions=identification_actions,
                goal_actions=goal_actions,
                failure_reason=invalid or "invalid_visual_state",
                trace=trace,
                rule_is_inferred=True,
            )
        try:
            candidate_ids_before = tuple(
                rule.rule_id for rule in candidates
            )
            choice = choose_informative_plan(
                session.spec,
                before,
                candidates,
                search_horizon,
            )
        except UnidentifiableRule:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=actual_rule,
                session=session,
                inferred_rule_id=None,
                identification_actions=identification_actions,
                goal_actions=goal_actions,
                failure_reason="unidentifiable_within_horizon",
                trace=trace,
                rule_is_inferred=True,
            )
        action = choice.actions[0]
        before_record = session.observe()
        true_before = state_to_dict(session.true_state_for_scoring)
        after_record = session.act(action)
        identification_actions += 1
        true_after = state_to_dict(session.true_state_for_scoring)
        updated_ids: tuple[str, ...] = ()
        if not session.true_terminated:
            if not after_record.valid or after_record.oracle_state is None:
                trace.append(
                    VisualTraceEvent(
                        action_index=identification_actions,
                        phase="identify",
                        action=action.value,
                        candidates_before=candidate_ids_before,
                        candidates_after=(),
                        observed_before=before_record,
                        observed_after=after_record,
                        true_before=true_before,
                        true_after=true_after,
                        transition_consistent=None,
                    )
                )
                return _failure(
                    condition=condition,
                    root_id=root_id,
                    actual_rule=actual_rule,
                    session=session,
                    inferred_rule_id=None,
                    identification_actions=identification_actions,
                    goal_actions=goal_actions,
                    failure_reason=(
                        after_record.invalid_reason
                        or "invalid_visual_state"
                    ),
                    trace=trace,
                    rule_is_inferred=True,
                )
            try:
                candidates = update_candidates(
                    session.spec,
                    before,
                    action,
                    after_record.oracle_state,
                    candidates,
                )
                updated_ids = tuple(rule.rule_id for rule in candidates)
            except InconsistentObservation:
                trace.append(
                    VisualTraceEvent(
                        action_index=identification_actions,
                        phase="identify",
                        action=action.value,
                        candidates_before=candidate_ids_before,
                        candidates_after=(),
                        observed_before=before_record,
                        observed_after=after_record,
                        true_before=true_before,
                        true_after=true_after,
                        transition_consistent=False,
                    )
                )
                return _failure(
                    condition=condition,
                    root_id=root_id,
                    actual_rule=actual_rule,
                    session=session,
                    inferred_rule_id=None,
                    identification_actions=identification_actions,
                    goal_actions=goal_actions,
                    failure_reason="inconsistent_observation",
                    trace=trace,
                    rule_is_inferred=True,
                )
        trace.append(
            VisualTraceEvent(
                action_index=identification_actions,
                phase="identify",
                action=action.value,
                candidates_before=candidate_ids_before,
                candidates_after=updated_ids,
                observed_before=before_record,
                observed_after=after_record,
                true_before=true_before,
                true_after=true_after,
                transition_consistent=(
                    None if session.true_terminated else True
                ),
            )
        )

    inferred_rule = candidates[0] if len(candidates) == 1 else None
    if session.true_terminated and inferred_rule is None:
        return _failure(
            condition=condition,
            root_id=root_id,
            actual_rule=actual_rule,
            session=session,
            inferred_rule_id=None,
            identification_actions=identification_actions,
            goal_actions=goal_actions,
            failure_reason="goal_reached_before_rule_identification",
            trace=trace,
            rule_is_inferred=True,
        )
    while not session.true_terminated:
        if identification_actions + goal_actions >= max_actions:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=actual_rule,
                session=session,
                inferred_rule_id=(
                    None if inferred_rule is None else inferred_rule.rule_id
                ),
                identification_actions=identification_actions,
                goal_actions=goal_actions,
                failure_reason="max_actions_exceeded",
                trace=trace,
                rule_is_inferred=True,
            )
        if inferred_rule is None:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=actual_rule,
                session=session,
                inferred_rule_id=None,
                identification_actions=identification_actions,
                goal_actions=goal_actions,
                failure_reason="goal_reached_before_rule_identification",
                trace=trace,
                rule_is_inferred=True,
            )
        before, invalid = _current_state_or_failure(session)
        if before is None:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=actual_rule,
                session=session,
                inferred_rule_id=inferred_rule.rule_id,
                identification_actions=identification_actions,
                goal_actions=goal_actions,
                failure_reason=invalid or "invalid_visual_state",
                trace=trace,
                rule_is_inferred=True,
            )
        plan = shortest_plan(session.spec, before, inferred_rule)
        if not plan:
            return _failure(
                condition=condition,
                root_id=root_id,
                actual_rule=actual_rule,
                session=session,
                inferred_rule_id=inferred_rule.rule_id,
                identification_actions=identification_actions,
                goal_actions=goal_actions,
                failure_reason="no_plan_from_observed_state",
                trace=trace,
                rule_is_inferred=True,
            )
        action = plan[0]
        before_record = session.observe()
        true_before = state_to_dict(session.true_state_for_scoring)
        after_record = session.act(action)
        goal_actions += 1
        true_after = state_to_dict(session.true_state_for_scoring)
        verified_ids: tuple[str, ...] = (inferred_rule.rule_id,)
        if not session.true_terminated:
            if not after_record.valid or after_record.oracle_state is None:
                trace.append(
                    VisualTraceEvent(
                        action_index=identification_actions + goal_actions,
                        phase="goal",
                        action=action.value,
                        candidates_before=(inferred_rule.rule_id,),
                        candidates_after=(),
                        observed_before=before_record,
                        observed_after=after_record,
                        true_before=true_before,
                        true_after=true_after,
                        transition_consistent=None,
                    )
                )
                return _failure(
                    condition=condition,
                    root_id=root_id,
                    actual_rule=actual_rule,
                    session=session,
                    inferred_rule_id=inferred_rule.rule_id,
                    identification_actions=identification_actions,
                    goal_actions=goal_actions,
                    failure_reason=(
                        after_record.invalid_reason
                        or "invalid_visual_state"
                    ),
                    trace=trace,
                    rule_is_inferred=True,
                )
            try:
                verified = update_candidates(
                    session.spec,
                    before,
                    action,
                    after_record.oracle_state,
                    (inferred_rule,),
                )
                verified_ids = tuple(rule.rule_id for rule in verified)
            except InconsistentObservation:
                verified_ids = ()
                trace.append(
                    VisualTraceEvent(
                        action_index=identification_actions + goal_actions,
                        phase="goal",
                        action=action.value,
                        candidates_before=(inferred_rule.rule_id,),
                        candidates_after=(),
                        observed_before=before_record,
                        observed_after=after_record,
                        true_before=true_before,
                        true_after=true_after,
                        transition_consistent=False,
                    )
                )
                return _failure(
                    condition=condition,
                    root_id=root_id,
                    actual_rule=actual_rule,
                    session=session,
                    inferred_rule_id=inferred_rule.rule_id,
                    identification_actions=identification_actions,
                    goal_actions=goal_actions,
                    failure_reason="inconsistent_observation",
                    trace=trace,
                    rule_is_inferred=True,
                )
        trace.append(
            VisualTraceEvent(
                action_index=identification_actions + goal_actions,
                phase="goal",
                action=action.value,
                candidates_before=(inferred_rule.rule_id,),
                candidates_after=verified_ids,
                observed_before=before_record,
                observed_after=after_record,
                true_before=true_before,
                true_after=true_after,
                transition_consistent=(
                    None if session.true_terminated else True
                ),
            )
        )

    inferred_id = None if inferred_rule is None else inferred_rule.rule_id
    exact = inferred_id == actual_rule.rule_id
    return VisualRunResult(
        condition=condition,
        root_id=root_id,
        actual_rule_id=actual_rule.rule_id,
        seed=session.seed,
        task_success=True,
        inferred_rule_id=inferred_id,
        rule_exact=exact,
        joint_success=exact,
        identification_actions=identification_actions,
        goal_actions=goal_actions,
        failure_reason=None,
        observer_calls=session.observer_calls,
        trace=tuple(trace),
        terminal_observation=session.observe(),
    )
