"""Experiment A: learned history Reader with exact public dynamics/planning."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from switchdoor_three_level.model import (
    Action,
    Color,
    Rule,
    SwitchMapping,
    WorldSpec,
    initial_state,
    step,
)
from switchdoor_three_level.solver import shortest_plan

from .contracts import (
    ContractError,
    DoorEffect,
    Event,
    EventLedger,
    RuleBelief,
    TypedRule,
)
from .environment import PublicObservation, SpecEpisodeEnv
from .parser import ParsedFrame, PublicRGBParser
from .planning import choose_action, movement_plan, shortest_plan_from_state
from .reader import Reader, ReaderTimeoutError, parse_reader_output


class ExperimentAArm(str, Enum):
    FULL_CARRY = "full_carry"
    LEVEL_RESET = "level_reset"
    ORACLE_RULE = "oracle_rule"


@dataclass(frozen=True, slots=True)
class ReaderCall:
    point: str
    raw_output: str | None
    parsed_mapping: str | None
    accepted: bool
    reason: str
    belief_before: str
    belief_after: str


@dataclass(frozen=True, slots=True)
class StepTrace:
    level_id: str
    action_index: int
    before_rgb_sha256: str
    action: str
    after_rgb_sha256: str
    event: dict[str, Any]
    belief_before: str
    belief_after: str
    reader_call: ReaderCall | None
    status: str


@dataclass(frozen=True, slots=True)
class LevelResult:
    level_id: str
    completed: bool
    outcome: str
    actions: int
    action_cap: int
    oracle_actions: int
    penalized_normalized_cost: float
    first_effective_switch: str | None
    reader_output_failures: int


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    root_id: str
    mapping: str
    model_seed: int
    arm: str
    completed_all_levels: bool
    primary_cost_l2_l3: float
    levels: tuple[LevelResult, ...]
    reader_calls: tuple[ReaderCall, ...]
    traces: tuple[StepTrace, ...]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _rgb_sha256(observation: PublicObservation) -> str:
    return hashlib.sha256(observation.rgb_frame).hexdigest()


def _typed_mapping(mapping: str | SwitchMapping) -> TypedRule:
    value = mapping.value if isinstance(mapping, SwitchMapping) else mapping
    if value == SwitchMapping.SAME_COLOR.value:
        return TypedRule.SAME_COLOR
    if value == SwitchMapping.CROSS_COLOR.value:
        return TypedRule.CROSS_COLOR
    raise ContractError("unknown evaluator mapping")


def registered_oracle_lengths(specs: Sequence[WorldSpec], mapping: TypedRule) -> tuple[int, ...]:
    compiled = Rule(
        SwitchMapping.SAME_COLOR if mapping is TypedRule.SAME_COLOR else SwitchMapping.CROSS_COLOR
    )
    lengths: list[int] = []
    for index, spec in enumerate(specs):
        plan = shortest_plan(
            spec,
            compiled,
            required_first_switch=Color.RED if index == 0 else None,
        )
        if plan is None:
            raise ContractError(f"registered root is unsolvable at level {index + 1}")
        lengths.append(len(plan))
    return tuple(lengths)


def _validate_observation(observation: PublicObservation, parsed: ParsedFrame) -> None:
    if set(observation.__dataclass_fields__) != {
        "rgb_frame",
        "available_actions",
        "status",
        "previous_action",
    }:
        raise ContractError("public observation field firewall changed")
    if observation.status != ("WIN" if parsed.state.terminated else "CONTINUE"):
        raise ContractError("pixel-parsed terminal state disagrees with public status")
    if observation.available_actions != (
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    ):
        raise ContractError("available action contract changed")


def factual_event(
    event_id: str,
    action: Action,
    before: ParsedFrame,
    after: ParsedFrame,
    status: str,
) -> Event:
    if before.layout.spec != after.layout.spec:
        raise ContractError("layout changed within one factual transition")
    changes: list[DoorEffect] = []
    if not before.state.red_door_open and after.state.red_door_open:
        changes.append(DoorEffect.OPEN_RED)
    if not before.state.blue_door_open and after.state.blue_door_open:
        changes.append(DoorEffect.OPEN_BLUE)
    if len(changes) > 1:
        raise ContractError("one SwitchDoor interaction opened multiple doors")
    switch = before.layout.spec.switch_at(before.state.agent)
    return Event(
        event_id=event_id,
        action=action.value,
        agent_on_switch=None if switch is None else switch.value,
        observed_door_change=changes[0] if changes else DoorEffect.NO_CHANGE,
        status=status,
        movement_changed=before.state.agent != after.state.agent,
    )


def _call_reader(
    reader: Reader,
    ledger: EventLedger,
    belief: RuleBelief,
    *,
    point: str,
) -> ReaderCall:
    raw: str | None = None
    belief_before = belief.mapping.value
    try:
        # Copying a tuple is the firewall: no env, spec, mapping, or future frame
        # can enter the Reader call through this API.
        raw = reader.generate(ledger.snapshot())
        proposal = parse_reader_output(raw)
        verification = belief.apply(proposal, ledger.snapshot())
        return ReaderCall(
            point,
            raw,
            proposal.mapping.value,
            verification.accepted,
            verification.reason,
            belief_before,
            belief.mapping.value,
        )
    except Exception as error:  # noqa: BLE001 - model/runtime failures stay in denominator
        belief.rejected_updates += 1
        belief.last_reason = (
            "reader_timeout"
            if isinstance(error, ReaderTimeoutError)
            else f"reader_failure:{type(error).__name__}"
        )
        return ReaderCall(
            point,
            raw,
            None,
            False,
            belief.last_reason,
            belief_before,
            belief.mapping.value,
        )


def _first_effective_switch(traces: Sequence[StepTrace]) -> str | None:
    for trace in traces:
        event = trace.event
        if event["action"] == "INTERACT" and event["observed_door_change"] != "NO_CHANGE":
            value = event["agent_on_switch"]
            return value if isinstance(value, str) else None
    return None


def _not_reached(level_id: str, cap: int, oracle: int, reason: str) -> LevelResult:
    return LevelResult(
        level_id=level_id,
        completed=False,
        outcome=f"NOT_REACHED:{reason}",
        actions=0,
        action_cap=cap,
        oracle_actions=oracle,
        penalized_normalized_cost=cap / oracle,
        first_effective_switch=None,
        reader_output_failures=0,
    )


def run_experiment_a_episode(
    *,
    root_id: str,
    specs: Sequence[WorldSpec],
    mapping: str | SwitchMapping,
    model_seed: int,
    arm: ExperimentAArm,
    reader: Reader | None,
    action_cap_multiplier: float = 3.0,
    parser: PublicRGBParser | None = None,
) -> EpisodeResult:
    """Run one fixed-denominator root/mapping/seed/arm cell."""

    if len(specs) != 3 or not math.isfinite(action_cap_multiplier) or action_cap_multiplier < 1:
        raise ContractError("invalid Experiment A episode request")
    if arm is ExperimentAArm.ORACLE_RULE and reader is not None:
        raise ContractError("Oracle Rule must not call a learned Reader")
    if arm is not ExperimentAArm.ORACLE_RULE and reader is None:
        raise ContractError("learned Reader arms require a Reader implementation")

    true_typed = _typed_mapping(mapping)
    oracle_lengths = registered_oracle_lengths(specs, true_typed)
    caps = tuple(
        max(length, math.ceil(length * action_cap_multiplier)) for length in oracle_lengths
    )
    public_parser = parser or PublicRGBParser.registered()
    environment = SpecEpisodeEnv(specs)
    observation = environment.reset(
        SwitchMapping.SAME_COLOR
        if true_typed is TypedRule.SAME_COLOR
        else SwitchMapping.CROSS_COLOR
    )
    ledger = EventLedger()
    belief = RuleBelief()
    all_traces: list[StepTrace] = []
    all_reader_calls: list[ReaderCall] = []
    level_results: list[LevelResult] = []
    event_index = 0
    blocked_reason: str | None = None

    for level_index, (spec, oracle, cap) in enumerate(
        zip(specs, oracle_lengths, caps, strict=True), start=1
    ):
        level_id = f"L{level_index}"
        if blocked_reason is not None:
            level_results.append(_not_reached(level_id, cap, oracle, blocked_reason))
            continue
        if level_index > 1 and arm is ExperimentAArm.LEVEL_RESET:
            ledger.clear()
            belief.reset()
        # The Reader may inspect the complete factual history in Full Carry,
        # but UNKNOWN exploration must only treat interactions from the current
        # level as attempted probes.  Otherwise an L1 red probe can suppress a
        # necessary L2/L3 red probe and the arm contrast no longer isolates
        # cross-level belief/history carry.
        level_event_offset = len(ledger)
        level_reader_calls: list[ReaderCall] = []
        if arm is ExperimentAArm.ORACLE_RULE:
            belief.mapping = true_typed
            belief.last_reason = "oracle_injection"
        elif level_index == 1:
            assert reader is not None
            initial_call = _call_reader(reader, ledger, belief, point=f"{level_id}:initial")
            level_reader_calls.append(initial_call)
            all_reader_calls.append(initial_call)

        try:
            initial = public_parser.parse_initial(observation.rgb_frame)
            if initial.layout.spec != spec:
                raise ContractError(
                    "public RGB parser did not recover the registered public layout"
                )
            _validate_observation(observation, initial)
        except Exception as error:  # noqa: BLE001 - parser failures are scored episode failures
            blocked_reason = f"PARSER:{type(error).__name__}"
            level_results.append(_not_reached(level_id, cap, oracle, blocked_reason))
            continue

        current = initial
        level_traces: list[StepTrace] = []
        reader_failures = sum(not call.accepted for call in level_reader_calls)
        outcome = "ACTION_CAP"
        for action_index in range(1, cap + 1):
            try:
                current_level_events = ledger.snapshot()[level_event_offset:]
                action = choose_action(
                    spec,
                    current.state,
                    belief.mapping,
                    current_level_events,
                    required_first_switch=Color.RED if level_index == 1 else None,
                )
            except Exception as error:  # noqa: BLE001 - planner failures stay in denominator
                outcome = f"PLANNER:{type(error).__name__}"
                break
            belief_before = belief.mapping.value
            before_observation = observation
            result = environment.step(action)
            observation = result.observation
            try:
                after = public_parser.parse(observation.rgb_frame, current.layout)
                _validate_observation(observation, after)
                event_index += 1
                event = factual_event(
                    f"e{event_index:03d}", action, current, after, observation.status
                )
                ledger.append(event)
            except Exception as error:  # noqa: BLE001 - parser failures stay in denominator
                outcome = f"PARSER:{type(error).__name__}"
                break

            reader_call: ReaderCall | None = None
            if (
                arm is not ExperimentAArm.ORACLE_RULE
                and level_index == 1
                and action is Action.INTERACT
            ):
                assert reader is not None
                reader_call = _call_reader(
                    reader,
                    ledger,
                    belief,
                    point=f"{level_id}:after_action_{action_index}",
                )
                level_reader_calls.append(reader_call)
                all_reader_calls.append(reader_call)
                reader_failures += not reader_call.accepted
            trace = StepTrace(
                level_id=level_id,
                action_index=action_index,
                before_rgb_sha256=_rgb_sha256(before_observation),
                action=action.value,
                after_rgb_sha256=_rgb_sha256(observation),
                event=event.to_model_dict(),
                belief_before=belief_before,
                belief_after=belief.mapping.value,
                reader_call=reader_call,
                status=observation.status,
            )
            level_traces.append(trace)
            all_traces.append(trace)
            current = after
            if result.level_done:
                outcome = "WIN"
                break

        completed = outcome == "WIN"
        actions = len(level_traces)
        cost = actions / oracle if completed else cap / oracle
        level_results.append(
            LevelResult(
                level_id=level_id,
                completed=completed,
                outcome=outcome,
                actions=actions,
                action_cap=cap,
                oracle_actions=oracle,
                penalized_normalized_cost=cost,
                first_effective_switch=_first_effective_switch(level_traces),
                reader_output_failures=reader_failures,
            )
        )
        if not completed:
            blocked_reason = outcome
        elif level_index < 3:
            observation = environment.advance_level()

    if len(level_results) != 3:
        raise ContractError("fixed denominator did not produce exactly three level rows")
    primary = sum(level.penalized_normalized_cost for level in level_results[1:]) / 2
    return EpisodeResult(
        root_id=root_id,
        mapping=(
            SwitchMapping.SAME_COLOR.value
            if true_typed is TypedRule.SAME_COLOR
            else SwitchMapping.CROSS_COLOR.value
        ),
        model_seed=model_seed,
        arm=arm.value,
        completed_all_levels=all(level.completed for level in level_results),
        primary_cost_l2_l3=primary,
        levels=tuple(level_results),
        reader_calls=tuple(all_reader_calls),
        traces=tuple(all_traces),
    )


def history_swap_assay(
    reader: Reader,
    *,
    same_history: Sequence[Event] | None = None,
    cross_history: Sequence[Event] | None = None,
) -> dict[str, Any]:
    """Paired factual-history intervention with no environment rollout."""

    same = (
        tuple(same_history)
        if same_history is not None
        else (Event("e001", "INTERACT", "red", DoorEffect.OPEN_RED, "CONTINUE", False),)
    )
    cross = (
        tuple(cross_history)
        if cross_history is not None
        else (Event("e001", "INTERACT", "red", DoorEffect.OPEN_BLUE, "CONTINUE", False),)
    )
    if not same or not cross:
        raise ContractError("History Swap requires two non-empty factual histories")
    if same[-1].implied_rule() is not TypedRule.SAME_COLOR:
        raise ContractError("History Swap same history lacks grounded SAME_COLOR evidence")
    if cross[-1].implied_rule() is not TypedRule.CROSS_COLOR:
        raise ContractError("History Swap cross history lacks grounded CROSS_COLOR evidence")
    rows: dict[str, Any] = {}
    for name, events, expected in (
        ("same_history", same, TypedRule.SAME_COLOR),
        ("cross_history", cross, TypedRule.CROSS_COLOR),
    ):
        raw: str | None = None
        try:
            raw = reader.generate(events)
            proposal = parse_reader_output(raw)
            belief = RuleBelief()
            verification = belief.apply(proposal, events)
            passed = verification.accepted and belief.mapping is expected
            rows[name] = {
                "raw_output": raw,
                "parsed_mapping": proposal.mapping.value,
                "verification": verification.reason,
                "pass": passed,
            }
        except Exception as error:  # noqa: BLE001 - model/runtime failures are assay failures
            rows[name] = {
                "raw_output": raw,
                "parsed_mapping": None,
                "verification": (
                    "reader_timeout"
                    if isinstance(error, ReaderTimeoutError)
                    else f"reader_failure:{type(error).__name__}"
                ),
                "pass": False,
            }
    rows["directional_flip"] = bool(rows["same_history"]["pass"] and rows["cross_history"]["pass"])
    return rows


def typed_rule_flip_assay(spec: WorldSpec) -> dict[str, Any]:
    """Hold public state fixed and flip only the downstream typed rule."""

    start = initial_state(spec)
    route = movement_plan(spec, start, spec.red_switch)
    if route is None:
        raise ContractError("assay cannot reach the red switch")
    at_switch = start
    arbitrary = Rule(SwitchMapping.SAME_COLOR)
    for action in route:
        at_switch = step(spec, at_switch, action, arbitrary)
    same_next = step(spec, at_switch, Action.INTERACT, Rule(SwitchMapping.SAME_COLOR))
    cross_next = step(spec, at_switch, Action.INTERACT, Rule(SwitchMapping.CROSS_COLOR))

    def first_switch(mapping: TypedRule) -> str | None:
        plan = shortest_plan_from_state(spec, start, mapping)
        if plan is None:
            return None
        state = start
        compiled = Rule(
            SwitchMapping.SAME_COLOR
            if mapping is TypedRule.SAME_COLOR
            else SwitchMapping.CROSS_COLOR
        )
        for action in plan:
            candidate = step(spec, state, action, compiled)
            if action is Action.INTERACT and candidate != state:
                switch = spec.switch_at(state.agent)
                return None if switch is None else switch.value
            state = candidate
        return None

    result = {
        "same_red_interaction": {
            "red_open": same_next.red_door_open,
            "blue_open": same_next.blue_door_open,
        },
        "cross_red_interaction": {
            "red_open": cross_next.red_door_open,
            "blue_open": cross_next.blue_door_open,
        },
        "same_first_effective_switch": first_switch(TypedRule.SAME_COLOR),
        "cross_first_effective_switch": first_switch(TypedRule.CROSS_COLOR),
    }
    result["prediction_flip"] = (
        same_next.red_door_open
        and not same_next.blue_door_open
        and cross_next.blue_door_open
        and not cross_next.red_door_open
    )
    result["action_branch_flip"] = (
        result["same_first_effective_switch"] == "red"
        and result["cross_first_effective_switch"] == "blue"
    )
    return result


def episode_jsonl_row(result: EpisodeResult) -> str:
    return json.dumps(result.to_json(), ensure_ascii=False, sort_keys=True, allow_nan=False)
