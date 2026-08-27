"""Protocol C paired acquisition and predictor-backed closed-loop runner.

The true mapping is used only by the environment and private scorer.  Reader and
predictor calls receive factual public events or pixel-parsed public state only.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any

from switchdoor_ab.contracts import (
    ContractError,
    DoorEffect,
    Event,
    EventLedger,
    RuleBelief,
    TypedRule,
)
from switchdoor_ab.environment import PublicObservation, SpecEpisodeEnv
from switchdoor_ab.experiment_a import factual_event, registered_oracle_lengths
from switchdoor_ab.experiment_b import (
    Consequence,
    Predictor,
    PredictorInput,
    predictor_input_from_parsed_frame,
)
from switchdoor_ab.parser import ParsedFrame, PublicRGBParser
from switchdoor_ab.planning import choose_action
from switchdoor_ab.reader import (
    Reader,
    ReaderTimeoutError,
    parse_reader_output,
    reader_prompt,
    system_prompt,
)
from switchdoor_ab.topology import MaterializedTopologyRoot
from switchdoor_three_level.model import (
    ACTIONS,
    MOVE_DELTAS,
    Action,
    Color,
    SwitchMapping,
    WorldSpec,
    WorldState,
    validate_state,
)

from .config import load_config
from .topology import build_run_schedule, materialize_protocol_c_root


class InfrastructureError(RuntimeError):
    """A deterministic/runtime failure that must be repaired, not scored as model behavior."""


class ProtocolCArm(str, Enum):
    FULL_CARRY = "full_carry"
    LEVEL_RESET = "level_reset"


class DecisionSource(str, Enum):
    PREDICTOR_BACKED = "PREDICTOR_BACKED"
    UNKNOWN_FALLBACK = "UNKNOWN_FALLBACK"
    PREDICTOR_NO_PLAN_FALLBACK = "PREDICTOR_NO_PLAN_FALLBACK"
    NO_ACTION = "NO_ACTION"


class ReaderOutcome(str, Enum):
    ACCEPTED_KNOWN = "ACCEPTED_KNOWN"
    ACCEPTED_UNKNOWN = "ACCEPTED_UNKNOWN"
    REJECTED = "REJECTED"
    FORMAT_ERROR = "FORMAT_ERROR"
    TIMEOUT = "TIMEOUT"


@dataclass(frozen=True, slots=True)
class ReaderReceipt:
    point: str
    serialized_input: str
    raw_output: str | None
    parsed_proposal: dict[str, Any] | None
    verification: dict[str, Any] | None
    belief_before: str
    belief_after: str
    elapsed_seconds: float
    outcome: str


@dataclass(frozen=True, slots=True)
class AcquisitionStep:
    action_index: int
    before_rgb_sha256: str
    action: str
    after_rgb_sha256: str
    event: dict[str, Any]
    status: str


@dataclass(frozen=True, slots=True)
class AcquisitionReceipt:
    protocol_id: str
    c_binding_id: str
    acquisition_id: str
    root_id: str
    split: str
    transforms: tuple[str, str, str]
    mapping: str
    model_seed: int
    reader_adapter_tree_sha256: str
    completed_l1: bool
    outcome: str
    actions: int
    action_cap: int
    oracle_actions: int
    steps: tuple[AcquisitionStep, ...]
    factual_events: tuple[dict[str, Any], ...]
    reader_call: ReaderReceipt
    verified_typed_rule: str
    l2_initial_public_rgb_sha256: str | None
    private_fields_seen_by_reader: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PredictorRequest:
    call_index: int
    serialized_input: dict[str, Any]
    prediction: str | None
    outcome: str


@dataclass(frozen=True, slots=True)
class DecisionTrace:
    level_id: str
    action_index: int
    before_rgb_sha256: str
    belief: str
    route_source: str
    decision_source: str
    selected_plan: tuple[str, ...]
    selected_action: str | None
    predictor_requests: tuple[PredictorRequest, ...]
    after_rgb_sha256: str | None
    factual_event: dict[str, Any] | None
    status: str
    prediction_written_to_fact: bool = False
    private_fields_seen_by_predictor: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LevelOutcome:
    level_id: str
    completed: bool
    outcome: str
    actions: int
    action_cap: int
    oracle_actions: int
    penalized_normalized_cost: float
    first_effective_switch: str | None
    predictor_request_count: int
    predictor_backed_decisions: int
    unknown_fallback_decisions: int
    predictor_no_plan_fallback_decisions: int


@dataclass(frozen=True, slots=True)
class TrajectoryResult:
    protocol_id: str
    c_binding_id: str
    row_id: str
    acquisition_id: str
    acquisition_sha256: str
    root_id: str
    split: str
    transforms: tuple[str, str, str]
    mapping: str
    model_seed: int
    arm: str
    execution_order_index: int
    predictor_checkpoint_sha256: str
    completed_all_levels: bool
    primary_cost_l2_l3: float
    levels: tuple[LevelOutcome, ...]
    decisions: tuple[DecisionTrace, ...]
    prediction_written_to_fact: bool = False
    private_fields_seen_by_predictor: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PlanSearchResult:
    plan: tuple[Action, ...] | None
    requests: tuple[PredictorRequest, ...]
    outcome: str


def _exact_payload(value: Any, data_class: type[Any], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    expected = {field.name for field in fields(data_class)}
    if set(value) != expected:
        raise ContractError(f"{label} fields differ from the frozen detailed schema")
    return dict(value)


def acquisition_from_json(value: Any) -> AcquisitionReceipt:
    """Strictly reconstruct one detailed acquisition from its JSON artifact."""

    payload = _exact_payload(value, AcquisitionReceipt, "raw_acquisition")
    try:
        payload["transforms"] = tuple(payload["transforms"])
        payload["steps"] = tuple(
            AcquisitionStep(**_exact_payload(row, AcquisitionStep, "acquisition step"))
            for row in payload["steps"]
        )
        payload["factual_events"] = tuple(dict(row) for row in payload["factual_events"])
        payload["reader_call"] = ReaderReceipt(
            **_exact_payload(payload["reader_call"], ReaderReceipt, "Reader receipt")
        )
        payload["private_fields_seen_by_reader"] = tuple(payload["private_fields_seen_by_reader"])
        return AcquisitionReceipt(**payload)
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError("raw acquisition cannot be reconstructed") from error


def trajectory_from_json(value: Any) -> TrajectoryResult:
    """Strictly reconstruct one detailed trajectory from its JSON artifact."""

    payload = _exact_payload(value, TrajectoryResult, "raw_trajectory")
    try:
        payload["transforms"] = tuple(payload["transforms"])
        payload["levels"] = tuple(
            LevelOutcome(**_exact_payload(row, LevelOutcome, "level outcome"))
            for row in payload["levels"]
        )
        decisions: list[DecisionTrace] = []
        for row in payload["decisions"]:
            decision = _exact_payload(row, DecisionTrace, "decision trace")
            decision["selected_plan"] = tuple(decision["selected_plan"])
            decision["predictor_requests"] = tuple(
                PredictorRequest(**_exact_payload(request, PredictorRequest, "predictor request"))
                for request in decision["predictor_requests"]
            )
            decision["private_fields_seen_by_predictor"] = tuple(
                decision["private_fields_seen_by_predictor"]
            )
            decisions.append(DecisionTrace(**decision))
        payload["decisions"] = tuple(decisions)
        payload["private_fields_seen_by_predictor"] = tuple(
            payload["private_fields_seen_by_predictor"]
        )
        return TrajectoryResult(**payload)
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError("raw trajectory cannot be reconstructed") from error


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _rgb_sha256(observation: PublicObservation) -> str:
    return hashlib.sha256(observation.rgb_frame).hexdigest()


def _typed_mapping(mapping: SwitchMapping) -> TypedRule:
    return TypedRule.SAME_COLOR if mapping is SwitchMapping.SAME_COLOR else TypedRule.CROSS_COLOR


def _registered_cap_multiplier() -> int:
    return int(load_config()["design"]["action_cap"]["multiplier"])


def _registered_reader_timeout_seconds() -> float:
    return float(load_config()["reader_decoding"]["wall_clock_timeout_seconds"])


def _reader_timeout_reached_deadline(elapsed_seconds: float) -> bool:
    return elapsed_seconds >= 0.99 * _registered_reader_timeout_seconds()


def _frozen_block(root_id: str, mapping: SwitchMapping, model_seed: int) -> Any:
    matches = [
        block
        for block in build_run_schedule()
        if (block.root_id, block.mapping, block.model_seed) == (root_id, mapping, model_seed)
    ]
    if len(matches) != 1:
        raise ContractError("run identity is absent from the frozen Protocol C schedule")
    return matches[0]


def _event_from_model_dict(value: Mapping[str, Any]) -> Event:
    required = {
        "event_id",
        "action",
        "agent_on_switch",
        "observed_door_change",
        "status",
        "movement_changed",
    }
    if set(value) != required:
        raise ContractError("factual event fields differ from the Reader-visible schema")
    try:
        return Event(
            event_id=value["event_id"],
            action=value["action"],
            agent_on_switch=value["agent_on_switch"],
            observed_door_change=DoorEffect(value["observed_door_change"]),
            status=value["status"],
            movement_changed=value["movement_changed"],
        )
    except (TypeError, ValueError) as error:
        raise ContractError("factual event cannot be reconstructed") from error


def _validate_reader_receipt(acquisition: AcquisitionReceipt) -> tuple[Event, ...]:
    """Recompute the post-L1 Reader contract from raw facts and raw output."""

    if acquisition.reader_call.belief_before != TypedRule.UNKNOWN.value:
        raise ContractError("L1 Reader call did not begin from UNKNOWN")
    if acquisition.reader_call.point != "L1:after_informative_red_interact":
        raise ContractError("L1 Reader call point changed")
    if not math.isfinite(acquisition.reader_call.elapsed_seconds) or (
        acquisition.reader_call.elapsed_seconds < 0
    ):
        raise ContractError("L1 Reader elapsed time is invalid")
    events = tuple(_event_from_model_dict(row) for row in acquisition.factual_events)
    if tuple(step.event for step in acquisition.steps) != acquisition.factual_events:
        raise ContractError("L1 step events and factual ledger differ")
    informative_indices = [index for index, event in enumerate(events) if event.informative]
    if not informative_indices:
        raise ContractError("L1 receipt lacks the registered informative event")
    first_informative = events[informative_indices[0]]
    if (
        first_informative.action != Action.INTERACT.value
        or first_informative.agent_on_switch != Color.RED.value
    ):
        raise ContractError("L1 first informative evidence is not the registered red probe")
    reader_events = events[: informative_indices[0] + 1]
    if acquisition.reader_call.serialized_input != reader_prompt(reader_events):
        raise ContractError("recorded Reader input differs from the factual event prefix")

    outcome = acquisition.reader_call.outcome
    raw = acquisition.reader_call.raw_output
    if outcome == ReaderOutcome.TIMEOUT.value:
        if (
            raw is not None
            or acquisition.reader_call.parsed_proposal is not None
            or acquisition.reader_call.verification is not None
            or acquisition.reader_call.belief_after != TypedRule.UNKNOWN.value
            or not _reader_timeout_reached_deadline(acquisition.reader_call.elapsed_seconds)
        ):
            raise ContractError("Reader timeout differs from the registered hard-deadline outcome")
        return events
    if not isinstance(raw, str):
        raise ContractError("non-timeout Reader receipt lacks raw output")
    try:
        proposal = parse_reader_output(raw)
    except ContractError:
        if outcome != ReaderOutcome.FORMAT_ERROR.value:
            raise ContractError("Reader raw format and recorded outcome disagree")
        if (
            acquisition.reader_call.parsed_proposal is not None
            or acquisition.reader_call.verification is not None
            or acquisition.reader_call.belief_after != TypedRule.UNKNOWN.value
        ):
            raise ContractError("Reader format error retained a parsed or known belief")
        return events

    if acquisition.reader_call.parsed_proposal != proposal.to_dict():
        raise ContractError("Reader parsed proposal differs from its raw output")
    belief = RuleBelief()
    verification = belief.apply(proposal, reader_events)
    expected_verification = {
        "accepted": verification.accepted,
        "mapping": verification.mapping.value,
        "reason": verification.reason,
    }
    if acquisition.reader_call.verification != expected_verification:
        raise ContractError("Reader verification differs from factual recomputation")
    expected_outcome = (
        ReaderOutcome.REJECTED
        if not verification.accepted
        else (
            ReaderOutcome.ACCEPTED_UNKNOWN
            if belief.mapping is TypedRule.UNKNOWN
            else ReaderOutcome.ACCEPTED_KNOWN
        )
    )
    if outcome != expected_outcome.value or acquisition.reader_call.belief_after != (
        belief.mapping.value
    ):
        raise ContractError("Reader outcome/belief differs from deterministic verification")
    return events


def _validate_observation(observation: PublicObservation, parsed: ParsedFrame) -> None:
    if tuple(observation.available_actions) != tuple(action.value for action in ACTIONS):
        raise InfrastructureError("public available-action contract changed")
    expected_status = "WIN" if parsed.state.terminated else "CONTINUE"
    if observation.status != expected_status:
        raise InfrastructureError("public status differs from pixel-parsed state")


def _call_reader_once(
    reader: Reader,
    events: Sequence[Event],
    before_reader_query: Callable[[], None] | None = None,
    expected_reader_prompt_sha256: str | None = None,
) -> tuple[ReaderReceipt, RuleBelief]:
    """Retain registered Reader output failures while surfacing runtime failures."""

    belief = RuleBelief()
    if (
        expected_reader_prompt_sha256 is not None
        and hashlib.sha256(system_prompt().encode("utf-8")).hexdigest()
        != expected_reader_prompt_sha256
    ):
        raise ContractError("Reader system prompt differs from the frozen Protocol C identity")
    serialized = reader_prompt(events)
    raw: str | None = None
    started = time.monotonic()
    try:
        if before_reader_query is None:
            raw = reader.generate(tuple(events))
        else:
            claimed_generate = getattr(reader, "generate_with_claim", None)
            if not callable(claimed_generate):
                raise ContractError(
                    "a pre-query claim requires a Reader with generate_with_claim support"
                )
            raw = claimed_generate(tuple(events), before_reader_query)
    except (ReaderTimeoutError, TimeoutError) as error:
        elapsed = time.monotonic() - started
        if not _reader_timeout_reached_deadline(elapsed):
            raise InfrastructureError(
                "Reader raised timeout before the registered hard deadline"
            ) from error
        belief.rejected_updates += 1
        belief.last_reason = "reader_timeout"
        return (
            ReaderReceipt(
                point="L1:after_informative_red_interact",
                serialized_input=serialized,
                raw_output=raw,
                parsed_proposal=None,
                verification=None,
                belief_before=TypedRule.UNKNOWN.value,
                belief_after=TypedRule.UNKNOWN.value,
                elapsed_seconds=elapsed,
                outcome=ReaderOutcome.TIMEOUT.value,
            ),
            belief,
        )
    except Exception as error:  # loader/device/model runtime is not a scored placeholder.
        raise InfrastructureError(f"Reader runtime failed: {type(error).__name__}") from error

    elapsed = time.monotonic() - started
    try:
        proposal = parse_reader_output(raw)
    except ContractError:
        belief.rejected_updates += 1
        belief.last_reason = "reader_format_error"
        return (
            ReaderReceipt(
                point="L1:after_informative_red_interact",
                serialized_input=serialized,
                raw_output=raw,
                parsed_proposal=None,
                verification=None,
                belief_before=TypedRule.UNKNOWN.value,
                belief_after=TypedRule.UNKNOWN.value,
                elapsed_seconds=elapsed,
                outcome=ReaderOutcome.FORMAT_ERROR.value,
            ),
            belief,
        )

    verification = belief.apply(proposal, tuple(events))
    if not verification.accepted:
        outcome = ReaderOutcome.REJECTED
    elif belief.mapping is TypedRule.UNKNOWN:
        outcome = ReaderOutcome.ACCEPTED_UNKNOWN
    else:
        outcome = ReaderOutcome.ACCEPTED_KNOWN
    return (
        ReaderReceipt(
            point="L1:after_informative_red_interact",
            serialized_input=serialized,
            raw_output=raw,
            parsed_proposal=proposal.to_dict(),
            verification={
                "accepted": verification.accepted,
                "mapping": verification.mapping.value,
                "reason": verification.reason,
            },
            belief_before=TypedRule.UNKNOWN.value,
            belief_after=belief.mapping.value,
            elapsed_seconds=elapsed,
            outcome=outcome.value,
        ),
        belief,
    )


def _public_move(spec: WorldSpec, state: WorldState, action: Action) -> WorldState:
    """Apply only mapping-independent public geometry; INTERACT is forbidden here."""

    if action not in MOVE_DELTAS:
        raise ContractError("public move adapter received a non-MOVE action")
    delta_row, delta_col = MOVE_DELTAS[action]
    destination = (state.agent[0] + delta_row, state.agent[1] + delta_col)
    if not spec.in_bounds(destination) or destination in spec.walls:
        return state
    door = spec.door_at(destination)
    if door is not None and not state.door_open(door):
        return state
    result = WorldState(
        agent=destination,
        red_door_open=state.red_door_open,
        blue_door_open=state.blue_door_open,
        terminated=destination == spec.goal,
    )
    validate_state(spec, result)
    return result


def _apply_predicted_effect(state: WorldState, effect: Consequence) -> WorldState:
    if effect is DoorEffect.NO_CHANGE:
        return state
    if effect is DoorEffect.OPEN_RED:
        return state.with_door_open(Color.RED)
    if effect is DoorEffect.OPEN_BLUE:
        return state.with_door_open(Color.BLUE)
    raise ContractError("predictor returned an unregistered consequence")


def predictor_backed_plan(
    frame: ParsedFrame,
    belief: TypedRule,
    predictor: Predictor,
) -> PlanSearchResult:
    """Complete BFS over the finite public state using learned INTERACT effects only."""

    if belief is TypedRule.UNKNOWN:
        raise ContractError("UNKNOWN may not enter the conditioned predictor")
    queue: deque[tuple[WorldState, tuple[Action, ...]]] = deque([(frame.state, ())])
    seen = {frame.state}
    requests: list[PredictorRequest] = []
    max_public_states = frame.layout.spec.grid_size**2 * 4
    while queue:
        current, path = queue.popleft()
        if current.terminated:
            return PlanSearchResult(path, tuple(requests), "PLAN_FOUND")
        for action in ACTIONS:
            if action in MOVE_DELTAS:
                candidate = _public_move(frame.layout.spec, current, action)
            else:
                predictor_frame = ParsedFrame(frame.layout, current)
                inputs = predictor_input_from_parsed_frame(
                    predictor_frame,
                    action=Action.INTERACT,
                    typed_rule=belief,
                )
                serialized = {
                    "switch_color": inputs.switch_color.value,
                    "red_door_open": inputs.red_door_open,
                    "blue_door_open": inputs.blue_door_open,
                    "action": inputs.action.value,
                    "typed_rule": inputs.typed_rule.value,
                }
                try:
                    prediction = predictor.predict(inputs)
                except ContractError:
                    # Deterministic replay uses ContractError to report that a
                    # recorded response differs from the frozen checkpoint.
                    # Preserve that validity failure instead of relabeling it
                    # as a live runtime incident.
                    raise
                except Exception as error:
                    raise InfrastructureError(
                        f"predictor runtime failed: {type(error).__name__}"
                    ) from error
                if not isinstance(prediction, Consequence):
                    requests.append(
                        PredictorRequest(
                            call_index=len(requests) + 1,
                            serialized_input=serialized,
                            prediction=None,
                            outcome="INVALID_OUTPUT",
                        )
                    )
                    return PlanSearchResult(None, tuple(requests), "PREDICTOR_INVALID_OUTPUT")
                requests.append(
                    PredictorRequest(
                        call_index=len(requests) + 1,
                        serialized_input=serialized,
                        prediction=prediction.value,
                        outcome="OK",
                    )
                )
                candidate = _apply_predicted_effect(current, prediction)
            if candidate == current or candidate in seen:
                continue
            seen.add(candidate)
            if len(seen) > max_public_states:
                raise InfrastructureError("predictor BFS exceeded the finite public state space")
            queue.append((candidate, path + (action,)))
    return PlanSearchResult(None, tuple(requests), "NO_PLAN")


def acquire_l1(
    *,
    protocol_id: str,
    c_binding_id: str,
    root: MaterializedTopologyRoot,
    mapping: SwitchMapping,
    model_seed: int,
    reader_adapter_tree_sha256: str,
    reader: Reader,
    before_reader_query: Callable[[], None] | None = None,
    expected_reader_prompt_sha256: str | None = None,
) -> AcquisitionReceipt:
    """Run one real L1 probe and one post-evidence Reader call for a paired block."""

    expected_root = materialize_protocol_c_root(root.root_id)
    if root != expected_root:
        raise ContractError("Protocol C acquisition root differs from its frozen materialization")
    _frozen_block(root.root_id, mapping, model_seed)
    if len(reader_adapter_tree_sha256) != 64:
        raise ContractError("Reader adapter tree identity must be a SHA-256 digest")
    specs = tuple(level.spec for level in root.levels)
    true_typed = _typed_mapping(mapping)
    oracle = registered_oracle_lengths(specs, true_typed)[0]
    cap = oracle * _registered_cap_multiplier()
    environment = SpecEpisodeEnv(specs)
    observation = environment.reset(mapping)
    public_parser = PublicRGBParser.registered()
    try:
        current = public_parser.parse_initial(observation.rgb_frame)
        _validate_observation(observation, current)
        if current.layout.spec != specs[0]:
            raise InfrastructureError("RGB parser did not recover the registered L1 layout")
    except InfrastructureError:
        raise
    except Exception as error:
        raise InfrastructureError(f"L1 initial parse failed: {type(error).__name__}") from error

    ledger = EventLedger()
    belief = RuleBelief()
    steps: list[AcquisitionStep] = []
    reader_receipt: ReaderReceipt | None = None
    outcome = "ACTION_CAP"
    for action_index in range(1, cap + 1):
        try:
            action = choose_action(
                specs[0],
                current.state,
                TypedRule.UNKNOWN,
                ledger.snapshot(),
                required_first_switch=Color.RED,
            )
        except Exception as error:
            raise InfrastructureError(
                f"registered L1 controller failed: {type(error).__name__}"
            ) from error
        before_observation = observation
        result = environment.step(action)
        observation = result.observation
        try:
            after = public_parser.parse(observation.rgb_frame, current.layout)
            _validate_observation(observation, after)
            event = factual_event(
                f"e{action_index:03d}", action, current, after, observation.status
            )
        except Exception as error:
            raise InfrastructureError(
                f"L1 factual transition parse failed: {type(error).__name__}"
            ) from error
        ledger.append(event)
        steps.append(
            AcquisitionStep(
                action_index=action_index,
                before_rgb_sha256=_rgb_sha256(before_observation),
                action=action.value,
                after_rgb_sha256=_rgb_sha256(observation),
                event=event.to_model_dict(),
                status=observation.status,
            )
        )
        current = after
        if reader_receipt is None and event.informative:
            if event.agent_on_switch != Color.RED.value:
                raise InfrastructureError("registered L1 acquisition did not first probe red")
            reader_receipt, belief = _call_reader_once(
                reader,
                ledger.snapshot(),
                before_reader_query,
                expected_reader_prompt_sha256,
            )
        if result.level_done:
            outcome = "WIN"
            break

    if reader_receipt is None:
        raise InfrastructureError("L1 ended without the registered informative Reader call")
    l2_hash: str | None = None
    if outcome == "WIN":
        l2_hash = _rgb_sha256(environment.advance_level())
    acquisition_id = f"c_{root.root_id}_{mapping.value}_s{model_seed}"
    return AcquisitionReceipt(
        protocol_id=protocol_id,
        c_binding_id=c_binding_id,
        acquisition_id=acquisition_id,
        root_id=root.root_id,
        split=root.split,
        transforms=root.transforms,
        mapping=mapping.value,
        model_seed=model_seed,
        reader_adapter_tree_sha256=reader_adapter_tree_sha256,
        completed_l1=outcome == "WIN",
        outcome=outcome,
        actions=len(steps),
        action_cap=cap,
        oracle_actions=oracle,
        steps=tuple(steps),
        factual_events=tuple(event.to_model_dict() for event in ledger.snapshot()),
        reader_call=reader_receipt,
        verified_typed_rule=belief.mapping.value,
        l2_initial_public_rgb_sha256=l2_hash,
    )


def _replay_acquisition(
    root: MaterializedTopologyRoot,
    mapping: SwitchMapping,
    acquisition: AcquisitionReceipt,
    parser: PublicRGBParser,
) -> tuple[SpecEpisodeEnv, PublicObservation] | None:
    specs = tuple(level.spec for level in root.levels)
    try:
        environment = SpecEpisodeEnv(specs)
        observation = environment.reset(mapping)
        current = parser.parse_initial(observation.rgb_frame)
        _validate_observation(observation, current)
        if current.layout.spec != specs[0]:
            raise InfrastructureError("L1 replay parser recovered the wrong layout")
        replayed_events: list[dict[str, Any]] = []
        replay_ledger = EventLedger()
        for expected in acquisition.steps:
            if _rgb_sha256(observation) != expected.before_rgb_sha256:
                raise InfrastructureError("L1 replay before-RGB differs from acquisition")
            action = Action(expected.action)
            expected_action = choose_action(
                specs[0],
                current.state,
                TypedRule.UNKNOWN,
                replay_ledger.snapshot(),
                required_first_switch=Color.RED,
            )
            if action is not expected_action:
                raise InfrastructureError("L1 replay action differs from the frozen controller")
            result = environment.step(action)
            after_observation = result.observation
            after = parser.parse(after_observation.rgb_frame, current.layout)
            _validate_observation(after_observation, after)
            event = factual_event(
                f"e{expected.action_index:03d}",
                action,
                current,
                after,
                after_observation.status,
            )
            if _rgb_sha256(after_observation) != expected.after_rgb_sha256:
                raise InfrastructureError("L1 replay after-RGB differs from acquisition")
            if event.to_model_dict() != expected.event:
                raise InfrastructureError("L1 replay factual event differs from acquisition")
            if expected.status != after_observation.status:
                raise InfrastructureError("L1 replay step status differs from acquisition")
            replayed_events.append(event.to_model_dict())
            replay_ledger.append(event)
            observation = after_observation
            current = after
    except InfrastructureError:
        raise
    except Exception as error:
        raise InfrastructureError(
            f"L1 deterministic replay failed: {type(error).__name__}"
        ) from error
    if tuple(replayed_events) != acquisition.factual_events:
        raise InfrastructureError("L1 replay ledger differs from acquisition")
    replay_completed = observation.status == "WIN"
    if replay_completed != acquisition.completed_l1:
        raise InfrastructureError("L1 replay completion differs from acquisition")
    if not replay_completed:
        return None
    observation = environment.advance_level()
    if _rgb_sha256(observation) != acquisition.l2_initial_public_rgb_sha256:
        raise InfrastructureError("paired arm L2 start differs from the shared acquisition")
    return environment, observation


def _first_effective_switch(decisions: Sequence[DecisionTrace]) -> str | None:
    for decision in decisions:
        event = decision.factual_event
        if event and event["observed_door_change"] != DoorEffect.NO_CHANGE.value:
            value = event["agent_on_switch"]
            return value if isinstance(value, str) else None
    return None


def _not_reached(level_id: str, cap: int, oracle: int, reason: str) -> LevelOutcome:
    return LevelOutcome(
        level_id=level_id,
        completed=False,
        outcome=f"NOT_REACHED:{reason}",
        actions=0,
        action_cap=cap,
        oracle_actions=oracle,
        penalized_normalized_cost=cap / oracle,
        first_effective_switch=None,
        predictor_request_count=0,
        predictor_backed_decisions=0,
        unknown_fallback_decisions=0,
        predictor_no_plan_fallback_decisions=0,
    )


def validate_acquisition_receipt(
    *,
    protocol_id: str,
    c_binding_id: str,
    root: MaterializedTopologyRoot,
    mapping: SwitchMapping,
    model_seed: int,
    acquisition: AcquisitionReceipt,
) -> tuple[
    TypedRule,
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[SpecEpisodeEnv, PublicObservation] | None,
]:
    """Fail closed on all L1 identities, raw Reader evidence, and cost summaries."""

    expected_root = materialize_protocol_c_root(root.root_id)
    if root != expected_root:
        raise ContractError("Protocol C trajectory root differs from its frozen materialization")
    _frozen_block(root.root_id, mapping, model_seed)
    expected_identity = (
        protocol_id,
        c_binding_id,
        f"c_{root.root_id}_{mapping.value}_s{model_seed}",
        root.root_id,
        root.split,
        root.transforms,
        mapping.value,
        model_seed,
    )
    observed_identity = (
        acquisition.protocol_id,
        acquisition.c_binding_id,
        acquisition.acquisition_id,
        acquisition.root_id,
        acquisition.split,
        acquisition.transforms,
        acquisition.mapping,
        acquisition.model_seed,
    )
    if observed_identity != expected_identity:
        raise ContractError("L1 acquisition identity differs from the requested run block")
    if acquisition.private_fields_seen_by_reader:
        raise ContractError("L1 acquisition reports private fields in the Reader input")
    events = _validate_reader_receipt(acquisition)
    if acquisition.reader_call.belief_after != acquisition.verified_typed_rule:
        raise ContractError("L1 receipt and verified belief disagree")
    try:
        verified = TypedRule(acquisition.verified_typed_rule)
    except ValueError as error:
        raise ContractError("L1 receipt contains an invalid verified typed rule") from error
    if verified not in {TypedRule.UNKNOWN, _typed_mapping(mapping)}:
        raise ContractError("L1 receipt contains a known belief contradicted by factual mapping")

    specs = tuple(level.spec for level in root.levels)
    oracle_lengths = registered_oracle_lengths(specs, _typed_mapping(mapping))
    caps = tuple(length * _registered_cap_multiplier() for length in oracle_lengths)
    if (
        acquisition.oracle_actions != oracle_lengths[0]
        or acquisition.action_cap != caps[0]
        or acquisition.actions != len(acquisition.steps)
        or acquisition.actions != len(events)
        or [step.action_index for step in acquisition.steps]
        != list(range(1, acquisition.actions + 1))
        or acquisition.completed_l1 != (acquisition.outcome == "WIN")
    ):
        raise ContractError("L1 acquisition cost/completion summary is inconsistent")
    if acquisition.completed_l1:
        if acquisition.l2_initial_public_rgb_sha256 is None:
            raise ContractError("completed L1 receipt lacks its L2 initial RGB identity")
    elif (
        acquisition.outcome != "ACTION_CAP"
        or acquisition.actions != acquisition.action_cap
        or acquisition.l2_initial_public_rgb_sha256 is not None
    ):
        raise ContractError("failed L1 receipt does not match the registered action-cap outcome")
    replay = _replay_acquisition(root, mapping, acquisition, PublicRGBParser.registered())
    return verified, oracle_lengths, caps, replay


def run_arm_from_acquisition(
    *,
    protocol_id: str,
    c_binding_id: str,
    root: MaterializedTopologyRoot,
    mapping: SwitchMapping,
    model_seed: int,
    arm: ProtocolCArm,
    acquisition: AcquisitionReceipt,
    predictor: Predictor,
    predictor_checkpoint_sha256: str,
) -> TrajectoryResult:
    """Run L2/L3 for one arm from an exactly replayed shared L1 receipt."""

    block = _frozen_block(root.root_id, mapping, model_seed)
    if arm.value not in block.arm_order:
        raise ContractError("trajectory arm is absent from its frozen run block")
    execution_order_index = block.arm_order.index(arm.value) + 1
    public_parser = PublicRGBParser.registered()
    specs = tuple(level.spec for level in root.levels)
    verified, oracle_lengths, caps, replay = validate_acquisition_receipt(
        protocol_id=protocol_id,
        c_binding_id=c_binding_id,
        root=root,
        mapping=mapping,
        model_seed=model_seed,
        acquisition=acquisition,
    )
    acquisition_hash = canonical_sha256(acquisition.to_json())
    level_outcomes: list[LevelOutcome] = []
    all_decisions: list[DecisionTrace] = []
    blocked_reason: str | None = None
    if replay is None:
        blocked_reason = f"L1:{acquisition.outcome}"
        environment: SpecEpisodeEnv | None = None
        observation: PublicObservation | None = None
    else:
        environment, observation = replay

    carried = verified
    for level_index in (2, 3):
        level_id = f"L{level_index}"
        oracle = oracle_lengths[level_index - 1]
        cap = caps[level_index - 1]
        if blocked_reason is not None:
            level_outcomes.append(_not_reached(level_id, cap, oracle, blocked_reason))
            continue
        assert environment is not None and observation is not None
        belief = carried if arm is ProtocolCArm.FULL_CARRY else TypedRule.UNKNOWN
        try:
            current = public_parser.parse_initial(observation.rgb_frame)
            _validate_observation(observation, current)
            if current.layout.spec != specs[level_index - 1]:
                raise InfrastructureError("RGB parser recovered the wrong registered layout")
        except InfrastructureError:
            raise
        except Exception as error:
            raise InfrastructureError(
                f"{level_id} initial parse failed: {type(error).__name__}"
            ) from error

        current_events: list[Event] = []
        level_decisions: list[DecisionTrace] = []
        outcome = "ACTION_CAP"
        for action_index in range(1, cap + 1):
            requests: tuple[PredictorRequest, ...] = ()
            selected_plan: tuple[Action, ...] = ()
            selected_action: Action | None = None
            source: DecisionSource
            if belief is TypedRule.UNKNOWN:
                source = DecisionSource.UNKNOWN_FALLBACK
                route_source = DecisionSource.UNKNOWN_FALLBACK
                try:
                    selected_action = choose_action(
                        current.layout.spec,
                        current.state,
                        TypedRule.UNKNOWN,
                        current_events,
                    )
                except ContractError:
                    source = DecisionSource.NO_ACTION
            else:
                search = predictor_backed_plan(current, belief, predictor)
                requests = search.requests
                if search.plan:
                    selected_plan = search.plan
                    selected_action = search.plan[0]
                    source = DecisionSource.PREDICTOR_BACKED
                    route_source = DecisionSource.PREDICTOR_BACKED
                else:
                    source = DecisionSource.PREDICTOR_NO_PLAN_FALLBACK
                    route_source = DecisionSource.PREDICTOR_NO_PLAN_FALLBACK
                    try:
                        selected_action = choose_action(
                            current.layout.spec,
                            current.state,
                            TypedRule.UNKNOWN,
                            current_events,
                        )
                    except ContractError:
                        source = DecisionSource.NO_ACTION

            before_hash = _rgb_sha256(observation)
            if selected_action is None:
                level_decisions.append(
                    DecisionTrace(
                        level_id=level_id,
                        action_index=action_index,
                        before_rgb_sha256=before_hash,
                        belief=belief.value,
                        route_source=route_source.value,
                        decision_source=source.value,
                        selected_plan=tuple(action.value for action in selected_plan),
                        selected_action=None,
                        predictor_requests=requests,
                        after_rgb_sha256=None,
                        factual_event=None,
                        status="CONTINUE",
                    )
                )
                outcome = "NO_ACTION"
                break

            before = current
            result = environment.step(selected_action)
            observation = result.observation
            try:
                after = public_parser.parse(observation.rgb_frame, current.layout)
                _validate_observation(observation, after)
                event = factual_event(
                    f"{level_id.lower()}_e{action_index:03d}",
                    selected_action,
                    before,
                    after,
                    observation.status,
                )
            except Exception as error:
                raise InfrastructureError(
                    f"{level_id} factual transition failed: {type(error).__name__}"
                ) from error
            current_events.append(event)
            decision = DecisionTrace(
                level_id=level_id,
                action_index=action_index,
                before_rgb_sha256=before_hash,
                belief=belief.value,
                route_source=route_source.value,
                decision_source=source.value,
                selected_plan=tuple(action.value for action in selected_plan),
                selected_action=selected_action.value,
                predictor_requests=requests,
                after_rgb_sha256=_rgb_sha256(observation),
                factual_event=event.to_model_dict(),
                status=observation.status,
            )
            level_decisions.append(decision)
            current = after
            if result.level_done:
                outcome = "WIN"
                break

        completed = outcome == "WIN"
        actual_actions = sum(decision.selected_action is not None for decision in level_decisions)
        request_count = sum(len(decision.predictor_requests) for decision in level_decisions)
        level_outcomes.append(
            LevelOutcome(
                level_id=level_id,
                completed=completed,
                outcome=outcome,
                actions=actual_actions,
                action_cap=cap,
                oracle_actions=oracle,
                penalized_normalized_cost=(actual_actions / oracle if completed else cap / oracle),
                first_effective_switch=_first_effective_switch(level_decisions),
                predictor_request_count=request_count,
                predictor_backed_decisions=sum(
                    decision.decision_source == DecisionSource.PREDICTOR_BACKED.value
                    for decision in level_decisions
                ),
                unknown_fallback_decisions=sum(
                    decision.route_source == DecisionSource.UNKNOWN_FALLBACK.value
                    for decision in level_decisions
                ),
                predictor_no_plan_fallback_decisions=sum(
                    decision.route_source == DecisionSource.PREDICTOR_NO_PLAN_FALLBACK.value
                    for decision in level_decisions
                ),
            )
        )
        all_decisions.extend(level_decisions)
        if not completed:
            blocked_reason = outcome
        elif level_index == 2:
            observation = environment.advance_level()

    if len(level_outcomes) != 2:
        raise InfrastructureError("Protocol C denominator did not produce L2 and L3")
    if arm is ProtocolCArm.LEVEL_RESET and any(
        decision.predictor_requests for decision in all_decisions
    ):
        raise ContractError("Level Reset called the predictor while belief was UNKNOWN")
    primary = sum(level.penalized_normalized_cost for level in level_outcomes) / 2
    row_id = f"{acquisition.acquisition_id}_{arm.value}"
    return TrajectoryResult(
        protocol_id=protocol_id,
        c_binding_id=c_binding_id,
        row_id=row_id,
        acquisition_id=acquisition.acquisition_id,
        acquisition_sha256=acquisition_hash,
        root_id=root.root_id,
        split=root.split,
        transforms=root.transforms,
        mapping=mapping.value,
        model_seed=model_seed,
        arm=arm.value,
        execution_order_index=execution_order_index,
        predictor_checkpoint_sha256=predictor_checkpoint_sha256,
        completed_all_levels=(
            acquisition.completed_l1 and all(level.completed for level in level_outcomes)
        ),
        primary_cost_l2_l3=primary,
        levels=tuple(level_outcomes),
        decisions=tuple(all_decisions),
    )


class _RecordedPredictor:
    """Replay recorded responses and optionally verify them against the frozen model."""

    def __init__(
        self,
        requests: Sequence[PredictorRequest],
        frozen_predictor: Predictor | None = None,
    ):
        self.requests = tuple(requests)
        self.cursor = 0
        self.frozen_predictor = frozen_predictor

    def predict(self, inputs: PredictorInput) -> Consequence:
        if self.cursor >= len(self.requests):
            raise ContractError("trajectory replay requires an unrecorded predictor response")
        expected = self.requests[self.cursor]
        self.cursor += 1
        serialized = {
            "switch_color": inputs.switch_color.value,
            "red_door_open": inputs.red_door_open,
            "blue_door_open": inputs.blue_door_open,
            "action": inputs.action.value,
            "typed_rule": inputs.typed_rule.value,
        }
        if expected.call_index != self.cursor or expected.serialized_input != serialized:
            raise ContractError("recorded predictor input differs during deterministic replay")
        if self.frozen_predictor is not None:
            try:
                actual = self.frozen_predictor.predict(inputs)
            except Exception as error:
                raise ContractError(
                    f"frozen predictor could not reproduce a recorded request: {type(error).__name__}"
                ) from error
            if expected.outcome == "INVALID_OUTPUT":
                if isinstance(actual, Consequence):
                    raise ContractError(
                        "recorded invalid predictor output differs from the checkpoint"
                    )
            elif not isinstance(actual, Consequence) or actual.value != expected.prediction:
                raise ContractError("recorded predictor output differs from the frozen checkpoint")
        if expected.outcome == "INVALID_OUTPUT" and expected.prediction is None:
            return object()  # type: ignore[return-value]
        if expected.outcome != "OK" or expected.prediction is None:
            raise ContractError("recorded predictor response has an invalid outcome")
        try:
            return Consequence(expected.prediction)
        except ValueError as error:
            raise ContractError("recorded predictor response is outside DoorEffect") from error


def validate_trajectory_result(
    *,
    protocol_id: str,
    c_binding_id: str,
    root: MaterializedTopologyRoot,
    mapping: SwitchMapping,
    model_seed: int,
    arm: ProtocolCArm,
    acquisition: AcquisitionReceipt,
    result: TrajectoryResult,
    predictor_checkpoint_sha256: str,
    predictor: Predictor | None = None,
) -> None:
    """Independently replay one raw trajectory and all recorded planner responses."""

    verified, oracle_lengths, caps, replay = validate_acquisition_receipt(
        protocol_id=protocol_id,
        c_binding_id=c_binding_id,
        root=root,
        mapping=mapping,
        model_seed=model_seed,
        acquisition=acquisition,
    )
    block = _frozen_block(root.root_id, mapping, model_seed)
    expected_identity = (
        protocol_id,
        c_binding_id,
        f"{acquisition.acquisition_id}_{arm.value}",
        acquisition.acquisition_id,
        canonical_sha256(acquisition.to_json()),
        root.root_id,
        root.split,
        root.transforms,
        mapping.value,
        model_seed,
        arm.value,
        block.arm_order.index(arm.value) + 1,
        predictor_checkpoint_sha256,
    )
    observed_identity = (
        result.protocol_id,
        result.c_binding_id,
        result.row_id,
        result.acquisition_id,
        result.acquisition_sha256,
        result.root_id,
        result.split,
        result.transforms,
        result.mapping,
        result.model_seed,
        result.arm,
        result.execution_order_index,
        result.predictor_checkpoint_sha256,
    )
    if observed_identity != expected_identity:
        raise ContractError("raw trajectory identity differs from its frozen run block")
    if result.prediction_written_to_fact or result.private_fields_seen_by_predictor:
        raise ContractError("raw trajectory violates the prediction/fact or private firewall")
    if tuple(level.level_id for level in result.levels) != ("L2", "L3"):
        raise ContractError("raw trajectory does not contain exactly L2 and L3")

    parser = PublicRGBParser.registered()
    if replay is None:
        environment: SpecEpisodeEnv | None = None
        observation: PublicObservation | None = None
        blocked_reason: str | None = f"L1:{acquisition.outcome}"
    else:
        environment, observation = replay
        blocked_reason = None
    all_seen_decisions: list[DecisionTrace] = []
    expected_levels: list[LevelOutcome] = []
    specs = tuple(level.spec for level in root.levels)
    for level_offset, level_index in enumerate((2, 3)):
        level_id = f"L{level_index}"
        oracle = oracle_lengths[level_index - 1]
        cap = caps[level_index - 1]
        level_decisions = tuple(
            decision for decision in result.decisions if decision.level_id == level_id
        )
        if blocked_reason is not None:
            if level_decisions:
                raise ContractError("raw trajectory continues after a failed prior level")
            expected_levels.append(_not_reached(level_id, cap, oracle, blocked_reason))
            continue
        assert environment is not None and observation is not None
        belief = verified if arm is ProtocolCArm.FULL_CARRY else TypedRule.UNKNOWN
        current = parser.parse_initial(observation.rgb_frame)
        _validate_observation(observation, current)
        if current.layout.spec != specs[level_index - 1]:
            raise ContractError("raw trajectory parser recovered the wrong frozen layout")
        current_events: list[Event] = []
        outcome = "ACTION_CAP"
        completed = False
        for decision_index, decision in enumerate(level_decisions, start=1):
            if decision.action_index != decision_index or decision_index > cap:
                raise ContractError("raw trajectory action indices or action cap differ")
            if decision.before_rgb_sha256 != _rgb_sha256(observation):
                raise ContractError("raw trajectory before-RGB differs on replay")
            if decision.belief != belief.value:
                raise ContractError("raw trajectory belief differs from the arm intervention")
            if decision.prediction_written_to_fact or decision.private_fields_seen_by_predictor:
                raise ContractError("raw decision violates the prediction/fact or private firewall")

            selected_plan: tuple[Action, ...] = ()
            selected_action: Action | None = None
            if belief is TypedRule.UNKNOWN:
                if decision.predictor_requests:
                    raise ContractError("UNKNOWN trajectory called the conditioned predictor")
                route = DecisionSource.UNKNOWN_FALLBACK
                try:
                    selected_action = choose_action(
                        current.layout.spec,
                        current.state,
                        TypedRule.UNKNOWN,
                        current_events,
                    )
                    source = route
                except ContractError:
                    source = DecisionSource.NO_ACTION
            else:
                recorded = _RecordedPredictor(decision.predictor_requests, predictor)
                search = predictor_backed_plan(current, belief, recorded)
                if recorded.cursor != len(recorded.requests) or search.requests != (
                    decision.predictor_requests
                ):
                    raise ContractError("raw predictor requests do not replay exactly")
                if search.plan:
                    selected_plan = search.plan
                    selected_action = search.plan[0]
                    route = DecisionSource.PREDICTOR_BACKED
                    source = route
                else:
                    route = DecisionSource.PREDICTOR_NO_PLAN_FALLBACK
                    try:
                        selected_action = choose_action(
                            current.layout.spec,
                            current.state,
                            TypedRule.UNKNOWN,
                            current_events,
                        )
                        source = route
                    except ContractError:
                        source = DecisionSource.NO_ACTION
            if (
                decision.route_source != route.value
                or decision.decision_source != source.value
                or decision.selected_plan != tuple(action.value for action in selected_plan)
                or decision.selected_action
                != (None if selected_action is None else selected_action.value)
            ):
                raise ContractError("raw decision does not match deterministic planner replay")

            if selected_action is None:
                if (
                    decision.after_rgb_sha256 is not None
                    or decision.factual_event is not None
                    or decision.status != "CONTINUE"
                    or decision_index != len(level_decisions)
                ):
                    raise ContractError("raw NO_ACTION decision has a factual successor")
                outcome = "NO_ACTION"
                break
            before = current
            step_result = environment.step(selected_action)
            observation = step_result.observation
            after = parser.parse(observation.rgb_frame, current.layout)
            _validate_observation(observation, after)
            event = factual_event(
                f"{level_id.lower()}_e{decision_index:03d}",
                selected_action,
                before,
                after,
                observation.status,
            )
            if (
                decision.after_rgb_sha256 != _rgb_sha256(observation)
                or decision.factual_event != event.to_model_dict()
                or decision.status != observation.status
            ):
                raise ContractError("raw factual transition differs on replay")
            current_events.append(event)
            current = after
            if step_result.level_done:
                if decision_index != len(level_decisions):
                    raise ContractError("raw trajectory continues after level WIN")
                completed = True
                outcome = "WIN"
                break
        else:
            if len(level_decisions) != cap:
                raise ContractError("raw reachable level stopped before a registered outcome")

        actions = sum(decision.selected_action is not None for decision in level_decisions)
        expected_level = LevelOutcome(
            level_id=level_id,
            completed=completed,
            outcome=outcome,
            actions=actions,
            action_cap=cap,
            oracle_actions=oracle,
            penalized_normalized_cost=actions / oracle if completed else cap / oracle,
            first_effective_switch=_first_effective_switch(level_decisions),
            predictor_request_count=sum(
                len(decision.predictor_requests) for decision in level_decisions
            ),
            predictor_backed_decisions=sum(
                decision.route_source == DecisionSource.PREDICTOR_BACKED.value
                for decision in level_decisions
            ),
            unknown_fallback_decisions=sum(
                decision.route_source == DecisionSource.UNKNOWN_FALLBACK.value
                for decision in level_decisions
            ),
            predictor_no_plan_fallback_decisions=sum(
                decision.route_source == DecisionSource.PREDICTOR_NO_PLAN_FALLBACK.value
                for decision in level_decisions
            ),
        )
        if result.levels[level_offset] != expected_level:
            raise ContractError("raw level summary differs from deterministic replay")
        expected_levels.append(expected_level)
        all_seen_decisions.extend(level_decisions)
        if not completed:
            blocked_reason = outcome
        elif level_index == 2:
            observation = environment.advance_level()

    if tuple(all_seen_decisions) != result.decisions:
        raise ContractError("raw trajectory decisions are missing, duplicated, or reordered")
    if tuple(expected_levels) != result.levels:
        raise ContractError("raw trajectory level summaries differ from deterministic replay")
    expected_completed = acquisition.completed_l1 and all(
        level.completed for level in expected_levels
    )
    expected_primary = sum(level.penalized_normalized_cost for level in expected_levels) / 2
    if result.completed_all_levels != expected_completed or not math.isclose(
        result.primary_cost_l2_l3, expected_primary, rel_tol=0, abs_tol=1e-12
    ):
        raise ContractError("raw trajectory primary outcome differs from replayed levels")


def run_protocol_c_pair(
    *,
    protocol_id: str,
    c_binding_id: str,
    root: MaterializedTopologyRoot,
    mapping: SwitchMapping,
    model_seed: int,
    reader: Reader,
    reader_adapter_tree_sha256: str,
    predictor: Predictor,
    predictor_checkpoint_sha256: str,
) -> tuple[AcquisitionReceipt, tuple[TrajectoryResult, TrajectoryResult]]:
    """Create one shared L1 receipt, then run the two registered paired arms."""

    block = _frozen_block(root.root_id, mapping, model_seed)
    arm_order = tuple(ProtocolCArm(value) for value in block.arm_order)
    acquisition = acquire_l1(
        protocol_id=protocol_id,
        c_binding_id=c_binding_id,
        root=root,
        mapping=mapping,
        model_seed=model_seed,
        reader_adapter_tree_sha256=reader_adapter_tree_sha256,
        reader=reader,
    )
    rows = tuple(
        run_arm_from_acquisition(
            protocol_id=protocol_id,
            c_binding_id=c_binding_id,
            root=root,
            mapping=mapping,
            model_seed=model_seed,
            arm=arm,
            acquisition=acquisition,
            predictor=predictor,
            predictor_checkpoint_sha256=predictor_checkpoint_sha256,
        )
        for arm in arm_order
    )
    return acquisition, rows  # execution order is the frozen randomized arm order.


__all__ = [
    "AcquisitionReceipt",
    "DecisionSource",
    "InfrastructureError",
    "LevelOutcome",
    "PlanSearchResult",
    "ProtocolCArm",
    "ReaderOutcome",
    "TrajectoryResult",
    "acquire_l1",
    "canonical_sha256",
    "predictor_backed_plan",
    "run_arm_from_acquisition",
    "run_protocol_c_pair",
]
