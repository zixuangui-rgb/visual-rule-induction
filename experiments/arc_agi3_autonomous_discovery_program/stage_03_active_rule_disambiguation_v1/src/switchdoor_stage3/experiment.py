"""Deterministic real-RGB runner and server-side trajectory replay."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from switchdoor_ab.contracts import ContractError, EventLedger
from switchdoor_ab.environment import PublicObservation, SpecEpisodeEnv
from switchdoor_ab.experiment_a import factual_event
from switchdoor_ab.experiment_b import Predictor
from switchdoor_ab.parser import ParsedFrame, PublicRGBParser
from switchdoor_ab.planning import movement_plan
from switchdoor_three_level.model import Action, Rule, SwitchMapping
from switchdoor_three_level.solver import shortest_plan

from .belief import HypothesisBelief
from .config import canonical_json_bytes, load_config
from .planning import (
    PredictorRequest,
    PredictorRuntimeError,
    assess_red_probe,
    predictor_backed_plan,
    public_fallback_action,
)
from .topology import ARMS, Stage3RunBlock, build_run_schedule, materialize_stage3_root


class InfrastructureError(RuntimeError):
    """A formal predictor/runtime phase did not produce a scientific row."""


TRAJECTORY_FIELDS = frozenset(
    {
        "schema",
        "protocol_id",
        "scientific_binding_id",
        "trajectory_id",
        "block_id",
        "root_id",
        "source_candidate_position",
        "mapping",
        "model_seed",
        "predictor_checkpoint_sha256",
        "initial_commit",
        "arm",
        "execution_order_index",
        "levels",
        "completed_episode",
        "primary_total_penalized_actions",
        "secondary_oracle_normalized_cost",
        "wrong_initial_commitment",
        "recovered_after_wrong_commitment",
        "final_belief",
        "prediction_written_to_fact_or_belief",
        "private_fields_seen_by_controller",
    }
)
LEVEL_FIELDS = frozenset(
    {
        "level_id",
        "completed",
        "outcome",
        "actions",
        "action_cap",
        "oracle_actions",
        "penalized_actions",
        "normalized_cost",
        "informative_probe_executed",
        "probe_assessment",
        "singleton_belief_at_end",
        "predictor_requests",
        "invalid_predictor_outputs",
        "fallback_decisions",
        "traces",
    }
)
TRACE_FIELDS = frozenset(
    {
        "step_index",
        "before_rgb_sha256",
        "after_rgb_sha256",
        "before_state",
        "after_state",
        "action",
        "decision_source",
        "decision_reason",
        "predictor_requests",
        "event",
        "belief_before",
        "belief_after",
    }
)
REQUEST_FIELDS = frozenset({"call_site", "serialized_input", "outcome", "prediction"})


def _rgb_sha256(observation: PublicObservation) -> str:
    return hashlib.sha256(observation.rgb_frame).hexdigest()


def _registered_block(root_id: str, mapping: SwitchMapping, seed: int) -> Stage3RunBlock:
    matches = [
        block
        for block in build_run_schedule()
        if block.root_id == root_id and block.mapping is mapping and block.model_seed == seed
    ]
    if len(matches) != 1:
        raise ContractError("trajectory identity is absent or duplicated in the frozen schedule")
    return matches[0]


def _validate_observation(observation: PublicObservation, frame: ParsedFrame) -> None:
    if set(observation.__dataclass_fields__) != {
        "rgb_frame",
        "available_actions",
        "status",
        "previous_action",
    }:
        raise ContractError("public observation field firewall changed")
    if observation.status != ("WIN" if frame.state.terminated else "CONTINUE"):
        raise ContractError("public status differs from the RGB-parsed state")
    if observation.available_actions != (
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    ):
        raise ContractError("available action contract changed")


def _request_dicts(requests: Sequence[PredictorRequest]) -> list[dict[str, Any]]:
    return [request.to_dict() for request in requests]


def _not_reached(level_id: str, oracle: int, cap: int, reason: str) -> dict[str, Any]:
    return {
        "level_id": level_id,
        "completed": False,
        "outcome": f"NOT_REACHED:{reason}",
        "actions": 0,
        "action_cap": cap,
        "oracle_actions": oracle,
        "penalized_actions": cap,
        "normalized_cost": cap / oracle,
        "informative_probe_executed": False,
        "probe_assessment": None,
        "singleton_belief_at_end": False,
        "predictor_requests": 0,
        "invalid_predictor_outputs": 0,
        "fallback_decisions": 0,
        "traces": [],
    }


def _movement_to_goal(frame: ParsedFrame) -> Action:
    route = movement_plan(frame.layout.spec, frame.state, frame.layout.spec.goal)
    if route is None or not route:
        raise ContractError("public diagnostic route to goal is missing")
    return route[0]


def _choose_diagnostic_action(
    frame: ParsedFrame,
    arm: str,
    predictor: Predictor,
    *,
    probe_assessed: bool,
) -> tuple[Action, str, str, tuple[PredictorRequest, ...], bool, dict[str, Any] | None]:
    at_red = frame.state.agent == frame.layout.spec.red_switch
    if arm == "active_multi_belief" and at_red and not probe_assessed:
        assessment = assess_red_probe(frame, predictor)
        summary = {
            "informative": assessment.informative,
            "reason": assessment.reason,
            "predictions": [request.prediction for request in assessment.requests],
        }
        if assessment.informative:
            return (
                Action.INTERACT,
                "ACTIVE_DIAGNOSTIC_PROBE",
                assessment.reason,
                assessment.requests,
                True,
                summary,
            )
        return (
            _movement_to_goal(frame),
            "ACTIVE_DIAGNOSTIC_DECLINED",
            assessment.reason,
            assessment.requests,
            True,
            summary,
        )
    return (
        _movement_to_goal(frame),
        "PUBLIC_DIRECT_GOAL",
        "REGISTERED_SKIP_OR_CONTINUE",
        (),
        probe_assessed,
        None,
    )


def _choose_execution_action(
    frame: ParsedFrame,
    belief: HypothesisBelief,
    level_events: Sequence[Any],
    predictor: Predictor,
) -> tuple[Action, str, str, tuple[PredictorRequest, ...]]:
    planning_rule = belief.planning_rule
    if planning_rule is not None:
        result = predictor_backed_plan(frame, planning_rule, predictor)
        if result.plan:
            return result.plan[0], "PREDICTOR_BACKED", result.reason, result.requests
        return (
            public_fallback_action(frame, level_events),
            "PUBLIC_FALLBACK",
            result.reason,
            result.requests,
        )
    return (
        public_fallback_action(frame, level_events),
        "PUBLIC_FALLBACK",
        "NO_FACTUAL_SINGLETON",
        (),
    )


def run_arm(
    *,
    scientific_binding_id: str,
    root_id: str,
    mapping: SwitchMapping,
    model_seed: int,
    arm: str,
    execution_order_index: int,
    predictor: Predictor,
    predictor_checkpoint_sha256: str,
) -> dict[str, Any]:
    """Run one frozen arm; true mapping is passed only to the environment and scorer."""

    config = load_config()
    if not isinstance(scientific_binding_id, str) or len(scientific_binding_id) != 64:
        raise ContractError("scientific_binding_id must be a SHA-256 digest")
    if arm not in ARMS:
        raise ContractError("unknown Stage 3 arm")
    if execution_order_index not in {1, 2}:
        raise ContractError("execution_order_index must be 1 or 2")
    if not isinstance(predictor_checkpoint_sha256, str) or len(predictor_checkpoint_sha256) != 64:
        raise ContractError("predictor checkpoint identity is malformed")
    block = _registered_block(root_id, mapping, model_seed)
    if block.arm_order[execution_order_index - 1] != arm:
        raise ContractError("arm execution order differs from the frozen schedule")

    root = materialize_stage3_root(root_id)
    specs = tuple(level.spec for level in root.levels)
    env = SpecEpisodeEnv(specs)
    parser = PublicRGBParser.registered()
    observation = env.reset(mapping)
    belief = (
        HypothesisBelief.active()
        if arm == "active_multi_belief"
        else HypothesisBelief.reactive(block.initial_commit)
    )
    ledger = EventLedger()
    levels: list[dict[str, Any]] = []
    wrong_commit = block.initial_commit.value != mapping.value.upper()
    recovered_wrong = False
    episode_failed = False
    level_names = tuple(config["population"]["levels"])
    cap_multiplier = int(config["design"]["action_cap"]["multiplier"])

    for level_index, (level_name, spec) in enumerate(zip(level_names, specs, strict=True)):
        oracle_plan = shortest_plan(spec, Rule(mapping))
        if oracle_plan is None or not oracle_plan:
            raise ContractError("registered scorer received an unsolvable level")
        oracle = len(oracle_plan)
        cap = cap_multiplier * oracle
        if episode_failed:
            levels.append(_not_reached(level_name, oracle, cap, "PRIOR_LEVEL_FAILED"))
            continue

        frame = parser.parse_initial(observation.rgb_frame)
        _validate_observation(observation, frame)
        level_events: list[Any] = []
        traces: list[dict[str, Any]] = []
        probe_assessed = False
        probe_summary: dict[str, Any] | None = None
        informative_probe = False
        invalid_predictions = 0
        fallback_decisions = 0
        predictor_requests = 0
        completed = False

        for step_index in range(1, cap + 1):
            before = frame
            belief_before = belief.snapshot()
            try:
                if level_index == 0:
                    (
                        action,
                        decision_source,
                        decision_reason,
                        requests,
                        probe_assessed,
                        current_probe_summary,
                    ) = _choose_diagnostic_action(
                        frame,
                        arm,
                        predictor,
                        probe_assessed=probe_assessed,
                    )
                    if current_probe_summary is not None:
                        probe_summary = current_probe_summary
                else:
                    action, decision_source, decision_reason, requests = _choose_execution_action(
                        frame, belief, level_events, predictor
                    )
            except PredictorRuntimeError as error:
                raise InfrastructureError(str(error)) from error

            predictor_requests += len(requests)
            invalid_predictions += sum(request.outcome != "OK" for request in requests)
            fallback_decisions += int(decision_source == "PUBLIC_FALLBACK")
            before_hash = _rgb_sha256(observation)
            result = env.step(action)
            after_observation = result.observation
            after = parser.parse(after_observation.rgb_frame, before.layout)
            _validate_observation(after_observation, after)
            event = factual_event(
                f"{block.block_id}:{arm}:{level_name}:{step_index}",
                action,
                before,
                after,
                after_observation.status,
            )
            ledger.append(event)
            level_events.append(event)
            prior_commitment = belief.committed
            belief.update_from_real_event(event)
            if (
                wrong_commit
                and prior_commitment is not None
                and belief.committed is not prior_commitment
            ):
                recovered_wrong = True
            if decision_source == "ACTIVE_DIAGNOSTIC_PROBE" and event.informative:
                informative_probe = True
            traces.append(
                {
                    "step_index": step_index,
                    "before_rgb_sha256": before_hash,
                    "after_rgb_sha256": _rgb_sha256(after_observation),
                    "before_state": before.state.to_dict(),
                    "after_state": after.state.to_dict(),
                    "action": action.value,
                    "decision_source": decision_source,
                    "decision_reason": decision_reason,
                    "predictor_requests": _request_dicts(requests),
                    "event": event.to_model_dict(),
                    "belief_before": belief_before,
                    "belief_after": belief.snapshot(),
                }
            )
            observation = after_observation
            frame = after
            if result.level_done:
                completed = True
                break

        actions = len(traces)
        penalized = actions if completed else cap
        levels.append(
            {
                "level_id": level_name,
                "completed": completed,
                "outcome": "WIN" if completed else "ACTION_CAP",
                "actions": actions,
                "action_cap": cap,
                "oracle_actions": oracle,
                "penalized_actions": penalized,
                "normalized_cost": penalized / oracle,
                "informative_probe_executed": informative_probe,
                "probe_assessment": probe_summary,
                "singleton_belief_at_end": belief.singleton is not None,
                "predictor_requests": predictor_requests,
                "invalid_predictor_outputs": invalid_predictions,
                "fallback_decisions": fallback_decisions,
                "traces": traces,
            }
        )
        if not completed:
            episode_failed = True
        elif level_index < len(specs) - 1:
            observation = env.advance_level()

    total_penalized = sum(int(level["penalized_actions"]) for level in levels)
    total_oracle = sum(int(level["oracle_actions"]) for level in levels)
    result = {
        "schema": "switchdoor-stage3-trajectory-v1",
        "protocol_id": config["protocol_id"],
        "scientific_binding_id": scientific_binding_id,
        "trajectory_id": f"{block.block_id}:{arm}",
        "block_id": block.block_id,
        "root_id": root_id,
        "source_candidate_position": block.candidate_position,
        "mapping": mapping.value,
        "model_seed": model_seed,
        "predictor_checkpoint_sha256": predictor_checkpoint_sha256,
        "initial_commit": block.initial_commit.value,
        "arm": arm,
        "execution_order_index": execution_order_index,
        "levels": levels,
        "completed_episode": all(level["completed"] for level in levels),
        "primary_total_penalized_actions": total_penalized,
        "secondary_oracle_normalized_cost": total_penalized / total_oracle,
        "wrong_initial_commitment": wrong_commit if arm == "reactive_single_commit" else False,
        "recovered_after_wrong_commitment": (
            recovered_wrong if arm == "reactive_single_commit" and wrong_commit else False
        ),
        "final_belief": belief.snapshot(),
        "prediction_written_to_fact_or_belief": False,
        "private_fields_seen_by_controller": [],
    }
    validate_trajectory_shape(result)
    return result


def run_pair(
    *,
    scientific_binding_id: str,
    block: Stage3RunBlock,
    predictor: Predictor,
    predictor_checkpoint_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = tuple(
        run_arm(
            scientific_binding_id=scientific_binding_id,
            root_id=block.root_id,
            mapping=block.mapping,
            model_seed=block.model_seed,
            arm=arm,
            execution_order_index=index,
            predictor=predictor,
            predictor_checkpoint_sha256=predictor_checkpoint_sha256,
        )
        for index, arm in enumerate(block.arm_order, start=1)
    )
    return rows  # type: ignore[return-value]


def validate_trajectory_shape(value: Mapping[str, Any]) -> dict[str, Any]:
    if set(value) != TRAJECTORY_FIELDS:
        raise ContractError("trajectory has missing or extra fields")
    if value.get("schema") != "switchdoor-stage3-trajectory-v1":
        raise ContractError("trajectory schema changed")
    if value.get("protocol_id") != load_config()["protocol_id"]:
        raise ContractError("trajectory protocol_id changed")
    levels = value.get("levels")
    if not isinstance(levels, list) or len(levels) != 3:
        raise ContractError("trajectory must contain exactly three levels")
    if [level.get("level_id") for level in levels if isinstance(level, Mapping)] != [
        "diagnostic",
        "execution_1",
        "execution_2",
    ]:
        raise ContractError("trajectory level order changed")
    for level in levels:
        if not isinstance(level, Mapping) or set(level) != LEVEL_FIELDS:
            raise ContractError("level row has missing or extra fields")
        traces = level.get("traces")
        if not isinstance(traces, list):
            raise ContractError("level traces must be an array")
        for trace in traces:
            if not isinstance(trace, Mapping) or set(trace) != TRACE_FIELDS:
                raise ContractError("step trace has missing or extra fields")
            requests = trace.get("predictor_requests")
            if not isinstance(requests, list) or any(
                not isinstance(request, Mapping) or set(request) != REQUEST_FIELDS
                for request in requests
            ):
                raise ContractError("predictor request trace is malformed")
    if value.get("prediction_written_to_fact_or_belief") is not False:
        raise ContractError("prediction contaminated factual state")
    if value.get("private_fields_seen_by_controller") != []:
        raise ContractError("controller received private fields")
    return dict(value)


def validate_trajectory_replay(
    value: Mapping[str, Any],
    *,
    predictor: Predictor,
    expected_binding_id: str,
    expected_checkpoint_sha256: str,
) -> None:
    row = validate_trajectory_shape(value)
    try:
        mapping = SwitchMapping(str(row["mapping"]))
        seed = int(row["model_seed"])
        arm = str(row["arm"])
        order = int(row["execution_order_index"])
    except (TypeError, ValueError) as error:
        raise ContractError("trajectory identity is malformed") from error
    if row["scientific_binding_id"] != expected_binding_id:
        raise ContractError("trajectory binding differs from the freeze")
    if row["predictor_checkpoint_sha256"] != expected_checkpoint_sha256:
        raise ContractError("trajectory checkpoint differs from the frozen seed")
    replayed = run_arm(
        scientific_binding_id=expected_binding_id,
        root_id=str(row["root_id"]),
        mapping=mapping,
        model_seed=seed,
        arm=arm,
        execution_order_index=order,
        predictor=predictor,
        predictor_checkpoint_sha256=expected_checkpoint_sha256,
    )
    if canonical_json_bytes(replayed) != canonical_json_bytes(row):
        raise ContractError("trajectory differs from deterministic raw transition replay")


__all__ = [
    "InfrastructureError",
    "run_arm",
    "run_pair",
    "validate_trajectory_replay",
    "validate_trajectory_shape",
]
