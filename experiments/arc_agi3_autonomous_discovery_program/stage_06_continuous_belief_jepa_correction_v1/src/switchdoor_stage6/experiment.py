"""Reference continuous RGB -> fact -> belief -> JEPA -> real-action loop."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from switchdoor_ab.contracts import Event, EventLedger, TypedRule
from switchdoor_ab.environment import PublicObservation, SpecEpisodeEnv
from switchdoor_ab.experiment_a import factual_event
from switchdoor_ab.parser import ParsedFrame, PublicRGBParser
from switchdoor_ab.planning import choose_action, movement_plan, shortest_plan_from_state
from switchdoor_stage5.belief import UNKNOWN_TOKEN, VerifiedRuleToken, call_reader_once
from switchdoor_stage5.bridge import FrozenJepaDecisionBridge
from switchdoor_three_level.model import Action, Rule, SwitchMapping
from switchdoor_three_level.solver import shortest_plan

from .belief import ClosedRuleBelief
from .config import load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields
from .design import ARMS, FormalBlock
from .journals import DecisionJournal, registered_query_id
from .planner import (
    chosen_action,
    decide_multi_belief,
    paired_blind_receipt,
)
from .population import materialize_stage6_root

TRAJECTORY_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_binding_id",
    "trajectory_id",
    "block_id",
    "root_id",
    "mapping",
    "lineage_id",
    "reader_seed",
    "prior_stratum",
    "prior_top_rule",
    "arm",
    "execution_order_index",
    "levels",
    "completed_episode",
    "primary_total_penalized_actions",
    "wrong_skew_initial_commitment",
    "recovered_after_wrong_commitment",
    "first_post_update_action_diverged_from_blocked",
    "final_belief",
    "prediction_written_to_fact_or_belief",
    "private_fields_seen_by_controller",
    "optimizer_updates",
}
LEVEL_FIELDS = {
    "level_id",
    "completed",
    "outcome",
    "actions",
    "action_cap",
    "oracle_actions",
    "penalized_actions",
    "reader_call_count",
    "reader_outcome_counts",
    "accepted_update_count",
    "grounded_correct_update_count",
    "informative_probe_executed",
    "jepa_decisions",
    "jepa_invalid_outputs",
    "fallback_decisions",
    "conditioned_vs_blind_action_changed",
    "belief_at_start",
    "belief_at_end",
    "traces",
}
TRACE_FIELDS = {
    "step_index",
    "before_rgb_sha256",
    "after_rgb_sha256",
    "action",
    "decision_source",
    "decision_reason",
    "decision_receipt",
    "blind_decision_receipt",
    "conditioned_vs_blind_action_changed",
    "decision_key_sha256",
    "decision_leaf_sha256",
    "event",
    "belief_before",
    "belief_after",
    "reader_receipt",
    "prediction_written_to_fact_or_belief",
    "private_fields_seen_by_controller",
}
READER_OUTCOMES = (
    "accepted_known",
    "accepted_unknown",
    "rejected",
    "format_error",
    "timeout",
    "accepted_known_blocked",
)
ORACLE_PRIVATE_FIELDS = ("environment_mapping_via_oracle_belief",)


def _sha(observation: PublicObservation) -> str:
    return hashlib.sha256(observation.rgb_frame).hexdigest()


def _typed(value: str) -> TypedRule:
    try:
        return TypedRule(value)
    except ValueError as exc:
        raise ContractError("block contains an unregistered typed rule") from exc


def _mapping(value: str) -> SwitchMapping:
    try:
        return SwitchMapping(value)
    except ValueError as exc:
        raise ContractError("block contains an unregistered environment mapping") from exc


def _belief_for_arm(block: FormalBlock, arm: str) -> ClosedRuleBelief:
    top = _typed(block.prior_top_rule)
    if arm == "oracle_singleton_jepa":
        mapping = _mapping(block.mapping)
        return ClosedRuleBelief.oracle(
            TypedRule.SAME_COLOR if mapping is SwitchMapping.SAME_COLOR else TypedRule.CROSS_COLOR
        )
    belief = ClosedRuleBelief.controlled(prior_stratum=block.prior_stratum, top_rule=top)
    if arm == "reactive_map_jepa":
        weights = (1.0, 0.0) if top is TypedRule.SAME_COLOR else (0.0, 1.0)
        return ClosedRuleBelief(block.prior_stratum, weights, top)
    return belief


def _verified_token(belief: ClosedRuleBelief) -> VerifiedRuleToken:
    if belief.verified_rule is None:
        return UNKNOWN_TOKEN
    return VerifiedRuleToken(
        belief.verified_rule,
        "qwen_verified",
        belief.verified_event_ids,
        belief.verification_receipt_sha256,
    )


def _validate_public(observation: PublicObservation, frame: ParsedFrame) -> None:
    if set(observation.__dataclass_fields__) != {
        "rgb_frame",
        "available_actions",
        "status",
        "previous_action",
    }:
        raise ContractError("public observation firewall changed")
    if observation.status != ("WIN" if frame.state.terminated else "CONTINUE"):
        raise ContractError("RGB parser and public status disagree")
    if observation.available_actions != tuple(load_config()["jepa"]["action_order"]):
        raise ContractError("available action order differs from the frozen JEPA interface")


def _choice_state(frame: ParsedFrame) -> bool:
    """Identify a rule-dependent fork without using belief or private truth."""

    if movement_plan(frame.layout.spec, frame.state, frame.layout.spec.goal):
        return False
    first_actions: list[Action | None] = []
    for rule in (TypedRule.SAME_COLOR, TypedRule.CROSS_COLOR):
        plan = shortest_plan_from_state(frame.layout.spec, frame.state, rule)
        first_actions.append(None if not plan else plan[0])
    return first_actions[0] != first_actions[1] and any(
        action is not None for action in first_actions
    )


def _public_geometry_action(
    frame: ParsedFrame, level_events: Sequence[Event]
) -> tuple[Action, str, str]:
    """Take only a goal route or prefix shared by both catalog rules."""

    direct = movement_plan(frame.layout.spec, frame.state, frame.layout.spec.goal)
    if direct:
        return direct[0], "PUBLIC_GEOMETRY", "VISIBLE_GOAL_ROUTE"
    plans = tuple(
        shortest_plan_from_state(frame.layout.spec, frame.state, rule)
        for rule in (TypedRule.SAME_COLOR, TypedRule.CROSS_COLOR)
    )
    first_actions = tuple(None if not plan else plan[0] for plan in plans)
    if first_actions[0] is not None and first_actions[0] is first_actions[1]:
        return first_actions[0], "PUBLIC_GEOMETRY", "CATALOG_SHARED_ROUTE_PREFIX"
    if first_actions[0] != first_actions[1] and any(action is not None for action in first_actions):
        raise ContractError("rule-dependent action bypassed the registered JEPA interface")
    return (
        choose_action(frame.layout.spec, frame.state, TypedRule.UNKNOWN, level_events),
        "PUBLIC_FALLBACK",
        "NO_VALID_CATALOG_ROUTE",
    )


def _decision_key(
    *,
    block: FormalBlock,
    arm: str,
    level_index: int,
    step_index: int,
    observation: PublicObservation,
    belief: ClosedRuleBelief,
) -> dict[str, Any]:
    return {
        "protocol_id": load_config()["protocol_id"],
        "block_id": block.block_id,
        "arm": arm,
        "level_index": level_index,
        "step_index": step_index,
        "lineage_id": block.lineage_id,
        "current_frame_sha256": _sha(observation),
        "belief_sha256": canonical_sha256(belief.snapshot()),
    }


def _jepa_action(
    *,
    bridge: FrozenJepaDecisionBridge,
    encoder: Callable[[bytes], Any],
    observation: PublicObservation,
    belief: ClosedRuleBelief,
    diagnostic_probe: bool,
) -> tuple[Action | None, dict[str, Any], dict[str, Any], bool]:
    latent = encoder(observation.rgb_frame)
    receipt = decide_multi_belief(bridge, latent, belief)
    blind = paired_blind_receipt(bridge, latent)
    influence = (
        receipt.chosen_action is not None
        and blind.chosen_action is not None
        and receipt.chosen_action != blind.chosen_action
    )
    action = chosen_action(receipt)
    if diagnostic_probe:
        action = Action.INTERACT if receipt.interact_predictions_disagree else None
    return action, receipt.to_dict(), blind.to_dict(), influence


def _not_reached(
    level_id: str, oracle_actions: int, action_cap: int, belief: ClosedRuleBelief
) -> dict[str, Any]:
    return {
        "level_id": level_id,
        "completed": False,
        "outcome": "NOT_REACHED:PRIOR_LEVEL_FAILED",
        "actions": 0,
        "action_cap": action_cap,
        "oracle_actions": oracle_actions,
        "penalized_actions": action_cap,
        "reader_call_count": 0,
        "reader_outcome_counts": {key: 0 for key in READER_OUTCOMES},
        "accepted_update_count": 0,
        "grounded_correct_update_count": 0,
        "informative_probe_executed": False,
        "jepa_decisions": 0,
        "jepa_invalid_outputs": 0,
        "fallback_decisions": 0,
        "conditioned_vs_blind_action_changed": False,
        "belief_at_start": belief.snapshot(),
        "belief_at_end": belief.snapshot(),
        "traces": [],
    }


def run_trajectory(
    *,
    scientific_binding_id: str,
    block: FormalBlock,
    arm: str,
    execution_order_index: int,
    reader: Any | None,
    bridge: FrozenJepaDecisionBridge,
    encoder: Callable[[bytes], Any],
    token_counter: Callable[[Sequence[Event]], int] | None,
    decision_journal: DecisionJournal,
) -> dict[str, Any]:
    """Run one engine clone; private mapping enters only the registered oracle arm."""

    if len(scientific_binding_id) != 64 or arm not in ARMS:
        raise ContractError("trajectory identity is outside the frozen Stage 6 schedule")
    if block.arm_order[execution_order_index - 1] != arm:
        raise ContractError("arm execution order differs from the formal schedule")
    if arm != "oracle_singleton_jepa" and reader is None:
        raise ContractError("non-oracle Stage 6 arm requires the frozen Reader")
    mapping = _mapping(block.mapping)
    private_fields = list(ORACLE_PRIVATE_FIELDS) if arm == "oracle_singleton_jepa" else []
    materialized = materialize_stage6_root(block.root_id)
    specs = tuple(level.spec for level in materialized.levels)
    env = SpecEpisodeEnv(specs)
    parser = PublicRGBParser.registered()
    observation = env.reset(mapping)
    belief = _belief_for_arm(block, arm)
    ledger = EventLedger()
    all_events: list[Event] = []
    levels: list[dict[str, Any]] = []
    failed = False
    recovered = False
    first_accepted_decisive_seen = False
    reader_attempted = False
    wrong_skew = block.prior_stratum == "skew" and block.prior_top_rule != mapping.value.upper()

    for level_index, (level_id, spec) in enumerate(
        zip(load_config()["population"]["levels"], specs, strict=True)
    ):
        oracle_plan = shortest_plan(spec, Rule(mapping))
        if oracle_plan is None or not oracle_plan:
            raise ContractError("registered Stage 6 level is unsolvable")
        oracle_actions = len(oracle_plan)
        action_cap = int(load_config()["design"]["action_cap"]["multiplier"]) * oracle_actions
        if failed:
            levels.append(_not_reached(level_id, oracle_actions, action_cap, belief))
            continue
        frame = parser.parse_initial(observation.rgb_frame)
        _validate_public(observation, frame)
        level_events: list[Event] = []
        traces: list[dict[str, Any]] = []
        reader_counts: Counter[str] = Counter()
        accepted_updates = 0
        grounded_correct = 0
        jepa_decisions = 0
        jepa_invalid = 0
        fallbacks = 0
        influence_count = 0
        informative_probe = False
        probe_assessed = False
        start_belief = belief.snapshot()
        completed = False

        for step_index in range(1, action_cap + 1):
            before = frame
            belief_before = belief.snapshot()
            key = _decision_key(
                block=block,
                arm=arm,
                level_index=level_index,
                step_index=step_index,
                observation=observation,
                belief=belief,
            )
            stored = decision_journal.lookup(key)
            if stored is not None:
                decision = stored
            else:
                decision_receipt: dict[str, Any] | None = None
                blind_decision_receipt: dict[str, Any] | None = None
                influence = False
                at_diagnostic_probe = (
                    level_index == 0
                    and frame.state.agent == frame.layout.spec.red_switch
                    and not probe_assessed
                    and arm
                    in {
                        "online_multi_belief_jepa",
                        "reader_update_blocked_multi_belief_jepa",
                    }
                )
                if at_diagnostic_probe:
                    probe_assessed = True
                    selected, decision_receipt, blind_decision_receipt, influence = _jepa_action(
                        bridge=bridge,
                        encoder=encoder,
                        observation=observation,
                        belief=belief,
                        diagnostic_probe=True,
                    )
                    if selected is None:
                        route = movement_plan(
                            frame.layout.spec, frame.state, frame.layout.spec.goal
                        )
                        if not route:
                            raise ContractError("diagnostic direct route disappeared")
                        selected = route[0]
                        source = "JEPA_PROBE_DECLINED"
                        reason = "PREDICTED_INTERACT_FUTURES_DID_NOT_DIFFER"
                    else:
                        source = "JEPA_ACTIVE_PROBE"
                        reason = "PREDICTED_INTERACT_FUTURES_DIFFER"
                elif level_index > 0 and _choice_state(frame):
                    selected, decision_receipt, blind_decision_receipt, influence = _jepa_action(
                        bridge=bridge,
                        encoder=encoder,
                        observation=observation,
                        belief=belief,
                        diagnostic_probe=False,
                    )
                    if selected is None:
                        selected = choose_action(
                            frame.layout.spec, frame.state, TypedRule.UNKNOWN, level_events
                        )
                        source = "PUBLIC_FALLBACK"
                        reason = "INVALID_JEPA_OUTPUT"
                    else:
                        source = "JEPA_CHOICE_STATE"
                        reason = "BELIEF_WEIGHTED_SCALAR_V2_ARGMAX"
                else:
                    selected, source, reason = _public_geometry_action(frame, level_events)
                proposed = {
                    "action": selected.value,
                    "decision_source": source,
                    "decision_reason": reason,
                    "decision_receipt": decision_receipt,
                    "blind_decision_receipt": blind_decision_receipt,
                    "conditioned_vs_blind_action_changed": influence,
                }
                decision = decision_journal.resolve(key, proposed)
            try:
                action = Action(str(decision["action"]))
            except (KeyError, ValueError) as exc:
                raise ContractError("decision journal contains an invalid action") from exc
            decision_receipt = decision.get("decision_receipt")
            blind_decision_receipt = decision.get("blind_decision_receipt")
            source = str(decision.get("decision_source"))
            reason = str(decision.get("decision_reason"))
            influence = decision.get("conditioned_vs_blind_action_changed") is True
            if level_index == 0 and source in {
                "JEPA_ACTIVE_PROBE",
                "JEPA_PROBE_DECLINED",
            }:
                probe_assessed = True
            if decision_receipt is not None:
                if not isinstance(decision_receipt, Mapping):
                    raise ContractError("JEPA decision receipt is malformed")
                jepa_decisions += 1
                if decision_receipt.get("model_output_status") != "ok":
                    jepa_invalid += 1
            fallbacks += int(source == "PUBLIC_FALLBACK")
            influence_count += int(influence)
            before_hash = _sha(observation)
            result = env.step(action)
            after_observation = result.observation
            after = parser.parse(after_observation.rgb_frame, before.layout)
            _validate_public(after_observation, after)
            event_id = canonical_sha256(
                {
                    "block_id": block.block_id,
                    "level_index": level_index,
                    "step_index": step_index,
                    "before_rgb_sha256": before_hash,
                    "action": action.value,
                    "after_rgb_sha256": _sha(after_observation),
                }
            )
            event = factual_event(event_id, action, before, after, after_observation.status)
            ledger.append(event)
            all_events.append(event)
            level_events.append(event)
            reader_receipt: dict[str, Any] | None = None
            if event.informative and arm != "oracle_singleton_jepa" and not reader_attempted:
                # Match Stage 5's shortest bridge shape while keeping the full
                # factual ledger separate from this bounded Reader view.
                reader_attempted = True
                reader_events = tuple(level_events[-3:])
                prompt_group = (
                    "online_blocked"
                    if arm
                    in {
                        "online_multi_belief_jepa",
                        "reader_update_blocked_multi_belief_jepa",
                    }
                    else "reactive"
                )
                query_id = registered_query_id(
                    root_id=block.root_id,
                    mapping=block.mapping,
                    lineage_id=block.lineage_id,
                    prompt_group=prompt_group,
                    level_index=level_index,
                    step_index=step_index,
                    events=reader_events,
                )
                update_blocked = arm == "reader_update_blocked_multi_belief_jepa"
                input_tokens = token_counter(reader_events) if token_counter is not None else None
                token, raw_receipt = call_reader_once(
                    reader,
                    reader_events,
                    query_point="post_informative_interact",
                    belief=_verified_token(belief),
                    update_blocked=update_blocked,
                    input_token_count=input_tokens,
                    query_id=query_id,
                )
                reader_receipt = raw_receipt.to_dict()
                reader_receipt["query_id"] = query_id
                reader_counts[raw_receipt.outcome] += 1
                previous = belief
                belief = belief.apply_verified_token(
                    token,
                    real_event_ids=frozenset(item.event_id for item in all_events),
                    update_blocked=update_blocked,
                )
                changed = previous.verified_rule is None and belief.verified_rule is not None
                accepted_updates += int(changed)
                correct = changed and belief.verified_rule is _typed(mapping.value.upper())
                grounded_correct += int(correct)
                if changed and not first_accepted_decisive_seen:
                    first_accepted_decisive_seen = True
                    if wrong_skew:
                        recovered = bool(correct)
            if source == "JEPA_ACTIVE_PROBE" and event.informative:
                informative_probe = True
            traces.append(
                {
                    "step_index": step_index,
                    "before_rgb_sha256": before_hash,
                    "after_rgb_sha256": _sha(after_observation),
                    "action": action.value,
                    "decision_source": source,
                    "decision_reason": reason,
                    "decision_receipt": deepcopy(decision_receipt),
                    "blind_decision_receipt": deepcopy(blind_decision_receipt),
                    "conditioned_vs_blind_action_changed": influence,
                    "decision_key_sha256": canonical_sha256(key),
                    "decision_leaf_sha256": canonical_sha256(
                        {
                            "schema": "switchdoor-stage6-decision-leaf-v1",
                            "protocol_id": load_config()["protocol_id"],
                            "scientific_config_sha256": scientific_config_sha256(),
                            "key": key,
                            "decision": decision,
                        }
                    ),
                    "event": event.to_model_dict(),
                    "belief_before": belief_before,
                    "belief_after": belief.snapshot(),
                    "reader_receipt": reader_receipt,
                    "prediction_written_to_fact_or_belief": False,
                    "private_fields_seen_by_controller": private_fields,
                }
            )
            observation = after_observation
            frame = after
            if result.level_done:
                completed = True
                break
        actions = len(traces)
        levels.append(
            {
                "level_id": level_id,
                "completed": completed,
                "outcome": "WIN" if completed else "ACTION_CAP",
                "actions": actions,
                "action_cap": action_cap,
                "oracle_actions": oracle_actions,
                "penalized_actions": actions if completed else action_cap,
                "reader_call_count": sum(reader_counts.values()),
                "reader_outcome_counts": {key: reader_counts[key] for key in READER_OUTCOMES},
                "accepted_update_count": accepted_updates,
                "grounded_correct_update_count": grounded_correct,
                "informative_probe_executed": informative_probe,
                "jepa_decisions": jepa_decisions,
                "jepa_invalid_outputs": jepa_invalid,
                "fallback_decisions": fallbacks,
                "conditioned_vs_blind_action_changed": influence_count > 0,
                "belief_at_start": start_belief,
                "belief_at_end": belief.snapshot(),
                "traces": traces,
            }
        )
        if not completed:
            failed = True
        elif level_index < len(specs) - 1:
            observation = env.advance_level()

    row = {
        "schema": "switchdoor-stage6-trajectory-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_binding_id": scientific_binding_id,
        "trajectory_id": f"{block.block_id}:{arm}",
        "block_id": block.block_id,
        "root_id": block.root_id,
        "mapping": block.mapping,
        "lineage_id": block.lineage_id,
        "reader_seed": block.reader_seed,
        "prior_stratum": block.prior_stratum,
        "prior_top_rule": block.prior_top_rule,
        "arm": arm,
        "execution_order_index": execution_order_index,
        "levels": levels,
        "completed_episode": all(level["completed"] for level in levels),
        "primary_total_penalized_actions": sum(int(level["penalized_actions"]) for level in levels),
        "wrong_skew_initial_commitment": wrong_skew,
        "recovered_after_wrong_commitment": recovered,
        "first_post_update_action_diverged_from_blocked": False,
        "final_belief": belief.snapshot(),
        "prediction_written_to_fact_or_belief": False,
        "private_fields_seen_by_controller": private_fields,
        "optimizer_updates": 0,
    }
    validate_trajectory_shape(row)
    return row


def _flatten(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [trace for level in row["levels"] for trace in level["traces"]]


def annotate_primary_divergence(rows: list[dict[str, Any]]) -> None:
    by_arm = {str(row["arm"]): row for row in rows}
    online = by_arm["online_multi_belief_jepa"]
    blocked = by_arm["reader_update_blocked_multi_belief_jepa"]
    online_traces = _flatten(online)
    blocked_traces = _flatten(blocked)
    diverged = False
    for index, trace in enumerate(online_traces):
        receipt = trace.get("reader_receipt")
        if isinstance(receipt, Mapping) and receipt.get("outcome") == "accepted_known":
            next_index = index + 1
            if next_index < len(online_traces) and next_index < len(blocked_traces):
                diverged = (
                    online_traces[next_index]["action"] != blocked_traces[next_index]["action"]
                )
            break
    online["first_post_update_action_diverged_from_blocked"] = diverged
    blocked["first_post_update_action_diverged_from_blocked"] = diverged
    for arm in ("reactive_map_jepa", "oracle_singleton_jepa"):
        by_arm[arm]["first_post_update_action_diverged_from_blocked"] = False


def validate_trajectory_shape(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, TRAJECTORY_FIELDS, label="Stage 6 trajectory")
    if value.get("schema") != "switchdoor-stage6-trajectory-v1":
        raise ContractError("trajectory schema changed")
    if value.get("protocol_id") != load_config()["protocol_id"]:
        raise ContractError("trajectory protocol changed")
    if value.get("arm") not in ARMS or value.get("optimizer_updates") != 0:
        raise ContractError("trajectory arm or frozen-model contract changed")
    levels = value.get("levels")
    if not isinstance(levels, list) or len(levels) != 3:
        raise ContractError("trajectory must contain three sequential levels")
    if [level.get("level_id") for level in levels if isinstance(level, Mapping)] != list(
        load_config()["population"]["levels"]
    ):
        raise ContractError("trajectory level order changed")
    expected_private = (
        list(ORACLE_PRIVATE_FIELDS) if value.get("arm") == "oracle_singleton_jepa" else []
    )
    total_reader_calls = 0
    for level in levels:
        if not isinstance(level, Mapping):
            raise ContractError("trajectory level is malformed")
        require_exact_fields(level, LEVEL_FIELDS, label="Stage 6 level")
        counts = level.get("reader_outcome_counts")
        if not isinstance(counts, Mapping) or set(counts) != set(READER_OUTCOMES):
            raise ContractError("Reader outcome count keys changed")
        if sum(int(counts[key]) for key in READER_OUTCOMES) != level.get("reader_call_count"):
            raise ContractError("Reader outcome counts do not close")
        total_reader_calls += int(level["reader_call_count"])
        traces = level.get("traces")
        if not isinstance(traces, list) or len(traces) != level.get("actions"):
            raise ContractError("level trace/action count changed")
        for trace in traces:
            if not isinstance(trace, Mapping):
                raise ContractError("step trace is malformed")
            require_exact_fields(trace, TRACE_FIELDS, label="Stage 6 step trace")
            if (
                trace.get("prediction_written_to_fact_or_belief") is not False
                or trace.get("private_fields_seen_by_controller") != expected_private
            ):
                raise ContractError("step trace violates the causal firewall")
    max_reader_calls = 0 if value.get("arm") == "oracle_singleton_jepa" else 1
    if total_reader_calls > max_reader_calls:
        raise ContractError("trajectory exceeds the frozen Reader acquisition budget")
    if (
        value.get("prediction_written_to_fact_or_belief") is not False
        or value.get("private_fields_seen_by_controller") != expected_private
    ):
        raise ContractError("trajectory violates the causal firewall")
    expected_cost = sum(int(level["penalized_actions"]) for level in levels)
    if value.get("primary_total_penalized_actions") != expected_cost:
        raise ContractError("trajectory primary cost does not close")
    return dict(value)


__all__ = [
    "LEVEL_FIELDS",
    "ORACLE_PRIVATE_FIELDS",
    "READER_OUTCOMES",
    "TRACE_FIELDS",
    "TRAJECTORY_FIELDS",
    "annotate_primary_divergence",
    "run_trajectory",
    "validate_trajectory_shape",
]
