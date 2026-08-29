"""Independent model-free replay of Stage 6 raw trajectories."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from switchdoor_ab.contracts import DoorEffect, Event, TypedRule, verify_proposal
from switchdoor_ab.environment import SpecEpisodeEnv
from switchdoor_ab.experiment_a import factual_event
from switchdoor_ab.parser import PublicRGBParser
from switchdoor_ab.planning import choose_action, movement_plan
from switchdoor_ab.reader import parse_reader_output, reader_prompt
from switchdoor_stage5.belief import VerifiedRuleToken
from switchdoor_stage5.contracts import canonical_sha256 as stage5_canonical_sha256
from switchdoor_three_level.model import Action, Rule, SwitchMapping
from switchdoor_three_level.solver import shortest_plan

from .belief import ClosedRuleBelief
from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_sha256,
    finite_number,
    require_exact_fields,
    require_sha256,
)
from .design import FormalBlock
from .experiment import (
    READER_OUTCOMES,
    _belief_for_arm,
    _choice_state,
    _decision_key,
    validate_trajectory_shape,
)
from .journals import registered_query_id
from .population import materialize_stage6_root

READER_RECEIPT_FIELDS = {
    "schema",
    "query_point",
    "prompt_sha256",
    "raw_output",
    "raw_output_sha256",
    "outcome",
    "proposal",
    "verification",
    "belief_before",
    "belief_after",
    "update_blocked",
    "semantic_retries",
    "input_token_count",
    "query_id",
}
MULTI_RECEIPT_FIELDS = {
    "schema",
    "stack_id",
    "candidate_decisions",
    "aggregate_action_scores",
    "chosen_action",
    "model_output_status",
    "interact_predictions_disagree",
    "latent_averaging",
    "recursive_latent_rollout",
    "prediction_written_to_fact_or_belief",
    "optimizer_updates",
}
STAGE5_DECISION_FIELDS = {
    "schema",
    "stack_id",
    "predictor_route",
    "rule_input",
    "rule_input_source",
    "chosen_action_index",
    "chosen_action",
    "action_predictions",
    "model_output_status",
    "optimizer_updates",
    "prediction_written_to_fact_or_belief",
}


def _event(value: Any) -> Event:
    if not isinstance(value, Mapping):
        raise ContractError("trajectory event is not an object")
    require_exact_fields(
        value,
        {
            "event_id",
            "action",
            "agent_on_switch",
            "observed_door_change",
            "status",
            "movement_changed",
        },
        label="trajectory event",
    )
    try:
        return Event(
            event_id=str(value["event_id"]),
            action=str(value["action"]),
            agent_on_switch=value["agent_on_switch"],
            observed_door_change=DoorEffect(str(value["observed_door_change"])),
            status=str(value["status"]),
            movement_changed=value["movement_changed"],
        )
    except (TypeError, ValueError) as exc:
        raise ContractError("trajectory event is malformed") from exc


def _expected_reader_outcome(
    raw: str | None, events: Sequence[Event], *, update_blocked: bool
) -> tuple[str, Any | None, Any | None]:
    if raw is None:
        return "timeout", None, None
    try:
        proposal = parse_reader_output(raw)
    except (TypeError, ValueError, RuntimeError):
        return "format_error", None, None
    verification = verify_proposal(proposal, events)
    outcome = (
        "rejected"
        if not verification.accepted
        else "accepted_unknown"
        if verification.mapping is TypedRule.UNKNOWN
        else "accepted_known_blocked"
        if update_blocked
        else "accepted_known"
    )
    return outcome, proposal, verification


def _replay_reader(
    receipt: Mapping[str, Any],
    events: Sequence[Event],
    belief: ClosedRuleBelief,
    *,
    arm: str,
    block: FormalBlock,
    level_index: int,
    step_index: int,
) -> tuple[ClosedRuleBelief, bool, bool]:
    require_exact_fields(receipt, READER_RECEIPT_FIELDS, label="Stage 6 Reader receipt")
    update_blocked = arm == "reader_update_blocked_multi_belief_jepa"
    prompt_group = (
        "online_blocked"
        if arm in {"online_multi_belief_jepa", "reader_update_blocked_multi_belief_jepa"}
        else "reactive"
    )
    expected_query = registered_query_id(
        root_id=block.root_id,
        mapping=block.mapping,
        lineage_id=block.lineage_id,
        prompt_group=prompt_group,
        level_index=level_index,
        step_index=step_index,
        events=events,
    )
    if (
        receipt.get("schema") != "switchdoor-stage5-reader-call-v1"
        or receipt.get("query_point") != "post_informative_interact"
        or receipt.get("query_id") != expected_query
        or receipt.get("prompt_sha256")
        != hashlib.sha256(reader_prompt(events).encode()).hexdigest()
        or receipt.get("update_blocked") is not update_blocked
        or receipt.get("semantic_retries") != 0
    ):
        raise ContractError("Reader receipt differs from its registered query")
    token_count = receipt.get("input_token_count")
    if token_count is not None and (
        not isinstance(token_count, int)
        or isinstance(token_count, bool)
        or not 1 <= token_count <= 1024
    ):
        raise ContractError("Reader token count is outside the frozen budget")
    raw = receipt.get("raw_output")
    raw_sha = receipt.get("raw_output_sha256")
    if raw is None:
        if raw_sha is not None:
            raise ContractError("timeout Reader receipt has a raw-output digest")
    elif not isinstance(raw, str) or hashlib.sha256(raw.encode()).hexdigest() != raw_sha:
        raise ContractError("Reader raw-output digest does not replay")
    expected_outcome, proposal, verification = _expected_reader_outcome(
        raw, events, update_blocked=update_blocked
    )
    if receipt.get("outcome") != expected_outcome or expected_outcome not in READER_OUTCOMES:
        raise ContractError("Reader outcome does not replay from raw bytes")
    expected_proposal = None if proposal is None else proposal.to_dict()
    expected_verification = (
        None
        if verification is None
        else {
            "accepted": verification.accepted,
            "mapping": verification.mapping.value,
            "reason": verification.reason,
        }
    )
    if (
        receipt.get("proposal") != expected_proposal
        or receipt.get("verification") != expected_verification
    ):
        raise ContractError("Reader proposal/verifier record does not replay")
    before = TypedRule.UNKNOWN.value if belief.verified_rule is None else belief.verified_rule.value
    next_belief = belief
    token: VerifiedRuleToken | None = None
    raw_receipt = {key: receipt[key] for key in READER_RECEIPT_FIELDS - {"query_id"}}
    if (
        verification is not None
        and verification.accepted
        and verification.mapping is not TypedRule.UNKNOWN
        and not update_blocked
        and proposal is not None
    ):
        token = VerifiedRuleToken(
            verification.mapping,
            "qwen_verified",
            proposal.supporting_event_ids,
            stage5_canonical_sha256(raw_receipt),
        )
        next_belief = belief.apply_verified_token(
            token,
            real_event_ids=frozenset(event.event_id for event in events),
            update_blocked=False,
        )
    after = (
        TypedRule.UNKNOWN.value
        if next_belief.verified_rule is None
        else next_belief.verified_rule.value
    )
    if receipt.get("belief_before") != before or receipt.get("belief_after") != after:
        raise ContractError("Reader belief transition does not replay")
    changed = belief.verified_rule is None and next_belief.verified_rule is not None
    mapping_rule = TypedRule(block.mapping.upper())
    return next_belief, changed, bool(changed and next_belief.verified_rule is mapping_rule)


def _stage5_decision(
    value: Any,
    *,
    blind: bool,
    expected_stack_id: str,
    expected_rule: TypedRule | None = None,
    expected_source: str | None = None,
) -> tuple[str | None, tuple[float, ...] | None]:
    if not isinstance(value, Mapping):
        raise ContractError("JEPA decision receipt is missing")
    require_exact_fields(value, STAGE5_DECISION_FIELDS, label="Stage 5 JEPA decision")
    if (
        value.get("schema") != "switchdoor-stage5-jepa-decision-v1"
        or value.get("stack_id") != expected_stack_id
        or value.get("optimizer_updates") != 0
        or value.get("prediction_written_to_fact_or_belief") is not False
        or (blind and value.get("predictor_route") != "rule_blind_jepa")
        or (blind and value.get("rule_input") != TypedRule.UNKNOWN.value)
        or (blind and value.get("rule_input_source") != "unknown")
        or (not blind and value.get("predictor_route") != "oracle_rule_jepa")
        or (expected_rule is not None and value.get("rule_input") != expected_rule.value)
        or (expected_source is not None and value.get("rule_input_source") != expected_source)
    ):
        raise ContractError("JEPA decision receipt violates its frozen route")
    predictions = value.get("action_predictions")
    if not isinstance(predictions, list) or len(predictions) != 5:
        raise ContractError("JEPA receipt lacks five action predictions")
    for index, prediction in enumerate(predictions):
        if not isinstance(prediction, Mapping) or set(prediction) != {
            "action_index",
            "action",
            "predicted_successor_sha256",
            "score",
        }:
            raise ContractError("JEPA action prediction is malformed")
        if (
            prediction.get("action_index") != index
            or prediction.get("action") != load_config()["jepa"]["action_order"][index]
        ):
            raise ContractError("JEPA action index order changed")
    if value.get("model_output_status") != "ok":
        if (
            value.get("model_output_status") != "invalid_model_output"
            or value.get("chosen_action") is not None
            or value.get("chosen_action_index") is not None
            or any(
                prediction.get("score") is not None
                or prediction.get("predicted_successor_sha256") is not None
                for prediction in predictions
            )
        ):
            raise ContractError("invalid JEPA output selected an action")
        return None, None
    for prediction in predictions:
        require_sha256(
            prediction.get("predicted_successor_sha256"), label="predicted JEPA successor"
        )
    scores = tuple(
        finite_number(prediction["score"], label="JEPA action score") for prediction in predictions
    )
    chosen_index = max(range(5), key=lambda index: (scores[index], -index))
    if (
        value.get("chosen_action_index") != chosen_index
        or value.get("chosen_action") != predictions[chosen_index]["action"]
    ):
        raise ContractError("JEPA chosen action does not replay from V2 scores")
    return str(value["chosen_action"]), scores


def _multi_decision(
    value: Any, belief: ClosedRuleBelief, *, expected_stack_id: str
) -> tuple[str | None, bool | None]:
    if not isinstance(value, Mapping):
        raise ContractError("multi-belief decision receipt is missing")
    require_exact_fields(value, MULTI_RECEIPT_FIELDS, label="multi-belief decision")
    if (
        value.get("schema") != "switchdoor-stage6-multi-belief-decision-v1"
        or value.get("stack_id") != expected_stack_id
        or value.get("latent_averaging") is not False
        or value.get("recursive_latent_rollout") is not False
        or value.get("prediction_written_to_fact_or_belief") is not False
        or value.get("optimizer_updates") != 0
    ):
        raise ContractError("multi-belief JEPA firewall changed")
    candidates = value.get("candidate_decisions")
    expected = belief.active_candidates
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= len(expected):
        raise ContractError("multi-belief candidate roster is malformed")
    weighted: list[tuple[float, tuple[float, ...]]] = []
    hashes: list[str] = []
    for candidate, (expected_rule, expected_weight) in zip(candidates, expected, strict=False):
        candidate_weight = (
            finite_number(candidate.get("weight"), label="candidate weight")
            if isinstance(candidate, Mapping)
            else math.nan
        )
        if (
            not isinstance(candidate, Mapping)
            or set(candidate) != {"rule", "weight", "receipt"}
            or candidate.get("rule") != expected_rule.value
            or abs(candidate_weight - expected_weight) > 1e-12
        ):
            raise ContractError("multi-belief candidate assignment changed")
        expected_source = (
            "private_oracle_control"
            if belief.prior_stratum == "oracle"
            else "verified_real_event"
            if belief.verified_rule is expected_rule
            else "controlled_candidate_hypothesis"
        )
        _action, scores = _stage5_decision(
            candidate["receipt"],
            blind=False,
            expected_stack_id=expected_stack_id,
            expected_rule=expected_rule,
            expected_source=expected_source,
        )
        if scores is None:
            if (
                value.get("model_output_status") != "invalid_model_output"
                or value.get("aggregate_action_scores") is not None
                or value.get("chosen_action") is not None
                or value.get("interact_predictions_disagree") is not None
            ):
                raise ContractError("candidate failure was not retained")
            return None, None
        weighted.append((candidate_weight, scores))
        prediction = candidate["receipt"]["action_predictions"][4]
        hashes.append(
            require_sha256(prediction["predicted_successor_sha256"], label="INTERACT latent")
        )
    if len(candidates) != len(expected):
        raise ContractError("valid multi-belief decision omitted a candidate")
    aggregate = tuple(
        sum(weight * scores[index] for weight, scores in weighted) for index in range(5)
    )
    stored = value.get("aggregate_action_scores")
    if (
        not isinstance(stored, list)
        or len(stored) != 5
        or any(
            abs(finite_number(stored[index], label="aggregate action score") - aggregate[index])
            > 1e-6
            for index in range(5)
        )
    ):
        raise ContractError("belief-weighted scalar scores do not replay")
    action_names = load_config()["jepa"]["action_order"]
    chosen_index = max(range(5), key=lambda index: (aggregate[index], -index))
    disagreement = len(hashes) > 1 and len(set(hashes)) > 1
    if (
        value.get("chosen_action") != action_names[chosen_index]
        or value.get("interact_predictions_disagree") is not disagreement
        or value.get("model_output_status") != "ok"
    ):
        raise ContractError("multi-belief action/disagreement does not replay")
    return str(value["chosen_action"]), disagreement


def validate_trajectory_replay(value: Mapping[str, Any], block: FormalBlock) -> dict[str, Any]:
    """Replay physical actions, events, belief updates and decision receipts without models."""

    row = validate_trajectory_shape(value)
    arm = str(row["arm"])
    mapping = SwitchMapping(str(row["mapping"]))
    materialized = materialize_stage6_root(block.root_id)
    specs = tuple(level.spec for level in materialized.levels)
    env = SpecEpisodeEnv(specs)
    parser = PublicRGBParser.registered()
    observation = env.reset(mapping)
    belief = _belief_for_arm(block, arm)
    all_events: list[Event] = []
    prior_failed = False
    first_accepted_seen = False
    recovered_first = False
    reader_attempted = False
    total_cost = 0
    for level_index, (level, spec) in enumerate(zip(row["levels"], specs, strict=True)):
        oracle_plan = shortest_plan(spec, Rule(mapping))
        if oracle_plan is None or not oracle_plan:
            raise ContractError("registered Stage 6 level is unsolvable during replay")
        oracle_actions = len(oracle_plan)
        action_cap = int(load_config()["design"]["action_cap"]["multiplier"]) * oracle_actions
        if (
            level["level_id"] != load_config()["population"]["levels"][level_index]
            or level["oracle_actions"] != oracle_actions
            or level["action_cap"] != action_cap
        ):
            raise ContractError("level identity, oracle cost or action cap does not replay")
        if prior_failed:
            expected_not_reached = {
                "completed": False,
                "outcome": "NOT_REACHED:PRIOR_LEVEL_FAILED",
                "actions": 0,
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
            if any(level[key] != expected for key, expected in expected_not_reached.items()):
                raise ContractError("post-failure level was executed or relabeled")
            total_cost += action_cap
            continue
        frame = parser.parse_initial(observation.rgb_frame)
        level_events: list[Event] = []
        reader_counts: Counter[str] = Counter()
        accepted = grounded = jepa = invalid = fallback = influenced = 0
        informative_probe = False
        probe_assessed = False
        if level["belief_at_start"] != belief.snapshot():
            raise ContractError("belief did not carry into the next sequential level")
        for step_index, trace in enumerate(level["traces"], start=1):
            if trace["step_index"] != step_index or trace["belief_before"] != belief.snapshot():
                raise ContractError("step index or pre-action belief does not replay")
            if trace["before_rgb_sha256"] != hashlib.sha256(observation.rgb_frame).hexdigest():
                raise ContractError("pre-action RGB identity does not replay")
            key = _decision_key(
                block=block,
                arm=arm,
                level_index=level_index,
                step_index=step_index,
                observation=observation,
                belief=belief,
            )
            if trace["decision_key_sha256"] != canonical_sha256(key):
                raise ContractError("decision journal key does not replay")
            conditioned = trace["decision_receipt"]
            blind = trace["blind_decision_receipt"]
            influence = False
            at_diagnostic_probe = (
                arm
                in {
                    "online_multi_belief_jepa",
                    "reader_update_blocked_multi_belief_jepa",
                }
                and level_index == 0
                and frame.state.agent == spec.red_switch
                and not probe_assessed
            )
            at_choice_state = level_index > 0 and _choice_state(frame)
            if conditioned is None:
                if blind is not None:
                    raise ContractError("public decision has a spurious blind receipt")
                if at_diagnostic_probe or at_choice_state:
                    raise ContractError("registered JEPA decision was omitted")
                expected_action, expected_source, expected_reason = _public_action_for_replay(
                    frame, level_events
                )
                if (
                    trace["decision_source"] != expected_source
                    or trace["decision_reason"] != expected_reason
                ):
                    raise ContractError("public decision source does not replay")
            else:
                jepa += 1
                chosen, disagreement = _multi_decision(
                    conditioned, belief, expected_stack_id=block.lineage_id
                )
                blind_action, _blind_scores = _stage5_decision(
                    blind, blind=True, expected_stack_id=block.lineage_id
                )
                influence = (
                    chosen is not None and blind_action is not None and chosen != blind_action
                )
                influenced += int(influence)
                if chosen is None:
                    invalid += 1
                if trace["decision_source"] == "JEPA_ACTIVE_PROBE":
                    if not disagreement or not at_diagnostic_probe:
                        raise ContractError("active probe condition does not replay")
                    expected_action = Action.INTERACT
                    probe_assessed = True
                    expected_reason = "PREDICTED_INTERACT_FUTURES_DIFFER"
                elif trace["decision_source"] == "JEPA_PROBE_DECLINED":
                    if disagreement or not at_diagnostic_probe:
                        raise ContractError("declined probe had disagreeing predicted futures")
                    route = movement_plan(spec, frame.state, spec.goal)
                    if not route:
                        raise ContractError("declined probe lacks a direct route")
                    expected_action = route[0]
                    probe_assessed = True
                    expected_reason = "PREDICTED_INTERACT_FUTURES_DID_NOT_DIFFER"
                elif trace["decision_source"] == "JEPA_CHOICE_STATE":
                    if chosen is None or not at_choice_state:
                        raise ContractError("valid JEPA choice lacks an action")
                    expected_action = Action(chosen)
                    expected_reason = "BELIEF_WEIGHTED_SCALAR_V2_ARGMAX"
                elif trace["decision_source"] == "PUBLIC_FALLBACK":
                    if chosen is not None or not at_choice_state:
                        raise ContractError("JEPA fallback occurred outside an invalid choice")
                    expected_action = choose_action(
                        spec, frame.state, TypedRule.UNKNOWN, level_events
                    )
                    fallback += 1
                    expected_reason = "INVALID_JEPA_OUTPUT"
                else:
                    raise ContractError("JEPA receipt has an unregistered decision source")
                if trace["decision_reason"] != expected_reason:
                    raise ContractError("JEPA decision reason does not replay")
            if trace["conditioned_vs_blind_action_changed"] is not influence:
                raise ContractError("conditioned-vs-blind action influence does not replay")
            action = Action(str(trace["action"]))
            if action is not expected_action:
                raise ContractError("real action differs from the replayed controller decision")
            decision = {
                "action": action.value,
                "decision_source": trace["decision_source"],
                "decision_reason": trace["decision_reason"],
                "decision_receipt": conditioned,
                "blind_decision_receipt": blind,
                "conditioned_vs_blind_action_changed": influence,
            }
            leaf = {
                "schema": "switchdoor-stage6-decision-leaf-v1",
                "protocol_id": load_config()["protocol_id"],
                "scientific_config_sha256": scientific_config_sha256(),
                "key": key,
                "decision": decision,
            }
            if trace["decision_leaf_sha256"] != canonical_sha256(leaf):
                raise ContractError("decision journal leaf does not replay")
            before = frame
            result = env.step(action)
            after_observation = result.observation
            after = parser.parse(after_observation.rgb_frame, before.layout)
            after_sha = hashlib.sha256(after_observation.rgb_frame).hexdigest()
            if trace["after_rgb_sha256"] != after_sha:
                raise ContractError("post-action RGB identity does not replay")
            expected_event_id = canonical_sha256(
                {
                    "block_id": block.block_id,
                    "level_index": level_index,
                    "step_index": step_index,
                    "before_rgb_sha256": trace["before_rgb_sha256"],
                    "action": action.value,
                    "after_rgb_sha256": after_sha,
                }
            )
            expected_event = factual_event(
                expected_event_id, action, before, after, after_observation.status
            )
            stored_event = _event(trace["event"])
            if stored_event != expected_event:
                raise ContractError("factual event does not replay from the real transition")
            all_events.append(expected_event)
            level_events.append(expected_event)
            receipt = trace["reader_receipt"]
            if receipt is not None:
                if (
                    not expected_event.informative
                    or arm == "oracle_singleton_jepa"
                    or reader_attempted
                ):
                    raise ContractError("Reader call violates the first-decisive-event policy")
                reader_attempted = True
                belief, changed, correct = _replay_reader(
                    receipt,
                    tuple(level_events[-3:]),
                    belief,
                    arm=arm,
                    block=block,
                    level_index=level_index,
                    step_index=step_index,
                )
                reader_counts[str(receipt["outcome"])] += 1
                accepted += int(changed)
                grounded += int(correct)
                if changed and not first_accepted_seen:
                    first_accepted_seen = True
                    recovered_first = correct
            elif (
                expected_event.informative
                and arm != "oracle_singleton_jepa"
                and not reader_attempted
            ):
                raise ContractError("first real decisive event is missing its Reader call")
            if trace["belief_after"] != belief.snapshot():
                raise ContractError("post-feedback belief does not replay")
            if trace["decision_source"] == "JEPA_ACTIVE_PROBE" and expected_event.informative:
                informative_probe = True
            fallback += int(trace["decision_source"] == "PUBLIC_FALLBACK" and conditioned is None)
            observation = after_observation
            frame = after
        if not isinstance(level["completed"], bool):
            raise ContractError("level completion flag is not boolean")
        completed = level["completed"]
        expected_completed = observation.status == "WIN"
        if completed != expected_completed or level["outcome"] != (
            "WIN" if completed else "ACTION_CAP"
        ):
            raise ContractError("level completion/outcome does not replay")
        if len(level["traces"]) > action_cap or (
            not completed and len(level["traces"]) != action_cap
        ):
            raise ContractError("trajectory did not obey its registered action cap")
        expected_penalty = len(level["traces"]) if completed else action_cap
        checks = {
            "actions": len(level["traces"]),
            "penalized_actions": expected_penalty,
            "reader_call_count": sum(reader_counts.values()),
            "reader_outcome_counts": {key: reader_counts[key] for key in READER_OUTCOMES},
            "accepted_update_count": accepted,
            "grounded_correct_update_count": grounded,
            "informative_probe_executed": informative_probe,
            "jepa_decisions": jepa,
            "jepa_invalid_outputs": invalid,
            "fallback_decisions": fallback,
            "conditioned_vs_blind_action_changed": influenced > 0,
            "belief_at_end": belief.snapshot(),
        }
        if any(level[key] != expected for key, expected in checks.items()):
            raise ContractError("level aggregate does not replay from its step traces")
        total_cost += expected_penalty
        if not completed:
            prior_failed = True
        elif level_index < len(specs) - 1:
            observation = env.advance_level()
    for field in (
        "completed_episode",
        "wrong_skew_initial_commitment",
        "recovered_after_wrong_commitment",
        "first_post_update_action_diverged_from_blocked",
    ):
        if not isinstance(row[field], bool):
            raise ContractError(f"trajectory {field} flag is not boolean")
    wrong_skew = row["wrong_skew_initial_commitment"]
    expected_wrong_skew = (
        block.prior_stratum == "skew" and block.prior_top_rule != block.mapping.upper()
    )
    if wrong_skew is not expected_wrong_skew:
        raise ContractError("wrong-skew assignment does not replay from the frozen block")
    if bool(row["recovered_after_wrong_commitment"]) != (
        wrong_skew and first_accepted_seen and recovered_first
    ):
        raise ContractError("first accepted decisive-event recovery does not replay")
    if (
        row["completed_episode"] is not (not prior_failed)
        or row["primary_total_penalized_actions"] != total_cost
        or row["final_belief"] != belief.snapshot()
    ):
        raise ContractError("trajectory total cost or final belief does not replay")
    return row


def _public_action_for_replay(frame: Any, level_events: Sequence[Event]) -> tuple[Action, str, str]:
    from .experiment import _public_geometry_action

    return _public_geometry_action(frame, level_events)


def validate_primary_pair(online: Mapping[str, Any], blocked: Mapping[str, Any]) -> None:
    """Verify shared acquisition bytes and the registered first post-update divergence flag."""

    online_traces = [trace for level in online["levels"] for trace in level["traces"]]
    blocked_traces = [trace for level in blocked["levels"] for trace in level["traces"]]
    online_receipts = {
        receipt["query_id"]: receipt
        for trace in online_traces
        if isinstance((receipt := trace.get("reader_receipt")), Mapping)
    }
    blocked_receipts = {
        receipt["query_id"]: receipt
        for trace in blocked_traces
        if isinstance((receipt := trace.get("reader_receipt")), Mapping)
    }
    for query_id in set(online_receipts) & set(blocked_receipts):
        left = online_receipts[query_id]
        right = blocked_receipts[query_id]
        if left.get("raw_output_sha256") != right.get("raw_output_sha256") or left.get(
            "prompt_sha256"
        ) != right.get("prompt_sha256"):
            raise ContractError("online/blocked shared Reader query used different bytes")
    accepted_index = next(
        (
            index
            for index, trace in enumerate(online_traces)
            if isinstance((receipt := trace.get("reader_receipt")), Mapping)
            and receipt.get("outcome") == "accepted_known"
        ),
        None,
    )
    if accepted_index is None:
        if len(online_traces) != len(blocked_traces):
            raise ContractError("primary arms diverged although no belief update was applied")
        prefix_last = len(online_traces) - 1
    else:
        if accepted_index >= len(blocked_traces):
            raise ContractError("blocked trajectory ended before the shared update point")
        prefix_last = accepted_index

    decision_fields = (
        "before_rgb_sha256",
        "after_rgb_sha256",
        "action",
        "decision_source",
        "decision_reason",
        "decision_receipt",
        "blind_decision_receipt",
        "event",
        "belief_before",
    )
    for prefix_index in range(prefix_last + 1):
        left = online_traces[prefix_index]
        right = blocked_traces[prefix_index]
        if any(left[field] != right[field] for field in decision_fields):
            raise ContractError("online/blocked decisions diverged before the applied update")
        left_receipt = left.get("reader_receipt")
        right_receipt = right.get("reader_receipt")
        if (left_receipt is None) is not (right_receipt is None):
            raise ContractError("primary arms queried Reader on different physical prefixes")
        if isinstance(left_receipt, Mapping) and isinstance(right_receipt, Mapping):
            ignored = {"outcome", "belief_after", "update_blocked"}
            if {key: value for key, value in left_receipt.items() if key not in ignored} != {
                key: value for key, value in right_receipt.items() if key not in ignored
            }:
                raise ContractError("primary arms did not share the same Reader acquisition bytes")
        if prefix_index != accepted_index and left["belief_after"] != right["belief_after"]:
            raise ContractError("primary-arm beliefs diverged without an accepted update")

    divergence = False
    if accepted_index is not None:
        receipt = online_traces[accepted_index]["reader_receipt"]
        blocked_receipt = blocked_traces[accepted_index].get("reader_receipt")
        if (
            not isinstance(receipt, Mapping)
            or not isinstance(blocked_receipt, Mapping)
            or blocked_receipt.get("query_id") != receipt.get("query_id")
            or blocked_receipt.get("outcome") != "accepted_known_blocked"
        ):
            raise ContractError("primary arms did not share the decisive Reader acquisition")
        next_index = accepted_index + 1
        if next_index < len(online_traces) and next_index < len(blocked_traces):
            divergence = online_traces[next_index]["action"] != blocked_traces[next_index]["action"]
    elif (
        online.get("completed_episode") != blocked.get("completed_episode")
        or online.get("primary_total_penalized_actions")
        != blocked.get("primary_total_penalized_actions")
        or online.get("final_belief") != blocked.get("final_belief")
    ):
        raise ContractError("primary-arm outcomes differ without an applied belief update")
    if (
        online.get("first_post_update_action_diverged_from_blocked") is not divergence
        or blocked.get("first_post_update_action_diverged_from_blocked") is not divergence
    ):
        raise ContractError("first post-update action divergence flag does not replay")


__all__ = ["validate_primary_pair", "validate_trajectory_replay"]
