"""Fixed-denominator, root-first scoring for the formal delayed panel."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from switchdoor_ab.contracts import ContractError as ReaderContractError
from switchdoor_ab.contracts import DoorEffect, Event, TypedRule, verify_proposal
from switchdoor_ab.reader import parse_reader_output, reader_prompt

from .config import ARMS, MAPPINGS, RESULT_STATES, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .history import semantic_signature

TokenCounter = Callable[[Sequence[Event]], int]

ACQUISITION_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "acquisition_id",
    "root_id",
    "mapping",
    "reader_seed",
    "template_id",
    "pre_events",
    "post_events",
    "pre_semantic_signature",
    "post_semantic_signature",
    "pre_reader_call",
    "post_reader_call",
    "qwen_final_rule",
    "qwen_final_provenance",
    "qwen_supporting_event_ids",
    "blocked_final_rule",
    "reader_call_count",
    "qwen_blocked_shared_receipts",
    "private_fields_seen_by_reader",
    "prediction_entered_ledger",
}
BRIDGE_ACQUISITION_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "acquisition_id",
    "root_id",
    "mapping",
    "reader_seed",
    "stack_id",
    "template_id",
    "transform",
    "context_id",
    "post_events",
    "post_semantic_signature",
    "reader_call",
    "qwen_final_rule",
    "qwen_final_provenance",
    "qwen_supporting_event_ids",
    "blocked_final_rule",
    "reader_call_count",
    "qwen_blocked_shared_receipt",
    "private_fields_seen_by_reader",
    "prediction_entered_ledger",
}
DECISION_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "decision_id",
    "acquisition_id",
    "root_id",
    "mapping",
    "reader_seed",
    "stack_id",
    "template_id",
    "transform",
    "context_id",
    "arm_id",
    "execution_index",
    "typed_rule",
    "rule_input_source",
    "predictor_route",
    "chosen_action_index",
    "gold_action_index",
    "oracle_completion_length",
    "selected_real_remaining_length",
    "post_feedback_penalized_primitive_action_cost",
    "failure_penalty",
    "model_output_status",
    "jepa_decision",
    "checkpoint_binding_sha256",
    "current_frame_sha256",
    "real_successor_frame_sha256",
    "real_transition_replayed",
    "private_fields_seen_by_model",
    "prediction_entered_ledger_or_belief",
    "optimizer_updates",
}
CALL_OUTCOMES = {
    "accepted_known",
    "accepted_known_blocked",
    "accepted_unknown",
    "rejected",
    "format_error",
    "timeout",
}
INVALID_REASON_CODES = {
    "runtime_source_binding_contract_failed",
    "execution_audit_contract_failed",
    "bridge_census_contract_failed",
    "formal_raw_contract_failed",
}


def _event(value: Any) -> Event:
    if not isinstance(value, Mapping):
        raise ContractError("event row must be an object")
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
        label="event",
    )
    try:
        return Event(
            event_id=str(value["event_id"]),
            action=str(value["action"]),
            agent_on_switch=value["agent_on_switch"],
            observed_door_change=DoorEffect(value["observed_door_change"]),
            status=str(value["status"]),
            movement_changed=value["movement_changed"],
        )
    except (ReaderContractError, TypeError, ValueError) as exc:
        raise ContractError("event row is invalid") from exc


def _expected_root_data(assignments: Sequence[Any]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for item in assignments:
        root = getattr(item, "root_id", None)
        if root is None and hasattr(item, "root"):
            root = getattr(item.root, "root_id", None)
        template = getattr(item, "template_id", None)
        transform = getattr(item, "transform", None)
        context = getattr(item, "context_id", None)
        if isinstance(item, Mapping):
            root = item.get("root_id", root)
            template = item.get("template_id", template)
            transform = item.get("transform", transform)
            context = item.get("context_id", context)
        if not all(
            isinstance(value, str) and value for value in (root, template, transform, context)
        ):
            raise ContractError("formal assignment is malformed")
        if root in result:
            raise ContractError("formal assignment duplicates a root")
        result[str(root)] = {
            "template_id": str(template),
            "transform": str(transform),
            "context_id": str(context),
        }
    if len(result) != 64:
        raise ContractError("formal assignment denominator changed")
    return result


def _call_contract(value: Any, *, query_point: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("Reader call receipt must be an object")
    required = {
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
    }
    require_exact_fields(value, required, label="Reader call receipt")
    outcome = value.get("outcome")
    if (
        value.get("schema") != "switchdoor-stage5-reader-call-v1"
        or value.get("query_point") != query_point
        or not isinstance(outcome, str)
        or outcome not in CALL_OUTCOMES
        or not isinstance(value.get("semantic_retries"), int)
        or isinstance(value.get("semantic_retries"), bool)
        or value.get("semantic_retries") != 0
        or value.get("update_blocked") is not False
    ):
        raise ContractError("Reader call receipt changed its query contract")
    require_sha256(value.get("prompt_sha256"), label="Reader prompt")
    token_count = value.get("input_token_count")
    if (
        not isinstance(token_count, int)
        or isinstance(token_count, bool)
        or not 1 <= token_count <= 1024
    ):
        raise ContractError("formal Reader call lacks an in-budget token count")
    raw = value.get("raw_output")
    raw_sha = value.get("raw_output_sha256")
    if raw is None:
        if raw_sha is not None or value.get("outcome") != "timeout":
            raise ContractError("missing Reader bytes are only valid for a timeout")
    else:
        if not isinstance(raw, str):
            raise ContractError("Reader raw output must be text")
        import hashlib

        if (
            not isinstance(raw_sha, str)
            or hashlib.sha256(raw.encode("utf-8")).hexdigest() != raw_sha
        ):
            raise ContractError("Reader raw-output hash changed")
    return value


def _replay_reader_call(
    receipt: Mapping[str, Any], events: Sequence[Event]
) -> tuple[str, str, tuple[str, ...]]:
    """Recompute parse and grounding from the raw bytes retained server-side."""

    raw = receipt.get("raw_output")
    if raw is None:
        if (
            receipt.get("outcome") != "timeout"
            or receipt.get("proposal") is not None
            or receipt.get("verification") is not None
            or receipt.get("belief_before") != TypedRule.UNKNOWN.value
            or receipt.get("belief_after") != TypedRule.UNKNOWN.value
        ):
            raise ContractError("timeout Reader receipt changed its null-result semantics")
        return "timeout", TypedRule.UNKNOWN.value, ()
    assert isinstance(raw, str)
    try:
        proposal = parse_reader_output(raw)
    except (ReaderContractError, TypeError, ValueError):
        if (
            receipt.get("outcome") != "format_error"
            or receipt.get("proposal") is not None
            or receipt.get("verification") is not None
            or receipt.get("belief_before") != TypedRule.UNKNOWN.value
            or receipt.get("belief_after") != TypedRule.UNKNOWN.value
        ):
            raise ContractError("format-error Reader receipt changed its null-result semantics")
        return "format_error", TypedRule.UNKNOWN.value, ()
    verification = verify_proposal(proposal, events)
    expected_verification = {
        "accepted": verification.accepted,
        "mapping": verification.mapping.value,
        "reason": verification.reason,
    }
    if (
        receipt.get("proposal") != proposal.to_dict()
        or receipt.get("verification") != expected_verification
    ):
        raise ContractError("Reader proposal or verifier receipt is not replayable")
    outcome = (
        "rejected"
        if not verification.accepted
        else "accepted_unknown"
        if verification.mapping is TypedRule.UNKNOWN
        else "accepted_known"
    )
    if receipt.get("outcome") != outcome:
        raise ContractError("Reader replay outcome differs from its receipt")
    mapping = verification.mapping.value if verification.accepted else TypedRule.UNKNOWN.value
    if (
        receipt.get("belief_before") != TypedRule.UNKNOWN.value
        or receipt.get("belief_after") != mapping
    ):
        raise ContractError("Reader receipt belief transition does not replay")
    support = proposal.supporting_event_ids if mapping != TypedRule.UNKNOWN.value else ()
    return outcome, mapping, support


def _validate_token_count(
    receipt: Mapping[str, Any], events: Sequence[Event], token_counter: TokenCounter
) -> None:
    expected = token_counter(events)
    if (
        not isinstance(expected, int)
        or isinstance(expected, bool)
        or receipt.get("input_token_count") != expected
    ):
        raise ContractError("Reader input-token count differs from actual adapter tokenizers")


def _validate_acquisitions(
    rows: Sequence[Mapping[str, Any]],
    assignments: Sequence[Any],
    token_counter: TokenCounter,
) -> tuple[dict[tuple[str, str, int], Mapping[str, Any]], Counter[str]]:
    config = load_config()
    expected_sha = scientific_config_sha256()
    root_data = _expected_root_data(assignments)
    expected = {
        (root, mapping, reader_seed)
        for root in root_data
        for mapping in MAPPINGS
        for reader_seed in range(3)
    }
    observed: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    outcomes: Counter[str] = Counter()
    expected_histories: dict[tuple[str, str], tuple[tuple[Event, ...], tuple[Event, ...]]] = {}
    for row in rows:
        require_exact_fields(row, ACQUISITION_FIELDS, label="acquisition row")
        if (
            row.get("schema") != "switchdoor-stage5-acquisition-v1"
            or row.get("protocol_id") != config["protocol_id"]
            or row.get("scientific_config_sha256") != expected_sha
        ):
            raise ContractError("acquisition protocol binding changed")
        root_value = row.get("root_id")
        mapping_value = row.get("mapping")
        seed_value = row.get("reader_seed")
        if (
            not isinstance(root_value, str)
            or not root_value
            or not isinstance(mapping_value, str)
            or not isinstance(seed_value, int)
            or isinstance(seed_value, bool)
        ):
            raise ContractError("acquisition key is malformed")
        key = (root_value, mapping_value, seed_value)
        if key not in expected or key in observed:
            raise ContractError("acquisition key is duplicate or out of registry")
        root, mapping, _reader_seed = key
        if row.get("template_id") != root_data[root]["template_id"]:
            raise ContractError("acquisition used the wrong history template")
        expected_acquisition_id = f"s5a_{canonical_sha256({'root_id': root, 'mapping': mapping, 'reader_seed': key[2], 'template_id': row['template_id']})[:24]}"
        if row.get("acquisition_id") != expected_acquisition_id:
            raise ContractError("acquisition identity is not reproducible")
        if (
            not isinstance(row.get("reader_call_count"), int)
            or isinstance(row.get("reader_call_count"), bool)
            or row.get("reader_call_count") != 2
            or row.get("qwen_blocked_shared_receipts") is not True
            or row.get("blocked_final_rule") != TypedRule.UNKNOWN.value
            or row.get("private_fields_seen_by_reader") != []
            or row.get("prediction_entered_ledger") is not False
        ):
            raise ContractError("Reader acquisition firewall changed")
        if not isinstance(row.get("pre_events"), list) or not isinstance(
            row.get("post_events"), list
        ):
            raise ContractError("acquisition event ledgers must be arrays")
        pre = tuple(_event(value) for value in row["pre_events"])
        post = tuple(_event(value) for value in row["post_events"])
        history_key = (str(row["template_id"]), mapping)
        if history_key not in expected_histories:
            from .history import build_diagnostic_history

            history = build_diagnostic_history(*history_key)
            expected_histories[history_key] = (history.pre_events, history.post_events)
        if (pre, post) != expected_histories[history_key]:
            raise ContractError("acquisition ledger differs from the registered real RGB history")
        if any(event.informative for event in pre) or post[: len(pre)] != pre:
            raise ContractError("acquisition ledger is not a real append-only probe")
        informative = [event for event in post if event.informative]
        if len(informative) != 1 or post[-1] is not informative[0]:
            raise ContractError("acquisition lacks exactly one final informative event")
        implied = informative[0].implied_rule()
        expected_rule = TypedRule.SAME_COLOR if mapping == "same_color" else TypedRule.CROSS_COLOR
        if implied is not expected_rule:
            raise ContractError("real informative event contradicts the scorer mapping")
        qwen_rule = row.get("qwen_final_rule")
        if not isinstance(qwen_rule, str) or qwen_rule not in {
            TypedRule.UNKNOWN.value,
            expected_rule.value,
        }:
            raise ContractError("verifier-certified Qwen rule is wrong for the real event")
        expected_provenance = "unknown" if qwen_rule == TypedRule.UNKNOWN.value else "qwen_verified"
        if row.get("qwen_final_provenance") != expected_provenance:
            raise ContractError("Qwen typed token provenance changed")
        pre_call = _call_contract(row["pre_reader_call"], query_point="pre_evidence")
        post_call = _call_contract(row["post_reader_call"], query_point="post_informative_interact")
        _validate_token_count(pre_call, pre, token_counter)
        _validate_token_count(post_call, post, token_counter)
        _pre_outcome, pre_rule, _pre_support = _replay_reader_call(pre_call, pre)
        post_outcome, post_rule, post_support = _replay_reader_call(post_call, post)
        if pre_rule != TypedRule.UNKNOWN.value:
            raise ContractError("pre-evidence Reader call certified a known rule")
        expected_final = post_rule if post_outcome == "accepted_known" else TypedRule.UNKNOWN.value
        if (
            row.get("qwen_final_rule") != expected_final
            or row.get("qwen_supporting_event_ids") != list(post_support)
            or post_call.get("belief_before") != TypedRule.UNKNOWN.value
            or post_call.get("belief_after") != expected_final
        ):
            raise ContractError("Qwen final token does not replay from its post-evidence receipt")
        import hashlib

        if (
            pre_call.get("prompt_sha256")
            != hashlib.sha256(reader_prompt(pre).encode("utf-8")).hexdigest()
            or post_call.get("prompt_sha256")
            != hashlib.sha256(reader_prompt(post).encode("utf-8")).hexdigest()
            or row.get("pre_semantic_signature") != semantic_signature(pre)
            or row.get("post_semantic_signature") != semantic_signature(post)
        ):
            raise ContractError("Reader prompt or normalized signature does not replay")
        outcomes[f"pre:{pre_call['outcome']}"] += 1
        outcomes[f"post:{post_call['outcome']}"] += 1
        if not all(
            isinstance(row.get(field), str) and len(str(row[field])) == 64
            for field in ("pre_semantic_signature", "post_semantic_signature")
        ):
            raise ContractError("acquisition semantic signatures are malformed")
        observed[key] = row
    if set(observed) != expected or len(rows) != int(
        config["fixed_denominator"]["formal_acquisition_rows"]
    ):
        raise ContractError("formal acquisition denominator is incomplete")
    return observed, outcomes


def validate_formal_acquisitions(
    rows: Sequence[Mapping[str, Any]],
    assignments: Sequence[Any],
    token_counter: TokenCounter,
) -> None:
    """Fail closed on the complete acquisition contract before model replay."""

    _validate_acquisitions(rows, assignments, token_counter)


def _decision_core(value: Mapping[str, Any]) -> tuple[Any, ...]:
    predictions = value.get("action_predictions")
    output_presence = (
        tuple(
            isinstance(item, Mapping)
            and item.get("score") is not None
            and item.get("predicted_successor_sha256") is not None
            for item in predictions
        )
        if isinstance(predictions, list)
        else None
    )
    return (
        value.get("predictor_route"),
        value.get("rule_input"),
        value.get("chosen_action_index"),
        value.get("chosen_action"),
        output_presence,
        value.get("model_output_status"),
        value.get("optimizer_updates"),
        value.get("prediction_written_to_fact_or_belief"),
    )


def _scientific_replay_core(value: Mapping[str, Any]) -> dict[str, Any]:
    """Drop backend-sensitive latent bytes/scores, retaining every scientific outcome."""

    decision = value.get("jepa_decision")
    if not isinstance(decision, Mapping):
        raise ContractError("JEPA replay row lacks its decision receipt")
    predictions = decision.get("action_predictions")
    if not isinstance(predictions, list):
        raise ContractError("JEPA replay row lacks action predictions")
    top_level = {key: item for key, item in value.items() if key != "jepa_decision"}
    top_level["jepa_decision"] = {
        key: decision.get(key)
        for key in (
            "schema",
            "stack_id",
            "predictor_route",
            "rule_input",
            "rule_input_source",
            "chosen_action_index",
            "chosen_action",
            "model_output_status",
            "optimizer_updates",
            "prediction_written_to_fact_or_belief",
        )
    } | {
        "action_predictions": [
            {
                "action_index": item.get("action_index"),
                "action": item.get("action"),
                "output_present": item.get("score") is not None
                and item.get("predicted_successor_sha256") is not None,
            }
            for item in predictions
            if isinstance(item, Mapping)
        ]
    }
    return top_level


def _finite_json_number(value: Any, *, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ContractError(f"{label} must be a JSON number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ContractError(f"{label} is outside the finite numeric range") from exc
    if not math.isfinite(result):
        raise ContractError(f"{label} is non-finite")
    return result


def _replay_diagnostics(
    observed: Mapping[Any, Mapping[str, Any]],
    replayed: Mapping[Any, Mapping[str, Any]],
) -> dict[str, Any]:
    bitwise_rows = 0
    successor_comparable = 0
    successor_matches = 0
    score_deltas: list[float] = []
    for key in observed:
        raw = observed[key]
        replay = replayed[key]
        bitwise_rows += int(canonical_sha256(raw) == canonical_sha256(replay))
        raw_predictions = raw["jepa_decision"]["action_predictions"]
        replay_predictions = replay["jepa_decision"]["action_predictions"]
        for raw_item, replay_item in zip(raw_predictions, replay_predictions, strict=True):
            raw_hash = raw_item.get("predicted_successor_sha256")
            replay_hash = replay_item.get("predicted_successor_sha256")
            if raw_hash is not None and replay_hash is not None:
                successor_comparable += 1
                successor_matches += int(raw_hash == replay_hash)
            raw_score = raw_item.get("score")
            replay_score = replay_item.get("score")
            if raw_score is not None and replay_score is not None:
                score_deltas.append(abs(float(raw_score) - float(replay_score)))
    return {
        "scientific_decision_replay_match": True,
        "bitwise_exact_replay_rows": bitwise_rows,
        "predicted_successor_hash_matches_comparable": [
            successor_matches,
            successor_comparable,
        ],
        "max_abs_action_score_delta": max(score_deltas) if score_deltas else None,
    }


def _registered_cell_facts(assignments: Sequence[Any]) -> dict[tuple[str, str], dict[str, Any]]:
    from .population import evaluation_cell_records

    action_order = tuple(load_config()["jepa"]["action_order"])
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for assignment in assignments:
        rows = evaluation_cell_records(assignment)
        for mapping in MAPPINGS:
            selected = sorted(
                (row for row in rows if row["mapping"] == mapping),
                key=lambda row: int(row["action_index"]),
            )
            if len(selected) != 5:
                raise ContractError("registered formal cell lacks five mapping-specific actions")
            if tuple(row.get("action") for row in selected) != action_order:
                raise ContractError("registered formal action labels differ from their indices")
            current_ids = {row.get("current_frame_id") for row in selected}
            if len(current_ids) != 1:
                raise ContractError("registered formal cell has multiple current frames")
            distances = [int(row["remaining_distance"]) for row in selected]
            gold_action = str(selected[0]["gold_action"])
            if gold_action not in action_order:
                raise ContractError("registered formal cell has an invalid gold action")
            gold = action_order.index(gold_action)
            oracle_length = 1 + min(distances)
            if distances.count(min(distances)) != 1 or 1 + distances[gold] != oracle_length:
                raise ContractError("registered formal cell lacks one exact gold action")
            result[(str(assignment.root_id), mapping)] = {
                "gold_action_index": gold,
                "oracle_completion_length": oracle_length,
                "distances": distances,
                "current_frame_sha256": str(next(iter(current_ids))),
                "successor_sha256": [str(row["next_frame_id"]) for row in selected],
            }
    if len(result) != 128:
        raise ContractError("registered formal cell-fact denominator changed")
    return result


def _validate_decision_payload(
    row: Mapping[str, Any],
    *,
    acquisition: Mapping[str, Any],
    mapping: str,
    stack_id: str,
    arm: str,
    facts: Mapping[str, Any],
    checkpoint_digest: str,
    action_order: Sequence[str],
) -> None:
    """Replay one JEPA receipt and its exact real-successor cost."""

    true_rule = "SAME_COLOR" if mapping == "same_color" else "CROSS_COLOR"
    qwen_rule = acquisition["qwen_final_rule"]
    expected_rule = {
        "oracle_rule_from_start_jepa": true_rule,
        "exact_online_event_jepa": true_rule,
        "qwen_online_verified_jepa": qwen_rule,
        "reader_output_blocked_blind_jepa": "UNKNOWN",
    }[arm]
    expected_source = {
        "oracle_rule_from_start_jepa": "oracle",
        "exact_online_event_jepa": "exact_event",
        "qwen_online_verified_jepa": acquisition["qwen_final_provenance"],
        "reader_output_blocked_blind_jepa": "unknown",
    }[arm]
    expected_route = "rule_blind_jepa" if expected_rule == "UNKNOWN" else "oracle_rule_jepa"
    if (
        row.get("typed_rule") != expected_rule
        or row.get("rule_input_source") != expected_source
        or row.get("predictor_route") != expected_route
    ):
        raise ContractError("typed token did not select the registered JEPA route")
    decision = row.get("jepa_decision")
    if not isinstance(decision, Mapping):
        raise ContractError("decision row lacks a JEPA receipt")
    action_predictions = decision.get("action_predictions")
    decision_optimizer_updates = decision.get("optimizer_updates")
    if (
        decision.get("schema") != "switchdoor-stage5-jepa-decision-v1"
        or decision.get("stack_id") != stack_id
        or decision.get("predictor_route") != expected_route
        or decision.get("rule_input") != expected_rule
        or decision.get("rule_input_source") != expected_source
        or not isinstance(action_predictions, list)
        or len(action_predictions) != 5
        or [item.get("action_index") for item in action_predictions if isinstance(item, Mapping)]
        != list(range(5))
        or not isinstance(decision_optimizer_updates, int)
        or isinstance(decision_optimizer_updates, bool)
        or decision_optimizer_updates != 0
        or decision.get("prediction_written_to_fact_or_belief") is not False
    ):
        raise ContractError("JEPA decision receipt violates the five-action firewall")
    chosen = row.get("chosen_action_index")
    if chosen is not None and (
        not isinstance(chosen, int) or isinstance(chosen, bool) or not 0 <= chosen < 5
    ):
        raise ContractError("decision selected an invalid action index")
    model_output_status = row.get("model_output_status")
    if not isinstance(model_output_status, str) or model_output_status not in {
        "ok",
        "invalid_model_output",
    }:
        raise ContractError("decision model-output status is unregistered")
    for index, item in enumerate(action_predictions):
        if not isinstance(item, Mapping) or set(item) != {
            "action_index",
            "action",
            "predicted_successor_sha256",
            "score",
        }:
            raise ContractError("JEPA action prediction receipt fields changed")
        action_index = item.get("action_index")
        if (
            not isinstance(action_index, int)
            or isinstance(action_index, bool)
            or action_index != index
            or item.get("action") != action_order[index]
        ):
            raise ContractError("JEPA action prediction order changed")
    if (
        decision.get("chosen_action_index") != row.get("chosen_action_index")
        or decision.get("model_output_status") != row.get("model_output_status")
        or decision.get("chosen_action")
        != (
            None
            if row.get("chosen_action_index") is None
            else action_order[int(row["chosen_action_index"])]
        )
    ):
        raise ContractError("top-level and JEPA decision receipts disagree")
    row_optimizer_updates = row.get("optimizer_updates")
    if (
        row.get("private_fields_seen_by_model") != []
        or row.get("prediction_entered_ledger_or_belief") is not False
        or not isinstance(row_optimizer_updates, int)
        or isinstance(row_optimizer_updates, bool)
        or row_optimizer_updates != 0
        or row.get("real_transition_replayed") is not True
    ):
        raise ContractError("decision input or prediction firewall changed")
    require_sha256(row.get("checkpoint_binding_sha256"), label="checkpoint binding")
    if row.get("checkpoint_binding_sha256") != checkpoint_digest:
        raise ContractError("decision row uses an unbound JEPA checkpoint stack")
    require_sha256(row.get("current_frame_sha256"), label="current frame")
    oracle_length = row.get("oracle_completion_length")
    failure_penalty = row.get("failure_penalty")
    gold_action_index = row.get("gold_action_index")
    remaining = row.get("selected_real_remaining_length")
    cost = _finite_json_number(
        row.get("post_feedback_penalized_primitive_action_cost"),
        label="decision cost",
    )
    if (
        not isinstance(oracle_length, int)
        or isinstance(oracle_length, bool)
        or oracle_length <= 0
        or not isinstance(failure_penalty, int)
        or isinstance(failure_penalty, bool)
        or failure_penalty
        != int(load_config()["analysis"]["failure_penalty_multiplier"]) * oracle_length
    ):
        raise ContractError("decision oracle length or penalty changed")
    if (
        not isinstance(gold_action_index, int)
        or isinstance(gold_action_index, bool)
        or gold_action_index != facts["gold_action_index"]
        or oracle_length != facts["oracle_completion_length"]
        or row.get("current_frame_sha256") != facts["current_frame_sha256"]
    ):
        raise ContractError("decision row differs from the registered exact cell")
    if chosen is None:
        if (
            remaining is not None
            or row.get("real_successor_frame_sha256") is not None
            or cost != float(failure_penalty)
            or row.get("model_output_status") == "ok"
        ):
            raise ContractError("failed decision did not retain the fixed penalty")
        if any(
            item.get("predicted_successor_sha256") is not None or item.get("score") is not None
            for item in action_predictions
        ):
            raise ContractError("invalid JEPA decision retained partial action scores")
        return
    assert isinstance(chosen, int)
    expected_remaining = facts["distances"][chosen]
    if (
        not isinstance(remaining, int)
        or isinstance(remaining, bool)
        or remaining != expected_remaining
        or cost != float(1 + remaining)
        or row.get("model_output_status") != "ok"
    ):
        raise ContractError("valid decision cost is not tied to its real successor")
    require_sha256(row.get("real_successor_frame_sha256"), label="real successor")
    if row.get("real_successor_frame_sha256") != facts["successor_sha256"][chosen]:
        raise ContractError("selected successor identity differs from exact replay")
    scores: list[float] = []
    for item in action_predictions:
        require_sha256(item.get("predicted_successor_sha256"), label="predicted successor")
        scores.append(_finite_json_number(item.get("score"), label="JEPA action score"))
    if chosen != max(range(5), key=lambda index: scores[index]):
        raise ContractError("JEPA chosen action does not match registered argmax tie-break")


def _validate_decisions(
    rows: Sequence[Mapping[str, Any]],
    assignments: Sequence[Any],
    acquisitions: Mapping[tuple[str, str, int], Mapping[str, Any]],
    checkpoint_binding_sha256: Mapping[str, str],
) -> dict[tuple[str, str, str, str], Mapping[str, Any]]:
    config = load_config()
    expected_sha = scientific_config_sha256()
    root_data = _expected_root_data(assignments)
    cell_facts = _registered_cell_facts(assignments)
    stacks = {str(stack["stack_id"]): stack for stack in config["jepa"]["stacks"]}
    if set(checkpoint_binding_sha256) != set(stacks):
        raise ContractError("scorer lacks the six independently validated checkpoint bindings")
    for stack_id, digest in checkpoint_binding_sha256.items():
        require_sha256(digest, label=f"checkpoint binding {stack_id}")
    expected = {
        (root, mapping, stack_id, arm)
        for root in root_data
        for mapping in MAPPINGS
        for stack_id in stacks
        for arm in ARMS
    }
    observed: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    observed_decision_ids: set[str] = set()
    acquisition_ids = {str(row["acquisition_id"]): row for row in acquisitions.values()}
    from .design import build_formal_schedule

    schedule = build_formal_schedule(assignments)
    schedule_positions = {
        (block.root_id, block.mapping, block.stack_id): {
            arm: index for index, arm in enumerate(block.arm_order)
        }
        for block in schedule
    }
    for row in rows:
        require_exact_fields(row, DECISION_FIELDS, label="decision row")
        if (
            row.get("schema") != "switchdoor-stage5-decision-row-v1"
            or row.get("protocol_id") != config["protocol_id"]
            or row.get("scientific_config_sha256") != expected_sha
        ):
            raise ContractError("decision protocol binding changed")
        key_values = tuple(row.get(field) for field in ("root_id", "mapping", "stack_id", "arm_id"))
        if any(not isinstance(value, str) or not value for value in key_values):
            raise ContractError("decision key is malformed")
        key = key_values
        if key not in expected or key in observed:
            raise ContractError("decision key is duplicate or out of registry")
        root, mapping, stack_id, arm = key
        stack = stacks[stack_id]
        reader_seed = row.get("reader_seed")
        execution_index = row.get("execution_index")
        if (
            not isinstance(reader_seed, int)
            or isinstance(reader_seed, bool)
            or reader_seed != stack["reader_seed"]
            or not isinstance(execution_index, int)
            or isinstance(execution_index, bool)
            or row.get("template_id") != root_data[root]["template_id"]
            or row.get("transform") != root_data[root]["transform"]
            or row.get("context_id") != root_data[root]["context_id"]
        ):
            raise ContractError("decision row differs from its paired assignment")
        acquisition = acquisition_ids.get(str(row.get("acquisition_id")))
        if acquisition is None or (
            acquisition.get("root_id"),
            acquisition.get("mapping"),
            acquisition.get("reader_seed"),
        ) != (root, mapping, stack["reader_seed"]):
            raise ContractError("decision references the wrong shared acquisition")
        expected_decision_id = f"s5d_{canonical_sha256({'acquisition_id': row['acquisition_id'], 'stack_id': stack_id, 'arm_id': arm})[:24]}"
        if (
            row.get("decision_id") != expected_decision_id
            or expected_decision_id in observed_decision_ids
            or execution_index != schedule_positions[(root, mapping, stack_id)][arm]
        ):
            raise ContractError("decision identity or randomized arm position changed")
        observed_decision_ids.add(expected_decision_id)
        _validate_decision_payload(
            row,
            acquisition=acquisition,
            mapping=mapping,
            stack_id=stack_id,
            arm=arm,
            facts=cell_facts[(root, mapping)],
            checkpoint_digest=checkpoint_binding_sha256[stack_id],
            action_order=tuple(config["jepa"]["action_order"]),
        )
        observed[key] = row
    if set(observed) != expected or len(rows) != int(
        config["fixed_denominator"]["formal_decision_rows"]
    ):
        raise ContractError("formal decision denominator is incomplete")

    for root in root_data:
        for mapping in MAPPINGS:
            for stack_id in stacks:
                oracle = observed[(root, mapping, stack_id, "oracle_rule_from_start_jepa")]
                exact = observed[(root, mapping, stack_id, "exact_online_event_jepa")]
                if _decision_core(oracle["jepa_decision"]) != _decision_core(
                    exact["jepa_decision"]
                ):
                    raise ContractError("oracle and exact post-feedback decisions differ")
                qwen = observed[(root, mapping, stack_id, "qwen_online_verified_jepa")]
                blocked = observed[(root, mapping, stack_id, "reader_output_blocked_blind_jepa")]
                acquisition = acquisitions[(root, mapping, int(stacks[stack_id]["reader_seed"]))]
                if acquisition["qwen_final_rule"] == "UNKNOWN" and _decision_core(
                    qwen["jepa_decision"]
                ) != _decision_core(blocked["jepa_decision"]):
                    raise ContractError("UNKNOWN Qwen arm differs from the blocked blind route")
                if acquisition["qwen_final_rule"] != "UNKNOWN" and _decision_core(
                    qwen["jepa_decision"]
                ) != _decision_core(exact["jepa_decision"]):
                    raise ContractError(
                        "verified Qwen arm differs from the exact conditioned route"
                    )
    return observed


def validate_formal_decisions(
    acquisitions: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    assignments: Sequence[Any],
    *,
    checkpoint_binding_sha256: Mapping[str, str],
    token_counter: TokenCounter,
) -> None:
    """Fail closed on formal decision semantics before loading JEPA models."""

    acquisition_map, _outcomes = _validate_acquisitions(acquisitions, assignments, token_counter)
    _validate_decisions(
        decisions,
        assignments,
        acquisition_map,
        checkpoint_binding_sha256,
    )


def _bridge_stack_ids() -> dict[int, str]:
    bridge_order = int(load_config()["population"]["bridge"]["jepa_order_seed"])
    result = {
        int(stack["reader_seed"]): str(stack["stack_id"])
        for stack in load_config()["jepa"]["stacks"]
        if int(stack["order_seed"]) == bridge_order
    }
    if set(result) != {0, 1, 2}:
        raise ContractError("bridge scorer cannot resolve its three registered stacks")
    return result


def _registered_bridge_cell_facts() -> dict[str, dict[str, Any]]:
    from .population import bridge_cell_transitions

    action_order = tuple(load_config()["jepa"]["action_order"])
    rows = [dict(item.record) for item in bridge_cell_transitions()]
    result: dict[str, dict[str, Any]] = {}
    for mapping in MAPPINGS:
        selected = sorted(
            (row for row in rows if row["mapping"] == mapping),
            key=lambda row: int(row["action_index"]),
        )
        if len(selected) != 5:
            raise ContractError("registered bridge cell lacks five mapping-specific actions")
        if tuple(row.get("action") for row in selected) != action_order:
            raise ContractError("registered bridge action labels differ from their indices")
        current_ids = {row.get("current_frame_id") for row in selected}
        if len(current_ids) != 1:
            raise ContractError("registered bridge cell has multiple current frames")
        distances = [int(row["remaining_distance"]) for row in selected]
        gold_action = str(selected[0]["gold_action"])
        if gold_action not in action_order:
            raise ContractError("registered bridge cell has an invalid gold action")
        gold = action_order.index(gold_action)
        oracle_length = 1 + min(distances)
        if distances.count(min(distances)) != 1 or 1 + distances[gold] != oracle_length:
            raise ContractError("registered bridge cell lacks one exact gold action")
        result[mapping] = {
            "gold_action_index": gold,
            "oracle_completion_length": oracle_length,
            "distances": distances,
            "current_frame_sha256": str(next(iter(current_ids))),
            "successor_sha256": [str(row["next_frame_id"]) for row in selected],
        }
    return result


def _validate_bridge_acquisitions(
    rows: Sequence[Mapping[str, Any]],
    token_counter: TokenCounter,
) -> tuple[dict[tuple[str, int], Mapping[str, Any]], Counter[str]]:
    from .history import BRIDGE_TEMPLATE, build_diagnostic_history
    from .population import bridge_assignment

    config = load_config()
    assignment = bridge_assignment()
    stack_ids = _bridge_stack_ids()
    expected = {(mapping, seed) for mapping in MAPPINGS for seed in range(3)}
    observed: dict[tuple[str, int], Mapping[str, Any]] = {}
    outcomes: Counter[str] = Counter()
    for row in rows:
        require_exact_fields(row, BRIDGE_ACQUISITION_FIELDS, label="bridge acquisition row")
        if (
            row.get("schema") != "switchdoor-stage5-bridge-acquisition-v1"
            or row.get("protocol_id") != config["protocol_id"]
            or row.get("scientific_config_sha256") != scientific_config_sha256()
        ):
            raise ContractError("bridge acquisition protocol binding changed")
        mapping_value = row.get("mapping")
        seed_value = row.get("reader_seed")
        if (
            not isinstance(mapping_value, str)
            or not isinstance(seed_value, int)
            or isinstance(seed_value, bool)
        ):
            raise ContractError("bridge acquisition key is malformed")
        key = (mapping_value, seed_value)
        if key not in expected or key in observed:
            raise ContractError("bridge acquisition key is duplicate or out of registry")
        mapping, reader_seed = key
        if (
            row.get("root_id") != assignment.root_id
            or row.get("stack_id") != stack_ids[reader_seed]
            or row.get("template_id") != BRIDGE_TEMPLATE.template_id
            or row.get("transform") != assignment.transform
            or row.get("context_id") != assignment.context_id
        ):
            raise ContractError("bridge acquisition differs from its registered cell")
        expected_id = f"s5ba_{canonical_sha256({'root_id': assignment.root_id, 'mapping': mapping, 'reader_seed': reader_seed, 'stack_id': stack_ids[reader_seed], 'template_id': BRIDGE_TEMPLATE.template_id})[:24]}"
        if row.get("acquisition_id") != expected_id:
            raise ContractError("bridge acquisition identity is not reproducible")
        if (
            not isinstance(row.get("reader_call_count"), int)
            or isinstance(row.get("reader_call_count"), bool)
            or row.get("reader_call_count") != 1
            or row.get("qwen_blocked_shared_receipt") is not True
            or row.get("blocked_final_rule") != TypedRule.UNKNOWN.value
            or row.get("private_fields_seen_by_reader") != []
            or row.get("prediction_entered_ledger") is not False
        ):
            raise ContractError("bridge Reader firewall changed")
        if not isinstance(row.get("post_events"), list):
            raise ContractError("bridge event ledger must be an array")
        post = tuple(_event(value) for value in row["post_events"])
        expected_history = build_diagnostic_history(BRIDGE_TEMPLATE, mapping)
        if post != expected_history.post_events:
            raise ContractError("bridge ledger differs from the registered real RGB history")
        call = _call_contract(row["reader_call"], query_point="bridge_post")
        _validate_token_count(call, post, token_counter)
        outcome, replay_rule, support = _replay_reader_call(call, post)
        expected_rule = (
            TypedRule.SAME_COLOR.value if mapping == "same_color" else TypedRule.CROSS_COLOR.value
        )
        final_rule = replay_rule if outcome == "accepted_known" else TypedRule.UNKNOWN.value
        if not isinstance(final_rule, str) or final_rule not in {
            TypedRule.UNKNOWN.value,
            expected_rule,
        }:
            raise ContractError("bridge verifier-certified a rule contradicted by its real event")
        provenance = "unknown" if final_rule == TypedRule.UNKNOWN.value else "qwen_verified"
        if (
            row.get("qwen_final_rule") != final_rule
            or row.get("qwen_final_provenance") != provenance
            or row.get("qwen_supporting_event_ids") != list(support)
            or call.get("belief_before") != TypedRule.UNKNOWN.value
            or call.get("belief_after") != final_rule
            or row.get("post_semantic_signature") != semantic_signature(post)
        ):
            raise ContractError("bridge final token does not replay from its Reader receipt")
        import hashlib

        if (
            call.get("prompt_sha256")
            != hashlib.sha256(reader_prompt(post).encode("utf-8")).hexdigest()
        ):
            raise ContractError("bridge Reader prompt does not replay")
        observed[key] = row
        outcomes[outcome] += 1
    if set(observed) != expected or len(rows) != int(
        config["population"]["bridge"]["census_cells"]
    ):
        raise ContractError("bridge acquisition denominator is incomplete")
    return observed, outcomes


def validate_bridge_acquisitions(
    rows: Sequence[Mapping[str, Any]], token_counter: TokenCounter
) -> None:
    """Fail closed on bridge acquisition bytes before model replay."""

    _validate_bridge_acquisitions(rows, token_counter)


def validate_bridge_decisions(
    acquisitions: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    *,
    checkpoint_binding_sha256: Mapping[str, str],
    token_counter: TokenCounter,
) -> None:
    """Fail closed on bridge decision semantics before loading JEPA models."""

    score_bridge_census(
        acquisitions,
        decisions,
        decisions,
        checkpoint_binding_sha256=checkpoint_binding_sha256,
        token_counter=token_counter,
    )


def score_bridge_census(
    acquisitions: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    replayed_decisions: Sequence[Mapping[str, Any]],
    *,
    checkpoint_binding_sha256: Mapping[str, str],
    token_counter: TokenCounter,
) -> dict[str, Any]:
    """Validate and aggregate the six-cell interface census without inferential CI."""

    from .population import bridge_assignment

    config = load_config()
    acquisition_map, outcome_counts = _validate_bridge_acquisitions(acquisitions, token_counter)
    assignment = bridge_assignment()
    facts = _registered_bridge_cell_facts()
    stack_ids = _bridge_stack_ids()
    all_stack_ids = {str(stack["stack_id"]) for stack in config["jepa"]["stacks"]}
    if set(checkpoint_binding_sha256) != all_stack_ids:
        raise ContractError("bridge scorer lacks all six independently validated bindings")
    for stack_id, digest in checkpoint_binding_sha256.items():
        require_sha256(digest, label=f"checkpoint binding {stack_id}")
    expected = {(mapping, seed, arm) for mapping in MAPPINGS for seed in range(3) for arm in ARMS}
    observed: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    action_order = tuple(config["jepa"]["action_order"])
    acquisition_ids = {str(row["acquisition_id"]): row for row in acquisition_map.values()}
    decision_ids: set[str] = set()
    for row in decisions:
        require_exact_fields(row, DECISION_FIELDS, label="bridge decision row")
        if (
            row.get("schema") != "switchdoor-stage5-decision-row-v1"
            or row.get("protocol_id") != config["protocol_id"]
            or row.get("scientific_config_sha256") != scientific_config_sha256()
        ):
            raise ContractError("bridge decision protocol binding changed")
        mapping_value = row.get("mapping")
        seed_value = row.get("reader_seed")
        arm_value = row.get("arm_id")
        if (
            not isinstance(mapping_value, str)
            or not isinstance(seed_value, int)
            or isinstance(seed_value, bool)
            or not isinstance(arm_value, str)
        ):
            raise ContractError("bridge decision key is malformed")
        key = (mapping_value, seed_value, arm_value)
        if key not in expected or key in observed:
            raise ContractError("bridge decision key is duplicate or out of registry")
        mapping, reader_seed, arm = key
        stack_id = stack_ids[reader_seed]
        acquisition = acquisition_ids.get(str(row.get("acquisition_id")))
        if acquisition is None or (
            acquisition.get("mapping"),
            acquisition.get("reader_seed"),
            acquisition.get("stack_id"),
        ) != (mapping, reader_seed, stack_id):
            raise ContractError("bridge decision references the wrong shared acquisition")
        rotation = (reader_seed * 2 + MAPPINGS.index(mapping)) % len(ARMS)
        arm_order = ARMS[rotation:] + ARMS[:rotation]
        expected_id = f"s5d_{canonical_sha256({'acquisition_id': row['acquisition_id'], 'stack_id': stack_id, 'arm_id': arm})[:24]}"
        execution_index = row.get("execution_index")
        if (
            row.get("decision_id") != expected_id
            or expected_id in decision_ids
            or row.get("root_id") != assignment.root_id
            or row.get("stack_id") != stack_id
            or row.get("template_id") != "bridge_shortest"
            or row.get("transform") != assignment.transform
            or row.get("context_id") != assignment.context_id
            or not isinstance(execution_index, int)
            or isinstance(execution_index, bool)
            or execution_index != arm_order.index(arm)
        ):
            raise ContractError("bridge decision identity or registered position changed")
        decision_ids.add(expected_id)
        _validate_decision_payload(
            row,
            acquisition=acquisition,
            mapping=mapping,
            stack_id=stack_id,
            arm=arm,
            facts=facts[mapping],
            checkpoint_digest=checkpoint_binding_sha256[stack_id],
            action_order=action_order,
        )
        observed[key] = row
    if set(observed) != expected or len(decisions) != int(
        config["fixed_denominator"]["bridge_decision_rows"]
    ):
        raise ContractError("bridge decision denominator is incomplete")
    replayed = _validate_bridge_decision_replay(
        acquisitions=acquisitions,
        decisions=replayed_decisions,
        checkpoint_binding_sha256=checkpoint_binding_sha256,
        token_counter=token_counter,
    )
    if any(
        _scientific_replay_core(observed[key]) != _scientific_replay_core(replayed[key])
        for key in expected
    ):
        raise ContractError("bridge scientific decisions differ from frozen-model replay")
    replay_diagnostics = _replay_diagnostics(observed, replayed)
    oracle_exact_identity = 0
    qwen_unknown = 0
    qwen_verified = 0
    for mapping in MAPPINGS:
        for seed in range(3):
            oracle = observed[(mapping, seed, "oracle_rule_from_start_jepa")]
            exact = observed[(mapping, seed, "exact_online_event_jepa")]
            qwen = observed[(mapping, seed, "qwen_online_verified_jepa")]
            blocked = observed[(mapping, seed, "reader_output_blocked_blind_jepa")]
            if _decision_core(oracle["jepa_decision"]) != _decision_core(exact["jepa_decision"]):
                raise ContractError("bridge oracle and exact decisions differ")
            oracle_exact_identity += 1
            if acquisition_map[(mapping, seed)]["qwen_final_rule"] == "UNKNOWN":
                qwen_unknown += 1
                if _decision_core(qwen["jepa_decision"]) != _decision_core(
                    blocked["jepa_decision"]
                ):
                    raise ContractError("bridge UNKNOWN Qwen route differs from paired blind")
            else:
                qwen_verified += 1
                if _decision_core(qwen["jepa_decision"]) != _decision_core(exact["jepa_decision"]):
                    raise ContractError("bridge verified Qwen route differs from exact conditioned")
    model_status = Counter(str(row["model_output_status"]) for row in decisions)
    binding_set_sha256 = canonical_sha256(dict(sorted(checkpoint_binding_sha256.items())))
    return {
        "schema": "switchdoor-stage5-bridge-census-v1",
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "status": "BRIDGE_INTERFACE_CENSUS_COMPLETE",
        "interface_census_only": True,
        "included_in_primary": False,
        "promotion_eligible": False,
        "sampling_interval": None,
        "execution": {
            "cells_expected_observed": [6, len(acquisitions)],
            "reader_calls_expected_observed": [6, len(acquisitions)],
            "decision_rows_expected_observed": [24, len(decisions)],
            "independent_jepa_replay_rows": len(replayed_decisions),
            **replay_diagnostics,
            "unique_registered_keys": True,
            "bound_stack_count": 3,
            "all_six_stack_binding_set_sha256": binding_set_sha256,
        },
        "reader": {
            "outcome_counts": dict(sorted(outcome_counts.items())),
            "verified_known_cells": qwen_verified,
            "unknown_or_failed_cells": qwen_unknown,
            "verified_mapping_correct_cells": qwen_verified,
            "qwen_blocked_shared_receipt_cells": 6,
        },
        "routing": {
            "verified_to_conditioned_cells": qwen_verified,
            "unknown_to_paired_blind_cells": qwen_unknown,
            "blocked_to_paired_blind_cells": 6,
            "route_contract_passed": True,
        },
        "decision": {
            "oracle_exact_identity_cells": oracle_exact_identity,
            "five_action_schema_rows": 24,
            "model_output_status_counts": dict(sorted(model_status.items())),
        },
        "raw_artifacts_remain_server_internal": True,
    }


def _validate_bridge_decision_replay(
    *,
    acquisitions: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    checkpoint_binding_sha256: Mapping[str, str],
    token_counter: TokenCounter,
) -> dict[tuple[str, int, str], Mapping[str, Any]]:
    """Validate a generated bridge replay without recursively requesting another replay."""

    from .population import bridge_assignment

    config = load_config()
    acquisition_map, _outcomes = _validate_bridge_acquisitions(acquisitions, token_counter)
    assignment = bridge_assignment()
    facts = _registered_bridge_cell_facts()
    stack_ids = _bridge_stack_ids()
    expected = {(mapping, seed, arm) for mapping in MAPPINGS for seed in range(3) for arm in ARMS}
    action_order = tuple(config["jepa"]["action_order"])
    acquisition_ids = {str(row["acquisition_id"]): row for row in acquisition_map.values()}
    observed: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    decision_ids: set[str] = set()
    for row in decisions:
        require_exact_fields(row, DECISION_FIELDS, label="bridge replay decision row")
        mapping_value = row.get("mapping")
        seed_value = row.get("reader_seed")
        arm_value = row.get("arm_id")
        if (
            not isinstance(mapping_value, str)
            or not isinstance(seed_value, int)
            or isinstance(seed_value, bool)
            or not isinstance(arm_value, str)
        ):
            raise ContractError("bridge replay decision key is malformed")
        key = (mapping_value, seed_value, arm_value)
        if key not in expected or key in observed:
            raise ContractError("bridge replay key is duplicate or out of registry")
        mapping, reader_seed, arm = key
        stack_id = stack_ids[reader_seed]
        acquisition = acquisition_ids.get(str(row.get("acquisition_id")))
        rotation = (reader_seed * 2 + MAPPINGS.index(mapping)) % len(ARMS)
        arm_order = ARMS[rotation:] + ARMS[:rotation]
        expected_id = f"s5d_{canonical_sha256({'acquisition_id': row.get('acquisition_id'), 'stack_id': stack_id, 'arm_id': arm})[:24]}"
        execution_index = row.get("execution_index")
        if (
            acquisition is None
            or row.get("schema") != "switchdoor-stage5-decision-row-v1"
            or row.get("protocol_id") != config["protocol_id"]
            or row.get("scientific_config_sha256") != scientific_config_sha256()
            or row.get("decision_id") != expected_id
            or expected_id in decision_ids
            or row.get("root_id") != assignment.root_id
            or row.get("stack_id") != stack_id
            or row.get("template_id") != "bridge_shortest"
            or row.get("transform") != assignment.transform
            or row.get("context_id") != assignment.context_id
            or not isinstance(execution_index, int)
            or isinstance(execution_index, bool)
            or execution_index != arm_order.index(arm)
        ):
            raise ContractError("bridge replay decision identity changed")
        decision_ids.add(expected_id)
        _validate_decision_payload(
            row,
            acquisition=acquisition,
            mapping=mapping,
            stack_id=stack_id,
            arm=arm,
            facts=facts[mapping],
            checkpoint_digest=checkpoint_binding_sha256[stack_id],
            action_order=action_order,
        )
        observed[key] = row
    if set(observed) != expected or len(decisions) != 24:
        raise ContractError("bridge replay denominator is incomplete")
    return observed


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def stratified_root_bootstrap(
    root_values: Mapping[str, float],
    root_strata: Mapping[str, str],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    if set(root_values) != set(root_strata) or len(root_values) != 64 or draws < 100:
        raise ContractError("stratified bootstrap requires the complete 64-root population")
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for root, stratum in root_strata.items():
        value = float(root_values[root])
        if not math.isfinite(value):
            raise ContractError("root statistic is non-finite")
        by_stratum[stratum].append(root)
    if len(by_stratum) != 16 or any(len(roots) != 4 for roots in by_stratum.values()):
        raise ContractError("history-template bootstrap strata changed")
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(draws):
        selected: list[float] = []
        for stratum in sorted(by_stratum):
            roots = sorted(by_stratum[stratum])
            selected.extend(float(root_values[roots[rng.randrange(4)]]) for _ in range(4))
        samples.append(sum(selected) / len(selected))
    estimate = sum(float(value) for value in root_values.values()) / len(root_values)
    return {
        "independent_roots_n": 64,
        "history_template_strata": 16,
        "estimate": estimate,
        "ci95": [_quantile(samples, 0.025), _quantile(samples, 0.975)],
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }


def stratified_root_ratio_bootstrap(
    numerator_roots: Mapping[str, float],
    denominator_roots: Mapping[str, float],
    root_strata: Mapping[str, str],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap the ratio of two paired aggregate root contrasts."""

    if (
        set(numerator_roots) != set(denominator_roots)
        or set(numerator_roots) != set(root_strata)
        or len(root_strata) != 64
        or draws < 100
    ):
        raise ContractError("ratio bootstrap requires the complete paired 64-root population")
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for root, stratum in root_strata.items():
        numerator = float(numerator_roots[root])
        denominator = float(denominator_roots[root])
        if not math.isfinite(numerator) or not math.isfinite(denominator):
            raise ContractError("ratio-bootstrap root statistic is non-finite")
        by_stratum[stratum].append(root)
    if len(by_stratum) != 16 or any(len(roots) != 4 for roots in by_stratum.values()):
        raise ContractError("ratio-bootstrap history strata changed")
    numerator_mean = sum(float(value) for value in numerator_roots.values()) / 64
    denominator_mean = sum(float(value) for value in denominator_roots.values()) / 64
    base = {
        "definition": "ratio_of_paired_aggregate_root_contrasts",
        "independent_roots_n": 64,
        "history_template_strata": 16,
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }
    if denominator_mean <= 0:
        return {
            **base,
            "estimate": None,
            "ci95": None,
            "positive_denominator_draws": 0,
            "nonpositive_denominator_draws": draws,
            "reason": "aggregate_exact_headroom_not_positive",
        }
    rng = random.Random(seed)
    samples: list[float] = []
    nonpositive = 0
    for _ in range(draws):
        selected: list[str] = []
        for stratum in sorted(by_stratum):
            roots = sorted(by_stratum[stratum])
            selected.extend(roots[rng.randrange(4)] for _ in range(4))
        numerator_draw = sum(float(numerator_roots[root]) for root in selected) / 64
        denominator_draw = sum(float(denominator_roots[root]) for root in selected) / 64
        if denominator_draw <= 0:
            nonpositive += 1
        else:
            samples.append(numerator_draw / denominator_draw)
    result: dict[str, Any] = {
        **base,
        "estimate": numerator_mean / denominator_mean,
        "positive_denominator_draws": len(samples),
        "nonpositive_denominator_draws": nonpositive,
    }
    if nonpositive:
        result.update(
            {
                "ci95": None,
                "reason": "one_or_more_bootstrap_exact_headroom_denominators_not_positive",
            }
        )
    else:
        result["ci95"] = [_quantile(samples, 0.025), _quantile(samples, 0.975)]
    return result


def _arm_root_means(
    decisions: Mapping[tuple[str, str, str, str], Mapping[str, Any]],
    roots: Sequence[str],
    stacks: Sequence[str],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for root in roots:
            values = [
                float(
                    decisions[(root, mapping, stack, arm)][
                        "post_feedback_penalized_primitive_action_cost"
                    ]
                )
                for mapping in MAPPINGS
                for stack in stacks
            ]
            if len(values) != 12:
                raise ContractError("root arm does not contain twelve paired repeats")
            result[arm][root] = sum(values) / len(values)
    return result


def _reader_diagnostics(acquisitions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    unique: dict[tuple[int, str, str], list[str]] = defaultdict(list)
    for row in acquisitions:
        seed = int(row["reader_seed"])
        for point, signature, receipt in (
            ("pre", row["pre_semantic_signature"], row["pre_reader_call"]),
            ("post", row["post_semantic_signature"], row["post_reader_call"]),
        ):
            unique[(seed, point, str(signature))].append(str(receipt["outcome"]))
    unanimous: Counter[str] = Counter()
    nonunanimous_patterns: Counter[str] = Counter()
    multiplicities: Counter[int] = Counter()
    for values in unique.values():
        counts = Counter(values)
        multiplicities[len(values)] += 1
        if len(counts) == 1:
            unanimous[next(iter(counts))] += 1
        else:
            pattern = "|".join(f"{outcome}:{count}" for outcome, count in sorted(counts.items()))
            nonunanimous_patterns[pattern] += 1
    return {
        "scope": "finite_registered_semantic_signature_census_no_sampling_interval",
        "unique_seed_query_signatures": len(unique),
        "raw_registered_calls": len(acquisitions) * 2,
        "unanimous_signature_outcome_counts": dict(sorted(unanimous.items())),
        "nonunanimous_repeated_signatures": sum(len(set(values)) > 1 for values in unique.values()),
        "nonunanimous_signature_pattern_counts": dict(sorted(nonunanimous_patterns.items())),
        "signature_call_multiplicity_counts": {
            str(key): value for key, value in sorted(multiplicities.items())
        },
        "sampling_interval": None,
    }


def score_formal_panel(
    acquisitions: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    replayed_decisions: Sequence[Mapping[str, Any]],
    assignments: Sequence[Any],
    *,
    checkpoint_binding_sha256: Mapping[str, str],
    execution_incident_counts: Mapping[str, int],
    token_counter: TokenCounter,
) -> dict[str, Any]:
    """Validate all rows first, then compute the preregistered root-level estimands."""

    expected_incident_fields = {
        "scientific_deviation_count",
        "resolved_infrastructure_incident_count",
        "unresolved_infrastructure_incident_count",
        "infrastructure_missing_key_count",
    }
    if (
        set(execution_incident_counts) != expected_incident_fields
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in execution_incident_counts.values()
        )
        or execution_incident_counts["scientific_deviation_count"] != 0
        or execution_incident_counts["unresolved_infrastructure_incident_count"] != 0
        or execution_incident_counts["infrastructure_missing_key_count"] != 0
    ):
        raise ContractError("formal score requires a deviation-free complete execution audit")

    acquisition_map, outcome_counts = _validate_acquisitions(
        acquisitions, assignments, token_counter
    )
    decision_map = _validate_decisions(
        decisions,
        assignments,
        acquisition_map,
        checkpoint_binding_sha256,
    )
    replay_map = _validate_decisions(
        replayed_decisions,
        assignments,
        acquisition_map,
        checkpoint_binding_sha256,
    )
    if any(
        _scientific_replay_core(decision_map[key]) != _scientific_replay_core(replay_map[key])
        for key in decision_map
    ):
        raise ContractError("formal scientific decisions differ from frozen-model replay")
    replay_diagnostics = _replay_diagnostics(decision_map, replay_map)
    root_data = _expected_root_data(assignments)
    facts = _registered_cell_facts(assignments)
    roots = sorted(root_data)
    stacks = [str(row["stack_id"]) for row in load_config()["jepa"]["stacks"]]
    arm_means = _arm_root_means(decision_map, roots, stacks)
    primary_roots = {
        root: arm_means["reader_output_blocked_blind_jepa"][root]
        - arm_means["qwen_online_verified_jepa"][root]
        for root in roots
    }
    exact_roots = {
        root: arm_means["reader_output_blocked_blind_jepa"][root]
        - arm_means["exact_online_event_jepa"][root]
        for root in roots
    }
    strata = {root: root_data[root]["template_id"] for root in roots}
    bootstrap = load_config()["analysis"]["bootstrap"]
    primary = stratified_root_bootstrap(
        primary_roots,
        strata,
        draws=int(bootstrap["draws"]),
        seed=int(bootstrap["seed"]),
    )
    exact = stratified_root_bootstrap(
        exact_roots,
        strata,
        draws=int(bootstrap["draws"]),
        seed=int(bootstrap["seed"]) + 1,
    )
    recovery_fraction = stratified_root_ratio_bootstrap(
        primary_roots,
        exact_roots,
        strata,
        draws=int(bootstrap["draws"]),
        seed=int(bootstrap["seed"]) + 2,
    )
    per_stack: dict[str, float] = {}
    for stack in stacks:
        differences = [
            float(
                decision_map[(root, mapping, stack, "reader_output_blocked_blind_jepa")][
                    "post_feedback_penalized_primitive_action_cost"
                ]
            )
            - float(
                decision_map[(root, mapping, stack, "qwen_online_verified_jepa")][
                    "post_feedback_penalized_primitive_action_cost"
                ]
            )
            for root in roots
            for mapping in MAPPINGS
        ]
        per_stack[stack] = sum(differences) / len(differences)

    derived_structural_headroom = sum(
        facts[(root, "same_color")]["gold_action_index"]
        != facts[(root, "cross_color")]["gold_action_index"]
        for root in roots
    )
    structural_headroom_roots = derived_structural_headroom
    exact_mean = float(exact["estimate"])
    primary_mean = float(primary["estimate"])
    if structural_headroom_roots == 0:
        result_state = "INDETERMINATE_NO_STRUCTURAL_HEADROOM"
    elif structural_headroom_roots != 64:
        raise ContractError("structural headroom audit must cover all formal roots")
    elif exact_mean <= 0:
        result_state = "JEPA_CONTEXT_BRIDGE_FAILED"
    elif primary_mean <= 0:
        result_state = "VALID_NO_READER_GAIN"
    elif float(primary["ci95"][0]) <= 0 or float(exact["ci95"][0]) <= 0:
        result_state = "VALID_INCONCLUSIVE"
    elif not all(value > 0 for value in per_stack.values()):
        result_state = "UNSTABLE_READER_JEPA_BRIDGE"
    else:
        result_state = "QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE"
    if result_state not in RESULT_STATES:
        raise ContractError("unregistered result state")

    failure_counts = Counter(str(row["model_output_status"]) for row in decisions)
    qwen_known = sum(row["qwen_final_rule"] != "UNKNOWN" for row in acquisitions)
    binding_set_sha256 = canonical_sha256(dict(sorted(checkpoint_binding_sha256.items())))
    stack_values = sorted(per_stack.values())
    stack_summary = {
        "registered_stack_count": len(stack_values),
        "positive_direction_count": sum(value > 0 for value in stack_values),
        "minimum": stack_values[0],
        "median": (stack_values[2] + stack_values[3]) / 2,
        "maximum": stack_values[-1],
    }
    arm_root_mean_cost = {
        arm: sum(values.values()) / len(values) for arm, values in arm_means.items()
    }
    qualification_checks = {
        "execution_contract_valid": True,
        "structural_headroom_all_roots": structural_headroom_roots == 64,
        "exact_headroom_estimate_positive": exact_mean > 0,
        "exact_headroom_ci_lower_positive": float(exact["ci95"][0]) > 0,
        "primary_estimate_positive": primary_mean > 0,
        "primary_ci_lower_positive": float(primary["ci95"][0]) > 0,
        "all_six_stack_directions_positive": all(value > 0 for value in per_stack.values()),
        "qualified": result_state == "QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE",
    }
    return {
        "schema": "switchdoor-stage5-formal-score-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "result_state": result_state,
        "execution": {
            "formal_roots_expected_observed": [64, len(roots)],
            "acquisition_rows_expected_observed": [384, len(acquisitions)],
            "reader_calls_expected_observed": [768, len(acquisitions) * 2],
            "decision_rows_expected_observed": [3072, len(decisions)],
            "independent_jepa_replay_rows": len(replayed_decisions),
            **replay_diagnostics,
            "independent_n": 64,
            "model_seeds_count_as_independent_n": False,
            "model_output_status_counts": dict(sorted(failure_counts.items())),
            "reader_outcome_counts": dict(sorted(outcome_counts.items())),
            "all_six_stack_binding_set_sha256": binding_set_sha256,
        },
        "primary": primary,
        "exact_headroom": exact,
        "reader_recovery_fraction": recovery_fraction,
        "per_stack_primary_direction": per_stack,
        "stack_primary_summary": stack_summary,
        "arm_root_mean_cost": arm_root_mean_cost,
        "penalized_rows": int(failure_counts.get("invalid_model_output", 0)),
        "oracle_exact_identity_blocks": 64 * len(MAPPINGS) * len(stacks),
        "routing_counts": {
            "qwen_verified_to_conditioned_decision_rows": 2 * qwen_known,
            "qwen_unknown_or_failed_to_blind_decision_rows": 2 * (len(acquisitions) - qwen_known),
            "blocked_to_blind_decision_rows": 64 * len(MAPPINGS) * len(stacks),
            "exact_to_conditioned_decision_rows": 64 * len(MAPPINGS) * len(stacks),
        },
        "validity_checks": {
            "registered_fresh_root_population_replayed": True,
            "shared_acquisition_and_four_arm_roster_replayed": True,
            "reader_and_model_input_firewalls_replayed": True,
            "checkpoint_stack_binding_replayed": True,
            "unique_registered_keys_replayed": True,
            "action_level_independent_jepa_replay": True,
            "optimizer_updates_zero": True,
        },
        "incident_counts": dict(execution_incident_counts),
        "qualification_checks": qualification_checks,
        "reader_diagnostics": _reader_diagnostics(acquisitions),
        "qwen_verified_acquisitions": qwen_known,
        "qwen_verified_acquisition_fraction": qwen_known / len(acquisitions),
        "structural_headroom_roots": structural_headroom_roots,
        "bridge_interface_census_promotion_eligible": False,
        "raw_artifacts_remain_server_internal": True,
        "claim_boundary": load_config()["claim_boundary"],
    }


def invalid_score(
    reason: str, *, execution_incident_counts: Mapping[str, int] | None = None
) -> dict[str, Any]:
    if reason not in INVALID_REASON_CODES:
        raise ContractError("invalid score needs a registered non-sensitive reason code")
    result: dict[str, Any] = {
        "schema": "switchdoor-stage5-formal-score-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "result_state": "INVALID_EXECUTION_CONTRACT",
        "invalid_reason": reason,
        "raw_artifacts_remain_server_internal": True,
        "claim_boundary": load_config()["claim_boundary"],
    }
    if execution_incident_counts is not None:
        result["incident_counts"] = dict(execution_incident_counts)
    return result


__all__ = [
    "ACQUISITION_FIELDS",
    "BRIDGE_ACQUISITION_FIELDS",
    "DECISION_FIELDS",
    "INVALID_REASON_CODES",
    "invalid_score",
    "score_bridge_census",
    "score_formal_panel",
    "stratified_root_bootstrap",
    "stratified_root_ratio_bootstrap",
    "validate_bridge_acquisitions",
    "validate_bridge_decisions",
    "validate_formal_acquisitions",
    "validate_formal_decisions",
]
