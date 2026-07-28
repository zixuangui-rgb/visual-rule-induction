"""Scorer-only executable-rule and rule-use diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from typing import Any, Mapping, Sequence

from .core import (
    Action,
    rule_from_mapping,
    spec_from_mapping,
    state_from_mapping,
    step,
)
from .scoring import FunctionalEvaluation, ScoringError


def private_executor_evaluator(
    predicted_rule: Mapping[str, str],
    private_row: Mapping[str, Any],
) -> FunctionalEvaluation:
    """Execute a parsed rule on every scorer-only counterfactual probe."""

    rule = rule_from_mapping(predicted_rule)
    true_rule = rule_from_mapping(private_row["target"])
    spec = spec_from_mapping(private_row["world_spec"])
    probes = private_row.get("private_probes")
    if not isinstance(probes, list) or not probes:
        raise ScoringError("private scorer row has no probes")
    correct = 0
    for probe in probes:
        if not isinstance(probe, Mapping):
            raise ScoringError("private probe is not an object")
        before = state_from_mapping(probe["state"])
        action = Action(probe["action"])
        predicted = step(spec, before, action, rule).to_dict()
        expected = step(spec, before, action, true_rule).to_dict()
        if probe.get("expected_next_state") != expected:
            raise ScoringError("stored private probe answer disagrees with executor")
        correct += int(predicted == expected)
    return FunctionalEvaluation(
        correct=correct,
        total=len(probes),
        exact=correct == len(probes),
    )


def _strict_json(raw_text: Any) -> Any:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("empty_or_non_text")

    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate_key")
            result[key] = value
        return result

    try:
        return json.loads(
            raw_text.strip(),
            object_pairs_hook=hook,
            parse_constant=lambda _: (_ for _ in ()).throw(
                ValueError("non_finite")
            ),
        )
    except json.JSONDecodeError as exc:
        raise ValueError("invalid_json") from exc


def parse_next_state_completion(raw_text: Any) -> dict[str, Any]:
    value = _strict_json(raw_text)
    expected = {"agent", "red_door", "blue_door", "terminated"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("fields_differ")
    agent = value["agent"]
    if not isinstance(agent, dict) or set(agent) != {"row", "col"}:
        raise ValueError("agent_fields_differ")
    for key in ("row", "col"):
        coordinate = agent[key]
        if (
            isinstance(coordinate, bool)
            or not isinstance(coordinate, int)
            or not 0 <= coordinate <= 6
        ):
            raise ValueError(f"invalid_agent_{key}")
    for key in ("red_door", "blue_door"):
        if value[key] not in {"open", "closed"}:
            raise ValueError(f"invalid_{key}")
    if not isinstance(value["terminated"], bool):
        raise ValueError("invalid_terminated")
    return value


def score_rule_use(
    prediction_rows: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Report rule-following and true-rule utility separately by context."""

    labels: dict[str, Mapping[str, Any]] = {}
    for row in label_rows:
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or request_id in labels:
            raise ValueError("invalid or duplicate rule-use label")
        labels[request_id] = row
    predictions: dict[str, Mapping[str, Any]] = {}
    for row in prediction_rows:
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or request_id in predictions:
            raise ValueError("invalid or duplicate rule-use prediction")
        predictions[request_id] = row
    extras = set(predictions) - set(labels)
    if extras:
        raise ValueError("rule-use predictions contain unregistered requests")

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    errors: dict[str, Counter[str]] = defaultdict(Counter)
    for request_id, label in labels.items():
        context = str(label["context"])
        counts[context]["denominator"] += 1
        if (
            context == "predicted_rule"
            and label.get("main_prediction_valid") is not True
        ):
            errors[context]["invalid_main_rule_prediction"] += 1
            continue
        prediction = predictions.get(request_id)
        if prediction is None:
            errors[context]["missing_prediction"] += 1
            continue
        if prediction.get("input_sha256") != label.get("input_sha256"):
            raise ValueError(
                f"rule-use prediction input fingerprint differs: {request_id}"
            )
        expected_identity = label.get("expected_model_identity")
        if not isinstance(expected_identity, Mapping):
            raise ValueError("rule-use label has no source model identity")
        for key, expected in expected_identity.items():
            if prediction.get(key) != expected:
                raise ValueError(
                    "rule-use prediction model identity differs from its "
                    f"source run at {key}: {request_id}"
                )
        if prediction.get("thinking") is not False:
            raise ValueError("rule-use prediction must remain thinking-off")
        try:
            parsed = parse_next_state_completion(
                prediction.get("answer_text", prediction.get("raw_text"))
            )
        except ValueError as exc:
            errors[context][str(exc)] += 1
            continue
        counts[context]["parse"] += 1
        true_target = label["expected_under_true_rule"]
        supplied_target = label["expected_under_supplied_rule"]
        counts[context]["true_rule_utility"] += int(parsed == true_target)
        if supplied_target is not None:
            counts[context]["supplied_rule_denominator"] += 1
            counts[context]["supplied_rule_follow"] += int(
                parsed == supplied_target
            )

    result: dict[str, Any] = {}
    for context in sorted(counts):
        values = counts[context]
        denominator = values["denominator"]
        supplied_denominator = values["supplied_rule_denominator"]
        result[context] = {
            "denominator": denominator,
            "parse_rate": values["parse"] / denominator,
            "true_rule_utility": values["true_rule_utility"] / denominator,
            "supplied_rule_denominator": supplied_denominator,
            "supplied_rule_follow": (
                values["supplied_rule_follow"] / supplied_denominator
                if supplied_denominator
                else None
            ),
            "parser_errors": dict(sorted(errors[context].items())),
        }
    independent_roots = {
        str(row["root_family_id"])
        for row in label_rows
        if isinstance(row.get("root_family_id"), str)
        and row["root_family_id"]
    }
    return {
        "contexts": result,
        "fixed_total_requests": len(labels),
        "independent_root_families": len(independent_roots),
        "uncertainty_note": (
            "Requests, contexts, probes, and episodes sharing a root family "
            "are not independent replicates."
        ),
    }
