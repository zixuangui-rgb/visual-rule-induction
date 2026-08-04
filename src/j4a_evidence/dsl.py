from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .common import ContractError, canonical_json


RULE_FIELDS: dict[str, tuple[str, str]] = {
    "C0": ("same_color", "open_only"),
    "C1": ("same_color", "toggle"),
    "C2": ("cross_color", "open_only"),
    "C3": ("cross_color", "toggle"),
}
FIELDS_TO_RULE = {fields: rule for rule, fields in RULE_FIELDS.items()}


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def artifact_for_rule(rule_id: str) -> dict[str, str]:
    try:
        mapping, response = RULE_FIELDS[rule_id]
    except KeyError as exc:
        raise ContractError(f"unknown rule: {rule_id}") from exc
    return {"switch_mapping": mapping, "door_response": response}


def rule_for_artifact(value: Mapping[str, Any]) -> str:
    if set(value) != {"switch_mapping", "door_response"}:
        raise ContractError("rule JSON must contain exactly the two registered keys")
    fields = (value["switch_mapping"], value["door_response"])
    try:
        return FIELDS_TO_RULE[fields]
    except KeyError as exc:
        raise ContractError("rule JSON contains an unsupported value") from exc


def parse_rule(text: str) -> dict[str, str]:
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ContractError("invalid rule JSON") from exc
    if not isinstance(value, dict):
        raise ContractError("rule output must be one JSON object")
    return artifact_for_rule(rule_for_artifact(value))


def serialize_rule(value: Mapping[str, Any]) -> str:
    return canonical_json(artifact_for_rule(rule_for_artifact(value)))
