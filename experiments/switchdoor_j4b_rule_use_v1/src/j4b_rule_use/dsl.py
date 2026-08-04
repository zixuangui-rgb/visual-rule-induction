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
FIELDS_TO_RULE = {fields: rule_id for rule_id, fields in RULE_FIELDS.items()}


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
        raise ContractError(f"unknown rule ID: {rule_id}") from exc
    return {"switch_mapping": mapping, "door_response": response}


def rule_for_artifact(value: Mapping[str, Any]) -> str:
    if set(value) != {"switch_mapping", "door_response"}:
        raise ContractError("rule must contain exactly switch_mapping and door_response")
    fields = (value["switch_mapping"], value["door_response"])
    try:
        return FIELDS_TO_RULE[fields]
    except KeyError as exc:
        raise ContractError("rule contains an unsupported value") from exc


def normalize_rule(value: Mapping[str, Any]) -> dict[str, str]:
    return artifact_for_rule(rule_for_artifact(value))


def flip_mapping(value: Mapping[str, Any]) -> dict[str, str]:
    rule = normalize_rule(value)
    rule["switch_mapping"] = (
        "cross_color"
        if rule["switch_mapping"] == "same_color"
        else "same_color"
    )
    return normalize_rule(rule)


def flip_response(value: Mapping[str, Any]) -> dict[str, str]:
    rule = normalize_rule(value)
    rule["door_response"] = (
        "toggle" if rule["door_response"] == "open_only" else "open_only"
    )
    return normalize_rule(rule)


def parse_doors(text: str) -> dict[str, str]:
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ContractError("invalid door-state JSON") from exc
    if not isinstance(value, dict) or set(value) != {"red", "blue"}:
        raise ContractError("door output must contain exactly red and blue")
    if any(value[color] not in {"open", "closed"} for color in ("red", "blue")):
        raise ContractError("door values must be open or closed")
    return {"red": str(value["red"]), "blue": str(value["blue"])}


def serialize_doors(value: Mapping[str, Any]) -> str:
    if set(value) != {"red", "blue"} or any(
        value[color] not in {"open", "closed"} for color in ("red", "blue")
    ):
        raise ContractError("cannot serialize invalid door state")
    return canonical_json({"red": value["red"], "blue": value["blue"]})
