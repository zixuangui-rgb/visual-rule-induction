from __future__ import annotations

import json
from typing import Any, Mapping

from .common import ContractError, canonical_json


RULES: dict[str, dict[str, str]] = {
    "C0": {"switch_mapping": "same_color", "door_response": "open_only"},
    "C1": {"switch_mapping": "same_color", "door_response": "toggle"},
    "C2": {"switch_mapping": "cross_color", "door_response": "open_only"},
    "C3": {"switch_mapping": "cross_color", "door_response": "toggle"},
}


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ContractError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def artifact_for_rule(rule_id: str) -> dict[str, str]:
    try:
        return dict(RULES[rule_id])
    except KeyError as exc:
        raise ContractError(f"unknown rule ID: {rule_id}") from exc


def rule_for_artifact(value: Mapping[str, Any]) -> str:
    canonical = canonical_json(dict(value))
    for rule_id, artifact in RULES.items():
        if canonical_json(artifact) == canonical:
            return rule_id
    raise ContractError("artifact is not one of C0-C3")


def parse_artifact(text: str) -> dict[str, str]:
    if not isinstance(text, str):
        raise ContractError("answer must be text")
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ContractError("answer is not exactly one JSON value") from exc
    if not isinstance(value, dict) or set(value) != {"switch_mapping", "door_response"}:
        raise ContractError("answer must contain exactly the two registered keys")
    if value["switch_mapping"] not in {"same_color", "cross_color"}:
        raise ContractError("invalid switch_mapping")
    if value["door_response"] not in {"open_only", "toggle"}:
        raise ContractError("invalid door_response")
    artifact = {
        "switch_mapping": str(value["switch_mapping"]),
        "door_response": str(value["door_response"]),
    }
    rule_for_artifact(artifact)
    return artifact
