from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .common import ContractError, canonical_json, require_keys, sha256_text


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, child in pairs:
        if key in value:
            raise ContractError(f"duplicate JSON key: {key}")
        value[key] = child
    return value


def normalize_state(value: Mapping[str, Any]) -> dict[str, Any]:
    require_keys(value, {"agent_on_switch", "doors_before"}, label="state")
    switch = value["agent_on_switch"]
    doors = value["doors_before"]
    if switch not in {"red", "blue"}:
        raise ContractError("agent_on_switch must be red or blue")
    if not isinstance(doors, Mapping):
        raise ContractError("doors_before must be an object")
    require_keys(doors, {"red", "blue"}, label="doors_before")
    if any(doors[color] not in {"open", "closed"} for color in ("red", "blue")):
        raise ContractError("door values must be open or closed")
    return {
        "agent_on_switch": str(switch),
        "doors_before": {"red": str(doors["red"]), "blue": str(doors["blue"])},
    }


def normalize_rule(value: Mapping[str, Any]) -> dict[str, str]:
    require_keys(value, {"switch_mapping", "door_response"}, label="supplied_rule")
    if value["switch_mapping"] not in {"same_color", "cross_color"}:
        raise ContractError("unsupported switch_mapping")
    if value["door_response"] not in {"open_only", "toggle"}:
        raise ContractError("unsupported door_response")
    return {
        "switch_mapping": str(value["switch_mapping"]),
        "door_response": str(value["door_response"]),
    }


def apply_rule(state: Mapping[str, Any], rule: Mapping[str, Any]) -> dict[str, str]:
    state_value = normalize_state(state)
    rule_value = normalize_rule(rule)
    target = state_value["agent_on_switch"]
    if rule_value["switch_mapping"] == "cross_color":
        target = "blue" if target == "red" else "red"
    result = dict(state_value["doors_before"])
    if rule_value["door_response"] == "open_only":
        result[target] = "open"
    else:
        result[target] = "closed" if result[target] == "open" else "open"
    return {"red": result["red"], "blue": result["blue"]}


def parse_doors(text: str) -> dict[str, str]:
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ContractError("invalid door-state JSON") from exc
    if not isinstance(value, Mapping):
        raise ContractError("door output must be one JSON object")
    require_keys(value, {"red", "blue"}, label="door output")
    if any(value[color] not in {"open", "closed"} for color in ("red", "blue")):
        raise ContractError("door values must be open or closed")
    return {"red": str(value["red"]), "blue": str(value["blue"])}


def serialize_doors(value: Mapping[str, Any]) -> str:
    parsed = parse_doors(canonical_json(dict(value)))
    return canonical_json(parsed)


def door_pattern(doors: Mapping[str, str]) -> str:
    return "".join("1" if doors[color] == "open" else "0" for color in ("red", "blue"))


def doors_for_pattern(pattern: str) -> dict[str, str]:
    if pattern not in {"00", "01", "10", "11"}:
        raise ContractError(f"invalid door pattern: {pattern}")
    return {
        "red": "open" if pattern[0] == "1" else "closed",
        "blue": "open" if pattern[1] == "1" else "closed",
    }


def semantic_payload(
    *, switch: str, pattern: str, mapping: str, response: str
) -> dict[str, Any]:
    return {
        "state": {
            "agent_on_switch": switch,
            "doors_before": doors_for_pattern(pattern),
        },
        "action": "INTERACT",
        "supplied_rule": {
            "switch_mapping": mapping,
            "door_response": response,
        },
    }


def semantic_key(payload: Mapping[str, Any]) -> tuple[str, str, str, str, str, str]:
    state = normalize_state(payload["state"])
    rule = normalize_rule(payload["supplied_rule"])
    if payload.get("action") != "INTERACT":
        raise ContractError("action must be INTERACT")
    return (
        state["agent_on_switch"],
        state["doors_before"]["red"],
        state["doors_before"]["blue"],
        "INTERACT",
        rule["switch_mapping"],
        rule["door_response"],
    )


def semantic_id(payload: Mapping[str, Any]) -> str:
    return "sem_" + sha256_text(canonical_json(semantic_key(payload)))[:16]
