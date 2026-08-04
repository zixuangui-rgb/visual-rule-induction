from __future__ import annotations

from typing import Any, Mapping

from .common import ContractError
from .dsl import normalize_rule


def validate_state(value: Mapping[str, Any]) -> dict[str, Any]:
    if set(value) != {"agent_on_switch", "doors_before"}:
        raise ContractError("state must contain agent_on_switch and doors_before")
    switch = value["agent_on_switch"]
    doors = value["doors_before"]
    if switch not in {"red", "blue"}:
        raise ContractError("agent_on_switch must be red or blue")
    if not isinstance(doors, Mapping) or set(doors) != {"red", "blue"}:
        raise ContractError("doors_before must contain red and blue")
    if any(doors[color] not in {"open", "closed"} for color in ("red", "blue")):
        raise ContractError("door values must be open or closed")
    return {
        "agent_on_switch": str(switch),
        "doors_before": {"red": str(doors["red"]), "blue": str(doors["blue"])},
    }


def apply_rule(
    state: Mapping[str, Any], rule: Mapping[str, Any]
) -> dict[str, str]:
    normalized_state = validate_state(state)
    normalized_rule = normalize_rule(rule)
    switch = normalized_state["agent_on_switch"]
    target = switch
    if normalized_rule["switch_mapping"] == "cross_color":
        target = "blue" if switch == "red" else "red"
    result = dict(normalized_state["doors_before"])
    if normalized_rule["door_response"] == "open_only":
        result[target] = "open"
    else:
        result[target] = "closed" if result[target] == "open" else "open"
    return {"red": result["red"], "blue": result["blue"]}
