from __future__ import annotations

from typing import Any, Mapping

from .common import ContractError
from .dsl import RULE_FIELDS, rule_for_artifact


def _cell(value: Any) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        raise ContractError("cell must be [row, col]")
    cell = int(value[0]), int(value[1])
    if any(not 0 <= item < 7 for item in cell):
        raise ContractError("cell lies outside the 7x7 grid")
    return cell


def apply_interact(
    query: Mapping[str, Any], artifact: Mapping[str, Any]
) -> dict[str, str]:
    if set(query) != {
        "agent_cell",
        "red_switch_cell",
        "blue_switch_cell",
        "doors",
        "action",
    }:
        raise ContractError("probe query fields differ")
    if query["action"] != "interact":
        raise ContractError("J4A probes only register INTERACT")
    agent = _cell(query["agent_cell"])
    red_switch = _cell(query["red_switch_cell"])
    blue_switch = _cell(query["blue_switch_cell"])
    if red_switch == blue_switch:
        raise ContractError("switch cells must differ")
    on_red = agent == red_switch
    on_blue = agent == blue_switch
    if on_red == on_blue:
        raise ContractError("agent must occupy exactly one switch")
    doors = query["doors"]
    if (
        not isinstance(doors, Mapping)
        or set(doors) != {"red", "blue"}
        or any(value not in {"closed", "open"} for value in doors.values())
    ):
        raise ContractError("probe door states differ")
    rule_id = rule_for_artifact(artifact)
    mapping, response = RULE_FIELDS[rule_id]
    switch = "red" if on_red else "blue"
    target = (
        switch if mapping == "same_color" else ("blue" if switch == "red" else "red")
    )
    result = {"red": str(doors["red"]), "blue": str(doors["blue"])}
    if response == "open_only":
        result[target] = "open"
    else:
        result[target] = "closed" if result[target] == "open" else "open"
    return result
