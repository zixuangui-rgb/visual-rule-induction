from __future__ import annotations

from typing import Any, Mapping

from .common import ContractError
from .evidence import validate_bundle


RULE_FIELDS: dict[str, tuple[str, str]] = {
    "C0": ("same_color", "open_only"),
    "C1": ("same_color", "toggle"),
    "C2": ("cross_color", "open_only"),
    "C3": ("cross_color", "toggle"),
}


def artifact_for_rule(rule_id: str) -> dict[str, str]:
    mapping, response = RULE_FIELDS[rule_id]
    return {"switch_mapping": mapping, "door_response": response}


def _cell_index(value: Any) -> int:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or any(not 0 <= item < 7 for item in value)
    ):
        raise ContractError("cell must be a valid [row,col]")
    return value[0] * 7 + value[1]


def compatible_rules_for_record(record: Mapping[str, Any]) -> list[str]:
    scene = record.get("scene")
    trajectory = record.get("trajectory")
    if not isinstance(scene, Mapping) or not isinstance(trajectory, list) or len(trajectory) != 3:
        return []
    try:
        agent = _cell_index(trajectory[0]["agent_cell"])
        red_switch = _cell_index(scene["red_switch_cell"])
        blue_switch = _cell_index(scene["blue_switch_cell"])
        on_red = agent == red_switch
        on_blue = agent == blue_switch
        if on_red == on_blue:
            return []
        switch = "red" if on_red else "blue"
        observed = []
        for expected_t, state in enumerate(trajectory):
            if state.get("t") != expected_t or not isinstance(state.get("doors"), Mapping):
                return []
            red = state["doors"].get("red")
            blue = state["doors"].get("blue")
            if red not in {"open", "closed"} or blue not in {"open", "closed"}:
                return []
            observed.append((int(red == "open"), int(blue == "open")))
    except (KeyError, TypeError, ContractError):
        return []
    compatible: list[str] = []
    for rule_id, (mapping, response) in RULE_FIELDS.items():
        target = switch if mapping == "same_color" else ("blue" if switch == "red" else "red")
        expected = [observed[0]]
        for _ in range(2):
            red, blue = expected[-1]
            current = red if target == "red" else blue
            updated = 1 if response == "open_only" else 1 - current
            expected.append((updated, blue) if target == "red" else (red, updated))
        if expected == observed:
            compatible.append(rule_id)
    return compatible


def solve_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    validate_bundle(bundle)
    votes = {rule_id: 0.0 for rule_id in RULE_FIELDS}
    compatible_by_record: list[list[str]] = []
    for record in bundle["observer_records"]:
        compatible = compatible_rules_for_record(record)
        compatible_by_record.append(compatible)
        if compatible:
            weight = 1.0 / len(compatible)
            for rule_id in compatible:
                votes[rule_id] += weight
    best = max(votes.values())
    winners = [rule_id for rule_id, value in votes.items() if value == best and best > 0]
    rule_id = winners[0] if len(winners) == 1 else None
    return {
        "rule_id": rule_id,
        "artifact": artifact_for_rule(rule_id) if rule_id else None,
        "valid": rule_id is not None,
        "reason": (
            None
            if rule_id
            else "no_compatible_record"
            if best == 0
            else "tied_fractional_vote"
        ),
        "vote_scores": votes,
        "compatible_by_record": compatible_by_record,
    }
