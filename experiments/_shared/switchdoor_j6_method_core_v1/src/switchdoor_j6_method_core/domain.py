from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .errors import ContractError
from .io import canonical_json

RULE_ORDER = ("C0", "C1", "C2", "C3")
RULE_FIELDS = {
    "C0": {"switch_mapping": "same_color", "door_response": "open_only"},
    "C1": {"switch_mapping": "same_color", "door_response": "toggle"},
    "C2": {"switch_mapping": "cross_color", "door_response": "open_only"},
    "C3": {"switch_mapping": "cross_color", "door_response": "toggle"},
}
MAPPING_EDGES = (("C0", "C2"), ("C1", "C3"))
RESPONSE_EDGES = (("C0", "C1"), ("C2", "C3"))
RULE_VALUE_WEIGHTS = {"switch_mapping": 0.5, "door_response": 0.5}


def canonical_rule_target(rule_id: str) -> str:
    if rule_id not in RULE_FIELDS:
        raise ContractError(f"unknown rule id: {rule_id}")
    return canonical_json(RULE_FIELDS[rule_id])


def canonical_rule_candidates() -> tuple[str, ...]:
    return tuple(canonical_rule_target(rule_id) for rule_id in RULE_ORDER)


def rule_id_from_target(target: Mapping[str, Any]) -> str:
    normalized = dict(target)
    for rule_id in RULE_ORDER:
        if normalized == RULE_FIELDS[rule_id]:
            return rule_id
    raise ContractError("target is not one of the four registered SwitchDoor rules")
