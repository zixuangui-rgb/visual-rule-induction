from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .contracts import (
    ContractError,
    canonical_json_bytes,
    loads_json,
    require_exact_keys,
)

RULE_SCHEMA = "switchdoor.transition-rule.v1"
MAPPING_VALUES = ("identity", "swap")
RESPONSE_VALUES = ("idempotent_open", "toggle")
RULE_IDS = ("C0", "C1", "C2", "C3")
RuleFactor = Literal["mapping", "response", "both"]


@dataclass(frozen=True, slots=True)
class TransitionRule:
    switch_to_door: Literal["identity", "swap"]
    repeat_interaction: Literal["idempotent_open", "toggle"]

    def __post_init__(self) -> None:
        if self.switch_to_door not in MAPPING_VALUES:
            raise ContractError(f"unsupported switch_to_door: {self.switch_to_door}")
        if self.repeat_interaction not in RESPONSE_VALUES:
            raise ContractError(f"unsupported repeat_interaction: {self.repeat_interaction}")

    @property
    def rule_id(self) -> str:
        return FIELDS_TO_RULE_ID[(self.switch_to_door, self.repeat_interaction)]

    def to_payload(self) -> dict[str, str]:
        return {
            "schema": RULE_SCHEMA,
            "switch_to_door": self.switch_to_door,
            "repeat_interaction": self.repeat_interaction,
        }

    @classmethod
    def from_payload(cls, value: Mapping[str, Any]) -> TransitionRule:
        require_exact_keys(
            value,
            {"schema", "switch_to_door", "repeat_interaction"},
            label="TransitionRule",
        )
        if value["schema"] != RULE_SCHEMA:
            raise ContractError("TransitionRule schema changed")
        mapping = value["switch_to_door"]
        response = value["repeat_interaction"]
        if not isinstance(mapping, str) or not isinstance(response, str):
            raise ContractError("TransitionRule fields must be strings")
        return cls(mapping, response)  # type: ignore[arg-type]


RULES: tuple[TransitionRule, ...] = (
    TransitionRule("identity", "idempotent_open"),
    TransitionRule("identity", "toggle"),
    TransitionRule("swap", "idempotent_open"),
    TransitionRule("swap", "toggle"),
)
RULE_BY_ID = dict(zip(RULE_IDS, RULES, strict=True))
FIELDS_TO_RULE_ID = {
    (rule.switch_to_door, rule.repeat_interaction): rule_id for rule_id, rule in RULE_BY_ID.items()
}
RULE_CODE_BY_ID: dict[str, tuple[float, float, float, float]] = {
    "C0": (1.0, 0.0, 1.0, 0.0),
    "C1": (1.0, 0.0, 0.0, 1.0),
    "C2": (0.0, 1.0, 1.0, 0.0),
    "C3": (0.0, 1.0, 0.0, 1.0),
}


def rule_from_id(rule_id: str) -> TransitionRule:
    try:
        return RULE_BY_ID[rule_id]
    except KeyError as error:
        raise ContractError(f"unknown rule ID: {rule_id}") from error


def normalize_rule(value: TransitionRule | Mapping[str, Any] | str) -> TransitionRule:
    if isinstance(value, TransitionRule):
        return value
    if isinstance(value, str):
        return rule_from_id(value)
    if isinstance(value, Mapping):
        return TransitionRule.from_payload(value)
    raise ContractError("rule must be a TransitionRule, canonical payload, or rule ID")


def serialize_rule(value: TransitionRule | Mapping[str, Any] | str) -> str:
    rule = normalize_rule(value)
    return canonical_json_bytes(rule.to_payload()).decode("utf-8")


def parse_rule(text: str) -> TransitionRule:
    value = loads_json(text, label="TransitionRule JSON")
    if not isinstance(value, dict):
        raise ContractError("TransitionRule must be a JSON object")
    return TransitionRule.from_payload(value)


def encode_rule(value: TransitionRule | Mapping[str, Any] | str) -> tuple[float, ...]:
    """Return the registered factorized two-hot code, never a learned embedding."""

    rule = normalize_rule(value)
    code = RULE_CODE_BY_ID[rule.rule_id]
    if len(code) != 4 or sum(code[:2]) != 1.0 or sum(code[2:]) != 1.0:
        raise ContractError("registered factorized rule code is malformed")
    return code


def encode_optional_rule(
    value: TransitionRule | Mapping[str, Any] | str | None,
) -> tuple[tuple[float, float, float, float], bool]:
    """Return `(code, enabled)`; null is a bypass sentinel, not a fifth rule."""

    if value is None:
        return (0.0, 0.0, 0.0, 0.0), False
    code = encode_rule(value)
    return (code[0], code[1], code[2], code[3]), True


def flip_rule(
    value: TransitionRule | Mapping[str, Any] | str,
    factor: RuleFactor,
) -> TransitionRule:
    rule = normalize_rule(value)
    if factor not in {"mapping", "response", "both"}:
        raise ContractError(f"unsupported rule factor: {factor}")
    mapping = rule.switch_to_door
    response = rule.repeat_interaction
    if factor in {"mapping", "both"}:
        mapping = "swap" if mapping == "identity" else "identity"
    if factor in {"response", "both"}:
        response = "toggle" if response == "idempotent_open" else "idempotent_open"
    return TransitionRule(mapping, response)


def controlled_door_slot(switch_slot: int, value: TransitionRule | str) -> int:
    if switch_slot not in (0, 1):
        raise ContractError("switch slot must be 0 or 1")
    rule = normalize_rule(value)
    return switch_slot if rule.switch_to_door == "identity" else 1 - switch_slot


def next_door_value(current_open: bool, value: TransitionRule | str) -> bool:
    rule = normalize_rule(value)
    if rule.repeat_interaction == "idempotent_open":
        return True
    return not current_open


def canonical_round_trip(value: TransitionRule | Mapping[str, Any] | str) -> bool:
    rule = normalize_rule(value)
    return parse_rule(serialize_rule(rule)) == rule
