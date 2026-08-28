"""Small, explicit contracts shared by the Stage 4 package."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from switchdoor_three_level.model import Rule, SwitchMapping


class ContractError(ValueError):
    """Raised when an execution would change or invalidate the experiment."""


class ModelOutputError(ContractError):
    """A registered model produced a non-finite output; retain it as a wrong row."""


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ContractError("value is not canonical finite JSON") from exc


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def bytes_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True, slots=True)
class TypedRule:
    """The only rule object accepted by the learned predictor adapter."""

    switch_mapping: SwitchMapping
    door_response: str = "open_only"

    @classmethod
    def from_dict(cls, value: object) -> TypedRule:
        if not isinstance(value, dict) or set(value) != {"switch_mapping", "door_response"}:
            raise ContractError("typed rule must contain only switch_mapping and door_response")
        if value["door_response"] != "open_only":
            raise ContractError("Stage 4 registers only the open_only door response")
        try:
            mapping = SwitchMapping(value["switch_mapping"])
        except (TypeError, ValueError) as exc:
            raise ContractError("typed rule has an unknown switch_mapping") from exc
        return cls(mapping)

    @classmethod
    def from_mapping(cls, value: str | SwitchMapping) -> TypedRule:
        try:
            return cls(SwitchMapping(value))
        except (TypeError, ValueError) as exc:
            raise ContractError("unknown switch mapping") from exc

    def to_dict(self) -> dict[str, str]:
        return {
            "switch_mapping": self.switch_mapping.value,
            "door_response": self.door_response,
        }

    def compile_environment_rule(self) -> Rule:
        return Rule(self.switch_mapping)

    def model_id(self, arm_id: str) -> int:
        if arm_id == "oracle_rule_jepa":
            return 0 if self.switch_mapping is SwitchMapping.SAME_COLOR else 1
        if arm_id == "rule_blind_jepa":
            return 2
        raise ContractError(f"unknown learned arm: {arm_id!r}")


__all__ = [
    "ContractError",
    "ModelOutputError",
    "TypedRule",
    "bytes_sha256",
    "canonical_json_bytes",
    "canonical_sha256",
]
