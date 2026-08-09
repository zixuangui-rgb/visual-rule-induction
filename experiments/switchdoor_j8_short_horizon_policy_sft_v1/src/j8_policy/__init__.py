"""Core reference implementation for the SwitchDoor J8 policy experiment.

The package intentionally keeps scientific contracts in small framework-neutral
objects.  Server-specific loading, sharding and launch code may replace the
reference backend without changing these constants or the rendered model input.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__version__ = "0.1.0"

PROTOCOL_ID = "switchdoor-j8-short-horizon-predicted-latent-policy-sft-v1"
CANONICAL_ACTIONS = (
    "MOVE_UP",
    "MOVE_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "INTERACT",
)
ACTION_TO_INDEX = {action: index for index, action in enumerate(CANONICAL_ACTIONS)}
INDEX_TO_ACTION = {index: action for action, index in ACTION_TO_INDEX.items()}
ARMS = ("predicted_branches", "current_repeat")
TRAINING_EPOCHS = 3
LORA_RANK = 16


from .common import ContractError


def require_canonical_actions(actions: Iterable[str], *, label: str) -> tuple[str, ...]:
    values = tuple(str(action) for action in actions)
    invalid = [action for action in values if action not in ACTION_TO_INDEX]
    if invalid:
        raise ContractError(f"{label} contains non-canonical actions: {invalid}")
    return values


def require_arm(arm: str) -> str:
    if arm not in ARMS:
        raise ContractError(f"arm must be one of {ARMS}, got {arm!r}")
    return arm


def exact_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be a mapping")
    return value


__all__ = [
    "ACTION_TO_INDEX",
    "ARMS",
    "CANONICAL_ACTIONS",
    "INDEX_TO_ACTION",
    "LORA_RANK",
    "PROTOCOL_ID",
    "TRAINING_EPOCHS",
    "ContractError",
    "exact_mapping",
    "require_arm",
    "require_canonical_actions",
]
