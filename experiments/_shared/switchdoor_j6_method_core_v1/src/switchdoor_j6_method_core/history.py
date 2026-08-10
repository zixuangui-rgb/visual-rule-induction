from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import ContractError

ACTION_NAMES = (
    "MOVE_UP",
    "MOVE_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "INTERACT",
)


@dataclass(frozen=True, slots=True)
class HistoryInput:
    frames: np.ndarray
    actions: tuple[str, ...]
    frame_indices: tuple[int, ...]
    incoming_actions: tuple[str, ...]


def assemble_history(frames: Any, actions: tuple[str, ...] | list[str]) -> HistoryInput:
    value = np.asarray(frames)
    normalized_actions = tuple(str(action) for action in actions)
    if value.ndim != 3 or tuple(value.shape[1:]) != (49, 768):
        raise ContractError("history frames must have shape [T,49,768]")
    if value.dtype != np.dtype(np.float16):
        raise ContractError("cached observed latents must remain float16")
    if not np.isfinite(value).all():
        raise ContractError("history contains non-finite latents")
    if not 8 <= value.shape[0] <= 11:
        raise ContractError("formal history must contain 8-11 frames")
    if len(normalized_actions) != value.shape[0] - 1:
        raise ContractError("history must contain exactly one fewer action than frames")
    if any(action not in ACTION_NAMES for action in normalized_actions):
        raise ContractError(
            "history contains an action outside the registered vocabulary"
        )
    return HistoryInput(
        frames=value,
        actions=normalized_actions,
        frame_indices=tuple(range(value.shape[0])),
        incoming_actions=("START", *normalized_actions),
    )


def rule_user_content(actions: tuple[str, ...] | list[str]) -> str:
    normalized = tuple(str(action) for action in actions)
    if not 7 <= len(normalized) <= 10 or any(
        action not in ACTION_NAMES for action in normalized
    ):
        raise ContractError("rule prompt needs 7-10 registered actions")
    lines = ["Ordered latent history:"]
    for index in range(len(normalized) + 1):
        lines.extend((f"H{index}:", "<|j6_observed_latent_frame|>"))
        if index < len(normalized):
            lines.append(f"Action H{index}->H{index + 1}: {normalized[index]}")
    lines.append("Answer:")
    return "\n".join(lines)
