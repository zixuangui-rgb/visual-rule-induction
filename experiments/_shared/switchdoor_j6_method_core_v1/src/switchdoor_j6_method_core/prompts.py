from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .io import sha256_json

ALIGNMENT_SYSTEM_PROMPT = (
    "You receive a time-ordered history of frozen observed visual latents, frame "
    "indices, and incoming actions. Answer only the stated observable question. "
    "Use the requested concise description; do not name or infer a hidden rule."
)

RULE_SYSTEM_PROMPT = (
    "Infer the hidden SwitchDoor rule from the complete observed latent history "
    "and ordinary-text actions. Score the four registered candidate JSON rules. "
    "Do not use RGB pixels, structured state, or private identifiers."
)

PROMPT_CONTRACT_VERSION = "switchdoor-j6-method-prompts-v1"


def prompt_contract() -> dict[str, Any]:
    return {
        "version": PROMPT_CONTRACT_VERSION,
        "alignment_system": ALIGNMENT_SYSTEM_PROMPT,
        "rule_system": RULE_SYSTEM_PROMPT,
        "alignment_user_fields": ["frame_indices", "incoming_actions", "question"],
        "rule_user_fields": ["frame_indices", "incoming_actions"],
        "alignment_supervision_visibility": "teacher_forcing_labels_only",
        "rule_supervision_visibility": "teacher_forcing_labels_only",
    }


def prompt_contract_identity(value: Mapping[str, Any] | None = None) -> str:
    return sha256_json(dict(value) if value is not None else prompt_contract())
