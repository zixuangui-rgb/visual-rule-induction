"""Build model-visible messages without exposing identifiers or labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import (
    PACKAGE_ROOT,
    prompt_bundle_sha256 as _prompt_bundle_sha256,
    selected_visual_profile,
)


def _prompt_text(name: str) -> str:
    return (PACKAGE_ROOT / "prompts" / name).read_text(encoding="utf-8").strip()


def prompt_bundle_sha256() -> str:
    """Return the complete preregistered model-visible prompt fingerprint."""

    return _prompt_bundle_sha256()


def rule_prompt_text(config: Mapping[str, Any]) -> str:
    profile = selected_visual_profile(config)
    return (
        _prompt_text(f"visual_{profile['prompt']}.txt")
        + "\n\n"
        + _prompt_text("rule_task.txt")
    )


def rule_history_messages(
    record: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    image_paths: Sequence[str | Path] | None = None,
) -> list[dict[str, Any]]:
    source = record.get("input", record)
    if not isinstance(source, Mapping):
        raise ValueError("public record input must be an object")
    frames = list(image_paths or source["frame_paths"])
    from .modeling import build_interleaved_messages

    return build_interleaved_messages(
        prompt_text=rule_prompt_text(config),
        frame_paths=frames,
        actions=list(source["actions"]),
        attach_image_payloads=True,
    )


def symbolic_history_text(private_record: Mapping[str, Any]) -> str:
    states = private_record["states"]
    actions = private_record["actions"]
    if len(states) != len(actions) + 1:
        raise ValueError("symbolic history is misaligned")
    world_spec = private_record["world_spec"]
    lines = [
        _prompt_text("oracle_task.txt"),
        "",
        _prompt_text("rule_task.txt"),
        "",
        "World specification: "
        + json.dumps(world_spec, ensure_ascii=False, sort_keys=True),
        "",
        "Ordered history:",
    ]
    for index, state in enumerate(states):
        lines.append(
            f"Frame {index} state: "
            + json.dumps(state, ensure_ascii=False, sort_keys=True)
        )
        if index < len(actions):
            lines.append(f"Action {index + 1}: {actions[index]}")
    return "\n".join(lines)


def oracle_messages(private_record: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [{"type": "text", "text": symbolic_history_text(private_record)}],
        }
    ]


def rule_use_messages(
    *,
    world_spec: Mapping[str, Any],
    state: Mapping[str, Any],
    action: str,
    rule: Mapping[str, str] | None,
) -> list[dict[str, Any]]:
    rule_text = (
        "No rule is supplied."
        if rule is None
        else "Rule: " + json.dumps(rule, sort_keys=True, separators=(",", ":"))
    )
    text = "\n".join(
        [
            _prompt_text("rule_use.txt"),
            rule_text,
            "World: " + json.dumps(world_spec, sort_keys=True, separators=(",", ":")),
            "State: " + json.dumps(state, sort_keys=True, separators=(",", ":")),
            f"Action: {action}",
        ]
    )
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def state_readout_messages(
    *,
    image_path: str | Path,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    profile = selected_visual_profile(config)
    legend = _prompt_text(f"visual_{profile['prompt']}.txt")
    task = _prompt_text("state_readout.txt")
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{legend}\n\n{task}"},
                {"type": "image", "image": str(image_path)},
            ],
        }
    ]
