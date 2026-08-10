"""Frozen-LLM target rendering for core-provided semantic atoms."""

from __future__ import annotations

from pathlib import Path


class AtomContractError(ValueError):
    pass


def render_target_prompt(
    template: str, *, field: str, value: str
) -> tuple[str, tuple[int, int]]:
    if not field or not value:
        raise AtomContractError("semantic target field and value must be non-empty")
    if template.count("{field}") != 1 or template.count("{value}") != 1:
        raise AtomContractError(
            "semantic target prompt needs one field and one value slot"
        )
    marker = "\u0000VALUE\u0000"
    marked = template.format(field=field, value=marker)
    start = marked.index(marker)
    prompt = marked.replace(marker, value)
    return prompt, (start, start + len(value))


def load_target_template(path: str | Path) -> str:
    value = Path(path).read_text(encoding="utf-8")
    if not value.strip():
        raise AtomContractError("semantic target prompt is empty")
    return value.rstrip("\n")
