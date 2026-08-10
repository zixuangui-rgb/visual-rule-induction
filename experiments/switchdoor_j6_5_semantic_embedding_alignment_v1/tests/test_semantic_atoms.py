from __future__ import annotations

from pathlib import Path

import pytest

from j65_semantic_alignment.config import load_config
from j65_semantic_alignment.semantic_atoms import (
    AtomContractError,
    load_target_template,
    render_target_prompt,
)

PACKAGE = Path(__file__).resolve().parents[1]


def test_registered_template_marks_exact_value_span() -> None:
    config = load_config()
    template = load_target_template(PACKAGE / config["semantic_target"]["prompt_file"])
    prompt, (start, end) = render_target_prompt(
        template, field="red_door", value="open"
    )
    assert prompt[start:end] == "open"
    assert prompt.count("open") == 1


@pytest.mark.parametrize(
    "template",
    ["{field} without value", "{value} without field", "{field} {field} {value}"],
)
def test_template_requires_one_field_and_one_value_slot(template: str) -> None:
    with pytest.raises(AtomContractError):
        render_target_prompt(template, field="red_door", value="open")


def test_empty_field_or_value_fails() -> None:
    with pytest.raises(AtomContractError):
        render_target_prompt("{field}: {value}", field="", value="open")
    with pytest.raises(AtomContractError):
        render_target_prompt("{field}: {value}", field="red_door", value="")
