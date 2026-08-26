from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from .contracts import OUTPUT_FIELDS, PROTOCOL_ID, ContractError


def render_markdown(result: Mapping[str, Any]) -> str:
    if result.get("protocol_id") != PROTOCOL_ID or result.get("status") != "VALID":
        raise ContractError("cannot render an invalid measurement result")
    lines: list[str] = []
    for field in OUTPUT_FIELDS:
        value = result.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ContractError(f"result field {field} is invalid")
        rate = float(value)
        if not 0.0 <= rate <= 1.0:
            raise ContractError(f"result field {field} is outside [0,1]")
        lines.append(f"{field}: {rate * 100.0:.4f}%")
    return "\n".join(lines) + "\n"


def write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(dict(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def write_markdown(path: str | Path, value: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_markdown(value), encoding="utf-8")
