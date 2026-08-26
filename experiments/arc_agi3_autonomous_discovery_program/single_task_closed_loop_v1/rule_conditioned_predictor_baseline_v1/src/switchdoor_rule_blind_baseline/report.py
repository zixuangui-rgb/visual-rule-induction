from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from .canonicalize import canonicalize_npz
from .contracts import (
    ARM_ID,
    METRIC_ID,
    PROTOCOL_ID,
    ContractError,
    canonical_json_sha256,
    validate_config,
)
from .scoring import score_rows


def render_scalar_report(
    score: Mapping[str, Any],
    source: str | Path,
    receipt: str | Path,
    config: Mapping[str, Any],
) -> str:
    validate_config(config)
    rows = canonicalize_npz(source, receipt, None, config)
    recomputed = score_rows(rows, config)
    if canonical_json_sha256(score) != canonical_json_sha256(recomputed):
        raise ContractError("stored score differs from canonical row replay")
    if score.get("schema_version") != 1:
        raise ContractError("score schema_version changed")
    if score.get("protocol_id") != PROTOCOL_ID or score.get("status") != "VALID":
        raise ContractError("score is not a valid result for this protocol")
    if score.get("arm_id") != ARM_ID or score.get("metric_id") != METRIC_ID:
        raise ContractError("score identity changed")
    if score.get("config_sha256") != canonical_json_sha256(config):
        raise ContractError("score is not bound to the active config")
    point = score.get("point_estimate")
    if (
        isinstance(point, bool)
        or not isinstance(point, (int, float))
        or not math.isfinite(float(point))
        or not 0 <= float(point) <= 1
    ):
        raise ContractError("point_estimate must lie in [0, 1]")
    return f"baseline_accuracy: {100.0 * float(point):.4f}%\n"


def load_score(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read score: {path}") from exc
    if not isinstance(value, dict):
        raise ContractError("score must be a JSON object")
    return value


def write_report(
    path: str | Path,
    score: Mapping[str, Any],
    source: str | Path,
    receipt: str | Path,
    config: Mapping[str, Any],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        render_scalar_report(score, source, receipt, config), encoding="utf-8"
    )
