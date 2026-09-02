"""Single machine-readable scientific source of truth for Stage 7P."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from typing import Any

from .contracts import ContractError, canonical_sha256

PROTOCOL_ID = "switchdoor-stage7p-parallel-planner-screen-v1"
CONFIG_RESOURCE = files("switchdoor_stage7p").joinpath("data", "experiment.json")


def _fail(message: str) -> None:
    raise ContractError(message)


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    try:
        value = json.loads(CONFIG_RESOURCE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError("Stage 7P scientific config cannot be loaded") from exc
    if not isinstance(value, dict) or value.get("protocol_id") != PROTOCOL_ID:
        _fail("Stage 7P scientific config has the wrong protocol identity")
    _validate_config(value)
    return value


def _validate_config(value: dict[str, Any]) -> None:
    population = value.get("population")
    screen = value.get("offline_screen")
    live = value.get("live_selection")
    confirmation = value.get("confirmation")
    statistics = value.get("statistics")
    if not all(
        isinstance(item, dict) for item in (population, screen, live, confirmation, statistics)
    ):
        _fail("Stage 7P config lacks a required scientific section")
    selection = population["selection"]
    confirm_population = population["confirmation"]
    if (
        selection["roots"] != 64
        or selection["snapshots_per_root_mapping_level"] != 8
        or selection["snapshot_count"] != 2_048
        or confirm_population["roots"] != 96
    ):
        _fail("Stage 7P population or snapshot size changed")
    if len(screen["methods"]) != 9 or len({row["method_id"] for row in screen["methods"]}) != 9:
        _fail("Stage 7P offline method roster must contain nine unique methods")
    if any(row["max_nodes"] > 160 for row in screen["methods"]):
        _fail("Stage 7P planner node budget exceeds the registered ceiling")
    if live["method_count"] != 7 or live["episode_rows"] != 64 * 2 * 1 * 7:
        _fail("Stage 7P live-selection denominator changed")
    if confirmation["method_count"] != 3 or confirmation["episode_rows"] != 96 * 2 * 3 * 3:
        _fail("Stage 7P confirmation denominator changed")
    if statistics["independent_unit"] != "canonical_l2_l3_composite_root":
        _fail("Stage 7P independent unit changed")
    if value.get("formal_model_result") is not False:
        _fail("the source package must not claim a formal server result")
    allowed = set(value["upstream"]["allowed_stage7b_artifacts"])
    forbidden = set(value["upstream"]["forbidden_stage7b_artifacts"])
    if allowed & forbidden or "score" not in forbidden or "model_roster_lock" not in allowed:
        _fail("Stage 7P upstream result firewall changed")


def scientific_config_sha256() -> str:
    return canonical_sha256(load_config())


def method_specs() -> dict[str, dict[str, Any]]:
    return {row["method_id"]: dict(row) for row in load_config()["offline_screen"]["methods"]}
