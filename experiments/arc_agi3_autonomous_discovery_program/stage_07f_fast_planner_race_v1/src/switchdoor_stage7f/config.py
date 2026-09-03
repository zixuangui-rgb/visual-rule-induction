"""Single machine-readable scientific source of truth for Stage 7F."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from typing import Any

from switchdoor_stage7p.config import method_specs as upstream_method_specs

from .contracts import ContractError, canonical_sha256

PROTOCOL_ID = "switchdoor-stage7f-fast-planner-race-v1"
CONFIG_RESOURCE = files("switchdoor_stage7f").joinpath("data", "experiment.json")


def _fail(message: str) -> None:
    raise ContractError(message)


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    try:
        value = json.loads(CONFIG_RESOURCE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError("Stage 7F scientific config cannot be loaded") from exc
    if not isinstance(value, dict) or value.get("protocol_id") != PROTOCOL_ID:
        _fail("Stage 7F scientific config has the wrong protocol identity")
    _validate_config(value)
    return value


def _validate_config(value: dict[str, Any]) -> None:
    population = value.get("population")
    f0 = value.get("f0_offline_family_screen")
    f1 = value.get("f1_closed_loop_race")
    f2 = value.get("f2_fresh_confirmation")
    statistics = value.get("statistics")
    if not all(isinstance(row, dict) for row in (population, f0, f1, f2, statistics)):
        _fail("Stage 7F config lacks a required scientific section")
    if population["development"]["roots"] != 8 or population["confirmation"]["roots"] != 16:
        _fail("Stage 7F root denominators changed")
    if population.get("both_splits_fixed_before_any_model_call") is not True:
        _fail("Stage 7F root split timing changed")
    methods = f0.get("methods")
    if not isinstance(methods, list) or len(methods) != 9:
        _fail("F0 must contain the nine inherited static planners")
    method_ids = [row.get("method_id") for row in methods if isinstance(row, dict)]
    if len(method_ids) != 9 or len(set(method_ids)) != 9:
        _fail("F0 planner ids are missing or duplicated")
    if set(method_ids) != set(upstream_method_specs()):
        _fail("F0 planner roster differs from the audited Stage 7P implementations")
    if f0.get("snapshot_count") != 8 * 2 * 2 * 4:
        _fail("F0 snapshot denominator changed")
    if f0.get("screen_row_count") != f0["snapshot_count"] * len(methods):
        _fail("F0 screen-row denominator changed")
    families = f0.get("families")
    if not isinstance(families, dict) or set(families) != {
        "scoring",
        "deterministic_search",
        "stochastic_search",
    }:
        _fail("F0 family definitions changed")
    candidates = [method for family in families.values() for method in family]
    if len(candidates) != 7 or len(set(candidates)) != 7:
        _fail("F0 family candidates must be disjoint")
    if f1.get("method_count") != 7 or f1.get("episode_row_count") != 8 * 2 * 7:
        _fail("F1 fixed denominator changed")
    if f1.get("challenger_count") != 5 or f1.get("top_k_challengers") != 2:
        _fail("F1 challenger race changed")
    if f2.get("method_count") != 3 or f2.get("episode_row_count") != 16 * 2 * 3:
        _fail("F2 fixed denominator changed")
    if statistics.get("independent_unit") != "canonical_l2_l3_composite_root":
        _fail("Stage 7F independent unit changed")
    if value.get("formal_model_result") is not False:
        _fail("the source package must not claim a server result")


def scientific_config_sha256() -> str:
    return canonical_sha256(load_config())


def static_method_ids() -> tuple[str, ...]:
    return tuple(row["method_id"] for row in load_config()["f0_offline_family_screen"]["methods"])


def family_candidates() -> dict[str, tuple[str, ...]]:
    return {
        family: tuple(methods)
        for family, methods in load_config()["f0_offline_family_screen"]["families"].items()
    }
