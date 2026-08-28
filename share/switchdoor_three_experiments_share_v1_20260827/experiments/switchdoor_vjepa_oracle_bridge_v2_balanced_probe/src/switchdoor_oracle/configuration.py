from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .model import RULES
from .scenarios import SCENARIO_IDS

PROTOCOL_ID = "switchdoor-symbolic-oracle-closed-loop-v1"
CONDITIONS = ("full_rule_oracle", "state_only_oracle")


@dataclass(frozen=True)
class ExperimentConfig:
    protocol_id: str
    scenario_ids: tuple[str, ...]
    rule_ids: tuple[str, ...]
    conditions: tuple[str, ...]
    experiment_search_horizon: int
    max_actions_per_episode: int


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    required = {
        "protocol_id",
        "scenario_ids",
        "rule_ids",
        "conditions",
        "experiment_search_horizon",
        "max_actions_per_episode",
    }
    missing = required - set(raw)
    extra = set(raw) - required
    if missing or extra:
        raise ValueError(
            f"config keys mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )

    config = ExperimentConfig(
        protocol_id=str(raw["protocol_id"]),
        scenario_ids=tuple(str(value) for value in raw["scenario_ids"]),
        rule_ids=tuple(str(value) for value in raw["rule_ids"]),
        conditions=tuple(str(value) for value in raw["conditions"]),
        experiment_search_horizon=int(raw["experiment_search_horizon"]),
        max_actions_per_episode=int(raw["max_actions_per_episode"]),
    )
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    expected_rules = tuple(rule.rule_id for rule in RULES)
    if config.protocol_id != PROTOCOL_ID:
        raise ValueError(
            f"protocol_id must be {PROTOCOL_ID!r}, got {config.protocol_id!r}"
        )
    _require_same_unique_members(
        config.scenario_ids,
        SCENARIO_IDS,
        "scenario_ids",
    )
    _require_same_unique_members(config.rule_ids, expected_rules, "rule_ids")
    _require_same_unique_members(config.conditions, CONDITIONS, "conditions")
    if config.experiment_search_horizon < 1:
        raise ValueError("experiment_search_horizon must be positive")
    if config.max_actions_per_episode < 1:
        raise ValueError("max_actions_per_episode must be positive")


def _require_same_unique_members(
    actual: tuple[str, ...],
    expected: tuple[str, ...],
    label: str,
) -> None:
    if len(actual) != len(set(actual)):
        raise ValueError(f"{label} cannot contain duplicates: {actual}")
    if set(actual) != set(expected):
        raise ValueError(
            f"{label} must contain exactly {expected}, got {actual}"
        )
