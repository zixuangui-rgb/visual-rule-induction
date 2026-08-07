from __future__ import annotations

from itertools import product
from typing import Any, Mapping

from .common import ContractError, canonical_json, require_exact_keys

try:
    from visual_rule_baseline.core import (
        ALL_RULES,
        RULE_BY_ID,
        Action,
        Color,
        Position,
        RuleConfig,
        WorldSpec,
        WorldState,
        canonical_rule_completion,
        compatible_rules,
        execute,
    )
except ImportError as exc:  # pragma: no cover - packaging error is tested on server
    raise RuntimeError(
        "install the repository root package before this experiment: pip install -e ../.."
    ) from exc


RULE_ORDER = ("C0", "C1", "C2", "C3")
RULE_CANDIDATES = tuple(canonical_rule_completion(rule) for rule in ALL_RULES)
STATE_FIELDS = ("agent_on_switch", "red_door", "blue_door")


def legacy_spec_to_world(value: Mapping[str, Any]) -> WorldSpec:
    expected = {
        "grid_size",
        "walls",
        "red_switch",
        "blue_switch",
        "red_door",
        "blue_door",
        "goal",
        "agent_start",
    }
    require_exact_keys(value, expected, label="source world_spec")
    if value["grid_size"] != 7:
        raise ContractError("SwitchDoor grid must be 7x7")

    def position(raw: Any) -> Position:
        if (
            not isinstance(raw, list)
            or len(raw) != 2
            or any(isinstance(item, bool) or not isinstance(item, int) for item in raw)
        ):
            raise ContractError("legacy positions must be [row, col]")
        return Position(raw[0], raw[1])

    walls = value["walls"]
    if not isinstance(walls, list):
        raise ContractError("world_spec.walls must be a list")
    return WorldSpec(
        walls=frozenset(position(item) for item in walls),
        switches=(
            (Color.RED, position(value["red_switch"])),
            (Color.BLUE, position(value["blue_switch"])),
        ),
        doors=(
            (Color.RED, position(value["red_door"])),
            (Color.BLUE, position(value["blue_door"])),
        ),
        goal=position(value["goal"]),
        agent_start=position(value["agent_start"]),
    )


def support_states(spec: WorldSpec, rule: RuleConfig, switch_color: Color) -> tuple[WorldState, ...]:
    start = WorldState(agent=spec.switch_map[switch_color])
    states = execute(spec, (Action.INTERACT, Action.INTERACT), rule, start=start)
    if compatible_rules(spec, (Action.INTERACT, Action.INTERACT), states) != (rule,):
        raise ContractError("full H0/H1/H2 history does not uniquely identify its rule")
    return states


def observable_state(state: WorldState, spec: WorldSpec) -> dict[str, str]:
    switch = spec.switch_at(state.agent)
    if switch is None:
        raise ContractError("alignment frames must place the agent on a visible switch")
    return {
        "agent_on_switch": switch.value,
        "red_door": "open" if state.red_door_open else "closed",
        "blue_door": "open" if state.blue_door_open else "closed",
    }


def canonical_state_completion(state: WorldState, spec: WorldSpec) -> str:
    return canonical_json(observable_state(state, spec))


STATE_CANDIDATES = tuple(
    canonical_json(
        {
            "agent_on_switch": switch,
            "red_door": red,
            "blue_door": blue,
        }
    )
    for switch, red, blue in product(
        ("red", "blue"), ("closed", "open"), ("closed", "open")
    )
)


def rule_from_id(rule_id: str) -> RuleConfig:
    try:
        return RULE_BY_ID[rule_id]
    except KeyError as exc:
        raise ContractError(f"unsupported rule id: {rule_id}") from exc
