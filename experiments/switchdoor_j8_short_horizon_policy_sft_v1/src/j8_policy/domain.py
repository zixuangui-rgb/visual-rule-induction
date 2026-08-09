from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from visual_rule_baseline.core import (
    ACTION_DELTA,
    ALL_RULES,
    RULE_BY_ID,
    Action,
    Color,
    DoorResponse,
    Position,
    RuleConfig,
    SwitchMapping,
    WorldSpec,
    WorldState,
    compatible_rules,
    execute,
    spec_from_mapping,
    state_from_mapping,
    step,
)

from .common import ContractError, canonical_json, sha256_bytes, sha256_json

GRID_SIZE = 7
RULE_ORDER = ("C0", "C1", "C2", "C3")
ACTION_ORDER = (
    Action.MOVE_UP,
    Action.MOVE_DOWN,
    Action.MOVE_LEFT,
    Action.MOVE_RIGHT,
    Action.INTERACT,
)
ACTION_TO_PREDICTOR_INDEX = {
    Action.MOVE_UP: 0,
    Action.MOVE_DOWN: 1,
    Action.MOVE_LEFT: 2,
    Action.MOVE_RIGHT: 3,
    Action.INTERACT: 4,
}
PREDICTOR_NAME_TO_INDEX = {
    "move_up": 0,
    "move_down": 1,
    "move_left": 2,
    "move_right": 3,
    "interact": 4,
}


def rule_from_id(value: str) -> RuleConfig:
    try:
        return RULE_BY_ID[value]
    except KeyError as exc:
        raise ContractError(f"unsupported rule id: {value}") from exc


def parse_action(value: Any) -> Action:
    if isinstance(value, Action):
        return value
    if not isinstance(value, str):
        raise ContractError("action must be text")
    aliases = {
        "move_up": Action.MOVE_UP,
        "move_down": Action.MOVE_DOWN,
        "move_left": Action.MOVE_LEFT,
        "move_right": Action.MOVE_RIGHT,
        "interact": Action.INTERACT,
    }
    lowered = value.lower()
    if lowered in aliases:
        return aliases[lowered]
    try:
        return Action(value)
    except ValueError as exc:
        raise ContractError(f"unsupported action: {value!r}") from exc


def predictor_action_index(action: Action | str) -> int:
    return ACTION_TO_PREDICTOR_INDEX[parse_action(action)]


def mapping_flip(rule: RuleConfig) -> RuleConfig:
    mapping = (
        SwitchMapping.CROSS_COLOR
        if rule.switch_mapping is SwitchMapping.SAME_COLOR
        else SwitchMapping.SAME_COLOR
    )
    for candidate in ALL_RULES:
        if (
            candidate.switch_mapping is mapping
            and candidate.door_response is rule.door_response
        ):
            return candidate
    raise AssertionError("canonical mapping flip is missing")


def response_flip(rule: RuleConfig) -> RuleConfig:
    response = (
        DoorResponse.TOGGLE
        if rule.door_response is DoorResponse.OPEN_ONLY
        else DoorResponse.OPEN_ONLY
    )
    for candidate in ALL_RULES:
        if (
            candidate.switch_mapping is rule.switch_mapping
            and candidate.door_response is response
        ):
            return candidate
    raise AssertionError("canonical response flip is missing")


def support_history(
    spec: WorldSpec, rule: RuleConfig, switch_color: Color
) -> tuple[WorldState, ...]:
    start = WorldState(agent=spec.switch_map[switch_color])
    states = execute(
        spec,
        (Action.INTERACT, Action.INTERACT),
        rule,
        start=start,
    )
    if compatible_rules(
        spec,
        (Action.INTERACT, Action.INTERACT),
        states,
    ) != (rule,):
        raise ContractError("two-step same-layout support does not uniquely identify rule")
    return states


def _transform_position(position: Position, transform: int) -> Position:
    if not 0 <= transform < 8:
        raise ValueError("D4 transform index must lie in [0, 7]")
    row, col = position.row, position.col
    if transform >= 4:
        col = GRID_SIZE - 1 - col
        transform -= 4
    for _ in range(transform):
        row, col = col, GRID_SIZE - 1 - row
    return Position(row, col)


def transformed_spec(spec: WorldSpec, *, transform: int, swap_colors: bool) -> WorldSpec:
    switches = dict(spec.switches)
    doors = dict(spec.doors)
    if swap_colors:
        switches = {Color.RED: switches[Color.BLUE], Color.BLUE: switches[Color.RED]}
        doors = {Color.RED: doors[Color.BLUE], Color.BLUE: doors[Color.RED]}
    return WorldSpec(
        walls=frozenset(_transform_position(value, transform) for value in spec.walls),
        switches=tuple(
            (color, _transform_position(switches[color], transform))
            for color in (Color.RED, Color.BLUE)
        ),
        doors=tuple(
            (color, _transform_position(doors[color], transform))
            for color in (Color.RED, Color.BLUE)
        ),
        goal=_transform_position(spec.goal, transform),
        agent_start=_transform_position(spec.agent_start, transform),
    )


def semantic_orbit_payload(spec: WorldSpec) -> str:
    variants = [
        canonical_json(
            transformed_spec(spec, transform=transform, swap_colors=swap_colors).to_dict()
        )
        for swap_colors in (False, True)
        for transform in range(8)
    ]
    return min(variants)


def semantic_orbit_hash(spec: WorldSpec) -> str:
    return sha256_bytes(semantic_orbit_payload(spec).encode("utf-8"))


def root_orbit_hash(specs: Mapping[str, WorldSpec]) -> str:
    if set(specs) != {"mapping_critical", "response_critical"}:
        raise ContractError("root must contain mapping_critical and response_critical")
    variants: list[str] = []
    for swap_colors in (False, True):
        for transform in range(8):
            variants.append(
                canonical_json(
                    {
                        role: transformed_spec(
                            specs[role],
                            transform=transform,
                            swap_colors=swap_colors,
                        ).to_dict()
                        for role in ("mapping_critical", "response_critical")
                    }
                )
            )
    return sha256_bytes(min(variants).encode("utf-8"))


def state_identity(spec: WorldSpec, state: WorldState) -> str:
    return sha256_json({"spec": spec.to_dict(), "state": state.to_dict()})


def parse_spec(value: Mapping[str, Any]) -> WorldSpec:
    try:
        return spec_from_mapping(value)
    except (TypeError, ValueError) as exc:
        raise ContractError("invalid serialized world spec") from exc


def parse_state(value: Mapping[str, Any]) -> WorldState:
    try:
        return state_from_mapping(value)
    except (TypeError, ValueError) as exc:
        raise ContractError("invalid serialized world state") from exc


def replay_world_states(
    spec: WorldSpec,
    start: WorldState,
    actions: Sequence[Action | str],
    rule: RuleConfig,
) -> tuple[WorldState, ...]:
    parsed = tuple(parse_action(action) for action in actions)
    return execute(spec, parsed, rule, start=start)


__all__ = [
    "ACTION_DELTA",
    "ACTION_ORDER",
    "ACTION_TO_PREDICTOR_INDEX",
    "ALL_RULES",
    "RULE_ORDER",
    "Action",
    "Color",
    "DoorResponse",
    "Position",
    "RuleConfig",
    "SwitchMapping",
    "WorldSpec",
    "WorldState",
    "mapping_flip",
    "parse_action",
    "parse_spec",
    "parse_state",
    "predictor_action_index",
    "response_flip",
    "root_orbit_hash",
    "semantic_orbit_hash",
    "step",
    "support_history",
]
