from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from .contracts import ContractError, canonical_json_bytes, require, sha256_bytes
from .rule_api import RULES, TransitionRule, controlled_door_slot, next_door_value

Position = tuple[int, int]
D4_ORIENTATIONS = ("r0", "r90", "r180", "r270", "mx", "mx_r90", "mx_r180", "mx_r270")
TOPOLOGY_FAMILIES = ("parallel", "crossed")
PALETTE_SLOT_PERMUTATIONS = ("identity", "swap")
PALETTE_BY_PERMUTATION: dict[str, tuple[str, str]] = {
    "identity": ("red", "blue"),
    "swap": ("blue", "red"),
}


class Action(IntEnum):
    MOVE_UP = 0
    MOVE_DOWN = 1
    MOVE_LEFT = 2
    MOVE_RIGHT = 3
    INTERACT = 4


ACTION_DELTAS: dict[Action, Position] = {
    Action.MOVE_UP: (0, -1),
    Action.MOVE_DOWN: (0, 1),
    Action.MOVE_LEFT: (-1, 0),
    Action.MOVE_RIGHT: (1, 0),
}


@dataclass(frozen=True, slots=True)
class WorldSpec:
    grid_size: int
    topology_family: str
    d4_orientation: str
    palette_slot_permutation: str
    walls: tuple[Position, ...]
    switches: tuple[Position, Position]
    doors: tuple[Position, Position]
    palette_by_slot: tuple[str, str]
    non_switch_positions: tuple[Position, Position]
    free_move_origin: Position
    free_move_action: Action
    blocked_move_origin: Position
    blocked_move_action: Action


@dataclass(frozen=True, slots=True)
class State:
    agent: Position
    door_open: tuple[bool, bool]


@dataclass(frozen=True, slots=True)
class ContextEvent:
    context_id: str
    factor: str
    state: State
    action: Action


@dataclass(frozen=True, slots=True)
class ObservedTransition:
    state: State
    action: Action
    next_state: State


def _in_bounds(position: Position, grid_size: int) -> bool:
    return 0 <= position[0] < grid_size and 0 <= position[1] < grid_size


def _move(position: Position, action: Action) -> Position:
    if action not in ACTION_DELTAS:
        raise ContractError(f"action is not a move: {action.name}")
    delta = ACTION_DELTAS[action]
    return position[0] + delta[0], position[1] + delta[1]


def _action_from_delta(delta: Position) -> Action:
    for action, candidate in ACTION_DELTAS.items():
        if candidate == delta:
            return action
    raise ContractError(f"invalid unit move delta: {delta}")


def transform_position(position: Position, orientation: str, grid_size: int = 7) -> Position:
    if orientation not in D4_ORIENTATIONS:
        raise ContractError(f"unregistered D4 orientation: {orientation}")
    x, y = position
    if not _in_bounds(position, grid_size):
        raise ContractError("cannot transform an out-of-bounds position")
    mirrored = orientation.startswith("mx")
    if mirrored:
        x = grid_size - 1 - x
    rotations = {
        "r0": 0,
        "r90": 1,
        "r180": 2,
        "r270": 3,
        "mx": 0,
        "mx_r90": 1,
        "mx_r180": 2,
        "mx_r270": 3,
    }[orientation]
    for _ in range(rotations):
        x, y = grid_size - 1 - y, x
    return x, y


def transform_action(action: Action, orientation: str, grid_size: int = 7) -> Action:
    if action == Action.INTERACT:
        return action
    center = (grid_size // 2, grid_size // 2)
    destination = _move(center, action)
    center_t = transform_position(center, orientation, grid_size)
    destination_t = transform_position(destination, orientation, grid_size)
    return _action_from_delta((destination_t[0] - center_t[0], destination_t[1] - center_t[1]))


def _spatial_slot_order(positions: tuple[Position, Position]) -> tuple[Position, Position]:
    ordered = tuple(sorted(positions, key=lambda position: (position[1], position[0])))
    return ordered[0], ordered[1]


def world_to_dict(spec: WorldSpec) -> dict[str, Any]:
    return {
        "grid_size": spec.grid_size,
        "topology_family": spec.topology_family,
        "d4_orientation": spec.d4_orientation,
        "palette_slot_permutation": spec.palette_slot_permutation,
        "walls": [list(position) for position in spec.walls],
        "switches": [list(position) for position in spec.switches],
        "doors": [list(position) for position in spec.doors],
        "palette_by_slot": list(spec.palette_by_slot),
        "non_switch_positions": [list(position) for position in spec.non_switch_positions],
        "free_move_origin": list(spec.free_move_origin),
        "free_move_action": spec.free_move_action.name,
        "blocked_move_origin": list(spec.blocked_move_origin),
        "blocked_move_action": spec.blocked_move_action.name,
    }


def _position(value: Any, *, label: str) -> Position:
    if not isinstance(value, list) or len(value) != 2:
        raise ContractError(f"{label} must be a length-2 list")
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        raise ContractError(f"{label} coordinates must be integers")
    return int(value[0]), int(value[1])


def world_from_dict(value: Mapping[str, Any]) -> WorldSpec:
    try:
        spec = WorldSpec(
            grid_size=int(value["grid_size"]),
            topology_family=str(value["topology_family"]),
            d4_orientation=str(value["d4_orientation"]),
            palette_slot_permutation=str(value["palette_slot_permutation"]),
            walls=tuple(_position(item, label="wall") for item in value["walls"]),
            switches=tuple(  # type: ignore[arg-type]
                _position(item, label="switch") for item in value["switches"]
            ),
            doors=tuple(_position(item, label="door") for item in value["doors"]),  # type: ignore[arg-type]
            palette_by_slot=tuple(map(str, value["palette_by_slot"])),  # type: ignore[arg-type]
            non_switch_positions=tuple(  # type: ignore[arg-type]
                _position(item, label="non-switch position")
                for item in value["non_switch_positions"]
            ),
            free_move_origin=_position(value["free_move_origin"], label="free move origin"),
            free_move_action=Action[str(value["free_move_action"])],
            blocked_move_origin=_position(
                value["blocked_move_origin"], label="blocked move origin"
            ),
            blocked_move_action=Action[str(value["blocked_move_action"])],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError("invalid WorldSpec payload") from error
    validate_world(spec)
    return spec


def state_to_dict(state: State) -> dict[str, Any]:
    return {"agent": list(state.agent), "door_open": list(state.door_open)}


def state_from_dict(value: Mapping[str, Any]) -> State:
    try:
        doors = value["door_open"]
        if (
            not isinstance(doors, list)
            or len(doors) != 2
            or not all(isinstance(item, bool) for item in doors)
        ):
            raise ContractError("door_open must contain exactly two booleans")
        return State(
            agent=_position(value["agent"], label="agent"),
            door_open=(doors[0], doors[1]),
        )
    except KeyError as error:
        raise ContractError("invalid State payload") from error


def validate_state(spec: WorldSpec, state: State) -> None:
    require(_in_bounds(state.agent, spec.grid_size), "agent is outside the grid")
    require(state.agent not in spec.walls, "agent is inside a wall")
    require(len(state.door_open) == 2, "state must contain two door states")


def validate_world(spec: WorldSpec) -> None:
    require(spec.grid_size == 7, "R1 reference world must be 7x7")
    require(spec.topology_family in TOPOLOGY_FAMILIES, "topology family changed")
    require(spec.d4_orientation in D4_ORIENTATIONS, "D4 orientation changed")
    require(
        spec.palette_slot_permutation in PALETTE_SLOT_PERMUTATIONS,
        "palette slot permutation changed",
    )
    require(
        spec.palette_by_slot == PALETTE_BY_PERMUTATION[spec.palette_slot_permutation],
        "palette labels differ from the registered red/blue source distribution",
    )
    require(len(spec.switches) == len(set(spec.switches)) == 2, "switches must be distinct")
    require(len(spec.doors) == len(set(spec.doors)) == 2, "doors must be distinct")
    require(
        len(spec.non_switch_positions) == len(set(spec.non_switch_positions)) == 2,
        "off-switch positions must be distinct",
    )
    require(
        spec.switches == _spatial_slot_order(spec.switches), "switch grounding is not canonical"
    )
    require(spec.doors == _spatial_slot_order(spec.doors), "door grounding is not canonical")
    require(len(set(spec.walls)) == len(spec.walls), "wall positions must be unique")
    occupied = set(spec.switches) | set(spec.doors) | set(spec.non_switch_positions)
    occupied |= {spec.free_move_origin, spec.blocked_move_origin}
    require(
        all(_in_bounds(position, spec.grid_size) for position in occupied), "object out of bounds"
    )
    require(not occupied.intersection(spec.walls), "registered context position is a wall")
    require(not set(spec.switches).intersection(spec.doors), "switch overlaps door")
    require(
        not set(spec.non_switch_positions).intersection(spec.switches),
        "registered non-switch position overlaps a switch",
    )
    free_target = _move(spec.free_move_origin, spec.free_move_action)
    require(_in_bounds(free_target, spec.grid_size), "free move leaves the grid")
    require(free_target not in spec.walls, "registered free move hits a wall")
    blocked_target = _move(spec.blocked_move_origin, spec.blocked_move_action)
    require(
        not _in_bounds(blocked_target, spec.grid_size) or blocked_target in spec.walls,
        "registered blocked move is not blocked",
    )


def grounding_payload(spec: WorldSpec) -> dict[str, Any]:
    """Public deterministic grounding; it contains no rule or target answer."""

    validate_world(spec)
    return {
        "schema": "switchdoor.entity-grounding.v1",
        "slot_basis": "reading_order_y_then_x_applied_to_switches_and_doors",
        "switch_slot_0": list(spec.switches[0]),
        "switch_slot_1": list(spec.switches[1]),
        "door_slot_0": list(spec.doors[0]),
        "door_slot_1": list(spec.doors[1]),
        "palette_by_slot": list(spec.palette_by_slot),
    }


def step(spec: WorldSpec, state: State, action: Action, rule: TransitionRule) -> State:
    validate_world(spec)
    validate_state(spec, state)
    if action in ACTION_DELTAS:
        destination = _move(state.agent, action)
        closed_doors = {
            position
            for position, is_open in zip(spec.doors, state.door_open, strict=True)
            if not is_open
        }
        if (
            not _in_bounds(destination, spec.grid_size)
            or destination in spec.walls
            or destination in closed_doors
        ):
            return state
        return State(destination, state.door_open)
    if action != Action.INTERACT:
        raise ContractError(f"unsupported action: {action}")
    try:
        switch_slot = spec.switches.index(state.agent)
    except ValueError:
        return state
    door_slot = controlled_door_slot(switch_slot, rule)
    doors = list(state.door_open)
    doors[door_slot] = next_door_value(doors[door_slot], rule)
    return State(state.agent, (doors[0], doors[1]))


def observable_effect(before: State, after: State, action: Action) -> dict[str, Any]:
    changed = [index for index in (0, 1) if before.door_open[index] != after.door_open[index]]
    if before.agent != after.agent:
        kind = "move"
    elif action in ACTION_DELTAS:
        kind = "blocked_move"
    elif not changed:
        kind = "no_effect_interact"
    elif after.door_open[changed[0]]:
        kind = "door_opened"
    else:
        kind = "door_closed"
    return {
        "kind": kind,
        "agent_before": list(before.agent),
        "agent_after": list(after.agent),
        "door_before": list(before.door_open),
        "door_after": list(after.door_open),
        "changed_door_slots": changed,
    }


def context_events(spec: WorldSpec) -> tuple[ContextEvent, ...]:
    validate_world(spec)
    return (
        ContextEvent(
            "mapping_slot0", "mapping", State(spec.switches[0], (False, False)), Action.INTERACT
        ),
        ContextEvent(
            "mapping_slot1", "mapping", State(spec.switches[1], (False, False)), Action.INTERACT
        ),
        ContextEvent(
            "response_slot0", "response", State(spec.switches[0], (True, True)), Action.INTERACT
        ),
        ContextEvent(
            "response_slot1", "response", State(spec.switches[1], (True, True)), Action.INTERACT
        ),
        ContextEvent(
            "neutral_free_move",
            "neutral",
            State(spec.free_move_origin, (False, False)),
            spec.free_move_action,
        ),
        ContextEvent(
            "neutral_blocked_move",
            "neutral",
            State(spec.blocked_move_origin, (False, False)),
            spec.blocked_move_action,
        ),
        ContextEvent(
            "neutral_off_switch_interact0",
            "neutral",
            State(spec.non_switch_positions[0], (False, False)),
            Action.INTERACT,
        ),
        ContextEvent(
            "neutral_off_switch_interact1",
            "neutral",
            State(spec.non_switch_positions[1], (True, True)),
            Action.INTERACT,
        ),
    )


def validate_context_events(spec: WorldSpec) -> dict[str, Any]:
    events = context_events(spec)
    expected = (
        "mapping_slot0",
        "mapping_slot1",
        "response_slot0",
        "response_slot1",
        "neutral_free_move",
        "neutral_blocked_move",
        "neutral_off_switch_interact0",
        "neutral_off_switch_interact1",
    )
    require(tuple(event.context_id for event in events) == expected, "context panel changed")
    by_id: dict[str, list[State]] = {}
    for event in events:
        by_id[event.context_id] = [step(spec, event.state, event.action, rule) for rule in RULES]
    for context_id in ("mapping_slot0", "mapping_slot1"):
        targets = by_id[context_id]
        require(targets[0] == targets[1] and targets[2] == targets[3], "response is not neutral")
        require(targets[0] != targets[2], "mapping context lacks strict disagreement")
    for context_id in ("response_slot0", "response_slot1"):
        targets = by_id[context_id]
        require(
            targets[0] != targets[1] and targets[2] != targets[3], "response lacks disagreement"
        )
    for context_id in expected[4:]:
        require(len(set(by_id[context_id])) == 1, f"{context_id} is not rule-neutral")
    return {
        "contexts": len(events),
        "rules_per_context": len(RULES),
        "rows_per_root": len(events) * len(RULES),
        "mapping_contexts_strict": True,
        "response_contexts_strict": True,
        "neutral_contexts_invariant": True,
    }


def registered_probe_history(
    spec: WorldSpec,
    rule: TransitionRule,
) -> tuple[ObservedTransition, ObservedTransition]:
    """Two public INTERACT events that identify both registered rule factors."""

    before = State(spec.switches[0], (False, False))
    first = step(spec, before, Action.INTERACT, rule)
    second = step(spec, first, Action.INTERACT, rule)
    return (
        ObservedTransition(before, Action.INTERACT, first),
        ObservedTransition(first, Action.INTERACT, second),
    )


def compatible_rule_ids(
    spec: WorldSpec,
    observations: tuple[ObservedTransition, ...] | list[ObservedTransition],
) -> tuple[str, ...]:
    result: list[str] = []
    for rule in RULES:
        if all(
            step(spec, event.state, event.action, rule) == event.next_state
            for event in observations
        ):
            result.append(rule.rule_id)
    return tuple(result)


def audit_registered_probe_identifiability(spec: WorldSpec) -> dict[str, Any]:
    full: dict[str, list[str]] = {}
    ablated: dict[str, list[str]] = {}
    for rule in RULES:
        history = registered_probe_history(spec, rule)
        compatible = compatible_rule_ids(spec, list(history))
        if compatible != (rule.rule_id,):
            raise ContractError(f"full public probe history is not singleton for {rule.rule_id}")
        without_response_event = compatible_rule_ids(spec, [history[0]])
        if len(without_response_event) <= 1 or rule.rule_id not in without_response_event:
            raise ContractError("ablated public probe history must remain non-singleton")
        full[rule.rule_id] = list(compatible)
        ablated[rule.rule_id] = list(without_response_event)
    return {
        "pass": True,
        "full_history_compatible_rule_ids": full,
        "response_event_removed_compatible_rule_ids": ablated,
    }


def _base_template(topology_family: str) -> dict[str, Any]:
    if topology_family == "parallel":
        switches = ((1, 1), (5, 1))
        doors = ((1, 5), (5, 5))
    elif topology_family == "crossed":
        switches = ((1, 1), (5, 5))
        doors = ((5, 1), (1, 5))
    else:
        raise ContractError(f"unknown topology family: {topology_family}")
    return {
        "switches": switches,
        "doors": doors,
        "walls": ((3, 1), (3, 2), (3, 4), (3, 5)),
        "non_switch_positions": ((2, 3), (4, 3)),
        "free_move_origin": (3, 3),
        "free_move_action": Action.MOVE_RIGHT,
        "blocked_move_origin": (0, 3),
        "blocked_move_action": Action.MOVE_LEFT,
    }


def generate_world(
    rng: random.Random,
    *,
    topology_family: str,
    d4_orientation: str,
    palette_slot_permutation: str,
) -> WorldSpec:
    """Generate one score-independent symbolic root layout."""

    base = _base_template(topology_family)
    reserved = set(base["switches"]) | set(base["doors"]) | set(base["walls"])
    reserved |= set(base["non_switch_positions"])
    reserved |= {
        base["free_move_origin"],
        _move(base["free_move_origin"], base["free_move_action"]),
    }
    reserved |= {base["blocked_move_origin"]}
    candidates = [(x, y) for y in range(7) for x in range(7) if (x, y) not in reserved]
    extra_count = rng.randint(4, 12)
    extra_walls = tuple(rng.sample(candidates, extra_count))

    def transform_many(values: tuple[Position, ...]) -> tuple[Position, ...]:
        return tuple(transform_position(position, d4_orientation) for position in values)

    switches = _spatial_slot_order(transform_many(base["switches"]))
    doors = _spatial_slot_order(transform_many(base["doors"]))
    non_switch = _spatial_slot_order(transform_many(base["non_switch_positions"]))
    if palette_slot_permutation not in PALETTE_BY_PERMUTATION:
        raise ContractError("palette slot permutation changed")
    palette = PALETTE_BY_PERMUTATION[palette_slot_permutation]
    spec = WorldSpec(
        grid_size=7,
        topology_family=topology_family,
        d4_orientation=d4_orientation,
        palette_slot_permutation=palette_slot_permutation,
        walls=tuple(sorted(set(transform_many(base["walls"] + extra_walls)))),
        switches=switches,
        doors=doors,
        palette_by_slot=palette,
        non_switch_positions=non_switch,
        free_move_origin=transform_position(base["free_move_origin"], d4_orientation),
        free_move_action=transform_action(base["free_move_action"], d4_orientation),
        blocked_move_origin=transform_position(base["blocked_move_origin"], d4_orientation),
        blocked_move_action=transform_action(base["blocked_move_action"], d4_orientation),
    )
    validate_world(spec)
    validate_context_events(spec)
    return spec


def semantic_orbit_id(spec: WorldSpec) -> str:
    """D4- and palette-invariant public geometry identity."""

    validate_world(spec)
    candidates: list[bytes] = []
    for orientation in D4_ORIENTATIONS:
        payload = {
            "grid_size": spec.grid_size,
            "topology_family": spec.topology_family,
            "walls": sorted(transform_position(position, orientation) for position in spec.walls),
            "switches": sorted(
                transform_position(position, orientation) for position in spec.switches
            ),
            "doors": sorted(transform_position(position, orientation) for position in spec.doors),
            "non_switch_positions": sorted(
                transform_position(position, orientation) for position in spec.non_switch_positions
            ),
            "free_move_origin": transform_position(spec.free_move_origin, orientation),
            "free_move_action": transform_action(spec.free_move_action, orientation).name,
            "blocked_move_origin": transform_position(spec.blocked_move_origin, orientation),
            "blocked_move_action": transform_action(spec.blocked_move_action, orientation).name,
        }
        candidates.append(canonical_json_bytes(payload))
    return sha256_bytes(min(candidates))


def world_id(spec: WorldSpec) -> str:
    return sha256_bytes(canonical_json_bytes(world_to_dict(spec)))
