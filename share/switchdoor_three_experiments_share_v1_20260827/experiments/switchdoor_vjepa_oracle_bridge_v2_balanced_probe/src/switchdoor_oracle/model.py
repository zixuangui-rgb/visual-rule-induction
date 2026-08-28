from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

Position = tuple[int, int]


class Color(str, Enum):
    RED = "red"
    BLUE = "blue"


class SwitchMapping(str, Enum):
    SAME_COLOR = "same_color"
    CROSS_COLOR = "cross_color"


class DoorResponse(str, Enum):
    OPEN_ONLY = "open_only"
    TOGGLE = "toggle"


class Action(str, Enum):
    MOVE_UP = "move_up"
    MOVE_DOWN = "move_down"
    MOVE_LEFT = "move_left"
    MOVE_RIGHT = "move_right"
    INTERACT = "interact"


ACTIONS: tuple[Action, ...] = (
    Action.MOVE_UP,
    Action.MOVE_DOWN,
    Action.MOVE_LEFT,
    Action.MOVE_RIGHT,
    Action.INTERACT,
)

MOVE_DELTAS: dict[Action, Position] = {
    Action.MOVE_UP: (-1, 0),
    Action.MOVE_DOWN: (1, 0),
    Action.MOVE_LEFT: (0, -1),
    Action.MOVE_RIGHT: (0, 1),
}


@dataclass(frozen=True)
class Rule:
    rule_id: str
    switch_mapping: SwitchMapping
    door_response: DoorResponse


RULES: tuple[Rule, ...] = (
    Rule("C0", SwitchMapping.SAME_COLOR, DoorResponse.OPEN_ONLY),
    Rule("C1", SwitchMapping.SAME_COLOR, DoorResponse.TOGGLE),
    Rule("C2", SwitchMapping.CROSS_COLOR, DoorResponse.OPEN_ONLY),
    Rule("C3", SwitchMapping.CROSS_COLOR, DoorResponse.TOGGLE),
)
RULE_BY_ID: dict[str, Rule] = {rule.rule_id: rule for rule in RULES}


@dataclass(frozen=True)
class WorldSpec:
    grid_size: int
    walls: frozenset[Position]
    red_switch: Position
    blue_switch: Position
    red_door: Position
    blue_door: Position
    goal: Position
    agent_start: Position

    def switch_position(self, color: Color) -> Position:
        return self.red_switch if color is Color.RED else self.blue_switch

    def door_position(self, color: Color) -> Position:
        return self.red_door if color is Color.RED else self.blue_door

    def validate(self) -> None:
        if self.grid_size < 5:
            raise ValueError("grid_size must be at least 5")

        special_positions = {
            self.red_switch,
            self.blue_switch,
            self.red_door,
            self.blue_door,
            self.goal,
            self.agent_start,
        }
        if len(special_positions) != 6:
            raise ValueError("switches, doors, goal, and start must be distinct")

        for position in self.walls | special_positions:
            if not self.in_bounds(position):
                raise ValueError(f"position outside grid: {position}")
        overlap = self.walls & special_positions
        if overlap:
            raise ValueError(f"special positions cannot be walls: {sorted(overlap)}")

        boundary = {
            (row, col)
            for row in range(self.grid_size)
            for col in range(self.grid_size)
            if row in {0, self.grid_size - 1}
            or col in {0, self.grid_size - 1}
        }
        missing_boundary = boundary - self.walls
        if missing_boundary:
            raise ValueError(
                f"outer boundary must be closed; missing {sorted(missing_boundary)}"
            )

    def in_bounds(self, position: Position) -> bool:
        row, col = position
        return 0 <= row < self.grid_size and 0 <= col < self.grid_size


@dataclass(frozen=True)
class WorldState:
    agent: Position
    red_door_open: bool = False
    blue_door_open: bool = False
    terminated: bool = False

    def door_open(self, color: Color) -> bool:
        return self.red_door_open if color is Color.RED else self.blue_door_open


def initial_state(spec: WorldSpec) -> WorldState:
    spec.validate()
    state = WorldState(agent=spec.agent_start)
    validate_state(spec, state)
    return state


def validate_state(spec: WorldSpec, state: WorldState) -> None:
    if not spec.in_bounds(state.agent) or state.agent in spec.walls:
        raise ValueError(f"agent occupies an invalid cell: {state.agent}")
    if state.agent == spec.red_door and not state.red_door_open:
        raise ValueError("agent cannot occupy a closed red door")
    if state.agent == spec.blue_door and not state.blue_door_open:
        raise ValueError("agent cannot occupy a closed blue door")
    if state.terminated != (state.agent == spec.goal):
        raise ValueError(
            "terminated must be true exactly when the agent occupies the goal"
        )


def target_color(switch_color: Color, rule: Rule) -> Color:
    if rule.switch_mapping is SwitchMapping.SAME_COLOR:
        return switch_color
    return Color.BLUE if switch_color is Color.RED else Color.RED


def _switch_at(spec: WorldSpec, position: Position) -> Color | None:
    if position == spec.red_switch:
        return Color.RED
    if position == spec.blue_switch:
        return Color.BLUE
    return None


def _is_blocked(spec: WorldSpec, state: WorldState, position: Position) -> bool:
    if not spec.in_bounds(position) or position in spec.walls:
        return True
    if position == spec.red_door and not state.red_door_open:
        return True
    if position == spec.blue_door and not state.blue_door_open:
        return True
    return False


def _set_door(state: WorldState, color: Color, value: bool) -> WorldState:
    if color is Color.RED:
        return WorldState(
            agent=state.agent,
            red_door_open=value,
            blue_door_open=state.blue_door_open,
            terminated=state.terminated,
        )
    return WorldState(
        agent=state.agent,
        red_door_open=state.red_door_open,
        blue_door_open=value,
        terminated=state.terminated,
    )


def step(
    spec: WorldSpec,
    state: WorldState,
    action: Action,
    rule: Rule,
) -> WorldState:
    """Apply one deterministic action under one candidate rule."""

    if rule.rule_id not in RULE_BY_ID or RULE_BY_ID[rule.rule_id] != rule:
        raise ValueError(f"unknown or inconsistent rule: {rule}")
    validate_state(spec, state)
    if state.terminated:
        return state

    next_state = state
    if action in MOVE_DELTAS:
        delta_row, delta_col = MOVE_DELTAS[action]
        destination = (
            state.agent[0] + delta_row,
            state.agent[1] + delta_col,
        )
        if not _is_blocked(spec, state, destination):
            next_state = WorldState(
                agent=destination,
                red_door_open=state.red_door_open,
                blue_door_open=state.blue_door_open,
            )
    elif action is Action.INTERACT:
        switch_color = _switch_at(spec, state.agent)
        if switch_color is not None:
            affected_door = target_color(switch_color, rule)
            current_value = state.door_open(affected_door)
            new_value = (
                True
                if rule.door_response is DoorResponse.OPEN_ONLY
                else not current_value
            )
            next_state = _set_door(state, affected_door, new_value)
    else:
        raise ValueError(f"unsupported action: {action}")

    if next_state.agent == spec.goal:
        next_state = WorldState(
            agent=next_state.agent,
            red_door_open=next_state.red_door_open,
            blue_door_open=next_state.blue_door_open,
            terminated=True,
        )
    validate_state(spec, next_state)
    return next_state


def execute(
    spec: WorldSpec,
    start: WorldState,
    actions: Iterable[Action],
    rule: Rule,
) -> tuple[WorldState, ...]:
    """Return the exact observed state after every action."""

    states: list[WorldState] = []
    current = start
    for action in actions:
        current = step(spec, current, action, rule)
        states.append(current)
    return tuple(states)


def state_signature(state: WorldState) -> tuple[Position, bool, bool, bool]:
    return (
        state.agent,
        state.red_door_open,
        state.blue_door_open,
        state.terminated,
    )


def state_to_dict(state: WorldState) -> dict[str, object]:
    return {
        "agent": [state.agent[0], state.agent[1]],
        "red_door_open": state.red_door_open,
        "blue_door_open": state.blue_door_open,
        "terminated": state.terminated,
    }


class HiddenRuleEnvironment:
    """Environment API exposed to the state-only Oracle.

    The hidden rule is deliberately not available through a public property.
    The evaluator knows it for scoring; the agent receives only `spec`,
    `state`, and action outcomes.
    """

    def __init__(self, spec: WorldSpec, hidden_rule: Rule):
        spec.validate()
        if (
            hidden_rule.rule_id not in RULE_BY_ID
            or RULE_BY_ID[hidden_rule.rule_id] != hidden_rule
        ):
            raise ValueError(f"unknown or inconsistent hidden rule: {hidden_rule}")
        self.spec = spec
        self.__hidden_rule = hidden_rule
        self._state = initial_state(spec)
        self._step_count = 0

    @property
    def state(self) -> WorldState:
        return self._state

    @property
    def step_count(self) -> int:
        return self._step_count

    def act(self, action: Action) -> WorldState:
        self._state = step(self.spec, self._state, action, self.__hidden_rule)
        self._step_count += 1
        return self._state
