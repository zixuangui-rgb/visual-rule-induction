"""Immutable contracts shared by generation, rendering, training, and scoring."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping


GRID_SIZE = 7


class Color(str, Enum):
    RED = "red"
    BLUE = "blue"

    @property
    def other(self) -> "Color":
        return Color.BLUE if self is Color.RED else Color.RED


class SwitchMapping(str, Enum):
    SAME_COLOR = "same_color"
    CROSS_COLOR = "cross_color"


class DoorResponse(str, Enum):
    OPEN_ONLY = "open_only"
    TOGGLE = "toggle"


class Action(str, Enum):
    MOVE_UP = "MOVE_UP"
    MOVE_DOWN = "MOVE_DOWN"
    MOVE_LEFT = "MOVE_LEFT"
    MOVE_RIGHT = "MOVE_RIGHT"
    INTERACT = "INTERACT"


ACTION_DELTA: dict[Action, tuple[int, int]] = {
    Action.MOVE_UP: (-1, 0),
    Action.MOVE_DOWN: (1, 0),
    Action.MOVE_LEFT: (0, -1),
    Action.MOVE_RIGHT: (0, 1),
}


@dataclass(frozen=True, order=True, slots=True)
class Position:
    row: int
    col: int

    def __post_init__(self) -> None:
        if isinstance(self.row, bool) or not isinstance(self.row, int):
            raise TypeError("row must be an integer")
        if isinstance(self.col, bool) or not isinstance(self.col, int):
            raise TypeError("col must be an integer")
        if not 0 <= self.row < GRID_SIZE or not 0 <= self.col < GRID_SIZE:
            raise ValueError(f"position must be within a {GRID_SIZE}x{GRID_SIZE} grid")

    def moved(self, delta: tuple[int, int]) -> "Position":
        return Position(self.row + delta[0], self.col + delta[1])

    def to_dict(self) -> dict[str, int]:
        return {"row": self.row, "col": self.col}


@dataclass(frozen=True, slots=True)
class RuleConfig:
    config_id: str
    switch_mapping: SwitchMapping
    door_response: DoorResponse

    def __post_init__(self) -> None:
        expected = {
            ("same_color", "open_only"): "C0",
            ("same_color", "toggle"): "C1",
            ("cross_color", "open_only"): "C2",
            ("cross_color", "toggle"): "C3",
        }
        key = (self.switch_mapping.value, self.door_response.value)
        if expected.get(key) != self.config_id:
            raise ValueError("config_id does not match the two rule fields")

    def target_door(self, switch_color: Color) -> Color:
        if self.switch_mapping is SwitchMapping.SAME_COLOR:
            return switch_color
        return switch_color.other

    def public_rule(self) -> dict[str, str]:
        return {
            "switch_mapping": self.switch_mapping.value,
            "door_response": self.door_response.value,
        }


ALL_RULES: tuple[RuleConfig, ...] = (
    RuleConfig("C0", SwitchMapping.SAME_COLOR, DoorResponse.OPEN_ONLY),
    RuleConfig("C1", SwitchMapping.SAME_COLOR, DoorResponse.TOGGLE),
    RuleConfig("C2", SwitchMapping.CROSS_COLOR, DoorResponse.OPEN_ONLY),
    RuleConfig("C3", SwitchMapping.CROSS_COLOR, DoorResponse.TOGGLE),
)
RULE_BY_ID = {rule.config_id: rule for rule in ALL_RULES}


@dataclass(frozen=True, slots=True)
class WorldSpec:
    walls: frozenset[Position]
    switches: tuple[tuple[Color, Position], tuple[Color, Position]]
    doors: tuple[tuple[Color, Position], tuple[Color, Position]]
    goal: Position
    agent_start: Position

    def __post_init__(self) -> None:
        switch_map = dict(self.switches)
        door_map = dict(self.doors)
        if set(switch_map) != {Color.RED, Color.BLUE}:
            raise ValueError("world must contain one red and one blue switch")
        if set(door_map) != {Color.RED, Color.BLUE}:
            raise ValueError("world must contain one red and one blue door")
        if len(set(switch_map.values())) != 2 or len(set(door_map.values())) != 2:
            raise ValueError("switch and door positions must be distinct within type")
        static_positions = [
            *switch_map.values(),
            *door_map.values(),
            self.goal,
        ]
        if len(set(static_positions)) != len(static_positions):
            raise ValueError("all switches, doors, and the goal must be pairwise distinct")
        occupied = set(static_positions)
        if occupied & set(self.walls):
            raise ValueError("walls cannot overlap switches, doors, or the goal")
        if self.agent_start not in set(switch_map.values()):
            raise ValueError("diagnostic episodes must start on a switch")
        for index in range(GRID_SIZE):
            for position in (
                Position(0, index),
                Position(GRID_SIZE - 1, index),
                Position(index, 0),
                Position(index, GRID_SIZE - 1),
            ):
                if position not in self.walls:
                    raise ValueError("the grid border must be all walls")

    @property
    def switch_map(self) -> dict[Color, Position]:
        return dict(self.switches)

    @property
    def door_map(self) -> dict[Color, Position]:
        return dict(self.doors)

    def switch_at(self, position: Position) -> Color | None:
        for color, candidate in self.switches:
            if candidate == position:
                return color
        return None

    def door_at(self, position: Position) -> Color | None:
        for color, candidate in self.doors:
            if candidate == position:
                return color
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "grid_size": GRID_SIZE,
            "walls": [position.to_dict() for position in sorted(self.walls)],
            "switches": {
                color.value: position.to_dict() for color, position in self.switches
            },
            "doors": {
                color.value: position.to_dict() for color, position in self.doors
            },
            "goal": self.goal.to_dict(),
            "agent_start": self.agent_start.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class WorldState:
    agent: Position
    red_door_open: bool = False
    blue_door_open: bool = False
    terminated: bool = False

    def door_open(self, color: Color) -> bool:
        return self.red_door_open if color is Color.RED else self.blue_door_open

    def with_door(self, color: Color, is_open: bool) -> "WorldState":
        return WorldState(
            agent=self.agent,
            red_door_open=is_open if color is Color.RED else self.red_door_open,
            blue_door_open=is_open if color is Color.BLUE else self.blue_door_open,
            terminated=self.terminated,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "agent": self.agent.to_dict(),
            "doors": {
                "red": "open" if self.red_door_open else "closed",
                "blue": "open" if self.blue_door_open else "closed",
            },
            "terminated": self.terminated,
        }


@dataclass(frozen=True, slots=True)
class Episode:
    episode_id: str
    scenario_group_id: str
    split: str
    rule: RuleConfig
    spec: WorldSpec
    actions: tuple[Action, ...]
    states: tuple[WorldState, ...]
    template_name: str

    def __post_init__(self) -> None:
        if len(self.states) != len(self.actions) + 1:
            raise ValueError("episode must contain exactly one more state than actions")
        if self.states[0].agent != self.spec.agent_start:
            raise ValueError("initial state does not use spec.agent_start")
        if not self.episode_id or any(char.isspace() for char in self.episode_id):
            raise ValueError("episode_id must be a non-empty opaque token")
        if not self.scenario_group_id:
            raise ValueError("scenario_group_id must not be empty")
        if self.split not in {"calibration", "train", "dev", "final"}:
            raise ValueError(f"unknown split: {self.split}")

    def public_dict(self, frame_paths: Iterable[str]) -> dict[str, object]:
        paths = tuple(frame_paths)
        if len(paths) != len(self.states):
            raise ValueError("frame path count must equal state count")
        return {
            "schema_version": "switchdoor-rgb-v1",
            "episode_id": self.episode_id,
            "input": {
                "frame_paths": list(paths),
                "actions": [action.value for action in self.actions],
            },
        }

    def label_dict(self) -> dict[str, object]:
        return {
            "episode_id": self.episode_id,
            "target": self.rule.public_rule(),
        }

    def private_dict(self) -> dict[str, object]:
        return {
            "episode_id": self.episode_id,
            "scenario_group_id": self.scenario_group_id,
            "split": self.split,
            "rule_config_id": self.rule.config_id,
            "ground_truth_rule": self.rule.public_rule(),
            "world_spec": self.spec.to_dict(),
            "actions": [action.value for action in self.actions],
            "symbolic_state_trace": [state.to_dict() for state in self.states],
            "template_name": self.template_name,
        }


def rule_from_mapping(value: Mapping[str, Any]) -> RuleConfig:
    if set(value) != {"switch_mapping", "door_response"}:
        raise ValueError("rule JSON must contain exactly two required fields")
    try:
        mapping = SwitchMapping(value["switch_mapping"])
        response = DoorResponse(value["door_response"])
    except (TypeError, ValueError) as exc:
        raise ValueError("rule field contains an unsupported value") from exc
    for rule in ALL_RULES:
        if rule.switch_mapping is mapping and rule.door_response is response:
            return rule
    raise AssertionError("legal two-field rule was not in ALL_RULES")
