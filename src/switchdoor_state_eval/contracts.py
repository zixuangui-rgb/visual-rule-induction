"""Typed symbolic contracts shared by generation, rendering, and scoring."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import product
from typing import Any, Iterable, Mapping

from .common import canonical_json_bytes


GRID_SIZE = 7
AGENT_STATES = ("red", "blue", "none")
DOOR_STATES = ("closed", "open")
FIELDS = ("agent_on_switch", "red_door", "blue_door")


@dataclass(frozen=True, order=True, slots=True)
class Position:
    row: int
    col: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.row, bool)
            or not isinstance(self.row, int)
            or isinstance(self.col, bool)
            or not isinstance(self.col, int)
        ):
            raise TypeError("position row and col must be integers")
        if not 0 <= self.row < GRID_SIZE or not 0 <= self.col < GRID_SIZE:
            raise ValueError("position is outside the 7x7 grid")

    def to_dict(self) -> dict[str, int]:
        return {"row": self.row, "col": self.col}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Position":
        if set(value) != {"row", "col"}:
            raise ValueError("position fields differ")
        return cls(row=value["row"], col=value["col"])


def border_walls() -> frozenset[Position]:
    walls: set[Position] = set()
    for index in range(GRID_SIZE):
        walls.update(
            {
                Position(0, index),
                Position(GRID_SIZE - 1, index),
                Position(index, 0),
                Position(index, GRID_SIZE - 1),
            }
        )
    return frozenset(walls)


@dataclass(frozen=True, slots=True)
class Layout:
    layout_id: str
    split: str
    walls: frozenset[Position]
    red_switch: Position
    blue_switch: Position
    red_door: Position
    blue_door: Position
    goal: Position
    neutral_agent: Position
    candidate_index: int

    def __post_init__(self) -> None:
        if not self.layout_id.startswith("lay_"):
            raise ValueError("layout_id must be opaque")
        if self.split not in {"selection", "confirmation"}:
            raise ValueError("invalid layout split")
        if isinstance(self.candidate_index, bool) or self.candidate_index < 0:
            raise ValueError("candidate_index must be non-negative")
        special = {
            self.red_switch,
            self.blue_switch,
            self.red_door,
            self.blue_door,
            self.goal,
            self.neutral_agent,
        }
        if len(special) != 6:
            raise ValueError("all layout special positions must be distinct")
        if special & set(self.walls):
            raise ValueError("walls overlap a special position")
        if not border_walls() <= self.walls:
            raise ValueError("the full border must be walls")

    def geometry_dict(self) -> dict[str, Any]:
        return {
            "grid_size": GRID_SIZE,
            "walls": [position.to_dict() for position in sorted(self.walls)],
            "switches": {
                "red": self.red_switch.to_dict(),
                "blue": self.blue_switch.to_dict(),
            },
            "doors": {
                "red": self.red_door.to_dict(),
                "blue": self.blue_door.to_dict(),
            },
            "goal": self.goal.to_dict(),
            "neutral_agent": self.neutral_agent.to_dict(),
        }

    @property
    def layout_sha256(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.geometry_dict())).hexdigest()

    def private_dict(self) -> dict[str, Any]:
        return {
            "layout_id": self.layout_id,
            "split": self.split,
            "candidate_index": self.candidate_index,
            "layout_sha256": self.layout_sha256,
            "geometry": self.geometry_dict(),
        }

    @classmethod
    def from_private_mapping(cls, value: Mapping[str, Any]) -> "Layout":
        geometry = value["geometry"]
        switches = geometry["switches"]
        doors = geometry["doors"]
        layout = cls(
            layout_id=value["layout_id"],
            split=value["split"],
            candidate_index=value["candidate_index"],
            walls=frozenset(
                Position.from_mapping(item) for item in geometry["walls"]
            ),
            red_switch=Position.from_mapping(switches["red"]),
            blue_switch=Position.from_mapping(switches["blue"]),
            red_door=Position.from_mapping(doors["red"]),
            blue_door=Position.from_mapping(doors["blue"]),
            goal=Position.from_mapping(geometry["goal"]),
            neutral_agent=Position.from_mapping(geometry["neutral_agent"]),
        )
        if layout.layout_sha256 != value["layout_sha256"]:
            raise ValueError("serialized layout hash differs")
        return layout


@dataclass(frozen=True, slots=True)
class Scene:
    scene_id: str
    split: str
    layout_id: str
    agent_on_switch: str
    red_door: str
    blue_door: str

    def __post_init__(self) -> None:
        if not self.scene_id.startswith("scn_"):
            raise ValueError("scene_id must be opaque")
        if self.split not in {"selection", "confirmation"}:
            raise ValueError("invalid scene split")
        if not self.layout_id.startswith("lay_"):
            raise ValueError("scene layout_id must be opaque")
        if self.agent_on_switch not in AGENT_STATES:
            raise ValueError("invalid agent state")
        if self.red_door not in DOOR_STATES or self.blue_door not in DOOR_STATES:
            raise ValueError("invalid door state")

    @property
    def state_key(self) -> str:
        return (
            f"agent={self.agent_on_switch};red={self.red_door};"
            f"blue={self.blue_door}"
        )

    @property
    def target(self) -> dict[str, str]:
        return {
            "agent_on_switch": self.agent_on_switch,
            "red_door": self.red_door,
            "blue_door": self.blue_door,
        }

    def agent_position(self, layout: Layout) -> Position:
        if layout.layout_id != self.layout_id:
            raise ValueError("scene and layout IDs differ")
        return {
            "red": layout.red_switch,
            "blue": layout.blue_switch,
            "none": layout.neutral_agent,
        }[self.agent_on_switch]


@dataclass(frozen=True, order=True, slots=True)
class Condition:
    condition_id: str
    resolution: int
    renderer: str
    prompt: str

    def __post_init__(self) -> None:
        expected = f"r{self.resolution}__{self.renderer}__{self.prompt}"
        if self.condition_id != expected:
            raise ValueError("condition_id differs from factor levels")
        if self.resolution not in {448, 896}:
            raise ValueError("invalid resolution")
        if self.renderer not in {"legacy", "salient"}:
            raise ValueError("invalid renderer")
        if self.prompt not in {"legacy", "operational"}:
            raise ValueError("invalid prompt")

    @property
    def image_profile_id(self) -> str:
        return f"r{self.resolution}__{self.renderer}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "resolution": self.resolution,
            "renderer": self.renderer,
            "prompt": self.prompt,
            "image_profile_id": self.image_profile_id,
        }


def all_joint_targets() -> tuple[dict[str, str], ...]:
    return tuple(
        {
            "agent_on_switch": agent,
            "red_door": red,
            "blue_door": blue,
        }
        for agent, red, blue in product(AGENT_STATES, DOOR_STATES, DOOR_STATES)
    )


def all_conditions() -> tuple[Condition, ...]:
    result = []
    for resolution, renderer, prompt in product(
        (448, 896),
        ("legacy", "salient"),
        ("legacy", "operational"),
    ):
        result.append(
            Condition(
                condition_id=f"r{resolution}__{renderer}__{prompt}",
                resolution=resolution,
                renderer=renderer,
                prompt=prompt,
            )
        )
    return tuple(sorted(result))


def condition_by_id(condition_id: str) -> Condition:
    matches = [item for item in all_conditions() if item.condition_id == condition_id]
    if len(matches) != 1:
        raise ValueError(f"unknown condition: {condition_id}")
    return matches[0]


def target_key(target: Mapping[str, Any]) -> str:
    if set(target) != set(FIELDS):
        raise ValueError("target fields differ")
    if target["agent_on_switch"] not in AGENT_STATES:
        raise ValueError("target agent value differs")
    if target["red_door"] not in DOOR_STATES:
        raise ValueError("target red door value differs")
    if target["blue_door"] not in DOOR_STATES:
        raise ValueError("target blue door value differs")
    return (
        f"{target['agent_on_switch']}|{target['red_door']}|"
        f"{target['blue_door']}"
    )
