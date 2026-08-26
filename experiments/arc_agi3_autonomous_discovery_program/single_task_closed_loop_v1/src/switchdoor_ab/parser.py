"""Deterministic parser for the registered public RGB renderer.

The parser consumes pixels only.  It never receives a symbolic map, hidden
mapping, transform ID, root ID, oracle action, or a future frame.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import WorldSpec, WorldState, validate_state

from .contracts import ContractError

RGB = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class ParsedLayout:
    spec: WorldSpec
    resolution: int
    closed_red_pixels: int
    closed_blue_pixels: int


@dataclass(frozen=True, slots=True)
class ParsedFrame:
    layout: ParsedLayout
    state: WorldState


class PublicRGBParser:
    """Exact-color parser tied to the environment's public render contract."""

    def __init__(self, palette: Mapping[str, list[int] | tuple[int, int, int]]) -> None:
        required = {"floor", "wall", "grid_line", "red", "blue", "goal", "agent"}
        if not required <= set(palette):
            raise ContractError("render palette is incomplete")
        self.palette: dict[str, RGB] = {
            name: tuple(int(channel) for channel in value)  # type: ignore[arg-type]
            for name, value in palette.items()
        }
        if any(len(value) != 3 for value in self.palette.values()):
            raise ContractError("palette colors must be RGB triplets")

    @classmethod
    def registered(cls) -> PublicRGBParser:
        config = load_environment_config()
        return cls(config["render"]["palette"])

    @staticmethod
    def _resolution(rgb: bytes) -> int:
        pixels, remainder = divmod(len(rgb), 3)
        resolution = math.isqrt(pixels)
        if remainder or resolution * resolution != pixels or resolution < 128:
            raise ContractError("rgb_frame must be a square RGB byte array")
        return resolution

    @staticmethod
    def _pixel(rgb: bytes, resolution: int, row: int, col: int) -> RGB:
        offset = (row * resolution + col) * 3
        return rgb[offset], rgb[offset + 1], rgb[offset + 2]

    def _infer_grid_size(self, rgb: bytes, resolution: int) -> int:
        line = self.palette["grid_line"]
        scores: dict[int, float] = {}
        for size in (7, 11):
            coordinates = {
                min(index * resolution // size, resolution - 1) for index in range(size + 1)
            }
            hits = 0
            total = 0
            for coordinate in coordinates:
                for other in range(resolution):
                    hits += self._pixel(rgb, resolution, coordinate, other) == line
                    hits += self._pixel(rgb, resolution, other, coordinate) == line
                    total += 2
            scores[size] = hits / total
        size, score = max(scores.items(), key=lambda item: item[1])
        if score < 0.98 or sum(value == score for value in scores.values()) != 1:
            raise ContractError(f"cannot infer a unique registered grid size: {scores}")
        return size

    def _cell_counts(
        self,
        rgb: bytes,
        resolution: int,
        size: int,
        position: tuple[int, int],
    ) -> Counter[RGB]:
        row, col = position
        row0 = row * resolution // size + 1
        row1 = (row + 1) * resolution // size - 1
        col0 = col * resolution // size + 1
        col1 = (col + 1) * resolution // size - 1
        counts: Counter[RGB] = Counter()
        for y in range(row0, max(row0, row1)):
            for x in range(col0, max(col0, col1)):
                counts[self._pixel(rgb, resolution, y, x)] += 1
        return counts

    def parse_initial(self, rgb: bytes) -> ParsedFrame:
        resolution = self._resolution(rgb)
        size = self._infer_grid_size(rgb, resolution)
        cells = {
            (row, col): self._cell_counts(rgb, resolution, size, (row, col))
            for row in range(size)
            for col in range(size)
        }
        wall_color = self.palette["wall"]
        walls = {
            position
            for position, counts in cells.items()
            if counts[wall_color] > sum(counts.values()) * 0.6
        }

        def cells_with(name: str) -> list[tuple[tuple[int, int], int]]:
            color = self.palette[name]
            return sorted(
                [
                    (position, counts[color])
                    for position, counts in cells.items()
                    if counts[color] >= 16
                ],
                key=lambda item: item[1],
            )

        agents = cells_with("agent")
        goals = cells_with("goal")
        if len(agents) != 1 or len(goals) != 1:
            raise ContractError("initial frame must visibly contain one agent and one goal")

        colored: dict[str, list[tuple[tuple[int, int], int]]] = {
            "red": cells_with("red"),
            "blue": cells_with("blue"),
        }
        for color, values in colored.items():
            if len(values) != 2:
                raise ContractError(f"initial frame must contain one {color} switch and door")
            if values[1][1] < values[0][1] * 1.5:
                raise ContractError(f"cannot distinguish {color} switch from closed door")

        spec = WorldSpec(
            grid_size=size,
            walls=frozenset(walls),
            red_switch=colored["red"][0][0],
            blue_switch=colored["blue"][0][0],
            red_door=colored["red"][1][0],
            blue_door=colored["blue"][1][0],
            goal=goals[0][0],
            agent_start=agents[0][0],
        )
        spec.validate()
        layout = ParsedLayout(
            spec=spec,
            resolution=resolution,
            closed_red_pixels=colored["red"][1][1],
            closed_blue_pixels=colored["blue"][1][1],
        )
        return self.parse(rgb, layout)

    def parse(self, rgb: bytes, layout: ParsedLayout) -> ParsedFrame:
        resolution = self._resolution(rgb)
        if resolution != layout.resolution:
            raise ContractError("frame resolution changed within a level")
        inferred = self._infer_grid_size(rgb, resolution)
        if inferred != layout.spec.grid_size:
            raise ContractError("grid size changed within a level")
        size = layout.spec.grid_size
        cells = {
            position: self._cell_counts(rgb, resolution, size, position)
            for position in {
                layout.spec.red_door,
                layout.spec.blue_door,
                *[(row, col) for row in range(size) for col in range(size)],
            }
        }
        agent_color = self.palette["agent"]
        agents = [position for position, counts in cells.items() if counts[agent_color] >= 16]
        if len(agents) != 1:
            raise ContractError("frame must visibly contain exactly one agent")
        red_pixels = cells[layout.spec.red_door][self.palette["red"]]
        blue_pixels = cells[layout.spec.blue_door][self.palette["blue"]]
        state = WorldState(
            agent=agents[0],
            red_door_open=red_pixels < layout.closed_red_pixels * 0.6,
            blue_door_open=blue_pixels < layout.closed_blue_pixels * 0.6,
            terminated=agents[0] == layout.spec.goal,
        )
        validate_state(layout.spec, state)
        return ParsedFrame(layout=layout, state=state)
