from __future__ import annotations

from dataclasses import dataclass

from .model import Position, WorldSpec


SCENARIO_IDS: tuple[str, ...] = (
    "canonical",
    "mirror_horizontal",
    "mirror_vertical",
    "rotate_180",
)


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    spec: WorldSpec


def _boundary_walls(grid_size: int) -> set[Position]:
    return {
        (row, col)
        for row in range(grid_size)
        for col in range(grid_size)
        if row in {0, grid_size - 1} or col in {0, grid_size - 1}
    }


def _canonical_spec() -> WorldSpec:
    grid_size = 7
    walls = _boundary_walls(grid_size)
    walls.update({(3, 1), (3, 3), (3, 5)})
    spec = WorldSpec(
        grid_size=grid_size,
        walls=frozenset(walls),
        red_switch=(2, 2),
        blue_switch=(2, 4),
        red_door=(3, 2),
        blue_door=(3, 4),
        goal=(5, 3),
        agent_start=(1, 3),
    )
    spec.validate()
    return spec


def _transform_position(
    position: Position,
    grid_size: int,
    transform: str,
) -> Position:
    row, col = position
    last = grid_size - 1
    if transform == "canonical":
        return position
    if transform == "mirror_horizontal":
        return row, last - col
    if transform == "mirror_vertical":
        return last - row, col
    if transform == "rotate_180":
        return last - row, last - col
    raise KeyError(f"unknown transform: {transform}")


def _transform_spec(spec: WorldSpec, transform: str) -> WorldSpec:
    convert = lambda position: _transform_position(  # noqa: E731
        position, spec.grid_size, transform
    )
    transformed = WorldSpec(
        grid_size=spec.grid_size,
        walls=frozenset(convert(position) for position in spec.walls),
        red_switch=convert(spec.red_switch),
        blue_switch=convert(spec.blue_switch),
        red_door=convert(spec.red_door),
        blue_door=convert(spec.blue_door),
        goal=convert(spec.goal),
        agent_start=convert(spec.agent_start),
    )
    transformed.validate()
    return transformed


def make_scenarios() -> dict[str, Scenario]:
    base = _canonical_spec()
    scenarios = {
        scenario_id: Scenario(
            scenario_id=scenario_id,
            spec=_transform_spec(base, scenario_id),
        )
        for scenario_id in SCENARIO_IDS
    }
    if len({scenario.spec for scenario in scenarios.values()}) != len(scenarios):
        raise RuntimeError("scenario transforms produced duplicate layouts")
    return scenarios

