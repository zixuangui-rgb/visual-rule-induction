from __future__ import annotations

import hashlib
import io
import json
import random
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

GRID_SIZE = 7


class Action(IntEnum):
    MOVE_UP = 0
    MOVE_DOWN = 1
    MOVE_LEFT = 2
    MOVE_RIGHT = 3
    INTERACT = 4


ACTIONS = tuple(Action)
ACTION_NAMES = tuple(action.name for action in ACTIONS)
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
        if isinstance(self.row, bool) or isinstance(self.col, bool):
            raise TypeError("coordinates must be integers")
        if not isinstance(self.row, int) or not isinstance(self.col, int):
            raise TypeError("coordinates must be integers")
        if not (0 <= self.row < GRID_SIZE and 0 <= self.col < GRID_SIZE):
            raise ValueError("position lies outside the grid")


@dataclass(frozen=True, slots=True)
class Layout:
    walls: frozenset[Position]
    start: Position
    button: Position
    door: Position
    goal: Position

    def __post_init__(self) -> None:
        objects = (self.start, self.button, self.door, self.goal)
        if len(set(objects)) != len(objects):
            raise ValueError("start, button, door, and goal must be distinct")
        if self.walls & set(objects):
            raise ValueError("a task object overlaps a wall")


@dataclass(frozen=True, slots=True)
class State:
    agent: Position
    door_open: bool = False


@dataclass(frozen=True, slots=True)
class Observation:
    png: bytes
    status: str
    available_actions: tuple[str, ...] = ACTION_NAMES


def initial_state(layout: Layout) -> State:
    return State(layout.start, False)


def is_terminal(layout: Layout, state: State) -> bool:
    return state.agent == layout.goal


def step(layout: Layout, state: State, action: Action | int | str) -> State:
    action = Action[action] if isinstance(action, str) else Action(action)
    if is_terminal(layout, state):
        return state
    if action is Action.INTERACT:
        if state.agent == layout.button and not state.door_open:
            return State(state.agent, True)
        return state
    row_delta, col_delta = ACTION_DELTA[action]
    row = state.agent.row + row_delta
    col = state.agent.col + col_delta
    if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
        return state
    target = Position(row, col)
    if target in layout.walls or (target == layout.door and not state.door_open):
        return state
    return State(target, state.door_open)


def _border_walls() -> frozenset[Position]:
    return frozenset(
        Position(row, col)
        for row in range(GRID_SIZE)
        for col in range(GRID_SIZE)
        if row in {0, GRID_SIZE - 1} or col in {0, GRID_SIZE - 1}
    )


def reachable_cells(layout: Layout, *, door_open: bool) -> frozenset[Position]:
    blocked = set(layout.walls)
    if not door_open:
        blocked.add(layout.door)
    seen = {layout.start}
    queue = deque((layout.start,))
    while queue:
        current = queue.popleft()
        for delta in ACTION_DELTA.values():
            row, col = current.row + delta[0], current.col + delta[1]
            if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
                continue
            candidate = Position(row, col)
            if candidate in blocked or candidate in seen:
                continue
            seen.add(candidate)
            queue.append(candidate)
    return frozenset(seen)


def reachable_graph(layout: Layout) -> dict[State, dict[Action, State]]:
    start = initial_state(layout)
    graph: dict[State, dict[Action, State]] = {}
    seen = {start}
    queue = deque((start,))
    while queue:
        state = queue.popleft()
        graph[state] = {}
        for action in ACTIONS:
            successor = step(layout, state, action)
            graph[state][action] = successor
            if successor not in seen:
                seen.add(successor)
                queue.append(successor)
    return graph


def distance_to_goal(
    layout: Layout,
    graph: dict[State, dict[Action, State]] | None = None,
) -> dict[State, int]:
    graph = reachable_graph(layout) if graph is None else graph
    reverse: dict[State, set[State]] = defaultdict(set)
    for state, branches in graph.items():
        for successor in branches.values():
            reverse[successor].add(state)
    terminal = [state for state in graph if is_terminal(layout, state)]
    distances = {state: 0 for state in terminal}
    queue = deque(terminal)
    while queue:
        state = queue.popleft()
        for predecessor in reverse[state]:
            if predecessor not in distances:
                distances[predecessor] = distances[state] + 1
                queue.append(predecessor)
    return distances


def shortest_plan(layout: Layout, start: State | None = None) -> tuple[Action, ...]:
    state = initial_state(layout) if start is None else start
    graph = reachable_graph(layout)
    distances = distance_to_goal(layout, graph)
    if state not in distances:
        raise ValueError("state cannot reach the goal")
    plan: list[Action] = []
    while distances[state] > 0:
        for action in ACTIONS:
            successor = graph[state][action]
            if distances.get(successor) == distances[state] - 1:
                plan.append(action)
                state = successor
                break
        else:  # pragma: no cover - guarded by the distance construction
            raise RuntimeError("distance map has no descending edge")
    return tuple(plan)


def audit_layout(layout: Layout, *, minimum_actions: int, maximum_actions: int) -> int:
    if not _border_walls() <= layout.walls:
        raise ValueError("the complete outer border must be walls")
    closed = reachable_cells(layout, door_open=False)
    opened = reachable_cells(layout, door_open=True)
    if layout.button not in closed:
        raise ValueError("the button is unreachable while the door is closed")
    if layout.goal in closed:
        raise ValueError("the goal is reachable without opening the door")
    if layout.goal not in opened:
        raise ValueError("the goal is unreachable after opening the door")
    graph = reachable_graph(layout)
    distances = distance_to_goal(layout, graph)
    if set(graph) != set(distances):
        raise ValueError("some reachable state cannot complete the task")
    oracle_actions = distances[initial_state(layout)]
    if not minimum_actions <= oracle_actions <= maximum_actions:
        raise ValueError("oracle path length lies outside the configured range")
    plan = shortest_plan(layout)
    state = initial_state(layout)
    interactions = 0
    crossed_door = False
    for action in plan:
        if action is Action.INTERACT:
            if state.agent != layout.button:
                raise ValueError("oracle interacts away from the button")
            interactions += 1
        state = step(layout, state, action)
        crossed_door |= state.agent == layout.door
    if interactions != 1 or not crossed_door or not is_terminal(layout, state):
        raise ValueError("oracle does not press once, cross the door, and finish")
    opened_state = State(layout.button, True)
    if step(layout, opened_state, Action.INTERACT) != opened_state:
        raise ValueError("the button toggles instead of opening permanently")
    return oracle_actions


def layout_to_dict(layout: Layout) -> dict[str, Any]:
    def pair(position: Position) -> list[int]:
        return [position.row, position.col]

    return {
        "walls": [pair(position) for position in sorted(layout.walls)],
        "start": pair(layout.start),
        "button": pair(layout.button),
        "door": pair(layout.door),
        "goal": pair(layout.goal),
    }


def layout_from_dict(value: dict[str, Any]) -> Layout:
    def position(pair: Iterable[int]) -> Position:
        row, col = pair
        return Position(int(row), int(col))

    return Layout(
        walls=frozenset(position(pair) for pair in value["walls"]),
        start=position(value["start"]),
        button=position(value["button"]),
        door=position(value["door"]),
        goal=position(value["goal"]),
    )


def _transform(position: Position, transform_id: int) -> Position:
    row, col = position.row, position.col
    if transform_id >= 4:
        col = GRID_SIZE - 1 - col
        transform_id -= 4
    for _ in range(transform_id):
        row, col = col, GRID_SIZE - 1 - row
    return Position(row, col)


def layout_orbit_key(layout: Layout) -> str:
    candidates: list[str] = []
    for transform_id in range(8):
        transformed = Layout(
            walls=frozenset(_transform(item, transform_id) for item in layout.walls),
            start=_transform(layout.start, transform_id),
            button=_transform(layout.button, transform_id),
            door=_transform(layout.door, transform_id),
            goal=_transform(layout.goal, transform_id),
        )
        payload = layout_to_dict(transformed)
        # Split isolation is defined by board geometry and object placement.
        # A different start position must not move the same board to another split.
        payload.pop("start")
        candidates.append(
            json.dumps(payload, sort_keys=True, separators=(",", ":"))
        )
    canonical = min(candidates).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def layout_id(layout: Layout) -> str:
    payload = json.dumps(layout_to_dict(layout), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def sample_layout(
    rng: random.Random,
    *,
    minimum_actions: int,
    maximum_actions: int,
    maximum_extra_walls: int,
) -> Layout:
    interior = [
        Position(row, col)
        for row in range(1, GRID_SIZE - 1)
        for col in range(1, GRID_SIZE - 1)
    ]
    for _ in range(20_000):
        horizontal = bool(rng.randrange(2))
        barrier_index = rng.choice((2, 3, 4))
        door_offset = rng.randrange(1, GRID_SIZE - 1)
        door = (
            Position(barrier_index, door_offset)
            if horizontal
            else Position(door_offset, barrier_index)
        )
        barrier = {
            Position(barrier_index, offset)
            if horizontal
            else Position(offset, barrier_index)
            for offset in range(1, GRID_SIZE - 1)
        }
        barrier.remove(door)
        first_side = [
            position
            for position in interior
            if (position.row < barrier_index if horizontal else position.col < barrier_index)
        ]
        second_side = [
            position
            for position in interior
            if (position.row > barrier_index if horizontal else position.col > barrier_index)
        ]
        if rng.randrange(2):
            first_side, second_side = second_side, first_side
        start, button = rng.sample(first_side, 2)
        goal = rng.choice(second_side)
        objects = {start, button, door, goal}
        candidates = [
            position
            for position in interior
            if position not in objects and position not in barrier
        ]
        extra_count = rng.randrange(maximum_extra_walls + 1)
        extra_walls = set(rng.sample(candidates, extra_count))
        layout = Layout(
            walls=_border_walls() | frozenset(barrier | extra_walls),
            start=start,
            button=button,
            door=door,
            goal=goal,
        )
        try:
            audit_layout(
                layout,
                minimum_actions=minimum_actions,
                maximum_actions=maximum_actions,
            )
        except ValueError:
            continue
        return layout
    raise RuntimeError("could not sample a valid layout")


def transition_kind(state: State, action: Action, successor: State) -> str:
    if action is Action.INTERACT:
        return "interact_open" if successor.door_open != state.door_open else "interact_noop"
    return "move_success" if successor.agent != state.agent else "move_blocked"


def render_png(layout: Layout, state: State, *, resolution: int = 448) -> bytes:
    """Render the model-facing RGB observation without text or symbolic overlays."""

    from PIL import Image, ImageDraw

    if resolution % GRID_SIZE:
        raise ValueError("resolution must be divisible by seven")
    floor = (246, 246, 240)
    wall = (55, 60, 70)
    grid = (188, 190, 194)
    green = (72, 190, 92)
    red = (220, 55, 62)
    yellow = (246, 196, 55)
    dark = (25, 25, 28)
    image = Image.new("RGB", (resolution, resolution), (235, 236, 232))
    draw = ImageDraw.Draw(image)
    cell = resolution // GRID_SIZE

    def box(position: Position, inset: int = 0) -> tuple[int, int, int, int]:
        x0, y0 = position.col * cell + inset, position.row * cell + inset
        return x0, y0, (position.col + 1) * cell - 1 - inset, (position.row + 1) * cell - 1 - inset

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            position = Position(row, col)
            draw.rectangle(box(position), fill=wall if position in layout.walls else floor)
    draw.rectangle(box(layout.goal, max(4, cell // 5)), fill=green)
    bx0, by0, bx1, by1 = box(layout.button, max(3, cell // 8))
    draw.ellipse((bx0, by0, bx1, by1), fill=dark)
    draw.ellipse((bx0 + 3, by0 + 3, bx1 - 3, by1 - 3), fill=red)
    if state.door_open:
        draw.rectangle(
            box(layout.door, max(2, cell // 20)),
            fill=floor,
            outline=red,
            width=max(3, cell // 8),
        )
    else:
        draw.rectangle(
            box(layout.door, max(2, cell // 20)),
            fill=red,
            outline=dark,
            width=max(1, cell // 32),
        )
    cx = state.agent.col * cell + cell // 2
    cy = state.agent.row * cell + cell // 2
    radius = max(5, cell // 4)
    diamond = ((cx, cy - radius), (cx + radius, cy), (cx, cy + radius), (cx - radius, cy))
    draw.polygon(diamond, fill=yellow, outline=dark)
    line_width = max(1, resolution // 224)
    for index in range(GRID_SIZE + 1):
        coordinate = min(index * cell, resolution - 1)
        draw.line((coordinate, 0, coordinate, resolution - 1), fill=grid, width=line_width)
        draw.line((0, coordinate, resolution - 1, coordinate), fill=grid, width=line_width)
    payload = io.BytesIO()
    image.save(payload, format="PNG", optimize=False, compress_level=9)
    return payload.getvalue()


def frame_id(layout: Layout, state: State, *, resolution: int) -> tuple[str, bytes]:
    png = render_png(layout, state, resolution=resolution)
    return hashlib.sha256(png).hexdigest(), png


class OneButtonGame:
    def __init__(self, layout: Layout, *, resolution: int = 448) -> None:
        self.layout = layout
        self.resolution = resolution
        self.state = initial_state(layout)

    def reset(self) -> Observation:
        self.state = initial_state(self.layout)
        return self.observe()

    def act(self, action: Action | int | str) -> Observation:
        self.state = step(self.layout, self.state, action)
        return self.observe()

    def observe(self) -> Observation:
        return Observation(
            png=render_png(self.layout, self.state, resolution=self.resolution),
            status="WIN" if is_terminal(self.layout, self.state) else "CONTINUE",
        )
