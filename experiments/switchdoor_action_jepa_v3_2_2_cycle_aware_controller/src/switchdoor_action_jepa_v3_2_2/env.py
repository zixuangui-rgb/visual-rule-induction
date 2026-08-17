from __future__ import annotations

import hashlib
import io
import json
import random
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any

GRID_SIZE = 7


class Action(IntEnum):
    MOVE_UP = 0
    MOVE_DOWN = 1
    MOVE_LEFT = 2
    MOVE_RIGHT = 3
    INTERACT = 4


class TargetColor(str, Enum):
    GREEN = "green"
    BLUE = "blue"


ACTIONS = tuple(Action)
ACTION_NAMES = tuple(action.name for action in ACTIONS)
TARGET_COLORS = tuple(TargetColor)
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
        if (
            isinstance(self.row, bool)
            or isinstance(self.col, bool)
            or not isinstance(self.row, int)
            or not isinstance(self.col, int)
        ):
            raise TypeError("coordinates must be integers")
        if not (0 <= self.row < GRID_SIZE and 0 <= self.col < GRID_SIZE):
            raise ValueError("position lies outside the grid")


@dataclass(frozen=True, slots=True)
class Layout:
    walls: frozenset[Position]
    start: Position
    button: Position
    door: Position
    green_goal: Position
    blue_goal: Position

    def __post_init__(self) -> None:
        objects = (self.start, self.button, self.door, self.green_goal, self.blue_goal)
        if len(set(objects)) != len(objects):
            raise ValueError("task objects must occupy distinct cells")
        if self.walls & set(objects):
            raise ValueError("task object overlaps a wall")


@dataclass(frozen=True, order=True, slots=True)
class State:
    agent: Position
    door_open: bool = False
    terminated: bool = False


def normalize_target(value: TargetColor | str) -> TargetColor:
    return value if isinstance(value, TargetColor) else TargetColor(value)


def opposite_target(value: TargetColor | str) -> TargetColor:
    return TargetColor.BLUE if normalize_target(value) is TargetColor.GREEN else TargetColor.GREEN


def goal_position(layout: Layout, target: TargetColor | str) -> Position:
    return layout.green_goal if normalize_target(target) is TargetColor.GREEN else layout.blue_goal


def initial_state(layout: Layout) -> State:
    return State(layout.start)


def step(
    layout: Layout,
    state: State,
    action: Action | int | str,
    target: TargetColor | str | None,
) -> State:
    action = Action[action] if isinstance(action, str) else Action(action)
    if state.terminated:
        return state
    if action is Action.INTERACT:
        return State(state.agent, True) if state.agent == layout.button else state
    dr, dc = ACTION_DELTA[action]
    row, col = state.agent.row + dr, state.agent.col + dc
    if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
        return state
    destination = Position(row, col)
    if destination in layout.walls or (destination == layout.door and not state.door_open):
        return state
    won = target is not None and destination == goal_position(layout, target)
    return State(destination, state.door_open, bool(won))


def reachable_graph(
    layout: Layout,
    target: TargetColor | str | None,
) -> dict[State, dict[Action, State]]:
    start = initial_state(layout)
    graph: dict[State, dict[Action, State]] = {}
    seen, queue = {start}, deque((start,))
    while queue:
        state = queue.popleft()
        graph[state] = {}
        for action in ACTIONS:
            successor = step(layout, state, action, target)
            graph[state][action] = successor
            if successor not in seen:
                seen.add(successor)
                queue.append(successor)
    return graph


def _shortest_plan(
    layout: Layout,
    target: TargetColor | str | None,
    start: State,
    predicate: Any,
    blocked: Any | None = None,
) -> tuple[Action, ...]:
    if predicate(start):
        return ()
    queue: deque[State] = deque((start,))
    parent: dict[State, tuple[State, Action] | None] = {start: None}
    destination: State | None = None
    while queue and destination is None:
        state = queue.popleft()
        for action in ACTIONS:
            successor = step(layout, state, action, target)
            if blocked is not None and blocked(successor):
                continue
            if successor in parent:
                continue
            parent[successor] = (state, action)
            if predicate(successor):
                destination = successor
                break
            queue.append(successor)
    if destination is None:
        raise ValueError("requested waypoint is unreachable")
    plan: list[Action] = []
    state = destination
    while parent[state] is not None:
        previous, action = parent[state]
        plan.append(action)
        state = previous
    return tuple(reversed(plan))


def shortest_plan(
    layout: Layout,
    target: TargetColor | str,
    start: State | None = None,
) -> tuple[Action, ...]:
    return _shortest_plan(
        layout,
        normalize_target(target),
        initial_state(layout) if start is None else start,
        lambda state: state.terminated,
    )


def plan_via_first_goal(
    layout: Layout,
    target: TargetColor | str,
    first_choice: TargetColor | str,
) -> tuple[Action, ...]:
    target = normalize_target(target)
    first_choice = normalize_target(first_choice)
    state = initial_state(layout)
    first_goal = goal_position(layout, first_choice)
    other_goal = goal_position(layout, opposite_target(first_choice))
    reaches_first = (
        (lambda candidate: candidate.terminated and candidate.agent == first_goal)
        if first_choice is target
        else (lambda candidate: not candidate.terminated and candidate.agent == first_goal)
    )
    prefix = _shortest_plan(
        layout,
        target,
        state,
        reaches_first,
        lambda candidate: candidate.agent == other_goal,
    )
    if first_choice is target:
        return prefix
    for action in prefix:
        state = step(layout, state, action, target)
    return prefix + shortest_plan(layout, target, state)


def distance_to_win(
    layout: Layout,
    target: TargetColor | str,
    graph: dict[State, dict[Action, State]] | None = None,
) -> dict[State, int]:
    graph = reachable_graph(layout, target) if graph is None else graph
    reverse: dict[State, set[State]] = {state: set() for state in graph}
    for state, branches in graph.items():
        for successor in branches.values():
            reverse.setdefault(successor, set()).add(state)
    terminal = [state for state in graph if state.terminated]
    distances, queue = {state: 0 for state in terminal}, deque(terminal)
    while queue:
        state = queue.popleft()
        for previous in reverse[state]:
            if previous not in distances:
                distances[previous] = distances[state] + 1
                queue.append(previous)
    return distances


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
    seen, queue = {layout.start}, deque((layout.start,))
    while queue:
        current = queue.popleft()
        for dr, dc in ACTION_DELTA.values():
            row, col = current.row + dr, current.col + dc
            if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
                continue
            candidate = Position(row, col)
            if candidate in blocked or candidate in seen:
                continue
            seen.add(candidate)
            queue.append(candidate)
    return frozenset(seen)


def audit_layout(layout: Layout, *, minimum_actions: int, maximum_actions: int) -> dict[str, int]:
    if not _border_walls() <= layout.walls:
        raise ValueError("outer border is incomplete")
    closed = reachable_cells(layout, door_open=False)
    opened = reachable_cells(layout, door_open=True)
    if layout.button not in closed:
        raise ValueError("button is unreachable before opening")
    if any(goal in closed or goal not in opened for goal in (layout.green_goal, layout.blue_goal)):
        raise ValueError("goals must be separated by the door")
    lengths: dict[str, int] = {}
    for target in TARGET_COLORS:
        graph = reachable_graph(layout, target)
        distances = distance_to_win(layout, target, graph)
        if set(graph) != set(distances):
            raise ValueError("some reachable state cannot win")
        start = initial_state(layout)
        if start not in distances:
            raise ValueError("target is unreachable")
        length = distances[start]
        if not minimum_actions <= length <= maximum_actions:
            raise ValueError("oracle plan length outside registered range")
        state, interactions, crossed = start, 0, False
        for action in shortest_plan(layout, target):
            interactions += int(action is Action.INTERACT and state.agent == layout.button)
            state = step(layout, state, action, target)
            crossed |= state.agent == layout.door
        if interactions != 1 or not crossed or not state.terminated:
            raise ValueError("oracle must press once, cross the door, and terminate")
        wrong, state, saw_wrong = opposite_target(target), initial_state(layout), False
        for action in plan_via_first_goal(layout, target, wrong):
            state = step(layout, state, action, target)
            if state.agent == goal_position(layout, wrong):
                saw_wrong = True
                if state.terminated:
                    raise ValueError("wrong target terminates")
        if not saw_wrong or not state.terminated:
            raise ValueError("wrong-target visit cannot recover")
        lengths[target.value] = length
    opened_button = State(layout.button, True)
    if step(layout, opened_button, Action.INTERACT, TargetColor.GREEN) != opened_button:
        raise ValueError("button must not toggle the door")
    return lengths


def sample_layout(
    rng: random.Random,
    *,
    minimum_actions: int,
    maximum_actions: int,
    maximum_extra_walls: int,
) -> Layout:
    interior = [
        Position(row, col) for row in range(1, GRID_SIZE - 1) for col in range(1, GRID_SIZE - 1)
    ]
    for _ in range(20_000):
        horizontal = bool(rng.randrange(2))
        barrier_index = rng.choice((2, 3, 4))
        door_offset = rng.randrange(1, 6)
        door = (
            Position(barrier_index, door_offset)
            if horizontal
            else Position(door_offset, barrier_index)
        )
        barrier = {
            Position(barrier_index, offset) if horizontal else Position(offset, barrier_index)
            for offset in range(1, 6)
        }
        barrier.remove(door)
        first = [
            position
            for position in interior
            if (position.row < barrier_index if horizontal else position.col < barrier_index)
        ]
        second = [
            position
            for position in interior
            if (position.row > barrier_index if horizontal else position.col > barrier_index)
        ]
        if rng.randrange(2):
            first, second = second, first
        if len(first) < 2 or len(second) < 2:
            continue
        start, button = rng.sample(first, 2)
        green_goal, blue_goal = rng.sample(second, 2)
        objects = {start, button, door, green_goal, blue_goal}
        candidates = [
            position for position in interior if position not in objects and position not in barrier
        ]
        extras = set(rng.sample(candidates, rng.randrange(maximum_extra_walls + 1)))
        layout = Layout(
            _border_walls() | frozenset(barrier | extras),
            start,
            button,
            door,
            green_goal,
            blue_goal,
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
    raise RuntimeError("could not sample a valid SwitchDoor layout")


def layout_to_dict(layout: Layout) -> dict[str, Any]:
    pair = lambda position: [position.row, position.col]
    return {
        "walls": [pair(position) for position in sorted(layout.walls)],
        "start": pair(layout.start),
        "button": pair(layout.button),
        "door": pair(layout.door),
        "green_goal": pair(layout.green_goal),
        "blue_goal": pair(layout.blue_goal),
    }


def layout_from_dict(value: Mapping[str, Any]) -> Layout:
    def position(pair: Iterable[int]) -> Position:
        row, col = pair
        return Position(int(row), int(col))

    return Layout(
        frozenset(position(pair) for pair in value["walls"]),
        position(value["start"]),
        position(value["button"]),
        position(value["door"]),
        position(value["green_goal"]),
        position(value["blue_goal"]),
    )


def _transform(position: Position, transform_id: int) -> Position:
    row, col = position.row, position.col
    if transform_id >= 4:
        col, transform_id = GRID_SIZE - 1 - col, transform_id - 4
    for _ in range(transform_id):
        row, col = col, GRID_SIZE - 1 - row
    return Position(row, col)


def layout_orbit_key(layout: Layout) -> str:
    candidates: list[str] = []
    for transform_id in range(8):
        transformed = Layout(
            frozenset(_transform(item, transform_id) for item in layout.walls),
            _transform(layout.start, transform_id),
            _transform(layout.button, transform_id),
            _transform(layout.door, transform_id),
            _transform(layout.green_goal, transform_id),
            _transform(layout.blue_goal, transform_id),
        )
        payload = layout_to_dict(transformed)
        payload.pop("start")
        candidates.append(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return hashlib.sha256(min(candidates).encode()).hexdigest()


def layout_id(layout: Layout) -> str:
    payload = json.dumps(layout_to_dict(layout), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def render_png(layout: Layout, state: State, *, resolution: int = 448) -> bytes:
    from PIL import Image, ImageDraw

    if resolution <= 0 or resolution % GRID_SIZE:
        raise ValueError("resolution must be a positive multiple of seven")
    floor, wall, grid = (246, 246, 240), (55, 60, 70), (188, 190, 194)
    green, blue, red = (72, 190, 92), (55, 118, 220), (220, 55, 62)
    pressed, yellow, dark = (120, 38, 43), (246, 196, 55), (25, 25, 28)
    image = Image.new("RGB", (resolution, resolution), (235, 236, 232))
    draw, cell = ImageDraw.Draw(image), resolution // GRID_SIZE

    def box(position: Position, inset: int = 0) -> tuple[int, int, int, int]:
        return (
            position.col * cell + inset,
            position.row * cell + inset,
            (position.col + 1) * cell - 1 - inset,
            (position.row + 1) * cell - 1 - inset,
        )

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            position = Position(row, col)
            draw.rectangle(box(position), fill=wall if position in layout.walls else floor)
    draw.rectangle(box(layout.green_goal, max(4, cell // 5)), fill=green)
    draw.rectangle(box(layout.blue_goal, max(4, cell // 5)), fill=blue)
    bx0, by0, bx1, by1 = box(layout.button, max(3, cell // 8))
    draw.ellipse((bx0, by0, bx1, by1), fill=dark)
    inset = max(1, cell // 5) if state.door_open else max(1, cell // 8)
    draw.ellipse(
        (bx0 + inset, by0 + inset, bx1 - inset, by1 - inset),
        fill=pressed if state.door_open else red,
    )
    draw.rectangle(
        box(layout.door, max(2, cell // 20)),
        fill=floor if state.door_open else red,
        outline=red if state.door_open else dark,
        width=max(3, cell // 8) if state.door_open else max(1, cell // 32),
    )
    cx = state.agent.col * cell + cell // 2
    cy = state.agent.row * cell + cell // 2
    radius = max(5, cell // 4)
    draw.polygon(
        ((cx, cy - radius), (cx + radius, cy), (cx, cy + radius), (cx - radius, cy)),
        fill=yellow,
        outline=dark,
    )
    for index in range(GRID_SIZE + 1):
        coordinate = min(index * cell, resolution - 1)
        width = max(1, resolution // 224)
        draw.line((coordinate, 0, coordinate, resolution - 1), fill=grid, width=width)
        draw.line((0, coordinate, resolution - 1, coordinate), fill=grid, width=width)
    payload = io.BytesIO()
    image.save(payload, format="PNG", optimize=False, compress_level=9)
    return payload.getvalue()


def frame_id(layout: Layout, state: State, *, resolution: int) -> tuple[str, bytes]:
    png = render_png(layout, state, resolution=resolution)
    return hashlib.sha256(png).hexdigest(), png
