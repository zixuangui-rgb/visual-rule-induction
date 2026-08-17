from __future__ import annotations

import hashlib
import io
import json
import random
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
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


class ProbeCostType(str, Enum):
    GREEN_CHEAPER = "green_cheaper"
    BLUE_CHEAPER = "blue_cheaper"
    SYMMETRIC = "symmetric"


class Topology(str, Enum):
    STRAIGHT_H = "straight_h"
    STRAIGHT_V = "straight_v"
    ZIGZAG_H = "zigzag_h"
    ZIGZAG_V = "zigzag_v"


class ButtonPosition(str, Enum):
    NEAR_START = "near_start"
    OFF_AXIS = "off_axis"
    NEAR_DOOR = "near_door"


ACTIONS = tuple(Action)
ACTION_NAMES = tuple(action.name for action in ACTIONS)
TARGET_COLORS = tuple(TargetColor)
INTENT_INDEX = {TargetColor.GREEN: 0, TargetColor.BLUE: 1}
INDEX_INTENT = {value: key for key, value in INTENT_INDEX.items()}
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
            raise ValueError("position lies outside the 7x7 grid")


@dataclass(frozen=True, slots=True)
class Layout:
    walls: frozenset[Position]
    start: Position
    button: Position
    door: Position
    green_goal: Position
    blue_goal: Position
    topology: str
    button_position: str
    context_motif: str

    def __post_init__(self) -> None:
        objects = (self.start, self.button, self.door, self.green_goal, self.blue_goal)
        if len(set(objects)) != len(objects):
            raise ValueError("task objects must occupy distinct cells")
        if self.walls & set(objects):
            raise ValueError("task object overlaps a wall")
        Topology(self.topology)
        ButtonPosition(self.button_position)
        if self.context_motif not in {"double_bar", "single_dot", "hollow_ring"}:
            raise ValueError("unknown public context motif")


@dataclass(frozen=True, order=True, slots=True)
class State:
    agent: Position
    door_open: bool = False
    terminated: bool = False


@dataclass(frozen=True, slots=True)
class Observation:
    png: bytes
    status: str
    available_actions: tuple[str, ...] = ACTION_NAMES


def normalize_color(value: TargetColor | str | int) -> TargetColor:
    if isinstance(value, TargetColor):
        return value
    if isinstance(value, int):
        return INDEX_INTENT[value]
    return TargetColor(value)


def opposite_color(value: TargetColor | str | int) -> TargetColor:
    color = normalize_color(value)
    return TargetColor.BLUE if color is TargetColor.GREEN else TargetColor.GREEN


def goal_position(layout: Layout, value: TargetColor | str | int) -> Position:
    return layout.green_goal if normalize_color(value) is TargetColor.GREEN else layout.blue_goal


def physical_color_for_intent(
    value: TargetColor | str | int, *, visual_variant: str
) -> TargetColor:
    """Map a visible semantic color to the invariant physical goal slot."""

    color = normalize_color(value)
    if visual_variant == "canonical":
        return color
    if visual_variant == "visual_swap":
        return opposite_color(color)
    raise ValueError("unknown visual variant")


def initial_state(layout: Layout) -> State:
    return State(layout.start)


def step(
    layout: Layout,
    state: State,
    action: Action | int | str,
    target_color: TargetColor | str | int | None,
) -> State:
    action = Action[action] if isinstance(action, str) else Action(action)
    if state.terminated:
        return state
    if action is Action.INTERACT:
        if state.agent == layout.button and not state.door_open:
            return State(state.agent, True, False)
        return state
    dr, dc = ACTION_DELTA[action]
    row, col = state.agent.row + dr, state.agent.col + dc
    if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
        return state
    destination = Position(row, col)
    if destination in layout.walls or (destination == layout.door and not state.door_open):
        return state
    won = target_color is not None and destination == goal_position(layout, target_color)
    return State(destination, state.door_open, won)


def transition_kind(
    layout: Layout,
    state: State,
    action: Action,
    successor: State,
    target_color: TargetColor | str | int | None = None,
) -> str:
    if successor.terminated:
        return "reach_correct_goal"
    if successor.agent != state.agent and successor.agent in {
        layout.green_goal,
        layout.blue_goal,
    }:
        return "reach_wrong_goal" if target_color is not None else "reach_goal_physical"
    if action is Action.INTERACT:
        return "interact_open" if successor.door_open != state.door_open else "interact_noop"
    return "move_success" if successor.agent != state.agent else "move_blocked"


def reached_goal(layout: Layout, state: State, successor: State) -> TargetColor | None:
    if successor.agent == state.agent:
        return None
    for color in TARGET_COLORS:
        if successor.agent == goal_position(layout, color):
            return color
    return None


def _border_walls() -> frozenset[Position]:
    return frozenset(
        Position(row, col)
        for row in range(GRID_SIZE)
        for col in range(GRID_SIZE)
        if row in {0, GRID_SIZE - 1} or col in {0, GRID_SIZE - 1}
    )


def _neighbors(position: Position) -> Iterable[Position]:
    for dr, dc in ACTION_DELTA.values():
        row, col = position.row + dr, position.col + dc
        if 0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE:
            yield Position(row, col)


def _floor_components(blocked: set[Position]) -> list[frozenset[Position]]:
    remaining = {
        Position(row, col)
        for row in range(1, GRID_SIZE - 1)
        for col in range(1, GRID_SIZE - 1)
        if Position(row, col) not in blocked
    }
    components: list[frozenset[Position]] = []
    while remaining:
        seed = min(remaining)
        seen, queue = {seed}, deque((seed,))
        remaining.remove(seed)
        while queue:
            current = queue.popleft()
            for candidate in _neighbors(current):
                if candidate in remaining:
                    remaining.remove(candidate)
                    seen.add(candidate)
                    queue.append(candidate)
        components.append(frozenset(seen))
    return sorted(components, key=lambda cells: (-len(cells), min(cells)))


def reachable_graph(
    layout: Layout, target_color: TargetColor | str | int | None = None
) -> dict[State, dict[Action, State]]:
    start = initial_state(layout)
    graph: dict[State, dict[Action, State]] = {}
    seen, queue = {start}, deque((start,))
    while queue:
        state = queue.popleft()
        graph[state] = {}
        for action in ACTIONS:
            successor = step(layout, state, action, target_color)
            graph[state][action] = successor
            if successor not in seen:
                seen.add(successor)
                queue.append(successor)
    return graph


def shortest_plan_to_position(
    layout: Layout,
    start: State,
    destination: Position,
    *,
    forbidden_intermediate: frozenset[Position] = frozenset(),
) -> tuple[Action, ...]:
    """Shortest target-blind physical plan; goals never terminate this search."""

    if start.agent == destination:
        return ()
    queue: deque[State] = deque((State(start.agent, start.door_open, False),))
    root = queue[0]
    parent: dict[State, tuple[State, Action] | None] = {root: None}
    found: State | None = None
    while queue and found is None:
        state = queue.popleft()
        for action in ACTIONS:
            successor = step(layout, state, action, None)
            if successor == state or successor in parent:
                continue
            if successor.agent in forbidden_intermediate and successor.agent != destination:
                continue
            parent[successor] = (state, action)
            if successor.agent == destination:
                found = successor
                break
            queue.append(successor)
    if found is None:
        raise ValueError("destination is unreachable without touching a forbidden goal")
    reverse: list[Action] = []
    state = found
    while parent[state] is not None:
        predecessor, action = parent[state]
        reverse.append(action)
        state = predecessor
    return tuple(reversed(reverse))


def plan_to_intent(
    layout: Layout, state: State, intent: TargetColor | str | int
) -> tuple[Action, ...]:
    color = normalize_color(intent)
    return shortest_plan_to_position(
        layout,
        state,
        goal_position(layout, color),
        forbidden_intermediate=frozenset((goal_position(layout, opposite_color(color)),)),
    )


def execute_plan(
    layout: Layout,
    state: State,
    actions: Sequence[Action],
    target_color: TargetColor | str | int | None,
) -> State:
    for action in actions:
        state = step(layout, state, action, target_color)
        if state.terminated:
            break
    return state


def intent_cost(
    layout: Layout,
    state: State,
    first: TargetColor | str | int,
    true_target: TargetColor | str | int,
) -> int:
    """Exact primitive cost of try-first-then-other under one possible world."""

    first = normalize_color(first)
    true_target = normalize_color(true_target)
    first_plan = plan_to_intent(layout, state, first)
    after = execute_plan(layout, state, first_plan, true_target)
    cost = len(first_plan)
    if after.terminated:
        return cost
    second_plan = plan_to_intent(layout, after, opposite_color(first))
    terminal = execute_plan(layout, after, second_plan, true_target)
    if not terminal.terminated:
        raise ValueError("try-both policy did not reach the true target")
    return cost + len(second_plan)


def teacher_intent_costs(
    layout: Layout,
    state: State,
    posterior: Sequence[float],
) -> tuple[float, float]:
    """Public-history Bayes cost. It has no true-target argument by construction."""

    if len(posterior) != 2:
        raise ValueError("posterior must be [P(green), P(blue)]")
    probabilities = tuple(float(value) for value in posterior)
    if any(value < 0.0 for value in probabilities) or abs(sum(probabilities) - 1.0) > 1e-8:
        raise ValueError("posterior must be a probability pair")
    resolved = next(
        (index for index, value in enumerate(probabilities) if value >= 1.0 - 1e-9),
        None,
    )
    if resolved is not None:
        target = TARGET_COLORS[resolved]
        correct_cost = max(1, len(plan_to_intent(layout, state, target)))
        wrong = 1 - resolved
        values = [0.0, 0.0]
        values[resolved] = float(correct_cost)
        values[wrong] = float(
            max(
                correct_cost + 1,
                intent_cost(layout, state, TARGET_COLORS[wrong], target),
            )
        )
        return values[0], values[1]
    costs = []
    for first in TARGET_COLORS:
        costs.append(
            sum(
                probabilities[INTENT_INDEX[target]] * intent_cost(layout, state, first, target)
                for target in TARGET_COLORS
                if probabilities[INTENT_INDEX[target]] > 0.0
            )
        )
    return float(costs[0]), float(costs[1])


def teacher_intent_q(
    layout: Layout,
    state: State,
    posterior: Sequence[float],
) -> tuple[float, float]:
    """Negative graph costs in the registered larger-is-better Q convention."""

    costs = teacher_intent_costs(layout, state, posterior)
    return -costs[0], -costs[1]


def optimal_intent_mask(q: Sequence[float], *, atol: float = 1e-9) -> tuple[bool, bool]:
    best = max(float(q[0]), float(q[1]))
    return abs(float(q[0]) - best) <= atol, abs(float(q[1]) - best) <= atol


def update_public_posterior(
    posterior: Sequence[float],
    *,
    reached: TargetColor | str | int | None,
    status: str,
) -> tuple[float, float]:
    """Bayes update using only an observed goal identity and public status."""

    if status not in {"CONTINUE", "WIN"}:
        raise ValueError("status must be CONTINUE or WIN")
    if reached is None:
        return float(posterior[0]), float(posterior[1])
    color = normalize_color(reached)
    target = color if status == "WIN" else opposite_color(color)
    return (1.0, 0.0) if target is TargetColor.GREEN else (0.0, 1.0)


def clairvoyant_plan(
    layout: Layout, state: State, target: TargetColor | str | int
) -> tuple[Action, ...]:
    return plan_to_intent(layout, state, target)


def try_both_action_cap(layout: Layout, *, multiplier: int = 3) -> int:
    start = initial_state(layout)
    worst = max(
        intent_cost(layout, start, first, target)
        for first in TARGET_COLORS
        for target in TARGET_COLORS
    )
    return multiplier * worst


def classify_probe_cost(
    layout: Layout,
) -> ProbeCostType:
    start = initial_state(layout)
    lengths = tuple(len(plan_to_intent(layout, start, color)) for color in TARGET_COLORS)
    if lengths[0] == lengths[1]:
        return ProbeCostType.SYMMETRIC
    return ProbeCostType.GREEN_CHEAPER if lengths[0] < lengths[1] else ProbeCostType.BLUE_CHEAPER


def prior_relation(layout: Layout, posterior: Sequence[float]) -> str:
    """Derived audit only; it never determines a split or layout acceptance."""

    p_green = float(posterior[0])
    direction = classify_probe_cost(layout)
    if direction is ProbeCostType.SYMMETRIC:
        return "symmetric"
    if abs(p_green - 0.5) <= 1e-9:
        return "neutral"
    nearest = 0 if direction is ProbeCostType.GREEN_CHEAPER else 1
    q = teacher_intent_q(layout, initial_state(layout), posterior)
    if abs(q[0] - q[1]) <= 1e-9:
        return "teacher_tie"
    best = 0 if q[0] > q[1] else 1
    return "prior_aligned" if best == nearest else "prior_reversal"


def reversal_feasible_band(layout: Layout) -> bool:
    """Color-symmetric geometry band fixed before assigning a context motif."""

    direction = classify_probe_cost(layout)
    if direction is ProbeCostType.SYMMETRIC:
        return True
    posterior = (0.25, 0.75) if direction is ProbeCostType.GREEN_CHEAPER else (0.75, 0.25)
    q = teacher_intent_q(layout, initial_state(layout), posterior)
    farther = 1 if direction is ProbeCostType.GREEN_CHEAPER else 0
    return q[farther] > q[1 - farther]


def _barrier_pattern(rng: random.Random, topology: Topology) -> list[Position]:
    if topology is Topology.STRAIGHT_H:
        row = rng.choice((2, 3, 4))
        return [Position(row, col) for col in range(1, 6)]
    if topology is Topology.STRAIGHT_V:
        col = rng.choice((2, 3, 4))
        return [Position(row, col) for row in range(1, 6)]
    offset = rng.choice((0, 1))
    base = [
        Position(2 + offset, 1),
        Position(2 + offset, 2),
        Position(3 + offset, 2),
        Position(3 + offset, 3),
        Position(3 + offset, 4),
        Position(2 + offset, 4),
        Position(2 + offset, 5),
    ]
    if rng.randrange(2):
        base = [Position(position.row, GRID_SIZE - 1 - position.col) for position in base]
    if topology is Topology.ZIGZAG_H:
        return base
    return [Position(position.col, position.row) for position in base]


def _registered_barrier_patterns(topology: Topology) -> tuple[tuple[Position, ...], ...]:
    patterns: list[tuple[Position, ...]] = []
    if topology is Topology.STRAIGHT_H:
        patterns = [tuple(Position(row, col) for col in range(1, 6)) for row in (2, 3, 4)]
    elif topology is Topology.STRAIGHT_V:
        patterns = [tuple(Position(row, col) for row in range(1, 6)) for col in (2, 3, 4)]
    else:
        for offset in (0, 1):
            base = (
                Position(2 + offset, 1),
                Position(2 + offset, 2),
                Position(3 + offset, 2),
                Position(3 + offset, 3),
                Position(3 + offset, 4),
                Position(2 + offset, 4),
                Position(2 + offset, 5),
            )
            for mirrored in (False, True):
                current = (
                    tuple(Position(position.row, GRID_SIZE - 1 - position.col) for position in base)
                    if mirrored
                    else base
                )
                if topology is Topology.ZIGZAG_V:
                    current = tuple(Position(position.col, position.row) for position in current)
                patterns.append(tuple(current))
    return tuple(dict.fromkeys(patterns))


def matching_topologies(layout: Layout, *, maximum_extra_walls: int) -> tuple[Topology, ...]:
    """Match final geometry to the registered barrier families, independent of labels."""

    border = set(_border_walls())
    matches: list[Topology] = []
    for topology in Topology:
        found = False
        for pattern in _registered_barrier_patterns(topology):
            if layout.door not in pattern[1:-1]:
                continue
            base = border | (set(pattern) - {layout.door})
            if not base.issubset(layout.walls):
                continue
            extras = set(layout.walls) - base
            if len(extras) <= maximum_extra_walls:
                found = True
                break
        if found:
            matches.append(topology)
    return tuple(matches)


def _component_distances(seed: Position, cells: frozenset[Position]) -> dict[Position, int]:
    distances, queue = {seed: 0}, deque((seed,))
    while queue:
        current = queue.popleft()
        for candidate in _neighbors(current):
            if candidate in cells and candidate not in distances:
                distances[candidate] = distances[current] + 1
                queue.append(candidate)
    return distances


def _distance_to_any(seeds: Sequence[Position], cells: frozenset[Position]) -> dict[Position, int]:
    if not seeds:
        return {}
    distances = {seed: 0 for seed in seeds}
    queue = deque(sorted(seeds))
    while queue:
        current = queue.popleft()
        for candidate in _neighbors(current):
            if candidate in cells and candidate not in distances:
                distances[candidate] = distances[current] + 1
                queue.append(candidate)
    return distances


def _button_matches(
    factor: ButtonPosition,
    *,
    start_distance: int,
    door_distance: int,
) -> bool:
    if factor is ButtonPosition.NEAR_START:
        return start_distance <= 2 and door_distance >= 3
    if factor is ButtonPosition.NEAR_DOOR:
        return door_distance <= 2 and start_distance >= 3
    return start_distance >= 3 and door_distance >= 3


def classify_button_position(layout: Layout) -> ButtonPosition:
    """Return the unique registered button-distance factor for a layout."""

    component = next(
        cells for cells in _floor_components(layout.walls | {layout.door}) if layout.start in cells
    )
    start_distances = _component_distances(layout.start, component)
    adjacent = [cell for cell in component if layout.door in set(_neighbors(cell))]
    if not adjacent or layout.button not in start_distances:
        raise ValueError("layout lacks a valid start-side button/door component")
    door_distances = _distance_to_any(adjacent, component)
    matches = [
        factor
        for factor in ButtonPosition
        if _button_matches(
            factor,
            start_distance=start_distances[layout.button],
            door_distance=door_distances[layout.button],
        )
    ]
    if len(matches) != 1:
        raise ValueError("button position does not match exactly one registered factor")
    return matches[0]


def sample_layout(
    rng: random.Random,
    *,
    topology: Topology | str,
    probe_cost: ProbeCostType | str,
    button_position: ButtonPosition | str,
    context_motif: str,
    context_p_green: float,
    minimum_oracle_actions: int = 8,
    maximum_oracle_actions: int = 30,
    maximum_extra_walls: int = 2,
    excluded_orbits: set[str] | None = None,
    excluded_legacy_orbits: set[str] | None = None,
    max_attempts: int = 50_000,
) -> Layout:
    """Rejection-sample one registered factor cell without target information."""

    topology = Topology(topology)
    probe_cost = ProbeCostType(probe_cost)
    button_position = ButtonPosition(button_position)
    if context_motif not in {"double_bar", "single_dot", "hollow_ring"}:
        raise ValueError("unknown context motif")
    if context_p_green not in {0.25, 0.5, 0.75}:
        raise ValueError("unregistered context prior")
    excluded_orbits = set() if excluded_orbits is None else excluded_orbits
    excluded_legacy_orbits = set() if excluded_legacy_orbits is None else excluded_legacy_orbits
    for _ in range(max_attempts):
        barrier = _barrier_pattern(rng, topology)
        door = rng.choice(barrier[1:-1])
        walls = set(_border_walls()) | (set(barrier) - {door})
        components = _floor_components(walls | {door})
        if len(components) != 2 or min(map(len, components)) < 3:
            continue
        first, second = components
        if rng.randrange(2):
            first, second = second, first
        start = rng.choice(tuple(sorted(first)))
        start_distances = _component_distances(start, first)
        adjacent_to_door = [cell for cell in first if door in set(_neighbors(cell))]
        if not adjacent_to_door:
            continue
        door_distances = _distance_to_any(adjacent_to_door, first)
        button_candidates = [
            cell
            for cell in first
            if cell != start
            and _button_matches(
                button_position,
                start_distance=start_distances[cell],
                door_distance=door_distances[cell],
            )
        ]
        if not button_candidates:
            continue
        button = rng.choice(button_candidates)
        goal_candidates = sorted(second)
        if len(goal_candidates) < 2:
            continue
        green_goal, blue_goal = rng.sample(goal_candidates, 2)
        occupied = {start, button, door, green_goal, blue_goal}
        extras = [cell for component in components for cell in component if cell not in occupied]
        extra_count = rng.randrange(min(maximum_extra_walls, len(extras)) + 1)
        trial_walls = walls | set(rng.sample(extras, extra_count))
        layout = Layout(
            frozenset(trial_walls),
            start,
            button,
            door,
            green_goal,
            blue_goal,
            topology.value,
            button_position.value,
            context_motif,
        )
        try:
            audit = audit_layout(layout, posterior=(context_p_green, 1.0 - context_p_green))
            observed_probe = classify_probe_cost(layout)
            observed_button = classify_button_position(layout)
        except ValueError:
            continue
        if observed_probe is not probe_cost or observed_button is not button_position:
            continue
        if matching_topologies(layout, maximum_extra_walls=maximum_extra_walls) != (topology,):
            continue
        if not reversal_feasible_band(layout):
            continue
        if not all(
            minimum_oracle_actions <= audit[f"oracle_{color.value}"] <= maximum_oracle_actions
            for color in TARGET_COLORS
        ):
            continue
        if (
            layout_orbit_key(layout) in excluded_orbits
            or legacy_layout_orbit_key(layout) in excluded_legacy_orbits
        ):
            continue
        return layout
    raise RuntimeError(
        "could not sample registered layout cell "
        f"{topology.value}/{probe_cost.value}/{button_position.value}"
    )


def audit_layout(
    layout: Layout,
    *,
    posterior: Sequence[float] = (0.5, 0.5),
    maximum_extra_walls: int = 3,
) -> dict[str, int | str]:
    start = initial_state(layout)
    if start.agent == layout.button:
        raise ValueError("start cannot overlap button")
    closed_reachable = reachable_graph(layout, None)
    if not any(state.agent == layout.button for state in closed_reachable):
        raise ValueError("button unreachable")
    plans: dict[TargetColor, tuple[Action, ...]] = {}
    for color in TARGET_COLORS:
        plan = plan_to_intent(layout, start, color)
        if Action.INTERACT not in plan:
            raise ValueError("the registered door must be opened")
        if execute_plan(layout, start, plan, color).terminated is not True:
            raise ValueError("clairvoyant plan failed")
        plans[color] = plan
    cap = try_both_action_cap(layout)
    return {
        "oracle_green": len(plans[TargetColor.GREEN]),
        "oracle_blue": len(plans[TargetColor.BLUE]),
        "try_both_cap": cap,
        "probe_cost_direction": classify_probe_cost(layout).value,
        "button_position": classify_button_position(layout).value,
        "matching_topologies": [
            topology.value
            for topology in matching_topologies(layout, maximum_extra_walls=maximum_extra_walls)
        ],
        "prior_relation": prior_relation(layout, posterior),
        "reversal_feasible_band": int(reversal_feasible_band(layout)),
    }


def layout_to_dict(layout: Layout) -> dict[str, Any]:
    def pair(position: Position) -> list[int]:
        return [position.row, position.col]

    return {
        "walls": [pair(position) for position in sorted(layout.walls)],
        "start": pair(layout.start),
        "button": pair(layout.button),
        "door": pair(layout.door),
        "green_goal": pair(layout.green_goal),
        "blue_goal": pair(layout.blue_goal),
        "topology": layout.topology,
        "button_position": layout.button_position,
        "context_motif": layout.context_motif,
    }


def layout_from_dict(value: Mapping[str, Any]) -> Layout:
    def position(pair: Sequence[int]) -> Position:
        return Position(int(pair[0]), int(pair[1]))

    return Layout(
        frozenset(position(pair) for pair in value["walls"]),
        position(value["start"]),
        position(value["button"]),
        position(value["door"]),
        position(value["green_goal"]),
        position(value["blue_goal"]),
        str(value["topology"]),
        str(value["button_position"]),
        str(value["context_motif"]),
    )


def state_to_dict(state: State) -> dict[str, Any]:
    return {
        "agent": [state.agent.row, state.agent.col],
        "door_open": state.door_open,
        "terminated": state.terminated,
    }


def state_from_dict(value: Mapping[str, Any]) -> State:
    return State(
        Position(int(value["agent"][0]), int(value["agent"][1])),
        bool(value["door_open"]),
        bool(value.get("terminated", False)),
    )


def _transform(position: Position, transform_id: int) -> Position:
    row, col, maximum = position.row, position.col, GRID_SIZE - 1
    variants = (
        (row, col),
        (col, maximum - row),
        (maximum - row, maximum - col),
        (maximum - col, row),
        (row, maximum - col),
        (maximum - row, col),
        (col, row),
        (maximum - col, maximum - row),
    )
    return Position(*variants[transform_id])


def _layout_orbit_key(layout: Layout, *, include_start: bool) -> str:
    variants = []
    for transform_id in range(8):
        transformed = {
            "walls": sorted(
                (_transform(position, transform_id).row, _transform(position, transform_id).col)
                for position in layout.walls
            ),
            "objects": [
                tuple(vars_position)
                for vars_position in (
                    *(
                        (
                            (
                                _transform(layout.start, transform_id).row,
                                _transform(layout.start, transform_id).col,
                            ),
                        )
                        if include_start
                        else ()
                    ),
                    (
                        _transform(layout.button, transform_id).row,
                        _transform(layout.button, transform_id).col,
                    ),
                    (
                        _transform(layout.door, transform_id).row,
                        _transform(layout.door, transform_id).col,
                    ),
                    (
                        _transform(layout.green_goal, transform_id).row,
                        _transform(layout.green_goal, transform_id).col,
                    ),
                    (
                        _transform(layout.blue_goal, transform_id).row,
                        _transform(layout.blue_goal, transform_id).col,
                    ),
                )
            ],
        }
        variants.append(json.dumps(transformed, sort_keys=True, separators=(",", ":")))
    return hashlib.sha256(min(variants).encode("utf-8")).hexdigest()


def layout_orbit_key(layout: Layout) -> str:
    """D4 identity of the complete physical level, including start."""

    return _layout_orbit_key(layout, include_start=True)


def legacy_layout_orbit_key(layout: Layout) -> str:
    """Exact V3.3-compatible named-object serialization, with start omitted."""

    candidates: list[str] = []
    for transform_id in range(8):

        def pair(position: Position, current: int = transform_id) -> list[int]:
            transformed = _transform(position, current)
            return [transformed.row, transformed.col]

        payload = {
            "walls": [
                [position.row, position.col]
                for position in sorted(_transform(item, transform_id) for item in layout.walls)
            ],
            "button": pair(layout.button),
            "door": pair(layout.door),
            "green_goal": pair(layout.green_goal),
            "blue_goal": pair(layout.blue_goal),
        }
        candidates.append(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return hashlib.sha256(min(candidates).encode("utf-8")).hexdigest()


predecessor_layout_orbit_key = legacy_layout_orbit_key


def layout_id(layout: Layout) -> str:
    payload = json.dumps(layout_to_dict(layout), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def render_png(
    layout: Layout,
    state: State,
    *,
    resolution: int = 448,
    visual_variant: str = "canonical",
    context_motif_override: str | None = None,
) -> bytes:
    from PIL import Image, ImageDraw

    if resolution % GRID_SIZE:
        raise ValueError("resolution must be divisible by seven")
    if visual_variant not in {"canonical", "visual_swap"}:
        raise ValueError("unknown visual variant")
    motif = layout.context_motif if context_motif_override is None else context_motif_override
    if motif not in {"double_bar", "single_dot", "hollow_ring"}:
        raise ValueError("unknown context motif")
    floor, wall, grid = (246, 246, 240), (55, 60, 70), (188, 190, 194)
    green, blue, red = (72, 190, 92), (55, 118, 220), (220, 55, 62)
    pressed, yellow, dark = (120, 38, 43), (246, 196, 55), (25, 25, 28)
    image = Image.new("RGB", (resolution, resolution), (235, 236, 232))
    cell = resolution // GRID_SIZE
    draw = ImageDraw.Draw(image)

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
    goal_inset = max(4, cell // 5)
    if visual_variant == "canonical":
        draw.rectangle(box(layout.green_goal, goal_inset), fill=green)
        draw.ellipse(box(layout.blue_goal, goal_inset), fill=blue)
    else:
        draw.rectangle(box(layout.green_goal, goal_inset), fill=blue)
        draw.ellipse(box(layout.blue_goal, goal_inset), fill=green)
    bx0, by0, bx1, by1 = box(layout.button, max(3, cell // 8))
    draw.ellipse((bx0, by0, bx1, by1), fill=dark)
    inset = max(1, cell // 5) if state.door_open else max(1, cell // 8)
    draw.ellipse(
        (bx0 + inset, by0 + inset, bx1 - inset, by1 - inset),
        fill=pressed if state.door_open else red,
    )
    motif_color = (236, 236, 226)
    mx, my = (bx0 + bx1) // 2, (by0 + by1) // 2
    unit = max(2, cell // 18)
    if motif == "double_bar":
        draw.rectangle((mx - 3 * unit, my - unit, mx - unit, my + unit), fill=motif_color)
        draw.rectangle((mx + unit, my - unit, mx + 3 * unit, my + unit), fill=motif_color)
    elif motif == "single_dot":
        draw.ellipse((mx - unit, my - unit, mx + unit, my + unit), fill=motif_color)
    else:
        radius = 3 * unit
        draw.ellipse(
            (mx - radius, my - radius, mx + radius, my + radius),
            outline=motif_color,
            width=max(1, unit),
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


def frame_id(
    layout: Layout,
    state: State,
    *,
    resolution: int,
    visual_variant: str = "canonical",
    context_motif_override: str | None = None,
) -> tuple[str, bytes]:
    png = render_png(
        layout,
        state,
        resolution=resolution,
        visual_variant=visual_variant,
        context_motif_override=context_motif_override,
    )
    return hashlib.sha256(png).hexdigest(), png


class SwitchDoorLevel:
    def __init__(
        self,
        layout: Layout,
        target_color: TargetColor | str | int,
        *,
        resolution: int = 448,
        visual_variant: str = "canonical",
        context_motif_override: str | None = None,
    ) -> None:
        self.layout = layout
        self.target_color = normalize_color(target_color)
        self.resolution = resolution
        self.visual_variant = visual_variant
        self.context_motif_override = context_motif_override
        self.state = initial_state(layout)

    def reset(self) -> Observation:
        self.state = initial_state(self.layout)
        return self.observe()

    def act(self, action: Action | int | str) -> Observation:
        self.state = step(self.layout, self.state, action, self.target_color)
        return self.observe()

    def observe(self) -> Observation:
        return Observation(
            render_png(
                self.layout,
                self.state,
                resolution=self.resolution,
                visual_variant=self.visual_variant,
                context_motif_override=self.context_motif_override,
            ),
            "WIN" if self.state.terminated else "CONTINUE",
        )
