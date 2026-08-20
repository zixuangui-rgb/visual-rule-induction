"""Pure-symbolic SwitchDoor environment for Stage 1A.

The module contains only deterministic task physics, exact graph search, public
belief updates, registered layout-factor sampling, and serialization helpers.
It deliberately has no rendering, Pillow, Torch, latent, checkpoint, or context-
motif dependency.  Except for the explicit ``target_color`` argument used by
``step`` to produce factual task feedback, planning helpers operate on public
state only.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum
from functools import lru_cache
from typing import Any

GRID_SIZE = 7


class Action(IntEnum):
    """The five primitive actions in their registered, stable order."""

    MOVE_UP = 0
    MOVE_DOWN = 1
    MOVE_LEFT = 2
    MOVE_RIGHT = 3
    INTERACT = 4


class TargetColor(str, Enum):
    """The two possible hidden task targets."""

    GREEN = "green"
    BLUE = "blue"


class ProbeCostType(str, Enum):
    """Relative public path cost of probing the two visible goals."""

    GREEN_CHEAPER = "green_cheaper"
    BLUE_CHEAPER = "blue_cheaper"
    SYMMETRIC = "symmetric"


class Topology(str, Enum):
    """Registered wall-barrier family."""

    STRAIGHT_H = "straight_h"
    STRAIGHT_V = "straight_v"
    ZIGZAG_H = "zigzag_h"
    ZIGZAG_V = "zigzag_v"


class ButtonPosition(str, Enum):
    """Registered button location relative to the start and door."""

    NEAR_START = "near_start"
    OFF_AXIS = "off_axis"
    NEAR_DOOR = "near_door"


ACTIONS = tuple(Action)
ACTION_NAMES = tuple(action.name for action in ACTIONS)
TARGET_COLORS = tuple(TargetColor)
INTENT_INDEX = {TargetColor.GREEN: 0, TargetColor.BLUE: 1}
INDEX_INTENT = {index: color for color, index in INTENT_INDEX.items()}
ACTION_DELTA: dict[Action, tuple[int, int]] = {
    Action.MOVE_UP: (-1, 0),
    Action.MOVE_DOWN: (1, 0),
    Action.MOVE_LEFT: (0, -1),
    Action.MOVE_RIGHT: (0, 1),
}
FACTOR_TRIPLES = tuple(
    (topology, probe_cost, button_position)
    for topology in Topology
    for probe_cost in ProbeCostType
    for button_position in ButtonPosition
)


@dataclass(frozen=True, order=True, slots=True)
class Position:
    """One integer cell coordinate on the fixed 7-by-7 board."""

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
            raise ValueError("position lies outside the 7x7 grid")


@dataclass(frozen=True, slots=True)
class Layout:
    """One immutable physical level and its registered geometry labels."""

    walls: frozenset[Position]
    start: Position
    button: Position
    door: Position
    green_goal: Position
    blue_goal: Position
    topology: str
    button_position: str

    def __post_init__(self) -> None:
        if not isinstance(self.walls, frozenset) or any(
            not isinstance(position, Position) for position in self.walls
        ):
            raise TypeError("walls must be a frozenset of Position values")
        objects = (self.start, self.button, self.door, self.green_goal, self.blue_goal)
        if any(not isinstance(position, Position) for position in objects):
            raise TypeError("layout objects must be Position values")
        if len(set(objects)) != len(objects):
            raise ValueError("task objects must occupy distinct cells")
        if self.walls & set(objects):
            raise ValueError("task object overlaps a wall")
        Topology(self.topology)
        ButtonPosition(self.button_position)


@dataclass(frozen=True, order=True, slots=True)
class State:
    """Public symbolic state after a sequence of real primitive actions."""

    agent: Position
    door_open: bool = False
    terminated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.agent, Position):
            raise TypeError("state agent must be a Position")
        if not isinstance(self.door_open, bool) or not isinstance(self.terminated, bool):
            raise TypeError("state flags must be bool values")


def normalize_action(value: Action | int | str) -> Action:
    """Normalize a registered integer, enum, or enum-name action."""

    if isinstance(value, Action):
        return value
    if isinstance(value, bool):
        raise TypeError("boolean is not a valid action")
    if isinstance(value, str):
        try:
            return Action[value]
        except KeyError as error:
            raise ValueError(f"unknown action name: {value}") from error
    return Action(value)


def normalize_color(value: TargetColor | str | int) -> TargetColor:
    """Normalize a registered color enum, string, or intent index."""

    if isinstance(value, TargetColor):
        return value
    if isinstance(value, bool):
        raise TypeError("boolean is not a valid target color")
    if isinstance(value, int):
        try:
            return INDEX_INTENT[value]
        except KeyError as error:
            raise ValueError(f"unknown target index: {value}") from error
    return TargetColor(value)


def opposite_color(value: TargetColor | str | int) -> TargetColor:
    """Return the other registered target color."""

    color = normalize_color(value)
    return TargetColor.BLUE if color is TargetColor.GREEN else TargetColor.GREEN


def goal_position(layout: Layout, value: TargetColor | str | int) -> Position:
    """Return the physical goal cell for a semantic target color."""

    return layout.green_goal if normalize_color(value) is TargetColor.GREEN else layout.blue_goal


def initial_state(layout: Layout) -> State:
    """Return the common closed-door initial state for a layout."""

    return State(layout.start)


def physical_state_key(state: State) -> tuple[int, int, bool]:
    """Return the exact nonterminal public key used by cycle-aware control."""

    return state.agent.row, state.agent.col, state.door_open


def status_for_state(state: State) -> str:
    """Return the public ARC-style status associated with a state."""

    return "WIN" if state.terminated else "CONTINUE"


def step(
    layout: Layout,
    state: State,
    action: Action | int | str,
    target_color: TargetColor | str | int | None,
) -> State:
    """Apply one deterministic primitive action.

    ``target_color`` is the environment-private intervention.  Passing ``None``
    exposes target-free physics for planning: entering either goal then remains
    nonterminal.  The button opens the door permanently and never toggles it.
    """

    action = normalize_action(action)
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


def legal_actions(layout: Layout, state: State) -> tuple[Action, ...]:
    """Return primitive actions that change target-free public physics."""

    if state.terminated:
        return ()
    return tuple(action for action in ACTIONS if step(layout, state, action, None) != state)


def transition_kind(
    layout: Layout,
    state: State,
    action: Action | int | str,
    successor: State,
    target_color: TargetColor | str | int | None = None,
) -> str:
    """Classify an observed transition without adding hidden information."""

    action = normalize_action(action)
    if state.terminated:
        return "terminal_noop"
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
    """Return the newly entered public goal identity, if any."""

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


def reachable_cells(layout: Layout, *, door_open: bool) -> frozenset[Position]:
    """Return cells reachable from start with the door fixed closed or open."""

    blocked = set(layout.walls)
    if not door_open:
        blocked.add(layout.door)
    seen, queue = {layout.start}, deque((layout.start,))
    while queue:
        current = queue.popleft()
        for candidate in _neighbors(current):
            if candidate in blocked or candidate in seen:
                continue
            seen.add(candidate)
            queue.append(candidate)
    return frozenset(seen)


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
    layout: Layout,
    target_color: TargetColor | str | int | None = None,
) -> dict[State, dict[Action, State]]:
    """Enumerate all states reachable from the registered initial state."""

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


def distance_to_win(
    layout: Layout,
    target_color: TargetColor | str | int,
    graph: Mapping[State, Mapping[Action, State]] | None = None,
) -> dict[State, int]:
    """Compute exact reverse-BFS distance to any terminal state."""

    current_graph = reachable_graph(layout, target_color) if graph is None else graph
    reverse: dict[State, set[State]] = defaultdict(set)
    for state, branches in current_graph.items():
        for successor in branches.values():
            reverse[successor].add(state)
    terminal = [state for state in current_graph if state.terminated]
    distances, queue = {state: 0 for state in terminal}, deque(terminal)
    while queue:
        state = queue.popleft()
        for predecessor in reverse[state]:
            if predecessor not in distances:
                distances[predecessor] = distances[state] + 1
                queue.append(predecessor)
    return distances


def optimal_action_mask(
    graph: Mapping[State, Mapping[Action, State]],
    distances: Mapping[State, int],
    state: State,
) -> tuple[bool, ...]:
    """Mark every primitive action that minimizes exact distance to success."""

    values = [distances[graph[state][action]] for action in ACTIONS]
    best = min(values)
    return tuple(value == best for value in values)


def shortest_plan_to_position(
    layout: Layout,
    start: State,
    destination: Position,
    *,
    forbidden_intermediate: frozenset[Position] = frozenset(),
) -> tuple[Action, ...]:
    """Return a shortest target-free plan to one physical position.

    Positions in ``forbidden_intermediate`` may be the requested destination but
    cannot occur as intermediate states.  The planner can therefore probe one
    goal without accidentally traversing the other.
    """

    if start.agent == destination:
        return ()
    root = State(start.agent, start.door_open, False)
    queue: deque[State] = deque((root,))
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
    layout: Layout,
    state: State,
    intent: TargetColor | str | int,
) -> tuple[Action, ...]:
    """Return a shortest public plan to one goal while avoiding the other."""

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
    actions: Sequence[Action | int | str],
    target_color: TargetColor | str | int | None,
) -> State:
    """Execute a finite primitive plan and return its final state."""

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
    """Return exact cost of probing ``first`` and recovering if it is wrong."""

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


@lru_cache(maxsize=131072)
def _teacher_route_independent(
    layout: Layout,
    state: State,
    intent: TargetColor,
) -> tuple[Action, ...]:
    """Independent exhaustive-BFS route used only by the exact teacher.

    This deliberately does not call ``plan_to_intent``, ``shortest_plan_to_position``,
    ``execute_plan``, or ``intent_cost``.  Sharing the registered task physics is
    unavoidable and desirable; duplicating the search implementation makes the
    teacher capable of detecting a common active-utility/router-helper defect.
    """

    goal = goal_position(layout, intent)
    forbidden = goal_position(layout, opposite_color(intent))
    if state.agent == goal:
        return ()
    frontier: deque[tuple[State, tuple[Action, ...]]] = deque(((state, ()),))
    seen = {state}
    while frontier:
        current, prefix = frontier.popleft()
        for action in ACTIONS:
            successor = step(layout, current, action, None)
            if successor == current or successor in seen:
                continue
            route = (*prefix, action)
            if successor.agent == goal:
                return route
            if successor.agent == forbidden:
                continue
            seen.add(successor)
            frontier.append((successor, route))
    raise ValueError(f"independent teacher cannot reach {intent.value} goal")


def _teacher_intent_cost_independent(
    layout: Layout,
    state: State,
    first: TargetColor,
    true_target: TargetColor,
) -> int:
    first_route = _teacher_route_independent(layout, state, first)
    after = state
    for action in first_route:
        after = step(layout, after, action, None)
    cost = len(first_route)
    if first is true_target:
        return cost
    second_route = _teacher_route_independent(layout, after, true_target)
    return cost + len(second_route)


def _posterior_pair(posterior: Sequence[float]) -> tuple[float, float]:
    if len(posterior) != 2:
        raise ValueError("posterior must be [P(green), P(blue)]")
    probabilities = float(posterior[0]), float(posterior[1])
    if any(not math.isfinite(value) or value < 0.0 for value in probabilities) or not math.isclose(
        sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-8
    ):
        raise ValueError("posterior must be a finite probability pair")
    return probabilities


def teacher_intent_costs(
    layout: Layout,
    state: State,
    posterior: Sequence[float],
) -> tuple[float, float]:
    """Return exact public-history Bayes cost for green-first and blue-first."""

    probabilities = _posterior_pair(posterior)
    costs = []
    for first in TARGET_COLORS:
        costs.append(
            sum(
                probabilities[INTENT_INDEX[target]]
                * _teacher_intent_cost_independent(layout, state, first, target)
                for target in TARGET_COLORS
                if probabilities[INTENT_INDEX[target]] > 0.0
            )
        )
    return float(costs[0]), float(costs[1])


def teacher_single_intent_cost(
    layout: Layout,
    state: State,
    posterior: Sequence[float],
    first: TargetColor | str | int,
) -> float:
    """Return the exact teacher cost for one executable first intent.

    A caller must not use a zero-length intent when the agent already occupies
    that goal: remaining on a goal is not a new factual entry event.  The policy
    layer records such a candidate as non-executable instead of manufacturing a
    feedback event.
    """

    first_color = normalize_color(first)
    if state.agent == goal_position(layout, first_color):
        raise ValueError("zero-length goal intent cannot produce factual feedback")
    probabilities = _posterior_pair(posterior)
    return float(
        sum(
            probabilities[INTENT_INDEX[target]]
            * _teacher_intent_cost_independent(layout, state, first_color, target)
            for target in TARGET_COLORS
            if probabilities[INTENT_INDEX[target]] > 0.0
        )
    )


def reversal_feasible_band_audit(
    layout: Layout,
    priors_p_green: Sequence[float],
    *,
    minimum_unique_teacher_gap: float,
) -> dict[str, Any]:
    """Audit a label-symmetric prior-reversal eligibility condition.

    The audit evaluates the complete registered prior family before any target is
    assigned and without consulting an agent.  A layout is eligible only when
    every prior has a unique exact teacher intent with at least the registered
    expected-cost gap and the prior family contains both first intents.  This is
    the target-independent construction check used by the goal-ordering assay;
    it is not evidence about a learned policy.
    """

    priors = tuple(float(value) for value in priors_p_green)
    if len(priors) < 2 or any(not 0.0 < value < 1.0 for value in priors):
        raise ValueError("reversal audit requires at least two interior priors")
    minimum_gap = float(minimum_unique_teacher_gap)
    if not math.isfinite(minimum_gap) or minimum_gap <= 0.0:
        raise ValueError("minimum teacher gap must be finite and positive")

    state = initial_state(layout)
    rows: list[dict[str, Any]] = []
    intents: list[str] = []
    for p_green in priors:
        costs = teacher_intent_costs(layout, state, (p_green, 1.0 - p_green))
        gap = abs(costs[0] - costs[1])
        intent = TargetColor.GREEN if costs[0] < costs[1] else TargetColor.BLUE
        unique = gap + 1e-9 >= minimum_gap
        rows.append(
            {
                "p_green": p_green,
                "teacher_expected_total_costs": {
                    "green": costs[0],
                    "blue": costs[1],
                },
                "teacher_first_intent": intent.value,
                "teacher_expected_cost_gap": gap,
                "unique_at_registered_gap": unique,
            }
        )
        intents.append(intent.value)
    prior_reversal = set(intents) == {TargetColor.GREEN.value, TargetColor.BLUE.value}
    return {
        "priors_p_green": list(priors),
        "minimum_unique_teacher_gap": minimum_gap,
        "per_prior": rows,
        "prior_reversal": prior_reversal,
        "eligible": prior_reversal and all(bool(row["unique_at_registered_gap"]) for row in rows),
    }


def teacher_intent_q(
    layout: Layout,
    state: State,
    posterior: Sequence[float],
) -> tuple[float, float]:
    """Return negative exact costs in the larger-is-better Q convention."""

    costs = teacher_intent_costs(layout, state, posterior)
    return -costs[0], -costs[1]


def optimal_intent_mask(q: Sequence[float], *, atol: float = 1e-9) -> tuple[bool, bool]:
    """Return a two-entry mask for every maximum-Q intent."""

    if len(q) != 2 or any(not math.isfinite(float(value)) for value in q):
        raise ValueError("intent Q must contain two finite values")
    best = max(float(q[0]), float(q[1]))
    return abs(float(q[0]) - best) <= atol, abs(float(q[1]) - best) <= atol


def update_public_posterior(
    posterior: Sequence[float],
    *,
    reached: TargetColor | str | int | None,
    status: str,
) -> tuple[float, float]:
    """Update belief using only a reached goal identity and factual status."""

    probabilities = _posterior_pair(posterior)
    if status not in {"CONTINUE", "WIN"}:
        raise ValueError("status must be CONTINUE or WIN")
    if reached is None:
        if status == "WIN":
            raise ValueError("WIN without a newly reached goal is inconsistent")
        return probabilities
    color = normalize_color(reached)
    target = color if status == "WIN" else opposite_color(color)
    return (1.0, 0.0) if target is TargetColor.GREEN else (0.0, 1.0)


def clairvoyant_plan(
    layout: Layout,
    state: State,
    target: TargetColor | str | int,
) -> tuple[Action, ...]:
    """Return the exact privileged oracle plan for a known target."""

    return plan_to_intent(layout, state, target)


def try_both_action_cap(layout: Layout, *, multiplier: int = 3) -> int:
    """Return three times the worst exact legal try-first-then-recover cost."""

    if isinstance(multiplier, bool) or not isinstance(multiplier, int) or multiplier < 1:
        raise ValueError("action-cap multiplier must be a positive integer")
    start = initial_state(layout)
    worst = max(
        intent_cost(layout, start, first, target)
        for first in TARGET_COLORS
        for target in TARGET_COLORS
    )
    return multiplier * worst


def classify_probe_cost(layout: Layout) -> ProbeCostType:
    """Classify which goal is cheaper to probe from the common initial state."""

    start = initial_state(layout)
    lengths = tuple(len(plan_to_intent(layout, start, color)) for color in TARGET_COLORS)
    if lengths[0] == lengths[1]:
        return ProbeCostType.SYMMETRIC
    return ProbeCostType.GREEN_CHEAPER if lengths[0] < lengths[1] else ProbeCostType.BLUE_CHEAPER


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
    """Return barrier families matching final geometry, independent of labels."""

    border = set(_border_walls())
    matches: list[Topology] = []
    for topology in Topology:
        for pattern in _registered_barrier_patterns(topology):
            if layout.door not in pattern[1:-1]:
                continue
            base = border | (set(pattern) - {layout.door})
            if not base.issubset(layout.walls):
                continue
            extras = set(layout.walls) - base
            if len(extras) <= maximum_extra_walls:
                matches.append(topology)
                break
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


def _distance_to_any(
    seeds: Sequence[Position],
    cells: frozenset[Position],
) -> dict[Position, int]:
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

    try:
        component = next(
            cells
            for cells in _floor_components(layout.walls | {layout.door})
            if layout.start in cells
        )
    except StopIteration as error:
        raise ValueError("layout lacks a start-side component") from error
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
    minimum_oracle_actions: int = 8,
    maximum_oracle_actions: int = 24,
    maximum_extra_walls: int = 3,
    excluded_orbits: set[str] | frozenset[str] | None = None,
    required_reversal_priors: Sequence[float] | None = None,
    minimum_unique_teacher_gap: float = 1.0,
    max_attempts: int = 50_000,
) -> Layout:
    """Rejection-sample one of the 36 registered geometry-factor cells.

    Sampling and acceptance never consult a hidden target or a context prior.
    ``excluded_orbits`` may be supplied to keep D4-equivalent layouts out of
    another split; it is read but never mutated.  When a reversal prior family
    is supplied, its symmetric exact-teacher audit is also part of rejection
    sampling and still never consults a hidden target or an agent result.
    """

    if not isinstance(rng, random.Random):
        raise TypeError("rng must be an explicit random.Random instance")
    topology = Topology(topology)
    probe_cost = ProbeCostType(probe_cost)
    button_position = ButtonPosition(button_position)
    if (
        isinstance(minimum_oracle_actions, bool)
        or isinstance(maximum_oracle_actions, bool)
        or not isinstance(minimum_oracle_actions, int)
        or not isinstance(maximum_oracle_actions, int)
        or minimum_oracle_actions < 1
        or maximum_oracle_actions < minimum_oracle_actions
    ):
        raise ValueError("oracle action range must contain positive integers")
    if (
        isinstance(maximum_extra_walls, bool)
        or not isinstance(maximum_extra_walls, int)
        or maximum_extra_walls < 0
    ):
        raise ValueError("maximum_extra_walls must be a non-negative integer")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    excluded = frozenset() if excluded_orbits is None else frozenset(excluded_orbits)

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
        )
        try:
            audit = audit_layout(layout, maximum_extra_walls=maximum_extra_walls)
        except ValueError:
            continue
        if audit["probe_cost_direction"] != probe_cost.value:
            continue
        if audit["button_position"] != button_position.value:
            continue
        if audit["matching_topologies"] != [topology.value]:
            continue
        if not all(
            minimum_oracle_actions <= int(audit[f"oracle_{color.value}"]) <= maximum_oracle_actions
            for color in TARGET_COLORS
        ):
            continue
        if (
            required_reversal_priors is not None
            and not reversal_feasible_band_audit(
                layout,
                required_reversal_priors,
                minimum_unique_teacher_gap=minimum_unique_teacher_gap,
            )["eligible"]
        ):
            continue
        if layout_orbit_key(layout) in excluded:
            continue
        return layout
    raise RuntimeError(
        "could not sample registered layout cell "
        f"{topology.value}/{probe_cost.value}/{button_position.value} "
        f"within {max_attempts} attempts"
    )


def audit_layout(
    layout: Layout,
    *,
    maximum_extra_walls: int = 3,
) -> dict[str, int | str | list[str]]:
    """Validate task solvability and return exact private generation diagnostics."""

    if not _border_walls() <= layout.walls:
        raise ValueError("the complete outer border must be walls")
    closed = reachable_cells(layout, door_open=False)
    opened = reachable_cells(layout, door_open=True)
    if layout.button not in closed:
        raise ValueError("button is unreachable while the door is closed")
    for goal in (layout.green_goal, layout.blue_goal):
        if goal in closed or goal not in opened:
            raise ValueError("goal reachability violates the door contract")

    start = initial_state(layout)
    oracle_lengths: dict[TargetColor, int] = {}
    for color in TARGET_COLORS:
        graph = reachable_graph(layout, color)
        distances = distance_to_win(layout, color, graph)
        if set(graph) != set(distances):
            raise ValueError("some reachable state cannot still win")
        plan = plan_to_intent(layout, start, color)
        state = start
        interactions = 0
        crossed = False
        for action in plan:
            interactions += int(
                action is Action.INTERACT and state.agent == layout.button and not state.door_open
            )
            state = step(layout, state, action, color)
            crossed |= state.agent == layout.door
        if interactions != 1 or not crossed or not state.terminated:
            raise ValueError("oracle must press once, cross the door, and win")
        wrong = opposite_color(color)
        wrong_plan = plan_to_intent(layout, start, wrong)
        after_wrong = execute_plan(layout, start, wrong_plan, color)
        if after_wrong.terminated or after_wrong.agent != goal_position(layout, wrong):
            raise ValueError("wrong target must produce a recoverable nonterminal visit")
        recovery = plan_to_intent(layout, after_wrong, color)
        if not execute_plan(layout, after_wrong, recovery, color).terminated:
            raise ValueError("wrong-target visit cannot recover")
        oracle_lengths[color] = len(plan)

    open_button_state = State(layout.button, True)
    if step(layout, open_button_state, Action.INTERACT, TargetColor.GREEN) != open_button_state:
        raise ValueError("the button must not toggle an open door")
    matches = matching_topologies(layout, maximum_extra_walls=maximum_extra_walls)
    return {
        "oracle_green": oracle_lengths[TargetColor.GREEN],
        "oracle_blue": oracle_lengths[TargetColor.BLUE],
        "try_both_cap": try_both_action_cap(layout),
        "probe_cost_direction": classify_probe_cost(layout).value,
        "button_position": classify_button_position(layout).value,
        "matching_topologies": [topology.value for topology in matches],
    }


def layout_to_dict(layout: Layout) -> dict[str, Any]:
    """Serialize a layout to a canonical JSON-compatible mapping."""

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
    }


def layout_from_dict(value: Mapping[str, Any]) -> Layout:
    """Deserialize a layout produced by :func:`layout_to_dict`."""

    def position(pair: Sequence[int]) -> Position:
        if len(pair) != 2:
            raise ValueError("serialized position must contain two coordinates")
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
    )


def state_to_dict(state: State) -> dict[str, Any]:
    """Serialize a public state to a JSON-compatible mapping."""

    return {
        "agent": [state.agent.row, state.agent.col],
        "door_open": state.door_open,
        "terminated": state.terminated,
    }


def state_from_dict(value: Mapping[str, Any]) -> State:
    """Deserialize a state produced by :func:`state_to_dict`."""

    agent = value["agent"]
    if not isinstance(agent, Sequence) or len(agent) != 2:
        raise ValueError("serialized agent position must contain two coordinates")
    door_open = value["door_open"]
    terminated = value.get("terminated", False)
    if not isinstance(door_open, bool) or not isinstance(terminated, bool):
        raise TypeError("serialized state flags must be bool values")
    return State(Position(int(agent[0]), int(agent[1])), door_open, terminated)


def _transform(position: Position, transform_id: int) -> Position:
    if transform_id not in range(8):
        raise ValueError("D4 transform id must lie in [0, 7]")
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


def transform_layout(layout: Layout, transform_id: int) -> Layout:
    """Apply one of the eight D4 orientations to a complete layout.

    Geometry is transformed exactly, including the start and named goal slots.
    The registered factor labels remain attached to the root-level construction
    family.  Consequently a quarter-turn of ``straight_h`` can be recognized as
    ``straight_v`` by :func:`matching_topologies`; callers must not reinterpret
    that orientation change as a different independently sampled root.
    """

    return Layout(
        frozenset(_transform(position, transform_id) for position in layout.walls),
        _transform(layout.start, transform_id),
        _transform(layout.button, transform_id),
        _transform(layout.door, transform_id),
        _transform(layout.green_goal, transform_id),
        _transform(layout.blue_goal, transform_id),
        layout.topology,
        layout.button_position,
    )


def layout_orbit_key(layout: Layout) -> str:
    """Return the D4 identity of the complete physical level, including start."""

    candidates: list[str] = []
    for transform_id in range(8):
        payload = {
            "walls": sorted(
                (_transform(position, transform_id).row, _transform(position, transform_id).col)
                for position in layout.walls
            ),
            "start": (
                _transform(layout.start, transform_id).row,
                _transform(layout.start, transform_id).col,
            ),
            "button": (
                _transform(layout.button, transform_id).row,
                _transform(layout.button, transform_id).col,
            ),
            "door": (
                _transform(layout.door, transform_id).row,
                _transform(layout.door, transform_id).col,
            ),
            "green_goal": (
                _transform(layout.green_goal, transform_id).row,
                _transform(layout.green_goal, transform_id).col,
            ),
            "blue_goal": (
                _transform(layout.blue_goal, transform_id).row,
                _transform(layout.blue_goal, transform_id).col,
            ),
        }
        candidates.append(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return hashlib.sha256(min(candidates).encode("utf-8")).hexdigest()


def layout_id(layout: Layout) -> str:
    """Return a stable identity for the exact labeled, oriented layout."""

    payload = json.dumps(layout_to_dict(layout), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
