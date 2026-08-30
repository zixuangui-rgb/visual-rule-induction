"""Exact offline enumeration of continuous L2/L3 training decisions."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Literal

from switchdoor_three_level.model import (
    ACTIONS,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    step,
)

from .contracts import ContractError, canonical_sha256
from .training import TransitionType


@dataclass(frozen=True, slots=True)
class EnumeratedDecision:
    """One real reachable state and its exact five one-step successors."""

    root_id: str
    level_id: Literal["L2", "L3"]
    mapping: Literal["same_color", "cross_color"]
    state_id: str
    current: WorldState
    successors: tuple[WorldState, WorldState, WorldState, WorldState, WorldState]
    successor_state_ids: tuple[str, str, str, str, str]
    transition_types: tuple[
        TransitionType,
        TransitionType,
        TransitionType,
        TransitionType,
        TransitionType,
    ]
    exact_remaining_costs: tuple[int, int, int, int, int]
    registered_dead_end_cost: int

    def receipt(self) -> dict[str, object]:
        """Return IDs/targets only; RGB, states and paths stay server-internal."""

        return {
            "root_id": self.root_id,
            "level_id": self.level_id,
            "mapping": self.mapping,
            "state_id": self.state_id,
            "successor_state_ids": list(self.successor_state_ids),
            "transition_types": list(self.transition_types),
            "exact_remaining_costs": list(self.exact_remaining_costs),
            "registered_dead_end_cost": self.registered_dead_end_cost,
        }


def _state_id(*, root_id: str, level_id: str, mapping: str, state: WorldState) -> str:
    return canonical_sha256(
        {
            "root_id": root_id,
            "level_id": level_id,
            "mapping": mapping,
            "public_state": state.to_dict(),
        }
    )


def _transition_type(
    current: WorldState,
    successor: WorldState,
    *,
    current_cost: int | None,
    successor_cost: int | None,
) -> TransitionType:
    # This order is registered in config/experiment.json.
    if successor.terminated:
        return "terminal"
    if successor == current:
        return "self_loop"
    if successor_cost is None:
        return "dead_end"
    if current_cost is None:
        raise ContractError("a dead-end state unexpectedly reaches a solvable successor")
    if successor_cost < current_cost:
        return "progress"
    if successor_cost == current_cost:
        return "neutral"
    return "regress"


def enumerate_level_decisions(
    *,
    root_id: str,
    level_id: Literal["L2", "L3"],
    spec: WorldSpec,
    mapping: Literal["same_color", "cross_color"],
) -> tuple[EnumeratedDecision, ...]:
    """Enumerate every public non-terminal state reachable under one rule."""

    if not root_id or level_id not in {"L2", "L3"}:
        raise ContractError("enumeration requires a registered root and level")
    rule = Rule(SwitchMapping(mapping))
    start = initial_state(spec)
    queue: deque[WorldState] = deque([start])
    seen = {start}
    successor_table: dict[WorldState, tuple[WorldState, ...]] = {}
    while queue:
        current = queue.popleft()
        if current.terminated:
            continue
        successors = tuple(step(spec, current, action, rule) for action in ACTIONS)
        successor_table[current] = successors
        for successor in successors:
            if successor not in seen:
                seen.add(successor)
                queue.append(successor)

    # Compute all exact shortest costs once on the finite public transition
    # graph.  Calling a fresh solver for every state/action would be exact but
    # needlessly quadratic over the 128 x 8 training panel.
    predecessors: dict[WorldState, set[WorldState]] = defaultdict(set)
    for current, successors in successor_table.items():
        for successor in successors:
            predecessors[successor].add(current)
    distances: dict[WorldState, int] = {state: 0 for state in seen if state.terminated}
    reverse_queue: deque[WorldState] = deque(distances)
    while reverse_queue:
        successor = reverse_queue.popleft()
        candidate_distance = distances[successor] + 1
        for predecessor in predecessors.get(successor, ()):
            previous = distances.get(predecessor)
            if previous is None or candidate_distance < previous:
                distances[predecessor] = candidate_distance
                reverse_queue.append(predecessor)
    initial_cost = distances.get(start)
    if initial_cost is None or initial_cost <= 0:
        raise ContractError("registered level is not solvable from its initial state")
    dead_end_cost = 3 * initial_cost

    decisions: list[EnumeratedDecision] = []
    for current, successors in successor_table.items():
        current_cost = distances.get(current)
        successor_costs = tuple(distances.get(value) for value in successors)
        targets = tuple(
            0 if value.terminated else (cost if cost is not None else dead_end_cost)
            for value, cost in zip(successors, successor_costs, strict=True)
        )
        kinds = tuple(
            _transition_type(
                current,
                value,
                current_cost=current_cost,
                successor_cost=cost,
            )
            for value, cost in zip(successors, successor_costs, strict=True)
        )
        state_id = _state_id(
            root_id=root_id,
            level_id=level_id,
            mapping=mapping,
            state=current,
        )
        successor_ids = tuple(
            _state_id(root_id=root_id, level_id=level_id, mapping=mapping, state=value)
            for value in successors
        )
        decisions.append(
            EnumeratedDecision(
                root_id=root_id,
                level_id=level_id,
                mapping=mapping,
                state_id=state_id,
                current=current,
                successors=successors,  # type: ignore[arg-type]
                successor_state_ids=successor_ids,  # type: ignore[arg-type]
                transition_types=kinds,  # type: ignore[arg-type]
                exact_remaining_costs=targets,  # type: ignore[arg-type]
                registered_dead_end_cost=dead_end_cost,
            )
        )
    if not decisions or len({row.state_id for row in decisions}) != len(decisions):
        raise ContractError("reachable-state enumeration is empty or duplicated")
    if any(len(row.successors) != len(ACTIONS) for row in decisions):
        raise ContractError("reachable-state decision lacks the five registered actions")
    return tuple(sorted(decisions, key=lambda row: row.state_id))


__all__ = ["EnumeratedDecision", "enumerate_level_decisions"]
