from __future__ import annotations

from collections import deque

from .model import ACTIONS, Action, Rule, WorldSpec, WorldState, step


def shortest_plan(
    spec: WorldSpec,
    start: WorldState,
    rule: Rule,
) -> tuple[Action, ...] | None:
    """Return a shortest action sequence to the goal using deterministic BFS."""

    if start.terminated:
        return ()

    frontier: deque[WorldState] = deque([start])
    predecessor: dict[WorldState, tuple[WorldState, Action] | None] = {
        start: None
    }

    while frontier:
        current = frontier.popleft()
        for action in ACTIONS:
            successor = step(spec, current, action, rule)
            if successor in predecessor:
                continue
            predecessor[successor] = (current, action)
            if successor.terminated:
                return _reconstruct(predecessor, successor)
            frontier.append(successor)
    return None


def _reconstruct(
    predecessor: dict[WorldState, tuple[WorldState, Action] | None],
    terminal: WorldState,
) -> tuple[Action, ...]:
    actions: list[Action] = []
    current = terminal
    while predecessor[current] is not None:
        previous, action = predecessor[current]  # type: ignore[misc]
        actions.append(action)
        current = previous
    actions.reverse()
    return tuple(actions)

