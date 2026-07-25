"""Shared dependency-free fixtures for the Switch-Door contract tests."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = EXPERIMENT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from switchdoor_mvp.contracts import Color, Position, WorldSpec  # noqa: E402
from switchdoor_mvp.protocol import load_protocol  # noqa: E402


def protocol_copy() -> dict[str, Any]:
    """Return a fresh mutable copy of the formally validated protocol."""

    return deepcopy(load_protocol())


def border_walls() -> frozenset[Position]:
    walls: set[Position] = set()
    for index in range(7):
        walls.update(
            {
                Position(0, index),
                Position(6, index),
                Position(index, 0),
                Position(index, 6),
            }
        )
    return frozenset(walls)


def simple_world() -> WorldSpec:
    """A hand-auditable world with the agent starting on the red switch."""

    return WorldSpec(
        walls=border_walls(),
        switches=(
            (Color.RED, Position(2, 2)),
            (Color.BLUE, Position(2, 3)),
        ),
        doors=(
            (Color.RED, Position(3, 2)),
            (Color.BLUE, Position(3, 3)),
        ),
        goal=Position(4, 4),
        agent_start=Position(2, 2),
    )
