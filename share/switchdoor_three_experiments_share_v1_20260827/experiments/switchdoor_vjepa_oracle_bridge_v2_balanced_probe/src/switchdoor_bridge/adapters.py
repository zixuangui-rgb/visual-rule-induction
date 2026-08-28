from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from switchdoor_oracle.model import (
    Color as OracleColor,
    WorldSpec as OracleSpec,
    WorldState as OracleState,
    validate_state as validate_oracle_state,
)
from visual_rule_baseline.core import (
    Color as RenderColor,
    Position as RenderPosition,
    WorldSpec as RenderSpec,
    WorldState as RenderState,
)
from visual_rule_baseline.renderer import render_png


class VisualStateError(ValueError):
    """A syntactically decoded probe result that is physically invalid."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class RenderedObservation:
    png: bytes
    raw_rgb: bytes


def oracle_spec_to_render_spec(spec: OracleSpec) -> RenderSpec:
    spec.validate()
    return RenderSpec(
        walls=frozenset(
            RenderPosition(row, col) for row, col in spec.walls
        ),
        switches=(
            (
                RenderColor.RED,
                RenderPosition(*spec.red_switch),
            ),
            (
                RenderColor.BLUE,
                RenderPosition(*spec.blue_switch),
            ),
        ),
        doors=(
            (
                RenderColor.RED,
                RenderPosition(*spec.red_door),
            ),
            (
                RenderColor.BLUE,
                RenderPosition(*spec.blue_door),
            ),
        ),
        goal=RenderPosition(*spec.goal),
        agent_start=RenderPosition(*spec.agent_start),
    )


def oracle_state_to_render_state(state: OracleState) -> RenderState:
    return RenderState(
        agent=RenderPosition(*state.agent),
        red_door_open=state.red_door_open,
        blue_door_open=state.blue_door_open,
        terminated=state.terminated,
    )


def render_true_observation(
    spec: OracleSpec,
    true_state: OracleState,
    *,
    renderer: str = "salient",
    resolution: int = 896,
) -> RenderedObservation:
    raw_rgb, png = render_png(
        oracle_spec_to_render_spec(spec),
        oracle_state_to_render_state(true_state),
        renderer=renderer,
        resolution=resolution,
    )
    return RenderedObservation(png=png, raw_rgb=raw_rgb)


def true_seven_fields(
    spec: OracleSpec,
    state: OracleState,
) -> dict[str, int]:
    def index(position: tuple[int, int]) -> int:
        return position[0] * spec.grid_size + position[1]

    return {
        "agent_position": index(state.agent),
        "red_switch_position": index(spec.red_switch),
        "blue_switch_position": index(spec.blue_switch),
        "red_door_position": index(spec.red_door),
        "red_door_state": int(state.red_door_open),
        "blue_door_position": index(spec.blue_door),
        "blue_door_state": int(state.blue_door_open),
    }


def _plain_int(
    predictions: Mapping[str, Any],
    key: str,
    *,
    lower: int,
    upper: int,
) -> int:
    value = predictions.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not lower <= value <= upper
    ):
        raise VisualStateError(
            "invalid_visual_state",
            f"{key} must be an integer in [{lower}, {upper}]",
        )
    return value


def prediction_to_oracle_state(
    spec: OracleSpec,
    predictions: Mapping[str, Any],
    *,
    public_terminated: bool,
) -> OracleState:
    """Convert only the three predeclared dynamic fields to Oracle state.

    Static probe predictions are deliberately ignored. The public terminal
    signal is shared by all four experimental conditions.
    """

    position_index = _plain_int(
        predictions,
        "agent_position",
        lower=0,
        upper=spec.grid_size * spec.grid_size - 1,
    )
    red_open = bool(
        _plain_int(predictions, "red_door_state", lower=0, upper=1)
    )
    blue_open = bool(
        _plain_int(predictions, "blue_door_state", lower=0, upper=1)
    )
    agent = divmod(position_index, spec.grid_size)

    if agent == spec.goal and not public_terminated:
        raise VisualStateError(
            "false_visual_terminal",
            "probe placed the agent on goal while public status is non-terminal",
        )
    if public_terminated and agent != spec.goal:
        raise VisualStateError(
            "missed_visual_terminal",
            "public status is terminal but probe did not place the agent on goal",
        )

    state = OracleState(
        agent=agent,
        red_door_open=red_open,
        blue_door_open=blue_open,
        terminated=public_terminated,
    )
    try:
        validate_oracle_state(spec, state)
    except ValueError as exc:
        raise VisualStateError("invalid_visual_state", str(exc)) from exc
    return state


def dynamic_correctness(
    spec: OracleSpec,
    true_state: OracleState,
    predictions: Mapping[str, Any],
) -> dict[str, bool]:
    truth = true_seven_fields(spec, true_state)
    fields = (
        "agent_position",
        "red_door_state",
        "blue_door_state",
    )
    result = {
        field: predictions.get(field) == truth[field] for field in fields
    }
    result["dynamic_exact"] = all(result.values())
    return result


def seven_field_correctness(
    spec: OracleSpec,
    true_state: OracleState,
    predictions: Mapping[str, Any],
) -> dict[str, bool]:
    truth = true_seven_fields(spec, true_state)
    result = {
        field: predictions.get(field) == value
        for field, value in truth.items()
    }
    result["state_exact"] = all(result.values())
    return result


def switch_context(
    spec: OracleSpec,
    true_state: OracleState,
    previous_true_state: OracleState | None,
) -> str:
    if (
        previous_true_state is not None
        and (
            previous_true_state.red_door_open != true_state.red_door_open
            or previous_true_state.blue_door_open != true_state.blue_door_open
        )
    ):
        return "after_door_change"
    if true_state.agent in {spec.red_switch, spec.blue_switch}:
        return "on_switch"
    if (
        previous_true_state is not None
        and previous_true_state.agent in {spec.red_switch, spec.blue_switch}
    ):
        return "just_left_switch"
    return "ordinary_cell"
