"""Thin live episode wrapper that reuses the frozen v1 physics and renderer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from switchdoor_three_level.config import EXPECTED_ACTIONS
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    Action,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    status,
    step,
)
from switchdoor_three_level.render import render_rgb

from .contracts import ContractError


@dataclass(frozen=True, slots=True)
class PublicObservation:
    rgb_frame: bytes
    available_actions: tuple[str, ...]
    status: str
    previous_action: str | None


@dataclass(frozen=True, slots=True)
class StepResult:
    observation: PublicObservation
    level_done: bool
    episode_done: bool


class SpecEpisodeEnv:
    """Run three registered specs without exposing them through observations."""

    def __init__(self, specs: Sequence[WorldSpec], render_config: Mapping[str, Any] | None = None):
        if len(specs) != 3 or [spec.grid_size for spec in specs] != [7, 7, 11]:
            raise ContractError("an episode must contain registered 7x7, 7x7, 11x11 specs")
        for spec in specs:
            spec.validate()
        self._specs = tuple(specs)
        registered = load_environment_config()["render"]
        self._render = dict(registered if render_config is None else render_config)
        self._rule: Rule | None = None
        self._level_index: int | None = None
        self._state: WorldState | None = None
        self._previous_action: Action | None = None

    def reset(self, mapping: str | SwitchMapping) -> PublicObservation:
        try:
            self._rule = Rule.from_value(mapping)
        except (TypeError, ValueError) as error:
            raise ContractError("mapping must be same_color or cross_color") from error
        self._level_index = 0
        self._state = initial_state(self._specs[0])
        self._previous_action = None
        return self._observation()

    def step(self, action: str | Action) -> StepResult:
        self._require_started()
        assert self._state is not None and self._rule is not None
        if self._state.terminated:
            raise ContractError("advance the level before stepping after WIN")
        try:
            parsed = action if isinstance(action, Action) else Action(action)
        except (TypeError, ValueError) as error:
            raise ContractError(f"invalid action: {action!r}") from error
        self._state = step(self._current_spec(), self._state, parsed, self._rule)
        self._previous_action = parsed
        level_done = self._state.terminated
        episode_done = level_done and self._level_index == 2
        return StepResult(self._observation(), level_done, episode_done)

    def advance_level(self) -> PublicObservation:
        self._require_started()
        assert self._state is not None and self._level_index is not None
        if not self._state.terminated:
            raise ContractError("cannot advance an unfinished level")
        if self._level_index == 2:
            raise ContractError("cannot advance after the final level")
        self._level_index += 1
        self._state = initial_state(self._current_spec())
        self._previous_action = None
        return self._observation()

    @property
    def evaluator_level_index(self) -> int:
        """Runner-only bookkeeping; never part of a model observation."""

        self._require_started()
        assert self._level_index is not None
        return self._level_index

    def _current_spec(self) -> WorldSpec:
        self._require_started()
        assert self._level_index is not None
        return self._specs[self._level_index]

    def _require_started(self) -> None:
        if self._level_index is None or self._state is None or self._rule is None:
            raise ContractError("reset must be called before using the episode")

    def _observation(self) -> PublicObservation:
        self._require_started()
        assert self._state is not None
        return PublicObservation(
            rgb_frame=render_rgb(self._current_spec(), self._state, self._render),
            available_actions=tuple(EXPECTED_ACTIONS),
            status=status(self._state),
            previous_action=None if self._previous_action is None else self._previous_action.value,
        )
