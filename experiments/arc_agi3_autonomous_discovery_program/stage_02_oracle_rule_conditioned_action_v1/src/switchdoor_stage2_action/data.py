"""Deterministic Stage 2 roots, paired decisions, and data audits.

This module is intentionally model- and renderer-agnostic.  It produces exact
private traces which a runner can render to RGB.  Only :class:`ModelInput`
payloads may be passed to a model.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from visual_rule_baseline.core import (
    ALL_RULES,
    RULE_BY_ID,
    Action,
    Color,
    Position,
    RuleConfig,
    WorldSpec,
    WorldState,
)

from . import PROTOCOL_ID
from .contracts import (
    CANONICAL_ACTIONS,
    ContractError,
    GoalSpec,
    ModelInput,
    canonical_json,
    loads_json,
    require_exact_keys,
)
from .planning import (
    TaskState,
    action_value_table,
    optimal_first_action_set,
    public_statuses,
    replay_task,
    shortest_task_plan,
    task_success,
)

PANELS = (
    "mapping_direct",
    "response_direct",
    "history_direct",
    "neutral_specificity",
)
DECISIONS_PER_PANEL = 4
DECISIONS_PER_ROOT = len(PANELS) * DECISIONS_PER_PANEL
EPISODES_PER_ROOT = 4
DEFAULT_SPLIT_ORDER = ("preflight", "train", "dev", "confirmation")


def _sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _opaque_frame_id(spec: WorldSpec, state: WorldState) -> str:
    return "frame_" + _sha256({"world": spec.to_dict(), "state": state.to_dict()})


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """One paired decision endpoint, including scorer-only private facts."""

    sample_id: str
    root_id: str
    split: str
    panel: str
    pair_id: str
    endpoint: str
    spec_role: str
    spec: WorldSpec
    goal: GoalSpec
    rule: RuleConfig
    prefix_actions: tuple[Action, ...]
    trace: tuple[TaskState, ...]
    optimal_actions: tuple[Action, ...]
    action_values: tuple[tuple[Action, int | None], ...]

    def __post_init__(self) -> None:
        if self.panel not in PANELS or self.endpoint not in {"left", "right"}:
            raise ContractError("decision panel or endpoint differs")
        if self.rule not in ALL_RULES:
            raise ContractError("decision uses a non-canonical rule")
        if len(self.trace) != len(self.prefix_actions) + 1 or not self.trace:
            raise ContractError("decision trace does not match its causal prefix")
        if len(self.optimal_actions) != 1:
            raise ContractError("registered decisions require one unique optimal action")
        if tuple(action for action, _ in self.action_values) != tuple(Action):
            # Enum iteration follows the one shared five-action definition.
            raise ContractError("decision action-value table is incomplete or reordered")
        if not all(isinstance(value, int) or value is None for _, value in self.action_values):
            raise ContractError("decision action values contain an invalid value")

    @property
    def current(self) -> TaskState:
        return self.trace[-1]

    @property
    def target_action(self) -> Action:
        return self.optimal_actions[0]

    def default_frame_ids(self) -> tuple[str, ...]:
        """Return deterministic placeholders; a renderer may replace them by PNG IDs."""

        return tuple(_opaque_frame_id(self.spec, state.world) for state in self.trace)

    def model_input(self, frame_ids: Sequence[str] | None = None) -> ModelInput:
        ids = self.default_frame_ids() if frame_ids is None else tuple(frame_ids)
        return ModelInput(
            frame_ids=ids,
            actions=self.prefix_actions,
            statuses_after=public_statuses(self.trace),
            rule=self.rule,
            goal=self.goal,
        )

    def to_private_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "root_id": self.root_id,
            "split": self.split,
            "panel": self.panel,
            "pair_id": self.pair_id,
            "endpoint": self.endpoint,
            "spec_role": self.spec_role,
            "world_spec": self.spec.to_dict(),
            "goal": self.goal.to_payload(),
            "private_rule_class": self.rule.config_id.value,
            "transition_rule": self.rule.public_dict(),
            "prefix_actions": [action.value for action in self.prefix_actions],
            "history_task_states": [state.to_private_dict() for state in self.trace],
            "optimal_actions": [action.value for action in self.optimal_actions],
            "action_recovery_costs": {action.value: value for action, value in self.action_values},
            "model_input": self.model_input().to_payload(),
        }

    @classmethod
    def from_private_dict(
        cls,
        value: Mapping[str, Any],
        *,
        max_actions: int,
    ) -> DecisionRecord:
        """Load a record while recomputing every teacher-derived field."""

        require_exact_keys(
            value,
            {
                "sample_id",
                "root_id",
                "split",
                "panel",
                "pair_id",
                "endpoint",
                "spec_role",
                "world_spec",
                "goal",
                "private_rule_class",
                "transition_rule",
                "prefix_actions",
                "history_task_states",
                "optimal_actions",
                "action_recovery_costs",
                "model_input",
            },
            label="private decision record",
        )
        strings: dict[str, str] = {}
        for key in (
            "sample_id",
            "root_id",
            "split",
            "panel",
            "pair_id",
            "endpoint",
            "spec_role",
            "private_rule_class",
        ):
            raw = value[key]
            if not isinstance(raw, str) or not raw:
                raise ContractError(f"decision {key} must be non-empty text")
            strings[key] = raw
        world_spec = value["world_spec"]
        goal_payload = value["goal"]
        rule_value = value["transition_rule"]
        if not isinstance(world_spec, Mapping):
            raise ContractError("decision world_spec must be an object")
        if not isinstance(goal_payload, Mapping):
            raise ContractError("decision goal must be an object")
        if not isinstance(rule_value, Mapping):
            raise ContractError("decision transition_rule must be an object")
        try:
            spec = WorldSpec.from_mapping(world_spec)
            goal = GoalSpec.from_payload(goal_payload)
            rule = RuleConfig.from_public_mapping(rule_value)
        except (TypeError, ValueError) as exc:
            raise ContractError("decision spec, goal, or rule is invalid") from exc
        if rule.config_id.value != strings["private_rule_class"]:
            raise ContractError("private rule class disagrees with rule factors")
        raw_actions = value["prefix_actions"]
        if not isinstance(raw_actions, list):
            raise ContractError("decision prefix_actions must be a list")
        try:
            prefix = tuple(Action(action) for action in raw_actions)
        except (TypeError, ValueError) as exc:
            raise ContractError("decision prefix contains an unsupported action") from exc

        trace = replay_task(spec, goal, rule, prefix)
        optimal = optimal_first_action_set(
            spec,
            goal,
            rule,
            start=trace[-1],
            max_actions=max_actions,
        )
        values = action_value_table(
            spec,
            goal,
            rule,
            start=trace[-1],
            max_actions=max_actions,
        )
        record = cls(
            sample_id=strings["sample_id"],
            root_id=strings["root_id"],
            split=strings["split"],
            panel=strings["panel"],
            pair_id=strings["pair_id"],
            endpoint=strings["endpoint"],
            spec_role=strings["spec_role"],
            spec=spec,
            goal=goal,
            rule=rule,
            prefix_actions=prefix,
            trace=trace,
            optimal_actions=optimal,
            action_values=tuple(values.items()),
        )
        expected_sample_id = (
            "s2decision_" + _sha256({"pair_id": record.pair_id, "endpoint": record.endpoint})[:24]
        )
        if record.sample_id != expected_sample_id:
            raise ContractError("decision sample_id does not match pair identity")
        if not record.pair_id.startswith(f"{record.root_id}:{record.panel}:"):
            raise ContractError("decision pair_id does not match root and panel")
        recomputed = record.to_private_dict()
        # Compare every stored derivative.  Source fields have already passed
        # strict parsers, so equality here also rejects extra nested fields.
        if dict(value) != recomputed:
            differing = sorted(key for key in recomputed if value.get(key) != recomputed[key])
            raise ContractError(
                f"stored decision derivatives differ from recomputation: {differing}"
            )
        return record


@dataclass(frozen=True, slots=True)
class EpisodeScenario:
    """One natural response episode for closed-loop evaluation."""

    episode_id: str
    root_id: str
    split: str
    spec_role: str
    spec: WorldSpec
    goal: GoalSpec
    rule: RuleConfig
    gold_plan: tuple[Action, ...]

    def __post_init__(self) -> None:
        if self.rule not in ALL_RULES or not self.gold_plan:
            raise ContractError("natural response episode lacks a rule or gold plan")
        final = replay_task(self.spec, self.goal, self.rule, self.gold_plan)[-1]
        if not task_success(final, self.goal):
            raise ContractError("natural response gold plan does not reach its objective")

    def initial_model_input(self, frame_id: str | None = None) -> ModelInput:
        initial = WorldState(agent=self.spec.agent_start)
        return ModelInput(
            frame_ids=(frame_id or _opaque_frame_id(self.spec, initial),),
            actions=(),
            statuses_after=(),
            rule=self.rule,
            goal=self.goal,
        )

    def to_private_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "root_id": self.root_id,
            "split": self.split,
            "spec_role": self.spec_role,
            "world_spec": self.spec.to_dict(),
            "goal": self.goal.to_payload(),
            "private_rule_class": self.rule.config_id.value,
            "transition_rule": self.rule.public_dict(),
            "gold_plan": [action.value for action in self.gold_plan],
            "gold_action_count": len(self.gold_plan),
            "initial_model_input": self.initial_model_input().to_payload(),
        }

    @classmethod
    def from_private_dict(
        cls,
        value: Mapping[str, Any],
        *,
        max_actions: int,
    ) -> EpisodeScenario:
        """Load a natural episode and independently recover its exact plan."""

        require_exact_keys(
            value,
            {
                "episode_id",
                "root_id",
                "split",
                "spec_role",
                "world_spec",
                "goal",
                "private_rule_class",
                "transition_rule",
                "gold_plan",
                "gold_action_count",
                "initial_model_input",
            },
            label="private episode scenario",
        )
        strings: dict[str, str] = {}
        for key in (
            "episode_id",
            "root_id",
            "split",
            "spec_role",
            "private_rule_class",
        ):
            raw = value[key]
            if not isinstance(raw, str) or not raw:
                raise ContractError(f"episode {key} must be non-empty text")
            strings[key] = raw
        world_spec = value["world_spec"]
        goal_payload = value["goal"]
        rule_value = value["transition_rule"]
        if not all(isinstance(item, Mapping) for item in (world_spec, goal_payload, rule_value)):
            raise ContractError("episode spec, goal, and rule must be objects")
        try:
            spec = WorldSpec.from_mapping(world_spec)
            goal = GoalSpec.from_payload(goal_payload)
            rule = RuleConfig.from_public_mapping(rule_value)
        except (TypeError, ValueError) as exc:
            raise ContractError("episode spec, goal, or rule is invalid") from exc
        if rule.config_id.value != strings["private_rule_class"]:
            raise ContractError("episode private rule class disagrees with factors")
        plan = shortest_task_plan(spec, goal, rule, max_actions=max_actions)
        if plan is None or not plan:
            raise ContractError("episode has no exact plan within the registered cap")
        episode = cls(
            episode_id=strings["episode_id"],
            root_id=strings["root_id"],
            split=strings["split"],
            spec_role=strings["spec_role"],
            spec=spec,
            goal=goal,
            rule=rule,
            gold_plan=plan,
        )
        expected_episode_id = (
            "s2episode_" + _sha256({"root_id": episode.root_id, "rule": rule.public_dict()})[:24]
        )
        if episode.episode_id != expected_episode_id:
            raise ContractError("episode_id does not match root and rule")
        recomputed = episode.to_private_dict()
        if dict(value) != recomputed:
            differing = sorted(key for key in recomputed if value.get(key) != recomputed[key])
            raise ContractError(
                f"stored episode derivatives differ from recomputation: {differing}"
            )
        return episode


@dataclass(frozen=True, slots=True)
class RootBundle:
    root_id: str
    split: str
    split_role: str
    root_index: int
    candidate_index: int
    specs: Mapping[str, WorldSpec]
    orbit_hashes: Mapping[str, str]
    decisions: tuple[DecisionRecord, ...]
    episodes: tuple[EpisodeScenario, ...]


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    roots: tuple[RootBundle, ...]
    audit: Mapping[str, Any]

    @property
    def decisions(self) -> tuple[DecisionRecord, ...]:
        return tuple(record for root in self.roots for record in root.decisions)

    @property
    def episodes(self) -> tuple[EpisodeScenario, ...]:
        return tuple(episode for root in self.roots for episode in root.episodes)


def _border_walls() -> set[Position]:
    return {
        Position(row, col) for row in range(7) for col in range(7) if row in {0, 6} or col in {0, 6}
    }


def _interior() -> tuple[Position, ...]:
    return tuple(Position(row, col) for row in range(1, 6) for col in range(1, 6))


def _spec(
    *,
    walls: Iterable[Position],
    red_switch: Position,
    blue_switch: Position,
    red_door: Position,
    blue_door: Position,
    goal: Position,
    start: Position,
) -> WorldSpec:
    return WorldSpec(
        walls=frozenset(walls),
        switches=((Color.RED, red_switch), (Color.BLUE, blue_switch)),
        doors=((Color.RED, red_door), (Color.BLUE, blue_door)),
        goal=goal,
        agent_start=start,
    )


def _sample_mapping_spec(rng: random.Random, target: Color) -> WorldSpec:
    """Two rooms; the target-colour door is their only crossing."""

    vertical = bool(rng.randrange(2))
    line = rng.choice((2, 3, 4))
    gap = rng.randint(1, 5)
    barrier = {
        Position(index, line) if vertical else Position(line, index)
        for index in range(1, 6)
        if index != gap
    }
    target_door = Position(gap, line) if vertical else Position(line, gap)
    near = [cell for cell in _interior() if (cell.col < line if vertical else cell.row < line)]
    far = [cell for cell in _interior() if (cell.col > line if vertical else cell.row > line)]
    if len(near) < 4 or not far:
        raise ContractError("mapping template produced an undersized room")

    # Align the two switches so the cross-mapping route has one first move.
    aligned_groups: list[list[Position]] = []
    for coordinate in range(1, 6):
        group = [
            cell
            for cell in near
            if (cell.col == coordinate if vertical else cell.row == coordinate)
        ]
        if len(group) >= 2:
            aligned_groups.append(group)
    if not aligned_groups:
        raise ContractError("mapping template has no aligned switch locations")
    start, other_switch = rng.sample(rng.choice(aligned_groups), 2)
    goal = rng.choice(far)
    occupied = {start, other_switch, target_door, goal}
    other_door = rng.choice([cell for cell in near if cell not in occupied])
    occupied.add(other_door)
    direct_segment = (
        {
            Position(row, start.col)
            for row in range(min(start.row, other_switch.row), max(start.row, other_switch.row) + 1)
        }
        if start.col == other_switch.col
        else {
            Position(start.row, col)
            for col in range(min(start.col, other_switch.col), max(start.col, other_switch.col) + 1)
        }
    )
    wall_candidates = [cell for cell in near if cell not in occupied and cell not in direct_segment]
    internal_walls = set(rng.sample(wall_candidates, min(len(wall_candidates), rng.randint(0, 2))))
    switches = {target: start, target.other: other_switch}
    doors = {target: target_door, target.other: other_door}
    return _spec(
        walls=_border_walls() | barrier | internal_walls,
        red_switch=switches[Color.RED],
        blue_switch=switches[Color.BLUE],
        red_door=doors[Color.RED],
        blue_door=doors[Color.BLUE],
        goal=goal,
        start=start,
    )


def _sample_response_spec(rng: random.Random, focal: Color) -> WorldSpec:
    """Place goal and other switch on opposite sides of the focal switch."""

    vertical = bool(rng.randrange(2))
    line = rng.randint(1, 5)
    focal_axis = rng.choice((2, 3, 4))
    lower = rng.choice(tuple(range(1, focal_axis)))
    upper = rng.choice(tuple(range(focal_axis + 1, 6)))
    if rng.randrange(2):
        other_axis, goal_axis = lower, upper
    else:
        other_axis, goal_axis = upper, lower

    def point(axis: int) -> Position:
        return Position(axis, line) if vertical else Position(line, axis)

    focal_switch = point(focal_axis)
    other_switch = point(other_axis)
    goal = point(goal_axis)
    occupied = {focal_switch, other_switch, goal}
    off_axis = [
        cell
        for cell in _interior()
        if cell not in occupied and (cell.col != line if vertical else cell.row != line)
    ]
    red_door, blue_door = rng.sample(off_axis, 2)
    occupied.update((red_door, blue_door))
    wall_candidates = [cell for cell in off_axis if cell not in occupied]
    internal_walls = set(rng.sample(wall_candidates, min(len(wall_candidates), rng.randint(0, 2))))
    switches = {focal: focal_switch, focal.other: other_switch}
    return _spec(
        walls=_border_walls() | internal_walls,
        red_switch=switches[Color.RED],
        blue_switch=switches[Color.BLUE],
        red_door=red_door,
        blue_door=blue_door,
        goal=goal,
        start=focal_switch,
    )


def _transform(position: Position, transform_index: int) -> Position:
    row, col = position.row, position.col
    for _ in range(transform_index % 4):
        row, col = col, 6 - row
    if transform_index >= 4:
        col = 6 - col
    return Position(row, col)


def _transform_spec(spec: WorldSpec, transform_index: int) -> WorldSpec:
    switches = {color: _transform(position, transform_index) for color, position in spec.switches}
    doors = {color: _transform(position, transform_index) for color, position in spec.doors}
    return _spec(
        walls=(_transform(position, transform_index) for position in spec.walls),
        red_switch=switches[Color.RED],
        blue_switch=switches[Color.BLUE],
        red_door=doors[Color.RED],
        blue_door=doors[Color.BLUE],
        goal=_transform(spec.goal, transform_index),
        start=_transform(spec.agent_start, transform_index),
    )


def semantic_orbit_hash(spec: WorldSpec) -> str:
    """Hash the D4-canonical semantic layout, preserving object colours."""

    representatives = [canonical_json(_transform_spec(spec, index).to_dict()) for index in range(8)]
    return hashlib.sha256(min(representatives).encode("utf-8")).hexdigest()


def _required_door_goal(
    rule: RuleConfig,
    focal_switch: Color,
    *,
    minimum_focal_interactions: int = 0,
    exact_total: int | None = None,
) -> GoalSpec:
    target = rule.target_door(focal_switch)
    minima = {Color.RED: 0, Color.BLUE: 0}
    minima[focal_switch] = minimum_focal_interactions
    required = {Color.RED: None, Color.BLUE: None}
    required[target] = True
    return GoalSpec(
        minimum_red_interactions=minima[Color.RED],
        minimum_blue_interactions=minima[Color.BLUE],
        exact_total_switch_interactions=exact_total,
        require_red_open=required[Color.RED],
        require_blue_open=required[Color.BLUE],
    )


def _make_decision(
    *,
    root_id: str,
    split: str,
    panel: str,
    pair_index: int,
    endpoint: str,
    spec_role: str,
    spec: WorldSpec,
    goal: GoalSpec,
    rule: RuleConfig,
    prefix_actions: Sequence[Action],
    max_actions: int,
) -> DecisionRecord:
    actions = tuple(prefix_actions)
    trace = replay_task(spec, goal, rule, actions)
    if trace[-1].world.terminated:
        raise ContractError("a registered decision prefix already terminated")
    optimal = optimal_first_action_set(
        spec,
        goal,
        rule,
        start=trace[-1],
        max_actions=max_actions,
    )
    values = action_value_table(
        spec,
        goal,
        rule,
        start=trace[-1],
        max_actions=max_actions,
    )
    pair_id = f"{root_id}:{panel}:{pair_index}"
    sample_id = "s2decision_" + _sha256({"pair_id": pair_id, "endpoint": endpoint})[:24]
    return DecisionRecord(
        sample_id=sample_id,
        root_id=root_id,
        split=split,
        panel=panel,
        pair_id=pair_id,
        endpoint=endpoint,
        spec_role=spec_role,
        spec=spec,
        goal=goal,
        rule=rule,
        prefix_actions=actions,
        trace=trace,
        optimal_actions=optimal,
        action_values=tuple(values.items()),
    )


def _make_pair(
    *,
    root_id: str,
    split: str,
    panel: str,
    pair_index: int,
    spec_role: str,
    spec: WorldSpec,
    goal_left: GoalSpec,
    goal_right: GoalSpec,
    rule_left: RuleConfig,
    rule_right: RuleConfig,
    prefix_left: Sequence[Action],
    prefix_right: Sequence[Action],
    max_actions: int,
) -> tuple[DecisionRecord, DecisionRecord]:
    return (
        _make_decision(
            root_id=root_id,
            split=split,
            panel=panel,
            pair_index=pair_index,
            endpoint="left",
            spec_role=spec_role,
            spec=spec,
            goal=goal_left,
            rule=rule_left,
            prefix_actions=prefix_left,
            max_actions=max_actions,
        ),
        _make_decision(
            root_id=root_id,
            split=split,
            panel=panel,
            pair_index=pair_index,
            endpoint="right",
            spec_role=spec_role,
            spec=spec,
            goal=goal_right,
            rule=rule_right,
            prefix_actions=prefix_right,
            max_actions=max_actions,
        ),
    )


def _build_decisions(
    *,
    root_id: str,
    split: str,
    mapping_spec: WorldSpec,
    response_spec: WorldSpec,
    focal_switch: Color,
    max_actions: int,
) -> tuple[DecisionRecord, ...]:
    records: list[DecisionRecord] = []
    reach_goal = GoalSpec()

    # Two mapping edges, holding the response field fixed.
    for pair_index, (left_id, right_id) in enumerate((("C0", "C2"), ("C1", "C3"))):
        records.extend(
            _make_pair(
                root_id=root_id,
                split=split,
                panel="mapping_direct",
                pair_index=pair_index,
                spec_role="mapping",
                spec=mapping_spec,
                goal_left=reach_goal,
                goal_right=reach_goal,
                rule_left=RULE_BY_ID[left_id],
                rule_right=RULE_BY_ID[right_id],
                prefix_left=(),
                prefix_right=(),
                max_actions=max_actions,
            )
        )

    # One shared, rule-neutral first interaction.  The exact-total objective
    # makes INTERACT optimal under open_only and movement to the other switch
    # necessary under toggle.
    for pair_index, (left_id, right_id) in enumerate((("C0", "C1"), ("C2", "C3"))):
        left_rule, right_rule = RULE_BY_ID[left_id], RULE_BY_ID[right_id]
        response_goal = _required_door_goal(
            left_rule,
            focal_switch,
            exact_total=2,
        )
        records.extend(
            _make_pair(
                root_id=root_id,
                split=split,
                panel="response_direct",
                pair_index=pair_index,
                spec_role="response",
                spec=response_spec,
                goal_left=response_goal,
                goal_right=response_goal,
                rule_left=left_rule,
                rule_right=right_rule,
                prefix_left=(Action.INTERACT,),
                prefix_right=(Action.INTERACT,),
                max_actions=max_actions,
            )
        )

    # Same rule, goal, and current RGB; only the reconstructible history count
    # differs (one versus two idempotent interactions).
    for pair_index, rule_id in enumerate(("C0", "C2")):
        rule = RULE_BY_ID[rule_id]
        history_goal = _required_door_goal(
            rule,
            focal_switch,
            minimum_focal_interactions=2,
        )
        records.extend(
            _make_pair(
                root_id=root_id,
                split=split,
                panel="history_direct",
                pair_index=pair_index,
                spec_role="response",
                spec=response_spec,
                goal_left=history_goal,
                goal_right=history_goal,
                rule_left=rule,
                rule_right=rule,
                prefix_left=(Action.INTERACT,),
                prefix_right=(Action.INTERACT, Action.INTERACT),
                max_actions=max_actions,
            )
        )

    # Response-field flips must not perturb a one-interaction mapping task.
    for pair_index, (left_id, right_id) in enumerate((("C0", "C1"), ("C2", "C3"))):
        records.extend(
            _make_pair(
                root_id=root_id,
                split=split,
                panel="neutral_specificity",
                pair_index=pair_index,
                spec_role="mapping",
                spec=mapping_spec,
                goal_left=reach_goal,
                goal_right=reach_goal,
                rule_left=RULE_BY_ID[left_id],
                rule_right=RULE_BY_ID[right_id],
                prefix_left=(),
                prefix_right=(),
                max_actions=max_actions,
            )
        )
    return tuple(records)


def _build_episodes(
    *,
    root_id: str,
    split: str,
    response_spec: WorldSpec,
    max_actions: int,
) -> tuple[EpisodeScenario, ...]:
    goal = GoalSpec(
        minimum_red_interactions=2,
        minimum_blue_interactions=2,
        require_red_open=True,
        require_blue_open=True,
    )
    episodes: list[EpisodeScenario] = []
    for rule in ALL_RULES:
        plan = shortest_task_plan(
            response_spec,
            goal,
            rule,
            max_actions=max_actions,
        )
        if plan is None or not plan:
            raise ContractError("natural response scenario has no plan within its cap")
        episode_id = "s2episode_" + _sha256({"root_id": root_id, "rule": rule.public_dict()})[:24]
        episodes.append(
            EpisodeScenario(
                episode_id=episode_id,
                root_id=root_id,
                split=split,
                spec_role="response",
                spec=response_spec,
                goal=goal,
                rule=rule,
                gold_plan=plan,
            )
        )
    return tuple(episodes)


def _assert_same_world_history(left: DecisionRecord, right: DecisionRecord) -> None:
    if left.prefix_actions != right.prefix_actions:
        raise ContractError("rule twins do not share the same action prefix")
    left_worlds = tuple(state.world for state in left.trace)
    right_worlds = tuple(state.world for state in right.trace)
    if left_worlds != right_worlds:
        raise ContractError("rule twins do not share the same RGB-equivalent history")
    if left.trace != right.trace:
        raise ContractError("rule twins do not share the same reconstructed progress")
    if left.default_frame_ids() != right.default_frame_ids():
        raise ContractError("rule twins do not resolve to identical frame identities")


def audit_root(root: RootBundle) -> dict[str, Any]:
    if set(root.specs) != {"mapping", "response"} or set(root.orbit_hashes) != set(root.specs):
        raise ContractError("root bundled-layout roles differ")
    recomputed_orbits = {role: semantic_orbit_hash(spec) for role, spec in root.specs.items()}
    if dict(root.orbit_hashes) != recomputed_orbits:
        raise ContractError("stored semantic orbit hashes differ from bundled layouts")
    if len(set(recomputed_orbits.values())) != len(recomputed_orbits):
        raise ContractError("root bundled layouts share one semantic orbit")
    if len(root.decisions) != DECISIONS_PER_ROOT:
        raise ContractError("root decision denominator differs from 16")
    if len(root.episodes) != EPISODES_PER_ROOT:
        raise ContractError("root natural-episode denominator differs from four")
    unique_public_inputs = {
        canonical_json(record.model_input().to_payload()) for record in root.decisions
    }
    if len(unique_public_inputs) != 12:
        raise ContractError("root public-input repeat structure differs from 12 unique cells")
    counts = Counter(record.panel for record in root.decisions)
    if counts != Counter({panel: DECISIONS_PER_PANEL for panel in PANELS}):
        raise ContractError("root panel balance differs")
    action_classes = Counter(
        "INTERACT" if record.target_action is Action.INTERACT else "MOVE"
        for record in root.decisions
    )
    if action_classes != Counter({"INTERACT": 8, "MOVE": 8}):
        raise ContractError("root gold action-class blocking differs")
    if any(
        record.root_id != root.root_id or record.split != root.split for record in root.decisions
    ):
        raise ContractError("decision identity disagrees with its root")
    if any(
        episode.root_id != root.root_id or episode.split != root.split for episode in root.episodes
    ):
        raise ContractError("episode identity disagrees with its root")
    expected_role_by_panel = {
        "mapping_direct": "mapping",
        "response_direct": "response",
        "history_direct": "response",
        "neutral_specificity": "mapping",
    }
    for record in root.decisions:
        expected_role = expected_role_by_panel[record.panel]
        if record.spec_role != expected_role or record.spec != root.specs[expected_role]:
            raise ContractError("decision world is not bound to its bundled-layout role")
    if any(
        episode.spec_role != "response" or episode.spec != root.specs["response"]
        for episode in root.episodes
    ):
        raise ContractError("natural episode is not bound to the response layout")

    by_pair: dict[str, list[DecisionRecord]] = defaultdict(list)
    for record in root.decisions:
        by_pair[record.pair_id].append(record)
        record.model_input().to_payload()  # includes the public/private firewall.
    if len(by_pair) != DECISIONS_PER_ROOT // 2:
        raise ContractError("root pair denominator differs")

    for pair in by_pair.values():
        if len(pair) != 2 or {record.endpoint for record in pair} != {"left", "right"}:
            raise ContractError("each pair must contain one left and one right endpoint")
        left = next(record for record in pair if record.endpoint == "left")
        right = next(record for record in pair if record.endpoint == "right")
        if left.spec != right.spec:
            raise ContractError("paired endpoints use different worlds")
        left_public = left.model_input().to_payload()
        right_public = right.model_input().to_payload()
        if left.panel in {
            "mapping_direct",
            "response_direct",
            "neutral_specificity",
        }:
            if left.goal != right.goal:
                raise ContractError("rule twins use different public goals")
            _assert_same_world_history(left, right)
            if {key: value for key, value in left_public.items() if key != "transition_rule"} != {
                key: value for key, value in right_public.items() if key != "transition_rule"
            }:
                raise ContractError("rule twins differ outside TransitionRule")
        if left.panel == "mapping_direct":
            if (
                left.rule.door_response is not right.rule.door_response
                or left.rule.switch_mapping is right.rule.switch_mapping
                or left.target_action is right.target_action
            ):
                raise ContractError("mapping-direct pair is not a singleton-different edge")
        elif left.panel == "response_direct":
            if (
                left.rule.switch_mapping is not right.rule.switch_mapping
                or left.rule.door_response is right.rule.door_response
                or left.target_action is right.target_action
            ):
                raise ContractError("response-direct pair is not a singleton-different edge")
        elif left.panel == "history_direct":
            if (
                left.rule is not right.rule
                or left.goal != right.goal
                or left.current.world != right.current.world
                or left.prefix_actions == right.prefix_actions
                or left.target_action is right.target_action
            ):
                raise ContractError("history-direct pair differs outside causal history")
            for key in (
                "current_frame",
                "transition_rule",
                "goal",
                "candidate_actions",
            ):
                if left_public[key] != right_public[key]:
                    raise ContractError(
                        f"history-direct public field differs outside history: {key}"
                    )
            if left_public["history"] == right_public["history"]:
                raise ContractError("history-direct public histories are identical")
        elif left.panel == "neutral_specificity" and (
            left.rule.switch_mapping is not right.rule.switch_mapping
            or left.rule.door_response is right.rule.door_response
            or left.target_action is not right.target_action
        ):
            raise ContractError("neutral pair lacks response-flip specificity")

    for episode in root.episodes:
        episode.initial_model_input().to_payload()
    return {
        "root_id": root.root_id,
        "split": root.split,
        "decisions": len(root.decisions),
        "episodes": len(root.episodes),
        "unique_public_inputs": len(unique_public_inputs),
        "panels": dict(sorted(counts.items())),
        "gold_action_classes": dict(sorted(action_classes.items())),
    }


def _candidate_root(
    *,
    split: str,
    split_role: str,
    root_index: int,
    candidate_index: int,
    split_seed: int,
    max_actions: int,
    seen_orbits: set[str],
) -> RootBundle:
    rng = random.Random(split_seed + candidate_index * 1_000_003)
    # Registered split sizes are multiples of four, giving exact colour balance.
    target = Color.RED if root_index % 2 == 0 else Color.BLUE
    focal = Color.RED if (root_index // 2) % 2 == 0 else Color.BLUE
    mapping_spec = _sample_mapping_spec(rng, target)
    response_spec = _sample_response_spec(rng, focal)
    orientation = rng.randrange(8)
    mapping_spec = _transform_spec(mapping_spec, orientation)
    response_spec = _transform_spec(response_spec, orientation)
    specs = {"mapping": mapping_spec, "response": response_spec}
    orbit_hashes = {role: semantic_orbit_hash(spec) for role, spec in specs.items()}
    if len(set(orbit_hashes.values())) != len(orbit_hashes):
        raise ContractError("one root repeats a semantic layout orbit")
    if set(orbit_hashes.values()) & seen_orbits:
        raise ContractError("candidate root overlaps an admitted or reserved orbit")
    identity = _sha256(
        {
            "protocol": PROTOCOL_ID,
            "split": split,
            "seed": split_seed,
            "root_index": root_index,
            "candidate_index": candidate_index,
            "orbit_hashes": orbit_hashes,
        }
    )
    root_id = f"s2root_{identity[:24]}"
    decisions = _build_decisions(
        root_id=root_id,
        split=split,
        mapping_spec=mapping_spec,
        response_spec=response_spec,
        focal_switch=focal,
        max_actions=max_actions,
    )
    episodes = _build_episodes(
        root_id=root_id,
        split=split,
        response_spec=response_spec,
        max_actions=max_actions,
    )
    root = RootBundle(
        root_id=root_id,
        split=split,
        split_role=split_role,
        root_index=root_index,
        candidate_index=candidate_index,
        specs=specs,
        orbit_hashes=orbit_hashes,
        decisions=decisions,
        episodes=episodes,
    )
    audit_root(root)
    return root


def _design(config: Mapping[str, Any]) -> tuple[Mapping[str, Any], int]:
    sources = config.get("scientific_sources")
    if not isinstance(sources, Mapping):
        raise ContractError("config.scientific_sources must be an object")
    if sources.get("physics") != "visual_rule_baseline.core.step":
        raise ContractError("config physics differs from the imported source of truth")
    rule_schema = sources.get("rule_schema")
    if not isinstance(rule_schema, Mapping) or rule_schema != {
        "switch_mapping": ["same_color", "cross_color"],
        "door_response": ["open_only", "toggle"],
        "model_visible_rule_id": False,
    }:
        raise ContractError("config transition-rule schema differs from the generator")
    if tuple(sources.get("actions", ())) != CANONICAL_ACTIONS:
        raise ContractError("config canonical action order differs from the generator")
    design = config.get("design")
    if not isinstance(design, Mapping):
        raise ContractError("config.design must be an object")
    if design.get("decisions_per_root") != DECISIONS_PER_ROOT:
        raise ContractError("config must register exactly 16 decisions per root")
    if design.get("unique_public_inputs_per_root") != 12:
        raise ContractError("config must register 12 unique public inputs per root")
    panels = design.get("decision_panels")
    if not isinstance(panels, Mapping) or set(panels) != set(PANELS):
        raise ContractError("config decision panel set differs from the generator")
    for panel in PANELS:
        entry = panels[panel]
        if not isinstance(entry, Mapping) or entry.get("records_per_root") != DECISIONS_PER_PANEL:
            raise ContractError(f"config decision denominator differs for {panel}")
    episode_panel = design.get("episode_panel")
    if not isinstance(episode_panel, Mapping):
        raise ContractError("config.design.episode_panel must be an object")
    if episode_panel.get("scenarios_per_root") != EPISODES_PER_ROOT:
        raise ContractError("config must register four natural episodes per root")
    if episode_panel.get("goal") != (
        "interact with each switch at least twice, finish with both doors open and reach the goal"
    ):
        raise ContractError("config natural response goal differs from the generator")
    if (
        tuple(episode_panel.get("conditions", ()))
        != (
            "correct_rule",
            "paired_response_flipped_rule",
        )
        or episode_panel.get("environment_always_uses_gold_rule") is not True
    ):
        raise ContractError("config natural response conditions differ")
    cap = episode_panel.get("action_cap")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ContractError("episode_panel.action_cap must be a positive integer")
    public_input = config.get("public_input")
    if not isinstance(public_input, Mapping):
        raise ContractError("config.public_input must be an object")
    if public_input.get("maximum_actions") != cap:
        raise ContractError("public history cap differs from the planner/episode cap")
    if tuple(public_input.get("rule_fields", ())) != (
        "switch_mapping",
        "door_response",
    ) or tuple(public_input.get("goal_fields", ())) != (
        "must_reach_goal",
        "minimum_switch_interactions",
        "exact_total_switch_interactions",
        "required_final_doors",
    ):
        raise ContractError("config public rule or goal field whitelist differs")
    if tuple(design.get("blocking", ())) != (
        "target-door color",
        "mapping factor",
        "response factor",
        "gold interaction-versus-movement action class",
    ):
        raise ContractError("config registered blocking factors differ")
    if tuple(design.get("randomized_nuisance_factors", ())) != (
        "D4 orientation",
        "barrier topology",
    ):
        raise ContractError("config randomized nuisance factors differ")
    splits = design.get("splits")
    if not isinstance(splits, Mapping) or not splits:
        raise ContractError("config.design.splits must be a non-empty object")
    return splits, cap


def _ordered_splits(splits: Mapping[str, Any]) -> tuple[str, ...]:
    known = [split for split in DEFAULT_SPLIT_ORDER if split in splits]
    return *known, *sorted(set(splits) - set(known))


def build_root_bundles(
    config: Mapping[str, Any],
    *,
    split_limits: Mapping[str, int] | None = None,
    prior_orbit_hashes: Iterable[str] = (),
    confirmation_registry: Mapping[str, Any] | None = None,
    checkpoint_config_path: str | None = None,
) -> tuple[RootBundle, ...]:
    """Build formal roots, or an explicit prefix of each split for smoke tests."""

    splits, max_actions = _design(config)
    if split_limits is not None and set(split_limits) - set(splits):
        raise ContractError("split_limits contains an unknown split")
    confirmation_spec = splits.get("confirmation")
    if confirmation_spec is not None:
        if not isinstance(confirmation_spec, Mapping):
            raise ContractError("split 'confirmation' must be an object")
        formal_confirmation = confirmation_spec.get("roots")
        if isinstance(formal_confirmation, bool) or not isinstance(formal_confirmation, int):
            raise ContractError("confirmation root count differs")
        requested_confirmation = (
            formal_confirmation if split_limits is None else split_limits.get("confirmation", 0)
        )
        if requested_confirmation:
            if confirmation_registry is None:
                raise ContractError(
                    "confirmation generation requires a complete frozen checkpoint registry"
                )
            # This is a scientific timing gate, not an environment assumption:
            # it verifies every registered checkpoint file before exposing data.
            from .config import load_config
            from .registry import validate_checkpoint_registry

            registered_config = load_config(checkpoint_config_path)
            if canonical_json(registered_config) != canonical_json(config):
                raise ContractError(
                    "confirmation registry is bound to a different experiment config"
                )
            registry_audit = validate_checkpoint_registry(
                confirmation_registry,
                config_path=checkpoint_config_path,
                require_complete=True,
                verify_files=True,
            )
            if registry_audit.get("frozen") is not True:
                raise ContractError("checkpoint registry is complete but not frozen")
    prior_orbits = tuple(prior_orbit_hashes)
    seen_orbits = set(prior_orbits)
    accepted: list[RootBundle] = []
    for split in _ordered_splits(splits):
        split_spec = splits[split]
        if not isinstance(split_spec, Mapping):
            raise ContractError(f"split {split!r} must be an object")
        roots = split_spec.get("roots")
        seed = split_spec.get("seed")
        role = split_spec.get("role")
        if (
            isinstance(roots, bool)
            or not isinstance(roots, int)
            or roots < 0
            or isinstance(seed, bool)
            or not isinstance(seed, int)
            or not isinstance(role, str)
            or not role
        ):
            raise ContractError(f"split {split!r} roots/seed/role differ")
        requested = roots
        if split_limits is not None:
            requested = split_limits.get(split, 0)
            if (
                isinstance(requested, bool)
                or not isinstance(requested, int)
                or not 0 <= requested <= roots
            ):
                raise ContractError(f"invalid smoke root limit for {split!r}")
        candidate_index = 0
        split_roots = 0
        attempt_cap = max(10_000, requested * 2_000)
        while split_roots < requested:
            if candidate_index >= attempt_cap:
                raise ContractError(f"could not construct enough valid roots for {split!r}")
            try:
                root = _candidate_root(
                    split=split,
                    split_role=role,
                    root_index=split_roots,
                    candidate_index=candidate_index,
                    split_seed=seed,
                    max_actions=max_actions,
                    seen_orbits=seen_orbits,
                )
            except (ContractError, ValueError):
                candidate_index += 1
                continue
            accepted.append(root)
            seen_orbits.update(root.orbit_hashes.values())
            split_roots += 1
            candidate_index += 1
    return tuple(accepted)


def audit_dataset(
    roots: Sequence[RootBundle],
    config: Mapping[str, Any],
    *,
    split_limits: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    splits, _ = _design(config)
    root_ids = [root.root_id for root in roots]
    sample_ids = [record.sample_id for root in roots for record in root.decisions]
    episode_ids = [episode.episode_id for root in roots for episode in root.episodes]
    if len(set(root_ids)) != len(root_ids):
        raise ContractError("root IDs are duplicated")
    if len(set(sample_ids)) != len(sample_ids):
        raise ContractError("decision sample IDs are duplicated")
    if len(set(episode_ids)) != len(episode_ids):
        raise ContractError("natural episode IDs are duplicated")

    orbit_owner: dict[str, tuple[str, str]] = {}
    for root in roots:
        audit_root(root)
        for orbit_hash in root.orbit_hashes.values():
            if orbit_hash in orbit_owner:
                previous_root, previous_split = orbit_owner[orbit_hash]
                raise ContractError(
                    "semantic orbit leakage: "
                    f"{previous_root}/{previous_split} and {root.root_id}/{root.split}"
                )
            orbit_owner[orbit_hash] = (root.root_id, root.split)

    by_split = Counter(root.split for root in roots)
    expected: dict[str, int] = {}
    for split in _ordered_splits(splits):
        split_spec = splits[split]
        assert isinstance(split_spec, Mapping)
        formal = split_spec.get("roots")
        assert isinstance(formal, int) and not isinstance(formal, bool)
        expected[split] = formal if split_limits is None else split_limits.get(split, 0)
    if dict(by_split) != {split: count for split, count in expected.items() if count}:
        raise ContractError(
            f"root split denominator differs; expected={expected}, observed={dict(by_split)}"
        )

    roots_by_split: dict[str, list[RootBundle]] = defaultdict(list)
    for root in roots:
        roots_by_split[root.split].append(root)
    for split, split_roots in roots_by_split.items():
        split_spec = splits[split]
        assert isinstance(split_spec, Mapping)
        if any(root.split_role != split_spec.get("role") for root in split_roots):
            raise ContractError(f"root split role differs for {split}")
        if len(split_roots) % 4 == 0:
            colour_cells = Counter(
                (
                    root.specs["mapping"].switch_at(root.specs["mapping"].agent_start),
                    root.specs["response"].switch_at(root.specs["response"].agent_start),
                )
                for root in split_roots
            )
            expected_per_cell = len(split_roots) // 4
            expected_cells = {
                (target, focal): expected_per_cell
                for target in (Color.RED, Color.BLUE)
                for focal in (Color.RED, Color.BLUE)
            }
            if colour_cells != Counter(expected_cells):
                raise ContractError(f"target/focal colour blocking differs for {split}")

    return {
        "protocol_id": PROTOCOL_ID,
        "roots": len(roots),
        "roots_by_split": dict(sorted(by_split.items())),
        "decisions": len(sample_ids),
        "decisions_per_root": DECISIONS_PER_ROOT,
        "natural_response_episodes": len(episode_ids),
        "episodes_per_root": EPISODES_PER_ROOT,
        "unique_semantic_orbits": len(orbit_owner),
        "root_is_independent_unit": True,
        "within_root_endpoints_are_repeated_measures": True,
        "public_private_firewall_passed": True,
    }


def build_dataset(
    config: Mapping[str, Any],
    *,
    split_limits: Mapping[str, int] | None = None,
    prior_orbit_hashes: Iterable[str] = (),
    confirmation_registry: Mapping[str, Any] | None = None,
    checkpoint_config_path: str | None = None,
) -> DatasetBundle:
    roots = build_root_bundles(
        config,
        split_limits=split_limits,
        prior_orbit_hashes=prior_orbit_hashes,
        confirmation_registry=confirmation_registry,
        checkpoint_config_path=checkpoint_config_path,
    )
    return DatasetBundle(
        roots=roots,
        audit=audit_dataset(roots, config, split_limits=split_limits),
    )


def _load_jsonl_objects(path: str | Path) -> list[Mapping[str, Any]]:
    source = Path(path)
    rows: list[Mapping[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ContractError(f"blank JSONL row at {source}:{line_number}")
            value = loads_json(line, label=f"JSONL row {source}:{line_number}")
            if not isinstance(value, Mapping):
                raise ContractError(f"non-object JSONL row at {source}:{line_number}")
            rows.append(value)
    if not rows:
        raise ContractError(f"JSONL file is empty: {source}")
    return rows


def load_decision_records(
    path: str | Path,
    *,
    max_actions: int,
) -> tuple[DecisionRecord, ...]:
    """Load private JSONL and independently recompute all decision labels."""

    records = tuple(
        DecisionRecord.from_private_dict(row, max_actions=max_actions)
        for row in _load_jsonl_objects(path)
    )
    sample_ids = [record.sample_id for record in records]
    if len(set(sample_ids)) != len(sample_ids):
        raise ContractError("loaded decision sample IDs are duplicated")
    return records


def load_episode_scenarios(
    path: str | Path,
    *,
    max_actions: int,
) -> tuple[EpisodeScenario, ...]:
    """Load private JSONL and independently recompute all episode plans."""

    episodes = tuple(
        EpisodeScenario.from_private_dict(row, max_actions=max_actions)
        for row in _load_jsonl_objects(path)
    )
    episode_ids = [episode.episode_id for episode in episodes]
    if len(set(episode_ids)) != len(episode_ids):
        raise ContractError("loaded episode IDs are duplicated")
    return episodes


__all__ = [
    "DECISIONS_PER_ROOT",
    "EPISODES_PER_ROOT",
    "PANELS",
    "DatasetBundle",
    "DecisionRecord",
    "EpisodeScenario",
    "RootBundle",
    "audit_dataset",
    "audit_root",
    "build_dataset",
    "build_root_bundles",
    "load_decision_records",
    "load_episode_scenarios",
    "semantic_orbit_hash",
]
