"""Seeded scenario-group construction and four-rule paired episode generation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import random
from typing import Any, Iterable, Mapping, Sequence

from .contracts import (
    ALL_RULES,
    Action,
    Color,
    Episode,
    Position,
    WorldSpec,
)
from .protocol import canonical_json_bytes
from .world import compatible_rules, execute, reachable_when_doors_open, state_signature


DIRECTION_TO_ACTION: dict[tuple[int, int], Action] = {
    (-1, 0): Action.MOVE_UP,
    (1, 0): Action.MOVE_DOWN,
    (0, -1): Action.MOVE_LEFT,
    (0, 1): Action.MOVE_RIGHT,
}
DIRECTIONS: tuple[tuple[int, int], ...] = tuple(DIRECTION_TO_ACTION)
SPLIT_ORDER: tuple[str, ...] = ("calibration", "train", "dev", "final")


@dataclass(frozen=True, slots=True)
class ScenarioShell:
    scenario_group_id: str
    spec: WorldSpec
    actions: tuple[Action, ...]
    template_name: str
    first_switch_color: Color
    movement_delta: tuple[int, int]
    candidate_index: int
    shell_sha256: str
    layout_sha256: str
    initial_state_sha256: str
    action_trace_sha256: str
    split: str = "UNASSIGNED"

    def __post_init__(self) -> None:
        if self.split not in {"UNASSIGNED", *SPLIT_ORDER}:
            raise ValueError(f"invalid shell split: {self.split}")

    def private_dict(self) -> dict[str, object]:
        return {
            "scenario_group_id": self.scenario_group_id,
            "split": self.split,
            "world_spec": self.spec.to_dict(),
            "actions": [action.value for action in self.actions],
            "template_name": self.template_name,
            "first_switch_color": self.first_switch_color.value,
            "movement_delta": list(self.movement_delta),
            "candidate_index": self.candidate_index,
            "shell_sha256": self.shell_sha256,
            "layout_sha256": self.layout_sha256,
            "initial_state_sha256": self.initial_state_sha256,
            "action_trace_sha256": self.action_trace_sha256,
        }


@dataclass(frozen=True, slots=True)
class ScenarioGroup:
    shell: ScenarioShell
    episodes: tuple[Episode, Episode, Episode, Episode]

    def __post_init__(self) -> None:
        if {episode.rule.config_id for episode in self.episodes} != {
            "C0",
            "C1",
            "C2",
            "C3",
        }:
            raise ValueError("a scenario group must contain C0-C3 exactly once")
        if any(
            episode.scenario_group_id != self.shell.scenario_group_id
            or episode.split != self.shell.split
            or episode.spec != self.shell.spec
            or episode.actions != self.shell.actions
            for episode in self.episodes
        ):
            raise ValueError("all episodes must share the frozen scenario shell")


def _opaque_id(prefix: str, seed: int, payload: str) -> str:
    digest = hashlib.sha256(f"{seed}|{payload}".encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:16]}"


def _border_walls() -> set[Position]:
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
    return walls


def _sample_adjacent_switches(
    rng: random.Random,
    movement_delta: tuple[int, int],
) -> tuple[Position, Position]:
    candidates = [
        Position(row, col)
        for row in range(1, 6)
        for col in range(1, 6)
        if 1 <= row + movement_delta[0] <= 5
        and 1 <= col + movement_delta[1] <= 5
    ]
    first = rng.choice(candidates)
    second = Position(
        first.row + movement_delta[0],
        first.col + movement_delta[1],
    )
    return first, second


def _sample_spec(
    rng: random.Random,
    *,
    first_color: Color,
    movement_delta: tuple[int, int],
) -> WorldSpec:
    first_position, second_position = _sample_adjacent_switches(
        rng,
        movement_delta,
    )
    switches = (
        (Color.RED, first_position if first_color is Color.RED else second_position),
        (Color.BLUE, first_position if first_color is Color.BLUE else second_position),
    )
    border = _border_walls()
    reserved = {first_position, second_position}
    interior = [
        Position(row, col)
        for row in range(1, 6)
        for col in range(1, 6)
        if Position(row, col) not in reserved
    ]
    for _ in range(256):
        red_door, blue_door, goal = rng.sample(interior, k=3)
        occupied = reserved | {red_door, blue_door, goal}
        wall_candidates = [cell for cell in interior if cell not in occupied]
        wall_count = rng.randint(3, 7)
        internal_walls = set(rng.sample(wall_candidates, k=wall_count))
        spec = WorldSpec(
            walls=frozenset(border | internal_walls),
            switches=switches,
            doors=((Color.RED, red_door), (Color.BLUE, blue_door)),
            goal=goal,
            agent_start=first_position,
        )
        if reachable_when_doors_open(spec):
            return spec
    raise RuntimeError("unable to sample a reachable deterministic world")


def _actions_for_template(
    template: Mapping[str, Any],
    movement_delta: tuple[int, int],
) -> tuple[Action, ...]:
    first_count = template["first_switch_interactions"]
    second_count = template["second_switch_interactions"]
    if (
        isinstance(first_count, bool)
        or not isinstance(first_count, int)
        or isinstance(second_count, bool)
        or not isinstance(second_count, int)
    ):
        raise TypeError("history interaction counts must be integers")
    if first_count <= 0 or second_count <= 0:
        raise ValueError("history interaction counts must be positive")
    movement = DIRECTION_TO_ACTION[movement_delta]
    return (
        *((Action.INTERACT,) * first_count),
        movement,
        *((Action.INTERACT,) * second_count),
    )


def _layout_hash(spec: WorldSpec) -> str:
    return hashlib.sha256(canonical_json_bytes(spec.to_dict())).hexdigest()


def _shell_hash(
    spec: WorldSpec,
    actions: Sequence[Action],
    template_name: str,
) -> str:
    value = {
        "spec": spec.to_dict(),
        "actions": [action.value for action in actions],
        "template_name": template_name,
    }
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def build_candidate_shell(
    protocol: Mapping[str, Any],
    candidate_index: int,
) -> ScenarioShell:
    task = protocol["task"]
    data = protocol["data"]
    seeds = data["seeds"]
    templates = task["history_templates"]
    template = templates[candidate_index % len(templates)]
    first_color = Color.RED if (candidate_index // len(templates)) % 2 == 0 else Color.BLUE
    direction_index = (candidate_index // (len(templates) * 2)) % len(DIRECTIONS)
    movement_delta = DIRECTIONS[direction_index]
    rng = random.Random(seeds["master"] + candidate_index * 1_000_003)
    spec = _sample_spec(
        rng,
        first_color=first_color,
        movement_delta=movement_delta,
    )
    actions = _actions_for_template(template, movement_delta)
    if not task["history_constraints"]["min_actions"] <= len(actions) <= task[
        "history_constraints"
    ]["max_actions"]:
        raise ValueError("generated history length is outside the frozen bounds")
    shell_hash = _shell_hash(spec, actions, template["name"])
    layout_hash = _layout_hash(spec)
    group_id = _opaque_id(
        "grp",
        seeds["opaque_ids"],
        f"{candidate_index}|{shell_hash}",
    )
    initial_hash = hashlib.sha256(
        canonical_json_bytes(
            {
                "world_spec": spec.to_dict(),
                "initial_doors": task["initial_door_state"],
            }
        )
    ).hexdigest()
    action_hash = hashlib.sha256(
        canonical_json_bytes([action.value for action in actions])
    ).hexdigest()
    return ScenarioShell(
        scenario_group_id=group_id,
        spec=spec,
        actions=actions,
        template_name=template["name"],
        first_switch_color=first_color,
        movement_delta=movement_delta,
        candidate_index=candidate_index,
        shell_sha256=shell_hash,
        layout_sha256=layout_hash,
        initial_state_sha256=initial_hash,
        action_trace_sha256=action_hash,
    )


def _shell_is_acceptable(shell: ScenarioShell) -> bool:
    terminal_signatures: set[tuple[int, int, bool, bool, bool]] = set()
    for rule in ALL_RULES:
        states = execute(shell.spec, shell.actions, rule)
        if any(state.terminated for state in states):
            return False
        compatible = compatible_rules(shell.spec, shell.actions, states)
        if compatible != (rule,):
            return False
        terminal_signatures.add(state_signature(states[-1]))
    expected = (
        shell.spec.switch_map[shell.first_switch_color.other].row,
        shell.spec.switch_map[shell.first_switch_color.other].col,
        True,
        True,
        False,
    )
    return terminal_signatures == {expected}


def _formal_group_count(protocol: Mapping[str, Any]) -> int:
    return sum(
        split["groups"] for split in protocol["data"]["splits"].values()
    )


def build_accepted_shells(
    protocol: Mapping[str, Any],
    *,
    count: int | None = None,
) -> tuple[ScenarioShell, ...]:
    target_count = count if count is not None else _formal_group_count(protocol)
    accepted: list[ScenarioShell] = []
    seen_shells: set[str] = set()
    seen_layouts: set[str] = set()
    candidate_index = 0
    max_candidates = max(target_count * 100, 1000)
    while len(accepted) < target_count and candidate_index < max_candidates:
        shell = build_candidate_shell(protocol, candidate_index)
        candidate_index += 1
        if shell.shell_sha256 in seen_shells or shell.layout_sha256 in seen_layouts:
            continue
        if not _shell_is_acceptable(shell):
            continue
        accepted.append(shell)
        seen_shells.add(shell.shell_sha256)
        seen_layouts.add(shell.layout_sha256)
    if len(accepted) != target_count:
        raise RuntimeError(
            f"accepted only {len(accepted)} of {target_count} required scenario groups"
        )
    return tuple(accepted)


def assign_splits(
    protocol: Mapping[str, Any],
    shells: Sequence[ScenarioShell],
    *,
    group_counts: Mapping[str, int] | None = None,
) -> tuple[ScenarioShell, ...]:
    counts = (
        dict(group_counts)
        if group_counts is not None
        else {
            name: value["groups"]
            for name, value in protocol["data"]["splits"].items()
        }
    )
    if set(counts) != set(SPLIT_ORDER):
        raise ValueError("group_counts must define calibration/train/dev/final")
    required_count = sum(counts.values())
    if required_count > len(shells):
        raise ValueError("candidate shell pool is smaller than the requested splits")
    ordered = list(shells)
    random.Random(protocol["data"]["seeds"]["split"]).shuffle(ordered)
    available_extractors = {
        "template_name": lambda shell: shell.template_name,
        "first_switch_color": lambda shell: shell.first_switch_color.value,
        "movement_delta": lambda shell: shell.movement_delta,
        "action_trace_sha256": lambda shell: shell.action_trace_sha256,
    }
    balance_keys = tuple(protocol["data"]["repeated_nuisance_balance_keys"])
    if set(balance_keys) != set(available_extractors):
        raise ValueError("split nuisance balance keys differ from generator support")
    factor_extractors = tuple(
        available_extractors[key] for key in balance_keys
    )
    factor_levels = tuple(
        tuple(sorted({extractor(shell) for shell in ordered}, key=str))
        for extractor in factor_extractors
    )

    def balance_score(
        selected: Sequence[ScenarioShell],
        candidate: ScenarioShell,
        candidate_order: int,
    ) -> tuple[int, int, int]:
        range_penalty = 0
        square_penalty = 0
        for extractor, levels in zip(
            factor_extractors,
            factor_levels,
            strict=True,
        ):
            counts_by_level = {
                level: sum(extractor(item) == level for item in selected)
                for level in levels
            }
            counts_by_level[extractor(candidate)] += 1
            values = tuple(counts_by_level.values())
            range_penalty += max(values) - min(values)
            square_penalty += sum(value * value for value in values)
        return range_penalty, square_penalty, candidate_order

    result: list[ScenarioShell] = []
    for split in SPLIT_ORDER:
        selected: list[ScenarioShell] = []
        for _ in range(counts[split]):
            best_index = min(
                range(len(ordered)),
                key=lambda index: balance_score(
                    selected,
                    ordered[index],
                    index,
                ),
            )
            selected.append(ordered.pop(best_index))
        result.extend(replace(shell, split=split) for shell in selected)
    return tuple(result)


def episodes_for_shell(
    protocol: Mapping[str, Any],
    shell: ScenarioShell,
) -> tuple[Episode, Episode, Episode, Episode]:
    if shell.split == "UNASSIGNED":
        raise ValueError("assign a split before building episodes")
    uid_seed = protocol["data"]["seeds"]["opaque_ids"]
    episodes: list[Episode] = []
    for rule in ALL_RULES:
        episode_id = _opaque_id(
            "ep",
            uid_seed,
            f"{shell.scenario_group_id}|{rule.config_id}",
        )
        states = execute(shell.spec, shell.actions, rule)
        episodes.append(
            Episode(
                episode_id=episode_id,
                scenario_group_id=shell.scenario_group_id,
                split=shell.split,
                rule=rule,
                spec=shell.spec,
                actions=shell.actions,
                states=states,
                template_name=shell.template_name,
            )
        )
    return tuple(episodes)  # type: ignore[return-value]


def build_formal_groups(
    protocol: Mapping[str, Any],
    *,
    group_counts: Mapping[str, int] | None = None,
) -> tuple[ScenarioGroup, ...]:
    count = (
        sum(group_counts.values())
        if group_counts is not None
        else _formal_group_count(protocol)
    )
    extra = int(
        protocol["data"]["split_marginal_balance"]["candidate_pool_extra"]
    )
    if extra <= 0:
        raise ValueError("split balancing requires a positive candidate reserve")
    shells = assign_splits(
        protocol,
        build_accepted_shells(protocol, count=count + extra),
        group_counts=group_counts,
    )
    return tuple(
        ScenarioGroup(shell=shell, episodes=episodes_for_shell(protocol, shell))
        for shell in shells
    )


def iter_episodes(groups: Iterable[ScenarioGroup]) -> Iterable[Episode]:
    for group in groups:
        yield from group.episodes
