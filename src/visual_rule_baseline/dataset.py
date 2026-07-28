"""Seeded paired data generation, materialization, and model-free audits."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence

from .config import canonical_json, selected_visual_profile
from .core import (
    ACTION_DELTA,
    ALL_RULES,
    Action,
    Color,
    Episode,
    Position,
    RuleConfig,
    WorldSpec,
    WorldState,
    compatible_rules,
    execute,
    reachable_when_doors_open,
    spec_from_mapping,
    state_from_mapping,
    step,
)
from .renderer import (
    audit_rendered_state,
    door_region_report,
    png_dimensions,
    render_png,
    switch_visibility_report,
)
from .scoring import read_jsonl


DIRECTION_TO_ACTION: dict[tuple[int, int], Action] = {
    delta: action for action, delta in ACTION_DELTA.items()
}
DIRECTIONS: tuple[tuple[int, int], ...] = tuple(DIRECTION_TO_ACTION)
SPLIT_ORDER: tuple[str, ...] = (
    "calibration",
    "train",
    "dev",
    "final_iid",
    "final_layout_ood",
    "final_action_ood",
    "final_combined_ood",
)


def registered_manifest_paths() -> tuple[str, ...]:
    paths: list[str] = []
    for split in SPLIT_ORDER:
        paths.extend(
            (
                f"public/{split}.jsonl",
                f"scorer_only/{split}.jsonl",
                f"scorer_only/groups/{split}.jsonl",
            )
        )
    paths.append("trainer_only/train_targets.jsonl")
    return tuple(paths)


@dataclass(frozen=True, slots=True)
class ScenarioShell:
    scenario_group_id: str
    root_family_id: str
    split: str
    spec: WorldSpec
    actions: tuple[Action, ...]
    template_name: str
    layout_family: str
    action_family: str
    first_switch_color: Color
    movement_delta: tuple[int, int]
    blocked_delta: tuple[int, int]
    layout_sha256: str
    shell_sha256: str


@dataclass(frozen=True, slots=True)
class ScenarioGroup:
    shell: ScenarioShell
    episodes: tuple[Episode, Episode, Episode, Episode]

    def __post_init__(self) -> None:
        ids = {episode.rule.config_id.value for episode in self.episodes}
        if ids != {"C0", "C1", "C2", "C3"}:
            raise ValueError("scenario group must contain C0-C3 exactly once")
        for episode in self.episodes:
            if (
                episode.scenario_group_id != self.shell.scenario_group_id
                or episode.root_family_id != self.shell.root_family_id
                or episode.spec != self.shell.spec
                or episode.actions != self.shell.actions
                or episode.split != self.shell.split
            ):
                raise ValueError("episodes do not share the frozen scenario shell")


def _sha(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def public_input_sha256(record: Mapping[str, Any]) -> str:
    """Fingerprint only the payload that is converted into model-visible input."""

    input_type = str(record.get("input_type", "rgb_history"))
    if input_type == "rgb_history":
        payload = {"input_type": input_type, "input": record["input"]}
    elif input_type == "oracle_symbolic":
        payload = {
            "input_type": input_type,
            "world_spec": record["world_spec"],
            "states": record["states"],
            "actions": record["actions"],
        }
    elif input_type == "static_state":
        payload = {
            "input_type": input_type,
            "frame_path": record["frame_path"],
        }
    elif input_type == "rule_use":
        payload = {
            "input_type": input_type,
            "world_spec": record["world_spec"],
            "state": record["state"],
            "action": record["action"],
            "rule": record["rule"],
        }
    else:
        raise ValueError(f"unsupported public input_type: {input_type!r}")
    return _sha(payload)


def _opaque(prefix: str, seed: int, value: str) -> str:
    digest = hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:20]}"


def _border_walls() -> set[Position]:
    result: set[Position] = set()
    for index in range(7):
        result.update(
            {
                Position(0, index),
                Position(6, index),
                Position(index, 0),
                Position(index, 6),
            }
        )
    return result


def _position_add(position: Position, delta: tuple[int, int]) -> Position | None:
    row = position.row + delta[0]
    col = position.col + delta[1]
    if not (0 <= row < 7 and 0 <= col < 7):
        return None
    return Position(row, col)


def _perpendiculars(delta: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    row, col = delta
    return ((-col, row), (col, -row))


def _sample_spec(
    rng: random.Random,
    *,
    distance: int,
    movement_delta: tuple[int, int],
    blocked_delta: tuple[int, int],
    first_color: Color,
) -> WorldSpec:
    first_candidates: list[Position] = []
    for row in range(1, 6):
        for col in range(1, 6):
            first = Position(row, col)
            current = first
            valid = True
            for _ in range(distance):
                next_position = _position_add(current, movement_delta)
                if next_position is None or not (
                    1 <= next_position.row <= 5
                    and 1 <= next_position.col <= 5
                ):
                    valid = False
                    break
                current = next_position
            if valid:
                first_candidates.append(first)
    if not first_candidates:
        raise RuntimeError("no legal switch-pair start exists")

    for _ in range(512):
        first = rng.choice(first_candidates)
        path = [first]
        current = first
        for _ in range(distance):
            current = _position_add(current, movement_delta)  # type: ignore[assignment]
            if current is None:
                raise AssertionError("validated movement path left the grid")
            path.append(current)
        second = path[-1]
        block_targets = {
            target
            for target in (
                _position_add(first, blocked_delta),
                _position_add(second, blocked_delta),
            )
            if target is not None
        }
        if block_targets & set(path):
            continue

        switches = (
            (
                Color.RED,
                first if first_color is Color.RED else second,
            ),
            (
                Color.BLUE,
                first if first_color is Color.BLUE else second,
            ),
        )
        border = _border_walls()
        required_internal_walls = {
            target
            for target in block_targets
            if 1 <= target.row <= 5 and 1 <= target.col <= 5
        }
        reserved = set(path) | required_internal_walls
        candidates = [
            Position(row, col)
            for row in range(1, 6)
            for col in range(1, 6)
            if Position(row, col) not in reserved
        ]
        if len(candidates) < 6:
            continue
        red_door, blue_door, goal = rng.sample(candidates, k=3)
        static = {first, second, red_door, blue_door, goal}
        wall_candidates = [
            item
            for item in candidates
            if item not in static and item not in set(path)
        ]
        extra_count = min(rng.randint(2, 6), len(wall_candidates))
        extra_walls = set(rng.sample(wall_candidates, k=extra_count))
        spec = WorldSpec(
            walls=frozenset(border | required_internal_walls | extra_walls),
            switches=switches,
            doors=((Color.RED, red_door), (Color.BLUE, blue_door)),
            goal=goal,
            agent_start=first,
        )
        if reachable_when_doors_open(spec):
            return spec
    raise RuntimeError("could not sample a reachable Switch-Door layout")


def _factor_assignment(
    config: Mapping[str, Any],
    split: str,
    candidate_index: int,
) -> tuple[
    tuple[int, int],
    Color,
    tuple[int, int],
    tuple[int, int],
]:
    split_config = config["data"]["splits"][split]
    action_family = split_config["action_family"]
    patterns = [
        tuple(value)
        for value in config["data"]["action_families"][action_family]
    ]
    combinations = [
        (pattern, color, movement, blocked)
        for pattern in patterns
        for color in (Color.RED, Color.BLUE)
        for movement in DIRECTIONS
        for blocked in _perpendiculars(movement)
    ]
    return combinations[candidate_index % len(combinations)]


def build_shell(
    config: Mapping[str, Any],
    split: str,
    candidate_index: int,
) -> ScenarioShell:
    split_config = config["data"]["splits"][split]
    layout_family = split_config["layout_family"]
    action_family = split_config["action_family"]
    distance = int(
        config["data"]["layout_families"][layout_family][
            "switch_manhattan_distance"
        ]
    )
    (
        interaction_counts,
        first_color,
        movement_delta,
        blocked_delta,
    ) = _factor_assignment(config, split, candidate_index)
    seed = int(config["data"]["seeds"][split])
    rng = random.Random(seed + candidate_index * 1_000_003)
    spec = _sample_spec(
        rng,
        distance=distance,
        movement_delta=movement_delta,
        blocked_delta=blocked_delta,
        first_color=first_color,
    )
    first_count, second_count = interaction_counts
    actions = (
        *((Action.INTERACT,) * first_count),
        DIRECTION_TO_ACTION[blocked_delta],
        *((DIRECTION_TO_ACTION[movement_delta],) * distance),
        *((Action.INTERACT,) * second_count),
        DIRECTION_TO_ACTION[blocked_delta],
    )
    bounds = config["data"]["history_contract"]
    if not bounds["minimum_actions"] <= len(actions) <= bounds["maximum_actions"]:
        raise ValueError("generated history length violates the scientific contract")
    layout_hash = _sha(spec.to_dict())
    template_name = (
        f"i{first_count}_i{second_count}_d{distance}_"
        f"b{DIRECTION_TO_ACTION[blocked_delta].value.lower()}"
    )
    shell_hash = _sha(
        {
            "split": split,
            "world_spec": spec.to_dict(),
            "actions": [action.value for action in actions],
            "template_name": template_name,
        }
    )
    opaque_seed = int(config["data"]["seeds"]["opaque_ids"])
    group_id = _opaque(
        "grp",
        opaque_seed,
        f"{split}|{candidate_index}|{shell_hash}",
    )
    root_id = _opaque("root", opaque_seed, f"{group_id}|root")
    return ScenarioShell(
        scenario_group_id=group_id,
        root_family_id=root_id,
        split=split,
        spec=spec,
        actions=actions,
        template_name=template_name,
        layout_family=layout_family,
        action_family=action_family,
        first_switch_color=first_color,
        movement_delta=movement_delta,
        blocked_delta=blocked_delta,
        layout_sha256=layout_hash,
        shell_sha256=shell_hash,
    )


def _episodes_for_shell(
    config: Mapping[str, Any],
    shell: ScenarioShell,
) -> tuple[Episode, Episode, Episode, Episode]:
    opaque_seed = int(config["data"]["seeds"]["opaque_ids"])
    episodes: list[Episode] = []
    for rule in ALL_RULES:
        states = execute(shell.spec, shell.actions, rule)
        episode_id = _opaque(
            "ep",
            opaque_seed,
            f"{shell.scenario_group_id}|{rule.config_id.value}",
        )
        episodes.append(
            Episode(
                episode_id=episode_id,
                scenario_group_id=shell.scenario_group_id,
                root_family_id=shell.root_family_id,
                split=shell.split,
                rule=rule,
                spec=shell.spec,
                actions=shell.actions,
                states=states,
                template_name=shell.template_name,
            )
        )
    return tuple(episodes)  # type: ignore[return-value]


def _audit_symbolic_group(group: ScenarioGroup) -> None:
    terminal_states: set[str] = set()
    for episode in group.episodes:
        if any(state.terminated for state in episode.states):
            raise ValueError("diagnostic history reached the goal")
        if compatible_rules(
            episode.spec,
            episode.actions,
            episode.states,
        ) != (episode.rule,):
            raise ValueError("history is not uniquely identifiable")
        terminal_states.add(canonical_json(episode.states[-1].to_dict()))
    if len(terminal_states) != 1:
        raise ValueError("terminal symbolic state differs across C0-C3")
    final = group.episodes[0].states[-1]
    if not final.red_door_open or not final.blue_door_open:
        raise ValueError("paired history did not end with both doors open")


def build_groups(
    config: Mapping[str, Any],
    *,
    group_limits: Mapping[str, int] | None = None,
) -> tuple[ScenarioGroup, ...]:
    """Build every split with exact group counts and no shared layout."""

    selected_visual_profile(config)
    limits = {
        name: int(
            group_limits[name]
            if group_limits is not None and name in group_limits
            else config["data"]["splits"][name]["groups"]
        )
        for name in SPLIT_ORDER
    }
    groups: list[ScenarioGroup] = []
    seen_layouts: set[str] = set()
    seen_shells: set[str] = set()
    for split in SPLIT_ORDER:
        accepted = 0
        candidate_index = 0
        while accepted < limits[split]:
            if candidate_index > max(10_000, limits[split] * 50):
                raise RuntimeError(f"could not build enough unique groups for {split}")
            shell = build_shell(config, split, candidate_index)
            candidate_index += 1
            if (
                shell.layout_sha256 in seen_layouts
                or shell.shell_sha256 in seen_shells
            ):
                continue
            group = ScenarioGroup(
                shell=shell,
                episodes=_episodes_for_shell(config, shell),
            )
            _audit_symbolic_group(group)
            groups.append(group)
            seen_layouts.add(shell.layout_sha256)
            seen_shells.add(shell.shell_sha256)
            accepted += 1
    return tuple(groups)


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _scorer_row(episode: Episode, *, input_sha256: str) -> dict[str, Any]:
    private_probes: list[dict[str, Any]] = []
    for switch_color in (Color.RED, Color.BLUE):
        for red_open, blue_open in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            before = WorldState(
                agent=episode.spec.switch_map[switch_color],
                red_door_open=red_open,
                blue_door_open=blue_open,
            )
            after = step(
                episode.spec,
                before,
                Action.INTERACT,
                episode.rule,
            )
            private_probes.append(
                {
                    "state": before.to_dict(),
                    "action": Action.INTERACT.value,
                    "expected_next_state": after.to_dict(),
                }
            )
    return {
        "episode_id": episode.episode_id,
        "scenario_group_id": episode.scenario_group_id,
        "root_family_id": episode.root_family_id,
        "split": episode.split,
        "input_sha256": input_sha256,
        "rule_config_id": episode.rule.config_id.value,
        "target": episode.rule.public_dict(),
        "world_spec": episode.spec.to_dict(),
        "actions": [action.value for action in episode.actions],
        "states": [state.to_dict() for state in episode.states],
        "template_name": episode.template_name,
        "private_probes": private_probes,
        "private_probe_count": len(private_probes),
    }


def _group_row(group: ScenarioGroup) -> dict[str, Any]:
    shell = group.shell
    return {
        "scenario_group_id": shell.scenario_group_id,
        "root_family_id": shell.root_family_id,
        "split": shell.split,
        "layout_family": shell.layout_family,
        "action_family": shell.action_family,
        "template_name": shell.template_name,
        "first_switch_color": shell.first_switch_color.value,
        "movement_delta": list(shell.movement_delta),
        "blocked_delta": list(shell.blocked_delta),
        "layout_sha256": shell.layout_sha256,
        "shell_sha256": shell.shell_sha256,
        "episode_ids": [episode.episode_id for episode in group.episodes],
    }


def _check_rendered_frame(
    *,
    spec: WorldSpec,
    state: WorldState,
    rgb: bytes,
    renderer: str,
    resolution: int,
) -> None:
    for color in (Color.RED, Color.BLUE):
        report = door_region_report(
            rgb,
            position=spec.door_map[color],
            color=color,
            renderer=renderer,
            resolution=resolution,
        )
        expected = "open" if state.door_open(color) else "closed"
        if report["state"] != expected:
            raise ValueError("rendered door state disagrees with executor state")


def materialize_dataset(
    config: Mapping[str, Any],
    output_dir: str | Path,
    *,
    group_limits: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Generate manifests and a content-addressed image store.

    Passing ``group_limits`` creates an explicitly non-formal smoke dataset.
    """

    profile = selected_visual_profile(config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    groups = build_groups(config, group_limits=group_limits)
    by_split: dict[str, list[ScenarioGroup]] = defaultdict(list)
    for group in groups:
        by_split[group.shell.split].append(group)

    global_history_targets: dict[str, str] = {}
    frame_count = 0
    unique_images: set[str] = set()
    split_summary: dict[str, Any] = {}
    for split in SPLIT_ORDER:
        public_rows: list[dict[str, Any]] = []
        scorer_rows: list[dict[str, Any]] = []
        trainer_rows: list[dict[str, Any]] = []
        group_rows: list[dict[str, Any]] = []
        class_counts: Counter[str] = Counter()
        for group_index, group in enumerate(by_split[split]):
            group_rows.append(_group_row(group))
            frame_sequences: dict[str, tuple[str, ...]] = {}
            terminal_png_hashes: set[str] = set()
            for color in (Color.RED, Color.BLUE):
                visibility = switch_visibility_report(
                    group.shell.spec,
                    color=color,
                    renderer=profile["renderer"],
                    resolution=profile["resolution"],
                )
                if not visibility["pass"]:
                    raise ValueError("agent-covered switch is not visibly readable")

            for episode in group.episodes:
                relative_paths: list[str] = []
                pixel_hashes: list[str] = []
                for state_index, state in enumerate(episode.states):
                    rgb, png = render_png(
                        episode.spec,
                        state,
                        renderer=profile["renderer"],
                        resolution=profile["resolution"],
                    )
                    _check_rendered_frame(
                        spec=episode.spec,
                        state=state,
                        rgb=rgb,
                        renderer=profile["renderer"],
                        resolution=profile["resolution"],
                    )
                    if group_index == 0 and state_index == 0:
                        audit_rendered_state(
                            episode.spec,
                            state,
                            rgb,
                            renderer=profile["renderer"],
                            resolution=profile["resolution"],
                        )
                    png_hash = hashlib.sha256(png).hexdigest()
                    pixel_hash = hashlib.sha256(rgb).hexdigest()
                    relative = f"images/{png_hash}.png"
                    destination = output / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        if destination.read_bytes() != png:
                            raise ValueError("content-addressed image collision")
                    else:
                        destination.write_bytes(png)
                    relative_paths.append(relative)
                    pixel_hashes.append(pixel_hash)
                    unique_images.add(png_hash)
                    frame_count += 1
                frame_sequences[episode.rule.config_id.value] = tuple(pixel_hashes)
                terminal_png_hashes.add(
                    Path(relative_paths[-1]).stem
                )
                public = episode.public_dict(relative_paths)
                public_rows.append(public)
                scorer = _scorer_row(
                    episode,
                    input_sha256=public_input_sha256(public),
                )
                scorer_rows.append(scorer)
                if split == "train":
                    trainer_rows.append(episode.label_dict())
                class_counts[episode.rule.config_id.value] += 1
                history_hash = _sha(
                    {
                        "actions": [action.value for action in episode.actions],
                        "pixel_hashes": pixel_hashes,
                    }
                )
                previous = global_history_targets.setdefault(
                    history_hash,
                    episode.rule.config_id.value,
                )
                if previous != episode.rule.config_id.value:
                    raise ValueError(
                        "identical public history has conflicting rule targets"
                    )
            if len(set(frame_sequences.values())) != 4:
                raise ValueError("C0-C3 rendered histories are not uniquely visible")
            if len(terminal_png_hashes) != 1:
                raise ValueError("terminal PNG differs within scenario group")

        if set(class_counts) != {"C0", "C1", "C2", "C3"} and by_split[split]:
            raise ValueError(f"{split} is missing a rule class")
        if len(set(class_counts.values())) > 1:
            raise ValueError(f"{split} rule classes are not exactly balanced")
        _write_jsonl(output / "public" / f"{split}.jsonl", public_rows)
        _write_jsonl(
            output / "scorer_only" / f"{split}.jsonl",
            scorer_rows,
        )
        _write_jsonl(
            output / "scorer_only" / "groups" / f"{split}.jsonl",
            group_rows,
        )
        if split == "train":
            _write_jsonl(
                output / "trainer_only" / "train_targets.jsonl",
                trainer_rows,
            )
        split_summary[split] = {
            "groups": len(by_split[split]),
            "episodes": len(public_rows),
            "class_counts": dict(sorted(class_counts.items())),
        }

    summary = {
        "protocol_id": config["protocol_id"],
        "resolved_config_sha256": hashlib.sha256(
            canonical_json(config).encode("utf-8")
        ).hexdigest(),
        "formal": group_limits is None,
        "selected_visual_profile": profile,
        "splits": split_summary,
        "scenario_groups": len(groups),
        "episodes": sum(item["episodes"] for item in split_summary.values()),
        "rendered_frame_references": frame_count,
        "unique_png_files": len(unique_images),
        "model_performance_gate": False,
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _public_fields_are_safe(row: Mapping[str, Any]) -> None:
    if set(row) != {"schema_version", "episode_id", "input"}:
        raise ValueError("public episode top-level fields differ")
    source = row["input"]
    if not isinstance(source, Mapping) or set(source) != {
        "frame_paths",
        "actions",
    }:
        raise ValueError("public input fields differ")
    serialized = canonical_json(row)
    forbidden = (
        "switch_mapping",
        "door_response",
        "rule_config_id",
        "symbolic_state",
        "world_spec",
        "scenario_group_id",
        "root_family_id",
    )
    if any(token in serialized for token in forbidden):
        raise ValueError("public input contains scorer-only semantics")


def _audit_private_probes(
    private: Mapping[str, Any],
    *,
    spec: WorldSpec,
    rule: RuleConfig,
) -> None:
    probes = private.get("private_probes")
    if not isinstance(probes, list) or len(probes) != 8:
        raise ValueError("private probes must contain exactly eight entries")
    if private.get("private_probe_count") != 8:
        raise ValueError("private probe count must equal eight")
    coverage: set[tuple[str, bool, bool]] = set()
    for probe in probes:
        if not isinstance(probe, Mapping):
            raise ValueError("private probe is not an object")
        if set(probe) != {"state", "action", "expected_next_state"}:
            raise ValueError("private probe fields differ")
        before = state_from_mapping(probe["state"])
        action = Action(probe["action"])
        if action is not Action.INTERACT:
            raise ValueError("private probe action must be INTERACT")
        switch_color = spec.switch_at(before.agent)
        if switch_color is None:
            raise ValueError("private probe agent is not on a switch")
        key = (
            switch_color.value,
            before.red_door_open,
            before.blue_door_open,
        )
        if key in coverage:
            raise ValueError("private probe coverage contains a duplicate")
        coverage.add(key)
        expected = state_from_mapping(probe["expected_next_state"])
        if step(spec, before, action, rule) != expected:
            raise ValueError("private probe answer disagrees with the executor")
    expected_coverage = {
        (color.value, red_open, blue_open)
        for color in (Color.RED, Color.BLUE)
        for red_open in (False, True)
        for blue_open in (False, True)
    }
    if coverage != expected_coverage:
        raise ValueError("private probes do not cover switch x door-state factorial")


def audit_materialized_dataset(
    config: Mapping[str, Any],
    dataset_dir: str | Path,
    *,
    expect_formal: bool | None = None,
) -> dict[str, Any]:
    """Re-open every record and prove replay/render/split invariants."""

    profile = selected_visual_profile(config)
    root = Path(dataset_dir)
    summary = json.loads((root / "dataset_summary.json").read_text("utf-8"))
    expected_config_sha256 = hashlib.sha256(
        canonical_json(config).encode("utf-8")
    ).hexdigest()
    if (
        summary.get("protocol_id") != config["protocol_id"]
        or summary.get("resolved_config_sha256") != expected_config_sha256
        or summary.get("selected_visual_profile") != profile
    ):
        raise ValueError("dataset summary differs from the resolved protocol")
    if expect_formal is not None and bool(summary["formal"]) is not expect_formal:
        raise ValueError("dataset formal/smoke status differs from expectation")
    seen_episode_ids: set[str] = set()
    seen_group_ids: set[str] = set()
    seen_root_ids: set[str] = set()
    layout_splits: dict[str, str] = {}
    history_splits: dict[str, str] = {}
    history_targets: dict[str, str] = {}
    audited_frames = 0
    audited_groups = 0
    for split in SPLIT_ORDER:
        public_rows = read_jsonl(root / "public" / f"{split}.jsonl")
        scorer_rows = read_jsonl(root / "scorer_only" / f"{split}.jsonl")
        group_rows = read_jsonl(
            root / "scorer_only" / "groups" / f"{split}.jsonl"
        )
        public_by_id = {row["episode_id"]: row for row in public_rows}
        scorer_by_id = {row["episode_id"]: row for row in scorer_rows}
        if len(public_by_id) != len(public_rows) or len(scorer_by_id) != len(
            scorer_rows
        ):
            raise ValueError("duplicate episode id within split")
        if set(public_by_id) != set(scorer_by_id):
            raise ValueError("public and scorer denominators differ")
        if seen_episode_ids & set(public_by_id):
            raise ValueError("episode id crosses splits")
        seen_episode_ids.update(public_by_id)
        group_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
        group_history_hashes: dict[str, set[str]] = defaultdict(set)
        class_counts: Counter[str] = Counter()
        for episode_id, public in public_by_id.items():
            _public_fields_are_safe(public)
            private = scorer_by_id[episode_id]
            if private["split"] != split:
                raise ValueError("scorer split differs from file")
            source = public["input"]
            frames = source["frame_paths"]
            actions = tuple(Action(item) for item in source["actions"])
            states = tuple(state_from_mapping(item) for item in private["states"])
            spec = spec_from_mapping(private["world_spec"])
            rule = next(
                item
                for item in ALL_RULES
                if item.config_id.value == private["rule_config_id"]
            )
            if private.get("target") != rule.public_dict():
                raise ValueError("scorer target disagrees with rule_config_id")
            if private.get("input_sha256") != public_input_sha256(public):
                raise ValueError("scorer input fingerprint disagrees with public input")
            if len(frames) != len(actions) + 1 or len(states) != len(frames):
                raise ValueError("public/private frame-action-state counts differ")
            if execute(spec, actions, rule) != states:
                raise ValueError("scorer trace does not replay")
            if compatible_rules(spec, actions, states) != (rule,):
                raise ValueError("materialized history is not uniquely solvable")
            _audit_private_probes(private, spec=spec, rule=rule)
            pixel_hashes: list[str] = []
            for relative, state in zip(frames, states, strict=True):
                if (
                    not isinstance(relative, str)
                    or relative.startswith("/")
                    or ".." in relative.split("/")
                ):
                    raise ValueError("unsafe frame path")
                saved = (root / relative).read_bytes()
                rgb, expected_png = render_png(
                    spec,
                    state,
                    renderer=profile["renderer"],
                    resolution=profile["resolution"],
                )
                if saved != expected_png:
                    raise ValueError("saved PNG differs from exact symbolic rerender")
                if png_dimensions(saved) != (
                    profile["resolution"],
                    profile["resolution"],
                ):
                    raise ValueError("PNG dimensions differ from selected profile")
                _check_rendered_frame(
                    spec=spec,
                    state=state,
                    rgb=rgb,
                    renderer=profile["renderer"],
                    resolution=profile["resolution"],
                )
                pixel_hashes.append(hashlib.sha256(rgb).hexdigest())
                audited_frames += 1
            history_hash = _sha(
                {
                    "actions": [action.value for action in actions],
                    "pixel_hashes": pixel_hashes,
                }
            )
            previous_split = history_splits.setdefault(history_hash, split)
            if previous_split != split:
                raise ValueError("public history hash crosses splits")
            previous_target = history_targets.setdefault(
                history_hash,
                rule.config_id.value,
            )
            if previous_target != rule.config_id.value:
                raise ValueError("identical public history has conflicting targets")
            scenario_group_id = str(private["scenario_group_id"])
            group_members[scenario_group_id].append(private)
            group_history_hashes[scenario_group_id].add(history_hash)
            class_counts[str(private["rule_config_id"])] += 1

        if set(class_counts) != {"C0", "C1", "C2", "C3"}:
            raise ValueError(f"{split} is missing a rule class")
        if len(set(class_counts.values())) != 1:
            raise ValueError(f"{split} rule classes are not exactly balanced")

        if len(group_rows) != len(group_members):
            raise ValueError("group manifest denominator differs")
        manifest_group_ids = {
            str(row["scenario_group_id"]) for row in group_rows
        }
        if len(manifest_group_ids) != len(group_rows):
            raise ValueError("group manifest contains duplicate group ids")
        if manifest_group_ids != set(group_members):
            raise ValueError("group manifest membership differs from episodes")
        if seen_group_ids & manifest_group_ids:
            raise ValueError("scenario_group_id crosses splits")
        seen_group_ids.update(manifest_group_ids)

        split_root_ids = {str(row["root_family_id"]) for row in group_rows}
        if len(split_root_ids) != len(group_rows):
            raise ValueError("root_family_id is not one-to-one with groups")
        if seen_root_ids & split_root_ids:
            raise ValueError("root_family_id crosses splits")
        seen_root_ids.update(split_root_ids)

        expected_split = config["data"]["splits"][split]
        for group_row in group_rows:
            if group_row["split"] != split:
                raise ValueError("group manifest split differs")
            if group_row["layout_family"] != expected_split["layout_family"]:
                raise ValueError("group layout family differs from split contract")
            if group_row["action_family"] != expected_split["action_family"]:
                raise ValueError("group action family differs from split contract")
            layout_hash = group_row["layout_sha256"]
            previous_split = layout_splits.setdefault(layout_hash, split)
            if previous_split != split:
                raise ValueError("layout hash crosses splits")
            members = group_members[group_row["scenario_group_id"]]
            if {item["rule_config_id"] for item in members} != {
                "C0",
                "C1",
                "C2",
                "C3",
            }:
                raise ValueError("materialized group does not contain C0-C3")
            if len({item["root_family_id"] for item in members}) != 1:
                raise ValueError("group has multiple root families")
            if {
                str(item["root_family_id"]) for item in members
            } != {str(group_row["root_family_id"])}:
                raise ValueError("group root differs between manifests")
            if {
                str(item["episode_id"]) for item in members
            } != {str(item) for item in group_row["episode_ids"]}:
                raise ValueError("group episode membership differs between manifests")
            member_specs = {
                canonical_json(item["world_spec"]) for item in members
            }
            member_actions = {
                canonical_json(item["actions"]) for item in members
            }
            member_templates = {str(item["template_name"]) for item in members}
            if (
                len(member_specs) != 1
                or len(member_actions) != 1
                or len(member_templates) != 1
            ):
                raise ValueError("group members do not share one frozen shell")
            representative = members[0]
            spec = spec_from_mapping(representative["world_spec"])
            actions = tuple(Action(value) for value in representative["actions"])
            template_name = str(representative["template_name"])
            if _sha(spec.to_dict()) != group_row["layout_sha256"]:
                raise ValueError("group layout hash does not match world_spec")
            expected_shell_hash = _sha(
                {
                    "split": split,
                    "world_spec": spec.to_dict(),
                    "actions": [action.value for action in actions],
                    "template_name": template_name,
                }
            )
            if expected_shell_hash != group_row["shell_sha256"]:
                raise ValueError("group shell hash does not match its contents")

            distance = int(
                config["data"]["layout_families"][
                    expected_split["layout_family"]
                ]["switch_manhattan_distance"]
            )
            first_color = Color(group_row["first_switch_color"])
            movement_delta = tuple(int(value) for value in group_row["movement_delta"])
            blocked_delta = tuple(int(value) for value in group_row["blocked_delta"])
            if (
                movement_delta not in DIRECTION_TO_ACTION
                or blocked_delta not in DIRECTION_TO_ACTION
            ):
                raise ValueError("group movement metadata is not cardinal")
            first_switch = spec.switch_map[first_color]
            second_switch = spec.switch_map[first_color.other]
            if (
                second_switch.row
                != first_switch.row + movement_delta[0] * distance
                or second_switch.col
                != first_switch.col + movement_delta[1] * distance
            ):
                raise ValueError("switch geometry differs from layout metadata")
            allowed_patterns = {
                tuple(int(value) for value in pattern)
                for pattern in config["data"]["action_families"][
                    expected_split["action_family"]
                ]
            }
            matching_patterns: list[tuple[int, int]] = []
            for first_count, second_count in allowed_patterns:
                expected_actions = (
                    *((Action.INTERACT,) * first_count),
                    DIRECTION_TO_ACTION[blocked_delta],
                    *((DIRECTION_TO_ACTION[movement_delta],) * distance),
                    *((Action.INTERACT,) * second_count),
                    DIRECTION_TO_ACTION[blocked_delta],
                )
                if actions == expected_actions:
                    matching_patterns.append((first_count, second_count))
            if len(matching_patterns) != 1:
                raise ValueError("actions differ from the declared action family")
            first_count, second_count = matching_patterns[0]
            expected_template = (
                f"i{first_count}_i{second_count}_d{distance}_"
                f"b{DIRECTION_TO_ACTION[blocked_delta].value.lower()}"
            )
            if template_name != expected_template:
                raise ValueError("template_name differs from actual actions")
            representative_states = tuple(
                state_from_mapping(item) for item in representative["states"]
            )
            if representative_states[first_count] != representative_states[
                first_count + 1
            ]:
                raise ValueError("first declared blocked move is not a no-op")
            if representative_states[-2] != representative_states[-1]:
                raise ValueError("second declared blocked move is not a no-op")
            if len(group_history_hashes[str(group_row["scenario_group_id"])]) != 4:
                raise ValueError("C0-C3 rendered histories are not uniquely visible")
            terminal_states = {
                canonical_json(item["states"][-1]) for item in members
            }
            if len(terminal_states) != 1:
                raise ValueError("materialized group terminal state differs")
            terminal_paths = {
                public_by_id[item["episode_id"]]["input"]["frame_paths"][-1]
                for item in members
            }
            if len(terminal_paths) != 1:
                raise ValueError("materialized group terminal PNG differs")
            audited_groups += 1

        if bool(summary["formal"]):
            expected = config["data"]["splits"][split]
            if len(group_rows) != expected["groups"]:
                raise ValueError(f"{split} formal group count differs")
            if len(public_rows) != expected["episodes"]:
                raise ValueError(f"{split} formal episode count differs")

        if split == "train":
            trainer_rows = read_jsonl(
                root / "trainer_only" / "train_targets.jsonl"
            )
            trainer_by_id = {
                str(row["episode_id"]): row for row in trainer_rows
            }
            if len(trainer_by_id) != len(trainer_rows):
                raise ValueError("trainer targets contain duplicate episode ids")
            if set(trainer_by_id) != set(scorer_by_id):
                raise ValueError("trainer/scorer denominators differ")
            for episode_id, trainer in trainer_by_id.items():
                if set(trainer) != {"episode_id", "target"}:
                    raise ValueError("trainer target fields differ")
                if trainer["target"] != scorer_by_id[episode_id]["target"]:
                    raise ValueError("trainer target disagrees with scorer/executor")

    result = {
        "status": "PASS",
        "formal": bool(summary["formal"]),
        "protocol_id": config["protocol_id"],
        "resolved_config_sha256": expected_config_sha256,
        "selected_visual_profile": profile,
        "dataset_summary_sha256": hashlib.sha256(
            canonical_json(summary).encode("utf-8")
        ).hexdigest(),
        "registered_manifest_sha256": {
            relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
            for relative in registered_manifest_paths()
        },
        "scenario_groups": audited_groups,
        "episodes": len(seen_episode_ids),
        "frame_references": audited_frames,
        "cross_split_layout_overlap": 0,
        "cross_split_public_history_overlap": 0,
        "cross_split_group_overlap": 0,
        "cross_split_root_family_overlap": 0,
        "model_performance_checked": False,
    }
    (root / "audit_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def tuning_group_ids(
    config: Mapping[str, Any],
    group_rows: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    """Choose a deterministic, complete-group nested train subset."""

    requested = int(config["lora"]["tuning_train_groups"])
    if requested > len(group_rows):
        raise ValueError("tuning group request exceeds provided train groups")
    seed = int(config["lora"]["tuning_seed"])
    ranked = sorted(
        group_rows,
        key=lambda row: hashlib.sha256(
            f"{seed}|{row['scenario_group_id']}".encode("utf-8")
        ).hexdigest(),
    )
    return tuple(str(row["scenario_group_id"]) for row in ranked[:requested])
