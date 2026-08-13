from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .config import (
    SPLITS,
    ContractError,
    experiment_root,
    load_config,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .env import (
    ACTIONS,
    Action,
    Layout,
    State,
    TargetColor,
    audit_layout,
    distance_to_win,
    frame_id,
    initial_state,
    layout_from_dict,
    layout_id,
    layout_orbit_key,
    layout_to_dict,
    reachable_graph,
    sample_layout,
    shortest_plan,
    step,
    transition_kind,
)

PRIVATE_GAME_KEYS = frozenset({"private_target_color"})
MODEL_EVENT_KEYS = (
    "step_index",
    "frame_id",
    "next_frame_id",
    "action",
    "action_name",
    "status",
)


def data_paths(base: Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else Path(base)
    data = root / "data"
    return {
        "root": data,
        "layouts": data / "layouts",
        "transitions": data / "transitions",
        "query_graphs": data / "query_graphs",
        "games": data / "games",
        "images": data / "images",
        "latents": data / "latents",
        "audits": data / "audits",
    }


def _physical_state_key(state: State) -> tuple[int, int, bool]:
    return state.agent.row, state.agent.col, state.door_open


def _state_id(layout_name: str, state: State) -> str:
    return (
        f"{layout_name}:{state.agent.row}:{state.agent.col}:"
        f"{int(state.door_open)}:{int(state.terminated)}"
    )


def _state_dict(state: State) -> dict[str, Any]:
    return {
        "agent": [state.agent.row, state.agent.col],
        "door_open": state.door_open,
        "terminated": state.terminated,
    }


def _save_frame(
    images: Path | None,
    layout: Layout,
    state: State,
    *,
    resolution: int,
) -> str:
    identity, png = frame_id(layout, state, resolution=resolution)
    if images is not None:
        destination = images / f"{identity}.png"
        if destination.is_file():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != identity:
                raise ContractError(f"existing frame content changed: {destination}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(png)
    return identity


def _predictor_rows(
    root_id: str,
    level_index: int,
    layout: Layout,
    *,
    split: str,
    resolution: int,
    images: Path | None,
) -> list[dict[str, Any]]:
    name = layout_id(layout)
    graph = reachable_graph(layout, None)
    frames = {state: _save_frame(images, layout, state, resolution=resolution) for state in graph}
    rows: list[dict[str, Any]] = []
    for state in sorted(graph):
        for action in ACTIONS:
            successor = graph[state][action]
            rows.append(
                {
                    "split": split,
                    "root_id": root_id,
                    "level_index": level_index,
                    "layout_id": name,
                    "state_id": _state_id(name, state),
                    "next_state_id": _state_id(name, successor),
                    "state": _state_dict(state),
                    "next_state": _state_dict(successor),
                    "frame_id": frames[state],
                    "next_frame_id": frames[successor],
                    "action": int(action),
                    "action_name": action.name,
                    "kind": transition_kind(layout, state, action, successor, None),
                }
            )
    return rows


def _query_rows(
    root_id: str,
    game_id: str,
    level_index: int,
    layout: Layout,
    target_color: TargetColor,
    *,
    split: str,
    resolution: int,
    images: Path | None,
) -> tuple[list[dict[str, Any]], int]:
    name = layout_id(layout)
    graph = reachable_graph(layout, target_color)
    distances = distance_to_win(layout, target_color, graph)
    if set(graph) != set(distances):
        raise ContractError("query graph contains a state that cannot reach WIN")
    frames = {state: _save_frame(images, layout, state, resolution=resolution) for state in graph}
    rows: list[dict[str, Any]] = []
    for state in sorted(graph):
        if state.terminated:
            continue
        for action in ACTIONS:
            successor = graph[state][action]
            target_next_frame_ids = None
            if not successor.terminated:
                target_next_frame_ids = [
                    frames[graph[successor][candidate]] for candidate in ACTIONS
                ]
            rows.append(
                {
                    "split": split,
                    "root_id": root_id,
                    "game_id": game_id,
                    "level_index": level_index,
                    "layout_id": name,
                    "state_id": _state_id(name, state),
                    "next_state_id": _state_id(name, successor),
                    "frame_id": frames[state],
                    "next_frame_id": frames[successor],
                    "target_next_frame_ids": target_next_frame_ids,
                    "action": int(action),
                    "action_name": action.name,
                    "kind": transition_kind(layout, state, action, successor, target_color),
                    "status": "WIN" if successor.terminated else "CONTINUE",
                    "reward": 1.0 if successor.terminated else 0.0,
                    "terminal": successor.terminated,
                }
            )
    return rows, max(distances.values())


def _trajectory_events(
    layout: Layout,
    target_color: TargetColor,
    actions: tuple[Action, ...],
    *,
    gamma: float,
    resolution: int,
    images: Path | None,
) -> list[dict[str, Any]]:
    state = initial_state(layout)
    events: list[dict[str, Any]] = []
    for index, action in enumerate(actions):
        if state.terminated:
            raise ContractError("trajectory contains an action after WIN")
        successor = step(layout, state, action, target_color)
        events.append(
            {
                "step_index": index,
                "frame_id": _save_frame(images, layout, state, resolution=resolution),
                "next_frame_id": _save_frame(images, layout, successor, resolution=resolution),
                "action": int(action),
                "action_name": action.name,
                "status": "WIN" if successor.terminated else "CONTINUE",
                "reward": 1.0 if successor.terminated else 0.0,
                "discounted_return": 0.0,
            }
        )
        state = successor
    if not state.terminated or not events or events[-1]["status"] != "WIN":
        raise ContractError("registered support/query trajectory must end in WIN")
    final_index = len(events) - 1
    for index, event in enumerate(events):
        event["discounted_return"] = gamma ** (final_index - index)
    return events


def _game_id(root_id: str, target_color: TargetColor) -> str:
    return hashlib.sha256(f"{root_id}:{target_color.value}".encode("ascii")).hexdigest()[:16]


def _game_record(
    root_id: str,
    layouts: list[Layout],
    target_color: TargetColor,
    *,
    split: str,
    gamma: float,
    resolution: int,
    images: Path | None,
) -> dict[str, Any]:
    game_id = _game_id(root_id, target_color)
    support_actions = shortest_plan(layouts[0], target_color)
    support = {
        "level_index": 1,
        "layout_id": layout_id(layouts[0]),
        "trajectory_id": f"{game_id}:L1:support",
        "events": _trajectory_events(
            layouts[0],
            target_color,
            support_actions,
            gamma=gamma,
            resolution=resolution,
            images=images,
        ),
    }
    return {
        "split": split,
        "root_id": root_id,
        "game_id": game_id,
        "private_target_color": target_color.value,
        "support": support,
    }


def _root_id(layouts: list[Layout]) -> str:
    payload = ":".join(layout_id(layout) for layout in layouts)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()[:16]


def _expected_root_artifacts(
    root_row: dict[str, Any],
    *,
    split: str,
    resolution: int,
    gamma: float,
    images: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int]:
    root_id = str(root_row["root_id"])
    layouts = [layout_from_dict(level["layout"]) for level in root_row["levels"]]
    predictor: list[dict[str, Any]] = []
    for level_index, layout in enumerate(layouts, start=1):
        predictor.extend(
            _predictor_rows(
                root_id,
                level_index,
                layout,
                split=split,
                resolution=resolution,
                images=images,
            )
        )
    games: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    max_distance = 0
    for target_color in (TargetColor.GREEN, TargetColor.BLUE):
        game = _game_record(
            root_id,
            layouts,
            target_color,
            split=split,
            gamma=gamma,
            resolution=resolution,
            images=images,
        )
        games.append(game)
        for level_index in (2, 3):
            rows, distance = _query_rows(
                root_id,
                str(game["game_id"]),
                level_index,
                layouts[level_index - 1],
                target_color,
                split=split,
                resolution=resolution,
                images=images,
            )
            query_rows.extend(rows)
            max_distance = max(max_distance, distance)
    return predictor, query_rows, games, max_distance


def generate_data(*, base: Path | None = None, force: bool = False) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    paths = data_paths(root)
    if paths["root"].exists() and any(paths["root"].iterdir()) and not force:
        raise ContractError("data already exists; use force=True only for a deliberate rebuild")
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)

    recipe = config["data"]
    minimum_actions, maximum_actions = map(int, recipe["oracle_action_range"])
    maximum_extra_walls = int(recipe["maximum_extra_walls"])
    resolution = int(config["task"]["render_resolution"])
    gamma = float(recipe["return_gamma"])
    used_orbits: dict[str, str] = {}
    summary: dict[str, Any] = {"protocol_id": config["protocol_id"], "splits": {}}
    for split in SPLITS:
        rng = random.Random(int(recipe["generation_seeds"][split]))
        roots: list[dict[str, Any]] = []
        predictor: list[dict[str, Any]] = []
        query_rows: list[dict[str, Any]] = []
        games: list[dict[str, Any]] = []
        target_roots = int(recipe["root_counts"][split])
        max_distance = 0
        while len(roots) < target_roots:
            layouts: list[Layout] = []
            local_orbits: set[str] = set()
            attempts = 0
            while len(layouts) < 3:
                attempts += 1
                if attempts > 60_000:
                    raise RuntimeError(f"could not complete a unique three-layout {split} root")
                layout = sample_layout(
                    rng,
                    minimum_actions=minimum_actions,
                    maximum_actions=maximum_actions,
                    maximum_extra_walls=maximum_extra_walls,
                )
                orbit = layout_orbit_key(layout)
                if orbit in used_orbits or orbit in local_orbits:
                    continue
                local_orbits.add(orbit)
                layouts.append(layout)
            root_id = _root_id(layouts)
            if any(str(row["root_id"]) == root_id for row in roots):
                continue
            for orbit in local_orbits:
                used_orbits[orbit] = split
            levels: list[dict[str, Any]] = []
            for level_index, layout in enumerate(layouts, start=1):
                lengths = audit_layout(
                    layout,
                    minimum_actions=minimum_actions,
                    maximum_actions=maximum_actions,
                )
                levels.append(
                    {
                        "level_index": level_index,
                        "layout_id": layout_id(layout),
                        "orbit_key": layout_orbit_key(layout),
                        "oracle_actions_private": lengths,
                        "layout": layout_to_dict(layout),
                    }
                )
            root_row = {"split": split, "root_id": root_id, "levels": levels}
            roots.append(root_row)
            root_predictor, root_queries, root_games, root_distance = _expected_root_artifacts(
                root_row,
                split=split,
                resolution=resolution,
                gamma=gamma,
                images=paths["images"],
            )
            predictor.extend(root_predictor)
            query_rows.extend(root_queries)
            games.extend(root_games)
            max_distance = max(max_distance, root_distance)

        bellman_rounds = int(config["training"]["terminal_value"]["bellman_rounds"])
        if max_distance >= bellman_rounds:
            raise ContractError(
                f"{split} query max distance {max_distance} is not below "
                f"the {bellman_rounds} registered Bellman rounds"
            )
        write_jsonl(paths["layouts"] / f"{split}.jsonl", roots)
        write_jsonl(paths["transitions"] / f"{split}.jsonl", predictor)
        write_jsonl(paths["query_graphs"] / f"{split}.jsonl", query_rows)
        write_jsonl(paths["games"] / f"{split}.jsonl", games)
        summary["splits"][split] = {
            "base_roots": len(roots),
            "layouts": 3 * len(roots),
            "target_twins": len(games),
            "predictor_transitions": len(predictor),
            "query_transitions": len(query_rows),
            "unique_frames": len(
                {row["frame_id"] for row in predictor} | {row["next_frame_id"] for row in predictor}
            ),
            "predictor_transition_kinds": dict(
                sorted(Counter(row["kind"] for row in predictor).items())
            ),
            "query_max_shortest_distance": max_distance,
        }
    write_json(paths["audits"] / "data_summary.json", summary)
    return summary


def load_base_roots(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ContractError(f"unknown split: {split}")
    return read_jsonl(data_paths(base)["layouts"] / f"{split}.jsonl")


def load_predictor_rows(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ContractError(f"unknown split: {split}")
    return read_jsonl(data_paths(base)["transitions"] / f"{split}.jsonl")


def load_query_rows(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ContractError(f"unknown split: {split}")
    return read_jsonl(data_paths(base)["query_graphs"] / f"{split}.jsonl")


def load_private_game_records(
    split: str,
    *,
    base: Path | None = None,
) -> list[dict[str, Any]]:
    """Load evaluator-only records, including the private twin identity."""

    if split not in SPLITS:
        raise ContractError(f"unknown split: {split}")
    return read_jsonl(data_paths(base)["games"] / f"{split}.jsonl")


def _model_event(event: dict[str, Any]) -> dict[str, Any]:
    if not set(MODEL_EVENT_KEYS) <= set(event):
        raise ContractError("trajectory event is missing a model-facing field")
    return {key: event[key] for key in MODEL_EVENT_KEYS}


def model_facing_game_record(record: dict[str, Any]) -> dict[str, Any]:
    """Build the history-observation view; labels and private metadata are dropped.

    ``root_id`` and ``game_id`` remain only to pair the unique L1 support with
    query-graph rows. They are orchestration metadata and must not be tensorized.
    """

    if not PRIVATE_GAME_KEYS <= set(record):
        raise ContractError("private game record lacks target identity")
    support = record["support"]
    return {
        "root_id": str(record["root_id"]),
        "game_id": str(record["game_id"]),
        "support": {
            "level_index": 1,
            "trajectory_id": str(support["trajectory_id"]),
            "events": [_model_event(event) for event in support["events"]],
        },
    }


def load_game_records(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    """Load the sanitized model-facing history records (never target labels)."""

    return [
        model_facing_game_record(record) for record in load_private_game_records(split, base=base)
    ]


def verify_data(
    *,
    base: Path | None = None,
    splits: Iterable[str] = SPLITS,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    paths = data_paths(root)
    requested = tuple(splits)
    if not requested or any(split not in SPLITS for split in requested):
        raise ContractError("verification splits must be non-empty and registered")
    resolution = int(config["task"]["render_resolution"])
    minimum_actions, maximum_actions = map(int, config["data"]["oracle_action_range"])
    gamma = float(config["data"]["return_gamma"])
    orbit_owner: dict[str, str] = {}
    summary: dict[str, Any] = {"protocol_id": config["protocol_id"], "splits": {}}
    for split in requested:
        roots = load_base_roots(split, base=root)
        predictor = load_predictor_rows(split, base=root)
        query_rows = load_query_rows(split, base=root)
        private_games = load_private_game_records(split, base=root)
        if len(roots) != int(config["data"]["root_counts"][split]):
            raise ContractError(f"{split} base-root count changed")
        if len(private_games) != 2 * len(roots):
            raise ContractError(f"{split} does not contain exactly two target twins per root")

        expected_predictor: list[dict[str, Any]] = []
        expected_queries: list[dict[str, Any]] = []
        expected_games: list[dict[str, Any]] = []
        max_distance = 0
        for root_row in roots:
            if root_row.get("split") != split or len(root_row.get("levels", [])) != 3:
                raise ContractError("base root must contain exactly L1/L2/L3")
            layouts: list[Layout] = []
            for expected_level, level in enumerate(root_row["levels"], start=1):
                if int(level["level_index"]) != expected_level:
                    raise ContractError("level indices must be 1,2,3")
                layout = layout_from_dict(level["layout"])
                if layout_id(layout) != level["layout_id"]:
                    raise ContractError("layout identity changed")
                orbit = layout_orbit_key(layout)
                if orbit != level["orbit_key"]:
                    raise ContractError("layout D4 identity changed")
                if orbit in orbit_owner:
                    raise ContractError(
                        f"D4-equivalent layout occurs in {orbit_owner[orbit]} and {split}"
                    )
                orbit_owner[orbit] = split
                lengths = audit_layout(
                    layout,
                    minimum_actions=minimum_actions,
                    maximum_actions=maximum_actions,
                )
                if level.get("oracle_actions_private") != lengths:
                    raise ContractError("private layout audit metadata changed")
                layouts.append(layout)
            if _root_id(layouts) != root_row["root_id"]:
                raise ContractError("base-root identity changed")
            root_predictor, root_queries, root_games, root_distance = _expected_root_artifacts(
                root_row,
                split=split,
                resolution=resolution,
                gamma=gamma,
                images=None,
            )
            expected_predictor.extend(root_predictor)
            expected_queries.extend(root_queries)
            expected_games.extend(root_games)
            max_distance = max(max_distance, root_distance)

            # The target bit can affect status/reward, never pixels. Compare all
            # physical states shared by the two target-conditioned graphs.
            for layout in layouts:
                green = reachable_graph(layout, TargetColor.GREEN)
                blue = reachable_graph(layout, TargetColor.BLUE)
                green_frames = {
                    _physical_state_key(state): frame_id(layout, state, resolution=resolution)
                    for state in green
                }
                blue_frames = {
                    _physical_state_key(state): frame_id(layout, state, resolution=resolution)
                    for state in blue
                }
                for physical in set(green_frames) & set(blue_frames):
                    if green_frames[physical] != blue_frames[physical]:
                        raise ContractError("target twins differ in RGB for one physical state")

        if predictor != expected_predictor:
            raise ContractError(f"{split} predictor graph differs from regenerated dynamics")
        if query_rows != expected_queries:
            raise ContractError(f"{split} query Bellman graph differs from regenerated dynamics")
        if private_games != expected_games:
            raise ContractError(f"{split} support/query trajectory bank differs")
        sanitized = [model_facing_game_record(record) for record in private_games]
        if any(
            PRIVATE_GAME_KEYS & set(record)
            or any(PRIVATE_GAME_KEYS & set(event) for event in record["support"]["events"])
            for record in sanitized
        ):
            raise ContractError("private target identity leaked into model-facing history")

        frame_ids: set[str] = set()
        for row in predictor + query_rows:
            frame_ids.add(str(row["frame_id"]))
            frame_ids.add(str(row["next_frame_id"]))
            if row.get("target_next_frame_ids") is not None:
                frame_ids.update(map(str, row["target_next_frame_ids"]))
        for identity in frame_ids:
            path = paths["images"] / f"{identity}.png"
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != identity:
                raise ContractError(f"missing or changed frame: {identity}")
        bellman_rounds = int(config["training"]["terminal_value"]["bellman_rounds"])
        if max_distance >= bellman_rounds:
            raise ContractError("Bellman rounds do not cover the maximum query distance")
        summary["splits"][split] = {
            "base_roots": len(roots),
            "target_twins": len(private_games),
            "predictor_transitions": len(predictor),
            "query_transitions": len(query_rows),
            "query_max_shortest_distance": max_distance,
        }
    return summary


def iter_frame_paths(
    splits: Iterable[str],
    *,
    base: Path | None = None,
) -> list[tuple[str, Path]]:
    paths = data_paths(base)
    identities: set[str] = set()
    for split in splits:
        for row in load_predictor_rows(split, base=base) + load_query_rows(split, base=base):
            identities.add(str(row["frame_id"]))
            identities.add(str(row["next_frame_id"]))
            if row.get("target_next_frame_ids") is not None:
                identities.update(map(str, row["target_next_frame_ids"]))
    return [(identity, paths["images"] / f"{identity}.png") for identity in sorted(identities)]
