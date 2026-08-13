from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
    optimal_action_mask,
    physical_state_key,
    reachable_graph,
    sample_layout,
    shortest_plan,
    step,
    transition_kind,
)

LATENT_TOKENS, LATENT_DIM, ACTION_COUNT = 49, 768, 5
PRIVATE_KEYS = frozenset(
    {
        "private_target_color",
        "q_green",
        "q_blue",
        "optimal_mask_green",
        "optimal_mask_blue",
        "critical",
    }
)
MODEL_EVENT_KEYS = ("step_index", "frame_id", "next_frame_id", "action", "status")


def data_paths(base: Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else Path(base)
    data = root / "data"
    return {
        "root": data,
        "layouts": data / "layouts",
        "transitions": data / "transitions",
        "paired": data / "paired_query_graphs",
        "legacy": data / "legacy_query_graphs",
        "games": data / "games",
        "images": data / "images",
        "latents": data / "latents",
        "audits": data / "audits",
    }


def _state_id(name: str, state: State) -> str:
    return (
        f"{name}:{state.agent.row}:{state.agent.col}:{int(state.door_open)}:{int(state.terminated)}"
    )


def _state_dict(state: State) -> dict[str, Any]:
    return {
        "agent": [state.agent.row, state.agent.col],
        "door_open": state.door_open,
        "terminated": state.terminated,
    }


def _save_frame(images: Path | None, layout: Layout, state: State, *, resolution: int) -> str:
    identity, png = frame_id(layout, state, resolution=resolution)
    if images is not None:
        destination = images / f"{identity}.png"
        if (
            destination.exists()
            and hashlib.sha256(destination.read_bytes()).hexdigest() != identity
        ):
            raise ContractError("existing frame content changed")
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(png)
    return identity


def _predictor_rows(
    root_id: str, level: int, layout: Layout, *, split: str, resolution: int, images: Path | None
) -> list[dict[str, Any]]:
    name, graph = layout_id(layout), reachable_graph(layout, None)
    frames = {state: _save_frame(images, layout, state, resolution=resolution) for state in graph}
    return [
        {
            "split": split,
            "root_id": root_id,
            "level_index": level,
            "layout_id": name,
            "state_id": _state_id(name, state),
            "next_state_id": _state_id(name, graph[state][action]),
            "state": _state_dict(state),
            "next_state": _state_dict(graph[state][action]),
            "frame_id": frames[state],
            "next_frame_id": frames[graph[state][action]],
            "action": int(action),
            "action_name": action.name,
            "kind": transition_kind(layout, state, action, graph[state][action]),
        }
        for state in sorted(graph)
        for action in ACTIONS
    ]


def _trajectory_events(
    layout: Layout,
    target: TargetColor,
    *,
    resolution: int,
    images: Path | None,
) -> list[dict[str, Any]]:
    state, events = initial_state(layout), []
    for index, action in enumerate(shortest_plan(layout, target)):
        successor = step(layout, state, action, target)
        events.append(
            {
                "step_index": index,
                "frame_id": _save_frame(images, layout, state, resolution=resolution),
                "next_frame_id": _save_frame(images, layout, successor, resolution=resolution),
                "action": int(action),
                "action_name": action.name,
                "status": "WIN" if successor.terminated else "CONTINUE",
            }
        )
        state = successor
    if not events or events[-1]["status"] != "WIN":
        raise ContractError("support must be a real complete L1 success")
    return events


def _game_record(
    root_id: str,
    layout: Layout,
    target: TargetColor,
    *,
    split: str,
    resolution: int,
    images: Path | None,
) -> dict[str, Any]:
    game_id = hashlib.sha256(f"{root_id}:{target.value}".encode()).hexdigest()[:16]
    return {
        "split": split,
        "root_id": root_id,
        "game_id": game_id,
        "private_target_color": target.value,
        "support": {
            "level_index": 1,
            "trajectory_id": f"{game_id}:L1:support",
            "events": _trajectory_events(layout, target, resolution=resolution, images=images),
        },
    }


def _paired_rows(
    root_id: str,
    level: int,
    layout: Layout,
    *,
    split: str,
    gamma: float,
    resolution: int,
    images: Path | None,
) -> list[dict[str, Any]]:
    """Create one row per shared physical state with evaluator/trainer-side targets.

    The five returns and optimal sets are derived only from real graphs and WIN.
    They remain dataset targets and are never included in a model input tensor.
    """

    graphs = {color: reachable_graph(layout, color) for color in TargetColor}
    distances = {color: distance_to_win(layout, color, graphs[color]) for color in TargetColor}
    states = {
        color: {physical_state_key(state): state for state in graph if not state.terminated}
        for color, graph in graphs.items()
    }
    physicals = sorted(set(states[TargetColor.GREEN]) & set(states[TargetColor.BLUE]))
    name, rows = layout_id(layout), []
    for physical in physicals:
        green_state = states[TargetColor.GREEN][physical]
        physical_state = State(green_state.agent, green_state.door_open)
        current_id = _save_frame(images, layout, physical_state, resolution=resolution)
        next_ids = []
        for action in ACTIONS:
            successor = step(layout, physical_state, action, None)
            next_ids.append(_save_frame(images, layout, successor, resolution=resolution))
        masks, q_values = {}, {}
        for color in TargetColor:
            state, graph, distance = states[color][physical], graphs[color], distances[color]
            masks[color] = optimal_action_mask(graph, distance, state)
            q_values[color] = [float(gamma ** distance[graph[state][action]]) for action in ACTIONS]
        rows.append(
            {
                "split": split,
                "root_id": root_id,
                "level_index": level,
                "layout_id": name,
                "physical_state_id": _state_id(name, physical_state),
                "state": _state_dict(physical_state),
                "frame_id": current_id,
                "next_frame_ids": next_ids,
                "actions": [int(action) for action in ACTIONS],
                "q_green": q_values[TargetColor.GREEN],
                "q_blue": q_values[TargetColor.BLUE],
                "optimal_mask_green": list(masks[TargetColor.GREEN]),
                "optimal_mask_blue": list(masks[TargetColor.BLUE]),
                "critical": masks[TargetColor.GREEN] != masks[TargetColor.BLUE],
            }
        )
    return rows


def _legacy_query_rows(
    root_id: str,
    level: int,
    layout: Layout,
    target: TargetColor,
    *,
    split: str,
    resolution: int,
    images: Path | None,
) -> list[dict[str, Any]]:
    """Exact target-specific v3 graph used only by the A0 replication arm."""

    name, graph = layout_id(layout), reachable_graph(layout, target)
    frames = {state: _save_frame(images, layout, state, resolution=resolution) for state in graph}
    game_id = hashlib.sha256(f"{root_id}:{target.value}".encode()).hexdigest()[:16]
    rows = []
    for state in sorted(graph):
        if state.terminated:
            continue
        for action in ACTIONS:
            successor = graph[state][action]
            rows.append(
                {
                    "split": split,
                    "root_id": root_id,
                    "game_id": game_id,
                    "level_index": level,
                    "layout_id": name,
                    "state_id": _state_id(name, state),
                    "frame_id": frames[state],
                    "next_frame_id": frames[successor],
                    "target_next_frame_ids": None
                    if successor.terminated
                    else [frames[graph[successor][candidate]] for candidate in ACTIONS],
                    "action": int(action),
                    "terminal": successor.terminated,
                    "status": "WIN" if successor.terminated else "CONTINUE",
                }
            )
    return rows


def _root_id(layouts: Sequence[Layout]) -> str:
    return hashlib.sha256(":".join(layout_id(layout) for layout in layouts).encode()).hexdigest()[
        :16
    ]


def _replay_excluded_orbits(recipe: Mapping[str, Any]) -> dict[str, str]:
    """Deterministically replay the registered predecessor layout bank."""

    used: dict[str, str] = {}
    minimum, maximum = map(int, recipe["oracle_action_range"])
    for split in SPLITS:
        rng, roots = random.Random(int(recipe["generation_seeds"][split])), set()
        while len(roots) < int(recipe["root_counts"][split]):
            layouts, local, attempts = [], set(), 0
            while len(layouts) < 3:
                attempts += 1
                if attempts > 60_000:
                    raise RuntimeError("could not replay predecessor layout bank")
                layout = sample_layout(
                    rng,
                    minimum_actions=minimum,
                    maximum_actions=maximum,
                    maximum_extra_walls=int(recipe["maximum_extra_walls"]),
                )
                orbit = layout_orbit_key(layout)
                if orbit in used or orbit in local:
                    continue
                local.add(orbit)
                layouts.append(layout)
            identity = _root_id(layouts)
            if identity in roots:
                continue
            roots.add(identity)
            used.update({orbit: str(recipe["protocol_id"]) for orbit in local})
    digest = hashlib.sha256("\n".join(sorted(used)).encode()).hexdigest()
    if (
        len(used) != int(recipe["expected_d4_orbit_count"])
        or digest != recipe["d4_orbit_set_sha256"]
    ):
        raise ContractError("predecessor D4 orbit commitment differs")
    return used


def _replay_registered_roots(
    config: Mapping[str, Any], splits: Iterable[str] = SPLITS
) -> dict[str, list[dict[str, Any]]]:
    """Rebuild the exact registered root/layout grid without reading generated data."""

    recipe = config["data"]
    used = _replay_excluded_orbits(recipe["predecessor_exclusion"])
    minimum, maximum = map(int, recipe["oracle_action_range"])
    requested = tuple(splits)
    if not requested or any(split not in SPLITS for split in requested):
        raise ContractError("registered replay splits invalid")
    last_index = max(SPLITS.index(split) for split in requested)
    result: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS[: last_index + 1]:
        rng, roots = random.Random(int(recipe["generation_seeds"][split])), []
        while len(roots) < int(recipe["root_counts"][split]):
            layouts, local, attempts = [], set(), 0
            while len(layouts) < 3:
                attempts += 1
                if attempts > 60_000:
                    raise RuntimeError("could not replay registered v3.1 roots")
                layout = sample_layout(
                    rng,
                    minimum_actions=minimum,
                    maximum_actions=maximum,
                    maximum_extra_walls=int(recipe["maximum_extra_walls"]),
                )
                orbit = layout_orbit_key(layout)
                if orbit in used or orbit in local:
                    continue
                local.add(orbit)
                layouts.append(layout)
            identity = _root_id(layouts)
            if any(row["root_id"] == identity for row in roots):
                continue
            used.update({orbit: split for orbit in local})
            roots.append(
                {
                    "split": split,
                    "root_id": identity,
                    "levels": [
                        {
                            "level_index": index,
                            "layout_id": layout_id(layout),
                            "orbit_key": layout_orbit_key(layout),
                            "oracle_actions_private": audit_layout(
                                layout,
                                minimum_actions=minimum,
                                maximum_actions=maximum,
                            ),
                            "layout": layout_to_dict(layout),
                        }
                        for index, layout in enumerate(layouts, 1)
                    ],
                }
            )
        if split in requested:
            result[split] = roots
    return result


def generate_data(*, base: Path | None = None, force: bool = False) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config, paths = load_config(root / "config" / "experiment.json"), data_paths(root)
    if paths["root"].exists() and any(paths["root"].iterdir()) and not force:
        raise ContractError("data already exists; deliberate regeneration requires force=True")
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    recipe = config["data"]
    predecessor = recipe.get("predecessor_exclusion")
    if not isinstance(predecessor, dict):
        raise ContractError("data.predecessor_exclusion recipe is required")
    used_orbits = _replay_excluded_orbits(predecessor)
    excluded_count = len(used_orbits)
    resolution, gamma = int(config["task"]["render_resolution"]), float(recipe["return_gamma"])
    minimum, maximum = map(int, recipe["oracle_action_range"])
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "predecessor_excluded_d4_orbits": excluded_count,
        "splits": {},
    }
    for split in SPLITS:
        rng, roots, predictor, paired, legacy, games = (
            random.Random(int(recipe["generation_seeds"][split])),
            [],
            [],
            [],
            [],
            [],
        )
        while len(roots) < int(recipe["root_counts"][split]):
            layouts, local_orbits, attempts = [], set(), 0
            while len(layouts) < 3:
                attempts += 1
                if attempts > 60_000:
                    raise RuntimeError(f"could not complete unique {split} root")
                layout = sample_layout(
                    rng,
                    minimum_actions=minimum,
                    maximum_actions=maximum,
                    maximum_extra_walls=int(recipe["maximum_extra_walls"]),
                )
                orbit = layout_orbit_key(layout)
                if orbit in used_orbits or orbit in local_orbits:
                    continue
                local_orbits.add(orbit)
                layouts.append(layout)
            identity = _root_id(layouts)
            if any(row["root_id"] == identity for row in roots):
                continue
            used_orbits.update({orbit: split for orbit in local_orbits})
            levels = [
                {
                    "level_index": index,
                    "layout_id": layout_id(layout),
                    "orbit_key": layout_orbit_key(layout),
                    "oracle_actions_private": audit_layout(
                        layout, minimum_actions=minimum, maximum_actions=maximum
                    ),
                    "layout": layout_to_dict(layout),
                }
                for index, layout in enumerate(layouts, 1)
            ]
            roots.append({"split": split, "root_id": identity, "levels": levels})
            for level, layout in enumerate(layouts, 1):
                predictor.extend(
                    _predictor_rows(
                        identity,
                        level,
                        layout,
                        split=split,
                        resolution=resolution,
                        images=paths["images"],
                    )
                )
                if level in (2, 3):
                    paired.extend(
                        _paired_rows(
                            identity,
                            level,
                            layout,
                            split=split,
                            gamma=gamma,
                            resolution=resolution,
                            images=paths["images"],
                        )
                    )
                    for color in TargetColor:
                        legacy.extend(
                            _legacy_query_rows(
                                identity,
                                level,
                                layout,
                                color,
                                split=split,
                                resolution=resolution,
                                images=paths["images"],
                            )
                        )
            games.extend(
                _game_record(
                    identity,
                    layouts[0],
                    color,
                    split=split,
                    resolution=resolution,
                    images=paths["images"],
                )
                for color in TargetColor
            )
        write_jsonl(paths["layouts"] / f"{split}.jsonl", roots)
        write_jsonl(paths["transitions"] / f"{split}.jsonl", predictor)
        write_jsonl(paths["paired"] / f"{split}.jsonl", paired)
        write_jsonl(paths["legacy"] / f"{split}.jsonl", legacy)
        write_jsonl(paths["games"] / f"{split}.jsonl", games)
        summary["splits"][split] = {
            "base_roots": len(roots),
            "target_twins": len(games),
            "predictor_transitions": len(predictor),
            "paired_states": len(paired),
            "legacy_query_transitions": len(legacy),
            "critical_states": sum(bool(row["critical"]) for row in paired),
            "critical_by_level": dict(
                sorted(
                    Counter(str(row["level_index"]) for row in paired if row["critical"]).items()
                )
            ),
        }
    write_json(paths["audits"] / "data_summary.json", summary)
    return summary


def _load(split: str, key: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ContractError(f"unknown split: {split}")
    return read_jsonl(data_paths(base)[key] / f"{split}.jsonl")


def load_base_roots(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return _load(split, "layouts", base=base)


def load_predictor_rows(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return _load(split, "transitions", base=base)


def load_paired_rows(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return _load(split, "paired", base=base)


def load_legacy_query_rows(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return _load(split, "legacy", base=base)


def load_private_game_records(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return _load(split, "games", base=base)


def model_facing_game_record(record: Mapping[str, Any]) -> dict[str, Any]:
    if "private_target_color" not in record:
        raise ContractError("private record lacks target identity")
    support = record["support"]
    return {
        "root_id": str(record["root_id"]),
        "game_id": str(record["game_id"]),
        "support": {
            "trajectory_id": str(support["trajectory_id"]),
            "events": [
                {key: event[key] for key in MODEL_EVENT_KEYS} for event in support["events"]
            ],
        },
    }


def load_game_records(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return [
        model_facing_game_record(record) for record in load_private_game_records(split, base=base)
    ]


def verify_data(*, base: Path | None = None, splits: Iterable[str] = SPLITS) -> dict[str, Any]:
    root, requested = (experiment_root() if base is None else Path(base)), tuple(splits)
    config, paths = (
        load_config(
            (experiment_root() if base is None else Path(base)) / "config" / "experiment.json"
        ),
        data_paths(root),
    )
    if not requested or any(split not in SPLITS for split in requested):
        raise ContractError("verification splits invalid")
    expected_roots = _replay_registered_roots(config, requested)
    owner = _replay_excluded_orbits(config["data"]["predecessor_exclusion"])
    summary = {"protocol_id": config["protocol_id"], "splits": {}}
    bellman_rounds = int(
        config["training"]["arm_definitions"]["a0_legacy_joint_fqi"]["bellman_rounds"]
    )
    for split in requested:
        roots, predictor, paired, legacy, games = (
            load_base_roots(split, base=root),
            load_predictor_rows(split, base=root),
            load_paired_rows(split, base=root),
            load_legacy_query_rows(split, base=root),
            load_private_game_records(split, base=root),
        )
        if roots != expected_roots[split]:
            raise ContractError(f"{split} roots/layouts differ from registered seed replay")
        if len(roots) != config["data"]["root_counts"][split] or len(games) != 2 * len(roots):
            raise ContractError(f"{split} fixed root/twin denominator changed")
        root_ids = {row["root_id"] for row in roots}
        if {row["root_id"] for row in paired} != root_ids:
            raise ContractError("paired graph does not cover each root")
        by_pair: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        tie_tolerance = float(config["data"]["graph_return_tie_tolerance"])
        maximum_graph_distance = 0
        for row in paired:
            by_pair[(row["root_id"], int(row["level_index"]))].append(row)
            if row["actions"] != list(range(ACTION_COUNT)):
                raise ContractError("paired action order changed")
            for color in ("green", "blue"):
                q, mask = row[f"q_{color}"], row[f"optimal_mask_{color}"]
                if len(q) != ACTION_COUNT or len(mask) != ACTION_COUNT or not any(mask):
                    raise ContractError("paired return/optimal set malformed")
                maximum = max(q)
                if mask != [
                    math.isclose(value, maximum, rel_tol=0, abs_tol=tie_tolerance) for value in q
                ]:
                    raise ContractError("optimal set is not exact return argmax")
            if bool(row["critical"]) != (row["optimal_mask_green"] != row["optimal_mask_blue"]):
                raise ContractError("critical-state definition changed")
        if set(by_pair) != {(root_id, level) for root_id in root_ids for level in (2, 3)}:
            raise ContractError("paired state grid missing a query level")
        for root_row in roots:
            if root_row["split"] != split or len(root_row["levels"]) != 3:
                raise ContractError("root layout grid malformed")
            expected_predictor: list[dict[str, Any]] = []
            expected_paired: list[dict[str, Any]] = []
            expected_legacy: list[dict[str, Any]] = []
            expected_games: list[dict[str, Any]] = []
            layouts: list[Layout] = []
            for level in root_row["levels"]:
                layout = layout_from_dict(level["layout"])
                layouts.append(layout)
                orbit = layout_orbit_key(layout)
                if orbit != level["orbit_key"] or orbit in owner:
                    raise ContractError("D4 isolation/identity violated")
                owner[orbit] = split
                level_index = int(level["level_index"])
                expected_predictor.extend(
                    _predictor_rows(
                        root_row["root_id"],
                        level_index,
                        layout,
                        split=split,
                        resolution=int(config["task"]["render_resolution"]),
                        images=None,
                    )
                )
                if level_index in (2, 3):
                    expected_paired.extend(
                        _paired_rows(
                            root_row["root_id"],
                            level_index,
                            layout,
                            split=split,
                            gamma=float(config["data"]["return_gamma"]),
                            resolution=int(config["task"]["render_resolution"]),
                            images=None,
                        )
                    )
                    for color in TargetColor:
                        distances = distance_to_win(layout, color)
                        if set(distances) != set(reachable_graph(layout, color)):
                            raise ContractError("query graph contains a state without a WIN path")
                        maximum_graph_distance = max(
                            maximum_graph_distance, max(distances.values())
                        )
                        expected_legacy.extend(
                            _legacy_query_rows(
                                root_row["root_id"],
                                level_index,
                                layout,
                                color,
                                split=split,
                                resolution=int(config["task"]["render_resolution"]),
                                images=None,
                            )
                        )
            for color in TargetColor:
                expected_games.append(
                    _game_record(
                        root_row["root_id"],
                        layouts[0],
                        color,
                        split=split,
                        resolution=int(config["task"]["render_resolution"]),
                        images=None,
                    )
                )
            if [
                row for row in predictor if row["root_id"] == root_row["root_id"]
            ] != expected_predictor:
                raise ContractError("predictor graph differs from regeneration")
            if [row for row in paired if row["root_id"] == root_row["root_id"]] != expected_paired:
                raise ContractError("paired graph returns/labels differ from regeneration")
            if [row for row in legacy if row["root_id"] == root_row["root_id"]] != expected_legacy:
                raise ContractError("legacy target graph differs from regeneration")
            if [row for row in games if row["root_id"] == root_row["root_id"]] != expected_games:
                raise ContractError("L1 support differs from regeneration")
        sanitized = [model_facing_game_record(record) for record in games]
        if any(PRIVATE_KEYS & set(record) for record in sanitized):
            raise ContractError("private target leaked into model-facing history")
        identities = set()
        for row in predictor:
            identities.update((row["frame_id"], row["next_frame_id"]))
        for row in paired:
            identities.add(row["frame_id"])
            identities.update(row["next_frame_ids"])
        for row in legacy:
            identities.update((row["frame_id"], row["next_frame_id"]))
            if row["target_next_frame_ids"] is not None:
                identities.update(row["target_next_frame_ids"])
        for game in games:
            for event in game["support"]["events"]:
                identities.update((event["frame_id"], event["next_frame_id"]))
        for identity in identities:
            path = paths["images"] / f"{identity}.png"
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != identity:
                raise ContractError(f"missing/changed frame {identity}")
        summary["splits"][split] = {
            "base_roots": len(roots),
            "paired_states": len(paired),
            "critical_states": sum(bool(row["critical"]) for row in paired),
            "maximum_query_graph_distance": maximum_graph_distance,
        }
        if maximum_graph_distance >= bellman_rounds:
            raise ContractError("A0 Bellman rounds do not cover the registered query graph")
    return summary


def iter_frame_paths(splits: Iterable[str], *, base: Path | None = None) -> list[tuple[str, Path]]:
    paths, identities = data_paths(base), set()
    for split in splits:
        for row in load_predictor_rows(split, base=base):
            identities.update((row["frame_id"], row["next_frame_id"]))
        for row in load_paired_rows(split, base=base):
            identities.add(row["frame_id"])
            identities.update(row["next_frame_ids"])
        for row in load_legacy_query_rows(split, base=base):
            identities.update((row["frame_id"], row["next_frame_id"]))
            if row["target_next_frame_ids"] is not None:
                identities.update(row["target_next_frame_ids"])
        for game in load_private_game_records(split, base=base):
            for event in game["support"]["events"]:
                identities.update((event["frame_id"], event["next_frame_id"]))
    return [(identity, paths["images"] / f"{identity}.png") for identity in sorted(identities)]


def _status_id(value: Any) -> int:
    if value in (0, "CONTINUE", "continue"):
        return 0
    if value in (1, "WIN", "win"):
        return 1
    raise ContractError("status must be CONTINUE/WIN")


class LatentStore:
    def __init__(self, *, base: Path) -> None:
        self.root, self.cache = base / "data" / "latents", {}

    def __call__(self, identity: str) -> torch.Tensor:
        if identity not in self.cache:
            value = np.load(self.root / f"{identity}.npy", allow_pickle=False)
            if value.shape != (LATENT_TOKENS, LATENT_DIM) or not np.isfinite(value).all():
                raise ContractError(f"invalid latent {identity}")
            self.cache[identity] = value
        return torch.from_numpy(self.cache[identity])


class PredictorTransitionDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, *, base: Path) -> None:
        self.rows, self.latent = load_predictor_rows(split, base=base), LatentStore(base=base)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            "latent": self.latent(row["frame_id"]),
            "next_latent": self.latent(row["next_frame_id"]),
            "action": torch.tensor(row["action"], dtype=torch.long),
            "kind": row["kind"],
        }


def collate_predictor_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "latent": torch.stack([sample["latent"] for sample in samples]),
        "next_latent": torch.stack([sample["next_latent"] for sample in samples]),
        "action": torch.stack([sample["action"] for sample in samples]),
        "kind": [sample["kind"] for sample in samples],
    }


def _support_by_color(split: str, *, base: Path) -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    for record in load_private_game_records(split, base=base):
        key = (str(record["root_id"]), str(record["private_target_color"]))
        events = record["support"]["events"]
        if (
            not events
            or events[-1]["status"] != "WIN"
            or any(event["status"] == "WIN" for event in events[:-1])
        ):
            raise ContractError("L1 support is not exactly one terminal success")
        result[key] = model_facing_game_record(record)["support"]
    return result


def _support_tensors(support: Mapping[str, Any], latent: LatentStore) -> dict[str, Any]:
    events = support["events"]
    return {
        "latent": torch.stack([latent(event["frame_id"]) for event in events]),
        "next_latent": torch.stack([latent(event["next_frame_id"]) for event in events]),
        "action": torch.tensor([event["action"] for event in events], dtype=torch.long),
        "status": torch.tensor([_status_id(event["status"]) for event in events], dtype=torch.long),
        "trajectory_id": support["trajectory_id"],
    }


class PairedHistoryDataset(torch.utils.data.Dataset):
    """Exact twin rows. Private graph returns are targets, never model inputs."""

    def __init__(self, split: str, *, base: Path) -> None:
        self.rows, self.latent = load_paired_rows(split, base=base), LatentStore(base=base)
        self.support = _support_by_color(split, base=base)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        result = {
            "root_id": row["root_id"],
            "level": row["level_index"],
            "physical_state_id": row["physical_state_id"],
            "current_latent": self.latent(row["frame_id"]),
            "actions": torch.tensor(row["actions"], dtype=torch.long),
            "real_next_latents": torch.stack(
                [self.latent(identity) for identity in row["next_frame_ids"]]
            ),
            "q_green": torch.tensor(row["q_green"], dtype=torch.float32),
            "q_blue": torch.tensor(row["q_blue"], dtype=torch.float32),
            "optimal_mask_green": torch.tensor(row["optimal_mask_green"], dtype=torch.bool),
            "optimal_mask_blue": torch.tensor(row["optimal_mask_blue"], dtype=torch.bool),
            "critical": torch.tensor(row["critical"], dtype=torch.bool),
        }
        for color in ("green", "blue"):
            support = _support_tensors(self.support[(row["root_id"], color)], self.latent)
            result.update({f"{color}_support_{key}": value for key, value in support.items()})
        return result


def _pad_support(samples: Sequence[dict[str, Any]], prefix: str) -> dict[str, torch.Tensor]:
    lengths = torch.tensor(
        [sample[f"{prefix}_support_latent"].shape[0] for sample in samples], dtype=torch.long
    )
    maximum = int(lengths.max())
    result: dict[str, torch.Tensor] = {f"{prefix}_support_lengths": lengths}
    for suffix in ("latent", "next_latent"):
        output = torch.zeros(
            len(samples),
            maximum,
            LATENT_TOKENS,
            LATENT_DIM,
            dtype=samples[0][f"{prefix}_support_{suffix}"].dtype,
        )
        for index, sample in enumerate(samples):
            output[index, : lengths[index]] = sample[f"{prefix}_support_{suffix}"]
        result[f"{prefix}_support_{suffix}"] = output
    for suffix in ("action", "status"):
        output = torch.zeros(len(samples), maximum, dtype=torch.long)
        for index, sample in enumerate(samples):
            output[index, : lengths[index]] = sample[f"{prefix}_support_{suffix}"]
        result[f"{prefix}_support_{suffix}"] = output
    return result


def collate_paired_history_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate empty paired batch")
    result = {
        key: torch.stack([sample[key] for sample in samples])
        for key in (
            "current_latent",
            "actions",
            "real_next_latents",
            "q_green",
            "q_blue",
            "optimal_mask_green",
            "optimal_mask_blue",
            "critical",
        )
    }
    result.update(_pad_support(samples, "green"))
    result.update(_pad_support(samples, "blue"))
    result.update(
        {
            "root_id": [sample["root_id"] for sample in samples],
            "level": torch.tensor([sample["level"] for sample in samples]),
            "physical_state_id": [sample["physical_state_id"] for sample in samples],
        }
    )
    return result


class LegacyHistoryBellmanDataset(torch.utils.data.Dataset):
    """V3-compatible transition view retained only for the exact A0 replication."""

    def __init__(self, split: str, *, base: Path) -> None:
        query, support = (
            load_legacy_query_rows(split, base=base),
            _support_by_color(split, base=base),
        )
        self.latent, self.rows = LatentStore(base=base), []
        game_to_support = {
            hashlib.sha256(f"{root}:{color}".encode()).hexdigest()[:16]: value
            for (root, color), value in support.items()
        }
        for row in query:
            self.rows.append((row, game_to_support[row["game_id"]]))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row, support_record = self.rows[index]
        support = _support_tensors(support_record, self.latent)
        return {
            "support_latent": support["latent"],
            "support_next_latent": support["next_latent"],
            "support_action": support["action"],
            "support_status": support["status"],
            "latent": self.latent(row["frame_id"]),
            "next_latent": self.latent(row["next_frame_id"]),
            "action": torch.tensor(row["action"]),
            "terminal": torch.tensor(row["terminal"]),
            "target_next_latents": torch.zeros(
                ACTION_COUNT, LATENT_TOKENS, LATENT_DIM, dtype=torch.float16
            )
            if row["terminal"]
            else torch.stack([self.latent(identity) for identity in row["target_next_frame_ids"]]),
            "game_id": row["game_id"],
            "trajectory_id": support["trajectory_id"],
            "level": row["level_index"],
        }


def collate_legacy_history_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate empty legacy batch")
    adapted = []
    for sample in samples:
        adapted.append(
            {
                "green_support_latent": sample["support_latent"],
                "green_support_next_latent": sample["support_next_latent"],
                "green_support_action": sample["support_action"],
                "green_support_status": sample["support_status"],
            }
        )
    support = _pad_support(adapted, "green")
    return {
        "support_latent": support["green_support_latent"],
        "support_next_latent": support["green_support_next_latent"],
        "support_action": support["green_support_action"],
        "support_status": support["green_support_status"],
        "support_lengths": support["green_support_lengths"],
        **{
            key: torch.stack([sample[key] for sample in samples])
            for key in ("latent", "next_latent", "action", "terminal", "target_next_latents")
        },
        "game_id": [sample["game_id"] for sample in samples],
        "trajectory_id": [sample["trajectory_id"] for sample in samples],
        "level": torch.tensor([sample["level"] for sample in samples]),
    }


def residual_scale(dataset: PredictorTransitionDataset) -> float:
    squared_sum, count = 0.0, 0
    for sample in dataset:
        delta = sample["next_latent"].float() - sample["latent"].float()
        nonzero = delta.ne(0)
        squared_sum += float(delta[nonzero].square().sum())
        count += int(nonzero.sum())
    value = math.sqrt(squared_sum / count) if count else 0.0
    if not math.isfinite(value) or value <= 0:
        raise ContractError("train-only nonzero residual RMS invalid")
    return value
