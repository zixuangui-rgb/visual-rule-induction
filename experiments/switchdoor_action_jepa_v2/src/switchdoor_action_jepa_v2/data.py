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
    Layout,
    State,
    audit_layout,
    distance_to_goal,
    frame_id,
    layout_from_dict,
    layout_id,
    layout_orbit_key,
    layout_to_dict,
    reachable_graph,
    sample_layout,
    transition_kind,
)


def data_paths(base: Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else base
    return {
        "root": root / "data",
        "layouts": root / "data" / "layouts",
        "transitions": root / "data" / "transitions",
        "images": root / "data" / "images",
        "latents": root / "data" / "latents",
        "audits": root / "data" / "audits",
    }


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
    if images is None:
        return identity
    destination = images / f"{identity}.png"
    if destination.is_file():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != identity:
            raise ContractError(f"existing frame content changed: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(png)
    return identity


def _transition_rows(
    layout: Layout,
    *,
    split: str,
    resolution: int,
    images: Path | None,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    name = layout_id(layout)
    graph = reachable_graph(layout)
    distances = distance_to_goal(layout, graph)
    frames = {state: _save_frame(images, layout, state, resolution=resolution) for state in graph}
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for state in sorted(graph, key=lambda item: (item.door_open, item.agent.row, item.agent.col)):
        if distances[state] == 0:
            continue
        current_frame = frames[state]
        for action in ACTIONS:
            successor = graph[state][action]
            target_frame = frames[successor]
            kind = transition_kind(state, action, successor)
            counts[kind] += 1
            rows.append(
                {
                    "split": split,
                    "layout_id": name,
                    "orbit_key": layout_orbit_key(layout),
                    "state_id": _state_id(name, state),
                    "next_state_id": _state_id(name, successor),
                    "state": _state_dict(state),
                    "next_state": _state_dict(successor),
                    "action": int(action),
                    "action_name": action.name,
                    "kind": kind,
                    "frame_id": current_frame,
                    "next_frame_id": target_frame,
                    "terminal": successor.terminated,
                    "distance": distances[state],
                    "next_distance": distances[successor],
                }
            )
    return rows, counts


def _sample_recipe_orbits(recipe: dict[str, Any]) -> set[str]:
    minimum_actions, maximum_actions = map(int, recipe["oracle_action_range"])
    maximum_extra_walls = int(recipe["maximum_extra_walls"])
    orbits: set[str] = set()
    for split in SPLITS:
        rng = random.Random(int(recipe["generation_seeds"][split]))
        target = int(recipe["root_counts"][split])
        accepted = 0
        while accepted < target:
            layout = sample_layout(
                rng,
                minimum_actions=minimum_actions,
                maximum_actions=maximum_actions,
                maximum_extra_walls=maximum_extra_walls,
            )
            orbit = layout_orbit_key(layout)
            if orbit in orbits:
                continue
            orbits.add(orbit)
            accepted += 1
    return orbits


def _reconstruct_denylist_orbits(config: dict[str, Any]) -> set[str]:
    recipe = config["data"]["confirmation_d4_denylist"]
    orbits = _sample_recipe_orbits(recipe)
    digest = hashlib.sha256("\n".join(sorted(orbits)).encode("ascii")).hexdigest()
    if digest != str(recipe["orbit_set_sha256"]):
        raise ContractError("reconstructed v1 layout-orbit denylist differs")
    return orbits


def generate_data(*, base: Path | None = None, force: bool = False) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = load_config(root / "config" / "experiment.json")
    paths = data_paths(root)
    if paths["root"].exists() and any(paths["root"].iterdir()) and not force:
        raise ContractError("data already exists; pass force=True only for a deliberate rebuild")
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)

    generation = config["data"]
    minimum_actions = int(generation["oracle_action_range"][0])
    maximum_actions = int(generation["oracle_action_range"][1])
    maximum_extra_walls = int(generation["maximum_extra_walls"])
    resolution = int(config["task"]["render_resolution"])
    used_orbits: set[str] = set()
    confirmation_denylist = _reconstruct_denylist_orbits(config)
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "confirmation_d4_denylist": {
            "source_protocol": config["data"]["confirmation_d4_denylist"]["source_protocol"],
            "layout_orbits": len(confirmation_denylist),
            "orbit_set_sha256": config["data"]["confirmation_d4_denylist"]["orbit_set_sha256"],
        },
        "splits": {},
    }
    for split in SPLITS:
        rng = random.Random(int(generation["generation_seeds"][split]))
        layouts: list[dict[str, Any]] = []
        transitions: list[dict[str, Any]] = []
        kinds: Counter[str] = Counter()
        target = int(generation["root_counts"][split])
        attempts = 0
        while len(layouts) < target:
            attempts += 1
            if attempts > target * 20_000:
                raise RuntimeError(f"could not generate {target} unique {split} layouts")
            layout = sample_layout(
                rng,
                minimum_actions=minimum_actions,
                maximum_actions=maximum_actions,
                maximum_extra_walls=maximum_extra_walls,
            )
            orbit = layout_orbit_key(layout)
            if orbit in used_orbits or (split == "confirmation" and orbit in confirmation_denylist):
                continue
            used_orbits.add(orbit)
            oracle_actions = audit_layout(
                layout,
                minimum_actions=minimum_actions,
                maximum_actions=maximum_actions,
            )
            name = layout_id(layout)
            layouts.append(
                {
                    "split": split,
                    "layout_id": name,
                    "orbit_key": orbit,
                    "oracle_actions": oracle_actions,
                    "layout": layout_to_dict(layout),
                }
            )
            rows, row_kinds = _transition_rows(
                layout,
                split=split,
                resolution=resolution,
                images=paths["images"],
            )
            transitions.extend(rows)
            kinds.update(row_kinds)
        write_jsonl(paths["layouts"] / f"{split}.jsonl", layouts)
        write_jsonl(paths["transitions"] / f"{split}.jsonl", transitions)
        summary["splits"][split] = {
            "layout_roots": len(layouts),
            "transitions": len(transitions),
            "unique_frames": len(
                {row["frame_id"] for row in transitions}
                | {row["next_frame_id"] for row in transitions}
            ),
            "transition_kinds": dict(sorted(kinds.items())),
        }
        layout_digest = hashlib.sha256(
            "\n".join(f"{row['layout_id']}:{row['orbit_key']}" for row in layouts).encode("ascii")
        ).hexdigest()
        registered_layouts = generation.get("layout_set_sha256")
        if registered_layouts is not None and layout_digest != str(registered_layouts[split]):
            raise ContractError(f"{split} generated layout set differs from its commitment")
    write_json(paths["audits"] / "data_summary.json", summary)
    return summary


def load_layouts(split: str, *, base: Path | None = None) -> list[tuple[str, Layout, int]]:
    if split not in SPLITS:
        raise ContractError(f"unknown split: {split}")
    rows = read_jsonl(data_paths(base)["layouts"] / f"{split}.jsonl")
    return [
        (str(row["layout_id"]), layout_from_dict(row["layout"]), int(row["oracle_actions"]))
        for row in rows
    ]


def verify_data(
    *,
    base: Path | None = None,
    splits: Iterable[str] = SPLITS,
) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = load_config(root / "config" / "experiment.json")
    paths = data_paths(root)
    resolution = int(config["task"]["render_resolution"])
    minimum_actions, maximum_actions = map(int, config["data"]["oracle_action_range"])
    requested = tuple(splits)
    if not requested or any(split not in SPLITS for split in requested):
        raise ContractError("data verification splits must be non-empty and valid")
    orbit_owner: dict[str, str] = {}
    confirmation_denylist = _reconstruct_denylist_orbits(config)
    summary: dict[str, Any] = {"protocol_id": config["protocol_id"], "splits": {}}
    for split in requested:
        layouts = read_jsonl(paths["layouts"] / f"{split}.jsonl")
        transitions = read_jsonl(paths["transitions"] / f"{split}.jsonl")
        expected_roots = int(config["data"]["root_counts"][split])
        if len(layouts) != expected_roots:
            raise ContractError(f"{split} layout count differs")
        layout_digest = hashlib.sha256(
            "\n".join(f"{row['layout_id']}:{row['orbit_key']}" for row in layouts).encode("ascii")
        ).hexdigest()
        registered_layouts = config["data"].get("layout_set_sha256")
        if registered_layouts is not None and layout_digest != str(registered_layouts[split]):
            raise ContractError(f"{split} layout set differs from its registered identity")
        valid_layout_ids: set[str] = set()
        expected_by_root: dict[str, list[dict[str, Any]]] = {}
        for row in layouts:
            layout = layout_from_dict(row["layout"])
            identity = layout_id(layout)
            orbit = layout_orbit_key(layout)
            if identity != row["layout_id"] or orbit != row["orbit_key"]:
                raise ContractError("layout identity differs")
            if orbit in orbit_owner:
                raise ContractError(f"layout orbit occurs in {orbit_owner[orbit]} and {split}")
            if split == "confirmation" and orbit in confirmation_denylist:
                raise ContractError("v2 confirmation reuses a v1 layout orbit")
            orbit_owner[orbit] = split
            valid_layout_ids.add(identity)
            oracle_actions = audit_layout(
                layout,
                minimum_actions=minimum_actions,
                maximum_actions=maximum_actions,
            )
            if int(row["oracle_actions"]) != oracle_actions:
                raise ContractError("layout oracle action count differs")
            expected_rows, _ = _transition_rows(
                layout,
                split=split,
                resolution=resolution,
                images=None,
            )
            expected_by_root[identity] = expected_rows
        if {str(row["layout_id"]) for row in transitions} != valid_layout_ids:
            raise ContractError(f"{split} transition roots differ from layouts")
        actual_by_root: dict[str, list[dict[str, Any]]] = {}
        for root_id in valid_layout_ids:
            actual_by_root[root_id] = []
        for row in transitions:
            actual_by_root[str(row["layout_id"])].append(row)
        for root_id in sorted(valid_layout_ids):
            expected = {
                (str(row["state_id"]), int(row["action"])): row for row in expected_by_root[root_id]
            }
            actual_rows = actual_by_root[root_id]
            actual = {(str(row["state_id"]), int(row["action"])): row for row in actual_rows}
            if len(actual) != len(actual_rows):
                raise ContractError("duplicate state-action transition")
            if actual != expected:
                raise ContractError(f"{split}/{root_id} transition graph or labels differ")
            for row in expected.values():
                for key in ("frame_id", "next_frame_id"):
                    path = paths["images"] / f"{row[key]}.png"
                    if (
                        not path.is_file()
                        or hashlib.sha256(path.read_bytes()).hexdigest() != row[key]
                    ):
                        raise ContractError(f"missing or changed frame: {row[key]}")
        summary["splits"][split] = {
            "layout_roots": len(layouts),
            "transitions": len(transitions),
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
        for row in read_jsonl(paths["transitions"] / f"{split}.jsonl"):
            identities.add(str(row["frame_id"]))
            identities.add(str(row["next_frame_id"]))
    return [(identity, paths["images"] / f"{identity}.png") for identity in sorted(identities)]
