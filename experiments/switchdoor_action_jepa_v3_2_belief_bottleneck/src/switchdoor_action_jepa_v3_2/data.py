from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict, deque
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
    frame_id,
    goal_position,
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
)

LATENT_TOKENS, LATENT_DIM, ACTION_COUNT = 49, 768, 5
TARGET_INDEX = {TargetColor.GREEN: 0, TargetColor.BLUE: 1}
PRIVATE_BELIEF_KEYS = frozenset({"target_color", "target_index"})


def data_paths(base: Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else Path(base)
    data = root / "data"
    return {
        "root": data,
        "layouts": data / "layouts",
        "beliefs": data / "belief_samples",
        "values": data / "value_rows",
        "images": data / "images",
        "latents": data / "latents",
        "audits": data / "audits",
    }


def _state_id(name: str, state: State) -> str:
    return f"{name}:{state.agent.row}:{state.agent.col}:{int(state.door_open)}"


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
        raise ContractError("L1 evidence must end in one real WIN successor")
    if any(event["status"] == "WIN" for event in events[:-1]):
        raise ContractError("L1 evidence contains an early WIN")
    return events


def _belief_record(
    root_id: str,
    layout: Layout,
    target: TargetColor,
    *,
    split: str,
    resolution: int,
    images: Path | None,
) -> dict[str, Any]:
    events = _trajectory_events(layout, target, resolution=resolution, images=images)
    game_id = hashlib.sha256(f"{root_id}:{target.value}".encode()).hexdigest()[:16]
    return {
        "split": split,
        "root_id": root_id,
        "game_id": game_id,
        "target_color": target.value,
        "target_index": TARGET_INDEX[target],
        "support": {
            "level_index": 1,
            "trajectory_id": f"{game_id}:L1:support",
            "events": events,
        },
        "win_successor_frame_id": events[-1]["next_frame_id"],
    }


def model_facing_belief_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return exactly the model input reference; labels and audit IDs stay outside."""

    if not PRIVATE_BELIEF_KEYS <= set(record):
        raise ContractError("private belief record lacks trainer-only target label")
    return {"win_successor_frame_id": str(record["win_successor_frame_id"])}


def _physical_goal_distances(
    layout: Layout,
    target: TargetColor,
    graph: Mapping[State, Mapping[Any, State]],
) -> dict[State, int]:
    """Distance to a visible goal on the complete, goal-agnostic physical graph.

    A state already standing on the target goal has value one (distance zero). This
    extends the ordinary terminal return consistently to states that are reachable
    only after visiting the *other* goal, where the real environment continues.
    """

    reverse: dict[State, set[State]] = defaultdict(set)
    for state, branches in graph.items():
        for successor in branches.values():
            reverse[successor].add(state)
    terminal_position = goal_position(layout, target)
    frontier = [state for state in graph if state.agent == terminal_position]
    if not frontier:
        raise ContractError("physical graph does not contain the target goal")
    distances, queue = {state: 0 for state in frontier}, deque(frontier)
    while queue:
        state = queue.popleft()
        for predecessor in reverse[state]:
            if predecessor not in distances:
                distances[predecessor] = distances[state] + 1
                queue.append(predecessor)
    if set(distances) != set(graph):
        raise ContractError("not every reachable physical state can reach both goals")
    return distances


def _value_rows(
    root_id: str,
    level: int,
    layout: Layout,
    *,
    split: str,
    gamma: float,
    resolution: int,
    images: Path | None,
) -> list[dict[str, Any]]:
    """Build paired trainer targets at one shared physical state.

    Target labels and exact-graph returns never enter a model input tensor.
    """

    graph = reachable_graph(layout, None)
    if any(state.terminated for state in graph):
        raise ContractError("goal-agnostic physical graph cannot contain terminal states")
    distances = {color: _physical_goal_distances(layout, color, graph) for color in TargetColor}
    physical_states = sorted(graph, key=physical_state_key)
    name, rows = layout_id(layout), []
    for state in physical_states:
        current_id = _save_frame(images, layout, state, resolution=resolution)
        next_ids = [
            _save_frame(images, layout, step(layout, state, action, None), resolution=resolution)
            for action in ACTIONS
        ]
        masks: dict[TargetColor, tuple[bool, ...]] = {}
        q_values: dict[TargetColor, list[float]] = {}
        for color in TargetColor:
            distance = distances[color]
            masks[color] = optimal_action_mask(graph, distance, state)
            q_values[color] = [float(gamma ** distance[graph[state][action]]) for action in ACTIONS]
        overlap = any(
            green and blue
            for green, blue in zip(masks[TargetColor.GREEN], masks[TargetColor.BLUE], strict=True)
        )
        rows.append(
            {
                "split": split,
                "root_id": root_id,
                "level_index": level,
                "layout_id": name,
                "physical_state_id": _state_id(name, state),
                "state": _state_dict(state),
                "frame_id": current_id,
                "next_frame_ids": next_ids,
                "actions": [int(action) for action in ACTIONS],
                "q_green": q_values[TargetColor.GREEN],
                "q_blue": q_values[TargetColor.BLUE],
                "optimal_mask_green": list(masks[TargetColor.GREEN]),
                "optimal_mask_blue": list(masks[TargetColor.BLUE]),
                "strict_disagreement": not overlap,
            }
        )
    return rows


def _root_id(layouts: Sequence[Layout]) -> str:
    payload = ":".join(layout_id(layout) for layout in layouts)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _orbit_digest(orbits: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(orbits)).encode()).hexdigest()


def _sample_registered_bank(
    recipe: Mapping[str, Any],
    *,
    excluded_orbits: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    minimum, maximum = map(int, recipe["oracle_action_range"])
    bank_orbits: set[str] = set()
    result: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        rng, roots = random.Random(int(recipe["generation_seeds"][split])), []
        while len(roots) < int(recipe["root_counts"][split]):
            layouts: list[Layout] = []
            local_orbits: set[str] = set()
            attempts = 0
            while len(layouts) < 3:
                attempts += 1
                if attempts > 60_000:
                    raise RuntimeError(f"could not replay {recipe['protocol_id']} {split} bank")
                layout = sample_layout(
                    rng,
                    minimum_actions=minimum,
                    maximum_actions=maximum,
                    maximum_extra_walls=int(recipe["maximum_extra_walls"]),
                )
                orbit = layout_orbit_key(layout)
                if orbit in excluded_orbits or orbit in bank_orbits or orbit in local_orbits:
                    continue
                local_orbits.add(orbit)
                layouts.append(layout)
            identity = _root_id(layouts)
            if any(row["root_id"] == identity for row in roots):
                continue
            bank_orbits.update(local_orbits)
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
        result[split] = roots
    return result, bank_orbits


def _replay_predecessor_orbits(config: Mapping[str, Any]) -> set[str]:
    recipes = config["data"].get("predecessor_exclusions")
    if not isinstance(recipes, list) or len(recipes) != 2:
        raise ContractError("exactly the v3 and v3.1 predecessor recipes are required")
    excluded: set[str] = set()
    for recipe in recipes:
        _rows, bank = _sample_registered_bank(recipe, excluded_orbits=excluded)
        expected_count = int(recipe["expected_d4_orbit_count"])
        expected_digest = str(recipe["d4_orbit_set_sha256"])
        if len(bank) != expected_count or _orbit_digest(bank) != expected_digest:
            raise ContractError(f"{recipe['protocol_id']} D4 commitment differs")
        excluded.update(bank)
    if len(excluded) != int(config["data"]["expected_predecessor_union_d4_orbit_count"]):
        raise ContractError("predecessor D4 union size differs")
    return excluded


def _replay_registered_roots(
    config: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    excluded = _replay_predecessor_orbits(config)
    recipe = {"protocol_id": config["protocol_id"], **config["data"]}
    return _sample_registered_bank(recipe, excluded_orbits=excluded)


def generate_data(*, base: Path | None = None, force: bool = False) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config, paths = load_config(root / "config" / "experiment.json"), data_paths(root)
    if paths["root"].exists() and any(paths["root"].iterdir()) and not force:
        raise ContractError("data already exists; deliberate regeneration requires force=True")
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    registered, bank = _replay_registered_roots(config)
    recipe = config["data"]
    resolution = int(config["task"]["render_resolution"])
    gamma = float(recipe["return_gamma"])
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "excluded_predecessor_d4_orbits": len(_replay_predecessor_orbits(config)),
        "registered_d4_orbits": len(bank),
        "splits": {},
    }
    for split in SPLITS:
        roots, beliefs, values = registered[split], [], []
        for root_row in roots:
            layouts = [layout_from_dict(level["layout"]) for level in root_row["levels"]]
            for state in reachable_graph(layouts[0], None):
                _save_frame(paths["images"], layouts[0], state, resolution=resolution)
            beliefs.extend(
                _belief_record(
                    root_row["root_id"],
                    layouts[0],
                    color,
                    split=split,
                    resolution=resolution,
                    images=paths["images"],
                )
                for color in TargetColor
            )
            for level in (2, 3):
                layout = layouts[level - 1]
                for state in reachable_graph(layout, None):
                    _save_frame(paths["images"], layout, state, resolution=resolution)
                values.extend(
                    _value_rows(
                        root_row["root_id"],
                        level,
                        layout,
                        split=split,
                        gamma=gamma,
                        resolution=resolution,
                        images=paths["images"],
                    )
                )
        write_jsonl(paths["layouts"] / f"{split}.jsonl", roots)
        write_jsonl(paths["beliefs"] / f"{split}.jsonl", beliefs)
        write_jsonl(paths["values"] / f"{split}.jsonl", values)
        summary["splits"][split] = {
            "base_roots": len(roots),
            "belief_samples": len(beliefs),
            "value_states": len(values),
            "strict_disagreement_states": sum(bool(row["strict_disagreement"]) for row in values),
            "strict_by_level": dict(
                sorted(
                    Counter(
                        str(row["level_index"]) for row in values if row["strict_disagreement"]
                    ).items()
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


def load_private_belief_records(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return _load(split, "beliefs", base=base)


def load_belief_records(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return [
        model_facing_belief_record(record)
        for record in load_private_belief_records(split, base=base)
    ]


def load_value_rows(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return _load(split, "values", base=base)


# Compatibility alias kept small so server adaptations can reuse the v3.1 naming.
load_paired_rows = load_value_rows


def belief_records_by_root_color(
    split: str, *, base: Path | None = None
) -> dict[tuple[str, str], dict[str, Any]]:
    records = load_private_belief_records(split, base=base)
    result = {(str(row["root_id"]), str(row["target_color"])): row for row in records}
    if len(result) != len(records):
        raise ContractError("belief root/color identity is not unique")
    return result


def same_color_donor_map(
    split: str, *, base: Path | None = None
) -> dict[tuple[str, str], dict[str, Any]]:
    """Deterministically assign the next sorted root with the same color."""

    records = belief_records_by_root_color(split, base=base)
    roots = sorted({root for root, _color in records})
    if len(roots) < 2:
        raise ContractError("same-color donor intervention needs at least two roots")
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for index, root in enumerate(roots):
        donor = roots[(index + 1) % len(roots)]
        for color in ("green", "blue"):
            result[(root, color)] = records[(donor, color)]
    return result


def verify_data(*, base: Path | None = None, splits: Iterable[str] = SPLITS) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    requested = tuple(splits)
    if not requested or any(split not in SPLITS for split in requested):
        raise ContractError("verification splits invalid")
    config = load_config(root / "config" / "experiment.json")
    registered, _bank = _replay_registered_roots(config)
    paths = data_paths(root)
    summary: dict[str, Any] = {"protocol_id": config["protocol_id"], "splits": {}}
    seen_orbits: set[str] = _replay_predecessor_orbits(config)
    for split in requested:
        roots = load_base_roots(split, base=root)
        beliefs = load_private_belief_records(split, base=root)
        values = load_value_rows(split, base=root)
        if roots != registered[split]:
            raise ContractError(f"{split} roots/layouts differ from registered seed replay")
        root_ids = {str(row["root_id"]) for row in roots}
        if len(roots) != int(config["data"]["root_counts"][split]):
            raise ContractError(f"{split} root denominator changed")
        if len(beliefs) != 2 * len(roots):
            raise ContractError(f"{split} belief twin denominator changed")
        if {(str(row["root_id"]), str(row["target_color"])) for row in beliefs} != {
            (root_id, color) for root_id in root_ids for color in ("green", "blue")
        }:
            raise ContractError("belief root/color grid is incomplete")
        if {str(row["root_id"]) for row in values} != root_ids:
            raise ContractError("value rows do not cover every root")
        expected_beliefs: list[dict[str, Any]] = []
        expected_values: list[dict[str, Any]] = []
        for root_row in roots:
            layouts: list[Layout] = []
            for level_row in root_row["levels"]:
                layout = layout_from_dict(level_row["layout"])
                layouts.append(layout)
                orbit = layout_orbit_key(layout)
                if orbit != level_row["orbit_key"] or orbit in seen_orbits:
                    raise ContractError("D4 predecessor/split isolation changed")
                seen_orbits.add(orbit)
            expected_beliefs.extend(
                _belief_record(
                    root_row["root_id"],
                    layouts[0],
                    color,
                    split=split,
                    resolution=int(config["task"]["render_resolution"]),
                    images=None,
                )
                for color in TargetColor
            )
            for level in (2, 3):
                expected_values.extend(
                    _value_rows(
                        root_row["root_id"],
                        level,
                        layouts[level - 1],
                        split=split,
                        gamma=float(config["data"]["return_gamma"]),
                        resolution=int(config["task"]["render_resolution"]),
                        images=None,
                    )
                )
        if beliefs != expected_beliefs:
            raise ContractError("belief evidence/labels differ from deterministic regeneration")
        if values != expected_values:
            raise ContractError("value rows differ from deterministic regeneration")
        tolerance = float(config["data"]["graph_return_tie_tolerance"])
        strict_count = 0
        for row in values:
            if row["actions"] != list(range(ACTION_COUNT)) or len(row["next_frame_ids"]) != 5:
                raise ContractError("value action/successor order changed")
            for color in ("green", "blue"):
                q, mask = row[f"q_{color}"], row[f"optimal_mask_{color}"]
                if len(q) != 5 or len(mask) != 5 or not any(mask):
                    raise ContractError("value target or optimal mask malformed")
                best = max(q)
                expected_mask = [
                    math.isclose(value, best, rel_tol=0.0, abs_tol=tolerance) for value in q
                ]
                if mask != expected_mask:
                    raise ContractError("optimal mask is not the exact return argmax")
            strict = not any(
                green and blue
                for green, blue in zip(
                    row["optimal_mask_green"], row["optimal_mask_blue"], strict=True
                )
            )
            if bool(row["strict_disagreement"]) != strict:
                raise ContractError("strict disagreement definition changed")
            strict_count += int(strict)
        if strict_count == 0:
            raise ContractError(f"{split} contains no strict-disagreement states")
        if any(PRIVATE_BELIEF_KEYS & set(model_facing_belief_record(row)) for row in beliefs):
            raise ContractError("trainer target leaked into model-facing belief record")
        identities = {identity for identity, _path in iter_frame_paths((split,), base=root)}
        for identity in identities:
            path = paths["images"] / f"{identity}.png"
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != identity:
                raise ContractError(f"missing/changed frame {identity}")
        donors = same_color_donor_map(split, base=root)
        if any(
            key[0] == value["root_id"] or key[1] != value["target_color"]
            for key, value in donors.items()
        ):
            raise ContractError("same-color donor mapping changed")
        summary["splits"][split] = {
            "base_roots": len(roots),
            "belief_samples": len(beliefs),
            "value_states": len(values),
            "strict_disagreement_states": strict_count,
        }
    return summary


def iter_frame_paths(splits: Iterable[str], *, base: Path | None = None) -> list[tuple[str, Path]]:
    root = experiment_root() if base is None else Path(base)
    paths, identities = data_paths(root), set()
    resolution = int(load_config(root / "config" / "experiment.json")["task"]["render_resolution"])
    for split in splits:
        for root_row in load_base_roots(split, base=root):
            for level_row in root_row["levels"]:
                layout = layout_from_dict(level_row["layout"])
                for state in reachable_graph(layout, None):
                    identity, _png = frame_id(layout, state, resolution=resolution)
                    identities.add(identity)
        for record in load_private_belief_records(split, base=root):
            for event in record["support"]["events"]:
                identities.update((event["frame_id"], event["next_frame_id"]))
        for row in load_value_rows(split, base=root):
            identities.add(row["frame_id"])
            identities.update(row["next_frame_ids"])
    return [(identity, paths["images"] / f"{identity}.png") for identity in sorted(identities)]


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


class BeliefDataset(torch.utils.data.Dataset):
    """One real L1 WIN successor per root/target; label is trainer-only."""

    def __init__(self, split: str, *, base: Path) -> None:
        self.rows = load_private_belief_records(split, base=base)
        self.stratum_flags = [int(row["target_index"]) for row in self.rows]
        self.latent = LatentStore(base=base)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            "win_successor_latent": self.latent(row["win_successor_frame_id"]),
            "target_index": torch.tensor(row["target_index"], dtype=torch.long),
        }


def collate_belief_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate an empty belief batch")
    return {
        "win_successor_latent": torch.stack([sample["win_successor_latent"] for sample in samples]),
        "target_index": torch.stack([sample["target_index"] for sample in samples]),
    }


class DualTargetValueDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, *, base: Path) -> None:
        self.rows = load_value_rows(split, base=base)
        self.stratum_flags = [bool(row["strict_disagreement"]) for row in self.rows]
        self.latent = LatentStore(base=base)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            "current_latent": self.latent(row["frame_id"]),
            "actions": torch.tensor(row["actions"], dtype=torch.long),
            "real_next_latents": torch.stack(
                [self.latent(identity) for identity in row["next_frame_ids"]]
            ),
            "q_green": torch.tensor(row["q_green"], dtype=torch.float32),
            "q_blue": torch.tensor(row["q_blue"], dtype=torch.float32),
            "optimal_mask_green": torch.tensor(row["optimal_mask_green"], dtype=torch.bool),
            "optimal_mask_blue": torch.tensor(row["optimal_mask_blue"], dtype=torch.bool),
            "strict_disagreement": torch.tensor(row["strict_disagreement"], dtype=torch.bool),
            "root_id": row["root_id"],
            "level": row["level_index"],
            "physical_state_id": row["physical_state_id"],
        }


def collate_value_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate an empty value batch")
    tensor_keys = (
        "current_latent",
        "actions",
        "real_next_latents",
        "q_green",
        "q_blue",
        "optimal_mask_green",
        "optimal_mask_blue",
        "strict_disagreement",
    )
    return {
        **{key: torch.stack([sample[key] for sample in samples]) for key in tensor_keys},
        "root_id": [sample["root_id"] for sample in samples],
        "level": torch.tensor([sample["level"] for sample in samples], dtype=torch.long),
        "physical_state_id": [sample["physical_state_id"] for sample in samples],
    }
