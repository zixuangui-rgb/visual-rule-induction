from __future__ import annotations

import hashlib
import random
from collections import Counter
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
    INVERSE_ACTION,
    Action,
    Layout,
    State,
    TargetColor,
    audit_layout,
    distance_to_win,
    frame_id,
    goal_position,
    initial_state,
    layout_from_dict,
    layout_id,
    layout_orbit_key,
    layout_to_dict,
    plan_to_position_target_free,
    reachable_graph,
    sample_layout,
    step,
    transition_kind,
)

LATENT_TOKENS, LATENT_DIM = 49, 768
TARGET_INDEX = {TargetColor.GREEN: 0, TargetColor.BLUE: 1}
STATUS_INDEX = {"CONTINUE": 0, "WIN": 1}
PROBE_ORDERS = {
    "green_first": (TargetColor.GREEN, TargetColor.BLUE),
    "blue_first": (TargetColor.BLUE, TargetColor.GREEN),
}
PRIVATE_HISTORY_KEYS = frozenset(
    {"target_color", "target_index", "probe_order", "delay", "root_id", "split"}
)
FrameMemo = dict[tuple[Layout, State, int], str]


def data_paths(base: Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else Path(base)
    data = root / "data"
    return {
        "root": data,
        "layouts": data / "layouts",
        "histories": data / "history_samples",
        "images": data / "images",
        "latents": data / "latents",
        "audits": data / "audits",
    }


def _state_dict(state: State) -> dict[str, Any]:
    return {
        "agent": [state.agent.row, state.agent.col],
        "door_open": state.door_open,
        "terminated": state.terminated,
    }


def state_from_dict(value: Mapping[str, Any]) -> State:
    from .env import Position

    row, col = value["agent"]
    return State(
        Position(int(row), int(col)),
        bool(value["door_open"]),
        bool(value.get("terminated", False)),
    )


def _save_frame(
    images: Path | None,
    layout: Layout,
    state: State,
    *,
    resolution: int,
    frame_memo: FrameMemo | None = None,
) -> str:
    cache_key = (layout, state, resolution)
    if frame_memo is not None and cache_key in frame_memo:
        return frame_memo[cache_key]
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
    if frame_memo is not None:
        frame_memo[cache_key] = identity
    return identity


def _event(
    layout: Layout,
    state: State,
    action: Action,
    target: TargetColor,
    *,
    step_index: int,
    resolution: int,
    images: Path | None,
    frame_memo: FrameMemo | None = None,
) -> tuple[dict[str, Any], State]:
    successor = step(layout, state, action, target)
    status = "WIN" if successor.terminated else "CONTINUE"
    return (
        {
            "step_index": step_index,
            "frame_id": _save_frame(
                images, layout, state, resolution=resolution, frame_memo=frame_memo
            ),
            "next_frame_id": _save_frame(
                images, layout, successor, resolution=resolution, frame_memo=frame_memo
            ),
            "action": int(action),
            "action_name": action.name,
            "status": status,
            "transition_kind": transition_kind(layout, state, action, successor, target),
            "state": _state_dict(state),
            "next_state": _state_dict(successor),
        },
        successor,
    )


def neutral_block_actions(layout: Layout, state: State) -> tuple[Action, Action, Action]:
    """One visible real move, its exact inverse, then a physical no-op INTERACT."""

    plan = plan_to_position_target_free(layout, state, layout.button, avoid_goals=True)
    if not plan or plan[0] is Action.INTERACT:
        raise ContractError("neutral block needs a real first move toward the button")
    first = plan[0]
    inverse = INVERSE_ACTION.get(first)
    if inverse is None:
        raise ContractError("neutral block first action must be a MOVE")
    moved = step(layout, state, first, None)
    returned = step(layout, moved, inverse, None)
    if moved == state or returned != state:
        raise ContractError("neutral block must visibly move and return exactly")
    if moved.agent in {layout.green_goal, layout.blue_goal}:
        raise ContractError("neutral block cannot touch a goal")
    if step(layout, returned, Action.INTERACT, None) != returned:
        raise ContractError("neutral block INTERACT must be a no-op")
    return first, inverse, Action.INTERACT


def _append_actions(
    events: list[dict[str, Any]],
    layout: Layout,
    state: State,
    actions: Iterable[Action],
    target: TargetColor,
    *,
    resolution: int,
    images: Path | None,
    frame_memo: FrameMemo | None = None,
) -> State:
    for action in actions:
        if state.terminated:
            raise ContractError("an action was scheduled after factual WIN")
        row, state = _event(
            layout,
            state,
            action,
            target,
            step_index=len(events),
            resolution=resolution,
            images=images,
            frame_memo=frame_memo,
        )
        events.append(row)
    return state


def target_blind_l1_events(
    layout: Layout,
    target: TargetColor | str,
    probe_order: str,
    *,
    l1_noise_blocks: int,
    resolution: int,
    images: Path | None,
    frame_memo: FrameMemo | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Generate real L1 history with a policy whose action planner never sees target."""

    target = target if isinstance(target, TargetColor) else TargetColor(target)
    if probe_order not in PROBE_ORDERS:
        raise ContractError(f"unknown probe order: {probe_order}")
    if l1_noise_blocks < 0:
        raise ContractError("l1_noise_blocks must be non-negative")
    events: list[dict[str, Any]] = []
    state = initial_state(layout)
    block = neutral_block_actions(layout, state)
    for _ in range(l1_noise_blocks):
        state = _append_actions(
            events,
            layout,
            state,
            block,
            target,
            resolution=resolution,
            images=images,
            frame_memo=frame_memo,
        )
    if state != initial_state(layout):
        raise ContractError("L1 noise blocks changed the initial physical state")

    to_button = plan_to_position_target_free(layout, state, layout.button, avoid_goals=True)
    state = _append_actions(
        events,
        layout,
        state,
        to_button,
        target,
        resolution=resolution,
        images=images,
        frame_memo=frame_memo,
    )
    state = _append_actions(
        events,
        layout,
        state,
        (Action.INTERACT,),
        target,
        resolution=resolution,
        images=images,
        frame_memo=frame_memo,
    )
    if not state.door_open:
        raise ContractError("target-blind probe failed to open the door")

    evidence_start: int | None = None
    first_goal_color: TargetColor | None = None
    for color in PROBE_ORDERS[probe_order]:
        destination = goal_position(layout, color)
        plan = plan_to_position_target_free(layout, state, destination, avoid_goals=True)
        before = len(events)
        state = _append_actions(
            events,
            layout,
            state,
            plan,
            target,
            resolution=resolution,
            images=images,
            frame_memo=frame_memo,
        )
        entered = [
            event
            for event in events[before:]
            if tuple(event["next_state"]["agent"])
            in {
                (layout.green_goal.row, layout.green_goal.col),
                (layout.blue_goal.row, layout.blue_goal.col),
            }
        ]
        if len(entered) != 1 or tuple(entered[0]["next_state"]["agent"]) != (
            destination.row,
            destination.col,
        ):
            raise ContractError("probe path did not first enter the registered goal")
        if first_goal_color is None:
            first_goal_color = color
            evidence_start = int(entered[0]["step_index"])
        # This is the only branch that controls whether a second goal is probed.
        if events[-1]["status"] == "WIN":
            break
    if not events or events[-1]["status"] != "WIN":
        raise ContractError("target-blind L1 history must end in factual WIN")
    if any(event["status"] == "WIN" for event in events[:-1]):
        raise ContractError("L1 contains an action after WIN")
    if first_goal_color is not PROBE_ORDERS[probe_order][0] or evidence_start is None:
        raise ContractError("first goal entry does not match probe_order")
    return events, evidence_start


def l2_prefix_events(
    layout: Layout,
    target: TargetColor | str,
    delay: int,
    *,
    neutral_block_events: int,
    resolution: int,
    images: Path | None,
    frame_memo: FrameMemo | None = None,
) -> list[dict[str, Any]]:
    target = target if isinstance(target, TargetColor) else TargetColor(target)
    if neutral_block_events != 3 or delay < 0 or delay % neutral_block_events:
        raise ContractError("L2 delay must be a non-negative multiple of the 3-event block")
    events: list[dict[str, Any]] = []
    state = initial_state(layout)
    block = neutral_block_actions(layout, state)
    for _ in range(delay // neutral_block_events):
        state = _append_actions(
            events,
            layout,
            state,
            block,
            target,
            resolution=resolution,
            images=images,
            frame_memo=frame_memo,
        )
    if state != initial_state(layout):
        raise ContractError("L2 neutral prefix did not return to the common query state")
    if len(events) != delay or any(event["status"] != "CONTINUE" for event in events):
        raise ContractError("L2 neutral prefix length/status changed")
    return events


def _history_record(
    root_id: str,
    l1_layout: Layout,
    l2_layout: Layout,
    target: TargetColor,
    probe_order: str,
    delay: int,
    *,
    split: str,
    config: Mapping[str, Any],
    images: Path | None,
    frame_memo: FrameMemo | None = None,
) -> dict[str, Any]:
    data = config["data"]
    resolution = int(config["task"]["render_resolution"])
    l1_events, evidence_start = target_blind_l1_events(
        l1_layout,
        target,
        probe_order,
        l1_noise_blocks=int(data["l1_noise_blocks"]),
        resolution=resolution,
        images=images,
        frame_memo=frame_memo,
    )
    l2_events = l2_prefix_events(
        l2_layout,
        target,
        delay,
        neutral_block_events=int(data["neutral_block_events"]),
        resolution=resolution,
        images=images,
        frame_memo=frame_memo,
    )
    history_length = len(l1_events) + len(l2_events)
    if history_length > int(data["max_history_events"]):
        raise ContractError("history exceeds max_history_events")
    query_state = initial_state(l2_layout)
    query_frame = _save_frame(
        images,
        l2_layout,
        query_state,
        resolution=resolution,
        frame_memo=frame_memo,
    )
    real_distances = distance_to_win(l2_layout, target, reachable_graph(l2_layout, target))
    oracle_steps = int(real_distances[query_state])
    game_id = hashlib.sha256(f"{root_id}:{target.value}".encode()).hexdigest()[:16]
    return {
        "split": split,
        "root_id": root_id,
        "game_id": game_id,
        "target_color": target.value,
        "target_index": TARGET_INDEX[target],
        "probe_order": probe_order,
        "delay": int(delay),
        "l1": {
            "level_index": 1,
            "layout_id": layout_id(l1_layout),
            "events": l1_events,
            "evidence_start_index": evidence_start,
            "win_successor_frame_id": l1_events[-1]["next_frame_id"],
        },
        "l2": {
            "level_index": 2,
            "layout_id": layout_id(l2_layout),
            "prefix_events": l2_events,
            "query_frame_id": query_frame,
            "query_state": _state_dict(query_state),
            "oracle_steps_private": oracle_steps,
        },
        "history_length": history_length,
    }


def _visible_event(event: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "next_frame_id": str(event["next_frame_id"]),
        "action": int(event["action"]),
        "status": str(event["status"]),
    }


def model_facing_history_record(record: Mapping[str, Any]) -> dict[str, Any]:
    if not PRIVATE_HISTORY_KEYS <= set(record):
        raise ContractError("private history record is missing audit/label fields")
    return {
        "l1_events": [_visible_event(event) for event in record["l1"]["events"]],
        "l2_events": [_visible_event(event) for event in record["l2"]["prefix_events"]],
        "query_frame_id": str(record["l2"]["query_frame_id"]),
    }


def evidence_mask_for_record(record: Mapping[str, Any], *, include_l2: bool = True) -> list[bool]:
    l1_events = record["l1"]["events"]
    start = int(record["l1"]["evidence_start_index"])
    if not 0 <= start < len(l1_events):
        raise ContractError("evidence_start_index lies outside L1")
    result = [index >= start for index in range(len(l1_events))]
    if include_l2:
        result.extend(False for _ in record["l2"]["prefix_events"])
    return result


def _root_id(layouts: Sequence[Layout]) -> str:
    payload = ":".join(layout_id(layout) for layout in layouts)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _orbit_digest(orbits: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(orbits)).encode()).hexdigest()


def _recipe_splits(recipe: Mapping[str, Any]) -> tuple[str, ...]:
    counts = recipe.get("root_counts")
    seeds = recipe.get("generation_seeds")
    if isinstance(counts, Mapping) and isinstance(seeds, Mapping):
        canonical = tuple(split for split in SPLITS if split in counts)
        if set(canonical) != set(counts) or set(canonical) != set(seeds):
            raise ContractError("replay recipe split keys differ")
        return canonical
    if (
        recipe.get("split") == "confirmation"
        and "root_count" in recipe
        and "generation_seed" in recipe
    ):
        return ("confirmation",)
    raise ContractError("invalid registered replay recipe")


def _sample_registered_bank(
    recipe: Mapping[str, Any],
    *,
    excluded_orbits: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    minimum, maximum = map(int, recipe["oracle_action_range"])
    levels = int(recipe.get("levels_per_game", 3))
    counts = recipe.get("root_counts", {"confirmation": recipe.get("root_count")})
    seeds = recipe.get("generation_seeds", {"confirmation": recipe.get("generation_seed")})
    bank_orbits: set[str] = set()
    result: dict[str, list[dict[str, Any]]] = {}
    for split in _recipe_splits(recipe):
        rng, roots = random.Random(int(seeds[split])), []
        while len(roots) < int(counts[split]):
            layouts: list[Layout] = []
            local_orbits: set[str] = set()
            attempts = 0
            while len(layouts) < levels:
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
    if not isinstance(recipes, list) or len(recipes) != 3:
        raise ContractError("v3, v3.1 and v3.2 predecessor recipes are required")
    excluded: set[str] = set()
    for recipe in recipes:
        _rows, bank = _sample_registered_bank(recipe, excluded_orbits=excluded)
        if len(bank) != int(recipe["expected_d4_orbit_count"]):
            raise ContractError(f"{recipe['protocol_id']} D4 count differs")
        if _orbit_digest(bank) != str(recipe["d4_orbit_set_sha256"]):
            raise ContractError(f"{recipe['protocol_id']} D4 commitment differs")
        if excluded & bank:
            raise ContractError("predecessor D4 banks overlap")
        excluded.update(bank)
    if len(excluded) != int(config["data"]["expected_predecessor_union_d4_orbit_count"]):
        raise ContractError("predecessor D4 union size differs")
    return excluded


def _replay_post_registration_orbits(
    config: Mapping[str, Any],
    *,
    predecessor_orbits: set[str],
    current_orbits: set[str],
) -> dict[str, set[str]]:
    """Replay later experiments without changing the already-frozen V3.3 bank.

    V3.2.1 was generated after, and while excluding, this V3.3 bank.  V3.2.2
    then excluded both.  Replaying either one before V3.3 would silently create
    a different current bank, so this order is part of the leakage contract.
    """

    audit = config["data"].get("post_registration_non_overlap")
    if not isinstance(audit, Mapping):
        raise ContractError("post-registration non-overlap contract is missing")
    expected_order = [
        config["protocol_id"],
        "switchdoor-action-jepa-v3-2-1-reader-qualification",
        "switchdoor-action-jepa-v3-2-2-cycle-aware-controller",
    ]
    if audit.get("replay_order") != expected_order:
        raise ContractError("post-registration replay order changed")
    if audit.get("immutable_current_bank") is not True:
        raise ContractError("current V3.3 bank must remain immutable")

    excluded = set(predecessor_orbits) | set(current_orbits)
    banks: dict[str, set[str]] = {config["protocol_id"]: set(current_orbits)}
    later_items = audit.get("later_protocols")
    if (
        not isinstance(later_items, list)
        or [item.get("protocol_id") for item in later_items] != expected_order[1:]
    ):
        raise ContractError("post-registration protocol list changed")
    for item in later_items:
        key = str(item["protocol_id"])
        recipe = item.get("replay_recipe")
        if not isinstance(recipe, Mapping):
            raise ContractError(f"{key} post-registration replay recipe is missing")
        replay = {"protocol_id": key, **recipe}
        _rows, bank = _sample_registered_bank(replay, excluded_orbits=excluded)
        if len(bank) != int(item["expected_d4_orbit_count"]):
            raise ContractError(f"{key} post-registration D4 count differs")
        if _orbit_digest(bank) != str(item["d4_orbit_set_sha256"]):
            raise ContractError(f"{key} post-registration D4 commitment differs")
        if bank & excluded:
            raise ContractError(f"{key} overlaps an earlier registered D4 bank")
        banks[key] = bank
        excluded.update(bank)

    if any(
        banks[left] & banks[right]
        for index, left in enumerate(banks)
        for right in tuple(banks)[index + 1 :]
    ):
        raise ContractError("post-registration D4 banks overlap")
    later_union = banks[expected_order[1]] | banks[expected_order[2]]
    if len(later_union) != int(audit["expected_later_union_d4_orbit_count"]):
        raise ContractError("post-registration union size differs")
    if _orbit_digest(later_union) != str(audit["expected_later_union_d4_orbit_set_sha256"]):
        raise ContractError("post-registration union commitment differs")
    # This commitment names every *other* registered bank against which the
    # immutable V3.3 bank is checked; it intentionally excludes V3.3 itself.
    all_other_registered = set(predecessor_orbits) | later_union
    if len(all_other_registered) != int(audit["expected_old_and_later_union_d4_orbit_count"]):
        raise ContractError("all-registered union size differs")
    if _orbit_digest(all_other_registered) != str(
        audit["expected_old_and_later_union_d4_orbit_set_sha256"]
    ):
        raise ContractError("all-registered union commitment differs")
    if int(audit.get("expected_pairwise_d4_overlap", -1)) != 0:
        raise ContractError("post-registration overlap threshold changed")
    return banks


def _replay_registered_roots(
    config: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], set[str], set[str], dict[str, set[str]]]:
    excluded = _replay_predecessor_orbits(config)
    recipe = {
        "protocol_id": config["protocol_id"],
        "levels_per_game": int(config["task"]["levels_per_game"]),
        **config["data"],
    }
    rows, bank = _sample_registered_bank(recipe, excluded_orbits=excluded)
    if bank & excluded:
        raise ContractError("current bank overlaps a predecessor D4 orbit")
    if len(bank) != int(config["data"]["expected_current_d4_orbit_count"]):
        raise ContractError("current D4 bank size differs")
    if _orbit_digest(bank) != str(config["data"]["current_d4_orbit_set_sha256"]):
        raise ContractError("current D4 bank commitment differs")
    later = _replay_post_registration_orbits(
        config,
        predecessor_orbits=excluded,
        current_orbits=bank,
    )
    return rows, bank, excluded, later


def _bank_replay_summary(
    *,
    protocol_id: str,
    current: set[str],
    predecessors: set[str],
    replayed_banks: Mapping[str, set[str]],
) -> dict[str, Any]:
    later = {key: value for key, value in replayed_banks.items() if key != protocol_id}
    later_union = set().union(*later.values())
    all_other = set(predecessors) | later_union
    return {
        "predecessor_union": {
            "count": len(predecessors),
            "sha256": _orbit_digest(predecessors),
        },
        "current": {"count": len(current), "sha256": _orbit_digest(current)},
        "post_registration_banks": {
            key: {"count": len(value), "sha256": _orbit_digest(value)}
            for key, value in sorted(later.items())
        },
        "later_union": {"count": len(later_union), "sha256": _orbit_digest(later_union)},
        "all_other_registered_union": {
            "count": len(all_other),
            "sha256": _orbit_digest(all_other),
        },
        "current_overlap_with_all_other": len(current & all_other),
    }


def _records_for_root(
    root_row: Mapping[str, Any],
    split: str,
    config: Mapping[str, Any],
    *,
    images: Path | None,
    frame_memo: FrameMemo | None = None,
) -> list[dict[str, Any]]:
    layouts = [layout_from_dict(level["layout"]) for level in root_row["levels"]]
    if len(layouts) != 2:
        raise ContractError("V3.3 needs exactly L1 and L2 layouts per root")
    frame_memo = {} if frame_memo is None else frame_memo
    return [
        _history_record(
            str(root_row["root_id"]),
            layouts[0],
            layouts[1],
            target,
            probe_order,
            int(delay),
            split=split,
            config=config,
            images=images,
            frame_memo=frame_memo,
        )
        for target in TargetColor
        for probe_order in config["data"]["probe_orders"]
        for delay in config["data"]["history_delays"][split]
    ]


def generate_data(*, base: Path | None = None, force: bool = False) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config, paths = load_config(root / "config" / "experiment.json"), data_paths(root)
    if paths["root"].exists() and any(paths["root"].iterdir()) and not force:
        raise ContractError("data already exists; deliberate regeneration requires force=True")
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    registered, bank, excluded, later = _replay_registered_roots(config)
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "excluded_predecessor_d4_orbits": len(excluded),
        "registered_d4_orbits": len(bank),
        "post_registration_d4_orbits": {
            key: len(value) for key, value in later.items() if key != config["protocol_id"]
        },
        "pairwise_d4_overlap": 0,
        "splits": {},
    }
    resolution = int(config["task"]["render_resolution"])
    for split in SPLITS:
        roots, histories = registered[split], []
        for root_row in roots:
            frame_memo: FrameMemo = {}
            histories.extend(
                _records_for_root(
                    root_row,
                    split,
                    config,
                    images=paths["images"],
                    frame_memo=frame_memo,
                )
            )
            query_layout = layout_from_dict(root_row["levels"][1]["layout"])
            for state in reachable_graph(query_layout, None):
                _save_frame(
                    paths["images"],
                    query_layout,
                    state,
                    resolution=resolution,
                    frame_memo=frame_memo,
                )
        write_jsonl(paths["layouts"] / f"{split}.jsonl", roots)
        write_jsonl(paths["histories"] / f"{split}.jsonl", histories)
        summary["splits"][split] = {
            "base_roots": len(roots),
            "history_samples": len(histories),
            "history_rows_per_root": len(histories) // len(roots),
            "max_history_events": max(row["history_length"] for row in histories),
            "probe_order_counts": dict(Counter(row["probe_order"] for row in histories)),
            "delay_counts": dict(Counter(str(row["delay"]) for row in histories)),
        }
    write_json(paths["audits"] / "data_summary.json", summary)
    return summary


def _load(split: str, key: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ContractError(f"unknown split: {split}")
    return read_jsonl(data_paths(base)[key] / f"{split}.jsonl")


def load_base_roots(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return _load(split, "layouts", base=base)


def load_private_history_records(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return _load(split, "histories", base=base)


def load_history_records(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    return [
        model_facing_history_record(row) for row in load_private_history_records(split, base=base)
    ]


def history_records_by_identity(
    split: str, *, base: Path | None = None
) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    records = load_private_history_records(split, base=base)
    result = {
        (
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["probe_order"]),
            int(row["delay"]),
        ): row
        for row in records
    }
    if len(result) != len(records):
        raise ContractError("history identity grid contains duplicates")
    return result


def same_color_donor_map(
    split: str, *, base: Path | None = None
) -> dict[tuple[str, str, str], dict[str, Any]]:
    records = history_records_by_identity(split, base=base)
    roots = sorted({key[0] for key in records})
    delays = sorted({key[3] for key in records})
    if len(roots) < 2 or len(roots) % 2 or not delays:
        raise ContractError("same-color donor intervention needs an even root count")
    canonical_delay = delays[0]
    result: dict[tuple[str, str, str], dict[str, Any]] = {}
    donor_by_root: dict[str, str] = {}
    for index in range(0, len(roots), 2):
        left, right = roots[index : index + 2]
        donor_by_root[left] = right
        donor_by_root[right] = left
    for root, donor in donor_by_root.items():
        for target in ("green", "blue"):
            for probe in PROBE_ORDERS:
                result[(root, target, probe)] = records[(donor, target, probe, canonical_delay)]
    return result


def iter_frame_paths(splits: Iterable[str], *, base: Path | None = None) -> list[tuple[str, Path]]:
    root = experiment_root() if base is None else Path(base)
    paths, identities = data_paths(root), set()
    for split in splits:
        for record in load_private_history_records(split, base=root):
            for event in record["l1"]["events"] + record["l2"]["prefix_events"]:
                identities.update((event["frame_id"], event["next_frame_id"]))
            identities.add(record["l2"]["query_frame_id"])
        for root_row in load_base_roots(split, base=root):
            layout = layout_from_dict(root_row["levels"][1]["layout"])
            resolution = int(
                load_config(root / "config" / "experiment.json")["task"]["render_resolution"]
            )
            for state in reachable_graph(layout, None):
                identity, _png = frame_id(layout, state, resolution=resolution)
                identities.add(identity)
    return [(identity, paths["images"] / f"{identity}.png") for identity in sorted(identities)]


class LatentStore:
    def __init__(self, *, base: Path) -> None:
        self.root, self.cache = Path(base) / "data" / "latents", {}

    def __call__(self, identity: str) -> torch.Tensor:
        if identity not in self.cache:
            value = np.load(self.root / f"{identity}.npy", allow_pickle=False)
            if value.shape != (LATENT_TOKENS, LATENT_DIM) or not np.isfinite(value).all():
                raise ContractError(f"invalid latent {identity}")
            self.cache[identity] = value
        return torch.from_numpy(self.cache[identity])


class HistoryBeliefDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, *, base: Path) -> None:
        self.records = load_private_history_records(split, base=base)
        self.rows = self.records
        self.latent = LatentStore(base=base)
        self.stratum_keys = [
            (int(row["target_index"]), str(row["probe_order"]), int(row["delay"]))
            for row in self.records
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        events = row["l1"]["events"] + row["l2"]["prefix_events"]
        length = len(events)
        if length != int(row["history_length"]):
            raise ContractError("stored history length differs from event segments")
        successor_latent = torch.stack(
            [self.latent(str(event["next_frame_id"])) for event in events]
        )
        action = torch.tensor([event["action"] for event in events], dtype=torch.long)
        status = torch.tensor(
            [STATUS_INDEX[str(event["status"])] for event in events], dtype=torch.long
        )
        return {
            # Item-level names follow the frozen train adapter.  The collator below
            # exposes plural batch names.
            "successor_latent": successor_latent,
            "action": action,
            "status": status,
            "successor_frame_ids": [str(event["next_frame_id"]) for event in events],
            "length": torch.tensor(length, dtype=torch.long),
            "target_index": torch.tensor(row["target_index"], dtype=torch.long),
            # Formal training never masks the labelled suffix.  The evaluator uses
            # evidence_mask_for_record only for the registered causal diagnostic.
            "evidence_mask": torch.zeros(length, dtype=torch.bool),
            "probe_order": str(row["probe_order"]),
            "delay": torch.tensor(row["delay"], dtype=torch.long),
            "root_id": str(row["root_id"]),
        }


def collate_history_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate an empty history batch")
    lengths = torch.stack([sample["length"] for sample in samples])
    maximum = int(lengths.max().item())
    batch = len(samples)
    successor = torch.zeros(batch, maximum, LATENT_TOKENS, LATENT_DIM, dtype=torch.float32)
    actions = torch.zeros(batch, maximum, dtype=torch.long)
    statuses = torch.zeros(batch, maximum, dtype=torch.long)
    evidence_mask = torch.zeros(batch, maximum, dtype=torch.bool)
    for index, sample in enumerate(samples):
        length = int(sample["length"].item())
        successor[index, :length] = sample["successor_latent"].float()
        actions[index, :length] = sample["action"]
        statuses[index, :length] = sample["status"]
        evidence_mask[index, :length] = sample["evidence_mask"]
    return {
        "successor_latents": successor,
        "actions": actions,
        "statuses": statuses,
        "lengths": lengths,
        "target_index": torch.stack([sample["target_index"] for sample in samples]),
        "evidence_mask": evidence_mask,
        "probe_order": [sample["probe_order"] for sample in samples],
        "delay": torch.stack([sample["delay"] for sample in samples]),
        "root_id": [sample["root_id"] for sample in samples],
    }


def verify_data(*, base: Path | None = None, splits: Iterable[str] = SPLITS) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    requested = tuple(splits)
    if not requested or any(split not in SPLITS for split in requested):
        raise ContractError("verification splits invalid")
    config = load_config(root / "config" / "experiment.json")
    registered, bank, predecessor_orbits, later = _replay_registered_roots(config)
    paths = data_paths(root)
    seen_orbits = set(predecessor_orbits)
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "registered_d4_orbits": len(bank),
        "post_registration_d4_orbits": {
            key: len(value) for key, value in later.items() if key != config["protocol_id"]
        },
        "pairwise_d4_overlap": 0,
        "d4_replay": _bank_replay_summary(
            protocol_id=str(config["protocol_id"]),
            current=bank,
            predecessors=predecessor_orbits,
            replayed_banks=later,
        ),
        "splits": {},
    }
    for split in requested:
        roots = load_base_roots(split, base=root)
        histories = load_private_history_records(split, base=root)
        if roots != registered[split]:
            raise ContractError(f"{split} roots differ from deterministic replay")
        expected: list[dict[str, Any]] = []
        for root_row in roots:
            if len(root_row["levels"]) != 2:
                raise ContractError("a V3.3 root does not contain exactly two layouts")
            for level in root_row["levels"]:
                layout = layout_from_dict(level["layout"])
                orbit = layout_orbit_key(layout)
                if orbit != level["orbit_key"] or orbit in seen_orbits:
                    raise ContractError("D4 predecessor/split isolation changed")
                seen_orbits.add(orbit)
            expected.extend(_records_for_root(root_row, split, config, images=None))
        if histories != expected:
            raise ContractError("history events/labels differ from deterministic regeneration")
        if len(histories) != len(roots) * int(config["data"]["history_rows_per_root"][split]):
            raise ContractError("history denominator changed")
        by_id = history_records_by_identity(split, base=root)
        expected_grid = {
            (root_row["root_id"], target, probe, int(delay))
            for root_row in roots
            for target in ("green", "blue")
            for probe in config["data"]["probe_orders"]
            for delay in config["data"]["history_delays"][split]
        }
        if set(by_id) != expected_grid:
            raise ContractError("root/target/probe/delay grid is incomplete")
        for root_row in roots:
            root_id = str(root_row["root_id"])
            all_root_rows = [row for row in histories if str(row["root_id"]) == root_id]
            if len({str(row["l2"]["query_frame_id"]) for row in all_root_rows}) != 1:
                raise ContractError("target/probe/delay changed the common L2 query RGB")
            for delay in config["data"]["history_delays"][split]:
                delayed = [row for row in all_root_rows if int(row["delay"]) == int(delay)]
                prefixes = [row["l2"]["prefix_events"] for row in delayed]
                if not prefixes or any(prefix != prefixes[0] for prefix in prefixes[1:]):
                    raise ContractError("target or probe order changed the neutral L2 prefix")
            for probe in config["data"]["probe_orders"]:
                delay = int(config["data"]["history_delays"][split][0])
                green = by_id[(root_id, "green", probe, delay)]["l1"]["events"]
                blue = by_id[(root_id, "blue", probe, delay)]["l1"]["events"]
                shorter, longer = (green, blue) if len(green) <= len(blue) else (blue, green)
                for left, right in zip(shorter, longer, strict=False):
                    if (left["frame_id"], left["next_frame_id"], left["action"]) != (
                        right["frame_id"],
                        right["next_frame_id"],
                        right["action"],
                    ):
                        raise ContractError("target twins diverge before factual feedback")
                if (
                    shorter[-1]["status"] != "WIN"
                    or longer[len(shorter) - 1]["status"] != "CONTINUE"
                ):
                    raise ContractError(
                        "only factual WIN/CONTINUE may branch the target-blind policy"
                    )
            for target in ("green", "blue"):
                for probe in config["data"]["probe_orders"]:
                    rows = [
                        by_id[(root_id, target, probe, int(delay))]
                        for delay in config["data"]["history_delays"][split]
                    ]
                    canonical_l1 = rows[0]["l1"]
                    query = rows[0]["l2"]["query_frame_id"]
                    for row in rows:
                        if row["l1"] != canonical_l1:
                            raise ContractError("delay changed the L1 evidence segment")
                        if row["l2"]["query_frame_id"] != query:
                            raise ContractError("delay changed the common L2 query RGB")
                        if len(row["l2"]["prefix_events"]) != int(row["delay"]):
                            raise ContractError("delay does not equal real L2 prefix events")
                        if any(
                            event["status"] != "CONTINUE" for event in row["l2"]["prefix_events"]
                        ):
                            raise ContractError("L2 prefix contains target feedback")
                        if row["history_length"] > int(config["data"]["max_history_events"]):
                            raise ContractError("history exceeds registered maximum")
                        if any(
                            PRIVATE_HISTORY_KEYS & set(event)
                            for event in model_facing_history_record(row)["l1_events"]
                        ):
                            raise ContractError(
                                "private history field leaked to model-facing events"
                            )
        donors = same_color_donor_map(split, base=root)
        if any(
            query_root == row["root_id"]
            or target != row["target_color"]
            or probe != row["probe_order"]
            for (query_root, target, probe), row in donors.items()
        ):
            raise ContractError("same-color/probe donor mapping changed")
        identities = {identity for identity, _path in iter_frame_paths((split,), base=root)}
        for identity in identities:
            path = paths["images"] / f"{identity}.png"
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != identity:
                raise ContractError(f"missing/changed frame {identity}")
        summary["splits"][split] = {
            "base_roots": len(roots),
            "history_samples": len(histories),
            "max_history_events": max(row["history_length"] for row in histories),
        }
    return summary
