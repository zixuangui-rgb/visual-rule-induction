from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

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
    Layout,
    State,
    TargetColor,
    audit_layout,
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
)

POOLED_SHAPE = (49, 768)
PRIVATE_KEYS = frozenset({"split", "root_id", "target_color"})


def data_paths(base: Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else Path(base)
    data = root / "data"
    return {
        "root": data,
        "layouts": data / "layouts",
        "beliefs": data / "belief_samples",
        "images": data / "images",
        "latents": data / "latents",
        "latents_7x7": data / "latents" / "7x7",
        "audits": data / "audits",
    }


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
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != identity:
                raise ContractError("existing frame content differs from its identity")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(png)
    return identity


def _win_record(
    root_id: str,
    layout: Layout,
    target: TargetColor,
    *,
    split: str,
    resolution: int,
    images: Path | None,
) -> dict[str, Any]:
    state = initial_state(layout)
    events: list[dict[str, Any]] = []
    for step_index, action in enumerate(shortest_plan(layout, target)):
        successor = step(layout, state, action, target)
        events.append(
            {
                "step_index": step_index,
                "frame_id": _save_frame(images, layout, state, resolution=resolution),
                "next_frame_id": _save_frame(images, layout, successor, resolution=resolution),
                "action": int(action),
                "action_name": action.name,
                "status": "WIN" if successor.terminated else "CONTINUE",
                "state": _state_dict(state),
                "next_state": _state_dict(successor),
            }
        )
        state = successor
    if not events or events[-1]["status"] != "WIN" or not state.terminated:
        raise ContractError("support trajectory must end in one factual WIN")
    if any(event["status"] == "WIN" for event in events[:-1]):
        raise ContractError("support trajectory contains an early WIN")
    return {
        "split": split,
        "root_id": root_id,
        "target_color": target.value,
        "support": {"level_index": 1, "events": events},
        "frame_id": events[-1]["next_frame_id"],
    }


def model_facing_record(record: Mapping[str, Any]) -> dict[str, Any]:
    if not PRIVATE_KEYS <= set(record):
        raise ContractError("belief record lacks private root/color identity")
    return {"frame_id": str(record["frame_id"])}


def _root_id(layouts: Sequence[Layout]) -> str:
    payload = ":".join(layout_id(layout) for layout in layouts)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _orbit_digest(orbits: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(orbits)).encode()).hexdigest()


def _recipe_splits(recipe: Mapping[str, Any]) -> tuple[str, ...]:
    counts = recipe.get("root_counts")
    seeds = recipe.get("generation_seeds")
    if isinstance(counts, Mapping) and isinstance(seeds, Mapping):
        canonical = tuple(
            split for split in ("train", "selection", "confirmation") if split in counts
        )
        if set(canonical) != set(counts) or set(canonical) != set(seeds):
            raise ContractError("recipe split keys differ")
        return canonical
    if (
        recipe.get("split") == "confirmation"
        and "root_count" in recipe
        and "generation_seed" in recipe
    ):
        return ("confirmation",)
    raise ContractError("invalid registered data recipe")


def _sample_registered_bank(
    recipe: Mapping[str, Any],
    *,
    excluded_orbits: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    minimum, maximum = map(int, recipe["oracle_action_range"])
    levels = int(recipe["levels_per_game"])
    counts = recipe.get("root_counts", {"confirmation": recipe.get("root_count")})
    seeds = recipe.get("generation_seeds", {"confirmation": recipe.get("generation_seed")})
    bank_orbits: set[str] = set()
    result: dict[str, list[dict[str, Any]]] = {}
    for split in _recipe_splits(recipe):
        rng = random.Random(int(seeds[split]))
        roots: list[dict[str, Any]] = []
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
    excluded: set[str] = set()
    for recipe in config["data"]["predecessor_exclusions"]:
        _rows, bank = _sample_registered_bank(recipe, excluded_orbits=excluded)
        if len(bank) != int(recipe["expected_d4_orbit_count"]):
            raise ContractError(f"{recipe['protocol_id']} D4 count differs")
        if _orbit_digest(bank) != str(recipe["d4_orbit_set_sha256"]):
            raise ContractError(f"{recipe['protocol_id']} D4 commitment differs")
        if excluded & bank:
            raise ContractError("predecessor D4 banks overlap")
        excluded.update(bank)
    data = config["data"]
    if len(excluded) != int(data["expected_predecessor_union_d4_orbit_count"]):
        raise ContractError("predecessor D4 union size differs")
    expected_digest = data.get("expected_predecessor_union_d4_orbit_set_sha256")
    if _orbit_digest(excluded) != str(expected_digest):
        raise ContractError("predecessor D4 union commitment differs")
    return excluded


def _current_recipe(config: Mapping[str, Any]) -> dict[str, Any]:
    data = config["data"]
    return {
        "protocol_id": config["protocol_id"],
        "split": "confirmation",
        "root_count": int(data.get("root_count", data.get("root_counts", {}).get("confirmation"))),
        "generation_seed": int(
            data.get("generation_seed", data.get("generation_seeds", {}).get("confirmation"))
        ),
        "levels_per_game": int(config["task"]["levels_per_game"]),
        "oracle_action_range": data["oracle_action_range"],
        "maximum_extra_walls": int(data["maximum_extra_walls"]),
    }


def _replay_registered_roots(
    config: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], set[str], set[str]]:
    excluded = _replay_predecessor_orbits(config)
    rows, bank = _sample_registered_bank(_current_recipe(config), excluded_orbits=excluded)
    if bank & excluded:
        raise ContractError("current bank overlaps a predecessor D4 orbit")
    if len(bank) != int(config["data"]["expected_current_d4_orbit_count"]):
        raise ContractError("current D4 bank size differs")
    expected_digest = config["data"].get("current_d4_orbit_set_sha256")
    if expected_digest is not None and _orbit_digest(bank) != str(expected_digest):
        raise ContractError("current D4 bank commitment differs")
    return rows, bank, excluded


def generate_data(*, base: Path | None = None, force: bool = False) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    paths = data_paths(root)
    if paths["root"].exists() and any(paths["root"].iterdir()) and not force:
        raise ContractError("data already exists; deliberate regeneration requires force=True")
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    registered, bank, excluded = _replay_registered_roots(config)
    resolution = int(config["task"]["render_resolution"])
    roots = registered["confirmation"]
    belief_rows: list[dict[str, Any]] = []
    expected_frames: set[str] = set()
    for root_row in roots:
        support = layout_from_dict(root_row["levels"][0]["layout"])
        query = layout_from_dict(root_row["levels"][1]["layout"])
        twins = [
            _win_record(
                str(root_row["root_id"]),
                support,
                target,
                split="confirmation",
                resolution=resolution,
                images=paths["images"],
            )
            for target in TargetColor
        ]
        belief_rows.extend(twins)
        for row in twins:
            expected_frames.update(
                str(event[key])
                for event in row["support"]["events"]
                for key in ("frame_id", "next_frame_id")
            )
        for state in reachable_graph(query, None):
            expected_frames.add(_save_frame(paths["images"], query, state, resolution=resolution))
    write_jsonl(paths["layouts"] / "confirmation.jsonl", roots)
    write_jsonl(paths["beliefs"] / "confirmation.jsonl", belief_rows)
    observed_frames = {path.stem for path in paths["images"].glob("*.png")}
    if observed_frames != expected_frames:
        raise ContractError("rendered frame bank contains missing or stale images")
    if {path.name for path in paths["layouts"].glob("*.jsonl")} != {"confirmation.jsonl"} or {
        path.name for path in paths["beliefs"].glob("*.jsonl")
    } != {"confirmation.jsonl"}:
        raise ContractError("confirmation-only data directories contain another split")
    summary = {
        "protocol_id": config["protocol_id"],
        "split": "confirmation",
        "excluded_predecessor_d4_orbits": len(excluded),
        "registered_d4_orbits": len(bank),
        "base_roots": len(roots),
        "belief_rows": len(belief_rows),
        "target_counts": dict(Counter(row["target_color"] for row in belief_rows)),
        "unique_reachable_frames": len(expected_frames),
    }
    write_json(paths["audits"] / "data_summary.json", summary)
    return summary


def _require_confirmation(split: str) -> None:
    if split not in SPLITS:
        raise ContractError(f"this package contains confirmation only, not {split!r}")


def load_base_roots(
    split: str = "confirmation", *, base: Path | None = None
) -> list[dict[str, Any]]:
    _require_confirmation(split)
    return read_jsonl(data_paths(base)["layouts"] / "confirmation.jsonl")


def load_private_belief_records(
    split: str = "confirmation", *, base: Path | None = None
) -> list[dict[str, Any]]:
    _require_confirmation(split)
    return read_jsonl(data_paths(base)["beliefs"] / "confirmation.jsonl")


def load_belief_records(
    split: str = "confirmation", *, base: Path | None = None
) -> list[dict[str, Any]]:
    return [model_facing_record(row) for row in load_private_belief_records(split, base=base)]


def belief_records_by_root_color(
    split: str = "confirmation", *, base: Path | None = None
) -> dict[tuple[str, str], dict[str, Any]]:
    rows = load_private_belief_records(split, base=base)
    result = {(str(row["root_id"]), str(row["target_color"])): row for row in rows}
    if len(result) != len(rows):
        raise ContractError("belief root/color identity is not unique")
    return result


def same_color_donor_map(
    split: str = "confirmation", *, base: Path | None = None
) -> dict[tuple[str, str], dict[str, Any]]:
    records = belief_records_by_root_color(split, base=base)
    roots = sorted({root for root, _target in records})
    if len(roots) < 2 or len(roots) % 2:
        raise ContractError("donor intervention requires a positive even root count")
    donor: dict[str, str] = {}
    for index in range(0, len(roots), 2):
        left, right = roots[index : index + 2]
        donor[left], donor[right] = right, left
    return {
        (root, target): records[(donor[root], target)]
        for root in roots
        for target in ("green", "blue")
    }


def donor_dyad_id(root_id: str, roots: Sequence[str]) -> str:
    ordered = sorted(set(roots))
    if len(ordered) % 2 or root_id not in ordered:
        raise ContractError("invalid donor root bank")
    index = ordered.index(root_id)
    left = ordered[index - index % 2]
    right = ordered[index - index % 2 + 1]
    return f"{left}:{right}"


def iter_frame_paths(
    splits: Iterable[str] = ("confirmation",), *, base: Path | None = None
) -> list[tuple[str, Path]]:
    """Return only frames consumed by frozen models: L1 WIN evidence and all L2 states."""

    root = experiment_root() if base is None else Path(base)
    requested = tuple(splits)
    if requested != ("confirmation",):
        raise ContractError("only the isolated confirmation split may be encoded")
    config = load_config(root / "config" / "experiment.json")
    resolution = int(config["task"]["render_resolution"])
    identities: set[str] = set()
    identities.update(str(row["frame_id"]) for row in load_private_belief_records(base=root))
    for root_row in load_base_roots(base=root):
        query = layout_from_dict(root_row["levels"][1]["layout"])
        for state in reachable_graph(query, None):
            identity, _png = frame_id(query, state, resolution=resolution)
            identities.add(identity)
    return [
        (identity, data_paths(root)["images"] / f"{identity}.png")
        for identity in sorted(identities)
    ]


def _iter_all_image_paths(*, base: Path) -> list[tuple[str, Path]]:
    config = load_config(base / "config" / "experiment.json")
    resolution = int(config["task"]["render_resolution"])
    identities: set[str] = set()
    for row in load_private_belief_records(base=base):
        identities.update(
            str(event[key])
            for event in row["support"]["events"]
            for key in ("frame_id", "next_frame_id")
        )
    for root_row in load_base_roots(base=base):
        query = layout_from_dict(root_row["levels"][1]["layout"])
        for state in reachable_graph(query, None):
            identity, _png = frame_id(query, state, resolution=resolution)
            identities.add(identity)
    return [
        (identity, data_paths(base)["images"] / f"{identity}.png")
        for identity in sorted(identities)
    ]


def load_latent(identity: str, *, base: Path | None = None) -> np.ndarray:
    if len(identity) != 64 or any(character not in "0123456789abcdef" for character in identity):
        raise ContractError("frame identity must be a lowercase SHA256 digest")
    value = np.load(data_paths(base)["latents_7x7"] / f"{identity}.npy", allow_pickle=False)
    if value.shape != POOLED_SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
        raise ContractError(f"invalid 7x7 latent cache entry: {identity}")
    return value


class LatentStore:
    def __init__(self, *, base: Path) -> None:
        self.base = Path(base)
        self.cache: dict[str, Any] = {}

    def pooled_tokens(self, frame: str):
        import torch

        if frame not in self.cache:
            self.cache[frame] = torch.from_numpy(load_latent(frame, base=self.base))
        return self.cache[frame]


def verify_data(
    *,
    base: Path | None = None,
    splits: Iterable[str] = ("confirmation",),
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    if tuple(splits) != ("confirmation",):
        raise ContractError("only the isolated confirmation split can be verified")
    config = load_config(root / "config" / "experiment.json")
    registered, bank, excluded = _replay_registered_roots(config)
    roots = load_base_roots(base=root)
    beliefs = load_private_belief_records(base=root)
    if {path.name for path in data_paths(root)["layouts"].glob("*.jsonl")} != {
        "confirmation.jsonl"
    } or {path.name for path in data_paths(root)["beliefs"].glob("*.jsonl")} != {
        "confirmation.jsonl"
    }:
        raise ContractError("confirmation-only data directories contain another split")
    if roots != registered["confirmation"]:
        raise ContractError("confirmation layouts differ from deterministic registration")
    root_count = int(_current_recipe(config)["root_count"])
    if len(roots) != root_count:
        raise ContractError("confirmation root denominator changed")
    expected_ids = {str(row["root_id"]) for row in roots}
    observed = {(str(row["root_id"]), str(row["target_color"])) for row in beliefs}
    expected = {(root_id, color) for root_id in expected_ids for color in ("green", "blue")}
    if observed != expected or len(observed) != len(beliefs):
        raise ContractError("confirmation green/blue twin grid is incomplete")
    resolution = int(config["task"]["render_resolution"])
    expected_beliefs: list[dict[str, Any]] = []
    for root_row in roots:
        support = layout_from_dict(root_row["levels"][0]["layout"])
        expected_beliefs.extend(
            _win_record(
                str(root_row["root_id"]),
                support,
                target,
                split="confirmation",
                resolution=resolution,
                images=None,
            )
            for target in TargetColor
        )
    if beliefs != expected_beliefs:
        raise ContractError("confirmation WIN evidence differs from regeneration")
    frame_rows = _iter_all_image_paths(base=root)
    expected_frames = {identity for identity, _path in frame_rows}
    observed_frames = {path.stem for path in data_paths(root)["images"].glob("*.png")}
    if observed_frames != expected_frames:
        raise ContractError("reachable frame bank is incomplete or contains stale frames")
    for identity, image in frame_rows:
        if not image.is_file() or hashlib.sha256(image.read_bytes()).hexdigest() != identity:
            raise ContractError("reachable frame is missing or corrupt")
    if any(PRIVATE_KEYS & set(model_facing_record(row)) for row in beliefs):
        raise ContractError("private target identity leaked into model-facing input")
    return {
        "protocol_id": config["protocol_id"],
        "split": "confirmation",
        "base_roots": len(roots),
        "belief_rows": len(beliefs),
        "complete_twin_roots": len(expected_ids),
        "unique_reachable_frames": len(expected_frames),
        "unique_encoder_frames": len(iter_frame_paths(base=root)),
        "registered_d4_orbits": len(bank),
        "excluded_predecessor_d4_orbits": len(excluded),
        "d4_overlap": len(bank & excluded),
    }
