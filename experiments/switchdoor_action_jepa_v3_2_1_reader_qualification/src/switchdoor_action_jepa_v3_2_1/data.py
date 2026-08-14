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

POOLED_TOKENS = 49
NATIVE_TOKENS = 576
LATENT_DIM = 768
TARGET_INDEX = {TargetColor.GREEN: 0, TargetColor.BLUE: 1}
PRIVATE_KEYS = frozenset({"split", "root_id", "target_color", "target_index"})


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
        "latents_24x24": data / "latents" / "24x24",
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
        "target_index": TARGET_INDEX[target],
        "support": {"level_index": 1, "events": events},
        "frame_id": events[-1]["next_frame_id"],
    }


def model_facing_record(record: Mapping[str, Any]) -> dict[str, Any]:
    if not PRIVATE_KEYS <= set(record):
        raise ContractError("belief record lacks trainer-private identity or label")
    return {"frame_id": str(record["frame_id"])}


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
    levels = int(recipe.get("levels_per_game", 3))
    bank_orbits: set[str] = set()
    result: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        rng = random.Random(int(recipe["generation_seeds"][split]))
        roots: list[dict[str, Any]] = []
        while len(roots) < int(recipe["root_counts"][split]):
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
    recipes = config["data"]["predecessor_exclusions"]
    excluded: set[str] = set()
    for recipe in recipes:
        _rows, bank = _sample_registered_bank(recipe, excluded_orbits=excluded)
        if len(bank) != int(recipe["expected_d4_orbit_count"]):
            raise ContractError(f"{recipe['protocol_id']} D4 count differs")
        if _orbit_digest(bank) != str(recipe["d4_orbit_set_sha256"]):
            raise ContractError(f"{recipe['protocol_id']} D4 commitment differs")
        excluded.update(bank)
    if len(excluded) != int(config["data"]["expected_predecessor_union_d4_orbit_count"]):
        raise ContractError("predecessor D4 union size differs")
    return excluded


def _replay_registered_roots(
    config: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    excluded = _replay_predecessor_orbits(config)
    recipe = {
        "protocol_id": config["protocol_id"],
        "levels_per_game": int(config["task"]["levels_per_game"]),
        **config["data"],
    }
    rows, bank = _sample_registered_bank(recipe, excluded_orbits=excluded)
    if len(bank) != int(config["data"]["expected_current_d4_orbit_count"]):
        raise ContractError("current D4 bank size differs")
    return rows, bank


def generate_data(*, base: Path | None = None, force: bool = False) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    paths = data_paths(root)
    if paths["root"].exists() and any(paths["root"].iterdir()) and not force:
        raise ContractError("data already exists; deliberate regeneration requires force=True")
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    registered, bank = _replay_registered_roots(config)
    resolution = int(config["task"]["render_resolution"])
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "excluded_predecessor_d4_orbits": len(_replay_predecessor_orbits(config)),
        "registered_d4_orbits": len(bank),
        "splits": {},
    }
    for split in SPLITS:
        roots = registered[split]
        belief_rows: list[dict[str, Any]] = []
        for root_row in roots:
            l1 = layout_from_dict(root_row["levels"][0]["layout"])
            l2 = layout_from_dict(root_row["levels"][1]["layout"])
            belief_rows.extend(
                _win_record(
                    str(root_row["root_id"]),
                    l1,
                    target,
                    split=split,
                    resolution=resolution,
                    images=paths["images"],
                )
                for target in TargetColor
            )
            for state in reachable_graph(l2, None):
                _save_frame(paths["images"], l2, state, resolution=resolution)
        write_jsonl(paths["layouts"] / f"{split}.jsonl", roots)
        write_jsonl(paths["beliefs"] / f"{split}.jsonl", belief_rows)
        summary["splits"][split] = {
            "base_roots": len(roots),
            "belief_rows": len(belief_rows),
            "target_counts": dict(Counter(row["target_color"] for row in belief_rows)),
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
    return [model_facing_record(row) for row in load_private_belief_records(split, base=base)]


def belief_records_by_root_color(
    split: str,
    *,
    base: Path | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    rows = load_private_belief_records(split, base=base)
    result = {(str(row["root_id"]), str(row["target_color"])): row for row in rows}
    if len(result) != len(rows):
        raise ContractError("belief root/color identity is not unique")
    return result


def same_color_donor_map(
    split: str,
    *,
    base: Path | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    records = belief_records_by_root_color(split, base=base)
    roots = sorted({root for root, _target in records})
    if len(roots) < 2 or len(roots) % 2:
        raise ContractError("donor intervention requires an even root count")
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


def iter_belief_frame_paths(
    splits: Iterable[str],
    *,
    base: Path | None = None,
) -> list[tuple[str, Path]]:
    root = experiment_root() if base is None else Path(base)
    paths = data_paths(root)
    identities: set[str] = set()
    for split in splits:
        for row in load_private_belief_records(split, base=root):
            identities.add(str(row["frame_id"]))
    return [(identity, paths["images"] / f"{identity}.png") for identity in sorted(identities)]


def iter_pooled_frame_paths(
    splits: Iterable[str],
    *,
    base: Path | None = None,
) -> list[tuple[str, Path]]:
    root = experiment_root() if base is None else Path(base)
    paths = data_paths(root)
    config = load_config(root / "config" / "experiment.json")
    resolution = int(config["task"]["render_resolution"])
    identities = {identity for identity, _path in iter_belief_frame_paths(splits, base=root)}
    for split in splits:
        for root_row in load_base_roots(split, base=root):
            layout = layout_from_dict(root_row["levels"][1]["layout"])
            for state in reachable_graph(layout, None):
                identity, _png = frame_id(layout, state, resolution=resolution)
                identities.add(identity)
    return [(identity, paths["images"] / f"{identity}.png") for identity in sorted(identities)]


def iter_native_frame_paths(
    splits: Iterable[str],
    *,
    base: Path | None = None,
) -> list[tuple[str, Path]]:
    return iter_belief_frame_paths(splits, base=base)


def iter_frame_paths(
    splits: Iterable[str],
    *,
    base: Path | None = None,
) -> list[tuple[str, Path]]:
    """Compatibility alias for the complete pooled 7x7 controller frame set."""

    return iter_pooled_frame_paths(splits, base=base)


class LatentStore:
    def __init__(self, *, base: Path) -> None:
        paths = data_paths(base)
        self.pooled = paths["latents_7x7"]
        self.native = paths["latents_24x24"]
        self.cache: dict[tuple[str, str], torch.Tensor] = {}

    def _load(self, frame: str, grid: str, shape: tuple[int, int], root: Path) -> torch.Tensor:
        key = (frame, grid)
        if key not in self.cache:
            value = np.load(root / f"{frame}.npy", allow_pickle=False)
            if value.shape != shape or not np.isfinite(value).all():
                raise ContractError(f"invalid {grid} latent for frame {frame}")
            self.cache[key] = torch.from_numpy(value)
        return self.cache[key]

    def pooled_tokens(self, frame: str) -> torch.Tensor:
        return self._load(frame, "7x7", (POOLED_TOKENS, LATENT_DIM), self.pooled)

    def native_tokens(self, frame: str) -> torch.Tensor:
        return self._load(frame, "24x24", (NATIVE_TOKENS, LATENT_DIM), self.native)


class BeliefTwinDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, *, base: Path) -> None:
        self.rows = load_private_belief_records(split, base=base)
        self.latent = LatentStore(base=base)
        identities = [(str(row["root_id"]), str(row["target_color"])) for row in self.rows]
        if len(set(identities)) != len(identities):
            raise ContractError("dataset contains duplicate root/color rows")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        frame = str(row["frame_id"])
        return {
            "root_id": str(row["root_id"]),
            "target_color": str(row["target_color"]),
            "target_index": torch.tensor(int(row["target_index"]), dtype=torch.long),
            "frame_id": frame,
            "tokens_7x7": self.latent.pooled_tokens(frame),
            "tokens_24x24": self.latent.native_tokens(frame),
        }


def collate_belief_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate an empty belief batch")
    return {
        "root_id": [str(sample["root_id"]) for sample in samples],
        "target_color": [str(sample["target_color"]) for sample in samples],
        "target_index": torch.stack([sample["target_index"] for sample in samples]),
        "frame_id": [str(sample["frame_id"]) for sample in samples],
        "tokens_7x7": torch.stack([sample["tokens_7x7"] for sample in samples]),
        "tokens_24x24": torch.stack([sample["tokens_24x24"] for sample in samples]),
    }


class TwinRootBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Cover every train root once per epoch and keep each twin pair in one batch."""

    def __init__(
        self, rows: Sequence[Mapping[str, Any]], *, roots_per_batch: int, seed: int
    ) -> None:
        if roots_per_batch <= 0:
            raise ContractError("roots_per_batch must be positive")
        by_root: dict[str, list[int]] = {}
        for index, row in enumerate(rows):
            by_root.setdefault(str(row["root_id"]), []).append(index)
        for root, indices in by_root.items():
            colors = {str(rows[index]["target_color"]) for index in indices}
            if len(indices) != 2 or colors != {"green", "blue"}:
                raise ContractError(f"root {root} does not contain one complete twin pair")
        if len(by_root) % roots_per_batch:
            raise ContractError("root count must be divisible by roots_per_batch")
        self.by_root = by_root
        self.roots = sorted(by_root)
        self.roots_per_batch = int(roots_per_batch)
        self.seed = int(seed)
        self.epoch = 0
        self.last_receipt: dict[str, Any] | None = None

    def __len__(self) -> int:
        return len(self.roots) // self.roots_per_batch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        roots = self.roots.copy()
        rng.shuffle(roots)
        emitted: list[str] = []
        for start in range(0, len(roots), self.roots_per_batch):
            batch_roots = roots[start : start + self.roots_per_batch]
            indices: list[int] = []
            for root in batch_roots:
                pair = self.by_root[root].copy()
                rng.shuffle(pair)
                indices.extend(pair)
            emitted.extend(batch_roots)
            yield indices
        self.last_receipt = {
            "epoch": self.epoch,
            "roots": len(emitted),
            "unique_roots": len(set(emitted)),
            "batches": len(self),
            "roots_per_batch": self.roots_per_batch,
            "frames_per_batch": 2 * self.roots_per_batch,
            "replacement": False,
        }


def make_train_loader(
    dataset: BeliefTwinDataset,
    *,
    roots_per_batch: int,
    seed: int,
) -> torch.utils.data.DataLoader:
    sampler = TwinRootBatchSampler(dataset.rows, roots_per_batch=roots_per_batch, seed=seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_belief_batch,
    )


def verify_data(
    *,
    base: Path | None = None,
    splits: Iterable[str] = SPLITS,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    requested = tuple(splits)
    if not requested or any(split not in SPLITS for split in requested):
        raise ContractError("invalid verification split set")
    registered, bank = _replay_registered_roots(config)
    report: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "registered_d4_orbits": len(bank),
        "splits": {},
    }
    resolution = int(config["task"]["render_resolution"])
    for split in requested:
        roots = load_base_roots(split, base=root)
        beliefs = load_private_belief_records(split, base=root)
        if roots != registered[split]:
            raise ContractError(f"{split} layouts differ from deterministic registration")
        expected_root_ids = {str(row["root_id"]) for row in roots}
        if len(roots) != int(config["data"]["root_counts"][split]):
            raise ContractError(f"{split} root denominator changed")
        observed = {(str(row["root_id"]), str(row["target_color"])) for row in beliefs}
        expected = {
            (root_id, color) for root_id in expected_root_ids for color in ("green", "blue")
        }
        if observed != expected or len(observed) != len(beliefs):
            raise ContractError(f"{split} twin grid is incomplete")
        root_lookup = {str(row["root_id"]): row for row in roots}
        expected_beliefs: list[dict[str, Any]] = []
        for root_row in roots:
            layout = layout_from_dict(root_row["levels"][0]["layout"])
            expected_beliefs.extend(
                _win_record(
                    str(root_row["root_id"]),
                    layout,
                    target,
                    split=split,
                    resolution=resolution,
                    images=None,
                )
                for target in TargetColor
            )
        if beliefs != expected_beliefs:
            raise ContractError(f"{split} WIN frames or labels differ from regeneration")
        for row in beliefs:
            image = data_paths(root)["images"] / f"{row['frame_id']}.png"
            if (
                not image.is_file()
                or hashlib.sha256(image.read_bytes()).hexdigest() != row["frame_id"]
            ):
                raise ContractError("WIN frame is missing or corrupt")
            if PRIVATE_KEYS & set(model_facing_record(row)):
                raise ContractError("trainer-private target leaked into model-facing record")
            if str(row["root_id"]) not in root_lookup:
                raise ContractError("belief references an unknown root")
        report["splits"][split] = {
            "base_roots": len(roots),
            "belief_rows": len(beliefs),
            "complete_twin_roots": len(expected_root_ids),
        }
    return report
