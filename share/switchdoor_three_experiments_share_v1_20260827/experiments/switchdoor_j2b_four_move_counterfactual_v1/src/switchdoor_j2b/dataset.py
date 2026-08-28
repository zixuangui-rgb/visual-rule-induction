from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from .common import (
    ContractError,
    experiment_root,
    load_config,
    paths,
    read_jsonl,
    sha256_file,
)
from .data import MOVE_ACTIONS


FEATURE_SHAPE = (49, 768)
ACTION_TO_INDEX = {
    "move_up": 0,
    "move_down": 1,
    "move_left": 2,
    "move_right": 3,
    "interact": 4,
}
INTERACT_INDEX = 4
SEVEN_FIELDS = (
    "agent_position",
    "red_switch_position",
    "blue_switch_position",
    "red_door_position",
    "red_door_state",
    "blue_door_position",
    "blue_door_state",
)


@dataclass
class PreparedSplit:
    frame_bank: torch.Tensor
    frame_ids: list[str]
    support_before: torch.Tensor
    support_after: torch.Tensor
    current: torch.Tensor
    targets: torch.Tensor
    target_seven: torch.Tensor
    root_ids: np.ndarray
    directions: np.ndarray
    rule_ids: np.ndarray
    episodes: list[dict]
    roots: dict[str, dict]

    @property
    def size(self) -> int:
        return int(self.current.shape[0])


def _seven_vector(row: dict) -> list[int]:
    payload = row.get("seven_fields")
    if not isinstance(payload, dict):
        raise ContractError("frame seven_fields missing")
    values = [payload.get(key) for key in SEVEN_FIELDS]
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ContractError("seven_fields must be plain integers")
    if any(not 0 <= values[index] < 49 for index in (0, 1, 2, 3, 5)):
        raise ContractError("position field outside [0,48]")
    if values[4] not in (0, 1) or values[6] not in (0, 1):
        raise ContractError("door field outside {0,1}")
    return values


def load_confirmation(
    *,
    device: str | torch.device,
    base: Path | None = None,
    verify_hashes: bool = True,
) -> PreparedSplit:
    root = experiment_root() if base is None else base
    config = load_config(root)
    frames = read_jsonl(paths(root)["frames"] / "confirmation.jsonl")
    episodes = read_jsonl(paths(root)["episodes"] / "confirmation.jsonl")
    root_rows = read_jsonl(paths(root)["roots"] / "confirmation.jsonl")
    roots = {str(row["root_id"]): row for row in root_rows}
    expected = int(config["data"]["root_count"])
    if (
        len(root_rows) != expected
        or len(roots) != expected
        or len(episodes) != expected
    ):
        raise ContractError("J2b root/episode denominator differs")
    index_path = paths(root)["features"] / "FEATURE_INDEX.json"
    feature_index = json.loads(index_path.read_text(encoding="utf-8"))
    if (
        feature_index.get("feature_shape") != list(FEATURE_SHAPE)
        or feature_index.get("dtype") != "float16"
        or not isinstance(feature_index.get("frame_feature_sha256"), dict)
    ):
        raise ContractError("feature index contract differs")
    frame_index = {
        str(row["frame_id"]): idx for idx, row in enumerate(frames)
    }
    if len(frame_index) != len(frames):
        raise ContractError("duplicate frame ID")
    indexed_features = {
        str(frame_id)
        for frame_id in feature_index["frame_feature_sha256"]
    }
    if indexed_features != set(frame_index):
        raise ContractError("feature index/frame manifest coverage differs")
    latents: list[np.ndarray] = []
    seven: list[list[int]] = []
    for row in frames:
        frame_id = str(row["frame_id"])
        feature = paths(root)["features"] / f"{frame_id}.npy"
        if not feature.is_file():
            raise ContractError(f"feature missing: {feature}")
        if (
            verify_hashes
            and sha256_file(feature)
            != feature_index["frame_feature_sha256"].get(frame_id)
        ):
            raise ContractError("feature/index hash mismatch")
        value = np.load(feature, allow_pickle=False)
        if value.shape != FEATURE_SHAPE or value.dtype != np.float16:
            raise ContractError("feature tensor contract differs")
        if not np.isfinite(value).all():
            raise ContractError("feature contains non-finite value")
        latents.append(value)
        seven.append(_seven_vector(row))
    bank = torch.as_tensor(
        np.stack(latents), dtype=torch.float16, device=device
    )
    seven_array = np.asarray(seven, dtype=np.int64)
    support_before: list[list[int]] = []
    support_after: list[list[int]] = []
    current: list[int] = []
    targets: list[list[int]] = []
    target_seven: list[list[list[int]]] = []
    root_ids: list[str] = []
    directions: list[str] = []
    rule_ids: list[str] = []
    episode_ids: set[str] = set()
    for episode in episodes:
        episode_id = str(episode.get("episode_id"))
        if episode_id in episode_ids:
            raise ContractError("duplicate episode ID")
        episode_ids.add(episode_id)
        support = episode.get("support")
        query = episode.get("query")
        if not isinstance(support, list) or len(support) != 2:
            raise ContractError("support must contain two transitions")
        if support[0]["after_frame_id"] != support[1]["before_frame_id"]:
            raise ContractError("support chain is broken")
        if any(row.get("action") != "interact" for row in support):
            raise ContractError("support action differs")
        if not isinstance(query, dict) or query.get("phase") != 0:
            raise ContractError("query must be q0")
        mapping = query.get("move_target_frame_ids_by_action")
        if not isinstance(mapping, dict) or set(mapping) != set(MOVE_ACTIONS):
            raise ContractError("four MOVE target mapping differs")
        before = [
            frame_index[str(row["before_frame_id"])] for row in support
        ]
        after = [
            frame_index[str(row["after_frame_id"])] for row in support
        ]
        current_id = frame_index[str(query["current_frame_id"])]
        target_ids = [frame_index[str(mapping[action])] for action in MOVE_ACTIONS]
        if len(set(target_ids)) != 4 or current_id in target_ids:
            raise ContractError("MOVE frame identity contract differs")
        support_before.append(before)
        support_after.append(after)
        current.append(current_id)
        targets.append(target_ids)
        target_seven.append(seven_array[target_ids].tolist())
        root_id = str(episode["root_id"])
        if root_id not in roots:
            raise ContractError("episode references unknown root")
        root_row = roots[root_id]
        direction = str(episode["direction"])
        rule_id = str(episode["rule_id_scorer_only"])
        if (
            direction != str(root_row.get("assigned_direction"))
            or rule_id != str(root_row.get("assigned_rule_id"))
        ):
            raise ContractError("episode/root assigned cell differs")
        if direction not in config["data"]["query_directions"]:
            raise ContractError("unknown query direction")
        if rule_id not in config["data"]["rule_ids"]:
            raise ContractError("unknown assigned rule")
        current_fields = seven_array[current_id]
        current_position = divmod(int(current_fields[0]), 7)
        for action, target_id in zip(MOVE_ACTIONS, target_ids, strict=True):
            target_fields = seven_array[target_id]
            target_position = divmod(int(target_fields[0]), 7)
            expected_delta = {
                "move_up": (-1, 0),
                "move_down": (1, 0),
                "move_left": (0, -1),
                "move_right": (0, 1),
            }[action]
            observed_delta = (
                target_position[0] - current_position[0],
                target_position[1] - current_position[1],
            )
            if observed_delta != expected_delta:
                raise ContractError("target seven-fields/action mapping differs")
            if not np.array_equal(target_fields[1:], current_fields[1:]):
                raise ContractError("MOVE target changed a non-agent state field")
        root_ids.append(root_id)
        directions.append(direction)
        rule_ids.append(rule_id)
    if len(set(root_ids)) != expected:
        raise ContractError("each root must have exactly one action quartet")
    kwargs = {"dtype": torch.long, "device": device}
    return PreparedSplit(
        frame_bank=bank,
        frame_ids=[str(row["frame_id"]) for row in frames],
        support_before=torch.as_tensor(support_before, **kwargs),
        support_after=torch.as_tensor(support_after, **kwargs),
        current=torch.as_tensor(current, **kwargs),
        targets=torch.as_tensor(targets, **kwargs),
        target_seven=torch.as_tensor(target_seven, **kwargs),
        root_ids=np.asarray(root_ids),
        directions=np.asarray(directions),
        rule_ids=np.asarray(rule_ids),
        episodes=episodes,
        roots=roots,
    )
