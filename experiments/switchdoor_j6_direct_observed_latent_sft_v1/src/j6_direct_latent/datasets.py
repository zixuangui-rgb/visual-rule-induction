from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .common import (
    ContractError,
    balanced_cross_episode_donor_plan,
    read_jsonl,
    sha256_file,
)
from .config import load_config, prompt_text
from .latent import load_feature_registry, validate_feature
from .soft_prefix import PrefixSample, rule_user_content, state_user_content


@dataclass(frozen=True)
class StateExample:
    frame_id: str
    root_ids: tuple[str, ...]
    split: str
    frame: Any
    target_text: str

    def prefix_sample(self) -> PrefixSample:
        return PrefixSample(
            sample_id=self.frame_id,
            system_prompt=prompt_text("state_alignment.txt"),
            user_content=state_user_content(),
            frames=(self.frame,),
            target_text=self.target_text,
        )


@dataclass(frozen=True)
class RuleExample:
    sample_id: str
    root_id: str
    split: str
    gold_rule_id: str
    frames: tuple[Any, ...]
    actions: tuple[str, ...]
    target_text: str

    def prefix_sample(self) -> PrefixSample:
        return PrefixSample(
            sample_id=self.sample_id,
            system_prompt=prompt_text("rule_inference.txt"),
            user_content=rule_user_content(self.actions, len(self.frames)),
            frames=self.frames,
            target_text=self.target_text,
        )


class _LatentStore:
    def __init__(self, data_dir: Path, latent_dir: Path) -> None:
        self.latent_dir = latent_dir
        self.index = load_feature_registry(data_dir, latent_dir, load_config())
        self.values: dict[str, Any] = {}

    def load(self, frame_id: str) -> Any:
        if frame_id not in self.index:
            raise ContractError(f"frame is absent from the latent registry: {frame_id}")
        if frame_id not in self.values:
            path = self.latent_dir / f"{frame_id}.npy"
            if sha256_file(path) != self.index[frame_id]:
                raise ContractError("latent file hash differs from the feature index")
            self.values[frame_id] = validate_feature(path)
        return self.values[frame_id]


def load_state_examples(
    data_dir: str | Path,
    latent_dir: str | Path,
    *,
    splits: Sequence[str],
) -> list[StateExample]:
    data_root = Path(data_dir)
    cache = Path(latent_dir)
    store = _LatentStore(data_root, cache)
    examples: list[StateExample] = []
    for split in splits:
        for row in read_jsonl(data_root / "alignment" / f"{split}.jsonl"):
            frame_id = str(row["frame_id"])
            examples.append(
                StateExample(
                    frame_id=frame_id,
                    root_ids=tuple(sorted(str(item) for item in row["source_root_ids"])),
                    split=split,
                    frame=store.load(frame_id),
                    target_text=str(row["target_text"]),
                )
            )
    if not examples:
        raise ContractError("state dataset is empty")
    return examples


def _joined_rule_rows(data_root: Path, split: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    tasks = read_jsonl(data_root / "tasks" / f"{split}.jsonl")
    labels = read_jsonl(data_root / "private" / f"labels_{split}.jsonl")
    by_sample = {str(row["sample_id"]): row for row in labels}
    if len(by_sample) != len(labels):
        raise ContractError("duplicate label sample ID")
    if {str(row["sample_id"]) for row in tasks} != set(by_sample):
        raise ContractError("task/label sample sets differ")
    return [(task, by_sample[str(task["sample_id"])]) for task in tasks]


def _normal_rule_examples(
    data_root: Path,
    store: _LatentStore,
    split: str,
) -> list[RuleExample]:
    examples: list[RuleExample] = []
    for task, label in _joined_rule_rows(data_root, split):
        history = task["history"]
        frames = tuple(
            store.load(str(item["frame_id"]))
            for item in history["frames"]
        )
        examples.append(
            RuleExample(
                sample_id=str(task["sample_id"]),
                root_id=str(label["root_id"]),
                split=split,
                gold_rule_id=str(label["gold_rule_id"]),
                frames=frames,
                actions=tuple(str(item) for item in history["actions"]),
                target_text=str(label["target_text"]),
            )
        )
    return sorted(examples, key=lambda item: (item.root_id, item.gold_rule_id))


def _zero_like(frame: Any) -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("controls require numpy") from exc
    return np.zeros_like(frame)


def _apply_control(
    examples: list[RuleExample], control: str
) -> list[RuleExample]:
    if control == "full_history":
        return examples
    if control == "history_masked":
        return [
            RuleExample(
                **{
                    **example.__dict__,
                    "frames": tuple(_zero_like(frame) for frame in example.frames),
                }
            )
            for example in examples
        ]
    if control == "middle_frame_only":
        return [
            RuleExample(
                **{
                    **example.__dict__,
                    "frames": (
                        _zero_like(example.frames[0]),
                        example.frames[1],
                        _zero_like(example.frames[2]),
                    ),
                }
            )
            for example in examples
        ]
    if control == "final_frame_only":
        return [
            RuleExample(
                **{
                    **example.__dict__,
                    "frames": (
                        _zero_like(example.frames[0]),
                        _zero_like(example.frames[1]),
                        example.frames[2],
                    ),
                }
            )
            for example in examples
        ]
    if control == "cross_episode_swap":
        by_root: dict[str, dict[str, RuleExample]] = {}
        for example in examples:
            by_root.setdefault(example.root_id, {})[example.gold_rule_id] = example
        if any(set(rows) != {"C0", "C1", "C2", "C3"} for rows in by_root.values()):
            raise ContractError("cross-episode control needs at least two complete roots")
        plan = balanced_cross_episode_donor_plan(
            by_root, ("C0", "C1", "C2", "C3")
        )
        return [
            RuleExample(
                **{
                    **example.__dict__,
                    "frames": by_root[plan[example.root_id][0]][
                        plan[example.root_id][1]
                    ].frames,
                    "actions": by_root[plan[example.root_id][0]][
                        plan[example.root_id][1]
                    ].actions,
                }
            )
            for example in examples
        ]
    raise ContractError(f"unsupported evaluation control: {control}")


def load_rule_examples(
    data_dir: str | Path,
    latent_dir: str | Path,
    *,
    splits: Sequence[str],
    control: str = "full_history",
) -> list[RuleExample]:
    data_root = Path(data_dir)
    cache = Path(latent_dir)
    store = _LatentStore(data_root, cache)
    examples: list[RuleExample] = []
    for split in splits:
        examples.extend(_normal_rule_examples(data_root, store, split))
    if not examples:
        raise ContractError("rule dataset is empty")
    return _apply_control(examples, control)
