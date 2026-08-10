"""Private training/evaluation joins for J6.1.

The public task manifests contain only opaque frame identities and actions.
This module resolves those identities to frozen latent arrays and, separately,
joins private targets for losses and scoring.  Neither paths, RGB, symbolic
states, root identifiers, nor labels are serialized into model-visible text.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    balanced_cross_episode_donor_plan,
    package_root,
    sha256_file,
)
from .config import SPLITS, STATE_TARGET_FIELDS, load_config
from .data import (
    PRIVATE_LABEL_SCHEMA,
    PUBLIC_SCHEMA,
    STATE_SCHEMA,
    read_jsonl,
    verify_data_receipt,
)
from .latent import load_feature_registry, validate_feature
from .soft_prefix import PrefixSample, rule_user_content, state_user_content

SUPPORTED_CONTROLS = (
    "full_history",
    "short_history",
    "history_masked",
    "cross_root_history_swap",
    "action_order_shuffled",
    "frame_order_shuffled",
)


def _prompt_text(name: str) -> str:
    path = package_root() / "prompts" / name
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ContractError(f"could not read registered prompt: {path}") from exc
    if not value:
        raise ContractError(f"registered prompt is empty: {path}")
    return value


def _validate_splits(splits: Sequence[str]) -> tuple[str, ...]:
    result = tuple(str(split) for split in splits)
    if not result or len(set(result)) != len(result):
        raise ContractError("splits must be a non-empty sequence without duplicates")
    if any(split not in SPLITS for split in result):
        raise ContractError(f"unsupported split selection: {result}")
    return result


def _validate_state_target(target: Any) -> dict[str, int]:
    if not isinstance(target, Mapping) or set(target) != set(STATE_TARGET_FIELDS):
        raise ContractError("state target must contain the seven fields")
    result: dict[str, int] = {}
    for field in STATE_TARGET_FIELDS:
        value = target[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ContractError(f"state field {field} must be a plain integer")
        if field.endswith("_state"):
            if value not in {0, 1}:
                raise ContractError(f"state field {field} must be binary")
        elif not 0 <= value < 49:
            raise ContractError(f"state field {field} lies outside the 7x7 grid")
        result[field] = value
    return result


@dataclass(frozen=True, slots=True)
class StateExample:
    frame_id: str
    root_ids: tuple[str, ...]
    split: str
    frame: Any
    state_target: Mapping[str, int]
    target_text: str

    def prefix_sample(self) -> PrefixSample:
        return PrefixSample(
            sample_id=self.frame_id,
            system_prompt=_prompt_text("state_alignment.txt"),
            user_content=state_user_content(),
            frames=(self.frame,),
            actions=(),
            frame_state_targets=(self.state_target,),
            target_text=self.target_text,
        )


@dataclass(frozen=True, slots=True)
class RuleExample:
    sample_id: str
    root_id: str
    split: str
    stratum: str
    gold_rule_id: str
    frame_ids: tuple[str, ...]
    frames: tuple[Any, ...]
    actions: tuple[str, ...]
    frame_state_targets: tuple[Mapping[str, int], ...]
    target_text: str

    def prefix_sample(self) -> PrefixSample:
        return PrefixSample(
            sample_id=self.sample_id,
            system_prompt=_prompt_text("rule_inference.txt"),
            user_content=rule_user_content(self.actions, len(self.frames)),
            frames=self.frames,
            actions=self.actions,
            frame_state_targets=self.frame_state_targets,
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


def _state_rows(data_root: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(data_root / "private" / "state_targets.jsonl")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("schema_version") != STATE_SCHEMA:
            raise ContractError("state-target schema differs")
        frame_id = str(row.get("frame_id"))
        if frame_id in result:
            raise ContractError("duplicate state-target frame ID")
        _validate_state_target(row.get("target"))
        if not isinstance(row.get("target_text"), str):
            raise ContractError("state target text is missing")
        result[frame_id] = row
    return result


def load_state_examples(
    data_dir: str | Path,
    latent_dir: str | Path,
    *,
    splits: Sequence[str],
) -> list[StateExample]:
    selected = _validate_splits(splits)
    data_root = Path(data_dir)
    verify_data_receipt(data_root, load_config())
    store = _LatentStore(data_root, Path(latent_dir))
    examples: list[StateExample] = []
    for frame_id, row in _state_rows(data_root).items():
        split = str(row.get("split"))
        if split not in selected:
            continue
        root_ids = row.get("root_ids")
        if (
            not isinstance(root_ids, list)
            or not root_ids
            or any(not isinstance(item, str) or not item for item in root_ids)
        ):
            raise ContractError("state target lacks valid private source roots")
        examples.append(
            StateExample(
                frame_id=frame_id,
                root_ids=tuple(sorted(set(root_ids))),
                split=split,
                frame=store.load(frame_id),
                state_target=_validate_state_target(row["target"]),
                target_text=str(row["target_text"]),
            )
        )
    if not examples:
        raise ContractError("state dataset is empty")
    return sorted(examples, key=lambda item: (item.split, item.frame_id))


def _joined_rule_rows(
    data_root: Path, split: str
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    tasks = read_jsonl(data_root / "public" / f"{split}.jsonl")
    labels = read_jsonl(data_root / "private" / f"labels_{split}.jsonl")
    task_by_id: dict[str, dict[str, Any]] = {}
    label_by_id: dict[str, dict[str, Any]] = {}
    for row in tasks:
        if row.get("schema_version") != PUBLIC_SCHEMA:
            raise ContractError("public rule-task schema differs")
        sample_id = str(row.get("sample_id"))
        if sample_id in task_by_id:
            raise ContractError("duplicate public sample ID")
        task_by_id[sample_id] = row
    for row in labels:
        if row.get("schema_version") != PRIVATE_LABEL_SCHEMA:
            raise ContractError("private rule-label schema differs")
        sample_id = str(row.get("sample_id"))
        if sample_id in label_by_id:
            raise ContractError("duplicate private sample ID")
        label_by_id[sample_id] = row
    if set(task_by_id) != set(label_by_id):
        raise ContractError("public tasks and private labels do not join one-to-one")
    return [
        (task_by_id[sample_id], label_by_id[sample_id])
        for sample_id in sorted(task_by_id)
    ]


def _normal_rule_examples(
    data_root: Path,
    store: _LatentStore,
    states: Mapping[str, Mapping[str, Any]],
    split: str,
) -> list[RuleExample]:
    examples: list[RuleExample] = []
    for task, label in _joined_rule_rows(data_root, split):
        history = task.get("history")
        if not isinstance(history, Mapping):
            raise ContractError("public task lacks a history")
        frame_ids = history.get("frame_ids")
        actions = history.get("actions")
        if (
            not isinstance(frame_ids, list)
            or not isinstance(actions, list)
            or len(frame_ids) != len(actions) + 1
            or not 7 <= len(actions) <= 10
        ):
            raise ContractError("public history length contract differs")
        normalized_ids = tuple(str(item) for item in frame_ids)
        if label.get("frame_ids") != frame_ids:
            raise ContractError("public history and private label frame IDs differ")
        try:
            state_targets = tuple(
                _validate_state_target(states[frame_id]["target"])
                for frame_id in normalized_ids
            )
        except KeyError as exc:
            raise ContractError("history references a frame without a state target") from exc
        examples.append(
            RuleExample(
                sample_id=str(task["sample_id"]),
                root_id=str(label["root_id"]),
                split=split,
                stratum=str(label["stratum"]),
                gold_rule_id=str(label["gold_rule_id"]),
                frame_ids=normalized_ids,
                frames=tuple(store.load(frame_id) for frame_id in normalized_ids),
                actions=tuple(str(action) for action in actions),
                frame_state_targets=state_targets,
                target_text=str(label["target_text"]),
            )
        )
    return sorted(examples, key=lambda item: (item.root_id, item.gold_rule_id))


def _zero_like(frame: Any) -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - execution dependency
        raise RuntimeError("diagnostic controls require numpy") from exc
    return np.zeros_like(frame)


def _registered_short_witness(example: RuleExample) -> RuleExample:
    """Select the registered repeated-interaction witness, never a prefix."""

    start = next(
        (
            index
            for index in range(len(example.actions) - 1)
            if example.actions[index : index + 2] == ("INTERACT", "INTERACT")
        ),
        None,
    )
    if start is None:
        raise ContractError("history lacks the registered two-INTERACT witness")
    end = start + 3
    return replace(
        example,
        frame_ids=example.frame_ids[start:end],
        frames=example.frames[start:end],
        actions=example.actions[start : start + 2],
        frame_state_targets=example.frame_state_targets[start:end],
    )


def _cross_root_swap(examples: list[RuleExample]) -> list[RuleExample]:
    groups: dict[tuple[str, str], dict[str, dict[str, RuleExample]]] = {}
    for example in examples:
        by_root = groups.setdefault((example.split, example.stratum), {})
        by_rule = by_root.setdefault(example.root_id, {})
        if example.gold_rule_id in by_rule:
            raise ContractError("duplicate root/rule example")
        by_rule[example.gold_rule_id] = example

    donors: dict[tuple[str, str], RuleExample] = {}
    for key, by_root in groups.items():
        if len(by_root) < 2 or any(
            set(by_rule) != {"C0", "C1", "C2", "C3"}
            for by_rule in by_root.values()
        ):
            raise ContractError(
                "cross-root history swap needs at least two complete roots per stratum"
            )
        plan = balanced_cross_episode_donor_plan(
            by_root.keys(), ("C0", "C1", "C2", "C3")
        )
        for target_root, (donor_root, donor_rule) in plan.items():
            donors[(key[0], target_root)] = by_root[donor_root][donor_rule]

    result: list[RuleExample] = []
    for example in examples:
        donor = donors[(example.split, example.root_id)]
        if donor.root_id == example.root_id:
            raise ContractError("cross-root control selected the target root as donor")
        result.append(
            replace(
                example,
                frame_ids=donor.frame_ids,
                frames=donor.frames,
                actions=donor.actions,
                frame_state_targets=donor.frame_state_targets,
            )
        )
    return result


def _apply_control(examples: list[RuleExample], control: str) -> list[RuleExample]:
    if control == "full_history":
        return examples
    if control == "short_history":
        return [_registered_short_witness(example) for example in examples]
    if control == "history_masked":
        return [
            replace(
                example,
                frames=tuple(_zero_like(frame) for frame in example.frames),
            )
            for example in examples
        ]
    if control == "cross_root_history_swap":
        return _cross_root_swap(examples)
    if control == "action_order_shuffled":
        result = [
            replace(example, actions=tuple(reversed(example.actions)))
            for example in examples
        ]
        if any(item.actions == source.actions for item, source in zip(result, examples)):
            raise ContractError("registered action shuffle failed to alter a history")
        return result
    if control == "frame_order_shuffled":
        result = [
            replace(
                example,
                frame_ids=tuple(reversed(example.frame_ids)),
                frames=tuple(reversed(example.frames)),
                frame_state_targets=tuple(reversed(example.frame_state_targets)),
            )
            for example in examples
        ]
        if any(
            item.frame_ids == source.frame_ids
            for item, source in zip(result, examples, strict=True)
        ):
            raise ContractError("registered frame shuffle failed to alter a history")
        return result
    raise ContractError(
        f"unsupported rule-dataset control {control!r}; expected {SUPPORTED_CONTROLS}"
    )


def load_rule_examples(
    data_dir: str | Path,
    latent_dir: str | Path,
    *,
    splits: Sequence[str],
    control: str = "full_history",
) -> list[RuleExample]:
    selected = _validate_splits(splits)
    if control not in SUPPORTED_CONTROLS:
        raise ContractError(f"unsupported rule-dataset control: {control}")
    data_root = Path(data_dir)
    verify_data_receipt(data_root, load_config())
    store = _LatentStore(data_root, Path(latent_dir))
    states = _state_rows(data_root)
    examples: list[RuleExample] = []
    for split in selected:
        examples.extend(_normal_rule_examples(data_root, store, states, split))
    if not examples:
        raise ContractError("rule dataset is empty")
    controlled = _apply_control(examples, control)
    for example in controlled:
        example.prefix_sample().validate()
    return controlled
