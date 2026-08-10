"""Private data joins for J6.2 training and frozen evaluation.

Public rule rows expose only opaque frame identities and actions.  This module
joins frozen latents and private labels in memory; root IDs and state targets are
carried only as scheduling/scoring metadata and never serialized into prompts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    balanced_cross_episode_donor_plan,
    canonical_json,
    package_root,
    sha256_file,
)
from .config import (
    RULE_IDS,
    SPLITS,
    STATE_TARGET_FIELDS,
    STATE_TARGET_VALUES,
    load_config,
)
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
    "history_masked",
    "cross_root_history_swap",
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
        raise ContractError("splits must be non-empty and unique")
    if any(split not in SPLITS for split in result):
        raise ContractError(f"unsupported split selection: {result}")
    return result


def _validate_state_target(target: Any) -> dict[str, str]:
    if not isinstance(target, Mapping) or set(target) != set(STATE_TARGET_FIELDS):
        raise ContractError("state target must contain exactly the three task fields")
    result: dict[str, str] = {}
    for field in STATE_TARGET_FIELDS:
        value = target[field]
        if not isinstance(value, str) or value not in STATE_TARGET_VALUES[field]:
            raise ContractError(f"state target has an invalid {field} value")
        result[field] = value
    return result


@dataclass(frozen=True, slots=True)
class StateExample:
    """One unique root/frame observation used only by optional Stage A."""

    sample_id: str
    frame_id: str
    root_id: str
    split: str
    observation_roles: tuple[str, ...]
    frame: Any
    state_target: Mapping[str, str]
    target_text: str

    def prefix_sample(self) -> PrefixSample:
        return PrefixSample(
            sample_id=self.sample_id,
            system_prompt=_prompt_text("state_alignment.txt"),
            user_content=state_user_content(),
            frames=(self.frame,),
            actions=(),
            private_root_id=self.root_id,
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
    target_text: str

    def prefix_sample(self) -> PrefixSample:
        return PrefixSample(
            sample_id=self.sample_id,
            system_prompt=_prompt_text("rule_inference.txt"),
            user_content=rule_user_content(self.actions, len(self.frames)),
            frames=self.frames,
            actions=self.actions,
            private_root_id=self.root_id,
            private_rule_id=self.gold_rule_id,
            target_text=self.target_text,
        )


class _LatentStore:
    def __init__(
        self,
        data_dir: Path,
        latent_dir: Path,
        config: Mapping[str, Any],
    ) -> None:
        self.latent_dir = latent_dir
        self.index = load_feature_registry(data_dir, latent_dir, config)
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
    expected_roles = {"history", "stage_a_neutral"}
    for row in rows:
        if row.get("schema_version") != STATE_SCHEMA:
            raise ContractError("state-target schema differs")
        frame_id = row.get("frame_id")
        split = row.get("split")
        root_ids = row.get("root_ids")
        roles_by_root = row.get("roles_by_root")
        target = _validate_state_target(row.get("target"))
        if (
            not isinstance(frame_id, str)
            or not frame_id
            or frame_id in result
            or split not in SPLITS
            or not isinstance(root_ids, list)
            or not root_ids
            or len(set(root_ids)) != len(root_ids)
            or any(not isinstance(root_id, str) or not root_id for root_id in root_ids)
            or not isinstance(roles_by_root, Mapping)
            or set(roles_by_root) != set(root_ids)
        ):
            raise ContractError("state-target identity/provenance is invalid")
        for roles in roles_by_root.values():
            if (
                not isinstance(roles, list)
                or not roles
                or len(set(roles)) != len(roles)
                or any(role not in expected_roles for role in roles)
            ):
                raise ContractError("state-target observation role is invalid")
        target_text = row.get("target_text")
        if target_text != canonical_json(target):
            raise ContractError("state target text is not canonical")
        result[frame_id] = dict(row)
    return result


def load_state_examples(
    data_dir: str | Path,
    latent_dir: str | Path,
    *,
    splits: Sequence[str],
    config: Mapping[str, Any] | None = None,
) -> list[StateExample]:
    """Expand state rows to unique root/frame observations.

    A content-addressed frame may be referenced by several roots.  Stage A uses
    root/frame as its sampling unit so each root can be balanced without treating
    a shared PNG as an independent observation multiple times accidentally.
    """

    selected = _validate_splits(splits)
    if any(split == "confirmation" for split in selected):
        raise ContractError("confirmation state targets must never enter Stage A")
    data_root = Path(data_dir)
    cfg = load_config() if config is None else config
    verify_data_receipt(data_root, cfg)
    store = _LatentStore(data_root, Path(latent_dir), cfg)
    examples: list[StateExample] = []
    for frame_id, row in _state_rows(data_root).items():
        split = str(row["split"])
        if split not in selected:
            continue
        target = _validate_state_target(row["target"])
        for root_id in sorted(row["root_ids"]):
            roles = tuple(sorted(row["roles_by_root"][root_id]))
            examples.append(
                StateExample(
                    sample_id=f"{root_id}:{frame_id}",
                    frame_id=frame_id,
                    root_id=root_id,
                    split=split,
                    observation_roles=roles,
                    frame=store.load(frame_id),
                    state_target=target,
                    target_text=canonical_json(target),
                )
            )
    if not examples:
        raise ContractError("state prealignment dataset is empty")
    keys = [(item.root_id, item.frame_id) for item in examples]
    if len(keys) != len(set(keys)):
        raise ContractError("state prealignment contains duplicate root/frame units")
    return sorted(examples, key=lambda item: (item.root_id, item.frame_id))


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
        rule_id = str(label.get("gold_rule_id"))
        if rule_id not in RULE_IDS:
            raise ContractError("private label has an invalid rule ID")
        examples.append(
            RuleExample(
                sample_id=str(task["sample_id"]),
                root_id=str(label["root_id"]),
                split=split,
                stratum=str(label["stratum"]),
                gold_rule_id=rule_id,
                frame_ids=normalized_ids,
                frames=tuple(store.load(frame_id) for frame_id in normalized_ids),
                actions=tuple(str(action) for action in actions),
                target_text=str(label["target_text"]),
            )
        )
    result = sorted(examples, key=lambda item: (item.root_id, RULE_IDS.index(item.gold_rule_id)))
    by_root: dict[str, set[str]] = {}
    for item in result:
        rules = by_root.setdefault(item.root_id, set())
        if item.gold_rule_id in rules:
            raise ContractError("duplicate rule inside one root quartet")
        rules.add(item.gold_rule_id)
    if any(rules != set(RULE_IDS) for rules in by_root.values()):
        raise ContractError("rule dataset contains an incomplete root quartet")
    return result


def _zero_like(frame: Any) -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - execution dependency
        raise RuntimeError("diagnostic controls require numpy") from exc
    return np.zeros_like(frame)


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
            set(by_rule) != set(RULE_IDS) for by_rule in by_root.values()
        ):
            raise ContractError(
                "cross-root history swap needs at least two complete roots per stratum"
            )
        plan = balanced_cross_episode_donor_plan(by_root.keys(), RULE_IDS)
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
            )
        )
    return result


def _apply_control(examples: list[RuleExample], control: str) -> list[RuleExample]:
    if control == "full_history":
        return examples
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
    raise ContractError(
        f"unsupported rule-dataset control {control!r}; expected {SUPPORTED_CONTROLS}"
    )


def load_rule_examples(
    data_dir: str | Path,
    latent_dir: str | Path,
    *,
    splits: Sequence[str],
    control: str = "full_history",
    config: Mapping[str, Any] | None = None,
) -> list[RuleExample]:
    selected = _validate_splits(splits)
    if control not in SUPPORTED_CONTROLS:
        raise ContractError(f"unsupported rule-dataset control: {control}")
    data_root = Path(data_dir)
    cfg = load_config() if config is None else config
    verify_data_receipt(data_root, cfg)
    store = _LatentStore(data_root, Path(latent_dir), cfg)
    examples: list[RuleExample] = []
    for split in selected:
        examples.extend(_normal_rule_examples(data_root, store, split))
    if not examples:
        raise ContractError("rule dataset is empty")
    controlled = _apply_control(examples, control)
    for example in controlled:
        example.prefix_sample().validate()
    return controlled
