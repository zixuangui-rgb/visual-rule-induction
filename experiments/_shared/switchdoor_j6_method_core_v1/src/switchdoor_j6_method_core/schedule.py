from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .adapters import RuleExample
from .alignment import BroadAlignmentRecord
from .errors import ContractError
from .io import sha256_json


@dataclass(frozen=True, slots=True)
class FrozenSchedule:
    epochs: tuple[tuple[str, ...], ...]
    identity: str


def remap_schedule(
    schedule: FrozenSchedule, key_mapping: Mapping[str, str]
) -> FrozenSchedule:
    source_keys = {key for epoch in schedule.epochs for key in epoch}
    if source_keys != set(key_mapping):
        raise ContractError(
            "schedule remapping does not cover every and only source key"
        )
    epochs = tuple(
        tuple(key_mapping[key] for key in epoch) for epoch in schedule.epochs
    )
    return FrozenSchedule(
        epochs=epochs,
        identity=sha256_json([list(epoch) for epoch in epochs]),
    )


def _blocked_schedule(
    keys_by_root: Mapping[str, Sequence[str]], *, epochs: int, seed: int
) -> FrozenSchedule:
    if epochs <= 0 or not keys_by_root:
        raise ContractError("schedule needs roots and positive epochs")
    result: list[tuple[str, ...]] = []
    for epoch in range(epochs):
        roots = sorted(keys_by_root)
        random.Random(seed + epoch).shuffle(roots)
        order: list[str] = []
        for root in roots:
            values = tuple(keys_by_root[root])
            if not values or len(set(values)) != len(values):
                raise ContractError("schedule root block is empty or duplicated")
            order.extend(values)
        result.append(tuple(order))
    payload = [list(epoch) for epoch in result]
    return FrozenSchedule(epochs=tuple(result), identity=sha256_json(payload))


def build_alignment_schedule(
    records: Sequence[BroadAlignmentRecord], *, epochs: int, seed: int
) -> FrozenSchedule:
    by_root: dict[str, list[str]] = defaultdict(list)
    for record in records:
        by_root[record.root_id].append(record.record_id)
    if any(len(values) != 36 for values in by_root.values()):
        raise ContractError("alignment schedule needs 36 records per root")
    for values in by_root.values():
        values.sort()
    return _blocked_schedule(by_root, epochs=epochs, seed=seed)


def build_rule_schedule(
    examples: Sequence[RuleExample], *, epochs: int, seed: int
) -> FrozenSchedule:
    by_root: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for example in examples:
        by_root[example.root_id].append((example.gold_rule_id, example.sample_id))
    if any(len(values) != 4 for values in by_root.values()):
        raise ContractError("rule schedule needs one complete quartet per root")
    keyed = {
        root: [sample for _, sample in sorted(values)]
        for root, values in by_root.items()
    }
    return _blocked_schedule(keyed, epochs=epochs, seed=seed)
