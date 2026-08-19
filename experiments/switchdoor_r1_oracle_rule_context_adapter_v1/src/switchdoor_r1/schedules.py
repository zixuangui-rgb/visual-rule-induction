"""Registered paired run grid, root schedule and rule-code controls for R1."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .config import (
    ADAPTER_SEEDS,
    ARMS,
    CONTEXT_IDS,
    PREDICTOR_LINEAGES,
    PROTOCOL_ID,
    SHUFFLED_CODEBOOK_SEED,
)

LINEAGE_SEEDS = PREDICTOR_LINEAGES
TRAIN_ROOT_COUNT = 4096
ROOTS_PER_UPDATE = 32
NO_REPLACEMENT_PASSES = 16
OPTIMIZER_UPDATES = 2048

RULE_IDS = ("C0", "C1", "C2", "C3")
RULE_CODES = torch.tensor(
    (
        (1.0, 0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0, 1.0),
        (0.0, 1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0, 1.0),
    ),
    dtype=torch.float32,
)
BLIND_RULE_CODE = torch.tensor((0.5, -0.5, 0.5, -0.5), dtype=torch.float32)


class ScheduleContractError(ValueError):
    """The registered paired training schedule was violated."""


@dataclass(frozen=True, order=True)
class TrainingRunSpec:
    lineage_seed: int
    adapter_seed: int
    arm: str

    @property
    def run_id(self) -> str:
        return f"lineage_{self.lineage_seed}__adapter_{self.adapter_seed}__{self.arm}"


@dataclass(frozen=True)
class UpdateBatch:
    update_index: int
    pass_index: int
    batch_index_in_pass: int
    root_ids: tuple[str, ...]


@dataclass(frozen=True)
class RootSchedule:
    adapter_seed: int
    roots_per_update: int
    no_replacement_passes: int
    batches: tuple[UpdateBatch, ...]
    sha256: str


@dataclass(frozen=True)
class ShuffledRuleSchedule:
    seed: int
    root_to_shift: Mapping[str, int]
    root_to_stratum: Mapping[str, str]
    contingency: tuple[tuple[int, ...], ...]
    mutual_information_nats: float
    conditional_contingency: Mapping[str, tuple[tuple[int, ...], ...]]
    conditional_mutual_information_nats: Mapping[str, float]
    sha256: str

    def to_payload(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "seed": self.seed,
            "root_to_shift": dict(self.root_to_shift),
            "root_to_stratum": dict(self.root_to_stratum),
            "context_ids": list(CONTEXT_IDS),
            "global_contingency": [list(row) for row in self.contingency],
            "global_mutual_information_nats": self.mutual_information_nats,
            "conditional_contingency": {
                key: [list(row) for row in table]
                for key, table in self.conditional_contingency.items()
            },
            "conditional_mutual_information_nats": dict(self.conditional_mutual_information_nats),
        }


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _derived_seed(seed: int, namespace: str) -> int:
    payload = f"{int(seed)}\0{namespace}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def build_training_plan(
    *,
    lineage_seeds: Sequence[int] = LINEAGE_SEEDS,
    adapter_seeds: Sequence[int] = ADAPTER_SEEDS,
    arms: Sequence[str] = ARMS,
) -> tuple[TrainingRunSpec, ...]:
    if tuple(lineage_seeds) != LINEAGE_SEEDS:
        raise ScheduleContractError("R1 must use all three registered lineages")
    if tuple(adapter_seeds) != ADAPTER_SEEDS:
        raise ScheduleContractError("R1 must use all five registered adapter seeds")
    if tuple(arms) != ARMS:
        raise ScheduleContractError("R1 training arms differ")
    plan = tuple(
        TrainingRunSpec(lineage, adapter, arm)
        for lineage in lineage_seeds
        for adapter in adapter_seeds
        for arm in arms
    )
    if len(plan) != 45 or len(set(plan)) != 45:
        raise ScheduleContractError("R1 training plan must contain 45 unique runs")
    return plan


def build_root_schedule(
    root_ids: Sequence[str],
    *,
    adapter_seed: int,
) -> RootSchedule:
    canonical = tuple(sorted(str(root_id) for root_id in root_ids))
    if len(canonical) != TRAIN_ROOT_COUNT or len(set(canonical)) != TRAIN_ROOT_COUNT:
        raise ScheduleContractError(f"formal training requires {TRAIN_ROOT_COUNT} unique roots")
    if TRAIN_ROOT_COUNT % ROOTS_PER_UPDATE:
        raise ScheduleContractError("root count is not divisible by roots per update")
    batches: list[UpdateBatch] = []
    per_pass = TRAIN_ROOT_COUNT // ROOTS_PER_UPDATE
    for pass_index in range(NO_REPLACEMENT_PASSES):
        shuffled = list(canonical)
        random.Random(_derived_seed(adapter_seed, f"root-order-pass-{pass_index}")).shuffle(
            shuffled
        )
        if len(set(shuffled)) != TRAIN_ROOT_COUNT:
            raise ScheduleContractError("a no-replacement pass repeats roots")
        for batch_index in range(per_pass):
            start = batch_index * ROOTS_PER_UPDATE
            roots = tuple(shuffled[start : start + ROOTS_PER_UPDATE])
            batches.append(
                UpdateBatch(
                    update_index=len(batches),
                    pass_index=pass_index,
                    batch_index_in_pass=batch_index,
                    root_ids=roots,
                )
            )
    if len(batches) != OPTIMIZER_UPDATES:
        raise ScheduleContractError("optimizer update count differs")
    serializable = {
        "adapter_seed": int(adapter_seed),
        "roots_per_update": ROOTS_PER_UPDATE,
        "no_replacement_passes": NO_REPLACEMENT_PASSES,
        "batches": [asdict(row) for row in batches],
    }
    return RootSchedule(
        adapter_seed=int(adapter_seed),
        roots_per_update=ROOTS_PER_UPDATE,
        no_replacement_passes=NO_REPLACEMENT_PASSES,
        batches=tuple(batches),
        sha256=_canonical_sha256(serializable),
    )


def _mutual_information(contingency: Sequence[Sequence[int]]) -> float:
    total = float(sum(sum(row) for row in contingency))
    if total <= 0:
        raise ScheduleContractError("shuffled-rule contingency is empty")
    row_totals = [float(sum(row)) for row in contingency]
    column_totals = [
        float(sum(contingency[row][column] for row in range(4))) for column in range(4)
    ]
    result = 0.0
    for row in range(4):
        for column in range(4):
            count = float(contingency[row][column])
            if count:
                probability = count / total
                expected = (row_totals[row] / total) * (column_totals[column] / total)
                result += probability * math.log(probability / expected)
    return result


def build_shuffled_rule_schedule(
    root_ids: Sequence[str],
    *,
    root_to_stratum: Mapping[str, str],
    context_ids: Sequence[str] = CONTEXT_IDS,
    seed: int = SHUFFLED_CODEBOOK_SEED,
) -> ShuffledRuleSchedule:
    if seed != SHUFFLED_CODEBOOK_SEED:
        raise ScheduleContractError("shuffled-rule seed differs from the registered seed")
    canonical = tuple(sorted(str(root_id) for root_id in root_ids))
    if len(canonical) != TRAIN_ROOT_COUNT or len(set(canonical)) != TRAIN_ROOT_COUNT:
        raise ScheduleContractError(
            f"shuffled-rule schedule requires {TRAIN_ROOT_COUNT} unique roots"
        )
    normalized_strata = {str(root_id): str(stratum) for root_id, stratum in root_to_stratum.items()}
    if set(normalized_strata) != set(canonical):
        raise ScheduleContractError("root-to-stratum keys differ from training roots")
    grouped: dict[str, list[str]] = {}
    for root_id in canonical:
        grouped.setdefault(normalized_strata[root_id], []).append(root_id)
    if not grouped:
        raise ScheduleContractError("shuffled-rule stratum registry is empty")
    if tuple(context_ids) != CONTEXT_IDS:
        raise ScheduleContractError("shuffled-rule context registry differs")
    root_to_shift: dict[str, int] = {}
    for stratum, stratum_roots in sorted(grouped.items()):
        if len(stratum_roots) % 4:
            raise ScheduleContractError(
                f"shuffled-rule stratum {stratum!r} is not divisible by four"
            )
        shifts = [value for value in range(4) for _ in range(len(stratum_roots) // 4)]
        random.Random(_derived_seed(seed, f"shuffled-stratum-{stratum}")).shuffle(shifts)
        root_to_shift.update(zip(stratum_roots, shifts, strict=True))
    contingency = [[0 for _ in range(4)] for _ in range(4)]
    for shift in root_to_shift.values():
        for gold in range(4):
            contingency[gold][(gold + shift) % 4] += 1
    expected = len(canonical) // 4
    if any(value != expected for row in contingency for value in row):
        raise ScheduleContractError("shuffled-rule contingency is not exactly balanced")
    mutual_information = _mutual_information(contingency)
    if mutual_information != 0.0:
        raise ScheduleContractError(
            "shuffled-rule schedule has non-zero empirical mutual information"
        )
    by_stratum: dict[str, tuple[tuple[int, ...], ...]] = {}
    conditional_mi: dict[str, float] = {}
    for stratum, stratum_roots in sorted(grouped.items()):
        table = [[0 for _ in range(4)] for _ in range(4)]
        for root_id in stratum_roots:
            shift = root_to_shift[root_id]
            for gold in range(4):
                table[gold][(gold + shift) % 4] += 1
        expected_stratum = len(stratum_roots) // 4
        if any(value != expected_stratum for row in table for value in row):
            raise ScheduleContractError(
                f"shuffled-rule stratum {stratum!r} is not exactly balanced"
            )
        value = _mutual_information(table)
        if value != 0.0:
            raise ScheduleContractError(f"shuffled-rule stratum {stratum!r} has non-zero MI")
        by_stratum[stratum] = tuple(tuple(row) for row in table)
    conditional_contingency = {
        f"{stratum}\0{context_id}": table
        for stratum, table in sorted(by_stratum.items())
        for context_id in context_ids
    }
    conditional_mi = {key: 0.0 for key in conditional_contingency}
    provisional = ShuffledRuleSchedule(
        seed=int(seed),
        root_to_shift=root_to_shift,
        root_to_stratum=normalized_strata,
        contingency=tuple(tuple(row) for row in contingency),
        mutual_information_nats=mutual_information,
        conditional_contingency=conditional_contingency,
        conditional_mutual_information_nats=conditional_mi,
        sha256="",
    )
    return ShuffledRuleSchedule(
        **{
            **asdict(provisional),
            "sha256": _canonical_sha256(provisional.to_payload()),
        }
    )


def validate_shuffled_rule_schedule(
    schedule: ShuffledRuleSchedule,
    *,
    root_ids: Sequence[str],
    root_to_stratum: Mapping[str, str],
    context_ids: Sequence[str] = CONTEXT_IDS,
    expected_sha256: str | None = None,
) -> None:
    if schedule.seed != SHUFFLED_CODEBOOK_SEED:
        raise ScheduleContractError("shuffled-rule seed differs from the registered seed")
    canonical = tuple(sorted(str(root_id) for root_id in root_ids))
    normalized_strata = {str(root_id): str(stratum) for root_id, stratum in root_to_stratum.items()}
    if len(canonical) != TRAIN_ROOT_COUNT or len(set(canonical)) != TRAIN_ROOT_COUNT:
        raise ScheduleContractError("shuffled-rule validation root count differs")
    if set(schedule.root_to_shift) != set(canonical):
        raise ScheduleContractError("shuffled-rule artifact root keys differ")
    if dict(schedule.root_to_stratum) != normalized_strata:
        raise ScheduleContractError("shuffled-rule artifact strata differ")
    if tuple(context_ids) != CONTEXT_IDS:
        raise ScheduleContractError("shuffled-rule artifact contexts differ")
    if any(value not in (0, 1, 2, 3) for value in schedule.root_to_shift.values()):
        raise ScheduleContractError("shuffled-rule artifact shift is invalid")
    contingency = [[0 for _ in range(4)] for _ in range(4)]
    grouped: dict[str, list[str]] = {}
    for root_id in canonical:
        grouped.setdefault(normalized_strata[root_id], []).append(root_id)
        shift = int(schedule.root_to_shift[root_id])
        for gold in range(4):
            contingency[gold][(gold + shift) % 4] += 1
    observed_global = tuple(tuple(row) for row in contingency)
    if observed_global != schedule.contingency or _mutual_information(contingency) != 0.0:
        raise ScheduleContractError("shuffled-rule global audit differs")
    expected_conditional: dict[str, tuple[tuple[int, ...], ...]] = {}
    for stratum, stratum_roots in sorted(grouped.items()):
        table = [[0 for _ in range(4)] for _ in range(4)]
        for root_id in stratum_roots:
            shift = int(schedule.root_to_shift[root_id])
            for gold in range(4):
                table[gold][(gold + shift) % 4] += 1
        if _mutual_information(table) != 0.0:
            raise ScheduleContractError(f"shuffled-rule artifact has non-zero MI in {stratum!r}")
        frozen = tuple(tuple(row) for row in table)
        for context_id in context_ids:
            expected_conditional[f"{stratum}\0{context_id}"] = frozen
    if dict(schedule.conditional_contingency) != expected_conditional:
        raise ScheduleContractError("shuffled-rule conditional tables differ")
    if set(schedule.conditional_mutual_information_nats) != set(expected_conditional):
        raise ScheduleContractError("shuffled-rule conditional MI keys differ")
    if any(value != 0.0 for value in schedule.conditional_mutual_information_nats.values()):
        raise ScheduleContractError("shuffled-rule conditional MI is non-zero")
    observed_sha = _canonical_sha256(schedule.to_payload())
    if schedule.sha256 != observed_sha:
        raise ScheduleContractError("shuffled-rule schedule hash differs")
    if expected_sha256 is not None and schedule.sha256 != expected_sha256:
        raise ScheduleContractError("shuffled-rule expected hash differs")


def save_shuffled_rule_schedule(
    schedule: ShuffledRuleSchedule,
    path: str | Path,
) -> tuple[Path, str]:
    validate_shuffled_rule_schedule(
        schedule,
        root_ids=tuple(schedule.root_to_shift),
        root_to_stratum=schedule.root_to_stratum,
    )
    payload = {**schedule.to_payload(), "schedule_sha256": schedule.sha256}
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise ScheduleContractError(f"shuffled-rule artifact already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    if temporary.exists():
        raise ScheduleContractError(f"shuffled-rule temporary path exists: {temporary}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return target, hashlib.sha256(target.read_bytes()).hexdigest()


def load_shuffled_rule_schedule(
    path: str | Path,
    *,
    expected_file_sha256: str | None = None,
) -> ShuffledRuleSchedule:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ScheduleContractError("shuffled-rule artifact is missing")
    file_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if expected_file_sha256 is not None and file_sha != expected_file_sha256:
        raise ScheduleContractError("shuffled-rule artifact file identity differs")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScheduleContractError("shuffled-rule artifact is invalid JSON") from exc
    required = {
        "schema_version",
        "protocol_id",
        "seed",
        "root_to_shift",
        "root_to_stratum",
        "context_ids",
        "global_contingency",
        "global_mutual_information_nats",
        "conditional_contingency",
        "conditional_mutual_information_nats",
        "schedule_sha256",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise ScheduleContractError("shuffled-rule artifact fields differ")
    if payload["schema_version"] != 1 or payload["protocol_id"] != PROTOCOL_ID:
        raise ScheduleContractError("shuffled-rule artifact protocol differs")
    if tuple(payload["context_ids"]) != CONTEXT_IDS:
        raise ScheduleContractError("shuffled-rule artifact contexts differ")
    schedule = ShuffledRuleSchedule(
        seed=int(payload["seed"]),
        root_to_shift={str(key): int(value) for key, value in payload["root_to_shift"].items()},
        root_to_stratum={str(key): str(value) for key, value in payload["root_to_stratum"].items()},
        contingency=tuple(
            tuple(int(value) for value in row) for row in payload["global_contingency"]
        ),
        mutual_information_nats=float(payload["global_mutual_information_nats"]),
        conditional_contingency={
            str(key): tuple(tuple(int(value) for value in row) for row in table)
            for key, table in payload["conditional_contingency"].items()
        },
        conditional_mutual_information_nats={
            str(key): float(value)
            for key, value in payload["conditional_mutual_information_nats"].items()
        },
        sha256=str(payload["schedule_sha256"]),
    )
    validate_shuffled_rule_schedule(
        schedule,
        root_ids=tuple(schedule.root_to_shift),
        root_to_stratum=schedule.root_to_stratum,
    )
    return schedule


def input_rule_indices_for_arm(
    gold_rule_index: torch.Tensor,
    row_root_ids: Sequence[str],
    *,
    arm: str,
    shuffled: ShuffledRuleSchedule | None = None,
) -> torch.Tensor:
    if gold_rule_index.ndim != 1 or len(row_root_ids) != gold_rule_index.shape[0]:
        raise ScheduleContractError("gold rules/root IDs must describe the same rows")
    if gold_rule_index.dtype == torch.bool or gold_rule_index.is_floating_point():
        raise ScheduleContractError("gold rule index must use an integer dtype")
    if bool(((gold_rule_index < 0) | (gold_rule_index >= 4)).any()):
        raise ScheduleContractError("gold rule index is outside C0-C3")
    if arm == "correct":
        return gold_rule_index.long().clone()
    if arm == "rule_blind_capacity":
        raise ScheduleContractError(
            "blind control has no semantic rule index; request its code directly"
        )
    if arm != "shuffled_rule_train":
        raise ScheduleContractError(f"unknown R1 training arm: {arm}")
    if shuffled is None:
        raise ScheduleContractError("shuffled arm lacks its frozen code schedule")
    shifts: list[int] = []
    for root_id in row_root_ids:
        if str(root_id) not in shuffled.root_to_shift:
            raise ScheduleContractError(f"unregistered shuffled root: {root_id}")
        shifts.append(int(shuffled.root_to_shift[str(root_id)]))
    shift_tensor = torch.as_tensor(
        shifts,
        dtype=torch.long,
        device=gold_rule_index.device,
    )
    return (gold_rule_index.long() + shift_tensor) % 4


def rule_codes_for_arm(
    gold_rule_index: torch.Tensor,
    row_root_ids: Sequence[str],
    *,
    arm: str,
    shuffled: ShuffledRuleSchedule | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if arm == "rule_blind_capacity":
        return BLIND_RULE_CODE.to(
            device=gold_rule_index.device,
            dtype=dtype,
        ).expand(gold_rule_index.shape[0], -1)
    input_indices = input_rule_indices_for_arm(
        gold_rule_index,
        row_root_ids,
        arm=arm,
        shuffled=shuffled,
    )
    table = RULE_CODES.to(device=input_indices.device, dtype=dtype)
    return table.index_select(0, input_indices)


def schedule_root_counts(schedule: RootSchedule) -> dict[str, int]:
    counts: dict[str, int] = {}
    for batch in schedule.batches:
        if len(batch.root_ids) != schedule.roots_per_update:
            raise ScheduleContractError("schedule batch root count differs")
        for root_id in batch.root_ids:
            counts[root_id] = counts.get(root_id, 0) + 1
    if set(counts.values()) != {schedule.no_replacement_passes}:
        raise ScheduleContractError("schedule does not use every root exactly once per pass")
    return counts
