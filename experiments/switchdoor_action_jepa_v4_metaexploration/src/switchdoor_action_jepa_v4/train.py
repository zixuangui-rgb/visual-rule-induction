from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import nn
from torch.nn import functional as F

from .config import ContractError, scientific_config_sha256
from .models import (
    ACTION_COUNT,
    BELIEF_COUNT,
    EVENT_ACTION_COUNT,
    EVENT_TYPES,
    INTENT_COUNT,
    NO_ACTION,
    V4_CHECKPOINT_SCHEMA,
    FrozenSourceGuard,
    MetaExplorer,
    MetaExplorerOutput,
    metaexplorer_identity,
    parameter_count,
    state_dict_sha256,
)

IGNORE_EVENT_INDEX = -100
STAGE_EVENT_BELIEF = "event_belief_pretraining"
STAGE_TEACHER_IMITATION = "teacher_imitation"
STAGE_DAGGER = "dagger"
TRAINING_STAGES = (STAGE_EVENT_BELIEF, STAGE_TEACHER_IMITATION, STAGE_DAGGER)
PREDICTED_SUCCESSOR_MODE = "predicted"
EXECUTED_REAL_EVENT_SOURCE = "executed real observations only"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _finite_model(module: nn.Module) -> None:
    state_dict_sha256(module.state_dict())


def _scalar_int(value: Any, *, name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ContractError(f"{name} must be scalar")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{name} must be an integer")
    return int(value)


def _sha256_text(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _canonical_mapping_sha256(value: Mapping[str, Any]) -> str:
    try:
        payload = json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractError("identity mapping is not finite canonical JSON") from error
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_runtime_value(digest: Any, value: Any) -> None:
    """Hash nested optimizer state without serializing environment-specific paths."""

    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"tensor\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(b"\0")
        byte_view = (
            tensor.reshape(1).view(torch.uint8) if tensor.ndim == 0 else tensor.view(torch.uint8)
        )
        digest.update(byte_view.numpy().tobytes())
    elif isinstance(value, Mapping):
        digest.update(b"mapping\0")
        for key in sorted(value, key=repr):
            _hash_runtime_value(digest, key)
            _hash_runtime_value(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(b"sequence\0")
        digest.update(str(len(value)).encode("ascii"))
        for item in value:
            _hash_runtime_value(digest, item)
    elif isinstance(value, bool):
        digest.update(b"bool\0" + (b"1" if value else b"0"))
    elif isinstance(value, int):
        digest.update(b"int\0" + str(value).encode("ascii"))
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError("optimizer state contains a non-finite scalar")
        digest.update(b"float\0" + value.hex().encode("ascii"))
    elif isinstance(value, str):
        digest.update(b"str\0" + value.encode("utf-8"))
    elif value is None:
        digest.update(b"none\0")
    else:
        raise ContractError(f"unsupported optimizer-state value: {type(value).__name__}")
    digest.update(b"\xff")


def _optimizer_state_sha256(optimizer: torch.optim.Optimizer) -> str:
    digest = hashlib.sha256()
    _hash_runtime_value(digest, optimizer.state_dict())
    return digest.hexdigest()


def _optimizer_step(value: Any, *, name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ContractError(f"{name} must be scalar")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name} must be a numeric integer")
    numeric = float(value)
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric < 0:
        raise ContractError(f"{name} must be a non-negative integer")
    return int(numeric)


def _optimizer_runtime_receipt(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    *,
    expected_update: int,
    training_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed if the one continuous AdamW state or constant LR drifted."""

    expected_parameters = list(model.parameters())
    optimized_parameters = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
    ]
    if (
        len(optimized_parameters) != len(expected_parameters)
        or len({id(parameter) for parameter in optimized_parameters}) != len(expected_parameters)
        or {id(parameter) for parameter in optimized_parameters}
        != {id(parameter) for parameter in expected_parameters}
    ):
        raise ContractError("optimizer parameter set differs from the complete MetaExplorer")
    learning_rate = float(training_config["learning_rate"])
    weight_decay = float(training_config["weight_decay"])
    if any(
        not math.isclose(float(group["lr"]), learning_rate, rel_tol=0.0, abs_tol=0.0)
        or not math.isclose(float(group["weight_decay"]), weight_decay, rel_tol=0.0, abs_tol=0.0)
        for group in optimizer.param_groups
    ):
        raise ContractError("AdamW learning rate or weight decay changed during training")
    initialized = []
    steps = []
    for parameter in expected_parameters:
        state = optimizer.state.get(parameter)
        if state:
            if not isinstance(state, Mapping) or "step" not in state:
                raise ContractError("AdamW parameter state lacks its update step")
            initialized.append(parameter)
            steps.append(_optimizer_step(state["step"], name="AdamW state step"))
    if expected_update == 0:
        if optimizer.state or initialized:
            raise ContractError("fresh AdamW optimizer unexpectedly contains moment state")
    elif len(initialized) != len(expected_parameters) or any(
        step != expected_update for step in steps
    ):
        raise ContractError("AdamW moment state was reset, skipped or advanced out of sequence")
    return {
        "state_sha256": _optimizer_state_sha256(optimizer),
        "trainable_scalar_count": sum(parameter.numel() for parameter in expected_parameters),
        "parameter_tensor_count": len(expected_parameters),
        "initialized_parameter_tensor_count": len(initialized),
        "step_min": min(steps) if steps else None,
        "step_max": max(steps) if steps else None,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
    }


def _sample_tensor(
    sample: Mapping[str, Any],
    key: str,
    *,
    aliases: Sequence[str] = (),
) -> torch.Tensor:
    value = sample.get(key)
    if value is None:
        for alias in aliases:
            value = sample.get(alias)
            if value is not None:
                break
    if not isinstance(value, torch.Tensor):
        raise ContractError(f"training sample lacks tensor field {key}")
    return value


def _dataset_sampling_metadata(dataset: Any) -> dict[str, list[Any]]:
    supplied = getattr(dataset, "sampling_metadata", None)
    supplied = supplied() if callable(supplied) else supplied
    if not isinstance(supplied, Mapping):
        raise ContractError(
            "training datasets must expose lazy sampling_metadata; the sampler must not "
            "materialize images or latents to discover roots"
        )
    required = ("group_ids", "root_ids", "strata", "target_indices", "target_weights")
    result: dict[str, list[Any]] = {}
    for key in required:
        values = supplied.get(key)
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ContractError(f"sampling_metadata.{key} must be a sequence")
        result[key] = values if isinstance(values, list) else list(values)
        if len(result[key]) != len(dataset):
            raise ContractError(f"sampling_metadata.{key} does not cover the dataset")
    for key in (
        "level_indices",
        "trajectory_sources",
        "joint_level_successes",
        "aggregate_round_indices",
    ):
        values = supplied.get(key)
        if values is None:
            continue
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ContractError(f"sampling_metadata.{key} must be a sequence")
        result[key] = values if isinstance(values, list) else list(values)
        if len(result[key]) != len(dataset):
            raise ContractError(f"sampling_metadata.{key} does not cover the dataset")
    return result


def _validate_static_grid(
    dataset: Any,
    *,
    stage: str,
    stage_config: Mapping[str, Any],
    expected_roots: int,
    levels_per_root: int,
) -> dict[str, Any]:
    """Prove the complete registered source x root x level x twin grid."""

    metadata = _dataset_sampling_metadata(dataset)
    if "level_indices" not in metadata or "trajectory_sources" not in metadata:
        raise ContractError(
            f"{stage} sampling_metadata must expose level_indices and trajectory_sources"
        )
    registered_sources = stage_config.get("trajectory_sources")
    if (
        not isinstance(registered_sources, Sequence)
        or isinstance(registered_sources, (str, bytes))
        or not registered_sources
        or any(not isinstance(source, str) or not source for source in registered_sources)
        or len(set(registered_sources)) != len(registered_sources)
    ):
        raise ContractError(f"{stage} lacks a unique registered trajectory-source grid")
    sources = tuple(registered_sources)
    roots = set(metadata["root_ids"])
    if len(roots) != expected_roots:
        raise ContractError(f"{stage} must cover all {expected_roots} registered train roots")
    groups: defaultdict[Hashable, list[tuple[Hashable, str, int, int]]] = defaultdict(list)
    for group, root, source, level, target in zip(
        metadata["group_ids"],
        metadata["root_ids"],
        metadata["trajectory_sources"],
        metadata["level_indices"],
        metadata["target_indices"],
        strict=True,
    ):
        if not isinstance(group, Hashable) or not isinstance(root, Hashable):
            raise ContractError(f"{stage} group/root identities must be hashable")
        if source not in sources:
            raise ContractError(f"{stage} contains an unregistered trajectory source")
        level_index = _scalar_int(level, name=f"{stage} level_index")
        if level_index not in range(1, levels_per_root + 1):
            raise ContractError(f"{stage} level_index lies outside the five-level task")
        target_index = _scalar_int(target, name=f"{stage} target_index")
        if target_index not in (0, 1):
            raise ContractError(f"{stage} target_index must be green=0 or blue=1")
        groups[group].append((root, str(source), level_index, target_index))
    expected_groups = expected_roots * len(sources) * levels_per_root
    if len(dataset) != expected_groups * 2 or len(groups) != expected_groups:
        raise ContractError(f"{stage} does not contain the complete registered static grid")
    observed_cells: set[tuple[Hashable, str, int]] = set()
    for rows in groups.values():
        cells = {(root, source, level) for root, source, level, _target in rows}
        targets = {target for _root, _source, _level, target in rows}
        if len(rows) != 2 or len(cells) != 1 or targets != {0, 1}:
            raise ContractError(f"every {stage} root/source/level group needs exactly both twins")
        cell = next(iter(cells))
        if cell in observed_cells:
            raise ContractError(f"{stage} contains duplicate groups for one root/source/level")
        observed_cells.add(cell)
    expected_cells = {
        (root, source, level)
        for root in roots
        for source in sources
        for level in range(1, levels_per_root + 1)
    }
    if observed_cells != expected_cells:
        raise ContractError(f"{stage} omits a registered root/source/level cell")
    return {
        "base_roots": len(roots),
        "trajectory_sources": list(sources),
        "levels_per_root": levels_per_root,
        "root_source_level_groups": len(groups),
        "target_twins_per_group": 2,
        "dataset_rows": len(dataset),
        "complete_registered_grid": True,
    }


class BalancedRootBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Draw distinct base roots with complete twins, balanced over strata.

    One root-level/source group is sampled conditionally for each selected base
    root.  Thus a ``root_batch_size`` of 64 means 64 statistical units and 128
    target-twin rows, never 64 possibly repeated level rows.  Complete root
    passes give every base root one exposure before the next pass; within each
    root, its available source/level groups follow shuffled no-replacement
    cycles.  DAgger uses the same schedule over only genuinely reached groups.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        root_batch_size: int,
        updates: int,
        seed: int,
    ) -> None:
        if root_batch_size < 1 or updates < 1:
            raise ContractError("root_batch_size and updates must be positive")
        metadata = _dataset_sampling_metadata(dataset)
        grouped: dict[Hashable, list[int]] = defaultdict(list)
        roots: dict[Hashable, Hashable] = {}
        strata: dict[Hashable, Hashable] = {}
        targets: dict[Hashable, set[int]] = defaultdict(set)
        weights: dict[Hashable, dict[int, float]] = defaultdict(dict)
        for index, (group, root, stratum, target, target_weight) in enumerate(
            zip(
                metadata["group_ids"],
                metadata["root_ids"],
                metadata["strata"],
                metadata["target_indices"],
                metadata["target_weights"],
                strict=True,
            )
        ):
            if not isinstance(group, Hashable) or not isinstance(root, Hashable):
                raise ContractError("sampling group/root identities must be hashable")
            target_index = _scalar_int(target, name="sampling target_index")
            if target_index not in (0, 1):
                raise ContractError("sampling target_index must be green=0 or blue=1")
            if group in roots and (roots[group] != root or strata[group] != stratum):
                raise ContractError("one sampling group maps to multiple roots or strata")
            grouped[group].append(index)
            roots[group] = root
            strata[group] = stratum
            targets[group].add(target_index)
            weight = float(target_weight)
            if not math.isfinite(weight) or not any(
                math.isclose(weight, registered, abs_tol=1e-8) for registered in (0.25, 0.5, 0.75)
            ):
                raise ContractError("context-prior target weights must be 0.25, 0.5 or 0.75")
            weights[group][target_index] = weight
        if not grouped:
            raise ContractError("balanced sampler received an empty dataset")
        if any(len(indices) != 2 or targets[group] != {0, 1} for group, indices in grouped.items()):
            raise ContractError("every sampling group must contain exactly its two target twins")
        if any(
            set(weights[group]) != {0, 1}
            or not math.isclose(sum(weights[group].values()), 1.0, abs_tol=1e-8)
            for group in grouped
        ):
            raise ContractError("each target-twin pair must carry complementary context weights")
        group_optional: dict[str, dict[Hashable, Any]] = {}
        for key in (
            "level_indices",
            "trajectory_sources",
            "joint_level_successes",
            "aggregate_round_indices",
        ):
            if key not in metadata:
                continue
            values: dict[Hashable, Any] = {}
            for group, value in zip(metadata["group_ids"], metadata[key], strict=True):
                if group in values and values[group] != value:
                    raise ContractError(f"one sampling group has multiple {key}")
                values[group] = value
            group_optional[key] = values
        root_groups: defaultdict[Hashable, list[Hashable]] = defaultdict(list)
        for group, root in roots.items():
            root_groups[root].append(group)
        if len(root_groups) % root_batch_size:
            raise ContractError(
                "registered root count must divide into complete distinct-root batches"
            )
        batches_per_root_pass = len(root_groups) // root_batch_size
        if updates % batches_per_root_pass:
            raise ContractError("optimizer updates must contain complete registered root passes")
        self.grouped = dict(grouped)
        self.roots = roots
        self.strata = strata
        self.weights = weights
        self.group_optional = group_optional
        self.root_groups = {root: list(groups) for root, groups in root_groups.items()}
        self.batches_per_root_pass = batches_per_root_pass
        self.root_passes = updates // batches_per_root_pass
        self.root_batch_size = int(root_batch_size)
        self.updates = int(updates)
        self.seed = int(seed)
        self.last_receipt: dict[str, Any] | None = None

    def __len__(self) -> int:
        return self.updates

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed)
        root_order = sorted(self.root_groups, key=repr)
        schedules: dict[Hashable, list[Hashable]] = {}
        for root in root_order:
            schedule: list[Hashable] = []
            while len(schedule) < self.root_passes:
                cycle = list(self.root_groups[root])
                rng.shuffle(cycle)
                schedule.extend(cycle)
            schedules[root] = schedule[: self.root_passes]
        exposures: Counter[Hashable] = Counter()
        group_exposures: Counter[Hashable] = Counter()
        stratum_exposures: Counter[Hashable] = Counter()
        weighted_target_exposures = [0.0, 0.0]
        optional_exposures: dict[str, Counter[Any]] = {
            key: Counter() for key in self.group_optional
        }
        for root_pass in range(self.root_passes):
            buckets: defaultdict[Hashable, list[Hashable]] = defaultdict(list)
            for root in root_order:
                group = schedules[root][root_pass]
                buckets[self.strata[group]].append(group)
            strata = sorted(buckets, key=repr)
            for groups in buckets.values():
                rng.shuffle(groups)
            if strata:
                offset = root_pass % len(strata)
                strata = strata[offset:] + strata[:offset]
            interleaved: list[Hashable] = []
            while len(interleaved) < len(root_order):
                for stratum in strata:
                    if buckets[stratum]:
                        interleaved.append(buckets[stratum].pop())
            for start in range(0, len(interleaved), self.root_batch_size):
                selected_groups = interleaved[start : start + self.root_batch_size]
                selected_roots = {self.roots[group] for group in selected_groups}
                if (
                    len(selected_groups) != self.root_batch_size
                    or len(selected_roots) != self.root_batch_size
                ):
                    raise ContractError("root-pass sampler emitted a malformed root batch")
                batch: list[int] = []
                for group in selected_groups:
                    exposures[self.roots[group]] += 1
                    group_exposures[group] += 1
                    stratum_exposures[self.strata[group]] += 1
                    for target in (0, 1):
                        weighted_target_exposures[target] += self.weights[group][target]
                    for key, values in self.group_optional.items():
                        optional_exposures[key][values[group]] += 1
                    batch.extend(self.grouped[group])
                rng.shuffle(batch)
                yield batch
        self.last_receipt = {
            "sampling_seed": self.seed,
            "updates": self.updates,
            "root_batch_size": self.root_batch_size,
            "rows_per_batch": self.root_batch_size * 2,
            "distinct_base_roots_per_batch": self.root_batch_size,
            "batches_per_complete_root_pass": self.batches_per_root_pass,
            "complete_root_passes": self.root_passes,
            "one_level_or_source_group_per_selected_root": True,
            "target_twins_kept_together": True,
            "root_exposure_schedule": "each base root exactly once per complete root pass",
            "group_exposure_schedule": (
                "per-root shuffled without-replacement group cycles; reshuffle only after a cycle"
            ),
            "replacement_within_per_root_group_cycle": False,
            "unique_base_roots_exposed": len(exposures),
            "base_root_exposure_min": min(exposures.values()),
            "base_root_exposure_max": max(exposures.values()),
            "available_groups_per_root_min": min(map(len, self.root_groups.values())),
            "available_groups_per_root_max": max(map(len, self.root_groups.values())),
            "registered_groups": len(self.grouped),
            "unique_groups_exposed": len(group_exposures),
            "zero_exposure_groups": len(self.grouped) - len(group_exposures),
            "group_exposure_min_including_zero": (
                0 if len(group_exposures) < len(self.grouped) else min(group_exposures.values())
            ),
            "group_exposure_max": max(group_exposures.values()),
            "stratum_root_exposures": {
                repr(key): value for key, value in sorted(stratum_exposures.items(), key=repr)
            },
            "context_prior_weighted_target_exposures": {
                "green": weighted_target_exposures[0],
                "blue": weighted_target_exposures[1],
            },
            "target_weighting": "green=p_green(context), blue=1-p_green(context)",
        }
        for key, exposures_by_value in optional_exposures.items():
            self.last_receipt[f"{key}_group_exposures"] = {
                repr(value): count
                for value, count in sorted(
                    exposures_by_value.items(), key=lambda item: repr(item[0])
                )
            }


class MetaDatasetAggregate(torch.utils.data.Dataset):
    """Lazy cumulative DAgger aggregate; features remain in the source datasets."""

    def __init__(self, datasets: Sequence[Any]) -> None:
        if not datasets:
            raise ContractError("DAgger aggregate requires at least one round")
        self.datasets = list(datasets)
        self.round_metadata: list[dict[str, list[Any]]] = []
        self.offsets = [0]
        metadata = {
            key: []
            for key in (
                "group_ids",
                "root_ids",
                "strata",
                "target_indices",
                "target_weights",
                "level_indices",
                "joint_level_successes",
                "aggregate_round_indices",
            )
        }
        for round_index, dataset in enumerate(self.datasets, start=1):
            current = _dataset_sampling_metadata(dataset)
            self.round_metadata.append(current)
            metadata["group_ids"].extend((round_index, group) for group in current["group_ids"])
            for key in ("root_ids", "strata", "target_indices", "target_weights"):
                metadata[key].extend(current[key])
            if "level_indices" not in current:
                raise ContractError("every DAgger round must expose level_indices")
            metadata["level_indices"].extend(current["level_indices"])
            if "joint_level_successes" not in current:
                raise ContractError("every DAgger round must expose joint_level_successes")
            metadata["joint_level_successes"].extend(current["joint_level_successes"])
            metadata["aggregate_round_indices"].extend([round_index] * len(dataset))
            self.offsets.append(self.offsets[-1] + len(dataset))
        self._sampling_metadata = metadata

    def __len__(self) -> int:
        return self.offsets[-1]

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        round_index = next(
            value
            for value in range(len(self.datasets))
            if self.offsets[value] <= index < self.offsets[value + 1]
        )
        local = index - self.offsets[round_index]
        sample = self.datasets[round_index][local]
        if not isinstance(sample, Mapping):
            raise ContractError("DAgger datasets must return mappings")
        result = dict(sample)
        result["_sampling_group_id"] = (
            round_index + 1,
            self.round_metadata[round_index]["group_ids"][local],
        )
        return result

    def sampling_metadata(self) -> Mapping[str, Sequence[Any]]:
        return self._sampling_metadata


def collate_metaexplorer_batch(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate an empty MetaExplorer batch")
    feature_dim = int(_sample_tensor(samples[0], "real_event_features").shape[-1])
    candidate_dim = int(_sample_tensor(samples[0], "candidate_features").shape[-1])
    lengths = torch.tensor(
        [
            _scalar_int(
                sample.get("length", _sample_tensor(sample, "real_event_features").shape[0]),
                name="length",
            )
            for sample in samples
        ],
        dtype=torch.long,
    )
    maximum = int(lengths.max())
    batch = len(samples)
    real_features = torch.zeros(batch, maximum, feature_dim, dtype=torch.float32)
    actions = torch.zeros(batch, maximum, dtype=torch.long)
    statuses = torch.zeros(batch, maximum, dtype=torch.long)
    boundaries = torch.zeros(batch, maximum, dtype=torch.long)
    candidate_features = torch.zeros(
        batch,
        maximum,
        INTENT_COUNT,
        candidate_dim,
        dtype=torch.float32,
    )
    event_targets = torch.full(
        (batch, maximum),
        IGNORE_EVENT_INDEX,
        dtype=torch.long,
    )
    event_supervision_mask = torch.zeros(batch, maximum, dtype=torch.bool)
    belief_targets = torch.zeros(batch, maximum, BELIEF_COUNT, dtype=torch.float32)
    belief_targets[..., -1] = 1.0
    teacher_q = torch.zeros(batch, maximum, INTENT_COUNT, dtype=torch.float32)
    teacher_optimal = torch.ones(batch, maximum, INTENT_COUNT, dtype=torch.bool)
    decision_mask = torch.zeros(batch, maximum, dtype=torch.bool)
    pre_evidence_mask = torch.zeros(batch, maximum, dtype=torch.bool)
    roots: list[Hashable] = []
    groups: list[Hashable] = []
    targets: list[int] = []
    target_weights: list[float] = []
    context_priors: list[float] = []
    strata: list[Hashable] = []
    for row, sample in enumerate(samples):
        if sample.get("candidate_successor_mode") != PREDICTED_SUCCESSOR_MODE:
            raise ContractError(
                "training candidate_features must come only from frozen predicted successors"
            )
        if sample.get("real_event_source") != EXECUTED_REAL_EVENT_SOURCE:
            raise ContractError(
                "history real_event_features must come only from executed real observations"
            )
        length = int(lengths[row])
        features = _sample_tensor(sample, "real_event_features")
        action = _sample_tensor(sample, "primitive_actions", aliases=("actions",))
        status = _sample_tensor(sample, "statuses", aliases=("factual_statuses",))
        boundary = _sample_tensor(sample, "level_boundaries")
        candidates = _sample_tensor(sample, "candidate_features")
        event = _sample_tensor(sample, "event_targets")
        event_supervision = sample.get("event_supervision_mask")
        if event_supervision is None:
            event_supervision = action != NO_ACTION
        if not isinstance(event_supervision, torch.Tensor):
            raise ContractError("event_supervision_mask must be a tensor")
        belief = _sample_tensor(sample, "belief_targets")
        q_value = sample.get("teacher_q")
        optimal = sample.get("teacher_optimal_mask")
        if q_value is None:
            q_value = torch.zeros(length, INTENT_COUNT, dtype=torch.float32)
        if optimal is None:
            optimal = torch.ones(length, INTENT_COUNT, dtype=torch.bool)
        if not isinstance(q_value, torch.Tensor) or not isinstance(optimal, torch.Tensor):
            raise ContractError("teacher_q and teacher_optimal_mask must be tensors when supplied")
        pre_evidence = _sample_tensor(sample, "pre_evidence_mask")
        decision = sample.get("decision_mask")
        if decision is None:
            decision = torch.full(
                (length,),
                sample.get("teacher_q") is not None,
                dtype=torch.bool,
            )
        if not isinstance(decision, torch.Tensor):
            raise ContractError("decision_mask must be a tensor")
        expected = {
            "real_event_features": (length, feature_dim),
            "primitive_actions": (length,),
            "statuses": (length,),
            "level_boundaries": (length,),
            "candidate_features": (length, INTENT_COUNT, candidate_dim),
            "event_targets": (length,),
            "event_supervision_mask": (length,),
            "belief_targets": (length, BELIEF_COUNT),
            "teacher_q": (length, INTENT_COUNT),
            "teacher_optimal_mask": (length, INTENT_COUNT),
            "pre_evidence_mask": (length,),
            "decision_mask": (length,),
        }
        actual = {
            "real_event_features": tuple(features.shape),
            "primitive_actions": tuple(action.shape),
            "statuses": tuple(status.shape),
            "level_boundaries": tuple(boundary.shape),
            "candidate_features": tuple(candidates.shape),
            "event_targets": tuple(event.shape),
            "event_supervision_mask": tuple(event_supervision.shape),
            "belief_targets": tuple(belief.shape),
            "teacher_q": tuple(q_value.shape),
            "teacher_optimal_mask": tuple(optimal.shape),
            "pre_evidence_mask": tuple(pre_evidence.shape),
            "decision_mask": tuple(decision.shape),
        }
        if actual != expected:
            raise ContractError(f"MetaExplorer sample shapes differ: {actual}")
        for name, value in (
            ("real_event_features", features),
            ("candidate_features", candidates),
            ("belief_targets", belief),
            ("teacher_q", q_value),
        ):
            if not torch.is_floating_point(value):
                raise ContractError(f"{name} must be a floating tensor")
        for name, value in (
            ("primitive_actions", action),
            ("statuses", status),
            ("level_boundaries", boundary),
            ("event_targets", event),
        ):
            if torch.is_floating_point(value) or value.dtype == torch.bool:
                raise ContractError(f"{name} must be an integer tensor")
        for name, value in (
            ("event_supervision_mask", event_supervision),
            ("teacher_optimal_mask", optimal),
            ("pre_evidence_mask", pre_evidence),
            ("decision_mask", decision),
        ):
            if value.dtype != torch.bool:
                raise ContractError(f"{name} must be a bool tensor")
        real_features[row, :length] = features.detach().float()
        actions[row, :length] = action.long()
        statuses[row, :length] = status.long()
        boundaries[row, :length] = boundary.long()
        candidate_features[row, :length] = candidates.detach().float()
        event_targets[row, :length] = event.long()
        event_supervision_mask[row, :length] = event_supervision.bool()
        belief_targets[row, :length] = belief.float()
        teacher_q[row, :length] = q_value.float()
        teacher_optimal[row, :length] = optimal.bool()
        decision_mask[row, :length] = decision.bool()
        pre_evidence_mask[row, :length] = pre_evidence.bool()
        root = sample.get("root_id")
        group = sample.get("_sampling_group_id", sample.get("group_id", root))
        stratum = sample.get("stratum")
        if not isinstance(root, Hashable) or not isinstance(group, Hashable):
            raise ContractError("samples must preserve hashable root_id and group_id")
        target = _scalar_int(sample.get("target_index"), name="target_index")
        if target not in (0, 1):
            raise ContractError("target_index must be green=0 or blue=1")
        p_green = float(sample.get("context_p_green", float("nan")))
        if not math.isfinite(p_green) or not any(
            math.isclose(p_green, registered, abs_tol=1e-8) for registered in (0.25, 0.5, 0.75)
        ):
            raise ContractError("context_p_green must be a registered trainer-private prior")
        target_weight_value = sample.get("target_weight")
        if target_weight_value is None:
            target_weight_value = p_green if target == 0 else 1.0 - p_green
        target_weight = float(target_weight_value)
        expected_target_weight = p_green if target == 0 else 1.0 - p_green
        if not math.isfinite(target_weight) or not math.isclose(
            target_weight,
            expected_target_weight,
            abs_tol=1e-8,
        ):
            raise ContractError("target_weight must equal p_green or 1-p_green for its twin")
        roots.append(root)
        groups.append(group)
        targets.append(target)
        target_weights.append(target_weight)
        context_priors.append(p_green)
        strata.append(stratum)
    paired: dict[Hashable, dict[int, int]] = defaultdict(dict)
    for row, (group, target) in enumerate(zip(groups, targets, strict=True)):
        if target in paired[group]:
            raise ContractError("one batch contains a duplicate target twin")
        paired[group][target] = row
    if any(set(pair) != {0, 1} for pair in paired.values()):
        raise ContractError("every batch must keep both target twins together")
    for pair in paired.values():
        if not math.isclose(
            target_weights[pair[0]] + target_weights[pair[1]],
            1.0,
            abs_tol=1e-8,
        ):
            raise ContractError("paired target weights must be p_green and 1-p_green")
    twin_pairs = torch.tensor(
        [[pair[0], pair[1]] for pair in paired.values()],
        dtype=torch.long,
    )
    return {
        "real_event_features": real_features,
        "primitive_actions": actions,
        "statuses": statuses,
        "level_boundaries": boundaries,
        "lengths": lengths,
        "candidate_features": candidate_features,
        "event_targets": event_targets,
        "event_supervision_mask": event_supervision_mask,
        "belief_targets": belief_targets,
        "teacher_q": teacher_q,
        "teacher_optimal_mask": teacher_optimal,
        "decision_mask": decision_mask,
        "pre_evidence_mask": pre_evidence_mask,
        "twin_pairs": twin_pairs,
        "root_ids": roots,
        "group_ids": groups,
        "target_indices": torch.tensor(targets, dtype=torch.long),
        "target_weights": torch.tensor(target_weights, dtype=torch.float32),
        "context_p_green": torch.tensor(context_priors, dtype=torch.float32),
        "strata": strata,
        "candidate_successor_mode": PREDICTED_SUCCESSOR_MODE,
        "real_event_source": EXECUTED_REAL_EVENT_SOURCE,
    }


def _validate_twin_contract(
    batch: Mapping[str, Any],
    output: MetaExplorerOutput,
) -> tuple[torch.Tensor, int]:
    pairs = batch["twin_pairs"]
    if not isinstance(pairs, torch.Tensor) or pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ContractError("twin_pairs must have shape [P,2]")
    pre = batch["pre_evidence_mask"]
    if (
        not isinstance(pre, torch.Tensor)
        or pre.dtype != torch.bool
        or tuple(pre.shape) != tuple(output.valid_mask.shape)
        or bool((pre & ~output.valid_mask).any())
    ):
        raise ContractError("pre_evidence_mask must be bool [B,T] and exclude padding")
    losses: list[torch.Tensor] = []
    compared = 0
    for green_row, blue_row in pairs.tolist():
        if not bool(torch.equal(pre[green_row], pre[blue_row])):
            raise ContractError("target twins must expose identical complete pre-evidence masks")
        mask = pre[green_row]
        if not bool(mask.any()):
            raise ContractError("every target-twin pair needs at least one pre-evidence event")
        for key in (
            "real_event_features",
            "candidate_features",
            "belief_targets",
            "teacher_q",
        ):
            left = batch[key][green_row, mask]
            right = batch[key][blue_row, mask]
            if not bool(torch.allclose(left, right, atol=1e-6, rtol=1e-6)):
                raise ContractError(f"pre-evidence target twins differ in public field {key}")
        for key in (
            "primitive_actions",
            "statuses",
            "level_boundaries",
            "event_targets",
            "event_supervision_mask",
            "teacher_optimal_mask",
        ):
            if not bool(torch.equal(batch[key][green_row, mask], batch[key][blue_row, mask])):
                raise ContractError(f"pre-evidence target twins differ in public field {key}")
        losses.extend(
            (
                F.mse_loss(
                    output.event_logits[green_row, mask],
                    output.event_logits[blue_row, mask],
                ),
                F.mse_loss(
                    output.belief_logits[green_row, mask],
                    output.belief_logits[blue_row, mask],
                ),
                F.mse_loss(
                    output.intent_q[green_row, mask],
                    output.intent_q[blue_row, mask],
                ),
            )
        )
        compared += int(mask.sum())
    if not losses:
        zero = output.intent_q.sum() * 0.0
        return zero, 0
    return torch.stack(losses).mean(), compared


def _context_weighted_sequence_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    target_weights: torch.Tensor,
    twin_pairs: torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    """Average within each twin trajectory, then p/(1-p), then roots.

    The root sampler always supplies both twins.  Every pair is first reduced to
    ``p*green + (1-p)*blue`` (an inapplicable masked term contributes zero), and
    these pair values are then averaged equally over distinct roots.  Primitive
    events and target twins therefore never become independent replicates.
    """

    if values.ndim != 2 or tuple(mask.shape) != tuple(values.shape):
        raise ContractError(f"{name} values/mask must align as [B,T]")
    if tuple(target_weights.shape) != (values.shape[0],):
        raise ContractError("target_weights must have shape [B]")
    if twin_pairs.ndim != 2 or twin_pairs.shape[1] != 2:
        raise ContractError("twin_pairs must have shape [P,2]")
    covered = sorted(index for pair in twin_pairs.tolist() for index in pair)
    if covered != list(range(values.shape[0])):
        raise ContractError("twin_pairs must cover every batch row exactly once")
    active_rows = mask.any(dim=-1)
    counts = mask.sum(dim=-1).clamp_min(1)
    row_means = (values * mask.to(values.dtype)).sum(dim=-1) / counts
    if (
        not torch.is_floating_point(target_weights)
        or not bool(torch.isfinite(target_weights).all())
        or bool((target_weights <= 0).any())
    ):
        raise ContractError("context-prior target weights must be finite and positive")
    root_losses: list[torch.Tensor] = []
    for green_row, blue_row in twin_pairs.tolist():
        if not bool(active_rows[green_row] | active_rows[blue_row]):
            continue
        weights = target_weights[[green_row, blue_row]]
        if not bool(
            torch.isclose(
                weights.sum(),
                torch.tensor(1.0, device=weights.device, dtype=weights.dtype),
                atol=1e-7,
                rtol=0.0,
            )
        ):
            raise ContractError("paired target weights must sum to one")
        root_losses.append(row_means[green_row] * weights[0] + row_means[blue_row] * weights[1])
    if not root_losses:
        raise ContractError(f"{name} has no active root")
    return torch.stack(root_losses).mean()


def teacher_q_from_expected_costs(expected_costs: torch.Tensor) -> torch.Tensor:
    """Convert the teacher's positive remaining costs to larger-is-better Q."""

    if expected_costs.shape[-1] != INTENT_COUNT or not torch.is_floating_point(expected_costs):
        raise ContractError("expected intent costs must be floating [...,2]")
    if not bool(torch.isfinite(expected_costs).all()) or bool((expected_costs < 0).any()):
        raise ContractError(
            "expected remaining primitive-action costs must be finite and non-negative"
        )
    return -expected_costs.detach()


def compute_metaexplorer_losses(
    model: MetaExplorer,
    batch: Mapping[str, Any],
    *,
    stage: str,
    loss_weights: Mapping[str, Any],
    teacher_temperature: float,
    optimal_margin: float,
) -> tuple[torch.Tensor, dict[str, float], MetaExplorerOutput]:
    if stage not in TRAINING_STAGES:
        raise ContractError(f"unknown training stage: {stage}")
    temperature = float(teacher_temperature)
    margin = float(optimal_margin)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ContractError("teacher Q temperature must be finite and positive")
    if not math.isfinite(margin) or margin < 0:
        raise ContractError("optimal-set margin must be finite and non-negative")
    output = model(
        batch["real_event_features"],
        batch["primitive_actions"],
        batch["statuses"],
        batch["level_boundaries"],
        batch["lengths"],
        batch["candidate_features"],
    )
    valid = output.valid_mask
    target_weights = batch["target_weights"]
    pairs = batch["twin_pairs"]
    if not isinstance(target_weights, torch.Tensor) or not isinstance(pairs, torch.Tensor):
        raise ContractError("batch lacks context-prior target weights or twin pairs")
    for green_row, blue_row in pairs.tolist():
        if not bool(
            torch.isclose(
                target_weights[green_row] + target_weights[blue_row],
                torch.tensor(1.0, device=target_weights.device),
                atol=1e-7,
                rtol=0.0,
            )
        ):
            raise ContractError("each twin pair's context weights must sum exactly to one")
    event_targets = batch["event_targets"]
    event_supervision = batch["event_supervision_mask"]
    if not isinstance(event_supervision, torch.Tensor) or event_supervision.dtype != torch.bool:
        raise ContractError("event_supervision_mask must be bool [B,T]")
    if tuple(event_supervision.shape) != tuple(valid.shape):
        raise ContractError("event_supervision_mask must align with the real-event sequence")
    supervised = valid & event_supervision
    level_start = valid & ~event_supervision
    if bool(
        (
            (batch["primitive_actions"][:, 0] != NO_ACTION)
            | (batch["statuses"][:, 0] != 0)
            | (batch["level_boundaries"][:, 0] != 1)
            | event_supervision[:, 0]
        ).any()
    ):
        raise ContractError("every training trajectory must begin with a real LEVEL_START token")
    if bool(
        ((event_targets[supervised] < 0) | (event_targets[supervised] >= len(EVENT_TYPES))).any()
    ):
        raise ContractError("every executed transition needs one registered event label")
    if bool(
        (
            level_start
            & (
                (batch["primitive_actions"] != NO_ACTION)
                | (batch["statuses"] != 0)
                | (batch["level_boundaries"] != 1)
                | (event_targets != IGNORE_EVENT_INDEX)
            )
        ).any()
    ):
        raise ContractError("only a real NO_ACTION LEVEL_START may omit event-class supervision")
    if bool((supervised & (batch["primitive_actions"] >= ACTION_COUNT)).any()):
        raise ContractError("NO_ACTION can never receive transition-event supervision")
    if bool(
        (
            supervised
            & ((batch["statuses"] == 1) != (event_targets == EVENT_TYPES.index("correct_goal_win")))
        ).any()
    ):
        raise ContractError("WIN status must correspond exactly to correct_goal_win")
    if not bool(torch.equal(level_start, valid & (batch["level_boundaries"] == 1))):
        raise ContractError("each registered level boundary must be exactly one LEVEL_START token")
    level_start_features = batch["real_event_features"][level_start]
    if level_start_features.shape[-1] != 256 or bool((level_start_features[:, 128:] != 0).any()):
        raise ContractError("LEVEL_START must be frozen T7 [absolute_current, exact_zero_delta]")
    if bool((valid & (batch["primitive_actions"] >= EVENT_ACTION_COUNT)).any()):
        raise ContractError("event action index lies outside five actions plus NO_ACTION")
    event_rows = F.cross_entropy(
        output.event_logits.transpose(1, 2),
        event_targets.long(),
        ignore_index=IGNORE_EVENT_INDEX,
        reduction="none",
    )
    event_loss = _context_weighted_sequence_mean(
        event_rows,
        supervised,
        target_weights,
        pairs,
        name="event_cross_entropy",
    )

    belief_targets = batch["belief_targets"]
    if (
        not torch.is_floating_point(belief_targets)
        or not bool(torch.isfinite(belief_targets[valid]).all())
        or bool((belief_targets[valid] < 0).any())
        or not bool(
            torch.isclose(
                belief_targets[valid].sum(dim=-1),
                torch.ones_like(belief_targets[valid].sum(dim=-1)),
                atol=1e-5,
                rtol=1e-5,
            ).all()
        )
    ):
        raise ContractError("belief_targets must be finite probability rows")
    if not bool(
        torch.isclose(
            belief_targets[..., -1][valid],
            torch.zeros_like(belief_targets[..., -1][valid]),
            atol=1e-7,
            rtol=0.0,
        ).all()
    ):
        raise ContractError(
            "after a real LEVEL_START observation, teacher belief must use green/blue "
            "posterior with unknown=0"
        )
    context_p_green = batch.get("context_p_green")
    if (
        not isinstance(context_p_green, torch.Tensor)
        or tuple(context_p_green.shape) != (belief_targets.shape[0],)
        or not torch.is_floating_point(context_p_green)
    ):
        raise ContractError("batch lacks trainer-private context_p_green [B]")
    context_prior = torch.stack(
        (
            context_p_green,
            1.0 - context_p_green,
            torch.zeros_like(context_p_green),
        ),
        dim=-1,
    )
    green_known = torch.tensor(
        [1.0, 0.0, 0.0],
        device=belief_targets.device,
        dtype=belief_targets.dtype,
    )
    blue_known = torch.tensor(
        [0.0, 1.0, 0.0],
        device=belief_targets.device,
        dtype=belief_targets.dtype,
    )
    prior_match = torch.isclose(
        belief_targets,
        context_prior[:, None],
        atol=1e-6,
        rtol=0.0,
    ).all(dim=-1)
    green_match = torch.isclose(
        belief_targets,
        green_known,
        atol=1e-6,
        rtol=0.0,
    ).all(dim=-1)
    blue_match = torch.isclose(
        belief_targets,
        blue_known,
        atol=1e-6,
        rtol=0.0,
    ).all(dim=-1)
    if bool((valid & ~(prior_match | green_match | blue_match)).any()):
        raise ContractError("teacher belief must be the context prior or a public one-hot update")
    pre_evidence = batch["pre_evidence_mask"] & valid
    if bool((pre_evidence & ~prior_match).any()):
        raise ContractError("pre-evidence teacher belief must equal the public context prior")
    belief_log_probability = output.belief_logits.log_softmax(dim=-1)
    belief_probability = output.belief_logits.softmax(dim=-1)
    belief_ce_rows = -(belief_targets * belief_log_probability).sum(dim=-1)
    belief_brier_rows = (belief_probability - belief_targets).square().sum(dim=-1)
    belief_soft_ce = _context_weighted_sequence_mean(
        belief_ce_rows,
        valid,
        target_weights,
        pairs,
        name="belief_soft_cross_entropy",
    )
    belief_brier = _context_weighted_sequence_mean(
        belief_brier_rows,
        valid,
        target_weights,
        pairs,
        name="belief_brier",
    )

    decision = batch["decision_mask"] & valid
    teacher_q = batch["teacher_q"]
    optimal = batch["teacher_optimal_mask"]
    decision_q = output.intent_q
    if stage == STAGE_EVENT_BELIEF:
        teacher_soft_q = decision_q.sum() * 0.0
        optimal_set = decision_q.sum() * 0.0
    else:
        if not bool(decision.any(dim=-1).all()):
            raise ContractError("every imitation twin trajectory must contain a teacher decision")
        if not bool(torch.isfinite(teacher_q[decision]).all()):
            raise ContractError("teacher Q values must be finite")
        if bool((teacher_q[decision] > 1e-7).any()):
            raise ContractError("teacher Q must be non-positive negative remaining cost")
        if optimal.dtype != torch.bool or bool((~optimal[decision].any(dim=-1)).any()):
            raise ContractError("each teacher decision needs at least one optimal intent")
        teacher_best = teacher_q.max(dim=-1, keepdim=True).values
        q_optimal = torch.isclose(teacher_q, teacher_best, atol=1e-9, rtol=0.0)
        if not bool(torch.equal(q_optimal[decision], optimal[decision])):
            raise ContractError(
                "teacher optimal set must be the argmax/tie set of negative expected cost Q"
            )
        teacher_probability = (teacher_q / temperature).softmax(dim=-1)
        teacher_log_probability = teacher_probability.clamp_min(
            torch.finfo(torch.float32).tiny
        ).log()
        student_log_probability = (output.intent_q / temperature).log_softmax(dim=-1)
        teacher_soft_q_rows = (
            teacher_probability * (teacher_log_probability - student_log_probability)
        ).sum(dim=-1) * (temperature**2)
        teacher_soft_q = _context_weighted_sequence_mean(
            teacher_soft_q_rows,
            decision,
            target_weights,
            pairs,
            name="teacher_soft_q_kl",
        )
        decision_optimal = optimal
        has_nonoptimal = (~decision_optimal).any(dim=-1)
        margin_mask = decision & has_nonoptimal
        if bool(margin_mask.any()):
            optimal_best = decision_q.masked_fill(~decision_optimal, -torch.inf).max(dim=-1).values
            nonoptimal_best = (
                decision_q.masked_fill(decision_optimal, -torch.inf).max(dim=-1).values
            )
            margin_rows = torch.zeros_like(optimal_best)
            margin_rows[margin_mask] = F.relu(
                margin - optimal_best[margin_mask] + nonoptimal_best[margin_mask]
            )
            optimal_set = _context_weighted_sequence_mean(
                margin_rows,
                margin_mask,
                target_weights,
                pairs,
                name="optimal_set_margin",
            )
        else:
            optimal_set = decision_q.sum() * 0.0
    twin_symmetry, twin_steps = _validate_twin_contract(batch, output)

    weights = {key: float(value) for key, value in loss_weights.items()}
    required_weights = {
        "event_cross_entropy",
        "belief_soft_cross_entropy",
        "belief_brier",
        "teacher_soft_q_kl",
        "optimal_set_margin",
        "pre_evidence_twin_symmetry",
    }
    if set(weights) != required_weights or any(
        not math.isfinite(value) or value < 0 for value in weights.values()
    ):
        raise ContractError("registered non-negative loss-weight mapping is malformed")
    policy_scale = 0.0 if stage == STAGE_EVENT_BELIEF else 1.0
    total = (
        weights["event_cross_entropy"] * event_loss
        + weights["belief_soft_cross_entropy"] * belief_soft_ce
        + weights["belief_brier"] * belief_brier
        + policy_scale * weights["teacher_soft_q_kl"] * teacher_soft_q
        + policy_scale * weights["optimal_set_margin"] * optimal_set
        + weights["pre_evidence_twin_symmetry"] * twin_symmetry
    )
    if not bool(torch.isfinite(total)):
        raise ContractError("MetaExplorer produced a non-finite training loss")
    metrics = {
        "total": float(total.detach()),
        "event_cross_entropy": float(event_loss.detach()),
        "belief_soft_cross_entropy": float(belief_soft_ce.detach()),
        "belief_brier": float(belief_brier.detach()),
        "teacher_soft_q_kl": float(teacher_soft_q.detach()),
        "optimal_set_margin": float(optimal_set.detach()),
        "pre_evidence_twin_symmetry": float(twin_symmetry.detach()),
        "valid_events": float(valid.sum()),
        "teacher_decisions": float(decision.sum()),
        "pre_evidence_twin_steps": float(twin_steps),
    }
    return total, metrics, output


def _fit_fixed_updates(
    model: MetaExplorer,
    optimizer: torch.optim.Optimizer,
    dataset: Any,
    *,
    stage: str,
    updates: int,
    optimizer_update_start: int,
    root_batch_size: int,
    sampling_seed: int,
    device: torch.device,
    collate_fn: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]],
    training_config: Mapping[str, Any],
    data_loader_workers: int = 0,
    receipt_interval: int = 256,
) -> dict[str, Any]:
    if data_loader_workers < 0 or optimizer_update_start < 0:
        raise ContractError("worker count and optimizer update start cannot be negative")
    optimizer_before = _optimizer_runtime_receipt(
        optimizer,
        model,
        expected_update=optimizer_update_start,
        training_config=training_config,
    )
    dataset_metadata = _dataset_sampling_metadata(dataset)
    sampler = BalancedRootBatchSampler(
        dataset,
        root_batch_size=root_batch_size,
        updates=updates,
        seed=sampling_seed,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=data_loader_workers,
    )
    trace: list[dict[str, Any]] = []
    accumulated: defaultdict[str, float] = defaultdict(float)
    window: defaultdict[str, float] = defaultdict(float)
    window_rows = 0
    state_before = state_dict_sha256(model.state_dict())
    model.train()
    for update, raw_batch in enumerate(loader, start=1):
        if raw_batch.get("candidate_successor_mode") != training_config.get(
            "candidate_successor_mode"
        ):
            raise ContractError("training batch changed the registered predicted successor mode")
        if raw_batch.get("real_event_source") != training_config.get("real_event_source"):
            raise ContractError("training batch changed the registered real-event source")
        batch = _to_device(raw_batch, device)
        if any(
            float(group["lr"]) != float(training_config["learning_rate"])
            for group in optimizer.param_groups
        ):
            raise ContractError("constant learning-rate schedule changed within a stage")
        optimizer.zero_grad(set_to_none=True)
        loss, metrics, _output = compute_metaexplorer_losses(
            model,
            batch,
            stage=stage,
            loss_weights=training_config["loss_weights"],
            teacher_temperature=float(training_config["teacher_soft_q_temperature"]),
            optimal_margin=float(training_config["optimal_set_margin_value"]),
        )
        loss.backward()
        if any(
            parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        ):
            raise ContractError("MetaExplorer produced a non-finite gradient")
        gradient_norm = nn.utils.clip_grad_norm_(
            model.parameters(),
            float(training_config["gradient_clip"]),
        )
        if not bool(torch.isfinite(gradient_norm)):
            raise ContractError("MetaExplorer gradient norm is non-finite")
        optimizer.step()
        for key, value in metrics.items():
            accumulated[key] += value
            window[key] += value
        accumulated["gradient_norm_before_clip"] += float(gradient_norm)
        window["gradient_norm_before_clip"] += float(gradient_norm)
        window_rows += 1
        if update % receipt_interval == 0 or update == updates:
            _finite_model(model)
            trace.append(
                {
                    "update": update,
                    "window_updates": window_rows,
                    "mean": {key: value / window_rows for key, value in sorted(window.items())},
                }
            )
            window.clear()
            window_rows = 0
    if len(loader) != updates or sampler.last_receipt is None:
        raise ContractError("fixed-update training stage did not complete its registered budget")
    _finite_model(model)
    state_after = state_dict_sha256(model.state_dict())
    optimizer_update_end = optimizer_update_start + updates
    optimizer_after = _optimizer_runtime_receipt(
        optimizer,
        model,
        expected_update=optimizer_update_end,
        training_config=training_config,
    )
    return {
        "stage": stage,
        "optimizer_updates": updates,
        "optimizer_update_start": optimizer_update_start,
        "optimizer_update_end": optimizer_update_end,
        "optimizer_state_continued_from_previous_stage": optimizer_update_start > 0,
        "optimizer_state_sha256_before": optimizer_before["state_sha256"],
        "optimizer_state_sha256_after": optimizer_after["state_sha256"],
        "optimizer_initialized_parameter_tensor_count_before": optimizer_before[
            "initialized_parameter_tensor_count"
        ],
        "optimizer_initialized_parameter_tensor_count_after": optimizer_after[
            "initialized_parameter_tensor_count"
        ],
        "optimizer_parameter_tensor_count": optimizer_after["parameter_tensor_count"],
        "optimizer_trainable_scalar_count": optimizer_after["trainable_scalar_count"],
        "optimizer_step_min_before": optimizer_before["step_min"],
        "optimizer_step_max_before": optimizer_before["step_max"],
        "optimizer_step_min_after": optimizer_after["step_min"],
        "optimizer_step_max_after": optimizer_after["step_max"],
        "learning_rate": optimizer_after["learning_rate"],
        "weight_decay": optimizer_after["weight_decay"],
        "learning_rate_schedule": training_config["learning_rate_schedule"],
        "warmup_updates": training_config["warmup_updates"],
        "candidate_successor_mode": training_config["candidate_successor_mode"],
        "real_event_source": training_config["real_event_source"],
        "checkpoint_selected_from_stage": False,
        "model_state_sha256_before": state_before,
        "model_state_sha256_after": state_after,
        "parameters_changed": state_after != state_before,
        "mean": {key: value / updates for key, value in sorted(accumulated.items())},
        "dataset": {
            "rows": len(dataset),
            "unique_base_roots": len(set(dataset_metadata["root_ids"])),
            "unique_root_level_or_source_groups": len(set(dataset_metadata["group_ids"])),
            "strata": len(set(dataset_metadata["strata"])),
            "storage": "lazy dataset handles; no feature tensor copied by the trainer",
        },
        "sampling": sampler.last_receipt,
        "trace_interval_updates": receipt_interval,
        "trace": trace,
    }


class TrainingDataProvider(Protocol):
    def static_dataset(self, stage: str, seed: int) -> Any: ...

    def collect_dagger(
        self,
        model: MetaExplorer,
        seed: int,
        round_index: int,
        device: torch.device,
    ) -> tuple[Any, Mapping[str, Any]]: ...

    def final_cache_receipts(self) -> Mapping[int, Mapping[str, Any]]: ...

    def storage_receipt(self, training_seed: int) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class FrozenSeedSource:
    modules: Mapping[str, nn.Module]
    identity: Mapping[str, Any]


def validate_training_data_identity(
    value: Any,
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the small checkpoint identity that binds the verified root bank."""

    identity = _receipt_mapping(value, name="data_identity")
    config_sha256 = scientific_config_sha256(config)
    if (
        identity.get("protocol_id") != config.get("protocol_id")
        or identity.get("scientific_config_sha256") != config_sha256
    ):
        raise ContractError("verified data identity belongs to another V4 protocol/config")
    split_config = config.get("data", {}).get("splits")
    manifest = identity.get("data_manifest")
    split_receipts = identity.get("splits")
    if (
        not isinstance(split_config, Mapping)
        or not isinstance(manifest, Mapping)
        or not isinstance(split_receipts, Mapping)
        or set(manifest) != set(split_config)
        or set(split_receipts) != set(split_config)
        or "train" not in manifest
    ):
        raise ContractError("verified data identity lacks the complete registered split manifest")
    normalized_manifest: dict[str, dict[str, str]] = {}
    for split in sorted(split_config):
        entry = _receipt_mapping(manifest[split], name=f"data_manifest.{split}")
        split_entry = _receipt_mapping(split_receipts[split], name=f"data splits.{split}")
        if set(entry) != {"root_manifest_sha256", "root_id_set_sha256"}:
            raise ContractError(
                "data manifest entries must contain exactly the two root identities"
            )
        normalized = {
            "root_manifest_sha256": _sha256_text(
                entry.get("root_manifest_sha256"),
                name=f"data_manifest.{split}.root_manifest_sha256",
            ),
            "root_id_set_sha256": _sha256_text(
                entry.get("root_id_set_sha256"),
                name=f"data_manifest.{split}.root_id_set_sha256",
            ),
        }
        if any(split_entry.get(key) != digest for key, digest in normalized.items()):
            raise ContractError("split verification and top-level data manifest disagree")
        normalized_manifest[str(split)] = normalized
    manifest_sha256 = _sha256_text(
        identity.get("data_manifest_sha256"),
        name="data_manifest_sha256",
    )
    if _canonical_mapping_sha256(normalized_manifest) != manifest_sha256:
        raise ContractError("data_manifest_sha256 does not bind the complete split manifest")
    return {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": config_sha256,
        "data_manifest_sha256": manifest_sha256,
        "train_split": dict(normalized_manifest["train"]),
    }


def validate_feature_cache_receipt(
    value: Any,
    *,
    source_identity: Mapping[str, Any],
    source_seed: int,
) -> dict[str, Any]:
    """Bind actual training accesses to the frozen visual/T7 feature recipe."""

    receipt = _receipt_mapping(value, name="feature_cache_receipt")
    state_hashes = _receipt_mapping(source_identity.get("state_sha256"), name="source state hashes")
    encoder_identity = _receipt_mapping(
        source_identity.get("encoder_identity"), name="source encoder identity"
    )
    encoder_sha256 = _canonical_mapping_sha256(encoder_identity)
    expected_candidate_identity = {
        "encoder_identity_sha256": encoder_sha256,
        "predictor_state_sha256": state_hashes.get("predictor"),
        "dual_value_state_sha256": state_hashes.get("dual_value"),
        "residual_scale": float(source_identity.get("residual_scale", float("nan"))),
        "recipe": "five-action-dual-target-values-v1",
    }
    exact = {
        "source_seed": int(source_seed),
        "t7_state_sha256": state_hashes.get("t7_reader"),
        "encoder_identity": dict(encoder_identity),
        "encoder_identity_sha256": encoder_sha256,
        "feature_recipe": source_identity.get("feature_recipe"),
        "feature_shape": [256],
        "cache_dtype": "float32",
        "candidate_value_identity": expected_candidate_identity,
        "lazy_content_addressed": True,
        "eager_png_storage": False,
    }
    if any(receipt.get(key) != expected for key, expected in exact.items()):
        raise ContractError("feature cache receipt differs from its frozen source/recipe binding")
    visited_frames = _scalar_int(
        receipt.get("visited_unique_frames"), name="feature cache visited_unique_frames"
    )
    visited_candidates = _scalar_int(
        receipt.get("visited_candidate_values"), name="feature cache visited_candidate_values"
    )
    if visited_frames < 1 or visited_candidates < 1:
        raise ContractError("training feature receipt contains no real frame or candidate access")
    for key in (
        "visited_frame_set_sha256",
        "visited_content_set_sha256",
        "visited_candidate_content_set_sha256",
    ):
        _sha256_text(receipt.get(key), name=f"feature cache {key}")
    if not isinstance(receipt.get("cache_stats"), Mapping):
        raise ContractError("feature cache receipt lacks access counters")
    return dict(receipt)


def validate_training_storage_receipt(
    value: Any,
    *,
    training_seed: int,
) -> dict[str, Any]:
    """Require bounded persistent artifacts without prescribing a server path."""

    receipt = _receipt_mapping(value, name="training_storage_receipt")
    backend = receipt.get("backend")
    artifact_count = _scalar_int(receipt.get("artifact_count"), name="storage artifact_count")
    static_count = _scalar_int(
        receipt.get("static_trajectory_count"),
        name="storage static_trajectory_count",
    )
    dagger_count = _scalar_int(
        receipt.get("dagger_trajectory_count"),
        name="storage dagger_trajectory_count",
    )
    tensorized_count = _scalar_int(
        receipt.get("tensorized_trajectory_count"),
        name="storage tensorized_trajectory_count",
    )
    if (
        backend != "bounded deterministic static replay plus content-digested DAgger shards"
        or receipt.get("training_seed") != int(training_seed)
        or artifact_count < 8
        or static_count != 4096 * 5 * 2
        or dagger_count != 4096 * 2 * 8
        or tensorized_count != 0
        or receipt.get("bounded_memory") is not True
        or receipt.get("static_event_lru_limit") != 4
        or receipt.get("dagger_shard_lru_limit") != 2
    ):
        raise ContractError("training storage lacks the complete bounded symbolic trajectory grid")
    _sha256_text(receipt.get("artifact_index_sha256"), name="storage artifact_index_sha256")
    return dict(receipt)


def _validate_dagger_storage_receipt(
    value: Any,
    *,
    root_count: int,
    dataset_rows: int,
    student_state_sha256: str | None,
) -> dict[str, Any]:
    receipt = _receipt_mapping(value, name="DAgger storage_receipt")
    shard_count = _scalar_int(receipt.get("shard_count"), name="DAgger shard_count")
    shard_size = _scalar_int(receipt.get("shard_size_roots"), name="DAgger shard_size_roots")
    memory_bound = _scalar_int(
        receipt.get("in_memory_event_roots_upper_bound"),
        name="DAgger in-memory root bound",
    )
    expected_state = _sha256_text(
        receipt.get("student_state_sha256"),
        name="DAgger student_state_sha256",
    )
    artifacts = _receipt_sequence(receipt.get("artifacts"), name="DAgger artifacts")
    artifact_rows: list[tuple[str, str, str]] = []
    for item in artifacts:
        artifact = _receipt_mapping(item, name="DAgger artifact")
        kind, path = artifact.get("kind"), artifact.get("path")
        if kind not in {"trajectory", "frozen_scores"} or not isinstance(path, str) or not path:
            raise ContractError("DAgger artifact kind/path is malformed")
        artifact_rows.append(
            (
                str(kind),
                path,
                _sha256_text(artifact.get("sha256"), name="DAgger artifact sha256"),
            )
        )
    score_artifact = _receipt_mapping(
        receipt.get("frozen_score_artifact"),
        name="DAgger frozen-score artifact",
    )
    score_rows = [row for row in artifact_rows if row[0] == "frozen_scores"]
    if (
        receipt.get("backend") != "content-digested torch symbolic shards"
        or receipt.get("rows") != dataset_rows
        or not 1 <= shard_size <= root_count
        or shard_count != math.ceil(root_count / shard_size)
        or memory_bound != shard_size
        or len(artifact_rows) != shard_count + 1
        or len({row[1] for row in artifact_rows}) != len(artifact_rows)
        or sum(row[0] == "trajectory" for row in artifact_rows) != shard_count
        or len(score_rows) != 1
        or score_artifact.get("path") != score_rows[0][1]
        or score_artifact.get("sha256") != score_rows[0][2]
        or receipt.get("audit_payload")
        != [
            "raw_events_with_teacher_posterior_q_optimal",
            "student_event_and_belief_logits",
            "selector_q_and_selected_intent",
            "executed_action_trace_and_frozen_score_key",
        ]
        or (student_state_sha256 is not None and expected_state != student_state_sha256)
    ):
        raise ContractError("DAgger storage receipt changed rows, state or bounded shard contract")
    artifact_index_sha256 = _sha256_text(
        receipt.get("artifact_index_sha256"),
        name="DAgger storage artifact_index_sha256",
    )
    if (
        hashlib.sha256(json.dumps(artifact_rows, separators=(",", ":")).encode()).hexdigest()
        != artifact_index_sha256
    ):
        raise ContractError("DAgger artifact index does not bind every shard and score file")
    return dict(receipt)


def _registered_training(config: Mapping[str, Any]) -> Mapping[str, Any]:
    training = config.get("training")
    if not isinstance(training, Mapping):
        raise ContractError("training config is missing")
    stages = training.get("stages")
    if not isinstance(stages, Mapping):
        raise ContractError("training.stages is missing")
    dagger = stages.get(STAGE_DAGGER)
    registered_static_sources = [
        "bayes_teacher",
        "random",
        "nearest",
        "count_novelty",
        "try_both",
    ]
    registered_loss_weights = {
        "event_cross_entropy": 1.0,
        "belief_soft_cross_entropy": 1.0,
        "belief_brier": 0.25,
        "teacher_soft_q_kl": 1.0,
        "optimal_set_margin": 0.25,
        "pre_evidence_twin_symmetry": 0.5,
    }
    if (
        training.get("seeds") != [2026081931, 2026081932, 2026081933, 2026081934, 2026081935]
        or training.get("optimizer") != "AdamW"
        or float(training.get("learning_rate", float("nan"))) != 0.0003
        or training.get("learning_rate_schedule") != "constant"
        or int(training.get("warmup_updates", -1)) != 0
        or float(training.get("weight_decay", float("nan"))) != 0.0001
        or float(training.get("gradient_clip", float("nan"))) != 1.0
        or training.get("optimizer_state_continuous_across_all_stages_and_dagger_rounds")
        is not True
        or int(training.get("root_batch_size", -1)) != 64
        or training.get("candidate_successor_mode") != PREDICTED_SUCCESSOR_MODE
        or training.get("real_event_source") != EXECUTED_REAL_EVENT_SOURCE
        or training.get("loss_weights") != registered_loss_weights
        or float(training.get("teacher_soft_q_temperature", float("nan"))) != 1.0
        or float(training.get("optimal_set_margin_value", float("nan"))) != 0.1
        or int(stages.get(STAGE_EVENT_BELIEF, {}).get("optimizer_updates", -1)) != 8192
        or int(stages.get(STAGE_TEACHER_IMITATION, {}).get("optimizer_updates", -1)) != 8192
        or stages.get(STAGE_EVENT_BELIEF, {}).get("trajectory_sources") != registered_static_sources
        or stages.get(STAGE_TEACHER_IMITATION, {}).get("trajectory_sources")
        != registered_static_sources
        or not isinstance(dagger, Mapping)
        or int(dagger.get("rounds", -1)) != 8
        or int(dagger.get("rollout_roots_per_round", -1)) != 4096
        or int(dagger.get("target_twins_per_root", -1)) != 2
        or int(dagger.get("levels_per_rollout", -1)) != 5
        or int(dagger.get("optimizer_updates_per_round", -1)) != 2048
        or dagger.get("aggregate_all_previous_rounds") is not True
        or dagger.get("ppo_or_policy_gradient") is not False
        or int(training.get("total_optimizer_updates_per_seed", -1)) != 32768
        or training.get("selection_can_choose_seed_epoch_or_checkpoint") is not False
        or training.get("test_time_parameter_updates") is not False
    ):
        raise ContractError("registered V4 training budget or no-PPO/no-TTT contract changed")
    return training


def _validate_source_identity(
    identity: Mapping[str, Any],
    *,
    v4_seed: int,
    config: Mapping[str, Any],
) -> int:
    binding = config.get("source_bindings", {}).get("v3_3", {})
    source_seed = int(binding.get("v4_seed_to_source_seed", {}).get(str(v4_seed), -1))
    expected = {
        "checkpoint_schema": binding.get("required_checkpoint_schema"),
        "protocol_id": binding.get("source_protocol_id"),
        "seed": source_seed,
        "scientific_config_sha256": binding.get("source_scientific_config_sha256"),
    }
    if source_seed < 0 or any(identity.get(key) != value for key, value in expected.items()):
        raise ContractError("V4 source identity differs from the seed-matched V3.3 binding")
    hashes = identity.get("state_sha256")
    required_hashes = set(binding.get("required_frozen_state_hashes", ()))
    if not isinstance(hashes, Mapping) or set(hashes) != required_hashes:
        raise ContractError("V3.3 source identity lacks the complete frozen state hashes")
    for name, digest in hashes.items():
        _sha256_text(digest, name=f"V3.3 frozen state {name}")
    controller = identity.get("controller_identity")
    if not isinstance(controller, Mapping) or controller.get("controller_id") != "cycle_aware":
        raise ContractError("V3.3 source identity lacks cycle-aware controller binding")
    scale = float(identity.get("residual_scale", float("nan")))
    if not math.isfinite(scale) or scale <= 0:
        raise ContractError("V3.3 source identity has an invalid residual scale")
    qualification = identity.get("qualification_report")
    registered_qualification = binding.get("qualification_report", {})
    if (
        not isinstance(qualification, Mapping)
        or qualification.get("status") != registered_qualification.get("required_status")
        or qualification.get("qualified") is not registered_qualification.get("required_qualified")
        or qualification.get("all_gates_recomputed_from_raw_metrics") is not True
    ):
        raise ContractError("V3.3 qualification was not rebound and recomputed from raw metrics")
    if not isinstance(identity.get("encoder_identity"), Mapping):
        raise ContractError("V3.3 source identity lacks frozen encoder identity")
    return source_seed


def _validate_dagger_collection(
    dataset: Any,
    receipt: Mapping[str, Any],
    *,
    round_index: int,
    training_config: Mapping[str, Any],
    student_state_sha256: str,
) -> dict[str, Any]:
    registered = training_config["stages"][STAGE_DAGGER]
    metadata = _dataset_sampling_metadata(dataset)
    if "level_indices" not in metadata or "joint_level_successes" not in metadata:
        raise ContractError(
            "DAgger sampling_metadata must expose level_indices and joint_level_successes"
        )
    roots = set(metadata["root_ids"])
    groups: defaultdict[Hashable, set[int]] = defaultdict(set)
    group_roots: defaultdict[Hashable, set[Hashable]] = defaultdict(set)
    group_levels: defaultdict[Hashable, set[int]] = defaultdict(set)
    group_weights: defaultdict[Hashable, dict[int, float]] = defaultdict(dict)
    group_successes: defaultdict[Hashable, set[bool]] = defaultdict(set)
    group_row_counts: Counter[Hashable] = Counter()
    for group, root, level, target, weight, success in zip(
        metadata["group_ids"],
        metadata["root_ids"],
        metadata["level_indices"],
        metadata["target_indices"],
        metadata["target_weights"],
        metadata["joint_level_successes"],
        strict=True,
    ):
        if not isinstance(success, bool):
            raise ContractError("DAgger joint_level_successes must contain booleans")
        target_index = _scalar_int(target, name="DAgger target_index")
        group_row_counts[group] += 1
        groups[group].add(target_index)
        group_roots[group].add(root)
        group_levels[group].add(_scalar_int(level, name="DAgger level_index"))
        group_weights[group][target_index] = float(weight)
        group_successes[group].add(success)
    expected = {
        "round": round_index,
        "complete_rollouts": True,
        "root_count": int(registered["rollout_roots_per_round"]),
        "target_twins_per_root": int(registered["target_twins_per_root"]),
        "levels_per_rollout": int(registered["levels_per_rollout"]),
        "teacher_queried_on_every_student_state": True,
        "teacher_q_semantics": "negative_expected_remaining_real_primitive_actions",
        "teacher_direction": "argmax",
        "candidate_successor_mode": PREDICTED_SUCCESSOR_MODE,
        "real_event_source": EXECUTED_REAL_EVENT_SOURCE,
        "level_progression": registered["level_progression"],
        "unreached_levels_materialized": False,
        "test_time_parameter_updates": False,
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ContractError("DAgger collection receipt differs from the registered full rollout")
    groups_per_root: Counter[Hashable] = Counter()
    levels_per_root: defaultdict[Hashable, set[int]] = defaultdict(set)
    success_by_root_level: dict[tuple[Hashable, int], bool] = {}
    for group, group_root_set in group_roots.items():
        if (
            len(group_root_set) != 1
            or len(group_levels[group]) != 1
            or len(group_successes[group]) != 1
        ):
            raise ContractError("one DAgger group must map to exactly one base root and level")
        root = next(iter(group_root_set))
        level = next(iter(group_levels[group]))
        key = (root, level)
        if key in success_by_root_level:
            raise ContractError("one DAgger root/level has duplicate paired groups")
        groups_per_root[root] += 1
        levels_per_root[root].add(level)
        success_by_root_level[key] = next(iter(group_successes[group]))
    maximum_levels = expected["levels_per_rollout"]
    prefix_histogram: Counter[int] = Counter()
    attempted_by_level: Counter[int] = Counter()
    success_by_level: Counter[int] = Counter()
    failure_by_level: Counter[int] = Counter()
    prefix_valid = True
    for root in roots:
        levels = levels_per_root[root]
        if not levels:
            prefix_valid = False
            continue
        depth = max(levels)
        prefix_histogram[depth] += 1
        if levels != set(range(1, depth + 1)) or depth > maximum_levels:
            prefix_valid = False
            continue
        for level in levels:
            succeeded = success_by_root_level[(root, level)]
            attempted_by_level[level] += 1
            if succeeded:
                success_by_level[level] += 1
            else:
                failure_by_level[level] += 1
            if level < depth and not succeeded:
                prefix_valid = False
        if depth < maximum_levels and success_by_root_level[(root, depth)]:
            prefix_valid = False
    if (
        len(roots) != expected["root_count"]
        or len(dataset) != len(groups) * expected["target_twins_per_root"]
        or not prefix_valid
        or any(value != 2 for value in group_row_counts.values())
        or any(value != {0, 1} for value in groups.values())
        or any(value not in range(1, maximum_levels + 1) for value in groups_per_root.values())
        or attempted_by_level[1] != expected["root_count"]
        or any(
            set(group_weights[group]) != {0, 1}
            or not math.isclose(sum(group_weights[group].values()), 1.0, abs_tol=1e-8)
            for group in groups
        )
    ):
        raise ContractError(
            "DAgger must contain paired twins on each genuinely reached contiguous level prefix"
        )
    storage_receipt = _validate_dagger_storage_receipt(
        receipt.get("storage_receipt"),
        root_count=expected["root_count"],
        dataset_rows=len(dataset),
        student_state_sha256=student_state_sha256,
    )
    return {
        **dict(receipt),
        **expected,
        "dataset_rows": len(dataset),
        "sampling_groups": len(groups),
        "paired_groups_by_level": {
            str(level): attempted_by_level[level] for level in range(1, maximum_levels + 1)
        },
        "joint_successes_by_level": {
            str(level): success_by_level[level] for level in range(1, maximum_levels + 1)
        },
        "joint_failures_by_level": {
            str(level): failure_by_level[level] for level in range(1, maximum_levels + 1)
        },
        "roots_by_reached_prefix_length": {
            str(level): prefix_histogram[level] for level in range(1, maximum_levels + 1)
        },
        "all_roots_have_paired_l1": True,
        "all_reached_levels_are_contiguous_prefixes": True,
        "storage_contract": storage_receipt,
    }


def _receipt_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"training receipt lacks mapping {name}")
    return value


def _receipt_sequence(value: Any, *, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError(f"training receipt lacks sequence {name}")
    return value


def _receipt_level_counts(value: Any, *, name: str, maximum_levels: int) -> dict[int, int]:
    mapping = _receipt_mapping(value, name=name)
    keys = {str(level) for level in range(1, maximum_levels + 1)}
    if set(mapping) != keys:
        raise ContractError(f"{name} must cover every registered level")
    counts = {
        level: _scalar_int(mapping[str(level)], name=f"{name}[{level}]")
        for level in range(1, maximum_levels + 1)
    }
    if any(count < 0 for count in counts.values()):
        raise ContractError(f"{name} cannot contain negative counts")
    return counts


def _validate_stage_trace(stage: Mapping[str, Any], *, updates: int) -> None:
    trace = _receipt_sequence(stage.get("trace"), name="stage.trace")
    if not trace:
        raise ContractError("every training stage needs a nonempty optimization trace")
    previous = 0
    covered = 0
    for entry in trace:
        row = _receipt_mapping(entry, name="stage.trace entry")
        update = _scalar_int(row.get("update"), name="stage.trace.update")
        window = _scalar_int(row.get("window_updates"), name="stage.trace.window_updates")
        means = _receipt_mapping(row.get("mean"), name="stage.trace.mean")
        if (
            update <= previous
            or window < 1
            or any(not math.isfinite(float(value)) for value in means.values())
        ):
            raise ContractError("training trace is non-monotonic or non-finite")
        previous = update
        covered += window
    if previous != updates or covered != updates:
        raise ContractError("training trace does not cover the fixed update budget")


def _validate_sampler_receipt(
    value: Any,
    *,
    updates: int,
    sampling_seed: int,
    registered_groups: int,
    static_sources: Sequence[str] | None,
    dagger_round: int | None,
) -> None:
    sampling = _receipt_mapping(value, name="stage.sampling")
    root_passes = updates // 64
    expected = {
        "sampling_seed": sampling_seed,
        "updates": updates,
        "root_batch_size": 64,
        "rows_per_batch": 128,
        "distinct_base_roots_per_batch": 64,
        "batches_per_complete_root_pass": 64,
        "complete_root_passes": root_passes,
        "one_level_or_source_group_per_selected_root": True,
        "target_twins_kept_together": True,
        "replacement_within_per_root_group_cycle": False,
        "unique_base_roots_exposed": 4096,
        "base_root_exposure_min": root_passes,
        "base_root_exposure_max": root_passes,
        "registered_groups": registered_groups,
        "target_weighting": "green=p_green(context), blue=1-p_green(context)",
    }
    if any(sampling.get(key) != expected_value for key, expected_value in expected.items()):
        raise ContractError("root-balanced sampler receipt differs from the registered schedule")
    unique_groups = _scalar_int(
        sampling.get("unique_groups_exposed"), name="sampling.unique_groups_exposed"
    )
    zero_groups = _scalar_int(
        sampling.get("zero_exposure_groups"), name="sampling.zero_exposure_groups"
    )
    minimum = _scalar_int(
        sampling.get("group_exposure_min_including_zero"),
        name="sampling.group_exposure_min_including_zero",
    )
    maximum = _scalar_int(sampling.get("group_exposure_max"), name="sampling.group_exposure_max")
    if unique_groups + zero_groups != registered_groups or minimum < 0 or maximum < minimum:
        raise ContractError("sampler group-exposure accounting is inconsistent")
    available_min = _scalar_int(
        sampling.get("available_groups_per_root_min"),
        name="sampling.available_groups_per_root_min",
    )
    available_max = _scalar_int(
        sampling.get("available_groups_per_root_max"),
        name="sampling.available_groups_per_root_max",
    )
    if static_sources is not None:
        if (
            available_min != 25
            or available_max != 25
            or unique_groups != registered_groups
            or zero_groups != 0
            or minimum != 5
            or maximum != 6
        ):
            raise ContractError("static stage did not expose every source-level group 5 or 6 times")
        source_exposures = _receipt_mapping(
            sampling.get("trajectory_sources_group_exposures"),
            name="sampling.trajectory_sources_group_exposures",
        )
        level_exposures = _receipt_mapping(
            sampling.get("level_indices_group_exposures"),
            name="sampling.level_indices_group_exposures",
        )
        if set(source_exposures) != {repr(source) for source in static_sources} or set(
            level_exposures
        ) != {repr(level) for level in range(1, 6)}:
            raise ContractError("static sampler receipt omits a source or level")
        for exposure, name in (
            (source_exposures, "source"),
            (level_exposures, "level"),
        ):
            counts = [
                _scalar_int(count, name=f"sampling.{name}_exposure") for count in exposure.values()
            ]
            if any(count < 1 for count in counts) or sum(counts) != updates * 64:
                raise ContractError(f"static sampler {name} exposure is incomplete")
    else:
        if (
            dagger_round is None
            or available_min < dagger_round
            or available_max > dagger_round * 5
            or available_max < available_min
        ):
            raise ContractError("DAgger aggregate exposes an impossible reached-group range")
    weighted = _receipt_mapping(
        sampling.get("context_prior_weighted_target_exposures"),
        name="sampling.context_prior_weighted_target_exposures",
    )
    if set(weighted) != {"green", "blue"} or any(
        not math.isfinite(float(value)) or float(value) < 0 for value in weighted.values()
    ):
        raise ContractError("sampler lacks finite context-weighted twin exposure")
    if not math.isclose(
        sum(float(value) for value in weighted.values()),
        updates * 64,
        abs_tol=1e-5,
    ):
        raise ContractError("context-weighted twin exposure does not equal root exposure")
    strata = _receipt_mapping(
        sampling.get("stratum_root_exposures"), name="sampling.stratum_root_exposures"
    )
    stratum_counts = [
        _scalar_int(count, name="sampling.stratum_root_exposure") for count in strata.values()
    ]
    if (
        not stratum_counts
        or any(count < 1 for count in stratum_counts)
        or sum(stratum_counts) != updates * 64
    ):
        raise ContractError("sampler stratum exposure does not equal root exposure")


def _validate_collection_receipt(
    value: Any,
    *,
    round_index: int,
    training: Mapping[str, Any],
) -> dict[str, Any]:
    receipt = _receipt_mapping(value, name="dagger collection")
    dagger = training["stages"][STAGE_DAGGER]
    levels = int(dagger["levels_per_rollout"])
    expected = {
        "round": round_index,
        "complete_rollouts": True,
        "root_count": int(dagger["rollout_roots_per_round"]),
        "target_twins_per_root": int(dagger["target_twins_per_root"]),
        "levels_per_rollout": levels,
        "level_progression": dagger["level_progression"],
        "unreached_levels_materialized": False,
        "teacher_queried_on_every_student_state": True,
        "teacher_q_semantics": "negative_expected_remaining_real_primitive_actions",
        "teacher_direction": "argmax",
        "candidate_successor_mode": PREDICTED_SUCCESSOR_MODE,
        "real_event_source": EXECUTED_REAL_EVENT_SOURCE,
        "test_time_parameter_updates": False,
        "all_roots_have_paired_l1": True,
        "all_reached_levels_are_contiguous_prefixes": True,
    }
    if any(receipt.get(key) != expected_value for key, expected_value in expected.items()):
        raise ContractError("DAgger paired-prefix collection receipt changed")
    attempted = _receipt_level_counts(
        receipt.get("paired_groups_by_level"),
        name="paired_groups_by_level",
        maximum_levels=levels,
    )
    successes = _receipt_level_counts(
        receipt.get("joint_successes_by_level"),
        name="joint_successes_by_level",
        maximum_levels=levels,
    )
    failures = _receipt_level_counts(
        receipt.get("joint_failures_by_level"),
        name="joint_failures_by_level",
        maximum_levels=levels,
    )
    prefixes = _receipt_level_counts(
        receipt.get("roots_by_reached_prefix_length"),
        name="roots_by_reached_prefix_length",
        maximum_levels=levels,
    )
    root_count = int(dagger["rollout_roots_per_round"])
    if (
        attempted[1] != root_count
        or any(successes[level] + failures[level] != attempted[level] for level in attempted)
        or any(attempted[level + 1] != successes[level] for level in range(1, levels))
        or any(prefixes[level] != failures[level] for level in range(1, levels))
        or prefixes[levels] != attempted[levels]
        or sum(prefixes.values()) != root_count
    ):
        raise ContractError("DAgger reach/success/fail-stop counts are not conserved")
    groups = sum(attempted.values())
    if receipt.get("sampling_groups") != groups or receipt.get("dataset_rows") != groups * int(
        dagger["target_twins_per_root"]
    ):
        raise ContractError("DAgger collection rows do not match its paired reached groups")
    storage = _validate_dagger_storage_receipt(
        receipt.get("storage_contract"),
        root_count=root_count,
        dataset_rows=groups * int(dagger["target_twins_per_root"]),
        student_state_sha256=None,
    )
    if receipt.get("storage_receipt") != storage:
        raise ContractError("DAgger raw and validated storage receipts disagree")
    return {"groups": groups, "storage": storage}


def validate_final_training_receipt(
    value: Any,
    *,
    config: Mapping[str, Any],
    seed: int,
    source_seed: int,
    source_hashes: Mapping[str, str],
    final_state_sha256: str,
    data_identity: Mapping[str, Any],
    feature_cache_receipt: Mapping[str, Any],
    storage_receipt: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Bind a checkpoint to the complete fixed V4 optimization exposure."""

    training = _registered_training(config)
    receipt = _receipt_mapping(value, name="training_receipt")
    final_state_sha256 = _sha256_text(final_state_sha256, name="final_metaexplorer_state_sha256")
    for name, digest in source_hashes.items():
        _sha256_text(digest, name=f"frozen source state {name}")
    total_updates = int(training["total_optimizer_updates_per_seed"])
    expected = {
        "seed": int(seed),
        "source_seed": int(source_seed),
        "optimizer": "AdamW",
        "learning_rate": float(training["learning_rate"]),
        "weight_decay": float(training["weight_decay"]),
        "learning_rate_schedule": "constant",
        "warmup_updates": 0,
        "optimizer_state_continuous_across_all_stages_and_dagger_rounds": True,
        "candidate_successor_mode": PREDICTED_SUCCESSOR_MODE,
        "real_event_source": EXECUTED_REAL_EVENT_SOURCE,
        "teacher_q_semantics": "negative_expected_remaining_real_primitive_actions",
        "student_intent_q_semantics": "larger_is_better_preference_logits",
        "absolute_expected_action_calibration_claimed": False,
        "checkpoint_selection": "fixed final registered update only",
        "ppo_or_policy_gradient": False,
        "test_time_parameter_updates": False,
        "total_optimizer_updates": total_updates,
        "fixed_final_update": total_updates,
        "final_metaexplorer_state_sha256": final_state_sha256,
        "data_identity_sha256": _canonical_mapping_sha256(data_identity),
        "feature_cache_receipt_sha256": _canonical_mapping_sha256(feature_cache_receipt),
        "storage_receipt_sha256": _canonical_mapping_sha256(storage_receipt),
        "frozen_source_state_sha256_before": dict(source_hashes),
        "frozen_source_state_sha256_after": dict(source_hashes),
    }
    if any(receipt.get(key) != expected_value for key, expected_value in expected.items()):
        raise ContractError("training receipt is not the fixed final frozen-source run")
    initial_hash = _sha256_text(
        receipt.get("initial_metaexplorer_state_sha256"),
        name="initial_metaexplorer_state_sha256",
    )
    if receipt.get("parameters_changed_from_initialization") is not (
        initial_hash != final_state_sha256
    ):
        raise ContractError(
            "MetaExplorer initialization/final-state change receipt is inconsistent"
        )
    initial_optimizer_hash = _sha256_text(
        receipt.get("initial_optimizer_state_sha256"),
        name="initial_optimizer_state_sha256",
    )
    final_optimizer_hash = _sha256_text(
        receipt.get("final_optimizer_state_sha256"),
        name="final_optimizer_state_sha256",
    )
    trainable_parameter_count = _scalar_int(
        receipt.get("trainable_parameter_count"), name="trainable_parameter_count"
    )
    trainable_parameter_tensor_count = _scalar_int(
        receipt.get("trainable_parameter_tensor_count"),
        name="trainable_parameter_tensor_count",
    )
    if trainable_parameter_count < 1 or trainable_parameter_tensor_count < 1:
        raise ContractError("training receipt has no trainable MetaExplorer parameters")
    workers = _scalar_int(receipt.get("data_loader_workers"), name="data_loader_workers")
    if workers < 0 or (workers > 0 and receipt.get("process_safe_worker_receipts") is not True):
        raise ContractError("multi-worker receipt merging was not proven process-safe")

    collections = _receipt_sequence(
        receipt.get("dagger_collections"), name="training_receipt.dagger_collections"
    )
    rounds = int(training["stages"][STAGE_DAGGER]["rounds"])
    if len(collections) != rounds:
        raise ContractError("training receipt must contain exactly eight DAgger collections")
    cumulative_groups: list[int] = []
    collection_storage: list[Mapping[str, Any]] = []
    running_groups = 0
    for round_index, collection in enumerate(collections, start=1):
        validated_collection = _validate_collection_receipt(
            collection,
            round_index=round_index,
            training=training,
        )
        running_groups += int(validated_collection["groups"])
        collection_storage.append(validated_collection["storage"])
        cumulative_groups.append(running_groups)

    stages = _receipt_sequence(receipt.get("stages"), name="training_receipt.stages")
    if len(stages) != rounds + 2:
        raise ContractError(
            "training receipt must contain two static stages and eight DAgger stages"
        )
    previous_hash = initial_hash
    previous_optimizer_hash = initial_optimizer_hash
    static_sources = training["stages"][STAGE_EVENT_BELIEF]["trajectory_sources"]
    stage_updates = 0
    for stage_index, raw_stage in enumerate(stages):
        stage = _receipt_mapping(raw_stage, name="training stage")
        if stage_index == 0:
            stage_name = STAGE_EVENT_BELIEF
            updates = int(training["stages"][stage_name]["optimizer_updates"])
            sampling_seed = seed + 101
            dagger_round = None
            registered_groups = 4096 * len(static_sources) * 5
            sources: Sequence[str] | None = static_sources
        elif stage_index == 1:
            stage_name = STAGE_TEACHER_IMITATION
            updates = int(training["stages"][stage_name]["optimizer_updates"])
            sampling_seed = seed + 201
            dagger_round = None
            registered_groups = 4096 * len(static_sources) * 5
            sources = static_sources
        else:
            stage_name = STAGE_DAGGER
            dagger_round = stage_index - 1
            updates = int(training["stages"][stage_name]["optimizer_updates_per_round"])
            sampling_seed = seed + 300 + dagger_round
            registered_groups = cumulative_groups[dagger_round - 1]
            sources = None
        if (
            stage.get("stage") != stage_name
            or stage.get("optimizer_updates") != updates
            or stage.get("optimizer_update_start") != stage_updates
            or stage.get("optimizer_update_end") != stage_updates + updates
            or stage.get("optimizer_state_continued_from_previous_stage") is not (stage_updates > 0)
            or stage.get("optimizer_state_sha256_before") != previous_optimizer_hash
            or stage.get("optimizer_trainable_scalar_count") != trainable_parameter_count
            or stage.get("optimizer_parameter_tensor_count") != trainable_parameter_tensor_count
            or stage.get("optimizer_initialized_parameter_tensor_count_before")
            != (0 if stage_updates == 0 else trainable_parameter_tensor_count)
            or stage.get("optimizer_initialized_parameter_tensor_count_after")
            != trainable_parameter_tensor_count
            or stage.get("optimizer_step_min_before")
            != (None if stage_updates == 0 else stage_updates)
            or stage.get("optimizer_step_max_before")
            != (None if stage_updates == 0 else stage_updates)
            or stage.get("optimizer_step_min_after") != stage_updates + updates
            or stage.get("optimizer_step_max_after") != stage_updates + updates
            or float(stage.get("learning_rate", float("nan"))) != float(training["learning_rate"])
            or float(stage.get("weight_decay", float("nan"))) != float(training["weight_decay"])
            or stage.get("learning_rate_schedule") != "constant"
            or stage.get("warmup_updates") != 0
            or stage.get("candidate_successor_mode") != PREDICTED_SUCCESSOR_MODE
            or stage.get("real_event_source") != EXECUTED_REAL_EVENT_SOURCE
            or stage.get("checkpoint_selected_from_stage") is not False
            or stage.get("model_state_sha256_before") != previous_hash
        ):
            raise ContractError("training stages are missing, reordered or not hash-chained")
        optimizer_after_hash = _sha256_text(
            stage.get("optimizer_state_sha256_after"),
            name="stage.optimizer_state_sha256_after",
        )
        after_hash = _sha256_text(
            stage.get("model_state_sha256_after"),
            name="stage.model_state_sha256_after",
        )
        if dagger_round is not None and (
            stage.get("dagger_round") != dagger_round
            or stage.get("aggregate_rounds") != dagger_round
            or collection_storage[dagger_round - 1].get("student_state_sha256") != previous_hash
        ):
            raise ContractError("DAgger optimization stages are not in registered round order")
        dataset = _receipt_mapping(stage.get("dataset"), name="stage.dataset")
        if (
            dataset.get("rows") != registered_groups * 2
            or dataset.get("unique_base_roots") != 4096
            or dataset.get("unique_root_level_or_source_groups") != registered_groups
        ):
            raise ContractError("training stage dataset receipt changed its root/group denominator")
        _validate_sampler_receipt(
            stage.get("sampling"),
            updates=updates,
            sampling_seed=sampling_seed,
            registered_groups=registered_groups,
            static_sources=sources,
            dagger_round=dagger_round,
        )
        _validate_stage_trace(stage, updates=updates)
        if sources is not None:
            coverage = _receipt_mapping(
                stage.get("registered_static_coverage"),
                name="stage.registered_static_coverage",
            )
            expected_coverage = {
                "base_roots": 4096,
                "trajectory_sources": list(static_sources),
                "levels_per_root": 5,
                "root_source_level_groups": registered_groups,
                "target_twins_per_group": 2,
                "dataset_rows": registered_groups * 2,
                "complete_registered_grid": True,
            }
            if dict(coverage) != expected_coverage:
                raise ContractError("static stage lacks the complete registered source grid")
        previous_hash = after_hash
        previous_optimizer_hash = optimizer_after_hash
        stage_updates += updates
    if (
        stage_updates != total_updates
        or previous_hash != final_state_sha256
        or previous_optimizer_hash != final_optimizer_hash
        or storage_receipt.get("artifact_count")
        != sum(len(item["artifacts"]) for item in collection_storage)
    ):
        raise ContractError("training stage chain does not terminate at the fixed final update")
    return receipt


def _make_checkpoint(
    *,
    config: Mapping[str, Any],
    seed: int,
    source_identity: Mapping[str, Any],
    source_seed: int,
    source_guard: FrozenSourceGuard,
    model: MetaExplorer,
    training_receipt: Mapping[str, Any],
    data_identity: Mapping[str, Any],
    feature_cache_receipt: Mapping[str, Any],
    storage_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    frozen_after = source_guard.assert_unchanged()
    meta_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    meta_hash = state_dict_sha256(meta_state)
    validate_final_training_receipt(
        training_receipt,
        config=config,
        seed=seed,
        source_seed=source_seed,
        source_hashes=frozen_after,
        final_state_sha256=meta_hash,
        data_identity=data_identity,
        feature_cache_receipt=feature_cache_receipt,
        storage_receipt=storage_receipt,
    )
    return {
        "checkpoint_schema": V4_CHECKPOINT_SCHEMA,
        "protocol_id": config["protocol_id"],
        "seed": seed,
        "scientific_config_sha256": scientific_config_sha256(config),
        "model_config": dict(config["metaexplorer"]),
        "training_config": dict(config["training"]),
        "checkpoint_selection": config["training"]["checkpoint_selection"],
        "test_time_parameter_updates": False,
        "data_identity": dict(data_identity),
        "source_seed": source_seed,
        "source_identity": dict(source_identity),
        "frozen_source_state_sha256_before": dict(source_guard.state_sha256),
        "frozen_source_state_sha256_after": frozen_after,
        "model_identity": metaexplorer_identity(model),
        "metaexplorer_state_sha256": meta_hash,
        "metaexplorer": meta_state,
        "training_feature_cache_receipt": dict(feature_cache_receipt),
        "training_storage_receipt": dict(storage_receipt),
        "training_receipt_sha256": _canonical_mapping_sha256(training_receipt),
        "training_receipt": dict(training_receipt),
    }


def train_seed(
    *,
    config: Mapping[str, Any],
    seed: int,
    data_provider: TrainingDataProvider,
    data_identity: Mapping[str, Any],
    frozen_source: FrozenSeedSource,
    device: torch.device,
    collate_fn: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] = (
        collate_metaexplorer_batch
    ),
    data_loader_workers: int = 0,
) -> tuple[MetaExplorer, dict[str, Any]]:
    training = _registered_training(config)
    bound_data_identity = validate_training_data_identity(data_identity, config=config)
    if (
        data_loader_workers > 0
        and getattr(data_provider, "process_safe_worker_receipts", False) is not True
    ):
        raise ContractError(
            "multi-worker loading requires a provider with process-safe cache/receipt merging"
        )
    if seed not in training["seeds"]:
        raise ContractError("requested seed is outside the registered V4 seed grid")
    source_seed = _validate_source_identity(frozen_source.identity, v4_seed=seed, config=config)
    required_modules = {"predictor", "t7_reader", "dual_value", "history_belief_head"}
    if not required_modules.issubset(frozen_source.modules):
        raise ContractError("frozen source bundle lacks a V3.3 module")
    source_guard = FrozenSourceGuard.capture(frozen_source.modules)
    identity_hashes = frozen_source.identity["state_sha256"]
    if any(source_guard.state_sha256[name] != identity_hashes[name] for name in required_modules):
        raise ContractError("live frozen V3.3 modules differ from their source identity")

    _seed_everything(seed)
    model = MetaExplorer(config["metaexplorer"]).to(device)
    initial_metaexplorer_state_sha256 = state_dict_sha256(model.state_dict())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    expected = {id(parameter) for parameter in model.parameters()}
    if optimized != expected or any(
        not parameter.requires_grad for parameter in model.parameters()
    ):
        raise ContractError(
            "optimizer must contain exactly all three trainable MetaExplorer modules"
        )
    initial_optimizer_receipt = _optimizer_runtime_receipt(
        optimizer,
        model,
        expected_update=0,
        training_config=training,
    )

    receipt: dict[str, Any] = {
        "seed": seed,
        "source_seed": source_seed,
        "optimizer": "AdamW",
        "learning_rate": float(training["learning_rate"]),
        "weight_decay": float(training["weight_decay"]),
        "learning_rate_schedule": training["learning_rate_schedule"],
        "warmup_updates": int(training["warmup_updates"]),
        "optimizer_state_continuous_across_all_stages_and_dagger_rounds": training[
            "optimizer_state_continuous_across_all_stages_and_dagger_rounds"
        ],
        "initial_optimizer_state_sha256": initial_optimizer_receipt["state_sha256"],
        "candidate_successor_mode": training["candidate_successor_mode"],
        "real_event_source": training["real_event_source"],
        "teacher_q_semantics": "negative_expected_remaining_real_primitive_actions",
        "student_intent_q_semantics": "larger_is_better_preference_logits",
        "absolute_expected_action_calibration_claimed": False,
        "initial_metaexplorer_state_sha256": initial_metaexplorer_state_sha256,
        "checkpoint_selection": "fixed final registered update only",
        "ppo_or_policy_gradient": False,
        "test_time_parameter_updates": False,
        "data_loader_workers": data_loader_workers,
        "process_safe_worker_receipts": data_loader_workers == 0
        or getattr(data_provider, "process_safe_worker_receipts", False) is True,
        "stages": [],
        "dagger_collections": [],
    }
    global_updates = 0
    event_data = data_provider.static_dataset(STAGE_EVENT_BELIEF, seed)
    train_roots = int(config["data"]["splits"]["train"]["root_count"])
    levels_per_root = int(config["task"]["levels_per_root"])
    event_coverage = _validate_static_grid(
        event_data,
        stage=STAGE_EVENT_BELIEF,
        stage_config=training["stages"][STAGE_EVENT_BELIEF],
        expected_roots=train_roots,
        levels_per_root=levels_per_root,
    )
    event_updates = int(training["stages"][STAGE_EVENT_BELIEF]["optimizer_updates"])
    event_stage_receipt = _fit_fixed_updates(
        model,
        optimizer,
        event_data,
        stage=STAGE_EVENT_BELIEF,
        updates=event_updates,
        optimizer_update_start=global_updates,
        root_batch_size=int(training["root_batch_size"]),
        sampling_seed=seed + 101,
        device=device,
        collate_fn=collate_fn,
        training_config=training,
        data_loader_workers=data_loader_workers,
    )
    event_stage_receipt["registered_static_coverage"] = event_coverage
    receipt["stages"].append(event_stage_receipt)
    global_updates += event_updates
    del event_data
    source_guard.assert_unchanged()

    imitation_data = data_provider.static_dataset(STAGE_TEACHER_IMITATION, seed)
    imitation_coverage = _validate_static_grid(
        imitation_data,
        stage=STAGE_TEACHER_IMITATION,
        stage_config=training["stages"][STAGE_TEACHER_IMITATION],
        expected_roots=train_roots,
        levels_per_root=levels_per_root,
    )
    imitation_updates = int(training["stages"][STAGE_TEACHER_IMITATION]["optimizer_updates"])
    imitation_stage_receipt = _fit_fixed_updates(
        model,
        optimizer,
        imitation_data,
        stage=STAGE_TEACHER_IMITATION,
        updates=imitation_updates,
        optimizer_update_start=global_updates,
        root_batch_size=int(training["root_batch_size"]),
        sampling_seed=seed + 201,
        device=device,
        collate_fn=collate_fn,
        training_config=training,
        data_loader_workers=data_loader_workers,
    )
    imitation_stage_receipt["registered_static_coverage"] = imitation_coverage
    receipt["stages"].append(imitation_stage_receipt)
    global_updates += imitation_updates
    del imitation_data
    source_guard.assert_unchanged()

    collected: list[Any] = []
    dagger = training["stages"][STAGE_DAGGER]
    for round_index in range(1, int(dagger["rounds"]) + 1):
        model.eval()
        before_collection = state_dict_sha256(model.state_dict())
        with torch.no_grad():
            round_data, raw_collection_receipt = data_provider.collect_dagger(
                model,
                seed,
                round_index,
                device,
            )
        after_collection = state_dict_sha256(model.state_dict())
        if after_collection != before_collection:
            raise ContractError("DAgger collection changed MetaExplorer parameters")
        collection_receipt = _validate_dagger_collection(
            round_data,
            raw_collection_receipt,
            round_index=round_index,
            training_config=training,
            student_state_sha256=before_collection,
        )
        receipt["dagger_collections"].append(collection_receipt)
        collected.append(round_data)
        aggregate = MetaDatasetAggregate(collected)
        round_updates = int(dagger["optimizer_updates_per_round"])
        stage_receipt = _fit_fixed_updates(
            model,
            optimizer,
            aggregate,
            stage=STAGE_DAGGER,
            updates=round_updates,
            optimizer_update_start=global_updates,
            root_batch_size=int(training["root_batch_size"]),
            sampling_seed=seed + 300 + round_index,
            device=device,
            collate_fn=collate_fn,
            training_config=training,
            data_loader_workers=data_loader_workers,
        )
        stage_receipt["dagger_round"] = round_index
        stage_receipt["aggregate_rounds"] = round_index
        receipt["stages"].append(stage_receipt)
        global_updates += round_updates
        source_guard.assert_unchanged()
    if global_updates != int(training["total_optimizer_updates_per_seed"]):
        raise ContractError("training did not execute exactly 32,768 optimizer updates")
    receipt["total_optimizer_updates"] = global_updates
    receipt["fixed_final_update"] = global_updates
    receipt["trainable_parameter_count"] = parameter_count(model, trainable_only=True)
    receipt["trainable_parameter_tensor_count"] = sum(1 for _ in model.parameters())
    final_optimizer_receipt = _optimizer_runtime_receipt(
        optimizer,
        model,
        expected_update=global_updates,
        training_config=training,
    )
    receipt["final_optimizer_state_sha256"] = final_optimizer_receipt["state_sha256"]
    receipt["final_metaexplorer_state_sha256"] = state_dict_sha256(model.state_dict())
    receipt["parameters_changed_from_initialization"] = (
        receipt["final_metaexplorer_state_sha256"] != receipt["initial_metaexplorer_state_sha256"]
    )
    receipt["frozen_source_state_sha256_before"] = dict(source_guard.state_sha256)
    receipt["frozen_source_state_sha256_after"] = source_guard.assert_unchanged()
    cache_receipts = data_provider.final_cache_receipts()
    if not isinstance(cache_receipts, Mapping) or seed not in cache_receipts:
        raise ContractError("training provider lacks this seed's final feature-cache receipt")
    feature_cache_receipt = validate_feature_cache_receipt(
        cache_receipts[seed],
        source_identity=frozen_source.identity,
        source_seed=source_seed,
    )
    storage_receipt = validate_training_storage_receipt(
        data_provider.storage_receipt(seed), training_seed=seed
    )
    receipt["data_identity_sha256"] = _canonical_mapping_sha256(bound_data_identity)
    receipt["feature_cache_receipt_sha256"] = _canonical_mapping_sha256(feature_cache_receipt)
    receipt["storage_receipt_sha256"] = _canonical_mapping_sha256(storage_receipt)
    return model, _make_checkpoint(
        config=config,
        seed=seed,
        source_identity=frozen_source.identity,
        source_seed=source_seed,
        source_guard=source_guard,
        model=model,
        training_receipt=receipt,
        data_identity=bound_data_identity,
        feature_cache_receipt=feature_cache_receipt,
        storage_receipt=storage_receipt,
    )


def train_all(
    *,
    config: Mapping[str, Any],
    data_provider: TrainingDataProvider,
    data_identity: Mapping[str, Any],
    frozen_sources: Mapping[int, FrozenSeedSource],
    output_dir: str | Path,
    device: str,
    collate_fn: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]] = (
        collate_metaexplorer_batch
    ),
    data_loader_workers: int = 0,
) -> dict[str, Any]:
    training = _registered_training(config)
    bound_data_identity = validate_training_data_identity(data_identity, config=config)
    seeds = [int(seed) for seed in training["seeds"]]
    if set(frozen_sources) != set(seeds):
        raise ContractError("frozen source bundle must cover the five registered V4 seeds")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    report: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "checkpoint_schema": V4_CHECKPOINT_SCHEMA,
        "checkpoint_selection": config["training"]["checkpoint_selection"],
        "candidate_successor_mode": training["candidate_successor_mode"],
        "real_event_source": training["real_event_source"],
        "student_intent_q_semantics": "larger_is_better_preference_logits",
        "absolute_expected_action_calibration_claimed": False,
        "trainable_modules": list(config["metaexplorer"]["trainable_modules"]),
        "frozen_source": "V-JEPA/T7/V3.3 History/Predictor/DualValue/cycle-aware",
        "test_time_parameter_updates": False,
        "data_loader_workers": data_loader_workers,
        "data_identity": bound_data_identity,
        "seeds": {},
    }
    for seed in seeds:
        _model, checkpoint = train_seed(
            config=config,
            seed=seed,
            data_provider=data_provider,
            data_identity=data_identity,
            frozen_source=frozen_sources[seed],
            device=torch_device,
            collate_fn=collate_fn,
            data_loader_workers=data_loader_workers,
        )
        path = destination / f"seed_{seed}.pt"
        torch.save(checkpoint, path)
        report["seeds"][str(seed)] = {
            "checkpoint": str(path.resolve()),
            "checkpoint_file_sha256": _file_sha256(path),
            "source_seed": checkpoint["source_seed"],
            "metaexplorer_state_sha256": checkpoint["metaexplorer_state_sha256"],
            "training_receipt_sha256": checkpoint["training_receipt_sha256"],
            "total_optimizer_updates": checkpoint["training_receipt"]["total_optimizer_updates"],
            "training_stages": checkpoint["training_receipt"]["stages"],
            "dagger_collections": checkpoint["training_receipt"]["dagger_collections"],
            "training_feature_cache_receipt": checkpoint["training_feature_cache_receipt"],
            "training_storage_receipt": checkpoint["training_storage_receipt"],
            "frozen_source_state_sha256_before": checkpoint["frozen_source_state_sha256_before"],
            "frozen_source_state_sha256_after": checkpoint["frozen_source_state_sha256_after"],
        }
    (destination / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def load_metaexplorer_checkpoint(
    payload: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    seed: int,
    source_identity: Mapping[str, Any],
    data_identity: Mapping[str, Any],
    device: torch.device,
) -> MetaExplorer:
    bound_data_identity = validate_training_data_identity(data_identity, config=config)
    source_seed = _validate_source_identity(source_identity, v4_seed=seed, config=config)
    source_hashes = dict(source_identity["state_sha256"])
    expected = {
        "checkpoint_schema": V4_CHECKPOINT_SCHEMA,
        "protocol_id": config["protocol_id"],
        "seed": int(seed),
        "scientific_config_sha256": scientific_config_sha256(config),
        "model_config": config["metaexplorer"],
        "training_config": config["training"],
        "checkpoint_selection": config["training"]["checkpoint_selection"],
        "test_time_parameter_updates": False,
        "data_identity": bound_data_identity,
        "source_seed": source_seed,
        "source_identity": dict(source_identity),
        "frozen_source_state_sha256_before": source_hashes,
        "frozen_source_state_sha256_after": source_hashes,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ContractError("V4 MetaExplorer checkpoint identity differs")
    state = payload.get("metaexplorer")
    if not isinstance(state, Mapping) or not state:
        raise ContractError("V4 checkpoint lacks MetaExplorer state")
    if state_dict_sha256(state) != payload.get("metaexplorer_state_sha256"):
        raise ContractError("V4 MetaExplorer state hash differs")
    feature_cache_receipt = validate_feature_cache_receipt(
        payload.get("training_feature_cache_receipt"),
        source_identity=source_identity,
        source_seed=source_seed,
    )
    storage_receipt = validate_training_storage_receipt(
        payload.get("training_storage_receipt"), training_seed=seed
    )
    if payload.get("training_receipt_sha256") != _canonical_mapping_sha256(
        _receipt_mapping(payload.get("training_receipt"), name="training_receipt")
    ):
        raise ContractError("V4 training receipt content hash differs")
    validate_final_training_receipt(
        payload.get("training_receipt"),
        config=config,
        seed=seed,
        source_seed=source_seed,
        source_hashes=source_hashes,
        final_state_sha256=str(payload["metaexplorer_state_sha256"]),
        data_identity=bound_data_identity,
        feature_cache_receipt=feature_cache_receipt,
        storage_receipt=storage_receipt,
    )
    model = MetaExplorer(config["metaexplorer"]).to(device)
    model.load_state_dict(state, strict=True)  # type: ignore[arg-type]
    model.eval().requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ContractError("test-time MetaExplorer remained trainable")
    if payload.get("model_identity") != metaexplorer_identity(model):
        raise ContractError("V4 MetaExplorer architecture identity differs")
    _finite_model(model)
    return model
