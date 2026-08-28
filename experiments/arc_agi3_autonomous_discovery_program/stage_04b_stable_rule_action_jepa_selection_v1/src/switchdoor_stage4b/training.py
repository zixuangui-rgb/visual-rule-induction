"""Atomic, scheduler-friendly training jobs for the registered Stage 4B matrix."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from switchdoor_stage4.config import scientific_config_sha256 as upstream_config_sha256
from switchdoor_stage4.data import (
    data_paths as upstream_paths,
)
from switchdoor_stage4.data import (
    model_row,
    read_jsonl,
    require_dataset_receipt,
)
from switchdoor_stage4.encoder import load_latent, require_latent_receipt
from switchdoor_stage4.training import balanced_schedule
from torch import nn

from .config import LEARNED_ARMS, load_config, predictor_candidate, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    read_json,
)
from .design import Job
from .model import (
    DirectPolicy,
    build_predictor,
    build_readout,
    parameter_count,
    state_dict_sha256,
)
from .population import artifact_paths


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _training_rows(upstream_artifact_root: str | Path) -> list[dict[str, Any]]:
    require_dataset_receipt("train", upstream_artifact_root)
    require_latent_receipt("train", upstream_artifact_root)
    rows = read_jsonl(upstream_paths(upstream_artifact_root)["transitions"] / "train.jsonl")
    if len(rows) != 15_360:
        raise ContractError("upstream Stage 4 train denominator changed")
    return rows


class _Latents:
    def __init__(self, artifact_root: str | Path) -> None:
        self.artifact_root = Path(artifact_root)
        self.cache: dict[str, np.ndarray] = {}

    def get(self, identity: str) -> np.ndarray:
        if identity not in self.cache:
            self.cache[identity] = load_latent(identity, self.artifact_root)
        return self.cache[identity]


def _rule_pairs(rows: list[dict[str, Any]]) -> tuple[tuple[dict[str, Any], dict[str, Any]], ...]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["pair_id"])].append(row)
    result = []
    for pair_id in sorted(groups):
        pair = groups[pair_id]
        if len(pair) != 2 or {str(row["mapping"]) for row in pair} != {
            "same_color",
            "cross_color",
        }:
            raise ContractError(f"incomplete upstream rule pair: {pair_id}")
        ordered = sorted(pair, key=lambda row: 0 if row["mapping"] == "same_color" else 1)
        same, cross = ordered
        for key in ("current_frame_id", "action_index", "root_id", "visual_twin", "context_id"):
            if same[key] != cross[key]:
                raise ContractError(f"rule pair differs in {key}: {pair_id}")
        result.append((same, cross))
    if len(result) != 7_680:
        raise ContractError("upstream train rule-pair denominator changed")
    return tuple(result)


def _unique_successors(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    by_frame: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = str(row["next_frame_id"])
        prior = by_frame.get(identity)
        if prior is not None and int(prior["robust_remaining_distance"]) != int(
            row["robust_remaining_distance"]
        ):
            raise ContractError("one successor frame has conflicting robust-distance targets")
        by_frame[identity] = row
    if not by_frame:
        raise ContractError("train data contains no successor frames")
    return tuple(by_frame[key] for key in sorted(by_frame))


def _decision_cells(rows: list[dict[str, Any]]) -> tuple[tuple[dict[str, Any], ...], ...]:
    groups: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if bool(row["decision"]):
            groups[
                (
                    str(row["root_id"]),
                    int(row["visual_twin"]),
                    str(row["mapping"]),
                    str(row["context_id"]),
                )
            ].append(row)
    cells = []
    for key in sorted(groups):
        ordered = tuple(sorted(groups[key], key=lambda row: int(row["action_index"])))
        if [int(row["action_index"]) for row in ordered] != list(range(5)):
            raise ContractError("decision cell does not contain the registered five actions")
        if len({str(row["current_frame_id"]) for row in ordered}) != 1:
            raise ContractError("decision cell has multiple current observations")
        gold = {str(row["gold_action"]) for row in ordered}
        if len(gold) != 1 or next(iter(gold)) == "None":
            raise ContractError("decision cell lacks one unique gold action")
        cells.append(ordered)
    if len(cells) != 1_280:
        raise ContractError("upstream train decision-cell denominator changed")
    return tuple(cells)


def _training_scale_receipt(upstream_artifact_root: str | Path) -> dict[str, Any]:
    rows = _training_rows(upstream_artifact_root)
    pairs = _rule_pairs(rows)
    latents = _Latents(upstream_artifact_root)
    residual_squared = 0.0
    residual_elements = 0
    for row in rows:
        current = latents.get(str(row["current_frame_id"])).astype(np.float32)
        future = latents.get(str(row["next_frame_id"])).astype(np.float32)
        delta = future - current
        if np.any(delta != 0):
            residual_squared += float(np.square(delta, dtype=np.float64).sum())
            residual_elements += int(delta.size)
    residual_rms = math.sqrt(residual_squared / residual_elements) if residual_elements else 0.0

    delta_squared = 0.0
    delta_elements = 0
    informative_pairs = 0
    for same, cross in pairs:
        if not bool(same["informative_rule_twin"]):
            continue
        same_next = latents.get(str(same["next_frame_id"])).astype(np.float32)
        cross_next = latents.get(str(cross["next_frame_id"])).astype(np.float32)
        delta = same_next - cross_next
        delta_squared += float(np.square(delta, dtype=np.float64).sum())
        delta_elements += int(delta.size)
        informative_pairs += 1
    delta_rms = math.sqrt(delta_squared / delta_elements) if delta_elements else 0.0

    distances = np.asarray(
        [int(row["robust_remaining_distance"]) for row in _unique_successors(rows)],
        dtype=np.float64,
    )
    distance_mean = float(distances.mean())
    distance_std = float(distances.std(ddof=0))
    if not all(
        math.isfinite(value) and value > 0 for value in (residual_rms, delta_rms, distance_std)
    ):
        raise ContractError("one or more train-only normalization scales are invalid")
    return {
        "schema": "switchdoor-stage4b-training-scales-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "upstream_scientific_config_sha256": upstream_config_sha256(),
        "train_dataset_receipt_sha256": file_sha256(
            upstream_paths(upstream_artifact_root)["audits"] / "dataset_train.json"
        ),
        "train_latent_receipt_sha256": file_sha256(
            upstream_paths(upstream_artifact_root)["audits"] / "latent_cache_train.json"
        ),
        "train_rows": len(rows),
        "train_rule_pairs": len(pairs),
        "informative_rule_pairs": informative_pairs,
        "residual_rms": residual_rms,
        "rule_delta_rms": delta_rms,
        "robust_distance_mean": distance_mean,
        "robust_distance_std": distance_std,
        "statistics_use_train_only": True,
    }


def compute_training_scales(
    upstream_artifact_root: str | Path, output_path: str | Path
) -> dict[str, Any]:
    receipt = _training_scale_receipt(upstream_artifact_root)
    destination = Path(output_path)
    if destination.exists():
        raise ContractError("refusing to overwrite training-scale receipt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


def require_training_scales(
    path: str | Path,
    *,
    upstream_artifact_root: str | Path | None = None,
    recompute: bool = False,
) -> dict[str, Any]:
    receipt = read_json(path)
    if (
        receipt.get("schema") != "switchdoor-stage4b-training-scales-v1"
        or receipt.get("protocol_id") != load_config()["protocol_id"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or receipt.get("upstream_scientific_config_sha256") != upstream_config_sha256()
        or receipt.get("train_rows") != 15_360
        or receipt.get("train_rule_pairs") != 7_680
        or receipt.get("informative_rule_pairs")
        != load_config()["training"]["informative_rule_pairs"]
        or receipt.get("statistics_use_train_only") is not True
    ):
        raise ContractError("training-scale receipt binding changed")
    for key in ("residual_rms", "rule_delta_rms", "robust_distance_std"):
        value = receipt.get(key)
        if not isinstance(value, (float, int)) or not math.isfinite(float(value)) or value <= 0:
            raise ContractError(f"invalid train-only scale: {key}")
    mean = receipt.get("robust_distance_mean")
    if (
        isinstance(mean, bool)
        or not isinstance(mean, (float, int))
        or not math.isfinite(float(mean))
        or float(mean) < 0
    ):
        raise ContractError("invalid train-only robust-distance mean")
    for key in ("train_dataset_receipt_sha256", "train_latent_receipt_sha256"):
        value = receipt.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ContractError(f"training-scale receipt lacks {key}")
    if upstream_artifact_root is not None:
        paths = upstream_paths(upstream_artifact_root)
        if receipt["train_dataset_receipt_sha256"] != file_sha256(
            paths["audits"] / "dataset_train.json"
        ) or receipt["train_latent_receipt_sha256"] != file_sha256(
            paths["audits"] / "latent_cache_train.json"
        ):
            raise ContractError("training scales are bound to different upstream artifacts")
    if recompute:
        if upstream_artifact_root is None:
            raise ContractError("training-scale recomputation requires the upstream artifacts")
        expected = _training_scale_receipt(upstream_artifact_root)
        if receipt != expected:
            raise ContractError("training-scale statistics do not match the frozen train data")
    result = dict(receipt)
    result["_receipt_sha256"] = file_sha256(path)
    return result


def training_denominators(upstream_artifact_root: str | Path) -> dict[str, int]:
    """Derive every non-predictor training denominator from frozen Stage 4 rows."""

    rows = _training_rows(upstream_artifact_root)
    return {
        "train_rows": len(rows),
        "rule_pairs": len(_rule_pairs(rows)),
        "unique_successor_frames": len(_unique_successors(rows)),
        "decision_cells": len(_decision_cells(rows)),
    }


def expected_training_contract(job: Job, denominators: dict[str, int]) -> tuple[int, int]:
    """Return the registered examples and optimizer steps per epoch for one job."""

    training = load_config()["training"]
    if job.kind == "predictor" and job.candidate_id is not None:
        candidate = predictor_candidate(job.candidate_id)
        if candidate["sampler"] == "stage4_balanced_with_replacement":
            examples = denominators["train_rows"]
            batch_size = int(training["batch_rows"])
        else:
            examples = denominators["rule_pairs"]
            batch_size = int(training["paired_batch_pairs"])
    elif job.kind == "readout" and job.readout_id is not None:
        examples = (
            denominators["decision_cells"]
            if job.readout_id == "V2_five_action_listwise_ce"
            else denominators["unique_successor_frames"]
        )
        batch_size = int(training["batch_rows"])
    elif job.kind == "direct_policy":
        examples = denominators["decision_cells"]
        batch_size = int(training["batch_rows"])
    else:
        raise ContractError("cannot derive a training denominator for an incomplete job")
    return examples, math.ceil(examples / batch_size)


@lru_cache(maxsize=64)
def _expected_schedule_sha_cached(
    schedule_kind: str,
    seed: int,
    epochs: int,
    upstream_artifact_root: str,
    train_dataset_receipt_sha256: str,
) -> str:
    del train_dataset_receipt_sha256
    rows = _training_rows(upstream_artifact_root)
    if schedule_kind == "balanced_rows":
        schedule = balanced_schedule(rows, seed=seed, epochs=epochs)
    elif schedule_kind == "paired_rules":
        schedule = paired_schedule(len(_rule_pairs(rows)), seed=seed, epochs=epochs)
    elif schedule_kind == "unique_successors":
        schedule = natural_schedule(len(_unique_successors(rows)), seed=seed, epochs=epochs)
    elif schedule_kind == "decision_cells":
        schedule = natural_schedule(len(_decision_cells(rows)), seed=seed, epochs=epochs)
    else:  # pragma: no cover - guarded by expected_schedule_sha
        raise ContractError("unknown registered schedule kind")
    return _schedule_sha256(schedule)


def expected_schedule_sha(job: Job, upstream_artifact_root: str | Path) -> str:
    """Recreate the registered full-horizon data order from frozen rows and its seed."""

    if job.kind == "predictor" and job.candidate_id is not None and job.order_seed is not None:
        schedule_kind = (
            "balanced_rows"
            if predictor_candidate(job.candidate_id)["sampler"]
            == "stage4_balanced_with_replacement"
            else "paired_rules"
        )
        seed = int(job.order_seed)
    elif job.kind == "readout" and job.readout_id is not None and job.model_seed is not None:
        schedule_kind = (
            "decision_cells"
            if job.readout_id == "V2_five_action_listwise_ce"
            else "unique_successors"
        )
        seed = int(job.model_seed) + 1_000_003
    elif job.kind == "direct_policy" and job.model_seed is not None:
        schedule_kind = "decision_cells"
        seed = int(job.model_seed) + 2_000_003
    else:
        raise ContractError("cannot derive a schedule for an incomplete job")
    root = str(Path(upstream_artifact_root).resolve())
    receipt_sha = file_sha256(upstream_paths(root)["audits"] / "dataset_train.json")
    return _expected_schedule_sha_cached(
        schedule_kind, seed, int(job.max_epochs), root, receipt_sha
    )


def _row_weights(rows: list[dict[str, Any]]) -> dict[str, float]:
    counts = Counter(
        (str(row["root_id"]), str(row["mapping"]), str(row["transition_kind"])) for row in rows
    )
    raw = {
        str(row["row_id"]): 1.0
        / counts[(str(row["root_id"]), str(row["mapping"]), str(row["transition_kind"]))]
        for row in rows
    }
    mean = float(np.mean(list(raw.values())))
    return {key: value / mean for key, value in raw.items()}


class SingleRowDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict[str, Any]], latent_root: str | Path, arm_id: str) -> None:
        if arm_id not in LEARNED_ARMS:
            raise ContractError("single-row dataset received an unknown arm")
        self.rows = rows
        self.arm_id = arm_id
        self.latents = _Latents(latent_root)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        public = model_row(row, self.arm_id)
        return {
            "current": torch.from_numpy(self.latents.get(str(row["current_frame_id"]))),
            "future": torch.from_numpy(self.latents.get(str(row["next_frame_id"]))),
            "action": torch.tensor(int(public["candidate_action"]), dtype=torch.long),
            "rule": torch.tensor(int(public["typed_rule_condition"]), dtype=torch.long),
        }


class RuleTwinPairDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict[str, Any]], latent_root: str | Path, arm_id: str) -> None:
        if arm_id not in LEARNED_ARMS:
            raise ContractError("pair dataset received an unknown arm")
        self.pairs = _rule_pairs(rows)
        self.latents = _Latents(latent_root)
        self.arm_id = arm_id
        self.weights = _row_weights(rows)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        same, cross = self.pairs[index]
        rules = (0, 1) if self.arm_id == "oracle_rule_jepa" else (2, 2)
        return {
            "current": torch.from_numpy(self.latents.get(str(same["current_frame_id"]))),
            "future": torch.stack(
                (
                    torch.from_numpy(self.latents.get(str(same["next_frame_id"]))),
                    torch.from_numpy(self.latents.get(str(cross["next_frame_id"]))),
                )
            ),
            "action": torch.tensor(int(same["action_index"]), dtype=torch.long),
            "rules": torch.tensor(rules, dtype=torch.long),
            "weights": torch.tensor(
                (self.weights[str(same["row_id"])], self.weights[str(cross["row_id"])]),
                dtype=torch.float32,
            ),
        }


class PointReadoutDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        latent_root: str | Path,
        readout_id: str,
        scales: dict[str, Any],
    ) -> None:
        self.rows = _unique_successors(rows)
        self.latents = _Latents(latent_root)
        self.readout_id = readout_id
        self.scales = scales

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        distance = float(row["robust_remaining_distance"])
        if self.readout_id == "V0_gamma_distance_mse":
            target = 0.95**distance
        elif self.readout_id == "V1_standardized_raw_distance_mse":
            target = -(distance - float(self.scales["robust_distance_mean"])) / float(
                self.scales["robust_distance_std"]
            )
        else:
            raise ContractError("point readout dataset received a non-pointwise readout")
        return {
            "future": torch.from_numpy(self.latents.get(str(row["next_frame_id"]))),
            "target": torch.tensor(target, dtype=torch.float32),
        }


class DecisionSetDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict[str, Any]], latent_root: str | Path) -> None:
        self.cells = _decision_cells(rows)
        self.latents = _Latents(latent_root)

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        cell = self.cells[index]
        gold_action = str(cell[0]["gold_action"])
        gold_index = next(
            int(row["action_index"]) for row in cell if str(row["action"]) == gold_action
        )
        return {
            "futures": torch.stack(
                tuple(torch.from_numpy(self.latents.get(str(row["next_frame_id"]))) for row in cell)
            ),
            "gold": torch.tensor(gold_index, dtype=torch.long),
        }


class DirectPolicyDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict[str, Any]], latent_root: str | Path, arm_id: str) -> None:
        if arm_id not in {"oracle_rule_policy", "rule_blind_policy"}:
            raise ContractError("direct-policy dataset received an unknown arm")
        self.cells = _decision_cells(rows)
        self.latents = _Latents(latent_root)
        self.arm_id = arm_id

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        cell = self.cells[index]
        gold_action = str(cell[0]["gold_action"])
        gold_index = next(
            int(row["action_index"]) for row in cell if str(row["action"]) == gold_action
        )
        rule_id = (
            (0 if cell[0]["mapping"] == "same_color" else 1)
            if self.arm_id == "oracle_rule_policy"
            else 2
        )
        return {
            "current": torch.from_numpy(self.latents.get(str(cell[0]["current_frame_id"]))),
            "rule": torch.tensor(rule_id, dtype=torch.long),
            "gold": torch.tensor(gold_index, dtype=torch.long),
        }


def paired_schedule(length: int, *, seed: int, epochs: int) -> tuple[tuple[int, ...], ...]:
    if length <= 0:
        raise ContractError("paired schedule requires a positive pair count")
    generator = torch.Generator().manual_seed(seed)
    schedule = tuple(
        tuple(int(item) for item in torch.randperm(length, generator=generator).tolist())
        for _ in range(epochs)
    )
    if any(len(epoch) != length or len(set(epoch)) != length for epoch in schedule):
        raise ContractError("paired schedule is not a complete without-replacement pass")
    return schedule


def natural_schedule(length: int, *, seed: int, epochs: int) -> tuple[tuple[int, ...], ...]:
    return paired_schedule(length, seed=seed, epochs=epochs)


def _schedule_sha256(schedule: tuple[tuple[int, ...], ...]) -> str:
    return canonical_sha256([list(epoch) for epoch in schedule])


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def paired_predictor_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    future: torch.Tensor,
    weights: torch.Tensor,
    *,
    residual_scale: float,
    rule_delta_scale: float,
    include_delta: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted absolute loss plus the registered normalized rule-twin loss."""

    if (
        prediction.ndim != 4
        or prediction.shape != target.shape
        or prediction.shape != future.shape
        or prediction.shape[1:] != (2, 49, 768)
        or weights.shape != prediction.shape[:2]
    ):
        raise ContractError("paired predictor loss received malformed tensors")
    if residual_scale <= 0 or rule_delta_scale <= 0:
        raise ContractError("paired predictor loss scales must be positive")
    per_row = (prediction - target).square().mean(dim=(2, 3))
    absolute = (per_row * weights).sum() / weights.sum()
    delta = torch.zeros((), dtype=prediction.dtype, device=prediction.device)
    if include_delta:
        predicted_delta = (prediction[:, 0] - prediction[:, 1]) * residual_scale / rule_delta_scale
        true_delta = (future[:, 0].float() - future[:, 1].float()) / rule_delta_scale
        delta = (predicted_delta - true_delta).square().mean()
    return absolute, delta


class _EMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            source = value.detach()
            if torch.is_floating_point(source):
                self.state[key].mul_(self.decay).add_(source, alpha=1.0 - self.decay)
            else:
                self.state[key].copy_(source)


def _optimizer_and_scheduler(
    model: nn.Module,
    *,
    recipe: str,
    total_steps: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR | None, _EMA | None]:
    training = load_config()["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    if recipe == "registered":
        return optimizer, None, None
    if recipe != "stabilized":
        raise ContractError(f"unknown optimizer recipe: {recipe}")
    stable = training["stabilized_optimizer_recipe"]
    warmup_steps = max(1, round(total_steps * float(stable["warmup_fraction"])))

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    return optimizer, scheduler, _EMA(model, float(stable["ema_decay"]))


def _save_checkpoint(
    path: Path,
    *,
    job: Job,
    model: nn.Module,
    scales: dict[str, Any],
    epoch: int,
    weight_mode: str,
    lineage: dict[str, Any],
    state: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    source = model.state_dict() if state is None else state
    model_state = {key: value.detach().cpu().clone() for key, value in source.items()}
    payload = {
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "job": job.to_dict(),
        "epoch": epoch,
        "weight_mode": weight_mode,
        "training_scales_sha256": scales["_receipt_sha256"],
        "training_lineage": lineage,
        "residual_scale": float(scales["residual_rms"]),
        "rule_delta_scale": float(scales["rule_delta_rms"]),
        "robust_distance_mean": float(scales["robust_distance_mean"]),
        "robust_distance_std": float(scales["robust_distance_std"]),
        "model_state": model_state,
    }
    torch.save(payload, path)
    return {
        "epoch": epoch,
        "weight_mode": weight_mode,
        "path": str(path.resolve()),
        "model_state_sha256": state_dict_sha256(model_state),
    }


def _predictor_job(
    job: Job,
    rows: list[dict[str, Any]],
    upstream_artifact_root: str | Path,
    output_dir: Path,
    scales: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    if (
        job.candidate_id is None
        or job.arm_id not in LEARNED_ARMS
        or job.initialization_seed is None
        or job.order_seed is None
        or job.optimizer_recipe is None
    ):
        raise ContractError("predictor job is incomplete")
    candidate = predictor_candidate(job.candidate_id)
    max_epochs = int(job.max_epochs)
    _seed_everything(job.initialization_seed)
    model = build_predictor(job.candidate_id, load_config()["predictor_model"])
    initial_sha = state_dict_sha256(model.state_dict())
    if candidate["sampler"] == "stage4_balanced_with_replacement":
        dataset: torch.utils.data.Dataset = SingleRowDataset(
            rows, upstream_artifact_root, job.arm_id
        )
        schedule = balanced_schedule(rows, seed=job.order_seed, epochs=max_epochs)
        batch_size = int(load_config()["training"]["batch_rows"])
        paired = False
    else:
        dataset = RuleTwinPairDataset(rows, upstream_artifact_root, job.arm_id)
        schedule = paired_schedule(len(dataset), seed=job.order_seed, epochs=max_epochs)
        batch_size = int(load_config()["training"]["paired_batch_pairs"])
        paired = True
    schedule_sha = _schedule_sha256(schedule)
    parameters = parameter_count(model)
    steps_per_epoch = math.ceil(len(schedule[0]) / batch_size)
    model.to(device)
    optimizer, scheduler, ema = _optimizer_and_scheduler(
        model, recipe=job.optimizer_recipe, total_steps=steps_per_epoch * max_epochs
    )
    checkpoints = []
    trace = []
    steps = 0
    uses_delta = "normalized_rule_delta_mse" in str(candidate["loss"])
    for epoch_number, indices in enumerate(schedule, start=1):
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, indices),
            batch_size=batch_size,
            shuffle=False,
        )
        model.train()
        total_losses: list[float] = []
        absolute_losses: list[float] = []
        delta_losses: list[float] = []
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            if paired:
                current = batch["current"]
                future = batch["future"]
                batch_pairs = current.shape[0]
                expanded_current = (
                    current[:, None].expand(-1, 2, -1, -1).reshape(batch_pairs * 2, 49, 768)
                )
                actions = batch["action"][:, None].expand(-1, 2).reshape(-1)
                rules = batch["rules"].reshape(-1)
                target = (
                    future.reshape(batch_pairs * 2, 49, 768).float() - expanded_current.float()
                ) / float(scales["residual_rms"])
                prediction = model(expanded_current, actions, rules).reshape(
                    batch_pairs, 2, 49, 768
                )
                target = target.reshape(batch_pairs, 2, 49, 768)
                absolute, delta = paired_predictor_losses(
                    prediction,
                    target,
                    future,
                    batch["weights"],
                    residual_scale=float(scales["residual_rms"]),
                    rule_delta_scale=float(scales["rule_delta_rms"]),
                    include_delta=uses_delta,
                )
                loss = absolute + float(load_config()["training"]["rule_delta_loss_weight"]) * delta
            else:
                target = (batch["future"].float() - batch["current"].float()) / float(
                    scales["residual_rms"]
                )
                prediction = model(batch["current"], batch["action"], batch["rule"])
                absolute = (prediction - target).square().mean()
                delta = torch.zeros((), device=device)
                loss = absolute
            if not torch.isfinite(loss):
                raise ContractError("predictor training produced a non-finite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(load_config()["training"]["gradient_clip"])
            )
            if not torch.isfinite(norm):
                raise ContractError("predictor training produced a non-finite gradient")
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(model)
            steps += 1
            total_losses.append(float(loss.detach().cpu()))
            absolute_losses.append(float(absolute.detach().cpu()))
            delta_losses.append(float(delta.detach().cpu()))
        trace.append(
            {
                "epoch": epoch_number,
                "total_loss": float(np.mean(total_losses)),
                "absolute_loss": float(np.mean(absolute_losses)),
                "delta_loss": float(np.mean(delta_losses)),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if epoch_number in load_config()["training"]["registered_checkpoint_epochs"]:
            raw_path = output_dir / f"epoch_{epoch_number}_raw.pt"
            checkpoints.append(
                _save_checkpoint(
                    raw_path,
                    job=job,
                    model=model,
                    scales=scales,
                    epoch=epoch_number,
                    weight_mode="raw",
                    lineage={
                        "initial_state_sha256": initial_sha,
                        "schedule_sha256": schedule_sha,
                        "optimizer_steps": steps,
                        "parameter_count": parameters,
                    },
                )
            )
            if ema is not None:
                ema_path = output_dir / f"epoch_{epoch_number}_ema.pt"
                checkpoints.append(
                    _save_checkpoint(
                        ema_path,
                        job=job,
                        model=model,
                        scales=scales,
                        epoch=epoch_number,
                        weight_mode="ema",
                        lineage={
                            "initial_state_sha256": initial_sha,
                            "schedule_sha256": schedule_sha,
                            "optimizer_steps": steps,
                            "parameter_count": parameters,
                        },
                        state=ema.state,
                    )
                )
    expected_steps = steps_per_epoch * max_epochs
    if steps != expected_steps:
        raise ContractError("predictor optimizer-step denominator changed")
    return {
        "candidate_id": job.candidate_id,
        "arm_id": job.arm_id,
        "architecture": candidate["architecture"],
        "sampler": candidate["sampler"],
        "loss": candidate["loss"],
        "parameter_count": parameters,
        "initial_state_sha256": initial_sha,
        "schedule_sha256": schedule_sha,
        "optimizer_steps": steps,
        "checkpoints": checkpoints,
        "trace": trace,
    }


def _readout_job(
    job: Job,
    rows: list[dict[str, Any]],
    upstream_artifact_root: str | Path,
    output_dir: Path,
    scales: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    if job.readout_id is None or job.model_seed is None:
        raise ContractError("readout job is incomplete")
    if job.readout_id == "V2_five_action_listwise_ce":
        dataset: torch.utils.data.Dataset = DecisionSetDataset(rows, upstream_artifact_root)
        listwise = True
    else:
        dataset = PointReadoutDataset(rows, upstream_artifact_root, job.readout_id, scales)
        listwise = False
    _seed_everything(job.model_seed)
    model = build_readout(load_config()["readout_model"])
    initial_sha = state_dict_sha256(model.state_dict())
    schedule = natural_schedule(
        len(dataset), seed=job.model_seed + 1_000_003, epochs=job.max_epochs
    )
    schedule_sha = _schedule_sha256(schedule)
    parameters = parameter_count(model)
    batch_size = int(load_config()["training"]["batch_rows"])
    model.to(device)
    optimizer, _scheduler, _ema = _optimizer_and_scheduler(
        model,
        recipe="registered",
        total_steps=math.ceil(len(dataset) / batch_size) * job.max_epochs,
    )
    trace = []
    checkpoints = []
    steps = 0
    for epoch_number, indices in enumerate(schedule, start=1):
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, indices), batch_size=batch_size, shuffle=False
        )
        losses = []
        model.train()
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            if listwise:
                batch_cells = batch["futures"].shape[0]
                scores = model(batch["futures"].reshape(batch_cells * 5, 49, 768)).reshape(
                    batch_cells, 5
                )
                loss = torch.nn.functional.cross_entropy(scores, batch["gold"])
            else:
                loss = (model(batch["future"]) - batch["target"]).square().mean()
            if not torch.isfinite(loss):
                raise ContractError("readout training produced a non-finite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(load_config()["training"]["gradient_clip"])
            )
            if not torch.isfinite(norm):
                raise ContractError("readout training produced a non-finite gradient")
            optimizer.step()
            steps += 1
            losses.append(float(loss.detach().cpu()))
        trace.append({"epoch": epoch_number, "train_loss": float(np.mean(losses))})
        if epoch_number in load_config()["training"]["registered_checkpoint_epochs"]:
            checkpoints.append(
                _save_checkpoint(
                    output_dir / f"epoch_{epoch_number}_raw.pt",
                    job=job,
                    model=model,
                    scales=scales,
                    epoch=epoch_number,
                    weight_mode="raw",
                    lineage={
                        "initial_state_sha256": initial_sha,
                        "schedule_sha256": schedule_sha,
                        "optimizer_steps": steps,
                        "parameter_count": parameters,
                    },
                )
            )
    return {
        "readout_id": job.readout_id,
        "training_unit": "decision_cell" if listwise else "unique_successor_frame",
        "training_examples": len(dataset),
        "parameter_count": parameters,
        "initial_state_sha256": initial_sha,
        "schedule_sha256": schedule_sha,
        "optimizer_steps": steps,
        "checkpoints": checkpoints,
        "trace": trace,
        "deployment_cross_action_information": False,
    }


def _policy_job(
    job: Job,
    rows: list[dict[str, Any]],
    upstream_artifact_root: str | Path,
    output_dir: Path,
    scales: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    if job.model_seed is None or job.arm_id not in {"oracle_rule_policy", "rule_blind_policy"}:
        raise ContractError("direct-policy job is incomplete")
    dataset = DirectPolicyDataset(rows, upstream_artifact_root, job.arm_id)
    _seed_everything(job.model_seed)
    model = DirectPolicy(load_config()["predictor_model"])
    initial_sha = state_dict_sha256(model.state_dict())
    schedule = natural_schedule(
        len(dataset), seed=job.model_seed + 2_000_003, epochs=job.max_epochs
    )
    schedule_sha = _schedule_sha256(schedule)
    parameters = parameter_count(model)
    batch_size = int(load_config()["training"]["batch_rows"])
    model.to(device)
    optimizer, _scheduler, _ema = _optimizer_and_scheduler(
        model,
        recipe="registered",
        total_steps=math.ceil(len(dataset) / batch_size) * job.max_epochs,
    )
    trace = []
    checkpoints = []
    steps = 0
    for epoch_number, indices in enumerate(schedule, start=1):
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, indices), batch_size=batch_size, shuffle=False
        )
        losses = []
        model.train()
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                model(batch["current"], batch["rule"]), batch["gold"]
            )
            if not torch.isfinite(loss):
                raise ContractError("direct-policy training produced a non-finite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(load_config()["training"]["gradient_clip"])
            )
            if not torch.isfinite(norm):
                raise ContractError("direct-policy training produced a non-finite gradient")
            optimizer.step()
            steps += 1
            losses.append(float(loss.detach().cpu()))
        trace.append({"epoch": epoch_number, "train_loss": float(np.mean(losses))})
        if epoch_number in load_config()["training"]["registered_checkpoint_epochs"]:
            checkpoints.append(
                _save_checkpoint(
                    output_dir / f"epoch_{epoch_number}_raw.pt",
                    job=job,
                    model=model,
                    scales=scales,
                    epoch=epoch_number,
                    weight_mode="raw",
                    lineage={
                        "initial_state_sha256": initial_sha,
                        "schedule_sha256": schedule_sha,
                        "optimizer_steps": steps,
                        "parameter_count": parameters,
                    },
                )
            )
    return {
        "arm_id": job.arm_id,
        "diagnostic_only": True,
        "does_not_establish_jepa_dynamics": True,
        "training_examples": len(dataset),
        "parameter_count": parameters,
        "initial_state_sha256": initial_sha,
        "schedule_sha256": schedule_sha,
        "optimizer_steps": steps,
        "checkpoints": checkpoints,
        "trace": trace,
    }


def train_job(
    job: Job,
    *,
    upstream_artifact_root: str | Path,
    artifact_root: str | Path,
    training_scales: str | Path,
    device: str,
) -> dict[str, Any]:
    scales = require_training_scales(training_scales, upstream_artifact_root=upstream_artifact_root)
    rows = _training_rows(upstream_artifact_root)
    output_dir = artifact_paths(artifact_root)["checkpoints"] / job.job_id
    receipt_path = artifact_paths(artifact_root)["job_receipts"] / f"{job.job_id}.json"
    if output_dir.exists() or receipt_path.exists():
        raise ContractError(f"refusing to overwrite job lineage: {job.job_id}")
    output_dir.mkdir(parents=True)
    torch_device = torch.device(device)
    if job.kind == "predictor":
        details = _predictor_job(
            job, rows, upstream_artifact_root, output_dir, scales, torch_device
        )
    elif job.kind == "readout":
        details = _readout_job(job, rows, upstream_artifact_root, output_dir, scales, torch_device)
    elif job.kind == "direct_policy":
        details = _policy_job(job, rows, upstream_artifact_root, output_dir, scales, torch_device)
    else:
        raise ContractError(f"unknown job kind: {job.kind}")
    receipt = {
        "schema": "switchdoor-stage4b-training-job-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "upstream_scientific_config_sha256": upstream_config_sha256(),
        "job": job.to_dict(),
        "job_identity_sha256": canonical_sha256(job.to_dict()),
        "device_record": device,
        "training_scales_sha256": scales["_receipt_sha256"],
        "scales": {
            key: scales[key]
            for key in (
                "residual_rms",
                "rule_delta_rms",
                "robust_distance_mean",
                "robust_distance_std",
            )
        },
        "details": details,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


__all__ = [
    "DecisionSetDataset",
    "DirectPolicyDataset",
    "PointReadoutDataset",
    "RuleTwinPairDataset",
    "SingleRowDataset",
    "compute_training_scales",
    "expected_schedule_sha",
    "expected_training_contract",
    "natural_schedule",
    "paired_predictor_losses",
    "paired_schedule",
    "require_training_scales",
    "train_job",
    "training_denominators",
]
