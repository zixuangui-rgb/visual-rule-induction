"""Paired fixed-budget predictor training and shared real-latent Value training."""

from __future__ import annotations

import copy
import hashlib
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import LEARNED_ARMS, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_json_bytes
from .data import data_paths, model_row, read_jsonl, require_dataset_receipt
from .encoder import load_latent, require_latent_receipt
from .model import (
    RuleConditionedActionPredictor,
    StateValue,
    parameter_count,
    state_dict_sha256,
)


class TransitionDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, artifact_root: str | Path, *, arm_id: str) -> None:
        if arm_id not in LEARNED_ARMS:
            raise ContractError(f"unknown learned arm: {arm_id}")
        self.artifact_root = Path(artifact_root)
        self.arm_id = arm_id
        require_dataset_receipt(split, artifact_root)
        require_latent_receipt(split, artifact_root)
        self.rows = read_jsonl(data_paths(artifact_root)["transitions"] / f"{split}.jsonl")
        self._cache: dict[str, np.ndarray] = {}
        self.gamma = float(load_config()["value"]["gamma"])
        if not self.rows:
            raise ContractError(f"{split} transition dataset is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def _latent(self, identity: str) -> np.ndarray:
        if identity not in self._cache:
            self._cache[identity] = load_latent(identity, self.artifact_root)
        return self._cache[identity]

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        public = model_row(row, self.arm_id)
        return {
            "current_vjepa_latent": torch.from_numpy(
                self._latent(public["current_frame_id"])
            ),
            "next_vjepa_latent": torch.from_numpy(self._latent(str(row["next_frame_id"]))),
            "candidate_action": torch.tensor(public["candidate_action"], dtype=torch.long),
            "typed_rule_condition": torch.tensor(
                public["typed_rule_condition"], dtype=torch.long
            ),
            "value_target": torch.tensor(
                self.gamma ** int(row["robust_remaining_distance"]),
                dtype=torch.float32,
            ),
            "root_id": str(row["root_id"]),
            "mapping": str(row["mapping"]),
            "transition_kind": str(row["transition_kind"]),
        }


class ValueDataset(torch.utils.data.Dataset):
    """Unique real successor frames with one rule-independent robust target."""

    def __init__(self, transition_data: TransitionDataset) -> None:
        self.artifact_root = transition_data.artifact_root
        by_frame: dict[str, dict[str, Any]] = {}
        for row in transition_data.rows:
            identity = str(row["next_frame_id"])
            prior = by_frame.get(identity)
            if prior is not None and int(prior["robust_remaining_distance"]) != int(
                row["robust_remaining_distance"]
            ):
                raise ContractError("one visible successor frame has conflicting Value targets")
            by_frame[identity] = row
        self.rows = [by_frame[key] for key in sorted(by_frame)]
        self.gamma = float(load_config()["value"]["gamma"])
        if not self.rows:
            raise ContractError("Value dataset has no unique successor frames")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        return {
            "next_vjepa_latent": torch.from_numpy(
                load_latent(str(row["next_frame_id"]), self.artifact_root)
            ),
            "value_target": torch.tensor(
                self.gamma ** int(row["robust_remaining_distance"]), dtype=torch.float32
            ),
        }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _state_sha256(model: nn.Module) -> str:
    return state_dict_sha256(model.state_dict())


def _balanced_weights(rows: list[dict[str, Any]]) -> torch.Tensor:
    counts = Counter(
        (str(row["root_id"]), str(row["mapping"]), str(row["transition_kind"]))
        for row in rows
    )
    return torch.tensor(
        [
            1.0
            / counts[
                (str(row["root_id"]), str(row["mapping"]), str(row["transition_kind"]))
            ]
            for row in rows
        ],
        dtype=torch.double,
    )


def balanced_schedule(
    rows: list[dict[str, Any]], *, seed: int, epochs: int
) -> tuple[tuple[int, ...], ...]:
    weights = _balanced_weights(rows)
    generator = torch.Generator().manual_seed(seed)
    return tuple(
        tuple(
            int(index)
            for index in torch.multinomial(
                weights,
                num_samples=len(rows),
                replacement=True,
                generator=generator,
            ).tolist()
        )
        for _ in range(epochs)
    )


def _schedule_sha256(schedule: tuple[tuple[int, ...], ...]) -> str:
    digest = hashlib.sha256()
    for epoch in schedule:
        digest.update(",".join(str(index) for index in epoch).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def natural_schedule(length: int, *, seed: int, epochs: int) -> tuple[tuple[int, ...], ...]:
    if length <= 0:
        raise ContractError("natural schedule length must be positive")
    generator = torch.Generator().manual_seed(seed)
    return tuple(
        tuple(int(index) for index in torch.randperm(length, generator=generator).tolist())
        for _ in range(epochs)
    )


def residual_scale(dataset: TransitionDataset) -> float:
    squared = 0.0
    elements = 0
    for index in range(len(dataset)):
        sample = dataset[index]
        delta = sample["next_vjepa_latent"].float() - sample["current_vjepa_latent"].float()
        if bool(delta.ne(0).any()):
            squared += float(delta.square().sum().item())
            elements += delta.numel()
    value = math.sqrt(squared / elements) if elements else 0.0
    if not math.isfinite(value) or value <= 0:
        raise ContractError("train-only non-zero residual RMS is invalid")
    return value


def _optimizer(model: nn.Module, training: dict[str, Any]) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _finite_gradients(model: nn.Module) -> bool:
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    return bool(gradients) and all(bool(torch.isfinite(gradient).all()) for gradient in gradients)


def run_reserved_smoke(artifact_root: str | Path, *, device: str) -> dict[str, Any]:
    """One real-latent forward/backward per trainable module; zero optimizer updates."""

    config = load_config()
    destination = data_paths(artifact_root)["audits"] / "reserved_smoke_execution.json"
    if destination.exists():
        raise ContractError("refusing to overwrite reserved smoke execution receipt")
    dataset = TransitionDataset(
        "reserved_smoke", artifact_root, arm_id="oracle_rule_jepa"
    )
    batch_rows = min(8, len(dataset))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, tuple(range(batch_rows))),
        batch_size=batch_rows,
        shuffle=False,
    )
    batch = _to_device(next(iter(loader)), torch.device(device))
    _seed_everything(int(config["training"]["seeds"][0]))
    predictor = RuleConditionedActionPredictor(config["predictor"]).to(device)
    prediction = predictor(
        batch["current_vjepa_latent"],
        batch["candidate_action"],
        batch["typed_rule_condition"],
    )
    smoke_target = (
        batch["next_vjepa_latent"].float() - batch["current_vjepa_latent"].float()
    )
    predictor_loss = (prediction - smoke_target).square().mean()
    if not torch.isfinite(predictor_loss):
        raise ContractError("reserved-smoke predictor loss is non-finite")
    predictor_loss.backward()
    predictor_ok = _finite_gradients(predictor)

    _seed_everything(int(config["training"]["seeds"][0]) + 1_000_003)
    value = StateValue(config["predictor"]).to(device)
    value_prediction = value(batch["next_vjepa_latent"])
    value_loss = (value_prediction - batch["value_target"]).square().mean()
    if not torch.isfinite(value_loss):
        raise ContractError("reserved-smoke Value loss is non-finite")
    value_loss.backward()
    value_ok = _finite_gradients(value)
    if not predictor_ok or not value_ok:
        raise ContractError("reserved-smoke backward produced a non-finite gradient")
    receipt = {
        "schema": "switchdoor-stage4-reserved-smoke-v1",
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "rows": batch_rows,
        "device_record": device,
        "predictor_output_shape": list(prediction.shape),
        "value_output_shape": list(value_prediction.shape),
        "predictor_forward_backward_finite": predictor_ok,
        "value_forward_backward_finite": value_ok,
        "optimizer_updates": 0,
        "performance_interpreted": False,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


def _fit_predictor(
    model: RuleConditionedActionPredictor,
    dataset: torch.utils.data.Dataset,
    schedule: tuple[tuple[int, ...], ...],
    *,
    residual_rms: float,
    training: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], int]:
    model.to(device)
    optimizer = _optimizer(model, training)
    trace: list[dict[str, float]] = []
    steps = 0
    for epoch_number, indices in enumerate(schedule, start=1):
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, indices),
            batch_size=int(training["batch_size"]),
            shuffle=False,
        )
        model.train()
        losses: list[float] = []
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            target = (
                batch["next_vjepa_latent"].float()
                - batch["current_vjepa_latent"].float()
            ) / float(residual_rms)
            prediction = model(
                batch["current_vjepa_latent"],
                batch["candidate_action"],
                batch["typed_rule_condition"],
            )
            loss = (prediction - target).square().mean()
            if not torch.isfinite(loss):
                raise ContractError("predictor training produced a non-finite loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training["gradient_clip"])
            )
            if not torch.isfinite(gradient_norm):
                raise ContractError("predictor gradient norm is non-finite")
            optimizer.step()
            steps += 1
            losses.append(float(loss.detach().cpu()))
        trace.append({"epoch": epoch_number, "train_loss": float(np.mean(losses))})
    return {"epochs": trace}, steps


def _fit_value(
    model: StateValue,
    dataset: torch.utils.data.Dataset,
    schedule: tuple[tuple[int, ...], ...],
    *,
    training: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], int]:
    model.to(device)
    optimizer = _optimizer(model, training)
    trace: list[dict[str, float]] = []
    steps = 0
    for epoch_number, indices in enumerate(schedule, start=1):
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, indices),
            batch_size=int(training["batch_size"]),
            shuffle=False,
        )
        model.train()
        losses: list[float] = []
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["next_vjepa_latent"])
            loss = (prediction - batch["value_target"]).square().mean()
            if not torch.isfinite(loss):
                raise ContractError("Value training produced a non-finite loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training["gradient_clip"])
            )
            if not torch.isfinite(gradient_norm):
                raise ContractError("Value gradient norm is non-finite")
            optimizer.step()
            steps += 1
            losses.append(float(loss.detach().cpu()))
        trace.append({"epoch": epoch_number, "train_loss": float(np.mean(losses))})
    return {"epochs": trace}, steps


def train_all(artifact_root: str | Path, *, device: str) -> dict[str, Any]:
    config = load_config()
    training = dict(config["training"])
    torch_device = torch.device(device)
    checkpoint_root = data_paths(artifact_root)["checkpoints"]
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    train_full = TransitionDataset("train", artifact_root, arm_id="oracle_rule_jepa")
    train_blind = TransitionDataset("train", artifact_root, arm_id="rule_blind_jepa")
    value_data = ValueDataset(train_full)
    if [row["row_id"] for row in train_full.rows] != [row["row_id"] for row in train_blind.rows]:
        raise ContractError("learned arms do not share the same ordered transition rows")
    scale = residual_scale(train_full)
    receipts: list[dict[str, Any]] = []

    for seed in training["seeds"]:
        seed = int(seed)
        seed_dir = checkpoint_root / f"seed_{seed}"
        if seed_dir.exists():
            raise ContractError(f"refusing to overwrite checkpoint lineage: {seed_dir}")
        seed_dir.mkdir(parents=True)
        schedule = balanced_schedule(
            train_full.rows,
            seed=seed,
            epochs=int(training["epochs"]),
        )
        schedule_sha = _schedule_sha256(schedule)
        value_schedule = natural_schedule(
            len(value_data),
            seed=seed + 1_000_003,
            epochs=int(training["epochs"]),
        )
        value_schedule_sha = _schedule_sha256(value_schedule)

        _seed_everything(seed)
        initial_predictor = RuleConditionedActionPredictor(config["predictor"])
        initial_state = copy.deepcopy(initial_predictor.state_dict())
        initial_sha = _state_sha256(initial_predictor)
        arm_receipts: list[dict[str, Any]] = []
        for arm_id, dataset in (
            ("oracle_rule_jepa", train_full),
            ("rule_blind_jepa", train_blind),
        ):
            model = RuleConditionedActionPredictor(config["predictor"])
            model.load_state_dict(initial_state, strict=True)
            if _state_sha256(model) != initial_sha:
                raise ContractError("paired predictor initialization changed")
            trace, steps = _fit_predictor(
                model,
                dataset,
                schedule,
                residual_rms=scale,
                training=training,
                device=torch_device,
            )
            checkpoint = seed_dir / f"{arm_id}.pt"
            torch.save(
                {
                    "protocol_id": config["protocol_id"],
                    "scientific_config_sha256": scientific_config_sha256(),
                    "kind": "predictor",
                    "arm_id": arm_id,
                    "seed": seed,
                    "residual_scale": scale,
                    "model_state": model.cpu().state_dict(),
                },
                checkpoint,
            )
            arm_receipts.append(
                {
                    "arm_id": arm_id,
                    "parameter_count": parameter_count(model),
                    "initial_state_sha256": initial_sha,
                    "final_state_sha256": _state_sha256(model),
                    "sampler_schedule_sha256": schedule_sha,
                    "optimizer_steps": steps,
                    "checkpoint": str(checkpoint.resolve()),
                    "trace": trace,
                }
            )

        if len({row["parameter_count"] for row in arm_receipts}) != 1:
            raise ContractError("full and blind predictors have different capacities")
        for field in ("initial_state_sha256", "sampler_schedule_sha256", "optimizer_steps"):
            if len({row[field] for row in arm_receipts}) != 1:
                raise ContractError(f"full/blind pairing differs in {field}")

        _seed_everything(seed + 1_000_003)
        value = StateValue(config["predictor"])
        value_initial_sha = _state_sha256(value)
        value_trace, value_steps = _fit_value(
            value,
            value_data,
            value_schedule,
            training=training,
            device=torch_device,
        )
        value_checkpoint = seed_dir / "value.pt"
        torch.save(
            {
                "protocol_id": config["protocol_id"],
                "scientific_config_sha256": scientific_config_sha256(),
                "kind": "value",
                "seed": seed,
                "model_state": value.cpu().state_dict(),
            },
            value_checkpoint,
        )
        lineage = {
            "protocol_id": config["protocol_id"],
            "seed": seed,
            "residual_scale": scale,
            "arms": arm_receipts,
            "value": {
                "parameter_count": parameter_count(value),
                "initial_state_sha256": value_initial_sha,
                "final_state_sha256": _state_sha256(value),
                "sampler_schedule_sha256": value_schedule_sha,
                "optimizer_steps": value_steps,
                "unique_real_successor_frames_per_epoch": len(value_data),
                "checkpoint": str(value_checkpoint.resolve()),
                "trace": value_trace,
                "trained_on": "real_successor_latent_only",
            },
        }
        (seed_dir / "training_receipt.json").write_bytes(canonical_json_bytes(lineage) + b"\n")
        receipts.append(lineage)

    summary = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "residual_scale": scale,
        "lineages": receipts,
    }
    summary_path = data_paths(artifact_root)["audits"] / "training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_path.exists():
        raise ContractError("refusing to overwrite training summary")
    summary_path.write_bytes(canonical_json_bytes(summary) + b"\n")
    return summary


__all__ = [
    "TransitionDataset",
    "ValueDataset",
    "balanced_schedule",
    "natural_schedule",
    "residual_scale",
    "run_reserved_smoke",
    "train_all",
]
