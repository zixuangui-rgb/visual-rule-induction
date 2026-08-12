from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import ContractError, experiment_root, load_config, read_jsonl, write_json
from .data import data_paths
from .encoder import load_latent, require_latent_receipt
from .models import ActionPredictor, DirectQ, StateValue, parameter_count


class TransitionDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, *, base: Path) -> None:
        self.base = base
        self.rows = read_jsonl(data_paths(base)["transitions"] / f"{split}.jsonl")
        self._latent_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        current_id = str(row["frame_id"])
        next_id = str(row["next_frame_id"])
        return {
            "latent": torch.from_numpy(self._latent(current_id)),
            "next_latent": torch.from_numpy(self._latent(next_id)),
            "action": torch.tensor(int(row["action"]), dtype=torch.long),
            "target": torch.tensor(-float(row["next_distance"]), dtype=torch.float32),
            "kind": str(row["kind"]),
            "layout_id": str(row["layout_id"]),
            "state_id": str(row["state_id"]),
        }

    def _latent(self, identity: str) -> np.ndarray:
        if identity not in self._latent_cache:
            self._latent_cache[identity] = load_latent(identity, base=self.base)
        return self._latent_cache[identity]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _balanced_sampler(
    dataset: TransitionDataset,
    seed: int,
) -> torch.utils.data.WeightedRandomSampler:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    kinds_by_root: dict[str, set[str]] = defaultdict(set)
    for row in dataset.rows:
        root, kind = str(row["layout_id"]), str(row["kind"])
        counts[(root, kind)] += 1
        kinds_by_root[root].add(kind)
    weights = [
        1.0
        / (
            len(kinds_by_root[str(row["layout_id"])])
            * counts[(str(row["layout_id"]), str(row["kind"]))]
        )
        for row in dataset.rows
    ]
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(
        weights,
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )


def residual_scale(dataset: TransitionDataset) -> float:
    squared_sum = 0.0
    count = 0
    for sample in dataset:
        delta = sample["next_latent"].float() - sample["latent"].float()
        if bool(delta.ne(0).any()):
            squared_sum += float(delta.square().sum().item())
            count += delta.numel()
    scale = math.sqrt(squared_sum / count) if count else 0.0
    if not math.isfinite(scale) or scale <= 0:
        raise ContractError("train-only non-zero residual RMS is invalid")
    return scale


def _optimizer(model: nn.Module, training: Mapping[str, Any]) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )


def _evaluate_loss(
    model: nn.Module,
    dataset: TransitionDataset,
    loss_rows_fn: Callable[[nn.Module, dict[str, Any]], torch.Tensor],
    *,
    device: torch.device,
    batch_size: int,
) -> float:
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            rows = loss_rows_fn(model, _to_device(batch, device))
            if rows.ndim != 1 or rows.shape[0] != len(batch["layout_id"]):
                raise ContractError("loss function must return one value per transition")
            for root_id, kind, loss in zip(
                batch["layout_id"],
                batch["kind"],
                rows.detach().cpu().tolist(),
                strict=True,
            ):
                grouped[(str(root_id), str(kind))].append(float(loss))
    return float(np.mean([np.mean(values) for values in grouped.values()]))


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _fit(
    model: nn.Module,
    train_data: TransitionDataset,
    selection_data: TransitionDataset,
    loss_rows_fn: Callable[[nn.Module, dict[str, Any]], torch.Tensor],
    *,
    training: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> tuple[nn.Module, dict[str, Any]]:
    sampler = _balanced_sampler(train_data, seed)
    loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=int(training["batch_size"]),
        sampler=sampler,
    )
    optimizer = _optimizer(model, training)
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    trace: list[dict[str, float]] = []
    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        epoch_losses: list[float] = []
        for batch in loader:
            batch = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_rows_fn(model, batch).mean()
            if not torch.isfinite(loss):
                raise ContractError("training produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip"]))
            optimizer.step()
            epoch_losses.append(float(loss.detach().item()))
        selection_loss = _evaluate_loss(
            model,
            selection_data,
            loss_rows_fn,
            device=device,
            batch_size=int(training["batch_size"]),
        )
        trace.append(
            {
                "epoch": float(epoch),
                "train_loss": float(np.mean(epoch_losses)),
                "selection_loss": selection_loss,
            }
        )
        if selection_loss < best_loss:
            best_loss = selection_loss
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise ContractError("training produced no checkpoint")
    model.load_state_dict(best_state)
    return model, {"best_selection_loss": best_loss, "trace": trace}


def train_all(
    *,
    device: str,
    output_dir: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = load_config(root / "config" / "experiment.json")
    latent_receipt = require_latent_receipt(("train", "selection"), base=root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_data = TransitionDataset("train", base=root)
    selection_data = TransitionDataset("selection", base=root)
    scale = residual_scale(train_data)
    torch_device = torch.device(device)
    model_config = config["model"]
    training = config["training"]
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "residual_scale": scale,
        "seeds": {},
    }

    first_predictor = ActionPredictor(model_config)
    first_value = StateValue(model_config)
    first_q = DirectQ(model_config)
    optimizer_steps = {
        "predictor": int(training["predictor"]["epochs"])
        * math.ceil(len(train_data) / int(training["predictor"]["batch_size"])),
        "value": int(training["value"]["epochs"])
        * math.ceil(len(train_data) / int(training["value"]["batch_size"])),
        "direct_q": int(training["direct_q"]["epochs"])
        * math.ceil(len(train_data) / int(training["direct_q"]["batch_size"])),
    }
    summary["recipe_budget"] = {
        "train_transitions": len(train_data),
        "optimizer_steps_per_component": optimizer_steps,
        "parameter_counts": {
            "predictor": parameter_count(first_predictor),
            "value": parameter_count(first_value),
            "direct_q": parameter_count(first_q),
            "action_jepa_value_total": parameter_count(first_predictor)
            + parameter_count(first_value),
        },
    }
    del first_predictor, first_value, first_q

    def predictor_loss(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        assert isinstance(model, ActionPredictor)
        target = (batch["next_latent"].float() - batch["latent"].float()) / scale
        error = model(batch["latent"], batch["action"]) - target
        return error.square().flatten(start_dim=1).mean(dim=1)

    def value_loss(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        assert isinstance(model, StateValue)
        return (model(batch["next_latent"]) - batch["target"]).square()

    def q_loss(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        assert isinstance(model, DirectQ)
        return (model(batch["latent"], batch["action"]) - batch["target"]).square()

    for seed_value in training["seeds"]:
        seed = int(seed_value)
        _seed_everything(seed)
        predictor = ActionPredictor(model_config).to(torch_device)
        predictor, predictor_report = _fit(
            predictor,
            train_data,
            selection_data,
            predictor_loss,
            training=training["predictor"],
            device=torch_device,
            seed=seed,
        )
        for parameter in predictor.parameters():
            parameter.requires_grad_(False)
        _seed_everything(seed + 1)
        value = StateValue(model_config).to(torch_device)
        value, value_report = _fit(
            value,
            train_data,
            selection_data,
            value_loss,
            training=training["value"],
            device=torch_device,
            seed=seed + 1,
        )
        _seed_everything(seed + 1)
        direct_q = DirectQ(model_config).to(torch_device)
        direct_q, q_report = _fit(
            direct_q,
            train_data,
            selection_data,
            q_loss,
            training=training["direct_q"],
            device=torch_device,
            seed=seed + 1,
        )
        checkpoint = {
            "protocol_id": config["protocol_id"],
            "seed": seed,
            "residual_scale": scale,
            "model_config": model_config,
            "encoder_identity": {
                "factory": latent_receipt["factory"],
                "feature_contract": latent_receipt["feature_contract"],
                "train_selection_frame_set_sha256": latent_receipt["frame_set_sha256"],
                "train_selection_latent_set_sha256": latent_receipt["latent_set_sha256"],
            },
            "predictor": predictor.state_dict(),
            "value": value.state_dict(),
            "direct_q": direct_q.state_dict(),
        }
        checkpoint_path = output / f"seed_{seed}.pt"
        torch.save(checkpoint, checkpoint_path)
        summary["seeds"][str(seed)] = {
            "checkpoint": str(checkpoint_path.resolve()),
            "parameter_counts": {
                "predictor": parameter_count(predictor),
                "value": parameter_count(value),
                "direct_q": parameter_count(direct_q),
            },
            "predictor": predictor_report,
            "value": value_report,
            "direct_q": q_report,
        }
    write_json(output / "training_report.json", summary)
    return summary
