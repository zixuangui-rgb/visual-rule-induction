from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import ContractError, experiment_root, load_config
from .data import load_game_records, load_query_rows, verify_data
from .encoder import encoder_identity_from_receipt, require_latent_receipt
from .models import (
    ACTION_COUNT,
    LATENT_DIM,
    LATENT_TOKENS,
    ActionPredictor,
    EventEncoder,
    HistoryEncoder,
    HistoryValue,
    architecture_identity,
    encode_support_context,
)

MODEL_FACING_EVENT_KEYS = frozenset(
    {
        "step_index",
        "frame_id",
        "next_frame_id",
        "action",
        "status",
    }
)
MODEL_FACING_QUERY_KEYS = frozenset(
    {
        "game_id",
        "level_index",
        "frame_id",
        "next_frame_id",
        "action",
        "status",
        "terminal",
        "target_next_frame_ids",
    }
)
FORBIDDEN_MODEL_KEYS = frozenset(
    {
        "target_color",
        "twin_target",
        "distance",
        "next_distance",
        "oracle_action",
        "oracle_actions",
        "oracle_path",
    }
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _safe_event(source: Mapping[str, Any]) -> dict[str, Any]:
    """Construct the only event view that is allowed to reach a model batch."""

    missing = MODEL_FACING_EVENT_KEYS - set(source)
    if missing:
        raise ContractError(f"trajectory row lacks model-facing keys: {sorted(missing)}")
    row = {key: source[key] for key in MODEL_FACING_EVENT_KEYS}
    if FORBIDDEN_MODEL_KEYS & set(row):
        raise ContractError("private goal/oracle metadata leaked into the model-facing view")
    row["step_index"] = int(row["step_index"])
    row["frame_id"] = str(row["frame_id"])
    row["next_frame_id"] = str(row["next_frame_id"])
    row["action"] = int(row["action"])
    row["status"] = _status_id(row["status"])
    if row["step_index"] < 0:
        raise ContractError("trajectory step is outside the v3 contract")
    if not 0 <= row["action"] < ACTION_COUNT:
        raise ContractError("trajectory action is outside the registered action set")
    return row


def _status_id(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"continue", "0"}:
            return 0
        if normalized in {"win", "level_complete", "1"}:
            return 1
    raise ContractError("status must be continue/win or integer 0/1")


class LatentStore:
    def __init__(self, *, base: Path) -> None:
        self.root = base / "data" / "latents"
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, identity: str) -> torch.Tensor:
        if identity not in self.cache:
            path = self.root / f"{identity}.npy"
            if not path.is_file():
                raise ContractError(f"missing cached latent: {identity}")
            value = np.load(path, allow_pickle=False)
            if value.shape != (LATENT_TOKENS, LATENT_DIM):
                raise ContractError(f"latent {identity} does not have shape [49,768]")
            if not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
                raise ContractError(f"latent {identity} is not finite floating point")
            self.cache[identity] = value
        return torch.from_numpy(self.cache[identity])


class PredictorTransitionDataset(torch.utils.data.Dataset):
    """Action-conditioned one-step rows. Private task metadata is never copied."""

    SAFE_KEYS = frozenset({"frame_id", "next_frame_id", "action", "kind"})

    def __init__(self, split: str, *, base: Path) -> None:
        from .data import load_predictor_rows

        raw = load_predictor_rows(split, base=base)
        self.rows: list[dict[str, Any]] = []
        for source in raw:
            missing = self.SAFE_KEYS - set(source)
            if missing:
                raise ContractError(f"predictor row lacks keys: {sorted(missing)}")
            row = {key: source[key] for key in self.SAFE_KEYS}
            row["frame_id"] = str(row["frame_id"])
            row["next_frame_id"] = str(row["next_frame_id"])
            row["action"] = int(row["action"])
            row["kind"] = str(row["kind"])
            if not 0 <= row["action"] < ACTION_COUNT:
                raise ContractError("predictor action is outside the registered action set")
            self.rows.append(row)
        self.latent = LatentStore(base=base)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            "latent": self.latent(row["frame_id"]),
            "next_latent": self.latent(row["next_frame_id"]),
            "action": torch.tensor(row["action"], dtype=torch.long),
            "kind": row["kind"],
        }


class HistoryBellmanDataset(torch.utils.data.Dataset):
    """L1 real support plus L2/L3 query-graph rows for fitted Bellman.

    The source JSONL may contain private scorer fields. This class deliberately
    creates fresh dictionaries from explicit allowlists. The only target inputs
    are terminal status and the five real successors of s'; no target colour,
    distance, oracle action, or trajectory-return label reaches the trainer.
    """

    def __init__(self, split: str, *, base: Path) -> None:
        games = load_game_records(split, base=base)
        support_by_game: dict[str, tuple[str, list[dict[str, Any]]]] = {}
        for game in games:
            game_id = str(game["game_id"])
            support = game["support"]
            trajectory_id = str(support["trajectory_id"])
            values = [_safe_event(source) for source in support["events"]]
            values.sort(key=lambda item: item["step_index"])
            if [event["step_index"] for event in values] != list(range(len(values))):
                raise ContractError(f"trajectory steps are not contiguous for {game_id}")
            if sum(event["status"] for event in values) > 1:
                raise ContractError(f"trajectory has multiple WIN events for {game_id}")
            if any(event["status"] for event in values[:-1]):
                raise ContractError(f"WIN must be the final transition for {game_id}")
            if not values or values[-1]["status"] != 1:
                raise ContractError("every L1 support must be a complete success")
            if game_id in support_by_game:
                raise ContractError("game_id has more than one L1 support")
            support_by_game[game_id] = (trajectory_id, values)

        raw_query = load_query_rows(split, base=base)
        self.rows: list[dict[str, Any]] = []
        for source in raw_query:
            missing = MODEL_FACING_QUERY_KEYS - set(source)
            if missing:
                raise ContractError(f"query graph row lacks keys: {sorted(missing)}")
            query = {key: source[key] for key in MODEL_FACING_QUERY_KEYS}
            if FORBIDDEN_MODEL_KEYS & set(query):
                raise ContractError("private goal/oracle metadata leaked into query graph view")
            query["game_id"] = str(query["game_id"])
            query["level_index"] = int(query["level_index"])
            query["frame_id"] = str(query["frame_id"])
            query["next_frame_id"] = str(query["next_frame_id"])
            query["action"] = int(query["action"])
            query["status"] = _status_id(query["status"])
            query["terminal"] = bool(query["terminal"])
            if query["terminal"] != bool(query["status"]):
                raise ContractError("query terminal and status disagree")
            if query["level_index"] not in (2, 3):
                continue
            support_item = support_by_game.get(query["game_id"])
            if support_item is None:
                raise ContractError("L2/L3 query lacks paired successful L1 support")
            trajectory_id, support = support_item
            successors = query["target_next_frame_ids"]
            if query["terminal"]:
                if successors not in (None, []):
                    raise ContractError("terminal query must not provide Bellman successors")
                target_ids: tuple[str, ...] | None = None
            else:
                if not isinstance(successors, list) or len(successors) != ACTION_COUNT:
                    raise ContractError("nonterminal query needs five ordered real successors")
                target_ids = tuple(str(identity) for identity in successors)
            self.rows.append(
                {
                    "game_id": query["game_id"],
                    "trajectory_id": trajectory_id,
                    "level": query["level_index"],
                    "support": tuple(support),
                    "query": query,
                    "target_next_frame_ids": target_ids,
                }
            )
        if not self.rows:
            raise ContractError("history dataset contains no L2/L3 query transitions")
        self.latent = LatentStore(base=base)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        support = row["support"]
        query = row["query"]
        return {
            "support_latent": torch.stack(
                [self.latent(str(event["frame_id"])) for event in support]
            ),
            "support_next_latent": torch.stack(
                [self.latent(str(event["next_frame_id"])) for event in support]
            ),
            "support_action": torch.tensor(
                [int(event["action"]) for event in support], dtype=torch.long
            ),
            "support_status": torch.tensor(
                [int(event["status"]) for event in support], dtype=torch.long
            ),
            "latent": self.latent(str(query["frame_id"])),
            "next_latent": self.latent(str(query["next_frame_id"])),
            "action": torch.tensor(int(query["action"]), dtype=torch.long),
            "terminal": torch.tensor(bool(query["terminal"]), dtype=torch.bool),
            "target_next_latents": (
                torch.stack([self.latent(identity) for identity in row["target_next_frame_ids"]])
                if row["target_next_frame_ids"] is not None
                else torch.zeros(ACTION_COUNT, LATENT_TOKENS, LATENT_DIM, dtype=torch.float16)
            ),
            "game_id": row["game_id"],
            "trajectory_id": row["trajectory_id"],
            "level": row["level"],
        }


def collate_history_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate an empty history batch")
    lengths = torch.tensor(
        [sample["support_latent"].shape[0] for sample in samples], dtype=torch.long
    )
    maximum = int(lengths.max().item())

    def pad_latent(key: str) -> torch.Tensor:
        output = torch.zeros(
            len(samples),
            maximum,
            LATENT_TOKENS,
            LATENT_DIM,
            dtype=samples[0][key].dtype,
        )
        for index, sample in enumerate(samples):
            length = sample[key].shape[0]
            output[index, :length] = sample[key]
        return output

    def pad_index(key: str) -> torch.Tensor:
        output = torch.zeros(len(samples), maximum, dtype=torch.long)
        for index, sample in enumerate(samples):
            length = sample[key].shape[0]
            output[index, :length] = sample[key]
        return output

    return {
        "support_latent": pad_latent("support_latent"),
        "support_next_latent": pad_latent("support_next_latent"),
        "support_action": pad_index("support_action"),
        "support_status": pad_index("support_status"),
        "support_lengths": lengths,
        "latent": torch.stack([sample["latent"] for sample in samples]),
        "next_latent": torch.stack([sample["next_latent"] for sample in samples]),
        "action": torch.stack([sample["action"] for sample in samples]),
        "terminal": torch.stack([sample["terminal"] for sample in samples]),
        "target_next_latents": torch.stack([sample["target_next_latents"] for sample in samples]),
        "game_id": [sample["game_id"] for sample in samples],
        "trajectory_id": [sample["trajectory_id"] for sample in samples],
        "level": torch.tensor([sample["level"] for sample in samples], dtype=torch.long),
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def residual_scale(dataset: PredictorTransitionDataset) -> float:
    squared_sum = 0.0
    count = 0
    for sample in dataset:
        delta = sample["next_latent"].float() - sample["latent"].float()
        nonzero = delta.ne(0)
        if bool(nonzero.any()):
            squared_sum += float(delta[nonzero].square().sum().item())
            count += int(nonzero.sum().item())
    value = math.sqrt(squared_sum / count) if count else 0.0
    if not math.isfinite(value) or value <= 0:
        raise ContractError("train-only non-zero residual RMS is invalid")
    return value


def _optimizer(
    parameters: Any,
    training: Mapping[str, Any],
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        parameters,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )


def _predictor_rows_loss(
    model: ActionPredictor,
    batch: dict[str, Any],
    *,
    scale: float,
) -> torch.Tensor:
    target = (batch["next_latent"].float() - batch["latent"].float()) / scale
    return (
        (model(batch["latent"], batch["action"]) - target).square().flatten(start_dim=1).mean(dim=1)
    )


def _fit_predictor(
    model: ActionPredictor,
    train_data: PredictorTransitionDataset,
    selection_data: PredictorTransitionDataset,
    *,
    scale: float,
    training: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data,
        batch_size=int(training["batch_size"]),
        shuffle=False,
    )
    optimizer = _optimizer(model.parameters(), training)
    trace: list[dict[str, float]] = []
    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        train_losses: list[float] = []
        for raw_batch in train_loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = _predictor_rows_loss(model, batch, scale=scale).mean()
            if not torch.isfinite(loss):
                raise ContractError("predictor training produced a non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip"]))
            optimizer.step()
            train_losses.append(float(loss.detach()))
        selection_losses: list[float] = []
        model.eval()
        with torch.inference_mode():
            for raw_batch in selection_loader:
                batch = _to_device(raw_batch, device)
                selection_losses.extend(
                    _predictor_rows_loss(model, batch, scale=scale).cpu().tolist()
                )
        trace.append(
            {
                "epoch": float(epoch),
                "train_loss": float(np.mean(train_losses)),
                "selection_loss": float(np.mean(selection_losses)),
            }
        )
    return {
        "fixed_epoch": int(training["epochs"]),
        "trace": trace,
        "optimizer_steps": int(training["epochs"]) * len(train_loader),
    }


def _contexts(
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    batch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    carry = encode_support_context(
        event_encoder,
        history_encoder,
        batch["support_latent"],
        batch["support_action"],
        batch["support_next_latent"],
        batch["support_status"],
        batch["support_lengths"],
    )
    reset = history_encoder.zero_context(carry.shape[0], device=carry.device, dtype=carry.dtype)
    return carry, reset


def _history_loss_terms(
    predictor: ActionPredictor,
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    value: HistoryValue,
    batch: dict[str, Any],
    *,
    scale: float,
    real_pred_mix: float,
    target_value: HistoryValue,
    target_event_encoder: EventEncoder,
    target_history_encoder: HistoryEncoder,
    gamma: float,
    terminal_reward: float,
) -> dict[str, torch.Tensor]:
    carry, reset = _contexts(event_encoder, history_encoder, batch)
    with torch.no_grad():
        target_carry, target_reset = _contexts(target_event_encoder, target_history_encoder, batch)
        predicted = predictor.predict_next(batch["latent"], batch["action"], scale).detach()
        batch_size = batch["target_next_latents"].shape[0]
        expanded_successors = batch["target_next_latents"].reshape(
            batch_size * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM
        )
        carry_successors = (
            target_carry[:, None]
            .expand(-1, ACTION_COUNT, -1)
            .reshape(batch_size * ACTION_COUNT, -1)
        )
        reset_successors = (
            target_reset[:, None]
            .expand(-1, ACTION_COUNT, -1)
            .reshape(batch_size * ACTION_COUNT, -1)
        )
        carry_bootstrap = (
            target_value(expanded_successors, carry_successors)
            .reshape(batch_size, ACTION_COUNT)
            .max(dim=1)
            .values
        )
        reset_bootstrap = (
            target_value(expanded_successors, reset_successors)
            .reshape(batch_size, ACTION_COUNT)
            .max(dim=1)
            .values
        )
        reward = torch.full_like(carry_bootstrap, terminal_reward)
        carry_target = torch.where(batch["terminal"], reward, gamma * carry_bootstrap)
        reset_target = torch.where(batch["terminal"], reward, gamma * reset_bootstrap)
    terms = {
        "carry_real": (value(batch["next_latent"], carry) - carry_target).square(),
        "carry_pred": (value(predicted, carry) - carry_target).square(),
        "reset_real": (value(batch["next_latent"], reset) - reset_target).square(),
        "reset_pred": (value(predicted, reset) - reset_target).square(),
    }
    terms["carry"] = (
        real_pred_mix * terms["carry_real"] + (1.0 - real_pred_mix) * terms["carry_pred"]
    )
    terms["reset"] = (
        real_pred_mix * terms["reset_real"] + (1.0 - real_pred_mix) * terms["reset_pred"]
    )
    terms["combined"] = 0.5 * (terms["carry"] + terms["reset"])
    return terms


def _history_metrics(
    predictor: ActionPredictor,
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    value: HistoryValue,
    loader: torch.utils.data.DataLoader,
    *,
    scale: float,
    real_pred_mix: float,
    target_value: HistoryValue,
    target_event_encoder: EventEncoder,
    target_history_encoder: HistoryEncoder,
    gamma: float,
    terminal_reward: float,
    device: torch.device,
) -> dict[str, float]:
    collected: dict[str, list[float]] = defaultdict(list)
    predictor.eval()
    event_encoder.eval()
    history_encoder.eval()
    value.eval()
    with torch.inference_mode():
        for raw_batch in loader:
            terms = _history_loss_terms(
                predictor,
                event_encoder,
                history_encoder,
                value,
                _to_device(raw_batch, device),
                scale=scale,
                real_pred_mix=real_pred_mix,
                target_value=target_value,
                target_event_encoder=target_event_encoder,
                target_history_encoder=target_history_encoder,
                gamma=gamma,
                terminal_reward=terminal_reward,
            )
            for key, term in terms.items():
                collected[key].extend(term.cpu().tolist())
    return {f"{key}_mse": float(np.mean(values)) for key, values in collected.items()}


def _fit_history_value(
    predictor: ActionPredictor,
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    value: HistoryValue,
    train_data: HistoryBellmanDataset,
    selection_data: HistoryBellmanDataset,
    *,
    scale: float,
    real_pred_mix: float,
    training: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    if not math.isclose(real_pred_mix, 0.5, rel_tol=0, abs_tol=1e-12):
        raise ContractError("v3 requires a registered 1:1 real/predicted successor loss")
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate_history_batch,
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        collate_fn=collate_history_batch,
    )
    trainable = (
        list(event_encoder.parameters())
        + list(history_encoder.parameters())
        + list(value.parameters())
    )
    optimizer = _optimizer(trainable, training)
    trace: list[dict[str, Any]] = []
    gamma = float(training["gamma"])
    terminal_reward = float(training["terminal_reward"])
    if training.get("target_update") != "synchronous_round_frozen":
        raise ContractError("v3 requires a synchronous frozen target per Bellman round")
    if float(training.get("nonterminal_reward", 0.0)) != 0.0:
        raise ContractError("v3 nonterminal reward must be zero")
    bellman_rounds = int(training["bellman_rounds"])
    if bellman_rounds != 32:
        raise ContractError("v3 requires 32 registered fitted-Bellman rounds")
    target_value = copy.deepcopy(value).eval()
    target_event_encoder = copy.deepcopy(event_encoder).eval()
    target_history_encoder = copy.deepcopy(history_encoder).eval()
    for target_module in (target_value, target_event_encoder, target_history_encoder):
        for parameter in target_module.parameters():
            parameter.requires_grad_(False)
    for bellman_round in range(1, bellman_rounds + 1):
        target_value.load_state_dict(value.state_dict())
        target_event_encoder.load_state_dict(event_encoder.state_dict())
        target_history_encoder.load_state_dict(history_encoder.state_dict())
        target_value.eval()
        target_event_encoder.eval()
        target_history_encoder.eval()
        predictor.eval()
        event_encoder.train()
        history_encoder.train()
        value.train()
        losses: list[float] = []
        for raw_batch in train_loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            terms = _history_loss_terms(
                predictor,
                event_encoder,
                history_encoder,
                value,
                batch,
                scale=scale,
                real_pred_mix=real_pred_mix,
                target_value=target_value,
                target_event_encoder=target_event_encoder,
                target_history_encoder=target_history_encoder,
                gamma=gamma,
                terminal_reward=terminal_reward,
            )
            loss = terms["combined"].mean()
            if not torch.isfinite(loss):
                raise ContractError("history/value training produced a non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, float(training["gradient_clip"]))
            optimizer.step()
            losses.append(float(loss.detach()))
        trace.append(
            {
                "bellman_round": bellman_round,
                "train_combined_mse": float(np.mean(losses)),
                "selection": _history_metrics(
                    predictor,
                    event_encoder,
                    history_encoder,
                    value,
                    selection_loader,
                    scale=scale,
                    real_pred_mix=real_pred_mix,
                    target_value=target_value,
                    target_event_encoder=target_event_encoder,
                    target_history_encoder=target_history_encoder,
                    gamma=gamma,
                    terminal_reward=terminal_reward,
                    device=device,
                ),
            }
        )
    return {
        "fixed_bellman_round": bellman_rounds,
        "trace": trace,
        "optimizer_steps": bellman_rounds * len(train_loader),
        "training_arms": ["carry_l1_context", "reset_zero_context"],
        "successor_loss_mix": {"real": real_pred_mix, "predicted": 1.0 - real_pred_mix},
        "context_update": "encode complete real L1 success once; fixed throughout L2/L3",
        "target_update": "synchronous_round_frozen",
    }


def _scientific_config_sha256(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _value_training_config(training: Mapping[str, Any]) -> Mapping[str, Any]:
    section = training.get("terminal_value", training.get("history_value", training.get("value")))
    if not isinstance(section, Mapping):
        raise ContractError("training config needs a terminal_value section")
    return section


def _real_pred_mix(training: Mapping[str, Any], value_training: Mapping[str, Any]) -> float:
    value = value_training.get("real_pred_mix", training.get("real_pred_mix"))
    if value is None:
        raise ContractError("training config must register real_pred_mix")
    return float(value)


def _gamma(training: Mapping[str, Any], value_training: Mapping[str, Any]) -> float:
    value = value_training.get("gamma", training.get("gamma"))
    if value is None:
        raise ContractError("training config must register terminal return gamma")
    gamma = float(value)
    if not 0 < gamma <= 1:
        raise ContractError("terminal return gamma must lie in (0,1]")
    return gamma


def train_all(
    *,
    device: str,
    output_dir: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root, splits=("train", "selection"))
    receipt = require_latent_receipt(("train", "selection"), base=root)
    model_config = config["model"]
    training = config["training"]
    value_training = _value_training_config(training)
    gamma = _gamma(training, value_training)
    real_pred_mix = _real_pred_mix(training, value_training)
    predictor_train = PredictorTransitionDataset("train", base=root)
    predictor_selection = PredictorTransitionDataset("selection", base=root)
    history_train = HistoryBellmanDataset("train", base=root)
    history_selection = HistoryBellmanDataset("selection", base=root)
    scale = residual_scale(predictor_train)
    torch_device = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config_sha256 = _scientific_config_sha256(config)
    encoder_identity = encoder_identity_from_receipt(receipt)
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": config_sha256,
        "encoder_identity": encoder_identity,
        "residual_scale": scale,
        "dataset_rows": {
            "predictor_train": len(predictor_train),
            "predictor_selection": len(predictor_selection),
            "history_train": len(history_train),
            "history_selection": len(history_selection),
        },
        "terminal_supervision": {
            "source": "WIN anchor plus real five-action successor fitted Bellman",
            "gamma": gamma,
            "private_goal_or_oracle_fields_model_facing": False,
        },
        "seeds": {},
    }
    for raw_seed in training["seeds"]:
        seed = int(raw_seed)
        _seed_everything(seed)
        predictor = ActionPredictor(model_config).to(torch_device)
        predictor_report = _fit_predictor(
            predictor,
            predictor_train,
            predictor_selection,
            scale=scale,
            training=training["predictor"],
            device=torch_device,
            seed=seed,
        )
        for parameter in predictor.parameters():
            parameter.requires_grad_(False)
        predictor.eval()
        if any(parameter.requires_grad for parameter in predictor.parameters()):
            raise ContractError("predictor did not freeze before history/value training")

        _seed_everything(seed + 1)
        event_encoder = EventEncoder(model_config).to(torch_device)
        history_encoder = HistoryEncoder(model_config).to(torch_device)
        value = HistoryValue(model_config).to(torch_device)
        value_report = _fit_history_value(
            predictor,
            event_encoder,
            history_encoder,
            value,
            history_train,
            history_selection,
            scale=scale,
            real_pred_mix=real_pred_mix,
            training=value_training,
            device=torch_device,
            seed=seed + 1,
        )
        model_identity = architecture_identity(
            model_config,
            predictor=predictor,
            event_encoder=event_encoder,
            history_encoder=history_encoder,
            value=value,
        )
        checkpoint = {
            "checkpoint_schema": "switchdoor-action-jepa-v3-history-goal-v1",
            "protocol_id": config["protocol_id"],
            "seed": seed,
            "scientific_config_sha256": config_sha256,
            "model_config": dict(model_config),
            "training_config": dict(training),
            "encoder_identity": encoder_identity,
            "model_identity": model_identity,
            "residual_scale": scale,
            "context_contract": {
                "carry": "complete ordered real L1 success history",
                "reset": "all-zero context",
                "L2_L3_updates": "none; context remains fixed",
                "predicted_events_write_history": False,
            },
            "predictor": predictor.state_dict(),
            "event_encoder": event_encoder.state_dict(),
            "history_encoder": history_encoder.state_dict(),
            "history_value": value.state_dict(),
        }
        destination = output / f"seed_{seed}.pt"
        torch.save(checkpoint, destination)
        summary["seeds"][str(seed)] = {
            "checkpoint": str(destination.resolve()),
            "model_identity": model_identity,
            "predictor": predictor_report,
            "history_value": value_report,
        }
    _write_json(output / "training_report.json", summary)
    return summary
