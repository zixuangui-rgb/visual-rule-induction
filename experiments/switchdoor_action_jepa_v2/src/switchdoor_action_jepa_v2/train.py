from __future__ import annotations

import copy
import hashlib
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
from .data import data_paths, load_layouts, verify_data
from .encoder import load_latent, require_latent_receipt, scientific_config_sha256
from .env import Action, initial_state, is_terminal, render_png, step
from .models import ActionPredictor, MatchedDirectQ, StateValue, jepa_action_scores, parameter_count


class LatentStore:
    def __init__(self, *, base: Path) -> None:
        self.base = base
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, identity: str) -> torch.Tensor:
        if identity not in self.cache:
            self.cache[identity] = load_latent(identity, base=self.base)
        return torch.from_numpy(self.cache[identity])


class TransitionDataset(torch.utils.data.Dataset):
    """Predictor/oracle dataset. Terminal trainers never receive this class."""

    def __init__(self, split: str, *, base: Path) -> None:
        self.rows = read_jsonl(data_paths(base)["transitions"] / f"{split}.jsonl")
        self.latent = LatentStore(base=base)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            "latent": self.latent(str(row["frame_id"])),
            "next_latent": self.latent(str(row["next_frame_id"])),
            "action": torch.tensor(int(row["action"]), dtype=torch.long),
            "successor_distance": torch.tensor(float(row["next_distance"]), dtype=torch.float32),
            "kind": str(row["kind"]),
            "layout_id": str(row["layout_id"]),
            "state_id": str(row["state_id"]),
        }


class TerminalGraphDataset(torch.utils.data.Dataset):
    """Distance-free transition-row Bellman view with five-action target lookup."""

    FORBIDDEN_KEYS = frozenset(("distance", "next_distance"))

    def __init__(self, split: str, *, base: Path, mode: str) -> None:
        if mode not in {"value", "q"}:
            raise ContractError("terminal dataset mode must be value or q")
        self.mode = mode
        raw = read_jsonl(data_paths(base)["transitions"] / f"{split}.jsonl")
        self.latent = LatentStore(base=base)
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for source in raw:
            # Copy only the terminal contract. Oracle fields cannot leak into this object.
            row = {
                "layout_id": str(source["layout_id"]),
                "state_id": str(source["state_id"]),
                "frame_id": str(source["frame_id"]),
                "next_frame_id": str(source["next_frame_id"]),
                "action": int(source["action"]),
                "kind": str(source["kind"]),
                "terminal": bool(source["terminal"]),
            }
            grouped[(row["layout_id"], row["state_id"])].append(row)
        branches_by_state: dict[tuple[str, str], dict[str, Any]] = {}
        for key in sorted(grouped):
            branches = sorted(grouped[key], key=lambda value: int(value["action"]))
            if [branch["action"] for branch in branches] != list(range(5)):
                raise ContractError(
                    "terminal graph requires exactly five ordered actions per state"
                )
            current_ids = {branch["frame_id"] for branch in branches}
            if len(current_ids) != 1:
                raise ContractError("terminal graph state has inconsistent current frame")
            branches_by_state[key] = {
                "next_frame_ids": tuple(branch["next_frame_id"] for branch in branches),
            }
        terminal_frames = {str(row["next_frame_id"]) for row in raw if bool(row["terminal"])}
        self.rows: list[dict[str, Any]] = []
        for source in raw:
            terminal = bool(source["terminal"])
            successor_key = (str(source["layout_id"]), str(source["next_state_id"]))
            target_next_frame_ids: tuple[str, ...] | None = None
            if mode == "value" and terminal:
                target_next_frame_ids = (str(source["next_frame_id"]),) * 5
            elif mode == "value":
                if successor_key not in branches_by_state:
                    raise ContractError("nonterminal successor lacks its five-action branch set")
                target_next_frame_ids = branches_by_state[successor_key]["next_frame_ids"]
            self.rows.append(
                {
                    "layout_id": str(source["layout_id"]),
                    "state_id": str(source["state_id"]),
                    "frame_id": str(source["frame_id"]),
                    "next_frame_id": str(source["next_frame_id"]),
                    "action": int(source["action"]),
                    "kind": str(source["kind"]),
                    "terminal": terminal,
                    "target_next_frame_ids": target_next_frame_ids,
                }
            )
        if terminal_frames != {row["next_frame_id"] for row in self.rows if row["terminal"]}:
            raise ContractError("terminal frame set changed while constructing Bellman view")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        sample: dict[str, Any] = {
            "latent": self.latent(row["frame_id"]),
            "next_latent": self.latent(row["next_frame_id"]),
            "action": torch.tensor(int(row["action"]), dtype=torch.long),
            "terminal": torch.tensor(bool(row["terminal"]), dtype=torch.bool),
            "layout_id": row["layout_id"],
            "state_id": row["state_id"],
        }
        if self.mode == "value":
            sample["target_next_latents"] = torch.stack(
                [self.latent(identity) for identity in row["target_next_frame_ids"]]
            )
        return sample


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _balanced_sampler(
    rows: list[dict[str, Any]], seed: int
) -> torch.utils.data.WeightedRandomSampler:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    kinds_by_root: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        root, kind = str(row["layout_id"]), str(row["kind"])
        counts[(root, kind)] += 1
        kinds_by_root[root].add(kind)
    weights = [
        1.0
        / (
            len(kinds_by_root[str(row["layout_id"])])
            * counts[(str(row["layout_id"]), str(row["kind"]))]
        )
        for row in rows
    ]
    return torch.utils.data.WeightedRandomSampler(
        weights,
        num_samples=len(rows),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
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


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _grouped_mean(rows: list[tuple[str, str, float]]) -> float:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for root, kind, loss in rows:
        grouped[(root, kind)].append(loss)
    return float(np.mean([np.mean(values) for values in grouped.values()]))


def _fit_supervised(
    model: nn.Module,
    train_data: TransitionDataset,
    selection_data: TransitionDataset,
    loss_rows_fn: Callable[[nn.Module, dict[str, Any]], torch.Tensor],
    *,
    training: Mapping[str, Any],
    device: torch.device,
    seed: int,
    selection_score_fn: Callable[[nn.Module], float] | None = None,
    selection_interval: int = 1,
) -> tuple[nn.Module, dict[str, Any]]:
    sampler = _balanced_sampler(train_data.rows, seed)
    loader = torch.utils.data.DataLoader(
        train_data, batch_size=int(training["batch_size"]), sampler=sampler
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data, batch_size=int(training["batch_size"]), shuffle=False
    )
    optimizer = _optimizer(model, training)
    trace: list[dict[str, float]] = []
    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        train_losses: list[float] = []
        for batch in loader:
            batch = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_rows_fn(model, batch).mean()
            if not torch.isfinite(loss):
                raise ContractError("training produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip"]))
            optimizer.step()
            train_losses.append(float(loss.detach()))
        selection_rows: list[tuple[str, str, float]] = []
        model.eval()
        with torch.inference_mode():
            for batch in selection_loader:
                losses = loss_rows_fn(model, _to_device(batch, device)).cpu().tolist()
                selection_rows.extend(
                    (str(root), str(kind), float(loss))
                    for root, kind, loss in zip(
                        batch["layout_id"], batch["kind"], losses, strict=True
                    )
                )
        selection_loss = _grouped_mean(selection_rows)
        selection_score = None
        if epoch % selection_interval == 0 and selection_score_fn is not None:
            selection_score = selection_score_fn(model)
        trace.append(
            {
                "epoch": float(epoch),
                "train_loss": float(np.mean(train_losses)),
                "selection_loss": selection_loss,
                **(
                    {"selection_closed_loop_success": selection_score}
                    if selection_score is not None
                    else {}
                ),
            }
        )
    selected_epoch = int(training["epochs"])
    selected = trace[-1]
    return model, {
        "selected_epoch": selected_epoch,
        "selection_loss_at_fixed_candidate": selected["selection_loss"],
        "selection_closed_loop_success_at_fixed_candidate": selected.get(
            "selection_closed_loop_success"
        ),
        "trace": trace,
    }


def terminal_value_targets(
    target: StateValue,
    batch: dict[str, Any],
    *,
    gamma: float,
    terminal_reward: float,
) -> torch.Tensor:
    batch_size = batch["target_next_latents"].shape[0]
    with torch.inference_mode():
        successor_values = target(batch["target_next_latents"].reshape(-1, 49, 768)).reshape(
            batch_size, 5
        )
        propagated = gamma * successor_values.max(dim=1).values
        return torch.where(
            batch["terminal"],
            torch.full_like(propagated, terminal_reward),
            propagated,
        )


def terminal_q_targets(
    target: MatchedDirectQ,
    batch: dict[str, Any],
    *,
    gamma: float,
    terminal_reward: float,
) -> torch.Tensor:
    with torch.inference_mode():
        next_q = target(batch["next_latent"]).max(dim=1).values
        return torch.where(
            batch["terminal"],
            torch.full_like(next_q, terminal_reward),
            gamma * next_q,
        )


def _terminal_selection_loss(
    model: nn.Module,
    target: nn.Module,
    dataset: TerminalGraphDataset,
    *,
    mode: str,
    gamma: float,
    terminal_reward: float,
    batch_size: int,
    device: torch.device,
) -> float:
    values: list[float] = []
    model.eval()
    target.eval()
    with torch.inference_mode():
        for batch in torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False):
            batch = _to_device(batch, device)
            if mode == "value":
                assert isinstance(model, StateValue) and isinstance(target, StateValue)
                fitted = terminal_value_targets(
                    target,
                    batch,
                    gamma=gamma,
                    terminal_reward=terminal_reward,
                )
                values.extend((model(batch["next_latent"]) - fitted).square().cpu().tolist())
            else:
                assert isinstance(model, MatchedDirectQ) and isinstance(target, MatchedDirectQ)
                fitted = terminal_q_targets(
                    target,
                    batch,
                    gamma=gamma,
                    terminal_reward=terminal_reward,
                )
                values.extend(
                    (model(batch["latent"], batch["action"]) - fitted).square().cpu().tolist()
                )
    return float(np.mean(values))


def _fit_terminal(
    model: nn.Module,
    train_data: TerminalGraphDataset,
    selection_data: TerminalGraphDataset,
    *,
    mode: str,
    training: Mapping[str, Any],
    device: torch.device,
    seed: int,
    selection_score_fn: Callable[[nn.Module], float],
) -> tuple[nn.Module, dict[str, Any]]:
    if mode not in {"value", "q"}:
        raise ContractError("unknown terminal fitted-Bellman mode")
    gamma = float(training["gamma"])
    terminal_reward = float(training["terminal_reward"])
    if not 0 < gamma <= 1:
        raise ContractError("Bellman gamma must be in (0,1]")
    batch_size = int(training["batch_size"])

    def natural_loader(epoch_seed: int) -> torch.utils.data.DataLoader:
        return torch.utils.data.DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(epoch_seed),
        )

    def balanced_loader(epoch_seed: int) -> torch.utils.data.DataLoader:
        return torch.utils.data.DataLoader(
            train_data,
            batch_size=batch_size,
            sampler=_balanced_sampler(train_data.rows, epoch_seed),
        )

    optimizer = _optimizer(model, training)
    target = copy.deepcopy(model).eval()
    trace: list[dict[str, float]] = []
    global_epoch = 0
    for bellman_round in range(1, int(training["bellman_rounds"]) + 1):
        target.load_state_dict(model.state_dict())
        target.eval()
        round_losses: list[float] = []
        round_loaders = (
            [natural_loader(seed + bellman_round)]
            if mode == "value"
            else [
                balanced_loader(seed + 2 * bellman_round),
                natural_loader(seed + 2 * bellman_round + 1),
            ]
        )
        if len(round_loaders) != int(training["epochs_per_round"]):
            raise ContractError("terminal sampling schedule differs from the registered budget")
        for loader in round_loaders:
            global_epoch += 1
            model.train()
            for batch in loader:
                batch = _to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                if mode == "value":
                    assert isinstance(model, StateValue) and isinstance(target, StateValue)
                    fitted = terminal_value_targets(
                        target,
                        batch,
                        gamma=gamma,
                        terminal_reward=terminal_reward,
                    )
                    loss = (model(batch["next_latent"]) - fitted).square().mean()
                else:
                    assert isinstance(model, MatchedDirectQ) and isinstance(target, MatchedDirectQ)
                    fitted = terminal_q_targets(
                        target,
                        batch,
                        gamma=gamma,
                        terminal_reward=terminal_reward,
                    )
                    loss = (model(batch["latent"], batch["action"]) - fitted).square().mean()
                if not torch.isfinite(loss):
                    raise ContractError("terminal training produced a non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip"]))
                optimizer.step()
                round_losses.append(float(loss.detach()))
        selection_loss = _terminal_selection_loss(
            model,
            target,
            selection_data,
            mode=mode,
            gamma=gamma,
            terminal_reward=terminal_reward,
            batch_size=int(training["batch_size"]),
            device=device,
        )
        selection_score = selection_score_fn(model)
        trace.append(
            {
                "bellman_round": float(bellman_round),
                "epoch": float(global_epoch),
                "train_loss": float(np.mean(round_losses)),
                "selection_loss": selection_loss,
                "selection_closed_loop_success": selection_score,
            }
        )
    selected_round = int(training["bellman_rounds"])
    selected = trace[-1]
    return model, {
        "selected_bellman_round": selected_round,
        "selected_epoch": selected_round * int(training["epochs_per_round"]),
        "selection_loss_at_fixed_candidate": selected["selection_loss"],
        "selection_closed_loop_success_at_fixed_candidate": selected[
            "selection_closed_loop_success"
        ],
        "trace": trace,
        "target_update": "synchronous_round_frozen",
    }


def _selection_closed_loop_success(
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    layouts: list[tuple[str, Any, int]],
    action_cap_factor: float,
    resolution: int,
    base: Path,
    device: torch.device,
) -> float:
    successes = 0
    with torch.inference_mode():
        for _root_id, layout, oracle_actions in layouts:
            state = initial_state(layout)
            cap = max(oracle_actions, math.ceil(oracle_actions * action_cap_factor))
            for _ in range(cap):
                png = render_png(layout, state, resolution=resolution)
                identity = hashlib.sha256(png).hexdigest()
                latent = (
                    torch.from_numpy(load_latent(identity, base=base).astype(np.float32))
                    .unsqueeze(0)
                    .to(device)
                )
                scores = score_fn(latent)
                if tuple(scores.shape) != (5,) or not torch.isfinite(scores).all():
                    raise ContractError("selection controller must emit five finite scores")
                state = step(layout, state, Action(int(torch.argmax(scores).item())))
                if is_terminal(layout, state):
                    successes += 1
                    break
    return successes / len(layouts)


def train_all(*, device: str, output_dir: str | Path, base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root, splits=("train", "selection"))
    receipt = require_latent_receipt(("train", "selection"), base=root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_data = TransitionDataset("train", base=root)
    selection_data = TransitionDataset("selection", base=root)
    terminal_value_train = TerminalGraphDataset("train", base=root, mode="value")
    terminal_value_selection = TerminalGraphDataset("selection", base=root, mode="value")
    terminal_q_train = TerminalGraphDataset("train", base=root, mode="q")
    terminal_q_selection = TerminalGraphDataset("selection", base=root, mode="q")
    if any(TerminalGraphDataset.FORBIDDEN_KEYS & set(row) for row in terminal_value_train.rows):
        raise ContractError("oracle distance leaked into terminal graph")
    scale = residual_scale(train_data)
    torch_device = torch.device(device)
    model_config, training = config["model"], config["training"]
    selection_layouts = load_layouts("selection", base=root)
    selection_kwargs = {
        "layouts": selection_layouts,
        "action_cap_factor": float(config["evaluation"]["action_cap_oracle_factor"]),
        "resolution": int(config["task"]["render_resolution"]),
        "base": root,
        "device": torch_device,
    }
    predictor_count = parameter_count(ActionPredictor(model_config))
    value_count = parameter_count(StateValue(model_config))
    q_count = parameter_count(MatchedDirectQ(model_config))
    relative_gap = abs(q_count - (predictor_count + value_count)) / (predictor_count + value_count)
    if relative_gap > float(model_config["capacity_match_relative_tolerance"]):
        raise ContractError("matched Direct-Q capacity exceeds registered tolerance")
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "residual_scale": scale,
        "fixed_common_candidate_t": 20,
        "recipe_budget": {
            "transition_rows": len(train_data),
            "terminal_value_transition_rows": len(terminal_value_train),
            "terminal_direct_q_transition_rows": len(terminal_q_train),
            "parameter_counts": {
                "predictor": predictor_count,
                "value": value_count,
                "action_jepa_value_total": predictor_count + value_count,
                "matched_direct_q": q_count,
                "relative_capacity_gap": relative_gap,
            },
            "optimizer_steps": {
                "predictor": int(training["predictor"]["epochs"])
                * math.ceil(len(train_data) / int(training["predictor"]["batch_size"])),
                "oracle_value": int(training["oracle_value"]["epochs"])
                * math.ceil(len(train_data) / int(training["oracle_value"]["batch_size"])),
                "oracle_direct_q": int(training["oracle_direct_q"]["epochs"])
                * math.ceil(len(train_data) / int(training["oracle_direct_q"]["batch_size"])),
                "terminal_value": int(training["terminal_value"]["bellman_rounds"])
                * int(training["terminal_value"]["epochs_per_round"])
                * math.ceil(
                    len(terminal_value_train) / int(training["terminal_value"]["batch_size"])
                ),
                "terminal_direct_q": int(training["terminal_direct_q"]["bellman_rounds"])
                * int(training["terminal_direct_q"]["epochs_per_round"])
                * math.ceil(
                    len(terminal_q_train) / int(training["terminal_direct_q"]["batch_size"])
                ),
            },
            "inference": {
                "candidate_actions_per_decision": 5,
                "search_or_recursive_rollout": False,
                "jepa_model_calls": "five predictor successors plus batched Value",
                "direct_q_model_calls": "one batched five-action scorer",
            },
        },
        "seeds": {},
    }
    predictor_steps = summary["recipe_budget"]["optimizer_steps"]["predictor"]
    oracle_value_steps = summary["recipe_budget"]["optimizer_steps"]["oracle_value"]
    oracle_q_steps = summary["recipe_budget"]["optimizer_steps"]["oracle_direct_q"]
    terminal_value_steps = summary["recipe_budget"]["optimizer_steps"]["terminal_value"]
    terminal_q_steps = summary["recipe_budget"]["optimizer_steps"]["terminal_direct_q"]
    if predictor_steps + oracle_value_steps != oracle_q_steps:
        raise ContractError("oracle P20+V20 optimizer steps do not match Q40")
    if predictor_steps + terminal_value_steps != terminal_q_steps:
        raise ContractError("terminal P20+V20 optimizer steps do not match Q40")

    def predictor_loss(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        assert isinstance(model, ActionPredictor)
        target = (batch["next_latent"].float() - batch["latent"].float()) / scale
        return (
            (model(batch["latent"], batch["action"]) - target)
            .square()
            .flatten(start_dim=1)
            .mean(dim=1)
        )

    def value_loss(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        assert isinstance(model, StateValue)
        target = float(training["oracle_return_gamma"]) ** batch["successor_distance"]
        return (model(batch["next_latent"]) - target).square()

    def q_loss(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        assert isinstance(model, MatchedDirectQ)
        target = float(training["oracle_return_gamma"]) ** batch["successor_distance"]
        return (model(batch["latent"], batch["action"]) - target).square()

    encoder_identity = {
        "factory": receipt["factory"],
        "feature_contract": receipt["feature_contract"],
        "train_selection_frame_set_sha256": receipt["frame_set_sha256"],
        "train_selection_latent_set_sha256": receipt["latent_set_sha256"],
    }
    for seed_item in training["seeds"]:
        seed = int(seed_item)
        _seed_everything(seed)
        predictor, predictor_report = _fit_supervised(
            ActionPredictor(model_config).to(torch_device),
            train_data,
            selection_data,
            predictor_loss,
            training=training["predictor"],
            device=torch_device,
            seed=seed,
        )
        for parameter in predictor.parameters():
            parameter.requires_grad_(False)
        predictor.eval()
        _seed_everything(seed + 1)
        oracle_value, oracle_value_report = _fit_supervised(
            StateValue(model_config).to(torch_device),
            train_data,
            selection_data,
            value_loss,
            training=training["oracle_value"],
            device=torch_device,
            seed=seed + 1,
            selection_score_fn=lambda model, predictor=predictor: _selection_closed_loop_success(
                lambda latent: jepa_action_scores(
                    predictor,
                    model,  # type: ignore[arg-type]
                    latent,
                    residual_scale=scale,
                )[0],
                **selection_kwargs,
            ),
            selection_interval=int(training["oracle_value"]["selection_interval_epochs"]),
        )
        _seed_everything(seed + 1)
        oracle_q, oracle_q_report = _fit_supervised(
            MatchedDirectQ(model_config).to(torch_device),
            train_data,
            selection_data,
            q_loss,
            training=training["oracle_direct_q"],
            device=torch_device,
            seed=seed + 1,
            selection_score_fn=lambda model, predictor=predictor: _selection_closed_loop_success(
                lambda latent: model(latent)[0],  # type: ignore[operator]
                **selection_kwargs,
            ),
            selection_interval=int(training["oracle_direct_q"]["selection_interval_epochs"]),
        )
        _seed_everything(seed + 1)
        terminal_value, terminal_value_report = _fit_terminal(
            StateValue(model_config).to(torch_device),
            terminal_value_train,
            terminal_value_selection,
            mode="value",
            training=training["terminal_value"],
            device=torch_device,
            seed=seed + 1,
            selection_score_fn=lambda model, predictor=predictor: _selection_closed_loop_success(
                lambda latent: jepa_action_scores(
                    predictor,
                    model,  # type: ignore[arg-type]
                    latent,
                    residual_scale=scale,
                )[0],
                **selection_kwargs,
            ),
        )
        _seed_everything(seed + 1)
        terminal_q, terminal_q_report = _fit_terminal(
            MatchedDirectQ(model_config).to(torch_device),
            terminal_q_train,
            terminal_q_selection,
            mode="q",
            training=training["terminal_direct_q"],
            device=torch_device,
            seed=seed + 1,
            selection_score_fn=lambda model: _selection_closed_loop_success(
                lambda latent: model(latent)[0],  # type: ignore[operator]
                **selection_kwargs,
            ),
        )
        checkpoint = {
            "protocol_id": config["protocol_id"],
            "seed": seed,
            "residual_scale": scale,
            "model_config": model_config,
            "training_config": training,
            "scientific_config_sha256": scientific_config_sha256(config),
            "encoder_identity": encoder_identity,
            "fixed_common_candidate_t": 20,
            "predictor": predictor.state_dict(),
            "oracle_value": oracle_value.state_dict(),
            "oracle_direct_q": oracle_q.state_dict(),
            "terminal_value": terminal_value.state_dict(),
            "terminal_direct_q": terminal_q.state_dict(),
        }
        destination = output / f"seed_{seed}.pt"
        torch.save(checkpoint, destination)
        summary["seeds"][str(seed)] = {
            "checkpoint": str(destination.resolve()),
            "predictor": predictor_report,
            "oracle_value": oracle_value_report,
            "oracle_direct_q": oracle_q_report,
            "terminal_value": terminal_value_report,
            "terminal_direct_q": terminal_q_report,
        }
    write_json(output / "training_report.json", summary)
    return summary
