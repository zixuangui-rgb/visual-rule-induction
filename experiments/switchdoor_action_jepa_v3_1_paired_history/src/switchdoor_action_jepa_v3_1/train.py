from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ARM_IDS, ContractError, experiment_root, load_config, write_json
from .data import (
    LegacyHistoryBellmanDataset,
    PairedHistoryDataset,
    PredictorTransitionDataset,
    collate_legacy_history_batch,
    collate_paired_history_batch,
    collate_predictor_batch,
    residual_scale,
    verify_data,
)
from .encoder import encoder_identity_from_receipt, require_latent_receipt
from .models import (
    ACTION_COUNT,
    LATENT_DIM,
    LATENT_TOKENS,
    ActionPredictor,
    EventEncoder,
    EvidenceMemoryEncoder,
    EvidenceValue,
    HistoryEncoder,
    HistoryValue,
    NoHistoryValue,
    architecture_identity,
    encode_support_context,
    parameter_count,
)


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


def _optimizer(parameters: Any, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        parameters,
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )


def _scientific_config_sha256(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _predictor_loss(
    predictor: ActionPredictor,
    batch: dict[str, Any],
    *,
    scale: float,
) -> torch.Tensor:
    target = (batch["next_latent"].float() - batch["latent"].float()) / scale
    return (
        (predictor(batch["latent"], batch["action"]) - target)
        .square()
        .flatten(start_dim=1)
        .mean(dim=1)
    )


def _fit_predictor(
    predictor: ActionPredictor,
    train_data: PredictorTransitionDataset,
    selection_data: PredictorTransitionDataset,
    *,
    scale: float,
    config: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        collate_fn=collate_predictor_batch,
        generator=torch.Generator().manual_seed(seed),
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        collate_fn=collate_predictor_batch,
    )
    optimizer = _optimizer(predictor.parameters(), config)
    trace: list[dict[str, float | int]] = []
    for epoch in range(1, int(config["epochs"]) + 1):
        predictor.train()
        train_losses: list[float] = []
        for raw_batch in train_loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = _predictor_loss(predictor, batch, scale=scale).mean()
            if not torch.isfinite(loss):
                raise ContractError("predictor produced a non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(predictor.parameters(), float(config["gradient_clip"]))
            optimizer.step()
            train_losses.append(float(loss.detach()))
        predictor.eval()
        selection_losses: list[float] = []
        with torch.inference_mode():
            for raw_batch in selection_loader:
                selection_losses.extend(
                    _predictor_loss(
                        predictor,
                        _to_device(raw_batch, device),
                        scale=scale,
                    )
                    .cpu()
                    .tolist()
                )
        trace.append(
            {
                "epoch": epoch,
                "train_mse": float(np.mean(train_losses)),
                "selection_mse": float(np.mean(selection_losses)),
            }
        )
    return {
        "fixed_epoch": int(config["epochs"]),
        "optimizer_steps": int(config["epochs"]) * len(train_loader),
        "trace": trace,
    }


def _legacy_contexts(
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


def _legacy_fqi_terms(
    predictor: ActionPredictor,
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    value: HistoryValue,
    target_event_encoder: EventEncoder,
    target_history_encoder: HistoryEncoder,
    target_value: HistoryValue,
    batch: dict[str, Any],
    *,
    scale: float,
    gamma: float,
    terminal_reward: float,
    real_pred_mix: float,
) -> dict[str, torch.Tensor]:
    carry, reset = _legacy_contexts(event_encoder, history_encoder, batch)
    with torch.no_grad():
        target_carry, target_reset = _legacy_contexts(
            target_event_encoder, target_history_encoder, batch
        )
        predicted = predictor.predict_next(batch["latent"], batch["action"], scale)
        batch_size = batch["target_next_latents"].shape[0]
        successors = batch["target_next_latents"].reshape(
            batch_size * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM
        )

        def bootstrap(context: torch.Tensor) -> torch.Tensor:
            expanded = (
                context[:, None].expand(-1, ACTION_COUNT, -1).reshape(batch_size * ACTION_COUNT, -1)
            )
            scores = target_value(successors, expanded).reshape(batch_size, ACTION_COUNT)
            return scores.max(1).values

        reward = torch.full((batch_size,), terminal_reward, device=batch["latent"].device)
        carry_target = torch.where(batch["terminal"], reward, gamma * bootstrap(target_carry))
        reset_target = torch.where(batch["terminal"], reward, gamma * bootstrap(target_reset))
    terms = {
        "carry_real": (value(batch["next_latent"], carry) - carry_target).square(),
        "carry_pred": (value(predicted.detach(), carry) - carry_target).square(),
        "reset_real": (value(batch["next_latent"], reset) - reset_target).square(),
        "reset_pred": (value(predicted.detach(), reset) - reset_target).square(),
    }
    terms["carry"] = real_pred_mix * terms["carry_real"] + (1 - real_pred_mix) * terms["carry_pred"]
    terms["reset"] = real_pred_mix * terms["reset_real"] + (1 - real_pred_mix) * terms["reset_pred"]
    terms["total"] = 0.5 * (terms["carry"] + terms["reset"])
    return terms


def _legacy_metrics(
    predictor: ActionPredictor,
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    value: HistoryValue,
    target_event_encoder: EventEncoder,
    target_history_encoder: HistoryEncoder,
    target_value: HistoryValue,
    loader: torch.utils.data.DataLoader,
    *,
    scale: float,
    gamma: float,
    terminal_reward: float,
    real_pred_mix: float,
    device: torch.device,
) -> dict[str, float]:
    collected: dict[str, list[float]] = defaultdict(list)
    for module in (predictor, event_encoder, history_encoder, value):
        module.eval()
    with torch.inference_mode():
        for raw_batch in loader:
            terms = _legacy_fqi_terms(
                predictor,
                event_encoder,
                history_encoder,
                value,
                target_event_encoder,
                target_history_encoder,
                target_value,
                _to_device(raw_batch, device),
                scale=scale,
                gamma=gamma,
                terminal_reward=terminal_reward,
                real_pred_mix=real_pred_mix,
            )
            for name, values in terms.items():
                collected[name].extend(values.cpu().tolist())
    return {f"{name}_mse": float(np.mean(values)) for name, values in collected.items()}


def _fit_legacy_fqi(
    predictor: ActionPredictor,
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    value: HistoryValue,
    train_data: LegacyHistoryBellmanDataset,
    selection_data: LegacyHistoryBellmanDataset,
    *,
    scale: float,
    common: Mapping[str, Any],
    config: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    if config.get("target_update") != "synchronous_round_frozen":
        raise ContractError("A0 requires a synchronous frozen target per FQI round")
    if int(config["epochs_per_round"]) != 1:
        raise ContractError("A0 reproduces one epoch per registered FQI round")
    if float(config["nonterminal_reward"]) != 0:
        raise ContractError("A0 nonterminal reward must be zero")
    real_pred_mix = float(config["real_pred_mix"])
    if not math.isclose(real_pred_mix, 0.5, abs_tol=1e-12):
        raise ContractError("A0 requires the v3 1:1 real/predicted loss")
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=int(common["batch_size"]),
        shuffle=True,
        collate_fn=collate_legacy_history_batch,
        generator=torch.Generator().manual_seed(seed),
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data,
        batch_size=int(common["batch_size"]),
        shuffle=False,
        collate_fn=collate_legacy_history_batch,
    )
    trainable = (
        list(event_encoder.parameters())
        + list(history_encoder.parameters())
        + list(value.parameters())
    )
    optimizer = _optimizer(trainable, common)
    target_event = copy.deepcopy(event_encoder).eval()
    target_history = copy.deepcopy(history_encoder).eval()
    target_value = copy.deepcopy(value).eval()
    for module in (target_event, target_history, target_value):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    bellman_rounds = int(config["bellman_rounds"])
    trace: list[dict[str, Any]] = []
    for round_index in range(1, bellman_rounds + 1):
        target_event.load_state_dict(event_encoder.state_dict())
        target_history.load_state_dict(history_encoder.state_dict())
        target_value.load_state_dict(value.state_dict())
        predictor.eval()
        event_encoder.train()
        history_encoder.train()
        value.train()
        losses: list[float] = []
        for raw_batch in train_loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            terms = _legacy_fqi_terms(
                predictor,
                event_encoder,
                history_encoder,
                value,
                target_event,
                target_history,
                target_value,
                batch,
                scale=scale,
                gamma=float(config["gamma"]),
                terminal_reward=float(config["terminal_reward"]),
                real_pred_mix=real_pred_mix,
            )
            loss = terms["total"].mean()
            if not torch.isfinite(loss):
                raise ContractError("A0 produced a non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, float(common["gradient_clip"]))
            optimizer.step()
            losses.append(float(loss.detach()))
        trace.append(
            {
                "round": round_index,
                "train_total_mse": float(np.mean(losses)),
                "selection": _legacy_metrics(
                    predictor,
                    event_encoder,
                    history_encoder,
                    value,
                    target_event,
                    target_history,
                    target_value,
                    selection_loader,
                    scale=scale,
                    gamma=float(config["gamma"]),
                    terminal_reward=float(config["terminal_reward"]),
                    real_pred_mix=real_pred_mix,
                    device=device,
                ),
            }
        )
    return {
        "fixed_round": bellman_rounds,
        "optimizer_steps": bellman_rounds * len(train_loader),
        "target_update": config["target_update"],
        "trace": trace,
    }


def _support_context(
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    batch: dict[str, Any],
    prefix: str,
) -> torch.Tensor:
    return encode_support_context(
        event_encoder,
        history_encoder,
        batch[f"{prefix}_support_latent"],
        batch[f"{prefix}_support_action"],
        batch[f"{prefix}_support_next_latent"],
        batch[f"{prefix}_support_status"],
        batch[f"{prefix}_support_lengths"],
    )


def _predicted_successors(
    predictor: ActionPredictor,
    current: torch.Tensor,
    actions: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    batch = current.shape[0]
    if tuple(actions.shape) != (batch, ACTION_COUNT):
        raise ContractError("paired actions must have shape [B,5]")
    expanded = (
        current[:, None]
        .expand(-1, ACTION_COUNT, -1, -1)
        .reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)
    )
    with torch.no_grad():
        predicted = predictor.predict_next(expanded, actions.reshape(-1), scale)
    return predicted.reshape(batch, ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)


def _history_scores(
    value: HistoryValue,
    successors: torch.Tensor,
    context: torch.Tensor,
) -> torch.Tensor:
    batch = successors.shape[0]
    expanded_context = (
        context[:, None].expand(-1, ACTION_COUNT, -1).reshape(batch * ACTION_COUNT, -1)
    )
    return value(
        successors.reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM),
        expanded_context,
    ).reshape(batch, ACTION_COUNT)


def _evidence_scores(
    value: EvidenceValue,
    successors: torch.Tensor,
    evidence: torch.Tensor,
) -> torch.Tensor:
    batch = successors.shape[0]
    expanded = (
        evidence[:, None]
        .expand(-1, ACTION_COUNT, -1, -1)
        .reshape(batch * ACTION_COUNT, evidence.shape[1], evidence.shape[2])
    )
    return value(
        successors.reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM),
        expanded,
    ).reshape(batch, ACTION_COUNT)


def _no_history_scores(value: NoHistoryValue, successors: torch.Tensor) -> torch.Tensor:
    batch = successors.shape[0]
    return value(successors.reshape(batch * ACTION_COUNT, LATENT_TOKENS, LATENT_DIM)).reshape(
        batch, ACTION_COUNT
    )


def _set_margin_loss(
    scores: torch.Tensor,
    optimal_mask: torch.Tensor,
    critical: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    if optimal_mask.dtype != torch.bool or tuple(optimal_mask.shape) != tuple(scores.shape):
        raise ContractError("optimal action mask must be bool [B,5]")
    valid = critical.bool() & optimal_mask.any(dim=1) & (~optimal_mask).any(dim=1)
    if not bool(valid.any()):
        return scores.sum() * 0
    selected_scores = scores[valid]
    selected_mask = optimal_mask[valid]
    negative_infinity = torch.finfo(selected_scores.dtype).min
    best_optimal = selected_scores.masked_fill(~selected_mask, negative_infinity).max(dim=1).values
    best_nonoptimal = (
        selected_scores.masked_fill(selected_mask, negative_infinity).max(dim=1).values
    )
    return F.relu(float(margin) - best_optimal + best_nonoptimal).mean()


def _critical_mean(
    values: torch.Tensor,
    critical: torch.Tensor,
    critical_weight: float,
) -> torch.Tensor:
    if values.ndim != 1 or tuple(critical.shape) != tuple(values.shape):
        raise ContractError("per-state loss and critical mask shapes differ")
    weights = torch.where(
        critical.bool(),
        torch.full_like(values, 1.0 + float(critical_weight)),
        torch.ones_like(values),
    )
    denominator = weights.sum()
    if not bool(denominator > 0):
        raise ContractError("critical weighting removed the complete batch")
    return (values * weights).sum() / denominator


def _paired_objective(
    scores: Mapping[str, torch.Tensor],
    batch: dict[str, Any],
    config: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    q_green = batch["q_green"].float()
    q_blue = batch["q_blue"].float()
    critical = batch["critical"].bool()
    expected = (q_green.shape[0], ACTION_COUNT)
    if tuple(q_green.shape) != expected or tuple(q_blue.shape) != expected:
        raise ContractError("paired Q targets must have shape [B,5]")
    real_pred_mix = float(config.get("real_pred_mix", 0.5))
    if not math.isclose(real_pred_mix, 0.5, abs_tol=1e-12):
        raise ContractError("V3.1 requires the registered 1:1 real/predicted loss")
    critical_weight = float(config["critical_weight"])

    bellman_per_state: list[torch.Tensor] = []
    delta_per_state: list[torch.Tensor] = []
    rank_terms: list[torch.Tensor] = []
    for mode, mode_weight in (("real", real_pred_mix), ("pred", 1 - real_pred_mix)):
        green = scores[f"green_{mode}"]
        blue = scores[f"blue_{mode}"]
        bellman_per_state.append(
            mode_weight
            * 0.5
            * ((green - q_green).square().mean(1) + (blue - q_blue).square().mean(1))
        )
        delta_error = (green - blue) - (q_green - q_blue)
        delta_per_state.append(
            mode_weight
            * F.smooth_l1_loss(delta_error, torch.zeros_like(delta_error), reduction="none").mean(1)
        )
        rank_terms.extend(
            (
                mode_weight
                * _set_margin_loss(
                    green,
                    batch["optimal_mask_green"],
                    critical,
                    margin=float(config["margin"]),
                ),
                mode_weight
                * _set_margin_loss(
                    blue,
                    batch["optimal_mask_blue"],
                    critical,
                    margin=float(config["margin"]),
                ),
            )
        )
    bellman = _critical_mean(sum(bellman_per_state), critical, critical_weight)
    delta = _critical_mean(sum(delta_per_state), critical, critical_weight)
    ranking = 0.5 * sum(rank_terms)
    total = (
        float(config["bellman_weight"]) * bellman
        + float(config["delta_weight"]) * delta
        + float(config["ranking_weight"]) * ranking
    )
    return {"total": total, "bellman": bellman, "delta": delta, "ranking": ranking}


def _paired_arm_terms(
    arm_id: str,
    predictor: ActionPredictor,
    modules: Mapping[str, nn.Module],
    batch: dict[str, Any],
    *,
    scale: float,
    paired_config: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    current = batch["current_latent"]
    real = batch["real_next_latents"].float()
    if tuple(real.shape[1:]) != (ACTION_COUNT, LATENT_TOKENS, LATENT_DIM):
        raise ContractError("real paired successors must have shape [B,5,49,768]")
    predicted = _predicted_successors(predictor, current, batch["actions"], scale=scale).detach()
    if arm_id == "a1_paired_gru":
        event_encoder = modules["event_encoder"]
        history_encoder = modules["history_encoder"]
        value = modules["history_value"]
        assert isinstance(event_encoder, EventEncoder)
        assert isinstance(history_encoder, HistoryEncoder)
        assert isinstance(value, HistoryValue)
        green = _support_context(event_encoder, history_encoder, batch, "green")
        blue = _support_context(event_encoder, history_encoder, batch, "blue")
        scores = {
            "green_real": _history_scores(value, real, green),
            "green_pred": _history_scores(value, predicted, green),
            "blue_real": _history_scores(value, real, blue),
            "blue_pred": _history_scores(value, predicted, blue),
        }
        return _paired_objective(scores, batch, paired_config)
    if arm_id == "a2_paired_evidence_memory":
        evidence_encoder = modules["evidence_encoder"]
        value = modules["evidence_value"]
        assert isinstance(evidence_encoder, EvidenceMemoryEncoder)
        assert isinstance(value, EvidenceValue)
        green = evidence_encoder(
            batch["green_support_next_latent"],
            batch["green_support_status"],
            batch["green_support_lengths"],
        )
        blue = evidence_encoder(
            batch["blue_support_next_latent"],
            batch["blue_support_status"],
            batch["blue_support_lengths"],
        )
        scores = {
            "green_real": _evidence_scores(value, real, green),
            "green_pred": _evidence_scores(value, predicted, green),
            "blue_real": _evidence_scores(value, real, blue),
            "blue_pred": _evidence_scores(value, predicted, blue),
        }
        return _paired_objective(scores, batch, paired_config)
    if arm_id == "b_no_history":
        value = modules["no_history_value"]
        assert isinstance(value, NoHistoryValue)
        real_scores = _no_history_scores(value, real)
        pred_scores = _no_history_scores(value, predicted)
        q_green = batch["q_green"].float()
        q_blue = batch["q_blue"].float()
        real_loss = 0.5 * (
            (real_scores - q_green).square().mean(1) + (real_scores - q_blue).square().mean(1)
        )
        pred_loss = 0.5 * (
            (pred_scores - q_green).square().mean(1) + (pred_scores - q_blue).square().mean(1)
        )
        mix = float(paired_config.get("real_pred_mix", 0.5))
        if not math.isclose(mix, 0.5, abs_tol=1e-12):
            raise ContractError("NoHistory requires the registered 1:1 real/predicted loss")
        bellman = _critical_mean(
            mix * real_loss + (1 - mix) * pred_loss,
            batch["critical"].bool(),
            float(paired_config["critical_weight"]),
        )
        total = float(paired_config["bellman_weight"]) * bellman
        return {
            "total": total,
            "bellman": bellman,
            "delta": total.detach() * 0,
            "ranking": total.detach() * 0,
        }
    raise ContractError(f"unsupported paired arm: {arm_id}")


def _paired_loader(
    dataset: PairedHistoryDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    critical_fraction: float | None,
) -> torch.utils.data.DataLoader:
    if not shuffle or critical_fraction is None:
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_paired_history_batch,
            generator=torch.Generator().manual_seed(seed) if shuffle else None,
        )
    if not 0 < critical_fraction < 1:
        raise ContractError("critical_batch_fraction must lie strictly between zero and one")
    rows = getattr(dataset, "rows", None)
    if isinstance(rows, list) and len(rows) == len(dataset):
        critical = [bool(row["critical"]) for row in rows]
    else:
        critical = []
        for index in range(len(dataset)):
            value = dataset[index]["critical"]
            critical.append(bool(value.item() if isinstance(value, torch.Tensor) else value))
    critical_count = sum(critical)
    if critical_count == 0 or critical_count == len(critical):
        raise ContractError("paired train data must contain critical and non-critical states")
    critical_per_batch = round(batch_size * critical_fraction)
    if not math.isclose(critical_per_batch / batch_size, critical_fraction, abs_tol=1e-12):
        raise ContractError("batch size cannot represent the exact registered critical fraction")
    batch_sampler = _CriticalBatchSampler(
        critical,
        batch_size=batch_size,
        critical_per_batch=critical_per_batch,
        seed=seed,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_paired_history_batch,
    )


class _CriticalBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Deterministic full batches with an exact critical/non-critical ratio."""

    def __init__(
        self,
        flags: list[bool],
        *,
        batch_size: int,
        critical_per_batch: int,
        seed: int,
    ) -> None:
        if not 0 < critical_per_batch < batch_size:
            raise ContractError("each paired batch needs both state classes")
        self.critical = [index for index, flag in enumerate(flags) if flag]
        self.noncritical = [index for index, flag in enumerate(flags) if not flag]
        if not self.critical or not self.noncritical:
            raise ContractError("paired sampler needs both state classes")
        self.batch_size = batch_size
        self.critical_per_batch = critical_per_batch
        self.seed = seed
        self.iteration = 0
        self.last_epoch_summary: dict[str, float | int | bool] | None = None

    def __len__(self) -> int:
        return math.ceil((len(self.critical) + len(self.noncritical)) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.iteration)
        self.iteration += 1
        noncritical_per_batch = self.batch_size - self.critical_per_batch
        critical_draws: list[int] = []
        noncritical_draws: list[int] = []
        for _ in range(len(self)):
            selected_critical = (
                rng.sample(self.critical, self.critical_per_batch)
                if len(self.critical) >= self.critical_per_batch
                else rng.choices(self.critical, k=self.critical_per_batch)
            )
            selected_noncritical = (
                rng.sample(self.noncritical, noncritical_per_batch)
                if len(self.noncritical) >= noncritical_per_batch
                else rng.choices(self.noncritical, k=noncritical_per_batch)
            )
            critical_draws.extend(selected_critical)
            noncritical_draws.extend(selected_noncritical)
            batch = selected_critical + selected_noncritical
            rng.shuffle(batch)
            yield batch
        critical_unique, noncritical_unique = len(set(critical_draws)), len(set(noncritical_draws))
        total_draws = len(critical_draws) + len(noncritical_draws)
        self.last_epoch_summary = {
            "sampling_replacement_across_batches": True,
            "steps": len(self),
            "total_draws": total_draws,
            "critical_draws": len(critical_draws),
            "noncritical_draws": len(noncritical_draws),
            "actual_critical_fraction": len(critical_draws) / total_draws,
            "critical_unique": critical_unique,
            "noncritical_unique": noncritical_unique,
            "critical_duplicate_draws": len(critical_draws) - critical_unique,
            "noncritical_duplicate_draws": len(noncritical_draws) - noncritical_unique,
            "critical_coverage": critical_unique / len(self.critical),
            "noncritical_coverage": noncritical_unique / len(self.noncritical),
        }


def _paired_metrics(
    arm_id: str,
    predictor: ActionPredictor,
    modules: Mapping[str, nn.Module],
    loader: torch.utils.data.DataLoader,
    *,
    scale: float,
    config: Mapping[str, Any],
    device: torch.device,
) -> dict[str, float]:
    predictor.eval()
    for module in modules.values():
        module.eval()
    collected: dict[str, list[float]] = defaultdict(list)
    with torch.inference_mode():
        for raw_batch in loader:
            terms = _paired_arm_terms(
                arm_id,
                predictor,
                modules,
                _to_device(raw_batch, device),
                scale=scale,
                paired_config=config,
            )
            for name, value in terms.items():
                collected[name].append(float(value))
    return {name: float(np.mean(values)) for name, values in collected.items()}


def _fit_paired_arm(
    arm_id: str,
    predictor: ActionPredictor,
    modules: Mapping[str, nn.Module],
    train_data: PairedHistoryDataset,
    selection_data: PairedHistoryDataset,
    *,
    scale: float,
    common: Mapping[str, Any],
    paired_config: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    train_loader = _paired_loader(
        train_data,
        batch_size=int(common["batch_size"]),
        shuffle=True,
        seed=seed,
        critical_fraction=float(paired_config["critical_batch_fraction"]),
    )
    selection_loader = _paired_loader(
        selection_data,
        batch_size=int(common["batch_size"]),
        shuffle=False,
        seed=seed,
        critical_fraction=None,
    )
    trainable = [parameter for module in modules.values() for parameter in module.parameters()]
    optimizer = _optimizer(trainable, common)
    trace: list[dict[str, Any]] = []
    for epoch in range(1, int(common["epochs"]) + 1):
        predictor.eval()
        for module in modules.values():
            module.train()
        collected: dict[str, list[float]] = defaultdict(list)
        for raw_batch in train_loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            terms = _paired_arm_terms(
                arm_id,
                predictor,
                modules,
                batch,
                scale=scale,
                paired_config=paired_config,
            )
            loss = terms["total"]
            if not torch.isfinite(loss):
                raise ContractError(f"{arm_id} produced a non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, float(common["gradient_clip"]))
            optimizer.step()
            for name, value in terms.items():
                collected[name].append(float(value.detach()))
        sampler = train_loader.batch_sampler
        if not isinstance(sampler, _CriticalBatchSampler) or sampler.last_epoch_summary is None:
            raise ContractError("paired sampler did not emit its registered epoch receipt")
        trace.append(
            {
                "epoch": epoch,
                "train": {name: float(np.mean(values)) for name, values in collected.items()},
                "sampling": dict(sampler.last_epoch_summary),
                "selection": _paired_metrics(
                    arm_id,
                    predictor,
                    modules,
                    selection_loader,
                    scale=scale,
                    config=paired_config,
                    device=device,
                ),
            }
        )
    return {
        "fixed_epoch": int(common["epochs"]),
        "optimizer_steps": int(common["epochs"]) * len(train_loader),
        "critical_sampling": {
            "target_fraction": float(paired_config["critical_batch_fraction"]),
            "replacement_across_batches": bool(
                paired_config["sampling_replacement_across_batches"]
            ),
            "steps_per_epoch": len(train_loader),
        },
        "successor_loss_mix": {
            "real": float(paired_config.get("real_pred_mix", 0.5)),
            "predicted": 1 - float(paired_config.get("real_pred_mix", 0.5)),
        },
        "trace": trace,
    }


def _checkpoint(
    *,
    arm_id: str,
    seed: int,
    predictor: ActionPredictor,
    predictor_sha256: str,
    modules: Mapping[str, nn.Module],
    model_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    protocol_id: str,
    config_sha256: str,
    encoder_identity: Mapping[str, Any],
    scale: float,
) -> dict[str, Any]:
    identity_modules = {"predictor": predictor, **modules}
    return {
        "checkpoint_schema": "switchdoor-action-jepa-v3-1-v1",
        "protocol_id": protocol_id,
        "arm_id": arm_id,
        "seed": seed,
        "predictor_seed": seed,
        "scientific_config_sha256": config_sha256,
        "encoder_identity": dict(encoder_identity),
        "predictor_identity_sha256": predictor_sha256,
        "model_config": dict(model_config),
        "training_config": dict(training_config),
        "model_identity": architecture_identity(
            model_config, arm_id=arm_id, modules=identity_modules
        ),
        "residual_scale": scale,
        "predictor": predictor.state_dict(),
        **{name: module.state_dict() for name, module in modules.items()},
    }


def train_all(
    *,
    device: str,
    output_dir: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root, splits=("train", "selection"))
    receipt = require_latent_receipt(("train", "selection"), base=root)
    encoder_identity = encoder_identity_from_receipt(receipt)
    config_sha256 = _scientific_config_sha256(config)
    model_config = config["model"]
    training = config["training"]
    common = training["value_common"]
    paired_config = dict(training["paired"])
    paired_config.setdefault("real_pred_mix", common["real_pred_mix"])
    if tuple(training["arms"]) != ARM_IDS:
        raise ContractError("all four registered arms must train in fixed order")

    predictor_train = PredictorTransitionDataset("train", base=root)
    predictor_selection = PredictorTransitionDataset("selection", base=root)
    paired_train = PairedHistoryDataset("train", base=root)
    paired_selection = PairedHistoryDataset("selection", base=root)
    legacy_train = LegacyHistoryBellmanDataset("train", base=root)
    legacy_selection = LegacyHistoryBellmanDataset("selection", base=root)
    scale = residual_scale(predictor_train)
    torch_device = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": config_sha256,
        "encoder_identity": encoder_identity,
        "residual_scale": scale,
        "dataset_rows": {
            "predictor_train": len(predictor_train),
            "predictor_selection": len(predictor_selection),
            "paired_train": len(paired_train),
            "paired_selection": len(paired_selection),
            "legacy_train": len(legacy_train),
            "legacy_selection": len(legacy_selection),
        },
        "checkpoint_selection": "fixed final epoch or round; no seed selection",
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
            config=training["predictor"],
            device=torch_device,
            seed=seed,
        )
        for parameter in predictor.parameters():
            parameter.requires_grad_(False)
        predictor.eval()
        predictor_sha256 = _state_dict_sha256(predictor.state_dict())

        _seed_everything(seed + 1)
        initial_event = EventEncoder(model_config).to(torch_device)
        initial_history = HistoryEncoder(model_config).to(torch_device)
        initial_value = HistoryValue(model_config).to(torch_device)
        a0_modules: dict[str, nn.Module] = {
            "event_encoder": initial_event,
            "history_encoder": initial_history,
            "history_value": initial_value,
        }
        a1_modules: dict[str, nn.Module] = {
            name: copy.deepcopy(module) for name, module in a0_modules.items()
        }
        history_parameters = sum(parameter_count(module) for module in a1_modules.values())

        _seed_everything(seed + 2)
        a2_modules: dict[str, nn.Module] = {
            "evidence_encoder": EvidenceMemoryEncoder(model_config).to(torch_device),
            "evidence_value": EvidenceValue(model_config).to(torch_device),
        }
        _seed_everything(seed + 3)
        b_modules: dict[str, nn.Module] = {
            "no_history_value": NoHistoryValue(model_config).to(torch_device)
        }
        no_history_parameters = sum(parameter_count(module) for module in b_modules.values())
        ratio = no_history_parameters / history_parameters
        ratio_bounds = model_config["no_history_parameter_ratio_to_a1"]
        if (
            not isinstance(ratio_bounds, list)
            or len(ratio_bounds) != 2
            or not float(ratio_bounds[0]) <= ratio <= float(ratio_bounds[1])
        ):
            raise ContractError(
                f"NoHistory trainable parameter ratio {ratio:.4f} lies outside {ratio_bounds}"
            )

        arm_modules = {
            "a0_legacy_joint_fqi": a0_modules,
            "a1_paired_gru": a1_modules,
            "a2_paired_evidence_memory": a2_modules,
            "b_no_history": b_modules,
        }
        seed_report: dict[str, Any] = {
            "predictor": predictor_report,
            "predictor_identity_sha256": predictor_sha256,
            "parameter_matching": {
                "a1_trainable": history_parameters,
                "b_trainable": no_history_parameters,
                "b_over_a1_ratio": ratio,
            },
            "arms": {},
        }
        for arm_id in ARM_IDS:
            modules = arm_modules[arm_id]
            if arm_id == "a0_legacy_joint_fqi":
                report = _fit_legacy_fqi(
                    predictor,
                    modules["event_encoder"],
                    modules["history_encoder"],
                    modules["history_value"],
                    legacy_train,
                    legacy_selection,
                    scale=scale,
                    common=common,
                    config=training["arm_definitions"]["a0_legacy_joint_fqi"],
                    device=torch_device,
                    seed=seed + 10,
                )
            else:
                report = _fit_paired_arm(
                    arm_id,
                    predictor,
                    modules,
                    paired_train,
                    paired_selection,
                    scale=scale,
                    common=common,
                    paired_config=paired_config,
                    device=torch_device,
                    seed=seed + 10,
                )
            checkpoint = _checkpoint(
                arm_id=arm_id,
                seed=seed,
                predictor=predictor,
                predictor_sha256=predictor_sha256,
                modules=modules,
                model_config=model_config,
                training_config=training,
                protocol_id=config["protocol_id"],
                config_sha256=config_sha256,
                encoder_identity=encoder_identity,
                scale=scale,
            )
            destination = output / arm_id / f"seed_{seed}.pt"
            destination.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, destination)
            seed_report["arms"][arm_id] = {
                "checkpoint": str(destination.resolve()),
                "trainable_parameters": sum(parameter_count(module) for module in modules.values()),
                "training": report,
            }
        summary["seeds"][str(seed)] = seed_report
    write_json(output / "training_report.json", summary)
    return summary
