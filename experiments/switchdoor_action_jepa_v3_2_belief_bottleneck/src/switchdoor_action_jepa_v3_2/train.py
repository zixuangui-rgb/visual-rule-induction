from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ContractError, experiment_root, load_config, write_json
from .data import (
    BeliefDataset,
    DualTargetValueDataset,
    collate_belief_batch,
    collate_value_batch,
    verify_data,
)
from .encoder import (
    encoder_identity_from_receipt,
    external_predictor_grid,
    inherited_encoder_feature_identity,
    require_latent_receipt,
)
from .models import (
    ACTION_COUNT,
    LATENT_DIM,
    LATENT_TOKENS,
    TARGET_COUNT,
    ActionPredictor,
    BeliefHead,
    DualTargetValue,
    architecture_identity,
    candidate_successors,
    dual_target_action_values,
    parameter_count,
)

PREDICTOR_CONFIG_KEYS = (
    "hidden_dim",
    "action_embedding_dim",
    "transformer_layers",
    "attention_heads",
    "feedforward_dim",
    "dropout",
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


def _scientific_config_sha256(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ContractError("model state_dict contains a non-tensor value")
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def _optimizer(module: nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        module.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )


def _validate_external_encoder_feature_grid(
    predictor_grid: Mapping[int, Mapping[str, Any]],
    current_encoder_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind inherited predictors to the current latent feature contract before training."""

    if not predictor_grid:
        raise ContractError("external predictor grid is empty")
    current = inherited_encoder_feature_identity(current_encoder_identity)
    for seed, registered_predictor in predictor_grid.items():
        source_encoder = registered_predictor.get("encoder_identity")
        if (
            not isinstance(source_encoder, Mapping)
            or inherited_encoder_feature_identity(source_encoder) != current
        ):
            raise ContractError(
                f"external predictor seed {seed} used a different encoder feature contract"
            )
    return current


def _load_external_predictor(
    checkpoint_root: Path,
    *,
    seed: int,
    model_config: Mapping[str, Any],
    external_config: Mapping[str, Any],
    device: torch.device,
) -> tuple[ActionPredictor, float, dict[str, Any]]:
    """Load one canonical V3.1 predictor and bind only scientific identity fields."""

    if external_config.get("frozen") is not True:
        raise ContractError("the external V3.1 predictor must be registered as frozen")
    if external_config.get("retrain_in_v3_2") is not False:
        raise ContractError("V3.2 must not retrain the inherited predictor")
    if external_config.get("seed_mapping") != "identity":
        raise ContractError("V3.2 requires identity seed mapping to V3.1 predictors")
    relative = str(external_config["checkpoint_relative_template"]).format(seed=seed)
    root = checkpoint_root.resolve()
    source = (root / relative).resolve()
    try:
        source.relative_to(root)
    except ValueError as error:
        raise ContractError("external predictor template escapes its checkpoint root") from error
    if not source.is_file():
        raise ContractError(f"missing external V3.1 predictor checkpoint: {source}")

    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ContractError("external predictor checkpoint must contain a mapping")
    expected = {
        "protocol_id": external_config["source_protocol_id"],
        "arm_id": external_config["source_arm_id"],
        "seed": seed,
        "scientific_config_sha256": external_config["source_scientific_config_sha256"],
    }
    for field, wanted in expected.items():
        if checkpoint.get(field) != wanted:
            raise ContractError(f"external predictor {field} differs for seed {seed}")

    source_model_config = checkpoint.get("model_config")
    if not isinstance(source_model_config, Mapping):
        raise ContractError("external predictor lacks model_config")
    for key in PREDICTOR_CONFIG_KEYS:
        if source_model_config.get(key) != model_config.get(key):
            raise ContractError(f"V3.2 model.{key} differs from the V3.1 predictor")

    state = checkpoint.get("predictor")
    if not isinstance(state, Mapping) or not state:
        raise ContractError("external checkpoint lacks predictor state")
    state_sha256 = _state_dict_sha256(state)
    if checkpoint.get("predictor_identity_sha256") != state_sha256:
        raise ContractError("external predictor state hash differs from its V3.1 receipt")
    scale = float(checkpoint.get("residual_scale", float("nan")))
    if not math.isfinite(scale) or scale <= 0:
        raise ContractError("external predictor residual_scale must be finite and positive")

    predictor = ActionPredictor(source_model_config).to(device)
    predictor.load_state_dict(state, strict=True)
    predictor.eval().requires_grad_(False)
    if any(parameter.requires_grad for parameter in predictor.parameters()):
        raise ContractError("external predictor was not completely frozen")
    identity = {
        "source_checkpoint": str(source),
        "path_sha256": _file_sha256(source),
        "identity_sha256": state_sha256,
        "source_config_sha256": str(checkpoint["scientific_config_sha256"]),
        "source_protocol_id": str(checkpoint["protocol_id"]),
        "source_arm_id": str(checkpoint["arm_id"]),
        "seed": seed,
    }
    return predictor, scale, identity


def _scalar_bool(value: Any, *, name: str) -> bool:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ContractError(f"{name} must be scalar")
        return bool(value.item())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    raise ContractError(f"{name} must be boolean")


def _dataset_strata(dataset: Any, *, key: str) -> list[bool]:
    """Read sampler strata without loading latents when the dataset exposes them."""

    supplied = getattr(dataset, "stratum_flags", None)
    if callable(supplied):
        supplied = supplied()
    if supplied is not None:
        flags = [_scalar_bool(value, name=f"{key} stratum") for value in supplied]
    else:
        rows = getattr(dataset, "rows", None)
        flags = []
        if isinstance(rows, Sequence) and len(rows) == len(dataset):
            for row in rows:
                if not isinstance(row, Mapping):
                    flags = []
                    break
                if key == "target_index":
                    raw = row.get("target_index", row.get("target_color", row.get("target")))
                    if raw in (1, "blue"):
                        flags.append(True)
                    elif raw in (0, "green"):
                        flags.append(False)
                    else:
                        flags = []
                        break
                elif key in row:
                    flags.append(_scalar_bool(row[key], name=key))
                else:
                    flags = []
                    break
        if not flags:
            for index in range(len(dataset)):
                item = dataset[index]
                if key == "target_index":
                    raw = item[key]
                    if isinstance(raw, torch.Tensor):
                        raw = int(raw.item())
                    if raw not in (0, 1):
                        raise ContractError("target_index must be 0 or 1")
                    flags.append(bool(raw))
                else:
                    flags.append(_scalar_bool(item[key], name=key))
    if len(flags) != len(dataset):
        raise ContractError(f"{key} strata do not cover the complete dataset")
    if not any(flags) or all(flags):
        raise ContractError(f"{key} sampler requires both strata")
    return flags


class _BalancedBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Deterministic full batches, balanced within batch and reset across batches."""

    def __init__(
        self,
        flags: list[bool],
        *,
        batch_size: int,
        true_fraction: float,
        seed: int,
        true_name: str,
        false_name: str,
    ) -> None:
        if batch_size <= 1:
            raise ContractError("balanced batches need batch_size greater than one")
        if not 0 < true_fraction < 1:
            raise ContractError("balanced stratum fraction must lie in (0,1)")
        true_per_batch = round(batch_size * true_fraction)
        if not math.isclose(
            true_per_batch / batch_size,
            true_fraction,
            abs_tol=1e-12,
        ):
            raise ContractError("batch_size cannot express the registered stratum fraction")
        false_per_batch = batch_size - true_per_batch
        self.true_indices = [index for index, flag in enumerate(flags) if flag]
        self.false_indices = [index for index, flag in enumerate(flags) if not flag]
        if len(self.true_indices) < true_per_batch or len(self.false_indices) < false_per_batch:
            raise ContractError(
                "a stratum is too small for within-batch sampling without replacement"
            )
        self.batch_size = batch_size
        self.true_per_batch = true_per_batch
        self.seed = seed
        self.true_name = true_name
        self.false_name = false_name
        self.iteration = 0
        self.last_epoch_summary: dict[str, Any] | None = None

    def __len__(self) -> int:
        return math.ceil((len(self.true_indices) + len(self.false_indices)) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.iteration)
        self.iteration += 1
        true_draws: list[int] = []
        false_draws: list[int] = []
        false_per_batch = self.batch_size - self.true_per_batch
        for _ in range(len(self)):
            selected_true = rng.sample(self.true_indices, self.true_per_batch)
            selected_false = rng.sample(self.false_indices, false_per_batch)
            true_draws.extend(selected_true)
            false_draws.extend(selected_false)
            batch = selected_true + selected_false
            rng.shuffle(batch)
            yield batch
        true_unique = len(set(true_draws))
        false_unique = len(set(false_draws))
        total_draws = len(true_draws) + len(false_draws)
        self.last_epoch_summary = {
            "sampling_replacement_across_batches": True,
            "sampling_without_replacement_within_batch": True,
            "steps": len(self),
            "total_draws": total_draws,
            f"{self.true_name}_draws": len(true_draws),
            f"{self.false_name}_draws": len(false_draws),
            f"{self.true_name}_fraction": len(true_draws) / total_draws,
            f"{self.true_name}_unique": true_unique,
            f"{self.false_name}_unique": false_unique,
            f"{self.true_name}_duplicate_draws": len(true_draws) - true_unique,
            f"{self.false_name}_duplicate_draws": len(false_draws) - false_unique,
            f"{self.true_name}_coverage": true_unique / len(self.true_indices),
            f"{self.false_name}_coverage": false_unique / len(self.false_indices),
        }


def _balanced_loader(
    dataset: Any,
    *,
    collate_fn: Any,
    flags: list[bool],
    batch_size: int,
    true_fraction: float,
    seed: int,
    true_name: str,
    false_name: str,
) -> torch.utils.data.DataLoader:
    sampler = _BalancedBatchSampler(
        flags,
        batch_size=batch_size,
        true_fraction=true_fraction,
        seed=seed,
        true_name=true_name,
        false_name=false_name,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
    )


def _belief_batch(
    belief_head: BeliefHead,
    batch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    evidence = batch["win_successor_latent"]
    target = batch["target_index"]
    if evidence.ndim != 3 or tuple(evidence.shape[1:]) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError("belief evidence must have shape [B,49,768]")
    if tuple(target.shape) != (evidence.shape[0],):
        raise ContractError("belief target_index must have shape [B]")
    if torch.is_floating_point(target) or target.dtype == torch.bool:
        raise ContractError("belief target_index must be integer")
    if bool(((target < 0) | (target >= TARGET_COUNT)).any()):
        raise ContractError("belief target_index lies outside [0,2)")
    logits = belief_head(evidence)
    losses = F.cross_entropy(logits, target.long(), reduction="none")
    return logits, target.long(), losses


def _belief_metrics(
    belief_head: BeliefHead,
    loader: torch.utils.data.DataLoader,
    *,
    device: torch.device,
) -> dict[str, Any]:
    belief_head.eval()
    losses: list[float] = []
    correct = 0
    count = 0
    confusion = np.zeros((TARGET_COUNT, TARGET_COUNT), dtype=np.int64)
    correct_probabilities: list[float] = []
    with torch.inference_mode():
        for raw_batch in loader:
            logits, target, row_losses = _belief_batch(
                belief_head,
                _to_device(raw_batch, device),
            )
            probability = logits.softmax(dim=-1)
            prediction = logits.argmax(dim=-1)
            losses.extend(row_losses.cpu().tolist())
            correct += int((prediction == target).sum())
            count += int(target.numel())
            correct_probabilities.extend(
                probability.gather(1, target[:, None]).squeeze(1).cpu().tolist()
            )
            for truth, predicted in zip(target.cpu().tolist(), prediction.cpu().tolist()):
                confusion[int(truth), int(predicted)] += 1
    if count == 0:
        raise ContractError("belief metrics received an empty loader")
    return {
        "rows": count,
        "cross_entropy": float(np.mean(losses)),
        "accuracy": correct / count,
        "correct_class_probability": float(np.mean(correct_probabilities)),
        "confusion_matrix": confusion.tolist(),
    }


def _fit_belief(
    belief_head: BeliefHead,
    train_data: BeliefDataset,
    selection_data: BeliefDataset,
    *,
    config: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    train_loader = _balanced_loader(
        train_data,
        collate_fn=collate_belief_batch,
        flags=_dataset_strata(train_data, key="target_index"),
        batch_size=int(config["batch_size"]),
        true_fraction=float(config["class_batch_fraction"]),
        seed=seed,
        true_name="blue",
        false_name="green",
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        collate_fn=collate_belief_batch,
    )
    optimizer = _optimizer(belief_head, config)
    trace: list[dict[str, Any]] = []
    for epoch in range(1, int(config["epochs"]) + 1):
        belief_head.train()
        train_losses: list[float] = []
        train_correct = 0
        train_rows = 0
        for raw_batch in train_loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits, target, row_losses = _belief_batch(belief_head, batch)
            loss = row_losses.mean()
            if not bool(torch.isfinite(loss)):
                raise ContractError("BeliefHead produced a non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(belief_head.parameters(), float(config["gradient_clip"]))
            optimizer.step()
            train_losses.extend(row_losses.detach().cpu().tolist())
            train_correct += int((logits.detach().argmax(dim=-1) == target).sum())
            train_rows += int(target.numel())
        sampler = train_loader.batch_sampler
        if not isinstance(sampler, _BalancedBatchSampler) or sampler.last_epoch_summary is None:
            raise ContractError("belief sampler did not emit an epoch receipt")
        trace.append(
            {
                "epoch": epoch,
                "train": {
                    "rows_drawn": train_rows,
                    "cross_entropy": float(np.mean(train_losses)),
                    "accuracy": train_correct / train_rows,
                },
                "sampling": dict(sampler.last_epoch_summary),
                "selection": _belief_metrics(
                    belief_head,
                    selection_loader,
                    device=device,
                ),
            }
        )
    return {
        "fixed_epoch": int(config["epochs"]),
        "checkpoint_selection": "fixed_final_epoch",
        "optimizer_steps": int(config["epochs"]) * len(train_loader),
        "objective": "balanced_cross_entropy",
        "trace": trace,
    }


def _strict_directional_terms(
    target_values: torch.Tensor,
    optimal_green: torch.Tensor,
    optimal_blue: torch.Tensor,
    strict: torch.Tensor,
    *,
    margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tuple(target_values.shape[1:]) != (ACTION_COUNT, TARGET_COUNT):
        raise ContractError("target values must have shape [B,5,2]")
    expected_mask = target_values.shape[:2]
    if (
        optimal_green.dtype != torch.bool
        or optimal_blue.dtype != torch.bool
        or tuple(optimal_green.shape) != expected_mask
        or tuple(optimal_blue.shape) != expected_mask
    ):
        raise ContractError("optimal masks must be bool [B,5]")
    if tuple(strict.shape) != (target_values.shape[0],):
        raise ContractError("strict_disagreement must have shape [B]")
    if bool((~optimal_green.any(dim=1)).any()) or bool((~optimal_blue.any(dim=1)).any()):
        raise ContractError("each target must have a nonempty optimal-action set")
    computed = ~(optimal_green & optimal_blue).any(dim=1)
    if not torch.equal(strict.bool(), computed):
        raise ContractError("strict_disagreement differs from the disjoint-set definition")
    if not bool(strict.any()):
        empty = target_values.new_empty((0,))
        return empty, torch.empty(0, dtype=torch.bool, device=target_values.device)

    selected = target_values[strict]
    green_mask = optimal_green[strict]
    blue_mask = optimal_blue[strict]
    negative_infinity = torch.finfo(selected.dtype).min
    green_scores = selected[:, :, 0]
    blue_scores = selected[:, :, 1]
    green_gap = (
        green_scores.masked_fill(~green_mask, negative_infinity).max(dim=1).values
        - green_scores.masked_fill(~blue_mask, negative_infinity).max(dim=1).values
    )
    blue_gap = (
        blue_scores.masked_fill(~blue_mask, negative_infinity).max(dim=1).values
        - blue_scores.masked_fill(~green_mask, negative_infinity).max(dim=1).values
    )
    losses = F.relu(float(margin) - green_gap) + F.relu(float(margin) - blue_gap)
    satisfied = (green_gap >= float(margin)) & (blue_gap >= float(margin))
    return losses, satisfied


def _value_components(
    predictor: ActionPredictor,
    dual_value: DualTargetValue,
    batch: dict[str, Any],
    *,
    residual_scale: float,
    margin: float,
) -> dict[str, torch.Tensor]:
    current = batch["current_latent"]
    actions = batch["actions"]
    real = batch["real_next_latents"]
    q_green = batch["q_green"].float()
    q_blue = batch["q_blue"].float()
    optimal_green = batch["optimal_mask_green"]
    optimal_blue = batch["optimal_mask_blue"]
    strict = batch["strict_disagreement"]
    batch_size = current.shape[0]
    if tuple(current.shape) != (batch_size, LATENT_TOKENS, LATENT_DIM):
        raise ContractError("value current_latent must have shape [B,49,768]")
    if tuple(actions.shape) != (batch_size, ACTION_COUNT):
        raise ContractError("value actions must have shape [B,5]")
    if torch.is_floating_point(actions) or actions.dtype == torch.bool:
        raise ContractError("value actions must be an integer tensor")
    expected_actions = torch.arange(ACTION_COUNT, device=actions.device)[None].expand(
        batch_size, -1
    )
    if not torch.equal(actions, expected_actions):
        raise ContractError("value actions must use the registered order [0,1,2,3,4]")
    if tuple(real.shape) != (batch_size, ACTION_COUNT, LATENT_TOKENS, LATENT_DIM):
        raise ContractError("real_next_latents must have shape [B,5,49,768]")
    if tuple(q_green.shape) != (batch_size, ACTION_COUNT) or tuple(q_blue.shape) != (
        batch_size,
        ACTION_COUNT,
    ):
        raise ContractError("graph Q targets must have shape [B,5]")
    if optimal_green.dtype != torch.bool or optimal_blue.dtype != torch.bool:
        raise ContractError("optimal action masks must be boolean")
    if strict.dtype != torch.bool:
        raise ContractError("strict_disagreement must be boolean")
    if not bool(torch.isfinite(q_green).all()) or not bool(torch.isfinite(q_blue).all()):
        raise ContractError("graph Q targets must be finite")

    with torch.no_grad():
        predicted = candidate_successors(
            predictor,
            current,
            residual_scale=residual_scale,
        ).detach()
    real_values = dual_target_action_values(dual_value, real)
    predicted_values = dual_target_action_values(dual_value, predicted)
    targets = torch.stack((q_green, q_blue), dim=-1)
    mse_real = (real_values - targets).square().mean(dim=(1, 2))
    mse_predicted = (predicted_values - targets).square().mean(dim=(1, 2))
    rank_real, satisfied_real = _strict_directional_terms(
        real_values,
        optimal_green,
        optimal_blue,
        strict,
        margin=margin,
    )
    rank_predicted, satisfied_predicted = _strict_directional_terms(
        predicted_values,
        optimal_green,
        optimal_blue,
        strict,
        margin=margin,
    )
    top1_agreement = (
        (real_values.argmax(dim=1) == predicted_values.argmax(dim=1)).float().mean(dim=1)
    )
    return {
        "mse_real": mse_real,
        "mse_predicted": mse_predicted,
        "rank_real_strict": rank_real,
        "rank_predicted_strict": rank_predicted,
        "satisfied_real_strict": satisfied_real,
        "satisfied_predicted_strict": satisfied_predicted,
        "real_predicted_top1_agreement": top1_agreement,
        "strict": strict,
    }


def _value_objective(
    components: Mapping[str, torch.Tensor],
    config: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    mix = float(config["real_pred_mix"])
    if not math.isclose(mix, 0.5, abs_tol=1e-12):
        raise ContractError("DualTargetValue requires the registered 1:1 real/predicted mix")
    regression = (
        mix * components["mse_real"].mean() + (1.0 - mix) * components["mse_predicted"].mean()
    )
    real_rank = components["rank_real_strict"]
    predicted_rank = components["rank_predicted_strict"]
    if real_rank.numel() == 0:
        ranking = regression * 0
    else:
        ranking = mix * real_rank.mean() + (1.0 - mix) * predicted_rank.mean()
    total = (
        float(config["regression_weight"]) * regression + float(config["ranking_weight"]) * ranking
    )
    return {"total": total, "regression": regression, "ranking": ranking}


def _summarize_value_components(
    collected: Mapping[str, list[float]],
    *,
    config: Mapping[str, Any],
) -> dict[str, float | int]:
    if not collected["mse_real"]:
        raise ContractError("value metrics received no rows")
    strict_rows = len(collected["rank_real_strict"])
    mix = float(config["real_pred_mix"])
    mse_real = float(np.mean(collected["mse_real"]))
    mse_predicted = float(np.mean(collected["mse_predicted"]))
    ranking_real = float(np.mean(collected["rank_real_strict"])) if strict_rows else 0.0
    ranking_predicted = float(np.mean(collected["rank_predicted_strict"])) if strict_rows else 0.0
    regression = mix * mse_real + (1.0 - mix) * mse_predicted
    ranking = mix * ranking_real + (1.0 - mix) * ranking_predicted
    objective = (
        float(config["regression_weight"]) * regression + float(config["ranking_weight"]) * ranking
    )
    return {
        "rows": len(collected["mse_real"]),
        "strict_rows": strict_rows,
        "objective": objective,
        "regression_objective": regression,
        "ranking_objective": ranking,
        "graph_q_mse_real": mse_real,
        "graph_q_mse_predicted": mse_predicted,
        "directional_ranking_real": ranking_real,
        "directional_ranking_predicted": ranking_predicted,
        "directional_margin_satisfaction_real": (
            float(np.mean(collected["satisfied_real_strict"])) if strict_rows else 0.0
        ),
        "directional_margin_satisfaction_predicted": (
            float(np.mean(collected["satisfied_predicted_strict"])) if strict_rows else 0.0
        ),
        "real_predicted_top1_agreement": float(np.mean(collected["real_predicted_top1_agreement"])),
    }


def _collect_value_components(
    collected: dict[str, list[float]],
    components: Mapping[str, torch.Tensor],
) -> None:
    for key in (
        "mse_real",
        "mse_predicted",
        "rank_real_strict",
        "rank_predicted_strict",
        "real_predicted_top1_agreement",
    ):
        collected.setdefault(key, []).extend(components[key].detach().cpu().tolist())
    for key in ("satisfied_real_strict", "satisfied_predicted_strict"):
        collected.setdefault(key, []).extend(components[key].detach().float().cpu().tolist())


def _value_metrics(
    predictor: ActionPredictor,
    dual_value: DualTargetValue,
    loader: torch.utils.data.DataLoader,
    *,
    residual_scale: float,
    config: Mapping[str, Any],
    device: torch.device,
) -> dict[str, float | int]:
    predictor.eval()
    dual_value.eval()
    collected: dict[str, list[float]] = {}
    with torch.inference_mode():
        for raw_batch in loader:
            components = _value_components(
                predictor,
                dual_value,
                _to_device(raw_batch, device),
                residual_scale=residual_scale,
                margin=float(config["margin"]),
            )
            objective = _value_objective(components, config)
            _collect_value_components(collected, components)
            if not bool(torch.isfinite(objective["total"])):
                raise ContractError("DualTargetValue metrics produced a non-finite loss")
    return _summarize_value_components(collected, config=config)


def _fit_value(
    predictor: ActionPredictor,
    dual_value: DualTargetValue,
    train_data: DualTargetValueDataset,
    selection_data: DualTargetValueDataset,
    *,
    residual_scale: float,
    config: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    train_loader = _balanced_loader(
        train_data,
        collate_fn=collate_value_batch,
        flags=_dataset_strata(train_data, key="strict_disagreement"),
        batch_size=int(config["batch_size"]),
        true_fraction=float(config["strict_disagreement_batch_fraction"]),
        seed=seed,
        true_name="strict",
        false_name="remaining",
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        collate_fn=collate_value_batch,
    )
    optimizer = _optimizer(dual_value, config)
    trace: list[dict[str, Any]] = []
    for epoch in range(1, int(config["epochs"]) + 1):
        predictor.eval()
        dual_value.train()
        collected: dict[str, list[float]] = {}
        objective_totals: list[float] = []
        regression_totals: list[float] = []
        ranking_totals: list[float] = []
        for raw_batch in train_loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            components = _value_components(
                predictor,
                dual_value,
                batch,
                residual_scale=residual_scale,
                margin=float(config["margin"]),
            )
            objective = _value_objective(components, config)
            loss = objective["total"]
            if not bool(torch.isfinite(loss)):
                raise ContractError("DualTargetValue produced a non-finite loss")
            loss.backward()
            if any(parameter.grad is not None for parameter in predictor.parameters()):
                raise ContractError("value loss reached the frozen external predictor")
            nn.utils.clip_grad_norm_(dual_value.parameters(), float(config["gradient_clip"]))
            optimizer.step()
            _collect_value_components(collected, components)
            objective_totals.append(float(objective["total"].detach()))
            regression_totals.append(float(objective["regression"].detach()))
            ranking_totals.append(float(objective["ranking"].detach()))
        sampler = train_loader.batch_sampler
        if not isinstance(sampler, _BalancedBatchSampler) or sampler.last_epoch_summary is None:
            raise ContractError("value sampler did not emit an epoch receipt")
        train_summary = _summarize_value_components(
            collected,
            config=config,
        )
        # Full balanced batches make these optimizer-step means exact for the registered
        # optimization distribution; retain them separately from row-level summaries.
        train_summary["mean_step_objective"] = float(np.mean(objective_totals))
        train_summary["mean_step_regression"] = float(np.mean(regression_totals))
        train_summary["mean_step_ranking"] = float(np.mean(ranking_totals))
        trace.append(
            {
                "epoch": epoch,
                "train": train_summary,
                "sampling": dict(sampler.last_epoch_summary),
                "selection": _value_metrics(
                    predictor,
                    dual_value,
                    selection_loader,
                    residual_scale=residual_scale,
                    config=config,
                    device=device,
                ),
            }
        )
    return {
        "fixed_epoch": int(config["epochs"]),
        "checkpoint_selection": "fixed_final_epoch",
        "optimizer_steps": int(config["epochs"]) * len(train_loader),
        "successor_loss_mix": {"real": 0.5, "predicted": 0.5},
        "ranking_rows": "strict_disagreement_only",
        "trace": trace,
    }


def _checkpoint(
    *,
    config: Mapping[str, Any],
    config_sha256: str,
    encoder_identity: Mapping[str, Any],
    seed: int,
    predictor: ActionPredictor,
    belief_head: BeliefHead,
    dual_value: DualTargetValue,
    residual_scale: float,
    external_identity: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "checkpoint_schema": "switchdoor-action-jepa-v3-2-v1",
        "protocol_id": config["protocol_id"],
        "seed": seed,
        "scientific_config_sha256": config_sha256,
        "encoder_identity": dict(encoder_identity),
        "model_config": dict(config["model"]),
        "training_config": dict(config["training"]),
        "model_identity": architecture_identity(
            config["model"],
            belief_head=belief_head,
            dual_value=dual_value,
            predictor=predictor,
        ),
        "checkpoint_selection": "fixed_final_registered_epochs",
        "external_predictor_path_sha256": external_identity["path_sha256"],
        "external_predictor_identity_sha256": external_identity["identity_sha256"],
        "external_predictor_source_config_sha256": external_identity["source_config_sha256"],
        "external_predictor_encoder_feature_identity": external_identity[
            "encoder_feature_identity"
        ],
        "residual_scale": residual_scale,
        "predictor": _cpu_state_dict(predictor),
        "belief_head": _cpu_state_dict(belief_head),
        "dual_value": _cpu_state_dict(dual_value),
    }


def train_all(
    *,
    device: str,
    output_dir: str | Path,
    predictor_checkpoint_dir: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    """Train only the independent belief and value heads for all five fixed seeds."""

    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root, splits=("train", "selection"))
    receipt = require_latent_receipt(("train", "selection"), base=root)
    encoder_identity = encoder_identity_from_receipt(receipt)
    config_sha256 = _scientific_config_sha256(config)
    model_config = config["model"]
    training = config["training"]
    external_config = training["external_predictor"]
    predictor_grid = external_predictor_grid(predictor_checkpoint_dir, config)
    current_encoder_features = _validate_external_encoder_feature_grid(
        predictor_grid,
        encoder_identity,
    )
    torch_device = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    belief_train = BeliefDataset("train", base=root)
    belief_selection = BeliefDataset("selection", base=root)
    value_train = DualTargetValueDataset("train", base=root)
    value_selection = DualTargetValueDataset("selection", base=root)
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": config_sha256,
        "encoder_identity": encoder_identity,
        "dataset_rows": {
            "belief_train": len(belief_train),
            "belief_selection": len(belief_selection),
            "value_train": len(value_train),
            "value_selection": len(value_selection),
        },
        "trained_modules": ["belief_head", "dual_value"],
        "external_predictor": "loaded per seed from V3.1, frozen, never optimized",
        "external_predictor_encoder_feature_identity": current_encoder_features,
        "module_isolation": "separate optimizers; no belief/value/predictor gradient path",
        "checkpoint_selection": "fixed final registered epoch; selection diagnostic only",
        "seeds": {},
    }
    for raw_seed in training["seeds"]:
        seed = int(raw_seed)
        predictor, residual_scale, external_identity = _load_external_predictor(
            Path(predictor_checkpoint_dir),
            seed=seed,
            model_config=model_config,
            external_config=external_config,
            device=torch_device,
        )
        registered_predictor = predictor_grid.get(seed)
        if registered_predictor is None or (
            external_identity["path_sha256"] != registered_predictor["file_sha256"]
            or external_identity["identity_sha256"]
            != registered_predictor["predictor_identity_sha256"]
            or not math.isclose(
                residual_scale,
                float(registered_predictor["residual_scale"]),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ContractError("loaded predictor differs from the validated five-seed grid")
        external_identity["encoder_feature_identity"] = current_encoder_features

        _seed_everything(seed + 1)
        belief_head = BeliefHead(model_config).to(torch_device)
        _seed_everything(seed + 2)
        dual_value = DualTargetValue(model_config).to(torch_device)
        belief_parameters = {id(parameter) for parameter in belief_head.parameters()}
        value_parameters = {id(parameter) for parameter in dual_value.parameters()}
        predictor_parameters = {id(parameter) for parameter in predictor.parameters()}
        if belief_parameters & value_parameters:
            raise ContractError("BeliefHead and DualTargetValue share parameters")
        if (belief_parameters | value_parameters) & predictor_parameters:
            raise ContractError("a trainable head shares parameters with the predictor")

        _seed_everything(seed + 11)
        belief_report = _fit_belief(
            belief_head,
            belief_train,
            belief_selection,
            config=training["belief"],
            device=torch_device,
            seed=seed + 101,
        )
        belief_head.eval().requires_grad_(False)
        _seed_everything(seed + 12)
        value_report = _fit_value(
            predictor,
            dual_value,
            value_train,
            value_selection,
            residual_scale=residual_scale,
            config=training["value"],
            device=torch_device,
            seed=seed + 102,
        )
        dual_value.eval().requires_grad_(False)

        checkpoint = _checkpoint(
            config=config,
            config_sha256=config_sha256,
            encoder_identity=encoder_identity,
            seed=seed,
            predictor=predictor,
            belief_head=belief_head,
            dual_value=dual_value,
            residual_scale=residual_scale,
            external_identity=external_identity,
        )
        destination = output / f"seed_{seed}.pt"
        torch.save(checkpoint, destination)
        summary["seeds"][str(seed)] = {
            "checkpoint": str(destination.resolve()),
            "external_predictor": dict(external_identity),
            "residual_scale": residual_scale,
            "parameter_counts": {
                "belief_head": parameter_count(belief_head),
                "dual_value": parameter_count(dual_value),
                "external_frozen_predictor": parameter_count(predictor),
            },
            "belief_training": belief_report,
            "value_training": value_report,
        }
    write_json(output / "training_report.json", summary)
    return summary
