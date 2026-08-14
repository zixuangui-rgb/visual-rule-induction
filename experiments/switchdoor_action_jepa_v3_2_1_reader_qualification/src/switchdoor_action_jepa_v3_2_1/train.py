from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ContractError, experiment_root, load_config, read_jsonl, write_json
from .models import (
    POOLED_TOKENS,
    READER_IDS,
    READER_TOKEN_COUNTS,
    TARGET_COUNT,
    ActionPredictor,
    BeliefHead,
    DualTargetValue,
    build_reader,
    parameter_count,
    reader_architecture_identity,
    reader_token_key,
)

V32_CHECKPOINT_SCHEMA = "switchdoor-action-jepa-v3-2-v1"
V321_CHECKPOINT_SCHEMA = "switchdoor-action-jepa-v3-2-1-v1"
V32_PROTOCOL_ID = "switchdoor-action-jepa-v3-2-explicit-belief"
V32_SCIENTIFIC_CONFIG_SHA256 = "0589cb63aea074710644d20048c79d64f88b03df3309aa30f0fdb559893fbb9e"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _reader_to_device(
    batch: Mapping[str, Any],
    reader_id: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Move only the selected grid; the other cached grid is not a model input."""

    token_key = reader_token_key(reader_id)
    tokens = batch.get(token_key)
    target = batch.get("target_index")
    if not isinstance(tokens, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise ContractError("reader batch lacks tokens or target_index")
    return {token_key: tokens.to(device), "target_index": target.to(device)}


def _scientific_config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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
        if (torch.is_floating_point(tensor) or torch.is_complex(tensor)) and not bool(
            torch.isfinite(tensor).all()
        ):
            raise ContractError("model state_dict contains a non-finite tensor")
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def _parameter_snapshot(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in module.named_parameters()}


def _parameter_delta(
    module: nn.Module,
    initial: Mapping[str, torch.Tensor],
) -> dict[str, float]:
    squared_delta = 0.0
    squared_initial = 0.0
    max_absolute_delta = 0.0
    seen: set[str] = set()
    for name, value in module.named_parameters():
        if name not in initial:
            raise ContractError("reader parameter set changed during training")
        before = initial[name].to(dtype=torch.float64)
        after = value.detach().cpu().to(dtype=torch.float64)
        difference = after - before
        squared_delta += float(difference.square().sum())
        squared_initial += float(before.square().sum())
        if difference.numel():
            max_absolute_delta = max(max_absolute_delta, float(difference.abs().max()))
        seen.add(name)
    if seen != set(initial):
        raise ContractError("reader parameter set changed during training")
    delta_l2 = math.sqrt(squared_delta)
    initial_l2 = math.sqrt(squared_initial)
    return {
        "delta_l2": delta_l2,
        "initial_l2": initial_l2,
        "relative_delta_l2": delta_l2 / max(initial_l2, 1e-12),
        "max_absolute_delta": max_absolute_delta,
    }


def _external_v32_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    training = config.get("training")
    if not isinstance(training, Mapping):
        raise ContractError("training config is missing")
    binding = training.get("external_v3_2")
    if not isinstance(binding, Mapping):
        raise ContractError("training.external_v3_2 binding is missing")
    return binding


def _external_v32_path(
    checkpoint_root: str | Path,
    *,
    seed: int,
    config: Mapping[str, Any],
) -> Path:
    binding = _external_v32_config(config)
    if binding.get("seed_mapping") != "identity":
        raise ContractError("V3.2.1 requires identity mapping to V3.2 checkpoints")
    template = str(binding.get("checkpoint_relative_template", "seed_{seed}.pt"))
    try:
        relative = template.format(seed=int(seed))
    except (KeyError, ValueError) as error:
        raise ContractError("external V3.2 checkpoint template must contain {seed}") from error
    root = Path(checkpoint_root).resolve()
    source = (root / relative).resolve()
    try:
        source.relative_to(root)
    except ValueError as error:
        raise ContractError("external V3.2 checkpoint template escapes its root") from error
    if not source.is_file():
        raise ContractError(f"missing external V3.2 checkpoint: {source}")
    return source


def _encoder_feature_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    feature = identity.get("feature_contract")
    if not isinstance(feature, Mapping):
        raise ContractError("external V3.2 encoder identity lacks feature_contract")
    required = (
        "model_id",
        "architecture",
        "source_commit",
        "checkpoint_key",
        "checkpoint_sha256",
        "model_input_size",
        "native_patch_grid",
        "pool_grid",
        "output_shape",
        "frozen",
        "cache_dtype",
    )
    if any(key not in feature for key in required):
        raise ContractError("external V3.2 encoder feature contract is incomplete")
    return {"feature_contract": {key: feature[key] for key in required}}


def _validate_source_encoder_against_current(
    identity: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    feature = identity.get("feature_contract")
    current = config.get("encoder")
    if not isinstance(feature, Mapping) or not isinstance(current, Mapping):
        raise ContractError("encoder feature contract is missing")
    comparisons = {
        "model_id": current.get("model_id"),
        "architecture": current.get("architecture"),
        "source_commit": current.get("source_commit"),
        "checkpoint_key": current.get("checkpoint_key"),
        "checkpoint_sha256": current.get("checkpoint_sha256"),
        "model_input_size": current.get("model_input_size"),
        "native_patch_grid": current.get("native_patch_grid"),
        "pool_grid": current.get("pooled_patch_grid"),
        "output_shape": current.get("pooled_output_shape"),
        "frozen": True,
        "cache_dtype": current.get("cache_dtype"),
    }
    if any(feature.get(key) != expected for key, expected in comparisons.items()):
        raise ContractError("external V3.2 encoder differs from the current dual-grid encoder")


def _load_external_v32(
    checkpoint_root: str | Path,
    *,
    seed: int,
    config: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Load one complete source checkpoint, then freeze every inherited module."""

    binding = _external_v32_config(config)
    if binding.get("all_loaded_components_frozen") is not True:
        raise ContractError("all inherited V3.2 components must be frozen")
    source = _external_v32_path(checkpoint_root, seed=seed, config=config)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ContractError("external V3.2 checkpoint must contain a mapping")
    expected = {
        "checkpoint_schema": str(binding.get("required_checkpoint_schema", V32_CHECKPOINT_SCHEMA)),
        "protocol_id": str(binding.get("source_protocol_id", V32_PROTOCOL_ID)),
        "scientific_config_sha256": str(
            binding.get("source_scientific_config_sha256", V32_SCIENTIFIC_CONFIG_SHA256)
        ),
        "seed": int(seed),
    }
    if expected != {
        "checkpoint_schema": V32_CHECKPOINT_SCHEMA,
        "protocol_id": V32_PROTOCOL_ID,
        "scientific_config_sha256": V32_SCIENTIFIC_CONFIG_SHA256,
        "seed": int(seed),
    }:
        raise ContractError("registered V3.2 source identity changed")
    for field, wanted in expected.items():
        if checkpoint.get(field) != wanted:
            raise ContractError(f"external V3.2 {field} differs for seed {seed}")

    source_model_config = checkpoint.get("model_config")
    encoder_identity = checkpoint.get("encoder_identity")
    source_training_config = checkpoint.get("training_config")
    if not isinstance(source_model_config, Mapping):
        raise ContractError("external V3.2 checkpoint lacks model_config")
    if not isinstance(encoder_identity, Mapping):
        raise ContractError("external V3.2 checkpoint lacks encoder_identity")
    if not isinstance(source_training_config, Mapping):
        raise ContractError("external V3.2 checkpoint lacks training_config")
    t7_spec = config.get("readers", {}).get("t7_repaired", {})
    if not isinstance(t7_spec, Mapping):
        raise ContractError("readers.t7_repaired is missing")
    source_to_t7 = {
        "hidden_dim": "hidden_dim",
        "transformer_layers": "transformer_layers",
        "attention_heads": "attention_heads",
        "belief_attention_heads": "attention_heads",
        "feedforward_dim": "feedforward_dim",
        "dropout": "dropout",
    }
    for source_key, t7_key in source_to_t7.items():
        if source_model_config.get(source_key) != t7_spec.get(t7_key):
            raise ContractError(f"T7 architecture differs from V3.2 model.{source_key}")
    _validate_source_encoder_against_current(encoder_identity, config)

    states = {
        "predictor": checkpoint.get("predictor"),
        "legacy_belief_head": checkpoint.get("belief_head"),
        "dual_value": checkpoint.get("dual_value"),
    }
    if any(not isinstance(state, Mapping) or not state for state in states.values()):
        raise ContractError("external V3.2 checkpoint lacks a required state")
    state_hashes = {
        name: _state_dict_sha256(state)  # type: ignore[arg-type]
        for name, state in states.items()
    }
    if checkpoint.get("external_predictor_identity_sha256") != state_hashes["predictor"]:
        raise ContractError("external predictor differs from its V3.2 identity")
    residual_scale = float(checkpoint.get("residual_scale", float("nan")))
    if not math.isfinite(residual_scale) or residual_scale <= 0:
        raise ContractError("external V3.2 residual_scale must be finite and positive")

    predictor = ActionPredictor(source_model_config).to(device)
    legacy_belief_head = BeliefHead(source_model_config).to(device)
    dual_value = DualTargetValue(source_model_config).to(device)
    predictor.load_state_dict(states["predictor"], strict=True)  # type: ignore[arg-type]
    legacy_belief_head.load_state_dict(  # type: ignore[arg-type]
        states["legacy_belief_head"], strict=True
    )
    dual_value.load_state_dict(states["dual_value"], strict=True)  # type: ignore[arg-type]
    modules = (predictor, legacy_belief_head, dual_value)
    for module in modules:
        module.eval().requires_grad_(False)
    if any(parameter.requires_grad for module in modules for parameter in module.parameters()):
        raise ContractError("an inherited V3.2 parameter remained trainable")

    identity = {
        "file_sha256": _file_sha256(source),
        "checkpoint_schema": V32_CHECKPOINT_SCHEMA,
        "protocol_id": V32_PROTOCOL_ID,
        "scientific_config_sha256": V32_SCIENTIFIC_CONFIG_SHA256,
        "seed": int(seed),
        "state_sha256": state_hashes,
        "encoder_feature_identity": _encoder_feature_identity(encoder_identity),
        "residual_scale": residual_scale,
    }
    return {
        "seed": int(seed),
        "predictor": predictor,
        "legacy_belief_head": legacy_belief_head,
        "dual_value": dual_value,
        "modules": modules,
        "source_model_config": dict(source_model_config),
        "source_training_config": dict(source_training_config),
        "encoder_identity": dict(encoder_identity),
        "residual_scale": residual_scale,
        "identity": identity,
        "source_checkpoint_record": str(source),
    }


def external_v32_grid(
    checkpoint_root: str | Path,
    config: Mapping[str, Any],
) -> dict[int, dict[str, Any]]:
    training = config.get("training")
    if not isinstance(training, Mapping) or not isinstance(training.get("seeds"), list):
        raise ContractError("training.seeds is missing")
    grid: dict[int, dict[str, Any]] = {}
    for raw_seed in training["seeds"]:
        seed = int(raw_seed)
        source = _load_external_v32(
            checkpoint_root,
            seed=seed,
            config=config,
            device=torch.device("cpu"),
        )
        grid[seed] = dict(source["identity"])
    if len(grid) != len(training["seeds"]):
        raise ContractError("external V3.2 seed grid is incomplete")
    feature_identities = {
        json.dumps(identity["encoder_feature_identity"], sort_keys=True)
        for identity in grid.values()
    }
    if len(feature_identities) != 1:
        raise ContractError("external V3.2 checkpoints use different encoder contracts")
    return grid


def external_v32_grid_identity(
    grid: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        str(seed): {
            "file_sha256": identity["file_sha256"],
            "state_sha256": identity["state_sha256"],
        }
        for seed, identity in sorted(grid.items())
    }


def _sample_metadata(dataset: Any) -> tuple[list[str], list[int]]:
    rows = getattr(dataset, "rows", None)
    samples: Sequence[Any]
    if isinstance(rows, Sequence) and len(rows) == len(dataset):
        samples = rows
    else:
        samples = [dataset[index] for index in range(len(dataset))]
    roots: list[str] = []
    targets: list[int] = []
    for sample in samples:
        if not isinstance(sample, Mapping):
            raise ContractError("reader dataset samples must be mappings")
        root = sample.get("root_id")
        raw_target = sample.get("target_index", sample.get("target_color"))
        if not isinstance(root, str) or not root:
            raise ContractError("reader sample lacks root_id")
        if isinstance(raw_target, torch.Tensor):
            if raw_target.numel() != 1:
                raise ContractError("target_index must be scalar")
            raw_target = int(raw_target.item())
        if raw_target == "green":
            raw_target = 0
        elif raw_target == "blue":
            raw_target = 1
        if raw_target not in (0, 1):
            raise ContractError("reader target_index must be 0 or 1")
        roots.append(root)
        targets.append(int(raw_target))
    return roots, targets


def collate_reader_samples(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate an empty reader batch")
    keys = set(samples[0])
    if any(set(sample) != keys for sample in samples):
        raise ContractError("reader samples have inconsistent fields")
    result: dict[str, Any] = {}
    for key in keys:
        values = [sample[key] for sample in samples]
        first = values[0]
        if isinstance(first, torch.Tensor):
            result[key] = torch.stack(values)
        elif isinstance(first, (int, np.integer, bool, np.bool_)):
            result[key] = torch.tensor(values)
        elif isinstance(first, (float, np.floating)):
            result[key] = torch.tensor(values, dtype=torch.float32)
        else:
            result[key] = list(values)
    return result


def reader_collate_fn(reader_id: str):
    """Collate one registered token grid while retaining trainer-side identities."""

    token_key = reader_token_key(reader_id)

    def collate(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not samples:
            raise ContractError("cannot collate an empty reader batch")
        required = {"root_id", "target_index", token_key}
        if any(not required <= set(sample) for sample in samples):
            raise ContractError(f"reader samples lack fields for {reader_id}")
        targets = [sample["target_index"] for sample in samples]
        tokens = [sample[token_key] for sample in samples]
        if any(not isinstance(value, torch.Tensor) for value in tokens):
            raise ContractError("reader token values must be tensors")
        if all(isinstance(value, torch.Tensor) for value in targets):
            target_batch = torch.stack(targets)  # type: ignore[arg-type]
        elif all(isinstance(value, (int, np.integer)) for value in targets):
            target_batch = torch.tensor(targets, dtype=torch.long)
        else:
            raise ContractError("reader target values must be consistently integer")
        return {
            "root_id": [str(sample["root_id"]) for sample in samples],
            "target_index": target_batch,
            token_key: torch.stack(tokens),  # type: ignore[arg-type]
        }

    return collate


def _reader_batch(
    reader: nn.Module,
    reader_id: str,
    batch: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    token_key = reader_token_key(reader_id)
    tokens = batch.get(token_key)
    target = batch.get("target_index")
    if not isinstance(tokens, torch.Tensor):
        raise ContractError(f"reader batch lacks tensor {token_key}")
    if not isinstance(target, torch.Tensor):
        raise ContractError("reader batch lacks tensor target_index")
    expected_tokens = READER_TOKEN_COUNTS[reader_id]
    if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (expected_tokens, 768):
        raise ContractError(f"{token_key} must have shape [B,{expected_tokens},768]")
    if tuple(target.shape) != (tokens.shape[0],):
        raise ContractError("target_index must have shape [B]")
    if torch.is_floating_point(target) or target.dtype == torch.bool:
        raise ContractError("target_index must be integer")
    if bool(((target < 0) | (target >= TARGET_COUNT)).any()):
        raise ContractError("target_index lies outside [0,2)")
    logits = reader(tokens)
    losses = F.cross_entropy(logits, target.long(), reduction="none")
    return logits, target.long(), losses


def _summary_from_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ContractError("reader metrics received no rows")
    confusion = np.zeros((TARGET_COUNT, TARGET_COUNT), dtype=np.int64)
    by_root: dict[str, dict[int, Mapping[str, Any]]] = defaultdict(dict)
    margins: list[float] = []
    margins_by_target: dict[int, list[float]] = {0: [], 1: []}
    signed_margins: list[float] = []
    logits_by_target: dict[int, list[list[float]]] = {0: [], 1: []}
    for row in rows:
        target = int(row["target_index"])
        prediction = int(row["prediction"])
        root = str(row["root_id"])
        if target in by_root[root]:
            raise ContractError("reader metrics contain a duplicate root/target row")
        by_root[root][target] = row
        confusion[target, prediction] += 1
        margin = float(row["logit_blue"]) - float(row["logit_green"])
        margins.append(margin)
        margins_by_target[target].append(margin)
        signed_margins.append(margin if target == 1 else -margin)
        logits_by_target[target].append([float(row["logit_green"]), float(row["logit_blue"])])
    if any(set(pair) != {0, 1} for pair in by_root.values()):
        raise ContractError("reader metrics lost a target twin")
    root_losses: list[float] = []
    twin_rank: list[float] = []
    twin_both_correct: list[float] = []
    for pair in by_root.values():
        root_losses.append(float(np.mean([pair[0]["loss"], pair[1]["loss"]])))
        green_margin = float(pair[0]["logit_blue"]) - float(pair[0]["logit_green"])
        blue_margin = float(pair[1]["logit_blue"]) - float(pair[1]["logit_green"])
        twin_rank.append(float(blue_margin > green_margin))
        twin_both_correct.append(
            float(int(pair[0]["prediction"]) == 0 and int(pair[1]["prediction"]) == 1)
        )

    def distribution(values: Sequence[float]) -> dict[str, float]:
        array = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(array.mean()),
            "std": float(array.std(ddof=0)),
            "variance": float(array.var(ddof=0)),
            "min": float(array.min()),
            "max": float(array.max()),
        }

    return {
        "rows": len(rows),
        "roots": len(by_root),
        "cross_entropy": float(np.mean([float(row["loss"]) for row in rows])),
        "root_mean_cross_entropy": float(np.mean(root_losses)),
        "accuracy": float(np.mean([row["prediction"] == row["target_index"] for row in rows])),
        "correct_class_probability": float(
            np.mean([float(row["correct_probability"]) for row in rows])
        ),
        "confusion_matrix": confusion.tolist(),
        "logit_green_by_target": {
            "green": distribution([value[0] for value in logits_by_target[0]]),
            "blue": distribution([value[0] for value in logits_by_target[1]]),
        },
        "logit_blue_by_target": {
            "green": distribution([value[1] for value in logits_by_target[0]]),
            "blue": distribution([value[1] for value in logits_by_target[1]]),
        },
        "blue_minus_green_logit": distribution(margins),
        "green_minus_blue_logit_by_target": {
            "green": distribution([-value for value in margins_by_target[0]]),
            "blue": distribution([-value for value in margins_by_target[1]]),
        },
        "signed_correct_logit_margin": distribution(signed_margins),
        "twin_rank_accuracy": float(np.mean(twin_rank)),
        "twin_both_correct": float(np.mean(twin_both_correct)),
    }


def _reader_metrics(
    reader: nn.Module,
    reader_id: str,
    loader: torch.utils.data.DataLoader,
    *,
    device: torch.device,
) -> dict[str, Any]:
    reader.eval()
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for raw_batch in loader:
            batch = _reader_to_device(raw_batch, reader_id, device)
            logits, target, losses = _reader_batch(reader, reader_id, batch)
            probabilities = logits.softmax(dim=-1)
            predictions = logits.argmax(dim=-1)
            root_ids = raw_batch.get("root_id")
            if not isinstance(root_ids, Sequence) or len(root_ids) != target.numel():
                raise ContractError("reader metric batch lacks aligned root_id values")
            for index, root in enumerate(root_ids):
                truth = int(target[index])
                rows.append(
                    {
                        "root_id": str(root),
                        "target_index": truth,
                        "prediction": int(predictions[index]),
                        "loss": float(losses[index]),
                        "correct_probability": float(probabilities[index, truth]),
                        "logit_green": float(logits[index, 0]),
                        "logit_blue": float(logits[index, 1]),
                    }
                )
    return _summary_from_rows(rows)


def _reader_training_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    training = config.get("training")
    if not isinstance(training, Mapping) or not isinstance(training.get("reader"), Mapping):
        raise ContractError("training.reader config is missing")
    recipe = training["reader"]
    expected = {
        "epochs": 64,
        "batch_root_count": 16,
        "frames_per_batch": 32,
        "steps_per_epoch": 32,
        "optimizer_steps": 2048,
    }
    for key, value in expected.items():
        if int(recipe.get(key, -1)) != value:
            raise ContractError(f"training.reader.{key} must be {value}")
    if int(recipe["frames_per_batch"]) != 2 * int(recipe["batch_root_count"]):
        raise ContractError("reader batch must contain both twins of every root")
    if recipe.get("checkpoint") != "fixed final registered epoch":
        raise ContractError("reader checkpoint must be the fixed final epoch")
    if recipe.get("early_stopping") is not False:
        raise ContractError("reader training forbids early stopping")
    if recipe.get("pairwise_auxiliary_loss") is not False:
        raise ContractError("reader training uses cross entropy only")
    return recipe


def _fit_reader(
    reader: nn.Module,
    reader_id: str,
    train_data: Any,
    selection_data: Any,
    *,
    config: Mapping[str, Any],
    device: torch.device,
    sampler_seed: int,
) -> dict[str, Any]:
    from .data import TwinRootBatchSampler

    train_roots, _train_targets = _sample_metadata(train_data)
    root_count = len(set(train_roots))
    rows = getattr(train_data, "rows", None)
    if not isinstance(rows, Sequence) or len(rows) != len(train_data):
        raise ContractError("paired reader dataset must expose its trainer-side rows")
    sampler = TwinRootBatchSampler(
        rows,
        roots_per_batch=int(config["batch_root_count"]),
        seed=sampler_seed,
    )
    if len(sampler) != int(config["steps_per_epoch"]):
        raise ContractError("paired sampler steps differ from the registered budget")
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_sampler=sampler,
        collate_fn=reader_collate_fn(reader_id),
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data,
        batch_size=int(config["frames_per_batch"]),
        shuffle=False,
        collate_fn=reader_collate_fn(reader_id),
    )
    optimizer = torch.optim.AdamW(
        reader.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    initial_parameters = _parameter_snapshot(reader)
    initial_state_sha256 = _state_dict_sha256(reader.state_dict())
    trace: list[dict[str, Any]] = []
    optimizer_steps = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        reader.train()
        epoch_rows: list[dict[str, Any]] = []
        gradient_norms: list[float] = []
        for raw_batch in train_loader:
            batch = _reader_to_device(raw_batch, reader_id, device)
            optimizer.zero_grad(set_to_none=True)
            logits, target, losses = _reader_batch(reader, reader_id, batch)
            loss = losses.mean()
            if not bool(torch.isfinite(loss)):
                raise ContractError("reader produced a non-finite loss")
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(
                reader.parameters(),
                float(config["gradient_clip"]),
            )
            if not bool(torch.isfinite(grad_norm)):
                raise ContractError("reader produced a non-finite gradient norm")
            gradient_norms.append(float(grad_norm))
            optimizer.step()
            optimizer_steps += 1
            detached_logits = logits.detach()
            probabilities = detached_logits.softmax(dim=-1)
            predictions = detached_logits.argmax(dim=-1)
            root_ids = raw_batch.get("root_id")
            if not isinstance(root_ids, Sequence) or len(root_ids) != target.numel():
                raise ContractError("reader training batch lacks aligned root_id values")
            for index, root in enumerate(root_ids):
                truth = int(target[index])
                epoch_rows.append(
                    {
                        "root_id": str(root),
                        "target_index": truth,
                        "prediction": int(predictions[index]),
                        "loss": float(losses[index].detach()),
                        "correct_probability": float(probabilities[index, truth]),
                        "logit_green": float(detached_logits[index, 0]),
                        "logit_blue": float(detached_logits[index, 1]),
                    }
                )
        if sampler.last_receipt is None:
            raise ContractError("paired reader sampler did not emit an epoch receipt")
        sampling = dict(sampler.last_receipt)
        if (
            sampling["unique_roots"] != root_count
            or sampling["roots"] != root_count
            or sampling["frames_per_batch"] != int(config["frames_per_batch"])
            or sampling["replacement"] is not False
        ):
            raise ContractError("paired reader sampler violated one-pass root coverage")
        trace.append(
            {
                "epoch": epoch,
                "train": _summary_from_rows(epoch_rows),
                "gradient_norm_pre_clip": {
                    "mean": float(np.mean(gradient_norms)),
                    "max": float(np.max(gradient_norms)),
                },
                "sampling": sampling,
                "selection": _reader_metrics(
                    reader,
                    reader_id,
                    selection_loader,
                    device=device,
                ),
            }
        )
    expected_steps = int(config["optimizer_steps"])
    if optimizer_steps != expected_steps:
        raise ContractError("reader optimizer steps differ from the registered budget")
    return {
        "fixed_epoch": int(config["epochs"]),
        "checkpoint_selection": "fixed_final_registered_epoch",
        "optimizer_steps": optimizer_steps,
        "root_pair_exposures": root_count * int(config["epochs"]),
        "frame_exposures": len(train_data) * int(config["epochs"]),
        "initial_state_sha256": initial_state_sha256,
        "final_state_sha256": _state_dict_sha256(reader.state_dict()),
        "parameter_delta": _parameter_delta(reader, initial_parameters),
        "trace": trace,
    }


class _LegacyBalancedBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Exact class-balanced, across-batch-reset sampler used by legacy V3.2."""

    def __init__(self, targets: Sequence[int], *, batch_size: int, seed: int) -> None:
        if batch_size <= 1 or batch_size % 2:
            raise ContractError("legacy balanced batch size must be positive and even")
        self.green = [index for index, target in enumerate(targets) if target == 0]
        self.blue = [index for index, target in enumerate(targets) if target == 1]
        self.half = batch_size // 2
        if min(len(self.green), len(self.blue)) < self.half:
            raise ContractError("legacy diagnostic strata are too small")
        self.steps = math.ceil(len(targets) / batch_size)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.steps):
            batch = rng.sample(self.green, self.half) + rng.sample(self.blue, self.half)
            rng.shuffle(batch)
            yield batch


def run_16_root_overfit_diagnostic(
    reader_id: str,
    dataset: Any,
    *,
    model_config: Mapping[str, Any],
    reader_spec: Mapping[str, Any],
    device: str | torch.device,
    seed: int,
    optimizer_steps: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip: float,
) -> dict[str, Any]:
    """Train a fresh reader repeatedly on exactly sixteen complete root pairs."""

    if optimizer_steps <= 0:
        raise ContractError("overfit diagnostic optimizer_steps must be positive")
    roots, _targets = _sample_metadata(dataset)
    selected_roots = set(sorted(set(roots))[:16])
    indices = [index for index, root in enumerate(roots) if root in selected_roots]
    if len(selected_roots) != 16 or len(indices) != 32:
        raise ContractError("overfit diagnostic requires sixteen complete root pairs")
    subset = torch.utils.data.Subset(dataset, indices)
    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=32,
        shuffle=False,
        collate_fn=reader_collate_fn(reader_id),
    )
    torch_device = torch.device(device)
    _seed_everything(seed)
    reader = build_reader(reader_id, model_config, reader_spec).to(torch_device)
    optimizer = torch.optim.AdamW(
        reader.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    initial = _parameter_snapshot(reader)
    start = _reader_metrics(reader, reader_id, loader, device=torch_device)
    gradient_norms: list[float] = []
    iterator = iter(loader)
    for _step in range(int(optimizer_steps)):
        try:
            raw_batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            raw_batch = next(iterator)
        batch = _reader_to_device(raw_batch, reader_id, torch_device)
        optimizer.zero_grad(set_to_none=True)
        _logits, _target, losses = _reader_batch(reader, reader_id, batch)
        loss = losses.mean()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(reader.parameters(), float(gradient_clip))
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(norm)):
            raise ContractError("overfit diagnostic became non-finite")
        gradient_norms.append(float(norm))
        optimizer.step()
    final = _reader_metrics(reader, reader_id, loader, device=torch_device)
    return {
        "reader_id": reader_id,
        "roots": 16,
        "frames": 32,
        "optimizer_steps": int(optimizer_steps),
        "start": start,
        "final": final,
        "gradient_norm_pre_clip": {
            "mean": float(np.mean(gradient_norms)),
            "max": float(np.max(gradient_norms)),
        },
        "parameter_delta": _parameter_delta(reader, initial),
    }


def run_legacy_t7_exact_recipe_extension(
    fresh_t7: BeliefHead,
    train_data: Any,
    selection_data: Any,
    *,
    device: str | torch.device,
    seed: int,
    total_steps: int,
    snapshots: Sequence[int],
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip: float,
) -> dict[str, Any]:
    """Train a fresh T7 longer with the exact legacy sampler; diagnostic only."""

    if total_steps <= 0:
        raise ContractError("legacy extension total_steps must be positive")
    snapshot_steps = tuple(int(value) for value in snapshots)
    if not snapshot_steps or tuple(sorted(set(snapshot_steps))) != snapshot_steps:
        raise ContractError("legacy extension snapshots must be unique and increasing")
    if snapshot_steps[-1] != int(total_steps):
        raise ContractError("legacy extension must include its final step snapshot")
    torch_device = torch.device(device)
    reader = copy.deepcopy(fresh_t7).to(torch_device).train().requires_grad_(True)
    roots, targets = _sample_metadata(train_data)
    sampler = _LegacyBalancedBatchSampler(targets, batch_size=batch_size, seed=seed)
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_sampler=sampler,
        collate_fn=reader_collate_fn("t7_repaired"),
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=reader_collate_fn("t7_repaired"),
    )
    optimizer = torch.optim.AdamW(
        reader.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    initial = _parameter_snapshot(reader)
    trace: list[dict[str, Any]] = []
    losses: list[float] = []
    gradient_norms: list[float] = []
    iterator = iter(train_loader)
    for step in range(1, int(total_steps) + 1):
        try:
            raw_batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw_batch = next(iterator)
        reader.train()
        batch = _reader_to_device(raw_batch, "t7_repaired", torch_device)
        optimizer.zero_grad(set_to_none=True)
        _logits, _target, row_losses = _reader_batch(reader, "t7_repaired", batch)
        loss = row_losses.mean()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(reader.parameters(), float(gradient_clip))
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(norm)):
            raise ContractError("legacy T7 extension became non-finite")
        optimizer.step()
        losses.extend(row_losses.detach().cpu().tolist())
        gradient_norms.append(float(norm))
        if step in snapshot_steps:
            trace.append(
                {
                    "optimizer_step": step,
                    "train_cross_entropy_on_draws_since_previous_snapshot": float(np.mean(losses)),
                    "gradient_norm_pre_clip_since_previous_snapshot": {
                        "mean": float(np.mean(gradient_norms)),
                        "max": float(np.max(gradient_norms)),
                    },
                    "selection": _reader_metrics(
                        reader,
                        "t7_repaired",
                        selection_loader,
                        device=torch_device,
                    ),
                }
            )
            losses, gradient_norms = [], []
    return {
        "role": "diagnostic_only_not_a_winner_candidate",
        "initialization": "fresh_random",
        "optimizer_steps": int(total_steps),
        "snapshots": list(snapshot_steps),
        "legacy_sampling_replacement_across_batches": True,
        "train_roots": len(set(roots)),
        "parameter_delta": _parameter_delta(reader, initial),
        "trace": trace,
    }


class LegacyV32BeliefDataset(torch.utils.data.Dataset):
    """Read the frozen legacy V3.2 belief rows without importing a sibling package."""

    def __init__(self, split: str, *, legacy_base: str | Path) -> None:
        if split not in ("train", "selection"):
            raise ContractError("legacy belief diagnostics only use train or selection")
        self.base = Path(legacy_base)
        self.rows = read_jsonl(self.base / "data" / "belief_samples" / f"{split}.jsonl")
        self.latent_root = self.base / "data" / "latents"
        self.cache: dict[str, torch.Tensor] = {}
        identities = {
            (str(row.get("root_id")), int(row.get("target_index", -1))) for row in self.rows
        }
        if len(identities) != len(self.rows):
            raise ContractError("legacy V3.2 belief rows contain duplicate root/target pairs")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        frame = str(row.get("win_successor_frame_id", ""))
        if not frame:
            raise ContractError("legacy V3.2 belief row lacks win_successor_frame_id")
        if frame not in self.cache:
            value = np.load(self.latent_root / f"{frame}.npy", allow_pickle=False)
            if value.shape != (POOLED_TOKENS, 768) or not np.isfinite(value).all():
                raise ContractError(f"invalid legacy V3.2 latent: {frame}")
            self.cache[frame] = torch.from_numpy(value)
        target = int(row["target_index"])
        color = str(row.get("target_color", "green" if target == 0 else "blue"))
        return {
            "root_id": str(row["root_id"]),
            "target_color": color,
            "target_index": torch.tensor(target, dtype=torch.long),
            "frame_id": frame,
            "tokens_7x7": self.cache[frame],
        }


def diagnose_legacy(
    *,
    device: str,
    output_path: str | Path,
    v32_checkpoint_dir: str | Path,
    legacy_v32_base: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    """Run all preregistered development-only V3.2 reader diagnostics."""

    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    diagnostics = config.get("diagnostics", {}).get("legacy_v3_2", {})
    if not isinstance(diagnostics, Mapping):
        raise ContractError("diagnostics.legacy_v3_2 config is missing")
    recipe = _reader_training_config(config)
    torch_device = torch.device(device)
    grid = external_v32_grid(v32_checkpoint_dir, config)
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    legacy_root = Path(legacy_v32_base)
    legacy_config_path = legacy_root / "config" / "experiment.json"
    if not legacy_config_path.is_file():
        raise ContractError("legacy V3.2 experiment lacks config/experiment.json")
    legacy_config = json.loads(legacy_config_path.read_text(encoding="utf-8"))
    if (
        not isinstance(legacy_config, Mapping)
        or legacy_config.get("protocol_id") != V32_PROTOCOL_ID
        or _scientific_config_sha256(legacy_config) != V32_SCIENTIFIC_CONFIG_SHA256
    ):
        raise ContractError("legacy diagnostic data is not the registered V3.2 experiment")
    legacy_train = LegacyV32BeliefDataset("train", legacy_base=legacy_root)
    legacy_selection = LegacyV32BeliefDataset("selection", legacy_base=legacy_root)
    legacy_train_roots, _legacy_train_targets = _sample_metadata(legacy_train)
    legacy_selection_roots, _legacy_selection_targets = _sample_metadata(legacy_selection)
    if len(legacy_train) != 256 or len(set(legacy_train_roots)) != 128:
        raise ContractError("legacy V3.2 train belief denominator changed")
    if len(legacy_selection) != 64 or len(set(legacy_selection_roots)) != 32:
        raise ContractError("legacy V3.2 selection belief denominator changed")
    legacy_train_loader = torch.utils.data.DataLoader(
        legacy_train,
        batch_size=128,
        shuffle=False,
        collate_fn=reader_collate_fn("t7_repaired"),
    )
    legacy_selection_loader = torch.utils.data.DataLoader(
        legacy_selection,
        batch_size=128,
        shuffle=False,
        collate_fn=reader_collate_fn("t7_repaired"),
    )
    checkpoint_metrics: dict[str, Any] = {}
    first_source: dict[str, Any] | None = None
    for seed in seeds:
        source = _load_external_v32(
            v32_checkpoint_dir,
            seed=seed,
            config=config,
            device=torch_device,
        )
        if source["identity"] != grid[seed]:
            raise ContractError("diagnostic V3.2 source differs from validated grid")
        if first_source is None:
            first_source = source
        checkpoint_metrics[str(seed)] = {
            "train": _reader_metrics(
                source["legacy_belief_head"],
                "t7_repaired",
                legacy_train_loader,
                device=torch_device,
            ),
            "selection": _reader_metrics(
                source["legacy_belief_head"],
                "t7_repaired",
                legacy_selection_loader,
                device=torch_device,
            ),
        }
    if first_source is None:
        raise ContractError("legacy diagnostic source grid is empty")

    from .data import verify_data

    verify_data(base=root, splits=("train", "selection"))
    fresh_train = _reader_dataset("train", base=root)
    micro = diagnostics.get("micro_overfit")
    if not isinstance(micro, Mapping):
        raise ContractError("diagnostics.legacy_v3_2.micro_overfit is missing")
    if (
        micro.get("reader_id") != "t7_repaired"
        or int(micro.get("roots", -1)) != 16
        or int(micro.get("frames", -1)) != 32
        or int(micro.get("batch_frames", -1)) != 32
    ):
        raise ContractError("micro-overfit diagnostic contract changed")
    micro_report = run_16_root_overfit_diagnostic(
        "t7_repaired",
        fresh_train,
        model_config=first_source["source_model_config"],
        reader_spec=config["readers"]["t7_repaired"],
        device=torch_device,
        seed=int(micro["seed"]),
        optimizer_steps=int(micro["steps"]),
        learning_rate=float(recipe["learning_rate"]),
        weight_decay=float(recipe["weight_decay"]),
        gradient_clip=float(recipe["gradient_clip"]),
    )

    extension = diagnostics.get("old_t7_extension")
    if not isinstance(extension, Mapping):
        raise ContractError("diagnostics.legacy_v3_2.old_t7_extension is missing")
    legacy_belief_recipe = first_source["source_training_config"].get("belief")
    if not isinstance(legacy_belief_recipe, Mapping):
        raise ContractError("source V3.2 checkpoint lacks its belief recipe")
    if int(extension["train_batch_frames"]) != int(legacy_belief_recipe["batch_size"]):
        raise ContractError("old-T7 extension batch differs from exact V3.2 recipe")
    extension_seed = int(extension.get("seed", -1))
    if extension_seed < 0:
        raise ContractError("old-T7 extension seed must be registered")
    _seed_everything(extension_seed)
    fresh_t7 = build_reader(
        "t7_repaired",
        first_source["source_model_config"],
        config["readers"]["t7_repaired"],
    ).to(torch_device)
    extension_report = run_legacy_t7_exact_recipe_extension(
        fresh_t7,
        legacy_train,
        legacy_selection,
        device=torch_device,
        seed=extension_seed,
        total_steps=int(extension["total_steps"]),
        snapshots=extension["snapshots"],
        batch_size=int(extension["train_batch_frames"]),
        learning_rate=float(legacy_belief_recipe["learning_rate"]),
        weight_decay=float(legacy_belief_recipe["weight_decay"]),
        gradient_clip=float(legacy_belief_recipe["gradient_clip"]),
    )
    report = {
        "protocol_id": config["protocol_id"],
        "role": "development_only_no_winner_or_qualification_use",
        "external_v32_grid_identity": external_v32_grid_identity(grid),
        "legacy_data_base": str(legacy_root.resolve()),
        "checkpoint_metrics": checkpoint_metrics,
        "micro_overfit": micro_report,
        "old_t7_exact_recipe_extension": extension_report,
    }
    destination = Path(output_path)
    if destination.exists():
        raise ContractError("legacy diagnostic output already exists")
    write_json(destination, report)
    return report


def _checkpoint(
    *,
    config: Mapping[str, Any],
    config_sha256: str,
    reader_id: str,
    seed: int,
    reader: nn.Module,
    source: Mapping[str, Any],
    training_report: Mapping[str, Any],
    train_selection_latent_receipt_sha256: str,
) -> dict[str, Any]:
    return {
        "checkpoint_schema": V321_CHECKPOINT_SCHEMA,
        "protocol_id": config["protocol_id"],
        "reader_id": reader_id,
        "seed": int(seed),
        "scientific_config_sha256": config_sha256,
        "reader_spec": dict(config["readers"][reader_id]),
        "source_model_config": dict(source["source_model_config"]),
        "reader_identity": reader_architecture_identity(reader_id, reader),
        "external_v32_identity": dict(source["identity"]),
        "train_selection_latent_receipt_sha256": train_selection_latent_receipt_sha256,
        "residual_scale": float(source["residual_scale"]),
        "checkpoint_selection": "fixed_final_registered_epoch",
        "training_receipt": {
            key: training_report[key]
            for key in (
                "fixed_epoch",
                "optimizer_steps",
                "root_pair_exposures",
                "frame_exposures",
                "initial_state_sha256",
                "final_state_sha256",
                "parameter_delta",
            )
        },
        "reader": _cpu_state_dict(reader),
    }


def _reader_dataset(split: str, *, base: Path) -> Any:
    from . import data as data_module

    dataset_type = getattr(data_module, "ReaderDataset", None)
    if dataset_type is None:
        dataset_type = getattr(data_module, "BeliefReaderDataset", None)
    if dataset_type is None:
        dataset_type = getattr(data_module, "BeliefTwinDataset", None)
    if dataset_type is None:
        raise ContractError("data module must expose ReaderDataset")
    return dataset_type(split, base=base)


def train_all(
    *,
    device: str,
    output_dir: str | Path,
    v32_checkpoint_dir: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    """Train all three readers; inherited V3.2 components remain frozen."""

    from .data import verify_data
    from .encoder import require_latent_receipt

    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    recipe = _reader_training_config(config)
    verify_data(base=root, splits=("train", "selection"))
    latent_receipt = require_latent_receipt(("train", "selection"), base=root)
    latent_receipt_path = root / "data" / "audits" / "latent_cache_train_selection.json"
    latent_receipt_sha256 = _file_sha256(latent_receipt_path)
    train_data = _reader_dataset("train", base=root)
    selection_data = _reader_dataset("selection", base=root)
    expected_train_roots = int(config["data"]["root_counts"]["train"])
    expected_selection_roots = int(config["data"]["root_counts"]["selection"])
    train_roots, _train_targets = _sample_metadata(train_data)
    selection_roots, _selection_targets = _sample_metadata(selection_data)
    if len(train_data) != 2 * expected_train_roots or len(set(train_roots)) != expected_train_roots:
        raise ContractError("reader train split does not contain 512 complete root pairs")
    if (
        len(selection_data) != 2 * expected_selection_roots
        or len(set(selection_roots)) != expected_selection_roots
    ):
        raise ContractError("reader selection split root grid is incomplete")

    readers = config.get("readers")
    if not isinstance(readers, Mapping) or tuple(readers) != READER_IDS:
        raise ContractError("reader registry must be ordered t7_repaired, l7, l24")
    torch_device = torch.device(device)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    config_sha256 = _scientific_config_sha256(config)
    v32_grid = external_v32_grid(v32_checkpoint_dir, config)
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": config_sha256,
        "dataset_rows": {"train": len(train_data), "selection": len(selection_data)},
        "dataset_roots": {
            "train": expected_train_roots,
            "selection": expected_selection_roots,
        },
        "latent_receipt": latent_receipt,
        "latent_receipt_sha256": latent_receipt_sha256,
        "trained_modules": list(READER_IDS),
        "external_v3_2": "seed-matched predictor and dual value loaded and frozen",
        "legacy_belief_head": "loaded only for diagnostics; never a winner candidate",
        "external_v32_grid_identity": external_v32_grid_identity(v32_grid),
        "checkpoint_selection": "fixed final epoch for every reader and seed",
        "seeds": {},
    }
    for raw_seed in config["training"]["seeds"]:
        seed = int(raw_seed)
        source = _load_external_v32(
            v32_checkpoint_dir,
            seed=seed,
            config=config,
            device=torch_device,
        )
        if source["identity"] != v32_grid[seed]:
            raise ContractError("loaded V3.2 source differs from the validated grid")
        frozen_before = {
            name: _state_dict_sha256(module.state_dict())
            for name, module in zip(
                ("predictor", "legacy_belief_head", "dual_value"),
                source["modules"],
                strict=True,
            )
        }
        seed_summary: dict[str, Any] = {
            "external_v32_identity": dict(source["identity"]),
            "external_v32_checkpoint_record": source["source_checkpoint_record"],
            "readers": {},
        }
        lightweight_initial_hash: str | None = None
        lightweight_parameter_shapes: dict[str, list[int]] | None = None
        for reader_id in READER_IDS:
            # The same initialization seed makes L7 and L24 weights exactly paired.
            _seed_everything(seed + 1)
            reader = build_reader(
                reader_id,
                source["source_model_config"],
                readers[reader_id],
            ).to(torch_device)
            if reader_id in ("l7", "l24"):
                current_hash = _state_dict_sha256(reader.state_dict())
                current_shapes = {
                    name: list(parameter.shape) for name, parameter in reader.named_parameters()
                }
                if lightweight_initial_hash is None:
                    lightweight_initial_hash = current_hash
                    lightweight_parameter_shapes = current_shapes
                elif (
                    current_hash != lightweight_initial_hash
                    or current_shapes != lightweight_parameter_shapes
                ):
                    raise ContractError("L7 and L24 must start with identical parameter tensors")
            inherited_parameter_ids = {
                id(parameter) for module in source["modules"] for parameter in module.parameters()
            }
            if {id(parameter) for parameter in reader.parameters()} & inherited_parameter_ids:
                raise ContractError("reader shares a parameter with an inherited module")
            _seed_everything(seed + 101)
            training_report = _fit_reader(
                reader,
                reader_id,
                train_data,
                selection_data,
                config=recipe,
                device=torch_device,
                sampler_seed=seed + 201,
            )
            reader.eval().requires_grad_(False)
            reader_dir = destination / reader_id
            reader_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = reader_dir / f"seed_{seed}.pt"
            torch.save(
                _checkpoint(
                    config=config,
                    config_sha256=config_sha256,
                    reader_id=reader_id,
                    seed=seed,
                    reader=reader,
                    source=source,
                    training_report=training_report,
                    train_selection_latent_receipt_sha256=latent_receipt_sha256,
                ),
                checkpoint_path,
            )
            seed_summary["readers"][reader_id] = {
                "checkpoint": str(checkpoint_path.resolve()),
                "parameter_count": parameter_count(reader),
                "reader_identity": reader_architecture_identity(reader_id, reader),
                "training": training_report,
            }
        frozen_after = {
            name: _state_dict_sha256(module.state_dict())
            for name, module in zip(
                ("predictor", "legacy_belief_head", "dual_value"),
                source["modules"],
                strict=True,
            )
        }
        if frozen_after != frozen_before:
            raise ContractError("an inherited V3.2 module changed during reader training")
        seed_summary["frozen_state_sha256_before"] = frozen_before
        seed_summary["frozen_state_sha256_after"] = frozen_after
        summary["seeds"][str(seed)] = seed_summary
    write_json(destination / "training_report.json", summary)
    return summary
