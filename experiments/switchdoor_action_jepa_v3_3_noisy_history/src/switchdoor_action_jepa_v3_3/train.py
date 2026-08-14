from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Hashable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ContractError, experiment_root, load_config, write_json
from .models import (
    ACTION_COUNT,
    LATENT_DIM,
    LATENT_TOKENS,
    STATUS_COUNT,
    TARGET_COUNT,
    ActionPredictor,
    BeliefHead,
    DualTargetValue,
    HistoryBeliefHead,
    architecture_identity,
    parameter_count,
)

V32_CHECKPOINT_SCHEMA = "switchdoor-action-jepa-v3-2-v1"
V33_CHECKPOINT_SCHEMA = "switchdoor-action-jepa-v3-3-v1"
V32_PROTOCOL_ID = "switchdoor-action-jepa-v3-2-explicit-belief"
V32_SCIENTIFIC_CONFIG_SHA256 = "0589cb63aea074710644d20048c79d64f88b03df3309aa30f0fdb559893fbb9e"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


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
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def _encoder_feature_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    feature = identity.get("feature_contract")
    if not isinstance(feature, Mapping):
        raise ContractError("encoder identity lacks feature_contract")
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
        raise ContractError("encoder feature contract is incomplete")
    return {"feature_contract": {key: feature[key] for key in required}}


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
        raise ContractError("V3.3 requires identity seed mapping to V3.2 checkpoints")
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


def _load_external_v32(
    checkpoint_root: str | Path,
    *,
    seed: int,
    config: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Load and freeze one seed-matched V3.2 controller without sibling imports."""

    binding = _external_v32_config(config)
    if binding.get("frozen") is not True or binding.get("retrain_in_v3_3") is not False:
        raise ContractError("external V3.2 modules must be frozen and not retrained")
    source = _external_v32_path(checkpoint_root, seed=seed, config=config)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ContractError("external V3.2 checkpoint must contain a mapping")
    expected = {
        "checkpoint_schema": str(binding.get("required_checkpoint_schema", V32_CHECKPOINT_SCHEMA)),
        "protocol_id": str(binding.get("source_protocol_id", V32_PROTOCOL_ID)),
        "seed": int(seed),
        "scientific_config_sha256": str(
            binding.get("source_scientific_config_sha256", V32_SCIENTIFIC_CONFIG_SHA256)
        ),
    }
    for field, wanted in expected.items():
        if checkpoint.get(field) != wanted:
            raise ContractError(f"external V3.2 {field} differs for seed {seed}")
    if expected["checkpoint_schema"] != V32_CHECKPOINT_SCHEMA:
        raise ContractError("registered external V3.2 checkpoint schema changed")
    if expected["protocol_id"] != V32_PROTOCOL_ID:
        raise ContractError("registered external V3.2 protocol changed")
    if expected["scientific_config_sha256"] != V32_SCIENTIFIC_CONFIG_SHA256:
        raise ContractError("registered external V3.2 scientific config changed")
    if binding.get("gradient_to_external_components") is not False:
        raise ContractError("gradients to external V3.2 components are forbidden")

    source_model_config = checkpoint.get("model_config")
    source_encoder_identity = checkpoint.get("encoder_identity")
    if not isinstance(source_model_config, Mapping):
        raise ContractError("external V3.2 checkpoint lacks model_config")
    if not isinstance(source_encoder_identity, Mapping):
        raise ContractError("external V3.2 checkpoint lacks encoder_identity")
    registered_model = binding.get("source_model_config")
    if registered_model is not None and source_model_config != registered_model:
        raise ContractError("external V3.2 model config differs from its registered binding")

    raw_states = {
        "predictor": checkpoint.get("predictor"),
        "v32_belief_head": checkpoint.get("belief_head"),
        "dual_value": checkpoint.get("dual_value"),
    }
    if any(not isinstance(state, Mapping) or not state for state in raw_states.values()):
        raise ContractError("external V3.2 checkpoint lacks a required module state")
    state_hashes = {
        name: _state_dict_sha256(state)
        for name, state in raw_states.items()  # type: ignore[arg-type]
    }
    registered_predictor_hash = checkpoint.get("external_predictor_identity_sha256")
    if registered_predictor_hash != state_hashes["predictor"]:
        raise ContractError("external V3.2 predictor differs from its registered identity")
    scale = float(checkpoint.get("residual_scale", float("nan")))
    if not math.isfinite(scale) or scale <= 0:
        raise ContractError("external V3.2 residual_scale must be finite and positive")

    predictor = ActionPredictor(source_model_config).to(device)
    v32_belief_head = BeliefHead(source_model_config).to(device)
    dual_value = DualTargetValue(source_model_config).to(device)
    predictor.load_state_dict(raw_states["predictor"], strict=True)  # type: ignore[arg-type]
    v32_belief_head.load_state_dict(raw_states["v32_belief_head"], strict=True)  # type: ignore[arg-type]
    dual_value.load_state_dict(raw_states["dual_value"], strict=True)  # type: ignore[arg-type]
    modules = (predictor, v32_belief_head, dual_value)
    for module in modules:
        module.eval().requires_grad_(False)
    if any(parameter.requires_grad for module in modules for parameter in module.parameters()):
        raise ContractError("an external V3.2 parameter remained trainable")
    identity = {
        "source_checkpoint": str(source),
        "file_sha256": _file_sha256(source),
        "checkpoint_schema": str(checkpoint["checkpoint_schema"]),
        "protocol_id": str(checkpoint["protocol_id"]),
        "scientific_config_sha256": str(checkpoint["scientific_config_sha256"]),
        "seed": seed,
        "model_config": dict(source_model_config),
        "encoder_feature_identity": _encoder_feature_identity(source_encoder_identity),
        "state_sha256": state_hashes,
        "residual_scale": scale,
    }
    return {
        "seed": seed,
        "predictor": predictor,
        "v32_belief_head": v32_belief_head,
        "dual_value": dual_value,
        "residual_scale": scale,
        "source_model_config": dict(source_model_config),
        "encoder_identity": dict(source_encoder_identity),
        "identity": identity,
        "modules": modules,
    }


def external_v32_grid(
    checkpoint_root: str | Path,
    config: Mapping[str, Any],
) -> dict[int, dict[str, Any]]:
    """Validate the complete V3.2 source grid and return serializable identities."""

    training = config.get("training")
    if not isinstance(training, Mapping) or not isinstance(training.get("seeds"), list):
        raise ContractError("training.seeds is missing")
    result: dict[int, dict[str, Any]] = {}
    for raw_seed in training["seeds"]:
        seed = int(raw_seed)
        loaded = _load_external_v32(
            checkpoint_root,
            seed=seed,
            config=config,
            device=torch.device("cpu"),
        )
        result[seed] = dict(loaded["identity"])
    if len(result) != len(training["seeds"]):
        raise ContractError("external V3.2 checkpoint seed grid is incomplete")
    return result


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


def _history_model_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("history_model")
    if not isinstance(value, Mapping):
        raise ContractError("history_model config is missing")
    return value


def _history_training_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    training = config.get("training")
    if not isinstance(training, Mapping) or not isinstance(training.get("history"), Mapping):
        raise ContractError("training.history config is missing")
    return training["history"]


class _BalancedCellBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Balance all 16 cells per batch and consume each cell once per epoch."""

    def __init__(
        self,
        strata: Sequence[Hashable],
        *,
        batch_size: int,
        seed: int,
        steps_per_epoch: int,
    ) -> None:
        if batch_size <= 0 or steps_per_epoch <= 0 or not strata:
            raise ContractError("balanced history sampler needs data and a positive batch size")
        cells: dict[Hashable, list[int]] = defaultdict(list)
        for index, cell in enumerate(strata):
            cells[cell].append(index)
        self.cells = dict(sorted(cells.items(), key=lambda item: repr(item[0])))
        if len(self.cells) < 2 or batch_size % len(self.cells):
            raise ContractError("history batch_size must be divisible by the observed strata")
        self.per_cell = batch_size // len(self.cells)
        expected_per_cell = self.per_cell * steps_per_epoch
        if any(len(indices) != expected_per_cell for indices in self.cells.values()):
            raise ContractError(
                "every history stratum must exactly fill the registered epoch without replacement"
            )
        self.batch_size = batch_size
        self.seed = seed
        self.steps_per_epoch = steps_per_epoch
        self.iteration = 0
        self.last_epoch_summary: dict[str, Any] | None = None

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.iteration)
        self.iteration += 1
        draws: dict[Hashable, list[int]] = {cell: [] for cell in self.cells}
        pools = {cell: rng.sample(indices, len(indices)) for cell, indices in self.cells.items()}
        for step in range(len(self)):
            batch: list[int] = []
            for cell, indices in pools.items():
                start = step * self.per_cell
                selected = indices[start : start + self.per_cell]
                draws[cell].extend(selected)
                batch.extend(selected)
            rng.shuffle(batch)
            yield batch
        self.last_epoch_summary = {
            "sampling_replacement_within_epoch": False,
            "sampling_without_replacement_within_batch": True,
            "steps": len(self),
            "batch_size": self.batch_size,
            "strata": {
                repr(cell): {
                    "available": len(self.cells[cell]),
                    "draws": len(values),
                    "unique": len(set(values)),
                    "duplicate_draws": len(values) - len(set(values)),
                    "coverage": len(set(values)) / len(self.cells[cell]),
                }
                for cell, values in draws.items()
            },
        }


def _dataset_strata(dataset: Any) -> list[Hashable]:
    supplied = getattr(dataset, "stratum_keys", None)
    if callable(supplied):
        supplied = supplied()
    if supplied is None:
        raise ContractError("HistoryBeliefDataset must expose stratum_keys")
    result = list(supplied)
    if len(result) != len(dataset):
        raise ContractError("history strata do not cover the complete dataset")
    normalized: list[Hashable] = []
    for cell in result:
        if not isinstance(cell, tuple) or len(cell) != 3:
            raise ContractError("history stratum must be (target_index, probe_order, delay)")
        target, probe_order, delay = cell
        if int(target) not in (0, 1):
            raise ContractError("history stratum target_index must be 0 or 1")
        normalized.append((int(target), str(probe_order), int(delay)))
    target_values = {cell[0] for cell in normalized}
    probe_values = {cell[1] for cell in normalized}
    delay_values = {cell[2] for cell in normalized}
    expected = {
        (target, probe, delay)
        for target in target_values
        for probe in probe_values
        for delay in delay_values
    }
    if target_values != {0, 1} or set(normalized) != expected:
        raise ContractError("target x probe-order x delay training grid is incomplete")
    return normalized


def _scalar_int(value: Any, *, name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ContractError(f"{name} must be scalar")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ContractError(f"{name} must be an integer")
    return int(value)


def _latent_fingerprint(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class _FrozenFeatureDataset(torch.utils.data.Dataset):
    """Replace raw event latents with a per-seed CPU cache of frozen V3.2 features."""

    def __init__(
        self,
        dataset: Any,
        v32_belief_head: BeliefHead,
        *,
        device: torch.device,
        feature_batch_size: int,
    ) -> None:
        if feature_batch_size <= 0:
            raise ContractError("feature_batch_size must be positive")
        self.rows: list[dict[str, Any]] = []
        feature_cache: dict[str, torch.Tensor] = {}
        latent_identity: dict[str, str] = {}
        pending: dict[str, torch.Tensor] = {}
        total_events = 0

        def flush() -> None:
            if not pending:
                return
            keys = list(pending)
            values = list(pending.values())
            for start in range(0, len(values), feature_batch_size):
                batch_keys = keys[start : start + feature_batch_size]
                latent_batch = torch.stack(values[start : start + feature_batch_size]).to(device)
                with torch.inference_mode():
                    features = v32_belief_head.encode_frame(latent_batch).cpu().float()
                if tuple(features.shape) != (
                    len(batch_keys),
                    v32_belief_head.hidden_dim,
                ):
                    raise ContractError("frozen V3.2 frame feature batch is malformed")
                if not bool(torch.isfinite(features).all()):
                    raise ContractError("frozen V3.2 frame feature batch is non-finite")
                for key, feature in zip(batch_keys, features, strict=True):
                    feature_cache[key] = feature.contiguous()
            pending.clear()

        for sample_index in range(len(dataset)):
            sample = dataset[sample_index]
            if not isinstance(sample, Mapping):
                raise ContractError("HistoryBeliefDataset items must be mappings")
            successor = sample.get("successor_latent")
            action = sample.get("action")
            status = sample.get("status")
            if not all(isinstance(value, torch.Tensor) for value in (successor, action, status)):
                raise ContractError("history item must contain successor_latent/action/status")
            if successor.ndim != 3 or tuple(successor.shape[-2:]) != (
                LATENT_TOKENS,
                LATENT_DIM,
            ):
                raise ContractError("history item successor_latent must be [T,49,768]")
            if not torch.is_floating_point(successor) or not bool(torch.isfinite(successor).all()):
                raise ContractError("history item successor_latent must be finite floating point")
            length_value = sample.get("length", sample.get("lengths", successor.shape[0]))
            length = _scalar_int(length_value, name="history length")
            if not 1 <= length <= successor.shape[0]:
                raise ContractError("history item length lies outside [1,T]")
            if tuple(action.shape) != (successor.shape[0],) or tuple(status.shape) != (
                successor.shape[0],
            ):
                raise ContractError("history item action/status must be [T]")
            if (
                torch.is_floating_point(action)
                or action.dtype == torch.bool
                or bool(((action < 0) | (action >= ACTION_COUNT)).any())
            ):
                raise ContractError("history item action must be integer in [0,5)")
            if (
                torch.is_floating_point(status)
                or status.dtype == torch.bool
                or bool(((status < 0) | (status >= STATUS_COUNT)).any())
            ):
                raise ContractError("history item status must be integer in [0,2)")
            frame_ids = sample.get("successor_frame_ids")
            if frame_ids is not None and (
                not isinstance(frame_ids, Sequence)
                or isinstance(frame_ids, (str, bytes))
                or len(frame_ids) < length
            ):
                raise ContractError("successor_frame_ids must cover every valid event")
            event_keys: list[str] = []
            for event_index in range(length):
                latent = successor[event_index]
                fingerprint = _latent_fingerprint(latent)
                key = (
                    f"frame:{frame_ids[event_index]}"
                    if frame_ids is not None
                    else f"latent:{fingerprint}"
                )
                if key in latent_identity and latent_identity[key] != fingerprint:
                    raise ContractError("one successor frame identity maps to different latents")
                latent_identity[key] = fingerprint
                if key not in feature_cache and key not in pending:
                    pending[key] = latent.detach().cpu()
                    if len(pending) >= feature_batch_size:
                        flush()
                event_keys.append(key)
            target = _scalar_int(sample.get("target_index"), name="target_index")
            delay = _scalar_int(sample.get("delay"), name="delay")
            probe_order = sample.get("probe_order")
            if target not in (0, 1) or not isinstance(probe_order, str):
                raise ContractError("history target/probe_order metadata is malformed")
            evidence_mask = sample.get("evidence_mask")
            if evidence_mask is None:
                evidence_mask = torch.zeros(successor.shape[0], dtype=torch.bool)
            if (
                not isinstance(evidence_mask, torch.Tensor)
                or tuple(evidence_mask.shape) != (successor.shape[0],)
                or evidence_mask.dtype != torch.bool
            ):
                raise ContractError("history item evidence_mask must be bool [T]")
            self.rows.append(
                {
                    "event_keys": event_keys,
                    "action": action[:length].detach().cpu().long(),
                    "status": status[:length].detach().cpu().long(),
                    "length": length,
                    "target_index": target,
                    "probe_order": probe_order,
                    "delay": delay,
                    "evidence_mask": evidence_mask[:length].detach().cpu(),
                }
            )
            total_events += length
        flush()
        self.feature_cache = feature_cache
        self.stratum_keys = [
            (row["target_index"], row["probe_order"], row["delay"]) for row in self.rows
        ]
        self.precompute_report = {
            "rows": len(self.rows),
            "events": total_events,
            "unique_successor_frames": len(feature_cache),
            "feature_dim": (
                int(next(iter(feature_cache.values())).numel()) if feature_cache else 0
            ),
            "cache_device": "cpu",
            "cache_dtype": "float32",
        }
        if not self.rows or self.precompute_report["feature_dim"] <= 0:
            raise ContractError("frozen history feature cache is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            "successor_features": torch.stack(
                [self.feature_cache[key] for key in row["event_keys"]]
            ),
            "action": row["action"],
            "status": row["status"],
            "length": torch.tensor(row["length"], dtype=torch.long),
            "target_index": torch.tensor(row["target_index"], dtype=torch.long),
            "probe_order": row["probe_order"],
            "delay": torch.tensor(row["delay"], dtype=torch.long),
            "evidence_mask": row["evidence_mask"],
        }


def _collate_feature_history_batch(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ContractError("cannot collate an empty history feature batch")
    lengths = torch.stack([sample["length"] for sample in samples]).long()
    maximum = int(lengths.max())
    feature_dim = int(samples[0]["successor_features"].shape[-1])
    features = torch.zeros(len(samples), maximum, feature_dim, dtype=torch.float32)
    actions = torch.zeros(len(samples), maximum, dtype=torch.long)
    statuses = torch.zeros(len(samples), maximum, dtype=torch.long)
    evidence_mask = torch.zeros(len(samples), maximum, dtype=torch.bool)
    for index, sample in enumerate(samples):
        length = int(lengths[index])
        if tuple(sample["successor_features"].shape) != (length, feature_dim):
            raise ContractError("history feature item shape differs from its length")
        features[index, :length] = sample["successor_features"]
        actions[index, :length] = sample["action"]
        statuses[index, :length] = sample["status"]
        evidence_mask[index, :length] = sample["evidence_mask"]
    return {
        "successor_features": features,
        "actions": actions,
        "statuses": statuses,
        "lengths": lengths,
        "target_index": torch.stack([sample["target_index"] for sample in samples]).long(),
        "probe_order": [str(sample["probe_order"]) for sample in samples],
        "delay": torch.stack([sample["delay"] for sample in samples]).long(),
        "evidence_mask": evidence_mask,
    }


def _history_fields(batch: Mapping[str, Any]) -> tuple[torch.Tensor, ...]:
    required = ("successor_features", "actions", "statuses", "lengths", "target_index")
    if any(key not in batch for key in required):
        raise ContractError(f"history batch must contain {required}")
    successor = batch["successor_features"]
    action = batch["actions"]
    status = batch["statuses"]
    lengths = batch["lengths"]
    target = batch["target_index"]
    if not all(
        isinstance(value, torch.Tensor) for value in (successor, action, status, lengths, target)
    ):
        raise ContractError("history batch scientific fields must be tensors")
    if successor.ndim != 3:
        raise ContractError("successor_features must have shape [B,T,H]")
    batch_size, steps = successor.shape[:2]
    if tuple(action.shape) != (batch_size, steps):
        raise ContractError("actions must have shape [B,T]")
    if tuple(status.shape) != (batch_size, steps):
        raise ContractError("statuses must have shape [B,T]")
    if tuple(lengths.shape) != (batch_size,) or tuple(target.shape) != (batch_size,):
        raise ContractError("lengths and target_index must have shape [B]")
    if torch.is_floating_point(action) or action.dtype == torch.bool:
        raise ContractError("actions must be integer")
    if bool(((action < 0) | (action >= ACTION_COUNT)).any()):
        raise ContractError("history action lies outside [0,5)")
    if torch.is_floating_point(status) or status.dtype == torch.bool:
        raise ContractError("statuses must be integer")
    if bool(((status < 0) | (status >= STATUS_COUNT)).any()):
        raise ContractError("history status lies outside [0,2)")
    if torch.is_floating_point(lengths) or lengths.dtype == torch.bool:
        raise ContractError("lengths must be integer")
    if bool(((lengths < 1) | (lengths > steps)).any()):
        raise ContractError("history lengths must lie in [1,T]")
    if torch.is_floating_point(target) or target.dtype == torch.bool:
        raise ContractError("target_index must be integer")
    if bool(((target < 0) | (target >= TARGET_COUNT)).any()):
        raise ContractError("target_index lies outside [0,2)")
    evidence_mask = batch.get("evidence_mask")
    if evidence_mask is None:
        evidence_mask = torch.zeros_like(status, dtype=torch.bool)
    if not isinstance(evidence_mask, torch.Tensor):
        raise ContractError("evidence_mask must be a tensor when supplied")
    if tuple(evidence_mask.shape) != (batch_size, steps) or evidence_mask.dtype != torch.bool:
        raise ContractError("evidence_mask must be bool [B,T]")
    return successor, action, status, lengths, target, evidence_mask


def _history_logits(
    history_head: HistoryBeliefHead,
    batch: Mapping[str, Any],
    *,
    use_evidence_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pooled, action, status, lengths, target, evidence_mask = _history_fields(batch)
    logits = history_head(
        pooled,
        action,
        status,
        lengths,
        evidence_mask=evidence_mask if use_evidence_mask else None,
    )
    losses = F.cross_entropy(logits, target.long(), reduction="none")
    return logits, target.long(), losses


def _history_metrics(
    history_head: HistoryBeliefHead,
    loader: torch.utils.data.DataLoader,
    *,
    device: torch.device,
) -> dict[str, Any]:
    history_head.eval()
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            logits, target, losses = _history_logits(history_head, batch)
            probability = logits.softmax(dim=-1)
            prediction = probability.argmax(dim=-1)
            probes = raw_batch.get("probe_order")
            delays = raw_batch.get("delay")
            if not isinstance(probes, Sequence) or len(probes) != len(target):
                raise ContractError("selection batch must preserve probe_order metadata")
            if not isinstance(delays, torch.Tensor) or tuple(delays.shape) != (len(target),):
                raise ContractError("selection batch must preserve delay metadata")
            for index in range(len(target)):
                truth = int(target[index])
                rows.append(
                    {
                        "target_index": truth,
                        "probe_order": str(probes[index]),
                        "delay": int(delays[index]),
                        "loss": float(losses[index]),
                        "correct": int(prediction[index]) == truth,
                        "correct_probability": float(probability[index, truth]),
                    }
                )
    if not rows:
        raise ContractError("history metrics received an empty loader")

    def summarize(selected: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "rows": len(selected),
            "cross_entropy": float(np.mean([row["loss"] for row in selected])),
            "accuracy": float(np.mean([row["correct"] for row in selected])),
            "correct_class_probability": float(
                np.mean([row["correct_probability"] for row in selected])
            ),
        }

    cells: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[(str(row["probe_order"]), int(row["delay"]))].append(row)
    return {
        "overall": summarize(rows),
        "by_probe_order_delay": {
            f"{probe}/delay_{delay}": summarize(selected)
            for (probe, delay), selected in sorted(cells.items())
        },
    }


def _fit_history(
    history_head: HistoryBeliefHead,
    train_data: Any,
    selection_data: Any,
    *,
    collate_fn: Any,
    config: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    batch_size = int(config["batch_size"])
    strata = _dataset_strata(train_data)
    observed_cells = len(set(strata))
    if observed_cells != int(config["stratum_count"]):
        raise ContractError("observed history stratum count differs from the config")
    if batch_size // observed_cells != int(config["samples_per_stratum_per_full_batch"]):
        raise ContractError("history batch does not contain the registered rows per stratum")
    if config.get("sampling_replacement_within_epoch") is not False:
        raise ContractError("history sampling must be without replacement within each epoch")
    sampler = _BalancedCellBatchSampler(
        strata,
        batch_size=batch_size,
        seed=seed,
        steps_per_epoch=int(config["steps_per_epoch"]),
    )
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_sampler=sampler,
        collate_fn=collate_fn,
    )
    selection_loader = torch.utils.data.DataLoader(
        selection_data,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    optimizer = torch.optim.AdamW(
        history_head.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    expected = {id(parameter) for parameter in history_head.parameters()}
    if optimized != expected:
        raise ContractError("optimizer parameters differ from HistoryBeliefHead parameters")
    trace: list[dict[str, Any]] = []
    for epoch in range(1, int(config["epochs"]) + 1):
        history_head.train()
        losses: list[float] = []
        correct = rows = 0
        for raw_batch in train_loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits, target, row_losses = _history_logits(history_head, batch)
            loss = row_losses.mean()
            if not bool(torch.isfinite(loss)):
                raise ContractError("HistoryBeliefHead produced a non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(history_head.parameters(), float(config["gradient_clip"]))
            optimizer.step()
            losses.extend(row_losses.detach().cpu().tolist())
            correct += int((logits.detach().argmax(dim=-1) == target).sum())
            rows += int(target.numel())
        if sampler.last_epoch_summary is None:
            raise ContractError("history sampler did not emit an epoch receipt")
        trace.append(
            {
                "epoch": epoch,
                "train": {
                    "rows_drawn": rows,
                    "cross_entropy": float(np.mean(losses)),
                    "accuracy": correct / rows,
                },
                "sampling": dict(sampler.last_epoch_summary),
                "selection": _history_metrics(
                    history_head,
                    selection_loader,
                    device=device,
                ),
            }
        )
    return {
        "fixed_epoch": int(config["epochs"]),
        "checkpoint_selection": "fixed_final_epoch",
        "optimizer_steps": int(config["epochs"]) * len(train_loader),
        "objective": "balanced_target_probe_order_delay_cross_entropy",
        "trace": trace,
    }


def _checkpoint(
    *,
    config: Mapping[str, Any],
    config_sha256: str,
    encoder_identity: Mapping[str, Any],
    seed: int,
    source: Mapping[str, Any],
    history_belief_head: HistoryBeliefHead,
) -> dict[str, Any]:
    predictor = source["predictor"]
    v32_belief_head = source["v32_belief_head"]
    dual_value = source["dual_value"]
    if not all(
        isinstance(module, nn.Module) for module in (predictor, v32_belief_head, dual_value)
    ):
        raise ContractError("external V3.2 source modules are malformed")
    history_config = _history_model_config(config)
    return {
        "checkpoint_schema": V33_CHECKPOINT_SCHEMA,
        "protocol_id": config["protocol_id"],
        "seed": seed,
        "scientific_config_sha256": config_sha256,
        "encoder_identity": dict(encoder_identity),
        "history_model_config": dict(history_config),
        "training_config": dict(config["training"]),
        "model_identity": architecture_identity(
            history_config,
            history_belief_head=history_belief_head,
            v32_belief_head=v32_belief_head,
            dual_value=dual_value,
            predictor=predictor,
        ),
        "checkpoint_selection": "fixed_final_registered_epoch",
        "external_v32_identity": dict(source["identity"]),
        "residual_scale": float(source["residual_scale"]),
        "predictor": _cpu_state_dict(predictor),
        "v32_belief_head": _cpu_state_dict(v32_belief_head),
        "dual_value": _cpu_state_dict(dual_value),
        "history_belief_head": _cpu_state_dict(history_belief_head),
    }


def train_all(
    *,
    device: str,
    output_dir: str | Path,
    v32_checkpoint_dir: str | Path,
    base: Path | None = None,
    feature_batch_size: int = 256,
) -> dict[str, Any]:
    """Train only HistoryBeliefHead for all fixed seeds."""

    from .data import HistoryBeliefDataset, verify_data
    from .encoder import encoder_identity_from_receipt, require_latent_receipt

    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    history_training = _history_training_config(config)
    if int(history_training["epochs"]) != 20:
        raise ContractError("V3.3 HistoryBeliefHead uses exactly 20 fixed epochs")
    verify_data(base=root, splits=("train", "selection"))
    receipt = require_latent_receipt(("train", "selection"), base=root)
    encoder_identity = encoder_identity_from_receipt(receipt)
    encoder_features = _encoder_feature_identity(encoder_identity)
    v32_grid = external_v32_grid(v32_checkpoint_dir, config)
    if any(
        identity["encoder_feature_identity"] != encoder_features for identity in v32_grid.values()
    ):
        raise ContractError("V3.3 latent encoder feature contract differs from V3.2")

    raw_train_data = HistoryBeliefDataset("train", base=root)
    raw_selection_data = HistoryBeliefDataset("selection", base=root)
    torch_device = torch.device(device)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    config_sha256 = _scientific_config_sha256(config)
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": config_sha256,
        "encoder_identity": encoder_identity,
        "dataset_rows": {
            "train": len(raw_train_data),
            "selection": len(raw_selection_data),
        },
        "trained_modules": ["history_belief_head"],
        "external_v3_2": "seed-matched predictor, belief head and dual value frozen",
        "external_v32_grid_identity": external_v32_grid_identity(v32_grid),
        "checkpoint_selection": "fixed final registered epoch; selection diagnostic only",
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
        before = {
            name: _state_dict_sha256(module.state_dict())
            for name, module in zip(
                ("predictor", "v32_belief_head", "dual_value"),
                source["modules"],
                strict=True,
            )
        }
        train_data = _FrozenFeatureDataset(
            raw_train_data,
            source["v32_belief_head"],
            device=torch_device,
            feature_batch_size=feature_batch_size,
        )
        selection_data = _FrozenFeatureDataset(
            raw_selection_data,
            source["v32_belief_head"],
            device=torch_device,
            feature_batch_size=feature_batch_size,
        )
        _seed_everything(seed + 1)
        history_head = HistoryBeliefHead(
            _history_model_config(config),
            successor_feature_dim=int(source["source_model_config"]["hidden_dim"]),
        ).to(torch_device)
        if {id(parameter) for parameter in history_head.parameters()} & {
            id(parameter) for module in source["modules"] for parameter in module.parameters()
        }:
            raise ContractError("HistoryBeliefHead shares parameters with V3.2")
        _seed_everything(seed + 101)
        training_report = _fit_history(
            history_head,
            train_data,
            selection_data,
            collate_fn=_collate_feature_history_batch,
            config=history_training,
            device=torch_device,
            seed=seed + 201,
        )
        history_head.eval().requires_grad_(False)
        after = {
            name: _state_dict_sha256(module.state_dict())
            for name, module in zip(
                ("predictor", "v32_belief_head", "dual_value"),
                source["modules"],
                strict=True,
            )
        }
        if after != before:
            raise ContractError("an external V3.2 module changed during V3.3 training")
        payload = _checkpoint(
            config=config,
            config_sha256=config_sha256,
            encoder_identity=encoder_identity,
            seed=seed,
            source=source,
            history_belief_head=history_head,
        )
        checkpoint_path = destination / f"seed_{seed}.pt"
        torch.save(payload, checkpoint_path)
        summary["seeds"][str(seed)] = {
            "checkpoint": str(checkpoint_path.resolve()),
            "external_v32_identity": dict(source["identity"]),
            "frozen_state_sha256_before": before,
            "frozen_state_sha256_after": after,
            "parameter_counts": {
                "history_belief_head": parameter_count(history_head),
                "external_v32_predictor": parameter_count(source["predictor"]),
                "external_v32_belief_head": parameter_count(source["v32_belief_head"]),
                "external_v32_dual_value": parameter_count(source["dual_value"]),
            },
            "frozen_feature_cache": {
                "train": train_data.precompute_report,
                "selection": selection_data.precompute_report,
                "feature_batch_size": feature_batch_size,
            },
            "history_training": training_report,
        }
    write_json(destination / "training_report.json", summary)
    return summary
