"""Three-epoch matched projector+LoRA reference training for J8."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import PROTOCOL_ID, TRAINING_EPOCHS, ContractError, require_arm
from .common import sha256_json
from .config import load_config, load_system_prompt
from .datasets import NpyLatentStore, PolicyExampleFactory, load_registered_decision_records
from .modeling import (
    audit_trainable_scope,
    build_policy_model,
    read_json,
    save_policy_checkpoint,
    set_seed,
    sha256_file,
    write_json,
)


def _latent_store(
    source: str | Path,
    config: Mapping[str, Any],
    *,
    data_dir: str | Path,
    encoder_attestation_path: str | Path,
    config_path: str | Path,
    split: str,
) -> NpyLatentStore:
    """Open a formal cache only after binding it to J8 source PNGs."""

    encoder = config.get("encoder")
    if not isinstance(encoder, Mapping):
        raise ContractError("config lacks the frozen encoder contract")
    fields = {
        key: encoder.get(key)
        for key in (
            "model_id",
            "source_commit",
            "checkpoint_sha256",
            "pool_grid",
            "latent_shape",
            "preprocessing",
        )
    }
    from .latents import audit_latent_cache

    audit = audit_latent_cache(
        data_dir,
        source,
        encoder_attestation_path,
        config_path=config_path,
        splits=(split,),
    )
    store = NpyLatentStore(
        source,
        expected_encoder_identity_sha256=sha256_json(fields),
    )
    if store.identity.get("manifest_sha256") != audit.get("manifest_sha256"):
        raise ContractError("latent store identity differs from its live source audit")
    return store


def _schedule(records: Sequence[Any], *, seed: int) -> list[list[int]]:
    """Make a deterministic root-blocked order shared exactly by both arms."""

    by_root: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_root[record.root_id].append(index)
    result: list[list[int]] = []
    for epoch in range(TRAINING_EPOCHS):
        rng = random.Random(seed + epoch)
        roots = sorted(by_root)
        rng.shuffle(roots)
        epoch_indices: list[int] = []
        for root in roots:
            values = list(by_root[root])
            rng.shuffle(values)
            epoch_indices.extend(values)
        if sorted(epoch_indices) != list(range(len(records))):
            raise ContractError("training schedule does not contain every record exactly once")
        result.append(epoch_indices)
    return result


def _schedule_sha256(schedule: Sequence[Sequence[int]]) -> str:
    payload = json.dumps(schedule, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _root_weights(records: Sequence[Any]) -> list[float]:
    counts = Counter(record.root_id for record in records)
    if not counts:
        raise ContractError("training records are empty")
    normalizer = len(records) / len(counts)
    weights = [normalizer / counts[record.root_id] for record in records]
    if not math.isclose(sum(weights) / len(weights), 1.0, rel_tol=1e-10):
        raise ContractError("root weights do not have global mean one")
    return weights


def _load_factory(
    *,
    arm: str,
    latent_store: NpyLatentStore,
    system_prompt: str,
    runtime: Mapping[str, Any],
    config: Mapping[str, Any],
    predictor_checkpoint: str | Path | None,
    model_device: Any,
) -> tuple[PolicyExampleFactory, dict[str, Any] | None]:
    arm = require_arm(arm)
    if latent_store.identity.get("mode") != "manifest":
        raise ContractError("formal J8 execution requires a content-bound latent manifest")
    if arm == "current_repeat":
        return (
            PolicyExampleFactory(
                arm=arm,
                latent_store=latent_store,
                system_prompt=system_prompt,
            ),
            None,
        )
    if predictor_checkpoint is None:
        raise ContractError("predicted arm requires --predictor-checkpoint")
    from .predictor_model import load_frozen_predictor

    predictor_config = config.get("predictor", {})
    architecture = predictor_config.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ContractError("config predictor.architecture is required")
    predictor_device = runtime.get("predictor_device")
    if predictor_device in {None, "auto"}:
        predictor_device = model_device
    predictor, identity = load_frozen_predictor(
        predictor_checkpoint,
        architecture,
        device=predictor_device,
        expected_sha256=predictor_config.get("checkpoint_sha256"),
        expected_seed=(int(predictor_config["seed"]) if "seed" in predictor_config else None),
        expected_parameter_count=(
            int(predictor_config["parameter_count"])
            if "parameter_count" in predictor_config
            else None
        ),
        expected_protocol_id=predictor_config.get("protocol_id"),
    )
    return (
        PolicyExampleFactory(
            arm=arm,
            latent_store=latent_store,
            system_prompt=system_prompt,
            predictor=predictor,
            predictor_residual_scale=float(identity["residual_scale"]),
            device=predictor_device,
        ),
        identity,
    )


def _optimizer_and_scheduler(
    model: Any,
    *,
    config: Mapping[str, Any],
    total_steps: int,
    torch: Any,
) -> tuple[Any, Any]:
    training = config.get("training", {})
    projector_parameters = [
        parameter for parameter in model.projector.parameters() if parameter.requires_grad
    ]
    lora_parameters = [
        parameter
        for name, parameter in model.base_model.named_parameters()
        if parameter.requires_grad and "lora_" in name.lower()
    ]
    if not projector_parameters or not lora_parameters:
        raise ContractError("training requires both projector and rank-16 LoRA parameters")
    optimizer = torch.optim.AdamW(
        [
            {
                "params": projector_parameters,
                "lr": float(training.get("projector_learning_rate", 1e-4)),
            },
            {
                "params": lora_parameters,
                "lr": float(training.get("lora_learning_rate", 2e-5)),
            },
        ],
        weight_decay=float(training.get("weight_decay", 0.01)),
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    warmup_steps = math.ceil(total_steps * float(training.get("warmup_ratio", 0.03)))

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _batch_contract(
    runtime: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[int, int, int]:
    expected_global = int(config.get("training", {}).get("global_batch_size", 8))
    micro_raw = runtime.get("micro_batch_size")
    micro = int(1 if micro_raw is None else micro_raw)
    accumulation_raw = runtime.get("gradient_accumulation_steps")
    accumulation = int(
        expected_global // max(1, micro) if accumulation_raw is None else accumulation_raw
    )
    if min(expected_global, micro, accumulation) <= 0:
        raise ContractError("batch sizes and accumulation must be positive")
    if micro * accumulation != expected_global:
        raise ContractError(
            "reference loop requires micro_batch_size × gradient_accumulation_steps "
            "to equal the registered global batch; a distributed replacement may "
            "adapt local values while preserving that global batch"
        )
    return expected_global, micro, accumulation


def train_reference(
    *,
    arm: str,
    data_dir: str | Path,
    records_path: str | Path,
    latent_source: str | Path,
    encoder_attestation_path: str | Path,
    runtime_path: str | Path,
    config_path: str | Path,
    system_prompt_path: str | Path,
    j6_projector_checkpoint: str | Path,
    output_dir: str | Path,
    seed: int,
    predictor_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Train exactly three epochs; no development or performance selection."""

    arm = require_arm(arm)
    config = load_config(config_path)
    runtime = read_json(runtime_path)
    registered_seeds = tuple(
        int(value) for value in config.get("training", {}).get("paired_training_seeds", ())
    )
    if registered_seeds and seed not in registered_seeds:
        raise ContractError(f"training seed is not registered: {seed}")
    data_config = config["data"]
    from .data import audit_training_records

    record_audit = audit_training_records(data_dir, records_path, split="train")
    records = load_registered_decision_records(
        records_path,
        split="train",
        expected_roots=int(data_config["root_counts"]["train"]),
        decisions_per_root=int(data_config["training_decisions_per_root"]),
    )
    system_prompt = load_system_prompt(config, system_prompt_path)
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("J8 training requires PyTorch") from exc
    set_seed(seed, torch)
    model, model_identity = build_policy_model(
        runtime=runtime,
        config=config,
        j6_projector_checkpoint=j6_projector_checkpoint,
        trainable=True,
    )
    factory, predictor_identity = _load_factory(
        arm=arm,
        latent_store=_latent_store(
            latent_source,
            config,
            data_dir=data_dir,
            encoder_attestation_path=encoder_attestation_path,
            config_path=config_path,
            split="train",
        ),
        system_prompt=system_prompt,
        runtime=runtime,
        config=config,
        predictor_checkpoint=predictor_checkpoint,
        model_device=model_identity["input_device"],
    )
    # Predictor construction exists only in one arm and may advance the global RNG.
    # Reset after every arm-specific artifact is loaded so LoRA dropout and all later
    # stochastic training operations use the same paired stream for a registered seed.
    set_seed(seed, torch)
    schedule = _schedule(records, seed=seed)
    weights = _root_weights(records)
    global_batch, micro_batch, accumulation = _batch_contract(runtime, config)
    steps_per_epoch = math.ceil(len(records) / global_batch)
    total_steps = TRAINING_EPOCHS * steps_per_epoch
    optimizer, scheduler = _optimizer_and_scheduler(
        model, config=config, total_steps=total_steps, torch=torch
    )
    optimizer.zero_grad(set_to_none=True)
    optimizer_steps = 0
    losses: list[float] = []
    for epoch_indices in schedule:
        for micro_step, start in enumerate(range(0, len(epoch_indices), micro_batch), start=1):
            indices = epoch_indices[start : start + micro_batch]
            samples = [factory.build(records[index]) for index in indices]
            loss = model.loss(samples, sample_weights=[weights[index] for index in indices])
            if not torch.isfinite(loss):
                raise ContractError("training loss is non-finite")
            (loss / accumulation).backward()
            losses.append(float(loss.detach().float().cpu()))
            is_last = start + micro_batch >= len(epoch_indices)
            if micro_step % accumulation == 0 or is_last:
                max_norm = float(config.get("training", {}).get("max_grad_norm", 1.0))
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    max_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
    if optimizer_steps != total_steps:
        raise ContractError(f"optimizer step count differs: {optimizer_steps} != {total_steps}")
    scope = audit_trainable_scope(model)
    micro_batches_per_epoch = math.ceil(len(records) / micro_batch)
    metadata = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "arm": arm,
        "seed": int(seed),
        "epochs": TRAINING_EPOCHS,
        "records": len(records),
        "roots": len({record.root_id for record in records}),
        "global_batch_size": global_batch,
        "optimizer_steps": optimizer_steps,
        "training_schedule_sha256": _schedule_sha256(schedule),
        "records_sha256": sha256_file(records_path),
        "data_receipt_sha256": record_audit["data_receipt_sha256"],
        "config_sha256": sha256_file(config_path),
        "system_prompt_sha256": sha256_file(system_prompt_path),
        "latent_source_identity": factory.latent_store.identity,
        "model": model_identity,
        "predictor": predictor_identity,
        "paired_training_rng_reset_after_all_arm_specific_loading": True,
        "trainable_scope": scope,
        "final_mean_loss": sum(losses[-micro_batches_per_epoch:])
        / len(losses[-micro_batches_per_epoch:]),
        "performance_gate": None,
    }
    output = save_policy_checkpoint(model, output_dir, metadata=metadata)
    write_json(output / "training_schedule.json", {"epochs": schedule})
    return read_json(output / "training_meta.json")


def preflight_reference(
    *,
    arm: str,
    data_dir: str | Path,
    records_path: str | Path,
    latent_source: str | Path,
    encoder_attestation_path: str | Path,
    runtime_path: str | Path,
    config_path: str | Path,
    system_prompt_path: str | Path,
    j6_projector_checkpoint: str | Path,
    output_dir: str | Path,
    seed: int,
    predictor_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """One-sample forward/backward/save/reload interface check, not a score gate."""

    arm = require_arm(arm)
    config = load_config(config_path)
    runtime = read_json(runtime_path)
    data_config = config["data"]
    from .data import audit_training_records

    record_audit = audit_training_records(data_dir, records_path, split="preflight")
    records = load_registered_decision_records(
        records_path,
        split="preflight",
        expected_roots=int(data_config["root_counts"]["preflight"]),
        decisions_per_root=int(data_config["training_decisions_per_root"]),
    )
    record = records[0]
    system_prompt = load_system_prompt(config, system_prompt_path)
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("J8 preflight requires PyTorch") from exc
    set_seed(seed, torch)
    model, model_identity = build_policy_model(
        runtime=runtime,
        config=config,
        j6_projector_checkpoint=j6_projector_checkpoint,
        trainable=True,
    )
    factory, predictor_identity = _load_factory(
        arm=arm,
        latent_store=_latent_store(
            latent_source,
            config,
            data_dir=data_dir,
            encoder_attestation_path=encoder_attestation_path,
            config_path=config_path,
            split="preflight",
        ),
        system_prompt=system_prompt,
        runtime=runtime,
        config=config,
        predictor_checkpoint=predictor_checkpoint,
        model_device=model_identity["input_device"],
    )
    set_seed(seed, torch)
    sample = factory.build(record)
    loss = model.loss([sample], sample_weights=[1.0])
    loss.backward()
    scope = audit_trainable_scope(model)
    finite_gradients = all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    if not finite_gradients:
        raise ContractError("preflight produced non-finite trainable gradients")
    output = Path(output_dir)
    metadata = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "arm": arm,
        "seed": int(seed),
        "epochs": 0,
        "micro_loss": float(loss.detach().float().cpu()),
        "model": model_identity,
        "predictor": predictor_identity,
        "paired_training_rng_reset_after_all_arm_specific_loading": True,
        "trainable_scope": scope,
        "records_sha256": record_audit["records_sha256"],
        "data_receipt_sha256": record_audit["data_receipt_sha256"],
        "config_sha256": sha256_file(config_path),
        "system_prompt_sha256": sha256_file(system_prompt_path),
        "latent_source_identity": factory.latent_store.identity,
        "performance_gate": None,
        "purpose": "interface_validity_only",
    }
    save_policy_checkpoint(model, output, metadata=metadata)
    metadata = read_json(output / "training_meta.json")
    del loss, model
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    reloaded, _ = build_policy_model(
        runtime=runtime,
        config=config,
        j6_projector_checkpoint=j6_projector_checkpoint,
        trainable=False,
        policy_checkpoint=output,
    )
    scores = reloaded.score_candidates(factory.build(record))
    if len(scores) != 5 or not all(math.isfinite(score) for score in scores):
        raise ContractError("reloaded preflight model did not return five finite scores")
    result = {
        **metadata,
        "reload_candidate_scores_finite": True,
        "reload_candidates": 5,
    }
    write_json(output / "preflight_report.json", result)
    return result


__all__ = ["preflight_reference", "train_reference"]
