from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError as exc:  # pragma: no cover - server dependency
    raise RuntimeError("training requires PyTorch") from exc

from .common import (
    ContractError,
    package_root,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    sha256_tree,
    write_json,
)
from .config import ARMS, PROTOCOL_ID, load_config, scientific_config_sha256
from .data import verify_data_receipt
from .latent import LatentStore
from .modeling import (
    PrefixSample,
    SoftPrefixCausalLM,
    inject_lora,
    language_hidden_size,
    language_input_device,
    load_base_model,
    load_prompt,
)
from .projector import (
    build_projector,
    load_projector_checkpoint,
    save_projector_checkpoint,
)

FAMILY_MULTIPLICITY = {
    "scene_description": 1,
    "atomic_state": 3,
    "spatial_relation": 2,
    "transition": 2,
    "history_summary": 1,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _prompt(name: str) -> str:
    return load_prompt(package_root() / "prompts" / name)


def _prompt_sha256(name: str) -> str:
    return sha256_file(package_root() / "prompts" / name)


def _join_rows(
    public_path: Path, private_path: Path, *, key: str
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    public = read_jsonl(public_path)
    private = read_jsonl(private_path)
    public_by_id = {str(row.get(key)): row for row in public}
    private_by_id = {str(row.get(key)): row for row in private}
    if (
        len(public_by_id) != len(public)
        or len(private_by_id) != len(private)
        or set(public_by_id) != set(private_by_id)
    ):
        raise ContractError("training public/private join differs")
    return [
        (public_by_id[item_id], private_by_id[item_id])
        for item_id in sorted(public_by_id)
    ]


def load_alignment_samples(
    data_dir: str | Path,
    store: LatentStore,
    *,
    split: str,
    arm: str,
) -> list[PrefixSample]:
    if arm not in ARMS:
        raise ContractError(f"unknown alignment arm: {arm}")
    root = Path(data_dir)
    rows = _join_rows(
        root / "public" / f"alignment_{split}.jsonl",
        root / "private" / f"alignment_targets_{split}.jsonl",
        key="pair_id",
    )
    system = _prompt("alignment_system.txt")
    result: list[PrefixSample] = []
    for task, private in rows:
        family = str(task["family"])
        evidence = task["evidence"]
        result.append(
            PrefixSample(
                sample_id=str(task["pair_id"]),
                system_prompt=system,
                question=str(task["questions"][arm]),
                frames=tuple(store.load(str(value)) for value in evidence["frame_ids"]),
                actions=tuple(str(value) for value in evidence["actions"]),
                frame_indices=tuple(int(value) for value in evidence["frame_indices"]),
                incoming_actions=tuple(
                    str(value) for value in evidence["incoming_actions"]
                ),
                target_text=str(private["targets"][arm]),
                example_weight=9.0 / (5.0 * FAMILY_MULTIPLICITY[family]),
            )
        )
    return result


def load_rule_samples(
    data_dir: str | Path,
    store: LatentStore,
    *,
    split: str,
) -> list[PrefixSample]:
    root = Path(data_dir)
    rows = _join_rows(
        root / "public" / f"rule_{split}.jsonl",
        root / "private" / f"rule_targets_{split}.jsonl",
        key="sample_id",
    )
    system = _prompt("rule_inference.txt")
    question = "Infer the two-field hidden switch-door rule."
    return [
        PrefixSample(
            sample_id=str(task["sample_id"]),
            system_prompt=system,
            question=question,
            frames=tuple(
                store.load(str(value)) for value in task["history"]["frame_ids"]
            ),
            actions=tuple(str(value) for value in task["history"]["actions"]),
            target_text=str(private["target_text"]),
        )
        for task, private in rows
    ]


def _batches(
    samples: Sequence[PrefixSample],
    *,
    micro_batch_size: int,
    seed: int,
    epochs: int,
) -> tuple[list[list[PrefixSample]], str]:
    if micro_batch_size <= 0 or epochs <= 0:
        raise ContractError("batch size and epochs must be positive")
    by_id = {sample.sample_id: sample for sample in samples}
    if len(by_id) != len(samples):
        raise ContractError("training sample IDs are duplicated")
    schedule: list[str] = []
    batches: list[list[PrefixSample]] = []
    base = sorted(by_id)
    for epoch in range(epochs):
        order = list(base)
        random.Random(seed + epoch * 1_000_003).shuffle(order)
        schedule.extend(order)
        for start in range(0, len(order), micro_batch_size):
            batches.append(
                [by_id[item] for item in order[start : start + micro_batch_size]]
            )
    return batches, sha256_json(schedule)


def _optimizer_and_scheduler(
    parameters: Sequence[Any],
    *,
    learning_rate: float,
    weight_decay: float,
    optimizer_steps: int,
    warmup_ratio: float,
) -> tuple[Any, Any]:
    optimizer = torch.optim.AdamW(
        list(parameters), lr=learning_rate, weight_decay=weight_decay
    )
    warmup = round(optimizer_steps * warmup_ratio)

    def scale(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, optimizer_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _validate_effective_batch(
    *,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    data_parallel_replicas: int,
    expected: int,
) -> None:
    if data_parallel_replicas != 1:
        raise ContractError(
            "the reference loop has one optimizer stream; a real distributed "
            "adapter must shard data and aggregate gradients before attesting "
            "multiple data-parallel replicas"
        )
    actual = micro_batch_size * gradient_accumulation_steps * data_parallel_replicas
    if actual != expected:
        raise ContractError(
            f"effective batch differs: {actual} != {expected}; adapt micro/accum/replicas"
        )


def _train_loop(
    model: SoftPrefixCausalLM,
    samples: Sequence[PrefixSample],
    parameters: Sequence[Any],
    *,
    stage: str,
    epochs: int,
    seed: int,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
) -> dict[str, Any]:
    batches, schedule_sha256 = _batches(
        samples,
        micro_batch_size=micro_batch_size,
        seed=seed,
        epochs=epochs,
    )
    optimizer_steps = math.ceil(len(batches) / gradient_accumulation_steps)
    optimizer, scheduler = _optimizer_and_scheduler(
        parameters,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        optimizer_steps=optimizer_steps,
        warmup_ratio=warmup_ratio,
    )
    optimizer.zero_grad(set_to_none=True)
    target_tokens_per_epoch = 0
    for sample in samples:
        if sample.target_text is None:
            raise ContractError("training sample lacks target_text")
        target_tokens_per_epoch += len(model._target_ids(sample.target_text))
    total_loss = 0.0
    completed = 0
    for batch_index, batch in enumerate(batches):
        loss = (
            model.per_example_nll(batch)
            if stage == "alignment"
            else model.semantic_rule_nll(batch)
        )
        (loss / gradient_accumulation_steps).backward()
        total_loss += float(loss.detach().cpu())
        is_boundary = (batch_index + 1) % gradient_accumulation_steps == 0
        if is_boundary or batch_index + 1 == len(batches):
            if any(
                parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                for parameter in parameters
            ):
                raise ContractError("training produced a non-finite gradient")
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            if any(not torch.isfinite(parameter).all() for parameter in parameters):
                raise ContractError("training produced a non-finite parameter")
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            completed += 1
    if completed != optimizer_steps:
        raise AssertionError("optimizer step accounting drifted")
    return {
        "stage": stage,
        "epochs": epochs,
        "examples": len(samples),
        "micro_batches": len(batches),
        "optimizer_steps": completed,
        "mean_micro_batch_loss": total_loss / max(1, len(batches)),
        "schedule_sha256": schedule_sha256,
        "target_tokens_per_epoch": target_tokens_per_epoch,
        "target_token_presentations": target_tokens_per_epoch * epochs,
    }


def _load_runtime(path: str | Path) -> dict[str, Any]:
    return read_json(path)


def _enable_only_lora_dropout(base: Any, *, expected_dropout: float) -> tuple[str, ...]:
    """Keep the frozen language backbone deterministic while training LoRA."""

    base.eval()
    active: list[str] = []
    for name, module in base.named_modules():
        if "lora_dropout" in name.lower():
            module.train()
            active.append(name)
    if expected_dropout > 0 and not active:
        raise ContractError("LoRA recipe exposes no LoRA dropout module")
    return tuple(sorted(set(active)))


def train_alignment(
    *,
    config_path: str | Path,
    runtime_path: str | Path,
    upstream_data: str | Path,
    data_dir: str | Path,
    latent_dir: str | Path,
    arm: str,
    seed: int,
    initial_projector_path: str | Path,
    output_dir: str | Path,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    data_parallel_replicas: int = 1,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    if (
        arm not in ARMS
        or seed not in cfg["alignment_training"]["paired_training_seeds"]
    ):
        raise ContractError("alignment arm or seed is not registered")
    receipt = verify_data_receipt(data_dir, cfg)
    if receipt.get("formal") is not True:
        raise ContractError("formal training requires formal prepared data")
    runtime = _load_runtime(runtime_path)
    model, tokenizer = load_base_model(cfg, runtime)
    hidden = language_hidden_size(model)
    projector = build_projector(cfg, hidden).to(language_input_device(model))
    initial_meta = load_projector_checkpoint(projector, initial_projector_path)
    if not (
        initial_meta.get("alignment_target") == "three_field_state_json"
        or (
            initial_meta.get("stage") == "a"
            and initial_meta.get("state_prealignment") is True
        )
    ):
        raise ContractError(
            "initial projector is not attested as a three-field aligned P0"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in projector.parameters():
        parameter.requires_grad_(True)
    model.eval()
    projector.train()
    soft_model = SoftPrefixCausalLM(
        base_model=model,
        tokenizer=tokenizer,
        projector=projector,
        enable_thinking=bool(cfg["language_model"]["thinking"]),
    )
    set_seed(seed)
    store = LatentStore(upstream_data, data_dir, latent_dir, cfg)
    samples = load_alignment_samples(data_dir, store, split="train", arm=arm)
    item = cfg["alignment_training"]
    _validate_effective_batch(
        micro_batch_size=micro_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        data_parallel_replicas=data_parallel_replicas,
        expected=int(item["global_effective_batch_size"]),
    )
    parameters = [
        parameter for parameter in projector.parameters() if parameter.requires_grad
    ]
    train_report = _train_loop(
        soft_model,
        samples,
        parameters,
        stage="alignment",
        epochs=int(item["epochs"]),
        seed=seed,
        micro_batch_size=micro_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=float(item["projector_learning_rate"]),
        weight_decay=float(item["weight_decay"]),
        warmup_ratio=float(item["warmup_ratio"]),
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "stage": "alignment",
        "arm": arm,
        "seed": seed,
        "scientific_config_sha256": scientific_config_sha256(cfg),
        "data_receipt_sha256": sha256_file(Path(data_dir) / "data_receipt.json"),
        "latent_identity": store.identity,
        "system_prompt_sha256": _prompt_sha256("alignment_system.txt"),
        "initial_projector_sha256": initial_meta["artifact_sha256"],
        "initial_projector_metadata": initial_meta,
        "training": train_report,
    }
    checkpoint_meta = save_projector_checkpoint(
        projector, output / "projector.pt", meta
    )
    final = {**meta, "projector_artifact_sha256": checkpoint_meta["artifact_sha256"]}
    write_json(output / "training_meta.json", final)
    return final


def train_rule_sft(
    *,
    config_path: str | Path,
    runtime_path: str | Path,
    upstream_data: str | Path,
    data_dir: str | Path,
    latent_dir: str | Path,
    aligned_projector_path: str | Path,
    arm: str,
    seed: int,
    output_dir: str | Path,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    data_parallel_replicas: int = 1,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    if (
        arm not in ARMS
        or seed not in cfg["alignment_training"]["paired_training_seeds"]
    ):
        raise ContractError("rule-SFT arm or seed is not registered")
    receipt = verify_data_receipt(data_dir, cfg)
    if receipt.get("formal") is not True:
        raise ContractError("formal rule SFT requires formal prepared data")
    data_receipt_sha256 = sha256_file(Path(data_dir) / "data_receipt.json")
    store = LatentStore(upstream_data, data_dir, latent_dir, cfg)
    runtime = _load_runtime(runtime_path)
    base, tokenizer = load_base_model(cfg, runtime)
    projector = build_projector(cfg, language_hidden_size(base)).to(
        language_input_device(base)
    )
    aligned_meta = load_projector_checkpoint(
        projector, aligned_projector_path, expected_stage="alignment"
    )
    if (
        aligned_meta.get("arm") != arm
        or aligned_meta.get("seed") != seed
        or aligned_meta.get("scientific_config_sha256") != scientific_config_sha256(cfg)
        or aligned_meta.get("data_receipt_sha256") != data_receipt_sha256
        or aligned_meta.get("latent_identity") != store.identity
        or aligned_meta.get("system_prompt_sha256")
        != _prompt_sha256("alignment_system.txt")
    ):
        raise ContractError("aligned projector arm/seed differs")
    for parameter in projector.parameters():
        parameter.requires_grad_(False)
    set_seed(seed)
    base = inject_lora(base, cfg)
    for name, parameter in base.named_parameters():
        parameter.requires_grad_("lora_" in name.lower())
    active_lora_dropout = _enable_only_lora_dropout(
        base, expected_dropout=float(cfg["rule_sft"]["lora"]["dropout"])
    )
    projector.eval()
    soft_model = SoftPrefixCausalLM(
        base_model=base,
        tokenizer=tokenizer,
        projector=projector,
        enable_thinking=bool(cfg["language_model"]["thinking"]),
    )
    # Reset again after arm-specific checkpoint loading and LoRA construction so
    # paired arms start the stochastic training stream at the same point.
    set_seed(seed)
    samples = load_rule_samples(data_dir, store, split="train")
    item = cfg["rule_sft"]
    _validate_effective_batch(
        micro_batch_size=micro_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        data_parallel_replicas=data_parallel_replicas,
        expected=int(item["global_effective_batch_size"]),
    )
    parameters = [
        parameter for parameter in base.parameters() if parameter.requires_grad
    ]
    if not parameters or any(
        parameter.requires_grad for parameter in projector.parameters()
    ):
        raise ContractError("rule SFT trainable scope differs")
    report = _train_loop(
        soft_model,
        samples,
        parameters,
        stage="rule_sft",
        epochs=int(item["epochs"]),
        seed=seed,
        micro_batch_size=micro_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=float(item["learning_rate"]),
        weight_decay=float(item["weight_decay"]),
        warmup_ratio=float(item["warmup_ratio"]),
    )
    output = Path(output_dir)
    lora_dir = output / "lora"
    output.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(lora_dir)
    meta = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "stage": "rule_sft",
        "arm": arm,
        "seed": seed,
        "scientific_config_sha256": scientific_config_sha256(cfg),
        "data_receipt_sha256": data_receipt_sha256,
        "latent_identity": store.identity,
        "system_prompt_sha256": _prompt_sha256("rule_inference.txt"),
        "aligned_projector_sha256": aligned_meta["artifact_sha256"],
        "aligned_initial_projector_sha256": aligned_meta["initial_projector_sha256"],
        "training": report,
        "active_lora_dropout_modules_sha256": sha256_json(active_lora_dropout),
        "active_lora_dropout_module_count": len(active_lora_dropout),
        "lora_artifact_sha256": sha256_tree(lora_dir),
    }
    write_json(output / "training_meta.json", meta)
    return meta
