from __future__ import annotations

import math
import importlib
from pathlib import Path
import random
from typing import Any, Mapping, Sequence
import uuid

from .common import ContractError, read_json, sha256_file, write_json
from .config import load_config
from .datasets import load_rule_examples, load_state_examples
from .latent import input_artifact_identity
from .model_io import (
    audit_trainable_scope,
    discover_language_linear_targets,
    inject_lora,
    load_base_model,
    model_source_identity,
)
from .projector import LatentResamplerProjector
from .selection import validate_frozen_selection
from .soft_prefix import SoftPrefixCausalLM


def set_seed(seed: int, torch: Any) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _input_device(model: Any) -> Any:
    embeddings = model.get_input_embeddings()
    weight = getattr(embeddings, "weight", None)
    if weight is not None and weight.device.type != "meta":
        return weight.device
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise ContractError("could not locate a concrete model input device")


def build_soft_model(
    runtime: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    recipe: str,
    trainable: bool,
    projector_checkpoint: str | Path | None = None,
    lora_checkpoint: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    if recipe not in {"projector_only", "projector_plus_lora"}:
        raise ContractError(f"unsupported recipe: {recipe}")
    torch, peft, base_model, tokenizer = load_base_model(runtime, config)
    target_audit: dict[str, Any] | None = None
    if recipe == "projector_plus_lora":
        target_audit = discover_language_linear_targets(base_model)
        if lora_checkpoint is None:
            base_model = inject_lora(
                base_model,
                target_modules=target_audit["target_modules"],
                config=config,
            )
        else:
            base_model = peft.PeftModel.from_pretrained(
                base_model, str(lora_checkpoint), is_trainable=trainable
            )
    for name, parameter in base_model.named_parameters():
        parameter.requires_grad_(
            trainable and recipe == "projector_plus_lora" and "lora_" in name.lower()
        )
    embeddings = base_model.get_input_embeddings()
    hidden_size = int(embeddings.weight.shape[-1])
    projector_config = config["projector"]
    projector = LatentResamplerProjector(
        latent_dim=int(projector_config["input_dim"]),
        llm_hidden_size=hidden_size,
        soft_tokens_per_frame=int(projector_config["soft_tokens_per_frame"]),
        attention_heads=int(projector_config["resampler_heads"]),
        mlp_width=int(projector_config["mlp_width"]),
        dropout=float(projector_config["dropout"]),
    )
    device = _input_device(base_model)
    # Keep randomly initialized bridge parameters and AdamW moments in FP32.
    # SoftPrefixCausalLM casts only the emitted soft tokens to the LLM dtype.
    projector.to(device=device, dtype=torch.float32)
    if projector_checkpoint is not None:
        state = torch.load(projector_checkpoint, map_location="cpu", weights_only=True)
        result = projector.load_state_dict(state, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise ContractError("projector checkpoint did not strictly load")
    for parameter in projector.parameters():
        parameter.requires_grad_(trainable)
    model = SoftPrefixCausalLM(
        base_model=base_model,
        tokenizer=tokenizer,
        projector=projector,
    )
    if trainable:
        scope = audit_trainable_scope(model)
    else:
        model.eval()
        scope = {
            "trainable_parameter_names": [],
            "trainable_parameter_count": 0,
        }
    return model, {
        "model_id": config["language_model"]["model_id"],
        "model_revision": config["language_model"]["revision"],
        "runtime_model_source": str(
            runtime.get("model_path_or_id", config["language_model"]["model_id"])
        ),
        "source_identity": model_source_identity(runtime, config),
        "starting_adapter": None,
        "hidden_size": hidden_size,
        "projector_parameter_dtype": str(next(projector.parameters()).dtype),
        "device": str(device),
        "recipe": recipe,
        "language_target_audit": target_audit,
        "trainable_scope": scope,
    }


def _effective_batch(
    runtime: Mapping[str, Any], expected: int
) -> tuple[int, int]:
    """Validate the unwrapped reference loop's local effective batch.

    A server may replace this loop with DDP/FSDP/DeepSpeed and divide the
    accumulation count by its actual data-parallel world size.  That is an
    environment adaptation, not a scientific restriction in this package.
    """

    micro = int(runtime.get("micro_batch_size", 1))
    accumulation = int(
        runtime.get(
            "gradient_accumulation_steps",
            expected // max(1, micro),
        )
    )
    if min(micro, accumulation) <= 0:
        raise ContractError("batch components must be positive")
    if micro * accumulation != expected:
        raise ContractError(
            "the unwrapped reference loop requires microbatch × accumulation "
            f"to equal {expected}; a distributed server adaptation must instead "
            "preserve that registered global batch across all workers"
        )
    return micro, accumulation


def _optimizer_and_scheduler(
    model: Any,
    *,
    stage: str,
    total_steps: int,
    config: Mapping[str, Any],
    torch: Any,
) -> tuple[Any, Any]:
    training = config["training"]
    stage_config = (
        training["stage_a_alignment"]
        if stage == "stage_a"
        else training["stage_b_rule_sft"]
    )
    projector_parameters = [
        parameter for parameter in model.projector.parameters() if parameter.requires_grad
    ]
    if not projector_parameters:
        raise ContractError("projector is not trainable")
    groups = [
        {
            "params": projector_parameters,
            "lr": float(
                stage_config.get("learning_rate", stage_config.get("projector_learning_rate"))
            ),
        }
    ]
    lora_parameters = [
        parameter
        for name, parameter in model.base_model.named_parameters()
        if parameter.requires_grad and "lora_" in name.lower()
    ]
    if lora_parameters:
        groups.append(
            {
                "params": lora_parameters,
                "lr": float(stage_config["lora_learning_rate"]),
            }
        )
    optimizer = torch.optim.AdamW(
        groups,
        weight_decay=float(stage_config["weight_decay"]),
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    warmup = int(math.ceil(total_steps * float(training["warmup_ratio"])))

    def factor(step: int) -> float:
        if warmup and step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    return optimizer, scheduler


def _save_checkpoint(
    model: Any,
    output: Path,
    *,
    metadata: Mapping[str, Any],
) -> None:
    if output.exists() and any(output.iterdir()):
        raise ContractError(f"refusing to overwrite a non-empty checkpoint: {output}")
    output.mkdir(parents=True, exist_ok=True)
    import torch

    torch.save(model.projector.state_dict(), output / "projector.pt")
    if any("lora_" in name.lower() for name, _ in model.base_model.named_parameters()):
        model.base_model.save_pretrained(output / "lora")
    write_json(output / "training_meta.json", dict(metadata))


def train_reference(
    *,
    stage: str,
    recipe: str,
    data_dir: str | Path,
    latent_dir: str | Path,
    runtime_path: str | Path,
    output_dir: str | Path,
    splits: Sequence[str],
    epochs: int,
    seed: int,
    projector_checkpoint: str | Path | None = None,
    save_epochs: Sequence[int] | None = None,
    selection_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    if stage not in {"stage_a", "stage_b"}:
        raise ContractError("stage must be stage_a or stage_b")
    if epochs <= 0:
        raise ContractError("epochs must be positive")
    config = load_config(config_path)
    runtime = read_json(runtime_path)
    split_list = list(splits)
    if split_list not in (["train"], ["train", "dev"]):
        raise ContractError(
            "training splits must be exactly train (development) or train+dev "
            "after selection; confirmation can never enter training"
        )
    input_identity = input_artifact_identity(data_dir, latent_dir, config)
    selected: Mapping[str, Any] | None = None
    if split_list == ["train", "dev"]:
        if selection_path is None:
            raise ContractError("final training requires frozen selection.json")
        selection = read_json(selection_path)
        selected = validate_frozen_selection(selection, config)
        if selection.get("input_artifact_identity") != input_identity:
            raise ContractError("final training data/latent differs from development")
    expected_seed = (
        int(config["training"]["selection_seed"])
        if split_list == ["train"]
        else None
    )
    if expected_seed is not None and seed != expected_seed:
        raise ContractError("development training must use the registered selection seed")
    if split_list == ["train", "dev"] and seed not in config["training"][
        "final_training"
    ]["training_seeds"]:
        raise ContractError("final training seed is not registered")
    if stage == "stage_a" and recipe != "projector_only":
        raise ContractError("Stage A trains the projector only")
    if stage == "stage_a":
        if epochs != int(config["training"]["stage_a_alignment"]["epochs"]):
            raise ContractError("Stage A epoch count differs from the registered value")
        examples = [item.prefix_sample() for item in load_state_examples(
            data_dir, latent_dir, splits=splits
        )]
        stage_config = config["training"]["stage_a_alignment"]
    else:
        if projector_checkpoint is None:
            raise ContractError("Stage B must initialize from a Stage A projector")
        if epochs != int(
            config["training"]["stage_b_rule_sft"]["trajectory_horizon_epochs"]
        ):
            raise ContractError("Stage B must use the registered five-epoch trajectory")
        if selected is not None and selected.get("recipe") != recipe:
            raise ContractError("final Stage B recipe differs from development selection")
        projector_path = Path(projector_checkpoint)
        alignment_meta = read_json(projector_path.parent / "training_meta.json")
        if (
            alignment_meta.get("protocol_id") != config["protocol_id"]
            or alignment_meta.get("stage") != "stage_a"
            or alignment_meta.get("recipe") != "projector_only"
            or alignment_meta.get("seed") != seed
            or alignment_meta.get("epochs")
            != int(config["training"]["stage_a_alignment"]["epochs"])
            or alignment_meta.get("splits") != split_list
            or alignment_meta.get("input_artifact_identity") != input_identity
        ):
            raise ContractError("Stage A checkpoint metadata differs from Stage B")
        examples = [item.prefix_sample() for item in load_rule_examples(
            data_dir, latent_dir, splits=splits
        )]
        stage_config = config["training"]["stage_b_rule_sft"]
    expected_examples = (
        (
            int(config["data"]["alignment_unique_frame_counts"]["train"])
            + (
                int(config["data"]["alignment_unique_frame_counts"]["dev"])
                if split_list == ["train", "dev"]
                else 0
            )
        )
        if stage == "stage_a"
        else (
            int(config["data"]["rule_sft_episode_counts"]["train"])
            + (
                int(config["data"]["rule_sft_episode_counts"]["dev"])
                if split_list == ["train", "dev"]
                else 0
            )
        )
    )
    if len(examples) != expected_examples:
        raise ContractError(
            f"training example count differs: {len(examples)} != {expected_examples}"
        )
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("reference training requires PyTorch") from exc
    set_seed(seed, torch)
    model, model_meta = build_soft_model(
        runtime,
        config,
        recipe=recipe,
        trainable=True,
        projector_checkpoint=projector_checkpoint,
    )
    model.train()
    if recipe == "projector_only":
        # The frozen LLM is a differentiable function for projector gradients,
        # but its own dropout/state should remain in evaluation mode.
        model.base_model.eval()
        model.projector.train()
    micro, accumulation = _effective_batch(
        runtime, int(stage_config["global_effective_batch"])
    )
    batches_per_epoch = math.ceil(len(examples) / micro)
    steps_per_epoch = math.ceil(batches_per_epoch / accumulation)
    total_steps = epochs * steps_per_epoch
    optimizer, scheduler = _optimizer_and_scheduler(
        model,
        stage=stage,
        total_steps=total_steps,
        config=config,
        torch=torch,
    )
    optimizer.zero_grad(set_to_none=True)
    output = Path(output_dir)
    save_set = set(save_epochs or (epochs,))
    if not save_set or min(save_set) <= 0 or max(save_set) > epochs:
        raise ContractError("save_epochs must lie inside the training horizon")
    if stage == "stage_a" and save_set != {epochs}:
        raise ContractError("Stage A saves only its registered final epoch")
    if stage == "stage_b":
        candidates = set(
            int(value)
            for value in config["training"]["stage_b_rule_sft"]["candidate_epochs"]
        )
        if split_list == ["train"] and save_set != candidates:
            raise ContractError(
                "development Stage B must save 1/3/5 from one five-epoch trajectory"
            )
        if split_list == ["train", "dev"] and (
            len(save_set) != 1
            or not save_set <= candidates
            or selected is None
            or next(iter(save_set)) != int(selected.get("epoch", -1))
        ):
            raise ContractError(
                "final Stage B saves exactly the epoch selected on development"
            )
    losses: list[float] = []
    optimizer_steps = 0
    trajectory_run_id = str(uuid.uuid4())
    for epoch in range(1, epochs + 1):
        rng = random.Random(seed + epoch * 1_000_003)
        if stage == "stage_b":
            if len(examples) % 4:
                raise ContractError("Stage B examples must form complete root quartets")
            blocks = [list(range(start, start + 4)) for start in range(0, len(examples), 4)]
            rng.shuffle(blocks)
            order = [index for block in blocks for index in block]
        else:
            order = list(range(len(examples)))
            rng.shuffle(order)
        pending = 0
        for start in range(0, len(order), micro):
            batch = [examples[index] for index in order[start : start + micro]]
            loss = model.loss(batch)
            (loss / accumulation).backward()
            losses.append(float(loss.detach().float().item()))
            pending += 1
            if pending == accumulation or start + micro >= len(order):
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    float(config["training"]["max_grad_norm"]),
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                pending = 0
        if epoch in save_set:
            metadata = {
                "schema_version": 1,
                "protocol_id": config["protocol_id"],
                "stage": stage,
                "recipe": recipe,
                "seed": seed,
                "epochs": epoch,
                "trajectory_horizon_epochs": epochs,
                "trajectory_run_id": trajectory_run_id,
                "splits": split_list,
                "training_examples": len(examples),
                "global_effective_batch": int(stage_config["global_effective_batch"]),
                "optimizer_steps_so_far": optimizer_steps,
                "mean_microbatch_loss_so_far": sum(losses) / len(losses),
                "model": model_meta,
                "input_artifact_identity": input_identity,
                "initialized_from_projector_sha256": (
                    sha256_file(projector_checkpoint)
                    if projector_checkpoint is not None
                    else None
                ),
                "performance_gate": None,
            }
            _save_checkpoint(model, output / f"epoch_{epoch}", metadata=metadata)
    return {
        "stage": stage,
        "recipe": recipe,
        "epochs": epochs,
        "trajectory_horizon_epochs": epochs,
        "examples": len(examples),
        "optimizer_steps": optimizer_steps,
        "mean_microbatch_loss": sum(losses) / len(losses),
        "checkpoints": [str(output / f"epoch_{epoch}") for epoch in sorted(save_set)],
        "performance_gate": None,
    }
