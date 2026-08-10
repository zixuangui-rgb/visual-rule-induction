from __future__ import annotations

import importlib
import math
import random
import shutil
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    sha256_file,
    sha256_json,
    write_json,
)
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
from .projector import LatentResamplerProjector, ObservableStateHead
from .selection import validate_frozen_selection
from .soft_prefix import PrefixSample, SoftPrefixCausalLM, state_user_content

STAGES = ("a1", "a2", "b")
FULL_ARMS = ("full_projector_only", "full_projector_plus_lora")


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


def resolve_arm(config: Mapping[str, Any], arm: str) -> dict[str, Any]:
    arms = config["training"]["development_arms"]
    if arm not in arms:
        raise ContractError(f"unsupported development arm: {arm}")
    value = dict(arms[arm])
    if value.get("recipe") not in {"projector_only", "projector_plus_lora"}:
        raise ContractError("arm recipe is unsupported")
    if value.get("history") not in {"long", "registered_three_frame_witness"}:
        raise ContractError("arm history contract is unsupported")
    if int(value.get("soft_tokens_per_frame", 0)) <= 0:
        raise ContractError("arm soft-token count must be positive")
    value["name"] = arm
    value["legacy_target_only"] = (
        value.get("training_contract")
        == "j6_interface_matched_target_only_under_j61_budget"
    )
    return value


def bridge_contract_identity(config: Mapping[str, Any], arm: str) -> str:
    value = resolve_arm(config, arm)
    payload = {
        "soft_tokens_per_frame": int(value["soft_tokens_per_frame"]),
        "time_action_encoding": bool(value.get("time_action_encoding", False)),
        "state_contract": value.get("state_contract", "complete_seven_fields"),
        "input_tokens_per_frame": int(config["bridge"]["input_tokens_per_frame"]),
        "input_dim": int(config["bridge"]["input_dim"]),
        "resampler_heads": int(config["bridge"]["resampler_heads"]),
        "mlp_width": int(config["bridge"]["mlp_width"]),
    }
    return sha256_json(payload)


def _load_checkpoint_modules(
    *,
    checkpoint_dir: str | Path,
    projector: Any,
    state_head: Any | None,
    torch: Any,
) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    metadata = read_json(root / "training_meta.json")
    verify_checkpoint_artifacts(root, metadata)
    projector_path = root / "projector.pt"
    if not projector_path.is_file():
        raise ContractError("initial checkpoint lacks projector.pt")
    projector_state = torch.load(
        projector_path, map_location="cpu", weights_only=True
    )
    result = projector.load_state_dict(projector_state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("projector checkpoint did not strictly load")
    state_path = root / "state_head.pt"
    if state_head is None:
        if state_path.exists():
            raise ContractError("legacy arm unexpectedly received a seven-field state head")
    else:
        if not state_path.is_file():
            raise ContractError("state-supervised arm lacks state_head.pt")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        state_result = state_head.load_state_dict(state, strict=True)
        if state_result.missing_keys or state_result.unexpected_keys:
            raise ContractError("state-head checkpoint did not strictly load")
    return metadata


def _weight_artifact_manifest(root: Path) -> dict[str, Any]:
    paths = [root / "projector.pt"]
    state_head = root / "state_head.pt"
    if state_head.is_file():
        paths.append(state_head)
    lora = root / "lora"
    if lora.is_dir():
        paths.extend(path for path in lora.rglob("*") if path.is_file())
    if any(not path.is_file() for path in paths):
        raise ContractError("checkpoint weight artifact set is incomplete")
    files = {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(paths, key=lambda value: str(value.relative_to(root)))
    }
    return {"files": files, "artifact_identity": sha256_json(files)}


def verify_checkpoint_artifacts(
    checkpoint_dir: str | Path, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Verify that metadata still names the exact stored projector/head/LoRA weights."""

    root = Path(checkpoint_dir)
    meta = read_json(root / "training_meta.json") if metadata is None else metadata
    registered = meta.get("checkpoint_artifacts")
    if not isinstance(registered, Mapping):
        raise ContractError("checkpoint metadata lacks weight artifact identity")
    actual = _weight_artifact_manifest(root)
    if dict(registered) != actual:
        raise ContractError("checkpoint weight artifacts differ from training metadata")
    return actual


def build_soft_model(
    runtime: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    arm: str,
    stage: str,
    trainable: bool,
    checkpoint_dir: str | Path | None = None,
    lora_checkpoint: str | Path | None = None,
) -> tuple[SoftPrefixCausalLM, dict[str, Any]]:
    """Build one arm using the shared J6.1 model stack.

    Runtime loading and device placement may be replaced on the server.  The
    bridge shape, action/time switch, LoRA scope, and frozen modules may not.
    """

    if stage not in STAGES:
        raise ContractError(f"unsupported training stage: {stage}")
    arm_config = resolve_arm(config, arm)
    legacy = bool(arm_config["legacy_target_only"])
    if legacy and stage == "a1":
        raise ContractError("matched_j6_reference has legacy A/B target-only stages")
    recipe = str(arm_config["recipe"])
    use_lora = stage == "b" and recipe == "projector_plus_lora"
    torch, peft, base_model, tokenizer = load_base_model(runtime, config)
    embeddings = base_model.get_input_embeddings()
    hidden_size = int(embeddings.weight.shape[-1])
    bridge = config["bridge"]
    action_names = tuple(str(value) for value in bridge["action_encoding"]["vocabulary"])
    projector = LatentResamplerProjector(
        latent_dim=int(bridge["input_dim"]),
        llm_hidden_size=hidden_size,
        soft_tokens_per_frame=int(arm_config["soft_tokens_per_frame"]),
        attention_heads=int(bridge["resampler_heads"]),
        mlp_width=int(bridge["mlp_width"]),
        dropout=float(bridge["dropout"]),
        patch_count=int(bridge["input_tokens_per_frame"]),
        max_history_frames=int(config["data"]["history_contract"]["maximum_frames"]),
        action_names=action_names,
        use_time_action_context=bool(arm_config.get("time_action_encoding", False)),
    )
    state_head = None
    if not legacy:
        state_head = ObservableStateHead(
            soft_tokens_per_frame=int(arm_config["soft_tokens_per_frame"]),
            llm_hidden_size=hidden_size,
            grid_size=int(config["task"]["grid_size"]),
        )

    # Initialize the shared bridge and state head before any arm-specific LoRA
    # construction consumes RNG. With the same pre-build seed, the two eligible
    # full arms therefore start from bitwise-identical bridge parameters.
    target_audit: dict[str, Any] | None = None
    if use_lora:
        target_audit = discover_language_linear_targets(base_model)
        if lora_checkpoint is None:
            if not trainable:
                raise ContractError("evaluation checkpoint is missing its trained LoRA")
            base_model = inject_lora(
                base_model,
                target_modules=target_audit["target_modules"],
                lora_config=config["training"]["stage_b_rule_sft"]["lora"],
            )
        else:
            base_model = peft.PeftModel.from_pretrained(
                base_model, str(lora_checkpoint), is_trainable=trainable
            )
    for name, parameter in base_model.named_parameters():
        parameter.requires_grad_(trainable and use_lora and "lora_" in name.lower())

    device = _input_device(base_model)
    projector.to(device=device, dtype=torch.float32)
    if state_head is not None:
        state_head.to(device=device, dtype=torch.float32)
    source_checkpoint_meta: Mapping[str, Any] | None = None
    if checkpoint_dir is not None:
        source_checkpoint_meta = _load_checkpoint_modules(
            checkpoint_dir=checkpoint_dir,
            projector=projector,
            state_head=state_head,
            torch=torch,
        )

    for parameter in projector.parameters():
        parameter.requires_grad_(trainable)
    if not projector.use_time_action_context:
        # The legacy reference must not train or count an unused action pathway.
        for parameter in projector.action_embedding.parameters():
            parameter.requires_grad_(False)
    train_state_head = trainable and stage == "a1" and state_head is not None
    if state_head is not None:
        for parameter in state_head.parameters():
            parameter.requires_grad_(train_state_head)

    model = SoftPrefixCausalLM(
        base_model=base_model,
        tokenizer=tokenizer,
        projector=projector,
        state_head=state_head,
        enable_thinking=bool(config["language_model"].get("thinking", False)),
    )
    if trainable:
        scope = audit_trainable_scope(
            model,
            allow_state_head=train_state_head,
            allow_lora=use_lora,
        )
    else:
        model.eval()
        scope = {"trainable_parameter_names": [], "trainable_parameter_count": 0}
    return model, {
        "model_id": config["language_model"]["model_id"],
        "model_revision": config["language_model"]["revision"],
        "runtime_model_source": str(
            runtime.get("model_path_or_id", config["language_model"]["model_id"])
        ),
        "source_identity": model_source_identity(runtime, config),
        "hidden_size": hidden_size,
        "device": str(device),
        "arm": arm,
        "recipe": recipe,
        "stage": stage,
        "bridge_contract_identity": bridge_contract_identity(config, arm),
        "soft_tokens_per_frame": int(arm_config["soft_tokens_per_frame"]),
        "time_action_encoding": bool(arm_config.get("time_action_encoding", False)),
        "state_head_present": state_head is not None,
        "state_head_trainable": train_state_head,
        "projector_parameter_dtype": str(next(projector.parameters()).dtype),
        "language_target_audit": target_audit,
        "source_checkpoint_meta": source_checkpoint_meta,
        "trainable_scope": scope,
    }


def _effective_batch(
    runtime: Mapping[str, Any], expected_global_batch: int
) -> tuple[int, int, int]:
    """Resolve the reference loop's batch while permitting server parallelism."""

    micro = int(runtime.get("micro_batch_size", 1))
    world_size = int(runtime.get("data_parallel_world_size", 1))
    if world_size != 1:
        raise ContractError(
            "train_reference is a single-process semantic loop; a real distributed "
            "adapter must replace it instead of only changing data_parallel_world_size"
        )
    default_accumulation = expected_global_batch // max(1, micro * world_size)
    accumulation = int(
        runtime.get("gradient_accumulation_steps", default_accumulation)
    )
    if min(micro, accumulation, world_size) <= 0:
        raise ContractError("batch components must be positive")
    if micro * accumulation * world_size != expected_global_batch:
        raise ContractError(
            "microbatch × accumulation × data-parallel world size must preserve "
            f"the registered global batch {expected_global_batch}"
        )
    return micro, accumulation, world_size


def _stage_config(config: Mapping[str, Any], stage: str) -> Mapping[str, Any]:
    return config["training"][
        {
            "a1": "stage_a1_direct_state",
            "a2": "stage_a2_language_alignment",
            "b": "stage_b_rule_sft",
        }[stage]
    ]


def _loss_weights(
    config: Mapping[str, Any], *, stage: str, arm: str
) -> tuple[float, float]:
    arm_config = resolve_arm(config, arm)
    if stage == "a1":
        return 0.0, 1.0
    if arm_config["legacy_target_only"]:
        return 1.0, 0.0
    stage_config = _stage_config(config, stage)
    if stage == "a2":
        values = stage_config["loss_weights"]
        return (
            float(values["state_json_target_tokens"]),
            float(values["frozen_state_head_anchor"]),
        )
    values = stage_config["loss_weights"]
    state_weight = (
        float(values["frozen_state_head_anchor"])
        if bool(arm_config.get("state_anchor_in_stage_b", True))
        else 0.0
    )
    return float(values["rule_target_tokens"]), state_weight


def _optimizer_and_scheduler(
    model: SoftPrefixCausalLM,
    *,
    stage: str,
    total_steps: int,
    config: Mapping[str, Any],
    torch: Any,
) -> tuple[Any, Any]:
    stage_config = _stage_config(config, stage)
    bridge_parameters = [
        parameter for parameter in model.projector.parameters() if parameter.requires_grad
    ]
    if not bridge_parameters:
        raise ContractError("bridge is not trainable")
    groups: list[dict[str, Any]] = [
        {
            "params": bridge_parameters,
            "lr": float(stage_config["bridge_learning_rate"]),
        }
    ]
    state_parameters = (
        []
        if model.state_head is None
        else [
            parameter
            for parameter in model.state_head.parameters()
            if parameter.requires_grad
        ]
    )
    if state_parameters:
        groups.append(
            {
                "params": state_parameters,
                "lr": float(stage_config["state_head_learning_rate"]),
            }
        )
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
    training = config["training"]
    optimizer = torch.optim.AdamW(
        groups,
        weight_decay=float(training["weight_decay"]),
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    warmup = math.ceil(total_steps * float(training["warmup_ratio"]))

    def factor(step: int) -> float:
        if warmup and step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _save_checkpoint(
    model: SoftPrefixCausalLM,
    output: Path,
    *,
    metadata: Mapping[str, Any],
    frozen_state_head_source: Path | None = None,
) -> None:
    if output.exists() and any(output.iterdir()):
        raise ContractError(f"refusing to overwrite a non-empty checkpoint: {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch = importlib.import_module("torch")
    torch.save(model.projector.state_dict(), output / "projector.pt")
    if model.state_head is not None:
        state_destination = output / "state_head.pt"
        if frozen_state_head_source is None:
            torch.save(model.state_head.state_dict(), state_destination)
        else:
            expected_hash = metadata.get("frozen_state_head_sha256")
            if not isinstance(expected_hash, str) or len(expected_hash) != 64:
                raise ContractError("frozen state head lacks its source artifact hash")
            if sha256_file(frozen_state_head_source) != expected_hash:
                raise ContractError("frozen state-head source changed during training")
            source_state = torch.load(
                frozen_state_head_source, map_location="cpu", weights_only=True
            )
            current_state = model.state_head.state_dict()
            if set(source_state) != set(current_state) or any(
                not torch.equal(source_state[name], current_state[name].detach().cpu())
                for name in source_state
            ):
                raise ContractError("frozen state-head parameters changed during training")
            # Preserve the exact source artifact once parameter equality is
            # established, so every later stage carries an auditable byte hash.
            shutil.copyfile(frozen_state_head_source, state_destination)
            if sha256_file(state_destination) != expected_hash:
                raise ContractError("copied frozen state-head artifact hash differs")
    if any("lora_" in name.lower() for name, _ in model.base_model.named_parameters()):
        model.base_model.save_pretrained(output / "lora")
    completed_metadata = dict(metadata)
    completed_metadata["checkpoint_artifacts"] = _weight_artifact_manifest(output)
    write_json(output / "training_meta.json", completed_metadata)


def _history_control(arm_config: Mapping[str, Any]) -> str:
    return (
        "full_history"
        if arm_config["history"] == "long"
        else "short_history"
    )


def _prefix_samples(
    *,
    stage: str,
    arm: str,
    config: Mapping[str, Any],
    data_dir: str | Path,
    latent_dir: str | Path,
    splits: Sequence[str],
    seed: int,
) -> tuple[list[PrefixSample], dict[str, Any]]:
    arm_config = resolve_arm(config, arm)
    if stage in {"a1", "a2"}:
        examples = load_state_examples(
            data_dir,
            latent_dir,
            splits=splits,
        )
        legacy_prompt: str | None = None
        if arm_config["legacy_target_only"]:
            prompt_path = package_root() / "prompts" / str(arm_config["state_prompt"])
            try:
                legacy_prompt = prompt_path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise ContractError(
                    f"could not read legacy state prompt: {prompt_path}"
                ) from exc
            if not legacy_prompt:
                raise ContractError("legacy state prompt is empty")

        root_pools: dict[str, list[PrefixSample]] = {}
        unique_samples: dict[str, PrefixSample] = {}
        for example in examples:
            sample = example.prefix_sample()
            if arm_config["legacy_target_only"]:
                target = example.state_target
                agent = int(target["agent_position"])
                red_switch = int(target["red_switch_position"])
                blue_switch = int(target["blue_switch_position"])
                if agent == red_switch:
                    switch = "red"
                elif agent == blue_switch:
                    switch = "blue"
                else:
                    # The old J6 state-alignment task only contained frames in
                    # which the agent was visibly standing on one switch.
                    continue
                sample = PrefixSample(
                    sample_id=sample.sample_id,
                    system_prompt=legacy_prompt,
                    user_content=state_user_content(),
                    frames=sample.frames,
                    actions=(),
                    frame_state_targets=(),
                    target_text=canonical_json(
                        {
                            "agent_on_switch": switch,
                            "red_door": (
                                "open" if int(target["red_door_state"]) else "closed"
                            ),
                            "blue_door": (
                                "open" if int(target["blue_door_state"]) else "closed"
                            ),
                        }
                    ),
                )
            unique_samples[sample.sample_id] = sample
            for root_id in example.root_ids:
                root_pools.setdefault(str(root_id), []).append(sample)
        if not root_pools:
            raise ContractError("state dataset has no eligible root-associated frames")
        for root_id, pool in root_pools.items():
            deduplicated = {sample.sample_id: sample for sample in pool}
            if not deduplicated:
                raise ContractError(f"root has no eligible state frames: {root_id}")
            root_pools[root_id] = [
                deduplicated[key] for key in sorted(deduplicated)
            ]

        roots = sorted(root_pools)
        if stage == "a1":
            # Equalize root contribution at the largest observed support size.
            # This includes every associated frame at least once while keeping
            # the independent root, rather than the duplicated frame, as the
            # balancing unit.
            per_root = max(len(pool) for pool in root_pools.values())
            per_root_counts = {root_id: per_root for root_id in roots}
        else:
            total = int(
                config["training"]["stage_a2_language_alignment"]
                ["balanced_frame_occurrences"]
            )
            if total < len(roots):
                raise ContractError(
                    "balanced A2 occurrences must be at least the number of roots"
                )
            quotient, remainder = divmod(total, len(roots))
            extra_order = list(roots)
            random.Random(seed ^ 0xA2A2A2A2).shuffle(extra_order)
            extra_roots = set(extra_order[:remainder])
            per_root_counts = {
                root_id: quotient + int(root_id in extra_roots)
                for root_id in roots
            }

        by_root: dict[str, list[PrefixSample]] = {}
        for root_offset, root_id in enumerate(roots):
            pool = list(root_pools[root_id])
            random.Random(seed + 104_729 * (root_offset + 1)).shuffle(pool)
            count = per_root_counts[root_id]
            by_root[root_id] = [pool[index % len(pool)] for index in range(count)]

        # Round-robin interleaving avoids long same-root runs. Root IDs never
        # enter PrefixSample and therefore cannot become model-visible text.
        samples: list[PrefixSample] = []
        for occurrence_index in range(max(per_root_counts.values())):
            for root_id in roots:
                occurrences = by_root[root_id]
                if occurrence_index < len(occurrences):
                    samples.append(occurrences[occurrence_index])
        sampling_audit = {
            "schedule": "deterministic_root_balanced_frame_occurrences",
            "independent_roots": len(roots),
            "unique_eligible_frames": len(unique_samples),
            "frame_occurrences": len(samples),
            "minimum_occurrences_per_root": min(per_root_counts.values()),
            "maximum_occurrences_per_root": max(per_root_counts.values()),
        }
    else:
        examples = load_rule_examples(
            data_dir,
            latent_dir,
            splits=splits,
            control=_history_control(arm_config),
        )
        samples = [example.prefix_sample() for example in examples]
        sampling_audit = {
            "schedule": "one_rule_episode_per_example",
            "examples": len(samples),
        }
    if not samples:
        raise ContractError("training dataset is empty")
    if stage == "b" and arm_config["legacy_target_only"] and any(
        sample.frame_state_targets for sample in samples
    ):
        samples = [
            PrefixSample(
                sample_id=sample.sample_id,
                system_prompt=sample.system_prompt,
                user_content=sample.user_content,
                frames=sample.frames,
                actions=sample.actions,
                frame_state_targets=(),
                target_text=sample.target_text,
            )
            for sample in samples
        ]
    return samples, sampling_audit


def _validate_initial_checkpoint(
    *,
    stage: str,
    arm: str,
    seed: int,
    splits: Sequence[str],
    input_identity: str,
    config: Mapping[str, Any],
    checkpoint_dir: str | Path | None,
) -> None:
    arm_config = resolve_arm(config, arm)
    if stage == "a1" or (stage == "a2" and arm_config["legacy_target_only"]):
        if checkpoint_dir is not None:
            raise ContractError("this stage must start from a fresh bridge")
        return
    if checkpoint_dir is None:
        predecessor = "A1" if stage == "a2" else "A2"
        raise ContractError(f"Stage {stage.upper()} must initialize from {predecessor}")
    metadata = read_json(Path(checkpoint_dir) / "training_meta.json")
    expected_stage = "a1" if stage == "a2" else "a2"
    if (
        metadata.get("protocol_id") != config["protocol_id"]
        or metadata.get("stage") != expected_stage
        or metadata.get("seed") != seed
        or metadata.get("splits") != list(splits)
        or metadata.get("input_artifact_identity") != input_identity
        or metadata.get("bridge_contract_identity")
        != bridge_contract_identity(config, arm)
    ):
        raise ContractError("initial checkpoint metadata differs from this trajectory")


def train_reference(
    *,
    stage: str,
    arm: str,
    data_dir: str | Path,
    latent_dir: str | Path,
    runtime_path: str | Path,
    output_dir: str | Path,
    splits: Sequence[str],
    epochs: int,
    seed: int,
    checkpoint_dir: str | Path | None = None,
    save_epochs: Sequence[int] | None = None,
    selection_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Minimal reference loop for A1, A2, and B.

    A capable server agent may replace distribution and loading mechanics while
    preserving this function's stage, arm, data, loss, and trainable-scope
    semantics.
    """

    if stage not in STAGES:
        raise ContractError(f"stage must be one of {STAGES}")
    if epochs <= 0:
        raise ContractError("epochs must be positive")
    config = load_config() if config_path is None else load_config(config_path)
    runtime = read_json(runtime_path)
    arm_config = resolve_arm(config, arm)
    if arm_config["legacy_target_only"] and stage == "a1":
        raise ContractError("matched_j6_reference does not use J6.1 Stage A1")
    split_list = list(splits)
    if split_list not in (["train"], ["train", "dev"]):
        raise ContractError("training uses train or frozen train+dev, never confirmation")
    final_training = split_list == ["train", "dev"]
    if final_training and arm not in FULL_ARMS:
        raise ContractError("only a selected full arm may enter final training")
    if final_training and not bool(arm_config.get("selection_eligible", False)):
        raise ContractError("a development-only ablation cannot enter final training")
    selected: Mapping[str, Any] | None = None
    if final_training:
        if selection_path is None:
            raise ContractError("final training requires frozen development selection")
        selected = read_json(selection_path)
        validate_frozen_selection(selected, config)
        selected_arm = selected.get("arm", selected.get("selected", {}).get("arm"))
        if selected_arm != arm:
            raise ContractError("final arm differs from frozen development selection")
        if seed not in config["training"]["final_training"]["training_seeds"]:
            raise ContractError("final training seed is not registered")
    elif seed != int(config["training"]["selection_seed"]):
        raise ContractError("development training must use the registered selection seed")

    stage_config = _stage_config(config, stage)
    expected_epochs = int(
        stage_config["trajectory_horizon_epochs"]
        if stage == "b"
        else stage_config["epochs"]
    )
    if epochs != expected_epochs:
        raise ContractError("epoch horizon differs from the registered stage contract")
    input_identity = input_artifact_identity(data_dir, latent_dir, config)
    if (
        final_training
        and selected is not None
        and selected.get("input_artifact_identity") != input_identity
    ):
        raise ContractError("final training input artifact differs from selection")
    _validate_initial_checkpoint(
        stage=stage,
        arm=arm,
        seed=seed,
        splits=split_list,
        input_identity=input_identity,
        config=config,
        checkpoint_dir=checkpoint_dir,
    )
    samples, sampling_audit = _prefix_samples(
        stage=stage,
        arm=arm,
        config=config,
        data_dir=data_dir,
        latent_dir=latent_dir,
        splits=split_list,
        seed=seed,
    )
    if stage == "b":
        expected = sum(int(config["data"]["rule_episode_counts"][s]) for s in split_list)
        if len(samples) != expected:
            raise ContractError(
                f"rule training example count differs: {len(samples)} != {expected}"
            )

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:  # pragma: no cover - execution-server dependency
        raise RuntimeError("reference training requires PyTorch") from exc
    set_seed(seed, torch)
    model, model_meta = build_soft_model(
        runtime,
        config,
        arm=arm,
        stage=stage,
        trainable=True,
        checkpoint_dir=checkpoint_dir,
    )
    # Arm-specific construction (notably LoRA adapter initialization) may consume
    # RNG after the common bridge was created. Reset the registered seed so the
    # subsequent stochastic training stream starts from the same point per arm.
    set_seed(seed, torch)
    model.train()
    if not (stage == "b" and arm_config["recipe"] == "projector_plus_lora"):
        # Before Stage B both eligible recipes use the exact same frozen LLM;
        # only the actual LoRA stage enables language-backbone training mode.
        model.base_model.eval()
    if model.state_head is not None and stage != "a1":
        model.state_head.eval()
    frozen_state_head_source = (
        Path(checkpoint_dir) / "state_head.pt"
        if checkpoint_dir is not None
        and model.state_head is not None
        and stage != "a1"
        else None
    )
    frozen_state_head_sha256 = (
        sha256_file(frozen_state_head_source)
        if frozen_state_head_source is not None
        else None
    )
    language_weight, state_weight = _loss_weights(config, stage=stage, arm=arm)
    micro, accumulation, world_size = _effective_batch(
        runtime, int(stage_config["global_effective_batch"])
    )
    batches_per_epoch = math.ceil(len(samples) / micro)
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
    save_set = set(save_epochs or (epochs,))
    if not save_set or min(save_set) <= 0 or max(save_set) > epochs:
        raise ContractError("save_epochs must lie inside the registered horizon")
    if stage != "b" and save_set != {epochs}:
        raise ContractError("A1/A2 save only the final registered epoch")
    if stage == "b":
        candidates = {
            int(value) for value in stage_config["candidate_epochs"]
        }
        if not final_training and save_set != candidates:
            raise ContractError("development B must save all candidate epochs")
        if final_training:
            selected_epoch = (
                selected.get("epoch", selected.get("selected", {}).get("epoch"))
                if selected is not None
                else None
            )
            if save_set != {int(selected_epoch)}:
                raise ContractError("final B saves exactly the selected epoch")

    output = Path(output_dir)
    trajectory_run_id = str(uuid.uuid4())
    total_losses: list[float] = []
    language_losses: list[float] = []
    state_losses: list[float] = []
    optimizer_steps = 0
    for epoch in range(1, epochs + 1):
        rng = random.Random(seed + epoch * 1_000_003)
        if stage == "b":
            if len(samples) % 4:
                raise ContractError("rule samples must form complete C0-C3 root quartets")
            blocks = [
                list(range(start, start + 4))
                for start in range(0, len(samples), 4)
            ]
            rng.shuffle(blocks)
            order = [index for block in blocks for index in block]
        else:
            order = list(range(len(samples)))
            rng.shuffle(order)
        pending = 0
        for start in range(0, len(order), micro):
            batch = [samples[index] for index in order[start : start + micro]]
            if stage == "a1":
                direct_loss, _ = model.direct_state_loss(batch)
                components = {"total": direct_loss, "state": direct_loss}
            else:
                components = model.loss_components(
                    batch,
                    language_weight=language_weight,
                    state_weight=state_weight,
                )
            loss = components["total"]
            (loss / accumulation).backward()
            total_losses.append(float(loss.detach().float().item()))
            if "language" in components:
                language_losses.append(
                    float(components["language"].detach().float().item())
                )
            if "state" in components:
                state_losses.append(
                    float(components["state"].detach().float().item())
                )
            pending += 1
            if pending == accumulation or start + micro >= len(order):
                trainable_parameters = [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]
                if any(
                    parameter.grad is not None
                    and not torch.isfinite(parameter.grad).all()
                    for parameter in trainable_parameters
                ):
                    raise ContractError("training produced a non-finite gradient")
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    float(config["training"]["max_grad_norm"]),
                )
                optimizer.step()
                if any(
                    not torch.isfinite(parameter).all()
                    for parameter in trainable_parameters
                ):
                    raise ContractError("training produced a non-finite parameter")
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                pending = 0
        if epoch in save_set:
            metadata = {
                "schema_version": 1,
                "protocol_id": config["protocol_id"],
                "stage": stage,
                "arm": arm,
                "recipe": arm_config["recipe"],
                "seed": seed,
                "epochs": epoch,
                "trajectory_horizon_epochs": epochs,
                "trajectory_run_id": trajectory_run_id,
                "splits": split_list,
                "training_examples": len(samples),
                "sampling": sampling_audit,
                "global_effective_batch": int(stage_config["global_effective_batch"]),
                "reference_data_parallel_world_size": world_size,
                "loss_weights": {
                    "language": language_weight,
                    "state": state_weight,
                },
                "optimizer_steps_so_far": optimizer_steps,
                "mean_total_loss_so_far": sum(total_losses) / len(total_losses),
                "mean_language_loss_so_far": (
                    sum(language_losses) / len(language_losses)
                    if language_losses
                    else None
                ),
                "mean_state_loss_so_far": (
                    sum(state_losses) / len(state_losses) if state_losses else None
                ),
                "bridge_contract_identity": bridge_contract_identity(config, arm),
                "model": model_meta,
                "trainable_parameter_count": int(
                    model_meta["trainable_scope"]["trainable_parameter_count"]
                ),
                "input_artifact_identity": input_identity,
                "initialized_from_checkpoint_artifact": (
                    {
                        "path": str(checkpoint_dir),
                        "projector_sha256": sha256_file(
                            Path(checkpoint_dir) / "projector.pt"
                        ),
                        "state_head_sha256": (
                            sha256_file(Path(checkpoint_dir) / "state_head.pt")
                            if (Path(checkpoint_dir) / "state_head.pt").is_file()
                            else None
                        ),
                    }
                    if checkpoint_dir is not None
                    else None
                ),
                "frozen_state_head_sha256": frozen_state_head_sha256,
                "performance_gate": None,
            }
            _save_checkpoint(
                model,
                output / f"epoch_{epoch}",
                metadata=metadata,
                frozen_state_head_source=frozen_state_head_source,
            )
    return {
        "stage": stage,
        "arm": arm,
        "recipe": arm_config["recipe"],
        "epochs": epochs,
        "examples": len(samples),
        "sampling": sampling_audit,
        "optimizer_steps": optimizer_steps,
        "mean_total_loss": sum(total_losses) / len(total_losses),
        "mean_language_loss": (
            sum(language_losses) / len(language_losses) if language_losses else None
        ),
        "mean_state_loss": (
            sum(state_losses) / len(state_losses) if state_losses else None
        ),
        "checkpoints": [
            str(output / f"epoch_{epoch}") for epoch in sorted(save_set)
        ],
        "performance_gate": None,
    }
