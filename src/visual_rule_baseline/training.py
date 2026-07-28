"""Language-backbone-only LoRA reference training for the RGB rule task.

The public API is deliberately small:

1. convert audited examples to a conversational VLM prompt-completion dataset;
2. discover full names of language-backbone ``torch.nn.Linear`` modules;
3. inject LoRA only into that allowlist and audit trainable parameters;
4. construct TRL ``SFTTrainer`` with completion-only loss, no truncation, and
   no packing.

GPU topology, launch method, attention kernels, and data-loader tuning are
environment decisions passed through ``environment_sft_kwargs``.  Scientific
training parameters must be supplied explicitly through ``TrainingRecipe``.
"""

from __future__ import annotations

import importlib
import hashlib
import json
import random
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .modeling import (
    ModelAdapterError,
    assert_all_images_reached_processor,
    build_interleaved_messages,
    count_image_blocks,
)


class TrainingCompatibilityError(RuntimeError):
    """The installed training stack cannot preserve the registered contract."""


@dataclass(frozen=True, slots=True)
class VLMTrainingExample:
    """One audited episode and its canonical two-field completion."""

    episode_id: str
    prompt: Sequence[Mapping[str, Any]]
    frame_paths: Sequence[str | Path]
    target_text: str


@dataclass(frozen=True, slots=True)
class TrainingRecipe:
    """Scientific optimizer recipe plus topology-neutral batch accounting."""

    output_dir: str | Path
    rank: int
    alpha: int
    dropout: float
    learning_rate: float
    num_train_epochs: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    data_parallel_replicas: int
    expected_effective_batch_episodes: int
    seed: int
    data_seed: int
    optimizer: str
    weight_decay: float
    adam_beta1: float
    adam_beta2: float
    adam_epsilon: float
    scheduler: str
    warmup_ratio: float
    max_grad_norm: float
    gradient_checkpointing: bool
    logging_steps: int
    save_strategy: str = "epoch"

    def validate(self) -> None:
        positive_integers = {
            "rank": self.rank,
            "alpha": self.alpha,
            "num_train_epochs": self.num_train_epochs,
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "data_parallel_replicas": self.data_parallel_replicas,
            "expected_effective_batch_episodes": (
                self.expected_effective_batch_episodes
            ),
            "logging_steps": self.logging_steps,
        }
        invalid = [name for name, value in positive_integers.items() if value <= 0]
        if invalid:
            raise TrainingCompatibilityError(
                f"training recipe requires positive values for {invalid}"
            )
        if not (0.0 <= self.dropout < 1.0):
            raise TrainingCompatibilityError("LoRA dropout must be in [0, 1)")
        if self.alpha != 2 * self.rank:
            raise TrainingCompatibilityError(
                "this protocol requires LoRA alpha = 2 × rank"
            )
        if self.learning_rate <= 0:
            raise TrainingCompatibilityError("learning_rate must be positive")
        if self.weight_decay < 0 or self.adam_epsilon <= 0:
            raise TrainingCompatibilityError(
                "weight_decay must be nonnegative and adam_epsilon positive"
            )
        if not (0.0 <= self.warmup_ratio < 1.0):
            raise TrainingCompatibilityError("warmup_ratio must be in [0, 1)")
        if self.max_grad_norm <= 0:
            raise TrainingCompatibilityError("max_grad_norm must be positive")
        actual_effective_batch = (
            self.per_device_train_batch_size
            * self.gradient_accumulation_steps
            * self.data_parallel_replicas
        )
        if actual_effective_batch != self.expected_effective_batch_episodes:
            raise TrainingCompatibilityError(
                "effective batch mismatch: per_device_train_batch_size "
                f"({self.per_device_train_batch_size}) × "
                "gradient_accumulation_steps "
                f"({self.gradient_accumulation_steps}) × data_parallel_replicas "
                f"({self.data_parallel_replicas}) = {actual_effective_batch}, "
                f"expected {self.expected_effective_batch_episodes}. "
                "For tensor/model parallel launches, pass only the number of "
                "independent data-parallel replicas."
            )
        if self.save_strategy != "epoch":
            raise TrainingCompatibilityError(
                "save_strategy must be 'epoch' so epochs 1/2/3 remain selectable"
            )


@dataclass(frozen=True, slots=True)
class PreparedTraining:
    """Objects and audits produced before optimizer steps begin."""

    trainer: Any
    processor: Any
    recipe: TrainingRecipe
    language_root: str
    target_modules: tuple[str, ...]
    target_audit: Mapping[str, Any]
    trainable_audit: Mapping[str, Any]
    initialization_seed_audit: Mapping[str, Any]
    first_batch_audit: Mapping[str, Any]
    trainer_args_audit: Mapping[str, Any]
    deepspeed_config_audit: Mapping[str, Any]
    accelerator_config_audit: Mapping[str, Any]
    runtime_batch_audit: Mapping[str, Any]


_ALLOWED_MAPPING = {"same_color", "cross_color"}
_ALLOWED_RESPONSE = {"open_only", "toggle"}
_EXCLUDED_NAME_PARTS = {
    "vision",
    "visual",
    "image",
    "connector",
    "projector",
    "merger",
    "embed",
    "embedding",
    "lm_head",
    "output",
    "score",
    "classifier",
}


def canonical_rule_target(target: Mapping[str, Any]) -> str:
    """Validate and serialize the only supervised output schema."""

    if set(target) != {"switch_mapping", "door_response"}:
        raise TrainingCompatibilityError(
            "target must contain exactly switch_mapping and door_response"
        )
    mapping = target["switch_mapping"]
    response = target["door_response"]
    if mapping not in _ALLOWED_MAPPING or response not in _ALLOWED_RESPONSE:
        raise TrainingCompatibilityError(f"invalid rule target: {target}")
    return json.dumps(
        {"switch_mapping": mapping, "door_response": response},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def make_training_example(
    *,
    episode_id: str,
    prompt_text: str,
    frame_paths: Sequence[str | Path],
    actions: Sequence[str],
    target: Mapping[str, Any],
) -> VLMTrainingExample:
    """Create one prompt with image placeholders and an ordered image list."""

    try:
        prompt = build_interleaved_messages(
            prompt_text=prompt_text,
            frame_paths=frame_paths,
            actions=actions,
            attach_image_payloads=False,
        )
    except ModelAdapterError as exc:
        raise TrainingCompatibilityError(str(exc)) from exc
    return VLMTrainingExample(
        episode_id=episode_id,
        prompt=prompt,
        frame_paths=tuple(Path(path).expanduser().resolve() for path in frame_paths),
        target_text=canonical_rule_target(target),
    )


def _validate_training_example(example: VLMTrainingExample) -> None:
    if not example.episode_id:
        raise TrainingCompatibilityError("training example has no episode_id")
    image_placeholders = count_image_blocks(example.prompt)
    if image_placeholders <= 0:
        raise TrainingCompatibilityError(
            f"{example.episode_id}: VLM prompt contains no image placeholders"
        )
    if image_placeholders != len(example.frame_paths):
        raise TrainingCompatibilityError(
            f"{example.episode_id}: {image_placeholders} image placeholders but "
            f"{len(example.frame_paths)} frame paths"
        )
    for raw_path in example.frame_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise TrainingCompatibilityError(
                f"{example.episode_id}: missing frame {path}"
            )
    try:
        parsed = json.loads(example.target_text)
    except json.JSONDecodeError as exc:
        raise TrainingCompatibilityError(
            f"{example.episode_id}: target_text is not JSON"
        ) from exc
    if canonical_rule_target(parsed) != example.target_text:
        raise TrainingCompatibilityError(
            f"{example.episode_id}: target_text is not canonical"
        )


def vlm_prompt_completion_rows(
    examples: Iterable[VLMTrainingExample],
) -> list[dict[str, Any]]:
    """Return the official TRL conversational VLM row shape.

    Image blocks in ``prompt`` are placeholders.  Their ordered payloads are in
    ``images``.  ``completion`` contains only the assistant's canonical JSON.
    """

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for example in examples:
        _validate_training_example(example)
        if example.episode_id in seen:
            raise TrainingCompatibilityError(
                f"duplicate training episode_id: {example.episode_id}"
            )
        seen.add(example.episode_id)
        rows.append(
            {
                "episode_id": example.episode_id,
                "prompt": [dict(message) for message in example.prompt],
                "completion": [
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": example.target_text}],
                    }
                ],
                # datasets.Image decodes these paths lazily to PIL images.
                "images": [str(Path(path)) for path in example.frame_paths],
            }
        )
    if not rows:
        raise TrainingCompatibilityError("training dataset is empty")
    return rows


def make_trl_vlm_dataset(examples: Iterable[VLMTrainingExample]) -> Any:
    """Build a lazy-image Hugging Face Dataset behind one compatibility seam."""

    rows = vlm_prompt_completion_rows(examples)
    try:
        datasets = importlib.import_module("datasets")
    except ImportError as exc:
        raise TrainingCompatibilityError(
            "Hugging Face datasets is required for the TRL reference path"
        ) from exc
    try:
        dataset = datasets.Dataset.from_list(rows)
        image_feature = datasets.Image(decode=True)
        sequence_type = getattr(datasets, "Sequence", None)
        if sequence_type is not None:
            image_list_feature = sequence_type(image_feature)
        else:
            # datasets 4.0+ exposes List; keeping the resolution here avoids
            # making a library-version detail part of the scientific contract.
            list_type = getattr(datasets, "List", None)
            if list_type is None:
                raise AttributeError("datasets has neither Sequence nor List")
            image_list_feature = list_type(image_feature)
        dataset = dataset.cast_column("images", image_list_feature)
    except Exception as exc:
        raise TrainingCompatibilityError(
            "installed datasets cannot construct a list-of-images VLM column. "
            "Adapt make_trl_vlm_dataset to that version while preserving "
            "ordered prompt placeholders, image count, and prompt/completion "
            "membership."
        ) from exc
    return dataset


def force_processor_thinking_off(processor: Any) -> None:
    """Inject ``enable_thinking=False`` into every TRL processor call.

    TRL currently does not expose chat-template kwargs through ``SFTConfig``.
    This narrow adapter preserves the registered non-thinking training format
    while leaving the processor type and all other behavior unchanged.
    """

    if getattr(processor, "_visual_rule_forces_thinking_off", False):
        return
    original = getattr(processor, "apply_chat_template", None)
    if not callable(original):
        raise TrainingCompatibilityError(
            "processor has no callable apply_chat_template"
        )

    def apply_no_thinking(
        _processor_self: Any,
        conversation: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        requested = kwargs.get("enable_thinking")
        if requested not in (None, False):
            raise TrainingCompatibilityError(
                "LoRA training is registered as thinking-off"
            )
        kwargs["enable_thinking"] = False
        return original(conversation, *args, **kwargs)

    try:
        processor.apply_chat_template = types.MethodType(  # type: ignore[attr-defined]
            apply_no_thinking, processor
        )
        processor._visual_rule_forces_thinking_off = True  # type: ignore[attr-defined]
    except (AttributeError, TypeError) as exc:
        raise TrainingCompatibilityError(
            "processor does not allow the thinking-off compatibility wrapper. "
            "Provide an equivalent server adapter that always passes "
            "enable_thinking=False to training chat-template calls."
        ) from exc


def _is_excluded_name(name: str) -> bool:
    lowered_parts = tuple(part.lower() for part in name.split("."))
    return any(
        excluded == part or excluded in part
        for excluded in _EXCLUDED_NAME_PARTS
        for part in lowered_parts
    )


def discover_language_linear_targets(model: Any) -> dict[str, Any]:
    """Resolve one language root and every eligible full-name Linear below it."""

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise TrainingCompatibilityError("torch is required") from exc
    modules = dict(model.named_modules())

    explicit_roots: set[str] = set()
    for name, module in modules.items():
        if not name or _is_excluded_name(name):
            continue
        last = name.split(".")[-1].lower()
        if last not in {"language_model", "text_model"}:
            continue
        layers = getattr(module, "layers", None)
        if isinstance(layers, torch.nn.ModuleList) and len(layers) > 0:
            explicit_roots.add(name)

    if len(explicit_roots) == 1:
        language_root = next(iter(explicit_roots))
    elif len(explicit_roots) > 1:
        raise TrainingCompatibilityError(
            "ambiguous explicit language roots: "
            f"{sorted(explicit_roots)}. Adapt root discovery and record it."
        )
    else:
        fallback_roots: set[str] = set()
        for name, module in modules.items():
            if (
                name.endswith(".layers")
                and not _is_excluded_name(name)
                and isinstance(module, torch.nn.ModuleList)
                and len(module) > 0
            ):
                fallback_roots.add(name[: -len(".layers")])
        if len(fallback_roots) != 1:
            raise TrainingCompatibilityError(
                "could not resolve exactly one non-visual language backbone; "
                f"candidates={sorted(fallback_roots)}. Inspect named_modules "
                "from the pinned checkpoint and adapt this compatibility seam."
            )
        language_root = next(iter(fallback_roots))

    targets: list[dict[str, Any]] = []
    for name, module in modules.items():
        if not name.startswith(language_root + ".") or _is_excluded_name(name):
            continue
        if not isinstance(module, torch.nn.Linear):
            continue
        weight = getattr(module, "weight", None)
        if weight is None:
            raise TrainingCompatibilityError(f"Linear module has no weight: {name}")
        targets.append(
            {
                "name": name,
                "module_type": (
                    f"{type(module).__module__}.{type(module).__qualname__}"
                ),
                "in_features": int(module.in_features),
                "out_features": int(module.out_features),
                "weight_dtype": str(weight.dtype),
                "parameter_count": int(
                    weight.numel()
                    + (
                        module.bias.numel()
                        if getattr(module, "bias", None) is not None
                        else 0
                    )
                ),
            }
        )
    targets.sort(key=lambda row: row["name"])
    if not targets:
        raise TrainingCompatibilityError(
            f"no eligible torch.nn.Linear modules below {language_root}"
        )
    return {
        "schema_version": 1,
        "language_root": language_root,
        "target_modules": targets,
        "excluded_name_parts": sorted(_EXCLUDED_NAME_PARTS),
    }


def write_target_audit(path: str | Path, audit: Mapping[str, Any]) -> None:
    """Persist the resolved target list used by this run."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _assert_bf16_unquantized(model: Any) -> None:
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise TrainingCompatibilityError("torch is required") from exc
    if bool(getattr(model, "is_quantized", False)):
        raise TrainingCompatibilityError(
            "QLoRA/quantized substitution is outside this protocol"
        )
    if bool(getattr(model, "is_loaded_in_4bit", False)) or bool(
        getattr(model, "is_loaded_in_8bit", False)
    ):
        raise TrainingCompatibilityError(
            "4-bit/8-bit loading is outside this protocol"
        )
    model_dtype = getattr(model, "dtype", None)
    if model_dtype is not None and model_dtype != torch.bfloat16:
        raise TrainingCompatibilityError(
            f"base model dtype is {model_dtype}, expected torch.bfloat16"
        )


def _inject_lora(
    *,
    model: Any,
    target_names: Sequence[str],
    recipe: TrainingRecipe,
) -> Any:
    try:
        peft = importlib.import_module("peft")
    except ImportError as exc:
        raise TrainingCompatibilityError("PEFT is required for LoRA") from exc
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    lora_config = peft.LoraConfig(
        r=recipe.rank,
        lora_alpha=recipe.alpha,
        lora_dropout=recipe.dropout,
        bias="none",
        target_modules=list(target_names),
        task_type="CAUSAL_LM",
        inference_mode=False,
    )
    try:
        adapted = peft.get_peft_model(
            model,
            lora_config,
            autocast_adapter_dtype=False,
        )
    except TypeError as exc:
        raise TrainingCompatibilityError(
            "installed PEFT lacks the autocast_adapter_dtype control required "
            "by this reference path. Adapt LoRA injection explicitly and "
            "record adapter dtypes; do not silently use a different path."
        ) from exc
    return adapted


def audit_trainable_parameters(
    model: Any,
    *,
    language_root: str,
    target_names: Sequence[str],
) -> dict[str, Any]:
    """Prove that only LoRA tensors under registered language targets train."""

    trainable: list[dict[str, Any]] = []
    total_numel = 0
    trainable_numel = 0
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        total_numel += count
        if not parameter.requires_grad:
            continue
        trainable_numel += count
        lower = name.lower()
        if "lora_" not in lower:
            raise TrainingCompatibilityError(
                f"non-LoRA parameter is trainable: {name}"
            )
        if _is_excluded_name(name):
            raise TrainingCompatibilityError(
                f"excluded vision/connector/head parameter is trainable: {name}"
            )
        if language_root not in name:
            raise TrainingCompatibilityError(
                f"trainable LoRA tensor is outside {language_root}: {name}"
            )
        if not any(target in name for target in target_names):
            raise TrainingCompatibilityError(
                f"trainable LoRA tensor does not match target allowlist: {name}"
            )
        trainable.append(
            {"name": name, "numel": count, "dtype": str(parameter.dtype)}
        )
    if not trainable:
        raise TrainingCompatibilityError("LoRA injection produced no trainables")
    unmatched = [
        target
        for target in target_names
        if not any(target in row["name"] for row in trainable)
    ]
    if unmatched:
        preview = unmatched[:10]
        raise TrainingCompatibilityError(
            f"LoRA was not attached to {len(unmatched)} targets, e.g. {preview}"
        )
    return {
        "total_parameter_numel": total_numel,
        "trainable_parameter_numel": trainable_numel,
        "trainable_fraction": trainable_numel / total_numel,
        "trainable_tensors": trainable,
    }


_ENVIRONMENT_SFT_KEYS = {
    "accelerator_config",
    "dataloader_num_workers",
    "dataloader_persistent_workers",
    "dataloader_pin_memory",
    "dataloader_prefetch_factor",
    "ddp_backend",
    "ddp_broadcast_buffers",
    "ddp_find_unused_parameters",
    "ddp_timeout",
    "deepspeed",
    "disable_tqdm",
    "fsdp",
    "fsdp_config",
    "gradient_checkpointing_kwargs",
    "logging_dir",
    "log_level",
    "log_level_replica",
    "log_on_each_node",
    "run_name",
    "save_safetensors",
    "torch_compile",
    "torch_compile_backend",
    "torch_compile_mode",
}


def _strict_json_object(path: Path) -> dict[str, Any]:
    def object_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise TrainingCompatibilityError(
                    f"DeepSpeed config contains duplicate key {key!r}"
                )
            value[key] = item
        return value

    try:
        parsed = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=object_hook)
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingCompatibilityError(
            f"cannot read DeepSpeed config: {path}"
        ) from exc
    if not isinstance(parsed, dict):
        raise TrainingCompatibilityError("DeepSpeed config must be one JSON object")
    return parsed


def audit_deepspeed_config(value: Any) -> dict[str, Any]:
    """Reject DeepSpeed settings that could silently replace the recipe."""

    if value is None:
        return {"enabled": False, "config_sha256": None}
    if isinstance(value, Mapping):
        config = dict(value)
        source = "inline"
    elif isinstance(value, (str, Path)):
        path = Path(value).expanduser().resolve()
        config = _strict_json_object(path)
        source = str(path)
    else:
        raise TrainingCompatibilityError(
            "deepspeed must be a JSON object or a path to one"
        )

    forbidden = {"optimizer", "scheduler", "amp"}
    present_forbidden = sorted(forbidden & set(config))
    if present_forbidden:
        raise TrainingCompatibilityError(
            "DeepSpeed config may not redefine scientific training fields: "
            f"{present_forbidden}"
        )
    auto_only = {
        "train_batch_size",
        "train_micro_batch_size_per_gpu",
        "gradient_accumulation_steps",
        "gradient_clipping",
    }
    non_auto = sorted(
        key
        for key in auto_only
        if key in config and config[key] != "auto"
    )
    if non_auto:
        raise TrainingCompatibilityError(
            "DeepSpeed batch/gradient fields must be omitted or 'auto': "
            f"{non_auto}"
        )

    bf16 = config.get("bf16")
    if bf16 is not None and (
        not isinstance(bf16, Mapping)
        or bf16.get("enabled") not in (True, "auto")
    ):
        raise TrainingCompatibilityError(
            "DeepSpeed bf16.enabled must be true, 'auto', or omitted"
        )
    fp16 = config.get("fp16")
    if fp16 is not None and (
        not isinstance(fp16, Mapping)
        or fp16.get("enabled") not in (False, "auto")
    ):
        raise TrainingCompatibilityError(
            "DeepSpeed fp16.enabled must be false, 'auto', or omitted"
        )
    return {
        "enabled": True,
        "source": source,
        "config_sha256": hashlib.sha256(
            json.dumps(
                config,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "scientific_fields_delegated_to_trainer": True,
    }


def audit_accelerator_config(value: Any) -> dict[str, Any]:
    """Reject Accelerate options that change global batch accounting."""

    if value is None:
        return {"enabled": False, "config_sha256": None}
    if isinstance(value, Mapping):
        config = dict(value)
        source = "inline"
    elif isinstance(value, (str, Path)):
        path = Path(value).expanduser().resolve()
        config = _strict_json_object(path)
        source = str(path)
    else:
        raise TrainingCompatibilityError(
            "accelerator_config must be a JSON object or a path to one"
        )
    if config.get("split_batches") not in (None, False):
        raise TrainingCompatibilityError(
            "accelerator_config.split_batches must be false or omitted so "
            "global effective batch remains micro-batch × accumulation × "
            "data-parallel replicas"
        )
    if config.get("gradient_accumulation_kwargs") not in (None, {}):
        raise TrainingCompatibilityError(
            "accelerator_config may not redefine gradient accumulation"
        )
    return {
        "enabled": True,
        "source": source,
        "config_sha256": hashlib.sha256(
            json.dumps(
                config,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "split_batches": False,
    }


def _resolved_argument(config: Any, name: str) -> Any:
    if hasattr(config, name):
        value = getattr(config, name)
    elif isinstance(getattr(config, "kwargs", None), Mapping):
        value = config.kwargs.get(name)
    else:
        raise TrainingCompatibilityError(
            f"resolved SFTConfig does not expose {name}"
        )
    enum_value = getattr(value, "value", None)
    return enum_value if enum_value is not None else value


def audit_resolved_trainer_args(
    config: Any,
    recipe: TrainingRecipe,
) -> dict[str, Any]:
    """Verify the constructed Trainer arguments equal the frozen recipe."""

    expected = {
        "learning_rate": recipe.learning_rate,
        "num_train_epochs": float(recipe.num_train_epochs),
        "per_device_train_batch_size": recipe.per_device_train_batch_size,
        "gradient_accumulation_steps": recipe.gradient_accumulation_steps,
        "seed": recipe.seed,
        "data_seed": recipe.data_seed,
        "optim": recipe.optimizer,
        "weight_decay": recipe.weight_decay,
        "adam_beta1": recipe.adam_beta1,
        "adam_beta2": recipe.adam_beta2,
        "adam_epsilon": recipe.adam_epsilon,
        "lr_scheduler_type": recipe.scheduler,
        "warmup_ratio": recipe.warmup_ratio,
        "max_grad_norm": recipe.max_grad_norm,
        "bf16": True,
        "fp16": False,
        "save_strategy": recipe.save_strategy,
        "max_length": None,
        "packing": False,
        "completion_only_loss": True,
        "max_steps": -1,
        "warmup_steps": 0,
        "label_smoothing_factor": 0.0,
        "dataloader_drop_last": False,
    }
    observed = {
        key: _resolved_argument(config, key)
        for key in expected
    }
    mismatches = {
        key: {"expected": expected[key], "observed": observed[key]}
        for key in expected
        if observed[key] != expected[key]
    }
    if mismatches:
        raise TrainingCompatibilityError(
            "resolved Trainer arguments changed the scientific recipe: "
            f"{mismatches}"
        )
    return {
        "status": "PASS",
        "scientific_arguments": observed,
    }


def audit_runtime_effective_batch(
    trainer: Any,
    recipe: TrainingRecipe,
) -> dict[str, Any]:
    """Verify the launched Trainer topology, not a user-declared replica count."""

    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None:
        raise TrainingCompatibilityError(
            "Trainer has no resolved Accelerator; cannot verify global batch"
        )
    actual_processes = getattr(accelerator, "num_processes", None)
    if actual_processes is None:
        actual_processes = getattr(
            getattr(accelerator, "state", None),
            "num_processes",
            None,
        )
    if (
        isinstance(actual_processes, bool)
        or not isinstance(actual_processes, int)
        or actual_processes <= 0
    ):
        raise TrainingCompatibilityError(
            "Accelerator does not expose a valid runtime process count"
        )
    dataloader_config = getattr(accelerator, "dataloader_config", None)
    if getattr(dataloader_config, "split_batches", False) is not False:
        raise TrainingCompatibilityError(
            "runtime Accelerator enabled split_batches and changed batch semantics"
        )
    if actual_processes != recipe.data_parallel_replicas:
        raise TrainingCompatibilityError(
            "declared data_parallel_replicas differs from the launched Trainer: "
            f"declared={recipe.data_parallel_replicas}, "
            f"runtime_processes={actual_processes}. For hybrid tensor/data "
            "parallelism, adapt this audit to read the actual data-parallel "
            "group size; do not enter a guessed value."
        )
    global_effective_batch = (
        recipe.per_device_train_batch_size
        * recipe.gradient_accumulation_steps
        * actual_processes
    )
    if global_effective_batch != recipe.expected_effective_batch_episodes:
        raise TrainingCompatibilityError(
            "runtime global effective batch differs from the protocol"
        )
    return {
        "status": "PASS",
        "runtime_data_parallel_replicas": actual_processes,
        "split_batches": False,
        "global_effective_batch_episodes": global_effective_batch,
    }


def _build_sft_config(
    *,
    trl: Any,
    recipe: TrainingRecipe,
    environment_sft_kwargs: Mapping[str, Any] | None,
) -> Any:
    environment = dict(environment_sft_kwargs or {})
    unsupported = set(environment) - _ENVIRONMENT_SFT_KEYS
    if unsupported:
        raise TrainingCompatibilityError(
            "environment_sft_kwargs contains a non-environment field: "
            f"{sorted(unsupported)}. Adapt the compatibility layer explicitly "
            "instead of silently changing the scientific recipe."
        )
    audit_deepspeed_config(environment.get("deepspeed"))
    audit_accelerator_config(environment.get("accelerator_config"))
    kwargs: dict[str, Any] = {
        "output_dir": str(Path(recipe.output_dir)),
        "learning_rate": recipe.learning_rate,
        "num_train_epochs": float(recipe.num_train_epochs),
        "per_device_train_batch_size": recipe.per_device_train_batch_size,
        "gradient_accumulation_steps": recipe.gradient_accumulation_steps,
        "seed": recipe.seed,
        "data_seed": recipe.data_seed,
        "optim": recipe.optimizer,
        "weight_decay": recipe.weight_decay,
        "adam_beta1": recipe.adam_beta1,
        "adam_beta2": recipe.adam_beta2,
        "adam_epsilon": recipe.adam_epsilon,
        "lr_scheduler_type": recipe.scheduler,
        "warmup_ratio": recipe.warmup_ratio,
        "max_grad_norm": recipe.max_grad_norm,
        "bf16": True,
        "fp16": False,
        "gradient_checkpointing": recipe.gradient_checkpointing,
        "logging_steps": recipe.logging_steps,
        "save_strategy": recipe.save_strategy,
        "max_length": None,
        "packing": False,
        "completion_only_loss": True,
        "report_to": "none",
        "max_steps": -1,
        "warmup_steps": 0,
        "label_smoothing_factor": 0.0,
        "dataloader_drop_last": False,
        "optim_args": None,
        "lr_scheduler_kwargs": {},
        "neftune_noise_alpha": None,
        "group_by_length": False,
    }
    kwargs.update(environment)
    try:
        return trl.SFTConfig(**kwargs)
    except TypeError as exc:
        raise TrainingCompatibilityError(
            "installed TRL SFTConfig is incompatible with the reference "
            "prompt-completion VLM contract. Adapt _build_sft_config while "
            "preserving max_length=None, packing=False, "
            "completion_only_loss=True, BF16, and the supplied recipe."
        ) from exc


def _messages_with_ordered_images(
    prompt: Sequence[Mapping[str, Any]],
    images: Sequence[Any],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    image_index = 0
    for message in prompt:
        copied = dict(message)
        content = copied.get("content")
        if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
            raise TrainingCompatibilityError("training prompt content is malformed")
        copied_content: list[dict[str, Any]] = []
        for item in content:
            if not isinstance(item, Mapping):
                raise TrainingCompatibilityError(
                    "training prompt content item is malformed"
                )
            copied_item = dict(item)
            if copied_item.get("type") == "image":
                if image_index >= len(images):
                    raise TrainingCompatibilityError(
                        "training prompt has more image blocks than payloads"
                    )
                copied_item["image"] = images[image_index]
                image_index += 1
            copied_content.append(copied_item)
        copied["content"] = copied_content
        result.append(copied)
    if image_index != len(images):
        raise TrainingCompatibilityError(
            "training image payloads exceed prompt image blocks"
        )
    return result


def _encode_training_template(
    *,
    processor: Any,
    messages: Sequence[Mapping[str, Any]],
    add_generation_prompt: bool,
    expected_image_count: int,
) -> Any:
    try:
        encoded = processor.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            truncation=False,
        )
    except TypeError as exc:
        raise TrainingCompatibilityError(
            "processor cannot render the registered thinking-off training "
            "template without truncation"
        ) from exc
    try:
        assert_all_images_reached_processor(
            encoded,
            expected_image_count=expected_image_count,
        )
    except ModelAdapterError as exc:
        raise TrainingCompatibilityError(str(exc)) from exc
    return encoded


def audit_first_training_batch(
    *,
    trainer: Any,
    expected_prefix: Any,
    expected_full: Any,
    expected_image_count: int,
) -> dict[str, Any]:
    """Prove the actual collator matches the inference token/image contract."""

    if expected_image_count <= 0:
        raise TrainingCompatibilityError("training preflight expects images")
    try:
        sample = trainer.train_dataset[0]
        batch = trainer.data_collator([sample])
        labels = batch["labels"]
        input_ids = batch["input_ids"]
        image_grid = batch["image_grid_thw"]
        pixel_values = batch["pixel_values"]
        expected_prefix_ids = expected_prefix["input_ids"]
        expected_full_ids = expected_full["input_ids"]
        expected_grid = expected_full["image_grid_thw"]
        expected_pixels = expected_full["pixel_values"]
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise TrainingCompatibilityError(
            "could not preflight the actual VLM training collator. Adapt "
            "audit_first_training_batch for the installed stack while "
            "preserving image-count and completion-mask checks."
        ) from exc
    label_rows = labels.tolist()
    input_rows = input_ids.tolist()
    grid_rows = image_grid.tolist()
    prefix_rows = expected_prefix_ids.tolist()
    full_rows = expected_full_ids.tolist()
    if (
        not isinstance(label_rows, list)
        or len(label_rows) != 1
        or not isinstance(label_rows[0], list)
        or not isinstance(input_rows, list)
        or len(input_rows) != 1
        or not isinstance(input_rows[0], list)
        or len(label_rows[0]) != len(input_rows[0])
        or len(prefix_rows) != 1
        or not isinstance(prefix_rows[0], list)
        or len(full_rows) != 1
        or not isinstance(full_rows[0], list)
    ):
        raise TrainingCompatibilityError(
            "training collator returned malformed labels/input_ids"
        )
    observed_images = len(grid_rows)
    if observed_images != expected_image_count:
        raise TrainingCompatibilityError(
            "training collator image count differs from the ordered history: "
            f"observed={observed_images}, expected={expected_image_count}"
        )
    if image_grid.tolist() != expected_grid.tolist():
        raise TrainingCompatibilityError(
            "training collator changed image grid metadata or image order"
        )
    try:
        torch = importlib.import_module("torch")
        pixels_equal = bool(torch.equal(pixel_values, expected_pixels))
    except (ImportError, AttributeError, TypeError) as exc:
        raise TrainingCompatibilityError(
            "cannot compare collator pixel_values with inference preprocessing"
        ) from exc
    if not pixels_equal:
        raise TrainingCompatibilityError(
            "training collator changed visible image bytes or image order"
        )
    prefix_ids = [int(value) for value in prefix_rows[0]]
    full_ids = [int(value) for value in full_rows[0]]
    actual_ids = [int(value) for value in input_rows[0]]
    label_ids = [int(value) for value in label_rows[0]]
    if full_ids[: len(prefix_ids)] != prefix_ids or len(full_ids) <= len(
        prefix_ids
    ):
        raise TrainingCompatibilityError(
            "full training template does not extend the formal inference prefix"
        )
    if actual_ids != full_ids:
        raise TrainingCompatibilityError(
            "Trainer collator tokenization differs from the formal full template"
        )
    prefix_length = len(prefix_ids)
    if label_ids[:prefix_length] != [-100] * prefix_length:
        raise TrainingCompatibilityError(
            "training labels do not mask the complete inference prefix"
        )
    if label_ids[prefix_length:] != full_ids[prefix_length:]:
        raise TrainingCompatibilityError(
            "supervised labels are not exactly canonical completion plus the "
            "template terminator"
        )
    prefix_hash = hashlib.sha256(
        json.dumps(prefix_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    supervised_hash = hashlib.sha256(
        json.dumps(
            full_ids[prefix_length:],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "expected_image_count": expected_image_count,
        "observed_image_count": observed_images,
        "input_token_count": len(actual_ids),
        "masked_inference_prefix_token_count": prefix_length,
        "supervised_token_count": len(full_ids) - prefix_length,
        "inference_prefix_sha256": prefix_hash,
        "supervised_suffix_sha256": supervised_hash,
        "token_prefix_exact": True,
        "pixel_values_exact": True,
    }


def prepare_sft_training(
    *,
    base_model: Any,
    processor: Any,
    train_dataset: Any,
    eval_dataset: Any | None,
    recipe: TrainingRecipe,
    target_audit_path: str | Path | None = None,
    environment_sft_kwargs: Mapping[str, Any] | None = None,
) -> PreparedTraining:
    """Inject, audit, and construct the official TRL VLM training path."""

    recipe.validate()
    _assert_bf16_unquantized(base_model)
    try:
        first_raw_example = train_dataset[0]
        first_images = list(first_raw_example["images"])
        first_prompt = list(first_raw_example["prompt"])
        first_completion = list(first_raw_example["completion"])
        expected_image_count = len(first_images)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise TrainingCompatibilityError(
            "training dataset does not expose the registered VLM "
            "prompt-completion schema"
        ) from exc
    target_audit = discover_language_linear_targets(base_model)
    target_names = tuple(
        str(row["name"]) for row in target_audit["target_modules"]
    )
    if target_audit_path is not None:
        write_target_audit(target_audit_path, target_audit)

    initialization_seed_audit = seed_training_initialization(recipe.seed)
    adapted_model = _inject_lora(
        model=base_model,
        target_names=target_names,
        recipe=recipe,
    )
    trainable_audit = audit_trainable_parameters(
        adapted_model,
        language_root=str(target_audit["language_root"]),
        target_names=target_names,
    )
    force_processor_thinking_off(processor)
    inference_messages = _messages_with_ordered_images(
        first_prompt,
        first_images,
    )
    full_messages = [
        *inference_messages,
        *first_completion,
    ]
    expected_prefix = _encode_training_template(
        processor=processor,
        messages=inference_messages,
        add_generation_prompt=True,
        expected_image_count=expected_image_count,
    )
    expected_full = _encode_training_template(
        processor=processor,
        messages=full_messages,
        add_generation_prompt=False,
        expected_image_count=expected_image_count,
    )

    if recipe.gradient_checkpointing:
        enable_input_grads = getattr(
            adapted_model, "enable_input_require_grads", None
        )
        if not callable(enable_input_grads):
            raise TrainingCompatibilityError(
                "gradient checkpointing requires enable_input_require_grads "
                "for a frozen base plus LoRA. Disable checkpointing as an "
                "environment choice or adapt this compatibility path."
            )
        enable_input_grads()
    if hasattr(adapted_model, "config"):
        adapted_model.config.use_cache = False

    try:
        trl = importlib.import_module("trl")
    except ImportError as exc:
        raise TrainingCompatibilityError("TRL is required for SFT") from exc
    sft_config = _build_sft_config(
        trl=trl,
        recipe=recipe,
        environment_sft_kwargs=environment_sft_kwargs,
    )
    trainer_args_audit = audit_resolved_trainer_args(sft_config, recipe)
    deepspeed_config_audit = audit_deepspeed_config(
        dict(environment_sft_kwargs or {}).get("deepspeed")
    )
    accelerator_config_audit = audit_accelerator_config(
        dict(environment_sft_kwargs or {}).get("accelerator_config")
    )
    try:
        trainer = trl.SFTTrainer(
            model=adapted_model,
            args=sft_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processor,
        )
    except TypeError as exc:
        raise TrainingCompatibilityError(
            "installed TRL SFTTrainer constructor differs from the current "
            "reference API. Adapt only this constructor seam; keep the "
            "prepared PEFT model, processor, datasets, and SFTConfig unchanged."
        ) from exc
    runtime_batch_audit = audit_runtime_effective_batch(trainer, recipe)
    # Re-audit after Trainer setup in case an integration altered trainability.
    post_trainer_audit = audit_trainable_parameters(
        trainer.model,
        language_root=str(target_audit["language_root"]),
        target_names=target_names,
    )
    if post_trainer_audit != trainable_audit:
        raise TrainingCompatibilityError(
            "Trainer construction changed the registered trainable parameters"
        )
    first_batch_audit = audit_first_training_batch(
        trainer=trainer,
        expected_prefix=expected_prefix,
        expected_full=expected_full,
        expected_image_count=expected_image_count,
    )
    return PreparedTraining(
        trainer=trainer,
        processor=processor,
        recipe=recipe,
        language_root=str(target_audit["language_root"]),
        target_modules=target_names,
        target_audit=target_audit,
        trainable_audit=trainable_audit,
        initialization_seed_audit=initialization_seed_audit,
        first_batch_audit=first_batch_audit,
        trainer_args_audit=trainer_args_audit,
        deepspeed_config_audit=deepspeed_config_audit,
        accelerator_config_audit=accelerator_config_audit,
        runtime_batch_audit=runtime_batch_audit,
    )


def seed_training_initialization(seed: int) -> dict[str, Any]:
    """Seed every available RNG before PEFT creates LoRA parameters."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TrainingCompatibilityError("training seed must be an integer")
    random.seed(seed)
    audit = {
        "seed": seed,
        "python_random": True,
        "numpy": False,
        "torch_cpu": False,
        "torch_cuda_all": False,
        "transformers_set_seed": False,
    }
    try:
        numpy = importlib.import_module("numpy")
    except ImportError:
        numpy = None
    if numpy is not None:
        numpy.random.seed(seed % (2**32))
        audit["numpy"] = True
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise TrainingCompatibilityError(
            "torch is required before LoRA initialization"
        ) from exc
    torch.manual_seed(seed)
    audit["torch_cpu"] = True
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "manual_seed_all", None)):
        cuda.manual_seed_all(seed)
        audit["torch_cuda_all"] = True
    try:
        transformers = importlib.import_module("transformers")
    except ImportError:
        transformers = None
    set_seed = getattr(transformers, "set_seed", None)
    if callable(set_seed):
        set_seed(seed)
        audit["transformers_set_seed"] = True
    return audit


def training_setup_record(prepared: PreparedTraining) -> dict[str, Any]:
    """Build a serializable record of the actual reference stack."""

    versions: dict[str, str | None] = {}
    for package in ("torch", "transformers", "datasets", "trl", "peft"):
        try:
            module = importlib.import_module(package)
            versions[package] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            versions[package] = None
    return {
        "schema_version": 1,
        "recipe": {
            **asdict(prepared.recipe),
            "output_dir": str(prepared.recipe.output_dir),
        },
        "language_root": prepared.language_root,
        "target_module_count": len(prepared.target_modules),
        "target_modules": list(prepared.target_modules),
        "trainable_audit": prepared.trainable_audit,
        "initialization_seed_audit": prepared.initialization_seed_audit,
        "first_batch_audit": prepared.first_batch_audit,
        "trainer_args_audit": prepared.trainer_args_audit,
        "deepspeed_config_audit": prepared.deepspeed_config_audit,
        "accelerator_config_audit": prepared.accelerator_config_audit,
        "runtime_batch_audit": prepared.runtime_batch_audit,
        "library_versions": versions,
        "thinking_during_training": False,
        "completion_only_loss": True,
        "max_length": None,
        "packing": False,
        "base_precision": "bfloat16",
        "quantization": "none",
    }


def write_training_setup(
    path: str | Path,
    prepared: PreparedTraining,
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            training_setup_record(prepared),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def train_and_save(
    prepared: PreparedTraining,
    *,
    resume_from_checkpoint: str | Path | bool | None = None,
) -> Mapping[str, Any]:
    """Run Trainer and save the adapter/checkpoint to ``recipe.output_dir``."""

    result = prepared.trainer.train(
        resume_from_checkpoint=(
            str(resume_from_checkpoint)
            if isinstance(resume_from_checkpoint, Path)
            else resume_from_checkpoint
        )
    )
    pre_save_audit = audit_trainable_parameters(
        prepared.trainer.model,
        language_root=prepared.language_root,
        target_names=prepared.target_modules,
    )
    if pre_save_audit != prepared.trainable_audit:
        raise TrainingCompatibilityError(
            "training changed the registered trainable-parameter set"
        )
    prepared.trainer.save_model(str(Path(prepared.recipe.output_dir)))
    post_save_audit = audit_trainable_parameters(
        prepared.trainer.model,
        language_root=prepared.language_root,
        target_names=prepared.target_modules,
    )
    if post_save_audit != pre_save_audit:
        raise TrainingCompatibilityError(
            "saving changed the registered trainable-parameter set"
        )
    audit_path = Path(prepared.recipe.output_dir) / "trainable_parameters.json"
    audit_path.write_text(
        json.dumps(post_save_audit, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    metrics = dict(getattr(result, "metrics", {}) or {})
    return metrics


__all__ = [
    "PreparedTraining",
    "TrainingCompatibilityError",
    "TrainingRecipe",
    "VLMTrainingExample",
    "audit_trainable_parameters",
    "audit_accelerator_config",
    "audit_deepspeed_config",
    "audit_first_training_batch",
    "audit_resolved_trainer_args",
    "audit_runtime_effective_batch",
    "canonical_rule_target",
    "discover_language_linear_targets",
    "force_processor_thinking_off",
    "make_training_example",
    "make_trl_vlm_dataset",
    "prepare_sft_training",
    "seed_training_initialization",
    "train_and_save",
    "training_setup_record",
    "vlm_prompt_completion_rows",
    "write_target_audit",
    "write_training_setup",
]
