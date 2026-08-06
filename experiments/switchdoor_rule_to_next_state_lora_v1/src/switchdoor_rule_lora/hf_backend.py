from __future__ import annotations

import importlib
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .common import (
    ContractError,
    canonical_json,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from .config import load_config, scientific_contract_sha256
from .data import audit_request_rows, audit_training_rows, canonical_training_sha256
from .scoring import extract_answer, response_meta_path


SENSITIVE_FRAGMENTS = ("api_key", "password", "secret", "token")
EXCLUDED_TARGET_FRAGMENTS = (
    "vision",
    "visual",
    "connector",
    "projector",
    "merger",
    "embed",
    "lm_head",
)


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): (
                "<redacted>"
                if any(fragment in str(key).lower() for fragment in SENSITIVE_FRAGMENTS)
                else _redact(child)
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact(child) for child in value]
    return value


def _imports() -> tuple[Any, Any, Any]:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        peft = importlib.import_module("peft")
    except ImportError as exc:
        raise ContractError(
            "HF reference backend requires torch, transformers, and peft; "
            "the server may replace this backend while preserving the contracts"
        ) from exc
    return torch, transformers, peft


def _dtype(torch: Any, precision: str) -> Any:
    try:
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[precision]
    except KeyError as exc:
        raise ContractError(f"unsupported reference precision: {precision}") from exc


def _model_class(transformers: Any) -> Any:
    for name in (
        "Qwen3_5ForConditionalGeneration",
        "AutoModelForMultimodalLM",
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
    ):
        value = getattr(transformers, name, None)
        if value is not None:
            return value
    raise ContractError(
        "installed Transformers has no compatible loader; server adaptation is required"
    )


def _processor_class(transformers: Any) -> Any:
    value = getattr(transformers, "AutoProcessor", None) or getattr(
        transformers, "AutoTokenizer", None
    )
    if value is None:
        raise ContractError("installed Transformers has no processor/tokenizer loader")
    return value


def _validate_runtime(runtime: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    model = config["model"]
    for field in ("model_id", "revision", "precision", "quantization"):
        if runtime.get(field, model[field]) != model[field]:
            raise ContractError(f"runtime {field} differs from the registered model")
    if not isinstance(runtime.get("backend_id"), str) or not runtime["backend_id"]:
        raise ContractError("runtime backend_id is required")
    if runtime.get("request_seed_applied", True) is not True:
        raise ContractError("reference inference requires request seeds to be applied")
    if model["quantization"] != "none":
        raise ContractError("reference experiment is registered as unquantized")


def _load_base(runtime: Mapping[str, Any], config: Mapping[str, Any]):
    torch, transformers, peft = _imports()
    _validate_runtime(runtime, config)
    model = config["model"]
    processor_kwargs = dict(runtime.get("processor_load_kwargs", {}))
    processor = _processor_class(transformers).from_pretrained(
        model["model_id"], revision=model["revision"], **processor_kwargs
    )
    model_kwargs = dict(runtime.get("model_load_kwargs", {}))
    forbidden = {
        "revision",
        "torch_dtype",
        "dtype",
        "load_in_4bit",
        "load_in_8bit",
        "quantization_config",
    }
    overlap = forbidden & set(model_kwargs)
    if overlap:
        raise ContractError(f"runtime overrides scientific model state: {sorted(overlap)}")
    model_kwargs["torch_dtype"] = _dtype(torch, str(model["precision"]))
    loaded = _model_class(transformers).from_pretrained(
        model["model_id"], revision=model["revision"], **model_kwargs
    )
    actual_revision = getattr(loaded.config, "_commit_hash", None)
    if actual_revision is not None and str(actual_revision) != model["revision"]:
        raise ContractError("loaded model revision differs from config")
    return torch, transformers, peft, loaded, processor


def _input_device(model: Any) -> Any:
    value = getattr(model, "device", None)
    if value is not None and getattr(value, "type", None) != "meta":
        return value
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise ContractError("cannot locate a non-meta model device")


def _adapter_training_metadata(
    adapter_path: str | Path,
    adapter_meta_path: str | Path | None,
    adapter_epoch: int | None,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], Path]:
    if adapter_epoch is None:
        raise ContractError("adapter inference requires the evaluated adapter epoch")
    metadata_path = (
        Path(adapter_meta_path)
        if adapter_meta_path is not None
        else Path(adapter_path).parent / "training_meta.json"
    )
    if not metadata_path.is_file():
        raise ContractError(
            "adapter training metadata is missing; pass --adapter-meta or keep it beside the adapter"
        )
    meta = read_json(metadata_path)
    if not isinstance(meta, Mapping):
        raise ContractError("adapter training metadata must be one object")
    model = config["model"]
    training = config["training"]
    expected = {
        "protocol_id": config["protocol_id"],
        "scientific_contract_sha256": scientific_contract_sha256(),
        "model_id": model["model_id"],
        "revision": model["revision"],
        "precision": model["precision"],
        "quantization": model["quantization"],
        "global_effective_batch": training["global_effective_batch"],
        "lora_rank": training["lora_rank"],
        "lora_alpha": training["lora_alpha"],
        "lora_dropout": training["lora_dropout"],
        "learning_rate": training["learning_rate"],
        "optimizer": training["optimizer"],
        "weight_decay": training["weight_decay"],
        "betas": training["betas"],
        "epsilon": training["epsilon"],
        "scheduler": training["scheduler"],
        "warmup_ratio": training["warmup_ratio"],
        "max_grad_norm": training["max_grad_norm"],
        "loss_scope": training["loss_scope"],
        "chat_template_enable_thinking": training["chat_template_enable_thinking"],
        "synthetic_chain_of_thought": training["synthetic_chain_of_thought"],
        "seed_application": training["seed_application"],
    }
    for field, value in expected.items():
        if meta.get(field) != value:
            raise ContractError(f"adapter training metadata differs at {field}")
    mode = meta.get("mode")
    seed = int(meta.get("training_seed", -1))
    trained_epochs = int(meta.get("epochs", -1))
    epoch = int(adapter_epoch)
    candidates = [int(value) for value in training["tuning"]["candidate_epochs"]]
    if epoch not in candidates:
        raise ContractError("evaluated adapter epoch is not registered")
    if mode == "tuning":
        if seed != int(training["tuning"]["seed"]) or trained_epochs != epoch:
            raise ContractError("tuning adapter metadata has the wrong seed or epoch horizon")
    elif mode == "final":
        if seed not in [int(value) for value in training["final_seeds"]]:
            raise ContractError("final adapter metadata has an unregistered training seed")
        if trained_epochs != epoch:
            raise ContractError("final adapter epoch differs from its training metadata")
    else:
        raise ContractError("adapter metadata mode must be tuning or final")
    if not isinstance(meta.get("resolved_target_modules"), list) or not meta[
        "resolved_target_modules"
    ]:
        raise ContractError("adapter metadata lacks resolved LoRA target modules")
    expected_training_hash = canonical_training_sha256(mode=str(mode), config=config)
    if meta.get("training_file_sha256") != expected_training_hash:
        raise ContractError("adapter metadata is not bound to the canonical training split")
    distilled = {
        "mode": mode,
        "training_seed": seed,
        "trained_epochs": trained_epochs,
        "evaluated_epoch": epoch,
        "unique_semantic_cells": int(meta.get("unique_semantic_cells", -1)),
        "resolved_target_modules": list(meta["resolved_target_modules"]),
        "training_file_sha256": expected_training_hash,
    }
    expected_cells = 12 if mode == "tuning" else 16
    if distilled["unique_semantic_cells"] != expected_cells:
        raise ContractError("adapter metadata has the wrong training semantic count")
    return distilled, metadata_path


def _adapter_artifact_sha256(adapter_path: str | Path) -> str:
    root = Path(adapter_path)
    if not root.is_dir():
        raise ContractError("adapter path must be a directory")
    weight_files = sorted(root.glob("adapter_model*.safetensors")) + sorted(
        root.glob("adapter_model*.bin")
    )
    if not weight_files:
        raise ContractError("adapter directory contains no PEFT weight artifact")
    files = weight_files
    config_file = root / "adapter_config.json"
    if config_file.is_file():
        files = [config_file, *files]
    manifest = [
        {"name": path.name, "sha256": sha256_file(path)}
        for path in sorted(files, key=lambda value: value.name)
    ]
    return sha256_text(canonical_json(manifest))


class _GeneratedPresencePenalty:
    def __init__(self, *, prompt_length: int, penalty: float) -> None:
        self.prompt_length = prompt_length
        self.penalty = penalty

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        generated = input_ids[:, self.prompt_length :]
        if int(generated.shape[-1]) == 0 or self.penalty == 0:
            return scores
        for batch_index in range(int(generated.shape[0])):
            scores[batch_index, generated[batch_index].unique()] -= self.penalty
        return scores


def run_reference(
    requests_path: str | Path,
    output_path: str | Path,
    runtime_path: str | Path,
    *,
    adapter_path: str | Path | None = None,
    adapter_meta_path: str | Path | None = None,
    adapter_epoch: int | None = None,
    condition_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Sequential HF reference; a server backend may replace it without changing science."""

    config = load_config(config_path)
    runtime = read_json(runtime_path)
    if not isinstance(runtime, Mapping):
        raise ContractError("runtime config must be one object")
    requests = read_jsonl(requests_path)
    panels = {str(row.get("panel")) for row in requests}
    if len(panels) != 1:
        raise ContractError("one inference request file must contain exactly one panel")
    audit_request_rows(requests, panel=next(iter(panels)), config=config)
    output = Path(output_path)
    meta_path = response_meta_path(output)
    if output.exists() or meta_path.exists():
        raise ContractError("refusing to overwrite an existing response artifact")
    adapter_training = None
    adapter_metadata_file = None
    adapter_artifact_sha256 = None
    if adapter_path is None:
        if adapter_meta_path is not None or adapter_epoch is not None:
            raise ContractError("frozen inference must not specify adapter metadata or epoch")
    else:
        adapter_training, adapter_metadata_file = _adapter_training_metadata(
            adapter_path, adapter_meta_path, adapter_epoch, config
        )
        adapter_artifact_sha256 = _adapter_artifact_sha256(adapter_path)
    torch, transformers, peft, model, processor = _load_base(runtime, config)
    base_model_class = type(model).__qualname__
    if adapter_path is not None:
        model = peft.PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    device = _input_device(model)
    generation = config["generation"]
    logits_processor_class = getattr(transformers, "LogitsProcessorList", None)
    if generation["do_sample"] and logits_processor_class is None:
        raise ContractError("installed Transformers cannot apply the presence penalty")
    rows: list[dict[str, Any]] = []
    for request in requests:
        seed = int(request["request_seed"])
        torch.manual_seed(seed)
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        encoded = processor.apply_chat_template(
            request["messages"],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=bool(generation["enable_thinking"]),
            truncation=False,
        )
        prompt_length = int(encoded["input_ids"].shape[-1])
        if hasattr(encoded, "to"):
            encoded = encoded.to(device)
        else:
            encoded = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in encoded.items()
            }
        kwargs: dict[str, Any] = {
            "max_new_tokens": int(generation["max_new_tokens"]),
            "do_sample": bool(generation["do_sample"]),
        }
        if kwargs["do_sample"]:
            for key in ("temperature", "top_p", "top_k"):
                kwargs[key] = generation[key]
            kwargs["logits_processor"] = logits_processor_class(
                [
                    _GeneratedPresencePenalty(
                        prompt_length=prompt_length,
                        penalty=float(generation["presence_penalty"]),
                    )
                ]
            )
        with torch.inference_mode():
            generated = model.generate(**encoded, **kwargs)
        suffix = generated[0, prompt_length:]
        raw_text = _tokenizer(processor).decode(
            suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        output_tokens = int(suffix.shape[-1])
        rows.append(
            {
                "schema_version": 1,
                "request_id": request["request_id"],
                "messages_sha256": request["messages_sha256"],
                "request_seed": seed,
                "raw_text": raw_text,
                "answer_text": extract_answer(
                    raw_text, thinking=bool(generation["enable_thinking"])
                ),
                "runtime_error": None,
                "truncated": output_tokens >= int(generation["max_new_tokens"]),
                "input_tokens": prompt_length,
                "output_tokens": output_tokens,
                "mock": False,
            }
        )
    write_jsonl(output, rows)
    write_json(
        meta_path,
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "scientific_contract_sha256": scientific_contract_sha256(),
            "condition_id": condition_id,
            "backend_id": runtime["backend_id"],
            "model_id": config["model"]["model_id"],
            "revision": config["model"]["revision"],
            "precision": config["model"]["precision"],
            "quantization": config["model"]["quantization"],
            "adapter_path": None if adapter_path is None else str(adapter_path),
            "adapter_training": adapter_training,
            "adapter_training_meta_sha256": (
                None
                if adapter_metadata_file is None
                else sha256_file(adapter_metadata_file)
            ),
            "adapter_artifact_sha256": adapter_artifact_sha256,
            "generation_profile": generation,
            "request_seed_applied": True,
            "request_file_sha256": sha256_file(requests_path),
            "response_file_sha256": sha256_file(output),
            "rows": len(rows),
            "runtime_errors": 0,
            "mock": False,
            "runtime": _redact(dict(runtime)),
            "libraries": {
                "torch": str(getattr(torch, "__version__", "unknown")),
                "transformers": str(getattr(transformers, "__version__", "unknown")),
                "peft": str(getattr(peft, "__version__", "unknown")),
            },
            "base_model_class": base_model_class,
            "loaded_model_class": type(model).__qualname__,
            "processor_class": type(processor).__qualname__,
        },
    )
    return {"responses": len(rows), "output": str(output), "condition_id": condition_id}


def _tokenizer(processor: Any) -> Any:
    return getattr(processor, "tokenizer", processor)


def _encode_training_row(
    row: Mapping[str, Any], processor: Any, *, enable_thinking: bool
) -> dict[str, list[int]]:
    tokenizer = _tokenizer(processor)
    target_text = str(row["target_text"])
    full_messages = list(row["messages"]) + [
        {"role": "assistant", "content": target_text}
    ]
    full_text = processor.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    target_start = full_text.rfind(target_text)
    if target_start < 0:
        raise ContractError("chat template does not preserve the assistant target text")
    target_end = target_start + len(target_text)
    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    full_ids = list(encoded["input_ids"])
    offsets = [tuple(value) for value in encoded.get("offset_mapping", [])]
    if len(offsets) != len(full_ids):
        raise ContractError(
            "tokenizer must expose character offsets so only final JSON tokens receive loss"
        )
    supervised = [
        index
        for index, (start, end) in enumerate(offsets)
        if start >= target_start and end <= target_end and end > start
    ]
    if not supervised:
        raise ContractError("assistant target produced no supervised tokens")
    covered_start = min(offsets[index][0] for index in supervised)
    covered_end = max(offsets[index][1] for index in supervised)
    if covered_start != target_start or covered_end != target_end:
        raise ContractError(
            "token boundaries cross the final JSON span; adapt and audit the server collator"
        )
    labels = [-100] * len(full_ids)
    for index in supervised:
        labels[index] = full_ids[index]
    return {
        "input_ids": list(full_ids),
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def _discover_targets(model: Any, torch: Any, runtime: Mapping[str, Any]) -> list[str]:
    prefix = runtime.get("language_backbone_prefix")
    if not isinstance(prefix, str) or not prefix.strip():
        raise ContractError("runtime language_backbone_prefix is required")
    prefix = prefix.rstrip(".")
    available = {
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and (name == prefix or name.startswith(prefix + "."))
        and not any(fragment in name.lower() for fragment in EXCLUDED_TARGET_FRAGMENTS)
    }
    if not available:
        raise ContractError("language backbone prefix resolves to no eligible linear modules")
    requested = runtime.get("target_modules")
    if not isinstance(requested, list) or not requested:
        raise ContractError(
            "runtime target_modules must explicitly list audited language-backbone linear modules"
        )
    requested_set = set(map(str, requested))
    if requested_set != available:
        missing = sorted(available - requested_set)
        extra = sorted(requested_set - available)
        raise ContractError(
            "target_modules must equal every eligible language-backbone Linear; "
            f"missing={missing[:3]}, extra={extra[:3]}"
        )
    targets = sorted(requested_set)
    return targets


class _ListDataset:
    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        return self.rows[index]


class _PadCollator:
    def __init__(self, torch: Any, pad_token_id: int) -> None:
        self.torch = torch
        self.pad_token_id = int(pad_token_id)

    def __call__(self, rows: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, Any]:
        max_length = max(len(row["input_ids"]) for row in rows)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for row in rows:
            padding = max_length - len(row["input_ids"])
            input_ids.append(list(row["input_ids"]) + [self.pad_token_id] * padding)
            attention_mask.append(list(row["attention_mask"]) + [0] * padding)
            labels.append(list(row["labels"]) + [-100] * padding)
        return {
            "input_ids": self.torch.tensor(input_ids, dtype=self.torch.long),
            "attention_mask": self.torch.tensor(attention_mask, dtype=self.torch.long),
            "labels": self.torch.tensor(labels, dtype=self.torch.long),
        }


def _batch_plan(runtime: Mapping[str, Any], global_batch: int) -> tuple[int, int, int]:
    replicas = int(runtime.get("data_parallel_replicas", os.environ.get("WORLD_SIZE", "1")))
    micro = int(runtime.get("per_device_train_batch_size", 1))
    denominator = replicas * micro
    if replicas <= 0 or micro <= 0 or global_batch % denominator != 0:
        raise ContractError(
            "global effective batch must equal micro batch × accumulation × data-parallel replicas"
        )
    accumulation = int(runtime.get("gradient_accumulation_steps", global_batch // denominator))
    if micro * accumulation * replicas != global_batch:
        raise ContractError("runtime batch topology changes the registered global batch")
    return micro, accumulation, replicas


def train_reference(
    data_path: str | Path,
    output_dir: str | Path,
    runtime_path: str | Path,
    *,
    mode: str,
    seed: int,
    epochs: int,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Portable PEFT/Trainer reference; distributed launch details remain adaptable."""

    config = load_config(config_path)
    runtime = read_json(runtime_path)
    if not isinstance(runtime, Mapping):
        raise ContractError("runtime config must be one object")
    training = config["training"]
    candidate_epochs = [int(value) for value in training["tuning"]["candidate_epochs"]]
    final_seeds = [int(value) for value in training["final_seeds"]]
    if mode == "tuning":
        if int(seed) != int(training["tuning"]["seed"]) or int(epochs) not in candidate_epochs:
            raise ContractError("each tuning run must use the registered seed and one candidate epoch")
    elif mode == "final":
        if int(seed) not in final_seeds or int(epochs) not in candidate_epochs:
            raise ContractError("final run seed or selected epoch is not registered")
    else:
        raise ContractError("training mode must be tuning or final")
    rows = read_jsonl(data_path)
    audit_training_rows(rows, mode=mode, config=config)
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise ContractError("refusing to mix checkpoints in a non-empty output directory")
    output.mkdir(parents=True, exist_ok=True)

    torch, transformers, peft, model, processor = _load_base(runtime, config)
    transformers.set_seed(int(seed))
    torch.manual_seed(int(seed))
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    target_modules = _discover_targets(model, torch, runtime)
    lora_config = peft.LoraConfig(
        r=int(training["lora_rank"]),
        lora_alpha=int(training["lora_alpha"]),
        lora_dropout=float(training["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = peft.get_peft_model(model, lora_config)
    trainable_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    trainable_names = [name for name, _ in trainable_parameters]
    if not trainable_names or any("lora_" not in name.lower() for name in trainable_names):
        raise ContractError("PEFT injection left missing or non-LoRA trainable parameters")
    if bool(runtime.get("gradient_checkpointing", True)):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    encoded_rows = [
        _encode_training_row(
            row,
            processor,
            enable_thinking=bool(training["chat_template_enable_thinking"]),
        )
        for row in rows
    ]
    if any(all(label == -100 for label in row["labels"]) for row in encoded_rows):
        raise ContractError("a training row has no supervised completion token")
    tokenizer = _tokenizer(processor)
    for source, encoded in zip(rows, encoded_rows):
        supervised_ids = [
            token
            for token, label in zip(encoded["input_ids"], encoded["labels"])
            if label != -100
        ]
        decoded_target = tokenizer.decode(
            supervised_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if decoded_target != source["target_text"]:
            raise ContractError("supervised token span does not decode exactly to target_text")
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is None:
        raise ContractError("tokenizer has neither pad_token_id nor eos_token_id")
    micro, accumulation, replicas = _batch_plan(
        runtime, int(training["global_effective_batch"])
    )

    arguments = transformers.TrainingArguments(
        output_dir=str(output / "trainer_state"),
        num_train_epochs=float(epochs),
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accumulation,
        learning_rate=float(training["learning_rate"]),
        optim=str(training["optimizer"]),
        weight_decay=float(training["weight_decay"]),
        adam_beta1=float(training["betas"][0]),
        adam_beta2=float(training["betas"][1]),
        adam_epsilon=float(training["epsilon"]),
        lr_scheduler_type=str(training["scheduler"]),
        warmup_ratio=float(training["warmup_ratio"]),
        max_grad_norm=float(training["max_grad_norm"]),
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        seed=int(seed),
        data_seed=int(seed),
    )
    trainer = transformers.Trainer(
        model=model,
        args=arguments,
        train_dataset=_ListDataset(encoded_rows),
        data_collator=_PadCollator(torch, int(pad_token_id)),
    )
    train_result = trainer.train()
    if not math.isfinite(float(train_result.training_loss)):
        raise ContractError("training produced non-finite loss")
    if bool(trainer.state.is_world_process_zero):
        adapter_directory = "tuning_adapter" if mode == "tuning" else "final_adapter"
        model.save_pretrained(output / adapter_directory)
        metadata = {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "scientific_contract_sha256": scientific_contract_sha256(),
            "mode": mode,
            "model_id": config["model"]["model_id"],
            "revision": config["model"]["revision"],
            "precision": config["model"]["precision"],
            "quantization": config["model"]["quantization"],
            "training_seed": int(seed),
            "unique_semantic_cells": len(rows),
            "epochs": int(epochs),
            "optimizer_steps": int(trainer.state.global_step),
            "training_loss": float(train_result.training_loss),
            "training_file_sha256": sha256_file(data_path),
            "global_effective_batch": int(training["global_effective_batch"]),
            "per_device_train_batch_size": micro,
            "gradient_accumulation_steps": accumulation,
            "data_parallel_replicas": replicas,
            "lora_rank": int(training["lora_rank"]),
            "lora_alpha": int(training["lora_alpha"]),
            "lora_dropout": float(training["lora_dropout"]),
            "learning_rate": float(training["learning_rate"]),
            "optimizer": training["optimizer"],
            "weight_decay": float(training["weight_decay"]),
            "betas": list(training["betas"]),
            "epsilon": float(training["epsilon"]),
            "scheduler": training["scheduler"],
            "warmup_ratio": float(training["warmup_ratio"]),
            "max_grad_norm": float(training["max_grad_norm"]),
            "loss_scope": training["loss_scope"],
            "chat_template_enable_thinking": bool(
                training["chat_template_enable_thinking"]
            ),
            "synthetic_chain_of_thought": bool(training["synthetic_chain_of_thought"]),
            "seed_application": training["seed_application"],
            "resolved_target_modules": target_modules,
            "trainable_tensor_count": len(trainable_parameters),
            "trainable_parameter_count": sum(
                int(parameter.numel()) for _, parameter in trainable_parameters
            ),
            "non_lora_trainable_parameter_count": 0,
            "libraries": {
                "torch": str(getattr(torch, "__version__", "unknown")),
                "transformers": str(getattr(transformers, "__version__", "unknown")),
                "peft": str(getattr(peft, "__version__", "unknown")),
            },
            "model_class": type(model).__qualname__,
            "processor_class": type(processor).__qualname__,
            "runtime": _redact(dict(runtime)),
        }
        write_json(output / "training_meta.json", metadata)
    return {
        "mode": mode,
        "seed": int(seed),
        "epochs": int(epochs),
        "optimizer_steps": int(trainer.state.global_step),
        "output_dir": str(output),
    }
