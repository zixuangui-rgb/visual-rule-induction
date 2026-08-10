from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .common import ContractError

EXCLUDED_MODULE_PARTS = (
    "vision",
    "visual",
    "connector",
    "projector",
    "merger",
    "embed",
    "lm_head",
)


def _imports() -> tuple[Any, Any, Any]:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        peft = importlib.import_module("peft")
    except ImportError as exc:  # pragma: no cover - execution-server dependency
        raise RuntimeError(
            "model training requires torch, transformers, and peft"
        ) from exc
    return torch, transformers, peft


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
    raise ContractError("installed Transformers has no compatible language-model loader")


def model_source_identity(
    runtime: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, str]:
    """Resolve the registered hub revision or a server-attested local snapshot."""

    registered = config["language_model"]
    model_source = str(runtime.get("model_path_or_id", registered["model_id"]))
    if model_source == registered["model_id"]:
        return {
            "mode": "registered_huggingface_revision",
            "model_id": str(registered["model_id"]),
            "revision": str(registered["revision"]),
        }
    local_source = Path(model_source).expanduser()
    if not local_source.exists():
        raise ContractError("local model source does not exist")
    if runtime.get("local_model_revision") != registered["revision"]:
        raise ContractError(
            "a local model source requires local_model_revision matching the "
            "registered language-model commit"
        )
    return {
        "mode": "server_attested_local_snapshot_revision",
        "model_id": str(registered["model_id"]),
        "revision": str(registered["revision"]),
    }


def load_base_model(
    runtime: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[Any, Any, Any, Any]:
    """Reference loader; the server may replace mechanics but not model identity."""

    torch, transformers, peft = _imports()
    registered = config["language_model"]
    if runtime.get("model_revision", registered["revision"]) != registered["revision"]:
        raise ContractError("runtime model revision differs from the scientific config")
    model_source = str(runtime.get("model_path_or_id", registered["model_id"]))
    if not model_source:
        raise ContractError("runtime model source is empty")
    model_source_identity(runtime, config)
    dtype_name = str(runtime.get("dtype", "bfloat16"))
    try:
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype_name]
    except KeyError as exc:
        raise ContractError(
            "reference backend supports bfloat16, float16, or float32"
        ) from exc
    source_kwargs = (
        {"revision": registered["revision"]}
        if model_source == registered["model_id"]
        else {}
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_source,
        **source_kwargs,
        **dict(runtime.get("tokenizer_load_kwargs", {})),
    )
    kwargs = dict(runtime.get("model_load_kwargs", {}))
    forbidden = {
        "revision",
        "torch_dtype",
        "dtype",
        "load_in_4bit",
        "load_in_8bit",
        "quantization_config",
    }
    if forbidden & set(kwargs):
        raise ContractError("runtime model kwargs override registered model state")
    kwargs["torch_dtype"] = dtype
    model = _model_class(transformers).from_pretrained(
        model_source, **source_kwargs, **kwargs
    )
    actual_revision = getattr(model.config, "_commit_hash", None)
    if actual_revision is not None and str(actual_revision) != registered["revision"]:
        raise ContractError("loaded model revision differs from the registered revision")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return torch, peft, model, tokenizer


def _excluded(name: str) -> bool:
    parts = tuple(part.lower() for part in name.split("."))
    return any(fragment in part for fragment in EXCLUDED_MODULE_PARTS for part in parts)


def discover_language_linear_targets(model: Any) -> dict[str, Any]:
    """Find only Linear modules inside the unique text backbone."""

    torch, _, _ = _imports()
    modules = dict(model.named_modules())
    roots: set[str] = set()
    for name, module in modules.items():
        if not name or _excluded(name):
            continue
        if name.split(".")[-1].lower() in {"language_model", "text_model"}:
            layers = getattr(module, "layers", None)
            if isinstance(layers, torch.nn.ModuleList) and layers:
                roots.add(name)
    if not roots:
        for name, module in modules.items():
            if (
                name.endswith(".layers")
                and not _excluded(name)
                and isinstance(module, torch.nn.ModuleList)
                and len(module) > 0
            ):
                roots.add(name[: -len(".layers")])
    if len(roots) != 1:
        raise ContractError(
            f"could not resolve exactly one language backbone: {sorted(roots)}"
        )
    language_root = next(iter(roots))
    targets = [
        name
        for name, module in modules.items()
        if name.startswith(language_root + ".")
        and not _excluded(name)
        and isinstance(module, torch.nn.Linear)
    ]
    if not targets:
        raise ContractError("no language-backbone Linear modules were found")
    return {"language_root": language_root, "target_modules": sorted(targets)}


def inject_lora(
    model: Any,
    *,
    target_modules: Sequence[str],
    lora_config: Mapping[str, Any],
) -> Any:
    _, _, peft = _imports()
    return peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=int(lora_config["rank"]),
            lora_alpha=int(lora_config["alpha"]),
            lora_dropout=float(lora_config["dropout"]),
            bias="none",
            target_modules=list(target_modules),
            task_type="CAUSAL_LM",
            inference_mode=False,
        ),
    )


def audit_trainable_scope(
    model: Any,
    *,
    allow_state_head: bool,
    allow_lora: bool,
) -> dict[str, Any]:
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable:
        raise ContractError("model has no trainable parameters")

    def allowed(name: str) -> bool:
        return (
            name.startswith("projector.")
            or (allow_state_head and name.startswith("state_head."))
            or (allow_lora and "lora_" in name.lower())
        )

    invalid = [name for name in trainable if not allowed(name)]
    if invalid:
        raise ContractError(f"unexpected trainable parameters: {invalid[:8]}")
    if not any(name.startswith("projector.") for name in trainable):
        raise ContractError("the registered bridge has no trainable parameters")
    if allow_state_head != any(name.startswith("state_head.") for name in trainable):
        raise ContractError("state-head trainability differs from the stage contract")
    if allow_lora != any("lora_" in name.lower() for name in trainable):
        raise ContractError("LoRA trainability differs from the selected recipe")
    return {
        "trainable_parameter_names": trainable,
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }
