"""Transformers/PEFT loading helpers for the reference tensor backend.

This module deliberately contains no experiment schedule or loss choices.  It
only resolves the registered model, freezes it, and installs the registered
rank-16 language-only LoRA adapter.  Servers may replace these mechanics while
preserving the attestations consumed by :mod:`runner`.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .errors import ContractError

EXCLUDED_LANGUAGE_PARTS = (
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
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError(
            "reference backend requires torch, transformers and peft; install "
            "switchdoor-j6-method-core[server]"
        ) from exc
    return torch, transformers, peft


def _model_class(transformers: Any) -> Any:
    for name in (
        "Qwen3_5ForConditionalGeneration",
        "AutoModelForMultimodalLM",
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
    ):
        candidate = getattr(transformers, name, None)
        if candidate is not None:
            return candidate
    raise ContractError("installed Transformers has no compatible Qwen loader")


def model_source_identity(
    runtime: Mapping[str, Any], suite_config: Mapping[str, Any]
) -> dict[str, str]:
    registered = suite_config["language_model"]
    source = str(runtime.get("model_path_or_id", registered["model_id"]))
    if source == registered["model_id"]:
        return {
            "mode": "registered_huggingface_revision",
            "model_id": str(registered["model_id"]),
            "revision": str(registered["revision"]),
        }
    local = Path(source).expanduser()
    if not local.exists():
        raise ContractError("runtime model_path_or_id does not exist")
    if runtime.get("local_model_revision") != registered["revision"]:
        raise ContractError(
            "a local model snapshot requires local_model_revision matching the "
            "registered Qwen commit"
        )
    return {
        "mode": "server_attested_local_snapshot_revision",
        "model_id": str(registered["model_id"]),
        "revision": str(registered["revision"]),
    }


def resolve_dtype(torch: Any, name: str) -> Any:
    try:
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[name]
    except KeyError as exc:
        raise ContractError("dtype must be bfloat16, float16, or float32") from exc


def load_registered_base_model(
    runtime: Mapping[str, Any], suite_config: Mapping[str, Any]
) -> tuple[Any, Any, Any, Any]:
    """Load and freeze the exact registered Qwen/tokenizer pair.

    Device placement, attention implementation and memory policy remain runtime
    choices through ``model_load_kwargs``.  Options that alter the registered
    weights or precision semantics are rejected by this reference loader.
    """

    registered = suite_config["language_model"]
    if registered.get("thinking") is not False:
        raise ContractError("suite language model must explicitly disable thinking")
    if runtime.get("model_revision", registered["revision"]) != registered["revision"]:
        raise ContractError("runtime model revision differs from suite config")
    if (
        runtime.get("tokenizer_revision", registered["tokenizer_revision"])
        != registered["tokenizer_revision"]
    ):
        raise ContractError("runtime tokenizer revision differs from suite config")
    source = str(runtime.get("model_path_or_id", registered["model_id"]))
    tokenizer_source = str(runtime.get("tokenizer_path_or_id", source))
    attestation = runtime.get("execution_attestation", {})
    local_model = source != registered["model_id"]
    local_tokenizer = tokenizer_source != registered["tokenizer_id"]
    if (local_model or local_tokenizer) and (
        not isinstance(attestation, Mapping)
        or attestation.get("verification_basis") != "trusted_server_attestation"
    ):
        raise ContractError(
            "a local model/tokenizer snapshot cannot self-certify as "
            "programmatically_verified; use trusted_server_attestation or a "
            "server adapter that verifies a registered content manifest"
        )
    if (
        local_tokenizer
        and runtime.get("local_tokenizer_revision") != registered["tokenizer_revision"]
    ):
        raise ContractError(
            "separate tokenizer source lacks registered revision attestation"
        )
    model_source_identity(runtime, suite_config)
    torch, transformers, peft = _imports()
    source_kwargs = (
        {"revision": registered["revision"]} if source == registered["model_id"] else {}
    )
    tokenizer_source_kwargs = (
        {"revision": registered["tokenizer_revision"]}
        if tokenizer_source == registered["tokenizer_id"]
        else {}
    )
    tokenizer_kwargs = dict(runtime.get("tokenizer_load_kwargs", {}))
    if "revision" in tokenizer_kwargs:
        raise ContractError("tokenizer_load_kwargs cannot override revision")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        tokenizer_source, **tokenizer_source_kwargs, **tokenizer_kwargs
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
        raise ContractError("model_load_kwargs overrides registered model state")
    kwargs["torch_dtype"] = resolve_dtype(torch, str(runtime.get("dtype", "bfloat16")))
    model = _model_class(transformers).from_pretrained(
        source, **source_kwargs, **kwargs
    )
    actual_revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    if actual_revision is not None and str(actual_revision) != registered["revision"]:
        raise ContractError("loaded model revision differs from suite config")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return torch, peft, model, tokenizer


def input_device(model: Any) -> Any:
    embeddings = model.get_input_embeddings()
    if embeddings is None:
        raise ContractError("language model does not expose input embeddings")
    try:
        return next(embeddings.parameters()).device
    except StopIteration as exc:
        raise ContractError("input embedding module has no parameters") from exc


def hidden_size(model: Any) -> int:
    embeddings = model.get_input_embeddings()
    weight = getattr(embeddings, "weight", None)
    if weight is None or weight.ndim != 2:
        raise ContractError("language model input embedding shape is unavailable")
    return int(weight.shape[-1])


def _excluded(name: str) -> bool:
    parts = tuple(part.lower() for part in name.split("."))
    return any(
        fragment in part for fragment in EXCLUDED_LANGUAGE_PARTS for part in parts
    )


def discover_language_linear_targets(model: Any) -> dict[str, Any]:
    """Resolve Linear modules under exactly one text-transformer backbone."""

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
        raise ContractError(f"could not resolve one language backbone: {sorted(roots)}")
    root = next(iter(roots))
    targets = sorted(
        name
        for name, module in modules.items()
        if name.startswith(root + ".")
        and not _excluded(name)
        and isinstance(module, torch.nn.Linear)
    )
    if not targets:
        raise ContractError("no language-backbone Linear modules were found")
    return {"language_root": root, "target_modules": targets}


def inject_registered_lora(
    model: Any,
    *,
    target_modules: Sequence[str],
    suite_config: Mapping[str, Any],
) -> Any:
    _, _, peft = _imports()
    training = suite_config["training"]
    return peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
            lora_dropout=float(training["lora_dropout"]),
            bias="none",
            target_modules=list(target_modules),
            task_type="CAUSAL_LM",
            inference_mode=False,
        ),
    )


def load_lora(model: Any, path: str | Path, *, trainable: bool) -> Any:
    _, _, peft = _imports()
    return peft.PeftModel.from_pretrained(model, str(path), is_trainable=trainable)


def trainable_names(module: Any) -> list[str]:
    return [
        name for name, parameter in module.named_parameters() if parameter.requires_grad
    ]
