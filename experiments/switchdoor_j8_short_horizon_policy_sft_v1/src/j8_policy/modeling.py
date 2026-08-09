"""Environment-adaptable loading for the frozen base plus J6 projector and LoRA."""

from __future__ import annotations

import hashlib
import importlib
import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import LORA_RANK, PROTOCOL_ID, ContractError


def read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ContractError(f"{path} must contain one JSON object")
    return value


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_identity(files: Mapping[str, str]) -> str:
    payload = json.dumps(
        dict(sorted(files.items())), separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_policy_artifact(checkpoint: str | Path) -> dict[str, Any]:
    """Verify weights and scientific training metadata as one checkpoint identity."""

    root = Path(checkpoint)
    manifest_path = root / "artifact_manifest.json"
    manifest = read_json(manifest_path)
    files = manifest.get("files")
    if (
        manifest.get("schema_version") != 1
        or not isinstance(files, Mapping)
        or not files
        or "projector.pt" not in files
    ):
        raise ContractError("policy artifact manifest differs")
    observed_loadable = {
        path.relative_to(root).as_posix()
        for path in (root / "lora").rglob("*")
        if path.is_file()
    }
    if (root / "projector.pt").is_file():
        observed_loadable.add("projector.pt")
    if observed_loadable != set(files):
        raise ContractError("policy checkpoint has missing or unregistered loadable files")
    normalized: dict[str, str] = {}
    for name, expected in files.items():
        relative = Path(str(name))
        if relative.is_absolute() or ".." in relative.parts:
            raise ContractError("policy artifact manifest contains an unsafe path")
        source = root / relative
        if not source.is_file() or not isinstance(expected, str):
            raise ContractError("policy checkpoint file is missing")
        actual = sha256_file(source)
        if actual != expected:
            raise ContractError("policy checkpoint weights differ from their manifest")
        normalized[relative.as_posix()] = actual
    identity = _artifact_identity(normalized)
    if manifest.get("artifact_identity") != identity:
        raise ContractError("policy checkpoint artifact identity differs")
    metadata_path = root / "training_meta.json"
    metadata_sha256 = sha256_file(metadata_path) if metadata_path.is_file() else None
    if metadata_sha256 != manifest.get("training_meta_sha256"):
        raise ContractError("policy checkpoint training metadata differs")
    metadata = read_json(metadata_path)
    if metadata.get("checkpoint_artifact_identity") != identity:
        raise ContractError("training metadata is bound to different policy weights")
    checkpoint_identity = _artifact_identity(
        {"weights": identity, "training_meta": str(metadata_sha256)}
    )
    if manifest.get("checkpoint_identity") != checkpoint_identity:
        raise ContractError("complete policy checkpoint identity differs")
    return {
        "files": normalized,
        "artifact_identity": identity,
        "training_meta_sha256": metadata_sha256,
        "checkpoint_identity": checkpoint_identity,
    }


def set_seed(seed: int, torch: Any) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _imports() -> tuple[Any, Any, Any]:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        peft = importlib.import_module("peft")
    except ImportError as exc:  # pragma: no cover - server runtime dependency
        raise RuntimeError("J8 model execution requires torch, transformers and peft") from exc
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
    raise ContractError("installed Transformers has no compatible causal LM loader")


def _input_device(model: Any) -> Any:
    embeddings = model.get_input_embeddings()
    weight = getattr(embeddings, "weight", None)
    if weight is not None and weight.device.type != "meta":
        return weight.device
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise ContractError("could not locate a concrete model input device")


def _load_base(
    runtime: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    torch, transformers, peft = _imports()
    registered = config.get("language_model", {})
    model_id = str(registered.get("model_id", runtime.get("model_path_or_id", "")))
    revision = str(registered.get("revision", runtime.get("model_revision", "")))
    artifacts = runtime.get("artifacts", {})
    artifact_source = (
        artifacts.get("language_model") if isinstance(artifacts, Mapping) else None
    )
    runtime_source = runtime.get("model_path_or_id")
    source = str(runtime_source or artifact_source or model_id)
    if not source:
        raise ContractError("runtime/model config does not identify the base model")
    if registered.get("revision") and runtime.get("model_revision", revision) != revision:
        raise ContractError("runtime base revision differs from the registered revision")
    if source != model_id:
        if not Path(source).expanduser().exists():
            raise ContractError("local language-model snapshot does not exist")
        if runtime.get("local_model_revision") != revision:
            raise ContractError(
                "local model requires an explicit registered-revision attestation"
            )
    dtype_name = str(runtime.get("dtype", "bfloat16"))
    try:
        dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    except KeyError as exc:
        raise ContractError("reference backend supports bfloat16 or float32") from exc
    source_kwargs = {"revision": revision} if source == model_id and revision else {}
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        source,
        **source_kwargs,
        **dict(runtime.get("tokenizer_load_kwargs", {})),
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
    if forbidden & set(model_kwargs):
        raise ContractError("runtime model kwargs alter registered model state")
    model_kwargs["torch_dtype"] = dtype
    base_model = _model_class(transformers).from_pretrained(
        source, **source_kwargs, **model_kwargs
    )
    actual_revision = getattr(getattr(base_model, "config", None), "_commit_hash", None)
    if actual_revision is not None and str(actual_revision) != revision:
        raise ContractError("loaded language-model revision differs")
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)
    return (
        torch,
        peft,
        base_model,
        tokenizer,
        {
            "model_id": model_id or source,
            "revision": revision or None,
            "runtime_source": source,
            "source_mode": (
                "registered_huggingface_revision"
                if source == model_id
                else "server_attested_local_snapshot_revision"
            ),
            "dtype": dtype_name,
        },
    )


def discover_language_lora_targets(model: Any) -> list[str]:
    """Return exact language projection paths while excluding any visual tower."""

    torch, _, _ = _imports()
    modules = dict(model.named_modules())
    roots: set[str] = set()
    for name, module in modules.items():
        if name.split(".")[-1].lower() not in {"language_model", "text_model"}:
            continue
        layers = getattr(module, "layers", None)
        if isinstance(layers, torch.nn.ModuleList) and layers:
            roots.add(name)
    if not roots:
        for name, module in modules.items():
            if (
                name.endswith(".layers")
                and isinstance(module, torch.nn.ModuleList)
                and len(module) > 0
                and not any(marker in name.lower() for marker in ("vision", "visual"))
            ):
                roots.add(name[: -len(".layers")])
    if len(roots) != 1:
        raise ContractError(
            f"could not resolve exactly one language backbone: {sorted(roots)}"
        )
    language_root = next(iter(roots))
    suffixes = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    excluded = ("vision", "visual", "merger", "connector", "projector", "lm_head")
    targets: list[str] = []
    for name, module in modules.items():
        lower_name = name.lower()
        if (
            name.startswith(language_root + ".")
            and isinstance(module, torch.nn.Linear)
            and name.split(".")[-1] in suffixes
            and not any(marker in lower_name for marker in excluded)
        ):
            targets.append(name)
    if not targets:
        raise ContractError("could not discover language projection modules for LoRA")
    return sorted(set(targets))


def _inject_rank16_lora(
    model: Any, peft: Any, config: Mapping[str, Any]
) -> tuple[Any, list[str]]:
    lora = config.get("training", {}).get("lora", {})
    if int(lora.get("rank", LORA_RANK)) != LORA_RANK:
        raise ContractError("J8 LoRA rank is fixed at 16")
    targets = discover_language_lora_targets(model)
    lora_config = peft.LoraConfig(
        r=LORA_RANK,
        lora_alpha=int(lora.get("alpha", 32)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        bias="none",
        task_type=getattr(peft.TaskType, "CAUSAL_LM", "CAUSAL_LM"),
        target_modules=targets,
    )
    return peft.get_peft_model(model, lora_config), targets


def audit_trainable_scope(model: Any) -> dict[str, Any]:
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    invalid = [
        name
        for name in names
        if not name.startswith("projector.") and "lora_" not in name.lower()
    ]
    if invalid:
        raise ContractError(f"parameters outside projector/LoRA are trainable: {invalid[:8]}")
    if not any(name.startswith("projector.") for name in names):
        raise ContractError("projector has no trainable parameters")
    if not any("lora_" in name.lower() for name in names):
        raise ContractError("rank-16 LoRA has no trainable parameters")
    return {
        "trainable_parameter_names": names,
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


def build_policy_model(
    *,
    runtime: Mapping[str, Any],
    config: Mapping[str, Any],
    j6_projector_checkpoint: str | Path,
    trainable: bool,
    policy_checkpoint: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build baseline, training, or frozen trained policy from runtime paths.

    Baseline uses the J6 projector and frozen base directly.  A trainable build
    starts from that same state and adds rank-16 LoRA.  A trained checkpoint
    strictly restores both its projector and LoRA adapter.
    """

    from .projector import LatentResamplerProjector, load_j6_projector_checkpoint
    from .soft_prefix import SoftPrefixPolicyLM

    torch, peft, base_model, tokenizer, model_identity = _load_base(runtime, config)
    checkpoint = Path(policy_checkpoint) if policy_checkpoint is not None else None
    j6_sha256 = sha256_file(j6_projector_checkpoint)
    registered_j6_sha256 = runtime.get("j6_projector_sha256")
    if not isinstance(registered_j6_sha256, str) or len(registered_j6_sha256) != 64:
        raise ContractError("runtime must freeze j6_projector_sha256 before J8 preflight")
    if j6_sha256 != registered_j6_sha256:
        raise ContractError("J6 starting projector differs from the frozen runtime binding")
    lora_targets: list[str] = []
    if trainable:
        if checkpoint is not None:
            raise ContractError("reference training always starts from the frozen J6 state")
        base_model, lora_targets = _inject_rank16_lora(base_model, peft, config)
    elif checkpoint is not None:
        verify_policy_artifact(checkpoint)
        lora_dir = checkpoint / "lora"
        if not lora_dir.is_dir():
            raise ContractError("trained policy checkpoint lacks LoRA adapter")
        base_model = peft.PeftModel.from_pretrained(
            base_model, str(lora_dir), is_trainable=False
        )
    for name, parameter in base_model.named_parameters():
        parameter.requires_grad_(bool(trainable and "lora_" in name.lower()))

    embeddings = base_model.get_input_embeddings()
    if embeddings is None or not hasattr(embeddings, "weight"):
        raise ContractError("base model has no input embedding weight")
    projector_config = config.get("projector", {})
    projector = LatentResamplerProjector(
        latent_dim=int(projector_config.get("input_dim", 768)),
        llm_hidden_size=int(embeddings.weight.shape[-1]),
        soft_tokens_per_frame=int(projector_config.get("soft_tokens_per_frame", 4)),
        attention_heads=int(projector_config.get("resampler_heads", 8)),
        mlp_width=int(projector_config.get("mlp_width", 2048)),
        dropout=float(projector_config.get("dropout", 0.0)),
        patch_count=int(projector_config.get("patch_count", 49)),
    )
    projector_source = (
        checkpoint / "projector.pt" if checkpoint is not None else Path(j6_projector_checkpoint)
    )
    load_j6_projector_checkpoint(projector, projector_source)
    device = _input_device(base_model)
    projector.to(device=device, dtype=torch.float32)
    for parameter in projector.parameters():
        parameter.requires_grad_(trainable)
    model = SoftPrefixPolicyLM(
        base_model=base_model,
        tokenizer=tokenizer,
        projector=projector,
    )
    if trainable:
        scope = audit_trainable_scope(model)
        model.train()
    else:
        model.eval()
        scope = {"trainable_parameter_names": [], "trainable_parameter_count": 0}
    return model, {
        "protocol_id": PROTOCOL_ID,
        "base_model": model_identity,
        "j6_starting_projector_sha256": j6_sha256,
        "loaded_projector_sha256": sha256_file(projector_source),
        "policy_checkpoint": str(checkpoint) if checkpoint is not None else None,
        "lora_rank": LORA_RANK if (trainable or checkpoint is not None) else None,
        "lora_target_modules": lora_targets,
        "trainable_scope": scope,
        "input_device": str(device),
    }


def save_policy_checkpoint(
    model: Any,
    output_dir: str | Path,
    *,
    metadata: Mapping[str, Any],
) -> Path:
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise ContractError(f"refusing to overwrite non-empty checkpoint: {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch, _, _ = _imports()
    torch.save(model.projector.state_dict(), output / "projector.pt")
    model.base_model.save_pretrained(output / "lora")
    weight_paths = [output / "projector.pt", *(output / "lora").rglob("*")]
    files = {
        path.relative_to(output).as_posix(): sha256_file(path)
        for path in weight_paths
        if path.is_file()
    }
    artifact_identity = _artifact_identity(files)
    enriched = dict(metadata)
    enriched["checkpoint_artifact_identity"] = artifact_identity
    write_json(output / "training_meta.json", enriched)
    metadata_sha256 = sha256_file(output / "training_meta.json")
    checkpoint_identity = _artifact_identity(
        {"weights": artifact_identity, "training_meta": metadata_sha256}
    )
    write_json(
        output / "artifact_manifest.json",
        {
            "schema_version": 1,
            "files": dict(sorted(files.items())),
            "artifact_identity": artifact_identity,
            "training_meta_sha256": metadata_sha256,
            "checkpoint_identity": checkpoint_identity,
        },
    )
    return output


__all__ = [
    "audit_trainable_scope",
    "build_policy_model",
    "discover_language_lora_targets",
    "read_json",
    "save_policy_checkpoint",
    "set_seed",
    "sha256_file",
    "verify_policy_artifact",
    "write_json",
]
