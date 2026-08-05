from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import Any, Mapping

from .common import (
    ContractError,
    package_root,
    read_json,
    read_jsonl,
    safe_resolve,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config
from .panel import PANEL_MANIFEST, PUBLIC_REQUESTS


SENSITIVE_KEY_FRAGMENTS = ("api_key", "password", "secret", "token")
FORBIDDEN_LOAD_KEYS = {
    "adapter",
    "adapter_path",
    "dtype",
    "load_in_4bit",
    "load_in_8bit",
    "quantization_config",
    "revision",
    "torch_dtype",
}
FORBIDDEN_PROCESSOR_LOAD_KEYS = {
    "do_resize",
    "image_mean",
    "image_std",
    "max_pixels",
    "merge_size",
    "min_pixels",
    "patch_size",
    "resample",
    "size",
    "temporal_patch_size",
}


def extract_answer(raw_text: str, *, thinking: bool) -> str:
    raw = raw_text.strip()
    if thinking and "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    return raw


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): (
                "<redacted>"
                if any(
                    fragment in str(key).lower()
                    for fragment in SENSITIVE_KEY_FRAGMENTS
                )
                else _redact(child)
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact(child) for child in value]
    return value


def _validate_runtime(runtime: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    model = config["formal_run"]["model_binding"]
    for field in (
        "model_id",
        "revision",
        "adapter",
        "new_training",
        "precision",
        "quantization",
    ):
        if runtime.get(field) != model[field]:
            raise ContractError(f"runtime model binding differs: {field}")
    if not isinstance(runtime.get("backend_id"), str) or not runtime["backend_id"]:
        raise ContractError("runtime backend_id is required")
    if runtime.get("request_seed_applied") is not True:
        raise ContractError("runtime must apply the registered per-request seed")
    for field in ("model_load_kwargs", "processor_load_kwargs"):
        value = runtime.get(field, {})
        if not isinstance(value, Mapping):
            raise ContractError(f"runtime {field} must be an object")
        overlap = FORBIDDEN_LOAD_KEYS & {str(key).lower() for key in value}
        if field == "processor_load_kwargs":
            overlap |= FORBIDDEN_PROCESSOR_LOAD_KEYS & {
                str(key).lower() for key in value
            }
        if overlap:
            raise ContractError(
                f"runtime {field} overrides scientific model state: {sorted(overlap)}"
            )


def _dtype(torch: Any, precision: str) -> Any:
    values = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    try:
        return values[precision]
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
    raise ContractError("installed Transformers has no compatible Qwen loader")


def _load_reference(runtime: Mapping[str, Any], config: Mapping[str, Any]):
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ContractError("reference runner requires torch and transformers") from exc
    processor_class = getattr(transformers, "AutoProcessor", None)
    if processor_class is None:
        raise ContractError("installed Transformers has no AutoProcessor")
    model_binding = config["formal_run"]["model_binding"]
    processor = processor_class.from_pretrained(
        model_binding["model_id"],
        revision=model_binding["revision"],
        **dict(runtime.get("processor_load_kwargs", {})),
    )
    model_kwargs = dict(runtime.get("model_load_kwargs", {}))
    model_kwargs["dtype"] = _dtype(torch, str(model_binding["precision"]))
    model = _model_class(transformers).from_pretrained(
        model_binding["model_id"],
        revision=model_binding["revision"],
        **model_kwargs,
    )
    actual_revision = getattr(model.config, "_commit_hash", None)
    if actual_revision is not None and str(actual_revision) != model_binding["revision"]:
        raise ContractError("loaded model revision differs from config")
    model.eval()
    return torch, transformers, model, processor, str(
        actual_revision or model_binding["revision"]
    )


def _input_device(model: Any) -> Any:
    model_device = getattr(model, "device", None)
    if model_device is not None and getattr(model_device, "type", None) != "meta":
        return model_device
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise ContractError("cannot determine model input device")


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


def _messages(root: Path, model_input: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
    system_text = model_input.get("system_text")
    user_text = model_input.get("user_text")
    assets = model_input.get("ordered_image_assets")
    if (
        not isinstance(system_text, str)
        or not isinstance(user_text, str)
        or not isinstance(assets, list)
    ):
        raise ContractError("request model_input fields differ")
    if assets:
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for asset in assets:
            if not isinstance(asset, Mapping):
                raise ContractError("image asset entry must be an object")
            path = safe_resolve(root, str(asset.get("asset_relpath")))
            expected_sha = asset.get("sha256")
            if not path.is_file() or sha256_file(path) != expected_sha:
                raise ContractError("runtime image asset identity differs")
            content.append({"type": "image", "image": str(path)})
        user_content: Any = content
    else:
        user_content = user_text
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_content},
    ], len(assets)


def _observed_image_count(encoded: Any, expected: int) -> int:
    if expected == 0:
        return 0
    grid = encoded.get("image_grid_thw") if isinstance(encoded, Mapping) else getattr(
        encoded, "image_grid_thw", None
    )
    if grid is None or not hasattr(grid, "shape"):
        raise ContractError("processor cannot prove that every RGB image was consumed")
    shape = tuple(int(value) for value in grid.shape)
    if len(shape) != 2 or shape[0] != expected or shape[1] != 3:
        raise ContractError(
            f"processor image grid differs: observed={shape}, expected=[{expected},3]"
        )
    return expected


def _audit_public_run_input(
    root: Path, panel: Path, config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    manifest = read_json(panel / PANEL_MANIFEST)
    requests = read_jsonl(panel / PUBLIC_REQUESTS)
    unique_by(requests, "request_id", label="public requests")
    formal = config["formal_run"]
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("protocol_id") != config["protocol_id"]
        or manifest.get("model_binding") != formal["model_binding"]
        or manifest.get("generation_profile") != formal["generation_profile"]
        or manifest.get("active_paths") != formal["active_paths"]
        or manifest.get("request_count") != formal["request_count"]
        or manifest.get("files", {}).get(str(PUBLIC_REQUESTS))
        != sha256_file(panel / PUBLIC_REQUESTS)
        or manifest.get("source_sha256", {}).get("config")
        != sha256_file(root / "config/experiment.json")
        or len(requests) != formal["request_count"]
    ):
        raise ContractError("public run input differs from the frozen panel")
    return requests


def run_reference_hf(
    panel_dir: str | Path,
    output_path: str | Path,
    run_meta_path: str | Path,
    runtime_path: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    """Portable sequential reference; the server may replace only this backend."""

    root = package_root() if base is None else Path(base)
    config = load_config(root)
    panel = Path(panel_dir)
    output = Path(output_path)
    meta_path = Path(run_meta_path)
    if output.exists() or meta_path.exists():
        raise ContractError("refusing to overwrite an existing model run")
    requests = _audit_public_run_input(root, panel, config)
    panel_manifest = read_json(panel / PANEL_MANIFEST)
    runtime = read_json(runtime_path)
    if not isinstance(runtime, Mapping):
        raise ContractError("runtime file must contain one JSON object")
    _validate_runtime(runtime, config)
    torch, transformers, model, processor, actual_revision = _load_reference(
        runtime, config
    )
    device = _input_device(model)
    generation = config["formal_run"]["generation_profile"]
    logits_processor_class = getattr(transformers, "LogitsProcessorList", None)
    if logits_processor_class is None:
        raise ContractError("Transformers cannot apply the registered presence penalty")

    responses: list[dict[str, Any]] = []
    for request in requests:
        started = time.perf_counter()
        seed = int(request["request_seed"])
        torch.manual_seed(seed)
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        messages, expected_images = _messages(root, request["model_input"])
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=True,
            truncation=False,
        )
        observed_images = _observed_image_count(encoded, expected_images)
        prompt_length = int(encoded["input_ids"].shape[-1])
        if hasattr(encoded, "to"):
            encoded = encoded.to(device)
        else:
            encoded = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in encoded.items()
            }
        generate_kwargs = {
            "max_new_tokens": int(generation["max_new_tokens"]),
            "do_sample": True,
            "temperature": float(generation["temperature"]),
            "top_p": float(generation["top_p"]),
            "top_k": int(generation["top_k"]),
            "logits_processor": logits_processor_class(
                [
                    _GeneratedPresencePenalty(
                        prompt_length=prompt_length,
                        penalty=float(generation["presence_penalty"]),
                    )
                ]
            ),
        }
        with torch.inference_mode():
            generated = model.generate(**encoded, **generate_kwargs)
        suffix = generated[0, prompt_length:]
        raw_text = processor.decode(
            suffix,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        output_tokens = int(suffix.shape[-1])
        latency = time.perf_counter() - started
        responses.append(
            {
                "schema_version": 1,
                "request_id": request["request_id"],
                "input_sha256": request["input_sha256"],
                "request_seed": seed,
                "raw_text": raw_text,
                "answer_text": extract_answer(raw_text, thinking=True),
                "runtime_error": None,
                "truncated": output_tokens >= int(generation["max_new_tokens"]),
                "input_tokens": prompt_length,
                "output_tokens": output_tokens,
                "image_count": observed_images,
                "latency_seconds": latency,
                "mock": False,
            }
        )
    write_jsonl(output, responses)
    write_json(
        meta_path,
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "backend_id": runtime["backend_id"],
            "model_binding": {
                **config["formal_run"]["model_binding"],
                "revision": actual_revision,
            },
            "generation_profile": generation,
            "request_seed_applied": True,
            "config_sha256": sha256_file(root / "config/experiment.json"),
            "panel_manifest_sha256": sha256_file(panel / PANEL_MANIFEST),
            "requests_sha256": sha256_file(panel / PUBLIC_REQUESTS),
            "responses_sha256": sha256_file(output),
            "rows": len(responses),
            "runtime_errors": 0,
            "mock": False,
            "performance_gate": None,
            "runtime": _redact(dict(runtime)),
            "panel_data_role": panel_manifest["data_role"],
        },
    )
    return {
        "responses": len(responses),
        "runtime_errors": 0,
        "output": str(output),
        "run_meta": str(meta_path),
    }
