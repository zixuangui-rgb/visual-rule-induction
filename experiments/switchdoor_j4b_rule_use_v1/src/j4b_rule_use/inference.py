from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Mapping

from .common import (
    ContractError,
    package_root,
    read_json,
    read_jsonl,
    refuse_existing,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config
from .panel import audit_panel_files


SENSITIVE_KEY_FRAGMENTS = ("api_key", "password", "secret", "token")
FORBIDDEN_LOAD_KWARGS = {
    "adapter_path",
    "dtype",
    "load_in_4bit",
    "load_in_8bit",
    "quantization_config",
    "revision",
    "torch_dtype",
}


def response_meta_path(path: str | Path) -> Path:
    return Path(path).with_suffix(".meta.json")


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
                if any(fragment in str(key).lower() for fragment in SENSITIVE_KEY_FRAGMENTS)
                else _redact(child)
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact(child) for child in value]
    return value


def _validate_runtime(runtime: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    model = config["model"]
    if (
        runtime.get("model_id") != model["model_id"]
        or runtime.get("revision") != model["revision"]
        or runtime.get("adapter_path") is not None
        or runtime.get("new_training") is not False
        or runtime.get("precision") != model["precision"]
        or runtime.get("quantization") != model["quantization"]
    ):
        raise ContractError("runtime model state differs from the registered bare J4B model")
    if not isinstance(runtime.get("backend_id"), str) or not runtime["backend_id"]:
        raise ContractError("runtime backend_id is required")
    for field in ("model_load_kwargs", "processor_load_kwargs"):
        if not isinstance(runtime.get(field, {}), Mapping):
            raise ContractError(f"runtime {field} must be an object")
        overlap = FORBIDDEN_LOAD_KWARGS & {
            str(key).lower() for key in runtime.get(field, {}).keys()
        }
        if overlap:
            raise ContractError(f"runtime {field} overrides scientific model state: {sorted(overlap)}")
    if runtime.get("request_seed_applied") is not True:
        raise ContractError(
            "the reference runner applies paired seeds; runtime must record true"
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


def _load_reference(runtime: Mapping[str, Any], config: Mapping[str, Any]):
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ContractError("reference runner requires torch and transformers") from exc
    processor_class = getattr(transformers, "AutoProcessor", None) or getattr(
        transformers, "AutoTokenizer", None
    )
    if processor_class is None:
        raise ContractError("installed Transformers has no AutoProcessor/AutoTokenizer")
    processor = processor_class.from_pretrained(
        config["model"]["model_id"],
        revision=config["model"]["revision"],
        **dict(runtime.get("processor_load_kwargs", {})),
    )
    model_kwargs = dict(runtime.get("model_load_kwargs", {}))
    model_kwargs["dtype"] = _dtype(torch, str(runtime["precision"]))
    model = _model_class(transformers).from_pretrained(
        config["model"]["model_id"],
        revision=config["model"]["revision"],
        **model_kwargs,
    )
    actual_revision = getattr(model.config, "_commit_hash", None)
    if actual_revision is not None and str(actual_revision) != config["model"]["revision"]:
        raise ContractError("loaded model revision differs from config")
    model.eval()
    return torch, transformers, model, processor, str(
        actual_revision or config["model"]["revision"]
    )


def _input_device(model: Any) -> Any:
    model_device = getattr(model, "device", None)
    if model_device is not None and getattr(model_device, "type", None) != "meta":
        return model_device
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise ContractError("cannot determine model input device")


def run_reference_hf(
    panel_dir: str | Path,
    output_path: str | Path,
    runtime_path: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    """Portable sequential reference; the server may replace this backend."""

    root = package_root() if base is None else Path(base)
    config = load_config(root)
    request_path = Path(panel_dir) / "public/requests.jsonl"
    output = Path(output_path)
    meta_path = response_meta_path(output)
    refuse_existing((output, meta_path))
    audit_panel_files(panel_dir, base=root)
    requests = read_jsonl(request_path)
    if len(requests) != int(config["design"]["request_count"]):
        raise ContractError("public request denominator differs from config")
    unique_by(requests, "request_id", label="public request")
    runtime = read_json(runtime_path)
    if not isinstance(runtime, Mapping):
        raise ContractError("runtime file must contain one JSON object")
    _validate_runtime(runtime, config)
    torch, transformers, model, processor, actual_revision = _load_reference(
        runtime, config
    )
    device = _input_device(model)
    generation = config["generation_profile"]
    logits_processor_class = getattr(transformers, "LogitsProcessorList", None)
    if bool(generation["do_sample"]) and logits_processor_class is None:
        raise ContractError("Transformers cannot apply the registered presence penalty")
    responses: list[dict[str, Any]] = []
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
        raw_text = processor.decode(
            suffix,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        output_tokens = int(suffix.shape[-1])
        responses.append(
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
    write_jsonl(output, responses)
    write_json(
        meta_path,
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "backend_id": runtime["backend_id"],
            "model_id": config["model"]["model_id"],
            "revision": actual_revision,
            "adapter_path": None,
            "new_training": False,
            "precision": runtime["precision"],
            "quantization": runtime["quantization"],
            "generation_profile": generation,
            "request_seed_applied": runtime["request_seed_applied"],
            "request_file_sha256": sha256_file(request_path),
            "response_file_sha256": sha256_file(output),
            "rows": len(responses),
            "runtime_errors": 0,
            "mock": False,
            "performance_gate": None,
            "runtime": _redact(dict(runtime)),
        },
    )
    return {"responses": len(responses), "output": str(output), "runtime_errors": 0}
