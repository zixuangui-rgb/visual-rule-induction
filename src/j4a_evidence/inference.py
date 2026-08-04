from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Mapping

from .common import (
    ContractError,
    package_root,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .config import load_config
from .requests import audit_requests


SENSITIVE_KEY_FRAGMENTS = ("api_key", "password", "secret", "token")
ANSWER_EXTRACTION_ID = "suffix_after_last_think_end_marker_else_complete_decoded_suffix"
SEMANTIC_POSTPROCESSING_ID = "none"
REQUEST_CONTEXT_MANAGEMENT_ID = "fresh_chat_template_and_no_cross_request_kv_state"
ALLOWED_MODEL_LOAD_KWARGS = {
    "attn_implementation",
    "cache_dir",
    "device_map",
    "device_mesh",
    "force_download",
    "local_files_only",
    "low_cpu_mem_usage",
    "max_memory",
    "offload_buffers",
    "offload_folder",
    "offload_state_dict",
    "proxies",
    "resume_download",
    "token",
    "tp_plan",
    "trust_remote_code",
    "use_auth_token",
    "use_flash_attention_2",
    "use_safetensors",
    "weights_only",
}
ALLOWED_PROCESSOR_LOAD_KWARGS = {
    "cache_dir",
    "force_download",
    "local_files_only",
    "proxies",
    "resume_download",
    "token",
    "trust_remote_code",
    "use_auth_token",
    "use_fast",
}


def response_meta_path(path: str | Path) -> Path:
    return Path(path).with_suffix(".meta.json")


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): (
                "<redacted>"
                if any(
                    fragment in str(key).lower() for fragment in SENSITIVE_KEY_FRAGMENTS
                )
                else _redact(child)
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact(child) for child in value]
    return value


def extract_answer(raw_text: str, *, thinking: bool) -> str:
    """Remove only the native thinking segment; never repair answer semantics."""

    raw = raw_text.strip()
    if thinking and "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    return raw


def _validate_runtime(runtime: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    if (
        runtime.get("model_id") != config["model"]["model_id"]
        or runtime.get("revision") != config["model"]["revision"]
        or runtime.get("adapter_path") is not None
        or runtime.get("precision") != config["model"]["precision"]
        or runtime.get("quantization") != config["model"]["quantization"]
    ):
        raise ContractError(
            "runtime must use the bound bare Qwen3.5-9B in BF16 without quantization"
        )
    if not isinstance(runtime.get("backend_id"), str) or not runtime["backend_id"]:
        raise ContractError("runtime backend_id is required")
    if not isinstance(runtime.get("model_load_kwargs", {}), Mapping):
        raise ContractError("model_load_kwargs must be an object")
    if not isinstance(runtime.get("processor_load_kwargs", {}), Mapping):
        raise ContractError("processor_load_kwargs must be an object")
    model_keys = {
        str(key).lower() for key in runtime.get("model_load_kwargs", {}).keys()
    }
    processor_keys = {
        str(key).lower() for key in runtime.get("processor_load_kwargs", {}).keys()
    }
    forbidden_model = sorted(model_keys - ALLOWED_MODEL_LOAD_KWARGS)
    forbidden_processor = sorted(processor_keys - ALLOWED_PROCESSOR_LOAD_KWARGS)
    if forbidden_model or forbidden_processor:
        raise ContractError(
            "runtime load kwargs may not override model or processor identity: "
            f"model={forbidden_model}, processor={forbidden_processor}"
        )
    inference_contract = config["inference_contract"]
    if runtime.get("answer_extraction") != inference_contract["answer_extraction"]:
        raise ContractError("runtime answer extraction contract differs")
    if (
        runtime.get("semantic_postprocessing")
        != inference_contract["semantic_postprocessing"]
    ):
        raise ContractError("semantic postprocessing must be disabled")
    if (
        runtime.get("request_context_management")
        != inference_contract["request_context_management"]
    ):
        raise ContractError(
            "each request must use fresh context without cross-request KV"
        )


def _dtype(torch: Any, precision: str) -> Any:
    aliases = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return aliases[precision.lower()]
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
    """Apply OpenAI/vLLM presence semantics to generated tokens only."""

    def __init__(self, *, prompt_length: int, penalty: float) -> None:
        if prompt_length <= 0 or not -2.0 <= penalty <= 2.0:
            raise ContractError("presence-penalty configuration is invalid")
        self.prompt_length = prompt_length
        self.penalty = penalty

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        generated = input_ids[:, self.prompt_length :]
        if int(generated.shape[-1]) == 0 or self.penalty == 0:
            return scores
        for batch_index in range(int(generated.shape[0])):
            scores[batch_index, generated[batch_index].unique()] -= self.penalty
        return scores


def _presence_penalty_list(*, prompt_length: int, penalty: float) -> Any:
    transformers = importlib.import_module("transformers")
    processor_list = getattr(transformers, "LogitsProcessorList", None)
    if processor_list is None:
        raise ContractError("installed Transformers cannot apply presence penalty")
    return processor_list(
        [_GeneratedPresencePenalty(prompt_length=prompt_length, penalty=penalty)]
    )


def _load_reference(runtime: Mapping[str, Any], config: Mapping[str, Any]):
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ContractError("reference runner requires torch and transformers") from exc
    processor_class = getattr(transformers, "AutoProcessor", None)
    if processor_class is None:
        raise ContractError("installed Transformers has no AutoProcessor")
    processor_kwargs = dict(runtime.get("processor_load_kwargs", {}))
    model_kwargs = dict(runtime.get("model_load_kwargs", {}))
    model_kwargs["dtype"] = _dtype(torch, str(runtime["precision"]))
    processor = processor_class.from_pretrained(
        config["model"]["model_id"],
        revision=config["model"]["revision"],
        **processor_kwargs,
    )
    model = _model_class(transformers).from_pretrained(
        config["model"]["model_id"],
        revision=config["model"]["revision"],
        **model_kwargs,
    )
    actual_revision = getattr(model.config, "_commit_hash", None)
    if (
        actual_revision is not None
        and str(actual_revision) != config["model"]["revision"]
    ):
        raise ContractError(
            "loaded checkpoint revision differs from the bound revision"
        )
    model.eval()
    return torch, model, processor, str(actual_revision or config["model"]["revision"])


def _input_device(model: Any) -> Any:
    model_device = getattr(model, "device", None)
    if model_device is not None and getattr(model_device, "type", None) != "meta":
        return model_device
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise ContractError("cannot determine model input device")


def run_reference_hf(
    request_path: str | Path,
    output_path: str | Path,
    runtime_path: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    """Portable reference only; the server may replace the execution backend."""

    root = package_root() if base is None else Path(base)
    config = load_config(root)
    request_file = Path(request_path)
    output_file = Path(output_path)
    meta_file = response_meta_path(output_file)
    if output_file.exists() or meta_file.exists():
        raise ContractError("refusing to overwrite a response run")
    audit_requests(request_file.parent, base=root)
    requests = read_jsonl(request_file)
    if not requests:
        raise ContractError("request panel is empty")
    profiles = {str(row["profile"]) for row in requests}
    if len(profiles) != 1:
        raise ContractError("one reference run must contain one generation profile")
    profile_name = profiles.pop()
    generation = config["generation_profiles"].get(profile_name)
    if not isinstance(generation, Mapping):
        raise ContractError("request generation profile is not registered")
    runtime = read_json(runtime_path)
    if not isinstance(runtime, Mapping):
        raise ContractError("runtime file must contain one JSON object")
    _validate_runtime(runtime, config)
    torch, model, processor, actual_revision = _load_reference(runtime, config)
    input_device = _input_device(model)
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
        input_length = int(encoded["input_ids"].shape[-1])
        if hasattr(encoded, "to"):
            encoded = encoded.to(input_device)
        else:
            encoded = {
                key: value.to(input_device) if hasattr(value, "to") else value
                for key, value in encoded.items()
            }
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": int(generation["max_new_tokens"]),
            "do_sample": bool(generation["do_sample"]),
        }
        if generate_kwargs["do_sample"]:
            for key in (
                "temperature",
                "top_p",
                "top_k",
            ):
                generate_kwargs[key] = generation[key]
            generate_kwargs["logits_processor"] = _presence_penalty_list(
                prompt_length=input_length,
                penalty=float(generation["presence_penalty"]),
            )
        with torch.inference_mode():
            generated = model.generate(**encoded, **generate_kwargs)
        suffix = generated[0, input_length:]
        raw_text = processor.decode(
            suffix,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        output_tokens = int(suffix.shape[-1])
        responses.append(
            {
                "schema_version": 1,
                "request_id": str(request["request_id"]),
                "sample_id": str(request["sample_id"]),
                "root_id": str(request["root_id"]),
                "profile": profile_name,
                "condition": str(request["condition"]),
                "messages_sha256": str(request["messages_sha256"]),
                "request_seed": seed,
                "raw_text": raw_text,
                "answer_text": extract_answer(
                    raw_text, thinking=bool(generation["enable_thinking"])
                ),
                "runtime_error": None,
                "truncated": output_tokens >= int(generation["max_new_tokens"]),
                "input_tokens": input_length,
                "output_tokens": output_tokens,
            }
        )
    write_jsonl(output_file, responses)
    write_json(
        meta_file,
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "backend_id": runtime["backend_id"],
            "model_id": config["model"]["model_id"],
            "model_revision": actual_revision,
            "adapter_path": None,
            "new_training": False,
            "precision": runtime["precision"],
            "quantization": runtime["quantization"],
            "profile": profile_name,
            "generation_profile": dict(generation),
            "config_sha256": sha256_file(root / "config/experiment.json"),
            "requests_sha256": sha256_file(request_file),
            "responses_sha256": sha256_file(output_file),
            "rows": len(responses),
            "runtime_errors": 0,
            "answer_extraction": ANSWER_EXTRACTION_ID,
            "semantic_postprocessing": SEMANTIC_POSTPROCESSING_ID,
            "request_context_management": REQUEST_CONTEXT_MANAGEMENT_ID,
            "runtime": _redact(dict(runtime)),
        },
    )
    return {
        "profile": profile_name,
        "requests": len(requests),
        "responses": len(responses),
        "runtime_errors": 0,
        "output": str(output_file),
    }
