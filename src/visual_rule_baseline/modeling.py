"""Qwen3.5 multimodal inference adapter for the dynamic-rule baseline.

This module intentionally owns only the model-facing contract.  Dataset
membership, scoring, and cluster-level analysis live elsewhere.

The implementation follows the public Transformers Qwen3.5 interface:

* one chronological, interleaved multimodal message;
* ``Qwen3_5ForConditionalGeneration`` plus ``AutoProcessor``;
* an explicit ``enable_thinking`` chat-template argument;
* generated tokens are decoded only after removing prompt tokens.

Server-specific placement and acceleration are passed through ``load_kwargs``
or ``input_device``.  They are not scientific conditions.
"""

from __future__ import annotations

import importlib
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


class ModelAdapterError(RuntimeError):
    """The requested model-facing scientific contract could not be honored."""


@dataclass(frozen=True, slots=True)
class LoadedMultimodalModel:
    """A base Qwen3.5 model, optionally wrapped by one inference adapter."""

    model: Any
    processor: Any
    model_id: str
    revision: str
    adapter_path: str | None
    adapter_sha256: str | None
    model_loader: str
    load_kwargs: Mapping[str, Any]
    processor_interface_sha256: str
    model_config_sha256: str
    loader_environment_sha256: str


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    """One registered decoding condition."""

    condition_id: str
    thinking: bool
    do_sample: bool
    max_new_tokens: int
    seed: int
    num_beams: int = 1
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    presence_penalty: float | None = None

    def to_generate_kwargs(self) -> dict[str, Any]:
        if self.max_new_tokens <= 0:
            raise ModelAdapterError("max_new_tokens must be positive")
        if self.num_beams != 1:
            raise ModelAdapterError("this protocol requires num_beams=1")
        kwargs: dict[str, Any] = {
            "do_sample": self.do_sample,
            "num_beams": self.num_beams,
            "max_new_tokens": self.max_new_tokens,
        }
        if self.do_sample:
            if self.temperature is None or self.temperature <= 0:
                raise ModelAdapterError(
                    "sampled generation requires a positive temperature"
                )
            kwargs["temperature"] = self.temperature
            if self.top_p is not None:
                kwargs["top_p"] = self.top_p
            if self.top_k is not None:
                kwargs["top_k"] = self.top_k
        return kwargs


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Raw, auditable output for exactly one episode and one condition."""

    episode_id: str
    condition_id: str
    seed: int
    effective_sampling_seed: int | None
    thinking: bool
    expected_image_count: int
    processor_image_count: int
    prompt_token_count: int
    generated_token_count: int
    raw_text: str
    answer_text: str
    model_id: str
    revision: str
    adapter_path: str | None
    adapter_sha256: str | None
    processor_interface_sha256: str
    model_config_sha256: str
    loader_environment_sha256: str

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def settings_from_protocol(
    protocol: Mapping[str, Any],
    *,
    condition: str,
    seed: int | None = None,
) -> GenerationSettings:
    """Resolve a registered bare-evaluation condition from experiment config.

    ``condition`` is either ``"matched_primary"`` or
    ``"native_thinking_reference"``.  For the latter, the caller must pass one
    of the registered seeds (or omit it only when exactly one seed exists).
    """

    try:
        raw = protocol["bare_evaluation"][condition]
    except KeyError as exc:
        raise ModelAdapterError(f"unknown generation condition: {condition}") from exc
    if not isinstance(raw, Mapping):
        raise ModelAdapterError(f"invalid generation condition: {condition}")

    if condition == "matched_primary":
        if raw.get("thinking") is not False or raw.get("do_sample") is not False:
            raise ModelAdapterError(
                "matched_primary must remain thinking-off and greedy"
            )
        resolved_seed = int(raw["seed"] if seed is None else seed)
        if resolved_seed != int(raw["seed"]):
            raise ModelAdapterError("matched_primary seed differs from protocol")
        return GenerationSettings(
            condition_id="bare_thinking_off",
            thinking=bool(raw["thinking"]),
            do_sample=bool(raw["do_sample"]),
            max_new_tokens=int(raw["max_new_tokens"]),
            seed=resolved_seed,
            num_beams=int(raw.get("num_beams", 1)),
        )

    if condition != "native_thinking_reference":
        raise ModelAdapterError(f"unsupported generation condition: {condition}")
    if raw.get("thinking") is not True or raw.get("do_sample") is not True:
        raise ModelAdapterError(
            "native_thinking_reference must remain thinking-on and sampled"
        )
    registered_seeds = tuple(int(value) for value in raw["seeds"])
    if seed is None:
        if len(registered_seeds) != 1:
            raise ModelAdapterError(
                "native_thinking_reference requires one registered seed"
            )
        resolved_seed = registered_seeds[0]
    else:
        resolved_seed = int(seed)
    if resolved_seed not in registered_seeds:
        raise ModelAdapterError(
            f"thinking seed {resolved_seed} is not registered: {registered_seeds}"
        )
    max_new_tokens = int(raw["reasoning_token_budget"]) + int(
        raw["answer_token_budget"]
    )
    return GenerationSettings(
        condition_id="bare_thinking_on",
        thinking=bool(raw["thinking"]),
        do_sample=bool(raw["do_sample"]),
        max_new_tokens=max_new_tokens,
        seed=resolved_seed,
        temperature=float(raw["temperature"]),
        top_p=float(raw["top_p"]),
        top_k=int(raw["top_k"]),
        presence_penalty=float(raw["presence_penalty"]),
    )


def build_interleaved_messages(
    *,
    prompt_text: str,
    frame_paths: Sequence[str | Path],
    actions: Sequence[str],
    attach_image_payloads: bool = True,
) -> list[dict[str, Any]]:
    """Build ``Frame 0, Action 1, Frame 1, ...`` in one user message.

    For inference, ``attach_image_payloads=True`` puts each local path into its
    corresponding image block.  For TRL vision datasets, use ``False`` and
    supply the ordered PIL images through the dataset's ``images`` column.
    """

    if not prompt_text.strip():
        raise ModelAdapterError("prompt_text is empty")
    if len(frame_paths) != len(actions) + 1:
        raise ModelAdapterError(
            "a history must contain exactly one more frame than action"
        )
    if not frame_paths:
        raise ModelAdapterError("a history must contain at least one frame")

    resolved_paths: list[str] = []
    for raw_path in frame_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise ModelAdapterError(f"frame does not exist: {path}")
        resolved_paths.append(str(path))
    if any(not isinstance(action, str) or not action for action in actions):
        raise ModelAdapterError("every action must be a non-empty string")

    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt_text.rstrip() + "\n\nFrame 0:"}
    ]
    first_image: dict[str, Any] = {"type": "image"}
    if attach_image_payloads:
        first_image["image"] = resolved_paths[0]
    content.append(first_image)
    for index, action in enumerate(actions, start=1):
        content.append(
            {
                "type": "text",
                "text": f"\n\nAction {index}: {action}\nFrame {index}:",
            }
        )
        image_block: dict[str, Any] = {"type": "image"}
        if attach_image_payloads:
            image_block["image"] = resolved_paths[index]
        content.append(image_block)
    return [{"role": "user", "content": content}]


def count_image_blocks(messages: Sequence[Mapping[str, Any]]) -> int:
    """Count model-visible image placeholders without inspecting file names."""

    count = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
            continue
        count += sum(
            1
            for block in content
            if isinstance(block, Mapping) and block.get("type") == "image"
        )
    return count


def _mapping_value(encoded: Any, key: str) -> Any:
    if isinstance(encoded, Mapping):
        return encoded.get(key)
    return getattr(encoded, key, None)


def assert_all_images_reached_processor(
    encoded: Any,
    *,
    expected_image_count: int,
) -> int:
    """Verify Qwen's visual grid contains every declared history frame.

    ``pixel_values.shape[0]`` is not a valid image count for patch-based VLMs.
    Qwen exposes ``image_grid_thw`` with one row per input image, which is the
    interface checked here.
    """

    if expected_image_count <= 0:
        raise ModelAdapterError("expected_image_count must be positive")
    image_grid = _mapping_value(encoded, "image_grid_thw")
    if image_grid is None or not hasattr(image_grid, "shape"):
        raise ModelAdapterError(
            "processor output lacks image_grid_thw; cannot prove that every "
            "history frame reached Qwen. Adapt only this compatibility check "
            "to the installed processor, preserving the exact image-count test."
        )
    shape = tuple(int(value) for value in image_grid.shape)
    if len(shape) != 2 or shape[1] != 3:
        raise ModelAdapterError(
            f"unexpected image_grid_thw shape {shape}; expected [num_images, 3]"
        )
    observed = shape[0]
    if observed != expected_image_count:
        raise ModelAdapterError(
            f"processor received {observed} images, expected "
            f"{expected_image_count}; refusing a partial-history evaluation"
        )
    return observed


def encode_messages(
    *,
    processor: Any,
    messages: Sequence[Mapping[str, Any]],
    thinking: bool,
    require_images: bool = True,
) -> tuple[Any, int]:
    """Apply the multimodal chat template without truncation."""

    expected_images = count_image_blocks(messages)
    if require_images and expected_images <= 0:
        raise ModelAdapterError("formal RGB inference requires image blocks")
    try:
        encoded = processor.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=thinking,
            truncation=False,
        )
    except TypeError as exc:
        raise ModelAdapterError(
            "the installed processor does not accept the required multimodal "
            "chat-template arguments (including enable_thinking and "
            "truncation=False). Adapt the processor call on the server without "
            "changing message order or dropping frames."
        ) from exc
    if _mapping_value(encoded, "input_ids") is None:
        raise ModelAdapterError("processor output has no input_ids")
    observed_images = (
        assert_all_images_reached_processor(
            encoded,
            expected_image_count=expected_images,
        )
        if expected_images > 0
        else 0
    )
    return encoded, observed_images


def final_answer_text(raw_text: str, *, thinking: bool) -> str:
    """Select the scoreable answer without repairing its JSON.

    Qwen3.5 documents thinking output as ``<think>...</think>`` followed by the
    final response.  A thinking completion without a closing marker has no
    scoreable answer and remains invalid.  Non-thinking output is untouched.
    """

    if not thinking:
        return raw_text
    marker = "</think>"
    if marker not in raw_text:
        return ""
    return raw_text.rsplit(marker, 1)[1].strip()


def _reject_quantized_load(load_kwargs: Mapping[str, Any]) -> None:
    forbidden = {
        "quantization_config",
        "load_in_4bit",
        "load_in_8bit",
        "torch_dtype",
    }.intersection(load_kwargs)
    if forbidden:
        raise ModelAdapterError(
            "precision and quantization are fixed by this BF16 baseline; remove "
            f"load arguments {sorted(forbidden)} or register a new protocol"
        )


_MODEL_ENVIRONMENT_LOAD_KEYS = {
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
    "revision",
    "token",
    "tp_plan",
    "trust_remote_code",
    "use_auth_token",
    "use_safetensors",
    "weights_only",
}
_PROCESSOR_ENVIRONMENT_LOAD_KEYS = {
    "cache_dir",
    "force_download",
    "local_files_only",
    "proxies",
    "resume_download",
    "revision",
    "token",
    "trust_remote_code",
    "use_auth_token",
}


def validate_environment_loader_kwargs(
    *,
    load_kwargs: Mapping[str, Any],
    processor_kwargs: Mapping[str, Any],
) -> None:
    """Allow placement/download knobs, not model or visual-semantic overrides."""

    unsupported_model = set(load_kwargs) - _MODEL_ENVIRONMENT_LOAD_KEYS
    if unsupported_model:
        raise ModelAdapterError(
            "load_kwargs contains a non-environment model override: "
            f"{sorted(unsupported_model)}"
        )
    unsupported_processor = (
        set(processor_kwargs) - _PROCESSOR_ENVIRONMENT_LOAD_KEYS
    )
    if unsupported_processor:
        raise ModelAdapterError(
            "processor_kwargs may not change visual preprocessing: "
            f"{sorted(unsupported_processor)}"
        )


def _json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _json_compatible(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return str(value)


def processor_interface_sha256(processor: Any) -> str:
    """Fingerprint image preprocessing, tokenizer, and chat-template semantics."""

    image_processor = getattr(processor, "image_processor", None)
    to_dict = getattr(image_processor, "to_dict", None)
    if image_processor is None or not callable(to_dict):
        raise ModelAdapterError(
            "loaded processor does not expose image_processor.to_dict(); "
            "adapt this audit without weakening the processor identity"
        )
    tokenizer = getattr(processor, "tokenizer", None)
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if tokenizer is None or not callable(get_vocab):
        raise ModelAdapterError(
            "loaded processor does not expose tokenizer.get_vocab(); "
            "the tokenizer/chat interface cannot be identified"
        )
    vocab = get_vocab()
    if not isinstance(vocab, Mapping) or not vocab:
        raise ModelAdapterError("loaded tokenizer has no stable vocabulary mapping")
    vocab_sha256 = hashlib.sha256(
        json.dumps(
            {str(key): int(value) for key, value in sorted(vocab.items())},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    payload = {
        "processor_class": (
            f"{type(processor).__module__}.{type(processor).__qualname__}"
        ),
        "processor_chat_template": _json_compatible(
            getattr(processor, "chat_template", None)
        ),
        "image_processor_class": (
            f"{type(image_processor).__module__}."
            f"{type(image_processor).__qualname__}"
        ),
        "image_processor": _json_compatible(to_dict()),
        "tokenizer_class": (
            f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
        ),
        "tokenizer_vocab_sha256": vocab_sha256,
        "tokenizer_length": len(tokenizer),
        "tokenizer_chat_template": _json_compatible(
            getattr(tokenizer, "chat_template", None)
        ),
        "special_tokens_map": _json_compatible(
            getattr(tokenizer, "special_tokens_map", {})
        ),
        "all_special_ids": _json_compatible(
            getattr(tokenizer, "all_special_ids", [])
        ),
        "added_vocab": _json_compatible(
            getattr(tokenizer, "get_added_vocab", lambda: {})()
        ),
        "model_input_names": _json_compatible(
            getattr(tokenizer, "model_input_names", [])
        ),
        "padding_side": getattr(tokenizer, "padding_side", None),
        "truncation_side": getattr(tokenizer, "truncation_side", None),
        "model_max_length": getattr(tokenizer, "model_max_length", None),
    }
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except TypeError as exc:
        raise ModelAdapterError(
            "resolved processor interface is not serializable"
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def model_config_sha256(model: Any) -> str:
    config = getattr(model, "config", None)
    to_dict = getattr(config, "to_dict", None)
    if config is None or not callable(to_dict):
        raise ModelAdapterError("loaded model does not expose config.to_dict()")
    payload = {
        "config_class": f"{type(config).__module__}.{type(config).__qualname__}",
        "config": _json_compatible(to_dict()),
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _loader_environment_sha256(
    model_kwargs: Mapping[str, Any],
    processor_kwargs: Mapping[str, Any],
    *,
    torch_version: str,
    transformers_version: str,
) -> str:
    def public(values: Mapping[str, Any]) -> dict[str, str]:
        return {
            key: repr(value)
            for key, value in values.items()
            if key not in {"token", "use_auth_token"}
        }

    payload = {
        "model": public(model_kwargs),
        "processor": public(processor_kwargs),
        "torch_version": torch_version,
        "transformers_version": transformers_version,
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def adapter_artifact_sha256(path: str | Path) -> str:
    """Hash the PEFT config and adapter weight files, excluding optimizer state."""

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ModelAdapterError(f"adapter path is not a directory: {root}")
    config_path = root / "adapter_config.json"
    weight_paths = sorted(
        candidate
        for candidate in root.iterdir()
        if candidate.is_file()
        and candidate.name.startswith("adapter_model")
        and candidate.suffix in {".safetensors", ".bin", ".json"}
    )
    if not config_path.is_file() or not weight_paths:
        raise ModelAdapterError(
            "adapter directory must contain adapter_config.json and adapter_model "
            "weights"
        )
    digest = hashlib.sha256()
    for candidate in (config_path, *weight_paths):
        digest.update(candidate.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(candidate.stat().st_size).encode("ascii"))
        digest.update(b"\0")
        with candidate.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def load_qwen35(
    *,
    model_id: str,
    revision: str,
    adapter_path: str | Path | None = None,
    load_kwargs: Mapping[str, Any] | None = None,
    processor_kwargs: Mapping[str, Any] | None = None,
) -> LoadedMultimodalModel:
    """Load pinned Qwen3.5-9B with optional PEFT adapter.

    ``load_kwargs`` may contain environment choices such as ``device_map``,
    attention implementation, cache directory, or distributed placement.  The
    scientific BF16/no-quantization/trust-remote-code contract is enforced.
    """

    if not model_id or not revision:
        raise ModelAdapterError("model_id and revision are required")
    model_kwargs = dict(load_kwargs or {})
    processor_load_kwargs = dict(processor_kwargs or {})
    validate_environment_loader_kwargs(
        load_kwargs=model_kwargs,
        processor_kwargs=processor_load_kwargs,
    )
    _reject_quantized_load(model_kwargs)
    supplied_revision = model_kwargs.pop("revision", revision)
    if supplied_revision != revision:
        raise ModelAdapterError("load_kwargs revision differs from pinned revision")
    if model_kwargs.get("trust_remote_code") not in (None, False):
        raise ModelAdapterError("trust_remote_code must remain false")
    model_kwargs["trust_remote_code"] = False
    supplied_processor_revision = processor_load_kwargs.pop("revision", revision)
    if supplied_processor_revision != revision:
        raise ModelAdapterError(
            "processor_kwargs revision differs from pinned revision"
        )
    if processor_load_kwargs.get("trust_remote_code") not in (None, False):
        raise ModelAdapterError("processor trust_remote_code must remain false")
    processor_load_kwargs["trust_remote_code"] = False

    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ModelAdapterError(
            "server environment requires torch and transformers with Qwen3.5 "
            "multimodal support"
        ) from exc

    model_kwargs.setdefault("dtype", torch.bfloat16)
    if model_kwargs["dtype"] != torch.bfloat16:
        raise ModelAdapterError("the registered baseline requires bfloat16")
    common = {"revision": revision}
    processor_loader = getattr(transformers, "AutoProcessor", None)
    model_loader = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
    if processor_loader is None or model_loader is None:
        raise ModelAdapterError(
            "installed Transformers lacks AutoProcessor or "
            "Qwen3_5ForConditionalGeneration. Install a Qwen3.5-compatible "
            "release, or adapt the loader while preserving the pinned model."
        )
    processor = processor_loader.from_pretrained(
        model_id, **common, **processor_load_kwargs
    )
    model = model_loader.from_pretrained(model_id, **common, **model_kwargs)
    processor_sha256 = processor_interface_sha256(processor)
    model_sha256 = model_config_sha256(model)
    loader_sha256 = _loader_environment_sha256(
        model_kwargs,
        processor_load_kwargs,
        torch_version=str(getattr(torch, "__version__", "<unknown>")),
        transformers_version=str(
            getattr(transformers, "__version__", "<unknown>")
        ),
    )

    actual_revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    if actual_revision is not None and str(actual_revision) != revision:
        raise ModelAdapterError(
            f"loaded revision {actual_revision!r}, expected {revision!r}"
        )

    resolved_adapter: str | None = None
    adapter_sha256: str | None = None
    if adapter_path is not None:
        path = Path(adapter_path).expanduser().resolve()
        if not path.exists():
            raise ModelAdapterError(f"adapter path does not exist: {path}")
        adapter_sha256 = adapter_artifact_sha256(path)
        try:
            peft = importlib.import_module("peft")
        except ImportError as exc:
            raise ModelAdapterError("PEFT is required to load an adapter") from exc
        model = peft.PeftModel.from_pretrained(
            model,
            str(path),
            is_trainable=False,
            autocast_adapter_dtype=False,
        )
        resolved_adapter = str(path)
    model.eval()
    return LoadedMultimodalModel(
        model=model,
        processor=processor,
        model_id=model_id,
        revision=revision,
        adapter_path=resolved_adapter,
        adapter_sha256=adapter_sha256,
        model_loader=type(model).__qualname__,
        load_kwargs={
            key: repr(value)
            for key, value in model_kwargs.items()
            if key not in {"token", "use_auth_token"}
        },
        processor_interface_sha256=processor_sha256,
        model_config_sha256=model_sha256,
        loader_environment_sha256=loader_sha256,
    )


def _move_batch(encoded: Any, device: Any) -> Any:
    if device is None:
        return encoded
    if hasattr(encoded, "to"):
        return encoded.to(device)
    if isinstance(encoded, Mapping):
        return {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }
    raise ModelAdapterError("processor output cannot be moved to input_device")


def episode_sampling_seed(run_seed: int, episode_id: str) -> int:
    """Derive a sharding-invariant per-request seed from the registered run seed."""

    digest = hashlib.sha256(
        f"{run_seed}|{episode_id}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


class _GeneratedPresencePenalty:
    """Transformers logits processor with vLLM/OpenAI-style presence semantics.

    Standard local ``transformers.generate`` does not currently expose a
    ``presence_penalty`` keyword.  Qwen's registered sampled reference requires
    one, so this processor subtracts the fixed penalty once from every token
    that has appeared in the generated continuation (prompt tokens excluded).
    """

    def __init__(self, *, prompt_length: int, penalty: float) -> None:
        if prompt_length <= 0:
            raise ModelAdapterError("presence penalty requires a prompt")
        if not (-2.0 <= penalty <= 2.0):
            raise ModelAdapterError("presence_penalty must be in [-2, 2]")
        self.prompt_length = prompt_length
        self.penalty = penalty

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        generated = input_ids[:, self.prompt_length :]
        if int(generated.shape[-1]) == 0 or self.penalty == 0:
            return scores
        for batch_index in range(int(generated.shape[0])):
            observed_tokens = generated[batch_index].unique()
            scores[batch_index, observed_tokens] -= self.penalty
        return scores


def _presence_penalty_list(
    *,
    prompt_length: int,
    penalty: float,
) -> Any:
    try:
        transformers = importlib.import_module("transformers")
        processor_list = transformers.LogitsProcessorList
    except (ImportError, AttributeError) as exc:
        raise ModelAdapterError(
            "installed Transformers lacks LogitsProcessorList; cannot implement "
            "the registered thinking-reference presence penalty"
        ) from exc
    return processor_list(
        [
            _GeneratedPresencePenalty(
                prompt_length=prompt_length,
                penalty=penalty,
            )
        ]
    )


def generate_one(
    *,
    loaded: LoadedMultimodalModel,
    episode_id: str,
    messages: Sequence[Mapping[str, Any]],
    settings: GenerationSettings,
    input_device: Any | None = None,
    require_images: bool = True,
) -> GenerationResult:
    """Run one fresh-context request and retain the unparsed model text."""

    if not episode_id:
        raise ModelAdapterError("episode_id is required")
    encoded, observed_images = encode_messages(
        processor=loaded.processor,
        messages=messages,
        thinking=settings.thinking,
        require_images=require_images,
    )
    expected_images = count_image_blocks(messages)
    if input_device is None:
        candidate = getattr(loaded.model, "device", None)
        if candidate is not None and str(candidate) != "meta":
            input_device = candidate
    encoded = _move_batch(encoded, input_device)
    input_ids = _mapping_value(encoded, "input_ids")
    if input_ids is None or getattr(input_ids, "ndim", None) != 2:
        raise ModelAdapterError("generation requires rank-2 input_ids")
    prompt_length = int(input_ids.shape[-1])

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise ModelAdapterError("torch is required for generation") from exc
    generate_kwargs = settings.to_generate_kwargs()
    effective_sampling_seed: int | None = None
    if settings.do_sample:
        effective_sampling_seed = episode_sampling_seed(
            settings.seed,
            episode_id,
        )
        torch.manual_seed(effective_sampling_seed)
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "manual_seed_all", None)):
            cuda.manual_seed_all(effective_sampling_seed)
        if settings.presence_penalty is not None:
            generate_kwargs["logits_processor"] = _presence_penalty_list(
                prompt_length=prompt_length,
                penalty=settings.presence_penalty,
            )
    try:
        with torch.inference_mode():
            output_ids = loaded.model.generate(**encoded, **generate_kwargs)
    except (TypeError, ValueError) as exc:
        raise ModelAdapterError(
            "model.generate rejected the registered generation contract"
        ) from exc
    if getattr(output_ids, "ndim", None) != 2 or int(output_ids.shape[0]) != 1:
        raise ModelAdapterError("generate must return exactly one output sequence")
    generated = output_ids[:, prompt_length:]
    raw_text = loaded.processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return GenerationResult(
        episode_id=episode_id,
        condition_id=settings.condition_id,
        seed=settings.seed,
        effective_sampling_seed=effective_sampling_seed,
        thinking=settings.thinking,
        expected_image_count=expected_images,
        processor_image_count=observed_images,
        prompt_token_count=prompt_length,
        generated_token_count=int(generated.shape[-1]),
        raw_text=raw_text,
        answer_text=final_answer_text(
            raw_text,
            thinking=settings.thinking,
        ),
        model_id=loaded.model_id,
        revision=loaded.revision,
        adapter_path=loaded.adapter_path,
        adapter_sha256=loaded.adapter_sha256,
        processor_interface_sha256=loaded.processor_interface_sha256,
        model_config_sha256=loaded.model_config_sha256,
        loader_environment_sha256=loaded.loader_environment_sha256,
    )


def append_raw_output(path: str | Path, result: GenerationResult) -> None:
    """Append one raw result as one JSONL record.

    Distributed workers should write separate shard files and concatenate them
    after checking unique episode/condition/seed keys.
    """

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            result.to_json_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    descriptor = os.open(
        output_path,
        os.O_APPEND | os.O_CREAT | os.O_WRONLY,
        0o644,
    )
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short write while appending raw JSONL")
            view = view[written:]
    finally:
        os.close(descriptor)


__all__ = [
    "GenerationResult",
    "GenerationSettings",
    "LoadedMultimodalModel",
    "ModelAdapterError",
    "append_raw_output",
    "adapter_artifact_sha256",
    "assert_all_images_reached_processor",
    "build_interleaved_messages",
    "count_image_blocks",
    "encode_messages",
    "episode_sampling_seed",
    "final_answer_text",
    "generate_one",
    "load_qwen35",
    "model_config_sha256",
    "processor_interface_sha256",
    "settings_from_protocol",
]
