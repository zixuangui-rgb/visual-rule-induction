"""Frozen Qwen backend plus a deterministic no-model test double."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Mapping, Protocol

from .common import (
    canonical_json_bytes,
    experiment_root,
    read_json,
    sha256_bytes,
    sha256_file,
)
from .contracts import condition_by_id
from .protocol import load_protocol
from .renderer import png_dimensions


class BackendError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ModelResult:
    raw_text: str
    prompt_tokens: int
    completion_tokens: int
    telemetry: dict[str, Any]
    backend_metadata: dict[str, Any]


class GenerationBackend(Protocol):
    @property
    def environment_report(self) -> Mapping[str, Any]: ...

    def generate(
        self,
        *,
        request: Mapping[str, Any],
        image_path: Path,
        prompt_text: str,
    ) -> ModelResult: ...

    def inspect(
        self,
        *,
        image_path: Path,
        prompt_text: str,
    ) -> dict[str, Any]: ...


def validate_server_config(
    value: Mapping[str, Any],
    *,
    require_paths_exist: bool,
) -> dict[str, Any]:
    expected = {
        "schema_version",
        "python_executable",
        "repository_root",
        "model_cache_dir",
        "prepared_root",
        "runs_root",
        "network",
        "runtime",
        "environment_deviations",
    }
    if set(value) != expected or value["schema_version"] != 1:
        raise ValueError("server config fields or schema differ")
    path_fields = (
        "python_executable",
        "repository_root",
        "model_cache_dir",
        "prepared_root",
        "runs_root",
    )
    resolved: dict[str, str] = {}
    for field in path_fields:
        raw = value[field]
        if not isinstance(raw, str) or not raw or not Path(raw).is_absolute():
            raise ValueError(f"server {field} must be an absolute path")
        path = Path(raw)
        if "CHECK_REQUIRED" in raw:
            raise ValueError(f"server {field} was not configured")
        if require_paths_exist and field in {"python_executable", "repository_root"}:
            path = path.resolve(strict=True)
        else:
            path = path.resolve()
        resolved[field] = str(path)
    if require_paths_exist:
        if Path(resolved["repository_root"]) != experiment_root():
            raise ValueError("server repository_root differs from this checkout")
        if Path(resolved["python_executable"]).resolve() != Path(sys.executable).resolve():
            raise ValueError("server python_executable differs from active Python")
    if len(
        {
            resolved["model_cache_dir"],
            resolved["prepared_root"],
            resolved["runs_root"],
        }
    ) != 3:
        raise ValueError("server cache, prepared, and runs roots must differ")
    mutable_roots = [
        Path(resolved[field])
        for field in ("model_cache_dir", "prepared_root", "runs_root")
    ]
    repository_root = Path(resolved["repository_root"])
    for path in mutable_roots:
        if (
            path == Path(path.anchor)
            or path == repository_root
            or path in repository_root.parents
            or repository_root in path.parents
        ):
            raise ValueError(
                "server mutable roots must be outside and disjoint from the repository"
            )
    for index, first in enumerate(mutable_roots):
        for second in mutable_roots[index + 1 :]:
            if first in second.parents or second in first.parents:
                raise ValueError("server mutable roots must not contain one another")
    network = value["network"]
    if (
        not isinstance(network, Mapping)
        or set(network)
        != {"allow_download_during_preflight", "offline_during_scored_run"}
        or not isinstance(network["allow_download_during_preflight"], bool)
        or network["offline_during_scored_run"] is not True
    ):
        raise ValueError("server network contract differs")
    runtime = value["runtime"]
    if (
        not isinstance(runtime, Mapping)
        or set(runtime)
        != {
            "device",
            "attention_implementation",
            "require_bfloat16",
            "expected_gpu_name_contains",
        }
        or not isinstance(runtime["device"], str)
        or not runtime["device"].startswith("cuda:")
        or runtime["require_bfloat16"] is not True
        or not isinstance(runtime["attention_implementation"], str)
        or not isinstance(runtime["expected_gpu_name_contains"], str)
    ):
        raise ValueError("server runtime contract differs")
    deviations = value["environment_deviations"]
    if (
        not isinstance(deviations, list)
        or any(not isinstance(item, str) or not item for item in deviations)
        or len(set(deviations)) != len(deviations)
    ):
        raise ValueError("server environment deviations differ")
    return {**dict(value), **resolved}


def load_server_config(
    path: Path,
    *,
    require_paths_exist: bool = True,
) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError("server config must be a JSON object")
    return validate_server_config(value, require_paths_exist=require_paths_exist)


def dependency_report() -> dict[str, Any]:
    packages = {}
    for name in (
        "torch",
        "transformers",
        "huggingface-hub",
        "accelerate",
        "safetensors",
        "Pillow",
        "triton",
        "flash-attn",
        "causal-conv1d",
        "flash-linear-attention",
        "fla-core",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "packages": packages,
    }


def delivery_identity() -> dict[str, str]:
    root = experiment_root()
    package_path = root / "handoff" / "PACKAGE_MANIFEST.json"
    package = read_json(package_path)
    source_path = resolve_under(
        root,
        package["source_manifest"],
        must_exist=True,
    )
    if sha256_file(source_path) != package["source_manifest_sha256"]:
        raise BackendError("delivery source-manifest identity differs")
    return {
        "package_manifest_sha256": sha256_file(package_path),
        "source_manifest_sha256": sha256_file(source_path),
        "protocol_lock_sha256": sha256_file(
            root / "config" / "protocol.lock.json"
        ),
    }


def _snapshot_path(
    *,
    protocol: Mapping[str, Any],
    server: Mapping[str, Any],
    allow_network: bool,
) -> Path:
    try:
        huggingface_hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise BackendError("huggingface_hub is required for model snapshots") from exc
    cache_dir = Path(server["model_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot = huggingface_hub.snapshot_download(
            repo_id=protocol["model"]["model_id"],
            revision=protocol["model"]["revision"],
            cache_dir=str(cache_dir),
            local_files_only=not allow_network,
        )
    except (OSError, ValueError) as exc:
        mode = "download/cache" if allow_network else "offline cache"
        raise BackendError(f"fixed model snapshot unavailable in {mode}") from exc
    resolved = Path(snapshot).resolve(strict=True)
    if not resolved.is_dir() or resolved.name != protocol["model"]["revision"]:
        raise BackendError("resolved model snapshot does not match frozen revision")
    return resolved


def _snapshot_content_identity(
    *,
    snapshot_path: Path,
    model_cache_dir: Path,
) -> dict[str, Any]:
    """Bind a runtime to the bytes of every file in the frozen HF snapshot."""

    cache_root = model_cache_dir.resolve(strict=True)
    snapshot_root = snapshot_path.resolve(strict=True)
    try:
        snapshot_root.relative_to(cache_root)
    except ValueError as exc:
        raise BackendError("model snapshot escapes model_cache_dir") from exc
    entries: list[dict[str, Any]] = []
    for logical_path in sorted(
        snapshot_root.rglob("*"),
        key=lambda path: path.relative_to(snapshot_root).as_posix(),
    ):
        if logical_path.is_dir():
            if logical_path.is_symlink():
                raise BackendError(
                    f"model snapshot contains a directory symlink: {logical_path}"
                )
            continue
        try:
            target = logical_path.resolve(strict=True)
        except OSError as exc:
            raise BackendError(
                f"model snapshot contains a broken entry: {logical_path}"
            ) from exc
        try:
            target.relative_to(cache_root)
        except ValueError as exc:
            raise BackendError(
                f"model snapshot entry escapes model_cache_dir: {logical_path}"
            ) from exc
        if not target.is_file():
            raise BackendError(
                f"model snapshot entry is not a regular file: {logical_path}"
            )
        size_bytes = target.stat().st_size
        entries.append(
            {
                "path": logical_path.relative_to(snapshot_root).as_posix(),
                "size_bytes": size_bytes,
                "sha256": sha256_file(target),
            }
        )
    if not entries:
        raise BackendError("model snapshot contains no files")
    return {
        "file_count": len(entries),
        "total_size_bytes": sum(item["size_bytes"] for item in entries),
        "manifest_sha256": sha256_bytes(canonical_json_bytes(entries)),
    }


def cache_fixed_snapshot(
    *,
    protocol: Mapping[str, Any],
    server: Mapping[str, Any],
) -> dict[str, Any]:
    """Download the frozen repository in a separate, explicitly networked process."""

    if server["network"]["allow_download_during_preflight"] is not True:
        raise BackendError(
            "cache-model requires allow_download_during_preflight=true"
        )
    snapshot = _snapshot_path(
        protocol=protocol,
        server=server,
        allow_network=True,
    )
    return {
        "status": "CACHED",
        "model_id": protocol["model"]["model_id"],
        "revision": protocol["model"]["revision"],
        "snapshot_path": str(snapshot),
    }


def _tensor_shape(value: Any, *, label: str) -> list[int]:
    shape = getattr(value, "shape", None)
    try:
        result = [int(item) for item in shape]
    except (TypeError, ValueError) as exc:
        raise BackendError(f"{label} has no tensor shape") from exc
    if not result or any(item <= 0 for item in result):
        raise BackendError(f"{label} tensor shape is invalid")
    return result


def _processor_scalar(processor: Any, *names: str) -> int:
    image_processor = getattr(processor, "image_processor", None)
    for name in names:
        value = getattr(image_processor, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    raise BackendError(f"processor lacks a positive {'/'.join(names)}")


class HuggingFaceQwenBackend:
    """One clean, frozen Qwen3.5-9B model used for every condition."""

    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        torch_module: Any,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
        snapshot_path: Path,
    ) -> None:
        self.model = model
        self.processor = processor
        self.torch = torch_module
        self.protocol = dict(protocol)
        self.server = dict(server)
        self.device = str(server["runtime"]["device"])
        trainable = []
        total_numel = 0
        floating_parameter_dtypes: set[str] = set()
        parameter_devices: set[str] = set()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(False)
            total_numel += int(parameter.numel())
            parameter_devices.add(str(parameter.device))
            if parameter.is_floating_point():
                floating_parameter_dtypes.add(str(parameter.dtype))
            if parameter.requires_grad:
                trainable.append(name)
        if trainable:
            raise BackendError("frozen model still has trainable parameters")
        if floating_parameter_dtypes != {str(torch_module.bfloat16)}:
            raise BackendError(
                "loaded floating parameters are not uniformly BF16: "
                f"{sorted(floating_parameter_dtypes)}"
            )
        if parameter_devices != {self.device}:
            raise BackendError(
                "model parameters are not wholly resident on the configured device: "
                f"{sorted(parameter_devices)}"
            )
        if getattr(model, "peft_config", None):
            raise BackendError("clean baseline unexpectedly contains a PEFT adapter")
        if "peft" in type(model).__module__.lower():
            raise BackendError("clean baseline model class comes from PEFT")
        config = getattr(model, "config", None)
        if (
            bool(getattr(model, "is_loaded_in_4bit", False))
            or bool(getattr(model, "is_loaded_in_8bit", False))
            or bool(getattr(model, "is_quantized", False))
            or getattr(model, "hf_quantizer", None) is not None
            or getattr(config, "quantization_config", None) is not None
        ):
            raise BackendError("clean baseline unexpectedly contains quantization")
        model.eval()
        chat_template = getattr(processor, "chat_template", None)
        if not isinstance(chat_template, str) or not chat_template:
            tokenizer = getattr(processor, "tokenizer", None)
            chat_template = getattr(tokenizer, "chat_template", None)
        if not isinstance(chat_template, str) or not chat_template:
            raise BackendError("processor has no chat template")
        image_processor = getattr(processor, "image_processor", None)
        image_processor_dict = (
            image_processor.to_dict()
            if callable(getattr(image_processor, "to_dict", None))
            else {
                "class": type(image_processor).__qualname__,
                "patch_size": getattr(image_processor, "patch_size", None),
                "merge_size": getattr(image_processor, "merge_size", None),
            }
        )
        device_index = int(self.device.split(":", maxsplit=1)[1])
        properties = torch_module.cuda.get_device_properties(device_index)
        attention_report = {
            "requested": server["runtime"]["attention_implementation"],
            "model_resolved": getattr(config, "_attn_implementation", None),
            "text_resolved": getattr(
                getattr(config, "text_config", None),
                "_attn_implementation",
                None,
            ),
            "vision_resolved": getattr(
                getattr(config, "vision_config", None),
                "_attn_implementation",
                None,
            ),
        }
        environment_report = {
            "backend": "huggingface-transformers",
            "model_id": protocol["model"]["model_id"],
            "revision": protocol["model"]["revision"],
            "local_snapshot_path": str(snapshot_path),
            "snapshot_content_identity": _snapshot_content_identity(
                snapshot_path=snapshot_path,
                model_cache_dir=Path(server["model_cache_dir"]),
            ),
            "model_class": type(model).__qualname__,
            "processor_class": type(processor).__qualname__,
            "device": self.device,
            "gpu": {
                "name": str(properties.name),
                "total_memory_bytes": int(properties.total_memory),
                "compute_capability": [
                    int(properties.major),
                    int(properties.minor),
                ],
                "device_count": int(torch_module.cuda.device_count()),
            },
            "cuda_runtime": str(getattr(torch_module.version, "cuda", None)),
            "cudnn_version": getattr(torch_module.backends.cudnn, "version", lambda: None)(),
            "attention": attention_report,
            "precision": protocol["model"]["precision"],
            "quantization": protocol["model"]["quantization"],
            "adapter_loaded": False,
            "quantization_loaded": False,
            "total_parameter_numel": total_numel,
            "trainable_parameter_numel": 0,
            "floating_parameter_dtypes": sorted(floating_parameter_dtypes),
            "parameter_devices": sorted(parameter_devices),
            "dependency_report": dependency_report(),
            "chat_template_sha256": sha256_bytes(chat_template.encode("utf-8")),
            "image_processor_config_sha256": sha256_bytes(
                canonical_json_bytes(image_processor_dict)
            ),
            "server_config_sha256": sha256_bytes(canonical_json_bytes(server)),
            "delivery_identity": delivery_identity(),
        }
        environment_report["runtime_fingerprint_sha256"] = sha256_bytes(
            canonical_json_bytes(environment_report)
        )
        self._environment_report = environment_report

    @property
    def environment_report(self) -> Mapping[str, Any]:
        return self._environment_report

    @classmethod
    def load(
        cls,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
    ) -> "HuggingFaceQwenBackend":
        if server["network"]["allow_download_during_preflight"] is not False:
            raise BackendError(
                "formal run must set allow_download_during_preflight=false; "
                "run cache-model as a separate process first"
            )
        if server["network"]["offline_during_scored_run"] is not True:
            raise BackendError("scored run must be offline")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        snapshot_path = _snapshot_path(
            protocol=protocol,
            server=server,
            allow_network=False,
        )
        try:
            torch = importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise BackendError("Torch and Transformers are required") from exc
        if not torch.cuda.is_available():
            raise BackendError("CUDA is not available")
        device = str(server["runtime"]["device"])
        try:
            device_index = int(device.split(":", maxsplit=1)[1])
        except (IndexError, ValueError) as exc:
            raise BackendError("runtime device must be cuda:N") from exc
        if device_index >= torch.cuda.device_count():
            raise BackendError("configured CUDA device does not exist")
        with torch.cuda.device(device_index):
            if not torch.cuda.is_bf16_supported():
                raise BackendError("configured CUDA runtime does not support BF16")
        expected_name = str(server["runtime"]["expected_gpu_name_contains"])
        actual_name = str(torch.cuda.get_device_name(device_index))
        if expected_name and expected_name not in actual_name:
            raise BackendError(
                f"GPU {actual_name!r} does not contain expected {expected_name!r}; "
                "record an approved environment change rather than ignoring this"
            )
        model_contract = protocol["model"]
        processor_loader = getattr(
            transformers,
            str(model_contract["processor_loader"]),
            None,
        )
        model_loader = getattr(
            transformers,
            str(model_contract["model_loader"]),
            None,
        )
        if processor_loader is None or model_loader is None:
            raise BackendError(
                "installed Transformers lacks the frozen Qwen3.5 loaders"
            )
        common = {
            "local_files_only": True,
            "trust_remote_code": False,
        }
        processor = processor_loader.from_pretrained(
            str(snapshot_path),
            **common,
        )
        model_kwargs: dict[str, Any] = {
            **common,
            "torch_dtype": torch.bfloat16,
            "device_map": {"": device},
        }
        attention = server["runtime"]["attention_implementation"]
        if attention != "auto":
            model_kwargs["attn_implementation"] = attention
        model = model_loader.from_pretrained(
            str(snapshot_path),
            **model_kwargs,
        )
        commit_hash = getattr(getattr(model, "config", None), "_commit_hash", None)
        if commit_hash is not None and commit_hash != model_contract["revision"]:
            raise BackendError("loaded model commit differs from frozen revision")
        return cls(
            model=model,
            processor=processor,
            torch_module=torch,
            protocol=protocol,
            server=server,
            snapshot_path=snapshot_path,
        )

    def _prepare(
        self,
        *,
        image_path: Path,
        prompt_text: str,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        resolved = image_path.resolve(strict=True)
        if not resolved.is_file() or resolved.is_symlink():
            raise BackendError("model image must be a regular file")
        image_payload = resolved.read_bytes()
        input_width, input_height = png_dimensions(image_payload)
        if input_width not in {448, 896} or input_height != input_width:
            raise BackendError("model image dimensions are outside the protocol")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text.strip()},
                    {"type": "image", "path": str(resolved)},
                ],
            }
        ]
        try:
            encoded = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
                truncation=False,
                padding="longest",
            )
        except (TypeError, ValueError, OSError) as exc:
            raise BackendError(
                "processor rejected the frozen text-then-image thinking-off contract"
            ) from exc
        if not isinstance(encoded, Mapping):
            raise BackendError("processor output is not a mapping")
        required = {
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
        }
        missing = required - set(encoded)
        if missing:
            raise BackendError(f"processor omitted multimodal tensors: {sorted(missing)}")
        input_shape = _tensor_shape(encoded["input_ids"], label="input_ids")
        if len(input_shape) != 2 or input_shape[0] != 1:
            raise BackendError("formal request must contain one prompt row")
        attention_shape = _tensor_shape(
            encoded["attention_mask"],
            label="attention_mask",
        )
        multimodal_type_shape = _tensor_shape(
            encoded["mm_token_type_ids"],
            label="mm_token_type_ids",
        )
        if attention_shape != input_shape or multimodal_type_shape != input_shape:
            raise BackendError("text and multimodal token tensor shapes differ")
        pixel_shape = _tensor_shape(encoded["pixel_values"], label="pixel_values")
        grid_tensor = encoded["image_grid_thw"]
        grid_shape = _tensor_shape(grid_tensor, label="image_grid_thw")
        if grid_shape != [1, 3]:
            raise BackendError("formal request must contain exactly one image grid")
        try:
            grid = [
                [int(item) for item in row]
                for row in grid_tensor.detach().cpu().tolist()
            ]
        except (AttributeError, TypeError, ValueError) as exc:
            raise BackendError("image_grid_thw is not an integer tensor") from exc
        if any(item <= 0 for item in grid[0]):
            raise BackendError("image_grid_thw contains a non-positive dimension")
        if getattr(grid_tensor, "dtype", None) not in {
            self.torch.int32,
            self.torch.int64,
        }:
            raise BackendError("image_grid_thw must use an integer dtype")
        patch_size = _processor_scalar(self.processor, "patch_size")
        merge_size = _processor_scalar(
            self.processor,
            "merge_size",
            "spatial_merge_size",
        )
        visual_token_count = math_product(grid[0]) // (merge_size**2)
        if (
            grid[0][0] != 1
            or grid[0][1] % merge_size
            or grid[0][2] % merge_size
            or visual_token_count <= 0
        ):
            raise BackendError("single-image visual grid/merge geometry differs")
        try:
            modality_values = {
                int(item)
                for row in encoded["mm_token_type_ids"].detach().cpu().tolist()
                for item in row
            }
            image_modality_count = int(
                (encoded["mm_token_type_ids"] == 1).sum().item()
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise BackendError("mm_token_type_ids is not an integer tensor") from exc
        if not modality_values <= {0, 1} or 1 not in modality_values:
            raise BackendError("mm_token_type_ids lacks a valid image segment")
        if image_modality_count != visual_token_count:
            raise BackendError(
                "image modality-token count differs from visual token count"
            )
        image_token_id = getattr(getattr(self.model, "config", None), "image_token_id", None)
        if not isinstance(image_token_id, int) or isinstance(image_token_id, bool):
            raise BackendError("fixed Qwen model lacks an integer image_token_id")
        try:
            placeholder_count = int(
                (encoded["input_ids"] == image_token_id).sum().item()
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise BackendError("could not count image placeholder tokens") from exc
        if placeholder_count != visual_token_count:
            raise BackendError(
                "image placeholder count differs from merged visual token count"
            )
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        decode = getattr(tokenizer, "decode", None)
        if not callable(decode):
            raise BackendError("processor tokenizer cannot decode prompt")
        prompt_text_decoded = decode(
            encoded["input_ids"][0].detach().cpu().tolist(),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(prompt_text_decoded, str) or not prompt_text_decoded:
            raise BackendError("decoded chat template is empty")
        think_open = prompt_text_decoded.rfind("<think>")
        think_close = prompt_text_decoded.rfind("</think>")
        if think_open < 0 or think_close < think_open:
            raise BackendError(
                "thinking-off chat template does not contain a closed thinking block"
            )
        thinking_payload = prompt_text_decoded[
            think_open + len("<think>") : think_close
        ]
        if thinking_payload.strip():
            raise BackendError(
                "thinking-off chat template contains a non-empty thinking block"
            )
        telemetry = {
            "input_image_width": input_width,
            "input_image_height": input_height,
            "image_grid_thw": grid,
            "patch_size": patch_size,
            "merge_size": merge_size,
            "processed_image_height": grid[0][1] * patch_size,
            "processed_image_width": grid[0][2] * patch_size,
            "visual_token_count": visual_token_count,
            "placeholder_image_token_count": placeholder_count,
            "image_modality_token_count": image_modality_count,
            "pixel_values_shape": pixel_shape,
            "pixel_values_dtype": str(getattr(encoded["pixel_values"], "dtype", "")),
            "latency_seconds": 0.0,
            "peak_gpu_memory_bytes": 0,
            "device": self.device,
        }
        metadata = {
            "input_image_sha256": hashlib.sha256(image_payload).hexdigest(),
            "prompt_token_count": input_shape[-1],
            "decoded_prompt_sha256": sha256_bytes(
                prompt_text_decoded.encode("utf-8")
            ),
            "decoded_prompt_tail": prompt_text_decoded[-256:],
            "thinking_enabled": False,
            "message_content_order": ["text", "image"],
            "processor_input_keys": sorted(encoded),
        }
        moved = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }
        return moved, {**telemetry, "_prompt_tokens": input_shape[-1]}, metadata

    def inspect(
        self,
        *,
        image_path: Path,
        prompt_text: str,
    ) -> dict[str, Any]:
        _, telemetry, metadata = self._prepare(
            image_path=image_path,
            prompt_text=prompt_text,
        )
        prompt_tokens = telemetry.pop("_prompt_tokens")
        return {
            "telemetry": telemetry,
            "prompt_tokens": prompt_tokens,
            "template_metadata": metadata,
        }

    def generate(
        self,
        *,
        request: Mapping[str, Any],
        image_path: Path,
        prompt_text: str,
    ) -> ModelResult:
        encoded, telemetry, metadata = self._prepare(
            image_path=image_path,
            prompt_text=prompt_text,
        )
        prompt_tokens = int(telemetry.pop("_prompt_tokens"))
        self.torch.cuda.reset_peak_memory_stats(self.device)
        self.torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=int(self.protocol["generation"]["max_new_tokens"]),
                do_sample=False,
                num_beams=1,
                use_cache=True,
                return_dict_in_generate=False,
                output_scores=False,
            )
        self.torch.cuda.synchronize(self.device)
        telemetry["latency_seconds"] = time.perf_counter() - started
        telemetry["peak_gpu_memory_bytes"] = int(
            self.torch.cuda.max_memory_allocated(self.device)
        )
        if getattr(output_ids, "ndim", None) != 2 or int(output_ids.shape[0]) != 1:
            raise BackendError("generation did not return one token row")
        completion_ids = output_ids[:, prompt_tokens:]
        decoded = self.processor.batch_decode(
            completion_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(decoded, list) or len(decoded) != 1:
            raise BackendError("generation did not decode to one completion")
        raw_text = decoded[0]
        if not isinstance(raw_text, str):
            raise BackendError("generation completion is not text")
        return ModelResult(
            raw_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(completion_ids.shape[-1]),
            telemetry=telemetry,
            backend_metadata={
                **dict(self.environment_report),
                "template": metadata,
                "request_id": request["request_id"],
                "do_sample": False,
                "num_beams": 1,
                "thinking_enabled": False,
            },
        )


def math_product(values: list[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


class MockBackend:
    """Dependency-free backend for end-to-end tests; never a formal backend."""

    def __init__(
        self,
        answers_by_scene: Mapping[str, Mapping[str, str]],
        *,
        mode: str = "oracle",
    ) -> None:
        if mode not in {"oracle", "constant_wrong"}:
            raise ValueError("unsupported mock mode")
        self.answers_by_scene = {
            key: dict(value) for key, value in answers_by_scene.items()
        }
        self.mode = mode
        report = {
            "backend": "mock",
            "formal_model": False,
            "mode": mode,
        }
        report["runtime_fingerprint_sha256"] = sha256_bytes(
            canonical_json_bytes(report)
        )
        self._environment_report = report

    @property
    def environment_report(self) -> Mapping[str, Any]:
        return self._environment_report

    def _telemetry(self, image_path: Path) -> dict[str, Any]:
        width, height = png_dimensions(image_path.read_bytes())
        grid_size = 28 if width == 448 else 56
        visual = (grid_size * grid_size) // 4
        return {
            "input_image_width": width,
            "input_image_height": height,
            "image_grid_thw": [[1, grid_size, grid_size]],
            "patch_size": 16,
            "merge_size": 2,
            "processed_image_height": grid_size * 16,
            "processed_image_width": grid_size * 16,
            "visual_token_count": visual,
            "placeholder_image_token_count": visual,
            "image_modality_token_count": visual,
            "pixel_values_shape": [grid_size * grid_size, 768],
            "pixel_values_dtype": "torch.bfloat16",
            "latency_seconds": 0.001,
            "peak_gpu_memory_bytes": 0,
            "device": "mock:0",
        }

    def inspect(
        self,
        *,
        image_path: Path,
        prompt_text: str,
    ) -> dict[str, Any]:
        return {
            "telemetry": self._telemetry(image_path),
            "prompt_tokens": len(prompt_text.split()),
            "template_metadata": {
                "thinking_enabled": False,
                "message_content_order": ["text", "image"],
            },
        }

    def generate(
        self,
        *,
        request: Mapping[str, Any],
        image_path: Path,
        prompt_text: str,
    ) -> ModelResult:
        if self.mode == "oracle":
            target = self.answers_by_scene[request["scene_id"]]
        else:
            target = {
                "agent_on_switch": "none",
                "red_door": "closed",
                "blue_door": "closed",
            }
        raw_text = json.dumps(target, separators=(",", ":"))
        return ModelResult(
            raw_text=raw_text,
            prompt_tokens=len(prompt_text.split()),
            completion_tokens=len(raw_text),
            telemetry=self._telemetry(image_path),
            backend_metadata={
                **self._environment_report,
                "request_id": request["request_id"],
                "template": {
                    "thinking_enabled": False,
                    "message_content_order": ["text", "image"],
                },
            },
        )
