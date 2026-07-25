"""Server-adaptive Hugging Face backend with a deterministic test double.

Heavy dependencies are imported only inside the real backend.  Importing the
package, preparing data, auditing a release, and running mock tests therefore
does not require Torch, Transformers, CUDA, or the model weights.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from .artifacts import atomic_write_json, canonical_json_text, read_json, sha256_bytes
from .protocol import sha256_file


class BackendError(RuntimeError):
    """A backend cannot satisfy the frozen model contract."""


def local_image_content(path: str | Path) -> dict[str, str]:
    """Return the one frozen HF chat-content shape for a local RGB frame."""

    return {"type": "image", "path": str(path)}


def assert_visual_tensor_mapping(
    encoded: Mapping[str, Any],
    *,
    expected_image_count: int | None = None,
) -> tuple[str, ...]:
    """Fail if pixels are absent or a multi-image request silently loses frames."""

    if "input_ids" not in encoded:
        raise BackendError("processor did not return input_ids")
    # Qwen3.5's image processor emits pixel_values for local image content.
    # image_grid_thw alone is metadata and is not evidence that pixels reached
    # the model, so it is deliberately insufficient.
    if "pixel_values" not in encoded:
        raise BackendError(
            "processor produced no pixel_values for a local RGB image; "
            "the run would be text-only"
        )
    value = encoded["pixel_values"]
    try:
        count = int(value.numel())
    except (AttributeError, TypeError, ValueError) as exc:
        raise BackendError("processor pixel_values is not a tensor-like value") from exc
    if count <= 0:
        raise BackendError("processor returned empty pixel_values")
    if expected_image_count is not None:
        if (
            isinstance(expected_image_count, bool)
            or not isinstance(expected_image_count, int)
            or expected_image_count <= 0
        ):
            raise BackendError("expected_image_count must be a positive integer")
        grid = encoded.get("image_grid_thw")
        shape = getattr(grid, "shape", None)
        try:
            dimensions = tuple(int(item) for item in shape)
        except (TypeError, ValueError) as exc:
            raise BackendError(
                "processor image_grid_thw is missing or has no tensor shape"
            ) from exc
        if dimensions != (expected_image_count, 3):
            raise BackendError(
                "processor image_grid_thw does not account for every requested "
                f"image: expected {(expected_image_count, 3)}, got {dimensions}"
            )
    return tuple(
        sorted(
            key
            for key in encoded
            if key not in {"input_ids", "attention_mask"}
        )
    )


def probe_processor_multimodal_contract(
    *,
    processor: Any,
    image_path: Path,
) -> dict[str, Any]:
    """Exercise the exact local-file chat contract used in train and eval."""

    resolved = image_path.resolve(strict=True)
    if not resolved.is_file():
        raise BackendError("processor visual probe is not a file")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe the image as JSON."},
                local_image_content(resolved),
            ],
        }
    ]
    try:
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            truncation=False,
            padding="longest",
        )
    except (TypeError, ValueError, OSError) as exc:
        raise BackendError(
            "processor rejected the frozen local-image chat contract"
        ) from exc
    if not isinstance(encoded, Mapping):
        raise BackendError("processor visual probe did not return a mapping")
    visual_keys = assert_visual_tensor_mapping(
        encoded,
        expected_image_count=1,
    )
    tensor_contract: dict[str, dict[str, Any]] = {}
    for key in sorted(encoded):
        value = encoded[key]
        shape = getattr(value, "shape", None)
        tensor_contract[key] = {
            "shape": [int(item) for item in shape] if shape is not None else None,
            "dtype": str(getattr(value, "dtype", type(value).__name__)),
        }
    return {
        "image_content_transport": "path",
        "image_size": [448, 448],
        "input_keys": sorted(encoded),
        "visual_tensor_keys": list(visual_keys),
        "tensor_contract": tensor_contract,
    }


def _path_below(path: Path, root: Path, *, label: str) -> Path:
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(root.resolve(strict=True))
    except ValueError as exc:
        raise BackendError(f"{label} escapes the Hugging Face repo cache: {path}") from exc
    return resolved


def _inventory_snapshot(
    *,
    snapshot_path: Path,
    repo_cache_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not snapshot_path.is_dir():
        raise BackendError(f"model snapshot is not a directory: {snapshot_path}")
    files: list[dict[str, Any]] = []
    for path in sorted(snapshot_path.rglob("*")):
        relative = path.relative_to(snapshot_path).as_posix()
        if path.is_dir() and not path.is_symlink():
            continue
        if path.is_symlink():
            raw_target = os.readlink(path)
            try:
                resolved = _path_below(
                    path,
                    repo_cache_root,
                    label="model asset symlink",
                )
            except FileNotFoundError as exc:
                raise BackendError(f"dangling model asset symlink: {path}") from exc
            if not resolved.is_file():
                raise BackendError(f"model asset symlink is not a file: {path}")
            kind = "symlink"
            target_identity = resolved.relative_to(repo_cache_root.resolve()).as_posix()
        elif path.is_file():
            resolved = _path_below(
                path,
                repo_cache_root,
                label="model asset",
            )
            kind = "regular"
            raw_target = None
            target_identity = resolved.relative_to(repo_cache_root.resolve()).as_posix()
        else:
            raise BackendError(f"unsupported model snapshot entry: {path}")
        files.append(
            {
                "snapshot_relative_path": relative,
                "kind": kind,
                "size_bytes": int(resolved.stat().st_size),
                "sha256": sha256_file(resolved),
                "symlink_target": raw_target,
                "target_identity": target_identity,
            }
        )
    names = {row["snapshot_relative_path"] for row in files}
    required = {
        "config": "config.json" in names,
        "tokenizer": any(
            name.endswith(
                (
                    "tokenizer.json",
                    "tokenizer.model",
                    "vocab.json",
                )
            )
            for name in names
        ),
        "processor": any(
            name.endswith(("preprocessor_config.json", "processor_config.json"))
            for name in names
        ),
        "safetensors": any(name.endswith(".safetensors") for name in names),
    }
    if not all(required.values()):
        raise BackendError(f"model snapshot misses required asset classes: {required}")
    return files, required


def build_model_asset_manifest(
    *,
    protocol: Mapping[str, Any],
    cache_dir: Path,
    local_files_only: bool,
) -> dict[str, Any]:
    """Resolve and hash the exact HF snapshot without recording credentials."""

    try:
        hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise BackendError("huggingface_hub is required to lock model assets") from exc
    snapshot_raw = hub.snapshot_download(
        repo_id=str(protocol["model"]["model_id"]),
        revision=str(protocol["model"]["revision"]),
        cache_dir=str(cache_dir),
        local_files_only=local_files_only,
    )
    snapshot = Path(snapshot_raw).resolve(strict=True)
    if snapshot.name != str(protocol["model"]["revision"]):
        raise BackendError(
            "resolved snapshot directory does not equal the frozen revision"
        )
    # .../models--ORG--REPO/snapshots/<commit>
    if snapshot.parent.name != "snapshots":
        raise BackendError("unexpected Hugging Face snapshot layout")
    repo_cache = snapshot.parent.parent.resolve(strict=True)
    cache_root = cache_dir.resolve(strict=True)
    _path_below(repo_cache, cache_root, label="HF repository cache")
    files, required = _inventory_snapshot(
        snapshot_path=snapshot,
        repo_cache_root=repo_cache,
    )
    file_set_sha256 = sha256_bytes(
        canonical_json_text(files).encode("utf-8")
    )
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "model_id": protocol["model"]["model_id"],
        "revision": protocol["model"]["revision"],
        "repo_cache_relative": repo_cache.relative_to(cache_root).as_posix(),
        "snapshot_relative_to_repo_cache": snapshot.relative_to(repo_cache).as_posix(),
        "required_asset_classes": required,
        "file_count": len(files),
        "total_size_bytes": sum(int(row["size_bytes"]) for row in files),
        "files": files,
        "file_set_sha256": file_set_sha256,
    }


def write_model_asset_manifest(
    path: Path,
    *,
    protocol: Mapping[str, Any],
    cache_dir: Path,
    local_files_only: bool,
) -> dict[str, Any]:
    manifest = build_model_asset_manifest(
        protocol=protocol,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    if path.exists():
        existing = read_json(path)
        if existing != manifest:
            raise BackendError("existing model asset manifest differs")
        return existing
    atomic_write_json(path, manifest)
    return manifest


def validate_model_asset_manifest(
    path: Path,
    *,
    cache_dir: Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    expected = read_json(path)
    required_keys = {
        "schema_version",
        "protocol_id",
        "model_id",
        "revision",
        "repo_cache_relative",
        "snapshot_relative_to_repo_cache",
        "required_asset_classes",
        "file_count",
        "total_size_bytes",
        "files",
        "file_set_sha256",
    }
    if set(expected) != required_keys or expected.get("schema_version") != 1:
        raise BackendError("model asset manifest schema changed")
    identity = {
        "protocol_id": protocol["protocol_id"],
        "model_id": protocol["model"]["model_id"],
        "revision": protocol["model"]["revision"],
    }
    if any(expected.get(key) != value for key, value in identity.items()):
        raise BackendError(
            "model asset manifest identity differs from the frozen protocol"
        )
    repo_relative = Path(str(expected["repo_cache_relative"]))
    snapshot_relative = Path(str(expected["snapshot_relative_to_repo_cache"]))
    if (
        repo_relative.is_absolute()
        or snapshot_relative.is_absolute()
        or ".." in repo_relative.parts
        or ".." in snapshot_relative.parts
    ):
        raise BackendError("model asset manifest contains unsafe paths")
    repo_cache = (cache_dir / repo_relative).resolve(strict=True)
    snapshot = (repo_cache / snapshot_relative).resolve(strict=True)
    _path_below(repo_cache, cache_dir, label="HF repository cache")
    if (
        snapshot.parent.name != "snapshots"
        or snapshot.name != str(protocol["model"]["revision"])
    ):
        raise BackendError("model asset snapshot path differs from frozen revision")
    files, required = _inventory_snapshot(
        snapshot_path=snapshot,
        repo_cache_root=repo_cache,
    )
    actual = dict(expected)
    actual["required_asset_classes"] = required
    actual["file_count"] = len(files)
    actual["total_size_bytes"] = sum(int(row["size_bytes"]) for row in files)
    actual["files"] = files
    actual["file_set_sha256"] = sha256_bytes(
        canonical_json_text(files).encode("utf-8")
    )
    if actual != expected:
        raise BackendError("model snapshot assets differ from frozen manifest")
    return expected


def _adapter_tree_record(path: Path) -> dict[str, Any]:
    root = path.resolve(strict=True)
    if not root.is_dir() or path.is_symlink():
        raise BackendError(f"adapter checkpoint is not a regular directory: {path}")
    files: list[dict[str, Any]] = []
    for candidate in sorted(root.rglob("*")):
        if candidate.is_symlink():
            raise BackendError(f"adapter checkpoint contains symlink: {candidate}")
        if candidate.is_dir():
            continue
        if not candidate.is_file():
            raise BackendError(f"unsupported adapter checkpoint entry: {candidate}")
        files.append(
            {
                "path": candidate.relative_to(root).as_posix(),
                "size_bytes": int(candidate.stat().st_size),
                "sha256": sha256_file(candidate),
            }
        )
    if not files or not any(
        row["path"].endswith((".safetensors", ".bin")) for row in files
    ):
        raise BackendError("adapter checkpoint has no serialized adapter weights")
    return {
        "path": str(root),
        "file_count": len(files),
        "total_size_bytes": sum(int(row["size_bytes"]) for row in files),
        "tree_sha256": sha256_bytes(canonical_json_text(files).encode("utf-8")),
        "files": files,
    }


def _validate_serialized_training_result_for_selection(
    result: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    seed: int,
    result_path: Path,
) -> None:
    """Recompute the selector from a formal seed's complete dev schedule."""

    required = {
        "seed",
        "optimizer_steps",
        "best_checkpoint",
        "best_step",
        "best_dev_rule_exact_match",
        "evaluations",
        "data_order_sha256",
        "trainable_contract",
        "optimizer_contract",
    }
    if set(result) != required:
        raise BackendError("serialized training-result schema differs")
    total_steps = int(protocol["lora"]["max_training_steps"])
    interval = int(protocol["lora"]["eval_interval_steps"])
    if result["seed"] != seed or result["optimizer_steps"] != total_steps:
        raise BackendError(f"training result identity/steps differ for seed {seed}")
    evaluations = result["evaluations"]
    if not isinstance(evaluations, list):
        raise BackendError("training result evaluations are not a list")
    expected_steps = list(range(interval, total_steps + 1, interval))
    if [
        row.get("step") for row in evaluations if isinstance(row, Mapping)
    ] != expected_steps:
        raise BackendError("training result evaluation schedule differs")
    from .scoring import CheckpointMetrics, select_checkpoint

    metrics: list[CheckpointMetrics] = []
    for row in evaluations:
        expected_keys = {
            "checkpoint_path",
            "step",
            "parse_count",
            "exact_count",
            "total",
            "private_probe_accuracy",
            "completion_loss",
        }
        if not isinstance(row, Mapping) or set(row) != expected_keys:
            raise BackendError("training evaluation schema differs")
        step = int(row["step"])
        checkpoint = Path(str(row["checkpoint_path"])).resolve(strict=True)
        if (
            checkpoint.parent != result_path.parent.resolve(strict=True)
            or checkpoint.name != f"checkpoint-step-{step:06d}"
        ):
            raise BackendError("training evaluation checkpoint path differs")
        total = row["total"]
        parsed = row["parse_count"]
        exact = row["exact_count"]
        if (
            isinstance(total, bool)
            or not isinstance(total, int)
            or total != 64
            or isinstance(parsed, bool)
            or not isinstance(parsed, int)
            or isinstance(exact, bool)
            or not isinstance(exact, int)
            or not 0 <= exact <= parsed <= total
        ):
            raise BackendError("training evaluation denominator/counts differ")
        try:
            metric = CheckpointMetrics(
                path=str(checkpoint),
                step=step,
                dev_rule_exact_match=exact / total,
                dev_private_probe_accuracy=float(
                    row["private_probe_accuracy"]
                ),
                dev_completion_loss=float(row["completion_loss"]),
            )
        except (TypeError, ValueError) as exc:
            raise BackendError("training evaluation metrics are invalid") from exc
        state = read_json(checkpoint / "training_state.json")
        if (
            state.get("seed") != seed
            or state.get("step") != step
            or state.get("data_order_sha256") != result["data_order_sha256"]
            or state.get("optimizer_contract") != result["optimizer_contract"]
        ):
            raise BackendError("checkpoint training state differs from result")
        metrics.append(metric)
    selected = select_checkpoint(metrics)
    if (
        result["best_checkpoint"] != selected.path
        or result["best_step"] != selected.step
        or result["best_dev_rule_exact_match"]
        != selected.dev_rule_exact_match
    ):
        raise BackendError("training result best checkpoint fields were not recomputed")


def build_selected_checkpoints_manifest(
    *,
    protocol: Mapping[str, Any],
    training_result_paths: Mapping[int, Path],
    target_lock_path: Path,
) -> dict[str, Any]:
    """Bind each formal seed to one verified result and adapter tree."""

    expected_seeds = tuple(int(seed) for seed in protocol["lora"]["seeds"])
    if set(training_result_paths) != set(expected_seeds):
        raise BackendError("selected checkpoints must contain exactly the formal seeds")
    target_path = target_lock_path.resolve(strict=True)
    checkpoints: list[dict[str, Any]] = []
    for seed in expected_seeds:
        result_path = training_result_paths[seed].resolve(strict=True)
        result = read_json(result_path)
        _validate_serialized_training_result_for_selection(
            result,
            protocol=protocol,
            seed=seed,
            result_path=result_path,
        )
        best_step = result.get("best_step")
        if (
            isinstance(best_step, bool)
            or not isinstance(best_step, int)
            or best_step <= 0
            or best_step % int(protocol["lora"]["eval_interval_steps"]) != 0
        ):
            raise BackendError(f"training result best_step is invalid for seed {seed}")
        checkpoint = Path(str(result.get("best_checkpoint", ""))).resolve(strict=True)
        if checkpoint.parent != result_path.parent:
            raise BackendError(
                f"selected checkpoint escapes its seed output root: {seed}"
            )
        if checkpoint.name != f"checkpoint-step-{best_step:06d}":
            raise BackendError(
                f"selected checkpoint path/step disagree for seed {seed}"
            )
        checkpoints.append(
            {
                "seed": seed,
                "training_result": {
                    "path": str(result_path),
                    "sha256": sha256_file(result_path),
                },
                "best_step": best_step,
                "adapter": _adapter_tree_record(checkpoint),
            }
        )
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "model_id": protocol["model"]["model_id"],
        "base_revision": protocol["model"]["revision"],
        "lora_target_lock": {
            "path": str(target_path),
            "sha256": sha256_file(target_path),
        },
        "checkpoints": checkpoints,
    }


def write_selected_checkpoints_manifest(
    path: Path,
    *,
    protocol: Mapping[str, Any],
    training_result_paths: Mapping[int, Path],
    target_lock_path: Path,
) -> dict[str, Any]:
    manifest = build_selected_checkpoints_manifest(
        protocol=protocol,
        training_result_paths=training_result_paths,
        target_lock_path=target_lock_path,
    )
    if path.exists():
        if read_json(path) != manifest:
            raise BackendError("existing selected-checkpoints manifest differs")
        return manifest
    atomic_write_json(path, manifest)
    return manifest


def validate_selected_checkpoints_manifest(
    path: Path,
    *,
    protocol: Mapping[str, Any],
    target_lock_path: Path,
) -> dict[str, Any]:
    expected = read_json(path)
    records = expected.get("checkpoints")
    if not isinstance(records, list):
        raise BackendError("selected-checkpoints manifest has no checkpoint records")
    result_paths: dict[int, Path] = {}
    for record in records:
        if not isinstance(record, dict):
            raise BackendError("selected-checkpoints record is invalid")
        seed = record.get("seed")
        training_result = record.get("training_result")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not isinstance(training_result, dict)
            or set(training_result) != {"path", "sha256"}
        ):
            raise BackendError("selected-checkpoints record schema differs")
        if seed in result_paths:
            raise BackendError("selected-checkpoints contains duplicate seed")
        result_paths[seed] = Path(str(training_result["path"]))
    actual = build_selected_checkpoints_manifest(
        protocol=protocol,
        training_result_paths=result_paths,
        target_lock_path=target_lock_path,
    )
    if actual != expected:
        raise BackendError("selected checkpoint artifacts differ from manifest")
    return expected


def selected_adapter_path(
    manifest: Mapping[str, Any],
    *,
    seed: int,
) -> Path:
    matches = [
        Path(str(record["adapter"]["path"]))
        for record in manifest["checkpoints"]
        if record["seed"] == seed
    ]
    if len(matches) != 1:
        raise BackendError(f"no unique selected adapter for formal seed {seed}")
    return matches[0].resolve(strict=True)


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    request_id: str
    messages: tuple[dict[str, Any], ...]
    max_new_tokens: int
    do_sample: bool = False
    num_beams: int = 1
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if not self.messages:
            raise ValueError("messages must not be empty")
        if self.do_sample:
            raise ValueError("formal requests must not sample")
        if self.num_beams != 1:
            raise ValueError("formal requests require num_beams=1")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "messages": self.messages,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "num_beams": self.num_beams,
            "seed": self.seed,
        }

    @property
    def request_sha256(self) -> str:
        return sha256_bytes(
            canonical_json_text(self.to_dict()).encode("utf-8")
        )


@dataclass(frozen=True, slots=True)
class GenerationResult:
    request_id: str
    raw_text: str
    request_sha256: str
    completion_sha256: str
    prompt_tokens: int | None
    completion_tokens: int | None
    backend: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelBackend(Protocol):
    @property
    def environment_report(self) -> Mapping[str, Any]: ...

    def generate(self, request: GenerationRequest) -> GenerationResult: ...


class MockBackend:
    """A deterministic response map for wiring tests.

    This backend never reads labels, scorer-only data, or metadata from a
    request.  Each request ID must have an explicit response, which makes
    accidental oracle behavior in a smoke test impossible.
    """

    def __init__(self, responses: Mapping[str, str]) -> None:
        if not responses:
            raise ValueError("mock response map must not be empty")
        if any(not isinstance(key, str) or not key for key in responses):
            raise ValueError("mock response IDs must be non-empty strings")
        if any(not isinstance(value, str) for value in responses.values()):
            raise ValueError("mock responses must be text")
        self._responses = dict(responses)

    @property
    def environment_report(self) -> Mapping[str, Any]:
        return {
            "backend": "mock",
            "formal_model": False,
            "note": "test-only explicit response map; never a scientific result",
        }

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.request_id not in self._responses:
            raise BackendError(f"no mock response for {request.request_id}")
        raw_text = self._responses[request.request_id]
        return GenerationResult(
            request_id=request.request_id,
            raw_text=raw_text,
            request_sha256=request.request_sha256,
            completion_sha256=sha256_bytes(raw_text.encode("utf-8")),
            prompt_tokens=None,
            completion_tokens=None,
            backend="mock",
            metadata={"formal_model": False},
        )


def dependency_probe() -> dict[str, Any]:
    """Report dependencies without importing Torch or allocating a GPU."""

    packages = {
        "torch": "torch",
        "torchvision": "torchvision",
        "transformers": "transformers",
        "peft": "peft",
        "accelerate": "accelerate",
        "safetensors": "safetensors",
        "huggingface_hub": "huggingface-hub",
        "Pillow": "Pillow",
    }
    versions: dict[str, str | None] = {}
    for label, distribution in packages.items():
        try:
            versions[label] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[label] = None
    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": versions,
    }


def _nvidia_smi_probe() -> dict[str, Any]:
    """Record the installed driver/GPU identity without making it a dependency."""

    argv = (
        "nvidia-smi",
        "--query-gpu=index,uuid,name,driver_version",
        "--format=csv,noheader,nounits",
    )
    try:
        completed = subprocess.run(
            argv,
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
        return {
            "status": "UNAVAILABLE",
            "argv": list(argv),
            "reason_type": type(exc).__name__,
        }
    if completed.returncode != 0:
        return {
            "status": "UNAVAILABLE",
            "argv": list(argv),
            "returncode": completed.returncode,
            "stderr_tail": completed.stderr[-2000:],
        }
    rows: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        fields = [item.strip() for item in line.split(",", 3)]
        if len(fields) != 4:
            return {
                "status": "UNAVAILABLE",
                "argv": list(argv),
                "reason_type": "UnexpectedOutput",
            }
        rows.append(
            {
                "physical_index": fields[0],
                "uuid": fields[1],
                "name": fields[2],
                "driver_version": fields[3],
            }
        )
    return {"status": "PASS", "argv": list(argv), "devices": rows}


def cuda_probe(*, require_bfloat16: bool) -> dict[str, Any]:
    """Import Torch and verify only capabilities needed by the formal run."""

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise BackendError("Torch is not installed in the selected server environment") from exc
    cuda_available = bool(torch.cuda.is_available())
    devices: list[dict[str, Any]] = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "logical_index": index,
                    "name": properties.name,
                    "total_memory_bytes": int(properties.total_memory),
                    "capability": list(torch.cuda.get_device_capability(index)),
                    "uuid": (
                        str(properties.uuid)
                        if getattr(properties, "uuid", None) is not None
                        else None
                    ),
                }
            )
    bf16_supported = bool(
        cuda_available
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )
    if not cuda_available:
        raise BackendError("CUDA is unavailable; the formal Qwen run is blocked")
    if require_bfloat16 and not bf16_supported:
        raise BackendError("the selected CUDA runtime does not support bfloat16")
    driver_api_version: int | None = None
    driver_api = getattr(getattr(torch, "_C", None), "_cuda_getDriverVersion", None)
    if callable(driver_api):
        try:
            driver_api_version = int(driver_api())
        except (RuntimeError, TypeError, ValueError):
            driver_api_version = None
    cudnn_version = None
    cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
    if cudnn is not None and callable(getattr(cudnn, "version", None)):
        cudnn_version = cudnn.version()
    return {
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "torch_cuda_version": torch.version.cuda,
        "cuda_driver_api_version": driver_api_version,
        "cudnn_version": cudnn_version,
        "bf16_supported": bf16_supported,
        "devices": devices,
        "nvidia_smi": _nvidia_smi_probe(),
    }


@dataclass(slots=True)
class LoadedModel:
    model: Any
    processor: Any
    device: str
    model_id: str
    revision: str
    adapter_path: str | None


def _resolve_transformers_loader(transformers: Any, name: str) -> Any:
    loader = getattr(transformers, name, None)
    if loader is None:
        raise BackendError(
            f"installed Transformers does not provide the frozen loader {name}; "
            "change the server environment, not protocol.json"
        )
    return loader


def load_huggingface_model(
    *,
    protocol: Mapping[str, Any],
    cache_dir: Path,
    local_files_only: bool,
    device: str,
    attention_implementation: str = "auto",
    adapter_path: Path | None = None,
) -> LoadedModel:
    """Load the exact frozen revision, optionally followed by one PEFT adapter."""

    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise BackendError("Torch and Transformers are required on the server") from exc
    model_contract = protocol["model"]
    model_id = str(model_contract["model_id"])
    revision = str(model_contract["revision"])
    if model_contract.get("fallback_model_allowed") is not False:
        raise BackendError("fallback model is forbidden")
    if model_contract.get("precision") != "bfloat16":
        raise BackendError("this implementation supports only the frozen bfloat16 run")

    processor_loader = _resolve_transformers_loader(
        transformers, str(model_contract["processor_loader"]).split(".")[-1]
    )
    model_loader = _resolve_transformers_loader(
        transformers, str(model_contract["model_loader"]).split(".")[-1]
    )
    common = {
        "revision": revision,
        "cache_dir": str(cache_dir),
        "local_files_only": local_files_only,
        "trust_remote_code": False,
    }
    processor = processor_loader.from_pretrained(model_id, **common)
    model_kwargs: dict[str, Any] = {
        **common,
        "torch_dtype": torch.bfloat16,
        "device_map": {"": device},
    }
    if attention_implementation != "auto":
        model_kwargs["attn_implementation"] = attention_implementation
    model = model_loader.from_pretrained(model_id, **model_kwargs)

    commit_hash = getattr(getattr(model, "config", None), "_commit_hash", None)
    if commit_hash is not None and commit_hash != revision:
        raise BackendError(
            f"loaded model commit {commit_hash!r} differs from frozen {revision!r}"
        )
    if adapter_path is not None:
        try:
            peft = importlib.import_module("peft")
        except ImportError as exc:
            raise BackendError("PEFT is required to load a LoRA adapter") from exc
        model = peft.PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=False,
            autocast_adapter_dtype=False,
        )
        assert_lora_parameter_precision(model)
    model.eval()
    return LoadedModel(
        model=model,
        processor=processor,
        device=device,
        model_id=model_id,
        revision=revision,
        adapter_path=str(adapter_path) if adapter_path else None,
    )


def assert_fully_frozen(model: Any) -> None:
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if trainable:
        preview = ", ".join(trainable[:10])
        raise BackendError(f"Stage A model is not fully frozen: {preview}")


def model_parameter_audit(model: Any) -> dict[str, Any]:
    total = 0
    trainable = 0
    dtype_numel: dict[str, int] = {}
    adapter_modules = 0
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        total += count
        trainable += count if parameter.requires_grad else 0
        dtype = str(parameter.dtype)
        dtype_numel[dtype] = dtype_numel.get(dtype, 0) + count
        lowered = name.lower()
        if ".lora_a." in lowered or ".lora_b." in lowered:
            adapter_modules += 1
    return {
        "total_parameter_numel": total,
        "trainable_parameter_numel": trainable,
        "dtype_numel": dict(sorted(dtype_numel.items())),
        "adapter_or_lora_parameter_tensor_count": adapter_modules,
    }


def assert_clean_base_model(loaded: LoadedModel) -> dict[str, Any]:
    """Prove Stage A did not silently load even a frozen adapter."""

    if loaded.adapter_path is not None:
        raise BackendError("clean Stage A base cannot have adapter_path")
    model = loaded.model
    peft_config = getattr(model, "peft_config", None)
    if peft_config:
        raise BackendError("clean Stage A base exposes non-empty peft_config")
    active = getattr(model, "active_adapters", None)
    if callable(active):
        active = active()
    if active:
        raise BackendError(f"clean Stage A base has active adapters: {active}")
    lora_modules = [
        name
        for name, _ in model.named_modules()
        if ".lora_A" in name
        or ".lora_B" in name
        or name.endswith("lora_A")
        or name.endswith("lora_B")
    ]
    lora_parameters = [
        name
        for name, _ in model.named_parameters()
        if ".lora_A." in name or ".lora_B." in name
    ]
    if lora_modules or lora_parameters:
        raise BackendError("clean Stage A base contains LoRA modules or parameters")
    audit = model_parameter_audit(model)
    if audit["adapter_or_lora_parameter_tensor_count"] != 0:
        raise BackendError("clean Stage A base adapter count is non-zero")
    return audit


def freeze_all_parameters(model: Any) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    assert_fully_frozen(model)


def _module_by_name(model: Any, name: str) -> Any:
    modules = dict(model.named_modules())
    if name not in modules:
        raise BackendError(f"module disappeared from model: {name}")
    return modules[name]


def _find_language_root(model: Any, policy: Mapping[str, Any]) -> str:
    """Resolve one language stack before selecting any target Linear.

    Explicit ``language_model`` or ``text_model`` components are preferred.
    A model without either is accepted only when exactly one non-visual
    ``ModuleList`` named ``layers`` can be identified.
    """

    modules = dict(model.named_modules())
    excluded = tuple(
        str(fragment).lower()
        for fragment in policy.get("excluded_name_fragments", ())
    )
    explicit: set[str] = set()
    for name in modules:
        parts = name.split(".")
        for marker in ("language_model", "text_model"):
            if marker in parts:
                explicit.add(".".join(parts[: parts.index(marker) + 1]))
    explicit = {
        root
        for root in explicit
        if not any(fragment in root.lower() for fragment in excluded)
    }
    minimal_explicit = {
        root
        for root in explicit
        if not any(
            other != root and root.startswith(other + ".") for other in explicit
        )
    }
    if len(minimal_explicit) == 1:
        return next(iter(minimal_explicit))
    if len(minimal_explicit) > 1:
        raise BackendError(
            f"ambiguous language roots: {sorted(minimal_explicit)}"
        )

    torch = importlib.import_module("torch")
    candidates: list[str] = []
    for name, module in modules.items():
        if not name.endswith(".layers"):
            continue
        if any(fragment in name.lower() for fragment in excluded):
            continue
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
            candidates.append(name[: -len(".layers")])
    if len(candidates) != 1:
        raise BackendError(
            "could not resolve exactly one non-visual language root; "
            f"candidates={sorted(candidates)}"
        )
    return candidates[0]


def discover_lora_target_lock(
    *,
    model: Any,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a structural allowlist for language-side Linear modules only."""

    torch = importlib.import_module("torch")
    policy = protocol["lora"]["target_policy"]
    if policy.get("required_module_type") != "torch.nn.Linear":
        raise BackendError("unsupported LoRA target module type")
    language_root = _find_language_root(model, policy)
    excluded = tuple(
        str(fragment).lower()
        for fragment in policy["excluded_name_fragments"]
    )
    entries: list[dict[str, Any]] = []
    for name, module in model.named_modules():
        if not (name == language_root or name.startswith(language_root + ".")):
            continue
        if any(fragment in name.lower() for fragment in excluded):
            continue
        if not isinstance(module, torch.nn.Linear):
            continue
        entry = {
            "name": name,
            "module_type": f"{type(module).__module__}.{type(module).__qualname__}",
            "in_features": int(module.in_features),
            "out_features": int(module.out_features),
            "weight_shape": list(module.weight.shape),
            "weight_dtype": str(module.weight.dtype),
            "bias_shape": (
                list(module.bias.shape) if module.bias is not None else None
            ),
            "parameter_count": int(
                module.weight.numel()
                + (module.bias.numel() if module.bias is not None else 0)
            ),
        }
        entry["entry_sha256"] = sha256_bytes(
            canonical_json_text(entry).encode("utf-8")
        )
        entries.append(entry)
    if not entries:
        raise BackendError(f"no eligible language Linear modules below {language_root}")
    entries.sort(key=lambda row: row["name"])
    structural_sha256 = sha256_bytes(
        canonical_json_text(entries).encode("utf-8")
    )
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "model_id": protocol["model"]["model_id"],
        "revision": protocol["model"]["revision"],
        "language_root": language_root,
        "target_modules": entries,
        "structural_sha256": structural_sha256,
    }


def write_lora_target_lock(
    path: Path,
    *,
    model: Any,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    lock = discover_lora_target_lock(model=model, protocol=protocol)
    if path.exists():
        existing = read_json(path)
        if existing != lock:
            raise BackendError("existing LoRA target lock differs from loaded model")
        return existing
    atomic_write_json(path, lock)
    return lock


def build_processor_interface_lock(
    *,
    processor: Any,
    protocol: Mapping[str, Any],
    visual_probe: Mapping[str, Any],
) -> dict[str, Any]:
    """Capture the actual processor/chat/image interface used by all stages."""

    tokenizer = getattr(processor, "tokenizer", None)
    image_processor = getattr(processor, "image_processor", None)
    chat_template = getattr(processor, "chat_template", None)
    if chat_template is None and tokenizer is not None:
        chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template is None:
        raise BackendError("processor does not expose a chat template to lock")
    image_config: Any = None
    if image_processor is not None and hasattr(image_processor, "to_dict"):
        image_config = image_processor.to_dict()
    tokenizer_contract = {
        "class": (
            f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
            if tokenizer is not None
            else None
        ),
        "model_max_length": getattr(tokenizer, "model_max_length", None),
        "padding_side": getattr(tokenizer, "padding_side", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
    }
    interface = {
        "processor_class": f"{type(processor).__module__}.{type(processor).__qualname__}",
        "chat_template_sha256": sha256_bytes(
            canonical_json_text(chat_template).encode("utf-8")
        ),
        "image_processor": image_config,
        "tokenizer": tokenizer_contract,
        "application": {
            "enable_thinking": False,
            "truncation": False,
            "overflow_policy": "fail",
            "padding": "longest",
            "packing": False,
            "formal_batch_size": 1,
        },
        "visual_probe": dict(visual_probe),
    }
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "model_id": protocol["model"]["model_id"],
        "revision": protocol["model"]["revision"],
        "interface": interface,
        "interface_sha256": sha256_bytes(
            canonical_json_text(interface).encode("utf-8")
        ),
    }


def write_processor_interface_lock(
    path: Path,
    *,
    processor: Any,
    protocol: Mapping[str, Any],
    visual_probe: Mapping[str, Any],
) -> dict[str, Any]:
    lock = build_processor_interface_lock(
        processor=processor,
        protocol=protocol,
        visual_probe=visual_probe,
    )
    if path.exists():
        existing = read_json(path)
        if existing != lock:
            raise BackendError(
                "existing processor interface lock differs from loaded processor"
            )
        return existing
    atomic_write_json(path, lock)
    return lock


def validate_processor_interface_lock(
    path: Path,
    *,
    processor: Any,
    protocol: Mapping[str, Any],
    visual_probe_path: Path,
) -> dict[str, Any]:
    """Rebuild the processor lock from the live package and one public frame."""

    expected = read_json(path)
    probe = probe_processor_multimodal_contract(
        processor=processor,
        image_path=visual_probe_path,
    )
    actual = build_processor_interface_lock(
        processor=processor,
        protocol=protocol,
        visual_probe=probe,
    )
    if actual != expected:
        raise BackendError(
            "live processor interface differs from the frozen processor lock"
        )
    return expected


def validate_lora_target_lock(
    *,
    model: Any,
    protocol: Mapping[str, Any],
    lock: Mapping[str, Any],
) -> tuple[str, ...]:
    actual = discover_lora_target_lock(model=model, protocol=protocol)
    if actual != dict(lock):
        raise BackendError("loaded model structure differs from LoRA target lock")
    names = tuple(str(row["name"]) for row in lock["target_modules"])
    if len(names) != len(set(names)):
        raise BackendError("LoRA target lock contains duplicate module names")
    return names


def _base_name_from_lora_parameter(parameter_name: str) -> str | None:
    for marker in (".lora_A.", ".lora_B."):
        if marker in parameter_name:
            return parameter_name.split(marker, 1)[0]
    return None


def _parameter_shape(parameter: Any) -> list[int]:
    try:
        return [int(value) for value in parameter.shape]
    except (AttributeError, TypeError, ValueError) as exc:
        raise BackendError("model parameter does not expose a valid shape") from exc


def _lora_parameter_records(
    model: Any,
    *,
    trainable_only: bool,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for name, parameter in model.named_parameters():
        if trainable_only and not parameter.requires_grad:
            continue
        if _base_name_from_lora_parameter(name) is None:
            continue
        records.append(
            {
                "name": name,
                "shape": _parameter_shape(parameter),
                "dtype": str(parameter.dtype),
                "numel": int(parameter.numel()),
            }
        )
    records.sort(key=lambda row: str(row["name"]))
    return records


def assert_lora_parameter_precision(
    model: Any,
    *,
    expected_dtype: str = "torch.bfloat16",
) -> dict[str, Any]:
    """Prove every loaded LoRA tensor has the frozen BF16 dtype."""

    records = _lora_parameter_records(model, trainable_only=False)
    if not records:
        raise BackendError("adapter-backed model exposes no LoRA parameters")
    dtype_numel: dict[str, int] = {}
    for record in records:
        dtype = str(record["dtype"])
        dtype_numel[dtype] = dtype_numel.get(dtype, 0) + int(record["numel"])
    if set(dtype_numel) != {expected_dtype}:
        raise BackendError(
            "LoRA parameter dtype differs from the frozen BF16 contract: "
            f"{dict(sorted(dtype_numel.items()))}"
        )
    return {
        "precision": "bfloat16",
        "lora_parameter_tensors": len(records),
        "lora_parameter_numel": sum(int(row["numel"]) for row in records),
        "lora_dtype_numel": dict(sorted(dtype_numel.items())),
        "lora_names_sha256": sha256_bytes(
            canonical_json_text([row["name"] for row in records]).encode("utf-8")
        ),
    }


_TRAINABLE_LORA_CONTRACT_KEYS = {
    "precision",
    "trainable_parameter_tensors",
    "trainable_parameter_numel",
    "total_parameter_numel",
    "trainable_parameter_ratio",
    "locked_target_modules",
    "base_trainable_numel",
    "vision_trainable_numel",
    "connector_trainable_numel",
    "embedding_trainable_numel",
    "head_trainable_numel",
    "trainable_names_sha256",
    "trainable_dtype_numel",
    "trainable_parameters",
}


def validate_locked_lora_trainable_contract(
    contract: Mapping[str, Any],
    allowed_target_names: Sequence[str],
) -> dict[str, Any]:
    """Recompute all internally checkable fields of a serialized BF16 audit."""

    if set(contract) != _TRAINABLE_LORA_CONTRACT_KEYS:
        raise BackendError("trainable LoRA contract schema differs")
    if contract.get("precision") != "bfloat16":
        raise BackendError("trainable LoRA precision differs from bfloat16")
    rows = contract.get("trainable_parameters")
    if not isinstance(rows, list) or not rows:
        raise BackendError("trainable LoRA contract has no parameter records")
    allowed = tuple(str(name) for name in allowed_target_names)
    if not allowed or len(allowed) != len(set(allowed)):
        raise BackendError("trainable LoRA contract target allowlist is invalid")

    normalized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_targets: set[str] = set()
    dtype_numel: dict[str, int] = {}
    for raw in rows:
        if not isinstance(raw, Mapping) or set(raw) != {
            "name",
            "shape",
            "dtype",
            "numel",
        }:
            raise BackendError("trainable LoRA parameter record schema differs")
        name = raw["name"]
        shape = raw["shape"]
        dtype = raw["dtype"]
        numel = raw["numel"]
        if not isinstance(name, str) or not name or name in seen_names:
            raise BackendError("trainable LoRA parameter names are invalid")
        if (
            not isinstance(shape, list)
            or not shape
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                for value in shape
            )
        ):
            raise BackendError("trainable LoRA parameter shape is invalid")
        if isinstance(numel, bool) or not isinstance(numel, int) or numel <= 0:
            raise BackendError("trainable LoRA parameter numel is invalid")
        product = 1
        for value in shape:
            product *= value
        if product != numel:
            raise BackendError("trainable LoRA shape/numel disagree")
        if dtype != "torch.bfloat16":
            raise BackendError(
                f"trainable LoRA parameter is not BF16: {name} has {dtype!r}"
            )
        base_name = _base_name_from_lora_parameter(name)
        if base_name is None:
            raise BackendError(f"trainable parameter is not LoRA: {name}")
        matches = [
            target
            for target in allowed
            if base_name == target or base_name.endswith("." + target)
        ]
        if len(matches) != 1:
            raise BackendError(
                f"serialized trainable LoRA parameter is outside target lock: {name}"
            )
        seen_targets.add(matches[0])
        seen_names.add(name)
        dtype_numel[dtype] = dtype_numel.get(dtype, 0) + numel
        normalized.append(
            {"name": name, "shape": list(shape), "dtype": dtype, "numel": numel}
        )
    normalized.sort(key=lambda row: row["name"])
    if normalized != rows:
        raise BackendError("trainable LoRA parameter records are not canonically sorted")
    if seen_targets != set(allowed):
        raise BackendError("trainable LoRA contract does not cover every locked target")

    trainable_numel = sum(int(row["numel"]) for row in normalized)
    total_numel = contract.get("total_parameter_numel")
    if (
        isinstance(total_numel, bool)
        or not isinstance(total_numel, int)
        or total_numel < trainable_numel
        or total_numel <= 0
    ):
        raise BackendError("trainable LoRA total parameter count is invalid")
    expected_ratio = trainable_numel / total_numel
    if (
        contract.get("trainable_parameter_tensors") != len(normalized)
        or contract.get("trainable_parameter_numel") != trainable_numel
        or contract.get("trainable_parameter_ratio") != expected_ratio
        or contract.get("locked_target_modules") != len(allowed)
        or contract.get("trainable_dtype_numel")
        != dict(sorted(dtype_numel.items()))
        or contract.get("trainable_names_sha256")
        != sha256_bytes(
            canonical_json_text([row["name"] for row in normalized]).encode("utf-8")
        )
    ):
        raise BackendError("trainable LoRA aggregate audit differs from parameter rows")
    if any(
        contract.get(key) != 0
        for key in (
            "base_trainable_numel",
            "vision_trainable_numel",
            "connector_trainable_numel",
            "embedding_trainable_numel",
            "head_trainable_numel",
        )
    ):
        raise BackendError("trainable LoRA contract contains forbidden parameter counts")
    return dict(contract)


def assert_only_locked_lora_trainable(
    model: Any,
    allowed_target_names: Sequence[str],
) -> dict[str, Any]:
    """Reject any trainable base, vision, connector, embedding, or head weight."""

    allowed = tuple(allowed_target_names)
    seen_targets: set[str] = set()
    trainable: list[dict[str, Any]] = []
    total_numel = 0
    trainable_numel = 0
    dtype_numel: dict[str, int] = {}
    category_numel = {
        "base": 0,
        "vision": 0,
        "connector": 0,
        "embedding": 0,
        "head": 0,
    }
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        total_numel += count
        if not parameter.requires_grad:
            continue
        dtype = str(parameter.dtype)
        record = {
            "name": name,
            "shape": _parameter_shape(parameter),
            "dtype": dtype,
            "numel": count,
        }
        trainable.append(record)
        trainable_numel += count
        dtype_numel[dtype] = dtype_numel.get(dtype, 0) + count
        base_name = _base_name_from_lora_parameter(name)
        if base_name is None:
            category_numel["base"] += count
            raise BackendError(f"non-LoRA parameter is trainable: {name}")
        lowered = name.lower()
        if "visual" in lowered or "vision" in lowered:
            category_numel["vision"] += count
        if "connector" in lowered or "projector" in lowered:
            category_numel["connector"] += count
        if "embed" in lowered:
            category_numel["embedding"] += count
        if "lm_head" in lowered or "output" in lowered:
            category_numel["head"] += count
        matches = [
            target
            for target in allowed
            if base_name == target or base_name.endswith("." + target)
        ]
        if len(matches) != 1:
            raise BackendError(
                f"trainable LoRA parameter is outside exact target allowlist: {name}"
            )
        seen_targets.add(matches[0])
    if not trainable:
        raise BackendError("PEFT injection produced no trainable parameters")
    missing = sorted(set(allowed) - seen_targets)
    if missing:
        raise BackendError(
            "not every locked target received trainable LoRA weights: "
            + ", ".join(missing[:10])
        )
    nonzero_forbidden = {
        key: value for key, value in category_numel.items() if value
    }
    if nonzero_forbidden:
        raise BackendError(
            f"forbidden trainable parameter categories: {nonzero_forbidden}"
        )
    trainable.sort(key=lambda row: str(row["name"]))
    contract = {
        "precision": "bfloat16",
        "trainable_parameter_tensors": len(trainable),
        "trainable_parameter_numel": trainable_numel,
        "total_parameter_numel": total_numel,
        "trainable_parameter_ratio": trainable_numel / total_numel,
        "locked_target_modules": len(allowed),
        "base_trainable_numel": category_numel["base"],
        "vision_trainable_numel": category_numel["vision"],
        "connector_trainable_numel": category_numel["connector"],
        "embedding_trainable_numel": category_numel["embedding"],
        "head_trainable_numel": category_numel["head"],
        "trainable_names_sha256": sha256_bytes(
            canonical_json_text([row["name"] for row in trainable]).encode("utf-8")
        ),
        "trainable_dtype_numel": dict(sorted(dtype_numel.items())),
        "trainable_parameters": trainable,
    }
    validate_locked_lora_trainable_contract(contract, allowed)
    return contract


class HuggingFaceQwenBackend:
    """One loaded frozen or adapter-backed model; one request per fresh context."""

    def __init__(
        self,
        loaded: LoadedModel,
        *,
        protocol: Mapping[str, Any],
        require_frozen: bool = True,
    ) -> None:
        self.loaded = loaded
        self.protocol = protocol
        self.require_frozen = require_frozen
        if require_frozen:
            freeze_all_parameters(self.loaded.model)
        parameter_audit = model_parameter_audit(self.loaded.model)
        if require_frozen and loaded.adapter_path is None:
            parameter_audit = assert_clean_base_model(self.loaded)
        self._environment_report = {
            "backend": "huggingface",
            "formal_model": True,
            "model_id": loaded.model_id,
            "revision": loaded.revision,
            "device": loaded.device,
            "adapter_path": loaded.adapter_path,
            "model_class": type(loaded.model).__qualname__,
            "processor_class": type(loaded.processor).__qualname__,
            "parameter_audit": parameter_audit,
        }

    @property
    def environment_report(self) -> Mapping[str, Any]:
        return self._environment_report

    @classmethod
    def load(
        cls,
        *,
        protocol: Mapping[str, Any],
        cache_dir: Path,
        local_files_only: bool,
        device: str,
        attention_implementation: str = "auto",
        adapter_path: Path | None = None,
    ) -> "HuggingFaceQwenBackend":
        loaded = load_huggingface_model(
            protocol=protocol,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            device=device,
            attention_implementation=attention_implementation,
            adapter_path=adapter_path,
        )
        return cls(loaded, protocol=protocol, require_frozen=True)

    def _prepare_inputs(self, messages: Sequence[Mapping[str, Any]]) -> Any:
        processor = self.loaded.processor
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
            "enable_thinking": False,
            "truncation": False,
            "padding": "longest",
        }
        try:
            inputs = processor.apply_chat_template(list(messages), **kwargs)
        except TypeError as exc:
            raise BackendError(
                "processor chat template rejected the frozen multimodal interface; "
                "record the server package versions and stop rather than changing "
                "the prompt or model"
            ) from exc
        if not isinstance(inputs, Mapping) or "input_ids" not in inputs:
            raise BackendError("processor did not return an input_ids mapping")
        image_count = 0
        for message in messages:
            content = message.get("content")
            if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
                continue
            for block in content:
                if isinstance(block, Mapping) and block.get("type") == "image":
                    image_count += 1
        if image_count:
            assert_visual_tensor_mapping(
                inputs,
                expected_image_count=image_count,
            )
        else:
            unexpected_visual = sorted(
                key
                for key in inputs
                if key
                in {
                    "pixel_values",
                    "image_grid_thw",
                    "pixel_values_videos",
                    "video_grid_thw",
                }
            )
            if unexpected_visual:
                raise BackendError(
                    "text-only request unexpectedly produced visual tensors "
                    f"{unexpected_visual}; processor/request routing is ambiguous"
                )
        return {
            key: value.to(self.loaded.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

    def generate(self, request: GenerationRequest) -> GenerationResult:
        torch = importlib.import_module("torch")
        if self.require_frozen:
            assert_fully_frozen(self.loaded.model)
        inputs = self._prepare_inputs(request.messages)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        generation_kwargs = {
            "max_new_tokens": request.max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
        }
        torch.cuda.reset_peak_memory_stats(self.loaded.device)
        torch.cuda.synchronize(self.loaded.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.loaded.model.generate(**inputs, **generation_kwargs)
        torch.cuda.synchronize(self.loaded.device)
        latency_seconds = time.perf_counter() - started
        completion_ids = output_ids[:, prompt_tokens:]
        decoded = self.loaded.processor.batch_decode(
            completion_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if len(decoded) != 1:
            raise BackendError("formal batch_size=1 produced multiple completions")
        raw_text = decoded[0]
        metadata = dict(self.environment_report)
        metadata["request_runtime"] = {
            "device": self.loaded.device,
            "latency_seconds": latency_seconds,
            "peak_memory_allocated_bytes": int(
                torch.cuda.max_memory_allocated(self.loaded.device)
            ),
        }
        return GenerationResult(
            request_id=request.request_id,
            raw_text=raw_text,
            request_sha256=request.request_sha256,
            completion_sha256=sha256_bytes(raw_text.encode("utf-8")),
            prompt_tokens=prompt_tokens,
            completion_tokens=int(completion_ids.shape[-1]),
            backend="huggingface",
            metadata=metadata,
        )
