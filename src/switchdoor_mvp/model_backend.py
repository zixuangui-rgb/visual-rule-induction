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
from .contracts import (
    CANONICAL_RULE_COMPLETIONS,
    PERCEPTION_COMPLETIONS,
    TEMPORAL_COMPLETIONS,
)
from .protocol import sha256_file


class BackendError(RuntimeError):
    """A backend cannot satisfy the frozen model contract."""


class ModelOutputFailure(BackendError):
    """A generated model continuation is unusable but remains scoreable.

    This exception is deliberately narrower than :class:`BackendError`.
    Evaluation may convert only this typed failure into one fixed-denominator
    invalid prediction.  Processor, tensor, CUDA, request-binding, and other
    backend/interface failures continue to propagate and fail the stage.
    """

    _REASONS = frozenset(
        {
            "reasoning_not_closed",
            "reasoning_budget_exhausted",
            "finite_answer_invalid",
        }
    )
    _RESERVED_DIAGNOSTIC_KEYS = frozenset(
        {
            "kind",
            "reason",
            "message",
            "raw_output_text",
            "raw_output_sha256",
            "scoreable_invalid",
            "retry_count",
        }
    )

    def __init__(
        self,
        *,
        reason: str,
        message: str,
        raw_text: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        backend: str,
        diagnostics: Mapping[str, Any],
    ) -> None:
        if reason not in self._REASONS:
            raise ValueError(f"unsupported model-output failure reason: {reason!r}")
        if not isinstance(message, str) or not message:
            raise ValueError("model-output failure message must be non-empty text")
        if not isinstance(raw_text, str):
            raise ValueError("model-output failure raw_text must be text")
        for label, value in (
            ("prompt_tokens", prompt_tokens),
            ("completion_tokens", completion_tokens),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    f"model-output failure {label} must be non-negative or null"
                )
        if not isinstance(backend, str) or not backend:
            raise ValueError("model-output failure backend must be non-empty text")
        if not isinstance(diagnostics, Mapping):
            raise ValueError("model-output failure diagnostics must be a mapping")
        normalized = dict(diagnostics)
        overlap = self._RESERVED_DIAGNOSTIC_KEYS & set(normalized)
        if overlap:
            raise ValueError(
                "model-output failure diagnostics use reserved keys: "
                f"{sorted(overlap)}"
            )
        # Fail at the source rather than discovering a non-serializable
        # diagnostic only after an expensive panel has completed.
        canonical_json_text(normalized)
        super().__init__(message)
        self.reason = reason
        self.raw_text = raw_text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.backend = backend
        self.diagnostics = normalized

    def with_diagnostics(self, **updates: Any) -> "ModelOutputFailure":
        """Return the same failure enriched by a higher generation layer."""

        diagnostics = {**self.diagnostics, **updates}
        return ModelOutputFailure(
            reason=self.reason,
            message=str(self),
            raw_text=self.raw_text,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            backend=self.backend,
            diagnostics=diagnostics,
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "kind": "model_output_failure",
            "reason": self.reason,
            "message": str(self),
            "raw_output_text": self.raw_text,
            "raw_output_sha256": sha256_bytes(
                self.raw_text.encode("utf-8")
            ),
            "scoreable_invalid": True,
            "retry_count": 0,
            **self.diagnostics,
        }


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
    """Exercise both Qwen thinking templates with the local-image contract.

    Thinking is a chat-template property, not a backend-global switch.  Probe
    both values so a release cannot attest only the non-thinking template and
    later silently run the thinking template (or vice versa).
    """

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
    tokenizer = getattr(processor, "tokenizer", processor)
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        raise BackendError("processor visual probe tokenizer cannot decode prompts")
    mode_contracts: dict[str, dict[str, Any]] = {}
    prompt_token_rows: dict[str, tuple[int, ...]] = {}
    prompt_texts: dict[str, str] = {}
    for mode, enabled in (("off", False), ("on", True)):
        try:
            encoded = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=enabled,
                truncation=False,
                padding="longest",
            )
        except (TypeError, ValueError, OSError) as exc:
            raise BackendError(
                f"processor rejected the frozen local-image {mode} thinking "
                "chat contract"
            ) from exc
        if not isinstance(encoded, Mapping):
            raise BackendError("processor visual probe did not return a mapping")
        visual_keys = assert_visual_tensor_mapping(
            encoded,
            expected_image_count=1,
        )
        input_ids = encoded["input_ids"]
        shape = getattr(input_ids, "shape", None)
        try:
            dimensions = tuple(int(item) for item in shape)
        except (TypeError, ValueError) as exc:
            raise BackendError(
                f"processor {mode} prompt input_ids has no tensor shape"
            ) from exc
        if len(dimensions) != 2 or dimensions[0] != 1 or dimensions[1] <= 0:
            raise BackendError(
                f"processor {mode} prompt must contain one non-empty token row"
            )
        try:
            prompt_token_ids = tuple(
                int(item) for item in input_ids[0].detach().cpu().tolist()
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise BackendError(
                f"processor {mode} prompt is not a tensor-like token row"
            ) from exc
        if (
            len(prompt_token_ids) != dimensions[1]
            or any(isinstance(item, bool) for item in prompt_token_ids)
        ):
            raise BackendError(
                f"processor {mode} prompt token row is malformed"
            )
        prompt_text = decode(
            prompt_token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(prompt_text, str) or not prompt_text:
            raise BackendError(
                f"processor {mode} prompt did not decode to non-empty text"
            )
        prompt_token_rows[mode] = prompt_token_ids
        prompt_texts[mode] = prompt_text
        tensor_contract: dict[str, dict[str, Any]] = {}
        for key in sorted(encoded):
            value = encoded[key]
            shape = getattr(value, "shape", None)
            tensor_contract[key] = {
                "shape": [int(item) for item in shape] if shape is not None else None,
                "dtype": str(getattr(value, "dtype", type(value).__name__)),
            }
        mode_contracts[mode] = {
            "enable_thinking": enabled,
            "input_keys": sorted(encoded),
            "visual_tensor_keys": list(visual_keys),
            "tensor_contract": tensor_contract,
            "prompt_token_count": len(prompt_token_ids),
            "prompt_token_sha256": sha256_bytes(
                canonical_json_text(list(prompt_token_ids)).encode("utf-8")
            ),
            "prompt_text_sha256": sha256_bytes(prompt_text.encode("utf-8")),
            "prompt_token_tail": list(prompt_token_ids[-32:]),
            "decoded_prompt_tail": prompt_text[-256:],
        }
    off_tokens = prompt_token_rows["off"]
    on_tokens = prompt_token_rows["on"]
    if off_tokens == on_tokens:
        raise BackendError(
            "enable_thinking on/off rendered identical prompt token sequences"
        )
    if prompt_texts["off"] == prompt_texts["on"]:
        raise BackendError(
            "enable_thinking on/off rendered identical decoded prompts"
        )
    if (
        mode_contracts["off"]["decoded_prompt_tail"]
        == mode_contracts["on"]["decoded_prompt_tail"]
    ):
        raise BackendError(
            "enable_thinking on/off do not differ in the rendered prompt tail"
        )
    common_prefix_tokens = 0
    for off_token, on_token in zip(off_tokens, on_tokens):
        if off_token != on_token:
            break
        common_prefix_tokens += 1
    if common_prefix_tokens <= 0:
        raise BackendError(
            "enable_thinking on/off prompts have no shared token prefix"
        )
    off_contract = mode_contracts["off"]
    return {
        "image_content_transport": "path",
        "image_size": [448, 448],
        # Preserve the original summary fields for existing lock readers while
        # making the two independently exercised templates explicit.
        "input_keys": off_contract["input_keys"],
        "visual_tensor_keys": off_contract["visual_tensor_keys"],
        "tensor_contract": off_contract["tensor_contract"],
        "thinking_mode_contracts": mode_contracts,
        "thinking_prompt_delta": {
            "token_sequences_differ": True,
            "decoded_prompt_tails_differ": True,
            "common_prefix_token_count": common_prefix_tokens,
            "off_divergent_suffix_token_count": (
                len(off_tokens) - common_prefix_tokens
            ),
            "on_divergent_suffix_token_count": (
                len(on_tokens) - common_prefix_tokens
            ),
        },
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
    thinking_mode: str = "off"
    reasoning_max_new_tokens: int | None = None
    allowed_completions: tuple[str, ...] | None = None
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
        if self.thinking_mode not in {"off", "on"}:
            raise ValueError("thinking_mode must be exactly 'off' or 'on'")
        if self.thinking_mode == "off":
            if self.reasoning_max_new_tokens is not None:
                raise ValueError(
                    "reasoning_max_new_tokens must be null when thinking_mode is off"
                )
        elif (
            isinstance(self.reasoning_max_new_tokens, bool)
            or not isinstance(self.reasoning_max_new_tokens, int)
            or self.reasoning_max_new_tokens <= 0
        ):
            raise ValueError(
                "thinking_mode on requires a positive reasoning_max_new_tokens"
            )
        if self.allowed_completions is not None and (
            not self.allowed_completions
            or len(set(self.allowed_completions)) != len(self.allowed_completions)
            or any(
                not isinstance(value, str) or not value
                for value in self.allowed_completions
            )
        ):
            raise ValueError("allowed_completions must be unique non-empty text")
        if self.thinking_mode == "on" and self.allowed_completions is None:
            raise ValueError(
                "thinking_mode on requires finite allowed_completions for the "
                "second-stage answer"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "messages": self.messages,
            "max_new_tokens": self.max_new_tokens,
            "thinking_mode": self.thinking_mode,
            "reasoning_max_new_tokens": self.reasoning_max_new_tokens,
            "allowed_completions": (
                list(self.allowed_completions)
                if self.allowed_completions is not None
                else None
            ),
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


def finite_completion_token_ids(
    *,
    processor: Any,
    allowed_completions: Sequence[str],
) -> dict[str, tuple[int, ...]]:
    """Resolve every legal completion to live-tokenizer IDs including EOS.

    This is the single tokenizer/round-trip implementation used both by the
    runtime decoding trie and by ``processor_interface_lock.json``.  The latter
    gives the independent formal gate a frozen, model-specific way to prove
    that score-driving text and the recorded answer token trace are the same
    answer.
    """

    if (
        not isinstance(allowed_completions, Sequence)
        or isinstance(allowed_completions, (str, bytes))
        or not allowed_completions
        or any(not isinstance(item, str) or not item for item in allowed_completions)
        or len(set(allowed_completions)) != len(allowed_completions)
    ):
        raise BackendError(
            "finite-choice completions must be distinct non-empty strings"
        )
    tokenizer = getattr(processor, "tokenizer", processor)
    encode = getattr(tokenizer, "encode", None)
    decode = getattr(tokenizer, "decode", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if (
        not callable(encode)
        or not callable(decode)
        or isinstance(eos_token_id, bool)
        or not isinstance(eos_token_id, int)
        or eos_token_id < 0
    ):
        raise BackendError("processor tokenizer cannot support finite-choice decoding")
    resolved: dict[str, tuple[int, ...]] = {}
    for completion in allowed_completions:
        raw_ids = encode(completion, add_special_tokens=False)
        if (
            not isinstance(raw_ids, Sequence)
            or isinstance(raw_ids, (str, bytes))
            or not raw_ids
            or any(
                isinstance(item, bool) or not isinstance(item, int)
                for item in raw_ids
            )
        ):
            raise BackendError("canonical completion did not tokenize to integer IDs")
        token_ids = tuple(int(item) for item in raw_ids)
        round_trip = decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if round_trip != completion:
            raise BackendError(
                "canonical completion is not tokenizer round-trip exact"
            )
        resolved[completion] = (*token_ids, eos_token_id)
    if len(set(resolved.values())) != len(resolved):
        raise BackendError("different canonical completions tokenize identically")
    return resolved


def finite_completion_constraint(
    *,
    processor: Any,
    allowed_completions: Sequence[str],
    prompt_tokens: int,
    max_new_tokens: int,
) -> tuple[Callable[[int, Any], list[int]], dict[str, Any]]:
    """Build a tokenizer-exact finite-choice decoding trie.

    The same four canonical rule strings are used for the frozen baseline and
    every LoRA seed. This removes JSON-format skill as a source of primary
    rule-accuracy differences.
    """

    completion_ids = finite_completion_token_ids(
        processor=processor,
        allowed_completions=allowed_completions,
    )
    sequences = list(completion_ids.values())
    token_lengths = [len(sequence) for sequence in sequences]
    if max(token_lengths) > max_new_tokens:
        raise BackendError(
            "task completion budget cannot fit the longest legal output plus EOS"
        )

    def allowed_tokens(batch_id: int, input_ids: Any) -> list[int]:
        if batch_id != 0:
            raise BackendError("finite-choice decoding requires formal batch_size=1")
        try:
            suffix = tuple(
                int(item)
                for item in input_ids[prompt_tokens:].detach().cpu().tolist()
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise BackendError("generation prefix is not a tensor-like token row") from exc
        candidates = {
            sequence[len(suffix)]
            for sequence in sequences
            if len(sequence) > len(suffix)
            and sequence[: len(suffix)] == suffix
        }
        if not candidates:
            raise ModelOutputFailure(
                reason="finite_answer_invalid",
                message="generation left the finite completion trie",
                raw_text="",
                prompt_tokens=prompt_tokens,
                completion_tokens=len(suffix),
                backend="huggingface",
                diagnostics={
                    "finite_prefix_token_ids": list(suffix),
                    "finite_prefix_tokens_generated": len(suffix),
                    "allowed_completion_count": len(sequences),
                },
            )
        return sorted(candidates)

    return allowed_tokens, {
        "mode": "finite_choice",
        "choice_count": len(sequences),
        "token_lengths_including_eos": token_lengths,
        "maximum_token_length_including_eos": max(token_lengths),
        "max_new_tokens": max_new_tokens,
    }


def runtime_marker_token_ids(
    *,
    processor: Any,
    marker: str,
) -> tuple[int, ...]:
    """Resolve a control marker through the live tokenizer, never a fixed ID."""

    if not isinstance(marker, str) or not marker:
        raise BackendError("runtime marker must be non-empty text")
    tokenizer = getattr(processor, "tokenizer", processor)
    encode = getattr(tokenizer, "encode", None)
    decode = getattr(tokenizer, "decode", None)
    if not callable(encode) or not callable(decode):
        raise BackendError("processor tokenizer cannot resolve a thinking marker")
    raw_ids = encode(marker, add_special_tokens=False)
    if (
        not isinstance(raw_ids, Sequence)
        or isinstance(raw_ids, (str, bytes))
        or not raw_ids
        or any(isinstance(item, bool) or not isinstance(item, int) for item in raw_ids)
    ):
        raise BackendError("thinking marker did not tokenize to integer IDs")
    token_ids = tuple(int(item) for item in raw_ids)
    round_trip = decode(
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if round_trip != marker:
        raise BackendError("thinking marker is not tokenizer round-trip exact")
    return token_ids


def token_subsequence_end(
    values: Sequence[int],
    needle: Sequence[int],
) -> int | None:
    """Return the exclusive end of the first exact token subsequence."""

    source = tuple(int(item) for item in values)
    target = tuple(int(item) for item in needle)
    if not target:
        raise ValueError("token subsequence must not be empty")
    limit = len(source) - len(target) + 1
    for start in range(max(limit, 0)):
        if source[start : start + len(target)] == target:
            return start + len(target)
    return None


class _StopOnRuntimeTokenSequence:
    """Transformers-compatible batch stopping criterion for one live marker."""

    def __init__(
        self,
        *,
        marker_token_ids: Sequence[int],
        prompt_tokens: int,
        torch_module: Any,
    ) -> None:
        if not marker_token_ids or prompt_tokens < 0:
            raise BackendError("thinking stopping-criterion contract is invalid")
        self.marker_token_ids = tuple(int(item) for item in marker_token_ids)
        self.prompt_tokens = int(prompt_tokens)
        self.torch = torch_module

    def __call__(self, input_ids: Any, scores: Any, **_: Any) -> Any:
        del scores
        shape = getattr(input_ids, "shape", None)
        if shape is None or len(shape) != 2:
            raise BackendError("thinking stopping criterion requires rank-2 input IDs")
        matches: list[bool] = []
        for batch_index in range(int(shape[0])):
            try:
                generated = tuple(
                    int(item)
                    for item in input_ids[
                        batch_index, self.prompt_tokens :
                    ].detach().cpu().tolist()
                )
            except (AttributeError, TypeError, ValueError) as exc:
                raise BackendError(
                    "thinking stopping prefix is not a tensor-like token row"
                ) from exc
            matches.append(
                token_subsequence_end(generated, self.marker_token_ids) is not None
            )
        return self.torch.tensor(
            matches,
            dtype=self.torch.bool,
            device=getattr(input_ids, "device", None),
        )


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
        if (
            request.allowed_completions is not None
            and raw_text not in set(request.allowed_completions)
        ):
            raise BackendError("mock response violates the finite output contract")
        return GenerationResult(
            request_id=request.request_id,
            raw_text=raw_text,
            request_sha256=request.request_sha256,
            completion_sha256=sha256_bytes(raw_text.encode("utf-8")),
            prompt_tokens=None,
            completion_tokens=None,
            backend="mock",
            metadata={
                "formal_model": False,
                "test_only": True,
                "thinking_mode": request.thinking_mode,
            },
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
    finite_completion_sets: Mapping[str, Sequence[str]] | None = None,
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
    completion_sets = (
        {
            "rule_inference": CANONICAL_RULE_COMPLETIONS,
            "perception": PERCEPTION_COMPLETIONS,
            "temporal": TEMPORAL_COMPLETIONS,
        }
        if finite_completion_sets is None
        else dict(finite_completion_sets)
    )
    if (
        not completion_sets
        or any(not isinstance(task, str) or not task for task in completion_sets)
    ):
        raise BackendError("finite completion lock tasks must be non-empty names")
    finite_tasks: dict[str, dict[str, Any]] = {}
    for task in sorted(completion_sets):
        resolved = finite_completion_token_ids(
            processor=processor,
            allowed_completions=completion_sets[task],
        )
        token_payload = {
            completion: list(token_ids)
            for completion, token_ids in resolved.items()
        }
        finite_tasks[task] = {
            "choice_count": len(token_payload),
            "completion_to_token_ids_including_eos": token_payload,
            "completion_token_ids_sha256": sha256_bytes(
                canonical_json_text(token_payload).encode("utf-8")
            ),
        }
    interface = {
        "processor_class": f"{type(processor).__module__}.{type(processor).__qualname__}",
        "chat_template_sha256": sha256_bytes(
            canonical_json_text(chat_template).encode("utf-8")
        ),
        "image_processor": image_config,
        "tokenizer": tokenizer_contract,
        "application": {
            "thinking_modes": {
                "off": {
                    "enable_thinking": False,
                    "generation_route": "finite_choice",
                },
                "on": {
                    "enable_thinking": True,
                    "generation_route": "free_reasoning_then_finite_choice",
                    "closing_marker": "</think>",
                    "closing_marker_resolution": "live_tokenizer_round_trip",
                    "answer_separator": "\n\n",
                    "answer_separator_resolution": "live_tokenizer_round_trip",
                },
            },
            "truncation": False,
            "overflow_policy": "fail",
            "padding": "longest",
            "packing": False,
            "formal_batch_size": 1,
        },
        "finite_completions": {
            "includes_eos": True,
            "tokenizer_source": "live_processor_tokenizer",
            "tasks": finite_tasks,
        },
        "visual_probe": dict(visual_probe),
    }
    return {
        "schema_version": 2,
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
    finite_completion_sets: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    lock = build_processor_interface_lock(
        processor=processor,
        protocol=protocol,
        visual_probe=visual_probe,
        finite_completion_sets=finite_completion_sets,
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
    finite_completion_sets: Mapping[str, Sequence[str]] | None = None,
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
        finite_completion_sets=finite_completion_sets,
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

    def _prepare_inputs(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        thinking_mode: str = "off",
    ) -> Any:
        if thinking_mode not in {"off", "on"}:
            raise BackendError("backend thinking_mode must be exactly 'off' or 'on'")
        processor = self.loaded.processor
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
            "enable_thinking": thinking_mode == "on",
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

    def _thinking_inputs(
        self,
        *,
        inputs: Mapping[str, Any],
        reasoning_ids: Any,
        torch: Any,
    ) -> dict[str, Any]:
        """Append a closed thinking block while preserving multimodal tensors."""

        prompt_ids = inputs["input_ids"]
        if (
            getattr(prompt_ids, "ndim", None) != 2
            or getattr(reasoning_ids, "ndim", None) != 2
            or int(prompt_ids.shape[0]) != 1
            or int(reasoning_ids.shape[0]) != 1
        ):
            raise BackendError("thinking continuation requires one rank-2 token row")
        result = dict(inputs)
        result["input_ids"] = torch.cat((prompt_ids, reasoning_ids), dim=-1)
        attention = inputs.get("attention_mask")
        if attention is not None:
            if (
                getattr(attention, "ndim", None) != 2
                or tuple(int(item) for item in attention.shape)
                != tuple(int(item) for item in prompt_ids.shape)
            ):
                raise BackendError(
                    "thinking continuation attention mask differs from input IDs"
                )
            extension = torch.ones(
                (1, int(reasoning_ids.shape[-1])),
                dtype=attention.dtype,
                device=attention.device,
            )
            result["attention_mask"] = torch.cat((attention, extension), dim=-1)
        mm_token_types = inputs.get("mm_token_type_ids")
        if mm_token_types is not None:
            if (
                getattr(mm_token_types, "ndim", None) != 2
                or tuple(int(item) for item in mm_token_types.shape)
                != tuple(int(item) for item in prompt_ids.shape)
            ):
                raise BackendError(
                    "thinking continuation mm_token_type_ids differs from input IDs"
                )
            text_extension = torch.zeros(
                (1, int(reasoning_ids.shape[-1])),
                dtype=mm_token_types.dtype,
                device=mm_token_types.device,
            )
            result["mm_token_type_ids"] = torch.cat(
                (mm_token_types, text_extension),
                dim=-1,
            )
        for key, value in inputs.items():
            if key in {"input_ids", "attention_mask", "mm_token_type_ids"}:
                continue
            shape = getattr(value, "shape", None)
            if (
                shape is not None
                and len(shape) == 2
                and int(shape[0]) == 1
                and int(shape[-1]) == int(prompt_ids.shape[-1])
            ):
                raise BackendError(
                    "cannot safely extend an unexpected prompt-aligned tensor "
                    f"for thinking continuation: {key}"
                )
        return result

    def _decode_reasoning(self, reasoning_ids: Any) -> tuple[str, tuple[int, ...]]:
        tokenizer = getattr(
            self.loaded.processor,
            "tokenizer",
            self.loaded.processor,
        )
        decode = getattr(tokenizer, "decode", None)
        if not callable(decode):
            raise BackendError("processor tokenizer cannot decode thinking tokens")
        try:
            token_ids = tuple(
                int(item) for item in reasoning_ids[0].detach().cpu().tolist()
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise BackendError("reasoning output is not a tensor-like token row") from exc
        text = decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(text, str):
            raise BackendError("processor tokenizer returned non-text reasoning")
        return text, token_ids

    def _generate_finite_answer(
        self,
        *,
        inputs: Mapping[str, Any],
        request: GenerationRequest,
    ) -> tuple[Any, str, dict[str, Any]]:
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        constraint, output_contract = finite_completion_constraint(
            processor=self.loaded.processor,
            allowed_completions=request.allowed_completions or (),
            prompt_tokens=prompt_tokens,
            max_new_tokens=request.max_new_tokens,
        )
        try:
            output_ids = self.loaded.model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                do_sample=False,
                num_beams=1,
                prefix_allowed_tokens_fn=constraint,
            )
        except ModelOutputFailure as exc:
            raise exc.with_diagnostics(
                thinking_mode=request.thinking_mode,
            ) from exc
        completion_ids = output_ids[:, prompt_tokens:]
        decoded = self.loaded.processor.batch_decode(
            completion_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if len(decoded) != 1:
            raise BackendError("formal batch_size=1 produced multiple completions")
        raw_text = decoded[0]
        if raw_text not in set(request.allowed_completions or ()):
            try:
                completion_tokens = int(completion_ids.shape[-1])
            except (AttributeError, TypeError, ValueError) as exc:
                raise BackendError(
                    "finite answer does not expose a valid token count"
                ) from exc
            raise ModelOutputFailure(
                reason="finite_answer_invalid",
                message="finite-choice decoding returned a non-canonical output",
                raw_text=raw_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                backend="huggingface",
                diagnostics={
                    "thinking_mode": request.thinking_mode,
                    "allowed_completion_count": len(
                        request.allowed_completions or ()
                    ),
                },
            )
        return completion_ids, raw_text, output_contract

    def _with_failed_request_runtime(
        self,
        failure: ModelOutputFailure,
        *,
        started: float,
        torch: Any,
        thinking_mode: str,
        prompt_tokens: int,
    ) -> ModelOutputFailure:
        """Attach the same runtime telemetry emitted by a successful request."""

        torch.cuda.synchronize(self.loaded.device)
        runtime = {
            "device": self.loaded.device,
            "latency_seconds": time.perf_counter() - started,
            "peak_memory_allocated_bytes": int(
                torch.cuda.max_memory_allocated(self.loaded.device)
            ),
            "thinking_mode": thinking_mode,
        }
        return ModelOutputFailure(
            reason=failure.reason,
            message=str(failure),
            raw_text=failure.raw_text,
            # For thinking-on finite-answer failures, the inner finite decoder
            # sees the continued prefix.  Prediction telemetry must still use
            # the original request prompt count, as successful requests do.
            prompt_tokens=prompt_tokens,
            completion_tokens=failure.completion_tokens,
            backend=failure.backend,
            diagnostics={
                **failure.diagnostics,
                "request_runtime": runtime,
            },
        )

    def generate(self, request: GenerationRequest) -> GenerationResult:
        torch = importlib.import_module("torch")
        if self.require_frozen:
            assert_fully_frozen(self.loaded.model)
        inputs = self._prepare_inputs(
            request.messages,
            thinking_mode=request.thinking_mode,
        )
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        torch.cuda.reset_peak_memory_stats(self.loaded.device)
        torch.cuda.synchronize(self.loaded.device)
        started = time.perf_counter()
        reasoning_metadata: dict[str, Any] | None = None
        with torch.inference_mode():
            if request.thinking_mode == "on":
                if (
                    request.reasoning_max_new_tokens is None
                    or request.allowed_completions is None
                ):
                    raise BackendError("thinking request lost its two-stage contract")
                closing_marker = "</think>"
                closing_ids = runtime_marker_token_ids(
                    processor=self.loaded.processor,
                    marker=closing_marker,
                )
                answer_separator = "\n\n"
                answer_separator_ids = runtime_marker_token_ids(
                    processor=self.loaded.processor,
                    marker=answer_separator,
                )
                transformers = importlib.import_module("transformers")
                stopping_list_type = getattr(
                    transformers,
                    "StoppingCriteriaList",
                    None,
                )
                if stopping_list_type is None:
                    raise BackendError(
                        "installed Transformers has no StoppingCriteriaList"
                    )
                stopper = _StopOnRuntimeTokenSequence(
                    marker_token_ids=closing_ids,
                    prompt_tokens=prompt_tokens,
                    torch_module=torch,
                )
                reasoning_output = self.loaded.model.generate(
                    **inputs,
                    max_new_tokens=request.reasoning_max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    stopping_criteria=stopping_list_type([stopper]),
                )
                reasoning_ids = reasoning_output[:, prompt_tokens:]
                reasoning_text, reasoning_token_ids = self._decode_reasoning(
                    reasoning_ids
                )
                closing_end = token_subsequence_end(
                    reasoning_token_ids,
                    closing_ids,
                )
                if closing_end is None:
                    budget_exhausted = (
                        len(reasoning_token_ids)
                        >= request.reasoning_max_new_tokens
                    )
                    reason = (
                        "reasoning_budget_exhausted"
                        if budget_exhausted
                        else "reasoning_not_closed"
                    )
                    failure = ModelOutputFailure(
                        reason=reason,
                        message=(
                            "thinking generation exhausted its budget without a "
                            "token-exact </think> closure"
                            if budget_exhausted
                            else "thinking generation ended without a token-exact "
                            "</think> closure"
                        ),
                        raw_text="",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=0,
                        backend="huggingface",
                        diagnostics={
                            "thinking_mode": "on",
                            "reasoning_closed": False,
                            "budget_exhausted": budget_exhausted,
                            "reasoning_max_new_tokens": (
                                request.reasoning_max_new_tokens
                            ),
                            "reasoning_tokens_generated": len(
                                reasoning_token_ids
                            ),
                            "reasoning_text": reasoning_text,
                            "reasoning_token_ids": list(reasoning_token_ids),
                            "reasoning_token_ids_sha256": sha256_bytes(
                                canonical_json_text(
                                    list(reasoning_token_ids)
                                ).encode("utf-8")
                            ),
                            "reasoning_sha256": sha256_bytes(
                                reasoning_text.encode("utf-8")
                            ),
                        },
                    )
                    raise self._with_failed_request_runtime(
                        failure,
                        started=started,
                        torch=torch,
                        thinking_mode="on",
                        prompt_tokens=prompt_tokens,
                    )
                if closing_end != len(reasoning_token_ids):
                    raise BackendError(
                        "thinking generation continued after the first </think> "
                        "closure"
                    )
                separator_tensor = torch.tensor(
                    [list(answer_separator_ids)],
                    dtype=reasoning_ids.dtype,
                    device=reasoning_ids.device,
                )
                reasoning_and_separator_ids = torch.cat(
                    (reasoning_ids, separator_tensor),
                    dim=-1,
                )
                continued_inputs = self._thinking_inputs(
                    inputs=inputs,
                    reasoning_ids=reasoning_and_separator_ids,
                    torch=torch,
                )
                try:
                    completion_ids, raw_text, answer_contract = (
                        self._generate_finite_answer(
                            inputs=continued_inputs,
                            request=request,
                        )
                    )
                except ModelOutputFailure as exc:
                    failure = exc.with_diagnostics(
                        thinking_mode="on",
                        reasoning_closed=True,
                        budget_exhausted=False,
                        reasoning_max_new_tokens=(
                            request.reasoning_max_new_tokens
                        ),
                        reasoning_tokens_generated=len(reasoning_token_ids),
                        reasoning_text=reasoning_text,
                        reasoning_token_ids=list(reasoning_token_ids),
                        reasoning_token_ids_sha256=sha256_bytes(
                            canonical_json_text(
                                list(reasoning_token_ids)
                            ).encode("utf-8")
                        ),
                        reasoning_sha256=sha256_bytes(
                            reasoning_text.encode("utf-8")
                        ),
                    )
                    raise self._with_failed_request_runtime(
                        failure,
                        started=started,
                        torch=torch,
                        thinking_mode="on",
                        prompt_tokens=prompt_tokens,
                    ) from exc
                try:
                    answer_token_ids = tuple(
                        int(item)
                        for item in completion_ids[0].detach().cpu().tolist()
                    )
                except (AttributeError, TypeError, ValueError) as exc:
                    raise BackendError(
                        "finite answer is not a tensor-like token row"
                    ) from exc
                full_generation_payload = {
                    "reasoning_token_ids": list(reasoning_token_ids),
                    "answer_token_ids": list(answer_token_ids),
                }
                full_continuation_payload = {
                    "reasoning_token_ids": list(reasoning_token_ids),
                    "answer_separator_token_ids": list(answer_separator_ids),
                    "answer_token_ids": list(answer_token_ids),
                }
                reasoning_metadata = {
                    "closing_marker": closing_marker,
                    "closing_marker_token_count": len(closing_ids),
                    "reasoning_tokens_including_closure": len(
                        reasoning_token_ids
                    ),
                    "reasoning_content_tokens": (
                        len(reasoning_token_ids) - len(closing_ids)
                    ),
                    "reasoning_text": reasoning_text,
                    "reasoning_token_ids": list(reasoning_token_ids),
                    "answer_token_ids": list(answer_token_ids),
                    "reasoning_sha256": sha256_bytes(
                        reasoning_text.encode("utf-8")
                    ),
                    "reasoning_hash_basis": (
                        "live-tokenizer decode with special tokens preserved"
                    ),
                    "answer_separator": answer_separator,
                    "answer_separator_token_ids": list(answer_separator_ids),
                    "answer_separator_token_count": len(answer_separator_ids),
                    "answer_separator_token_sha256": sha256_bytes(
                        canonical_json_text(list(answer_separator_ids)).encode(
                            "utf-8"
                        )
                    ),
                    "answer_separator_hash_basis": (
                        "canonical JSON of live-tokenizer token IDs"
                    ),
                    "full_generation_tokens": (
                        len(reasoning_token_ids) + len(answer_token_ids)
                    ),
                    "full_generation_sha256": sha256_bytes(
                        canonical_json_text(full_generation_payload).encode(
                            "utf-8"
                        )
                    ),
                    "full_generation_hash_basis": (
                        "canonical JSON of reasoning_token_ids and answer_token_ids"
                    ),
                    "full_continuation_tokens": (
                        len(reasoning_token_ids)
                        + len(answer_separator_ids)
                        + len(answer_token_ids)
                    ),
                    "full_continuation_sha256": sha256_bytes(
                        canonical_json_text(full_continuation_payload).encode(
                            "utf-8"
                        )
                    ),
                    "full_continuation_hash_basis": (
                        "canonical JSON of reasoning, separator, and answer token IDs"
                    ),
                }
                output_contract = {
                    **answer_contract,
                    "mode": "thinking_then_finite_choice",
                    "thinking_mode": "on",
                    "reasoning_closed": True,
                    "reasoning_max_new_tokens": (
                        request.reasoning_max_new_tokens
                    ),
                    **reasoning_metadata,
                }
            elif request.allowed_completions is not None:
                try:
                    completion_ids, raw_text, output_contract = (
                        self._generate_finite_answer(
                            inputs=inputs,
                            request=request,
                        )
                    )
                except ModelOutputFailure as exc:
                    raise self._with_failed_request_runtime(
                        exc,
                        started=started,
                        torch=torch,
                        thinking_mode="off",
                        prompt_tokens=prompt_tokens,
                    ) from exc
                output_contract = {
                    **output_contract,
                    "thinking_mode": "off",
                }
            else:
                output_ids = self.loaded.model.generate(
                    **inputs,
                    max_new_tokens=request.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                )
                completion_ids = output_ids[:, prompt_tokens:]
                decoded = self.loaded.processor.batch_decode(
                    completion_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                if len(decoded) != 1:
                    raise BackendError(
                        "formal batch_size=1 produced multiple completions"
                    )
                raw_text = decoded[0]
                output_contract = {
                    "mode": "free_text",
                    "thinking_mode": "off",
                }
        try:
            returned_answer_token_ids = [
                int(item)
                for item in completion_ids[0].detach().cpu().tolist()
            ]
        except (AttributeError, TypeError, ValueError) as exc:
            raise BackendError(
                "answer completion is not a tensor-like token row"
            ) from exc
        output_contract = {
            **output_contract,
            "answer_token_ids": returned_answer_token_ids,
        }
        torch.cuda.synchronize(self.loaded.device)
        latency_seconds = time.perf_counter() - started
        metadata = dict(self.environment_report)
        metadata["request_runtime"] = {
            "device": self.loaded.device,
            "latency_seconds": latency_seconds,
            "peak_memory_allocated_bytes": int(
                torch.cuda.max_memory_allocated(self.loaded.device)
            ),
            "thinking_mode": request.thinking_mode,
        }
        metadata["output_contract"] = output_contract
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
