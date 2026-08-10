"""Frozen V-JEPA feature contract and environment-adaptable cache writer."""

from __future__ import annotations

import importlib
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from .common import ContractError, read_json, sha256_file, sha256_json, write_json
from .config import load_config
from .data import read_jsonl, verify_data_receipt

FEATURE_SHAPE = (49, 768)
FEATURE_CONTRACT_NAME = "FEATURE_CONTRACT.json"
FEATURE_INDEX_NAME = "FEATURE_INDEX.json"


class FrozenFrameEncoder(Protocol):
    """Minimal server adapter; framework/device choices stay outside science."""

    metadata: Mapping[str, Any]

    def encode(self, image_paths: Sequence[Path]) -> Any:
        """Return a finite array shaped ``[B,49,768]``."""


EncoderFactory = Callable[..., FrozenFrameEncoder]


def feature_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the complete, J6-compatible single-frame feature identity.

    Model/checkpoint identity alone is insufficient: a different resize,
    normalization, token extraction, or pooling path creates a different
    scientific input even when its final tensor happens to be ``[49,768]``.
    """

    encoder = config["encoder"]
    return {
        "schema_version": 1,
        "model_id": encoder["model_id"],
        "architecture": encoder["architecture"],
        "source_commit": encoder["source_commit"],
        "checkpoint_sha256": encoder["checkpoint_sha256"],
        "checkpoint_key": encoder["checkpoint_key"],
        "model_input_size": encoder["model_input_size"],
        "native_patch_grid": encoder["native_patch_grid"],
        "pool_grid": encoder["pool_grid"],
        "source_image": {
            "format": "PNG",
            "mode": "RGB",
            "size": [896, 896],
        },
        "preprocessing": {
            "implementation": "torchvision.transforms.Compose",
            "resize": {
                "size": 384,
                "semantics": "shorter_edge",
                "interpolation": "bilinear",
                "antialias": True,
            },
            "center_crop": [384, 384],
            "to_tensor": {
                "layout": "CHW_RGB",
                "input_range": [0, 255],
                "output_range": [0.0, 1.0],
                "dtype": "float32",
            },
            "normalize": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        },
        "encoder_call": {
            "mode": "single_observed_frame",
            "input_shape": ["B", 3, 1, 384, 384],
            "native_output_shape": ["B", 576, 768],
        },
        "pooling": {
            "implementation": "torch.nn.functional.adaptive_avg_pool2d",
            "input_dtype_and_device": "float32_cpu",
            "input_layout": "B_C_24_24",
            "output_grid": [7, 7],
            "flatten_order": "row_major_spatial_then_channel",
            "output_shape": ["B", 49, 768],
        },
        "output_shape": list(FEATURE_SHAPE),
        "cache_dtype": "float16",
        "cache_cast": "numpy_astype_float16_after_float32_cpu_pooling",
        "compatibility_reference": "switchdoor_j6_direct_observed_latent_sft_v1",
        "frozen": True,
    }


def validate_feature(path: str | Path) -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - execution dependency
        raise RuntimeError("latent validation requires numpy") from exc
    source = Path(path)
    try:
        value = np.load(source, allow_pickle=False)
    except Exception as exc:
        raise ContractError(f"could not load latent: {source}") from exc
    if value.shape != FEATURE_SHAPE or value.dtype != np.dtype(np.float16):
        raise ContractError(
            f"latent must be float16 {FEATURE_SHAPE}, got {value.dtype} {value.shape}"
        )
    if not np.isfinite(value).all():
        raise ContractError("latent contains non-finite values")
    return value


def resolve_encoder_factory(path: str) -> EncoderFactory:
    """Resolve a runtime-owned ``module:factory`` without pinning server paths."""

    if not isinstance(path, str) or path.count(":") != 1:
        raise ContractError("encoder factory must be written as module:callable")
    module_name, attribute = path.split(":", 1)
    if not module_name or not attribute:
        raise ContractError("encoder factory module and callable must be non-empty")
    try:
        factory = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise ContractError(f"could not resolve encoder factory: {path}") from exc
    if not callable(factory):
        raise ContractError("resolved encoder factory is not callable")
    return factory


def _make_encoder(
    factory: EncoderFactory | str,
    *,
    config: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> FrozenFrameEncoder:
    resolved = resolve_encoder_factory(factory) if isinstance(factory, str) else factory
    if not callable(resolved):
        raise ContractError("encoder_factory must be callable")
    encoder = resolved(config=dict(config["encoder"]), runtime=dict(runtime))
    metadata = getattr(encoder, "metadata", None)
    if not isinstance(metadata, Mapping):
        raise ContractError("encoder adapter must expose a metadata mapping")
    expected = feature_contract(config)
    for key in (
        "model_id",
        "source_commit",
        "checkpoint_sha256",
        "checkpoint_key",
    ):
        if metadata.get(key) != expected[key]:
            raise ContractError(f"encoder adapter metadata differs for {key}")
    if metadata.get("frozen") is not True:
        raise ContractError("encoder adapter must attest frozen=true")
    declared_contract = metadata.get("feature_contract")
    if not isinstance(declared_contract, Mapping) or dict(declared_contract) != expected:
        raise ContractError(
            "encoder adapter must declare the exact registered preprocessing, "
            "single-frame extraction, and pooling feature_contract"
        )
    if metadata.get("feature_contract_sha256") != sha256_json(expected):
        raise ContractError("encoder adapter feature-contract digest differs")
    parameters = getattr(encoder, "parameters", None)
    if callable(parameters):
        try:
            if any(bool(parameter.requires_grad) for parameter in parameters()):
                raise ContractError("encoder adapter exposes trainable parameters")
        except TypeError as exc:
            raise ContractError("encoder parameters() contract is invalid") from exc
    if not callable(getattr(encoder, "encode", None)):
        raise ContractError("encoder adapter must implement encode(image_paths)")
    return encoder


def _atomic_save(path: Path, value: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.stem}.",
            suffix=".npy",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            np.save(handle, value, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None and Path(temporary_name).exists():
            Path(temporary_name).unlink()


def _load_index(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    value = read_json(path)
    if (
        value.get("schema_version") != 1
        or value.get("feature_shape") != list(FEATURE_SHAPE)
        or value.get("dtype") != "float16"
        or not isinstance(value.get("frame_feature_sha256"), Mapping)
    ):
        raise ContractError("feature index schema differs")
    return {
        str(frame_id): str(digest)
        for frame_id, digest in value["frame_feature_sha256"].items()
    }


def extract_features(
    data_dir: str | Path,
    cache_dir: str | Path,
    *,
    encoder_factory: EncoderFactory | str,
    runtime: Mapping[str, Any] | None = None,
    batch_size: int = 16,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode every declared frame once and bind it to the frozen contract.

    The factory owns CUDA, model loading, preprocessing implementation, and
    batching internals.  This function owns the scientific identity, complete
    frame coverage, shape/dtype/finiteness checks, and cache-to-frame join.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    cfg = load_config() if config is None else dict(config)
    data_root = Path(data_dir)
    verify_data_receipt(data_root, cfg)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    expected_contract = feature_contract(cfg)
    contract_path = cache / FEATURE_CONTRACT_NAME
    if contract_path.exists():
        if read_json(contract_path) != expected_contract:
            raise ContractError("latent cache belongs to a different feature contract")
    else:
        if any(cache.glob("*.npy")):
            raise ContractError("unbound latent cache already contains feature files")
        write_json(contract_path, expected_contract)

    frame_rows = read_jsonl(data_root / "encoder_only" / "frames.jsonl")
    frames: dict[str, Path] = {}
    for row in frame_rows:
        frame_id = str(row.get("frame_id"))
        path = data_root / str(row.get("image_path"))
        if frame_id in frames or not path.is_file() or sha256_file(path) != frame_id:
            raise ContractError("encoder frame identity is duplicate, missing, or corrupt")
        frames[frame_id] = path

    index_path = cache / FEATURE_INDEX_NAME
    indexed = _load_index(index_path)
    if set(indexed) - set(frames):
        raise ContractError("feature index contains frames outside this dataset")
    missing: list[str] = []
    for frame_id in sorted(frames):
        feature_path = cache / f"{frame_id}.npy"
        if feature_path.exists() and frame_id in indexed:
            validate_feature(feature_path)
            digest = sha256_file(feature_path)
            if indexed[frame_id] != digest:
                raise ContractError("cached latent changed after indexing")
        else:
            # A correctly shaped file is not evidence of encoder provenance.
            # Only an atomically indexed feature may be reused; an interrupted
            # or injected unindexed file is recomputed by the registered adapter.
            missing.append(frame_id)

    if missing:
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - execution dependency
            raise RuntimeError("feature extraction requires numpy") from exc
        encoder = _make_encoder(
            encoder_factory,
            config=cfg,
            runtime={} if runtime is None else runtime,
        )
        for start in range(0, len(missing), batch_size):
            frame_ids = missing[start : start + batch_size]
            paths = [frames[frame_id] for frame_id in frame_ids]
            try:
                values = np.asarray(encoder.encode(paths))
            except Exception as exc:
                raise ContractError("encoder adapter failed on a registered batch") from exc
            if values.shape != (len(paths), *FEATURE_SHAPE):
                raise ContractError(
                    "encoder adapter must return [B,49,768], got "
                    f"{values.shape}"
                )
            if not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all():
                raise ContractError("encoder output must be finite floating point")
            cached = values.astype(np.float16, copy=False)
            if not np.isfinite(cached).all():
                raise ContractError("float16 cache conversion produced non-finite values")
            for frame_id, value in zip(frame_ids, cached, strict=True):
                feature_path = cache / f"{frame_id}.npy"
                _atomic_save(feature_path, value)
                validate_feature(feature_path)
                indexed[frame_id] = sha256_file(feature_path)
            write_json(
                index_path,
                {
                    "schema_version": 1,
                    "feature_shape": list(FEATURE_SHAPE),
                    "dtype": "float16",
                    "frame_feature_sha256": dict(sorted(indexed.items())),
                },
            )

    write_json(
        index_path,
        {
            "schema_version": 1,
            "feature_shape": list(FEATURE_SHAPE),
            "dtype": "float16",
            "frame_feature_sha256": dict(sorted(indexed.items())),
        },
    )
    return verify_features(data_root, cache, cfg)


extract_latents = extract_features


def verify_features(
    data_dir: str | Path,
    cache_dir: str | Path,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = load_config() if config is None else dict(config)
    data_root = Path(data_dir)
    verify_data_receipt(data_root, cfg)
    cache = Path(cache_dir)
    if read_json(cache / FEATURE_CONTRACT_NAME) != feature_contract(cfg):
        raise ContractError("feature contract differs")
    frames = {
        str(row["frame_id"])
        for row in read_jsonl(data_root / "encoder_only" / "frames.jsonl")
    }
    indexed = _load_index(cache / FEATURE_INDEX_NAME)
    if set(indexed) != frames:
        raise ContractError("feature index does not cover every and only declared frame")
    expected_paths = {cache / f"{frame_id}.npy" for frame_id in frames}
    actual_paths = {path for path in cache.rglob("*.npy") if path.is_file()}
    if actual_paths != expected_paths:
        raise ContractError("latent cache contains missing or unindexed .npy files")
    for frame_id, digest in indexed.items():
        path = cache / f"{frame_id}.npy"
        validate_feature(path)
        if sha256_file(path) != digest:
            raise ContractError("feature file hash differs from index")
    return {
        "frames": len(frames),
        "feature_shape": list(FEATURE_SHAPE),
        "dtype": "float16",
        "complete_coverage": True,
        "feature_contract_sha256": sha256_json(feature_contract(cfg)),
        "feature_index_sha256": sha256_file(cache / FEATURE_INDEX_NAME),
    }


def load_feature_registry(
    data_dir: str | Path,
    latent_dir: str | Path,
    config: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    verify_features(data_dir, latent_dir, config)
    return _load_index(Path(latent_dir) / FEATURE_INDEX_NAME)


def input_artifact_identity(
    data_dir: str | Path,
    latent_dir: str | Path,
    config: Mapping[str, Any] | None = None,
) -> str:
    cfg = load_config() if config is None else dict(config)
    data_root = Path(data_dir)
    cache = Path(latent_dir)
    verify_data_receipt(data_root, cfg)
    verify_features(data_root, cache, cfg)
    return sha256_json(
        {
            "protocol_id": str(cfg["protocol_id"]),
            "data_receipt_sha256": sha256_file(data_root / "data_receipt.json"),
            "feature_contract_sha256": sha256_file(
                cache / FEATURE_CONTRACT_NAME
            ),
            "feature_index_sha256": sha256_file(cache / FEATURE_INDEX_NAME),
        }
    )
