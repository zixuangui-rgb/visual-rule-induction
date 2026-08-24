"""Reference content-bound latent cache over the environment-adaptable encoder API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import PROTOCOL_ID
from .config import (
    ContractError,
    config_sha256,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .latents import LATENT_SHAPE, load_encoder_adapter, validate_latent_batch


def validate_encoder_identity(identity: dict[str, Any], config: dict[str, Any]) -> None:
    expected = config["encoder"]
    required = {
        "model_id": expected["model_id"],
        "revision": expected["revision"],
        "checkpoint_sha256": expected["checkpoint_sha256"],
        "input_size": expected["input_size"],
        "native_shape": expected["native_shape"],
        "pooled_shape": expected["pooled_shape"],
        "preprocess": expected["preprocess"],
        "pooling": expected["pooling"],
        "frozen": True,
    }
    if any(identity.get(key) != value for key, value in required.items()):
        raise ContractError("runtime encoder identity differs from the scientific contract")


def verify_encoder_checkpoint(
    runtime_encoder: dict[str, Any], config: dict[str, Any]
) -> dict[str, str]:
    """Bind an adaptable encoder loader to the registered local checkpoint bytes."""

    raw_path = runtime_encoder.get("checkpoint")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ContractError("runtime encoder lacks a checkpoint path")
    path = Path(raw_path)
    expected = str(config["encoder"]["checkpoint_sha256"])
    if not path.is_file() or sha256_file(path) != expected:
        raise ContractError("runtime encoder checkpoint bytes differ from the scientific contract")
    return {"path": str(path.resolve()), "sha256": expected}


def cache_latents(
    data_dir: str | Path,
    output_dir: str | Path,
    runtime_path: str | Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Encode every stored frame exactly once and bind latent bytes to PNG bytes."""

    config = load_config(config_path)
    runtime = read_json(runtime_path)
    if not isinstance(runtime, dict) or not isinstance(runtime.get("encoder"), dict):
        raise ContractError("runtime config lacks encoder settings")
    encoder_runtime = dict(runtime["encoder"])
    reference = encoder_runtime.pop("factory", None)
    batch_size = encoder_runtime.pop("batch_size", None)
    if not isinstance(reference, str) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ContractError("runtime encoder requires factory and positive batch_size")
    checkpoint_receipt = verify_encoder_checkpoint(encoder_runtime, config)
    adapter = load_encoder_adapter(reference, factory_kwargs=encoder_runtime)
    identity = dict(adapter.identity)
    validate_encoder_identity(identity, config)

    data_root = Path(data_dir)
    frames: dict[str, dict[str, Any]] = {}
    source_manifests: list[dict[str, str]] = []
    for path in sorted((data_root / "frames").glob("*.jsonl")):
        source_manifests.append({"path": str(path.resolve()), "sha256": sha256_file(path)})
        for row in read_jsonl(path):
            frame_id = str(row.get("frame_id", ""))
            if not frame_id or frame_id in frames:
                if frame_id in frames and frames[frame_id]["png_sha256"] == row.get("png_sha256"):
                    continue
                raise ContractError("frame manifests have a missing/colliding frame ID")
            image = data_root / str(row["image_path"])
            if not image.is_file() or sha256_file(image) != row.get("png_sha256"):
                raise ContractError("frame manifest does not bind the current PNG bytes")
            frames[frame_id] = dict(row)
    if not frames:
        raise ContractError("no materialized frames were found")

    output = Path(output_dir)
    latent_dir = output / "latents"
    latent_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.jsonl"
    receipt_path = output / "receipt.json"
    new_rows: dict[str, dict[str, Any]] = {}
    if manifest_path.exists() != receipt_path.exists():
        raise ContractError("existing latent manifest and receipt must appear together")
    if manifest_path.exists():
        prior_receipt = read_json(receipt_path)
        if not isinstance(prior_receipt, dict):
            raise ContractError("existing latent cache receipt is malformed")
        if (
            prior_receipt.get("protocol_id") != PROTOCOL_ID
            or prior_receipt.get("config_sha256") != config_sha256(config_path)
            or prior_receipt.get("encoder_identity") != identity
            or prior_receipt.get("manifest_sha256") != sha256_file(manifest_path)
        ):
            raise ContractError("existing latent cache identity differs")
        prior_sources = prior_receipt.get("source_frame_manifests")
        current_sources = {row["path"]: row["sha256"] for row in source_manifests}
        if not isinstance(prior_sources, list):
            raise ContractError("existing latent cache lacks source-manifest receipts")
        for row in prior_sources:
            if not isinstance(row, dict) or current_sources.get(
                str(row.get("path", ""))
            ) != row.get("sha256"):
                raise ContractError("an existing source frame manifest changed or disappeared")
        existing_rows = read_jsonl(manifest_path)
        new_rows = {str(row["frame_id"]): row for row in existing_rows}
        if len(new_rows) != len(existing_rows):
            raise ContractError("existing latent manifest has duplicate frame IDs")
        if int(prior_receipt.get("frames", -1)) != len(new_rows):
            raise ContractError("existing latent receipt denominator differs")
        for frame_id, row in new_rows.items():
            if set(row) != {
                "frame_id",
                "split",
                "source_png_sha256",
                "latent_path",
                "latent_sha256",
                "shape",
                "dtype",
            }:
                raise ContractError("existing latent manifest row schema differs")
            path = output / str(row["latent_path"])
            if not path.is_file() or sha256_file(path) != row["latent_sha256"]:
                raise ContractError("existing latent cache bytes differ")
            if frame_id not in frames or row["source_png_sha256"] != frames[frame_id]["png_sha256"]:
                raise ContractError("existing latent entry is bound to different PNG bytes")
            array = np.load(path, allow_pickle=False)
            if (
                row["shape"] != list(LATENT_SHAPE)
                or row["dtype"] != "float32"
                or array.shape != LATENT_SHAPE
                or array.dtype != np.float32
                or not np.isfinite(array).all()
            ):
                raise ContractError("existing latent entry shape, dtype or values differ")
    ordered = sorted(set(frames) - set(new_rows))
    for start in range(0, len(ordered), batch_size):
        batch_ids = ordered[start : start + batch_size]
        image_paths = tuple(
            str(data_root / frames[frame_id]["image_path"]) for frame_id in batch_ids
        )
        raw = adapter.get_many(image_paths)
        validated = validate_latent_batch(raw, expected_batch=len(batch_ids))
        if hasattr(validated, "detach"):
            array = validated.detach().float().cpu().numpy()
        else:
            array = np.asarray(validated, dtype=np.float32)
        if array.shape != (len(batch_ids), *LATENT_SHAPE) or not np.isfinite(array).all():
            raise ContractError("encoder output changed shape or contains non-finite values")
        for frame_id, latent in zip(batch_ids, array, strict=True):
            path = latent_dir / f"{frame_id}.npy"
            if path.exists():
                observed = np.load(path, allow_pickle=False)
                if observed.shape != LATENT_SHAPE or not np.array_equal(observed, latent):
                    raise ContractError("refusing to overwrite a changed latent cache entry")
            else:
                with path.open("wb") as handle:
                    np.save(handle, latent.astype(np.float32, copy=False), allow_pickle=False)
            new_rows[frame_id] = {
                "frame_id": frame_id,
                "split": frames[frame_id]["split"],
                "source_png_sha256": frames[frame_id]["png_sha256"],
                "latent_path": str(path.relative_to(output)),
                "latent_sha256": sha256_file(path),
                "shape": list(LATENT_SHAPE),
                "dtype": "float32",
            }

    write_jsonl(manifest_path, [new_rows[key] for key in sorted(new_rows)])
    receipt = {
        "protocol_id": PROTOCOL_ID,
        "config_sha256": config_sha256(config_path),
        "encoder_identity": identity,
        "encoder_checkpoint_receipt": checkpoint_receipt,
        "adapter_reference": reference,
        "source_frame_manifests": source_manifests,
        "frames": len(new_rows),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
    }
    write_json(receipt_path, receipt)
    return receipt


class NpyLatentCache:
    """Runtime adapter provider for a content-bound cache manifest."""

    mode = "npy_content_bound_cache"

    def __init__(self, manifest_path: str, *, receipt_path: str | None = None) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        rows = read_jsonl(self.manifest_path)
        self.rows = {str(row["frame_id"]): row for row in rows}
        if len(self.rows) != len(rows):
            raise ContractError("latent manifest has duplicate frame IDs")
        receipt = read_json(receipt_path or self.root / "receipt.json")
        if (
            not isinstance(receipt, dict)
            or receipt.get("protocol_id") != PROTOCOL_ID
            or receipt.get("manifest_sha256") != sha256_file(self.manifest_path)
            or not isinstance(receipt.get("config_sha256"), str)
            or not isinstance(receipt.get("encoder_identity"), dict)
            or int(receipt.get("frames", -1)) != len(self.rows)
        ):
            raise ContractError("latent cache receipt does not bind its manifest")
        self.identity = {
            "mode": self.mode,
            "protocol_id": receipt["protocol_id"],
            "config_sha256": receipt["config_sha256"],
            "manifest_sha256": receipt["manifest_sha256"],
            "encoder_identity": receipt["encoder_identity"],
        }

    def get_many(self, frame_references: tuple[Any, ...]) -> np.ndarray:
        arrays: list[np.ndarray] = []
        for reference in frame_references:
            frame_id = str(reference)
            row = self.rows.get(frame_id)
            if row is None:
                raise ContractError(f"latent cache has no frame {frame_id!r}")
            path = self.root / str(row["latent_path"])
            if not path.is_file() or sha256_file(path) != row["latent_sha256"]:
                raise ContractError("latent cache bytes differ from the manifest")
            array = np.load(path, allow_pickle=False)
            if (
                row.get("shape") != list(LATENT_SHAPE)
                or row.get("dtype") != "float32"
                or array.shape != LATENT_SHAPE
                or array.dtype != np.float32
                or not np.isfinite(array).all()
            ):
                raise ContractError("latent cache entry shape, dtype or values differ")
            arrays.append(array)
        return np.stack(arrays, axis=0)


def create_npy_cache(manifest_path: str, **kwargs: Any) -> NpyLatentCache:
    """Factory entrypoint for ``load_latent_cache_adapter``."""

    return NpyLatentCache(manifest_path, **kwargs)


__all__ = [
    "NpyLatentCache",
    "cache_latents",
    "create_npy_cache",
    "validate_encoder_identity",
    "verify_encoder_checkpoint",
]
