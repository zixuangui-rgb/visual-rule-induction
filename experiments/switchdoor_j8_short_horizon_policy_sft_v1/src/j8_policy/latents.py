"""Strict, environment-adaptable observed-JEPA-latent caching for J8.

The scientific contract stops at a batch encoder callable: it receives an
ordered tuple of verified PNG paths and returns one floating ``[49, 768]``
latent per path.  Loading V-JEPA, choosing devices, preprocessing, and choosing
a batch size remain server-runtime concerns.
"""

from __future__ import annotations

import importlib
import io
import json
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

from . import PROTOCOL_ID
from .common import (
    ContractError,
    read_json,
    sha256_file,
    sha256_json,
    write_bytes,
    write_jsonl,
)
from .config import load_config

BatchEncoder: TypeAlias = Callable[[tuple[Path, ...]], Any]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_SAFE_FRAME_ID = re.compile(r"[A-Za-z0-9._-]+")
_ATTESTED_FIELDS = (
    "model_id",
    "source_commit",
    "checkpoint_sha256",
    "pool_grid",
    "latent_shape",
    "preprocessing",
)
_MANIFEST_FIELDS = {
    "schema_version",
    "protocol_id",
    "frame_id",
    "split",
    "source_image_path",
    "source_png_sha256",
    "path",
    "sha256",
    "dtype",
    "shape",
    "encoder_identity_sha256",
}


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _read_jsonl_strict(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise ContractError(f"blank JSONL row at {source}:{line_number}")
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ContractError(f"JSONL row is not an object at {source}:{line_number}")
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot parse JSONL: {source}") from exc
    return rows


@dataclass(frozen=True)
class EncoderAttestation:
    """The encoder and exact RGB-to-latent path frozen by J8."""

    model_id: str
    source_commit: str
    checkpoint_sha256: str
    pool_grid: tuple[int, int]
    latent_shape: tuple[int, int]
    preprocessing: Mapping[str, Any]

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        expected: Mapping[str, Any],
    ) -> EncoderAttestation:
        missing = [field for field in _ATTESTED_FIELDS if field not in value]
        if missing:
            raise ContractError(f"encoder attestation lacks fields: {missing}")
        try:
            attestation = cls(
                model_id=str(value["model_id"]),
                source_commit=str(value["source_commit"]),
                checkpoint_sha256=str(value["checkpoint_sha256"]),
                pool_grid=tuple(int(item) for item in value["pool_grid"]),  # type: ignore[arg-type]
                latent_shape=tuple(int(item) for item in value["latent_shape"]),  # type: ignore[arg-type]
                preprocessing=dict(value["preprocessing"]),
            )
        except (TypeError, ValueError) as exc:
            raise ContractError(f"invalid encoder attestation: {exc}") from exc
        if len(attestation.pool_grid) != 2 or len(attestation.latent_shape) != 2:
            raise ContractError("encoder pool_grid and latent_shape must each have length two")
        if not _hex64(attestation.checkpoint_sha256):
            raise ContractError("encoder checkpoint_sha256 is not a lowercase SHA-256")
        if not attestation.model_id or not attestation.source_commit:
            raise ContractError("encoder model_id/source_commit must be non-empty")
        expected_core = {field: expected.get(field) for field in _ATTESTED_FIELDS}
        if attestation.as_dict() != expected_core:
            raise ContractError(
                "encoder attestation differs from config; "
                f"expected={expected_core}, observed={attestation.as_dict()}"
            )
        return attestation

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "source_commit": self.source_commit,
            "checkpoint_sha256": self.checkpoint_sha256,
            "pool_grid": list(self.pool_grid),
            "latent_shape": list(self.latent_shape),
            "preprocessing": dict(self.preprocessing),
        }

    @property
    def identity_sha256(self) -> str:
        return sha256_json(self.as_dict())


@dataclass(frozen=True)
class SourceFrame:
    frame_id: str
    split: str
    image_path: Path
    image_path_relative: str
    png_sha256: str


@dataclass(frozen=True)
class LatentArtifact:
    frame_id: str
    split: str
    path: Path
    source_image_path: str
    source_png_sha256: str
    latent_sha256: str
    encoder_identity_sha256: str


def load_encoder_attestation(
    path: str | Path,
    *,
    config_path: str | Path | None = None,
) -> EncoderAttestation:
    """Read and bind a runtime attestation to the frozen experiment config."""

    value = read_json(path)
    if not isinstance(value, Mapping):
        raise ContractError("encoder attestation must be one JSON object")
    config = load_config(config_path)
    expected = config.get("encoder")
    if not isinstance(expected, Mapping):
        raise ContractError("experiment config lacks an encoder object")
    return EncoderAttestation.from_mapping(value, expected=expected)


def load_batch_encoder_factory(
    reference: str,
    *,
    factory_kwargs: Mapping[str, Any] | None = None,
) -> BatchEncoder:
    """Resolve ``module:function`` and call it to obtain a batch encoder.

    The factory is deliberately runtime-owned.  Its returned callable must
    accept ``tuple[pathlib.Path, ...]`` and return an array-like object shaped
    ``[batch, 49, 768]`` in the same order.
    """

    module_name, separator, attribute_name = str(reference).partition(":")
    if not separator or not module_name or not attribute_name:
        raise ContractError("encoder factory reference must be module:function")
    try:
        factory = getattr(importlib.import_module(module_name), attribute_name)
    except (ImportError, AttributeError) as exc:
        raise ContractError(f"cannot resolve encoder factory {reference}") from exc
    if not callable(factory):
        raise ContractError(f"encoder factory is not callable: {reference}")
    try:
        encoder = factory(**dict(factory_kwargs or {}))
    except Exception as exc:
        raise ContractError(f"encoder factory {reference} failed") from exc
    if not callable(encoder):
        raise ContractError("encoder factory did not return a callable")
    return encoder


def load_source_frame_registry(
    data_dir: str | Path,
    *,
    splits: Sequence[str] | None = None,
) -> dict[str, SourceFrame]:
    """Load every registered J8 frame and verify its PNG content live."""

    root = Path(data_dir)
    receipt_path = root / "receipt.json"
    receipt = read_json(receipt_path)
    if not isinstance(receipt, Mapping) or receipt.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("J8 data receipt is missing or has the wrong protocol")
    counts = receipt.get("split_root_counts")
    hashes = receipt.get("manifest_sha256")
    if not isinstance(counts, Mapping) or not isinstance(hashes, Mapping):
        raise ContractError("J8 data receipt lacks split/hash bindings")

    frame_dir = root / "frames"
    discovered = {path.stem: path for path in frame_dir.glob("*.jsonl") if path.is_file()}
    all_splits = {str(split) for split in counts}
    if set(discovered) != all_splits:
        raise ContractError(
            "frame manifest split set differs from receipt; "
            f"expected={sorted(all_splits)}, observed={sorted(discovered)}"
        )
    expected_splits = all_splits if splits is None else {str(value) for value in splits}
    if not expected_splits or not expected_splits <= all_splits:
        raise ContractError("source frame registry requested an unavailable split")

    registry: dict[str, SourceFrame] = {}
    for split in sorted(expected_splits):
        manifest_path = discovered[split]
        expected_hash = hashes.get(f"frames_{split}_sha256")
        if not _hex64(expected_hash) or sha256_file(manifest_path) != expected_hash:
            raise ContractError(f"source frame manifest changed for split {split}")
        for row in _read_jsonl_strict(manifest_path):
            frame_id = str(row.get("frame_id", ""))
            row_split = str(row.get("split", ""))
            image_relative = str(row.get("image_path", ""))
            png_sha256 = row.get("png_sha256")
            if (
                not _SAFE_FRAME_ID.fullmatch(frame_id)
                or frame_id in registry
                or row_split != split
                or not image_relative
                or not _hex64(png_sha256)
            ):
                raise ContractError(f"invalid source frame row for split {split}")
            relative_path = Path(image_relative)
            if relative_path.is_absolute():
                raise ContractError("source image paths must be relative to data_dir")
            image_path = root / relative_path
            if not _inside(image_path, root) or not image_path.is_file():
                raise ContractError(f"source PNG is missing or escapes data_dir: {frame_id}")
            if sha256_file(image_path) != png_sha256:
                raise ContractError(f"source PNG hash differs: {frame_id}")
            registry[frame_id] = SourceFrame(
                frame_id=frame_id,
                split=split,
                image_path=image_path,
                image_path_relative=relative_path.as_posix(),
                png_sha256=str(png_sha256),
            )
    if not registry:
        raise ContractError("source frame registry is empty")
    return registry


def _manifest_row(value: Mapping[str, Any], manifest_path: Path) -> LatentArtifact:
    if set(value) != _MANIFEST_FIELDS:
        raise ContractError(
            "latent manifest fields differ; "
            f"missing={sorted(_MANIFEST_FIELDS - set(value))}, "
            f"extra={sorted(set(value) - _MANIFEST_FIELDS)}"
        )
    frame_id = str(value["frame_id"])
    relative = Path(str(value["path"]))
    shape = value["shape"]
    if (
        value["schema_version"] != 1
        or value["protocol_id"] != PROTOCOL_ID
        or not _SAFE_FRAME_ID.fullmatch(frame_id)
        or not str(value["split"])
        or Path(str(value["source_image_path"])).is_absolute()
        or relative.is_absolute()
        or value["dtype"] != "float16"
        or shape != [49, 768]
        or not _hex64(value["source_png_sha256"])
        or not _hex64(value["sha256"])
        or not _hex64(value["encoder_identity_sha256"])
    ):
        raise ContractError(f"invalid latent manifest row for frame {frame_id!r}")
    artifact_path = manifest_path.parent / relative
    if not _inside(artifact_path, manifest_path.parent):
        raise ContractError(f"latent path escapes cache directory: {frame_id}")
    return LatentArtifact(
        frame_id=frame_id,
        split=str(value["split"]),
        path=artifact_path,
        source_image_path=str(value["source_image_path"]),
        source_png_sha256=str(value["source_png_sha256"]),
        latent_sha256=str(value["sha256"]),
        encoder_identity_sha256=str(value["encoder_identity_sha256"]),
    )


def load_latent_registry(manifest_path: str | Path) -> dict[str, LatentArtifact]:
    """Load the stable JSONL registry emitted for ``NpyLatentStore``."""

    source = Path(manifest_path)
    rows = _read_jsonl_strict(source)
    if not rows:
        raise ContractError("latent manifest is empty")
    registry: dict[str, LatentArtifact] = {}
    for row in rows:
        artifact = _manifest_row(row, source)
        if artifact.frame_id in registry:
            raise ContractError(f"duplicate latent frame ID: {artifact.frame_id}")
        registry[artifact.frame_id] = artifact
    if list(registry) != sorted(registry):
        raise ContractError("latent manifest rows are not sorted by frame_id")
    identities = {artifact.encoder_identity_sha256 for artifact in registry.values()}
    if len(identities) != 1:
        raise ContractError("latent manifest mixes encoder identities")
    return registry


def latent_cache_identity(manifest_path: str | Path) -> dict[str, Any]:
    """Return a path-independent identity summary for a parsed manifest."""

    source = Path(manifest_path)
    registry = load_latent_registry(source)
    split_counts = Counter(artifact.split for artifact in registry.values())
    encoder_identity = next(
        iter({artifact.encoder_identity_sha256 for artifact in registry.values()})
    )
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "manifest_sha256": sha256_file(source),
        "frames": len(registry),
        "frames_by_split": dict(sorted(split_counts.items())),
        "encoder_identity_sha256": encoder_identity,
        "source_png_registry_sha256": sha256_json(
            {
                frame_id: artifact.source_png_sha256
                for frame_id, artifact in sorted(registry.items())
            }
        ),
        "latent_registry_sha256": sha256_json(
            {
                frame_id: artifact.latent_sha256
                for frame_id, artifact in sorted(registry.items())
            }
        ),
    }


def _audit_npy(artifact: LatentArtifact) -> None:
    if not artifact.path.is_file() or sha256_file(artifact.path) != artifact.latent_sha256:
        raise ContractError(f"latent artifact is missing or changed: {artifact.frame_id}")
    try:
        value = np.load(artifact.path, allow_pickle=False, mmap_mode="r")
    except (OSError, ValueError) as exc:
        raise ContractError(f"cannot load latent artifact: {artifact.frame_id}") from exc
    if value.shape != (49, 768) or value.dtype != np.dtype(np.float16):
        raise ContractError(f"latent dtype/shape differs: {artifact.frame_id}")
    if not np.isfinite(value).all():
        raise ContractError(f"latent contains non-finite values: {artifact.frame_id}")


def audit_latent_cache(
    data_dir: str | Path,
    manifest_path: str | Path,
    encoder_attestation_path: str | Path,
    *,
    config_path: str | Path | None = None,
    splits: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fail closed on source, encoder, manifest, or latent identity drift.

    Source provenance and numeric NPY content are checked for every frame in
    the requested split(s).  A formal command never consumes another split,
    so this keeps each launch self-validating without repeatedly scanning
    unrelated caches.  Omitting ``splits`` audits the complete registry.
    """

    attestation = load_encoder_attestation(encoder_attestation_path, config_path=config_path)
    frames = load_source_frame_registry(data_dir, splits=splits)
    registry = load_latent_registry(manifest_path)
    requested_splits = {frame.split for frame in frames.values()}
    selected_registry = {
        frame_id: artifact
        for frame_id, artifact in registry.items()
        if artifact.split in requested_splits
    }
    if set(selected_registry) != set(frames):
        raise ContractError(
            "latent/source frame sets differ; "
            f"missing={len(set(frames) - set(selected_registry))}, "
            f"extra={len(set(selected_registry) - set(frames))}"
        )
    numeric_artifacts = 0
    for frame_id in sorted(frames):
        frame = frames[frame_id]
        artifact = selected_registry[frame_id]
        if (
            artifact.split != frame.split
            or artifact.source_image_path != frame.image_path_relative
            or artifact.source_png_sha256 != frame.png_sha256
            or artifact.encoder_identity_sha256 != attestation.identity_sha256
        ):
            raise ContractError(f"latent/source binding differs: {frame_id}")
        _audit_npy(artifact)
        numeric_artifacts += 1
    return {
        "valid": True,
        "audited_numeric_splits": sorted(requested_splits),
        "audited_numeric_artifacts": numeric_artifacts,
        **latent_cache_identity(manifest_path),
    }


def _as_numpy_batch(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "numpy") and callable(value.numpy):
        value = value.numpy()
    try:
        return np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ContractError("batch encoder output is not array-like") from exc


def _encode_batch(
    encoder: BatchEncoder,
    frames: Sequence[SourceFrame],
) -> list[np.ndarray]:
    paths = tuple(frame.image_path for frame in frames)
    for frame in frames:
        if sha256_file(frame.image_path) != frame.png_sha256:
            raise ContractError(f"source PNG changed before encoding: {frame.frame_id}")
    try:
        output = encoder(paths)
    except Exception as exc:
        raise ContractError("batch encoder failed") from exc
    for frame in frames:
        if sha256_file(frame.image_path) != frame.png_sha256:
            raise ContractError(f"source PNG changed during encoding: {frame.frame_id}")
    batch = _as_numpy_batch(output)
    expected_shape = (len(frames), 49, 768)
    if batch.shape != expected_shape or not np.issubdtype(batch.dtype, np.floating):
        raise ContractError(
            f"batch encoder must return floating {expected_shape}, got {batch.shape}/{batch.dtype}"
        )
    if not np.isfinite(batch).all():
        raise ContractError("batch encoder returned non-finite latent values")
    with np.errstate(over="ignore", invalid="ignore"):
        stored = np.asarray(batch, dtype=np.float16)
    if not np.isfinite(stored).all():
        raise ContractError("float16 conversion produced non-finite latent values")
    return [np.ascontiguousarray(stored[index]) for index in range(len(frames))]


def encode_verified_runtime_png(
    encoder: BatchEncoder,
    image_path: str | Path,
    expected_png_sha256: str,
) -> np.ndarray:
    """Encode one live 896-RGB observation without trusting environment latents."""

    path = Path(image_path)
    if not path.is_file() or not _hex64(expected_png_sha256):
        raise ContractError("runtime observation path/hash is invalid")
    if sha256_file(path) != expected_png_sha256:
        raise ContractError("runtime observation PNG differs before encoding")
    try:
        from PIL import Image

        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != (896, 896):
                raise ContractError("runtime observation must be one 896x896 RGB PNG")
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("runtime observation verification requires Pillow") from exc
    batch = _as_numpy_batch(encoder((path,)))
    if sha256_file(path) != expected_png_sha256:
        raise ContractError("runtime observation PNG changed during encoding")
    if batch.shape != (1, 49, 768) or not np.issubdtype(batch.dtype, np.floating):
        raise ContractError("runtime encoder must return floating [1,49,768]")
    with np.errstate(over="ignore", invalid="ignore"):
        stored = np.asarray(batch[0], dtype=np.float16)
    if not np.isfinite(stored).all():
        raise ContractError("runtime observation latent is non-finite after float16 cast")
    return np.asarray(stored, dtype=np.float32)


def _npy_bytes(value: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    return buffer.getvalue()


def build_latent_cache(
    data_dir: str | Path,
    output_dir: str | Path,
    encoder_attestation_path: str | Path,
    *,
    batch_encoder: BatchEncoder | None = None,
    batch_encoder_factory: str | None = None,
    factory_kwargs: Mapping[str, Any] | None = None,
    batch_size: int | None = None,
    config_path: str | Path | None = None,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    """Encode all observed frames or strictly reuse an already complete cache.

    Exactly one of ``batch_encoder`` and ``batch_encoder_factory`` is required
    for a new cache.  ``batch_size=None`` intentionally leaves batching to the
    runtime adapter by submitting all paths together; any positive size is
    accepted, with no hardware-specific upper bound.
    """

    output = Path(output_dir)
    manifest_path = output / "manifest.jsonl"
    if manifest_path.is_file():
        if not reuse_existing:
            raise ContractError("latent cache already exists and reuse_existing is false")
        return audit_latent_cache(
            data_dir,
            manifest_path,
            encoder_attestation_path,
            config_path=config_path,
        )
    if output.exists() and any(output.iterdir()):
        raise ContractError("refusing an incomplete/non-manifest latent cache directory")
    if (batch_encoder is None) == (batch_encoder_factory is None):
        raise ContractError(
            "new cache requires exactly one direct batch_encoder or module:function factory"
        )
    if batch_size is not None and (
        isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0
    ):
        raise ContractError("batch_size must be a positive integer or null")

    attestation = load_encoder_attestation(encoder_attestation_path, config_path=config_path)
    frames = load_source_frame_registry(data_dir)
    encoder = batch_encoder
    if encoder is None:
        encoder = load_batch_encoder_factory(
            str(batch_encoder_factory), factory_kwargs=factory_kwargs
        )
    if not callable(encoder):
        raise ContractError("batch_encoder is not callable")

    output.mkdir(parents=True, exist_ok=True)
    latent_dir = output / "latents"
    latent_dir.mkdir(parents=True, exist_ok=False)
    ordered = [frames[frame_id] for frame_id in sorted(frames)]
    effective_batch_size = len(ordered) if batch_size is None else batch_size
    manifest_rows: list[dict[str, Any]] = []
    for start in range(0, len(ordered), effective_batch_size):
        source_batch = ordered[start : start + effective_batch_size]
        latent_batch = _encode_batch(encoder, source_batch)
        for frame, latent in zip(source_batch, latent_batch, strict=True):
            relative = Path("latents") / f"{frame.frame_id}.npy"
            artifact_path = output / relative
            payload = _npy_bytes(latent)
            write_bytes(artifact_path, payload)
            manifest_rows.append(
                {
                    "schema_version": 1,
                    "protocol_id": PROTOCOL_ID,
                    "frame_id": frame.frame_id,
                    "split": frame.split,
                    "source_image_path": frame.image_path_relative,
                    "source_png_sha256": frame.png_sha256,
                    "path": relative.as_posix(),
                    "sha256": sha256_file(artifact_path),
                    "dtype": "float16",
                    "shape": [49, 768],
                    "encoder_identity_sha256": attestation.identity_sha256,
                }
            )
    write_jsonl(manifest_path, manifest_rows)
    return audit_latent_cache(
        data_dir,
        manifest_path,
        encoder_attestation_path,
        config_path=config_path,
    )


__all__ = [
    "BatchEncoder",
    "EncoderAttestation",
    "LatentArtifact",
    "SourceFrame",
    "audit_latent_cache",
    "build_latent_cache",
    "encode_verified_runtime_png",
    "latent_cache_identity",
    "load_batch_encoder_factory",
    "load_encoder_attestation",
    "load_latent_registry",
    "load_source_frame_registry",
]
