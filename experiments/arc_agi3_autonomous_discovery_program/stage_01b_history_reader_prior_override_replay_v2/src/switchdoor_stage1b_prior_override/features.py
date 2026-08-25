"""V2-bound V-JEPA/T7 logit caching over the frozen v1 implementation.

The neural implementation and weights remain those registered by replay-v1.
This wrapper exists because v1's cache helper takes one config for both model
loading and cache identity: passing the v2 config to it would make V3.3 loading
invalid, while passing the v1 config would produce a cache not bound to v2's
fresh histories.  Here v1 config is used only to load frozen components; the
SQLite metadata is explicitly bound to v2 protocol/config, adoption, and frame
set identities.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .bindings import load_v1_config, stage1b_v1_modules
from .data import rows_jsonl_sha256
from .lineage import (
    _scientific_config_sha256,
    _scientific_implementation_sha256,
    file_sha256,
    value_sha256,
    verify_adoption_receipt,
)
from .reader import (
    MODEL_VISIBLE_EVENT_FIELDS,
    ReaderError,
    validate_history_model_inputs,
    verify_formal_confirmation_evidence,
)

LOGIT_CACHE_RECEIPT_SCHEMA = "arc-agi3-stage01b-prior-override-reader-logits-v2"
CACHE_SPLITS = ("dry_run", "confirmation")


class FeatureCacheError(RuntimeError):
    """Raised when a frozen feature-cache contract cannot be satisfied."""


def _encoder_expected(adoption: Mapping[str, Any]) -> dict[str, Any]:
    reader = adoption.get("reader")
    registration = reader.get("encoder_registration") if isinstance(reader, Mapping) else None
    if not isinstance(registration, Mapping):
        raise FeatureCacheError("reader adoption lacks its encoder registration")
    return {
        "source_root_commit": registration.get("source_commit"),
        "checkpoint_sha256": registration.get("checkpoint_sha256"),
        "checkpoint_key": registration.get("checkpoint_key"),
        "preprocess": registration.get("preprocess"),
        "native_output_shape": registration.get("native_output_shape"),
        "pooled_output_shape": registration.get("pooled_output_shape"),
        "source_kind": "real_vjepa",
        "mock": False,
    }


def _verify_encoder(encoder: Any, adoption: Mapping[str, Any], *, formal: bool) -> dict[str, Any]:
    identity = getattr(encoder, "identity", None)
    if not isinstance(identity, Mapping):
        raise FeatureCacheError("V-JEPA encoder adapter lacks a mapping identity")
    expected = _encoder_expected(adoption)
    if formal and any(identity.get(key) != wanted for key, wanted in expected.items()):
        raise FeatureCacheError("V-JEPA encoder differs from the adopted registration")
    if formal and (
        getattr(encoder, "is_mock", True) is not False
        or getattr(encoder, "source_kind", None) != "real_vjepa"
    ):
        raise FeatureCacheError("formal caching requires the real frozen V-JEPA encoder")
    implementation = getattr(encoder, "encoder", None)
    parameters = getattr(implementation, "parameters", None)
    if (
        formal
        and callable(parameters)
        and any(parameter.requires_grad for parameter in parameters())
    ):
        raise FeatureCacheError("a V-JEPA encoder parameter remains trainable")
    return dict(identity)


def load_adopted_vjepa_encoder(
    config: Mapping[str, Any],
    *,
    adoption_receipt: str | Path,
    source_root: str | Path,
    checkpoint_path: str | Path,
    device: str = "cpu",
    factory_spec: str | None = None,
    v1_base: str | Path | None = None,
    v2_implementation_sha256: str | None = None,
) -> Any:
    """Load the registered encoder through v1, then verify its v2 adoption."""

    implementation = _scientific_implementation_sha256(v2_implementation_sha256)
    adoption = verify_adoption_receipt(
        config,
        adoption_receipt,
        v1_base=v1_base,
        v2_implementation_sha256=implementation,
    )
    modules = stage1b_v1_modules(v1_base)
    encoder = modules.features.load_reference_vjepa_encoder(
        config=load_v1_config(v1_base),
        source_root=source_root,
        checkpoint_path=checkpoint_path,
        factory_spec=factory_spec,
        device=device,
    )
    _verify_encoder(encoder, adoption, formal=True)
    return encoder


def _history_frame_set(
    histories: Sequence[Mapping[str, Any]],
    *,
    split: str,
) -> tuple[list[str], list[str]]:
    if split not in CACHE_SPLITS:
        raise FeatureCacheError(f"reader-logit caching rejects split {split!r}")
    history_ids: set[str] = set()
    frames: set[str] = set()
    for history in histories:
        try:
            validate_history_model_inputs(history)
        except ReaderError as error:
            raise FeatureCacheError(
                "history bank contains an invalid model-facing input"
            ) from error
        if history.get("split") != split:
            raise FeatureCacheError("reader-logit cache received a history from another split")
        history_id = history.get("history_id")
        if not isinstance(history_id, str) or not history_id or history_id in history_ids:
            raise FeatureCacheError("history bank contains a missing or duplicate history_id")
        history_ids.add(history_id)
        prefixes = history["prefixes"]
        for prefix in ("p2_causal_cut", "p3_l2_start_full"):
            for event in prefixes[prefix]["events"]:
                if set(event) != set(MODEL_VISIBLE_EVENT_FIELDS):
                    raise FeatureCacheError("model-visible event field registry differs")
                frames.add(str(event["frame_id"]))
    if not history_ids or not frames:
        raise FeatureCacheError("reader-logit cache cannot be built from an empty history bank")
    return sorted(history_ids), sorted(frames)


def _resolve_frames(
    resolver: Mapping[str, str | Path] | Callable[[str], str | Path],
    frame_ids: Sequence[str],
    *,
    formal: bool,
) -> list[Path]:
    paths: list[Path] = []
    for frame_id in frame_ids:
        value = resolver(frame_id) if callable(resolver) else resolver.get(frame_id)
        if value is None:
            raise FeatureCacheError(f"no RGB frame path for {frame_id}")
        path = Path(value)
        if not path.is_file():
            raise FeatureCacheError(f"missing RGB frame for {frame_id}: {path}")
        if formal and file_sha256(path) != frame_id:
            raise FeatureCacheError("formal frame_id is not its RGB file content SHA-256")
        paths.append(path)
    return paths


def _adopted_v33_grid(adoption: Mapping[str, Any], seeds: Sequence[int]) -> Mapping[str, Any]:
    reader = adoption.get("reader")
    grid = reader.get("upstream_v33_grid") if isinstance(reader, Mapping) else None
    if not isinstance(grid, Mapping) or set(grid) != {str(seed) for seed in seeds}:
        raise FeatureCacheError("reader adoption lacks the exact V3.3 grid")
    return grid


def _bundle_grid(bundles: Mapping[int, Any]) -> dict[str, dict[str, str]]:
    return {
        str(seed): {
            "file_sha256": str(bundle.checkpoint_sha256),
            "t7_state_sha256": str(bundle.t7_state_sha256),
            "history_state_sha256": str(bundle.history_state_sha256),
        }
        for seed, bundle in bundles.items()
    }


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def cache_v2_reader_logits(
    config: Mapping[str, Any],
    *,
    split: str,
    histories: Sequence[Mapping[str, Any]],
    history_bank_sha256: str,
    logit_db: str | Path,
    adoption_receipt: str | Path,
    history_receipt: str | Path | None = None,
    confirmation_assay_certificate: str | Path | None = None,
    v33_dir: str | Path,
    encoder: Any,
    frame_resolver: Mapping[str, str | Path] | Callable[[str], str | Path],
    device: str = "cpu",
    batch_size: int = 64,
    formal: bool = True,
    v1_base: str | Path | None = None,
    v2_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Build one exact-grid, v2-bound SQLite cache from frozen v1 components."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise FeatureCacheError("feature batch_size must be a positive integer")
    if (
        not isinstance(history_bank_sha256, str)
        or len(history_bank_sha256) != 64
        or any(character not in "0123456789abcdef" for character in history_bank_sha256)
    ):
        raise FeatureCacheError("history_bank_sha256 must be a lowercase SHA-256")
    if (
        formal
        and split == "confirmation"
        and (history_receipt is None or confirmation_assay_certificate is None)
    ):
        raise FeatureCacheError(
            "formal confirmation logit caching requires history receipt and PASS assay"
        )
    destination = Path(logit_db)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FeatureCacheError(f"refusing to overwrite reader-logit cache: {destination}")
    implementation = _scientific_implementation_sha256(v2_implementation_sha256)
    config_sha = _scientific_config_sha256(config)
    adoption = verify_adoption_receipt(
        config,
        adoption_receipt,
        v1_base=v1_base,
        v2_implementation_sha256=implementation,
    )
    reader = adoption["reader"]
    seeds = tuple(int(seed) for seed in reader["seeds"])
    if formal and rows_jsonl_sha256(histories) != history_bank_sha256:
        raise FeatureCacheError(
            "formal reader-logit inputs are not the exact registered history-bank bytes"
        )
    history_ids, frame_ids = _history_frame_set(histories, split=split)
    confirmation_evidence: dict[str, Any] = {}
    if formal and split == "confirmation":
        assert history_receipt is not None
        assert confirmation_assay_certificate is not None
        try:
            confirmation_evidence = verify_formal_confirmation_evidence(
                config,
                history_bank_sha256=history_bank_sha256,
                history_receipt=history_receipt,
                confirmation_assay_certificate=confirmation_assay_certificate,
                v2_implementation_sha256=implementation,
            )
        except ReaderError as error:
            raise FeatureCacheError(
                "formal confirmation learned-input evidence does not verify"
            ) from error
        if int(confirmation_evidence["histories"]) != len(history_ids):
            raise FeatureCacheError("formal confirmation history receipt denominator differs")
        pre_history_frames = set(confirmation_evidence.pop("pre_history_frame_ids"))
        if set(frame_ids) & pre_history_frames:
            raise FeatureCacheError(
                "formal confirmation reader input reuses RGB from before the model-free assay"
            )
    frame_paths = _resolve_frames(frame_resolver, frame_ids, formal=formal)
    encoder_identity = _verify_encoder(encoder, adoption, formal=formal)

    modules = stage1b_v1_modules(v1_base)
    v1_config = load_v1_config(v1_base)
    bundles = modules.models.load_v33_checkpoint_grid(
        v33_dir,
        config=v1_config,
        device=device,
    )
    if tuple(bundles) != seeds:
        raise FeatureCacheError("loaded V3.3 seed order differs from the adopted reader")
    observed_grid = _bundle_grid(bundles)
    if observed_grid != _adopted_v33_grid(adoption, seeds):
        raise FeatureCacheError("loaded V3.3/T7 states differ from the reader adoption")
    before = {
        seed: str(modules.models.state_dict_sha256(bundle.t7_reader.state_dict()))
        for seed, bundle in bundles.items()
    }
    if before != {seed: observed_grid[str(seed)]["t7_state_sha256"] for seed in seeds}:
        raise FeatureCacheError("loaded T7 state does not verify before caching")

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp.sqlite",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()
    linked = False
    published = False
    try:
        metadata: dict[str, Any] = {
            "cache_schema": LOGIT_CACHE_RECEIPT_SCHEMA,
            "protocol_id": config.get("protocol_id"),
            "config_sha256": config_sha,
            "scientific_implementation_sha256": implementation,
            "adoption_receipt_sha256": adoption["adoption_receipt_sha256"],
            "adoption_receipt_file_sha256": file_sha256(adoption_receipt),
            "split": split,
            "formal": bool(formal),
            "mock": bool(getattr(encoder, "is_mock", True)),
            "source_kind": str(getattr(encoder, "source_kind", "unknown")),
            "seeds": list(seeds),
            "histories": len(history_ids),
            "history_bank_sha256": history_bank_sha256,
            "history_id_set_sha256": value_sha256(history_ids),
            "unique_frames": len(frame_ids),
            "frame_set_sha256": hashlib.sha256("\n".join(frame_ids).encode()).hexdigest(),
            "encoder_identity": encoder_identity,
            "upstream_v33_grid": observed_grid,
            **confirmation_evidence,
        }
        with modules.features.ReaderLogitStore(temporary) as store:
            for start in range(0, len(frame_ids), batch_size):
                batch_ids = frame_ids[start : start + batch_size]
                batch_paths = frame_paths[start : start + batch_size]
                latents = encoder.encode(batch_paths)
                expected_shape = (
                    len(batch_ids),
                    int(modules.features.LATENT_TOKENS),
                    int(modules.features.LATENT_DIM),
                )
                if tuple(latents.shape) != expected_shape or not bool(
                    modules.features.torch.isfinite(latents).all()
                ):
                    raise FeatureCacheError("V-JEPA encoder returned malformed pooled latents")
                rows: list[tuple[str, int, float, float]] = []
                for seed, bundle in bundles.items():
                    t7_device = next(bundle.t7_reader.parameters()).device
                    with modules.features.torch.inference_mode():
                        logits = bundle.t7_reader(latents.to(t7_device)).detach().cpu().float()
                    if tuple(logits.shape) != (len(batch_ids), 2) or not bool(
                        modules.features.torch.isfinite(logits).all()
                    ):
                        raise FeatureCacheError("frozen T7 returned malformed logits")
                    for frame_id, pair in zip(batch_ids, logits.tolist(), strict=True):
                        rows.append((frame_id, seed, float(pair[0]), float(pair[1])))
                store.put_many(rows)
            store.verify_exact_grid(frame_ids, seeds)
            for key, value in metadata.items():
                store.set_metadata(key, value)
            if formal:
                store.require_formal(split=split, seeds=seeds, config_sha256=config_sha)
            # Publish a self-contained SQLite file rather than a main file that
            # still depends on temporary WAL/SHM sidecars.
            store.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            store.connection.execute("PRAGMA journal_mode=DELETE").fetchall()
            store.connection.commit()

        after = {
            seed: str(modules.models.state_dict_sha256(bundle.t7_reader.state_dict()))
            for seed, bundle in bundles.items()
        }
        if after != before:
            raise FeatureCacheError("a frozen T7 state changed while caching")
        for suffix in ("-wal", "-shm"):
            sidecar = temporary.with_name(temporary.name + suffix)
            if sidecar.is_file() and sidecar.stat().st_size:
                raise FeatureCacheError("reader-logit SQLite still depends on a sidecar")
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        sqlite_sha = file_sha256(temporary)
        receipt: dict[str, Any] = {
            "receipt_schema": LOGIT_CACHE_RECEIPT_SCHEMA,
            **metadata,
            "logit_db_path_hint": str(destination.resolve()),
            "logit_db_sha256": sqlite_sha,
            "entries": len(frame_ids) * len(seeds),
            "t7_state_before_sha256": {str(seed): before[seed] for seed in seeds},
            "t7_state_after_sha256": {str(seed): after[seed] for seed in seeds},
        }
        receipt["receipt_sha256"] = value_sha256(receipt)
        try:
            os.link(temporary, destination)
        except FileExistsError as error:
            raise FeatureCacheError(
                f"refusing to overwrite reader-logit cache: {destination}"
            ) from error
        linked = True
        _fsync_directory(destination.parent)
        if file_sha256(destination) != sqlite_sha:
            raise FeatureCacheError("published reader-logit cache bytes changed")
        published = True
        return receipt
    finally:
        temporary.unlink(missing_ok=True)
        temporary.with_name(temporary.name + "-wal").unlink(missing_ok=True)
        temporary.with_name(temporary.name + "-shm").unlink(missing_ok=True)
        if linked and not published:
            destination.unlink(missing_ok=True)


__all__ = [
    "CACHE_SPLITS",
    "LOGIT_CACHE_RECEIPT_SCHEMA",
    "FeatureCacheError",
    "cache_v2_reader_logits",
    "load_adopted_vjepa_encoder",
]
