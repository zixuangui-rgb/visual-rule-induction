"""Renderer-neutral materialization of the frozen R1 feature panel.

The scientific contract fixes the visible condition and tensor semantics, but
does not guess how a particular server imports V-JEPA or renders RGB.  Runtime
factories are therefore narrow callables whose declared identities are checked
before their outputs are accepted.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import load_config, root_count, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    read_json,
    sha256_bytes,
    sha256_file,
    write_json,
    write_jsonl,
)
from .data import (
    context_bundles_by_root,
    data_paths,
    load_context_rows,
    load_frame_requests,
    load_root_manifest,
    load_symbolic_split_receipt,
    training_structure_from_bundles,
    validate_feature_record,
    validate_frame_request,
)
from .query_only import prepare_query_only_context
from .sources import (
    FEATURE_CACHE_DTYPE,
    LOSS_COMPUTE_DTYPE,
    SOURCE_RENDER_RESOLUTION,
    SOURCE_RENDERER,
    BoundPredictor,
    BoundRuntimeSources,
    assert_frozen,
)
from .training import TrainingBatch

LATENT_SHAPE = (49, 768)
HISTORY_CONTEXT_SHAPE = (128,)
VISUAL_CONDITION_ID = "r896__salient__operational"
ENCODER_SOURCE_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
ENCODER_CHECKPOINT_SHA256 = "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
ENCODER_CHECKPOINT_KEY = "ema_encoder"
LINEAGE_TO_PROBE = {
    2026073101: 2026072901,
    2026073102: 2026072902,
    2026073103: 2026072903,
}

Renderer = Callable[[Mapping[str, Any], Mapping[str, Any]], Any]
Encoder = Callable[[Sequence[np.ndarray]], Any]


class FeatureContractError(ContractError):
    """A rendered observation, encoder output, or cached tensor changed."""


def _identity_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(dict(value)))


def validate_renderer_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "visual_condition_id": VISUAL_CONDITION_ID,
        "profile": SOURCE_RENDERER,
        "resolution": SOURCE_RENDER_RESOLUTION,
    }
    for key, expected in required.items():
        if value.get(key) != expected:
            raise FeatureContractError(f"renderer identity differs at {key}")
    factory = value.get("factory_identity")
    if not isinstance(factory, str) or not factory:
        raise FeatureContractError("renderer identity lacks factory_identity")
    result = dict(value)
    supplied = result.pop("identity_sha256", None)
    observed = _identity_sha256(result)
    if supplied is not None and supplied != observed:
        raise FeatureContractError("renderer identity digest differs")
    result["identity_sha256"] = observed
    return result


def validate_encoder_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "source_commit": ENCODER_SOURCE_COMMIT,
        "checkpoint_sha256": ENCODER_CHECKPOINT_SHA256,
        "checkpoint_key": ENCODER_CHECKPOINT_KEY,
        "output_shape": list(LATENT_SHAPE),
        "cache_dtype": FEATURE_CACHE_DTYPE,
        "scoring_dtype": LOSS_COMPUTE_DTYPE,
    }
    for key, expected in required.items():
        if value.get(key) != expected:
            raise FeatureContractError(f"encoder identity differs at {key}")
    factory = value.get("factory_identity")
    if not isinstance(factory, str) or not factory:
        raise FeatureContractError("encoder identity lacks factory_identity")
    result = dict(value)
    supplied = result.pop("identity_sha256", None)
    observed = _identity_sha256(result)
    if supplied is not None and supplied != observed:
        raise FeatureContractError("encoder identity digest differs")
    result["identity_sha256"] = observed
    return result


def _rgb_array(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.shape != (SOURCE_RENDER_RESOLUTION, SOURCE_RENDER_RESOLUTION, 3):
        raise FeatureContractError("renderer must return RGB [896,896,3]")
    if array.dtype != np.uint8:
        raise FeatureContractError("renderer RGB must use uint8")
    return np.ascontiguousarray(array)


def _encoder_array(value: Any, *, batch_size: int) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.shape != (batch_size, *LATENT_SHAPE):
        raise FeatureContractError("encoder must return [B,49,768]")
    if not np.issubdtype(array.dtype, np.floating):
        raise FeatureContractError("encoder output must be floating point")
    result = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(result).all():
        raise FeatureContractError("encoder output is non-finite")
    return result


def _atomic_save_npy(path: Path, value: np.ndarray, *, overwrite: bool) -> str:
    if path.exists() and not overwrite:
        expected = path.with_suffix(path.suffix + ".sha256")
        if not expected.is_file() or expected.read_text(encoding="ascii").strip() != sha256_file(
            path
        ):
            raise FeatureContractError(f"cached tensor lacks a valid digest: {path}")
        loaded = np.load(path, allow_pickle=False)
        if (
            loaded.dtype != value.dtype
            or loaded.shape != value.shape
            or not np.array_equal(loaded, value)
        ):
            raise FeatureContractError(f"cached tensor content differs: {path}")
        return sha256_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    temporary.replace(path)
    digest = sha256_file(path)
    digest_path = path.with_suffix(path.suffix + ".sha256")
    digest_temp = digest_path.with_suffix(digest_path.suffix + ".tmp")
    digest_temp.write_text(digest + "\n", encoding="ascii")
    digest_temp.replace(digest_path)
    loaded = np.load(path, allow_pickle=False)
    if (
        loaded.dtype != value.dtype
        or loaded.shape != value.shape
        or not np.array_equal(loaded, value)
    ):
        raise FeatureContractError(f"npy round trip changed tensor: {path}")
    return digest


def _relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError as error:
        raise FeatureContractError("feature artifact escaped the experiment root") from error


def _state_key(root_id: str, state: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes({"root_id": root_id, "state": dict(state)})


def _frame_lookup(requests: Sequence[Mapping[str, Any]]) -> dict[bytes, Mapping[str, Any]]:
    result: dict[bytes, Mapping[str, Any]] = {}
    for request in requests:
        validate_frame_request(request)
        key = _state_key(str(request["root_id"]), request["state"])
        if key in result:
            raise FeatureContractError("frame manifest repeats a root/state")
        result[key] = request
    return result


def _load_cached_array(
    path: str | Path,
    *,
    root: Path,
    expected_sha256: str,
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
) -> np.ndarray:
    source = (root / Path(path)).resolve()
    try:
        source.relative_to(root.resolve())
    except ValueError as error:
        raise FeatureContractError("feature record path escaped the experiment root") from error
    if not source.is_file() or sha256_file(source) != expected_sha256:
        raise FeatureContractError(f"feature artifact identity differs: {source}")
    result = np.load(source, allow_pickle=False)
    if result.shape != shape or result.dtype != dtype or not np.isfinite(result).all():
        raise FeatureContractError(f"feature artifact tensor contract differs: {source}")
    return result


def _history_context(
    bound: BoundPredictor,
    row: Mapping[str, Any],
    latent_by_frame: Mapping[str, np.ndarray],
    frame_by_state: Mapping[bytes, Mapping[str, Any]],
) -> np.ndarray:
    before: list[np.ndarray] = []
    after: list[np.ndarray] = []
    actions: list[int] = []
    root_id = str(row["root_id"])
    events = row.get("actual_history_events")
    if not isinstance(events, list) or len(events) != 2:
        raise FeatureContractError("actual history must contain two transitions")
    for event in events:
        current_request = frame_by_state.get(_state_key(root_id, event["state"]))
        target_request = frame_by_state.get(_state_key(root_id, event["next_state"]))
        if current_request is None or target_request is None:
            raise FeatureContractError("actual-history frame is absent from manifest")
        before.append(latent_by_frame[str(current_request["frame_key"])])
        after.append(latent_by_frame[str(target_request["frame_key"])])
        actions.append(int(event["action_index"]))
    device = next(bound.model.parameters()).device
    support_before = torch.as_tensor(np.stack(before), device=device).float().unsqueeze(0)
    support_after = torch.as_tensor(np.stack(after), device=device).float().unsqueeze(0)
    support_action = torch.as_tensor([actions], dtype=torch.long, device=device)
    valid = torch.ones((1, 2), dtype=torch.bool, device=device)
    with torch.no_grad():
        context = bound.model.encode_history(
            support_before,
            support_action,
            support_after,
            valid,
        ).detach()
    if tuple(context.shape) != (1, *HISTORY_CONTEXT_SHAPE) or not bool(
        torch.isfinite(context).all()
    ):
        raise FeatureContractError("actual-history context contract differs")
    return np.ascontiguousarray(context.cpu().numpy()[0], dtype=np.float32)


def cache_split_features(
    *,
    split: str,
    runtime_sources: BoundRuntimeSources,
    renderer: Renderer,
    encoder: Encoder,
    renderer_identity: Mapping[str, Any],
    encoder_identity: Mapping[str, Any],
    base: str | Path,
    batch_size: int = 8,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Materialize one split using server-supplied factories and frozen sources."""

    if batch_size <= 0:
        raise FeatureContractError("feature batch size must be positive")
    if split == "confirmation" and overwrite:
        raise FeatureContractError("confirmation feature artifacts cannot be overwritten")
    root = Path(base).resolve()
    renderer_receipt = validate_renderer_identity(renderer_identity)
    encoder_receipt = validate_encoder_identity(encoder_identity)
    symbolic_receipt = load_symbolic_split_receipt(split, base=root)
    roots = load_root_manifest(split, base=root)
    rows = load_context_rows(split, base=root, roots=roots)
    requests = load_frame_requests(split, base=root)
    root_by_id = {str(row["root_id"]): row for row in roots}
    frame_by_state = _frame_lookup(requests)
    namespace = encoder_receipt["identity_sha256"]
    latent_root = data_paths(root)["features"] / "latents" / namespace
    latent_by_frame: dict[str, np.ndarray] = {}
    rgb_sha256_by_frame: dict[str, str] = {}
    quantization_error: list[float] = []
    for start in range(0, len(requests), batch_size):
        batch = requests[start : start + batch_size]
        rgb: list[np.ndarray] = []
        for request in batch:
            root_row = root_by_id[str(request["root_id"])]
            rendered = _rgb_array(renderer(root_row["world"], request["state"]))
            rgb.append(rendered)
            rgb_sha256_by_frame[str(request["frame_key"])] = sha256_bytes(rendered.tobytes())
        encoded = _encoder_array(encoder(rgb), batch_size=len(batch))
        for index, request in enumerate(batch):
            frame_key = str(request["frame_key"])
            cached = np.ascontiguousarray(encoded[index], dtype=np.float16)
            restored = cached.astype(np.float32)
            quantization_error.append(float(np.mean((encoded[index] - restored) ** 2)))
            destination = latent_root / f"{frame_key}.npy"
            _atomic_save_npy(destination, cached, overwrite=overwrite)
            latent_by_frame[frame_key] = restored

    feature_rows: list[dict[str, Any]] = []
    hnull_receipts: dict[str, Any] = {}
    history_root = data_paths(root)["features"] / "history"
    for lineage_seed, bound in sorted(runtime_sources.predictors.items()):
        assert_frozen(bound.model, expected_state_sha256=bound.identity.state_sha256)
        h_null, h_null_receipt = prepare_query_only_context(bound.model, batch_size=1)
        hnull_array = np.ascontiguousarray(h_null.detach().cpu().numpy()[0], dtype=np.float32)
        hnull_path = history_root / str(lineage_seed) / "h_null.npy"
        hnull_sha = _atomic_save_npy(hnull_path, hnull_array, overwrite=overwrite)
        hnull_receipts[str(lineage_seed)] = {
            **h_null_receipt.to_dict(),
            "artifact_path": _relative_path(hnull_path, root),
            "artifact_sha256": hnull_sha,
        }
        actual_context_cache: dict[str, tuple[Path, str]] = {}
        for row in rows:
            current_path = latent_root / f"{row['current_frame_key']}.npy"
            target_path = latent_root / f"{row['target_frame_key']}.npy"
            if (
                str(row["current_frame_key"]) not in latent_by_frame
                or str(row["target_frame_key"]) not in latent_by_frame
            ):
                raise FeatureContractError("context row references an uncached frame")
            actual_key = sha256_bytes(
                canonical_json_bytes(
                    {
                        "lineage_seed": lineage_seed,
                        "root_id": row["root_id"],
                        "rule_id": row["rule_id"],
                        "events": row["actual_history_events"],
                    }
                )
            )
            actual_path = history_root / str(lineage_seed) / f"actual_{actual_key}.npy"
            cached_actual = actual_context_cache.get(actual_key)
            if cached_actual is None:
                actual = _history_context(bound, row, latent_by_frame, frame_by_state)
                actual_sha = _atomic_save_npy(actual_path, actual, overwrite=overwrite)
                actual_context_cache[actual_key] = (actual_path, actual_sha)
            else:
                actual_path, actual_sha = cached_actual
            record = {
                "schema_version": 1,
                "protocol_id": row["protocol_id"],
                "split": split,
                "row_id": row["row_id"],
                "root_id": row["root_id"],
                "orbit_id": row["orbit_id"],
                "stratum_id": row["stratum_id"],
                "lineage_seed": lineage_seed,
                "current_frame_key": row["current_frame_key"],
                "target_frame_key": row["target_frame_key"],
                "current_latent_path": _relative_path(current_path, root),
                "target_latent_path": _relative_path(target_path, root),
                "current_latent_sha256": sha256_file(current_path),
                "target_latent_sha256": sha256_file(target_path),
                "latent_shape": list(LATENT_SHAPE),
                "formal_history_context_path": _relative_path(hnull_path, root),
                "formal_history_context_sha256": hnull_sha,
                "actual_history_context_path": _relative_path(actual_path, root),
                "actual_history_context_sha256": actual_sha,
                "history_context_shape": list(HISTORY_CONTEXT_SHAPE),
                "visual_condition_id": VISUAL_CONDITION_ID,
                "render_resolution": SOURCE_RENDER_RESOLUTION,
                "latent_cache_dtype": FEATURE_CACHE_DTYPE,
                "latent_cache_round_trip_exact": True,
                "history_context_cache_dtype": "float32",
                "scoring_dtype": LOSS_COMPUTE_DTYPE,
            }
            validate_feature_record(record)
            feature_rows.append(record)

    expected = len(rows) * len(runtime_sources.predictors)
    if len(feature_rows) != expected:
        raise FeatureContractError("feature row fixed denominator differs")
    feature_path = data_paths(root)["features"] / f"{split}.jsonl"
    write_jsonl(feature_path, feature_rows, overwrite=overwrite)
    receipt = {
        "schema_version": 1,
        "protocol_id": rows[0]["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(
            load_config(root / "config" / "experiment.json")
        ),
        "split": split,
        "roots": len(roots),
        "symbolic_rows": len(rows),
        "feature_rows": len(feature_rows),
        "unique_frames": len(requests),
        "renderer_identity": renderer_receipt,
        "encoder_identity": encoder_receipt,
        "source_identities": runtime_sources.identities(),
        "rgb_content_set_sha256": sha256_bytes(
            canonical_json_bytes(dict(sorted(rgb_sha256_by_frame.items())))
        ),
        "latent_content_set_sha256": sha256_bytes(
            canonical_json_bytes(
                {
                    frame_key: sha256_file(latent_root / f"{frame_key}.npy")
                    for frame_key in sorted(latent_by_frame)
                }
            )
        ),
        "float32_to_registered_float16_mse": {
            "mean": float(np.mean(quantization_error)),
            "maximum": float(np.max(quantization_error)),
        },
        "h_null": hnull_receipts,
        "root_manifest_sha256": sha256_file(data_paths(root)["roots"] / f"{split}.jsonl"),
        "context_manifest_sha256": sha256_file(data_paths(root)["contexts"] / f"{split}.jsonl"),
        "frame_manifest_sha256": sha256_file(data_paths(root)["frames"] / f"{split}.jsonl"),
        "feature_manifest_path": _relative_path(feature_path, root),
        "feature_manifest_sha256": sha256_file(feature_path),
        "symbolic_split_receipt_path": _relative_path(Path(symbolic_receipt["receipt_path"]), root),
        "symbolic_split_receipt_sha256": symbolic_receipt["receipt_sha256"],
        "confirmation_unlock_receipt_sha256": symbolic_receipt[
            "confirmation_unlock_receipt_sha256"
        ],
    }
    write_json(
        data_paths(root)["audits"] / f"feature_cache_{split}.json",
        receipt,
        overwrite=overwrite,
    )
    for bound in runtime_sources.predictors.values():
        assert_frozen(bound.model, expected_state_sha256=bound.identity.state_sha256)
    return receipt


def load_feature_cache_receipt(
    *,
    split: str,
    base: str | Path,
    runtime_sources: BoundRuntimeSources | None = None,
) -> dict[str, Any]:
    """Bind a cached split to its scientific config, manifests, and sources."""

    root = Path(base).resolve()
    config = load_config(root / "config" / "experiment.json")
    source = data_paths(root)["audits"] / f"feature_cache_{split}.json"
    value = read_json(source)
    if not isinstance(value, Mapping):
        raise FeatureContractError("feature-cache receipt must be a JSON object")
    feature_path = data_paths(root)["features"] / f"{split}.jsonl"
    symbolic_receipt = load_symbolic_split_receipt(split, base=root)
    required = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "split": split,
        "roots": root_count(config, split),
        "symbolic_rows": root_count(config, split) * 32,
        "feature_rows": root_count(config, split) * 32 * len(LINEAGE_TO_PROBE),
        "root_manifest_sha256": sha256_file(data_paths(root)["roots"] / f"{split}.jsonl"),
        "context_manifest_sha256": sha256_file(data_paths(root)["contexts"] / f"{split}.jsonl"),
        "frame_manifest_sha256": sha256_file(data_paths(root)["frames"] / f"{split}.jsonl"),
        "feature_manifest_path": _relative_path(feature_path, root),
        "feature_manifest_sha256": sha256_file(feature_path),
        "symbolic_split_receipt_path": _relative_path(Path(symbolic_receipt["receipt_path"]), root),
        "symbolic_split_receipt_sha256": symbolic_receipt["receipt_sha256"],
        "confirmation_unlock_receipt_sha256": symbolic_receipt[
            "confirmation_unlock_receipt_sha256"
        ],
    }
    for key, expected in required.items():
        if value.get(key) != expected:
            raise FeatureContractError(f"feature-cache receipt differs at {key}")
    renderer = value.get("renderer_identity")
    encoder = value.get("encoder_identity")
    if not isinstance(renderer, Mapping) or not isinstance(encoder, Mapping):
        raise FeatureContractError("feature-cache receipt lacks source factories")
    validate_renderer_identity(renderer)
    validate_encoder_identity(encoder)
    source_identities = value.get("source_identities")
    if not isinstance(source_identities, Mapping):
        raise FeatureContractError("feature-cache receipt lacks frozen source identities")
    if runtime_sources is not None and source_identities != runtime_sources.identities():
        raise FeatureContractError("feature cache was built with another frozen source grid")
    result = dict(value)
    result["receipt_path"] = str(source)
    result["receipt_sha256"] = sha256_file(source)
    return result


class FeatureStore:
    """Strict feature-backed provider for complete-root training batches."""

    def __init__(
        self,
        *,
        split: str,
        base: str | Path,
        runtime_sources: BoundRuntimeSources | None = None,
    ) -> None:
        self.root = Path(base).resolve()
        self.receipt = load_feature_cache_receipt(
            split=split,
            base=self.root,
            runtime_sources=runtime_sources,
        )
        roots = load_root_manifest(split, base=self.root)
        rows = load_context_rows(split, base=self.root, roots=roots)
        self.rows_by_root = context_bundles_by_root(rows)
        records_path = data_paths(self.root)["features"] / f"{split}.jsonl"
        if not records_path.is_file():
            raise FeatureContractError(f"feature manifest is missing: {records_path}")
        from .data import load_feature_records

        records = load_feature_records(split, base=self.root)
        self.records: dict[tuple[str, int], Mapping[str, Any]] = {}
        symbolic_by_id = {str(row["row_id"]): row for row in rows}
        tensor_identities_by_row: dict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
        lineages_by_row: dict[str, set[int]] = defaultdict(set)
        for record in records:
            row_id = str(record["row_id"])
            symbolic = symbolic_by_id.get(row_id)
            if symbolic is None:
                raise FeatureContractError("feature record has no canonical symbolic row")
            for field in (
                "split",
                "root_id",
                "orbit_id",
                "stratum_id",
                "current_frame_key",
                "target_frame_key",
            ):
                if record.get(field) != symbolic.get(field):
                    raise FeatureContractError(f"feature/symbolic identity differs at {field}")
            lineage_seed = int(record["lineage_seed"])
            key = (row_id, lineage_seed)
            self.records[key] = record
            lineages_by_row[row_id].add(lineage_seed)
            tensor_identities_by_row[row_id].add(
                (
                    str(record["current_latent_path"]),
                    str(record["current_latent_sha256"]),
                    str(record["target_latent_path"]),
                    str(record["target_latent_sha256"]),
                )
            )
        expected = len(rows) * 3
        if len(self.records) != expected:
            raise FeatureContractError("feature manifest fixed denominator differs")
        expected_lineages = set(LINEAGE_TO_PROBE)
        if set(lineages_by_row) != set(symbolic_by_id) or any(
            lineages != expected_lineages for lineages in lineages_by_row.values()
        ):
            raise FeatureContractError("feature row lineage grid differs")
        if any(len(values) != 1 for values in tensor_identities_by_row.values()):
            raise FeatureContractError("lineages disagree on current/target latent identity")
        self._array_cache: OrderedDict[tuple[str, str, tuple[int, ...], str], np.ndarray] = (
            OrderedDict()
        )
        self._array_cache_limit = 4096

    def _array(
        self,
        record: Mapping[str, Any],
        prefix: str,
        *,
        shape: tuple[int, ...],
        dtype: np.dtype[Any],
    ) -> np.ndarray:
        cache_key = (
            str(record[f"{prefix}_path"]),
            str(record[f"{prefix}_sha256"]),
            shape,
            dtype.str,
        )
        cached = self._array_cache.get(cache_key)
        if cached is not None:
            self._array_cache.move_to_end(cache_key)
            return cached
        value = _load_cached_array(
            record[f"{prefix}_path"],
            root=self.root,
            expected_sha256=str(record[f"{prefix}_sha256"]),
            shape=shape,
            dtype=dtype,
        )
        self._array_cache[cache_key] = value
        self._array_cache.move_to_end(cache_key)
        while len(self._array_cache) > self._array_cache_limit:
            self._array_cache.popitem(last=False)
        return value

    def batch(self, root_ids: Sequence[str], *, lineage_seed: int) -> TrainingBatch:
        materialized = self.evaluation_batch(
            root_ids,
            lineage_seed=lineage_seed,
            include_actual_history=False,
        )
        symbolic = materialized["rows"]
        structure = materialized["structure"]
        current = materialized["current_latent"]
        target = materialized["target_latent"]
        return TrainingBatch(
            row_root_ids=tuple(str(row["root_id"]) for row in symbolic),
            current_latent=torch.as_tensor(current),
            target_latent=torch.as_tensor(target),
            action=torch.as_tensor(
                [int(row["action_index"]) for row in symbolic], dtype=torch.long
            ),
            gold_rule_index=torch.as_tensor(
                [int(str(row["rule_id"])[1:]) for row in symbolic], dtype=torch.long
            ),
            row_factor=torch.as_tensor(structure["row_factor"], dtype=torch.long),
            counterfactual_pairs=torch.as_tensor(
                structure["counterfactual_pairs"], dtype=torch.long
            ),
            counterfactual_pair_factor=torch.as_tensor(
                structure["counterfactual_pair_factor"], dtype=torch.long
            ),
            neutral_pairs=torch.as_tensor(structure["neutral_pairs"], dtype=torch.long),
            neutral_mask=torch.as_tensor(structure["neutral_mask"], dtype=torch.bool),
            absolute_mask=torch.ones(len(symbolic), dtype=torch.bool),
        )

    def evaluation_batch(
        self,
        root_ids: Sequence[str],
        *,
        lineage_seed: int,
        include_actual_history: bool = True,
    ) -> dict[str, Any]:
        """Load canonical rows and their verified tensors for one lineage."""

        canonical = tuple(str(value) for value in root_ids)
        if not canonical or len(set(canonical)) != len(canonical):
            raise FeatureContractError("feature batch roots must be unique")
        selected_rows: list[Mapping[str, Any]] = []
        for root_id in canonical:
            if root_id not in self.rows_by_root:
                raise FeatureContractError(f"unknown feature root: {root_id}")
            selected_rows.extend(self.rows_by_root[root_id])
        structure = training_structure_from_bundles(selected_rows)
        symbolic = list(structure["rows"])
        current: list[np.ndarray] = []
        target: list[np.ndarray] = []
        actual_history: list[np.ndarray] = []
        for row in symbolic:
            record = self.records.get((str(row["row_id"]), int(lineage_seed)))
            if record is None:
                raise FeatureContractError("feature row/lineage is missing")
            current.append(
                self._array(
                    record,
                    "current_latent",
                    shape=LATENT_SHAPE,
                    dtype=np.dtype(np.float16),
                )
            )
            target.append(
                self._array(
                    record,
                    "target_latent",
                    shape=LATENT_SHAPE,
                    dtype=np.dtype(np.float16),
                )
            )
            if include_actual_history:
                actual_history.append(
                    self._array(
                        record,
                        "actual_history_context",
                        shape=HISTORY_CONTEXT_SHAPE,
                        dtype=np.dtype(np.float32),
                    )
                )
        return {
            "rows": symbolic,
            "structure": structure,
            "current_latent": np.stack(current),
            "target_latent": np.stack(target),
            "actual_history_context": (
                None if not include_actual_history else np.stack(actual_history)
            ),
        }

    def provider(self, *, lineage_seed: int) -> Callable[[tuple[str, ...]], TrainingBatch]:
        return lambda root_ids: self.batch(root_ids, lineage_seed=lineage_seed)


def feature_record_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Small deterministic summary used by reports and tests."""

    by_lineage: dict[str, int] = defaultdict(int)
    roots: set[str] = set()
    for row in records:
        validate_feature_record(row)
        roots.add(str(row["root_id"]))
        by_lineage[str(int(row["lineage_seed"]))] += 1
    return {
        "rows": len(records),
        "roots": len(roots),
        "by_lineage": dict(sorted(by_lineage.items())),
    }
