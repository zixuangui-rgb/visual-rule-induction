from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .contracts import (
    ARM_ID,
    ENDPOINTS,
    STATUSES,
    ContractError,
    canonical_json_sha256,
    load_source_receipt,
    validate_config,
)


REQUIRED_ARRAYS = {
    "root_id",
    "pair_id",
    "model_seed",
    "endpoint",
    "action",
    "status",
    "current",
    "prediction",
    "own_target",
    "counterfactual_target",
}


def _text(value: Any, field: str) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    result = str(value)
    if not result:
        raise ContractError(f"{field} cannot be empty")
    return result


def _tensor_sha256(array: np.ndarray) -> str:
    normalized = np.ascontiguousarray(array.astype("<f4", copy=False))
    return hashlib.sha256(normalized.tobytes(order="C")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _max_abs(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))


def _mse(left: np.ndarray, right: np.ndarray) -> float:
    delta = left.astype(np.float64) - right.astype(np.float64)
    return float(np.mean(delta * delta))


def canonicalize_npz(
    source: str | Path,
    receipt_path: str | Path,
    destination: str | Path | None,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    validate_config(config)
    try:
        bundle = np.load(Path(source), allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ContractError(f"cannot read NPZ: {source}") from exc
    with bundle:
        missing = REQUIRED_ARRAYS - set(bundle.files)
        if missing:
            raise ContractError(f"NPZ is missing arrays: {sorted(missing)}")
        arrays = {name: bundle[name] for name in REQUIRED_ARRAYS}

    count = int(arrays["root_id"].shape[0])
    if count < 1:
        raise ContractError("NPZ contains no rows")
    for name, array in arrays.items():
        if array.ndim < 1 or array.shape[0] != count:
            raise ContractError(f"{name} has an inconsistent leading dimension")
    if not np.issubdtype(arrays["model_seed"].dtype, np.integer):
        raise ContractError("model_seed must use an integer dtype")

    tensor_names = ("current", "prediction", "own_target", "counterfactual_target")
    tensor_shape = arrays["current"].shape
    if len(tensor_shape) < 2:
        raise ContractError("latent tensors must have shape [N, ...]")
    for name in tensor_names:
        array = arrays[name]
        if array.shape != tensor_shape or not np.issubdtype(array.dtype, np.floating):
            raise ContractError(f"{name} must be a floating tensor with shape {tensor_shape}")

    source_sha256 = _file_sha256(Path(source))
    source_receipt, receipt_artifacts = load_source_receipt(
        receipt_path, config, source_sha256
    )
    source_receipt_sha256 = canonical_json_sha256(source_receipt)
    rows: list[dict[str, Any]] = []
    raw_by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for index in range(count):
        root_id = _text(arrays["root_id"][index], "root_id")
        pair_id = _text(arrays["pair_id"][index], "pair_id")
        endpoint = _text(arrays["endpoint"][index], "endpoint")
        action = _text(arrays["action"][index], "action")
        status = _text(arrays["status"][index], "status")
        try:
            model_seed = int(arrays["model_seed"][index])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ContractError("model_seed must be an integer") from exc
        if endpoint not in ENDPOINTS:
            raise ContractError(f"invalid endpoint: {endpoint}")
        if status not in STATUSES:
            raise ContractError(f"invalid status: {status}")

        current = np.asarray(arrays["current"][index])
        prediction = np.asarray(arrays["prediction"][index])
        own_target = np.asarray(arrays["own_target"][index])
        counter_target = np.asarray(arrays["counterfactual_target"][index])
        if not np.isfinite(current).all():
            raise ContractError("current contains non-finite values")
        if not np.isfinite(own_target).all() or not np.isfinite(counter_target).all():
            raise ContractError("targets contain non-finite values")
        prediction_finite = bool(np.isfinite(prediction).all())
        if status == "OK" and not prediction_finite:
            raise ContractError("OK prediction contains non-finite values")

        key = (root_id, pair_id, model_seed, endpoint)
        if key in raw_by_key:
            raise ContractError(f"duplicate row: {key}")
        raw_by_key[key] = {
            "action": action,
            "status": status,
            "current": current,
            "prediction": prediction,
            "own_target": own_target,
            "counter_target": counter_target,
        }
        scored_prediction = status == "OK"
        rows.append(
            {
                "arm": ARM_ID,
                "source_npz_sha256": source_sha256,
                "source_receipt_sha256": source_receipt_sha256,
                "root_id": root_id,
                "pair_id": pair_id,
                "model_seed": model_seed,
                "endpoint": endpoint,
                "action": action,
                "status": status,
                "current_sha256": _tensor_sha256(current),
                "prediction_sha256": _tensor_sha256(prediction) if scored_prediction else None,
                "own_target_sha256": _tensor_sha256(own_target),
                "counterfactual_target_sha256": _tensor_sha256(counter_target),
                "distance_to_own_target": _mse(prediction, own_target)
                if scored_prediction
                else None,
                "distance_to_counterfactual_target": _mse(prediction, counter_target)
                if scored_prediction
                else None,
                "paired_prediction_max_abs_difference": None,
                "paired_current_max_abs_difference": None,
                "paired_target_cross_max_abs_difference": None,
            }
        )

    row_index = {
        (row["root_id"], row["pair_id"], row["model_seed"], row["endpoint"]): row
        for row in rows
    }
    data = config["data"]
    for root_id, pair_id, model_seed, endpoint in tuple(raw_by_key):
        opposite = ENDPOINTS[1] if endpoint == ENDPOINTS[0] else ENDPOINTS[0]
        key = (root_id, pair_id, model_seed, endpoint)
        opposite_key = (root_id, pair_id, model_seed, opposite)
        if opposite_key not in raw_by_key:
            raise ContractError(f"missing paired endpoint for {key}")
        left = raw_by_key[key]
        right = raw_by_key[opposite_key]
        if left["action"] != right["action"]:
            raise ContractError(f"paired actions differ for {key}")
        if left["status"] != right["status"]:
            raise ContractError(f"paired statuses differ for {key}")
        current_difference = _max_abs(left["current"], right["current"])
        if current_difference > float(data["pair_current_max_abs_tolerance"]):
            raise ContractError(f"paired current latents differ for {key}")
        target_difference = _max_abs(left["own_target"], right["counter_target"])
        if target_difference > float(data["target_cross_match_max_abs_tolerance"]):
            raise ContractError(f"own/counterfactual targets do not cross-match for {key}")
        if _mse(left["own_target"], left["counter_target"]) < float(
            data["target_minimum_mse_separation"]
        ):
            raise ContractError(f"paired targets are not rule-sensitive for {key}")
        if left["status"] == right["status"] == "OK":
            difference = _max_abs(left["prediction"], right["prediction"])
            if difference > float(data["pair_prediction_max_abs_tolerance"]):
                raise ContractError(f"blind paired predictions differ for {key}")
            row_index[key]["paired_prediction_max_abs_difference"] = difference
        row_index[key]["paired_current_max_abs_difference"] = current_difference
        row_index[key]["paired_target_cross_max_abs_difference"] = target_difference

    queries: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for key, value in raw_by_key.items():
        root_id, pair_id, _model_seed, endpoint = key
        queries.setdefault((root_id, pair_id, endpoint), []).append(value)
    for query_key, seed_rows in queries.items():
        reference = seed_rows[0]
        for candidate in seed_rows[1:]:
            if candidate["action"] != reference["action"]:
                raise ContractError(f"actions differ across model seeds for {query_key}")
            for field, tolerance_field in (
                ("current", "pair_current_max_abs_tolerance"),
                ("own_target", "target_cross_match_max_abs_tolerance"),
                ("counter_target", "target_cross_match_max_abs_tolerance"),
            ):
                if _max_abs(candidate[field], reference[field]) > float(data[tolerance_field]):
                    raise ContractError(f"{field} differs across model seeds for {query_key}")

    _validate_data_manifest(
        receipt_artifacts["data_manifest"], raw_by_key, config
    )
    if destination is not None:
        output = Path(destination)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    return rows


def _validate_data_manifest(
    path: Path,
    raw_by_key: Mapping[tuple[str, str, int, str], Mapping[str, Any]],
    config: Mapping[str, Any],
) -> None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError("cannot read the bound data manifest") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ContractError("data manifest schema is invalid")
    data = config["data"]
    if value.get("environment_protocol") != data["environment_protocol"]:
        raise ContractError("data manifest environment changed")
    if value.get("split") != "confirmation":
        raise ContractError("data manifest split changed")
    records = value.get("roots")
    if not isinstance(records, list) or len(records) != data["confirmation_root_count"]:
        raise ContractError("data manifest root count changed")

    manifest_pairs: set[tuple[str, str]] = set()
    root_ids: set[str] = set()
    orbit_ids: set[str] = set()
    topology_hashes: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ContractError("data manifest root record is invalid")
        root_id = record.get("root_id")
        orbit_id = record.get("orbit_id")
        topology_sha256 = record.get("canonical_topology_sha256")
        pair_ids = record.get("pair_ids")
        if not isinstance(root_id, str) or not root_id:
            raise ContractError("data manifest root_id is invalid")
        if not isinstance(orbit_id, str) or not orbit_id:
            raise ContractError("data manifest orbit_id is invalid")
        if not _is_sha256(topology_sha256):
            raise ContractError("data manifest topology hash is invalid")
        if root_id in root_ids or orbit_id in orbit_ids or topology_sha256 in topology_hashes:
            raise ContractError("data manifest repeats a root, orbit, or canonical topology")
        root_ids.add(root_id)
        orbit_ids.add(orbit_id)
        topology_hashes.add(str(topology_sha256))
        if (
            not isinstance(pair_ids, list)
            or len(pair_ids) != data["rule_sensitive_pairs_per_root"]
            or len(set(pair_ids)) != len(pair_ids)
            or any(not isinstance(pair_id, str) or not pair_id for pair_id in pair_ids)
        ):
            raise ContractError(f"data manifest pair grid is invalid for {root_id}")
        manifest_pairs.update((root_id, pair_id) for pair_id in pair_ids)

    raw_pairs = {(root_id, pair_id) for root_id, pair_id, _seed, _endpoint in raw_by_key}
    if raw_pairs != manifest_pairs:
        raise ContractError("raw rows differ from the bound data manifest")


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return value == value.lower()


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ContractError(f"cannot read rows: {path}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContractError(f"invalid JSON on line {line_number}") from exc
        if not isinstance(value, dict):
            raise ContractError(f"row {line_number} is not an object")
        for field in ("distance_to_own_target", "distance_to_counterfactual_target"):
            item = value.get(field)
            if item is not None and (
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(float(item))
                or float(item) < 0
            ):
                raise ContractError(f"row {line_number} has invalid {field}")
        rows.append(value)
    return rows
