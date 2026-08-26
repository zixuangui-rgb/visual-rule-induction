from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import (
    ARM_ID,
    ENDPOINTS,
    METRIC_ID,
    PROTOCOL_ID,
    ContractError,
    canonical_json_sha256,
    validate_config,
)


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _rows_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    payload = "".join(
        json.dumps(dict(row), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for row in rows
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def score_rows(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    validate_config(config)
    data = config["data"]
    expected_seeds = tuple(int(seed) for seed in data["model_seeds"])
    expected_root_count = int(data["confirmation_root_count"])
    expected_pairs_per_root = int(data["rule_sensitive_pairs_per_root"])
    expected_total = expected_root_count * expected_pairs_per_root * len(ENDPOINTS) * len(
        expected_seeds
    )
    if len(rows) != expected_total:
        raise ContractError(
            f"row count {len(rows)} differs from fixed denominator {expected_total}"
        )

    seen: set[tuple[str, str, int, str]] = set()
    roots_to_pairs: dict[str, set[str]] = defaultdict(set)
    paired_rows: dict[tuple[str, str, int], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    root_scores: dict[str, list[float]] = defaultdict(list)
    failures = 0
    ties = 0
    source_hashes: set[str] = set()
    receipt_hashes: set[str] = set()
    for index, row in enumerate(rows):
        if row.get("arm") != ARM_ID:
            raise ContractError(f"row {index} has the wrong arm")
        source_hash = row.get("source_npz_sha256")
        if not _valid_sha256(source_hash):
            raise ContractError(f"row {index} has an invalid source_npz_sha256")
        source_hashes.add(str(source_hash))
        receipt_hash = row.get("source_receipt_sha256")
        if not _valid_sha256(receipt_hash):
            raise ContractError(f"row {index} has an invalid source_receipt_sha256")
        receipt_hashes.add(str(receipt_hash))
        root_id = str(row.get("root_id", ""))
        pair_id = str(row.get("pair_id", ""))
        endpoint = row.get("endpoint")
        seed = row.get("model_seed")
        if not root_id or not pair_id:
            raise ContractError(f"row {index} has an empty identity")
        if endpoint not in ENDPOINTS or type(seed) is not int or seed not in expected_seeds:
            raise ContractError(f"row {index} has an invalid endpoint or seed")
        action = row.get("action")
        if not isinstance(action, str) or not action:
            raise ContractError(f"row {index} has an invalid action")
        for field in ("current_sha256", "own_target_sha256", "counterfactual_target_sha256"):
            if not _valid_sha256(row.get(field)):
                raise ContractError(f"row {index} has an invalid {field}")
        key = (root_id, pair_id, seed, endpoint)
        if key in seen:
            raise ContractError(f"duplicate row: {key}")
        seen.add(key)
        roots_to_pairs[root_id].add(pair_id)
        paired_rows[(root_id, pair_id, seed)][str(endpoint)] = row

        status = row.get("status")
        own = row.get("distance_to_own_target")
        counter = row.get("distance_to_counterfactual_target")
        correct = 0.0
        if status == "OK":
            if not _finite_nonnegative(own) or not _finite_nonnegative(counter):
                raise ContractError(f"OK row {key} has invalid distances")
            if not _valid_sha256(row.get("prediction_sha256")):
                raise ContractError(f"OK row {key} has an invalid prediction_sha256")
            if float(own) < float(counter):
                correct = 1.0
            elif float(own) == float(counter):
                ties += 1
        elif status == "MODEL_FAILURE":
            if own is not None or counter is not None or row.get("prediction_sha256") is not None:
                raise ContractError(f"MODEL_FAILURE row {key} must not carry a scored prediction")
            failures += 1
        else:
            raise ContractError(f"row {key} has an invalid status")
        root_scores[root_id].append(correct)

    if len(source_hashes) != 1:
        raise ContractError("rows must bind to exactly one source NPZ")
    if len(receipt_hashes) != 1:
        raise ContractError("rows must bind to exactly one source receipt")
    pair_prediction_tolerance = float(data["pair_prediction_max_abs_tolerance"])
    pair_current_tolerance = float(data["pair_current_max_abs_tolerance"])
    target_cross_tolerance = float(data["target_cross_match_max_abs_tolerance"])
    for pair_key, endpoints in paired_rows.items():
        if set(endpoints) != set(ENDPOINTS):
            raise ContractError(f"incomplete endpoint pair: {pair_key}")
        same = endpoints[ENDPOINTS[0]]
        cross = endpoints[ENDPOINTS[1]]
        if same["action"] != cross["action"]:
            raise ContractError(f"paired actions differ: {pair_key}")
        if same["status"] != cross["status"]:
            raise ContractError(f"paired statuses differ: {pair_key}")
        for field, tolerance in (
            ("paired_current_max_abs_difference", pair_current_tolerance),
            ("paired_target_cross_max_abs_difference", target_cross_tolerance),
        ):
            same_value = same.get(field)
            cross_value = cross.get(field)
            if not _finite_nonnegative(same_value) or not _finite_nonnegative(cross_value):
                raise ContractError(f"pair {pair_key} lacks {field}")
            if max(float(same_value), float(cross_value)) > tolerance:
                raise ContractError(f"pair {pair_key} violates {field}")
        if same["status"] == cross["status"] == "OK":
            same_difference = same.get("paired_prediction_max_abs_difference")
            cross_difference = cross.get("paired_prediction_max_abs_difference")
            if not _finite_nonnegative(same_difference) or not _finite_nonnegative(
                cross_difference
            ):
                raise ContractError(f"pair {pair_key} lacks prediction-pair validation")
            difference = max(
                float(same_difference),
                float(cross_difference),
            )
            if difference > pair_prediction_tolerance:
                raise ContractError(f"blind paired predictions differ: {pair_key}")
            same_correct = float(same["distance_to_own_target"]) < float(
                same["distance_to_counterfactual_target"]
            )
            cross_correct = float(cross["distance_to_own_target"]) < float(
                cross["distance_to_counterfactual_target"]
            )
            if same_correct and cross_correct:
                raise ContractError(
                    f"blind pair exceeds its counterfactual endpoint ceiling: {pair_key}"
                )

    if len(root_scores) != expected_root_count:
        raise ContractError("root count differs from the fixed denominator")
    expected_rows_per_root = expected_pairs_per_root * len(ENDPOINTS) * len(expected_seeds)
    root_values: dict[str, float] = {}
    for root_id in sorted(root_scores):
        if len(roots_to_pairs[root_id]) != expected_pairs_per_root:
            raise ContractError(f"root {root_id} has the wrong pair count")
        values = root_scores[root_id]
        if len(values) != expected_rows_per_root:
            raise ContractError(f"root {root_id} has an incomplete row grid")
        root_values[root_id] = float(np.mean(np.asarray(values, dtype=np.float64)))

    ordered_values = np.asarray(
        [root_values[root] for root in sorted(root_values)], dtype=np.float64
    )
    point = float(np.mean(ordered_values))
    lower, upper = _bootstrap_interval(
        ordered_values,
        int(config["metric"]["bootstrap_resamples"]),
        int(config["metric"]["bootstrap_seed"]),
    )
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "status": "VALID",
        "arm_id": ARM_ID,
        "metric_id": METRIC_ID,
        "point_estimate": point,
        "root_first_bootstrap_95_interval": [lower, upper],
        "root_count": expected_root_count,
        "pair_count": expected_root_count * expected_pairs_per_root,
        "row_count": expected_total,
        "model_failure_count": failures,
        "tie_count": ties,
        "root_values": root_values,
        "canonical_rows_sha256": _rows_sha256(rows),
        "source_npz_sha256": next(iter(source_hashes)),
        "source_receipt_sha256": next(iter(receipt_hashes)),
        "config_sha256": canonical_json_sha256(config),
    }


def _finite_nonnegative(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) >= 0
    )


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _bootstrap_interval(values: np.ndarray, resamples: int, seed: int) -> tuple[float, float]:
    generator = np.random.default_rng(seed)
    count = int(values.shape[0])
    indices = generator.integers(0, count, size=(resamples, count), endpoint=False)
    means = values[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def write_score(path: str | Path, value: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(dict(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
