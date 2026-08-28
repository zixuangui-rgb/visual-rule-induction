from __future__ import annotations

import itertools
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from .alignment import audit_bundle
from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    sha256_file,
    unique_by,
    write_json,
)
from .config import EXPECTED_PATHS, load_config
from .dsl import parse_artifact, rule_for_artifact
from .inference import extract_answer
from .panel import PANEL_MANIFEST, PRIVATE_INDEX, PUBLIC_REQUESTS, audit_panel


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ContractError("cannot take a quantile of an empty sequence")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def _bootstrap_mean(
    values: Sequence[float], *, resamples: int, seed: int
) -> dict[str, float]:
    if not values or resamples <= 0:
        raise ContractError("bootstrap requires values and a positive resample count")
    rng = random.Random(seed)
    draws = [
        mean(rng.choice(values) for _ in range(len(values)))
        for _ in range(resamples)
    ]
    return {
        "estimate": mean(values),
        "ci95_low": _quantile(draws, 0.025),
        "ci95_high": _quantile(draws, 0.975),
    }


def score_records(
    label_rows: Sequence[Mapping[str, Any]],
    response_rows: Sequence[Mapping[str, Any]],
    path_ids: Sequence[str],
    *,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 2026080421,
    allow_mock: bool = False,
) -> dict[str, Any]:
    """Score a complete paired panel without assuming a serving backend.

    This lower-level function is useful for scorer sanity tests. Formal package
    runs must use :func:`score_panel`, which verifies the frozen panel, private
    join, model run metadata and bundled labels before calling this function.
    """

    if not path_ids or len(set(path_ids)) != len(path_ids):
        raise ContractError("path_ids must be a non-empty unique sequence")
    if any(path_id not in EXPECTED_PATHS for path_id in path_ids):
        raise ContractError("path_ids contain an unregistered J4C path")
    labels = unique_by(label_rows, "sample_id", label="score labels")
    expected = {(sample_id, path_id) for sample_id in labels for path_id in path_ids}
    responses: dict[tuple[str, str], Mapping[str, Any]] = {}
    request_ids: set[str] = set()
    for row in response_rows:
        required = {
            "schema_version",
            "request_id",
            "sample_id",
            "root_id",
            "path_id",
            "raw_text",
            "answer_text",
            "runtime_error",
            "truncated",
        }
        if not required.issubset(row):
            raise ContractError("response row is missing registered fields")
        request_id = row.get("request_id")
        sample_id = row.get("sample_id")
        path_id = row.get("path_id")
        if (
            row.get("schema_version") != 1
            or not isinstance(request_id, str)
            or not request_id
            or request_id in request_ids
            or not isinstance(sample_id, str)
            or not isinstance(path_id, str)
            or not isinstance(row.get("raw_text"), str)
            or not isinstance(row.get("answer_text"), str)
            or not isinstance(row.get("truncated"), bool)
            or row.get("runtime_error") is not None
            and not isinstance(row.get("runtime_error"), str)
        ):
            raise ContractError("response schema or identity differs")
        request_ids.add(request_id)
        mock = row.get("mock", False)
        if not isinstance(mock, bool):
            raise ContractError("response mock flag must be boolean when present")
        if mock and not allow_mock:
            raise ContractError("formal scoring refuses mock responses")
        key = sample_id, path_id
        if key in responses:
            raise ContractError(f"duplicate response pair: {key}")
        responses[key] = row
    if set(responses) != expected:
        raise ContractError("response panel is incomplete or contains extra pairs")

    scored: list[dict[str, Any]] = []
    for sample_id, path_id in sorted(expected):
        label = labels[sample_id]
        row = responses[(sample_id, path_id)]
        root_id = label.get("root_id")
        if not isinstance(root_id, str) or row.get("root_id") != root_id:
            raise ContractError(f"response root identity differs for {sample_id}/{path_id}")
        runtime_error = row.get("runtime_error")
        if runtime_error not in {None, ""}:
            raise ContractError(
                f"infrastructure response requires completion: {sample_id}/{path_id}"
            )
        answer = row.get("answer_text")
        parsed: dict[str, str] | None = None
        if row.get("truncated") is not True:
            try:
                parsed = parse_artifact(answer)
            except ContractError:
                parsed = None
        gold = label.get("gold_artifact")
        gold_rule_id = label.get("gold_rule_id")
        if (
            not isinstance(gold, Mapping)
            or not isinstance(gold_rule_id, str)
            or rule_for_artifact(gold) != gold_rule_id
        ):
            raise ContractError(f"gold artifact differs for {sample_id}")
        prediction = rule_for_artifact(parsed) if parsed is not None else "invalid"
        scored.append(
            {
                "sample_id": sample_id,
                "root_id": root_id,
                "path_id": path_id,
                "parsed": parsed is not None,
                "full_exact": parsed == gold,
                "mapping_exact": parsed is not None
                and parsed["switch_mapping"] == gold.get("switch_mapping"),
                "response_exact": parsed is not None
                and parsed["door_response"] == gold.get("door_response"),
                "gold_rule_id": gold_rule_id,
                "prediction": prediction,
                "truncated": bool(row["truncated"]),
            }
        )

    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_path_root: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in scored:
        path_id = str(row["path_id"])
        by_path[path_id].append(row)
        by_path_root[path_id][str(row["root_id"])].append(
            float(bool(row["full_exact"]))
        )

    path_reports: dict[str, Any] = {}
    root_scores: dict[str, dict[str, float]] = {}
    for path_index, path_id in enumerate(path_ids):
        rows = by_path[path_id]
        roots = {
            root_id: mean(values)
            for root_id, values in by_path_root[path_id].items()
        }
        root_scores[path_id] = roots
        root_interval = _bootstrap_mean(
            list(roots.values()),
            resamples=bootstrap_resamples,
            seed=bootstrap_seed + path_index,
        )
        confusion: dict[str, dict[str, int]] = {}
        for gold_rule in ("C0", "C1", "C2", "C3"):
            subset = [row for row in rows if row["gold_rule_id"] == gold_rule]
            confusion[gold_rule] = dict(
                sorted(Counter(str(row["prediction"]) for row in subset).items())
            )
        path_reports[path_id] = {
            "responses": len(rows),
            "roots": len(roots),
            "root_macro_full_rule_exact": root_interval,
            "sample_full_rule_exact": mean(float(bool(row["full_exact"])) for row in rows),
            "mapping_exact": mean(float(bool(row["mapping_exact"])) for row in rows),
            "door_response_exact": mean(
                float(bool(row["response_exact"])) for row in rows
            ),
            "parse_rate": mean(float(bool(row["parsed"])) for row in rows),
            "truncation_rate": mean(float(bool(row["truncated"])) for row in rows),
            "exact_given_parsed": (
                mean(
                    float(bool(row["full_exact"]))
                    for row in rows
                    if row["parsed"]
                )
                if any(row["parsed"] for row in rows)
                else None
            ),
            "prediction_distribution": dict(
                sorted(Counter(str(row["prediction"]) for row in rows).items())
            ),
            "confusion_by_gold_rule": confusion,
        }

    paired: dict[str, Any] = {}
    for pair_index, (left, right) in enumerate(itertools.combinations(path_ids, 2)):
        if set(root_scores[left]) != set(root_scores[right]):
            raise ContractError("path root sets differ during paired scoring")
        differences = [
            root_scores[right][root] - root_scores[left][root]
            for root in sorted(root_scores[left])
        ]
        paired[f"{right}_minus_{left}"] = _bootstrap_mean(
            differences,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed + 100 + pair_index,
        )

    return {
        "independent_unit": "root_id",
        "samples": len(labels),
        "paths": path_reports,
        "paired_root_differences": paired,
        "performance_gate": None,
    }


def _nonnegative_number(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value < 0
    ):
        raise ContractError(f"{label} must be a non-negative number")
    return float(value)


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{label} must be a non-negative integer")
    return value


def _optional_nonnegative_int(value: Any, label: str) -> int | None:
    return None if value is None else _nonnegative_int(value, label)


def _optional_nonnegative_number(value: Any, label: str) -> float | None:
    return None if value is None else _nonnegative_number(value, label)


def _available_mean(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return mean(values) if values else None


def score_panel(
    panel_dir: str | Path,
    response_path: str | Path,
    run_meta_path: str | Path,
    output_path: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    audit_bundle(base=root)
    panel = Path(panel_dir)
    audit_panel(panel, base=root)
    responses_file = Path(response_path)
    output = Path(output_path)
    if output.exists():
        raise ContractError("refusing to overwrite an existing score report")

    requests = unique_by(
        read_jsonl(panel / PUBLIC_REQUESTS), "request_id", label="public requests"
    )
    index = unique_by(
        read_jsonl(panel / PRIVATE_INDEX), "request_id", label="private request index"
    )
    responses = unique_by(
        read_jsonl(responses_file), "request_id", label="model responses"
    )
    if set(requests) != set(index) or set(requests) != set(responses):
        raise ContractError("request/index/response identity sets differ")

    run_meta = read_json(run_meta_path)
    formal = config["formal_run"]
    expected_meta = {
        "protocol_id": config["protocol_id"],
        "model_binding": formal["model_binding"],
        "generation_profile": formal["generation_profile"],
        "config_sha256": sha256_file(root / "config/experiment.json"),
        "panel_manifest_sha256": sha256_file(panel / PANEL_MANIFEST),
        "requests_sha256": sha256_file(panel / PUBLIC_REQUESTS),
        "responses_sha256": sha256_file(responses_file),
        "rows": len(responses),
    }
    if not isinstance(run_meta, Mapping) or run_meta.get("schema_version") != 1:
        raise ContractError("run metadata schema differs")
    for field, expected in expected_meta.items():
        if canonical_json(run_meta.get(field)) != canonical_json(expected):
            raise ContractError(f"run metadata differs: {field}")
    runtime_errors = run_meta.get("runtime_errors")
    if (
        not isinstance(run_meta.get("backend_id"), str)
        or not run_meta["backend_id"]
        or run_meta.get("request_seed_applied") is not True
        or isinstance(runtime_errors, bool)
        or not isinstance(runtime_errors, int)
        or runtime_errors != 0
        or run_meta.get("mock") is not False
        or run_meta.get("performance_gate") is not None
    ):
        raise ContractError("run metadata backend, error, mock or gate contract differs")

    joined: list[dict[str, Any]] = []
    cost_rows: dict[str, list[dict[str, float | int | None]]] = defaultdict(list)
    for request_id in sorted(requests):
        request = requests[request_id]
        private = index[request_id]
        response = responses[request_id]
        required = {
            "schema_version",
            "request_id",
            "input_sha256",
            "request_seed",
            "raw_text",
            "answer_text",
            "runtime_error",
            "truncated",
            "input_tokens",
            "output_tokens",
            "image_count",
            "latency_seconds",
            "mock",
        }
        if not required.issubset(response):
            raise ContractError(f"response is missing fields: {request_id}")
        if (
            response.get("schema_version") != 1
            or response.get("input_sha256") != request["input_sha256"]
            or response.get("input_sha256") != private["input_sha256"]
            or response.get("request_seed") != request["request_seed"]
            or response.get("request_seed") != private["request_seed"]
            or not isinstance(response.get("raw_text"), str)
            or not isinstance(response.get("answer_text"), str)
            or not isinstance(response.get("truncated"), bool)
            or not isinstance(response.get("mock"), bool)
            or response.get("mock") is not False
        ):
            raise ContractError(f"response identity or strict flags differ: {request_id}")
        runtime_error = response.get("runtime_error")
        if runtime_error not in {None, ""}:
            raise ContractError(f"infrastructure response requires completion: {request_id}")
        expected_answer = extract_answer(response["raw_text"], thinking=True)
        if response["answer_text"] != expected_answer:
            raise ContractError(f"answer extraction differs: {request_id}")
        input_tokens = _optional_nonnegative_int(
            response["input_tokens"], f"{request_id}.input_tokens"
        )
        output_tokens = _nonnegative_int(
            response["output_tokens"], f"{request_id}.output_tokens"
        )
        image_count = _nonnegative_int(
            response["image_count"], f"{request_id}.image_count"
        )
        latency = _optional_nonnegative_number(
            response["latency_seconds"], f"{request_id}.latency_seconds"
        )
        expected_images = len(request["model_input"]["ordered_image_assets"])
        max_new_tokens = int(formal["generation_profile"]["max_new_tokens"])
        expected_truncated = output_tokens >= max_new_tokens
        if (
            (input_tokens is not None and input_tokens <= 0)
            or image_count != expected_images
            or output_tokens > max_new_tokens
            or response["truncated"] is not expected_truncated
        ):
            raise ContractError(f"response token/image/truncation metadata differs: {request_id}")
        path_id = str(private["path_id"])
        cost_rows[path_id].append(
            {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "image_count": image_count,
                "latency_seconds": latency,
            }
        )
        joined.append(
            {
                "schema_version": 1,
                "request_id": request_id,
                "sample_id": private["sample_id"],
                "root_id": private["root_id"],
                "path_id": path_id,
                "raw_text": response["raw_text"],
                "answer_text": response["answer_text"],
                "runtime_error": None,
                "truncated": response["truncated"],
                "mock": False,
            }
        )

    labels = read_jsonl(root / "data/scorer_only/labels.jsonl")
    scored = score_records(
        labels,
        joined,
        formal["active_paths"],
        bootstrap_resamples=int(config["evaluation"]["cluster_bootstrap_resamples"]),
        bootstrap_seed=int(config["evaluation"]["cluster_bootstrap_seed"]),
    )
    costs = {
        path_id: {
            "mean_input_tokens": _available_mean(rows, "input_tokens"),
            "input_tokens_coverage": mean(
                float(row["input_tokens"] is not None) for row in rows
            ),
            "mean_output_tokens": _available_mean(rows, "output_tokens"),
            "mean_image_count": _available_mean(rows, "image_count"),
            "mean_latency_seconds": _available_mean(rows, "latency_seconds"),
            "latency_coverage": mean(
                float(row["latency_seconds"] is not None) for row in rows
            ),
            "total_output_tokens": sum(int(row["output_tokens"]) for row in rows),
        }
        for path_id, rows in sorted(cost_rows.items())
    }
    primary = str(formal["primary_contrast"])
    if primary not in scored["paired_root_differences"]:
        raise ContractError("primary paired contrast is absent from the score report")
    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "experiment_role": formal["formal_data_role"],
        "diagnostic_not_confirmation": True,
        "primary_metric": config["evaluation"]["primary_metric_family"],
        "primary_contrast": primary,
        "primary_result": scored["paired_root_differences"][primary],
        "secondary_contrasts": {
            key: scored["paired_root_differences"][key]
            for key in config["evaluation"]["secondary_contrasts"]
        },
        "secondary_metrics": config["evaluation"]["secondary_metrics"],
        "score": scored,
        "inference_cost_by_path": costs,
        "labels_sha256": sha256_file(root / "data/scorer_only/labels.jsonl"),
        "backend_id": run_meta["backend_id"],
        "model_binding": formal["model_binding"],
        "generation_profile": formal["generation_profile"],
        "performance_gate": None,
    }
    write_json(output, report)
    return report
