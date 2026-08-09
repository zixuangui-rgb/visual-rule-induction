from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    read_json,
    read_jsonl,
    require_finite,
    sha256_file,
    sha256_json,
    write_json,
    write_jsonl,
)
from .config import RULE_ORDER, load_config
from .data import audit_panel_against_j6

MAPPING_EDGES = (("C0", "C2"), ("C1", "C3"))
RESPONSE_EDGES = (("C0", "C1"), ("C2", "C3"))
RULE_FIELDS = {
    "C0": ("same_color", "open_only"),
    "C1": ("same_color", "toggle"),
    "C2": ("cross_color", "open_only"),
    "C3": ("cross_color", "toggle"),
}


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ContractError("cannot average an empty sequence")
    require_finite(values, label="mean input")
    return sum(float(value) for value in values) / len(values)


def score_rule_predictions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ContractError("prediction rows are empty")
    sample_ids: set[str] = set()
    by_root: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    confusion: Counter[str] = Counter()
    distribution: Counter[str] = Counter()
    field_mapping: list[float] = []
    field_response: list[float] = []
    for row in rows:
        sample_id = str(row.get("sample_id"))
        root_id = str(row.get("root_id"))
        gold = str(row.get("gold_rule_id"))
        predicted = row.get("predicted_rule_id")
        if (
            not sample_id
            or sample_id in sample_ids
            or not root_id
            or gold not in RULE_ORDER
            or gold in by_root[root_id]
        ):
            raise ContractError("prediction sample/root quartet identities differ")
        valid = isinstance(predicted, str) and predicted in RULE_ORDER
        sample_ids.add(sample_id)
        by_root[root_id][gold] = row
        key = str(predicted) if valid else "invalid"
        distribution[key] += 1
        confusion[f"{gold}->{key}"] += 1
        if valid:
            field_mapping.append(
                float(RULE_FIELDS[str(predicted)][0] == RULE_FIELDS[gold][0])
            )
            field_response.append(
                float(RULE_FIELDS[str(predicted)][1] == RULE_FIELDS[gold][1])
            )
        else:
            field_mapping.append(0.0)
            field_response.append(0.0)
    if any(set(quartet) != set(RULE_ORDER) for quartet in by_root.values()):
        raise ContractError("every scored root must contain C0-C3 exactly once")

    root_values: dict[str, dict[str, float]] = {}
    for root_id, quartet in sorted(by_root.items()):
        exact = {
            rule: float(quartet[rule].get("predicted_rule_id") == rule)
            for rule in RULE_ORDER
        }
        mapping_edges = [exact[left] * exact[right] for left, right in MAPPING_EDGES]
        response_edges = [exact[left] * exact[right] for left, right in RESPONSE_EDGES]
        root_values[root_id] = {
            "edge_exact": _mean([*mapping_edges, *response_edges]),
            "mapping_edge_exact": _mean(mapping_edges),
            "response_edge_exact": _mean(response_edges),
            "full_rule_exact": _mean(list(exact.values())),
        }
    return {
        "roots": len(root_values),
        "samples": len(rows),
        "root_macro_single_factor_edge_exact": _mean(
            [value["edge_exact"] for value in root_values.values()]
        ),
        "root_macro_mapping_edge_exact": _mean(
            [value["mapping_edge_exact"] for value in root_values.values()]
        ),
        "root_macro_response_edge_exact": _mean(
            [value["response_edge_exact"] for value in root_values.values()]
        ),
        "root_macro_full_rule_exact": _mean(
            [value["full_rule_exact"] for value in root_values.values()]
        ),
        "mapping_exact": _mean(field_mapping),
        "door_response_exact": _mean(field_response),
        "prediction_distribution": dict(sorted(distribution.items())),
        "confusion_matrix": dict(sorted(confusion.items())),
        "root_values": root_values,
    }


def paired_root_bootstrap(
    left: Mapping[str, float],
    right: Mapping[str, float],
    *,
    resamples: int,
    seed: int,
) -> dict[str, float]:
    if set(left) != set(right) or not left:
        raise ContractError("paired bootstrap root sets differ or are empty")
    roots = sorted(left)
    differences = [float(left[root]) - float(right[root]) for root in roots]
    require_finite(differences, label="paired root differences")
    rng = random.Random(seed)
    draws = sorted(
        _mean([differences[rng.randrange(len(roots))] for _ in roots])
        for _ in range(resamples)
    )
    low = max(0, int(0.025 * resamples) - 1)
    high = min(resamples - 1, int(0.975 * resamples))
    return {
        "difference": _mean(differences),
        "ci95_low": draws[low],
        "ci95_high": draws[high],
        "roots": len(roots),
    }


def _verified_report(path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    report = read_json(path)
    predictions_path = path.parent / str(report.get("predictions_file"))
    if (
        report.get("protocol_id") != config["protocol_id"]
        or report.get("performance_gate") is not None
        or not predictions_path.is_file()
        or report.get("predictions_sha256") != sha256_file(predictions_path)
    ):
        raise ContractError("evaluation report identity or predictions differ")
    rows = read_jsonl(predictions_path)
    condition = report.get("condition")
    j6_seed = report.get("j6_seed")
    predictor_seed = report.get("predictor_seed")
    candidates = set(RULE_ORDER)
    sample_identity: list[tuple[str, str, str]] = []
    for row in rows:
        scores = row.get("candidate_mean_log_likelihood")
        if (
            row.get("schema_version") != 1
            or row.get("condition") != condition
            or row.get("j6_seed") != j6_seed
            or row.get("predictor_seed") != predictor_seed
            or not isinstance(scores, Mapping)
            or set(scores) != candidates
        ):
            raise ContractError("raw prediction cell metadata or candidate set differs")
        numeric_scores = {rule: float(scores[rule]) for rule in RULE_ORDER}
        require_finite(numeric_scores.values(), label="raw candidate scores")
        best = max(
            range(4),
            key=lambda index: (numeric_scores[RULE_ORDER[index]], -index),
        )
        if row.get("predicted_rule_id") != RULE_ORDER[best]:
            raise ContractError("raw predicted rule is not the registered score argmax")
        sample_identity.append(
            (
                str(row.get("sample_id")),
                str(row.get("root_id")),
                str(row.get("gold_rule_id")),
            )
        )
    rescored = score_rule_predictions(rows)
    for key in (
        "roots",
        "samples",
        "root_macro_single_factor_edge_exact",
        "root_macro_full_rule_exact",
        "mapping_exact",
        "door_response_exact",
        "root_values",
        "prediction_distribution",
        "confusion_matrix",
    ):
        if report.get(key) != rescored.get(key):
            raise ContractError(f"report metric does not match raw predictions: {key}")
    verified = dict(report)
    verified["_sample_identity"] = tuple(sorted(sample_identity))
    return verified


def summarize_evaluations(
    report_paths: Sequence[str | Path],
    latent_diagnostic_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    reports = [_verified_report(Path(path), config) for path in report_paths]
    expected_j6 = set(config["upstream"]["j6_training_seeds"])
    expected_j2 = {row["seed"] for row in config["upstream"]["j2f_predictors"]}
    by_key: dict[tuple[str, int, int | None], dict[str, Any]] = {}
    identities: set[tuple[str, str, str, str]] = set()
    for report in reports:
        condition = str(report.get("condition"))
        j6_seed = int(report.get("j6_seed", -1))
        predictor_raw = report.get("predictor_seed")
        predictor_seed = None if predictor_raw is None else int(predictor_raw)
        key = (condition, j6_seed, predictor_seed)
        if key in by_key:
            raise ContractError("evaluation report cell is duplicated")
        by_key[key] = report
        identities.add(
            (
                str(report.get("panel_sha256")),
                str(report.get("panel_receipt_sha256")),
                str(report.get("observed_input_artifact_identity")),
                str(report.get("prompt_sha256")),
            )
        )
    if len(identities) != 1:
        raise ContractError(
            "evaluation reports do not share one panel/receipt/latent/prompt identity"
        )
    if next(iter(identities))[3] != config["language_interface"]["prompt_sha256"]:
        raise ContractError("evaluation prompt differs from the registered J6 prompt")
    expected_keys = {
        *(
            (condition, seed, None)
            for condition in ("observed_support", "observed_query")
            for seed in expected_j6
        ),
        *(
            (condition, j6, j2)
            for condition in ("teacher_forced_query", "open_loop_predicted_query")
            for j6 in expected_j6
            for j2 in expected_j2
        ),
    }
    if set(by_key) != expected_keys:
        missing = sorted(expected_keys - set(by_key), key=str)
        extra = sorted(set(by_key) - expected_keys, key=str)
        raise ContractError(
            f"3x3 evaluation grid differs; missing={missing}, extra={extra}"
        )
    j6_artifacts: dict[int, set[str]] = defaultdict(set)
    model_identities: set[tuple[str, str, str]] = set()
    predictor_artifacts: dict[int, set[tuple[str, str]]] = defaultdict(set)
    for (_, j6_seed, predictor_seed), report in by_key.items():
        checkpoint = report.get("j6_checkpoint")
        if (
            not isinstance(checkpoint, Mapping)
            or int(checkpoint.get("seed", -1)) != j6_seed
            or checkpoint.get("recipe") != config["upstream"]["j6_recipe"]
            or checkpoint.get("training_epoch")
            != config["upstream"]["j6_training_epoch"]
        ):
            raise ContractError("report lacks J6 checkpoint identity")
        j6_artifacts[j6_seed].add(str(checkpoint.get("artifact_sha256")))
        model = checkpoint.get("model")
        if not isinstance(model, Mapping):
            raise ContractError("report lacks J6 model identity")
        model_identities.add(
            (
                str(model.get("model_id")),
                str(model.get("model_revision")),
                sha256_json(model.get("source_identity")),
            )
        )
        if predictor_seed is not None:
            predictor = report.get("predictor")
            if (
                not isinstance(predictor, Mapping)
                or int(predictor.get("seed", -1)) != predictor_seed
            ):
                raise ContractError("predicted report lacks predictor identity")
            predictor_artifacts[predictor_seed].add(
                (
                    str(predictor.get("checkpoint_sha256")),
                    str(predictor.get("bundle_sha256")),
                )
            )
    if (
        any(len(values) != 1 for values in j6_artifacts.values())
        or len(model_identities) != 1
    ):
        raise ContractError("J6 checkpoint or model identity changes across conditions")
    if set(predictor_artifacts) != expected_j2 or any(
        len(values) != 1 for values in predictor_artifacts.values()
    ):
        raise ContractError(
            "predictor checkpoint/bundle identity changes across projectors"
        )
    registered_predictor_hashes = {
        int(row["seed"]): str(row["checkpoint_sha256"])
        for row in config["upstream"]["j2f_predictors"]
    }
    if any(
        next(iter(predictor_artifacts[seed]))[0] != registered_predictor_hashes[seed]
        for seed in expected_j2
    ):
        raise ContractError("predictor checkpoint differs from the frozen registry")
    if len(latent_diagnostic_paths) != len(expected_j2):
        raise ContractError("exactly three latent diagnostic reports are required")
    latent_diagnostics: dict[str, Any] = {}
    panel_identity, panel_receipt_identity, observed_identity, _ = next(
        iter(identities)
    )
    expected_diagnostic_conditions = {
        "open_loop_predicted_query",
        "teacher_forced_query",
    }
    expected_sample_identity = reports[0]["_sample_identity"]
    expected_samples = int(config["data"]["samples"])
    for raw_path in latent_diagnostic_paths:
        diagnostic_path = Path(raw_path)
        diagnostic = read_json(diagnostic_path)
        seed = int(diagnostic.get("predictor_seed", -1))
        artifact = next(iter(predictor_artifacts.get(seed, set())), None)
        conditions = diagnostic.get("conditions")
        rows_path = diagnostic_path.parent / str(diagnostic.get("rows_file"))
        if (
            diagnostic.get("protocol_id") != config["protocol_id"]
            or diagnostic.get("performance_gate") is not None
            or seed not in expected_j2
            or str(seed) in latent_diagnostics
            or diagnostic.get("panel_sha256") != panel_identity
            or diagnostic.get("panel_receipt_sha256") != panel_receipt_identity
            or diagnostic.get("observed_input_artifact_identity") != observed_identity
            or artifact is None
            or diagnostic.get("predictor_checkpoint_sha256") != artifact[0]
            or diagnostic.get("prediction_bundle_sha256") != artifact[1]
            or not isinstance(conditions, Mapping)
            or set(conditions) != expected_diagnostic_conditions
            or not rows_path.is_file()
            or diagnostic.get("rows_sha256") != sha256_file(rows_path)
        ):
            raise ContractError("latent diagnostic identity or condition set differs")
        by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in read_jsonl(rows_path):
            condition = str(row.get("condition"))
            distances = row.get("candidate_trajectory_mse")
            numeric = [
                float(row.get("q1_mse", float("nan"))),
                float(row.get("q2_mse", float("nan"))),
                float(row.get("trajectory_squared_error_sum", float("nan"))),
                float(row.get("copy_squared_error_sum", float("nan"))),
            ]
            if (
                row.get("schema_version") != 1
                or int(row.get("predictor_seed", -1)) != seed
                or condition not in expected_diagnostic_conditions
                or not isinstance(distances, Mapping)
                or set(distances) != set(RULE_ORDER)
            ):
                raise ContractError("latent diagnostic raw row contract differs")
            numeric_distances = {rule: float(distances[rule]) for rule in RULE_ORDER}
            require_finite(
                [*numeric, *numeric_distances.values()], label="raw latent diagnostics"
            )
            if (
                numeric[3] <= 0
                or any(value < 0 for value in numeric)
                or any(value < 0 for value in numeric_distances.values())
            ):
                raise ContractError("latent diagnostic errors must be non-negative")
            predicted_rule = min(
                RULE_ORDER,
                key=lambda rule: (
                    numeric_distances[rule],
                    RULE_ORDER.index(rule),
                ),
            )
            if row.get("predicted_rule_id") != predicted_rule:
                raise ContractError(
                    "latent retrieval prediction is not distance argmin"
                )
            by_condition[condition].append(dict(row))
        if set(by_condition) != expected_diagnostic_conditions or any(
            len(rows) != expected_samples for rows in by_condition.values()
        ):
            raise ContractError("latent diagnostic fixed denominator differs")
        recomputed_conditions: dict[str, Any] = {}
        for condition, rows in by_condition.items():
            identities_for_condition = tuple(
                sorted(
                    (
                        str(row.get("sample_id")),
                        str(row.get("root_id")),
                        str(row.get("gold_rule_id")),
                    )
                    for row in rows
                )
            )
            if identities_for_condition != expected_sample_identity:
                raise ContractError("latent diagnostic sample panel is not paired")
            copy_error = sum(float(row["copy_squared_error_sum"]) for row in rows)
            if copy_error <= 0:
                raise ContractError("latent diagnostic copy baseline is degenerate")
            retrieval_rows = [
                {
                    "sample_id": row["sample_id"],
                    "root_id": row["root_id"],
                    "gold_rule_id": row["gold_rule_id"],
                    "predicted_rule_id": row["predicted_rule_id"],
                }
                for row in rows
            ]
            recomputed_conditions[condition] = {
                "q1_mse": _mean([float(row["q1_mse"]) for row in rows]),
                "q2_mse": _mean([float(row["q2_mse"]) for row in rows]),
                "trajectory_copy_normalized_r2": 1.0
                - sum(float(row["trajectory_squared_error_sum"]) for row in rows)
                / copy_error,
                "nearest_trajectory_retrieval": score_rule_predictions(retrieval_rows),
            }
        if conditions != recomputed_conditions:
            raise ContractError("latent diagnostic report does not match raw rows")
        latent_diagnostics[str(seed)] = diagnostic
    expected_roots = int(config["data"]["roots"])
    root_sets = []
    sample_identity_sets = []
    for report in reports:
        if (
            report.get("roots") != expected_roots
            or report.get("samples") != expected_samples
        ):
            raise ContractError("one report has an incomplete fixed denominator")
        root_sets.append(set(report["root_values"]))
        sample_identity_sets.append(report["_sample_identity"])
    if any(values != root_sets[0] for values in root_sets[1:]):
        raise ContractError("report root sets are not paired")
    if any(values != sample_identity_sets[0] for values in sample_identity_sets[1:]):
        raise ContractError("report sample/root/gold identities are not exactly paired")
    roots = sorted(root_sets[0])

    def aggregate(condition: str, metric: str) -> dict[str, float]:
        selected = [
            report for (name, _, _), report in by_key.items() if name == condition
        ]
        return {
            root: _mean(
                [float(report["root_values"][root][metric]) for report in selected]
            )
            for root in roots
        }

    root_aggregates = {
        condition: {
            metric: aggregate(condition, metric)
            for metric in ("edge_exact", "full_rule_exact")
        }
        for condition in (
            "observed_support",
            "observed_query",
            "teacher_forced_query",
            "open_loop_predicted_query",
        )
    }
    boot = config["evaluation"]

    def contrast(
        left: str, right: str, metric: str, seed_offset: int
    ) -> dict[str, Any]:
        result = paired_root_bootstrap(
            root_aggregates[left][metric],
            root_aggregates[right][metric],
            resamples=int(boot["bootstrap_resamples"]),
            seed=int(boot["bootstrap_seed"]) + seed_offset,
        )
        return {"left": left, "right": right, "metric": metric, **result}

    contrasts = {
        "primary_open_loop_minus_observed_query_edge": contrast(
            "open_loop_predicted_query", "observed_query", "edge_exact", 0
        ),
        "primary_open_loop_minus_observed_query_full_rule": contrast(
            "open_loop_predicted_query", "observed_query", "full_rule_exact", 1
        ),
        "query_minus_support_edge": contrast(
            "observed_query", "observed_support", "edge_exact", 2
        ),
        "teacher_forced_minus_observed_query_edge": contrast(
            "teacher_forced_query", "observed_query", "edge_exact", 3
        ),
        "open_loop_minus_teacher_forced_edge": contrast(
            "open_loop_predicted_query", "teacher_forced_query", "edge_exact", 4
        ),
    }

    def marginal(
        condition: str, *, index: int, values: set[int]
    ) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for value in sorted(values):
            selected = [
                report
                for key, report in by_key.items()
                if key[0] == condition and key[index] == value
            ]
            result[str(value)] = {
                "edge_exact": _mean(
                    [
                        float(report["root_macro_single_factor_edge_exact"])
                        for report in selected
                    ]
                ),
                "full_rule_exact": _mean(
                    [float(report["root_macro_full_rule_exact"]) for report in selected]
                ),
            }
        return result

    technical_marginals = {
        condition: {
            "by_j6_projector_seed": marginal(condition, index=1, values=expected_j6),
            "by_j2f_predictor_seed": marginal(condition, index=2, values=expected_j2),
        }
        for condition in ("teacher_forced_query", "open_loop_predicted_query")
    }
    summary = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "panel_status": config["data"]["panel_status"],
        "independent_units": expected_roots,
        "technical_cells_are_not_independent_units": True,
        "conditions": {
            condition: {
                "root_macro_single_factor_edge_exact": _mean(
                    list(root_aggregates[condition]["edge_exact"].values())
                ),
                "root_macro_full_rule_exact": _mean(
                    list(root_aggregates[condition]["full_rule_exact"].values())
                ),
                "technical_report_count": len(
                    [key for key in by_key if key[0] == condition]
                ),
            }
            for condition in root_aggregates
        },
        "contrasts": contrasts,
        "cells": {
            f"{condition}__j6_{j6}__j2_{j2 if j2 is not None else 'none'}": {
                "edge_exact": report["root_macro_single_factor_edge_exact"],
                "full_rule_exact": report["root_macro_full_rule_exact"],
                "mapping_exact": report["mapping_exact"],
                "door_response_exact": report["door_response_exact"],
            }
            for (condition, j6, j2), report in sorted(
                by_key.items(), key=lambda item: str(item[0])
            )
        },
        "technical_marginals": technical_marginals,
        "latent_diagnostics": latent_diagnostics,
        "root_aggregates": root_aggregates,
        "performance_gate": None,
    }
    write_json(output_path, summary)
    return summary


def score_latent_bundle(
    *,
    panel_path: str | Path,
    panel_receipt_path: str | Path,
    j6_data_dir: str | Path,
    observed_latent_dir: str | Path,
    bundle_path: str | Path,
    receipt_path: str | Path,
    output_path: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("latent diagnostics require numpy") from exc
    from .latent import ObservedLatentStore, load_prediction_bundle

    config = load_config(config_path)
    audit_panel_against_j6(
        panel_path,
        panel_receipt_path,
        j6_data_dir,
        config_path=config_path,
    )
    panel = read_jsonl(panel_path)
    store = ObservedLatentStore(j6_data_dir, observed_latent_dir)
    bundle, receipt = load_prediction_bundle(bundle_path, receipt_path)
    predictor_identity = receipt.get("predictor")
    registered_predictors = {
        int(row["seed"]): str(row["checkpoint_sha256"])
        for row in config["upstream"]["j2f_predictors"]
    }
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("panel_sha256") != sha256_file(panel_path)
        or receipt.get("panel_receipt_sha256") != sha256_file(panel_receipt_path)
        or receipt.get("observed_input_artifact_identity") != store.identity
        or receipt.get("samples") != int(config["data"]["samples"])
        or receipt.get("bundle_dtype") != "float32"
        or receipt.get("prediction_compute_dtype") != "float32"
        or receipt.get("open_loop_step2_input") != "q1_open"
        or receipt.get("teacher_forced_step2_input") != "q1_observed"
        or receipt.get("performance_gate") is not None
        or not isinstance(predictor_identity, Mapping)
        or int(predictor_identity.get("seed", -1)) not in registered_predictors
        or predictor_identity.get("checkpoint_sha256")
        != registered_predictors[int(predictor_identity.get("seed", -1))]
    ):
        raise ContractError("latent diagnostic panel differs from prediction bundle")
    index = {sample_id: i for i, sample_id in enumerate(bundle["sample_ids"])}
    if set(index) != {str(row["sample_id"]) for row in panel}:
        raise ContractError("prediction bundle and panel sample sets differ")
    by_root = defaultdict(dict)
    for row in panel:
        by_root[str(row["root_id"])][str(row["gold_rule_id"])] = row
    if any(set(quartet) != set(RULE_ORDER) for quartet in by_root.values()):
        raise ContractError("latent retrieval needs complete root quartets")

    retrieval_rows: dict[str, list[dict[str, Any]]] = {
        "open_loop_predicted_query": [],
        "teacher_forced_query": [],
    }
    diagnostic_rows: list[dict[str, Any]] = []
    sums = {
        condition: {"error": 0.0, "copy": 0.0, "q1_mse": 0.0, "q2_mse": 0.0}
        for condition in retrieval_rows
    }
    for row in panel:
        sample_id = str(row["sample_id"])
        offset = index[sample_id]
        q0 = store.load(row["query_frame_ids"][0]).astype(np.float32)
        q1 = store.load(row["query_frame_ids"][1]).astype(np.float32)
        q2 = store.load(row["query_frame_ids"][2]).astype(np.float32)
        predicted = {
            "open_loop_predicted_query": (
                bundle["q1_open"][offset].astype(np.float32),
                bundle["q2_open"][offset].astype(np.float32),
            ),
            "teacher_forced_query": (
                q1,
                bundle["q2_teacher"][offset].astype(np.float32),
            ),
        }
        candidates = {
            rule: (
                store.load(candidate["query_frame_ids"][1]).astype(np.float32),
                store.load(candidate["query_frame_ids"][2]).astype(np.float32),
            )
            for rule, candidate in by_root[str(row["root_id"])].items()
        }
        copy_error = float(np.square(q0 - q1).sum() + np.square(q0 - q2).sum())
        if not math.isfinite(copy_error) or copy_error <= 0:
            raise ContractError("trajectory copy baseline is non-finite or degenerate")
        for condition, (p1, p2) in predicted.items():
            q1_error = float(np.square(p1 - q1).mean())
            q2_error = float(np.square(p2 - q2).mean())
            trajectory_error = float(
                np.square(p1 - q1).sum() + np.square(p2 - q2).sum()
            )
            distances = {
                rule: float(
                    np.square(p1 - candidate[0]).mean()
                    + np.square(p2 - candidate[1]).mean()
                )
                for rule, candidate in candidates.items()
            }
            require_finite(distances.values(), label="trajectory retrieval distances")
            predicted_rule = min(
                RULE_ORDER, key=lambda rule: (distances[rule], RULE_ORDER.index(rule))
            )
            retrieval_rows[condition].append(
                {
                    "sample_id": sample_id,
                    "root_id": row["root_id"],
                    "gold_rule_id": row["gold_rule_id"],
                    "predicted_rule_id": predicted_rule,
                }
            )
            diagnostic_rows.append(
                {
                    "schema_version": 1,
                    "sample_id": sample_id,
                    "root_id": str(row["root_id"]),
                    "gold_rule_id": str(row["gold_rule_id"]),
                    "condition": condition,
                    "predictor_seed": int(receipt["predictor"]["seed"]),
                    "q1_mse": q1_error,
                    "q2_mse": q2_error,
                    "trajectory_squared_error_sum": trajectory_error,
                    "copy_squared_error_sum": copy_error,
                    "candidate_trajectory_mse": distances,
                    "predicted_rule_id": predicted_rule,
                }
            )
            sums[condition]["error"] += trajectory_error
            sums[condition]["copy"] += copy_error
            sums[condition]["q1_mse"] += q1_error
            sums[condition]["q2_mse"] += q2_error
    destination = Path(output_path)
    rows_path = destination.with_name(f"{destination.stem}_rows.jsonl")
    if destination.exists() or rows_path.exists():
        raise ContractError("refusing to overwrite latent diagnostic artifacts")
    write_jsonl(rows_path, diagnostic_rows)
    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "predictor_seed": receipt["predictor"]["seed"],
        "predictor_checkpoint_sha256": receipt["predictor"]["checkpoint_sha256"],
        "prediction_bundle_sha256": receipt["bundle_sha256"],
        "panel_sha256": sha256_file(panel_path),
        "panel_receipt_sha256": sha256_file(panel_receipt_path),
        "observed_input_artifact_identity": store.identity,
        "rows_file": rows_path.name,
        "rows_sha256": sha256_file(rows_path),
        "conditions": {},
        "performance_gate": None,
    }
    for condition, rows in retrieval_rows.items():
        scored = score_rule_predictions(rows)
        report["conditions"][condition] = {
            "q1_mse": sums[condition]["q1_mse"] / len(rows),
            "q2_mse": sums[condition]["q2_mse"] / len(rows),
            "trajectory_copy_normalized_r2": 1.0
            - sums[condition]["error"] / sums[condition]["copy"],
            "nearest_trajectory_retrieval": scored,
        }
    write_json(destination, report)
    return report
