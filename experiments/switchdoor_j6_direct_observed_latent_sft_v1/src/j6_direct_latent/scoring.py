from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
from typing import Any, Mapping, Sequence

from .common import ContractError
from .domain import RULE_ORDER, rule_from_id


MAPPING_EDGES = (("C0", "C2"), ("C1", "C3"))
RESPONSE_EDGES = (("C0", "C1"), ("C2", "C3"))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def score_rule_predictions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ContractError("prediction rows are empty")
    sample_ids: set[str] = set()
    by_root: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    confusion: Counter[str] = Counter()
    prediction_distribution: Counter[str] = Counter()
    mapping_values: list[float] = []
    response_values: list[float] = []
    full_values: list[float] = []
    for row in rows:
        sample_id = str(row.get("sample_id"))
        root_id = str(row.get("root_id"))
        gold = str(row.get("gold_rule_id"))
        predicted = row.get("predicted_rule_id")
        if sample_id in sample_ids or gold not in RULE_ORDER or gold in by_root[root_id]:
            raise ContractError("prediction identities or root quartet are duplicated")
        sample_ids.add(sample_id)
        by_root[root_id][gold] = row
        valid_prediction = isinstance(predicted, str) and predicted in RULE_ORDER
        prediction_distribution[str(predicted) if valid_prediction else "invalid"] += 1
        confusion[f"{gold}->{predicted if valid_prediction else 'invalid'}"] += 1
        full = float(valid_prediction and predicted == gold)
        full_values.append(full)
        if valid_prediction:
            gold_rule = rule_from_id(gold)
            predicted_rule = rule_from_id(str(predicted))
            mapping_values.append(
                float(predicted_rule.switch_mapping == gold_rule.switch_mapping)
            )
            response_values.append(
                float(predicted_rule.door_response == gold_rule.door_response)
            )
        else:
            mapping_values.append(0.0)
            response_values.append(0.0)
    if any(set(quartet) != set(RULE_ORDER) for quartet in by_root.values()):
        raise ContractError("every scored root must contain C0-C3 exactly once")

    root_full: dict[str, float] = {}
    root_edge: dict[str, float] = {}
    root_mapping_edge: dict[str, float] = {}
    root_response_edge: dict[str, float] = {}
    for root_id, quartet in by_root.items():
        exact = {
            rule_id: float(quartet[rule_id].get("predicted_rule_id") == rule_id)
            for rule_id in RULE_ORDER
        }
        mapping_edges = [exact[left] * exact[right] for left, right in MAPPING_EDGES]
        response_edges = [exact[left] * exact[right] for left, right in RESPONSE_EDGES]
        root_full[root_id] = _mean(list(exact.values()))
        root_mapping_edge[root_id] = _mean(mapping_edges)
        root_response_edge[root_id] = _mean(response_edges)
        root_edge[root_id] = _mean([*mapping_edges, *response_edges])
    return {
        "roots": len(by_root),
        "samples": len(rows),
        "root_macro_single_factor_edge_exact": _mean(list(root_edge.values())),
        "root_macro_mapping_edge_exact": _mean(list(root_mapping_edge.values())),
        "root_macro_response_edge_exact": _mean(list(root_response_edge.values())),
        "root_macro_full_rule_exact": _mean(list(root_full.values())),
        "mapping_exact": _mean(mapping_values),
        "door_response_exact": _mean(response_values),
        "prediction_distribution": dict(sorted(prediction_distribution.items())),
        "confusion_matrix": dict(sorted(confusion.items())),
        "root_values": {
            root_id: {
                "edge_exact": root_edge[root_id],
                "full_rule_exact": root_full[root_id],
            }
            for root_id in sorted(by_root)
        },
    }


def paired_root_bootstrap_difference(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    metric: str,
    resamples: int,
    seed: int,
) -> dict[str, float]:
    left_values = left.get("root_values")
    right_values = right.get("root_values")
    if not isinstance(left_values, Mapping) or not isinstance(right_values, Mapping):
        raise ContractError("paired bootstrap needs root_values from both reports")
    if set(left_values) != set(right_values) or not left_values:
        raise ContractError("paired bootstrap root sets differ or are empty")
    roots = sorted(left_values)
    differences = [
        float(left_values[root][metric]) - float(right_values[root][metric])
        for root in roots
    ]
    if any(not math.isfinite(value) for value in differences):
        raise ContractError("paired bootstrap received non-finite root values")
    rng = random.Random(seed)
    draws = sorted(
        _mean([differences[rng.randrange(len(differences))] for _ in differences])
        for _ in range(resamples)
    )
    lower_index = max(0, int(0.025 * resamples) - 1)
    upper_index = min(resamples - 1, int(0.975 * resamples))
    return {
        "difference": _mean(differences),
        "ci95_low": draws[lower_index],
        "ci95_high": draws[upper_index],
    }
