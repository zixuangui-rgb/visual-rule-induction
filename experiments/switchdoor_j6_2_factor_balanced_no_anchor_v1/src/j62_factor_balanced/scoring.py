from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .common import ContractError
from .config import RULE_IDS, STATE_TARGET_FIELDS, STATE_TARGET_VALUES

MAPPING_EDGES = (("C0", "C2"), ("C1", "C3"))
RESPONSE_EDGES = (("C0", "C1"), ("C2", "C3"))
RULE_FIELDS = {
    "C0": ("same_color", "open_only"),
    "C1": ("same_color", "toggle"),
    "C2": ("cross_color", "open_only"),
    "C3": ("cross_color", "toggle"),
}


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _plain_identifier(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{label} must be a non-empty string")
    return value


def select_rule_candidate(
    scores: Mapping[str, Any] | Sequence[Any],
    *,
    rule_order: Sequence[str] = RULE_IDS,
) -> tuple[str, dict[str, float]]:
    """Select the highest finite candidate score with a stable rule-order tie break."""

    order = tuple(rule_order)
    if tuple(sorted(order)) != tuple(sorted(RULE_IDS)) or len(set(order)) != 4:
        raise ContractError("candidate rule order must contain C0-C3 exactly once")
    if isinstance(scores, Mapping):
        if set(scores) != set(order):
            raise ContractError("candidate score keys differ from C0-C3")
        normalized = {rule_id: float(scores[rule_id]) for rule_id in order}
    else:
        if isinstance(scores, (str, bytes)) or len(scores) != len(order):
            raise ContractError("candidate score sequence must contain four values")
        normalized = {
            rule_id: float(value) for rule_id, value in zip(order, scores, strict=True)
        }
    if any(not math.isfinite(value) for value in normalized.values()):
        raise ContractError("candidate scores must all be finite")
    best_index = max(
        range(len(order)), key=lambda index: (normalized[order[index]], -index)
    )
    return order[best_index], normalized


def canonical_state_candidates() -> tuple[tuple[str, dict[str, str]], ...]:
    """Return the registered 3 x 2 x 2 state grid in a stable order."""

    result: list[tuple[str, dict[str, str]]] = []
    for agent_on_switch in STATE_TARGET_VALUES["agent_on_switch"]:
        for red_door in STATE_TARGET_VALUES["red_door"]:
            for blue_door in STATE_TARGET_VALUES["blue_door"]:
                state = {
                    "agent_on_switch": agent_on_switch,
                    "red_door": red_door,
                    "blue_door": blue_door,
                }
                text = (
                    '{"agent_on_switch":"'
                    + agent_on_switch
                    + '","red_door":"'
                    + red_door
                    + '","blue_door":"'
                    + blue_door
                    + '"}'
                )
                result.append((text, state))
    if len(result) != 12 or len({text for text, _ in result}) != 12:
        raise AssertionError("canonical state candidate grid is not 3 x 2 x 2")
    return tuple(result)


def select_state_candidate(
    scores: Mapping[str, Any] | Sequence[Any],
) -> tuple[dict[str, str], dict[str, float]]:
    """Select one of the 12 canonical observable-state candidates."""

    candidates = canonical_state_candidates()
    texts = tuple(text for text, _ in candidates)
    if isinstance(scores, Mapping):
        if set(scores) != set(texts):
            raise ContractError("state candidate score keys differ from the 12 candidates")
        normalized = {text: float(scores[text]) for text in texts}
    else:
        if isinstance(scores, (str, bytes)) or len(scores) != len(texts):
            raise ContractError("state candidate score sequence must contain 12 values")
        normalized = {
            text: float(value)
            for text, value in zip(texts, scores, strict=True)
        }
    if any(not math.isfinite(value) for value in normalized.values()):
        raise ContractError("state candidate scores must all be finite")
    best = max(range(len(texts)), key=lambda index: (normalized[texts[index]], -index))
    return dict(candidates[best][1]), normalized


def _score_root_quartet(
    quartet: Mapping[str, Mapping[str, Any]],
) -> dict[str, float]:
    if set(quartet) != set(RULE_IDS):
        raise ContractError("every scored root must contain C0-C3 exactly once")
    exact = {
        rule_id: float(quartet[rule_id].get("predicted_rule_id") == rule_id)
        for rule_id in RULE_IDS
    }
    mapping_edges = [exact[left] * exact[right] for left, right in MAPPING_EDGES]
    response_edges = [exact[left] * exact[right] for left, right in RESPONSE_EDGES]
    return {
        "edge_exact": _mean([*mapping_edges, *response_edges]),
        "mapping_edge_exact": _mean(mapping_edges),
        "response_edge_exact": _mean(response_edges),
        "full_rule_exact": _mean(list(exact.values())),
    }


def score_rule_predictions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score complete, root-clustered C0-C3 predictions.

    Missing, duplicate, or incomplete root quartets are invalid rather than silently
    removed from the denominator.
    """

    if not rows:
        raise ContractError("prediction rows are empty")
    sample_ids: set[str] = set()
    by_root: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    confusion: Counter[str] = Counter()
    distribution: Counter[str] = Counter()
    mapping_values: list[float] = []
    response_values: list[float] = []
    strata_by_root: dict[str, str] = {}

    for row in rows:
        sample_id = _plain_identifier(row.get("sample_id"), label="sample_id")
        root_id = _plain_identifier(row.get("root_id"), label="root_id")
        gold = _plain_identifier(row.get("gold_rule_id"), label="gold_rule_id")
        predicted = row.get("predicted_rule_id")
        if sample_id in sample_ids:
            raise ContractError("sample_id is duplicated")
        if gold not in RULE_IDS or gold in by_root[root_id]:
            raise ContractError("gold rule is invalid or duplicated within a root")
        sample_ids.add(sample_id)
        by_root[root_id][gold] = row

        stratum = row.get("stratum", "unspecified")
        if not isinstance(stratum, str) or not stratum:
            raise ContractError("stratum must be a non-empty string when present")
        previous = strata_by_root.setdefault(root_id, stratum)
        if previous != stratum:
            raise ContractError("one root spans multiple evaluation strata")

        valid = isinstance(predicted, str) and predicted in RULE_IDS
        predicted_key = str(predicted) if valid else "invalid"
        distribution[predicted_key] += 1
        confusion[f"{gold}->{predicted_key}"] += 1
        if valid:
            gold_mapping, gold_response = RULE_FIELDS[gold]
            pred_mapping, pred_response = RULE_FIELDS[str(predicted)]
            mapping_values.append(float(pred_mapping == gold_mapping))
            response_values.append(float(pred_response == gold_response))
        else:
            mapping_values.append(0.0)
            response_values.append(0.0)

    root_values = {
        root_id: _score_root_quartet(quartet)
        for root_id, quartet in sorted(by_root.items())
    }

    def metric(name: str, roots: Sequence[str] | None = None) -> float:
        selected = list(root_values) if roots is None else list(roots)
        return _mean([float(root_values[root][name]) for root in selected])

    by_stratum: dict[str, dict[str, Any]] = {}
    for stratum in sorted(set(strata_by_root.values())):
        roots = sorted(
            root for root, root_stratum in strata_by_root.items() if root_stratum == stratum
        )
        by_stratum[stratum] = {
            "roots": len(roots),
            "root_macro_single_factor_edge_exact": metric("edge_exact", roots),
            "root_macro_mapping_edge_exact": metric("mapping_edge_exact", roots),
            "root_macro_response_edge_exact": metric("response_edge_exact", roots),
            "root_macro_full_rule_exact": metric("full_rule_exact", roots),
        }

    return {
        "roots": len(root_values),
        "samples": len(rows),
        "root_macro_single_factor_edge_exact": metric("edge_exact"),
        "root_macro_mapping_edge_exact": metric("mapping_edge_exact"),
        "root_macro_response_edge_exact": metric("response_edge_exact"),
        "root_macro_full_rule_exact": metric("full_rule_exact"),
        "mapping_exact": _mean(mapping_values),
        "door_response_exact": _mean(response_values),
        "prediction_distribution": dict(sorted(distribution.items())),
        "confusion_matrix": dict(sorted(confusion.items())),
        "by_stratum": by_stratum,
        "root_strata": dict(sorted(strata_by_root.items())),
        "root_values": root_values,
    }


def score_state_predictions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score the three observable state fields with root-level clustering."""

    if not rows:
        raise ContractError("state prediction rows are empty")
    frame_root_ids: set[tuple[str, str]] = set()
    per_field_hits: dict[str, list[float]] = {
        field: [] for field in STATE_TARGET_FIELDS
    }
    per_value_hits: dict[str, dict[str, list[float]]] = {
        field: {value: [] for value in STATE_TARGET_VALUES[field]}
        for field in STATE_TARGET_FIELDS
    }
    state_confusion: dict[str, Counter[str]] = {
        field: Counter() for field in STATE_TARGET_FIELDS
    }
    root_frame_hits: dict[str, list[float]] = defaultdict(list)
    root_field_hits: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {field: [] for field in STATE_TARGET_FIELDS}
    )
    for row in rows:
        frame_id = _plain_identifier(row.get("frame_id"), label="frame_id")
        root_id = _plain_identifier(row.get("root_id"), label="root_id")
        identity = (frame_id, root_id)
        if identity in frame_root_ids:
            raise ContractError("frame_id/root_id pair is duplicated")
        frame_root_ids.add(identity)
        gold = row.get("gold_state")
        predicted = row.get("predicted_state")
        if not isinstance(gold, Mapping) or set(gold) != set(STATE_TARGET_FIELDS):
            raise ContractError("gold_state must contain the canonical three fields")
        for field in STATE_TARGET_FIELDS:
            if gold[field] not in STATE_TARGET_VALUES[field]:
                raise ContractError(f"gold_state contains an invalid {field} value")
        valid_prediction = (
            isinstance(predicted, Mapping)
            and set(predicted) == set(STATE_TARGET_FIELDS)
            and all(
                predicted[field] in STATE_TARGET_VALUES[field]
                for field in STATE_TARGET_FIELDS
            )
        )
        hits: list[float] = []
        for field in STATE_TARGET_FIELDS:
            hit = float(valid_prediction and predicted[field] == gold[field])
            hits.append(hit)
            per_field_hits[field].append(hit)
            gold_value = str(gold[field])
            predicted_value = (
                str(predicted[field]) if valid_prediction else "invalid"
            )
            per_value_hits[field][gold_value].append(hit)
            state_confusion[field][f"{gold_value}->{predicted_value}"] += 1
            root_field_hits[root_id][field].append(hit)
        root_frame_hits[root_id].append(float(all(hits)))

    root_values = {
        root_id: _mean(values) for root_id, values in sorted(root_frame_hits.items())
    }
    root_field_values = {
        root_id: {
            field: _mean(values)
            for field, values in root_field_hits[root_id].items()
        }
        for root_id in sorted(root_field_hits)
    }
    return {
        "roots": len(root_values),
        "frames": len(rows),
        "frame_macro_full_three_field_state_exact": _mean(
            [value for values in root_frame_hits.values() for value in values]
        ),
        "root_macro_full_three_field_state_exact": _mean(list(root_values.values())),
        "per_field_state_exact": {
            field: _mean(values) for field, values in per_field_hits.items()
        },
        "per_field_value_exact": {
            field: {
                value: _mean(values)
                for value, values in per_value_hits[field].items()
            }
            for field in STATE_TARGET_FIELDS
        },
        "per_field_confusion_matrix": {
            field: dict(sorted(state_confusion[field].items()))
            for field in STATE_TARGET_FIELDS
        },
        "root_values": root_values,
        "root_field_values": root_field_values,
    }


def aggregate_seed_rule_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    bootstrap_resamples: int | None = None,
    bootstrap_seed: int | None = None,
) -> dict[str, Any]:
    """Average registered training seeds inside each root before macro reporting."""

    if not reports:
        raise ContractError("seed reports are empty")
    identities: set[Any] = set()
    root_sets: list[set[str]] = []
    root_strata_values: list[dict[str, str]] = []
    for report in reports:
        identity = report.get("training_seed")
        if identity in identities:
            raise ContractError("training_seed is duplicated")
        identities.add(identity)
        values = report.get("root_values")
        if not isinstance(values, Mapping) or not values:
            raise ContractError("seed report lacks root_values")
        root_sets.append({str(root) for root in values})
        strata = report.get("root_strata")
        if not isinstance(strata, Mapping) or set(strata) != set(values):
            raise ContractError("seed report lacks root_strata for every root")
        if any(not isinstance(value, str) or not value for value in strata.values()):
            raise ContractError("seed report contains an invalid stratum")
        root_strata_values.append(
            {str(root): str(stratum) for root, stratum in strata.items()}
        )
    if any(roots != root_sets[0] for roots in root_sets[1:]):
        raise ContractError("training-seed root sets differ")
    if any(value != root_strata_values[0] for value in root_strata_values[1:]):
        raise ContractError("training-seed root strata differ")

    roots = sorted(root_sets[0])
    metrics = (
        "edge_exact",
        "mapping_edge_exact",
        "response_edge_exact",
        "full_rule_exact",
    )
    root_values: dict[str, dict[str, float]] = {}
    for root in roots:
        root_values[root] = {}
        for metric in metrics:
            values = []
            for report in reports:
                value = float(report["root_values"][root][metric])
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ContractError(
                        "seed report contains an invalid bounded root value"
                    )
                values.append(value)
            root_values[root][metric] = _mean(values)
    root_strata = root_strata_values[0]

    def summarize(selected_roots: Sequence[str]) -> dict[str, Any]:
        summary = {
            "roots": len(selected_roots),
            "root_macro_single_factor_edge_exact": _mean(
                [root_values[root]["edge_exact"] for root in selected_roots]
            ),
            "root_macro_mapping_edge_exact": _mean(
                [root_values[root]["mapping_edge_exact"] for root in selected_roots]
            ),
            "root_macro_response_edge_exact": _mean(
                [root_values[root]["response_edge_exact"] for root in selected_roots]
            ),
            "root_macro_full_rule_exact": _mean(
                [root_values[root]["full_rule_exact"] for root in selected_roots]
            ),
        }
        if bootstrap_resamples is not None or bootstrap_seed is not None:
            if (
                bootstrap_resamples is None
                or bootstrap_seed is None
                or bootstrap_resamples <= 0
            ):
                raise ContractError("bootstrap resamples and seed must be set together")
            for offset, (label, metric) in enumerate(
                (
                    ("edge", "edge_exact"),
                    ("full_rule", "full_rule_exact"),
                )
            ):
                interval = root_bootstrap_mean_interval(
                    {root: root_values[root][metric] for root in selected_roots},
                    resamples=bootstrap_resamples,
                    seed=bootstrap_seed + offset,
                )
                summary[f"{label}_bootstrap_ci95"] = interval
        return summary

    overall = summarize(roots)
    by_stratum = {
        stratum: summarize(
            [root for root in roots if root_strata[root] == stratum]
        )
        for stratum in sorted(set(root_strata.values()))
    }
    return {
        "training_seeds": sorted(identities),
        "roots": len(roots),
        **{key: value for key, value in overall.items() if key != "roots"},
        "by_stratum": by_stratum,
        "root_strata": root_strata,
        "root_values": root_values,
    }


def root_bootstrap_mean_interval(
    root_values: Mapping[str, Any],
    *,
    resamples: int,
    seed: int,
) -> dict[str, float]:
    if resamples <= 0 or not root_values:
        raise ContractError("root bootstrap needs positive resamples and nonempty roots")
    values = [float(root_values[root]) for root in sorted(root_values)]
    if any(not math.isfinite(value) for value in values):
        raise ContractError("root bootstrap received a non-finite value")
    rng = random.Random(seed)
    draws = sorted(
        _mean([values[rng.randrange(len(values))] for _ in values])
        for _ in range(resamples)
    )
    low = draws[max(0, math.floor(0.025 * resamples))]
    high = draws[min(resamples - 1, math.ceil(0.975 * resamples) - 1)]
    return {"estimate": _mean(values), "ci95_low": low, "ci95_high": high}


def paired_root_bootstrap_difference(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    metric: str,
    resamples: int,
    seed: int,
) -> dict[str, float]:
    if resamples <= 0:
        raise ContractError("bootstrap resamples must be positive")
    left_values = left.get("root_values")
    right_values = right.get("root_values")
    if not isinstance(left_values, Mapping) or not isinstance(right_values, Mapping):
        raise ContractError("paired bootstrap needs root_values from both reports")
    if set(left_values) != set(right_values) or not left_values:
        raise ContractError("paired bootstrap root sets differ or are empty")
    differences: list[float] = []
    for root in sorted(left_values):
        left_root = left_values[root]
        right_root = right_values[root]
        if not isinstance(left_root, Mapping) or not isinstance(right_root, Mapping):
            raise ContractError("paired report root values must be metric mappings")
        difference = float(left_root[metric]) - float(right_root[metric])
        if not math.isfinite(difference):
            raise ContractError("paired bootstrap received a non-finite value")
        differences.append(difference)
    rng = random.Random(seed)
    draws = sorted(
        _mean([differences[rng.randrange(len(differences))] for _ in differences])
        for _ in range(resamples)
    )
    low = draws[max(0, math.floor(0.025 * resamples))]
    high = draws[min(resamples - 1, math.ceil(0.975 * resamples) - 1)]
    return {
        "difference": _mean(differences),
        "ci95_low": low,
        "ci95_high": high,
    }


def paired_root_bootstrap_linear_contrast(
    reports: Mapping[str, Mapping[str, Any]],
    coefficients: Mapping[str, float],
    *,
    metric: str,
    resamples: int,
    seed: int,
) -> dict[str, float]:
    """Bootstrap a predeclared linear contrast over the shared root panel.

    The resampling unit is the root.  Coefficients are applied inside each root
    before bootstrap sampling, which preserves the paired 2x2 design.
    """

    if resamples <= 0 or not reports or set(reports) != set(coefficients):
        raise ContractError("linear contrast needs one coefficient per report")
    if any(not math.isfinite(float(value)) for value in coefficients.values()):
        raise ContractError("linear contrast coefficients must be finite")
    root_maps: dict[str, Mapping[str, Any]] = {}
    shared_roots: set[str] | None = None
    for name, report in reports.items():
        values = report.get("root_values")
        if not isinstance(values, Mapping) or not values:
            raise ContractError("linear contrast report lacks root_values")
        roots = {str(root) for root in values}
        if shared_roots is None:
            shared_roots = roots
        elif roots != shared_roots:
            raise ContractError("linear contrast root sets differ")
        root_maps[name] = values
    assert shared_roots is not None
    contrasts: list[float] = []
    for root in sorted(shared_roots):
        value = 0.0
        for name, coefficient in coefficients.items():
            root_value = root_maps[name][root]
            if not isinstance(root_value, Mapping) or metric not in root_value:
                raise ContractError("linear contrast root lacks the requested metric")
            component = float(root_value[metric])
            if not math.isfinite(component):
                raise ContractError("linear contrast received a non-finite metric")
            value += float(coefficient) * component
        if not math.isfinite(value):
            raise ContractError("linear contrast produced a non-finite root value")
        contrasts.append(value)
    rng = random.Random(seed)
    draws = sorted(
        _mean([contrasts[rng.randrange(len(contrasts))] for _ in contrasts])
        for _ in range(resamples)
    )
    low = draws[max(0, math.floor(0.025 * resamples))]
    high = draws[min(resamples - 1, math.ceil(0.975 * resamples) - 1)]
    return {
        "estimate": _mean(contrasts),
        "ci95_low": low,
        "ci95_high": high,
    }
