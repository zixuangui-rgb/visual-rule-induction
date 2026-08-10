from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .domain import (
    MAPPING_EDGES,
    RESPONSE_EDGES,
    RULE_FIELDS,
    RULE_ORDER,
    RULE_VALUE_WEIGHTS,
)
from .errors import ContractError


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ContractError("cannot average an empty sequence")
    return sum(values) / len(values)


def select_rule_candidate(
    scores: Mapping[str, Any] | Sequence[Any],
) -> tuple[str, dict[str, float]]:
    if isinstance(scores, Mapping):
        if set(scores) != set(RULE_ORDER):
            raise ContractError("candidate score keys differ from C0-C3")
        normalized = {rule_id: float(scores[rule_id]) for rule_id in RULE_ORDER}
    else:
        if isinstance(scores, (str, bytes)) or len(scores) != 4:
            raise ContractError("candidate score sequence must contain four values")
        normalized = {
            rule_id: float(value)
            for rule_id, value in zip(RULE_ORDER, scores, strict=True)
        }
    if any(not math.isfinite(value) for value in normalized.values()):
        raise ContractError("candidate scores must all be finite")
    best = max(range(4), key=lambda index: (normalized[RULE_ORDER[index]], -index))
    return RULE_ORDER[best], normalized


def _score_quartet(quartet: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    if set(quartet) != set(RULE_ORDER):
        raise ContractError("every scored root must contain C0-C3 exactly once")
    exact = {
        rule_id: float(quartet[rule_id].get("predicted_rule_id") == rule_id)
        for rule_id in RULE_ORDER
    }
    mapping_factor = {
        rule_id: float(
            quartet[rule_id].get("predicted_rule_id") in RULE_ORDER
            and RULE_FIELDS[rule_id]["switch_mapping"]
            == RULE_FIELDS[str(quartet[rule_id]["predicted_rule_id"])]["switch_mapping"]
        )
        for rule_id in RULE_ORDER
    }
    response_factor = {
        rule_id: float(
            quartet[rule_id].get("predicted_rule_id") in RULE_ORDER
            and RULE_FIELDS[rule_id]["door_response"]
            == RULE_FIELDS[str(quartet[rule_id]["predicted_rule_id"])]["door_response"]
        )
        for rule_id in RULE_ORDER
    }
    mapping = [exact[left] * exact[right] for left, right in MAPPING_EDGES]
    response = [exact[left] * exact[right] for left, right in RESPONSE_EDGES]
    return {
        "edge_exact": _mean([*mapping, *response]),
        "mapping_edge_exact": _mean(mapping),
        "response_edge_exact": _mean(response),
        "full_rule_exact": _mean(list(exact.values())),
        "mapping_exact": _mean(list(mapping_factor.values())),
        "door_response_exact": _mean(list(response_factor.values())),
    }


def score_rule_predictions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ContractError("prediction rows are empty")
    sample_ids: set[str] = set()
    by_root: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    root_strata: dict[str, str] = {}
    distribution: Counter[str] = Counter()
    confusion: Counter[str] = Counter()
    mapping_hits: list[float] = []
    response_hits: list[float] = []
    for row in rows:
        sample_id = row.get("sample_id")
        root_id = row.get("root_id")
        gold = row.get("gold_rule_id")
        predicted = row.get("predicted_rule_id")
        stratum = row.get("stratum", "iid")
        if "candidate_field_scores" in row:
            field_scores = row.get("candidate_field_scores")
            declared_scores = row.get("candidate_scores")
            if (
                not isinstance(field_scores, Mapping)
                or set(field_scores) != set(RULE_ORDER)
                or not isinstance(declared_scores, Mapping)
                or set(declared_scores) != set(RULE_ORDER)
            ):
                raise ContractError("formal candidate score grid differs")
            recomputed: dict[str, float] = {}
            for rule_id in RULE_ORDER:
                fields = field_scores[rule_id]
                if not isinstance(fields, Mapping) or set(fields) != set(
                    RULE_VALUE_WEIGHTS
                ):
                    raise ContractError("formal candidate field scores differ")
                values = {field: float(fields[field]) for field in RULE_VALUE_WEIGHTS}
                if any(not math.isfinite(value) for value in values.values()):
                    raise ContractError("formal candidate field score is non-finite")
                recomputed[rule_id] = sum(
                    RULE_VALUE_WEIGHTS[field] * values[field]
                    for field in RULE_VALUE_WEIGHTS
                )
                if not math.isclose(
                    float(declared_scores[rule_id]), recomputed[rule_id], abs_tol=1e-12
                ):
                    raise ContractError(
                        "declared candidate score is not factor-balanced"
                    )
            recomputed_prediction, _ = select_rule_candidate(recomputed)
            if predicted != recomputed_prediction:
                raise ContractError(
                    "predicted rule differs from candidate-score argmax"
                )
        if (
            not isinstance(sample_id, str)
            or not sample_id
            or sample_id in sample_ids
            or not isinstance(root_id, str)
            or not root_id
            or gold not in RULE_ORDER
            or gold in by_root[root_id]
            or not isinstance(stratum, str)
            or not stratum
        ):
            raise ContractError("prediction identity, gold rule, or stratum is invalid")
        sample_ids.add(sample_id)
        by_root[root_id][str(gold)] = row
        if root_strata.setdefault(root_id, stratum) != stratum:
            raise ContractError("one root spans multiple strata")
        valid = predicted in RULE_ORDER
        prediction_key = str(predicted) if valid else "invalid"
        distribution[prediction_key] += 1
        confusion[f"{gold}->{prediction_key}"] += 1
        if valid:
            mapping_hits.append(
                float(
                    RULE_FIELDS[str(gold)]["switch_mapping"]
                    == RULE_FIELDS[str(predicted)]["switch_mapping"]
                )
            )
            response_hits.append(
                float(
                    RULE_FIELDS[str(gold)]["door_response"]
                    == RULE_FIELDS[str(predicted)]["door_response"]
                )
            )
        else:
            mapping_hits.append(0.0)
            response_hits.append(0.0)
    root_values = {
        root_id: _score_quartet(quartet) for root_id, quartet in sorted(by_root.items())
    }

    def summarize(roots: Sequence[str]) -> dict[str, Any]:
        return {
            "roots": len(roots),
            "root_macro_single_factor_edge_exact": _mean(
                [root_values[root]["edge_exact"] for root in roots]
            ),
            "root_macro_mapping_edge_exact": _mean(
                [root_values[root]["mapping_edge_exact"] for root in roots]
            ),
            "root_macro_response_edge_exact": _mean(
                [root_values[root]["response_edge_exact"] for root in roots]
            ),
            "root_macro_full_rule_exact": _mean(
                [root_values[root]["full_rule_exact"] for root in roots]
            ),
        }

    roots = sorted(root_values)
    by_stratum = {
        stratum: summarize([root for root in roots if root_strata[root] == stratum])
        for stratum in sorted(set(root_strata.values()))
    }
    overall = summarize(roots)
    return {
        **overall,
        "samples": len(rows),
        "mapping_exact": _mean(mapping_hits),
        "door_response_exact": _mean(response_hits),
        "prediction_distribution": dict(sorted(distribution.items())),
        "confusion_matrix": dict(sorted(confusion.items())),
        "by_stratum": by_stratum,
        "root_strata": dict(sorted(root_strata.items())),
        "root_values": root_values,
        "performance_gate": None,
    }


def root_bootstrap_mean_interval(
    root_values: Mapping[str, Any], *, resamples: int, seed: int
) -> dict[str, float]:
    if resamples <= 0 or not root_values:
        raise ContractError("root bootstrap needs roots and positive resamples")
    values = [float(root_values[root]) for root in sorted(root_values)]
    if any(not math.isfinite(value) for value in values):
        raise ContractError("root bootstrap received a non-finite value")
    rng = random.Random(seed)
    draws = sorted(
        _mean([values[rng.randrange(len(values))] for _ in values])
        for _ in range(resamples)
    )
    return {
        "estimate": _mean(values),
        "ci95_low": draws[max(0, math.floor(0.025 * resamples))],
        "ci95_high": draws[min(resamples - 1, math.ceil(0.975 * resamples) - 1)],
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
    if (
        not isinstance(left_values, Mapping)
        or not isinstance(right_values, Mapping)
        or not left_values
        or set(left_values) != set(right_values)
        or resamples <= 0
    ):
        raise ContractError("paired bootstrap requires the same nonempty root panel")
    differences: dict[str, float] = {}
    for root in sorted(left_values):
        left_root = left_values[root]
        right_root = right_values[root]
        if (
            not isinstance(left_root, Mapping)
            or not isinstance(right_root, Mapping)
            or metric not in left_root
            or metric not in right_root
        ):
            raise ContractError("paired root lacks the requested metric")
        value = float(left_root[metric]) - float(right_root[metric])
        if not math.isfinite(value):
            raise ContractError("paired difference is non-finite")
        differences[root] = value
    interval = root_bootstrap_mean_interval(differences, resamples=resamples, seed=seed)
    return {
        "difference": interval["estimate"],
        "ci95_low": interval["ci95_low"],
        "ci95_high": interval["ci95_high"],
    }


def aggregate_seed_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    expected_seeds: Sequence[int] = (2026081601, 2026081602, 2026081603),
) -> dict[str, Any]:
    if not reports:
        raise ContractError("seed reports are empty")
    seeds: set[int] = set()
    root_maps: list[Mapping[str, Any]] = []
    strata: Mapping[str, Any] | None = None
    for report in reports:
        seed = report.get("training_seed")
        values = report.get("root_values")
        current_strata = report.get("root_strata")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed in seeds
            or not isinstance(values, Mapping)
            or not values
            or not isinstance(current_strata, Mapping)
            or set(values) != set(current_strata)
        ):
            raise ContractError("seed report identity or root panel is invalid")
        seeds.add(seed)
        root_maps.append(values)
        if strata is None:
            strata = current_strata
        elif dict(strata) != dict(current_strata):
            raise ContractError("training-seed strata differ")
    if seeds != set(expected_seeds) or len(reports) != len(tuple(expected_seeds)):
        raise ContractError(
            "seed aggregation requires exactly the three registered seeds"
        )
    root_set = set(root_maps[0])
    if any(set(values) != root_set for values in root_maps[1:]):
        raise ContractError("training-seed root panels differ")
    metrics = (
        "edge_exact",
        "mapping_edge_exact",
        "response_edge_exact",
        "full_rule_exact",
        "mapping_exact",
        "door_response_exact",
    )
    root_values: dict[str, dict[str, float]] = {}
    for root in sorted(root_set):
        root_values[root] = {}
        for metric in metrics:
            values = [float(report[root][metric]) for report in root_maps]
            if any(not math.isfinite(value) for value in values):
                raise ContractError("seed report contains a non-finite root metric")
            root_values[root][metric] = _mean(values)
    assert strata is not None
    interval_by_metric = {
        metric: root_bootstrap_mean_interval(
            {root: values[metric] for root, values in root_values.items()},
            resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        for metric in metrics
    }

    def summarize_roots(roots: Sequence[str]) -> dict[str, Any]:
        if not roots:
            raise ContractError("one registered stratum has no roots")
        return {
            "roots": len(roots),
            "root_macro_single_factor_edge_exact": _mean(
                [root_values[root]["edge_exact"] for root in roots]
            ),
            "root_macro_mapping_edge_exact": _mean(
                [root_values[root]["mapping_edge_exact"] for root in roots]
            ),
            "root_macro_response_edge_exact": _mean(
                [root_values[root]["response_edge_exact"] for root in roots]
            ),
            "root_macro_full_rule_exact": _mean(
                [root_values[root]["full_rule_exact"] for root in roots]
            ),
            "mapping_exact": _mean(
                [root_values[root]["mapping_exact"] for root in roots]
            ),
            "door_response_exact": _mean(
                [root_values[root]["door_response_exact"] for root in roots]
            ),
        }

    roots_by_stratum = {
        stratum: sorted(root for root in root_values if strata[root] == stratum)
        for stratum in sorted(set(strata.values()))
    }
    return {
        "training_seeds": sorted(seeds),
        "roots": len(root_values),
        "root_macro_single_factor_edge_exact": interval_by_metric["edge_exact"][
            "estimate"
        ],
        "edge_bootstrap_ci95": interval_by_metric["edge_exact"],
        "root_macro_mapping_edge_exact": interval_by_metric["mapping_edge_exact"][
            "estimate"
        ],
        "mapping_edge_bootstrap_ci95": interval_by_metric["mapping_edge_exact"],
        "root_macro_response_edge_exact": interval_by_metric["response_edge_exact"][
            "estimate"
        ],
        "response_edge_bootstrap_ci95": interval_by_metric["response_edge_exact"],
        "root_macro_full_rule_exact": interval_by_metric["full_rule_exact"]["estimate"],
        "full_rule_bootstrap_ci95": interval_by_metric["full_rule_exact"],
        "mapping_exact": interval_by_metric["mapping_exact"]["estimate"],
        "mapping_exact_bootstrap_ci95": interval_by_metric["mapping_exact"],
        "door_response_exact": interval_by_metric["door_response_exact"]["estimate"],
        "door_response_exact_bootstrap_ci95": interval_by_metric["door_response_exact"],
        "by_stratum": {
            stratum: summarize_roots(roots)
            for stratum, roots in roots_by_stratum.items()
        },
        "root_strata": dict(strata),
        "root_values": root_values,
        "uncertainty_scope": (
            "roots bootstrap after averaging the three registered training seeds; "
            "does not estimate population variance over random initializations"
        ),
        "performance_gate": None,
    }


def paired_stratum_bootstrap_differences(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    strata: Sequence[str],
    resamples: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Exploratory paired effect inside each registered confirmation stratum."""

    left_values = left.get("root_values")
    right_values = right.get("root_values")
    left_strata = left.get("root_strata")
    right_strata = right.get("root_strata")
    if (
        not isinstance(left_values, Mapping)
        or not isinstance(right_values, Mapping)
        or not isinstance(left_strata, Mapping)
        or not isinstance(right_strata, Mapping)
        or set(left_values) != set(right_values)
        or dict(left_strata) != dict(right_strata)
    ):
        raise ContractError("stratified comparison requires one paired root panel")
    result: dict[str, dict[str, float]] = {}
    for stratum in strata:
        roots = sorted(root for root in left_values if left_strata[root] == stratum)
        if not roots:
            raise ContractError("registered comparison stratum is empty")
        result[stratum] = paired_root_bootstrap_difference(
            {"root_values": {root: left_values[root] for root in roots}},
            {"root_values": {root: right_values[root] for root in roots}},
            metric="edge_exact",
            resamples=resamples,
            seed=seed,
        )
    if set(left_strata.values()) != set(strata):
        raise ContractError("report strata differ from the registered panel")
    return result


def aggregate_registered_seed_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    recipe_id: str,
    config: Mapping[str, Any],
    checkpoint_registry: Mapping[str, Any] | str,
) -> dict[str, Any]:
    """Formal three-seed aggregation bound to one frozen recipe and panel."""

    from .registry import validate_checkpoint_registry

    registry = validate_checkpoint_registry(checkpoint_registry, config)
    registered = {
        (entry["recipe_id"], entry["training_seed"]): entry["checkpoint_identity"]
        for entry in registry["entries"]
    }
    expected_seeds = tuple(config["training"]["training_seeds"])
    for report in reports:
        seed = report.get("training_seed")
        if (
            report.get("protocol_id") != config["protocol_id"]
            or report.get("recipe_id") != recipe_id
            or report.get("split") != "confirmation"
            or report.get("checkpoint_identity") != registered.get((recipe_id, seed))
            or report.get("roots") != config["data"]["root_counts"]["confirmation"]
        ):
            raise ContractError("formal seed report differs from its frozen registry")
    result = aggregate_seed_reports(
        reports,
        bootstrap_resamples=int(config["evaluation"]["root_bootstrap_resamples"]),
        bootstrap_seed=int(config["evaluation"]["root_bootstrap_seed"]),
        expected_seeds=expected_seeds,
    )
    result.update(
        {
            "protocol_id": config["protocol_id"],
            "recipe_id": recipe_id,
            "split": "confirmation",
            "checkpoint_registry_sha256": registry["registry_sha256"],
        }
    )
    return result


def aggregate_suite_confirmation(
    reports_by_recipe: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    config: Mapping[str, Any],
    checkpoint_registry: Mapping[str, Any] | str,
    confirmation_registry: Mapping[str, Any] | str,
    confirmation_authorization: Mapping[str, Any] | str,
) -> dict[str, Any]:
    """Aggregate all seven recipes and the five pre-registered shared-control effects."""

    from .contract import EXPECTED_RECIPE_IDS
    from .registry import (
        validate_checkpoint_registry,
        validate_confirmation_authorization,
        validate_confirmation_registry,
    )

    if set(reports_by_recipe) != set(EXPECTED_RECIPE_IDS) or len(
        reports_by_recipe
    ) != len(EXPECTED_RECIPE_IDS):
        raise ContractError(
            "suite aggregation requires exactly all seven registered recipes"
        )
    checkpoints = validate_checkpoint_registry(checkpoint_registry, config)
    panel = validate_confirmation_registry(confirmation_registry, config)
    authorization = validate_confirmation_authorization(
        confirmation_authorization, config
    )
    if (
        authorization["checkpoint_registry_sha256"] != checkpoints["registry_sha256"]
        or authorization["confirmation_registry_sha256"] != panel["registry_sha256"]
        or any(
            authorization[key] != panel[key]
            for key in (
                "panel_status",
                "labels_sealed",
                "independent_confirmation_claim_allowed",
                "claim_scope",
            )
        )
    ):
        raise ContractError(
            "suite reports are not authorized for these live registries"
        )
    panel_roots = {
        root for roots in panel["root_ids_by_stratum"].values() for root in roots
    }
    for reports in reports_by_recipe.values():
        for report in reports:
            if (
                report.get("checkpoint_registry_sha256")
                != checkpoints["registry_sha256"]
                or report.get("confirmation_registry_sha256")
                != panel["registry_sha256"]
                or report.get("confirmation_authorization_sha256")
                != authorization["authorization_sha256"]
                or any(
                    report.get(key) != panel[key]
                    for key in (
                        "panel_status",
                        "labels_sealed",
                        "independent_confirmation_claim_allowed",
                        "claim_scope",
                    )
                )
                or set(report.get("root_values", {})) != panel_roots
            ):
                raise ContractError("one report differs from the authorized live panel")
    aggregates = {
        recipe: aggregate_registered_seed_reports(
            reports_by_recipe[recipe],
            recipe_id=recipe,
            config=config,
            checkpoint_registry=checkpoint_registry,
        )
        for recipe in EXPECTED_RECIPE_IDS
    }
    control = aggregates["common.global16_reference"]
    treatments = tuple(
        comparison["treatment"]
        for comparison in config["evaluation"]["main_comparisons"]
    )
    comparisons = {
        recipe: paired_root_bootstrap_difference(
            aggregates[recipe],
            control,
            metric="edge_exact",
            resamples=int(config["evaluation"]["root_bootstrap_resamples"]),
            seed=int(config["evaluation"]["root_bootstrap_seed"]),
        )
        for recipe in treatments
    }
    comparisons_by_stratum = {
        recipe: paired_stratum_bootstrap_differences(
            aggregates[recipe],
            control,
            strata=tuple(config["data"]["confirmation_strata"]),
            resamples=int(config["evaluation"]["root_bootstrap_resamples"]),
            seed=int(config["evaluation"]["root_bootstrap_seed"]),
        )
        for recipe in treatments
    }
    ranking = sorted(
        treatments,
        key=lambda recipe: (-comparisons[recipe]["difference"], recipe),
    )
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "split": "confirmation",
        "checkpoint_registry_sha256": checkpoints["registry_sha256"],
        "confirmation_registry_sha256": panel["registry_sha256"],
        "confirmation_authorization_sha256": authorization["authorization_sha256"],
        "panel_status": panel["panel_status"],
        "labels_sealed": panel["labels_sealed"],
        "independent_confirmation_claim_allowed": panel[
            "independent_confirmation_claim_allowed"
        ],
        "claim_scope": panel["claim_scope"],
        "recipe_aggregates": aggregates,
        "primary_comparisons_vs_shared_control": comparisons,
        "exploratory_comparisons_by_stratum": comparisons_by_stratum,
        "development_point_estimate_ranking": ranking,
        "multiple_comparison_policy": (
            "no_familywise_correction; intervals are individual pre-registered effect "
            "estimates; ranking is a next-round development decision only"
        ),
        "stratum_comparison_policy": (
            "exploratory diagnostics only; no multiplicity correction and no "
            "stratum-specific confirmatory claim"
        ),
        "suite_wide_winner_claim_allowed": False,
        "performance_gate": None,
    }
