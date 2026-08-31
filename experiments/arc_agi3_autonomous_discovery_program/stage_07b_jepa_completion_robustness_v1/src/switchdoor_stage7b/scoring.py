"""Fixed-denominator, root-first factorial scoring for Stage 7B confirmation."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .config import (
    ARM_ROWS,
    BASE_FAMILIES,
    HEAD_SLOTS,
    MAPPINGS,
    PROTOCOL_ID,
    load_config,
    scientific_config_sha256,
)
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .design import validate_confirmation_roster
from .replay import AUDIT_SCHEMA, EPISODE_SCHEMA, INCIDENT_FIELDS, validate_execution_audit

SCORE_SCHEMA = "switchdoor-stage7b-confirmation-score-v1"
RESULT_STATES = (
    "INVALID_EXECUTION_CONTRACT",
    "VALID_COMBINED_COMPLETION_GAIN_UNCONFIRMED",
    "VALID_COMBINED_GAIN_UNDISTRIBUTED",
    "VALID_DISTRIBUTED_GAIN_COST_UNCONFIRMED",
    "VALID_DISTRIBUTED_COST_GAIN_RULE_SENSITIVITY_UNCONFIRMED",
    "QUALIFIED_JEPA_COMPLETION_ROBUSTNESS",
)
FACTOR_ATTRIBUTION_FIELDS = (
    "aggregation_main_effect_positive_supported",
    "horizon_main_effect_positive_supported",
    "interaction_positive_supported",
)
EPISODE_IDENTITY_FIELDS = (
    "root_id",
    "mapping",
    "base_family_id",
    "arm_id",
    "head_or_ensemble_id",
    "readout_aggregation",
    "planning_horizon",
    "typed_rule_condition",
    "ensemble_head_slots",
    "execution_stack_sha256",
)
EPISODE_FIELDS = {
    "schema",
    "protocol_id",
    "row_id",
    *EPISODE_IDENTITY_FIELDS,
    "completed_levels",
    "l2_action_cap_hit",
    "l3_action_cap_hit",
    "episode_penalized_primitive_action_cost",
    "full_two_level_completion",
    "decision_count",
    "model_output_failure_count",
    "fallback_action_count",
    "guard_intervention_count",
    "self_loop_count",
    "short_cycle_count",
    "predictor_node_count",
    "predictor_batch_call_count",
    "readout_node_count",
    "readout_call_count",
    "wall_time_seconds",
}
METRICS = (
    "completion",
    "completed_levels",
    "cost",
    "l2_cap",
    "l3_cap",
    "model_output_failures",
    "fallback_actions",
    "guard_interventions",
    "self_loops",
    "short_cycles",
    "predictor_nodes",
    "predictor_batch_calls",
    "readout_nodes",
    "readout_calls",
    "wall_time_seconds",
)
CONTRAST_NAMES = (
    "primary_completion",
    "cost_saving",
    "rule_completion",
    "rule_cost",
    "aggregation_main_effect",
    "horizon_main_effect",
    "interaction",
)
SCORE_FIELDS = {
    "schema",
    "protocol_id",
    "formal_model_result",
    "scientific_config_sha256",
    "scientific_freeze_sha256",
    "source_revision",
    "core_source_manifest_sha256",
    "model_roster_lock_sha256",
    "exclusion_union_sha256",
    "confirmation_root_manifest_sha256",
    "confirmation_roster_sha256",
    "first_final_claim_set_sha256",
    "finalization_receipt_set_sha256",
    "claim_ledger_snapshot_sha256",
    "raw_trace_set_sha256",
    "replayed_episode_set_sha256",
    "execution_audit_sha256",
    "fixed_denominator",
    "cell_aggregates",
    "contrasts",
    "factor_attribution",
    "distributed_success",
    "anonymous_single_head_dispersion",
    "incidents_and_deviations",
    "result_state",
    "score_sha256",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def _finite(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        _fail(f"{label} must be finite")
    return result


def _nonnegative_int(value: Any, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        _fail(f"{label} must be a non-negative integer")
    return value


def _episode_metrics(row: Mapping[str, Any]) -> dict[str, float]:
    completed = _nonnegative_int(row.get("completed_levels"), label="completed levels")
    if completed > 2:
        _fail("completed levels cannot exceed two")
    l2_cap = row.get("l2_action_cap_hit")
    l3_cap = row.get("l3_action_cap_hit")
    full = row.get("full_two_level_completion")
    if not isinstance(l2_cap, bool) or not isinstance(l3_cap, bool) or not isinstance(full, bool):
        _fail("episode completion/cap fields must be booleans")
    if completed != int(not l2_cap) + int(not l3_cap) or full != (completed == 2):
        _fail("episode completion fields are internally inconsistent")
    counter_map = {
        "model_output_failures": "model_output_failure_count",
        "fallback_actions": "fallback_action_count",
        "guard_interventions": "guard_intervention_count",
        "self_loops": "self_loop_count",
        "short_cycles": "short_cycle_count",
        "predictor_nodes": "predictor_node_count",
        "predictor_batch_calls": "predictor_batch_call_count",
        "readout_nodes": "readout_node_count",
        "readout_calls": "readout_call_count",
    }
    metrics = {
        "completion": float(full),
        "completed_levels": float(completed),
        "cost": _finite(row.get("episode_penalized_primitive_action_cost"), label="episode cost"),
        "l2_cap": float(l2_cap),
        "l3_cap": float(l3_cap),
        "wall_time_seconds": _finite(row.get("wall_time_seconds"), label="wall time"),
    }
    if metrics["cost"] < 0 or metrics["wall_time_seconds"] < 0:
        _fail("cost and wall time must be non-negative")
    for metric, field in counter_map.items():
        metrics[metric] = float(_nonnegative_int(row.get(field), label=field))
    if metrics["fallback_actions"] > _nonnegative_int(
        row.get("decision_count"), label="decision count"
    ):
        _fail("fallback actions exceed decisions")
    return metrics


def _validate_episode_rows(
    episodes: Sequence[Mapping[str, Any]], roster: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if len(episodes) != 8_448:
        _fail("formal score requires all 8448 replayed episode rows")
    expected = {row["row_id"]: row for row in roster["rows"]}
    observed: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        require_exact_fields(episode, EPISODE_FIELDS, label="replayed episode")
        if episode.get("schema") != EPISODE_SCHEMA or episode.get("protocol_id") != PROTOCOL_ID:
            _fail("replayed episode schema or protocol is invalid")
        row_id = episode.get("row_id")
        if row_id not in expected or row_id in observed:
            _fail("replayed episode formal key is missing, duplicated, or extra")
        expected_row = expected[str(row_id)]
        if any(episode.get(field) != expected_row.get(field) for field in EPISODE_IDENTITY_FIELDS):
            _fail("replayed episode identity differs from the confirmation roster")
        observed[str(row_id)] = dict(episode)
        metrics[str(row_id)] = _episode_metrics(episode)
    if set(observed) != set(expected):
        _fail("fixed denominator does not match the registered roster")
    return [observed[row_id] for row_id in sorted(observed)], metrics


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values or not 0 <= probability <= 1:
        _fail("quantile input is invalid")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _interval(draws: Sequence[float], confidence: float) -> list[float]:
    alpha = 1.0 - confidence
    return [_quantile(draws, alpha / 2), _quantile(draws, 1.0 - alpha / 2)]


def _bootstrap_all(
    contrasts: Mapping[str, Sequence[float]], *, draws: int, seed: int
) -> dict[str, dict[str, Any]]:
    if set(len(values) for values in contrasts.values()) != {128} or draws != 10_000:
        _fail("bootstrap requires complete 128-root contrast vectors and 10000 draws")
    names = list(contrasts)
    rng = random.Random(seed)
    samples = {name: [] for name in names}
    for _ in range(draws):
        indices = [rng.randrange(128) for _ in range(128)]
        for name in names:
            samples[name].append(statistics.fmean(contrasts[name][index] for index in indices))
    mechanism = {"aggregation_main_effect", "horizon_main_effect", "interaction"}
    result: dict[str, dict[str, Any]] = {}
    for name in names:
        confidence = 0.9833333333333333 if name in mechanism else 0.95
        result[name] = {
            "estimate": statistics.fmean(contrasts[name]),
            "confidence_level": confidence,
            "ci": _interval(samples[name], confidence),
            "independent_roots_n": 128,
            "bootstrap_draws": draws,
            "bootstrap_seed": seed,
        }
    return result


def _aggregate_by_root_arm(
    episodes: Sequence[Mapping[str, Any]], metrics: Mapping[str, Mapping[str, float]]
) -> tuple[list[str], dict[str, dict[str, dict[str, float]]]]:
    grouped: dict[tuple[str, str], list[Mapping[str, float]]] = defaultdict(list)
    roots: set[str] = set()
    for row in episodes:
        root = str(row["root_id"])
        roots.add(root)
        grouped[(root, str(row["arm_id"]))].append(metrics[str(row["row_id"])])
    ordered_roots = sorted(roots)
    if len(ordered_roots) != 128:
        _fail("episode rows do not contain 128 independent roots")
    expected_per_root = {
        "single_h1_true": 24,
        "mean4_h1_true": 6,
        "single_d2_true": 24,
        "mean4_d2_true": 6,
        "mean4_d2_wrong": 6,
    }
    result: dict[str, dict[str, dict[str, float]]] = {}
    for root in ordered_roots:
        result[root] = {}
        for arm, count in expected_per_root.items():
            rows = grouped[(root, arm)]
            if len(rows) != count:
                _fail("root-within repeated-measure denominator changed")
            result[root][arm] = {
                metric: statistics.fmean(row[metric] for row in rows) for metric in METRICS
            }
    return ordered_roots, result


def _cell_aggregates(
    roots: Sequence[str], root_arm: Mapping[str, Mapping[str, Mapping[str, float]]]
) -> dict[str, dict[str, float | int]]:
    return {
        arm: {
            "independent_roots_n": 128,
            **{
                metric: statistics.fmean(root_arm[root][arm][metric] for root in roots)
                for metric in METRICS
            },
        }
        for arm in ARM_ROWS
    }


def _contrast_vectors(
    roots: Sequence[str], root_arm: Mapping[str, Mapping[str, Mapping[str, float]]]
) -> dict[str, list[float]]:
    result: dict[str, list[float]] = defaultdict(list)
    for root in roots:
        cells = root_arm[root]
        a = cells["single_h1_true"]
        b = cells["mean4_h1_true"]
        c = cells["single_d2_true"]
        d = cells["mean4_d2_true"]
        wrong = cells["mean4_d2_wrong"]
        result["primary_completion"].append(d["completion"] - a["completion"])
        result["cost_saving"].append(a["cost"] - d["cost"])
        result["rule_completion"].append(d["completion"] - wrong["completion"])
        result["rule_cost"].append(wrong["cost"] - d["cost"])
        result["aggregation_main_effect"].append(
            0.5 * ((b["completion"] - a["completion"]) + (d["completion"] - c["completion"]))
        )
        result["horizon_main_effect"].append(
            0.5 * ((c["completion"] - a["completion"]) + (d["completion"] - b["completion"]))
        )
        result["interaction"].append(
            d["completion"] - b["completion"] - c["completion"] + a["completion"]
        )
    return dict(result)


def _distributed_success(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cells: list[int] = []
    all_success_roots: set[str] = set()
    for base in BASE_FAMILIES:
        for mapping in MAPPINGS:
            roots = {
                str(row["root_id"])
                for row in episodes
                if row["arm_id"] == "mean4_d2_true"
                and row["base_family_id"] == base
                and row["mapping"] == mapping
                and row["full_two_level_completion"] is True
            }
            cells.append(len(roots))
            all_success_roots.update(roots)
    minimum = load_config()["qualification"][
        "distributed_success_min_distinct_roots_per_base_mapping"
    ]
    return {
        "cell_order": [
            "base0_mapping0",
            "base0_mapping1",
            "base1_mapping0",
            "base1_mapping1",
            "base2_mapping0",
            "base2_mapping1",
        ],
        "distinct_success_roots_by_cell": cells,
        "minimum_required_per_cell": minimum,
        "all_six_cells_meet_minimum": all(value >= minimum for value in cells),
        "distinct_success_roots_any_cell": len(all_success_roots),
    }


def _anonymous_head_dispersion(
    episodes: Sequence[Mapping[str, Any]], metrics: Mapping[str, Mapping[str, float]]
) -> dict[str, Any]:
    by_cell_arm: dict[tuple[str, str, str], list[Mapping[str, float]]] = defaultdict(list)
    for row in episodes:
        if row["arm_id"] not in {"single_h1_true", "single_d2_true"}:
            continue
        by_cell_arm[
            (str(row["base_family_id"]), str(row["head_or_ensemble_id"]), str(row["arm_id"]))
        ].append(metrics[str(row["row_id"])])
    h1_completion: list[float] = []
    d2_completion: list[float] = []
    h1_cost: list[float] = []
    d2_cost: list[float] = []
    for base in BASE_FAMILIES:
        for slot in HEAD_SLOTS:
            h1 = by_cell_arm[(base, slot, "single_h1_true")]
            d2 = by_cell_arm[(base, slot, "single_d2_true")]
            if len(h1) != 256 or len(d2) != 256:
                _fail("single-head cell does not contain 128 roots x two mappings")
            h1_completion.append(statistics.fmean(row["completion"] for row in h1))
            d2_completion.append(statistics.fmean(row["completion"] for row in d2))
            h1_cost.append(statistics.fmean(row["cost"] for row in h1))
            d2_cost.append(statistics.fmean(row["cost"] for row in d2))

    def summary(values: Sequence[float]) -> dict[str, float]:
        return {
            "min": min(values),
            "median": statistics.median(values),
            "max": max(values),
            "population_std": statistics.pstdev(values),
        }

    completion_deltas = [d2 - h1 for h1, d2 in zip(h1_completion, d2_completion, strict=True)]
    cost_savings = [h1 - d2 for h1, d2 in zip(h1_cost, d2_cost, strict=True)]
    return {
        "anonymous_single_head_cells_n": 12,
        "h1_completion": summary(h1_completion),
        "d2_completion": summary(d2_completion),
        "h1_cost": summary(h1_cost),
        "d2_cost": summary(d2_cost),
        "positive_horizon_completion_cell_count": sum(value > 0 for value in completion_deltas),
        "positive_horizon_cost_saving_cell_count": sum(value > 0 for value in cost_savings),
    }


def _factor_attribution(contrasts: Mapping[str, Mapping[str, Any]]) -> dict[str, bool] | None:
    primary = contrasts["primary_completion"]
    if primary["estimate"] <= 0 or primary["ci"][0] <= 0:
        return None
    return {
        "aggregation_main_effect_positive_supported": (
            contrasts["aggregation_main_effect"]["estimate"] > 0
            and contrasts["aggregation_main_effect"]["ci"][0] > 0
        ),
        "horizon_main_effect_positive_supported": (
            contrasts["horizon_main_effect"]["estimate"] > 0
            and contrasts["horizon_main_effect"]["ci"][0] > 0
        ),
        "interaction_positive_supported": (
            contrasts["interaction"]["estimate"] > 0 and contrasts["interaction"]["ci"][0] > 0
        ),
    }


def _result_state(
    contrasts: Mapping[str, Mapping[str, Any]], distributed: Mapping[str, Any]
) -> str:
    primary = contrasts["primary_completion"]
    cost = contrasts["cost_saving"]
    rule = contrasts["rule_completion"]
    if primary["estimate"] <= 0 or primary["ci"][0] <= 0:
        return "VALID_COMBINED_COMPLETION_GAIN_UNCONFIRMED"
    if not distributed["all_six_cells_meet_minimum"]:
        return "VALID_COMBINED_GAIN_UNDISTRIBUTED"
    if cost["estimate"] <= 0 or cost["ci"][0] <= 0:
        return "VALID_DISTRIBUTED_GAIN_COST_UNCONFIRMED"
    if rule["estimate"] <= 0 or rule["ci"][0] <= 0:
        return "VALID_DISTRIBUTED_COST_GAIN_RULE_SENSITIVITY_UNCONFIRMED"
    return "QUALIFIED_JEPA_COMPLETION_ROBUSTNESS"


def score_confirmation(
    *,
    roster: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
    execution_audit: Mapping[str, Any],
) -> dict[str, Any]:
    frozen_roster = validate_confirmation_roster(roster)
    validated_episodes, metrics = _validate_episode_rows(episodes, frozen_roster)
    audit = validate_execution_audit(
        execution_audit, roster=frozen_roster, episodes=validated_episodes
    )
    roots, root_arm = _aggregate_by_root_arm(validated_episodes, metrics)
    vectors = _contrast_vectors(roots, root_arm)
    bootstrap = load_config()["statistics"]["bootstrap"]
    contrasts = _bootstrap_all(vectors, draws=bootstrap["draws"], seed=bootstrap["seed"])
    distributed = _distributed_success(validated_episodes)
    result = {
        "schema": SCORE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "formal_model_result": True,
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_freeze_sha256": audit["scientific_freeze_sha256"],
        "source_revision": audit["source_revision"],
        "core_source_manifest_sha256": audit["core_source_manifest_sha256"],
        "model_roster_lock_sha256": audit["model_roster_lock_sha256"],
        "exclusion_union_sha256": audit["exclusion_union_sha256"],
        "confirmation_root_manifest_sha256": audit["confirmation_root_manifest_sha256"],
        "confirmation_roster_sha256": frozen_roster["confirmation_roster_sha256"],
        "first_final_claim_set_sha256": audit["first_final_claim_set_sha256"],
        "finalization_receipt_set_sha256": audit["finalization_receipt_set_sha256"],
        "claim_ledger_snapshot_sha256": audit["claim_ledger_snapshot_sha256"],
        "raw_trace_set_sha256": audit["raw_trace_set_sha256"],
        "replayed_episode_set_sha256": canonical_sha256(validated_episodes),
        "execution_audit_sha256": audit["execution_audit_sha256"],
        "fixed_denominator": {
            "independent_roots_expected_observed": [128, 128],
            "blocks_expected_observed": [768, 768],
            "episode_rows_expected_observed": [8_448, 8_448],
            "arm_rows": dict(ARM_ROWS),
            "complete": True,
        },
        "cell_aggregates": _cell_aggregates(roots, root_arm),
        "contrasts": contrasts,
        "factor_attribution": _factor_attribution(contrasts),
        "distributed_success": distributed,
        "anonymous_single_head_dispersion": _anonymous_head_dispersion(validated_episodes, metrics),
        "incidents_and_deviations": dict(audit["incidents_and_deviations"]),
        "result_state": _result_state(contrasts, distributed),
    }
    result["score_sha256"] = canonical_sha256(result)
    return result


def _validate_fixed_denominator(value: Any) -> None:
    if not isinstance(value, Mapping):
        _fail("formal score fixed denominator is missing")
    fields = {
        "independent_roots_expected_observed",
        "blocks_expected_observed",
        "episode_rows_expected_observed",
        "arm_rows",
        "complete",
    }
    require_exact_fields(value, fields, label="formal score fixed denominator")
    if value != {
        "independent_roots_expected_observed": [128, 128],
        "blocks_expected_observed": [768, 768],
        "episode_rows_expected_observed": [8_448, 8_448],
        "arm_rows": dict(ARM_ROWS),
        "complete": True,
    }:
        _fail("formal score fixed denominator differs from the registered design")


def _validate_cells(value: Any) -> Mapping[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping) or set(value) != set(ARM_ROWS):
        _fail("formal score cell aggregate roster is incomplete")
    fields = {"independent_roots_n", *METRICS}
    probability_metrics = {"completion", "l2_cap", "l3_cap"}
    nonnegative_metrics = set(METRICS) - {"completion", "completed_levels", "l2_cap", "l3_cap"}
    for arm, cell in value.items():
        if not isinstance(cell, Mapping):
            _fail(f"cell aggregate {arm} must be an object")
        require_exact_fields(cell, fields, label=f"cell aggregate {arm}")
        if cell.get("independent_roots_n") != 128:
            _fail("cell aggregate independent-root denominator changed")
        for metric in METRICS:
            number = _finite(cell.get(metric), label=f"cell aggregate {arm}.{metric}")
            if metric in probability_metrics and not 0 <= number <= 1:
                _fail("cell probability metric lies outside [0,1]")
            if metric == "completed_levels" and not 0 <= number <= 2:
                _fail("cell completed-level mean lies outside [0,2]")
            if metric in nonnegative_metrics and number < 0:
                _fail("cell count/cost/time metric must be non-negative")
        completed_levels = float(cell["completed_levels"])
        no_l2_cap = 1.0 - float(cell["l2_cap"])
        no_l3_cap = 1.0 - float(cell["l3_cap"])
        completion = float(cell["completion"])
        lower = max(0.0, no_l2_cap + no_l3_cap - 1.0)
        upper = min(no_l2_cap, no_l3_cap)
        if (
            not math.isclose(
                completed_levels,
                no_l2_cap + no_l3_cap,
                rel_tol=0,
                abs_tol=1e-12,
            )
            or completion < lower - 1e-12
            or completion > upper + 1e-12
        ):
            _fail("cell completion and cap aggregates violate their episode identities")
    return value


def _validate_contrasts(
    value: Any, cells: Mapping[str, Mapping[str, Any]]
) -> Mapping[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping) or set(value) != set(CONTRAST_NAMES):
        _fail("formal score contrast roster is incomplete")
    fields = {
        "estimate",
        "confidence_level",
        "ci",
        "independent_roots_n",
        "bootstrap_draws",
        "bootstrap_seed",
    }
    mechanism = {"aggregation_main_effect", "horizon_main_effect", "interaction"}
    for name, row in value.items():
        if not isinstance(row, Mapping):
            _fail(f"contrast {name} must be an object")
        require_exact_fields(row, fields, label=f"contrast {name}")
        _finite(row.get("estimate"), label=f"contrast {name} estimate")
        confidence = _finite(row.get("confidence_level"), label=f"contrast {name} confidence")
        expected_confidence = 0.9833333333333333 if name in mechanism else 0.95
        ci = row.get("ci")
        if (
            confidence != expected_confidence
            or row.get("independent_roots_n") != 128
            or row.get("bootstrap_draws") != 10_000
            or row.get("bootstrap_seed") != 2026090303
            or not isinstance(ci, list)
            or len(ci) != 2
        ):
            _fail("contrast inference metadata differs from the preregistration")
        lower = _finite(ci[0], label=f"contrast {name} CI lower")
        upper = _finite(ci[1], label=f"contrast {name} CI upper")
        if lower > upper:
            _fail("contrast percentile interval bounds are reversed")
        completion_bound = 2.0 if name == "interaction" else 1.0
        if name in {
            "primary_completion",
            "rule_completion",
            "aggregation_main_effect",
            "horizon_main_effect",
            "interaction",
        } and any(
            abs(number) > completion_bound + 1e-12
            for number in (float(row["estimate"]), lower, upper)
        ):
            _fail("completion contrast or interval exceeds its mathematical bounds")
    a = cells["single_h1_true"]
    b = cells["mean4_h1_true"]
    c = cells["single_d2_true"]
    d = cells["mean4_d2_true"]
    wrong = cells["mean4_d2_wrong"]
    expected = {
        "primary_completion": d["completion"] - a["completion"],
        "cost_saving": a["cost"] - d["cost"],
        "rule_completion": d["completion"] - wrong["completion"],
        "rule_cost": wrong["cost"] - d["cost"],
        "aggregation_main_effect": 0.5
        * ((b["completion"] - a["completion"]) + (d["completion"] - c["completion"])),
        "horizon_main_effect": 0.5
        * ((c["completion"] - a["completion"]) + (d["completion"] - b["completion"])),
        "interaction": d["completion"] - b["completion"] - c["completion"] + a["completion"],
    }
    if any(
        not math.isclose(value[name]["estimate"], estimate, rel_tol=0, abs_tol=1e-12)
        for name, estimate in expected.items()
    ):
        _fail("contrast estimate does not reconstruct from root-first cell means")
    return value


def _validate_distributed(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("distributed success summary is missing")
    fields = {
        "cell_order",
        "distinct_success_roots_by_cell",
        "minimum_required_per_cell",
        "all_six_cells_meet_minimum",
        "distinct_success_roots_any_cell",
    }
    require_exact_fields(value, fields, label="distributed success")
    expected_order = [
        "base0_mapping0",
        "base0_mapping1",
        "base1_mapping0",
        "base1_mapping1",
        "base2_mapping0",
        "base2_mapping1",
    ]
    counts = value.get("distinct_success_roots_by_cell")
    minimum = load_config()["qualification"][
        "distributed_success_min_distinct_roots_per_base_mapping"
    ]
    if (
        value.get("cell_order") != expected_order
        or not isinstance(counts, list)
        or len(counts) != 6
        or any(
            not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= 128
            for count in counts
        )
        or value.get("minimum_required_per_cell") != minimum
        or value.get("all_six_cells_meet_minimum") is not all(count >= minimum for count in counts)
        or not isinstance(value.get("distinct_success_roots_any_cell"), int)
        or isinstance(value.get("distinct_success_roots_any_cell"), bool)
        or not 0 <= value["distinct_success_roots_any_cell"] <= 128
        or value["distinct_success_roots_any_cell"] < max(counts)
        or value["distinct_success_roots_any_cell"] > min(128, sum(counts))
    ):
        _fail("distributed success summary is malformed or internally inconsistent")
    return value


def _validate_dispersion(value: Any) -> None:
    if not isinstance(value, Mapping):
        _fail("anonymous single-head dispersion is missing")
    fields = {
        "anonymous_single_head_cells_n",
        "h1_completion",
        "d2_completion",
        "h1_cost",
        "d2_cost",
        "positive_horizon_completion_cell_count",
        "positive_horizon_cost_saving_cell_count",
    }
    require_exact_fields(value, fields, label="anonymous single-head dispersion")
    if value.get("anonymous_single_head_cells_n") != 12:
        _fail("anonymous single-head cell denominator changed")
    summary_fields = {"min", "median", "max", "population_std"}
    for name in ("h1_completion", "d2_completion", "h1_cost", "d2_cost"):
        row = value.get(name)
        if not isinstance(row, Mapping):
            _fail("anonymous dispersion summary is missing")
        require_exact_fields(row, summary_fields, label=f"anonymous dispersion {name}")
        minimum = _finite(row.get("min"), label=f"{name}.min")
        median = _finite(row.get("median"), label=f"{name}.median")
        maximum = _finite(row.get("max"), label=f"{name}.max")
        spread = _finite(row.get("population_std"), label=f"{name}.population_std")
        if minimum > median or median > maximum or spread < 0:
            _fail("anonymous dispersion ordering or spread is invalid")
        if "completion" in name and not 0 <= minimum <= maximum <= 1:
            _fail("anonymous completion dispersion lies outside [0,1]")
        if "cost" in name and minimum < 0:
            _fail("anonymous cost dispersion must be non-negative")
    for name in (
        "positive_horizon_completion_cell_count",
        "positive_horizon_cost_saving_cell_count",
    ):
        count = value.get(name)
        if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= 12:
            _fail("anonymous positive-direction count must be an integer in [0,12]")


def _validate_incidents(value: Any) -> None:
    if not isinstance(value, Mapping):
        _fail("formal score incident counts are missing")
    require_exact_fields(value, INCIDENT_FIELDS, label="formal score incidents")
    for key in INCIDENT_FIELDS:
        _nonnegative_int(value.get(key), label=key)
    if value["scientific_deviation_count"] or value["unresolved_validity_threat_count"]:
        _fail("formal score cannot survive a scientific deviation or validity threat")


def validate_score(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, SCORE_FIELDS, label="formal score")
    require_sha256(value.get("score_sha256"), label="formal score")
    unsigned = dict(value)
    unsigned.pop("score_sha256", None)
    if canonical_sha256(unsigned) != value["score_sha256"]:
        _fail("formal score digest does not match its content")
    if (
        value.get("schema") != SCORE_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("formal_model_result") is not True
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("result_state") not in RESULT_STATES[1:]
    ):
        _fail("formal score metadata is invalid")
    for key in (
        "scientific_freeze_sha256",
        "core_source_manifest_sha256",
        "model_roster_lock_sha256",
        "exclusion_union_sha256",
        "confirmation_root_manifest_sha256",
        "confirmation_roster_sha256",
        "first_final_claim_set_sha256",
        "finalization_receipt_set_sha256",
        "claim_ledger_snapshot_sha256",
        "raw_trace_set_sha256",
        "replayed_episode_set_sha256",
        "execution_audit_sha256",
    ):
        require_sha256(value.get(key), label=f"formal score {key}")
    source_revision = value.get("source_revision")
    if (
        not isinstance(source_revision, str)
        or not source_revision
        or len(source_revision) > 128
        or "/" in source_revision
        or "\\" in source_revision
    ):
        _fail("formal score source revision is invalid")
    _validate_fixed_denominator(value.get("fixed_denominator"))
    cells = _validate_cells(value.get("cell_aggregates"))
    contrasts = _validate_contrasts(value.get("contrasts"), cells)
    distributed = _validate_distributed(value.get("distributed_success"))
    _validate_dispersion(value.get("anonymous_single_head_dispersion"))
    _validate_incidents(value.get("incidents_and_deviations"))
    expected_state = _result_state(contrasts, distributed)
    expected_factor = _factor_attribution(contrasts)
    observed_factor = value.get("factor_attribution")
    if observed_factor is not None:
        if not isinstance(observed_factor, Mapping):
            _fail("formal factor attribution must be an object or null")
        require_exact_fields(
            observed_factor,
            set(FACTOR_ATTRIBUTION_FIELDS),
            label="formal factor attribution",
        )
        if any(not isinstance(observed_factor[field], bool) for field in FACTOR_ATTRIBUTION_FIELDS):
            _fail("formal factor attribution support fields must be booleans")
    if value.get("result_state") != expected_state or observed_factor != expected_factor:
        _fail("formal result state or factor attribution does not recompute")
    return dict(value)


__all__ = [
    "AUDIT_SCHEMA",
    "FACTOR_ATTRIBUTION_FIELDS",
    "RESULT_STATES",
    "SCORE_SCHEMA",
    "score_confirmation",
    "validate_execution_audit",
    "validate_score",
]
