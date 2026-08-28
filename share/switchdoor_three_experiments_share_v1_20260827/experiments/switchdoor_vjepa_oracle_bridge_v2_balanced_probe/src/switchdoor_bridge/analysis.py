"""Root-clustered analysis for complete J0.5 raw results."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import random
from statistics import fmean
from typing import Any, Iterable, Mapping, Sequence

from .experiment import CONDITIONS, SYMBOLIC_CONDITIONS, stage_config
from .io_utils import read_jsonl, write_json


def group_id(condition: str, seed: int | None) -> str:
    return condition if seed is None else f"{condition}::seed_{seed}"


def _plain_bool(value: Any, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be boolean")
    return value


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires non-empty values")
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(
        sorted_values[lower] * (1.0 - weight)
        + sorted_values[upper] * weight
    )


def _stable_offset(label: str) -> int:
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)


def bootstrap_mean(
    root_values: Mapping[str, float],
    *,
    iterations: int,
    seed: int,
    confidence_level: float,
    label: str,
) -> dict[str, Any]:
    """Percentile cluster bootstrap, sampling root ids with replacement."""

    if not root_values:
        raise ValueError(f"cannot bootstrap empty root values for {label}")
    roots = tuple(sorted(root_values))
    values = tuple(float(root_values[root]) for root in roots)
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"non-finite root value for {label}")
    rng = random.Random(seed + _stable_offset(label))
    draws = []
    for _ in range(iterations):
        draws.append(
            fmean(values[rng.randrange(len(values))] for _ in roots)
        )
    draws.sort()
    tail = (1.0 - confidence_level) / 2.0
    return {
        "estimate": fmean(values),
        "ci_low": _percentile(draws, tail),
        "ci_high": _percentile(draws, 1.0 - tail),
        "confidence_level": confidence_level,
        "bootstrap_iterations": iterations,
        "bootstrap_unit": "root_id",
        "root_count": len(roots),
    }


def _group_rows(
    rows: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, int | None], list[Mapping[str, Any]]]:
    groups: dict[tuple[str, int | None], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        condition = row.get("condition_id")
        seed = row.get("probe_seed")
        if not isinstance(condition, str):
            raise ValueError("condition_id must be a string")
        if seed is not None and (
            not isinstance(seed, int) or isinstance(seed, bool)
        ):
            raise ValueError("probe_seed must be an integer or null")
        groups[(condition, seed)].append(row)
    return groups


def _root_rows(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        root_id = row.get("root_id")
        if not isinstance(root_id, str):
            raise ValueError("root_id must be a string")
        grouped[root_id].append(row)
    return grouped


def _metric_if_complete(
    roots: Mapping[str, list[Mapping[str, Any]]],
    field: str,
    *,
    reducer: str,
) -> dict[str, float] | None:
    values: dict[str, float] = {}
    for root_id, root_rows in roots.items():
        raw = [row.get(field) for row in root_rows]
        if all(value is None for value in raw):
            return None
        if any(not isinstance(value, bool) for value in raw):
            raise ValueError(f"{field} must be boolean for every {root_id} row")
        booleans = [bool(value) for value in raw]
        values[root_id] = (
            float(all(booleans))
            if reducer == "all"
            else sum(booleans) / len(booleans)
        )
    return values


def _numeric_root_means(
    roots: Mapping[str, list[Mapping[str, Any]]],
    field: str,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for root_id, root_rows in roots.items():
        values = [row.get(field) for row in root_rows]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in values
        ):
            raise ValueError(f"{field} must be finite numeric for {root_id}")
        result[root_id] = fmean(float(value) for value in values)
    return result


def _observation_root_ratios(
    roots: Mapping[str, list[Mapping[str, Any]]],
    numerator_path: tuple[str, ...],
) -> tuple[dict[str, float], int, int]:
    ratios: dict[str, float] = {}
    total_numerator = 0
    total_denominator = 0
    for root_id, root_rows in roots.items():
        numerator = 0
        denominator = 0
        for row in root_rows:
            summary = row.get("observation_summary")
            if not isinstance(summary, Mapping):
                raise ValueError(
                    f"visual row lacks observation_summary for {root_id}"
                )
            denominator += int(summary["observation_count"])
            value: Any = summary
            for key in numerator_path:
                if not isinstance(value, Mapping):
                    raise ValueError(f"invalid observation summary path {numerator_path}")
                value = value[key]
            numerator += int(value)
        if denominator <= 0 or not 0 <= numerator <= denominator:
            raise ValueError(f"invalid observation counts for {root_id}")
        ratios[root_id] = numerator / denominator
        total_numerator += numerator
        total_denominator += denominator
    return ratios, total_numerator, total_denominator


def _analyze_group(
    rows: list[Mapping[str, Any]],
    *,
    condition: str,
    seed: int | None,
    iterations: int,
    bootstrap_seed: int,
    confidence_level: float,
    full_rule_actions: Mapping[tuple[str, str], int],
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    roots = _root_rows(rows)
    for root_id, root_rows in roots.items():
        rule_ids = [row.get("actual_rule_id") for row in root_rows]
        if sorted(rule_ids) != ["C0", "C1", "C2", "C3"]:
            raise ValueError(
                f"{group_id(condition, seed)}/{root_id} lacks exactly C0-C3"
            )

    root_metrics: dict[str, dict[str, float]] = {}
    root_metrics["root_all_four_rules_condition_success"] = (
        _metric_if_complete(roots, "condition_success", reducer="all") or {}
    )
    root_metrics["root_all_four_rules_environment_success"] = (
        _metric_if_complete(roots, "task_success", reducer="all") or {}
    )
    root_metrics["episode_environment_success"] = (
        _metric_if_complete(roots, "task_success", reducer="mean") or {}
    )
    rule_exact = _metric_if_complete(roots, "rule_exact", reducer="mean")
    if rule_exact is not None:
        root_metrics["episode_rule_exact"] = rule_exact
    joint_episode = _metric_if_complete(roots, "joint_success", reducer="mean")
    joint_root = _metric_if_complete(roots, "joint_success", reducer="all")
    if joint_episode is not None and joint_root is not None:
        root_metrics["episode_joint_success"] = joint_episode
        root_metrics["root_all_four_rules_joint_success"] = joint_root
    root_metrics["mean_identification_actions"] = _numeric_root_means(
        roots, "identification_actions"
    )
    root_metrics["mean_total_actions"] = _numeric_root_means(
        roots, "total_actions"
    )

    overhead: dict[str, float] = {}
    for root_id, root_rows in roots.items():
        differences = []
        for row in root_rows:
            key = (root_id, str(row["actual_rule_id"]))
            if key not in full_rule_actions:
                raise ValueError(f"missing symbolic_full_rule pair for {key}")
            differences.append(int(row["total_actions"]) - full_rule_actions[key])
        overhead[root_id] = fmean(differences)
    root_metrics["mean_action_overhead_vs_symbolic_full_rule"] = overhead

    result: dict[str, Any] = {
        "condition_id": condition,
        "probe_seed": seed,
        "root_count": len(roots),
        "episode_count": len(rows),
        "failure_reasons": dict(
            sorted(
                Counter(
                    str(row["failure_reason"])
                    for row in rows
                    if row.get("failure_reason") is not None
                ).items()
            )
        ),
        "metrics": {},
    }
    for metric, values in root_metrics.items():
        result["metrics"][metric] = bootstrap_mean(
            values,
            iterations=iterations,
            seed=bootstrap_seed,
            confidence_level=confidence_level,
            label=f"{group_id(condition, seed)}::{metric}",
        )

    if seed is not None:
        observation_specs = {
            "agent_position_exact": (
                "dynamic_correct_counts",
                "agent_position",
            ),
            "red_door_state_exact": (
                "dynamic_correct_counts",
                "red_door_state",
            ),
            "blue_door_state_exact": (
                "dynamic_correct_counts",
                "blue_door_state",
            ),
            "dynamic_state_exact": (
                "dynamic_correct_counts",
                "dynamic_exact",
            ),
            "invalid_visual_state_rate": ("invalid_observation_count",),
        }
        observation_metrics: dict[str, Any] = {}
        for metric, path in observation_specs.items():
            ratios, numerator, denominator = _observation_root_ratios(roots, path)
            if metric == "invalid_visual_state_rate":
                pass
            observation_metrics[metric] = {
                **bootstrap_mean(
                    ratios,
                    iterations=iterations,
                    seed=bootstrap_seed,
                    confidence_level=confidence_level,
                    label=f"{group_id(condition, seed)}::{metric}",
                ),
                "micro_numerator": numerator,
                "micro_denominator": denominator,
                "micro_rate": numerator / denominator,
            }
        error_eligible: dict[str, float] = {}
        task_recovery: dict[str, float] = {}
        perception_recovery: dict[str, float] = {}
        for root_id, root_rows in roots.items():
            episode_errors = []
            episode_task_recovery = []
            episode_perception_recovery = []
            for row in root_rows:
                summary = row["observation_summary"]
                has_error = summary["first_visual_error_step"] is not None
                episode_errors.append(float(has_error))
                if has_error:
                    episode_task_recovery.append(
                        float(_plain_bool(
                            summary["task_succeeds_after_visual_error"],
                            label="task_succeeds_after_visual_error",
                        ))
                    )
                    episode_perception_recovery.append(
                        float(_plain_bool(
                            summary["perception_recovers_after_first_error"],
                            label="perception_recovers_after_first_error",
                        ))
                    )
            error_eligible[root_id] = fmean(episode_errors)
            if episode_task_recovery:
                task_recovery[root_id] = fmean(episode_task_recovery)
                perception_recovery[root_id] = fmean(
                    episode_perception_recovery
                )
        observation_metrics["episode_with_visual_error_rate"] = bootstrap_mean(
            error_eligible,
            iterations=iterations,
            seed=bootstrap_seed,
            confidence_level=confidence_level,
            label=f"{group_id(condition, seed)}::episode_with_visual_error_rate",
        )
        if task_recovery:
            observation_metrics["post_error_task_success_rate"] = bootstrap_mean(
                task_recovery,
                iterations=iterations,
                seed=bootstrap_seed,
                confidence_level=confidence_level,
                label=f"{group_id(condition, seed)}::post_error_task_success_rate",
            )
            observation_metrics[
                "post_error_perception_recovery_rate"
            ] = bootstrap_mean(
                perception_recovery,
                iterations=iterations,
                seed=bootstrap_seed,
                confidence_level=confidence_level,
                label=(
                    f"{group_id(condition, seed)}::"
                    "post_error_perception_recovery_rate"
                ),
            )
        result["observation_metrics"] = observation_metrics
    return result, root_metrics


def analyze_rows(
    config: Mapping[str, Any],
    stage_id: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Analyze one already-complete stage; no seed selection or pooling."""

    stage = stage_config(config, stage_id)
    expected_roots = int(stage["root_count"])
    seeds = tuple(config["visual_observer"]["probe"]["seeds"])
    expected_groups = {
        (condition, None)
        for condition in SYMBOLIC_CONDITIONS
    } | {
        (condition, seed)
        for condition in CONDITIONS
        if condition not in SYMBOLIC_CONDITIONS
        for seed in seeds
    }
    groups = _group_rows(rows)
    if set(groups) != expected_groups:
        raise ValueError(
            f"result groups differ from fixed design; "
            f"missing={sorted(expected_groups - set(groups))}, "
            f"extra={sorted(set(groups) - expected_groups)}"
        )
    for key, group in groups.items():
        if len(group) != expected_roots * 4:
            raise ValueError(
                f"{group_id(*key)} has {len(group)} rows, "
                f"expected {expected_roots * 4}"
            )

    full_rows = groups[("symbolic_full_rule", None)]
    full_rule_actions = {
        (str(row["root_id"]), str(row["actual_rule_id"])): int(row["total_actions"])
        for row in full_rows
    }
    analysis_config = config["analysis"]
    iterations = int(analysis_config["bootstrap_iterations"])
    bootstrap_seed = int(analysis_config["bootstrap_seed"])
    confidence_level = float(analysis_config["confidence_level"])
    group_reports: dict[str, Any] = {}
    root_metric_sets: dict[tuple[str, int | None], dict[str, dict[str, float]]] = {}
    for key in sorted(groups, key=lambda value: group_id(*value)):
        report, root_metrics = _analyze_group(
            groups[key],
            condition=key[0],
            seed=key[1],
            iterations=iterations,
            bootstrap_seed=bootstrap_seed,
            confidence_level=confidence_level,
            full_rule_actions=full_rule_actions,
        )
        group_reports[group_id(*key)] = report
        root_metric_sets[key] = root_metrics

    comparisons: list[tuple[tuple[str, int | None], tuple[str, int | None]]] = [
        (("symbolic_state_only", None), ("symbolic_full_rule", None)),
    ]
    for seed in seeds:
        comparisons.extend(
            [
                (("visual_full_rule", seed), ("symbolic_full_rule", None)),
                (("visual_state_only", seed), ("symbolic_state_only", None)),
                (("visual_state_only", seed), ("visual_full_rule", seed)),
            ]
        )
    paired: dict[str, Any] = {}
    metric = "root_all_four_rules_condition_success"
    for treatment, reference in comparisons:
        treatment_values = root_metric_sets[treatment][metric]
        reference_values = root_metric_sets[reference][metric]
        if set(treatment_values) != set(reference_values):
            raise ValueError("paired comparison root sets differ")
        gaps = {
            root_id: treatment_values[root_id] - reference_values[root_id]
            for root_id in treatment_values
        }
        label = f"{group_id(*treatment)} - {group_id(*reference)}"
        paired[label] = {
            "metric": metric,
            "direction": "treatment_minus_reference",
            **bootstrap_mean(
                gaps,
                iterations=iterations,
                seed=bootstrap_seed,
                confidence_level=confidence_level,
                label=f"paired::{label}",
            ),
        }

    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "stage_id": stage_id,
        "evidence_role": stage["evidence_role"],
        "primary_metric": config["analysis"]["primary_metric"],
        "root_count": expected_roots,
        "raw_row_count": len(rows),
        "groups": group_reports,
        "paired_root_differences": paired,
        "definitions": {
            "primary": (
                "For one condition/seed, 1 iff all C0-C3 episodes satisfy the "
                "predeclared condition-specific success definition: true "
                "environment success for full-rule controls, and true "
                "environment success plus exact unique rule identification "
                "for state-only conditions."
            ),
            "joint_success": (
                "For state-only conditions, task_success AND inferred rule exact."
            ),
            "post_error_task_success": (
                "Among episodes with at least one invalid or dynamically "
                "incorrect observation, whether the true environment still "
                "reached its goal."
            ),
            "bootstrap": (
                "Percentile cluster bootstrap over root_id; four rules and "
                "repeated observations are never treated as independent."
            ),
        },
        "seed_policy": (
            "The three visual probe seeds are reported separately; no seed "
            "selection, averaging for claims, or voting is performed."
        ),
    }


def analyze_jsonl(
    *,
    config: Mapping[str, Any],
    stage_id: str,
    results_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    rows = read_jsonl(Path(results_path))
    report = analyze_rows(config, stage_id, rows)
    write_json(Path(output_path), report)
    return report
