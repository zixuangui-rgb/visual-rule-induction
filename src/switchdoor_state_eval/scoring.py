"""Strict fixed-denominator scoring, ranking, and paired diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from .common import (
    canonical_json_text,
    experiment_root,
    require_finite_nonnegative,
    sha256_bytes,
)
from .contracts import (
    AGENT_STATES,
    DOOR_STATES,
    FIELDS,
    condition_by_id,
    target_key,
)
from .protocol import BASELINE_CONDITION_ID


class PredictionParseError(ValueError):
    pass


def _strict_object(raw_text: str) -> dict[str, Any]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise PredictionParseError("empty_or_non_text")

    def object_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise PredictionParseError("duplicate_json_key")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise PredictionParseError("non_finite_json_constant")

    try:
        value = json.loads(
            raw_text.strip(),
            object_pairs_hook=object_hook,
            parse_constant=reject_constant,
        )
    except PredictionParseError:
        raise
    except json.JSONDecodeError as exc:
        raise PredictionParseError("not_exactly_one_json_value") from exc
    if not isinstance(value, dict):
        raise PredictionParseError("not_json_object")
    return value


def parse_prediction(raw_text: str) -> dict[str, str]:
    value = _strict_object(raw_text)
    if set(value) != set(FIELDS):
        raise PredictionParseError("fields_differ")
    if value["agent_on_switch"] not in AGENT_STATES:
        raise PredictionParseError("agent_value_invalid")
    if value["red_door"] not in DOOR_STATES:
        raise PredictionParseError("red_door_value_invalid")
    if value["blue_door"] not in DOOR_STATES:
        raise PredictionParseError("blue_door_value_invalid")
    return {field: value[field] for field in FIELDS}


def _validate_prediction_telemetry(
    row: Mapping[str, Any],
    *,
    expected_resolution: int,
) -> dict[str, float | int]:
    telemetry = row.get("telemetry")
    if not isinstance(telemetry, Mapping):
        raise ValueError("prediction is missing processor/runtime telemetry")
    expected = {
        "input_image_width",
        "input_image_height",
        "image_grid_thw",
        "patch_size",
        "merge_size",
        "processed_image_height",
        "processed_image_width",
        "visual_token_count",
        "placeholder_image_token_count",
        "image_modality_token_count",
        "pixel_values_shape",
        "pixel_values_dtype",
        "latency_seconds",
        "peak_gpu_memory_bytes",
        "device",
    }
    if set(telemetry) != expected:
        raise ValueError("prediction telemetry fields differ")
    if (
        telemetry["input_image_width"] != expected_resolution
        or telemetry["input_image_height"] != expected_resolution
    ):
        raise ValueError("prediction input image dimensions differ")
    grid = telemetry["image_grid_thw"]
    if (
        not isinstance(grid, list)
        or len(grid) != 1
        or not isinstance(grid[0], list)
        or len(grid[0]) != 3
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in grid[0]
        )
    ):
        raise ValueError("prediction image_grid_thw differs")
    patch = telemetry["patch_size"]
    merge = telemetry["merge_size"]
    visual = telemetry["visual_token_count"]
    if (
        isinstance(patch, bool)
        or not isinstance(patch, int)
        or patch <= 0
        or isinstance(merge, bool)
        or not isinstance(merge, int)
        or merge <= 0
        or isinstance(visual, bool)
        or not isinstance(visual, int)
        or visual <= 0
    ):
        raise ValueError("prediction processor geometry differs")
    expected_visual = math.prod(grid[0]) // (merge**2)
    if visual != expected_visual:
        raise ValueError("visual token count differs from image grid")
    placeholder = telemetry["placeholder_image_token_count"]
    if placeholder is not None and placeholder != visual:
        raise ValueError("placeholder and visual token counts differ")
    if telemetry["image_modality_token_count"] != visual:
        raise ValueError("modality and visual token counts differ")
    if (
        telemetry["processed_image_height"] != grid[0][1] * patch
        or telemetry["processed_image_width"] != grid[0][2] * patch
    ):
        raise ValueError("processed image dimensions differ from grid")
    shape = telemetry["pixel_values_shape"]
    if (
        not isinstance(shape, list)
        or not shape
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in shape
        )
        or not isinstance(telemetry["pixel_values_dtype"], str)
        or not telemetry["pixel_values_dtype"]
        or not isinstance(telemetry["device"], str)
        or not telemetry["device"]
    ):
        raise ValueError("prediction tensor/device telemetry differs")
    latency = require_finite_nonnegative(
        telemetry["latency_seconds"],
        label="latency_seconds",
    )
    peak = telemetry["peak_gpu_memory_bytes"]
    if isinstance(peak, bool) or not isinstance(peak, int) or peak < 0:
        raise ValueError("peak GPU memory telemetry differs")
    return {
        "visual_token_count": visual,
        "latency_seconds": latency,
        "peak_gpu_memory_bytes": peak,
    }


def _counterfactual_metrics(
    *,
    labels: Mapping[str, Mapping[str, Any]],
    parsed: Mapping[str, dict[str, str] | None],
) -> dict[str, Any]:
    by_key: dict[tuple[str, str, str, str], str] = {}
    for scene_id, label in labels.items():
        target = label["target"]
        key = (
            label["layout_id"],
            target["agent_on_switch"],
            target["red_door"],
            target["blue_door"],
        )
        if key in by_key:
            raise ValueError("counterfactual state key is duplicated")
        by_key[key] = scene_id

    result: dict[str, Any] = {}
    for target_door in ("red", "blue"):
        eligible = 0
        both_parsed = 0
        target_flip_correct = 0
        nontarget_invariant = 0
        strict = 0
        layout_counts: dict[str, dict[str, int]] = {}
        layout_ids = sorted({key[0] for key in by_key})
        for layout_id in layout_ids:
            layout_eligible = 0
            layout_strict = 0
            for agent in AGENT_STATES:
                for other in DOOR_STATES:
                    if target_door == "red":
                        first_key = (layout_id, agent, "closed", other)
                        second_key = (layout_id, agent, "open", other)
                        target_field = "red_door"
                        other_field = "blue_door"
                    else:
                        first_key = (layout_id, agent, other, "closed")
                        second_key = (layout_id, agent, other, "open")
                        target_field = "blue_door"
                        other_field = "red_door"
                    if first_key not in by_key or second_key not in by_key:
                        raise ValueError("counterfactual pair is incomplete")
                    eligible += 1
                    layout_eligible += 1
                    first = parsed[by_key[first_key]]
                    second = parsed[by_key[second_key]]
                    if first is None or second is None:
                        continue
                    both_parsed += 1
                    correct = (
                        first[target_field] == "closed"
                        and second[target_field] == "open"
                    )
                    invariant = (
                        first[other_field] == second[other_field]
                        and first["agent_on_switch"] == second["agent_on_switch"]
                    )
                    target_flip_correct += int(correct)
                    nontarget_invariant += int(invariant)
                    strict += int(correct and invariant)
                    layout_strict += int(correct and invariant)
            layout_counts[layout_id] = {
                "eligible_pairs": layout_eligible,
                "strict_pairs": layout_strict,
            }
        result[f"{target_door}_door"] = {
            "eligible_pairs": eligible,
            "both_parsed_pairs": both_parsed,
            "target_flip_correct_pairs": target_flip_correct,
            "nontarget_invariant_pairs": nontarget_invariant,
            "strict_pairs": strict,
            "strict_rate": strict / eligible,
            "by_layout": layout_counts,
        }
    return result


def score_condition(
    *,
    condition_id: str,
    schedule_rows: Sequence[Mapping[str, Any]],
    prediction_rows: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    condition = condition_by_id(condition_id)
    schedule = [
        row for row in schedule_rows if row["condition_id"] == condition_id
    ]
    if len(schedule) != 36:
        raise ValueError(f"condition {condition_id} schedule denominator is not 36")
    schedule_by_request = {row["request_id"]: row for row in schedule}
    if len(schedule_by_request) != len(schedule):
        raise ValueError("condition schedule request IDs are duplicated")
    predictions: dict[str, Mapping[str, Any]] = {}
    for row in prediction_rows:
        if row.get("condition_id") != condition_id:
            continue
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or request_id in predictions:
            raise ValueError("condition prediction request identity differs")
        predictions[request_id] = row
    if set(predictions) != set(schedule_by_request):
        missing = sorted(set(schedule_by_request) - set(predictions))
        extra = sorted(set(predictions) - set(schedule_by_request))
        raise ValueError(
            f"condition predictions incomplete; missing={missing[:3]}, extra={extra[:3]}"
        )
    labels = {row["scene_id"]: row for row in label_rows}
    if len(labels) != 36:
        raise ValueError("condition label denominator is not 36")

    parsed_by_scene: dict[str, dict[str, str] | None] = {}
    parse_errors: Counter[str] = Counter()
    prediction_distribution: Counter[str] = Counter()
    field_correct = Counter({field: 0 for field in FIELDS})
    confusion = {
        field: defaultdict(Counter)
        for field in FIELDS
    }
    exact_count = 0
    door_joint_count = 0
    by_layout: dict[str, dict[str, int]] = defaultdict(
        lambda: {"denominator": 0, "exact_count": 0, "door_joint_count": 0}
    )
    by_door_state: dict[str, dict[str, int]] = defaultdict(
        lambda: {"denominator": 0, "exact_count": 0}
    )
    telemetry_rows: list[dict[str, float | int]] = []
    for request_id, scheduled in schedule_by_request.items():
        prediction = predictions[request_id]
        if prediction.get("request_input_sha256") != scheduled["request_input_sha256"]:
            raise ValueError("prediction is not bound to scheduled input")
        if (
            prediction.get("scene_id") != scheduled["scene_id"]
            or prediction.get("layout_id") != scheduled["layout_id"]
            or prediction.get("split") != scheduled["split"]
        ):
            raise ValueError("prediction identity differs from schedule")
        raw_text = prediction.get("raw_text")
        if not isinstance(raw_text, str):
            raise ValueError("model invocation returned no raw text")
        if prediction.get("raw_output_sha256") != sha256_bytes(
            raw_text.encode("utf-8")
        ):
            raise ValueError("raw output hash differs")
        telemetry_rows.append(
            _validate_prediction_telemetry(
                prediction,
                expected_resolution=condition.resolution,
            )
        )
        scene_id = scheduled["scene_id"]
        label = labels.get(scene_id)
        if label is None or label["layout_id"] != scheduled["layout_id"]:
            raise ValueError("prediction label binding differs")
        target = label["target"]
        layout_metrics = by_layout[scheduled["layout_id"]]
        layout_metrics["denominator"] += 1
        door_state = f"{target['red_door'][0].upper()}{target['blue_door'][0].upper()}"
        door_metrics = by_door_state[door_state]
        door_metrics["denominator"] += 1
        try:
            parsed = parse_prediction(raw_text)
        except PredictionParseError as exc:
            parsed_by_scene[scene_id] = None
            parse_errors[str(exc)] += 1
            prediction_distribution["<invalid>"] += 1
            for field in FIELDS:
                confusion[field][target[field]]["<invalid>"] += 1
            continue
        parsed_by_scene[scene_id] = parsed
        prediction_distribution[target_key(parsed)] += 1
        matches = {
            field: parsed[field] == target[field] for field in FIELDS
        }
        for field in FIELDS:
            field_correct[field] += int(matches[field])
            confusion[field][target[field]][parsed[field]] += 1
        door_joint = matches["red_door"] and matches["blue_door"]
        exact = all(matches.values())
        door_joint_count += int(door_joint)
        exact_count += int(exact)
        layout_metrics["door_joint_count"] += int(door_joint)
        layout_metrics["exact_count"] += int(exact)
        door_metrics["exact_count"] += int(exact)

    counterfactual = _counterfactual_metrics(
        labels=labels,
        parsed=parsed_by_scene,
    )
    parse_count = 36 - sum(parse_errors.values())
    strict_cf_count = (
        counterfactual["red_door"]["strict_pairs"]
        + counterfactual["blue_door"]["strict_pairs"]
    )
    prompt_bytes = len(
        (
            experiment_root() / "prompts" / f"{condition.prompt}.txt"
        ).read_bytes()
    )
    return {
        "condition": condition.to_dict(),
        "denominator": 36,
        "parse_count": parse_count,
        "parse_rate": parse_count / 36,
        "parse_errors": dict(sorted(parse_errors.items())),
        "field_correct": {field: field_correct[field] for field in FIELDS},
        "field_accuracy": {
            field: field_correct[field] / 36 for field in FIELDS
        },
        "worst_field_correct_count": min(field_correct.values()),
        "door_joint_exact_count": door_joint_count,
        "door_joint_exact": door_joint_count / 36,
        "full_state_exact_count": exact_count,
        "full_state_exact": exact_count / 36,
        "prediction_distribution": dict(sorted(prediction_distribution.items())),
        "confusion_matrices": {
            field: {
                target: dict(sorted(predicted.items()))
                for target, predicted in sorted(matrix.items())
            }
            for field, matrix in confusion.items()
        },
        "by_layout": {
            layout_id: {
                **metrics,
                "exact": metrics["exact_count"] / metrics["denominator"],
                "door_joint_exact": (
                    metrics["door_joint_count"] / metrics["denominator"]
                ),
            }
            for layout_id, metrics in sorted(by_layout.items())
        },
        "by_door_joint_state": {
            key: {
                **metrics,
                "exact": metrics["exact_count"] / metrics["denominator"],
            }
            for key, metrics in sorted(by_door_state.items())
        },
        "counterfactual": counterfactual,
        "door_counterfactual_strict_count": strict_cf_count,
        "processor_runtime": {
            "mean_visual_token_count": mean(
                row["visual_token_count"] for row in telemetry_rows
            ),
            "visual_token_counts": sorted(
                {int(row["visual_token_count"]) for row in telemetry_rows}
            ),
            "mean_latency_seconds": mean(
                float(row["latency_seconds"]) for row in telemetry_rows
            ),
            "max_peak_gpu_memory_bytes": max(
                int(row["peak_gpu_memory_bytes"]) for row in telemetry_rows
            ),
        },
        "prompt_utf8_bytes": prompt_bytes,
    }


def rank_condition_scores(
    scores: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not scores:
        raise ValueError("cannot rank an empty score set")
    condition_ids = [score["condition"]["condition_id"] for score in scores]
    if len(set(condition_ids)) != len(condition_ids):
        raise ValueError("ranked condition scores are duplicated")

    def key(score: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -int(score["full_state_exact_count"]),
            -int(score["door_joint_exact_count"]),
            -int(score["worst_field_correct_count"]),
            -int(score["door_counterfactual_strict_count"]),
            float(score["processor_runtime"]["mean_visual_token_count"]),
            int(score["prompt_utf8_bytes"]),
            str(score["condition"]["condition_id"]),
        )

    ordered = sorted(scores, key=key)
    return [
        {
            "rank": index + 1,
            "condition_id": score["condition"]["condition_id"],
            "ranking_values": {
                "full_state_exact_count": score["full_state_exact_count"],
                "door_joint_exact_count": score["door_joint_exact_count"],
                "worst_field_correct_count": score["worst_field_correct_count"],
                "door_counterfactual_strict_count": score[
                    "door_counterfactual_strict_count"
                ],
                "mean_visual_token_count": score["processor_runtime"][
                    "mean_visual_token_count"
                ],
                "prompt_utf8_bytes": score["prompt_utf8_bytes"],
            },
        }
        for index, score in enumerate(ordered)
    ]


def selection_diagnostics(
    scores: Sequence[Mapping[str, Any]],
    ranking: Sequence[Mapping[str, Any]],
    *,
    small_margin_cases: int,
) -> dict[str, Any]:
    if len(ranking) < 2:
        raise ValueError("selection diagnostics require at least two conditions")
    by_id = {
        score["condition"]["condition_id"]: score for score in scores
    }
    first = by_id[ranking[0]["condition_id"]]
    second = by_id[ranking[1]["condition_id"]]
    margin = (
        int(first["full_state_exact_count"])
        - int(second["full_state_exact_count"])
    )
    layout_differences = {
        layout_id: (
            int(first["by_layout"][layout_id]["exact_count"])
            - int(second["by_layout"][layout_id]["exact_count"])
        )
        for layout_id in first["by_layout"]
    }
    nonzero_signs = {
        1 if difference > 0 else -1
        for difference in layout_differences.values()
        if difference != 0
    }
    layout_reversal = len(nonzero_signs) > 1
    return {
        "top1_condition_id": ranking[0]["condition_id"],
        "top2_condition_id": ranking[1]["condition_id"],
        "top1_minus_top2_exact_cases": margin,
        "small_margin": margin <= small_margin_cases,
        "layout_exact_differences": layout_differences,
        "layout_reversal": layout_reversal,
        "selection_interpretation": (
            "unresolved"
            if margin <= small_margin_cases or layout_reversal
            else "top1_observed_advantage"
        ),
    }


def confirmation_condition_ids(
    ranking: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    if len(ranking) < 2:
        raise ValueError("selection ranking has fewer than two candidates")
    selected = [ranking[0]["condition_id"], ranking[1]["condition_id"]]
    if BASELINE_CONDITION_ID not in selected:
        selected.append(BASELINE_CONDITION_ID)
    if len(set(selected)) != len(selected) or len(selected) not in {2, 3}:
        raise AssertionError("confirmation arm policy produced invalid arms")
    return tuple(selected)


def descriptive_factorial_effects(
    scores: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(scores) != 8:
        raise ValueError("factorial effects require all eight selection conditions")
    rows = [
        {
            **score["condition"],
            "response": float(score["full_state_exact"]),
        }
        for score in scores
    ]

    def average(**filters: Any) -> float:
        values = [
            row["response"]
            for row in rows
            if all(row[key] == value for key, value in filters.items())
        ]
        if not values:
            raise ValueError("factorial cell is empty")
        return mean(values)

    resolution_effect = average(resolution=896) - average(resolution=448)
    renderer_effect = average(renderer="salient") - average(renderer="legacy")
    prompt_effect = average(prompt="operational") - average(prompt="legacy")
    resolution_renderer = (
        average(resolution=896, renderer="salient")
        - average(resolution=896, renderer="legacy")
        - average(resolution=448, renderer="salient")
        + average(resolution=448, renderer="legacy")
    )
    resolution_prompt = (
        average(resolution=896, prompt="operational")
        - average(resolution=896, prompt="legacy")
        - average(resolution=448, prompt="operational")
        + average(resolution=448, prompt="legacy")
    )
    renderer_prompt = (
        average(renderer="salient", prompt="operational")
        - average(renderer="salient", prompt="legacy")
        - average(renderer="legacy", prompt="operational")
        + average(renderer="legacy", prompt="legacy")
    )
    return {
        "response": "full_state_exact",
        "scale": "absolute_accuracy_difference",
        "main_effects": {
            "resolution_896_minus_448": resolution_effect,
            "renderer_salient_minus_legacy": renderer_effect,
            "prompt_operational_minus_legacy": prompt_effect,
        },
        "two_factor_interactions": {
            "resolution_x_renderer": resolution_renderer,
            "resolution_x_prompt": resolution_prompt,
            "renderer_x_prompt": renderer_prompt,
        },
        "inference": "descriptive_only_three_layout_blocks",
    }


def confirmation_comparison(
    scores: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    by_id = {
        score["condition"]["condition_id"]: score for score in scores
    }
    if BASELINE_CONDITION_ID not in by_id or len(by_id) not in {2, 3}:
        raise ValueError("confirmation scores do not match arm policy")
    ranking = rank_condition_scores(scores)
    baseline = by_id[BASELINE_CONDITION_ID]
    comparisons: dict[str, Any] = {}
    for condition_id, score in sorted(by_id.items()):
        if condition_id == BASELINE_CONDITION_ID:
            continue
        layout_differences = {
            layout_id: (
                score["by_layout"][layout_id]["exact_count"]
                - baseline["by_layout"][layout_id]["exact_count"]
            )
            for layout_id in baseline["by_layout"]
        }
        nonzero_signs = {
            1 if difference > 0 else -1
            for difference in layout_differences.values()
            if difference != 0
        }
        exact_difference = (
            score["full_state_exact_count"]
            - baseline["full_state_exact_count"]
        )
        comparisons[condition_id] = {
            "exact_count_difference_vs_baseline": exact_difference,
            "door_joint_count_difference_vs_baseline": (
                score["door_joint_exact_count"]
                - baseline["door_joint_exact_count"]
            ),
            "layout_exact_count_differences": layout_differences,
            "layout_reversal": len(nonzero_signs) > 1,
        }
    best_id = ranking[0]["condition_id"]
    if best_id == BASELINE_CONDITION_ID:
        interpretation = "no_observed_improvement_over_baseline"
    else:
        best = comparisons[best_id]
        if (
            best["exact_count_difference_vs_baseline"] <= 2
            or best["layout_reversal"]
        ):
            interpretation = "unresolved_against_baseline"
        else:
            interpretation = "observed_candidate_advantage"
    return {
        "ranking": ranking,
        "paired_against_baseline": comparisons,
        "interpretation": interpretation,
        "replacement_or_adaptive_rerun_allowed": False,
    }


def prediction_rows_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    return sha256_bytes(
        canonical_json_text([dict(row) for row in rows]).encode("utf-8")
    )
