from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from visual_rule_baseline.core import C0, RULE_BY_ID, RuleConfig, WorldSpec, parse_rule_json

from .common import (
    ContractError,
    canonical_json,
    read_json,
    read_jsonl,
    refuse_nonempty_directory,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config
from .inference import audit_responses
from .panel import (
    DIRECT_PATH,
    PANEL_MANIFEST,
    PRIVATE_INDEX,
    PUBLIC_REQUESTS,
    audit_panel,
)
from .planning import (
    TaskSpec,
    mapping_flip,
    response_flip,
    run_committed_plan,
    run_receding_horizon,
    shortest_task_plan,
)


MODEL_CONDITIONS = {DIRECT_PATH, "selected_structured_rule"}
ALL_CONDITIONS = {
    DIRECT_PATH,
    "selected_structured_rule",
    "gold_rule_oracle",
    "gold_single_factor_flipped",
    "constant_rule_c0_baseline",
}
TASK_ROLES = ("mapping_critical", "response_critical")


def _labels_path(data_dir: Path, split: str = "confirmation") -> Path:
    return data_dir / "scorer_only" / f"{split}_labels.jsonl"


def _bootstrap_mean(
    values: Sequence[float], *, resamples: int, seed: int
) -> dict[str, float]:
    if not values:
        raise ContractError("cannot bootstrap an empty root vector")
    if resamples <= 0:
        raise ContractError("bootstrap resamples must be positive")
    rng = random.Random(seed)
    n = len(values)
    draws = sorted(
        mean(values[rng.randrange(n)] for _ in range(n)) for _ in range(resamples)
    )
    lower_index = max(0, math.floor(0.025 * resamples))
    upper_index = min(resamples - 1, math.ceil(0.975 * resamples) - 1)
    return {
        "estimate": mean(values),
        "ci95_low": draws[lower_index],
        "ci95_high": draws[upper_index],
    }


def _validate_run_meta(
    root: Path,
    panel: Path,
    responses_path: Path,
    run_meta_path: Path,
) -> dict[str, Any]:
    config = load_config(root)
    value = read_json(run_meta_path)
    if not isinstance(value, Mapping) or value.get("schema_version") != 1:
        raise ContractError("run metadata schema differs")
    expected = {
        "protocol_id": config["protocol_id"],
        "data_split": "confirmation",
        "formal_confirmation": True,
        "model_binding": config["model_run"]["model_binding"],
        "generation_profile": config["model_run"]["generation_profile"],
        "config_sha256": sha256_file(root / "config/experiment.json"),
        "panel_manifest_sha256": sha256_file(panel / PANEL_MANIFEST),
        "requests_sha256": sha256_file(panel / PUBLIC_REQUESTS),
        "responses_sha256": sha256_file(responses_path),
    }
    for field, expected_value in expected.items():
        if canonical_json(value.get(field)) != canonical_json(expected_value):
            raise ContractError(f"run metadata differs: {field}")
    if (
        value.get("mock") is not False
        or value.get("request_seed_applied") is not True
        or value.get("runtime_errors") != 0
        or value.get("performance_gate") is not None
        or not isinstance(value.get("backend_id"), str)
        or not value["backend_id"]
    ):
        raise ContractError("formal run metadata validity fields differ")
    return dict(value)


def _extract_answer(raw_text: Any, profile: Mapping[str, Any]) -> str:
    if not isinstance(raw_text, str):
        raise ContractError("model raw_text must be text")
    if (
        profile.get("answer_extraction")
        != "suffix_after_last_think_end_marker_else_complete_decoded_suffix"
        or not isinstance(profile.get("enable_thinking"), bool)
    ):
        raise ContractError("frozen answer extraction profile differs from J4C")
    raw = raw_text.strip()
    if profile["enable_thinking"] and "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    return raw


def _strict_prediction(
    raw_text: Any,
    answer_text: Any,
    *,
    truncated: bool,
    generation_profile: Mapping[str, Any],
) -> tuple[RuleConfig | None, str | None]:
    extracted = _extract_answer(raw_text, generation_profile)
    if not isinstance(answer_text, str) or answer_text != extracted:
        raise ContractError("stored answer_text differs from frozen J4C extraction")
    if truncated:
        return None, "truncated"
    if not extracted:
        return None, "empty"
    try:
        return parse_rule_json(extracted), None
    except (TypeError, ValueError, json.JSONDecodeError):
        return None, "json_or_schema_invalid"


def _load_joined_predictions(
    panel: Path,
    responses_path: Path,
    *,
    selected_path: str,
    generation_profile: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    index = unique_by(
        read_jsonl(panel / PRIVATE_INDEX), "request_id", label="request index"
    )
    responses = unique_by(
        read_jsonl(responses_path), "request_id", label="responses"
    )
    if set(index) != set(responses):
        raise ContractError("request index and response identities differ")
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for request_id, private in index.items():
        response = responses[request_id]
        path_id = str(private.get("path_id"))
        if path_id not in {DIRECT_PATH, selected_path}:
            raise ContractError("request index contains an unregistered path")
        condition = (
            DIRECT_PATH if path_id == DIRECT_PATH else "selected_structured_rule"
        )
        sample_id = str(private.get("sample_id"))
        key = sample_id, condition
        if key in result:
            raise ContractError("duplicate sample/path prediction")
        prediction, invalid_output_reason = _strict_prediction(
            response.get("raw_text"),
            response.get("answer_text"),
            truncated=bool(response.get("truncated")),
            generation_profile=generation_profile,
        )
        result[key] = {
            "prediction": prediction,
            "parsed": prediction is not None,
            "truncated": bool(response.get("truncated")),
            "invalid_output_reason": invalid_output_reason,
            "request_id": request_id,
        }
    return result


def _parse_label(row: Mapping[str, Any]) -> tuple[RuleConfig, dict[str, WorldSpec], dict[str, TaskSpec]]:
    gold_id = row.get("gold_rule_id")
    if not isinstance(gold_id, str) or gold_id not in RULE_BY_ID:
        raise ContractError("label contains invalid gold_rule_id")
    true_rule = RULE_BY_ID[gold_id]
    if row.get("gold_artifact") != true_rule.public_dict():
        raise ContractError("gold artifact and gold rule ID disagree")
    raw_specs = row.get("world_specs")
    raw_tasks = row.get("task_specs")
    if (
        not isinstance(raw_specs, Mapping)
        or set(raw_specs) != set(TASK_ROLES)
        or not isinstance(raw_tasks, Mapping)
        or set(raw_tasks) != set(TASK_ROLES)
    ):
        raise ContractError("label task/world bundle differs")
    try:
        specs = {
            role: WorldSpec.from_mapping(raw_specs[role]) for role in TASK_ROLES
        }
        tasks = {
            role: TaskSpec.from_mapping(raw_tasks[role]) for role in TASK_ROLES
        }
    except (TypeError, ValueError) as exc:
        raise ContractError("label contains an invalid task/world object") from exc
    if any(tasks[role].role != role for role in TASK_ROLES):
        raise ContractError("task role disagrees with its label key")
    return true_rule, specs, tasks


def _invalid_rollout_row(
    *,
    sample_id: str,
    root_id: str,
    gold_rule_id: str,
    condition: str,
    mode: str,
    task_role: str,
    parsed: bool,
    truncated: bool,
    invalid_output_reason: str,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "root_id": root_id,
        "gold_rule_id": gold_rule_id,
        "condition": condition,
        "mode": mode,
        "task_role": task_role,
        "parsed": parsed,
        "truncated": truncated,
        "invalid_output_reason": invalid_output_reason,
        "prediction_rule_id": "invalid",
        "full_rule_exact": False,
        "mapping_exact": False,
        "response_exact": False,
        "objective_success": False,
        "gold_optimal_operational_success": False,
        "executed_action_count": None,
        "gold_shortest_action_count": None,
        "action_regret_vs_gold_shortest": None,
        "failure_reason": "invalid_rule_artifact",
    }


def _rollout_rows(
    labels: Iterable[Mapping[str, Any]],
    predictions: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    safety_cap: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label in labels:
        sample_id = str(label.get("sample_id"))
        root_id = str(label.get("root_id"))
        true_rule, specs, tasks = _parse_label(label)
        supplies: dict[str, tuple[RuleConfig | None, bool, bool, str | None]] = {
            "gold_rule_oracle": (true_rule, True, False, None),
            "constant_rule_c0_baseline": (C0, True, False, None),
        }
        for condition in (DIRECT_PATH, "selected_structured_rule"):
            value = predictions.get((sample_id, condition))
            if value is None:
                raise ContractError(f"missing prediction: {sample_id}/{condition}")
            supplies[condition] = (
                value["prediction"],
                bool(value["parsed"]),
                bool(value["truncated"]),
                value["invalid_output_reason"],
            )
        for condition, (
            supplied,
            parsed,
            truncated,
            invalid_output_reason,
        ) in supplies.items():
            for role in TASK_ROLES:
                if supplied is None:
                    if invalid_output_reason not in {
                        "truncated",
                        "empty",
                        "json_or_schema_invalid",
                    }:
                        raise ContractError("invalid model output lacks one diagnostic reason")
                    for mode in (
                        "commit_once_then_execute_in_true_environment",
                        "replan_each_step_with_frozen_rule",
                    ):
                        rows.append(
                            _invalid_rollout_row(
                                sample_id=sample_id,
                                root_id=root_id,
                                gold_rule_id=true_rule.config_id.value,
                                condition=condition,
                                mode=mode,
                                task_role=role,
                                parsed=parsed,
                                truncated=truncated,
                                invalid_output_reason=invalid_output_reason,
                            )
                        )
                    continue
                gold_plan = shortest_task_plan(
                    specs[role], tasks[role], true_rule, max_actions=safety_cap
                )
                if gold_plan is None:
                    raise ContractError("scorer found a task without a gold plan")
                for runner in (run_committed_plan, run_receding_horizon):
                    result = runner(
                        specs[role],
                        tasks[role],
                        true_rule=true_rule,
                        supplied_rule=supplied,
                        gold_shortest_actions=len(gold_plan),
                        safety_cap=safety_cap,
                    )
                    result_row = result.to_dict()
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "root_id": root_id,
                            "gold_rule_id": true_rule.config_id.value,
                            "condition": condition,
                            "mode": result.mode,
                            "task_role": role,
                            "parsed": parsed,
                            "truncated": truncated,
                            "invalid_output_reason": None,
                            "prediction_rule_id": supplied.config_id.value,
                            "full_rule_exact": supplied == true_rule,
                            "mapping_exact": supplied.switch_mapping
                            == true_rule.switch_mapping,
                            "response_exact": supplied.door_response
                            == true_rule.door_response,
                            "objective_success": result.objective_success,
                            "gold_optimal_operational_success": result.operational_success,
                            "executed_action_count": len(result.executed_actions),
                            "gold_shortest_action_count": result.gold_shortest_actions,
                            "action_regret_vs_gold_shortest": result.action_regret,
                            "failure_reason": result.failure_reason,
                            "trace": result_row["trace"],
                        }
                    )
        # The negative control flips only the field targeted by each task.
        for role in TASK_ROLES:
            supplied = mapping_flip(true_rule) if role == "mapping_critical" else response_flip(true_rule)
            gold_plan = shortest_task_plan(
                specs[role], tasks[role], true_rule, max_actions=safety_cap
            )
            if gold_plan is None:
                raise ContractError("scorer found a task without a gold plan")
            for runner in (run_committed_plan, run_receding_horizon):
                result = runner(
                    specs[role],
                    tasks[role],
                    true_rule=true_rule,
                    supplied_rule=supplied,
                    gold_shortest_actions=len(gold_plan),
                    safety_cap=safety_cap,
                )
                rows.append(
                    {
                        "sample_id": sample_id,
                        "root_id": root_id,
                        "gold_rule_id": true_rule.config_id.value,
                        "condition": "gold_single_factor_flipped",
                        "mode": result.mode,
                        "task_role": role,
                        "parsed": True,
                        "truncated": False,
                        "invalid_output_reason": None,
                        "prediction_rule_id": supplied.config_id.value,
                        "full_rule_exact": False,
                        "mapping_exact": supplied.switch_mapping == true_rule.switch_mapping,
                        "response_exact": supplied.door_response == true_rule.door_response,
                        "objective_success": result.objective_success,
                        "gold_optimal_operational_success": result.operational_success,
                        "executed_action_count": len(result.executed_actions),
                        "gold_shortest_action_count": result.gold_shortest_actions,
                        "action_regret_vs_gold_shortest": result.action_regret,
                        "failure_reason": result.failure_reason,
                        "trace": result.to_dict()["trace"],
                    }
                )
    return rows


def _sample_scores(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["sample_id"]), str(row["condition"]), str(row["mode"]))].append(row)
    result: list[dict[str, Any]] = []
    for (sample_id, condition, mode), members in sorted(grouped.items()):
        by_task = {str(row["task_role"]): row for row in members}
        if set(by_task) != set(TASK_ROLES) or len(members) != 2:
            raise ContractError("sample/condition/mode lacks exactly two task rows")
        roots = {str(row["root_id"]) for row in members}
        gold = {str(row["gold_rule_id"]) for row in members}
        if len(roots) != 1 or len(gold) != 1:
            raise ContractError("paired task identity differs")
        mapping_success = bool(
            by_task["mapping_critical"]["gold_optimal_operational_success"]
        )
        response_success = bool(
            by_task["response_critical"]["gold_optimal_operational_success"]
        )
        prediction_ids = {str(row["prediction_rule_id"]) for row in members}
        invalid_output_reasons = {
            row.get("invalid_output_reason") for row in members
        }
        if len(invalid_output_reasons) != 1:
            raise ContractError("paired task invalid-output diagnostics differ")
        result.append(
            {
                "sample_id": sample_id,
                "root_id": next(iter(roots)),
                "gold_rule_id": next(iter(gold)),
                "condition": condition,
                "mode": mode,
                "mapping_gold_optimal_operational_success": mapping_success,
                "response_gold_optimal_operational_success": response_success,
                "full_rule_gold_optimal_operational_success": mapping_success
                and response_success,
                "mapping_objective_success": bool(
                    by_task["mapping_critical"]["objective_success"]
                ),
                "response_objective_success": bool(
                    by_task["response_critical"]["objective_success"]
                ),
                "parsed": all(bool(row["parsed"]) for row in members),
                "truncated": any(bool(row["truncated"]) for row in members),
                "invalid_output_reason": next(iter(invalid_output_reasons)),
                "prediction_rule_id": (
                    next(iter(prediction_ids))
                    if len(prediction_ids) == 1
                    else "field_specific_flips"
                ),
                "full_rule_exact": all(bool(row["full_rule_exact"]) for row in members),
                "mapping_exact": all(bool(row["mapping_exact"]) for row in members),
                "response_exact": all(bool(row["response_exact"]) for row in members),
            }
        )
    return result


def _condition_report(
    samples: Sequence[Mapping[str, Any]],
    rollouts: Sequence[Mapping[str, Any]],
    *,
    resamples: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    report: dict[str, Any] = {}
    root_vectors: dict[str, dict[str, float]] = {}
    for condition_index, condition in enumerate(sorted(ALL_CONDITIONS)):
        condition_samples = [
            row
            for row in samples
            if row["condition"] == condition
            and row["mode"] == "commit_once_then_execute_in_true_environment"
        ]
        by_root: dict[str, list[float]] = defaultdict(list)
        for row in condition_samples:
            by_root[str(row["root_id"])].append(
                float(bool(row["full_rule_gold_optimal_operational_success"]))
            )
        root_scores = {
            root_id: mean(values) for root_id, values in sorted(by_root.items())
        }
        if not root_scores:
            raise ContractError(f"condition has no root scores: {condition}")
        root_vectors[condition] = root_scores
        task_rollouts = [
            row
            for row in rollouts
            if row["condition"] == condition
            and row["mode"] == "commit_once_then_execute_in_true_environment"
        ]
        available_regrets = [
            float(row["action_regret_vs_gold_shortest"])
            for row in task_rollouts
            if row.get("action_regret_vs_gold_shortest") is not None
        ]
        execution_protocol_failure_reasons = {
            "safety_action_cap_reached",
            "environment_terminated_before_public_objective",
            "supplied_plan_exceeds_safety_cap",
            "plan_continues_after_environment_termination",
        }
        predictions = Counter(str(row["prediction_rule_id"]) for row in condition_samples)
        parsed_exact = [
            float(bool(row["full_rule_exact"]))
            for row in condition_samples
            if bool(row["parsed"])
        ]
        invalid_output_reasons = Counter(
            str(row["invalid_output_reason"])
            for row in condition_samples
            if not bool(row["parsed"])
        )
        if condition in MODEL_CONDITIONS and sum(invalid_output_reasons.values()) != sum(
            not bool(row["parsed"]) for row in condition_samples
        ):
            raise ContractError("model invalid-output diagnostics do not cover the denominator")
        report[condition] = {
            "root_macro_full_rule_gold_optimal_operational_success": _bootstrap_mean(
                list(root_scores.values()),
                resamples=resamples,
                seed=seed + condition_index,
            ),
            "sample_full_rule_gold_optimal_operational_success": mean(
                float(bool(row["full_rule_gold_optimal_operational_success"]))
                for row in condition_samples
            ),
            "mapping_gold_optimal_operational_success": mean(
                float(bool(row["mapping_gold_optimal_operational_success"]))
                for row in condition_samples
            ),
            "response_gold_optimal_operational_success": mean(
                float(bool(row["response_gold_optimal_operational_success"]))
                for row in condition_samples
            ),
            "eventual_mapping_objective_success": mean(
                float(bool(row["mapping_objective_success"]))
                for row in condition_samples
            ),
            "eventual_response_objective_success": mean(
                float(bool(row["response_objective_success"]))
                for row in condition_samples
            ),
            "parse_rate": mean(float(bool(row["parsed"])) for row in condition_samples),
            "truncation_rate": mean(
                float(bool(row["truncated"])) for row in condition_samples
            ),
            "nontruncated_parse_failure_rate": mean(
                float(not bool(row["truncated"]) and not bool(row["parsed"]))
                for row in condition_samples
            ),
            "full_rule_exact": mean(
                float(bool(row["full_rule_exact"])) for row in condition_samples
            ),
            "exact_given_parsed": mean(parsed_exact) if parsed_exact else None,
            "mapping_exact": mean(
                float(bool(row["mapping_exact"])) for row in condition_samples
            ),
            "response_exact": mean(
                float(bool(row["response_exact"])) for row in condition_samples
            ),
            "prediction_distribution": dict(sorted(predictions.items())),
            "invalid_output_reason_counts": dict(
                sorted(invalid_output_reasons.items())
            ),
            "mean_action_regret_vs_gold_shortest": (
                mean(available_regrets) if available_regrets else None
            ),
            "no_plan_rate": mean(
                float(row.get("failure_reason") == "no_plan_under_supplied_rule")
                for row in task_rollouts
            ),
            "public_objective_failure_rate": mean(
                float(not bool(row["objective_success"]))
                for row in task_rollouts
            ),
            "execution_protocol_failure_rate": mean(
                float(
                    row.get("failure_reason")
                    in execution_protocol_failure_reasons
                )
                for row in task_rollouts
            ),
            "response_by_gold_type": {
                response_type: {
                    "public_objective_success": mean(
                        float(bool(row["response_objective_success"]))
                        for row in condition_samples
                        if (
                            row["gold_rule_id"] in {"C0", "C2"}
                        )
                        == (response_type == "open_only")
                    ),
                    "gold_optimal_operational_success": mean(
                        float(
                            bool(row["response_gold_optimal_operational_success"])
                        )
                        for row in condition_samples
                        if (
                            row["gold_rule_id"] in {"C0", "C2"}
                        )
                        == (response_type == "open_only")
                    ),
                }
                for response_type in ("open_only", "toggle")
            },
            "failure_reasons": dict(
                sorted(
                    Counter(
                        str(row["failure_reason"] or "none") for row in task_rollouts
                    ).items()
                )
            ),
        }
    return report, root_vectors


def _recovery_report(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_key = {
        (str(row["sample_id"]), str(row["condition"]), str(row["mode"])): row
        for row in samples
    }
    result: dict[str, Any] = {}
    for condition in sorted(ALL_CONDITIONS):
        deltas: list[float] = []
        recovered_all: list[float] = []
        recovered_given_failure: list[float] = []
        for sample_id, sample_condition, mode in sorted(by_key):
            if sample_condition != condition or mode != "commit_once_then_execute_in_true_environment":
                continue
            committed = by_key[(sample_id, condition, mode)]
            replanned = by_key.get(
                (sample_id, condition, "replan_each_step_with_frozen_rule")
            )
            if replanned is None:
                raise ContractError("missing paired replan diagnostic")
            committed_value = float(
                bool(committed["full_rule_gold_optimal_operational_success"])
            )
            replanned_value = float(
                bool(replanned["full_rule_gold_optimal_operational_success"])
            )
            deltas.append(replanned_value - committed_value)
            recovered_all.append(float(not committed_value and replanned_value == 1.0))
            if committed_value == 0.0:
                recovered_given_failure.append(float(replanned_value == 1.0))
        result[condition] = {
            "replan_minus_committed_full_rule_gold_optimal_success": mean(deltas),
            "fraction_of_all_samples_recovered_to_full_rule_gold_optimal_success": mean(
                recovered_all
            ),
            "recovery_rate_given_committed_gold_optimal_failure": (
                mean(recovered_given_failure) if recovered_given_failure else None
            ),
        }
    return result


def score_experiment(
    *,
    data_dir: str | Path,
    panel_dir: str | Path,
    evidence_path: str | Path,
    responses_path: str | Path,
    run_meta_path: str | Path,
    output_dir: str | Path,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(base) if base is not None else Path(__file__).resolve().parents[2]
    config = load_config(root)
    from .config import validate_config

    validate_config(config, require_frozen=True)
    data = Path(data_dir)
    panel = Path(panel_dir)
    responses = Path(responses_path)
    from .data import audit_dataset

    audit_dataset(
        data,
        config=config,
        prior_registry_path=root / str(config["data"]["prior_orbit_registry"]),
        expect_formal=True,
    )
    audit_panel(
        panel,
        data_dir=data,
        evidence_path=evidence_path,
        base=root,
        recheck_data=False,
        split="confirmation",
    )
    audit_responses(panel, responses, require_complete=True)
    run_meta = _validate_run_meta(root, panel, responses, Path(run_meta_path))
    labels = read_jsonl(_labels_path(data))
    unique_by(labels, "sample_id", label="confirmation labels")
    selected = str(config["j4c_selection"]["selected_structured_path"])
    predictions = _load_joined_predictions(
        panel,
        responses,
        selected_path=selected,
        generation_profile=config["model_run"]["generation_profile"],
    )
    expected_prediction_keys = {
        (str(row["sample_id"]), condition)
        for row in labels
        for condition in (DIRECT_PATH, "selected_structured_rule")
    }
    if set(predictions) != expected_prediction_keys:
        raise ContractError("prediction and label denominators differ")
    safety_cap = int(config["tasks"]["safety_action_cap"])
    rollouts = _rollout_rows(labels, predictions, safety_cap=safety_cap)
    sample_scores = _sample_scores(rollouts)
    committed_rows = [
        row
        for row in sample_scores
        if row["mode"] == "commit_once_then_execute_in_true_environment"
    ]
    if any(
        bool(row["full_rule_gold_optimal_operational_success"])
        != bool(row["full_rule_exact"])
        for row in committed_rows
    ):
        raise ContractError(
            "committed full-rule gold-optimal success diverges from the registered exact-rule projection"
        )
    evaluation = config["evaluation"]
    resamples = int(evaluation["cluster_bootstrap_resamples"])
    seed = int(evaluation["cluster_bootstrap_seed"])
    condition_report, root_vectors = _condition_report(
        sample_scores, rollouts, resamples=resamples, seed=seed
    )
    selected_roots = root_vectors["selected_structured_rule"]
    direct_roots = root_vectors[DIRECT_PATH]
    if set(selected_roots) != set(direct_roots):
        raise ContractError("selected/direct root sets differ")
    primary_differences = [
        selected_roots[root_id] - direct_roots[root_id]
        for root_id in sorted(selected_roots)
    ]
    destination = refuse_nonempty_directory(output_dir)
    write_jsonl(destination / "scored_rollouts.jsonl", rollouts)
    write_jsonl(destination / "sample_scores.jsonl", sample_scores)
    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "stage": "J5A",
        "formal_split": "confirmation",
        "selected_structured_path": selected,
        "independent_unit": "root_id",
        "roots": len(selected_roots),
        "samples": len(labels),
        "primary_metric": evaluation["primary_metric"],
        "primary_contrast": {
            "name": evaluation["primary_contrast"],
            **_bootstrap_mean(
                primary_differences, resamples=resamples, seed=seed + 1000
            ),
        },
        "conditions": condition_report,
        "replan_gold_optimal_recovery_diagnostic": _recovery_report(sample_scores),
        "run_receipt": {
            "backend_id": run_meta["backend_id"],
            "model_binding": run_meta["model_binding"],
            "generation_profile": run_meta["generation_profile"],
            "responses_sha256": sha256_file(responses),
        },
        "claim_boundary": config["claim_boundary"],
        "committed_full_rule_metric_is_a_deterministic_projection_of_rule_exact": True,
        "performance_gate": None,
    }
    write_json(destination / "report.json", report)
    return report
