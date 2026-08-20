from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    PANELS,
    PROTOCOL_ID,
    ContractError,
    panel_arms,
    scientific_config_sha256,
    stable_domain_seed,
)
from .data import load_roots
from .runner import replay_row

NUMERIC_METRICS = (
    "efficiency",
    "l1_cost_efficiency",
    "l2_cost_efficiency",
    "l1_completion",
    "l2_completion",
    "joint_completion",
    "mean_real_actions",
    "capped_action_cost",
    "excess_actions",
    "actions_to_decisive_feedback",
    "l1_capped_action_cost",
    "directional_correctness",
    "repeat_state",
    "noop",
    "invalid",
    "reset",
)


def _instance_count(config: Mapping[str, Any], arm: str) -> int:
    if arm == "scripted_v33":
        return len(config["policies"]["scripted_probe_orders"])
    if arm == "random_legal_cycle_safe":
        return int(config["policies"]["random_repetitions"])
    return int(config["policies"]["deterministic_repetitions"])


def _row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["root_id"],
        float(row["p_green"]),
        row["target"],
        row["arm"],
        int(row["repetition"]),
        row["scripted_order"],
    )


def _expected_keys(
    config: Mapping[str, Any],
    panel: str,
    roots: Sequence[Mapping[str, Any]],
) -> set[tuple[Any, ...]]:
    keys: set[tuple[Any, ...]] = set()
    orders = tuple(config["policies"]["scripted_probe_orders"])
    for root in roots:
        for p_green in root["priors_p_green"]:
            for target in config["design"]["target_twins"]:
                for arm in panel_arms(config, panel):
                    if arm == "scripted_v33":
                        instances = tuple(enumerate(orders))
                    elif arm == "random_legal_cycle_safe":
                        instances = tuple(
                            (index, "not_applicable")
                            for index in range(int(config["policies"]["random_repetitions"]))
                        )
                    else:
                        instances = ((0, "not_applicable"),)
                    for repetition, order in instances:
                        keys.add(
                            (
                                root["root_id"],
                                float(p_green),
                                target,
                                arm,
                                repetition,
                                order,
                            )
                        )
    return keys


def denominator_closure(
    config: Mapping[str, Any],
    panel: str,
    roots: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    result = {}
    prior_count = len(config["design"]["panels"][panel]["priors_p_green"])
    twin_count = len(config["design"]["target_twins"])
    for arm in panel_arms(config, panel):
        selected = [row for row in rows if row.get("arm") == arm]
        row_ids = [str(row.get("row_id")) for row in selected]
        expected_episodes = len(roots) * prior_count * twin_count * _instance_count(config, arm)
        numeric_failure = sum(
            1 for row in selected if not math.isfinite(float(row.get("efficiency", float("nan"))))
        )
        timeouts = sum(
            1
            for row in selected
            if any(level.get("failure_code") == "ACTION_CAP_EXHAUSTED" for level in row["levels"])
        )
        result[arm] = {
            "expected_roots": len(roots),
            "observed_roots": len({str(row["root_id"]) for row in selected}),
            "expected_episodes": expected_episodes,
            "scored": len(selected),
            "success": sum(bool(row["joint_success"]) for row in selected),
            "timeout": timeouts,
            "numeric_failure": numeric_failure,
            "infrastructure_invalid": 0,
            "missing": max(0, expected_episodes - len(selected)),
            "duplicate": len(row_ids) - len(set(row_ids)),
            "fixed_denominator_included": expected_episodes,
        }
    return result


def validate_rows(
    config: Mapping[str, Any],
    panel: str,
    split: str,
    roots: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    replay: bool = True,
) -> list[dict[str, Any]]:
    expected = _expected_keys(config, panel, roots)
    observed_keys = [_row_key(row) for row in rows]
    observed = set(observed_keys)
    root_map = {str(root["root_id"]): root for root in roots}
    checks: list[dict[str, Any]] = []

    def record(check_id: str, expected_value: Any, observed_value: Any, passed: bool) -> None:
        checks.append(
            {
                "check_id": f"{panel}.{check_id}",
                "expected": expected_value,
                "observed": observed_value,
                "status": "PASS" if passed else "FAIL",
                "evidence": f"in-memory validation of {panel}/{split}",
                "consequence": "none" if passed else "panel is CONTRACT_INVALID",
            }
        )

    record("row_grid_missing", 0, len(expected - observed), not (expected - observed))
    record("row_grid_unexpected", 0, len(observed - expected), not (observed - expected))
    record(
        "row_grid_duplicate",
        0,
        len(observed_keys) - len(observed),
        len(observed_keys) == len(observed),
    )
    identity_ok = all(
        row.get("protocol_id") == PROTOCOL_ID
        and row.get("panel") == panel
        and row.get("split") == split
        and row.get("root_id") in root_map
        and row.get("dyad_id") == row.get("root_id")
        for row in rows
    )
    record("row_identity", "all registered identities match", identity_ok, identity_ok)
    finite_ok = all(
        math.isfinite(float(row.get("efficiency", float("nan"))))
        and 0.0 <= float(row["efficiency"]) <= 1.0
        for row in rows
    )
    record("finite_scores", True, finite_ok, finite_ok)
    private_ok = all(
        "target" not in event["planner_request"]
        for row in rows
        for level in row["levels"]
        for event in level["trace"]
    )
    record("public_planner_request", "zero target fields", private_ok, private_ok)

    prefeedback_ok = _prefeedback_twin_invariance(rows, panel)
    record("prefeedback_twin_invariance", True, prefeedback_ok, prefeedback_ok)
    candidate_ok = _active_progress_candidate_identity(rows)
    record("active_progress_candidate_identity", True, candidate_ok, candidate_ok)

    replayed = 0
    replay_ok = True
    if replay:
        try:
            for row in rows:
                replay_row(config, root_map[str(row["root_id"])], row)
                replayed += 1
        except (ContractError, KeyError, TypeError, ValueError):
            replay_ok = False
    record("exact_trace_replay", len(rows), replayed, replay_ok and replayed == len(rows))
    return checks


def _prefeedback_signature(row: Mapping[str, Any]) -> tuple[Any, ...]:
    signature = []
    for event in row["levels"][0]["trace"]:
        signature.append(
            (
                event["chosen_intent"],
                event["action"],
                json.dumps(event["state_before"], sort_keys=True),
                json.dumps(event["belief_before"], sort_keys=True),
                json.dumps(event["candidate_evaluations"], sort_keys=True),
            )
        )
        if event["reached_goal"] is not None:
            break
    return tuple(signature)


def _prefeedback_twin_invariance(rows: Sequence[Mapping[str, Any]], panel: str) -> bool:
    groups: dict[tuple[Any, ...], dict[str, tuple[Any, ...]]] = defaultdict(dict)
    for row in rows:
        if row["arm"] == "oracle_target":
            continue
        key = (
            row["root_id"],
            float(row["p_green"]),
            row["arm"],
            int(row["repetition"]),
            row["scripted_order"],
        )
        groups[key][str(row["target"])] = _prefeedback_signature(row)
    return bool(groups) and all(
        set(values) == {"green", "blue"} and values["green"] == values["blue"]
        for values in groups.values()
    )


def _active_progress_candidate_identity(rows: Sequence[Mapping[str, Any]]) -> bool:
    groups: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["arm"] not in {"active_goal_main", "progress_only"}:
            continue
        key = (row["root_id"], float(row["p_green"]), row["target"])
        groups[key][str(row["arm"])] = row
    for values in groups.values():
        if set(values) != {"active_goal_main", "progress_only"}:
            return False
        for arm in ("active_goal_main", "progress_only"):
            if not values[arm]["levels"][0]["trace"]:
                return False
        active = values["active_goal_main"]["levels"][0]["trace"][0]
        progress = values["progress_only"]["levels"][0]["trace"][0]
        if active["candidate_evaluations"] != progress["candidate_evaluations"]:
            return False
    return bool(groups)


def _row_metrics(row: Mapping[str, Any]) -> dict[str, float]:
    cap = float(row["shared_per_level_action_cap"])
    feedback = row["levels"][0]["first_decisive_feedback_action"]
    l2_directional = bool(row["levels"][1]["first_intent"] == row["target"])
    repeats = 0
    noops = 0
    invalid = 0
    wrong = 0
    for level in row["levels"]:
        states = (
            [json.dumps(level["trace"][0]["state_before"], sort_keys=True)]
            if level["trace"]
            else []
        )
        states.extend(json.dumps(event["state_after"], sort_keys=True) for event in level["trace"])
        repeats += max(0, len(states) - len(set(states)))
        noops += int(level["blocked_or_noop"])
        invalid += int(level["invalid_actions"])
        wrong += int(level["wrong_goal_entries"])
    capped_total = sum(float(level["capped_cost"]) for level in row["levels"])
    return {
        "efficiency": float(row["efficiency"]),
        "l1_cost_efficiency": max(0.0, min(1.0, 1.0 - float(row["l1_capped_cost"]) / cap)),
        "l2_cost_efficiency": max(0.0, min(1.0, 1.0 - float(row["l2_capped_cost"]) / cap)),
        "l1_completion": float(bool(row["l1_success"])),
        "l2_completion": float(bool(row["l2_success"])),
        "joint_completion": float(bool(row["joint_success"])),
        "mean_real_actions": float(row["actual_actions"]),
        "capped_action_cost": capped_total,
        "excess_actions": capped_total - float(row["oracle_actions"]),
        "actions_to_decisive_feedback": float(cap if feedback is None else feedback),
        "l1_capped_action_cost": float(row["l1_capped_cost"]),
        "directional_correctness": float(l2_directional),
        "repeat_state": float(repeats),
        "noop": float(noops),
        "invalid": float(invalid),
        "reset": float(row["arm"] == "level_reset"),
        "wrong_goal_entries": float(wrong),
    }


def aggregate_root_metrics(
    config: Mapping[str, Any],
    panel: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, float]]]:
    by_instance: dict[tuple[str, str, float, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_instance[
            (str(row["root_id"]), str(row["arm"]), float(row["p_green"]), str(row["target"]))
        ].append(row)

    per_target: dict[tuple[str, str, float, str], dict[str, float]] = {}
    for key, values in by_instance.items():
        converted = [_row_metrics(row) for row in values]
        per_target[key] = {
            metric: float(sum(value[metric] for value in converted) / len(converted))
            for metric in converted[0]
        }

    result: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    priors = tuple(float(value) for value in config["design"]["panels"][panel]["priors_p_green"])
    root_ids = sorted({key[0] for key in per_target})
    for root_id in root_ids:
        for arm in panel_arms(config, panel):
            prior_values = []
            for p_green in priors:
                green = per_target[(root_id, arm, p_green, "green")]
                blue = per_target[(root_id, arm, p_green, "blue")]
                prior_values.append(
                    {
                        metric: p_green * green[metric] + (1.0 - p_green) * blue[metric]
                        for metric in green
                    }
                )
            result[root_id][arm] = {
                metric: float(sum(value[metric] for value in prior_values) / len(prior_values))
                for metric in prior_values[0]
            }
    return dict(result)


def _bootstrap_panel(
    config: Mapping[str, Any],
    panel: str,
    roots: Sequence[Mapping[str, Any]],
    root_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> tuple[dict[str, dict[str, list[float]]], dict[tuple[str, str, str], np.ndarray]]:
    arms = panel_arms(config, panel)
    metrics = ("efficiency", "l1_cost_efficiency", "l2_cost_efficiency")
    columns = [(arm, metric) for arm in arms for metric in metrics]
    root_map = {str(root["root_id"]): root for root in roots}
    strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for root_id in root_metrics:
        cell = root_map[root_id]["factor_cell"]
        strata[(cell["topology"], cell["probe_cost_direction"], cell["button_position"])].append(
            root_id
        )
    repetitions = int(config["statistics"]["bootstrap"]["replicates"])
    seed = stable_domain_seed(int(config["statistics"]["bootstrap"]["seed"]), panel)
    rng = np.random.default_rng(seed)
    samples = np.zeros((repetitions, len(columns)), dtype=np.float64)
    total = sum(len(ids) for ids in strata.values())
    batch_size = 500
    for start in range(0, repetitions, batch_size):
        stop = min(repetitions, start + batch_size)
        batch = np.zeros((stop - start, len(columns)), dtype=np.float64)
        for ids in strata.values():
            matrix = np.asarray(
                [
                    [root_metrics[root_id][arm][metric] for arm, metric in columns]
                    for root_id in ids
                ],
                dtype=np.float64,
            )
            indices = rng.integers(0, len(ids), size=(stop - start, len(ids)))
            batch += matrix[indices].sum(axis=1)
        samples[start:stop] = batch / total
    distributions: dict[str, dict[str, list[float]]] = defaultdict(dict)
    for index, (arm, metric) in enumerate(columns):
        distributions[arm][metric] = samples[:, index].tolist()
    return dict(distributions), {
        cell: np.asarray(ids, dtype=object) for cell, ids in strata.items()
    }


def _ci(values: Sequence[float], confidence: float = 0.95) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    alpha = (1.0 - confidence) / 2.0
    return [float(np.quantile(array, alpha)), float(np.quantile(array, 1.0 - alpha))]


def _sample_sd(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.std(array, ddof=1)) if len(array) > 1 else 0.0


def _point_arm_metrics(
    arms: Sequence[str],
    root_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    bootstrap: Mapping[str, Mapping[str, Sequence[float]]],
    row_counts: Mapping[str, int],
) -> dict[str, dict[str, Any]]:
    result = {}
    for arm in arms:
        values = [root[arm] for root in root_metrics.values()]
        means = {
            metric: float(np.mean([value[metric] for value in values])) for metric in values[0]
        }
        result[arm] = {
            "independent_roots": len(values),
            "episodes": int(row_counts[arm]),
            "l1_completion": means["l1_completion"],
            "l2_completion": means["l2_completion"],
            "joint_completion": means["joint_completion"],
            "primary_efficiency": means["efficiency"],
            "primary_efficiency_ci": _ci(bootstrap[arm]["efficiency"]),
            "mean_real_actions": means["mean_real_actions"],
            "capped_action_cost": means["capped_action_cost"],
            "excess_actions": means["excess_actions"],
            "actions_to_decisive_feedback": means["actions_to_decisive_feedback"],
            "l1_capped_action_cost": means["l1_capped_action_cost"],
            "l1_cost_efficiency": means["l1_cost_efficiency"],
            "l2_cost_efficiency": means["l2_cost_efficiency"],
            "directional_correctness": means["directional_correctness"],
            "repeat_state": means["repeat_state"],
            "noop": means["noop"],
            "invalid": means["invalid"],
            "reset": means["reset"],
        }
    return result


def _intent_agreement(
    rows: Sequence[Mapping[str, Any]],
    left: str,
    right: str,
) -> float:
    groups: dict[tuple[str, float, str], dict[str, tuple[str | None, ...]]] = defaultdict(dict)
    for row in rows:
        if row["arm"] not in {left, right} or int(row["repetition"]) != 0:
            continue
        key = (str(row["root_id"]), float(row["p_green"]), str(row["target"]))
        groups[key][str(row["arm"])] = tuple(level["first_intent"] for level in row["levels"])
    eligible = [value for value in groups.values() if set(value) == {left, right}]
    return float(np.mean([value[left] == value[right] for value in eligible])) if eligible else 0.0


def _prior_flip_teacher_agreement(
    rows: Sequence[Mapping[str, Any]],
    priors_p_green: Sequence[float],
) -> float:
    registered_priors = {float(value) for value in priors_p_green}
    groups: dict[tuple[str, str], dict[str, dict[float, str | None]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        if row["arm"] not in {"active_goal_main", "bayes_goal_teacher"}:
            continue
        if int(row["repetition"]) != 0:
            continue
        key = (str(row["root_id"]), str(row["target"]))
        groups[key][str(row["arm"])][float(row["p_green"])] = row["levels"][0]["first_intent"]
    values = []
    for arms in groups.values():
        if set(arms) != {"active_goal_main", "bayes_goal_teacher"}:
            continue
        teacher = arms["bayes_goal_teacher"]
        active = arms["active_goal_main"]
        if set(teacher) != registered_priors or len(set(teacher.values())) != 2:
            continue
        values.append(active == teacher)
    return float(np.mean(values)) if values else 0.0


def _structural_headroom(
    config: Mapping[str, Any],
    panel: str,
    roots: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = [
        decision
        for root in roots
        for level in root["levels"][:1]
        for decision in level["decision_audit"]
    ]
    disagreement = float(
        np.mean([bool(row["active_progress_decision_disagreement"]) for row in rows])
    )
    gaps = [float(row["exact_expected_cost_headroom"]) for row in rows]
    return {
        "teacher_minus_nearest": float(np.mean(gaps)),
        "teacher_minus_progress": float(np.mean(gaps)),
        "decision_disagreement_fraction": disagreement,
        "task_classification": (
            "uniform_low_regret_expected"
            if panel == "core_uniform"
            else "eligibility_conditioned_bayes_risk_disagreement"
        ),
        "gap_quantiles": {
            "q0": float(np.quantile(gaps, 0.0)),
            "q25": float(np.quantile(gaps, 0.25)),
            "q50": float(np.quantile(gaps, 0.5)),
            "q75": float(np.quantile(gaps, 0.75)),
            "q100": float(np.quantile(gaps, 1.0)),
        },
        "evidence": "root-bank L1 exact decision_audit",
    }


def select_baseline(
    config: Mapping[str, Any],
    panel: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    roots = load_roots(panel, "selection", base=base)
    checks = validate_rows(config, panel, "selection", roots, rows, replay=True)
    if any(check["status"] != "PASS" for check in checks):
        raise ContractError("selection row grid or trace validation failed")
    root_metrics = aggregate_root_metrics(config, panel, rows)
    candidates = tuple(config["statistics"]["selection_baseline_candidates"])
    scores = {
        arm: float(np.mean([value[arm]["efficiency"] for value in root_metrics.values()]))
        for arm in candidates
    }
    tie_order = tuple(config["statistics"]["selection_tie_order"])
    winner = max(candidates, key=lambda arm: (scores[arm], -tie_order.index(arm)))
    return {
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "panel": panel,
        "split": "selection",
        "independent_root_dyads": len(roots),
        "metric": "completion_weighted_oracle_normalized_efficiency",
        "candidate_scores": scores,
        "tie_order": list(tie_order),
        "winner": winner,
        "validity_checks": checks,
    }


def score_panel(
    config: Mapping[str, Any],
    panel: str,
    split: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    base: str | Path | None = None,
    replay: bool = True,
) -> dict[str, Any]:
    roots = load_roots(panel, split, base=base)
    checks = validate_rows(config, panel, split, roots, rows, replay=replay)
    if any(check["status"] != "PASS" for check in checks):
        return {
            "panel": panel,
            "status": "CONTRACT_INVALID",
            "validity_checks": checks,
            "denominator": denominator_closure(config, panel, roots, rows),
            "arms": {},
        }
    root_metrics = aggregate_root_metrics(config, panel, rows)
    bootstrap, _ = _bootstrap_panel(config, panel, roots, root_metrics)
    counts = Counter(str(row["arm"]) for row in rows)
    arm_metrics = _point_arm_metrics(panel_arms(config, panel), root_metrics, bootstrap, counts)
    active_teacher_agreement = _intent_agreement(rows, "active_goal_main", "bayes_goal_teacher")
    arm_metrics["active_goal_main"]["teacher_intent_agreement"] = active_teacher_agreement
    prior_flip_agreement = (
        _prior_flip_teacher_agreement(
            rows,
            config["design"]["panels"]["prior_conditioned_goal_ordering"]["priors_p_green"],
        )
        if panel == "prior_conditioned_goal_ordering"
        else None
    )
    arm_metrics["active_goal_main"]["prior_flip_teacher_agreement"] = prior_flip_agreement
    headroom = _structural_headroom(config, panel, roots)
    confidence = float(config["statistics"]["bootstrap"]["confidence_level"])

    if panel == "core_uniform":
        root_differences = [
            metrics["active_goal_main"]["efficiency"] - metrics["bayes_goal_teacher"]["efficiency"]
            for metrics in root_metrics.values()
        ]
        distribution = np.asarray(bootstrap["active_goal_main"]["efficiency"]) - np.asarray(
            bootstrap["bayes_goal_teacher"]["efficiency"]
        )
        point = (
            arm_metrics["active_goal_main"]["primary_efficiency"]
            - arm_metrics["bayes_goal_teacher"]["primary_efficiency"]
        )
        interval = _ci(distribution, confidence)
        margin = float(config["decision"][panel]["noninferiority_margin"])
        primary_pass = interval[0] >= -margin
        agreement_pass = active_teacher_agreement >= float(
            config["decision"][panel]["active_teacher_optimal_intent_agreement_min"]
        )
        carry_distribution = np.asarray(
            bootstrap["active_goal_main"]["l2_cost_efficiency"]
        ) - np.asarray(bootstrap["level_reset"]["l2_cost_efficiency"])
        carry_point = (
            arm_metrics["active_goal_main"]["l2_cost_efficiency"]
            - arm_metrics["level_reset"]["l2_cost_efficiency"]
        )
        carry_ci = _ci(carry_distribution, confidence)
        carry_minimum = float(
            config["decision"][panel]["minimum_active_minus_level_reset_l2_cost_efficiency"]
        )
        carry_pass = (
            carry_point >= carry_minimum
            and carry_ci[0] > 0.0
            and arm_metrics["active_goal_main"]["directional_correctness"]
            >= float(config["decision"][panel]["l2_directional_correctness_min"])
        )
        primary_inconclusive = interval[0] < -margin <= interval[1]
        carry_inconclusive = (
            carry_ci[0] <= 0.0 < carry_ci[1] or carry_point < carry_minimum <= carry_ci[1]
        )
        if not agreement_pass:
            status = "ASSAY_INDETERMINATE"
        elif primary_pass and carry_pass:
            status = "QUALIFIED_LOW_REGRET_CLOSED_LOOP"
        elif primary_inconclusive or carry_inconclusive:
            status = "VALID_INCONCLUSIVE"
        else:
            status = "VALID_NEGATIVE"
        primary = {
            "contrast_id": "core_active_minus_bayes_teacher_efficiency",
            "estimand": "root-dyad mean active minus exact Bayes teacher completion-weighted efficiency",
            "estimate": point,
            "ci": interval,
            "root_level_sd": _sample_sd(root_differences),
            "threshold_or_margin": {"noninferiority_lower_bound": -margin},
            "multiplicity": "single panel-primary contrast",
            "decision": "PASS" if primary_pass else "FAIL",
            "claim": (
                "bounded-regret closed-loop parity; no superiority or nontrivial VOI claim"
                if status == "QUALIFIED_LOW_REGRET_CLOSED_LOOP"
                else "registered bounded-regret closed-loop parity claim is not supported by this panel state"
            ),
            "supporting_carry_gate": {
                "active_minus_level_reset_l2_cost_efficiency": carry_point,
                "ci": carry_ci,
                "active_l2_directional_correctness": arm_metrics["active_goal_main"][
                    "directional_correctness"
                ],
                "decision": "PASS" if carry_pass else "FAIL",
            },
        }
    else:
        root_differences = [
            metrics["active_goal_main"]["l1_cost_efficiency"]
            - metrics["progress_only"]["l1_cost_efficiency"]
            for metrics in root_metrics.values()
        ]
        distribution = np.asarray(bootstrap["active_goal_main"]["l1_cost_efficiency"]) - np.asarray(
            bootstrap["progress_only"]["l1_cost_efficiency"]
        )
        point = (
            arm_metrics["active_goal_main"]["l1_cost_efficiency"]
            - arm_metrics["progress_only"]["l1_cost_efficiency"]
        )
        interval = _ci(distribution, confidence)
        rule = config["decision"][panel]
        headroom_pass = headroom["decision_disagreement_fraction"] >= float(
            rule["minimum_teacher_progress_decision_disagreement_fraction"]
        )
        primary_pass = point >= float(rule["minimum_primary_effect"]) and interval[0] > float(
            rule["primary_ci_lower_must_exceed"]
        )
        teacher_distribution = np.asarray(bootstrap["active_goal_main"]["efficiency"]) - np.asarray(
            bootstrap["bayes_goal_teacher"]["efficiency"]
        )
        teacher_ci = _ci(teacher_distribution, confidence)
        teacher_pass = teacher_ci[0] >= -float(rule["active_teacher_noninferiority_margin"])
        agreement_pass = active_teacher_agreement >= float(
            rule["active_teacher_optimal_intent_agreement_min"]
        )
        prior_flip_pass = prior_flip_agreement is not None and prior_flip_agreement >= float(
            rule["prior_flip_teacher_agreement_min"]
        )
        if not headroom_pass or not agreement_pass:
            status = "ASSAY_INDETERMINATE"
        elif primary_pass and teacher_pass and prior_flip_pass:
            status = "QUALIFIED_PRIOR_CONDITIONED_GOAL_ORDERING"
        elif (
            interval[0] <= 0.0 <= interval[1]
            or interval[0] < float(rule["minimum_primary_effect"]) < interval[1]
        ):
            status = "VALID_INCONCLUSIVE"
        else:
            status = "VALID_NEGATIVE"
        primary = {
            "contrast_id": "goal_ordering_active_minus_progress_l1_cost_efficiency",
            "estimand": "root-dyad paired mean of active minus progress L1 cap-normalized cost efficiency",
            "estimate": point,
            "ci": interval,
            "root_level_sd": _sample_sd(root_differences),
            "threshold_or_margin": {
                "minimum_effect": float(rule["minimum_primary_effect"]),
                "ci_lower_exceeds": float(rule["primary_ci_lower_must_exceed"]),
            },
            "multiplicity": "single panel-primary contrast",
            "decision": "PASS" if primary_pass else "FAIL",
            "claim": (
                "full contingent recovery-cost ordering versus the registered first-feedback-cost heuristic"
                if status == "QUALIFIED_PRIOR_CONDITIONED_GOAL_ORDERING"
                else "registered contingent recovery-cost ordering claim is not supported by this panel state"
            ),
            "supporting_gates": {
                "teacher_progress_decision_disagreement_fraction": headroom[
                    "decision_disagreement_fraction"
                ],
                "active_teacher_efficiency_ci": teacher_ci,
                "active_teacher_intent_agreement": active_teacher_agreement,
                "prior_flip_teacher_agreement": prior_flip_agreement,
                "headroom_decision": "PASS" if headroom_pass else "FAIL",
                "teacher_noninferiority_decision": "PASS" if teacher_pass else "FAIL",
                "teacher_intent_agreement_decision": ("PASS" if agreement_pass else "FAIL"),
                "prior_flip_decision": "PASS" if prior_flip_pass else "FAIL",
            },
        }
    return {
        "panel": panel,
        "status": status,
        "validity_checks": checks,
        "denominator": denominator_closure(config, panel, roots, rows),
        "arms": arm_metrics,
        "primary_contrast": primary,
        "headroom": headroom,
        "active_teacher_intent_agreement": active_teacher_agreement,
        "prior_flip_teacher_agreement": prior_flip_agreement,
        "root_metric_count": len(root_metrics),
    }


def invalidate_report_payload(
    payload: dict[str, Any],
    *,
    conclusion: str,
    next_step: str,
    source_status: str = "contract_invalid",
) -> None:
    """Make every human- and machine-readable decision field fail consistently."""

    payload["identity"]["final_run_state"] = "CONTRACT_INVALID"
    payload["identity"]["source_status"] = source_status
    payload["qualification"]["overall_status"] = "CONTRACT_INVALID"
    for panel in PANELS:
        payload["panels"][panel]["status"] = "CONTRACT_INVALID"
        payload["qualification"]["panels"][panel]["overall_status"] = "CONTRACT_INVALID"
        primary = payload["primary_contrasts"].setdefault(panel, {})
        primary["decision"] = "CONTRACT_INVALID"
        primary["claim"] = "No performance or mechanism claim: the experiment contract is invalid."
        payload["panels"][panel]["primary_contrast"] = primary
    for gate in payload["qualification"]["gates"]:
        gate["status"] = "CONTRACT_INVALID"
        gate["implication"] = "contract invalidity blocks qualification interpretation"
    for panel_controls in payload["controls"].values():
        for control in panel_controls:
            control["status"] = "CONTRACT_INVALID"
    payload["claim_boundary"]["supported"] = [
        "Only descriptive artifact retention; contract invalidity blocks scientific performance claims."
    ]
    payload["claim_boundary"]["not_supported"] = [
        "Any registered qualification or mechanism conclusion from this invalid run.",
        *payload["claim_boundary"]["not_supported"],
    ]
    payload["one_sentence_conclusion"] = conclusion
    payload["next_step"] = next_step


def assemble_report_payload(
    config: Mapping[str, Any],
    panel_scores: Mapping[str, Mapping[str, Any]],
    *,
    git_commit: str,
    protocol_sha256: str,
    implementation_sha256: str,
    generated_at_utc: str,
) -> dict[str, Any]:
    statuses = {panel: str(panel_scores[panel]["status"]) for panel in PANELS}
    if any(status == "CONTRACT_INVALID" for status in statuses.values()):
        overall = "CONTRACT_INVALID"
        conclusion = "实验合同或证据网格无效，当前运行不支持性能或机制结论。"
        next_step = "只修复列出的有效性问题，并按同一冻结协议完整重跑。"
    elif any(status == "ASSAY_INDETERMINATE" for status in statuses.values()):
        overall = "ASSAY_INDETERMINATE"
        conclusion = (
            "至少一个面板的 exact teacher、实现正控或结构 headroom 不足，不能解释该面板的能力结果。"
        )
        next_step = "保留全部结果；另注册任务或实现诊断，不得看结果后在本面板补题。"
    elif (
        statuses["prior_conditioned_goal_ordering"] == "QUALIFIED_PRIOR_CONDITIONED_GOAL_ORDERING"
        and statuses["core_uniform"] == "QUALIFIED_LOW_REGRET_CLOSED_LOOP"
    ):
        overall = "QUALIFIED_PRIOR_CONDITIONED_GOAL_ORDERING"
        conclusion = "在注册符号分布上，低遗憾闭环与先验条件化的完整恢复代价目标排序均通过。"
        next_step = (
            "冻结 Stage 1A explorer，进入 Stage 1B replay；仍保持 oracle dynamics/public state。"
        )
    elif statuses["core_uniform"] == "QUALIFIED_LOW_REGRET_CLOSED_LOOP":
        overall = "QUALIFIED_LOW_REGRET_CLOSED_LOOP"
        conclusion = (
            "已资格化已知动力学下的低遗憾目标探测与跨关 belief 闭环，但更强目标排序证据未通过。"
        )
        next_step = "可进入 Stage 1B replay 的低遗憾路径；Bayes-risk 目标排序仅作负结果或诊断。"
    elif any(status == "VALID_INCONCLUSIVE" for status in statuses.values()):
        overall = "VALID_INCONCLUSIVE"
        conclusion = "实验有效，但冻结样本下主要效应仍不确定。"
        next_step = "完整保存负/不确定结果，另注册后续诊断；不得追加 confirmation seed。"
    else:
        overall = "VALID_NEGATIVE"
        conclusion = "实验有效，但注册的 Stage 1A 资格条件未通过。"
        next_step = "完成 closeout，并另注册 planner/utility 诊断；不得取消已完成的对照。"

    validity = [check for panel in PANELS for check in panel_scores[panel]["validity_checks"]]
    denominators = {panel: panel_scores[panel]["denominator"] for panel in PANELS}
    primary = {panel: panel_scores[panel].get("primary_contrast", {}) for panel in PANELS}
    gates = []
    for panel in PANELS:
        gates.append(
            {
                "gate_id": f"{panel}.overall",
                "threshold": config["decision"][panel],
                "estimate": panel_scores[panel].get("primary_contrast", {}).get("estimate"),
                "ci_or_bound": panel_scores[panel].get("primary_contrast", {}).get("ci"),
                "status": statuses[panel],
                "implication": config["design"]["panels"][panel]["claim_boundary"],
            }
        )
    core_score = panel_scores["core_uniform"]
    core_primary = core_score.get("primary_contrast", {})
    core_carry = core_primary.get("supporting_carry_gate", {})
    gates.extend(
        [
            {
                "gate_id": "core_uniform.active_teacher_intent_agreement",
                "threshold": config["decision"]["core_uniform"][
                    "active_teacher_optimal_intent_agreement_min"
                ],
                "estimate": core_score.get("active_teacher_intent_agreement"),
                "ci_or_bound": "exact registered row proportion",
                "status": (
                    "PASS"
                    if core_score.get("active_teacher_intent_agreement") is not None
                    and core_score["active_teacher_intent_agreement"]
                    >= config["decision"]["core_uniform"][
                        "active_teacher_optimal_intent_agreement_min"
                    ]
                    else "FAIL"
                ),
                "implication": "generic active implementation matches the independent exact teacher intent",
            },
            {
                "gate_id": "core_uniform.l2_belief_carry",
                "threshold": {
                    "minimum_effect": config["decision"]["core_uniform"][
                        "minimum_active_minus_level_reset_l2_cost_efficiency"
                    ],
                    "ci_lower_exceeds": 0.0,
                    "directional_correctness_min": config["decision"]["core_uniform"][
                        "l2_directional_correctness_min"
                    ],
                },
                "estimate": core_carry,
                "ci_or_bound": core_carry.get("ci"),
                "status": core_carry.get("decision", "UNKNOWN"),
                "implication": "L1 factual belief is used in a fresh L2 rather than merely logged",
            },
        ]
    )
    ordering_score = panel_scores["prior_conditioned_goal_ordering"]
    ordering_primary = ordering_score.get("primary_contrast", {})
    ordering_support = ordering_primary.get("supporting_gates", {})
    gates.extend(
        [
            {
                "gate_id": "prior_conditioned_goal_ordering.structural_headroom",
                "threshold": config["decision"]["prior_conditioned_goal_ordering"][
                    "minimum_teacher_progress_decision_disagreement_fraction"
                ],
                "estimate": ordering_support.get("teacher_progress_decision_disagreement_fraction"),
                "ci_or_bound": "pre-run exact root-bank audit",
                "status": ordering_support.get("headroom_decision", "UNKNOWN"),
                "implication": "the registered assay contains teacher/progress decision disagreement",
            },
            {
                "gate_id": "prior_conditioned_goal_ordering.active_teacher_noninferiority",
                "threshold": {
                    "margin": config["decision"]["prior_conditioned_goal_ordering"][
                        "active_teacher_noninferiority_margin"
                    ]
                },
                "estimate": ordering_support.get("active_teacher_efficiency_ci"),
                "ci_or_bound": ordering_support.get("active_teacher_efficiency_ci"),
                "status": ordering_support.get("teacher_noninferiority_decision", "UNKNOWN"),
                "implication": "the generic active implementation remains close to the exact teacher",
            },
            {
                "gate_id": "prior_conditioned_goal_ordering.active_teacher_intent_agreement",
                "threshold": config["decision"]["prior_conditioned_goal_ordering"][
                    "active_teacher_optimal_intent_agreement_min"
                ],
                "estimate": ordering_support.get("active_teacher_intent_agreement"),
                "ci_or_bound": "exact registered row proportion",
                "status": ordering_support.get("teacher_intent_agreement_decision", "UNKNOWN"),
                "implication": "generic and independent exact implementations choose the same first route",
            },
            {
                "gate_id": "prior_conditioned_goal_ordering.paired_prior_route_flip",
                "threshold": config["decision"]["prior_conditioned_goal_ordering"][
                    "prior_flip_teacher_agreement_min"
                ],
                "estimate": ordering_support.get("prior_flip_teacher_agreement"),
                "ci_or_bound": "paired registered prior variants",
                "status": ordering_support.get("prior_flip_decision", "UNKNOWN"),
                "implication": "the public prior actually changes the first route in the teacher direction",
            },
        ]
    )
    controls = {
        panel: [
            {
                "control": "exact_trace_and_public_interface",
                "expected_signature": "all registered validity checks PASS",
                "observed": [check["status"] for check in panel_scores[panel]["validity_checks"]],
                "status": "PASS"
                if all(
                    check["status"] == "PASS" for check in panel_scores[panel]["validity_checks"]
                )
                else "FAIL",
                "interpretation_limit": "a passing symbolic control is not a learned-model result",
            },
            {
                "control": "bayes_goal_teacher",
                "expected_signature": "active intent agrees with exact teacher",
                "observed": panel_scores[panel].get("active_teacher_intent_agreement"),
                "status": "PASS"
                if panel_scores[panel].get("active_teacher_intent_agreement") == 1.0
                else "FAIL",
                "interpretation_limit": "teacher is a public exact reference, not an agent discovery result",
            },
            {
                "control": "no_feedback_update",
                "expected_signature": "removing factual belief writes degrades carry-sensitive behavior",
                "observed": panel_scores[panel].get("arms", {}).get("no_feedback_update", {}),
                "status": "DIAGNOSTIC",
                "interpretation_limit": "an ablation difference does not establish learned discovery",
            },
            {
                "control": "level_reset",
                "expected_signature": "resetting belief before L2 removes the registered carry advantage",
                "observed": panel_scores[panel].get("arms", {}).get("level_reset", {}),
                "status": (
                    core_carry.get("decision", "UNKNOWN")
                    if panel == "core_uniform"
                    else "DIAGNOSTIC"
                ),
                "interpretation_limit": "this isolates persistent symbolic belief, not visual memory",
            },
        ]
        for panel in PANELS
    }
    controls["prior_conditioned_goal_ordering"].append(
        {
            "control": "prior_blind",
            "expected_signature": "masking the public prior removes prior-conditioned route ordering",
            "observed": panel_scores["prior_conditioned_goal_ordering"]
            .get("arms", {})
            .get("prior_blind", {}),
            "status": "DIAGNOSTIC",
            "interpretation_limit": "the contrast concerns a frozen conditional distribution, not general VOI",
        }
    )
    supported_claims = [
        "The registered fixed-denominator symbolic outcomes and their reported decision state."
    ]
    if statuses["core_uniform"] == "QUALIFIED_LOW_REGRET_CLOSED_LOOP":
        supported_claims.append(
            "Known-dynamics, exact-belief low-regret goal probing and factual belief carry under the registered Core distribution."
        )
    if statuses["prior_conditioned_goal_ordering"] == "QUALIFIED_PRIOR_CONDITIONED_GOAL_ORDERING":
        supported_claims.append(
            "Prior-conditioned Bayes-risk goal ordering under the registered eligibility-conditioned distribution."
        )
    payload = {
        "identity": {
            "experiment_id": PROTOCOL_ID,
            "protocol_version": config["schema_version"],
            "source_status": "formal_original",
            "final_run_state": overall,
            "git_commit": git_commit,
            "config_sha256": scientific_config_sha256(config),
            "protocol_sha256": protocol_sha256,
            "scientific_implementation_sha256": implementation_sha256,
            "generated_at_utc": generated_at_utc,
            "new_model_calls": 0,
            "new_training_runs": 0,
        },
        "one_sentence_conclusion": conclusion,
        "validity_checks": validity,
        "denominator_closure": denominators,
        "panels": {
            panel: {
                "status": statuses[panel],
                "arms": panel_scores[panel].get("arms", {}),
                "primary_contrast": primary[panel],
                "headroom": panel_scores[panel].get("headroom", {}),
            }
            for panel in PANELS
        },
        "primary_contrasts": primary,
        "qualification": {
            "overall_status": overall,
            "panels": {panel: {"overall_status": statuses[panel]} for panel in PANELS},
            "gates": gates,
        },
        "controls": controls,
        "headroom": {panel: panel_scores[panel].get("headroom", {}) for panel in PANELS},
        "claim_boundary": {
            "supported": supported_claims,
            "not_supported": [
                "differential information-quantity VOI",
                "learned reader, LLM, JEPA, unknown dynamics or open rule discovery",
                "general world-model, ARC-AGI-3 or general-intelligence capability",
            ],
            "evidence_boundary": "This Markdown supports the registered stage decision but cannot replace server-retained raw rows and traces for independent rescoring.",
        },
        "next_step": next_step,
    }
    if overall == "CONTRACT_INVALID":
        invalidate_report_payload(
            payload,
            conclusion=conclusion,
            next_step=next_step,
        )
    return payload
