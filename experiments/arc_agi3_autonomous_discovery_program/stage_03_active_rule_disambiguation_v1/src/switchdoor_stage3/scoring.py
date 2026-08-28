"""Fixed-denominator, root-first Stage 3 scorer."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from switchdoor_ab.contracts import ContractError
from switchdoor_ab.experiment_b import Predictor, PredictorInput, exact_consequence
from switchdoor_ab.stats import root_first_paired_bootstrap
from switchdoor_three_level.model import SwitchMapping

from .config import canonical_sha256, load_config, scientific_config_sha256
from .experiment import validate_trajectory_replay, validate_trajectory_shape
from .topology import ARMS, build_run_schedule, build_stage3_registry, run_schedule_sha256


class Stage3ScoringError(ContractError):
    """Raw rows cannot support the registered Stage 3 analysis."""


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Stage3ScoringError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise Stage3ScoringError(f"{label} must be finite")
    return result


def _expected_cells() -> dict[tuple[str, str, int, str], Any]:
    result: dict[tuple[str, str, int, str], Any] = {}
    for block in build_run_schedule():
        for arm in ARMS:
            result[(block.root_id, block.mapping.value, block.model_seed, arm)] = block
    return result


def _validate_and_replay_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    predictors: Mapping[int, Predictor],
    checkpoint_sha256_by_seed: Mapping[int, str],
    scientific_binding_id: str,
) -> list[dict[str, Any]]:
    config = load_config()
    expected_count = int(config["fixed_denominator"]["registered_trajectory_rows"])
    if len(rows) != expected_count:
        raise Stage3ScoringError(
            f"trajectory denominator changed: expected {expected_count}, got {len(rows)}"
        )
    if set(predictors) != {0, 1, 2} or set(checkpoint_sha256_by_seed) != {0, 1, 2}:
        raise Stage3ScoringError("scorer requires all three frozen predictor seeds")
    expected = _expected_cells()
    observed: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for source in rows:
        row = validate_trajectory_shape(source)
        try:
            identity = (
                str(row["root_id"]),
                str(row["mapping"]),
                int(row["model_seed"]),
                str(row["arm"]),
            )
        except (TypeError, ValueError) as error:
            raise Stage3ScoringError("trajectory identity is malformed") from error
        if identity not in expected:
            raise Stage3ScoringError(f"unexpected trajectory cell: {identity}")
        if identity in observed:
            raise Stage3ScoringError(f"duplicate trajectory cell: {identity}")
        block = expected[identity]
        if (
            row["block_id"] != block.block_id
            or row["source_candidate_position"] != block.candidate_position
            or row["initial_commit"] != block.initial_commit.value
            or row["execution_order_index"] != block.arm_order.index(identity[3]) + 1
        ):
            raise Stage3ScoringError("trajectory differs from the frozen schedule")
        seed = identity[2]
        validate_trajectory_replay(
            row,
            predictor=predictors[seed],
            expected_binding_id=scientific_binding_id,
            expected_checkpoint_sha256=checkpoint_sha256_by_seed[seed],
        )
        levels = row["levels"]
        total = sum(int(level["penalized_actions"]) for level in levels)
        oracle = sum(int(level["oracle_actions"]) for level in levels)
        if (
            total != row["primary_total_penalized_actions"]
            or abs(
                total / oracle - _finite(row["secondary_oracle_normalized_cost"], "secondary cost")
            )
            > 1e-12
        ):
            raise Stage3ScoringError("trajectory score does not recompute from level rows")
        observed[identity] = row
    if set(observed) != set(expected):
        raise Stage3ScoringError("trajectory cell set does not close")
    return [observed[identity] for identity in sorted(observed)]


def _root_arm_values(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], float]:
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    identities: dict[tuple[str, str], set[tuple[str, int]]] = defaultdict(set)
    for row in rows:
        key = (str(row["root_id"]), str(row["arm"]))
        replicate = (str(row["mapping"]), int(row["model_seed"]))
        if replicate in identities[key]:
            raise Stage3ScoringError("duplicate within-root replicate")
        identities[key].add(replicate)
        values[key].append(_finite(row["primary_total_penalized_actions"], "primary cost"))
    expected_replicates = {(mapping.value, seed) for mapping in SwitchMapping for seed in (0, 1, 2)}
    result: dict[tuple[str, str], float] = {}
    for root in build_stage3_registry():
        for arm in ARMS:
            key = (root.root_id, arm)
            if identities[key] != expected_replicates or len(values[key]) != 6:
                raise Stage3ScoringError("root/arm within-root denominator changed")
            result[key] = sum(values[key]) / 6
    return result


def _paired_differences(root_arm: Mapping[tuple[str, str], float]) -> dict[str, float]:
    return {
        root.root_id: root_arm[(root.root_id, "reactive_single_commit")]
        - root_arm[(root.root_id, "active_multi_belief")]
        for root in build_stage3_registry()
    }


def _subgroups(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, float | int]]]:
    paired: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
    metadata: dict[tuple[str, str, int], str] = {}
    for row in rows:
        key = (str(row["root_id"]), str(row["mapping"]), int(row["model_seed"]))
        paired[key][str(row["arm"])] = _finite(
            row["primary_total_penalized_actions"], "subgroup cost"
        )
        metadata[key] = str(row["initial_commit"])
    groups: dict[str, dict[str, list[float]]] = {
        "mapping": defaultdict(list),
        "initial_commit": defaultdict(list),
        "model_seed": defaultdict(list),
    }
    for (_root, mapping, seed), arms in paired.items():
        if set(arms) != set(ARMS):
            raise Stage3ScoringError("subgroup cell lacks paired arms")
        difference = arms["reactive_single_commit"] - arms["active_multi_belief"]
        groups["mapping"][mapping].append(difference)
        groups["model_seed"][str(seed)].append(difference)
    # Rebuild initial-commit grouping without any dependence on dictionary iteration.
    groups["initial_commit"] = defaultdict(list)
    for key, arms in paired.items():
        difference = arms["reactive_single_commit"] - arms["active_multi_belief"]
        groups["initial_commit"][metadata[key]].append(difference)
    return {
        group: {
            name: {"paired_cells": len(values), "mean_difference": sum(values) / len(values)}
            for name, values in sorted(cells.items())
        }
        for group, cells in groups.items()
    }


def _request_diagnostics(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    requests = 0
    valid = 0
    exact = 0
    invalid = 0
    fallbacks = 0
    action_caps = 0
    episode_failures = 0
    for row in rows:
        episode_failures += int(not row["completed_episode"])
        for level in row["levels"]:
            action_caps += int(level["outcome"] == "ACTION_CAP")
            fallbacks += int(level["fallback_decisions"])
            for trace in level["traces"]:
                for request in trace["predictor_requests"]:
                    requests += 1
                    if request["outcome"] != "OK":
                        invalid += 1
                        continue
                    valid += 1
                    payload = request["serialized_input"]
                    try:
                        inputs = PredictorInput.from_values(**payload)
                    except (TypeError, ValueError) as error:
                        raise Stage3ScoringError("serialized predictor input is invalid") from error
                    exact += int(request["prediction"] == exact_consequence(inputs).value)
    return {
        "predictor_requests": requests,
        "valid_predictor_outputs": valid,
        "finite_semantic_exact_outputs": exact,
        "invalid_predictor_outputs": invalid,
        "fallback_decisions": fallbacks,
        "action_cap_levels": action_caps,
        "episode_failures": episode_failures,
    }


def _arm_summary(
    rows: Sequence[Mapping[str, Any]], root_arm: Mapping[tuple[str, str], float]
) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        root_values = [root_arm[(root.root_id, arm)] for root in build_stage3_registry()]
        result[arm] = {
            "root_mean_total_actions": sum(root_values) / len(root_values),
            "trajectory_rows": len(arm_rows),
            "completed_trajectories": sum(bool(row["completed_episode"]) for row in arm_rows),
            "mean_oracle_normalized_cost": sum(
                _finite(row["secondary_oracle_normalized_cost"], "normalized cost")
                for row in arm_rows
            )
            / len(arm_rows),
        }
    return result


def score_stage3(
    rows: Sequence[Mapping[str, Any]],
    *,
    predictors: Mapping[int, Predictor],
    checkpoint_sha256_by_seed: Mapping[int, str],
    scientific_binding_id: str,
    root_manifest_sha256: str,
    optimizer_updates: int,
) -> dict[str, Any]:
    """Deep-replay every raw row, then apply the one preregistered analysis."""

    if isinstance(optimizer_updates, bool) or optimizer_updates != 0:
        raise Stage3ScoringError("formal Stage 3 scoring requires zero optimizer updates")
    validated = _validate_and_replay_rows(
        rows,
        predictors=predictors,
        checkpoint_sha256_by_seed=checkpoint_sha256_by_seed,
        scientific_binding_id=scientific_binding_id,
    )
    root_arm = _root_arm_values(validated)
    differences = _paired_differences(root_arm)
    config = load_config()
    bootstrap = root_first_paired_bootstrap(
        differences,
        draws=int(config["analysis"]["bootstrap"]["draws"]),
        seed=int(config["randomization"]["bootstrap_seed"]),
    )
    active = [row for row in validated if row["arm"] == "active_multi_belief"]
    reactive_wrong = [
        row
        for row in validated
        if row["arm"] == "reactive_single_commit" and row["wrong_initial_commitment"]
    ]
    active_probe_rows = sum(
        bool(row["levels"][0]["informative_probe_executed"])
        and bool(row["levels"][0]["singleton_belief_at_end"])
        for row in active
    )
    recovered_wrong = sum(bool(row["recovered_after_wrong_commitment"]) for row in reactive_wrong)
    lower, upper = bootstrap["ci95"]
    mechanism_complete = active_probe_rows == len(active) and recovered_wrong == len(reactive_wrong)
    supported = lower > 0 and mechanism_complete
    if supported:
        interpretation = "QUALIFIED_ACTIVE_RULE_DISAMBIGUATION"
    elif upper <= 0:
        interpretation = "VALID_NEGATIVE"
    elif lower > 0:
        interpretation = "VALID_MECHANISM_NOT_CONFIRMED"
    else:
        interpretation = "VALID_INCONCLUSIVE"
    request_diagnostics = _request_diagnostics(validated)
    score = {
        "schema": "switchdoor-stage3-score-v1",
        "status": "STAGE3_SCORED",
        "protocol_id": config["protocol_id"],
        "scientific_binding_id": scientific_binding_id,
        "scientific_config_sha256": scientific_config_sha256(),
        "root_manifest_sha256": root_manifest_sha256,
        "run_schedule_sha256": run_schedule_sha256(),
        "predictor_checkpoint_sha256_by_seed": {
            str(seed): checkpoint_sha256_by_seed[seed] for seed in (0, 1, 2)
        },
        "input_trajectories_sha256": canonical_sha256(validated),
        "denominator": {
            "canonical_roots": len(build_stage3_registry()),
            "run_blocks": len(build_run_schedule()),
            "trajectory_rows": len(validated),
            "level_rows": sum(len(row["levels"]) for row in validated),
            "model_failure_rows_retained": sum(
                any(level["invalid_predictor_outputs"] for level in row["levels"])
                for row in validated
            ),
            "closed": True,
        },
        "primary": {
            "metric": config["analysis"]["primary_metric_id"],
            "contrast": config["analysis"]["primary_contrast"],
            "positive_favors": "active_multi_belief",
            **bootstrap,
        },
        "root_differences": differences,
        "arms": _arm_summary(validated, root_arm),
        "mechanism": {
            "active_rows": len(active),
            "active_real_informative_probe_and_singleton_rows": active_probe_rows,
            "reactive_wrong_commitment_rows": len(reactive_wrong),
            "reactive_recovered_from_real_feedback_rows": recovered_wrong,
            "complete": mechanism_complete,
        },
        "technical_diagnostics": request_diagnostics,
        "registered_subgroups": _subgroups(validated),
        "validity": {
            "binding_closed": True,
            "schedule_exact": True,
            "paired_cells_exact": True,
            "public_only_action_selection": True,
            "real_observation_only_belief_update": True,
            "frozen_models_zero_updates": True,
            "raw_transition_replay_exact": True,
            "root_first_analysis_exact": True,
            "scientific_deviations": [],
        },
        "decision": {
            "ci_lower_bound_greater_than_zero": lower > 0,
            "mechanism_complete": mechanism_complete,
            "registered_support_rule_satisfied": supported,
            "interpretation": interpretation,
            "performance_was_not_a_run_or_validity_gate": True,
        },
        "claim_boundary": config["claim_boundary"],
    }
    return score


__all__ = ["Stage3ScoringError", "score_stage3"]
