"""Finite aggregate-only capsules for the restricted server return channel."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .scoring import (
    CONFIRMATION_ARMS,
    FORMAL_SCORE_SCHEMA,
    INCIDENT_COUNT_KEYS,
    INVALID_REASON_CODES,
    RESULT_STATES,
    determine_result_state,
)
from .selection import (
    _COUNT_FIELDS,
    DEVELOPMENT_ARM_IDS,
    SELECTION_CRITERION,
    descriptive_factor_effects,
    registered_recipes,
    validate_selection_lock,
)

MAX_CAPSULE_BYTES = 65_536
DEVELOPMENT_SOURCE_RECEIPT_KEYS = {
    "scientific_freeze",
    "stage4b_qualified",
    "stage6_score",
    "development_schedule",
    "development_roster",
    "development_rows",
    "training_receipts",
    "development_checkpoint_stacks",
    "development_execution_audit",
    "development_execution_receipt",
    "selection_lock",
    "stage6_bounded_diagnostic",
}
CONFIRMATION_SOURCE_RECEIPT_KEYS = {
    "scientific_freeze",
    "stage4b_qualified",
    "stage6_score",
    "selection_lock",
    "fresh_root_manifest",
    "selected_training_receipts",
    "confirmation_schedule",
    "execution_receipt",
    "confirmation_rows",
    "execution_audit",
    "confirmation_score",
}
INVALID_SOURCE_RECEIPT_KEYS = {
    "scientific_freeze",
    "execution_audit",
    "execution_receipt",
}
FORBIDDEN_KEYS = {
    "root_id",
    "root_ids",
    "trajectory_id",
    "trajectory_ids",
    "mapping",
    "lineage_id",
    "lineage_ids",
    "per_lineage_primary_direction",
    "rows",
    "trajectories",
    "levels",
    "actions",
    "events",
    "rgb",
    "latent",
    "prompt",
    "raw_output",
    "checkpoint_path",
    "server_internal_path",
    "bootstrap_draws",
    "bootstrap_seed",
}


def _fail(message: str) -> None:
    from .contracts import ContractError

    raise ContractError(message)


def _config() -> dict[str, Any]:
    from .config import load_config

    value = load_config()
    if not isinstance(value, dict):
        _fail("scientific config must be one object")
    return value


def _config_sha256() -> str:
    from .config import scientific_config_sha256

    return str(scientific_config_sha256())


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        _fail(f"{label} must be a lowercase SHA-256 digest")
    return value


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
    return int(value)


class _ValidatedCapsule(dict[str, Any]):
    """Sealed capsule; mutation after validation is rejected."""

    __slots__ = ("_seal",)

    def __init__(self, value: Mapping[str, Any]) -> None:
        dict.__init__(self, value)
        object.__setattr__(self, "_seal", _canonical_sha256(self))

    def assert_intact(self) -> None:
        if _canonical_sha256(self) != self._seal:
            _fail("validated capsule was mutated after construction")

    def _reject_mutation(self, *_args: Any, **_kwargs: Any) -> None:
        _fail("validated capsule is immutable")

    __setitem__ = _reject_mutation
    __delitem__ = _reject_mutation
    clear = _reject_mutation
    pop = _reject_mutation
    popitem = _reject_mutation
    setdefault = _reject_mutation
    update = _reject_mutation
    __ior__ = _reject_mutation

    def __setattr__(self, _name: str, _value: Any) -> None:
        _fail("validated capsule seal is immutable")

    def __delattr__(self, _name: str) -> None:
        _fail("validated capsule seal is immutable")


def _scan(value: Any, *, depth: int = 0) -> None:
    if depth > 12:
        _fail("capsule nesting exceeds the finite schema")
    if isinstance(value, Mapping):
        if len(value) > 64:
            _fail("capsule object exceeds its finite field budget")
        for key, item in value.items():
            if not isinstance(key, str) or key in FORBIDDEN_KEYS or key.endswith("_path"):
                _fail("capsule contains a forbidden or non-text key")
            _scan(item, depth=depth + 1)
        return
    if isinstance(value, list):
        if len(value) > 16:
            _fail("capsule contains an unbounded array")
        for item in value:
            _scan(item, depth=depth + 1)
        return
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int):
        if abs(value) > 100_000_000:
            _fail("capsule integer exceeds its aggregate envelope")
        return
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value) > 100_000_000:
            _fail("capsule float is non-finite or implausibly large")
        return
    if isinstance(value, str):
        if len(value) > 2_048 or value.startswith(("/", "~")) or "\\" in value:
            _fail("capsule text resembles a path or exceeds its envelope")
        return
    _fail("capsule contains an unsupported value type")


def _receipts(value: Any, *, expected: set[str]) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != expected:
        _fail("source receipt roster changed")
    return {
        key: _require_sha256(value[key], label=f"source receipt {key}") for key in sorted(expected)
    }


def _safe_incidents(value: Any, *, valid: bool) -> dict[str, int]:
    if not isinstance(value, Mapping) or set(value) != INCIDENT_COUNT_KEYS:
        _fail("incident count schema changed")
    result = {key: _nonnegative_int(value[key], label=key) for key in sorted(INCIDENT_COUNT_KEYS)}
    if valid and (
        result["scientific_deviation_count"] != 0
        or result["unresolved_infrastructure_incident_count"] != 0
        or result["infrastructure_missing_key_count"] != 0
    ):
        _fail("valid capsule cannot contain an unresolved scientific or infrastructure issue")
    return result


def _safe_development_summaries(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != 8:
        _fail("development capsule requires eight arm summaries")
    recipes = registered_recipes()
    count_fields = {f"{field}_count" for field in _COUNT_FIELDS}
    fields = {
        "arm_id",
        "recipe",
        "episode_rows",
        "worst_lineage_mean_completed_levels",
        "worst_lineage_full_episode_completion_rate",
        "worst_lineage_l2_action_cap_rate",
        "mean_completed_levels",
        "full_episode_completion_rate",
        "l2_action_cap_rate",
        "l3_action_cap_rate",
        "root_first_mean_penalized_action_cost",
        "full_success_root_count",
        "full_success_lineage_count",
        "simplicity_rank",
        *count_fields,
    }
    result: list[dict[str, Any]] = []
    for source in value:
        if not isinstance(source, Mapping) or set(source) != fields:
            _fail("development arm summary schema changed")
        arm_id = source.get("arm_id")
        if arm_id not in DEVELOPMENT_ARM_IDS or source.get("recipe") != recipes[arm_id]:
            _fail("development arm summary recipe changed")
        completed = _finite(
            source.get("worst_lineage_mean_completed_levels"), label="completed levels"
        )
        full = _finite(
            source.get("worst_lineage_full_episode_completion_rate"), label="completion rate"
        )
        cap = _finite(source.get("worst_lineage_l2_action_cap_rate"), label="L2 cap rate")
        mean_completed = _finite(source.get("mean_completed_levels"), label="mean completed")
        mean_full = _finite(
            source.get("full_episode_completion_rate"), label="mean completion rate"
        )
        mean_cap = _finite(source.get("l2_action_cap_rate"), label="mean L2 cap rate")
        mean_l3_cap = _finite(source.get("l3_action_cap_rate"), label="mean L3 cap rate")
        cost = _finite(
            source.get("root_first_mean_penalized_action_cost"), label="development cost"
        )
        success_roots = _nonnegative_int(
            source.get("full_success_root_count"), label="success root count"
        )
        success_lineages = _nonnegative_int(
            source.get("full_success_lineage_count"), label="success lineage count"
        )
        simplicity = _nonnegative_int(source.get("simplicity_rank"), label="simplicity")
        if (
            source.get("episode_rows") != 768
            or not 0 <= completed <= 2
            or not 0 <= full <= 1
            or not 0 <= cap <= 1
            or not 0 <= mean_completed <= 2
            or not 0 <= mean_full <= 1
            or not 0 <= mean_cap <= 1
            or not 0 <= mean_l3_cap <= 1
            or cost < 0
            or success_roots > 64
            or success_lineages > 6
            or simplicity > 3
        ):
            _fail("development arm aggregate is outside its registered range")
        safe = {
            "arm_id": str(arm_id),
            "recipe": dict(source["recipe"]),
            "episode_rows": 768,
            "worst_lineage_mean_completed_levels": completed,
            "worst_lineage_full_episode_completion_rate": full,
            "worst_lineage_l2_action_cap_rate": cap,
            "mean_completed_levels": mean_completed,
            "full_episode_completion_rate": mean_full,
            "l2_action_cap_rate": mean_cap,
            "l3_action_cap_rate": mean_l3_cap,
            "root_first_mean_penalized_action_cost": cost,
            "full_success_root_count": success_roots,
            "full_success_lineage_count": success_lineages,
            "simplicity_rank": simplicity,
            **{key: _nonnegative_int(source[key], label=key) for key in sorted(count_fields)},
        }
        result.append(safe)
    if {row["arm_id"] for row in result} != set(DEVELOPMENT_ARM_IDS):
        _fail("development summary arm roster changed")
    return sorted(result, key=lambda row: row["arm_id"])


def _safe_stage6_diagnostic(value: Any) -> dict[str, Any]:
    diagnostic_config = _config()["stage6_bounded_diagnostic"]
    diagnostic_output = diagnostic_config["output"]
    fields = {
        "schema",
        "source_protocol_id",
        "source_result_state",
        "source_score_sha256",
        "cells",
        "diagnostic_only",
        "used_for_selection",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        _fail("Stage 6 bounded diagnostic schema changed")
    if (
        value.get("schema") != "switchdoor-stage7-stage6-bounded-diagnostic-v1"
        or value.get("source_protocol_id") != diagnostic_config["source_protocol_id"]
        or value.get("source_result_state") != diagnostic_config["required_source_result_state"]
        or value.get("diagnostic_only") is not diagnostic_output["diagnostic_only"]
        or value.get("used_for_selection") is not diagnostic_output["used_for_selection"]
    ):
        _fail("Stage 6 bounded diagnostic identity or scope changed")
    source_sha = _require_sha256(value.get("source_score_sha256"), label="Stage 6 score")
    cells = value.get("cells")
    if not isinstance(cells, list) or len(cells) != diagnostic_output["cells"]:
        _fail("Stage 6 diagnostic requires the 4-arm x 3-level cells")
    stage6_arms = set(diagnostic_config["arms"])
    stage6_levels = set(diagnostic_config["levels"])
    cell_fields = {
        "arm_id",
        "level_id",
        "trajectory_rows",
        "decision_count",
        "no_op_action_count",
        "nonprogress_action_count",
        "self_loop_action_count",
        "repeated_state_action_count",
        "short_cycle_count",
        "v2_margin_mean",
        "v2_margin_minimum",
        "v2_margin_median",
        "v2_margin_maximum",
        "actual_choice_divergence_count",
        "no_op_rate",
        "nonprogress_rate",
        "self_loop_rate",
        "repeated_state_action_rate",
        "short_cycle_rate",
        "actual_choice_divergence_rate",
    }
    safe_cells: list[dict[str, Any]] = []
    roster: set[tuple[str, str]] = set()
    for source in cells:
        if not isinstance(source, Mapping) or set(source) != cell_fields:
            _fail("Stage 6 diagnostic cell schema changed")
        arm = source.get("arm_id")
        level = source.get("level_id")
        if arm not in stage6_arms or level not in stage6_levels:
            _fail("Stage 6 diagnostic cell identity changed")
        identity = (str(arm), str(level))
        if identity in roster:
            _fail("Stage 6 diagnostic cell is duplicated")
        roster.add(identity)
        decisions = _nonnegative_int(source.get("decision_count"), label="decision count")
        counts = {
            key: _nonnegative_int(source.get(key), label=key)
            for key in (
                "no_op_action_count",
                "nonprogress_action_count",
                "self_loop_action_count",
                "repeated_state_action_count",
                "short_cycle_count",
                "actual_choice_divergence_count",
            )
        }
        if source.get("trajectory_rows") != diagnostic_config[
            "trajectory_rows_per_arm_level"
        ] or any(count > decisions for count in counts.values()):
            _fail("Stage 6 diagnostic cell count exceeds its denominator")
        rate_keys = {
            "no_op_action_count": "no_op_rate",
            "nonprogress_action_count": "nonprogress_rate",
            "self_loop_action_count": "self_loop_rate",
            "repeated_state_action_count": "repeated_state_action_rate",
            "short_cycle_count": "short_cycle_rate",
            "actual_choice_divergence_count": "actual_choice_divergence_rate",
        }
        rates = {
            rate_key: _finite(source.get(rate_key), label=rate_key)
            for rate_key in rate_keys.values()
        }
        for count_key, rate_key in rate_keys.items():
            expected_rate = counts[count_key] / decisions if decisions else 0.0
            if not math.isclose(rates[rate_key], expected_rate, abs_tol=1e-12):
                _fail("Stage 6 diagnostic rate does not recompute from its count")
        margins = {
            "v2_margin_mean": _finite(source.get("v2_margin_mean"), label="V2 margin mean"),
            "v2_margin_minimum": _finite(
                source.get("v2_margin_minimum"), label="V2 margin minimum"
            ),
            "v2_margin_median": _finite(source.get("v2_margin_median"), label="V2 margin median"),
            "v2_margin_maximum": _finite(
                source.get("v2_margin_maximum"), label="V2 margin maximum"
            ),
        }
        if not (
            margins["v2_margin_minimum"]
            <= margins["v2_margin_median"]
            <= margins["v2_margin_maximum"]
            and margins["v2_margin_minimum"]
            <= margins["v2_margin_mean"]
            <= margins["v2_margin_maximum"]
        ):
            _fail("Stage 6 V2 margin summary is inconsistent")
        safe_cells.append(
            {
                "arm_id": str(arm),
                "level_id": str(level),
                "trajectory_rows": diagnostic_config["trajectory_rows_per_arm_level"],
                "decision_count": decisions,
                **counts,
                **rates,
                **margins,
            }
        )
    expected = {(arm, level) for arm in stage6_arms for level in stage6_levels}
    if roster != expected:
        _fail("Stage 6 bounded diagnostic roster is incomplete")
    return {
        "source_result_state": diagnostic_config["required_source_result_state"],
        "source_score_sha256": source_sha,
        "cells": sorted(safe_cells, key=lambda row: (row["arm_id"], row["level_id"])),
        "diagnostic_only": diagnostic_output["diagnostic_only"],
        "used_for_selection": diagnostic_output["used_for_selection"],
    }


def build_development_capsule(
    selection_lock: Mapping[str, Any],
    *,
    stage6_bounded_diagnostic: Mapping[str, Any],
    development_execution_audit: Mapping[str, Any],
    development_execution_source_receipt: Mapping[str, Any],
    source_receipts: Mapping[str, str],
    execution_incident_counts: Mapping[str, int],
) -> Mapping[str, Any]:
    """Project the internal selection lock to eight finite aggregate summaries."""

    lock = validate_selection_lock(selection_lock)
    summaries = _safe_development_summaries(lock["arm_summaries"])
    factor_effects = descriptive_factor_effects(summaries)
    if lock.get("descriptive_factor_effects") != factor_effects:
        _fail("development factor effects do not match the selection lock")
    diagnostic = _safe_stage6_diagnostic(stage6_bounded_diagnostic)
    from .replay import (
        validate_development_execution_audit,
        validate_execution_source_receipt,
    )

    audit = validate_development_execution_audit(development_execution_audit)
    execution_source = validate_execution_source_receipt(
        development_execution_source_receipt, phase="development"
    )
    source_bindings = execution_source["source_bindings"]
    if (
        _canonical_sha256(audit) != lock["development_execution_audit_sha256"]
        or _canonical_sha256(execution_source)
        != lock["development_execution_source_receipt_sha256"]
        or audit["scientific_freeze_sha256"] != lock["scientific_freeze_sha256"]
        or audit["development_schedule_sha256"] != lock["development_schedule_sha256"]
        or audit["development_rows_sha256"] != lock["complete_development_score_sha256"]
        or audit["training_receipt_sha256_set"] != lock["training_receipt_sha256_set"]
        or execution_source["training_receipt_sha256_set"] != lock["training_receipt_sha256_set"]
        or source_bindings["checkpoint_stack_manifest"]
        != lock["development_checkpoint_stack_manifest_sha256"]
        or source_bindings["population_manifest"] != lock["development_population_manifest_sha256"]
        or source_bindings["stage4b_qualified_capsule"] != lock["stage4b_qualified_capsule_sha256"]
        or source_bindings["stage6_formal_score"] != lock["stage6_formal_score_sha256"]
        or diagnostic["source_score_sha256"] != lock["stage6_formal_score_sha256"]
    ):
        _fail("development execution receipts do not match the selection lock")
    receipts = _receipts(source_receipts, expected=DEVELOPMENT_SOURCE_RECEIPT_KEYS)
    expected_receipts = {
        "scientific_freeze": lock["scientific_freeze_sha256"],
        "stage4b_qualified": lock["stage4b_qualified_capsule_sha256"],
        "stage6_score": diagnostic["source_score_sha256"],
        "development_schedule": lock["development_schedule_sha256"],
        "development_roster": lock["development_roster_sha256"],
        "development_rows": lock["complete_development_score_sha256"],
        "training_receipts": _canonical_sha256(lock["training_receipt_sha256_set"]),
        "development_checkpoint_stacks": lock["development_checkpoint_stack_manifest_sha256"],
        "development_execution_audit": lock["development_execution_audit_sha256"],
        "development_execution_receipt": lock["development_execution_source_receipt_sha256"],
        "selection_lock": _canonical_sha256(selection_lock),
        "stage6_bounded_diagnostic": _canonical_sha256(stage6_bounded_diagnostic),
    }
    if any(receipts[key] != expected for key, expected in expected_receipts.items()):
        _fail("development capsule source receipt does not match its validated artifact")
    selected_summary = next(
        summary for summary in summaries if summary["arm_id"] == lock["selected_arm_id"]
    )
    capsule = {
        "schema": "switchdoor-stage7-development-capsule-v1",
        "protocol_id": _config()["protocol_id"],
        "scientific_config_sha256": _config_sha256(),
        "result_state": "DEVELOPMENT_RECIPE_LOCKED",
        "execution": {
            "development_roots_expected_observed": [64, 64],
            "episode_rows_expected_observed": [6_144, 6_144],
            "factorial_cells_expected_observed": [8, 8],
            "mapping_twins_expected_observed": [2, 2],
            "registered_lineages_expected_observed": [6, 6],
            "fixed_denominator_complete": True,
            "all_registered_lineages_used_for_every_recipe": True,
            "lineage_or_seed_selection_performed": False,
        },
        "selection_criterion": list(SELECTION_CRITERION),
        "arm_summaries": summaries,
        "descriptive_factor_effects": factor_effects,
        "stage6_bounded_diagnostic": diagnostic,
        "selected_arm_id": lock["selected_arm_id"],
        "selected_recipe": dict(lock["selected_recipe"]),
        "selected_recipe_complexity": selected_summary["simplicity_rank"],
        "selection_lock_sha256": _require_sha256(
            lock["selection_lock_sha256"], label="selection lock"
        ),
        "incident_counts": _safe_incidents(execution_incident_counts, valid=True),
        "source_receipts": receipts,
        "source_selection_lock_sha256": _canonical_sha256(selection_lock),
        "evidence_scope": {
            "development_only": True,
            "confirmation_used_for_selection": False,
            "raw_artifacts_retained_on_server": True,
            "independent_receiver_replay": False,
        },
        "claim_boundary": _config()["claim_boundary"],
        "raw_artifacts_remain_server_internal": True,
    }
    _scan(capsule)
    if len(_canonical_bytes(capsule)) > MAX_CAPSULE_BYTES:
        _fail("development capsule exceeds the return-channel budget")
    return _ValidatedCapsule(capsule)


def _safe_bootstrap(value: Any) -> dict[str, Any]:
    fields = {
        "method",
        "independent_roots_n",
        "estimate",
        "ci95",
        "bootstrap_draws",
        "bootstrap_seed",
    }
    statistics_config = _config()["statistics"]["bootstrap"]
    expected_seed = statistics_config["seed"]
    if not isinstance(value, Mapping) or set(value) != fields:
        _fail("bootstrap aggregate schema changed")
    ci = value.get("ci95")
    if (
        value.get("method") != "root_first_paired_percentile"
        or value.get("independent_roots_n") != 64
        or value.get("bootstrap_draws") != 10_000
        or value.get("bootstrap_seed") != expected_seed
        or not isinstance(ci, list)
        or len(ci) != 2
    ):
        _fail("bootstrap aggregate differs from the registered analysis")
    estimate = _finite(value.get("estimate"), label="bootstrap estimate")
    lower = _finite(ci[0], label="bootstrap CI lower")
    upper = _finite(ci[1], label="bootstrap CI upper")
    if lower > upper:
        _fail("bootstrap CI bounds are reversed")
    return {
        "method": "root_first_paired_percentile",
        "independent_roots_n": 64,
        "estimate": estimate,
        "ci95": [lower, upper],
    }


def _safe_arm_aggregates(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping) or set(value) != set(CONFIRMATION_ARMS):
        _fail("confirmation arm aggregate roster changed")
    count_fields = {f"{field}_count" for field in _COUNT_FIELDS}
    fields = {
        "root_first_mean_penalized_action_cost",
        "mean_completed_levels",
        "full_episode_completion_rate",
        "l2_action_cap_rate",
        "l3_action_cap_rate",
        "full_success_root_count",
        "full_success_lineage_count",
        *count_fields,
    }
    result: dict[str, dict[str, Any]] = {}
    for arm in CONFIRMATION_ARMS:
        source = value[arm]
        if not isinstance(source, Mapping) or set(source) != fields:
            _fail("confirmation arm aggregate schema changed")
        cost = _finite(source["root_first_mean_penalized_action_cost"], label="arm cost")
        levels = _finite(source["mean_completed_levels"], label="mean completed levels")
        completion = _finite(source["full_episode_completion_rate"], label="completion rate")
        cap = _finite(source["l2_action_cap_rate"], label="L2 cap rate")
        l3_cap = _finite(source["l3_action_cap_rate"], label="L3 cap rate")
        roots = _nonnegative_int(source["full_success_root_count"], label="success roots")
        lineages = _nonnegative_int(source["full_success_lineage_count"], label="success lineages")
        if (
            cost < 0
            or not 0 <= levels <= 2
            or not 0 <= completion <= 1
            or not 0 <= cap <= 1
            or not 0 <= l3_cap <= 1
            or roots > 64
            or lineages > 3
        ):
            _fail("confirmation arm aggregate is outside its registered range")
        result[arm] = {
            "root_first_mean_penalized_action_cost": cost,
            "mean_completed_levels": levels,
            "full_episode_completion_rate": completion,
            "l2_action_cap_rate": cap,
            "l3_action_cap_rate": l3_cap,
            "full_success_root_count": roots,
            "full_success_lineage_count": lineages,
            **{key: _nonnegative_int(source[key], label=key) for key in sorted(count_fields)},
        }
    return result


def _validate_valid_score(score: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "scientific_freeze_sha256",
        "selection_lock_sha256",
        "confirmation_schedule_sha256",
        "confirmation_rows_sha256",
        "execution_audit_sha256",
        "execution_source_receipt_sha256",
        "selected_arm_id",
        "result_state",
        "execution",
        "primary_baseline_true_minus_selected_true",
        "mechanism_selected_wrong_minus_selected_true",
        "l2_cap_reduction_baseline_true_minus_selected_true",
        "arm_aggregates",
        "per_lineage_primary_direction",
        "lineage_primary_summary",
        "incident_counts",
        "validity_checks",
        "qualification_checks",
        "raw_artifacts_remain_server_internal",
        "claim_boundary",
    }
    if set(score) != fields:
        _fail("confirmation score has missing or extra fields")
    if (
        score.get("schema") != FORMAL_SCORE_SCHEMA
        or score.get("protocol_id") != _config()["protocol_id"]
        or score.get("scientific_config_sha256") != _config_sha256()
        or score.get("result_state") not in RESULT_STATES[1:]
        or score.get("selected_arm_id") not in DEVELOPMENT_ARM_IDS
        or score.get("raw_artifacts_remain_server_internal") is not True
        or score.get("claim_boundary") != _config()["claim_boundary"]
    ):
        _fail("confirmation score identity or claim boundary changed")
    selection_sha = _require_sha256(score["selection_lock_sha256"], label="selection lock")
    freeze_sha = _require_sha256(score["scientific_freeze_sha256"], label="scientific freeze")
    confirmation_schedule_sha = _require_sha256(
        score["confirmation_schedule_sha256"], label="confirmation schedule"
    )
    confirmation_rows_sha = _require_sha256(
        score["confirmation_rows_sha256"], label="confirmation rows"
    )
    execution_audit_sha = _require_sha256(score["execution_audit_sha256"], label="execution audit")
    execution_source_receipt_sha = _require_sha256(
        score["execution_source_receipt_sha256"], label="execution source receipt"
    )
    execution = score.get("execution")
    expected_execution = {
        "confirmation_roots_expected_observed": [64, 64],
        "trajectory_rows_expected_observed": [1_152, 1_152],
        "mapping_twins": 2,
        "registered_lineages": 3,
        "arms": 3,
        "independent_n": 64,
        "mappings_and_lineages_are_repeated_measures": True,
        "incomplete_and_failed_rows_retained": True,
    }
    if execution != expected_execution:
        _fail("confirmation execution denominator changed")
    primary = _safe_bootstrap(score["primary_baseline_true_minus_selected_true"])
    mechanism = _safe_bootstrap(score["mechanism_selected_wrong_minus_selected_true"])
    l2_cap_reduction = _safe_bootstrap(score["l2_cap_reduction_baseline_true_minus_selected_true"])
    arms = _safe_arm_aggregates(score["arm_aggregates"])
    directions = score.get("per_lineage_primary_direction")
    registered_lineages = [
        row["lineage_id"] for row in _config()["population"]["confirmation"]["lineages"]
    ]
    if not isinstance(directions, Mapping) or set(directions) != set(registered_lineages):
        _fail("confirmation lineage directions changed")
    safe_directions = {
        lineage: _finite(directions[lineage], label="lineage direction")
        for lineage in registered_lineages
    }
    ordered = sorted(safe_directions.values())
    expected_lineage_summary = {
        "registered_lineages": 3,
        "positive_direction_count": sum(value > 0 for value in ordered),
        "minimum": ordered[0],
        "median": ordered[1],
        "maximum": ordered[2],
    }
    if score.get("lineage_primary_summary") != expected_lineage_summary:
        _fail("lineage summary does not recompute")
    safe_incidents = _safe_incidents(score.get("incident_counts"), valid=True)
    validity = score.get("validity_checks")
    expected_validity_fields = {
        "selection_lock_bound_before_confirmation",
        "registered_roster_replayed",
        "root_first_pairing_replayed",
        "frozen_component_binding_replayed",
        "d4_assignment_replayed",
        "registered_action_caps_replayed",
        "one_independent_engine_clone_per_arm_replayed",
        "real_history_guard_replayed",
        "no_recursive_predicted_latent_replayed",
        "first_result_semantics_replayed",
        "training_development_confirmation_disjoint_replayed",
        "confirmation_materialized_after_selection_lock",
        "continuous_every_nonterminal_state_interface_replayed",
        "true_and_wrong_rule_controls_share_selected_recipe",
        "baseline_recipe_is_frozen_p0_v2_stateless",
        "true_and_wrong_rule_conditions_replayed",
        "private_input_firewall_replayed",
        "model_failures_retained_in_fixed_denominator",
        "no_lineage_or_seed_selection",
    }
    if (
        not isinstance(validity, Mapping)
        or set(validity) != expected_validity_fields
        or any(value is not True for value in validity.values())
    ):
        _fail("confirmation validity checks are incomplete")
    state = determine_result_state(
        primary=primary,
        mechanism=mechanism,
        lineage_directions=safe_directions,
        selected_success_root_count=arms["selected_true_rule"]["full_success_root_count"],
        selected_success_lineage_count=arms["selected_true_rule"]["full_success_lineage_count"],
        l2_cap_reduction=l2_cap_reduction,
    )
    if score.get("result_state") != state:
        _fail("confirmation result state does not recompute")
    checks = score.get("qualification_checks")
    expected_checks = {
        "fixed_denominator_complete": True,
        "primary_estimate_gt_zero": primary["estimate"] > 0,
        "primary_ci_lower_gt_zero": primary["ci95"][0] > 0,
        "all_three_lineage_primary_directions_positive": all(value > 0 for value in ordered),
        "selected_true_distributed_full_success": arms["selected_true_rule"][
            "full_success_root_count"
        ]
        >= 2
        and arms["selected_true_rule"]["full_success_lineage_count"] >= 2,
        "l2_cap_reduction_estimate_gt_zero": l2_cap_reduction["estimate"] > 0,
        "l2_cap_reduction_ci_lower_gt_zero": l2_cap_reduction["ci95"][0] > 0,
        "wrong_minus_true_estimate_gt_zero": mechanism["estimate"] > 0,
        "wrong_minus_true_ci_lower_gt_zero": mechanism["ci95"][0] > 0,
        "qualified": state == "QUALIFIED_CONTINUOUS_JEPA_CONTROLLER",
    }
    if checks != expected_checks:
        _fail("confirmation qualification checks do not recompute")
    return {
        "scientific_freeze_sha256": freeze_sha,
        "selection_lock_sha256": selection_sha,
        "confirmation_schedule_sha256": confirmation_schedule_sha,
        "confirmation_rows_sha256": confirmation_rows_sha,
        "execution_audit_sha256": execution_audit_sha,
        "execution_source_receipt_sha256": execution_source_receipt_sha,
        "selected_arm_id": str(score["selected_arm_id"]),
        "execution": expected_execution,
        "primary_baseline_true_minus_selected_true": primary,
        "mechanism_selected_wrong_minus_selected_true": mechanism,
        "l2_cap_reduction_baseline_true_minus_selected_true": l2_cap_reduction,
        "arm_aggregates": arms,
        "lineage_primary_summary": expected_lineage_summary,
        "incident_counts": safe_incidents,
        "validity_checks": dict(validity),
        "qualification_checks": expected_checks,
    }


def _validate_invalid_score(score: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "result_state",
        "invalid_reason",
        "raw_artifacts_remain_server_internal",
        "claim_boundary",
    }
    if "incident_counts" in score:
        fields.add("incident_counts")
    if (
        set(score) != fields
        or score.get("schema") != FORMAL_SCORE_SCHEMA
        or score.get("protocol_id") != _config()["protocol_id"]
        or score.get("scientific_config_sha256") != _config_sha256()
        or score.get("result_state") != "INVALID_EXECUTION_CONTRACT"
        or score.get("invalid_reason") not in INVALID_REASON_CODES
        or score.get("raw_artifacts_remain_server_internal") is not True
        or score.get("claim_boundary") != _config()["claim_boundary"]
    ):
        _fail("invalid score identity or reason changed")
    result: dict[str, Any] = {"invalid_reason": str(score["invalid_reason"])}
    if "incident_counts" in score:
        incidents = score["incident_counts"]
        if not isinstance(incidents, Mapping) or set(incidents) != INCIDENT_COUNT_KEYS:
            _fail("invalid-score incident counts changed")
        result["incident_counts"] = {
            key: _nonnegative_int(incidents[key], label=key) for key in sorted(INCIDENT_COUNT_KEYS)
        }
    return result


def build_confirmation_capsule(
    score: Mapping[str, Any],
    *,
    source_receipts: Mapping[str, str],
    execution_source_receipt: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    """Validate a formal score and strip roots, lineages, draws, paths, and raw data."""

    if not isinstance(score, Mapping) or score.get("result_state") not in RESULT_STATES:
        _fail("confirmation capsule requires one registered formal score")
    valid = score.get("result_state") != "INVALID_EXECUTION_CONTRACT"
    validated = _validate_valid_score(score) if valid else _validate_invalid_score(score)
    receipts = _receipts(
        source_receipts,
        expected=CONFIRMATION_SOURCE_RECEIPT_KEYS if valid else INVALID_SOURCE_RECEIPT_KEYS,
    )
    if valid:
        if execution_source_receipt is None:
            _fail("valid confirmation capsule requires the bounded execution source receipt")
        from .replay import validate_execution_source_receipt

        execution_source = validate_execution_source_receipt(
            execution_source_receipt, phase="confirmation"
        )
        bindings = execution_source["source_bindings"]
        if (
            _canonical_sha256(execution_source) != validated["execution_source_receipt_sha256"]
            or execution_source["selection_lock_sha256"] != validated["selection_lock_sha256"]
            or bindings["scientific_freeze"] != validated["scientific_freeze_sha256"]
            or bindings["schedule"] != validated["confirmation_schedule_sha256"]
            or bindings["scored_rows"] != validated["confirmation_rows_sha256"]
        ):
            _fail("confirmation execution source receipt does not match the formal score")
        expected_receipts = {
            "scientific_freeze": validated["scientific_freeze_sha256"],
            "stage4b_qualified": bindings["stage4b_qualified_capsule"],
            "stage6_score": bindings["stage6_formal_score"],
            "selection_lock": validated["selection_lock_sha256"],
            "fresh_root_manifest": bindings["population_manifest"],
            "selected_training_receipts": _canonical_sha256(
                execution_source["training_receipt_sha256_set"]
            ),
            "confirmation_schedule": validated["confirmation_schedule_sha256"],
            "execution_receipt": validated["execution_source_receipt_sha256"],
            "confirmation_rows": validated["confirmation_rows_sha256"],
            "execution_audit": validated["execution_audit_sha256"],
            "confirmation_score": _canonical_sha256(score),
        }
        if any(receipts[key] != expected for key, expected in expected_receipts.items()):
            _fail("confirmation capsule source receipt does not match its validated artifact")
    capsule: dict[str, Any] = {
        "schema": "switchdoor-stage7-confirmation-capsule-v1",
        "protocol_id": _config()["protocol_id"],
        "scientific_config_sha256": _config_sha256(),
        "result_state": score["result_state"],
        "source_receipts": receipts,
        "source_score_sha256": _canonical_sha256(score),
        "evidence_scope": {
            "raw_artifacts_retained_on_server": True,
            "server_internal_registered_replay": valid,
            "independent_receiver_replay": False,
        },
        "claim_boundary": _config()["claim_boundary"],
        "raw_artifacts_remain_server_internal": True,
    }
    if valid:
        capsule.update(validated)
    else:
        capsule["invalid"] = validated
        capsule["formal_metrics"] = None
    _scan(capsule)
    if len(_canonical_bytes(capsule)) > MAX_CAPSULE_BYTES:
        _fail("confirmation capsule exceeds the return-channel budget")
    return _ValidatedCapsule(capsule)


def write_capsule(path: str | Path, capsule: Mapping[str, Any]) -> None:
    if not isinstance(capsule, _ValidatedCapsule):
        _fail("capsule writer accepts only validated builder output")
    capsule.assert_intact()
    _scan(capsule)
    if len(_canonical_bytes(capsule)) > MAX_CAPSULE_BYTES:
        _fail("capsule exceeds the return-channel budget")
    from .contracts import write_json_new

    write_json_new(path, capsule)


__all__ = [
    "CONFIRMATION_SOURCE_RECEIPT_KEYS",
    "DEVELOPMENT_SOURCE_RECEIPT_KEYS",
    "FORBIDDEN_KEYS",
    "INVALID_SOURCE_RECEIPT_KEYS",
    "MAX_CAPSULE_BYTES",
    "build_confirmation_capsule",
    "build_development_capsule",
    "write_capsule",
]
