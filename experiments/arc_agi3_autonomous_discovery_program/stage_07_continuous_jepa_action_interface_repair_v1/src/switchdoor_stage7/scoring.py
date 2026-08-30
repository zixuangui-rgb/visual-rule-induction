"""Fixed-denominator, root-first scoring for Stage 7 confirmation."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from .selection import _COUNT_FIELDS, validate_selection_lock

CONFIRMATION_ARMS = (
    "baseline_true_rule",
    "selected_true_rule",
    "selected_wrong_rule",
)
CONFIRMATION_SCHEMA = "switchdoor-stage7-confirmation-episode-v1"
FORMAL_SCORE_SCHEMA = "switchdoor-stage7-confirmation-score-v1"
RESULT_STATES = (
    "INVALID_EXECUTION_CONTRACT",
    "VALID_NO_CONTROLLER_REPAIR",
    "VALID_INCONCLUSIVE_CONTROLLER_REPAIR",
    "UNSTABLE_CONTROLLER_REPAIR",
    "PARTIAL_CONTROLLER_REPAIR_NO_COMPLETION",
    "RULE_INSENSITIVE_CONTROLLER_REPAIR",
    "QUALIFIED_CONTINUOUS_JEPA_CONTROLLER",
)
INVALID_REASON_CODES = {
    "scientific_binding_contract_failed",
    "selection_lock_contract_failed",
    "confirmation_roster_contract_failed",
    "trajectory_replay_contract_failed",
    "execution_audit_contract_failed",
}
INCIDENT_COUNT_KEYS = {
    "scientific_deviation_count",
    "resolved_infrastructure_incident_count",
    "unresolved_infrastructure_incident_count",
    "infrastructure_missing_key_count",
}
EXECUTION_AUDIT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "scientific_freeze_sha256",
    "selection_lock_sha256",
    "confirmation_schedule_sha256",
    "confirmation_rows_sha256",
    "confirmation_rows_expected_observed",
    "replayed_rows_expected_observed",
    "registered_roster_replayed",
    "root_first_pairing_replayed",
    "training_development_confirmation_disjoint_replayed",
    "confirmation_materialized_after_selection_lock",
    "continuous_every_nonterminal_state_interface_replayed",
    "selected_true_wrong_checkpoint_stack_equal",
    "baseline_p0_v2_stateless_recipe_replayed",
    "true_and_wrong_rule_conditions_replayed",
    "private_input_firewall_replayed",
    "model_failure_rows_retained",
    "frozen_component_binding_replayed",
    "d4_assignment_replayed",
    "registered_action_caps_replayed",
    "one_independent_engine_clone_per_arm_replayed",
    "real_history_guard_replayed",
    "no_recursive_predicted_latent_replayed",
    "first_result_semantics_replayed",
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


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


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


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        _fail(f"{label} must be a lowercase SHA-256 digest")
    return value


def _confirmation_config() -> dict[str, Any]:
    value = _config().get("population", {}).get("confirmation")
    if not isinstance(value, dict):
        _fail("config lacks population.confirmation")
    if (
        value.get("roots") != 64
        or value.get("mapping_twins") != ["same_color", "cross_color"]
        or value.get("arms") != list(CONFIRMATION_ARMS)
        or value.get("episode_rows") != 1_152
        or not isinstance(value.get("lineages"), list)
        or len(value["lineages"]) != 3
    ):
        _fail("confirmation config differs from the registered 64x2x3x3 design")
    lineage_ids = _confirmation_lineage_ids(value)
    if len(set(lineage_ids)) != 3:
        _fail("confirmation lineage IDs are duplicated")
    return value


def _confirmation_lineage_ids(value: Mapping[str, Any] | None = None) -> list[str]:
    confirmation = (
        value if value is not None else _config().get("population", {}).get("confirmation", {})
    )
    rows = confirmation.get("lineages") if isinstance(confirmation, Mapping) else None
    if not isinstance(rows, list) or len(rows) != 3:
        _fail("confirmation lineage roster is malformed")
    result: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("lineage_id"), str):
            _fail("confirmation lineage record is malformed")
        result.append(str(row["lineage_id"]))
    return result


def _statistics_config() -> dict[str, Any]:
    value = _config().get("statistics")
    if not isinstance(value, dict):
        _fail("config lacks statistics")
    expected = {
        "independent_unit": "canonical_L2_L3_composite_root",
        "root_within_average": "mean_over_two_mapping_twins_and_three_confirmation_recipe_lineages",
        "primary_contrast": "baseline_true_rule_cost_minus_selected_true_rule_cost",
        "mechanism_contrast": "selected_wrong_rule_cost_minus_selected_true_rule_cost",
        "l2_cap_contrast": (
            "baseline_true_rule_L2_cap_indicator_minus_selected_true_rule_L2_cap_indicator"
        ),
    }
    if any(value.get(key) != expected_item for key, expected_item in expected.items()):
        _fail("statistics estimand or independent-unit contract changed")
    bootstrap = value.get("bootstrap")
    if bootstrap != {
        "method": "root_first_paired_percentile",
        "draws": 10_000,
        "seed": 2026090104,
        "confidence_level": 0.95,
    }:
        _fail("statistics bootstrap contract changed")
    return value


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


def root_first_paired_bootstrap(
    root_contrasts: Mapping[str, float], *, draws: int, seed: int, confidence_level: float
) -> dict[str, Any]:
    """Percentile bootstrap over the 64 independent roots only."""

    if (
        len(root_contrasts) != 64
        or draws != 10_000
        or not isinstance(seed, int)
        or isinstance(seed, bool)
        or confidence_level != 0.95
    ):
        _fail("bootstrap requires the frozen 64-root, 10000-draw design")
    roots = sorted(root_contrasts)
    values = [_finite(root_contrasts[root], label="root contrast") for root in roots]
    rng = random.Random(seed)
    samples = [statistics.fmean(values[rng.randrange(64)] for _ in range(64)) for _ in range(draws)]
    alpha = 1.0 - confidence_level
    return {
        "method": "root_first_paired_percentile",
        "independent_roots_n": 64,
        "estimate": statistics.fmean(values),
        "ci95": [_quantile(samples, alpha / 2), _quantile(samples, 1 - alpha / 2)],
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }


def _incident_counts(value: Mapping[str, int] | None) -> dict[str, int]:
    if value is None:
        _fail("valid confirmation scoring requires explicit execution incident counts")
    source = value
    if set(source) != INCIDENT_COUNT_KEYS or any(
        not isinstance(count, int) or isinstance(count, bool) or count < 0
        for count in source.values()
    ):
        _fail("execution incident counts are malformed")
    if (
        source["scientific_deviation_count"] != 0
        or source["unresolved_infrastructure_incident_count"] != 0
        or source["infrastructure_missing_key_count"] != 0
    ):
        _fail("valid confirmation scoring requires a complete deviation-free execution")
    return {key: int(source[key]) for key in sorted(INCIDENT_COUNT_KEYS)}


def _validate_confirmation_row(
    row: Mapping[str, Any], *, selection_lock_sha256: str, selected_arm_id: str
) -> dict[str, Any]:
    required = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "selection_lock_sha256",
        "root_id",
        "mapping",
        "lineage_id",
        "arm_id",
        "recipe_arm_id",
        "rule_condition",
        "completed_levels",
        "full_episode_completed",
        "l2_action_cap_hit",
        "l3_action_cap_hit",
        "penalized_action_cost",
        *_COUNT_FIELDS,
    }
    if set(row) != required:
        _fail("confirmation row has missing or extra fields")
    config = _config()
    confirmation = _confirmation_config()
    arm_id = row.get("arm_id")
    expected_recipe = "p0__v2__stateless" if arm_id == "baseline_true_rule" else selected_arm_id
    expected_rule = "wrong" if arm_id == "selected_wrong_rule" else "true"
    if (
        row.get("schema") != CONFIRMATION_SCHEMA
        or row.get("protocol_id") != config.get("protocol_id")
        or row.get("scientific_config_sha256") != _config_sha256()
        or row.get("selection_lock_sha256") != selection_lock_sha256
        or arm_id not in CONFIRMATION_ARMS
        or row.get("recipe_arm_id") != expected_recipe
        or row.get("rule_condition") != expected_rule
        or row.get("mapping") not in confirmation["mapping_twins"]
        or row.get("lineage_id") not in _confirmation_lineage_ids(confirmation)
    ):
        _fail("confirmation row identity, recipe, or rule condition changed")
    root_id = row.get("root_id")
    if not isinstance(root_id, str) or not root_id:
        _fail("confirmation root id must be non-empty text")
    completed = row.get("completed_levels")
    full = row.get("full_episode_completed")
    cap = row.get("l2_action_cap_hit")
    l3_cap = row.get("l3_action_cap_hit")
    if (
        not isinstance(completed, int)
        or isinstance(completed, bool)
        or not 0 <= completed <= 2
        or not isinstance(full, bool)
        or full is not (completed == 2)
        or not isinstance(cap, bool)
        or not isinstance(l3_cap, bool)
        or completed != int(not cap) + int(not l3_cap)
    ):
        _fail("confirmation completion or L2-cap fields are inconsistent")
    cost = _finite(row.get("penalized_action_cost"), label="confirmation cost")
    if cost < 0:
        _fail("confirmation penalized cost must be non-negative")
    return {
        "root_id": root_id,
        "mapping": str(row["mapping"]),
        "lineage_id": str(row["lineage_id"]),
        "arm_id": str(arm_id),
        "recipe_arm_id": str(row["recipe_arm_id"]),
        "rule_condition": str(row["rule_condition"]),
        "completed_levels": int(completed),
        "full_episode_completed": bool(full),
        "l2_action_cap_hit": bool(cap),
        "l3_action_cap_hit": bool(l3_cap),
        "penalized_action_cost": cost,
        **{field: _nonnegative_int(row.get(field), label=field) for field in _COUNT_FIELDS},
    }


def validate_confirmation_rows(
    rows: Sequence[Mapping[str, Any]], *, selection_lock: Mapping[str, Any]
) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """Close the exact 64 x 2 x 3 x 3 confirmation denominator."""

    lock = validate_selection_lock(selection_lock)
    confirmation = _confirmation_config()
    if len(rows) != confirmation["episode_rows"]:
        _fail("confirmation denominator is not exactly 1152 rows")
    validated: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    roots: set[str] = set()
    for source in rows:
        if not isinstance(source, Mapping):
            _fail("confirmation row must be an object")
        row = _validate_confirmation_row(
            source,
            selection_lock_sha256=str(lock["selection_lock_sha256"]),
            selected_arm_id=str(lock["selected_arm_id"]),
        )
        identity = (
            row["root_id"],
            row["mapping"],
            row["lineage_id"],
            row["arm_id"],
        )
        if identity in validated:
            _fail("confirmation panel contains a duplicate cell")
        validated[identity] = row
        roots.add(row["root_id"])
    if len(roots) != 64:
        _fail("confirmation panel does not contain exactly 64 roots")
    expected = {
        (root, mapping, lineage, arm)
        for root in roots
        for mapping in confirmation["mapping_twins"]
        for lineage in _confirmation_lineage_ids(confirmation)
        for arm in CONFIRMATION_ARMS
    }
    if set(validated) != expected:
        _fail("confirmation panel is not the complete registered Cartesian product")
    from .design import expected_confirmation_keys

    if set(validated) != set(expected_confirmation_keys(lock)):
        _fail("confirmation panel identities differ from the locked fresh schedule")
    return validated


def _validate_execution_audit(
    value: Mapping[str, Any],
    *,
    selection_lock_sha256: str,
    scientific_freeze_sha256: str,
    confirmation_schedule_sha256: str,
    confirmation_rows_sha256: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != EXECUTION_AUDIT_FIELDS:
        _fail("execution audit has missing or extra fields")
    if (
        value.get("schema") != "switchdoor-stage7-execution-audit-v1"
        or value.get("protocol_id") != _config()["protocol_id"]
        or value.get("scientific_config_sha256") != _config_sha256()
        or value.get("scientific_freeze_sha256") != scientific_freeze_sha256
        or value.get("selection_lock_sha256") != selection_lock_sha256
        or value.get("confirmation_schedule_sha256") != confirmation_schedule_sha256
        or value.get("confirmation_rows_sha256") != confirmation_rows_sha256
        or value.get("confirmation_rows_expected_observed") != [1_152, 1_152]
        or value.get("replayed_rows_expected_observed") != [1_152, 1_152]
    ):
        _fail("execution audit identity, receipt, or denominator changed")
    checks = EXECUTION_AUDIT_FIELDS - {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "scientific_freeze_sha256",
        "selection_lock_sha256",
        "confirmation_schedule_sha256",
        "confirmation_rows_sha256",
        "confirmation_rows_expected_observed",
        "replayed_rows_expected_observed",
    }
    if any(value.get(key) is not True for key in checks):
        _fail("execution audit did not pass every registered replay check")
    return dict(value)


def determine_result_state(
    *,
    primary: Mapping[str, Any],
    mechanism: Mapping[str, Any],
    lineage_directions: Mapping[str, float],
    selected_success_root_count: int,
    selected_success_lineage_count: int,
    l2_cap_reduction: Mapping[str, Any],
) -> str:
    """Apply the seven valid result states in preregistered precedence."""

    states = _config().get("result_states", {}).get("precedence")
    if states != list(RESULT_STATES):
        _fail("result-state precedence differs from the implementation")
    primary_estimate = _finite(primary.get("estimate"), label="primary estimate")
    mechanism_estimate = _finite(mechanism.get("estimate"), label="mechanism estimate")
    primary_ci = primary.get("ci95")
    mechanism_ci = mechanism.get("ci95")
    if (
        not isinstance(primary_ci, list)
        or len(primary_ci) != 2
        or not isinstance(mechanism_ci, list)
        or len(mechanism_ci) != 2
    ):
        _fail("registered confidence interval is malformed")
    primary_lower = _finite(primary_ci[0], label="primary CI lower")
    mechanism_lower = _finite(mechanism_ci[0], label="mechanism CI lower")
    confirmation = _confirmation_config()
    if set(lineage_directions) != set(_confirmation_lineage_ids(confirmation)):
        _fail("lineage-direction roster changed")
    qualification = _config().get("qualification", {})
    min_roots = qualification.get("distributed_success_min_distinct_roots")
    min_lineages = qualification.get("distributed_success_min_distinct_lineages")
    if min_roots != 2 or min_lineages != 2:
        _fail("distributed-success definition changed")
    l2_estimate = _finite(l2_cap_reduction.get("estimate"), label="L2 cap estimate")
    l2_ci = l2_cap_reduction.get("ci95")
    if not isinstance(l2_ci, list) or len(l2_ci) != 2:
        _fail("L2 cap confidence interval is malformed")
    l2_lower = _finite(l2_ci[0], label="L2 cap CI lower")
    if primary_estimate <= 0:
        state = "VALID_NO_CONTROLLER_REPAIR"
    elif primary_lower <= 0:
        state = "VALID_INCONCLUSIVE_CONTROLLER_REPAIR"
    elif not all(
        _finite(value, label="lineage direction") > 0 for value in lineage_directions.values()
    ):
        state = "UNSTABLE_CONTROLLER_REPAIR"
    elif (
        selected_success_root_count < min_roots
        or selected_success_lineage_count < min_lineages
        or l2_estimate <= 0
        or l2_lower <= 0
    ):
        state = "PARTIAL_CONTROLLER_REPAIR_NO_COMPLETION"
    elif mechanism_estimate <= 0 or mechanism_lower <= 0:
        state = "RULE_INSENSITIVE_CONTROLLER_REPAIR"
    else:
        state = "QUALIFIED_CONTINUOUS_JEPA_CONTROLLER"
    if state not in RESULT_STATES:
        _fail("result-state implementation is not registered")
    return state


def _arm_root_means(
    panel: Mapping[tuple[str, str, str, str], Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    roots = sorted({identity[0] for identity in panel})
    confirmation = _confirmation_config()
    result: dict[str, dict[str, float]] = {arm: {} for arm in CONFIRMATION_ARMS}
    for arm in CONFIRMATION_ARMS:
        for root in roots:
            values = [
                _finite(
                    panel[(root, mapping, lineage, arm)]["penalized_action_cost"],
                    label="episode cost",
                )
                for mapping in confirmation["mapping_twins"]
                for lineage in _confirmation_lineage_ids(confirmation)
            ]
            if len(values) != 6:
                _fail("root repeated-measure denominator changed")
            result[arm][root] = statistics.fmean(values)
    return result


def score_confirmation(
    rows: Sequence[Mapping[str, Any]],
    *,
    selection_lock: Mapping[str, Any],
    scientific_freeze: Mapping[str, Any],
    confirmation_schedule_sha256: str,
    execution_audit: Mapping[str, Any],
    execution_source_receipt: Mapping[str, Any],
    execution_incident_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Validate all failures in-place, then compute the three root-level estimands."""

    lock = validate_selection_lock(selection_lock)
    from .binding import validate_scientific_freeze

    freeze = validate_scientific_freeze(scientific_freeze)
    freeze_sha = _require_sha256(freeze["scientific_freeze_sha256"], label="scientific freeze")
    if (
        lock["scientific_freeze_sha256"] != freeze_sha
        or lock["source_revision"] != freeze["source_revision"]
    ):
        _fail("selection lock is not derived from the supplied scientific freeze")
    incidents = _incident_counts(execution_incident_counts)
    panel = validate_confirmation_rows(rows, selection_lock=lock)
    schedule_sha = _require_sha256(confirmation_schedule_sha256, label="confirmation schedule")
    from .design import confirmation_schedule_manifest

    expected_schedule_sha = confirmation_schedule_manifest(lock)["schedule_sha256"]
    if schedule_sha != expected_schedule_sha:
        _fail("confirmation schedule SHA-256 differs from the locked registered schedule")
    rows_sha = _canonical_sha256(list(rows))
    audit = _validate_execution_audit(
        execution_audit,
        selection_lock_sha256=str(lock["selection_lock_sha256"]),
        scientific_freeze_sha256=freeze_sha,
        confirmation_schedule_sha256=schedule_sha,
        confirmation_rows_sha256=rows_sha,
    )
    from .population import population_manifest
    from .replay import validate_execution_source_receipt

    source = validate_execution_source_receipt(execution_source_receipt, phase="confirmation")
    source_bindings = source["source_bindings"]
    frozen_files = freeze["runtime_binding"]["scientific_file_receipts"]
    if (
        source["selection_lock_sha256"] != lock["selection_lock_sha256"]
        or source_bindings["scientific_freeze"] != freeze_sha
        or source_bindings["schedule"] != schedule_sha
        or source_bindings["scored_rows"] != rows_sha
        or source_bindings["population_manifest"]
        != _canonical_sha256(population_manifest("confirmation", selection_lock=lock))
        or source_bindings["stage4b_qualified_capsule"] != lock["stage4b_qualified_capsule_sha256"]
        or source_bindings["stage4b_qualified_capsule"] != frozen_files["stage4b_qualified_capsule"]
        or source_bindings["stage6_formal_score"] != lock["stage6_formal_score_sha256"]
        or source_bindings["stage6_formal_score"] != frozen_files["stage6_formal_score"]
    ):
        _fail("confirmation execution source receipt does not bind the locked sources")
    roots = sorted({identity[0] for identity in panel})
    confirmation = _confirmation_config()
    root_arm = _arm_root_means(panel)
    primary_roots = {
        root: root_arm["baseline_true_rule"][root] - root_arm["selected_true_rule"][root]
        for root in roots
    }
    mechanism_roots = {
        root: root_arm["selected_wrong_rule"][root] - root_arm["selected_true_rule"][root]
        for root in roots
    }
    statistics_config = _statistics_config()
    bootstrap_config = statistics_config["bootstrap"]
    draws = int(bootstrap_config["draws"])
    seed = int(bootstrap_config["seed"])
    confidence = float(bootstrap_config["confidence_level"])
    primary = root_first_paired_bootstrap(
        primary_roots, draws=draws, seed=seed, confidence_level=confidence
    )
    mechanism = root_first_paired_bootstrap(
        mechanism_roots, draws=draws, seed=seed, confidence_level=confidence
    )
    l2_cap_roots = {
        root: statistics.fmean(
            int(panel[(root, mapping, lineage, "baseline_true_rule")]["l2_action_cap_hit"])
            - int(panel[(root, mapping, lineage, "selected_true_rule")]["l2_action_cap_hit"])
            for mapping in confirmation["mapping_twins"]
            for lineage in _confirmation_lineage_ids(confirmation)
        )
        for root in roots
    }
    l2_cap_reduction = root_first_paired_bootstrap(
        l2_cap_roots, draws=draws, seed=seed, confidence_level=confidence
    )
    lineage_directions: dict[str, float] = {}
    for lineage in _confirmation_lineage_ids(confirmation):
        values = [
            panel[(root, mapping, lineage, "baseline_true_rule")]["penalized_action_cost"]
            - panel[(root, mapping, lineage, "selected_true_rule")]["penalized_action_cost"]
            for root in roots
            for mapping in confirmation["mapping_twins"]
        ]
        lineage_directions[lineage] = statistics.fmean(values)

    arm_rows = {
        arm: [row for row in panel.values() if row["arm_id"] == arm] for arm in CONFIRMATION_ARMS
    }
    arm_aggregates: dict[str, dict[str, Any]] = {}
    for arm, values in arm_rows.items():
        arm_aggregates[arm] = {
            "root_first_mean_penalized_action_cost": statistics.fmean(root_arm[arm].values()),
            "mean_completed_levels": statistics.fmean(row["completed_levels"] for row in values),
            "full_episode_completion_rate": statistics.fmean(
                row["full_episode_completed"] for row in values
            ),
            "l2_action_cap_rate": statistics.fmean(row["l2_action_cap_hit"] for row in values),
            "l3_action_cap_rate": statistics.fmean(row["l3_action_cap_hit"] for row in values),
            "full_success_root_count": len(
                {row["root_id"] for row in values if row["full_episode_completed"]}
            ),
            "full_success_lineage_count": len(
                {row["lineage_id"] for row in values if row["full_episode_completed"]}
            ),
            **{f"{field}_count": sum(int(row[field]) for row in values) for field in _COUNT_FIELDS},
        }
    selected_success_roots = int(arm_aggregates["selected_true_rule"]["full_success_root_count"])
    selected_success_lineages = int(
        arm_aggregates["selected_true_rule"]["full_success_lineage_count"]
    )
    result_state = determine_result_state(
        primary=primary,
        mechanism=mechanism,
        lineage_directions=lineage_directions,
        selected_success_root_count=selected_success_roots,
        selected_success_lineage_count=selected_success_lineages,
        l2_cap_reduction=l2_cap_reduction,
    )
    lineage_values = sorted(lineage_directions.values())
    qualification_checks = {
        "fixed_denominator_complete": True,
        "primary_estimate_gt_zero": primary["estimate"] > 0,
        "primary_ci_lower_gt_zero": primary["ci95"][0] > 0,
        "all_three_lineage_primary_directions_positive": all(value > 0 for value in lineage_values),
        "selected_true_distributed_full_success": selected_success_roots >= 2
        and selected_success_lineages >= 2,
        "l2_cap_reduction_estimate_gt_zero": l2_cap_reduction["estimate"] > 0,
        "l2_cap_reduction_ci_lower_gt_zero": l2_cap_reduction["ci95"][0] > 0,
        "wrong_minus_true_estimate_gt_zero": mechanism["estimate"] > 0,
        "wrong_minus_true_ci_lower_gt_zero": mechanism["ci95"][0] > 0,
        "qualified": result_state == "QUALIFIED_CONTINUOUS_JEPA_CONTROLLER",
    }
    return {
        "schema": FORMAL_SCORE_SCHEMA,
        "protocol_id": _config()["protocol_id"],
        "scientific_config_sha256": _config_sha256(),
        "selection_lock_sha256": lock["selection_lock_sha256"],
        "scientific_freeze_sha256": freeze_sha,
        "confirmation_schedule_sha256": schedule_sha,
        "confirmation_rows_sha256": rows_sha,
        "execution_audit_sha256": _canonical_sha256(audit),
        "execution_source_receipt_sha256": _canonical_sha256(source),
        "selected_arm_id": lock["selected_arm_id"],
        "result_state": result_state,
        "execution": {
            "confirmation_roots_expected_observed": [64, len(roots)],
            "trajectory_rows_expected_observed": [1_152, len(panel)],
            "mapping_twins": 2,
            "registered_lineages": 3,
            "arms": 3,
            "independent_n": 64,
            "mappings_and_lineages_are_repeated_measures": True,
            "incomplete_and_failed_rows_retained": True,
        },
        "primary_baseline_true_minus_selected_true": primary,
        "mechanism_selected_wrong_minus_selected_true": mechanism,
        "l2_cap_reduction_baseline_true_minus_selected_true": l2_cap_reduction,
        "arm_aggregates": arm_aggregates,
        "per_lineage_primary_direction": lineage_directions,
        "lineage_primary_summary": {
            "registered_lineages": 3,
            "positive_direction_count": sum(value > 0 for value in lineage_values),
            "minimum": lineage_values[0],
            "median": lineage_values[1],
            "maximum": lineage_values[2],
        },
        "incident_counts": incidents,
        "validity_checks": {
            "selection_lock_bound_before_confirmation": audit["selection_lock_sha256"]
            == lock["selection_lock_sha256"],
            "registered_roster_replayed": audit["registered_roster_replayed"],
            "root_first_pairing_replayed": audit["root_first_pairing_replayed"],
            "frozen_component_binding_replayed": audit["frozen_component_binding_replayed"],
            "d4_assignment_replayed": audit["d4_assignment_replayed"],
            "registered_action_caps_replayed": audit["registered_action_caps_replayed"],
            "one_independent_engine_clone_per_arm_replayed": audit[
                "one_independent_engine_clone_per_arm_replayed"
            ],
            "real_history_guard_replayed": audit["real_history_guard_replayed"],
            "no_recursive_predicted_latent_replayed": audit[
                "no_recursive_predicted_latent_replayed"
            ],
            "first_result_semantics_replayed": audit["first_result_semantics_replayed"],
            "training_development_confirmation_disjoint_replayed": audit[
                "training_development_confirmation_disjoint_replayed"
            ],
            "confirmation_materialized_after_selection_lock": audit[
                "confirmation_materialized_after_selection_lock"
            ],
            "continuous_every_nonterminal_state_interface_replayed": audit[
                "continuous_every_nonterminal_state_interface_replayed"
            ],
            "true_and_wrong_rule_controls_share_selected_recipe": audit[
                "selected_true_wrong_checkpoint_stack_equal"
            ],
            "baseline_recipe_is_frozen_p0_v2_stateless": audit[
                "baseline_p0_v2_stateless_recipe_replayed"
            ],
            "true_and_wrong_rule_conditions_replayed": audit[
                "true_and_wrong_rule_conditions_replayed"
            ],
            "private_input_firewall_replayed": audit["private_input_firewall_replayed"],
            "model_failures_retained_in_fixed_denominator": audit["model_failure_rows_retained"],
            "no_lineage_or_seed_selection": True,
        },
        "qualification_checks": qualification_checks,
        "raw_artifacts_remain_server_internal": True,
        "claim_boundary": _config()["claim_boundary"],
    }


def invalid_score(
    reason: str, *, execution_incident_counts: Mapping[str, int] | None = None
) -> dict[str, Any]:
    if reason not in INVALID_REASON_CODES:
        _fail("invalid score needs one registered non-sensitive reason code")
    value: dict[str, Any] = {
        "schema": FORMAL_SCORE_SCHEMA,
        "protocol_id": _config()["protocol_id"],
        "scientific_config_sha256": _config_sha256(),
        "result_state": "INVALID_EXECUTION_CONTRACT",
        "invalid_reason": reason,
        "raw_artifacts_remain_server_internal": True,
        "claim_boundary": _config()["claim_boundary"],
    }
    if execution_incident_counts is not None:
        if set(execution_incident_counts) != INCIDENT_COUNT_KEYS or any(
            not isinstance(count, int) or isinstance(count, bool) or count < 0
            for count in execution_incident_counts.values()
        ):
            _fail("invalid-score incident counts are malformed")
        value["incident_counts"] = {
            key: int(execution_incident_counts[key]) for key in sorted(INCIDENT_COUNT_KEYS)
        }
    return value


__all__ = [
    "CONFIRMATION_ARMS",
    "CONFIRMATION_SCHEMA",
    "FORMAL_SCORE_SCHEMA",
    "EXECUTION_AUDIT_FIELDS",
    "INCIDENT_COUNT_KEYS",
    "INVALID_REASON_CODES",
    "RESULT_STATES",
    "determine_result_state",
    "invalid_score",
    "root_first_paired_bootstrap",
    "score_confirmation",
    "validate_confirmation_rows",
]
