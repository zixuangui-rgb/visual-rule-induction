"""Bounded aggregate-only result capsule for the server's restricted return channel."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    finite_number,
    require_exact_fields,
    require_sha256,
    write_json_new,
)
from .design import ARMS, registered_primary_lineages, schedule_manifest
from .population import population_semantic_sha256
from .scoring import (
    CALL_OUTCOMES,
    INCIDENT_COUNT_KEYS,
    INVALID_REASON_CODES,
    RESULT_STATES,
    determine_result_state,
)

MAX_CAPSULE_BYTES = 65_536
SOURCE_RECEIPT_KEYS = {
    "scientific_freeze",
    "stage5_qualified_capsule",
    "stage4b_qualified_capsule",
    "root_manifest",
    "formal_schedule",
    "execution_receipt",
    "trajectory_rows",
    "exact_headroom_rows",
    "execution_audit",
}
INVALID_SOURCE_RECEIPT_KEYS = {"scientific_freeze", "execution_receipt"}
FORBIDDEN_KEYS = {
    "root_id",
    "trajectory_id",
    "source_candidate_position",
    "levels",
    "traces",
    "events",
    "prompt",
    "raw_output",
    "rgb",
    "latent",
    "checkpoint_path",
    "server_internal_path",
    "bootstrap_draws",
    "bootstrap_seed",
    "per_lineage_primary_direction",
}
EXECUTION_FIELDS = {
    "formal_roots_expected_observed",
    "blocks_expected_observed",
    "trajectory_rows_expected_observed",
    "level_rows_expected_observed",
    "exact_headroom_rows_expected_observed",
    "completed_episode_rows",
    "incomplete_episode_rows_retained",
    "independent_n",
    "mapping_twins_and_lineages_count_as_independent_n",
    "optimizer_updates_zero",
}
VALIDITY_FIELDS = {
    "registered_roster_replayed",
    "root_first_pairing_replayed",
    "real_event_only_belief_updates_replayed",
    "prediction_never_entered_fact_or_belief",
    "controller_private_field_firewall_replayed",
    "frozen_models_zero_updates",
    "model_failures_retained_in_fixed_denominator",
    "diagnostic_arms_excluded_from_promotion",
    "online_blocked_shared_first_receipts_replayed",
}
QUALIFICATION_FIELDS = {
    "fixed_denominator_complete",
    "model_free_exact_challenge_headroom_ci_lower_gt_zero",
    "primary_ci_lower_gt_zero",
    "all_three_lineage_primary_directions_positive",
    "all_accepted_updates_grounded_in_real_events_and_correct",
    "all_wrong_skew_online_rows_recover_after_first_accepted_decisive_event",
    "each_lineage_has_post_update_conditioned_vs_blind_action_influence",
    "qualified",
}


class _ValidatedCapsule(dict[str, Any]):
    """Sealed builder result; the writer rejects ad-hoc or mutated mappings."""

    __slots__ = ("_seal",)

    def __init__(self, value: Mapping[str, Any]) -> None:
        dict.__init__(self, value)
        object.__setattr__(self, "_seal", canonical_sha256(self))

    def assert_intact(self) -> None:
        if canonical_sha256(self) != self._seal:
            raise ContractError("validated capsule was mutated after construction")

    def _reject_mutation(self, *_args: Any, **_kwargs: Any) -> None:
        raise ContractError("validated capsule is immutable")

    __setitem__ = _reject_mutation
    __delitem__ = _reject_mutation
    clear = _reject_mutation
    pop = _reject_mutation
    popitem = _reject_mutation
    setdefault = _reject_mutation
    update = _reject_mutation
    __ior__ = _reject_mutation

    def __setattr__(self, _name: str, _value: Any) -> None:
        raise ContractError("validated capsule seal is immutable")

    def __delattr__(self, _name: str) -> None:
        raise ContractError("validated capsule seal is immutable")


def _scan(value: Any, *, depth: int = 0) -> None:
    if depth > 12:
        raise ContractError("capsule nesting exceeds the finite schema")
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str) or key in FORBIDDEN_KEYS:
                raise ContractError("capsule contains a forbidden or non-text key")
            _scan(item, depth=depth + 1)
        return
    if isinstance(value, list):
        if len(value) > 32:
            raise ContractError("capsule contains an unbounded array")
        for item in value:
            _scan(item, depth=depth + 1)
        return
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int):
        if abs(value) > 100_000_000:
            raise ContractError("capsule integer exceeds its aggregate envelope")
        return
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value) > 100_000_000:
            raise ContractError("capsule float is non-finite or implausibly large")
        return
    if isinstance(value, str):
        if len(value) > 2_048 or value.startswith(("/", "~")) or "\\" in value:
            raise ContractError("capsule text resembles a path or exceeds its envelope")
        return
    raise ContractError("capsule contains an unsupported value type")


def _source_receipts(value: Any, *, valid: bool) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ContractError("source receipts must be an object")
    expected = SOURCE_RECEIPT_KEYS if valid else INVALID_SOURCE_RECEIPT_KEYS
    require_exact_fields(value, expected, label="source receipts")
    return {
        key: require_sha256(value[key], label=f"source receipt {key}") for key in sorted(expected)
    }


def _expected_observed(value: Any, *, expected: int, label: str) -> list[int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(not isinstance(item, int) or isinstance(item, bool) for item in value)
        or value != [expected, expected]
    ):
        raise ContractError(f"{label} does not close its fixed denominator")
    return [expected, expected]


def _validated_execution(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("execution aggregate is malformed")
    require_exact_fields(value, EXECUTION_FIELDS, label="execution aggregate")
    result = {
        "formal_roots_expected_observed": _expected_observed(
            value["formal_roots_expected_observed"], expected=64, label="formal roots"
        ),
        "blocks_expected_observed": _expected_observed(
            value["blocks_expected_observed"], expected=384, label="blocks"
        ),
        "trajectory_rows_expected_observed": _expected_observed(
            value["trajectory_rows_expected_observed"], expected=1536, label="trajectories"
        ),
        "level_rows_expected_observed": _expected_observed(
            value["level_rows_expected_observed"], expected=4608, label="levels"
        ),
        "exact_headroom_rows_expected_observed": _expected_observed(
            value["exact_headroom_rows_expected_observed"], expected=64, label="exact challenge"
        ),
    }
    completed = value.get("completed_episode_rows")
    incomplete = value.get("incomplete_episode_rows_retained")
    if (
        not isinstance(completed, int)
        or isinstance(completed, bool)
        or not isinstance(incomplete, int)
        or isinstance(incomplete, bool)
        or completed < 0
        or incomplete < 0
        or completed + incomplete != 1536
        or value.get("independent_n") != 64
        or value.get("mapping_twins_and_lineages_count_as_independent_n") is not False
        or value.get("optimizer_updates_zero") is not True
    ):
        raise ContractError("execution aggregate is internally inconsistent")
    return {
        **result,
        "completed_episode_rows": completed,
        "incomplete_episode_rows_retained": incomplete,
        "independent_n": 64,
        "mapping_twins_and_lineages_count_as_independent_n": False,
        "optimizer_updates_zero": True,
    }


def _validated_bootstrap(value: Any, *, expected_seed: int) -> dict[str, Any]:
    fields = {
        "method",
        "independent_roots_n",
        "prior_strata",
        "estimate",
        "ci95",
        "bootstrap_draws",
        "bootstrap_seed",
    }
    if not isinstance(value, Mapping):
        raise ContractError("bootstrap aggregate is malformed")
    require_exact_fields(value, fields, label="bootstrap aggregate")
    if (
        value.get("method") != "prior_stratum_stratified_root_first_paired_percentile"
        or value.get("independent_roots_n") != 64
        or value.get("prior_strata") != {"skew": 32, "uniform": 32}
        or value.get("bootstrap_draws") != 10_000
        or value.get("bootstrap_seed") != expected_seed
    ):
        raise ContractError("bootstrap contract changed")
    estimate = finite_number(value.get("estimate"), label="bootstrap estimate")
    ci = value.get("ci95")
    if not isinstance(ci, list) or len(ci) != 2:
        raise ContractError("bootstrap CI is malformed")
    lower = finite_number(ci[0], label="bootstrap CI lower")
    upper = finite_number(ci[1], label="bootstrap CI upper")
    if lower > upper:
        raise ContractError("bootstrap CI bounds are reversed")
    return {
        "method": value["method"],
        "independent_roots_n": 64,
        "prior_strata": {"skew": 32, "uniform": 32},
        "estimate": estimate,
        "ci95": [lower, upper],
    }


def _nonnegative_int(value: Any, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ContractError(f"{label} must be a non-negative integer")
    return value


def _validated_reader(value: Any) -> dict[str, Any]:
    fields = {
        "reader_calls",
        "reader_outcome_counts",
        "accepted_updates",
        "grounded_correct_updates",
        "jepa_decisions",
        "jepa_invalid_outputs",
        "fallback_decisions",
        "action_cap_levels",
        "conditioned_vs_blind_action_changes",
    }
    if not isinstance(value, Mapping):
        raise ContractError("Reader/fallback aggregate is malformed")
    require_exact_fields(value, fields, label="Reader/fallback aggregate")
    counts = value.get("reader_outcome_counts")
    if not isinstance(counts, Mapping):
        raise ContractError("Reader outcome aggregate is malformed")
    require_exact_fields(counts, CALL_OUTCOMES, label="Reader outcomes")
    safe_counts = {
        key: _nonnegative_int(counts[key], label=f"Reader outcome {key}")
        for key in sorted(CALL_OUTCOMES)
    }
    result = {
        key: _nonnegative_int(value[key], label=key) for key in fields - {"reader_outcome_counts"}
    }
    if (
        sum(safe_counts.values()) != result["reader_calls"]
        or result["grounded_correct_updates"] > result["accepted_updates"]
        or result["jepa_invalid_outputs"] > result["jepa_decisions"]
        or result["reader_calls"] > 1_152
        or result["accepted_updates"] > safe_counts["accepted_known"]
        or result["action_cap_levels"] > 4_608
        or result["conditioned_vs_blind_action_changes"] > result["jepa_decisions"]
    ):
        raise ContractError("Reader/fallback aggregate does not close")
    return {**result, "reader_outcome_counts": safe_counts}


def _validated_mechanism(value: Any) -> tuple[dict[str, Any], dict[str, float]]:
    fields = {
        "online_accepted_updates",
        "all_accepted_updates",
        "grounded_correct_updates",
        "wrong_skew_online_rows",
        "recovered_wrong_skew_online_rows",
        "first_post_update_action_diverged_from_blocked_rows",
        "post_update_conditioned_vs_blind_action_changes_by_lineage",
        "online_update_complete",
        "jepa_action_coupling_complete",
    }
    if not isinstance(value, Mapping):
        raise ContractError("mechanism aggregate is malformed")
    require_exact_fields(value, fields, label="mechanism aggregate")
    lineages = tuple(lineage.lineage_id for lineage in registered_primary_lineages())
    coupling = value.get("post_update_conditioned_vs_blind_action_changes_by_lineage")
    if not isinstance(coupling, Mapping) or set(coupling) != set(lineages):
        raise ContractError("mechanism lineage roster changed")
    coupling_counts = {
        lineage: _nonnegative_int(coupling[lineage], label="lineage action influence")
        for lineage in lineages
    }
    counts = {
        key: _nonnegative_int(value[key], label=key)
        for key in fields
        - {
            "post_update_conditioned_vs_blind_action_changes_by_lineage",
            "online_update_complete",
            "jepa_action_coupling_complete",
        }
    }
    if (
        counts["online_accepted_updates"] > 384
        or counts["all_accepted_updates"] > 768
        or counts["wrong_skew_online_rows"] != 96
        or counts["recovered_wrong_skew_online_rows"] > 96
        or counts["first_post_update_action_diverged_from_blocked_rows"] > 384
    ):
        raise ContractError("mechanism counts exceed their registered denominators")
    update_complete = (
        counts["online_accepted_updates"] > 0
        and counts["all_accepted_updates"] == counts["grounded_correct_updates"]
        and counts["wrong_skew_online_rows"] > 0
        and counts["wrong_skew_online_rows"] == counts["recovered_wrong_skew_online_rows"]
    )
    coupling_complete = all(count > 0 for count in coupling_counts.values())
    if (
        value.get("online_update_complete") is not update_complete
        or value.get("jepa_action_coupling_complete") is not coupling_complete
    ):
        raise ContractError("mechanism completion booleans do not recompute")
    safe = {
        **counts,
        "post_update_conditioned_vs_blind_influenced_lineages": sum(
            count > 0 for count in coupling_counts.values()
        ),
        "online_update_complete": update_complete,
        "jepa_action_coupling_complete": coupling_complete,
    }
    return safe, {lineage: float(count) for lineage, count in coupling_counts.items()}


def _validated_valid_score(value: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "scientific_binding_id",
        "root_manifest_sha256",
        "formal_schedule_sha256",
        "result_state",
        "execution",
        "primary",
        "model_free_exact_challenge_headroom",
        "model_free_exact_challenge_scope",
        "diagnostic_contrasts",
        "primary_by_prior_stratum",
        "arm_root_mean_cost",
        "per_lineage_primary_direction",
        "lineage_primary_summary",
        "mechanism",
        "reader_and_fallback",
        "online_blocked_receipt_sharing",
        "incident_counts",
        "validity_checks",
        "qualification_checks",
        "raw_artifacts_remain_server_internal",
        "claim_boundary",
    }
    require_exact_fields(value, fields, label="formal score")
    config = load_config()
    if (
        value.get("schema") != "switchdoor-stage6-formal-score-v1"
        or value.get("protocol_id") != config["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("result_state") not in RESULT_STATES[1:]
        or value.get("raw_artifacts_remain_server_internal") is not True
        or value.get("claim_boundary") != config["claim_boundary"]
    ):
        raise ContractError("formal score identity or claim boundary changed")
    identity = {
        "scientific_binding_id": require_sha256(
            value.get("scientific_binding_id"), label="scientific binding"
        ),
        "root_manifest_sha256": require_sha256(
            value.get("root_manifest_sha256"), label="root manifest"
        ),
        "formal_schedule_sha256": require_sha256(
            value.get("formal_schedule_sha256"), label="formal schedule"
        ),
    }
    if (
        identity["root_manifest_sha256"] != population_semantic_sha256()
        or identity["formal_schedule_sha256"] != schedule_manifest()["schedule_sha256"]
    ):
        raise ContractError("formal score population or schedule identity changed")
    execution = _validated_execution(value.get("execution"))
    seed = int(config["statistics"]["bootstrap_seed"])
    primary = _validated_bootstrap(value.get("primary"), expected_seed=seed)
    exact = _validated_bootstrap(
        value.get("model_free_exact_challenge_headroom"),
        expected_seed=int(config["statistics"]["exact_bootstrap_seed"]),
    )
    exact_scope = value.get("model_free_exact_challenge_scope")
    if exact_scope != {
        "formal_arm": False,
        "model_result": False,
        "used_for_root_selection": False,
    }:
        raise ContractError("model-free exact challenge crossed its claim boundary")
    diagnostics = value.get("diagnostic_contrasts")
    if not isinstance(diagnostics, Mapping):
        raise ContractError("diagnostic contrasts are malformed")
    require_exact_fields(
        diagnostics,
        {"reactive_minus_online", "online_minus_oracle", "promotion_eligible"},
        label="diagnostic contrasts",
    )
    if diagnostics.get("promotion_eligible") is not False:
        raise ContractError("diagnostic arms cannot enter promotion")
    safe_diagnostics = {
        "reactive_minus_online": finite_number(
            diagnostics.get("reactive_minus_online"), label="reactive diagnostic"
        ),
        "online_minus_oracle": finite_number(
            diagnostics.get("online_minus_oracle"), label="oracle diagnostic"
        ),
        "promotion_eligible": False,
    }
    strata = value.get("primary_by_prior_stratum")
    if not isinstance(strata, Mapping) or set(strata) != {"uniform", "skew"}:
        raise ContractError("registered prior-stratum diagnostics changed")
    safe_strata: dict[str, dict[str, Any]] = {}
    for stratum in ("uniform", "skew"):
        row = strata[stratum]
        if not isinstance(row, Mapping):
            raise ContractError("prior-stratum diagnostic is malformed")
        require_exact_fields(
            row,
            {"independent_roots_n", "estimate", "promotion_eligible"},
            label="prior-stratum diagnostic",
        )
        if row.get("independent_roots_n") != 32 or row.get("promotion_eligible") is not False:
            raise ContractError("prior-stratum diagnostic contract changed")
        safe_strata[stratum] = {
            "independent_roots_n": 32,
            "estimate": finite_number(row.get("estimate"), label="stratum estimate"),
            "promotion_eligible": False,
        }
    arm_means = value.get("arm_root_mean_cost")
    if not isinstance(arm_means, Mapping):
        raise ContractError("arm root means are malformed")
    require_exact_fields(arm_means, set(ARMS), label="arm root means")
    safe_arm_means = {arm: finite_number(arm_means[arm], label=f"{arm} root mean") for arm in ARMS}
    if any(mean < 0 for mean in safe_arm_means.values()):
        raise ContractError("arm root mean cost cannot be negative")
    lineage_directions = value.get("per_lineage_primary_direction")
    expected_lineages = tuple(lineage.lineage_id for lineage in registered_primary_lineages())
    if not isinstance(lineage_directions, Mapping) or set(lineage_directions) != set(
        expected_lineages
    ):
        raise ContractError("lineage direction roster changed")
    safe_lineage = {
        lineage: finite_number(lineage_directions[lineage], label="lineage direction")
        for lineage in expected_lineages
    }
    ordered_lineage = sorted(safe_lineage.values())
    expected_summary = {
        "registered_lineages": 3,
        "positive_direction_count": sum(value > 0 for value in ordered_lineage),
        "minimum": ordered_lineage[0],
        "median": ordered_lineage[1],
        "maximum": ordered_lineage[2],
    }
    if value.get("lineage_primary_summary") != expected_summary:
        raise ContractError("lineage summary does not recompute")
    mechanism, coupling = _validated_mechanism(value.get("mechanism"))
    reader = _validated_reader(value.get("reader_and_fallback"))
    if (
        mechanism["all_accepted_updates"] != reader["accepted_updates"]
        or mechanism["grounded_correct_updates"] != reader["grounded_correct_updates"]
        or sum(coupling.values()) > reader["jepa_decisions"]
    ):
        raise ContractError("mechanism and Reader aggregates disagree")
    sharing = value.get("online_blocked_receipt_sharing")
    if not isinstance(sharing, Mapping):
        raise ContractError("online/blocked receipt-sharing aggregate is malformed")
    require_exact_fields(
        sharing,
        {
            "eligible_identical_prompt_receipts",
            "shared_first_output_receipts",
            "all_eligible_receipts_shared",
        },
        label="online/blocked receipt-sharing aggregate",
    )
    eligible = _nonnegative_int(
        sharing["eligible_identical_prompt_receipts"], label="eligible shared receipts"
    )
    actual = _nonnegative_int(
        sharing["shared_first_output_receipts"], label="actual shared receipts"
    )
    if actual != eligible or sharing.get("all_eligible_receipts_shared") is not True:
        raise ContractError("online/blocked shared first-receipt audit failed")
    safe_sharing = {
        "eligible_identical_prompt_receipts": eligible,
        "shared_first_output_receipts": actual,
        "all_eligible_receipts_shared": True,
    }
    incidents = value.get("incident_counts")
    if not isinstance(incidents, Mapping):
        raise ContractError("incident aggregate is malformed")
    require_exact_fields(incidents, INCIDENT_COUNT_KEYS, label="incident aggregate")
    safe_incidents = {
        key: _nonnegative_int(incidents[key], label=key) for key in sorted(INCIDENT_COUNT_KEYS)
    }
    if (
        safe_incidents["scientific_deviation_count"] != 0
        or safe_incidents["unresolved_infrastructure_incident_count"] != 0
        or safe_incidents["infrastructure_missing_key_count"] != 0
    ):
        raise ContractError("valid score contains an unresolved execution incident")
    validity = value.get("validity_checks")
    if not isinstance(validity, Mapping):
        raise ContractError("validity checks are malformed")
    require_exact_fields(validity, VALIDITY_FIELDS, label="validity checks")
    if any(validity[key] is not True for key in VALIDITY_FIELDS):
        raise ContractError("a required validity check failed")
    qualification = value.get("qualification_checks")
    if not isinstance(qualification, Mapping):
        raise ContractError("qualification checks are malformed")
    require_exact_fields(qualification, QUALIFICATION_FIELDS, label="qualification checks")
    expected_qualification = {
        "fixed_denominator_complete": True,
        "model_free_exact_challenge_headroom_ci_lower_gt_zero": exact["ci95"][0] > 0,
        "primary_ci_lower_gt_zero": primary["ci95"][0] > 0,
        "all_three_lineage_primary_directions_positive": all(item > 0 for item in ordered_lineage),
        "all_accepted_updates_grounded_in_real_events_and_correct": mechanism[
            "all_accepted_updates"
        ]
        == mechanism["grounded_correct_updates"],
        "all_wrong_skew_online_rows_recover_after_first_accepted_decisive_event": mechanism[
            "wrong_skew_online_rows"
        ]
        > 0
        and mechanism["wrong_skew_online_rows"] == mechanism["recovered_wrong_skew_online_rows"],
        "each_lineage_has_post_update_conditioned_vs_blind_action_influence": mechanism[
            "jepa_action_coupling_complete"
        ],
        "qualified": value.get("result_state") == "QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION",
    }
    if dict(qualification) != expected_qualification:
        raise ContractError("qualification checks do not recompute")
    expected_state = determine_result_state(
        exact_headroom=exact,
        primary=primary,
        online_update_mechanism_complete=mechanism["online_update_complete"],
        jepa_action_coupling_complete=mechanism["jepa_action_coupling_complete"],
        lineage_directions=safe_lineage,
    )
    if value.get("result_state") != expected_state:
        raise ContractError("formal result state violates its registered precedence")
    return {
        "identity": identity,
        "execution": execution,
        "primary": primary,
        "model_free_exact_challenge_headroom": exact,
        "model_free_exact_challenge_scope": dict(exact_scope),
        "diagnostic_contrasts": safe_diagnostics,
        "primary_by_prior_stratum": safe_strata,
        "arm_root_mean_cost": safe_arm_means,
        "lineage_primary_summary": expected_summary,
        "mechanism": mechanism,
        "reader_and_fallback": reader,
        "online_blocked_receipt_sharing": safe_sharing,
        "incident_counts": safe_incidents,
        "validity_checks": {key: True for key in sorted(VALIDITY_FIELDS)},
        "qualification_checks": expected_qualification,
    }


def _validated_invalid_score(value: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "result_state",
        "invalid_reason",
        "raw_artifacts_remain_server_internal",
        "claim_boundary",
    }
    if "incident_counts" in value:
        fields.add("incident_counts")
    require_exact_fields(value, fields, label="invalid score")
    if (
        value.get("schema") != "switchdoor-stage6-formal-score-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("result_state") != "INVALID_EXECUTION_CONTRACT"
        or value.get("invalid_reason") not in INVALID_REASON_CODES
        or value.get("raw_artifacts_remain_server_internal") is not True
        or value.get("claim_boundary") != load_config()["claim_boundary"]
    ):
        raise ContractError("invalid score identity changed")
    result: dict[str, Any] = {"invalid_reason": value["invalid_reason"]}
    if "incident_counts" in value:
        incidents = value["incident_counts"]
        if not isinstance(incidents, Mapping):
            raise ContractError("invalid incident counts are malformed")
        require_exact_fields(incidents, INCIDENT_COUNT_KEYS, label="invalid incident counts")
        result["incident_counts"] = {
            key: _nonnegative_int(incidents[key], label=key) for key in sorted(INCIDENT_COUNT_KEYS)
        }
    return result


def build_capsule(
    score: Mapping[str, Any], *, source_receipts: Mapping[str, str]
) -> Mapping[str, Any]:
    """Validate and project one score into the only returnable aggregate schema."""

    if not isinstance(score, Mapping) or score.get("result_state") not in RESULT_STATES:
        raise ContractError("capsule requires one registered Stage 6 score")
    valid = score.get("result_state") != "INVALID_EXECUTION_CONTRACT"
    receipts = _source_receipts(source_receipts, valid=valid)
    validated = _validated_valid_score(score) if valid else _validated_invalid_score(score)
    capsule: dict[str, Any] = {
        "schema": "switchdoor-stage6-result-capsule-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "result_state": score["result_state"],
        "evidence_scope": {
            "raw_artifacts_retained_on_server": True,
            "server_internal_registered_replay": valid,
            "independent_receiver_replay": False,
        },
        "source_receipts": receipts,
        "source_score_sha256": canonical_sha256(score),
        "claim_boundary": load_config()["claim_boundary"],
        "raw_artifacts_remain_server_internal": True,
    }
    if valid:
        capsule.update(validated)
    else:
        capsule["invalid"] = validated
        capsule["formal_metrics"] = None
    _scan(capsule)
    if len(canonical_json_bytes(capsule)) > MAX_CAPSULE_BYTES:
        raise ContractError("result capsule exceeds the restricted return-channel budget")
    return _ValidatedCapsule(capsule)


def write_capsule(path: str | Path, capsule: Mapping[str, Any]) -> None:
    if not isinstance(capsule, _ValidatedCapsule):
        raise ContractError("capsule writer accepts only validated builder output")
    capsule.assert_intact()
    _scan(capsule)
    if len(canonical_json_bytes(capsule)) > MAX_CAPSULE_BYTES:
        raise ContractError("result capsule exceeds the restricted return-channel budget")
    write_json_new(path, capsule)


__all__ = [
    "INVALID_SOURCE_RECEIPT_KEYS",
    "MAX_CAPSULE_BYTES",
    "SOURCE_RECEIPT_KEYS",
    "build_capsule",
    "write_capsule",
]
