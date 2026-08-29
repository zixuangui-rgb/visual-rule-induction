"""Small result capsule suitable for the server's restricted return channel."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import ARMS, RESULT_STATES, load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    require_exact_fields,
    require_sha256,
    write_new_json,
)
from .scoring import CALL_OUTCOMES, INVALID_REASON_CODES

FORBIDDEN_KEYS = {
    "root_id",
    "canonical_rows",
    "pre_events",
    "post_events",
    "raw_output",
    "prompt",
    "server_internal_path",
    "checkpoint_path",
    "rgb",
    "latent",
}
MAX_CAPSULE_BYTES = 65_536
SOURCE_RECEIPT_KEYS = {
    "stage5_source",
    "runtime_config",
    "protocol_c_freeze",
    "protocol_c_score",
    "protocol_c_confirmation_receipt",
    "qwen_base_model_identity",
    "reader_prompt",
    "reader_adapter_set",
    "stage4b_confirmation_freeze",
    "stage4b_confirmation_capsule",
    "stage4b_selection_lock",
    "stage4b_vjepa_identity",
    "stage4b_checkpoint_binding_set",
    "stage4_stage4b_implementation",
    "execution_audit",
    "bridge_acquisitions",
    "bridge_reader_execution",
    "bridge_decisions",
    "bridge_decision_execution",
    "bridge_decision_replay",
    "bridge_census",
    "formal_acquisitions",
    "formal_reader_execution",
    "formal_decisions",
    "formal_decision_execution",
    "formal_decision_replay",
}
MODEL_OUTPUT_STATUSES = {"ok", "invalid_model_output"}
INCIDENT_COUNT_KEYS = (
    "scientific_deviation_count",
    "resolved_infrastructure_incident_count",
    "unresolved_infrastructure_incident_count",
    "infrastructure_missing_key_count",
)
VALIDITY_CHECK_KEYS = (
    "registered_fresh_root_population_replayed",
    "shared_acquisition_and_four_arm_roster_replayed",
    "reader_and_model_input_firewalls_replayed",
    "checkpoint_stack_binding_replayed",
    "unique_registered_keys_replayed",
    "action_level_independent_jepa_replay",
    "optimizer_updates_zero",
)
RATIO_REASON_CODES = {
    "aggregate_exact_headroom_not_positive",
    "one_or_more_bootstrap_exact_headroom_denominators_not_positive",
}
READER_DIAGNOSTIC_FIELDS = {
    "scope",
    "unique_seed_query_signatures",
    "raw_registered_calls",
    "unanimous_signature_outcome_counts",
    "nonunanimous_repeated_signatures",
    "nonunanimous_signature_pattern_counts",
    "signature_call_multiplicity_counts",
    "sampling_interval",
}


class _ValidatedCapsule(dict[str, Any]):
    """Sealed builder output; direct mappings cannot cross the return boundary."""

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


def _count_mapping(
    value: Any,
    *,
    label: str,
    allowed_keys: set[str],
    total: int | None = None,
) -> dict[str, int]:
    """Validate an enum-keyed count map and return a fixed-key safe projection."""

    if not isinstance(value, Mapping) or set(value) - allowed_keys:
        raise ContractError(f"{label} has unregistered count keys")
    if any(
        not isinstance(count, int) or isinstance(count, bool) or count < 0
        for count in value.values()
    ):
        raise ContractError(f"{label} must be non-negative integer counts")
    result = {key: int(value.get(key, 0)) for key in sorted(allowed_keys)}
    if total is not None and sum(result.values()) != total:
        raise ContractError(f"{label} does not close its fixed denominator")
    return result


def _incident_counts(value: Any, *, label: str) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} is malformed")
    require_exact_fields(value, set(INCIDENT_COUNT_KEYS), label=label)
    if any(
        not isinstance(value[key], int) or isinstance(value[key], bool) or value[key] < 0
        for key in INCIDENT_COUNT_KEYS
    ):
        raise ContractError(f"{label} must be non-negative integer counts")
    return {key: int(value[key]) for key in INCIDENT_COUNT_KEYS}


def _source_receipts(value: Any, *, required: bool) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ContractError("source receipts must be an object")
    expected = SOURCE_RECEIPT_KEYS if required else set()
    require_exact_fields(value, expected, label="source receipts")
    return {
        key: require_sha256(value[key], label=f"source receipt {key}") for key in sorted(expected)
    }


def _validated_bridge_census(value: Mapping[str, Any]) -> dict[str, Any]:
    """Accept only the scorer's finite aggregate schema, never arbitrary bridge data."""

    require_exact_fields(
        value,
        {
            "schema",
            "protocol_id",
            "scientific_config_sha256",
            "status",
            "interface_census_only",
            "included_in_primary",
            "promotion_eligible",
            "sampling_interval",
            "execution",
            "reader",
            "routing",
            "decision",
            "raw_artifacts_remain_server_internal",
        },
        label="bridge census",
    )
    if (
        value.get("schema") != "switchdoor-stage5-bridge-census-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("status") != "BRIDGE_INTERFACE_CENSUS_COMPLETE"
        or value.get("interface_census_only") is not True
        or value.get("included_in_primary") is not False
        or value.get("promotion_eligible") is not False
        or value.get("sampling_interval") is not None
        or value.get("raw_artifacts_remain_server_internal") is not True
    ):
        raise ContractError("bridge census identity or claim boundary changed")
    execution = value.get("execution")
    reader = value.get("reader")
    routing = value.get("routing")
    decision = value.get("decision")
    if not all(isinstance(item, Mapping) for item in (execution, reader, routing, decision)):
        raise ContractError("bridge census aggregate sections are malformed")
    assert isinstance(execution, Mapping)
    assert isinstance(reader, Mapping)
    assert isinstance(routing, Mapping)
    assert isinstance(decision, Mapping)
    require_exact_fields(
        execution,
        {
            "cells_expected_observed",
            "reader_calls_expected_observed",
            "decision_rows_expected_observed",
            "independent_jepa_replay_rows",
            "scientific_decision_replay_match",
            "bitwise_exact_replay_rows",
            "predicted_successor_hash_matches_comparable",
            "max_abs_action_score_delta",
            "unique_registered_keys",
            "bound_stack_count",
            "all_six_stack_binding_set_sha256",
        },
        label="bridge execution",
    )
    if (
        execution.get("cells_expected_observed") != [6, 6]
        or execution.get("reader_calls_expected_observed") != [6, 6]
        or execution.get("decision_rows_expected_observed") != [24, 24]
        or execution.get("independent_jepa_replay_rows") != 24
        or execution.get("scientific_decision_replay_match") is not True
        or not isinstance(execution.get("bitwise_exact_replay_rows"), int)
        or isinstance(execution.get("bitwise_exact_replay_rows"), bool)
        or not 0 <= int(execution["bitwise_exact_replay_rows"]) <= 24
        or execution.get("unique_registered_keys") is not True
        or execution.get("bound_stack_count") != 3
    ):
        raise ContractError("bridge census fixed denominator changed")
    hash_counts = execution.get("predicted_successor_hash_matches_comparable")
    score_delta = execution.get("max_abs_action_score_delta")
    if (
        not isinstance(hash_counts, list)
        or len(hash_counts) != 2
        or any(not isinstance(item, int) or isinstance(item, bool) for item in hash_counts)
        or not 0 <= hash_counts[0] <= hash_counts[1] <= 120
        or (
            score_delta is not None
            and _finite_number(score_delta, label="bridge replay score delta") < 0
        )
    ):
        raise ContractError("bridge replay diagnostics are malformed")
    require_sha256(
        execution.get("all_six_stack_binding_set_sha256"),
        label="bridge checkpoint-binding set",
    )
    require_exact_fields(
        reader,
        {
            "outcome_counts",
            "verified_known_cells",
            "unknown_or_failed_cells",
            "verified_mapping_correct_cells",
            "qwen_blocked_shared_receipt_cells",
        },
        label="bridge reader aggregate",
    )
    outcomes = _count_mapping(
        reader.get("outcome_counts"),
        label="bridge Reader outcomes",
        allowed_keys=set(CALL_OUTCOMES),
        total=6,
    )
    reader_count_fields = (
        "verified_known_cells",
        "unknown_or_failed_cells",
        "verified_mapping_correct_cells",
        "qwen_blocked_shared_receipt_cells",
    )
    if (
        not all(
            isinstance(reader.get(key), int)
            and not isinstance(reader.get(key), bool)
            and 0 <= int(reader[key]) <= 6
            for key in reader_count_fields
        )
        or int(reader["verified_known_cells"]) + int(reader["unknown_or_failed_cells"]) != 6
        or reader.get("verified_mapping_correct_cells") != reader.get("verified_known_cells")
        or reader.get("qwen_blocked_shared_receipt_cells") != 6
    ):
        raise ContractError("bridge Reader aggregate is inconsistent")
    require_exact_fields(
        routing,
        {
            "verified_to_conditioned_cells",
            "unknown_to_paired_blind_cells",
            "blocked_to_paired_blind_cells",
            "route_contract_passed",
        },
        label="bridge routing aggregate",
    )
    if (
        not all(
            isinstance(routing.get(key), int) and not isinstance(routing.get(key), bool)
            for key in (
                "verified_to_conditioned_cells",
                "unknown_to_paired_blind_cells",
                "blocked_to_paired_blind_cells",
            )
        )
        or routing.get("verified_to_conditioned_cells") != reader.get("verified_known_cells")
        or routing.get("unknown_to_paired_blind_cells") != reader.get("unknown_or_failed_cells")
        or routing.get("blocked_to_paired_blind_cells") != 6
        or routing.get("route_contract_passed") is not True
    ):
        raise ContractError("bridge routing aggregate is inconsistent")
    require_exact_fields(
        decision,
        {"oracle_exact_identity_cells", "five_action_schema_rows", "model_output_status_counts"},
        label="bridge decision aggregate",
    )
    statuses = _count_mapping(
        decision.get("model_output_status_counts"),
        label="bridge model-output statuses",
        allowed_keys=MODEL_OUTPUT_STATUSES,
        total=24,
    )
    if (
        decision.get("oracle_exact_identity_cells") != 6
        or decision.get("five_action_schema_rows") != 24
    ):
        raise ContractError("bridge decision aggregate is inconsistent")
    return {
        "schema": "switchdoor-stage5-bridge-census-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "status": "BRIDGE_INTERFACE_CENSUS_COMPLETE",
        "interface_census_only": True,
        "included_in_primary": False,
        "promotion_eligible": False,
        "sampling_interval": None,
        "execution": {
            "cells_expected_observed": [6, 6],
            "reader_calls_expected_observed": [6, 6],
            "decision_rows_expected_observed": [24, 24],
            "independent_jepa_replay_rows": 24,
            "scientific_decision_replay_match": True,
            "bitwise_exact_replay_rows": int(execution["bitwise_exact_replay_rows"]),
            "predicted_successor_hash_matches_comparable": [
                int(hash_counts[0]),
                int(hash_counts[1]),
            ],
            "max_abs_action_score_delta": (
                None
                if score_delta is None
                else _finite_number(score_delta, label="bridge replay score delta")
            ),
            "unique_registered_keys": True,
            "bound_stack_count": 3,
            "all_six_stack_binding_set_sha256": require_sha256(
                execution["all_six_stack_binding_set_sha256"],
                label="bridge checkpoint-binding set",
            ),
        },
        "reader": {
            "outcome_counts": outcomes,
            **{key: int(reader[key]) for key in reader_count_fields},
        },
        "routing": {
            "verified_to_conditioned_cells": int(routing["verified_to_conditioned_cells"]),
            "unknown_to_paired_blind_cells": int(routing["unknown_to_paired_blind_cells"]),
            "blocked_to_paired_blind_cells": 6,
            "route_contract_passed": True,
        },
        "decision": {
            "oracle_exact_identity_cells": 6,
            "five_action_schema_rows": 24,
            "model_output_status_counts": statuses,
        },
        "raw_artifacts_remain_server_internal": True,
    }


def _finite_number(value: Any, *, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ContractError(f"{label} must be finite")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ContractError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite")
    return result


def _validated_interval(value: Any, *, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ContractError(f"{label} must be a two-sided interval")
    result = [_finite_number(item, label=label) for item in value]
    if result[0] > result[1]:
        raise ContractError(f"{label} endpoints are reversed")
    return result


def _validated_bootstrap(value: Any, *, label: str, expected_seed: int) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} is malformed")
    require_exact_fields(
        value,
        {
            "independent_roots_n",
            "history_template_strata",
            "estimate",
            "ci95",
            "bootstrap_draws",
            "bootstrap_seed",
        },
        label=label,
    )
    if (
        value.get("independent_roots_n") != 64
        or value.get("history_template_strata") != 16
        or value.get("bootstrap_draws") != 10000
        or not isinstance(value.get("bootstrap_seed"), int)
        or isinstance(value.get("bootstrap_seed"), bool)
        or value.get("bootstrap_seed") != expected_seed
    ):
        raise ContractError(f"{label} root-first bootstrap contract changed")
    return {
        "independent_roots_n": 64,
        "history_template_strata": 16,
        "estimate": _finite_number(value.get("estimate"), label=f"{label} estimate"),
        "ci95": _validated_interval(value.get("ci95"), label=f"{label} CI"),
    }


def _validated_ratio(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("Reader recovery fraction is malformed")
    required = {
        "definition",
        "independent_roots_n",
        "history_template_strata",
        "bootstrap_draws",
        "bootstrap_seed",
        "estimate",
        "ci95",
        "positive_denominator_draws",
        "nonpositive_denominator_draws",
    }
    if "reason" in value:
        required.add("reason")
    require_exact_fields(value, required, label="Reader recovery fraction")
    positive = value.get("positive_denominator_draws")
    nonpositive = value.get("nonpositive_denominator_draws")
    expected_seed = int(load_config()["analysis"]["bootstrap"]["seed"]) + 2
    if (
        value.get("definition") != "ratio_of_paired_aggregate_root_contrasts"
        or value.get("independent_roots_n") != 64
        or value.get("history_template_strata") != 16
        or value.get("bootstrap_draws") != 10000
        or not isinstance(value.get("bootstrap_seed"), int)
        or isinstance(value.get("bootstrap_seed"), bool)
        or value.get("bootstrap_seed") != expected_seed
        or not isinstance(positive, int)
        or isinstance(positive, bool)
        or not isinstance(nonpositive, int)
        or isinstance(nonpositive, bool)
        or positive < 0
        or nonpositive < 0
        or positive + nonpositive != 10000
    ):
        raise ContractError("Reader recovery fraction contract changed")
    estimate = value.get("estimate")
    interval = value.get("ci95")
    reason = value.get("reason")
    if reason is not None and reason not in RATIO_REASON_CODES:
        raise ContractError("Reader recovery fraction uses an unregistered reason code")
    if estimate is None:
        if (
            interval is not None
            or reason != "aggregate_exact_headroom_not_positive"
            or positive != 0
            or nonpositive != 10000
        ):
            raise ContractError("undefined Reader recovery fraction lacks its reason")
        projected_estimate = None
        projected_interval = None
    else:
        projected_estimate = _finite_number(estimate, label="Reader recovery estimate")
        if nonpositive:
            if (
                interval is not None
                or reason != "one_or_more_bootstrap_exact_headroom_denominators_not_positive"
            ):
                raise ContractError("partially undefined Reader recovery CI lacks its reason")
            projected_interval = None
        else:
            if reason is not None or interval is None:
                raise ContractError("defined Reader recovery fraction has a spurious reason")
            projected_interval = _validated_interval(interval, label="Reader recovery CI")
    result = {
        "definition": value["definition"],
        "independent_roots_n": 64,
        "history_template_strata": 16,
        "estimate": projected_estimate,
        "ci95": projected_interval,
        "positive_denominator_draws": positive,
        "nonpositive_denominator_draws": nonpositive,
    }
    if reason is not None:
        result["reason"] = reason
    return result


def _diagnostic_pattern_counts(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ContractError("Reader diagnostic outcome patterns are malformed")
    result: dict[str, int] = {}
    for pattern, occurrences in value.items():
        if (
            not isinstance(pattern, str)
            or not isinstance(occurrences, int)
            or isinstance(occurrences, bool)
            or occurrences <= 0
        ):
            raise ContractError("Reader diagnostic outcome patterns are malformed")
        parsed: list[tuple[str, int]] = []
        for component in pattern.split("|"):
            outcome, separator, raw_count = component.rpartition(":")
            if (
                separator != ":"
                or outcome not in CALL_OUTCOMES
                or not raw_count.isascii()
                or not raw_count.isdecimal()
                or str(int(raw_count)) != raw_count
                or not 1 <= int(raw_count) <= 8
            ):
                raise ContractError("Reader diagnostic pattern uses an unregistered outcome")
            parsed.append((outcome, int(raw_count)))
        if len(parsed) < 2 or len({outcome for outcome, _count in parsed}) != len(parsed):
            raise ContractError("Reader diagnostic non-unanimous pattern is inconsistent")
        if sum(count for _outcome, count in parsed) not in {4, 8}:
            raise ContractError("Reader diagnostic pattern has an unregistered multiplicity")
        canonical = "|".join(
            f"{outcome}:{count}" for outcome, count in sorted(parsed, key=lambda item: item[0])
        )
        if canonical != pattern:
            raise ContractError("Reader diagnostic pattern is not canonical")
        result[canonical] = int(occurrences)
    return dict(sorted(result.items()))


def _diagnostic_multiplicity_counts(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ContractError("Reader diagnostic multiplicities are malformed")
    result: dict[str, int] = {}
    for raw_multiplicity, signatures in value.items():
        if (
            not isinstance(raw_multiplicity, str)
            or not raw_multiplicity.isascii()
            or not raw_multiplicity.isdecimal()
            or str(int(raw_multiplicity)) != raw_multiplicity
            or raw_multiplicity not in {"4", "8"}
            or not isinstance(signatures, int)
            or isinstance(signatures, bool)
            or signatures <= 0
        ):
            raise ContractError("Reader diagnostic multiplicities are malformed")
        result[raw_multiplicity] = int(signatures)
    return {key: result[key] for key in sorted(result, key=int)}


def _validated_reader_diagnostics(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("formal Reader diagnostics are malformed")
    require_exact_fields(value, READER_DIAGNOSTIC_FIELDS, label="formal Reader diagnostics")
    unique = value.get("unique_seed_query_signatures")
    raw_calls = value.get("raw_registered_calls")
    nonunanimous = value.get("nonunanimous_repeated_signatures")
    if (
        value.get("scope") != "finite_registered_semantic_signature_census_no_sampling_interval"
        or unique != 144
        or raw_calls != 768
        or not isinstance(nonunanimous, int)
        or isinstance(nonunanimous, bool)
        or not 0 <= nonunanimous <= 144
        or value.get("sampling_interval") is not None
    ):
        raise ContractError("formal Reader diagnostics changed their finite census contract")
    unanimous = _count_mapping(
        value.get("unanimous_signature_outcome_counts"),
        label="Reader unanimous outcome counts",
        allowed_keys=set(CALL_OUTCOMES),
        total=144 - nonunanimous,
    )
    patterns = _diagnostic_pattern_counts(value.get("nonunanimous_signature_pattern_counts"))
    multiplicities = _diagnostic_multiplicity_counts(
        value.get("signature_call_multiplicity_counts")
    )
    if (
        sum(patterns.values()) != nonunanimous
        or sum(multiplicities.values()) != 144
        or sum(int(key) * count for key, count in multiplicities.items()) != 768
    ):
        raise ContractError("formal Reader diagnostic counts do not close their census")
    pattern_multiplicities: dict[str, int] = {"4": 0, "8": 0}
    for pattern, occurrences in patterns.items():
        multiplicity = sum(int(component.rpartition(":")[2]) for component in pattern.split("|"))
        pattern_multiplicities[str(multiplicity)] += occurrences
    if any(pattern_multiplicities[key] > multiplicities.get(key, 0) for key in ("4", "8")):
        raise ContractError("Reader diagnostic patterns exceed their multiplicity census")
    return {
        "scope": "finite_registered_semantic_signature_census_no_sampling_interval",
        "unique_seed_query_signatures": 144,
        "raw_registered_calls": 768,
        "unanimous_signature_outcome_counts": unanimous,
        "nonunanimous_repeated_signatures": int(nonunanimous),
        "nonunanimous_signature_pattern_counts": patterns,
        "signature_call_multiplicity_counts": multiplicities,
        "sampling_interval": None,
    }


def _validated_formal_score(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the finite formal result and project away server-restricted details."""

    common = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "result_state",
        "raw_artifacts_remain_server_internal",
        "claim_boundary",
    }
    if value.get("result_state") == "INVALID_EXECUTION_CONTRACT":
        invalid_fields = common | {"invalid_reason"}
        if "incident_counts" in value:
            invalid_fields.add("incident_counts")
        require_exact_fields(value, invalid_fields, label="invalid formal score")
        if value.get("invalid_reason") not in INVALID_REASON_CODES:
            raise ContractError("invalid formal score uses an unregistered reason code")
        result = {"invalid_reason": value["invalid_reason"]}
        if "incident_counts" in value:
            result["incident_counts"] = _incident_counts(
                value["incident_counts"], label="invalid formal incident counts"
            )
        return result
    required = common | {
        "execution",
        "primary",
        "exact_headroom",
        "reader_recovery_fraction",
        "per_stack_primary_direction",
        "stack_primary_summary",
        "arm_root_mean_cost",
        "penalized_rows",
        "oracle_exact_identity_blocks",
        "routing_counts",
        "validity_checks",
        "incident_counts",
        "qualification_checks",
        "reader_diagnostics",
        "qwen_verified_acquisitions",
        "qwen_verified_acquisition_fraction",
        "structural_headroom_roots",
        "bridge_interface_census_promotion_eligible",
    }
    require_exact_fields(value, required, label="formal score")
    execution = value.get("execution")
    if not isinstance(execution, Mapping):
        raise ContractError("formal execution aggregate is malformed")
    require_exact_fields(
        execution,
        {
            "formal_roots_expected_observed",
            "acquisition_rows_expected_observed",
            "reader_calls_expected_observed",
            "decision_rows_expected_observed",
            "independent_jepa_replay_rows",
            "scientific_decision_replay_match",
            "bitwise_exact_replay_rows",
            "predicted_successor_hash_matches_comparable",
            "max_abs_action_score_delta",
            "independent_n",
            "model_seeds_count_as_independent_n",
            "model_output_status_counts",
            "reader_outcome_counts",
            "all_six_stack_binding_set_sha256",
        },
        label="formal execution",
    )
    if (
        execution.get("formal_roots_expected_observed") != [64, 64]
        or execution.get("acquisition_rows_expected_observed") != [384, 384]
        or execution.get("reader_calls_expected_observed") != [768, 768]
        or execution.get("decision_rows_expected_observed") != [3072, 3072]
        or execution.get("independent_jepa_replay_rows") != 3072
        or execution.get("scientific_decision_replay_match") is not True
        or execution.get("independent_n") != 64
        or execution.get("model_seeds_count_as_independent_n") is not False
    ):
        raise ContractError("formal fixed denominator or replay contract changed")
    bitwise = execution.get("bitwise_exact_replay_rows")
    hash_counts = execution.get("predicted_successor_hash_matches_comparable")
    score_delta = execution.get("max_abs_action_score_delta")
    if (
        not isinstance(bitwise, int)
        or isinstance(bitwise, bool)
        or not 0 <= bitwise <= 3072
        or not isinstance(hash_counts, list)
        or len(hash_counts) != 2
        or any(not isinstance(item, int) or isinstance(item, bool) for item in hash_counts)
        or not 0 <= hash_counts[0] <= hash_counts[1] <= 15360
        or (
            score_delta is not None
            and _finite_number(score_delta, label="formal replay score delta") < 0
        )
    ):
        raise ContractError("formal replay diagnostics are malformed")
    model_counts = _count_mapping(
        execution.get("model_output_status_counts"),
        label="formal model statuses",
        allowed_keys=MODEL_OUTPUT_STATUSES,
        total=3072,
    )
    reader_counts = _count_mapping(
        execution.get("reader_outcome_counts"),
        label="formal Reader outcomes",
        allowed_keys={
            f"{point}:{outcome}" for point in ("pre", "post") for outcome in CALL_OUTCOMES
        },
        total=768,
    )
    binding_set_sha256 = require_sha256(
        execution.get("all_six_stack_binding_set_sha256"),
        label="formal checkpoint-binding set",
    )

    bootstrap_seed = int(load_config()["analysis"]["bootstrap"]["seed"])
    primary = _validated_bootstrap(
        value.get("primary"), label="primary", expected_seed=bootstrap_seed
    )
    exact = _validated_bootstrap(
        value.get("exact_headroom"),
        label="exact headroom",
        expected_seed=bootstrap_seed + 1,
    )
    recovery = _validated_ratio(value.get("reader_recovery_fraction"))
    stacks = value.get("per_stack_primary_direction")
    registered_stack_ids = {str(row["stack_id"]) for row in load_config()["jepa"]["stacks"]}
    if not isinstance(stacks, Mapping) or set(stacks) != registered_stack_ids:
        raise ContractError("formal score lacks the six registered stack directions")
    stack_values = sorted(_finite_number(item, label="stack direction") for item in stacks.values())
    expected_stack_summary = {
        "registered_stack_count": 6,
        "positive_direction_count": sum(item > 0 for item in stack_values),
        "minimum": stack_values[0],
        "median": (stack_values[2] + stack_values[3]) / 2,
        "maximum": stack_values[-1],
    }
    if value.get("stack_primary_summary") != expected_stack_summary:
        raise ContractError("formal stack summary differs from its six directions")
    arms = value.get("arm_root_mean_cost")
    if not isinstance(arms, Mapping) or set(arms) != set(ARMS):
        raise ContractError("formal score lacks four arm root means")
    arm_projection = {arm: _finite_number(arms[arm], label=f"arm mean {arm}") for arm in ARMS}
    penalized = value.get("penalized_rows")
    if (
        not isinstance(penalized, int)
        or isinstance(penalized, bool)
        or penalized != model_counts.get("invalid_model_output", 0)
        or value.get("oracle_exact_identity_blocks") != 768
    ):
        raise ContractError("formal penalty or oracle/exact aggregate is inconsistent")
    qwen_known = value.get("qwen_verified_acquisitions")
    qwen_fraction = value.get("qwen_verified_acquisition_fraction")
    if (
        not isinstance(qwen_known, int)
        or isinstance(qwen_known, bool)
        or not 0 <= qwen_known <= 384
        or _finite_number(qwen_fraction, label="Qwen verified fraction") != qwen_known / 384
    ):
        raise ContractError("Qwen verified acquisition aggregate is inconsistent")
    expected_routing = {
        "qwen_verified_to_conditioned_decision_rows": 2 * qwen_known,
        "qwen_unknown_or_failed_to_blind_decision_rows": 2 * (384 - qwen_known),
        "blocked_to_blind_decision_rows": 768,
        "exact_to_conditioned_decision_rows": 768,
    }
    if value.get("routing_counts") != expected_routing:
        raise ContractError("formal route counts are inconsistent")
    validity = value.get("validity_checks")
    incidents = _incident_counts(value.get("incident_counts"), label="formal incident counts")
    qualification = value.get("qualification_checks")
    if (
        not isinstance(validity, Mapping)
        or set(validity) != set(VALIDITY_CHECK_KEYS)
        or any(item is not True for item in validity.values())
        or incidents.get("scientific_deviation_count") != 0
        or incidents.get("unresolved_infrastructure_incident_count") != 0
        or incidents.get("infrastructure_missing_key_count") != 0
        or not isinstance(qualification, Mapping)
    ):
        raise ContractError("formal validity or incident aggregate is inconsistent")
    structural = value.get("structural_headroom_roots")
    if structural not in {0, 64}:
        raise ContractError("formal structural-headroom aggregate changed")
    expected_qualification = {
        "execution_contract_valid": True,
        "structural_headroom_all_roots": structural == 64,
        "exact_headroom_estimate_positive": exact["estimate"] > 0,
        "exact_headroom_ci_lower_positive": exact["ci95"][0] > 0,
        "primary_estimate_positive": primary["estimate"] > 0,
        "primary_ci_lower_positive": primary["ci95"][0] > 0,
        "all_six_stack_directions_positive": all(item > 0 for item in stack_values),
        "qualified": value.get("result_state") == "QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE",
    }
    if dict(qualification) != expected_qualification:
        raise ContractError("formal qualification booleans differ from their metrics")
    if structural == 0:
        expected_state = "INDETERMINATE_NO_STRUCTURAL_HEADROOM"
    elif exact["estimate"] <= 0:
        expected_state = "JEPA_CONTEXT_BRIDGE_FAILED"
    elif primary["estimate"] <= 0:
        expected_state = "VALID_NO_READER_GAIN"
    elif primary["ci95"][0] <= 0 or exact["ci95"][0] <= 0:
        expected_state = "VALID_INCONCLUSIVE"
    elif not all(item > 0 for item in stack_values):
        expected_state = "UNSTABLE_READER_JEPA_BRIDGE"
    else:
        expected_state = "QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE"
    if value.get("result_state") != expected_state:
        raise ContractError("formal result state contradicts the registered priority")
    diagnostics = _validated_reader_diagnostics(value.get("reader_diagnostics"))
    if (
        value.get("bridge_interface_census_promotion_eligible") is not False
        or value.get("raw_artifacts_remain_server_internal") is not True
        or value.get("claim_boundary") != load_config()["claim_boundary"]
    ):
        raise ContractError("formal result claim boundary changed")
    return {
        "execution": {
            "formal_roots_expected_observed": [64, 64],
            "acquisition_rows_expected_observed": [384, 384],
            "reader_calls_expected_observed": [768, 768],
            "decision_rows_expected_observed": [3072, 3072],
            "independent_jepa_replay_rows": 3072,
            "scientific_decision_replay_match": True,
            "bitwise_exact_replay_rows": int(bitwise),
            "predicted_successor_hash_matches_comparable": [
                int(hash_counts[0]),
                int(hash_counts[1]),
            ],
            "max_abs_action_score_delta": (
                None
                if score_delta is None
                else _finite_number(score_delta, label="formal replay score delta")
            ),
            "independent_n": 64,
            "model_seeds_count_as_independent_n": False,
            "model_output_status_counts": model_counts,
            "reader_outcome_counts": reader_counts,
            "all_six_stack_binding_set_sha256": binding_set_sha256,
        },
        "primary": primary,
        "exact_headroom": exact,
        "reader_recovery_fraction": recovery,
        "stack_primary_summary": expected_stack_summary,
        "arm_root_mean_cost": arm_projection,
        "penalized_rows": penalized,
        "oracle_exact_identity_blocks": 768,
        "routing_counts": expected_routing,
        "validity_checks": {key: True for key in VALIDITY_CHECK_KEYS},
        "incident_counts": incidents,
        "qualification_checks": expected_qualification,
        "reader_diagnostics": diagnostics,
        "qwen_verified_acquisitions": qwen_known,
        "qwen_verified_acquisition_fraction": qwen_known / 384,
        "structural_headroom_roots": structural,
    }


def _scan(value: Any, *, path: str = "capsule") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"{path} contains a non-string key")
            normalized = key.lower()
            if normalized in FORBIDDEN_KEYS or normalized.endswith("_path"):
                raise ContractError(f"{path} contains forbidden server-internal field {key!r}")
            _scan(item, path=f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            _scan(item, path=f"{path}[{index}]")


def build_capsule(
    score: Mapping[str, Any],
    *,
    source_receipt_sha256: Mapping[str, str] | None = None,
    bridge_census: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if (
        score.get("schema") != "switchdoor-stage5-formal-score-v1"
        or score.get("protocol_id") != load_config()["protocol_id"]
        or score.get("scientific_config_sha256") != scientific_config_sha256()
        or score.get("result_state") not in RESULT_STATES
    ):
        raise ContractError("score is not bound to this Stage 5 protocol")
    if score.get("result_state") != "INVALID_EXECUTION_CONTRACT" and bridge_census is None:
        raise ContractError("a valid Stage 5 capsule requires the completed bridge census")
    valid_result = score.get("result_state") != "INVALID_EXECUTION_CONTRACT"
    receipts = _source_receipts(source_receipt_sha256 or {}, required=valid_result)
    allowed = _validated_formal_score(score)
    validated_bridge = None if bridge_census is None else _validated_bridge_census(bridge_census)
    if validated_bridge is not None and score.get("result_state") != "INVALID_EXECUTION_CONTRACT":
        score_binding = score.get("execution", {}).get("all_six_stack_binding_set_sha256")
        bridge_binding = validated_bridge["execution"]["all_six_stack_binding_set_sha256"]
        if (
            score_binding != bridge_binding
            or receipts.get("stage4b_checkpoint_binding_set") != score_binding
        ):
            raise ContractError(
                "bridge, formal score, and source receipts bind different JEPA stacks"
            )
    capsule = {
        "schema": "switchdoor-stage5-result-capsule-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "result_state": score["result_state"],
        **allowed,
        "bridge_interface_census": validated_bridge,
        "bridge_interface_census_promotion_eligible": False,
        "source_receipt_sha256": receipts,
        "raw_artifacts_remain_server_internal": True,
        "receiving_side_independent_raw_replay": False,
        "claim_boundary": load_config()["claim_boundary"],
    }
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
    write_new_json(path, dict(capsule))


__all__ = ["MAX_CAPSULE_BYTES", "build_capsule"]
