"""Strict aggregate-only server capsule for a data-restricted handoff."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .config import PROTOCOL_ID, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    require_exact_fields,
    require_sha256,
)
from .diagnostic import validate_diagnostic_summary
from .formal_receipt import validate_formal_run_receipt
from .replay import INCIDENT_FIELDS
from .scoring import RESULT_STATES, SCORE_SCHEMA, validate_score

CAPSULE_SCHEMA = "switchdoor-stage7b-result-capsule-v1"
CLAIM_BOUNDARY = (
    "This result is limited to the registered three base families, four-head scalar-cost "
    "aggregation, depth-at-most-two extra compute, oracle typed rule, frozen V-JEPA/P0, "
    "and fresh synthetic SwitchDoor roots. Rule evidence is only the true typed rule versus "
    "its deterministic complement, not general rule sensitivity or Reader error. It is not "
    "an LLM, open-rule, equal-compute, general ARC, or general stable-training result."
)
PROVENANCE_FIELDS = {
    "scientific_config_sha256",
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
    "formal_score_sha256",
    "diagnostic_summary_sha256",
    "formal_run_receipt_sha256",
    "runtime_materialization_sha256",
    "source_revision",
}
NORMAL_CAPSULE_FIELDS = {
    "schema",
    "protocol_id",
    "formal_model_result",
    "result_state",
    "factor_attribution",
    "diagnostic_status",
    "provenance",
    "formal_run_receipt",
    "fixed_denominator",
    "cell_aggregates",
    "contrasts",
    "anonymous_single_head_dispersion",
    "distributed_success",
    "private_diagnostic_aggregates",
    "incidents_and_deviations",
    "claim_boundary",
    "capsule_sha256",
}
INVALID_CAPSULE_FIELDS = {
    "schema",
    "protocol_id",
    "formal_model_result",
    "result_state",
    "factor_attribution",
    "diagnostic_status",
    "available_provenance",
    "reason_codes",
    "incidents_and_deviations",
    "capsule_sha256",
}
INVALID_REASON_CODES = frozenset(
    {
        "SCIENTIFIC_DEVIATION",
        "UNRESOLVED_VALIDITY_THREAT",
        "INCOMPLETE_FIXED_DENOMINATOR",
        "RAW_TRACE_REPLAY_FAILURE",
        "MODEL_BINDING_FAILURE",
        "FRESHNESS_CONTRACT_FAILURE",
        "SERVER_EXECUTION_INTERRUPTED",
    }
)
SENSITIVE_EXACT_KEYS = {
    "root_id",
    "root_ids",
    "l2_canonical_orbit_id",
    "l3_canonical_orbit_id",
    "rgb",
    "rgb_sha256",
    "before_rgb_sha256",
    "after_rgb_sha256",
    "latent",
    "latent_sha256",
    "action",
    "actions",
    "trajectory",
    "trajectories",
    "checkpoint_path",
    "server_path",
    "absolute_path",
    "rows",
    "episodes",
    "bootstrap_samples",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def _nonnegative_int(value: Any, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        _fail(f"{label} must be a non-negative integer")
    return value


def _scan_bounded(value: Any, *, path: str = "capsule") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                _fail(f"{path} contains a non-string key")
            lowered = key.lower()
            if lowered in SENSITIVE_EXACT_KEYS or lowered.endswith("_path"):
                _fail(f"{path} contains forbidden sensitive field {key}")
            _scan_bounded(item, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _scan_bounded(item, path=f"{path}[{index}]")
    elif isinstance(value, str) and (
        value.startswith(("/", "file://")) or "../" in value or "\\" in value
    ):
        _fail(f"{path} contains a server path")


def _validate_revision(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 128 or "/" in value or "\\" in value:
        _fail("capsule source revision must be one bounded non-path identity")
    return value


def _validate_provenance(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, PROVENANCE_FIELDS, label="capsule provenance")
    for key in PROVENANCE_FIELDS - {"source_revision"}:
        require_sha256(value.get(key), label=f"capsule provenance {key}")
    _validate_revision(value.get("source_revision"))
    if value["scientific_config_sha256"] != scientific_config_sha256():
        _fail("capsule binds the wrong scientific config")
    return dict(value)


def _diagnostic_payload(value: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {
        "schema",
        "protocol_id",
        "formal_score_sha256",
        "raw_trace_set_sha256",
        "diagnostic_summary_sha256",
    }
    return {key: item for key, item in value.items() if key not in excluded}


def _reconstruct_score(value: Mapping[str, Any]) -> dict[str, Any]:
    provenance = value["provenance"]
    result = {
        "schema": SCORE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "formal_model_result": True,
        "scientific_config_sha256": provenance["scientific_config_sha256"],
        "scientific_freeze_sha256": provenance["scientific_freeze_sha256"],
        "core_source_manifest_sha256": provenance["core_source_manifest_sha256"],
        "source_revision": provenance["source_revision"],
        "model_roster_lock_sha256": provenance["model_roster_lock_sha256"],
        "exclusion_union_sha256": provenance["exclusion_union_sha256"],
        "confirmation_root_manifest_sha256": provenance["confirmation_root_manifest_sha256"],
        "confirmation_roster_sha256": provenance["confirmation_roster_sha256"],
        "first_final_claim_set_sha256": provenance["first_final_claim_set_sha256"],
        "finalization_receipt_set_sha256": provenance["finalization_receipt_set_sha256"],
        "claim_ledger_snapshot_sha256": provenance["claim_ledger_snapshot_sha256"],
        "raw_trace_set_sha256": provenance["raw_trace_set_sha256"],
        "replayed_episode_set_sha256": provenance["replayed_episode_set_sha256"],
        "execution_audit_sha256": provenance["execution_audit_sha256"],
        "fixed_denominator": value["fixed_denominator"],
        "cell_aggregates": value["cell_aggregates"],
        "contrasts": value["contrasts"],
        "factor_attribution": value["factor_attribution"],
        "distributed_success": value["distributed_success"],
        "anonymous_single_head_dispersion": value["anonymous_single_head_dispersion"],
        "incidents_and_deviations": value["incidents_and_deviations"],
        "result_state": value["result_state"],
        "score_sha256": provenance["formal_score_sha256"],
    }
    return validate_score(result)


def _reconstruct_diagnostic(value: Mapping[str, Any]) -> dict[str, Any]:
    provenance = value["provenance"]
    private = value["private_diagnostic_aggregates"]
    if not isinstance(private, Mapping):
        _fail("private diagnostic aggregate payload must be an object")
    result = {
        "schema": "switchdoor-stage7b-private-diagnostic-summary-v1",
        "protocol_id": PROTOCOL_ID,
        "formal_score_sha256": provenance["formal_score_sha256"],
        "raw_trace_set_sha256": provenance["raw_trace_set_sha256"],
        **private,
        "diagnostic_summary_sha256": provenance["diagnostic_summary_sha256"],
    }
    return validate_diagnostic_summary(result)


def build_result_capsule(
    *,
    score: Mapping[str, Any],
    diagnostic_summary: Mapping[str, Any],
    formal_run_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    formal = validate_score(score)
    diagnostic = validate_diagnostic_summary(diagnostic_summary)
    receipt = validate_formal_run_receipt(formal_run_receipt)
    sources = _validate_provenance(
        {
            "scientific_config_sha256": formal["scientific_config_sha256"],
            "scientific_freeze_sha256": formal["scientific_freeze_sha256"],
            "core_source_manifest_sha256": formal["core_source_manifest_sha256"],
            "model_roster_lock_sha256": formal["model_roster_lock_sha256"],
            "exclusion_union_sha256": formal["exclusion_union_sha256"],
            "confirmation_root_manifest_sha256": formal["confirmation_root_manifest_sha256"],
            "confirmation_roster_sha256": formal["confirmation_roster_sha256"],
            "first_final_claim_set_sha256": formal["first_final_claim_set_sha256"],
            "finalization_receipt_set_sha256": formal["finalization_receipt_set_sha256"],
            "claim_ledger_snapshot_sha256": formal["claim_ledger_snapshot_sha256"],
            "raw_trace_set_sha256": formal["raw_trace_set_sha256"],
            "replayed_episode_set_sha256": formal["replayed_episode_set_sha256"],
            "execution_audit_sha256": formal["execution_audit_sha256"],
            "formal_score_sha256": formal["score_sha256"],
            "diagnostic_summary_sha256": diagnostic["diagnostic_summary_sha256"],
            "formal_run_receipt_sha256": receipt["formal_run_receipt_sha256"],
            "runtime_materialization_sha256": receipt["runtime_materialization_sha256"],
            "source_revision": formal["source_revision"],
        }
    )
    if (
        diagnostic["formal_score_sha256"] != formal["score_sha256"]
        or diagnostic["raw_trace_set_sha256"] != formal["raw_trace_set_sha256"]
    ):
        _fail("diagnostic does not bind the formal score and raw-trace census")
    if (
        receipt["core_source_manifest_sha256"] != formal["core_source_manifest_sha256"]
        or receipt["execution_audit_sha256"] != formal["execution_audit_sha256"]
        or receipt["formal_score_sha256"] != formal["score_sha256"]
        or receipt["diagnostic_summary_sha256"] != diagnostic["diagnostic_summary_sha256"]
        or receipt["diagnostic_status"] != diagnostic["diagnostic_status"]
    ):
        _fail("formal receipt, score, and diagnostic do not cross-bind")
    result = {
        "schema": CAPSULE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "formal_model_result": True,
        "result_state": formal["result_state"],
        "factor_attribution": formal["factor_attribution"],
        "diagnostic_status": diagnostic["diagnostic_status"],
        "provenance": sources,
        "formal_run_receipt": receipt,
        "fixed_denominator": formal["fixed_denominator"],
        "cell_aggregates": formal["cell_aggregates"],
        "contrasts": formal["contrasts"],
        "anonymous_single_head_dispersion": formal["anonymous_single_head_dispersion"],
        "distributed_success": formal["distributed_success"],
        "private_diagnostic_aggregates": _diagnostic_payload(diagnostic),
        "incidents_and_deviations": formal["incidents_and_deviations"],
        "claim_boundary": CLAIM_BOUNDARY,
    }
    _scan_bounded(result)
    if len(canonical_json_bytes(result)) > 100_000:
        _fail("result capsule exceeds the registered bounded size")
    result["capsule_sha256"] = canonical_sha256(result)
    return result


def _validate_incidents(value: Mapping[str, Any]) -> dict[str, int]:
    require_exact_fields(value, INCIDENT_FIELDS, label="invalid capsule incident counts")
    return {key: _nonnegative_int(value.get(key), label=key) for key in INCIDENT_FIELDS}


def build_invalid_capsule(
    *,
    available_provenance: Mapping[str, str],
    reason_codes: Sequence[str],
    incidents: Mapping[str, int],
) -> dict[str, Any]:
    if (
        not isinstance(reason_codes, list)
        or not reason_codes
        or len(set(reason_codes)) != len(reason_codes)
        or any(reason not in INVALID_REASON_CODES for reason in reason_codes)
    ):
        _fail("invalid capsule requires unique registered reason codes")
    if not isinstance(available_provenance, Mapping) or not set(available_provenance).issubset(
        PROVENANCE_FIELDS
    ):
        _fail("invalid capsule available provenance contains unknown fields")
    for key, value in available_provenance.items():
        if key == "source_revision":
            _validate_revision(value)
        else:
            require_sha256(value, label=f"available provenance {key}")
    incident_counts = _validate_incidents(incidents)
    result = {
        "schema": CAPSULE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "formal_model_result": False,
        "result_state": "INVALID_EXECUTION_CONTRACT",
        "factor_attribution": None,
        "diagnostic_status": "NOT_INTERPRETABLE",
        "available_provenance": dict(available_provenance),
        "reason_codes": list(reason_codes),
        "incidents_and_deviations": incident_counts,
    }
    _scan_bounded(result)
    result["capsule_sha256"] = canonical_sha256(result)
    return result


def _validate_normal_capsule(value: Mapping[str, Any]) -> None:
    require_exact_fields(value, NORMAL_CAPSULE_FIELDS, label="formal result capsule")
    if (
        value.get("formal_model_result") is not True
        or value.get("result_state") not in RESULT_STATES[1:]
        or value.get("diagnostic_status") not in {"COMPLETE", "INCOMPLETE"}
        or value.get("claim_boundary") != CLAIM_BOUNDARY
    ):
        _fail("formal result capsule branch metadata is invalid")
    provenance = value.get("provenance")
    if not isinstance(provenance, Mapping):
        _fail("formal result capsule provenance is missing")
    _validate_provenance(provenance)
    receipt_value = value.get("formal_run_receipt")
    if not isinstance(receipt_value, Mapping):
        _fail("formal result capsule receipt is missing")
    receipt = validate_formal_run_receipt(receipt_value)
    score = _reconstruct_score(value)
    diagnostic = _reconstruct_diagnostic(value)
    if (
        score["score_sha256"] != provenance["formal_score_sha256"]
        or diagnostic["diagnostic_summary_sha256"] != provenance["diagnostic_summary_sha256"]
        or diagnostic["formal_score_sha256"] != score["score_sha256"]
        or diagnostic["raw_trace_set_sha256"] != score["raw_trace_set_sha256"]
        or diagnostic["diagnostic_status"] != value["diagnostic_status"]
    ):
        _fail("formal result capsule embedded artifacts do not cross-bind")
    if (
        receipt["formal_run_receipt_sha256"] != provenance["formal_run_receipt_sha256"]
        or receipt["core_source_manifest_sha256"] != provenance["core_source_manifest_sha256"]
        or receipt["core_source_manifest_sha256"] != score["core_source_manifest_sha256"]
        or receipt["runtime_materialization_sha256"] != provenance["runtime_materialization_sha256"]
        or receipt["execution_audit_sha256"] != provenance["execution_audit_sha256"]
        or receipt["execution_audit_sha256"] != score["execution_audit_sha256"]
        or receipt["formal_score_sha256"] != provenance["formal_score_sha256"]
        or receipt["formal_score_sha256"] != score["score_sha256"]
        or receipt["diagnostic_summary_sha256"] != provenance["diagnostic_summary_sha256"]
        or receipt["diagnostic_summary_sha256"] != diagnostic["diagnostic_summary_sha256"]
        or receipt["diagnostic_status"] != value["diagnostic_status"]
        or receipt["diagnostic_status"] != diagnostic["diagnostic_status"]
    ):
        _fail("formal result capsule receipt and embedded artifacts do not cross-bind")


def _validate_invalid_capsule(value: Mapping[str, Any]) -> None:
    require_exact_fields(value, INVALID_CAPSULE_FIELDS, label="invalid result capsule")
    if (
        value.get("formal_model_result") is not False
        or value.get("result_state") != "INVALID_EXECUTION_CONTRACT"
        or value.get("factor_attribution") is not None
        or value.get("diagnostic_status") != "NOT_INTERPRETABLE"
    ):
        _fail("invalid result capsule branch metadata is inconsistent")
    provenance = value.get("available_provenance")
    if not isinstance(provenance, Mapping) or not set(provenance).issubset(PROVENANCE_FIELDS):
        _fail("invalid result capsule available provenance is malformed")
    for key, item in provenance.items():
        _validate_revision(item) if key == "source_revision" else require_sha256(
            item, label=f"invalid capsule provenance {key}"
        )
    reasons = value.get("reason_codes")
    if (
        not isinstance(reasons, list)
        or not reasons
        or len(set(reasons)) != len(reasons)
        or any(reason not in INVALID_REASON_CODES for reason in reasons)
    ):
        _fail("invalid result capsule reason codes are malformed")
    incidents = value.get("incidents_and_deviations")
    if not isinstance(incidents, Mapping):
        _fail("invalid result capsule incident counts are missing")
    _validate_incidents(incidents)


def validate_capsule(value: Mapping[str, Any]) -> dict[str, Any]:
    require_sha256(value.get("capsule_sha256"), label="result capsule")
    unsigned = dict(value)
    unsigned.pop("capsule_sha256", None)
    if canonical_sha256(unsigned) != value["capsule_sha256"]:
        _fail("result capsule digest does not match its content")
    if value.get("schema") != CAPSULE_SCHEMA or value.get("protocol_id") != PROTOCOL_ID:
        _fail("result capsule metadata is invalid")
    if value.get("formal_model_result") is True:
        _validate_normal_capsule(value)
    elif value.get("formal_model_result") is False:
        _validate_invalid_capsule(value)
    else:
        _fail("result capsule formal-model-result flag must be boolean")
    _scan_bounded(unsigned)
    if len(canonical_json_bytes(value)) > 100_000:
        _fail("result capsule exceeds its bounded size")
    return dict(value)


__all__ = [
    "CAPSULE_SCHEMA",
    "INVALID_REASON_CODES",
    "build_invalid_capsule",
    "build_result_capsule",
    "validate_capsule",
]
