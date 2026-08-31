"""Compact attestation emitted only by the same-process formal producer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .config import PROTOCOL_ID
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256

FORMAL_RUN_RECEIPT_SCHEMA = "switchdoor-stage7b-formal-run-receipt-v1"
FORMAL_RUN_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "core_source_manifest_sha256",
    "runtime_materialization_sha256",
    "execution_audit_sha256",
    "formal_score_sha256",
    "diagnostic_summary_sha256",
    "diagnostic_status",
    "formal_run_status",
    "formal_run_receipt_sha256",
}


def build_formal_run_receipt(
    *,
    core_source_manifest_sha256: str,
    runtime_materialization_sha256: str,
    execution_audit_sha256: str,
    formal_score_sha256: str,
    diagnostic_summary_sha256: str,
    diagnostic_status: str,
) -> dict[str, Any]:
    result = {
        "schema": FORMAL_RUN_RECEIPT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "core_source_manifest_sha256": require_sha256(
            core_source_manifest_sha256, label="formal run core source manifest"
        ),
        "runtime_materialization_sha256": require_sha256(
            runtime_materialization_sha256, label="formal run runtime materialization"
        ),
        "execution_audit_sha256": require_sha256(
            execution_audit_sha256, label="formal run execution audit"
        ),
        "formal_score_sha256": require_sha256(formal_score_sha256, label="formal run score"),
        "diagnostic_summary_sha256": require_sha256(
            diagnostic_summary_sha256, label="formal run diagnostic summary"
        ),
        "diagnostic_status": diagnostic_status,
        "formal_run_status": "COMPLETE",
    }
    if diagnostic_status not in {"COMPLETE", "INCOMPLETE"}:
        raise ContractError("formal run diagnostic status is invalid")
    result["formal_run_receipt_sha256"] = canonical_sha256(result)
    return result


def validate_formal_run_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, FORMAL_RUN_RECEIPT_FIELDS, label="formal run receipt")
    digest = require_sha256(value.get("formal_run_receipt_sha256"), label="formal run receipt")
    unsigned = dict(value)
    unsigned.pop("formal_run_receipt_sha256", None)
    if (
        value.get("schema") != FORMAL_RUN_RECEIPT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("formal_run_status") != "COMPLETE"
        or value.get("diagnostic_status") not in {"COMPLETE", "INCOMPLETE"}
        or canonical_sha256(unsigned) != digest
    ):
        raise ContractError("formal run receipt identity is invalid")
    for field in FORMAL_RUN_RECEIPT_FIELDS - {
        "schema",
        "protocol_id",
        "diagnostic_status",
        "formal_run_status",
    }:
        require_sha256(value.get(field), label=f"formal run receipt {field}")
    return dict(value)


__all__ = [
    "FORMAL_RUN_RECEIPT_FIELDS",
    "FORMAL_RUN_RECEIPT_SCHEMA",
    "build_formal_run_receipt",
    "validate_formal_run_receipt",
]
