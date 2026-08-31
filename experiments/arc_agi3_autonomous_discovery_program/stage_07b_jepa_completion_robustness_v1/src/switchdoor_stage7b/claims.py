"""Deterministic pre-execution claims and first-final trace receipts for Stage 7B."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .config import PROTOCOL_ID, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .design import validate_confirmation_roster

CLAIM_SCHEMA = "switchdoor-stage7b-first-final-claim-v1"
CLAIM_SET_SCHEMA = "switchdoor-stage7b-first-final-claim-set-v1"
FINALIZATION_RECEIPT_SCHEMA = "switchdoor-stage7b-first-final-finalization-receipt-v1"

CLAIM_FIELDS = {
    "schema",
    "protocol_id",
    "claim_id",
    "row_id",
    "roster_row_sha256",
    "confirmation_roster_sha256",
    "execution_stack_sha256",
    "claim_sha256",
}
CLAIM_SET_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "confirmation_roster_sha256",
    "model_roster_lock_sha256",
    "root_manifest_sha256",
    "claim_count",
    "claims",
    "first_final_claim_set_sha256",
}
FINALIZATION_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "row_id",
    "claim_id",
    "claim_sha256",
    "confirmation_roster_sha256",
    "raw_trace_sha256",
    "status",
    "finalization_receipt_sha256",
}


@dataclass(frozen=True)
class FinalizationChain:
    """Canonical one-to-one claim, receipt, and raw-trace binding."""

    ordered_traces: tuple[dict[str, Any], ...]
    ordered_receipts: tuple[dict[str, Any], ...]
    first_final_claim_set_sha256: str
    finalization_receipt_set_sha256: str
    raw_trace_set_sha256: str


def _fail(message: str) -> None:
    raise ContractError(message)


def _claim_for_row(row: Mapping[str, Any], *, confirmation_roster_sha256: str) -> dict[str, Any]:
    row_id = row.get("row_id")
    if not isinstance(row_id, str) or not row_id:
        _fail("confirmation roster row lacks a usable formal key")
    roster_row_sha256 = canonical_sha256(dict(row))
    claim_id = "s7bclaim_" + canonical_sha256(
        {
            "schema": CLAIM_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "confirmation_roster_sha256": confirmation_roster_sha256,
            "row_id": row_id,
            "roster_row_sha256": roster_row_sha256,
        }
    )
    result = {
        "schema": CLAIM_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "claim_id": claim_id,
        "row_id": row_id,
        "roster_row_sha256": roster_row_sha256,
        "confirmation_roster_sha256": confirmation_roster_sha256,
        "execution_stack_sha256": row["execution_stack_sha256"],
    }
    result["claim_sha256"] = canonical_sha256(result)
    return result


def build_first_final_claim_set(*, roster: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild every pre-execution claim deterministically from the frozen roster."""

    frozen = validate_confirmation_roster(roster)
    roster_sha256 = str(frozen["confirmation_roster_sha256"])
    claims = [
        _claim_for_row(row, confirmation_roster_sha256=roster_sha256) for row in frozen["rows"]
    ]
    result = {
        "schema": CLAIM_SET_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "confirmation_roster_sha256": roster_sha256,
        "model_roster_lock_sha256": frozen["model_roster_lock_sha256"],
        "root_manifest_sha256": frozen["root_manifest_sha256"],
        "claim_count": 8_448,
        "claims": claims,
    }
    result["first_final_claim_set_sha256"] = canonical_sha256(result)
    return result


def validate_first_final_claim(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, CLAIM_FIELDS, label="first-final claim")
    if value.get("schema") != CLAIM_SCHEMA or value.get("protocol_id") != PROTOCOL_ID:
        _fail("first-final claim metadata is invalid")
    claim_id = value.get("claim_id")
    row_id = value.get("row_id")
    if (
        not isinstance(claim_id, str)
        or len(claim_id) != len("s7bclaim_") + 64
        or not claim_id.startswith("s7bclaim_")
        or any(character not in "0123456789abcdef" for character in claim_id[9:])
        or not isinstance(row_id, str)
        or not row_id
    ):
        _fail("first-final claim identity is invalid")
    for field in (
        "roster_row_sha256",
        "confirmation_roster_sha256",
        "execution_stack_sha256",
        "claim_sha256",
    ):
        require_sha256(value.get(field), label=f"first-final claim {field}")
    unsigned = dict(value)
    digest = unsigned.pop("claim_sha256")
    if canonical_sha256(unsigned) != digest:
        _fail("first-final claim digest does not match its content")
    return dict(value)


def validate_first_final_claim_set(
    value: Mapping[str, Any], *, roster: Mapping[str, Any]
) -> dict[str, Any]:
    require_exact_fields(value, CLAIM_SET_FIELDS, label="first-final claim set")
    for field in (
        "confirmation_roster_sha256",
        "model_roster_lock_sha256",
        "root_manifest_sha256",
        "first_final_claim_set_sha256",
    ):
        require_sha256(value.get(field), label=f"first-final claim set {field}")
    unsigned = dict(value)
    digest = unsigned.pop("first_final_claim_set_sha256")
    if canonical_sha256(unsigned) != digest:
        _fail("first-final claim-set digest does not match its content")
    claims = value.get("claims")
    if not isinstance(claims, list) or len(claims) != 8_448:
        _fail("first-final claim set must contain exactly 8448 claims")
    validated = []
    for claim in claims:
        if not isinstance(claim, Mapping):
            _fail("first-final claim set contains a non-object row")
        validated.append(validate_first_final_claim(claim))
    if (
        len({claim["row_id"] for claim in validated}) != 8_448
        or len({claim["claim_id"] for claim in validated}) != 8_448
        or len({claim["claim_sha256"] for claim in validated}) != 8_448
    ):
        _fail("first-final claim set contains a duplicated formal identity")
    expected = build_first_final_claim_set(roster=roster)
    if dict(value) != expected:
        _fail("first-final claims do not rebuild exactly from the frozen roster")
    return dict(value)


def build_finalization_receipt(
    *, claim: Mapping[str, Any], raw_trace: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind one already-claimed formal key to its only accepted raw trace."""

    frozen_claim = validate_first_final_claim(claim)
    if raw_trace.get("row_id") != frozen_claim["row_id"]:
        _fail("raw trace formal key differs from its pre-execution claim")
    result = {
        "schema": FINALIZATION_RECEIPT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "row_id": frozen_claim["row_id"],
        "claim_id": frozen_claim["claim_id"],
        "claim_sha256": frozen_claim["claim_sha256"],
        "confirmation_roster_sha256": frozen_claim["confirmation_roster_sha256"],
        "raw_trace_sha256": canonical_sha256(dict(raw_trace)),
        "status": "FIRST_FINAL_COMPLETE",
    }
    result["finalization_receipt_sha256"] = canonical_sha256(result)
    return result


def validate_finalization_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, FINALIZATION_RECEIPT_FIELDS, label="finalization receipt")
    if (
        value.get("schema") != FINALIZATION_RECEIPT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("status") != "FIRST_FINAL_COMPLETE"
        or not isinstance(value.get("row_id"), str)
        or not value["row_id"]
        or not isinstance(value.get("claim_id"), str)
        or not value["claim_id"]
    ):
        _fail("finalization receipt metadata is invalid")
    for field in (
        "claim_sha256",
        "confirmation_roster_sha256",
        "raw_trace_sha256",
        "finalization_receipt_sha256",
    ):
        require_sha256(value.get(field), label=f"finalization receipt {field}")
    unsigned = dict(value)
    digest = unsigned.pop("finalization_receipt_sha256")
    if canonical_sha256(unsigned) != digest:
        _fail("finalization receipt digest does not match its content")
    return dict(value)


def validate_finalization_chain(
    *,
    first_final_claims: Mapping[str, Any],
    roster: Mapping[str, Any],
    finalization_receipts: Sequence[Mapping[str, Any]],
    raw_traces: Sequence[Mapping[str, Any]],
) -> FinalizationChain:
    """Require an exact one-to-one roster -> claim -> receipt -> trace chain."""

    claim_set = validate_first_final_claim_set(first_final_claims, roster=roster)
    claims_by_row = {str(claim["row_id"]): claim for claim in claim_set["claims"]}
    if len(raw_traces) != 8_448 or len(finalization_receipts) != 8_448:
        _fail("finalization chain requires exactly 8448 traces and receipts")

    traces_by_row: dict[str, Mapping[str, Any]] = {}
    for trace in raw_traces:
        if not isinstance(trace, Mapping):
            _fail("finalization chain contains a non-object raw trace")
        row_id = trace.get("row_id")
        if not isinstance(row_id, str) or row_id not in claims_by_row or row_id in traces_by_row:
            _fail("raw trace formal key is missing, duplicated, or extra")
        traces_by_row[row_id] = trace

    receipts_by_row: dict[str, dict[str, Any]] = {}
    seen_claim_ids: set[str] = set()
    seen_receipt_digests: set[str] = set()
    for receipt in finalization_receipts:
        if not isinstance(receipt, Mapping):
            _fail("finalization chain contains a non-object receipt")
        frozen_receipt = validate_finalization_receipt(receipt)
        row_id = str(frozen_receipt["row_id"])
        claim_id = str(frozen_receipt["claim_id"])
        receipt_digest = str(frozen_receipt["finalization_receipt_sha256"])
        if (
            row_id not in claims_by_row
            or row_id in receipts_by_row
            or claim_id in seen_claim_ids
            or receipt_digest in seen_receipt_digests
        ):
            _fail("finalization receipt formal identity is missing, duplicated, or extra")
        receipts_by_row[row_id] = frozen_receipt
        seen_claim_ids.add(claim_id)
        seen_receipt_digests.add(receipt_digest)

    expected_rows = set(claims_by_row)
    if set(traces_by_row) != expected_rows or set(receipts_by_row) != expected_rows:
        _fail("claims, finalization receipts, and raw traces do not have the same census")

    ordered_row_ids = sorted(expected_rows)
    ordered_traces: list[dict[str, Any]] = []
    ordered_receipts: list[dict[str, Any]] = []
    for row_id in ordered_row_ids:
        trace = dict(traces_by_row[row_id])
        expected_receipt = build_finalization_receipt(claim=claims_by_row[row_id], raw_trace=trace)
        if receipts_by_row[row_id] != expected_receipt:
            _fail("finalization receipt does not bind the frozen claim to this raw trace")
        ordered_traces.append(trace)
        ordered_receipts.append(expected_receipt)

    return FinalizationChain(
        ordered_traces=tuple(ordered_traces),
        ordered_receipts=tuple(ordered_receipts),
        first_final_claim_set_sha256=str(claim_set["first_final_claim_set_sha256"]),
        finalization_receipt_set_sha256=canonical_sha256(ordered_receipts),
        raw_trace_set_sha256=canonical_sha256(ordered_traces),
    )


__all__ = [
    "CLAIM_FIELDS",
    "CLAIM_SCHEMA",
    "CLAIM_SET_FIELDS",
    "CLAIM_SET_SCHEMA",
    "FINALIZATION_RECEIPT_FIELDS",
    "FINALIZATION_RECEIPT_SCHEMA",
    "FinalizationChain",
    "build_finalization_receipt",
    "build_first_final_claim_set",
    "validate_finalization_chain",
    "validate_finalization_receipt",
    "validate_first_final_claim",
    "validate_first_final_claim_set",
]
