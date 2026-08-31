from __future__ import annotations

import copy
from typing import Any

import pytest

from switchdoor_stage7b.claims import (
    build_finalization_receipt,
    build_first_final_claim_set,
    validate_finalization_chain,
    validate_finalization_receipt,
    validate_first_final_claim_set,
)
from switchdoor_stage7b.contracts import ContractError, canonical_sha256
from switchdoor_stage7b.design import build_confirmation_roster


@pytest.fixture(scope="module")
def formal_roster(
    root_manifest: dict[str, Any],
    exclusion_union: dict[str, Any],
    model_lock: dict[str, Any],
) -> dict[str, Any]:
    return build_confirmation_roster(
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_roster_lock=model_lock,
    )


@pytest.fixture(scope="module")
def first_final_claims(formal_roster: dict[str, Any]) -> dict[str, Any]:
    return build_first_final_claim_set(roster=formal_roster)


@pytest.fixture(scope="module")
def minimal_raw_traces(formal_roster: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "row_id": row["row_id"],
            "execution_stack_sha256": row["execution_stack_sha256"],
            "opaque_first_final_payload": index,
        }
        for index, row in enumerate(formal_roster["rows"])
    ]


@pytest.fixture(scope="module")
def finalization_receipts(
    first_final_claims: dict[str, Any], minimal_raw_traces: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    return [
        build_finalization_receipt(claim=claim, raw_trace=trace)
        for claim, trace in zip(first_final_claims["claims"], minimal_raw_traces, strict=True)
    ]


def _rehash_claim_set(value: dict[str, Any]) -> None:
    value.pop("first_final_claim_set_sha256", None)
    value["first_final_claim_set_sha256"] = canonical_sha256(value)


def _rehash_receipt(value: dict[str, Any]) -> None:
    value.pop("finalization_receipt_sha256", None)
    value["finalization_receipt_sha256"] = canonical_sha256(value)


def test_claim_set_is_deterministic_exact_and_complete(
    formal_roster: dict[str, Any], first_final_claims: dict[str, Any]
) -> None:
    assert build_first_final_claim_set(roster=formal_roster) == first_final_claims
    assert validate_first_final_claim_set(first_final_claims, roster=formal_roster) == (
        first_final_claims
    )
    assert first_final_claims["claim_count"] == 8_448
    assert len(first_final_claims["claims"]) == 8_448
    assert [claim["row_id"] for claim in first_final_claims["claims"]] == [
        row["row_id"] for row in formal_roster["rows"]
    ]


def test_rehashed_claim_mutation_does_not_replace_the_roster_derived_claim(
    formal_roster: dict[str, Any], first_final_claims: dict[str, Any]
) -> None:
    altered = copy.deepcopy(first_final_claims)
    altered_claim = altered["claims"][0]
    altered_claim["execution_stack_sha256"] = "f" * 64
    altered_claim.pop("claim_sha256")
    altered_claim["claim_sha256"] = canonical_sha256(altered_claim)
    _rehash_claim_set(altered)
    with pytest.raises(ContractError, match="do not rebuild exactly"):
        validate_first_final_claim_set(altered, roster=formal_roster)


def test_claim_set_rejects_duplicate_formal_identity_even_when_rehashed(
    formal_roster: dict[str, Any], first_final_claims: dict[str, Any]
) -> None:
    altered = copy.deepcopy(first_final_claims)
    altered["claims"][1] = copy.deepcopy(altered["claims"][0])
    _rehash_claim_set(altered)
    with pytest.raises(ContractError, match="duplicated formal identity"):
        validate_first_final_claim_set(altered, roster=formal_roster)


def test_claim_set_and_receipt_require_exact_schemas(
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
    finalization_receipts: list[dict[str, Any]],
) -> None:
    altered_claims = copy.deepcopy(first_final_claims)
    altered_claims["unregistered"] = True
    _rehash_claim_set(altered_claims)
    with pytest.raises(ContractError, match="missing or extra"):
        validate_first_final_claim_set(altered_claims, roster=formal_roster)

    altered_receipt = dict(finalization_receipts[0])
    altered_receipt["unregistered"] = True
    _rehash_receipt(altered_receipt)
    with pytest.raises(ContractError, match="missing or extra"):
        validate_finalization_receipt(altered_receipt)


def test_finalization_chain_is_input_order_independent_but_canonical(
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
    minimal_raw_traces: list[dict[str, Any]],
    finalization_receipts: list[dict[str, Any]],
) -> None:
    canonical = validate_finalization_chain(
        first_final_claims=first_final_claims,
        roster=formal_roster,
        finalization_receipts=finalization_receipts,
        raw_traces=minimal_raw_traces,
    )
    reversed_inputs = validate_finalization_chain(
        first_final_claims=first_final_claims,
        roster=formal_roster,
        finalization_receipts=list(reversed(finalization_receipts)),
        raw_traces=list(reversed(minimal_raw_traces)),
    )
    assert reversed_inputs == canonical
    assert [row["row_id"] for row in canonical.ordered_traces] == sorted(
        row["row_id"] for row in minimal_raw_traces
    )
    assert canonical.raw_trace_set_sha256 == canonical_sha256(list(canonical.ordered_traces))
    assert canonical.finalization_receipt_set_sha256 == canonical_sha256(
        list(canonical.ordered_receipts)
    )


@pytest.mark.parametrize("target", ["trace", "receipt"])
def test_finalization_chain_rejects_missing_rows(
    target: str,
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
    minimal_raw_traces: list[dict[str, Any]],
    finalization_receipts: list[dict[str, Any]],
) -> None:
    traces = minimal_raw_traces[:-1] if target == "trace" else minimal_raw_traces
    receipts = finalization_receipts[:-1] if target == "receipt" else finalization_receipts
    with pytest.raises(ContractError, match="exactly 8448"):
        validate_finalization_chain(
            first_final_claims=first_final_claims,
            roster=formal_roster,
            finalization_receipts=receipts,
            raw_traces=traces,
        )


@pytest.mark.parametrize("target", ["trace", "receipt"])
def test_finalization_chain_rejects_duplicate_rows(
    target: str,
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
    minimal_raw_traces: list[dict[str, Any]],
    finalization_receipts: list[dict[str, Any]],
) -> None:
    traces = list(minimal_raw_traces)
    receipts = list(finalization_receipts)
    if target == "trace":
        traces[1] = traces[0]
    else:
        receipts[1] = receipts[0]
    with pytest.raises(ContractError, match="duplicated"):
        validate_finalization_chain(
            first_final_claims=first_final_claims,
            roster=formal_roster,
            finalization_receipts=receipts,
            raw_traces=traces,
        )


def test_finalization_chain_rejects_trace_replacement_after_receipt(
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
    minimal_raw_traces: list[dict[str, Any]],
    finalization_receipts: list[dict[str, Any]],
) -> None:
    replaced = copy.deepcopy(minimal_raw_traces)
    replaced[0]["opaque_first_final_payload"] = "post-hoc replacement"
    with pytest.raises(ContractError, match="does not bind"):
        validate_finalization_chain(
            first_final_claims=first_final_claims,
            roster=formal_roster,
            finalization_receipts=finalization_receipts,
            raw_traces=replaced,
        )


def test_finalization_chain_rejects_claim_receipt_substitution_even_when_rehashed(
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
    minimal_raw_traces: list[dict[str, Any]],
    finalization_receipts: list[dict[str, Any]],
) -> None:
    altered = copy.deepcopy(finalization_receipts)
    altered[0]["claim_id"], altered[1]["claim_id"] = (
        altered[1]["claim_id"],
        altered[0]["claim_id"],
    )
    _rehash_receipt(altered[0])
    _rehash_receipt(altered[1])
    with pytest.raises(ContractError, match="does not bind"):
        validate_finalization_chain(
            first_final_claims=first_final_claims,
            roster=formal_roster,
            finalization_receipts=altered,
            raw_traces=minimal_raw_traces,
        )
