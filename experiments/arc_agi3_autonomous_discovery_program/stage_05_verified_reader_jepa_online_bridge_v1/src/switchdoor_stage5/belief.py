"""Verifier-mediated Reader belief updates with an explicit no-bypass firewall."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from switchdoor_ab.contracts import (
    ContractError as ReaderContractError,
)
from switchdoor_ab.contracts import (
    Event,
    TypedRule,
    Verification,
    verify_proposal,
)
from switchdoor_ab.reader import Reader, ReaderTimeoutError, parse_reader_output, reader_prompt

from .contracts import ContractError, InfrastructureError


@dataclass(frozen=True, slots=True)
class VerifiedRuleToken:
    mapping: TypedRule
    provenance: str
    supporting_event_ids: tuple[str, ...] = ()
    query_receipt_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.mapping is TypedRule.UNKNOWN and self.provenance != "unknown":
            raise ContractError("UNKNOWN must have unknown provenance")
        if self.mapping is not TypedRule.UNKNOWN and self.provenance not in {
            "oracle",
            "exact_event",
            "qwen_verified",
        }:
            raise ContractError("known typed rule has an unregistered provenance")


UNKNOWN_TOKEN = VerifiedRuleToken(TypedRule.UNKNOWN, "unknown")


@dataclass(frozen=True, slots=True)
class ReaderCallReceipt:
    schema: str
    query_point: str
    prompt_sha256: str
    raw_output: str | None
    raw_output_sha256: str | None
    outcome: str
    proposal: dict[str, Any] | None
    verification: dict[str, Any] | None
    belief_before: str
    belief_after: str
    update_blocked: bool
    semantic_retries: int
    input_token_count: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _verification_dict(value: Verification) -> dict[str, Any]:
    return {
        "accepted": value.accepted,
        "mapping": value.mapping.value,
        "reason": value.reason,
    }


def _receipt_sha256(receipt: ReaderCallReceipt) -> str:
    from .contracts import canonical_sha256

    return canonical_sha256(receipt.to_dict())


def call_reader_once(
    reader: Reader,
    events: Sequence[Event],
    *,
    query_point: str,
    belief: VerifiedRuleToken = UNKNOWN_TOKEN,
    update_blocked: bool = False,
    input_token_count: int | None = None,
    query_id: str | None = None,
) -> tuple[VerifiedRuleToken, ReaderCallReceipt]:
    """Generate once, parse once, verify once; never infer a rule outside the verifier."""

    if query_point not in {"pre_evidence", "post_informative_interact", "bridge_post"}:
        raise ContractError("unregistered Reader query point")
    if input_token_count is not None and (input_token_count < 1 or input_token_count > 1024):
        raise ContractError("Reader prompt exceeds the registered input-token budget")
    prompt_sha = hashlib.sha256(reader_prompt(events).encode("utf-8")).hexdigest()
    before = belief.mapping.value
    try:
        generate_attested = getattr(reader, "generate_attested", None)
        raw = (
            generate_attested(events, query_point=query_point, query_id=query_id)
            if callable(generate_attested)
            else reader.generate(events)
        )
    except ReaderTimeoutError:
        receipt = ReaderCallReceipt(
            schema="switchdoor-stage5-reader-call-v1",
            query_point=query_point,
            prompt_sha256=prompt_sha,
            raw_output=None,
            raw_output_sha256=None,
            outcome="timeout",
            proposal=None,
            verification=None,
            belief_before=before,
            belief_after=before,
            update_blocked=update_blocked,
            semantic_retries=0,
            input_token_count=input_token_count,
        )
        return belief, receipt
    except Exception as exc:
        raise InfrastructureError(
            "Reader process failed outside a registered model outcome"
        ) from exc

    raw_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    try:
        proposal = parse_reader_output(raw)
    except (ReaderContractError, ValueError, TypeError) as exc:
        del exc
        receipt = ReaderCallReceipt(
            schema="switchdoor-stage5-reader-call-v1",
            query_point=query_point,
            prompt_sha256=prompt_sha,
            raw_output=raw,
            raw_output_sha256=raw_sha,
            outcome="format_error",
            proposal=None,
            verification=None,
            belief_before=before,
            belief_after=before,
            update_blocked=update_blocked,
            semantic_retries=0,
            input_token_count=input_token_count,
        )
        return belief, receipt

    verification = verify_proposal(proposal, events)
    next_belief = belief
    if (
        verification.accepted
        and verification.mapping is not TypedRule.UNKNOWN
        and not update_blocked
    ):
        provisional = ReaderCallReceipt(
            schema="switchdoor-stage5-reader-call-v1",
            query_point=query_point,
            prompt_sha256=prompt_sha,
            raw_output=raw,
            raw_output_sha256=raw_sha,
            outcome="accepted_known",
            proposal=proposal.to_dict(),
            verification=_verification_dict(verification),
            belief_before=before,
            belief_after=verification.mapping.value,
            update_blocked=False,
            semantic_retries=0,
            input_token_count=input_token_count,
        )
        next_belief = VerifiedRuleToken(
            verification.mapping,
            "qwen_verified",
            proposal.supporting_event_ids,
            _receipt_sha256(provisional),
        )
    outcome = (
        "rejected"
        if not verification.accepted
        else "accepted_unknown"
        if verification.mapping is TypedRule.UNKNOWN
        else "accepted_known_blocked"
        if update_blocked
        else "accepted_known"
    )
    receipt = ReaderCallReceipt(
        schema="switchdoor-stage5-reader-call-v1",
        query_point=query_point,
        prompt_sha256=prompt_sha,
        raw_output=raw,
        raw_output_sha256=raw_sha,
        outcome=outcome,
        proposal=proposal.to_dict(),
        verification=_verification_dict(verification),
        belief_before=before,
        belief_after=next_belief.mapping.value,
        update_blocked=update_blocked,
        semantic_retries=0,
        input_token_count=input_token_count,
    )
    return next_belief, receipt


def replay_shared_receipt(
    receipt: ReaderCallReceipt,
    events: Sequence[Event],
    *,
    belief: VerifiedRuleToken = UNKNOWN_TOKEN,
    update_blocked: bool,
) -> VerifiedRuleToken:
    """Apply an already sampled receipt; qwen and blocked may not resample bytes."""

    if receipt.raw_output is None:
        return belief
    try:
        proposal = parse_reader_output(receipt.raw_output)
    except (ReaderContractError, ValueError, TypeError):
        return belief
    verification = verify_proposal(proposal, events)
    if update_blocked or not verification.accepted or verification.mapping is TypedRule.UNKNOWN:
        return belief
    return VerifiedRuleToken(
        verification.mapping,
        "qwen_verified",
        proposal.supporting_event_ids,
        _receipt_sha256(receipt),
    )


def exact_online_token(events: Sequence[Event], *, arm_id: str) -> VerifiedRuleToken:
    """The only non-verifier path allowed to call Event.implied_rule()."""

    if arm_id != "exact_online_event_jepa":
        raise ContractError("direct event rule extraction is restricted to exact-online control")
    informative = [event for event in events if event.informative]
    if len(informative) != 1:
        raise ContractError("exact-online expects exactly one real informative event")
    mapping = informative[0].implied_rule()
    if mapping is None:
        raise ContractError("informative event did not imply a registered rule")
    return VerifiedRuleToken(mapping, "exact_event", (informative[0].event_id,))


def oracle_token(mapping: str) -> VerifiedRuleToken:
    try:
        typed = TypedRule.SAME_COLOR if mapping == "same_color" else TypedRule.CROSS_COLOR
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive only
        raise ContractError("invalid oracle mapping") from exc
    if mapping not in {"same_color", "cross_color"}:
        raise ContractError("invalid oracle mapping")
    return VerifiedRuleToken(typed, "oracle")


__all__ = [
    "UNKNOWN_TOKEN",
    "ReaderCallReceipt",
    "VerifiedRuleToken",
    "call_reader_once",
    "exact_online_token",
    "oracle_token",
    "replay_shared_receipt",
]
