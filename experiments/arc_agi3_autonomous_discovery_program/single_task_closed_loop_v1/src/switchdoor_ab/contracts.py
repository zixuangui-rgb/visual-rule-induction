"""Shared typed contracts for both registered experiments.

Only real, already-observed events may enter :class:`RuleBelief`.  Predictions
are deliberately represented by a different type and cannot be appended to the
event ledger.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ContractError(RuntimeError):
    """A scientific input, output, or identity contract was violated."""


class TypedRule(str, Enum):
    UNKNOWN = "UNKNOWN"
    SAME_COLOR = "SAME_COLOR"
    CROSS_COLOR = "CROSS_COLOR"


class DoorEffect(str, Enum):
    NO_CHANGE = "NO_CHANGE"
    OPEN_RED = "OPEN_RED"
    OPEN_BLUE = "OPEN_BLUE"


_ACTIONS = {
    "MOVE_UP",
    "MOVE_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "INTERACT",
}
_COLORS = {"red", "blue"}
_STATUSES = {"CONTINUE", "WIN"}


@dataclass(frozen=True, slots=True)
class Event:
    """One factual public transition, never an imagined transition."""

    event_id: str
    action: str
    agent_on_switch: str | None
    observed_door_change: DoorEffect
    status: str
    movement_changed: bool

    def __post_init__(self) -> None:
        if not self.event_id or not isinstance(self.event_id, str):
            raise ContractError("event_id must be a non-empty string")
        if self.action not in _ACTIONS:
            raise ContractError(f"invalid event action: {self.action!r}")
        if self.agent_on_switch not in _COLORS | {None}:
            raise ContractError("agent_on_switch must be red, blue, or null")
        if self.status not in _STATUSES:
            raise ContractError("event status must be CONTINUE or WIN")
        if not isinstance(self.movement_changed, bool):
            raise ContractError("movement_changed must be boolean")
        if self.observed_door_change is not DoorEffect.NO_CHANGE and (
            self.action != "INTERACT" or self.agent_on_switch is None
        ):
            raise ContractError("a door change requires INTERACT on an observed switch")

    @property
    def informative(self) -> bool:
        return self.observed_door_change is not DoorEffect.NO_CHANGE

    def implied_rule(self) -> TypedRule | None:
        if not self.informative or self.agent_on_switch is None:
            return None
        opened = {
            DoorEffect.OPEN_RED: "red",
            DoorEffect.OPEN_BLUE: "blue",
        }[self.observed_door_change]
        return TypedRule.SAME_COLOR if opened == self.agent_on_switch else TypedRule.CROSS_COLOR

    def to_model_dict(self) -> dict[str, Any]:
        """Return the complete and only Reader-visible event schema."""

        return {
            "event_id": self.event_id,
            "action": self.action,
            "agent_on_switch": self.agent_on_switch,
            "observed_door_change": self.observed_door_change.value,
            "status": self.status,
            "movement_changed": self.movement_changed,
        }


@dataclass(slots=True)
class EventLedger:
    """Append-only factual history with unique event identities."""

    _events: list[Event] = field(default_factory=list)

    def append(self, event: Event) -> None:
        if any(existing.event_id == event.event_id for existing in self._events):
            raise ContractError(f"duplicate event_id: {event.event_id}")
        self._events.append(event)

    def clear(self) -> None:
        self._events.clear()

    def snapshot(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def by_id(self) -> dict[str, Event]:
        return {event.event_id: event for event in self._events}

    def __len__(self) -> int:
        return len(self._events)


@dataclass(frozen=True, slots=True)
class ReaderProposal:
    mapping: TypedRule
    supporting_event_ids: tuple[str, ...]
    contradicting_event_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        all_ids = self.supporting_event_ids + self.contradicting_event_ids
        if any(not isinstance(value, str) or not value for value in all_ids):
            raise ContractError("proposal event IDs must be non-empty strings")
        if len(set(self.supporting_event_ids)) != len(self.supporting_event_ids):
            raise ContractError("supporting_event_ids contains duplicates")
        if len(set(self.contradicting_event_ids)) != len(self.contradicting_event_ids):
            raise ContractError("contradicting_event_ids contains duplicates")
        if set(self.supporting_event_ids) & set(self.contradicting_event_ids):
            raise ContractError("supporting and contradicting event IDs overlap")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mapping": self.mapping.value,
            "supporting_event_ids": list(self.supporting_event_ids),
            "contradicting_event_ids": list(self.contradicting_event_ids),
        }


@dataclass(frozen=True, slots=True)
class Verification:
    accepted: bool
    mapping: TypedRule
    reason: str


def verify_proposal(proposal: ReaderProposal, events: Iterable[Event]) -> Verification:
    """Verify grounding without silently correcting a Reader output."""

    ledger = {event.event_id: event for event in events}
    cited = proposal.supporting_event_ids + proposal.contradicting_event_ids
    missing = [event_id for event_id in cited if event_id not in ledger]
    if missing:
        return Verification(False, TypedRule.UNKNOWN, f"invented_event_ids:{','.join(missing)}")
    if proposal.mapping is TypedRule.UNKNOWN:
        if proposal.supporting_event_ids or proposal.contradicting_event_ids:
            return Verification(False, TypedRule.UNKNOWN, "unknown_cannot_cite_events")
        return Verification(True, TypedRule.UNKNOWN, "accepted_unknown")
    if not proposal.supporting_event_ids:
        return Verification(False, TypedRule.UNKNOWN, "typed_rule_requires_support")

    supports = [ledger[event_id].implied_rule() for event_id in proposal.supporting_event_ids]
    if any(value is None for value in supports):
        return Verification(False, TypedRule.UNKNOWN, "support_is_not_informative")
    if any(value is not proposal.mapping for value in supports):
        return Verification(False, TypedRule.UNKNOWN, "support_contradicts_mapping")

    contradictions = [
        ledger[event_id].implied_rule() for event_id in proposal.contradicting_event_ids
    ]
    if any(value is None for value in contradictions):
        return Verification(False, TypedRule.UNKNOWN, "contradiction_is_not_informative")
    if any(value is proposal.mapping for value in contradictions):
        return Verification(False, TypedRule.UNKNOWN, "contradiction_supports_mapping")

    all_factual = {event.implied_rule() for event in ledger.values() if event.informative}
    all_factual.discard(None)
    if len(all_factual) > 1:
        return Verification(False, TypedRule.UNKNOWN, "inconsistent_factual_ledger")
    return Verification(True, proposal.mapping, "grounded")


@dataclass(slots=True)
class RuleBelief:
    """A deliberately small UNKNOWN/SAME/CROSS state machine."""

    mapping: TypedRule = TypedRule.UNKNOWN
    last_reason: str = "no_reader_output"
    accepted_updates: int = 0
    rejected_updates: int = 0

    def reset(self) -> None:
        self.mapping = TypedRule.UNKNOWN
        self.last_reason = "level_reset"
        self.accepted_updates = 0
        self.rejected_updates = 0

    def apply(self, proposal: ReaderProposal, events: Iterable[Event]) -> Verification:
        verification = verify_proposal(proposal, events)
        self.last_reason = verification.reason
        if verification.accepted:
            # UNKNOWN is an abstention, not evidence that erases a previously
            # grounded rule carried from a real earlier event.
            if verification.mapping is not TypedRule.UNKNOWN:
                self.mapping = verification.mapping
            self.accepted_updates += 1
        else:
            self.rejected_updates += 1
        return verification


def require_exact_fields(value: Mapping[str, Any], expected: set[str], *, label: str) -> None:
    observed = set(value)
    if observed != expected:
        raise ContractError(
            f"{label} fields differ: missing={sorted(expected - observed)}, "
            f"extra={sorted(observed - expected)}"
        )
