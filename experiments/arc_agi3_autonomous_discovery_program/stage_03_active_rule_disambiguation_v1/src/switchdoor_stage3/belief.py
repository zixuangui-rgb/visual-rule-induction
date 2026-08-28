"""Set-valued belief and real-feedback-only correction."""

from __future__ import annotations

from dataclasses import dataclass

from switchdoor_ab.contracts import ContractError, Event, TypedRule

KNOWN_RULES = frozenset({TypedRule.SAME_COLOR, TypedRule.CROSS_COLOR})


@dataclass(slots=True)
class HypothesisBelief:
    candidates: frozenset[TypedRule] = KNOWN_RULES
    committed: TypedRule | None = None
    real_updates: int = 0

    def __post_init__(self) -> None:
        if not self.candidates or not self.candidates <= KNOWN_RULES:
            raise ContractError("belief candidates must be a non-empty subset of the rule catalog")
        if self.committed is not None and self.committed not in self.candidates:
            raise ContractError("commitment must remain among factual candidates")
        if isinstance(self.real_updates, bool) or self.real_updates < 0:
            raise ContractError("real_updates must be a non-negative integer")

    @classmethod
    def active(cls) -> HypothesisBelief:
        return cls()

    @classmethod
    def reactive(cls, commitment: TypedRule) -> HypothesisBelief:
        if commitment not in KNOWN_RULES:
            raise ContractError("reactive commitment must be SAME_COLOR or CROSS_COLOR")
        return cls(committed=commitment)

    @property
    def singleton(self) -> TypedRule | None:
        return next(iter(self.candidates)) if len(self.candidates) == 1 else None

    @property
    def planning_rule(self) -> TypedRule | None:
        return self.singleton if self.singleton is not None else self.committed

    def update_from_real_event(self, event: Event) -> bool:
        """Narrow and, if needed, correct commitment from one factual event."""

        if not isinstance(event, Event):
            raise ContractError("belief updates require a factual Event")
        implied = event.implied_rule()
        if implied is None:
            return False
        if implied not in self.candidates:
            raise ContractError("real evidence contradicts the complete registered catalog")
        self.candidates = frozenset({implied})
        self.committed = implied
        self.real_updates += 1
        return True

    def snapshot(self) -> dict[str, object]:
        return {
            "candidates": sorted(rule.value for rule in self.candidates),
            "committed": None if self.committed is None else self.committed.value,
            "real_updates": self.real_updates,
        }


__all__ = ["KNOWN_RULES", "HypothesisBelief"]
