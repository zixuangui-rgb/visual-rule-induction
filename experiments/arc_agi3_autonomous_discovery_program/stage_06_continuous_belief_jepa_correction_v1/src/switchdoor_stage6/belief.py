"""Closed-catalog belief state; verified facts and planning commitments stay distinct."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from switchdoor_ab.contracts import TypedRule
from switchdoor_stage5.belief import VerifiedRuleToken

from .contracts import ContractError

CANDIDATES = (TypedRule.SAME_COLOR, TypedRule.CROSS_COLOR)


@dataclass(frozen=True, slots=True)
class ClosedRuleBelief:
    """Controlled two-rule planning belief, not an LLM probability distribution."""

    prior_stratum: str
    weights: tuple[float, float]
    provisional_top: TypedRule
    verified_rule: TypedRule | None = None
    verified_event_ids: tuple[str, ...] = ()
    verification_receipt_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.prior_stratum not in {"uniform", "skew", "oracle"}:
            raise ContractError("unregistered belief stratum")
        if self.provisional_top not in CANDIDATES:
            raise ContractError("provisional top must be a catalog rule")
        if (
            len(self.weights) != 2
            or any(value < 0 or value > 1 for value in self.weights)
            or abs(sum(self.weights) - 1.0) > 1e-12
        ):
            raise ContractError("belief weights must be a normalized two-candidate vector")
        if self.verified_rule is not None and self.verified_rule not in CANDIDATES:
            raise ContractError("verified rule must be a catalog rule")
        if self.verified_rule is None and (
            self.verified_event_ids or self.verification_receipt_sha256 is not None
        ):
            raise ContractError("unverified belief cannot carry verification provenance")
        if self.verified_rule is not None and not self.verified_event_ids:
            raise ContractError("verified belief requires at least one real supporting event")

    @classmethod
    def controlled(cls, *, prior_stratum: str, top_rule: TypedRule) -> ClosedRuleBelief:
        if prior_stratum == "uniform":
            weights = (0.5, 0.5)
        elif prior_stratum == "skew":
            weights = (2 / 3, 1 / 3) if top_rule is CANDIDATES[0] else (1 / 3, 2 / 3)
        else:
            raise ContractError("controlled belief must be uniform or skew")
        return cls(prior_stratum, weights, top_rule)

    @classmethod
    def oracle(cls, rule: TypedRule) -> ClosedRuleBelief:
        if rule not in CANDIDATES:
            raise ContractError("oracle belief requires a known catalog rule")
        weights = (1.0, 0.0) if rule is CANDIDATES[0] else (0.0, 1.0)
        return cls("oracle", weights, rule, rule, ("PRIVATE_ORACLE_CONTROL",), None)

    @property
    def active_candidates(self) -> tuple[tuple[TypedRule, float], ...]:
        if self.verified_rule is not None:
            return ((self.verified_rule, 1.0),)
        return tuple(
            (candidate, weight)
            for candidate, weight in zip(CANDIDATES, self.weights, strict=True)
            if weight > 0
        )

    @property
    def planning_rule(self) -> TypedRule:
        return self.verified_rule or self.provisional_top

    def apply_verified_token(
        self,
        token: VerifiedRuleToken,
        *,
        real_event_ids: frozenset[str],
        update_blocked: bool,
    ) -> ClosedRuleBelief:
        """Collapse only from a verifier-accepted token grounded in the real ledger."""

        if update_blocked or token.mapping is TypedRule.UNKNOWN:
            return self
        if token.mapping not in CANDIDATES or token.provenance != "qwen_verified":
            raise ContractError("online update requires a qwen_verified catalog token")
        supporting = tuple(token.supporting_event_ids)
        if not supporting or not set(supporting) <= real_event_ids:
            raise ContractError("verified belief cites a non-factual event")
        if token.query_receipt_sha256 is None:
            raise ContractError("verified belief lacks its Reader receipt identity")
        if self.verified_rule is not None and self.verified_rule is not token.mapping:
            raise ContractError("a later Reader result conflicts with verified real evidence")
        weights = (1.0, 0.0) if token.mapping is CANDIDATES[0] else (0.0, 1.0)
        return ClosedRuleBelief(
            self.prior_stratum,
            weights,
            self.provisional_top,
            token.mapping,
            supporting,
            token.query_receipt_sha256,
        )

    def snapshot(self) -> dict[str, Any]:
        value = asdict(self)
        value["provisional_top"] = self.provisional_top.value
        value["verified_rule"] = None if self.verified_rule is None else self.verified_rule.value
        value["weights"] = {
            CANDIDATES[0].value: self.weights[0],
            CANDIDATES[1].value: self.weights[1],
        }
        value["verified_event_ids"] = list(self.verified_event_ids)
        return value


__all__ = ["CANDIDATES", "ClosedRuleBelief"]
