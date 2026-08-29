"""One-step frozen JEPA decisions over separate closed-catalog futures."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from switchdoor_ab.contracts import TypedRule
from switchdoor_stage5.belief import VerifiedRuleToken
from switchdoor_stage5.bridge import DecisionReceipt, FrozenJepaDecisionBridge
from switchdoor_three_level.model import Action

from .belief import ClosedRuleBelief
from .config import load_config
from .contracts import ContractError


@dataclass(frozen=True, slots=True)
class CandidateDecision:
    rule: str
    weight: float
    receipt: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MultiBeliefDecision:
    schema: str
    stack_id: str
    candidate_decisions: tuple[CandidateDecision, ...]
    aggregate_action_scores: tuple[float, ...] | None
    chosen_action: str | None
    model_output_status: str
    interact_predictions_disagree: bool | None
    latent_averaging: bool
    recursive_latent_rollout: bool
    prediction_written_to_fact_or_belief: bool
    optimizer_updates: int

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["candidate_decisions"] = [asdict(item) for item in self.candidate_decisions]
        value["aggregate_action_scores"] = (
            None if self.aggregate_action_scores is None else list(self.aggregate_action_scores)
        )
        return value


def _token(rule: TypedRule, belief: ClosedRuleBelief) -> VerifiedRuleToken:
    if belief.prior_stratum == "oracle":
        if belief.verified_rule is not rule:
            raise ContractError("oracle control belief lost its private singleton")
        return VerifiedRuleToken(rule, "oracle")
    if belief.verified_rule is rule:
        return VerifiedRuleToken(
            rule,
            "qwen_verified",
            belief.verified_event_ids,
            belief.verification_receipt_sha256,
        )
    # Frozen Stage 5 exposes only oracle/exact/qwen provenance values.  The
    # Stage 6 wrapper marks this call as a controlled candidate below; the rule
    # is a public hypothesis, never the private environment mapping.
    return VerifiedRuleToken(rule, "oracle")


def _scores(receipt: DecisionReceipt) -> tuple[float, ...] | None:
    if receipt.model_output_status != "ok" or len(receipt.action_predictions) != 5:
        return None
    values = tuple(item.score for item in receipt.action_predictions)
    if any(value is None or not math.isfinite(value) for value in values):
        return None
    return tuple(float(value) for value in values if value is not None)


def decide_multi_belief(
    bridge: FrozenJepaDecisionBridge,
    current_latent: torch.Tensor,
    belief: ClosedRuleBelief,
) -> MultiBeliefDecision:
    """Score each rule-conditioned future first, then aggregate scalar V2 scores."""

    candidate_rows: list[CandidateDecision] = []
    score_rows: list[tuple[float, tuple[float, ...]]] = []
    interact_hashes: list[str] = []
    for rule, weight in belief.active_candidates:
        receipt = bridge.decide(current_latent, _token(rule, belief))
        receipt_value = receipt.to_dict()
        if belief.prior_stratum == "oracle":
            receipt_value["rule_input_source"] = "private_oracle_control"
        elif belief.verified_rule is rule:
            receipt_value["rule_input_source"] = "verified_real_event"
        else:
            receipt_value["rule_input_source"] = "controlled_candidate_hypothesis"
        candidate_rows.append(CandidateDecision(rule.value, weight, receipt_value))
        values = _scores(receipt)
        if values is None:
            return MultiBeliefDecision(
                "switchdoor-stage6-multi-belief-decision-v1",
                bridge.stack_id,
                tuple(candidate_rows),
                None,
                None,
                "invalid_model_output",
                None,
                False,
                False,
                False,
                0,
            )
        score_rows.append((weight, values))
        interact = receipt.action_predictions[4].predicted_successor_sha256
        if interact is None:
            raise ContractError("valid JEPA receipt lacks the INTERACT successor identity")
        interact_hashes.append(interact)
    aggregate = tuple(
        sum(weight * values[index] for weight, values in score_rows) for index in range(5)
    )
    if any(not math.isfinite(value) for value in aggregate):
        raise ContractError("belief-weighted JEPA score is non-finite")
    action_names = tuple(load_config()["jepa"]["action_order"])
    chosen_index = max(range(5), key=lambda index: (aggregate[index], -index))
    disagreement = len(interact_hashes) > 1 and len(set(interact_hashes)) > 1
    return MultiBeliefDecision(
        "switchdoor-stage6-multi-belief-decision-v1",
        bridge.stack_id,
        tuple(candidate_rows),
        aggregate,
        str(action_names[chosen_index]),
        "ok",
        disagreement,
        False,
        False,
        False,
        0,
    )


def chosen_action(receipt: MultiBeliefDecision) -> Action | None:
    if receipt.chosen_action is None:
        return None
    try:
        return Action(receipt.chosen_action)
    except ValueError as exc:
        raise ContractError("JEPA selected an unregistered action") from exc


def conditioned_vs_blind_action_changed(
    bridge: FrozenJepaDecisionBridge,
    current_latent: torch.Tensor,
    belief: ClosedRuleBelief,
) -> bool:
    """Offline diagnostic only; never used to choose the real action."""

    conditioned = decide_multi_belief(bridge, current_latent, belief)
    blind = bridge.decide(current_latent, VerifiedRuleToken(TypedRule.UNKNOWN, "unknown"))
    return (
        conditioned.chosen_action is not None
        and blind.chosen_action is not None
        and conditioned.chosen_action != blind.chosen_action
    )


def actual_vs_blind_action_changed(
    bridge: FrozenJepaDecisionBridge,
    current_latent: torch.Tensor,
    actual: MultiBeliefDecision,
) -> bool:
    """Compare the already selected conditioned action with paired blind output."""

    blind = bridge.decide(current_latent, VerifiedRuleToken(TypedRule.UNKNOWN, "unknown"))
    return (
        actual.chosen_action is not None
        and blind.chosen_action is not None
        and actual.chosen_action != blind.chosen_action
    )


def paired_blind_receipt(
    bridge: FrozenJepaDecisionBridge, current_latent: torch.Tensor
) -> DecisionReceipt:
    """Return the frozen paired-blind diagnostic receipt for independent replay."""

    return bridge.decide(current_latent, VerifiedRuleToken(TypedRule.UNKNOWN, "unknown"))


__all__ = [
    "CandidateDecision",
    "MultiBeliefDecision",
    "actual_vs_blind_action_changed",
    "chosen_action",
    "conditioned_vs_blind_action_changed",
    "decide_multi_belief",
    "paired_blind_receipt",
]
