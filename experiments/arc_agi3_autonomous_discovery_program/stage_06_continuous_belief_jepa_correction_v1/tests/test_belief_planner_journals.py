from __future__ import annotations

import hashlib
import json

import pytest
import torch
from switchdoor_ab.contracts import TypedRule
from switchdoor_stage5.belief import VerifiedRuleToken
from switchdoor_stage5.bridge import ActionPredictionReceipt, DecisionReceipt

from switchdoor_stage6.belief import ClosedRuleBelief
from switchdoor_stage6.contracts import ContractError
from switchdoor_stage6.journals import DecisionJournal
from switchdoor_stage6.planner import (
    actual_vs_blind_action_changed,
    decide_multi_belief,
    paired_blind_receipt,
)


def _verified(rule: TypedRule, event_id: str, receipt: str = "a" * 64) -> VerifiedRuleToken:
    return VerifiedRuleToken(rule, "qwen_verified", (event_id,), receipt)


def test_belief_update_requires_real_grounding_and_blocked_arm_stays_unchanged() -> None:
    belief = ClosedRuleBelief.controlled(prior_stratum="skew", top_rule=TypedRule.CROSS_COLOR)
    token = _verified(TypedRule.SAME_COLOR, "real-event")

    with pytest.raises(ContractError, match="non-factual"):
        belief.apply_verified_token(
            token,
            real_event_ids=frozenset({"different-real-event"}),
            update_blocked=False,
        )

    assert (
        belief.apply_verified_token(
            token,
            real_event_ids=frozenset({"real-event"}),
            update_blocked=True,
        )
        is belief
    )
    updated = belief.apply_verified_token(
        token,
        real_event_ids=frozenset({"real-event"}),
        update_blocked=False,
    )
    assert updated.verified_rule is TypedRule.SAME_COLOR
    assert updated.active_candidates == ((TypedRule.SAME_COLOR, 1.0),)
    assert updated.verified_event_ids == ("real-event",)
    assert updated.verification_receipt_sha256 == "a" * 64


def test_belief_rejects_conflicting_later_verified_result() -> None:
    initial = ClosedRuleBelief.controlled(prior_stratum="uniform", top_rule=TypedRule.SAME_COLOR)
    grounded = initial.apply_verified_token(
        _verified(TypedRule.SAME_COLOR, "same-event"),
        real_event_ids=frozenset({"same-event"}),
        update_blocked=False,
    )
    with pytest.raises(ContractError, match="conflicts"):
        grounded.apply_verified_token(
            _verified(TypedRule.CROSS_COLOR, "cross-event", "b" * 64),
            real_event_ids=frozenset({"same-event", "cross-event"}),
            update_blocked=False,
        )


class _ReceiptBridge:
    stack_id = "test-lineage"

    def __init__(self) -> None:
        self.calls: list[tuple[TypedRule, int]] = []

    @staticmethod
    def _scores(rule: TypedRule) -> tuple[float, ...]:
        if rule is TypedRule.SAME_COLOR:
            return (1.0, 0.0, 0.0, 0.0, 0.0)
        if rule is TypedRule.CROSS_COLOR:
            return (0.0, 3.0, 0.0, 0.0, 0.0)
        return (0.0, 0.0, 4.0, 0.0, 0.0)

    def decide(self, current_latent: torch.Tensor, token: VerifiedRuleToken) -> DecisionReceipt:
        self.calls.append((token.mapping, id(current_latent)))
        scores = self._scores(token.mapping)
        chosen = max(range(5), key=lambda index: (scores[index], -index))
        actions = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
        route = "rule_blind_jepa" if token.mapping is TypedRule.UNKNOWN else "oracle_rule_jepa"
        predictions = tuple(
            ActionPredictionReceipt(
                action_index=index,
                action=action,
                predicted_successor_sha256=hashlib.sha256(
                    f"{token.mapping.value}:{action}".encode()
                ).hexdigest(),
                score=scores[index],
            )
            for index, action in enumerate(actions)
        )
        return DecisionReceipt(
            schema="switchdoor-stage5-jepa-decision-v1",
            stack_id=self.stack_id,
            predictor_route=route,
            rule_input=token.mapping.value,
            rule_input_source=token.provenance,
            chosen_action_index=chosen,
            chosen_action=actions[chosen],
            action_predictions=predictions,
            model_output_status="ok",
            optimizer_updates=0,
            prediction_written_to_fact_or_belief=False,
        )


class _InvalidBlindBridge(_ReceiptBridge):
    def decide(self, current_latent: torch.Tensor, token: VerifiedRuleToken) -> DecisionReceipt:
        receipt = super().decide(current_latent, token)
        if token.mapping is not TypedRule.UNKNOWN:
            return receipt
        return DecisionReceipt(
            schema=receipt.schema,
            stack_id=receipt.stack_id,
            predictor_route=receipt.predictor_route,
            rule_input=receipt.rule_input,
            rule_input_source=receipt.rule_input_source,
            chosen_action_index=None,
            chosen_action=None,
            action_predictions=tuple(
                ActionPredictionReceipt(index, item.action, None, None)
                for index, item in enumerate(receipt.action_predictions)
            ),
            model_output_status="invalid_model_output",
            optimizer_updates=0,
            prediction_written_to_fact_or_belief=False,
        )


def test_multi_belief_scores_separate_candidate_futures_then_weights_scalars() -> None:
    bridge = _ReceiptBridge()
    current = torch.zeros(1, 49, 768)
    belief = ClosedRuleBelief.controlled(prior_stratum="uniform", top_rule=TypedRule.SAME_COLOR)

    decision = decide_multi_belief(bridge, current, belief)  # type: ignore[arg-type]

    assert [row.rule for row in decision.candidate_decisions] == [
        "SAME_COLOR",
        "CROSS_COLOR",
    ]
    assert decision.aggregate_action_scores == pytest.approx((0.5, 1.5, 0.0, 0.0, 0.0))
    assert decision.chosen_action == "MOVE_DOWN"
    assert decision.interact_predictions_disagree is True
    assert decision.latent_averaging is False
    assert decision.recursive_latent_rollout is False
    assert [rule for rule, _identity in bridge.calls] == [
        TypedRule.SAME_COLOR,
        TypedRule.CROSS_COLOR,
    ]
    assert {identity for _rule, identity in bridge.calls} == {id(current)}

    blind = paired_blind_receipt(bridge, current)  # type: ignore[arg-type]
    assert blind.rule_input == "UNKNOWN"
    assert blind.predictor_route == "rule_blind_jepa"
    assert actual_vs_blind_action_changed(bridge, current, decision) is True  # type: ignore[arg-type]

    invalid_blind = _InvalidBlindBridge()
    assert (
        actual_vs_blind_action_changed(invalid_blind, current, decision)  # type: ignore[arg-type]
        is False
    )


def test_decision_journal_reuses_first_durable_result(tmp_path) -> None:
    journal = DecisionJournal(tmp_path / "decisions")
    key = {"block": "b1", "arm": "online", "step": 1}
    first = {
        "action": "MOVE_UP",
        "decision_source": "PUBLIC_GEOMETRY",
        "decision_reason": "VISIBLE_GOAL_ROUTE",
        "decision_receipt": None,
        "blind_decision_receipt": None,
        "conditioned_vs_blind_action_changed": False,
    }
    later = {**first, "action": "MOVE_DOWN"}

    assert journal.resolve(key, first) == first
    assert journal.resolve(key, later) == first
    assert journal.lookup(key) == first
    assert len(list((tmp_path / "decisions").glob("*.json"))) == 1

    leaf_path = next((tmp_path / "decisions").glob("*.json"))
    corrupted = json.loads(leaf_path.read_text(encoding="utf-8"))
    corrupted["schema"] = "unregistered"
    leaf_path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ContractError, match="identity collision"):
        journal.lookup(key)
