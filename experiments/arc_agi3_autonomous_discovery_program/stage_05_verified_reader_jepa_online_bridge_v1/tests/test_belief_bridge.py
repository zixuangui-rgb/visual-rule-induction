from __future__ import annotations

import copy
import json

import pytest
import torch
from switchdoor_ab.contracts import ReaderProposal, TypedRule
from switchdoor_ab.reader import FunctionReader
from torch import nn

from switchdoor_stage5.belief import (
    UNKNOWN_TOKEN,
    call_reader_once,
    exact_online_token,
    replay_shared_receipt,
)
from switchdoor_stage5.bridge import FrozenJepaDecisionBridge, route_for_token
from switchdoor_stage5.contracts import ContractError
from switchdoor_stage5.history import DELAYED_TEMPLATES, build_diagnostic_history
from switchdoor_stage5.scoring import _replay_reader_call


def _raw(proposal: ReaderProposal) -> str:
    return json.dumps(proposal.to_dict(), sort_keys=True)


def test_qwen_belief_can_change_only_through_grounded_verifier() -> None:
    history = build_diagnostic_history(DELAYED_TEMPLATES[0], "same_color")
    invented = FunctionReader(
        lambda _events: _raw(ReaderProposal(TypedRule.SAME_COLOR, ("invented",), ()))
    )
    belief, receipt = call_reader_once(
        invented,
        history.post_events,
        query_point="post_informative_interact",
        input_token_count=100,
    )
    assert belief == UNKNOWN_TOKEN
    assert receipt.outcome == "rejected"

    wrong = FunctionReader(
        lambda events: _raw(ReaderProposal(TypedRule.CROSS_COLOR, (events[-1].event_id,), ()))
    )
    belief, receipt = call_reader_once(
        wrong,
        history.post_events,
        query_point="post_informative_interact",
        input_token_count=100,
    )
    assert belief == UNKNOWN_TOKEN
    assert receipt.outcome == "rejected"

    correct = FunctionReader(
        lambda events: _raw(ReaderProposal(TypedRule.SAME_COLOR, (events[-1].event_id,), ()))
    )
    belief, receipt = call_reader_once(
        correct,
        history.post_events,
        query_point="post_informative_interact",
        input_token_count=100,
    )
    assert belief.mapping is TypedRule.SAME_COLOR
    assert belief.provenance == "qwen_verified"
    assert replay_shared_receipt(receipt, history.post_events, update_blocked=True) == UNKNOWN_TOKEN
    assert (
        replay_shared_receipt(receipt, history.post_events, update_blocked=False).mapping
        is TypedRule.SAME_COLOR
    )


def test_exact_event_rule_is_restricted_to_exact_control() -> None:
    history = build_diagnostic_history(DELAYED_TEMPLATES[0], "cross_color")
    with pytest.raises(ContractError, match="restricted"):
        exact_online_token(history.post_events, arm_id="qwen_online_verified_jepa")
    token = exact_online_token(history.post_events, arm_id="exact_online_event_jepa")
    assert token.mapping is TypedRule.CROSS_COLOR
    assert token.provenance == "exact_event"


@pytest.mark.parametrize(
    ("raw_output", "outcome"),
    [(None, "timeout"), ("{not-json", "format_error")],
)
def test_reader_null_result_receipts_have_closed_belief_semantics(
    raw_output: str | None, outcome: str
) -> None:
    receipt = {
        "raw_output": raw_output,
        "outcome": outcome,
        "proposal": None,
        "verification": None,
        "belief_before": "UNKNOWN",
        "belief_after": "UNKNOWN",
    }
    assert _replay_reader_call(receipt, ()) == (outcome, "UNKNOWN", ())

    changed = copy.deepcopy(receipt)
    changed["proposal"] = {"note": "unregistered"}
    with pytest.raises(ContractError, match="null-result semantics"):
        _replay_reader_call(changed, ())

    changed = copy.deepcopy(receipt)
    changed["belief_after"] = "same_color"
    with pytest.raises(ContractError, match="null-result semantics"):
        _replay_reader_call(changed, ())


class _Predictor(nn.Module):
    def __init__(self, route_offset: float) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(route_offset), requires_grad=False)

    def predict_next(
        self,
        current: torch.Tensor,
        actions: torch.Tensor,
        rules: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        result = current.clone()
        result[:, 0, 0] = actions.float() + rules.float() * 0.01 + self.anchor
        return result


class _Readout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return latent[:, 0, 0] + self.anchor


def _bridge() -> FrozenJepaDecisionBridge:
    return FrozenJepaDecisionBridge(
        stack_id="test_stack",
        oracle_predictor=_Predictor(0.0),
        oracle_residual_scale=1.0,
        blind_predictor=_Predictor(0.0),
        blind_residual_scale=1.0,
        readout=_Readout(),
    )


def test_unknown_is_exactly_the_paired_blind_route() -> None:
    current = torch.zeros(1, 49, 768)
    first = _bridge().decide(current, UNKNOWN_TOKEN)
    second = _bridge().decide(current, UNKNOWN_TOKEN)
    assert route_for_token(UNKNOWN_TOKEN) == ("rule_blind_jepa", 2)
    assert first.to_dict() == second.to_dict()
    assert first.predictor_route == "rule_blind_jepa"
    assert first.chosen_action_index == 4
    assert len(first.action_predictions) == 5
    assert first.prediction_written_to_fact_or_belief is False
