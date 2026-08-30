from __future__ import annotations

import copy
import hashlib
from typing import Any

import pytest

from switchdoor_stage7.contracts import ContractError, canonical_sha256
from switchdoor_stage7.replay import (
    _validate_decision_receipt_chain,
    _validate_first_result_receipts,
    build_current_encode_receipt,
    build_decision_receipt,
    build_five_action_prediction_receipt,
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _component(component: str) -> dict[str, str]:
    return {
        "component": component,
        "checkpoint_sha256": _sha(f"{component}-checkpoint"),
        "model_state_sha256": _sha(f"{component}-state"),
        "training_receipt_sha256": _sha(f"{component}-receipt"),
        "provenance": "registered_stage7_final_update",
    }


def _stack(*, readout: str = "v_cost") -> dict[str, Any]:
    return {
        "vjepa_checkpoint_sha256": _sha("vjepa-checkpoint"),
        "vjepa_identity_receipt_sha256": _sha("vjepa-identity"),
        "predictor": _component("p_cont"),
        "readout": _component(readout),
        "controller": "g_guard",
        "lineage_id": "lineage-0",
        "base_lineage_id": "base-0",
    }


def _chain() -> tuple[dict[str, Any], dict[str, Any]]:
    stack = _stack()
    encode = build_current_encode_receipt(
        current_real_rgb_sha256=_sha("rgb"),
        current_vjepa_latent_sha256=_sha("current-latent"),
        checkpoint_stack=stack,
    )
    prediction = build_five_action_prediction_receipt(
        current_encode_receipt=encode,
        typed_rule="same_color",
        successor_vjepa_latent_sha256_by_action=[_sha(f"successor-{index}") for index in range(5)],
        checkpoint_stack=stack,
    )
    decision = build_decision_receipt(
        five_action_prediction_receipt=prediction,
        typed_rule="same_color",
        action_scores=[5.0, 1.0, 1.0, 2.0, 9.0],
        checkpoint_stack=stack,
    )
    return stack, {
        "current_encode_receipt": encode,
        "five_action_prediction_receipt": prediction,
        "decision_receipt": decision,
    }


def _rehash(receipt: dict[str, Any]) -> None:
    payload = dict(receipt)
    payload.pop("receipt_sha256")
    receipt["receipt_sha256"] = canonical_sha256(payload)


def _self_hashed(value: dict[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["receipt_sha256"] = canonical_sha256(result)
    return result


def test_decision_receipt_chain_binds_real_rgb_stack_and_recomputes_ranking() -> None:
    stack, raw_step = _chain()
    encode, prediction, decision = _validate_decision_receipt_chain(
        raw_step=raw_step,
        current_real_rgb_sha256=_sha("rgb"),
        typed_rule="same_color",
        expected_stack=stack,
    )

    assert encode["current_vjepa_latent_sha256"] == _sha("current-latent")
    assert prediction["recursive_predicted_latent_input"] is False
    assert decision["score_orientation"] == "lower_is_better"
    assert decision["native_ranked_action_indices"] == [1, 2, 3, 0, 4]


@pytest.mark.parametrize(
    ("receipt_name", "field", "replacement"),
    (
        ("current_encode_receipt", "current_real_rgb_sha256", _sha("other-rgb")),
        ("five_action_prediction_receipt", "recursive_predicted_latent_input", True),
        ("five_action_prediction_receipt", "deployment_input_fields", ["private_state"]),
        ("decision_receipt", "checkpoint_stack_sha256", _sha("other-stack")),
        ("decision_receipt", "deployment_input_fields", ["gold_action"]),
        ("decision_receipt", "score_orientation", "higher_is_better"),
    ),
)
def test_decision_receipt_chain_rejects_rehashed_contract_tampering(
    receipt_name: str, field: str, replacement: Any
) -> None:
    stack, raw_step = _chain()
    tampered = copy.deepcopy(raw_step)
    receipt = tampered[receipt_name]
    receipt[field] = replacement
    _rehash(receipt)

    with pytest.raises(ContractError):
        _validate_decision_receipt_chain(
            raw_step=tampered,
            current_real_rgb_sha256=_sha("rgb"),
            typed_rule="same_color",
            expected_stack=stack,
        )


def test_decision_receipt_chain_rejects_score_ranking_tampering_even_if_rehashed() -> None:
    stack, raw_step = _chain()
    tampered = copy.deepcopy(raw_step)
    decision = tampered["decision_receipt"]
    decision["action_scores"] = [0.0, 1.0, 1.0, 2.0, 9.0]
    _rehash(decision)

    with pytest.raises(ContractError, match="scores, ranking"):
        _validate_decision_receipt_chain(
            raw_step=tampered,
            current_real_rgb_sha256=_sha("rgb"),
            typed_rule="same_color",
            expected_stack=stack,
        )


def test_failed_decision_keeps_five_successors_but_has_no_scores() -> None:
    stack, raw_step = _chain()
    prediction = raw_step["five_action_prediction_receipt"]
    raw_step["decision_receipt"] = build_decision_receipt(
        five_action_prediction_receipt=prediction,
        typed_rule="same_color",
        action_scores=[None, None, None, None, None],
        checkpoint_stack=stack,
    )

    _encode, _prediction, decision = _validate_decision_receipt_chain(
        raw_step=raw_step,
        current_real_rgb_sha256=_sha("rgb"),
        typed_rule="same_color",
        expected_stack=stack,
    )
    assert decision["status"] == "MODEL_OUTPUT_FAILURE"
    assert decision["native_ranked_action_indices"] == [0, 1, 2, 3, 4]


def test_replay_accepts_only_the_journal_created_first_final() -> None:
    work_key = _sha("work-key")
    trajectory = _sha("trajectory")
    claim = _self_hashed(
        {
            "schema": "switchdoor-stage7-work-claim-receipt-v1",
            "work_key_sha256": work_key,
            "claim_sequence": 0,
            "claim_state": "CLAIMED_BEFORE_MODEL_CALL",
            "claim_nonce_sha256": _sha("claim-nonce"),
        }
    )
    first = _self_hashed(
        {
            "schema": "switchdoor-stage7-first-result-receipt-v1",
            "work_key_sha256": work_key,
            "claim_receipt_sha256": claim["receipt_sha256"],
            "trajectory_sha256": trajectory,
            "final_sequence": 1,
            "artifact_state": "FIRST_FINAL",
            "access_mode": "CREATED",
            "competing_final_count": 0,
        }
    )
    _validate_first_result_receipts(
        {"claim_receipt": claim, "first_result_receipt": first},
        work_key_sha256=work_key,
        trajectory_sha256=trajectory,
    )

    tampered = copy.deepcopy(first)
    tampered["access_mode"] = "REUSED"
    _rehash(tampered)
    with pytest.raises(ContractError):
        _validate_first_result_receipts(
            {"claim_receipt": claim, "first_result_receipt": tampered},
            work_key_sha256=work_key,
            trajectory_sha256=trajectory,
        )
