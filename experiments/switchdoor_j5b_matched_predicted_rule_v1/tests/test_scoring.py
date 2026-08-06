from __future__ import annotations

import math

import pytest

from visual_rule_baseline.core import RULE_BY_ID

from j5b_matched.common import ContractError, canonical_json
from j5b_matched.scoring import _bootstrap_paired, _extract_answer, _strict_result
from j5b_matched.solver import RULE_FIELDS, artifact_for_rule, solve_bundle

from .helpers import bundle_for_rule


PROFILE = {"enable_thinking": True}


def response(text: str, *, truncated: bool = False) -> dict:
    answer = _extract_answer(text, PROFILE)
    return {"raw_text": text, "answer_text": answer, "truncated": truncated}


def test_strict_parser_assigns_four_mutually_exclusive_error_classes() -> None:
    gold = RULE_BY_ID["C0"]
    exact = canonical_json(gold.public_dict())
    wrong = canonical_json(RULE_BY_ID["C3"].public_dict())

    prediction, error = _strict_result(
        response(f"private reasoning</think>{exact}"),
        gold=gold,
        profile=PROFILE,
    )
    assert prediction == gold
    assert error == "strict_json_valid_semantic_exact"

    prediction, error = _strict_result(response(wrong), gold=gold, profile=PROFILE)
    assert prediction == RULE_BY_ID["C3"]
    assert error == "strict_json_valid_semantic_wrong"

    for invalid in (
        f"Answer: {exact}",
        '{"switch_mapping":"same_color","door_response":"open_only","extra":1}',
        '{"switch_mapping":"same_color","switch_mapping":"cross_color",'
        '"door_response":"open_only"}',
    ):
        prediction, error = _strict_result(
            response(invalid), gold=gold, profile=PROFILE
        )
        assert prediction is None
        assert error == "strict_json_invalid"

    prediction, error = _strict_result(
        response(exact, truncated=True), gold=gold, profile=PROFILE
    )
    assert prediction is None
    assert error == "truncated_output"


def test_strict_parser_rejects_stored_extraction_drift() -> None:
    exact = canonical_json(RULE_BY_ID["C0"].public_dict())
    with pytest.raises(ContractError, match="answer_text"):
        _strict_result(
            {"raw_text": exact, "answer_text": "{}", "truncated": False},
            gold=RULE_BY_ID["C0"],
            profile=PROFILE,
        )


def test_paired_root_bootstrap_is_deterministic_and_preserves_direction() -> None:
    first = _bootstrap_paired([-0.25] * 8, resamples=200, seed=17)
    second = _bootstrap_paired([-0.25] * 8, resamples=200, seed=17)
    assert first == second == {
        "estimate": -0.25,
        "ci95_low": -0.25,
        "ci95_high": -0.25,
    }
    mixed = _bootstrap_paired([-1.0, 0.0, 1.0], resamples=500, seed=23)
    assert math.isclose(mixed["estimate"], 0.0, abs_tol=1e-12)
    assert mixed["ci95_low"] <= mixed["estimate"] <= mixed["ci95_high"]
    with pytest.raises(ContractError, match="at least one root"):
        _bootstrap_paired([], resamples=10, seed=1)


def test_registered_decoder_and_constant_c0_controls_have_expected_bounds() -> None:
    assert set(RULE_FIELDS) == {"C0", "C1", "C2", "C3"}
    exact = 0
    constant_c0 = 0
    for rule_id in RULE_FIELDS:
        result = solve_bundle(bundle_for_rule(rule_id))
        exact += int(result["artifact"] == artifact_for_rule(rule_id))
        constant_c0 += int(rule_id == "C0")
    assert exact / len(RULE_FIELDS) == 1.0
    assert constant_c0 / len(RULE_FIELDS) == 0.25
