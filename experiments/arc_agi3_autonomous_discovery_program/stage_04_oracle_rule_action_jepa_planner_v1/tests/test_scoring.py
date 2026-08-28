from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from switchdoor_stage4.config import LEARNED_ARMS, load_config
from switchdoor_stage4.scoring import score_results


def _fixture() -> list[dict[str, object]]:
    config = load_config()
    rows: list[dict[str, object]] = []
    for root_index in range(128):
        root = f"root_{root_index:03d}"
        for seed in config["training"]["seeds"]:
            for arm in LEARNED_ARMS:
                for context in ("red_switch_closed", "blue_switch_closed"):
                    for visual in (0, 1):
                        same_gold = 4 if context.startswith("red") else 1
                        cross_gold = 1 if context.startswith("red") else 4
                        for mapping, gold in (("same_color", same_gold), ("cross_color", cross_gold)):
                            chosen = gold if arm == "oracle_rule_jepa" else same_gold
                            rows.append(
                                {
                                    "record_type": "decision",
                                    "root_id": root,
                                    "seed": seed,
                                    "arm_id": arm,
                                    "visual_twin": visual,
                                    "mapping": mapping,
                                    "context_id": context,
                                    "gold_action_index": gold,
                                    "chosen_action_index": chosen,
                                    "real_next_ceiling_action_index": gold,
                                    "copy_current_action_index": 0,
                                    "exact_reference_action_index": gold,
                                    "scores": [float(index) for index in range(5)],
                                    "real_next_scores": [float(index) for index in range(5)],
                                    "predictor_receipts": [
                                        hashlib.sha256(
                                            f"{root}/{seed}/{arm}/{context}/{visual}/{mapping}/{index}".encode()
                                        ).hexdigest()
                                        for index in range(5)
                                    ],
                                    "five_action_successor_class_assignment": (
                                        arm == "oracle_rule_jepa"
                                    ),
                                    "mean_successor_nrmse": (
                                        0.2 if arm == "oracle_rule_jepa" else 0.8
                                    ),
                                    "copy_current_successor_nrmse": 1.0,
                                    "valid": True,
                                }
                            )
                for pair_index in range(30):
                    informative = pair_index < 4
                    rows.append(
                        {
                            "record_type": "rule_pair",
                            "root_id": root,
                            "seed": seed,
                            "arm_id": arm,
                            "pair_id": f"{root}/{pair_index}",
                            "informative": informative,
                            "strict_bidirectional_assignment": (
                                informative and arm == "oracle_rule_jepa"
                                if informative
                                else None
                            ),
                            "predicted_rule_contrast_over_residual_scale": (
                                1.0
                                if informative and arm == "oracle_rule_jepa"
                                else 0.05
                            ),
                            "true_rule_contrast_over_residual_scale": (
                                1.0 if informative else 0.0
                            ),
                            "correct_target_nrmse": (
                                0.2 if arm == "oracle_rule_jepa" else 0.8
                            ),
                            "copy_current_target_nrmse": 1.0,
                            "valid": True,
                        }
                    )
                for visual in (0, 1):
                    for mapping in ("same_color", "cross_color"):
                        rows.append(
                            {
                                "record_type": "state_pair",
                                "root_id": root,
                                "seed": seed,
                                "arm_id": arm,
                                "visual_twin": visual,
                                "mapping": mapping,
                                "door_color": "red",
                                "strict_bidirectional_assignment": True,
                                "valid": True,
                            }
                        )
            for context in ("red_switch_closed", "blue_switch_closed"):
                for visual in (0, 1):
                    for mapping in ("same_color", "cross_color"):
                        gold = 4 if (mapping == "same_color") == context.startswith("red") else 1
                        rows.append(
                            {
                                "record_type": "reference_decision",
                                "reference_id": "mean_pooled_input_matched_1nn_residual",
                                "root_id": root,
                                "seed": seed,
                                "visual_twin": visual,
                                "mapping": mapping,
                                "context_id": context,
                                "gold_action_index": gold,
                                "chosen_action_index": gold,
                                "mean_successor_nrmse": 0.4,
                                "valid": True,
                            }
                        )
    return rows


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_perfect_fixture_qualifies_and_bootstraps_roots(tmp_path: Path) -> None:
    raw = tmp_path / "raw.jsonl"
    output = tmp_path / "capsule.json"
    _write(raw, _fixture())
    capsule = score_results(raw, output, fixture_mode=True)
    assert capsule["execution_contract_valid"] is True
    assert capsule["result_state"] == "QUALIFIED_ORACLE_RULE_JEPA_BRIDGE"
    assert capsule["primary"]["oracle_rule_mean_accuracy"] == 1.0
    assert capsule["primary"]["rule_blind_mean_accuracy"] == 0.5
    assert capsule["primary"]["paired_root_bootstrap"]["roots"] == 128
    serialized = json.dumps(capsule, sort_keys=True)
    assert str(tmp_path) not in serialized
    assert "root_000" not in serialized


def test_missing_registered_row_produces_invalid_capsule(tmp_path: Path) -> None:
    rows = _fixture()
    rows.pop()
    raw = tmp_path / "raw.jsonl"
    output = tmp_path / "capsule.json"
    _write(raw, rows)
    capsule = score_results(raw, output, fixture_mode=True)
    assert capsule["execution_contract_valid"] is False
    assert capsule["result_state"] == "INVALID_EXECUTION_CONTRACT"


def test_schema_domain_errors_produce_invalid_capsule_instead_of_raising(
    tmp_path: Path,
) -> None:
    cases = []
    missing_receipts = _fixture()
    next(row for row in missing_receipts if row["record_type"] == "decision").pop(
        "predictor_receipts"
    )
    cases.append(missing_receipts)
    wrong_arm = _fixture()
    next(row for row in wrong_arm if row["record_type"] == "decision")["arm_id"] = "typo"
    cases.append(wrong_arm)
    unexpected = _fixture()
    unexpected.append({"record_type": "unexpected", "root_id": "x"})
    cases.append(unexpected)

    for index, rows in enumerate(cases):
        raw = tmp_path / f"raw_{index}.jsonl"
        output = tmp_path / f"capsule_{index}.json"
        _write(raw, rows)
        capsule = score_results(raw, output, fixture_mode=True)
        assert capsule["result_state"] == "INVALID_EXECUTION_CONTRACT"
        assert capsule["execution_contract_valid"] is False


def test_non_object_jsonl_produces_invalid_capsule(tmp_path: Path) -> None:
    raw = tmp_path / "raw.jsonl"
    output = tmp_path / "capsule.json"
    raw.write_text("[]\n", encoding="utf-8")
    capsule = score_results(raw, output, fixture_mode=True)
    assert capsule["result_state"] == "INVALID_EXECUTION_CONTRACT"
    assert "raw evaluation is not valid object-only JSONL" in capsule["validity"][
        "invalid_reasons"
    ]


def test_absolute_predictor_error_is_independent_of_value_failures(tmp_path: Path) -> None:
    rows = _fixture()
    decision = next(row for row in rows if row["record_type"] == "decision")
    decision["valid"] = False
    decision["chosen_action_index"] = None
    decision["model_error"] = "ModelOutputError"
    one_nn = next(row for row in rows if row["record_type"] == "reference_decision")
    one_nn["valid"] = False
    one_nn["chosen_action_index"] = None
    one_nn["model_error"] = "ModelOutputError"
    raw = tmp_path / "raw.jsonl"
    output = tmp_path / "capsule.json"
    _write(raw, rows)
    capsule = score_results(raw, output, fixture_mode=True)
    absolute = capsule["mandatory_support"]["absolute_successor_prediction"]
    assert absolute["status"] == "COMPLETE"
    assert absolute["oracle_rule_mean_nrmse"] == pytest.approx(0.2)
    assert absolute["improvement_vs_rule_blind"] is not None
    assert absolute["one_nn_status"] == "MODEL_OUTPUT_FAILURES_PREVENT_1NN_ERROR_ESTIMATE"
    assert absolute["one_nn_decision_mean_nrmse"] is None


def test_core_positive_but_support_incomplete_has_its_own_state(tmp_path: Path) -> None:
    rows = _fixture()
    for row in rows:
        if row["record_type"] == "state_pair" and row["arm_id"] == "oracle_rule_jepa":
            row["strict_bidirectional_assignment"] = False
    raw = tmp_path / "raw.jsonl"
    output = tmp_path / "capsule.json"
    _write(raw, rows)
    capsule = score_results(raw, output, fixture_mode=True)
    assert capsule["primary"]["paired_root_bootstrap"]["ci95_lower"] > 0
    assert (
        capsule["mandatory_support"]["decoder_free_bidirectional_rule_twin_assignment"][
            "assignment_delta"
        ]["ci95_lower"]
        > 0
    )
    assert capsule["result_state"] == "CORE_POSITIVE_PROMOTION_SUPPORT_INCOMPLETE"
