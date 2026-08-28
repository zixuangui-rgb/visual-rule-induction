from __future__ import annotations

import numpy as np
import torch
from switchdoor_stage4.contracts import ContractError as UpstreamContractError

from switchdoor_stage4b.evaluation import nearest_successor_reference
from switchdoor_stage4b.scoring import (
    _classify_result,
    _raw_record_reasons,
    crossed_bootstrap,
    score_confirmation,
)


def test_nearest_successor_reference_merges_equivalent_classes() -> None:
    true_next = torch.zeros(5, 49, 768)
    true_next[1] = 1.0
    true_next[2] = 1.0
    true_next[3] = 2.0
    true_next[4] = 3.0
    predicted = true_next.clone()
    result = nearest_successor_reference(
        predicted,
        true_next,
        ("same", "dup", "dup", "three", "four"),
        torch.tensor([4.0, 3.0, 3.0, 2.0, 1.0]),
    )
    assert result["assigned_class_indices"] == [0, 1, 1, 3, 4]
    assert result["chosen_action_index"] == 4
    assert result["privileged"] is True


def test_crossed_bootstrap_uses_roots_and_seeds() -> None:
    matrix = np.full((16, 8), 0.25)
    result = crossed_bootstrap(matrix, draws=500, seed=7, confidence_level=0.95)
    assert result["estimate"] == 0.25
    assert result["ci95_lower"] == 0.25
    assert result["ci95_upper"] == 0.25
    assert result["root_count"] == 16
    assert result["initialization_seed_count"] == 8


def test_malformed_upstream_raw_produces_invalid_capsule(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("switchdoor_stage4b.scoring.require_confirmation_dataset", lambda _root: {})
    monkeypatch.setattr(
        "switchdoor_stage4b.scoring.validate_confirmation_freeze",
        lambda _path, artifact_root: {},
    )

    def fail_read(_path):
        raise UpstreamContractError("malformed raw")

    monkeypatch.setattr("switchdoor_stage4b.scoring.read_jsonl", fail_read)
    output = tmp_path / "stage4b_confirmation_capsule.json"
    result = score_confirmation(
        tmp_path / "raw.jsonl",
        output,
        artifact_root=tmp_path,
        freeze_receipt=tmp_path / "freeze.json",
    )
    assert result["result_state"] == "INVALID_EXECUTION_CONTRACT"
    assert result["execution_contract_valid"] is False
    assert output.is_file()


def test_malformed_freeze_row_produces_invalid_capsule(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("switchdoor_stage4b.scoring.require_confirmation_dataset", lambda _root: {})

    def fail_freeze(_path, *, artifact_root):
        raise KeyError("checkpoint_path_record")

    monkeypatch.setattr("switchdoor_stage4b.scoring.validate_confirmation_freeze", fail_freeze)
    output = tmp_path / "stage4b_confirmation_capsule.json"
    result = score_confirmation(
        tmp_path / "raw.jsonl",
        output,
        artifact_root=tmp_path,
        freeze_receipt=tmp_path / "freeze.json",
    )
    assert result["result_state"] == "INVALID_EXECUTION_CONTRACT"
    assert result["execution_contract_valid"] is False


def _action_metrics() -> dict[str, float]:
    return {
        "accuracy": 0.75,
        "gold_move_accuracy": 0.70,
        "false_interact_rate_when_gold_move": 0.10,
        "gold_minus_best_other_margin": 0.20,
        "gold_minus_interact_margin": 0.30,
    }


def _raw_fixture() -> tuple[list[dict[str, object]], dict[str, object]]:
    root = "root"
    predictors = []
    for role, candidate in (("reference", "P0"), ("selected", "Pstar")):
        for arm in ("oracle_rule_jepa", "rule_blind_jepa"):
            for init_seed in range(8):
                for order_seed in range(2):
                    predictors.append(
                        {
                            "kind": "predictor",
                            "role": role,
                            "candidate_id": candidate,
                            "arm_id": arm,
                            "initialization_seed": init_seed,
                            "order_seed": order_seed,
                        }
                    )
    readouts = [
        {
            "kind": "readout",
            "role": role,
            "readout_id": readout_id,
            "model_seed": seed,
        }
        for role, readout_id in (("reference", "V0"), ("selected", "Vstar"))
        for seed in range(6)
    ]
    freeze = {
        "checkpoint_registry": [*predictors, *readouts],
        "selection_lock": {"selected_pipeline": {"optimizer_recipe": "stabilized"}},
    }
    rows: list[dict[str, object]] = []
    for readout in readouts:
        rows.append(
            {
                "record_type": "true_next_readout",
                "root_id": root,
                "readout_role": readout["role"],
                "readout_id": readout["readout_id"],
                "readout_seed": readout["model_seed"],
                "metrics": _action_metrics(),
                "model_output_failures": 0,
                "valid": True,
            }
        )
    support = {
        "informative_absolute_nrmse": 0.5,
        "informative_rule_delta_nrmse": 0.5,
        "decoder_free_rule_assignment": 0.7,
        "neutral_absolute_nrmse": 0.5,
        "neutral_false_rule_contrast": 0.1,
        "five_action_successor_assignment": 0.7,
        "state_donor_assignment": 0.7,
    }
    for predictor in predictors:
        common = {
            "root_id": root,
            "predictor_role": predictor["role"],
            "candidate_id": predictor["candidate_id"],
            "arm_id": predictor["arm_id"],
            "initialization_seed": predictor["initialization_seed"],
            "order_seed": predictor["order_seed"],
            "model_output_failures": 0,
            "valid": True,
        }
        optimizer = "registered" if predictor["role"] == "reference" else "stabilized"
        rows.append(
            {
                **common,
                "record_type": "predictor_support",
                "optimizer_recipe": optimizer,
                "metrics": dict(support),
            }
        )
        rows.append(
            {
                **common,
                "record_type": "privileged_decision",
                "metrics": {"accuracy": 0.8},
                "privileged": True,
            }
        )
        for readout in readouts:
            rows.append(
                {
                    **common,
                    "record_type": "pipeline_action",
                    "optimizer_recipe": optimizer,
                    "readout_role": readout["role"],
                    "readout_id": readout["readout_id"],
                    "readout_seed": readout["model_seed"],
                    "metrics": _action_metrics(),
                }
            )
    return rows, freeze


def test_raw_roster_rejects_unknown_keys_but_accepts_fixed_denominator_failures() -> None:
    rows, freeze = _raw_fixture()
    assert _raw_record_reasons(rows, freeze=freeze, root_ids=("root",)) == []
    rows[-1]["readout_seed"] = 999
    assert "raw confirmation contains an unregistered readout key" in _raw_record_reasons(
        rows, freeze=freeze, root_ids=("root",)
    )
    rows[-1]["readout_seed"] = 5
    rows[-1]["model_output_failures"] = 1
    rows[-1]["valid"] = False
    rows[-1]["metrics"] = {key: 0.0 for key in _action_metrics()}
    assert _raw_record_reasons(rows, freeze=freeze, root_ids=("root",)) == []


def test_model_failure_cannot_qualify_and_predictor_bridge_state_is_reachable() -> None:
    positive = {
        "readout_ok": True,
        "primary_upgrade_confirmed": True,
        "stable": True,
        "predictor_mechanism_positive": True,
        "rule_action_positive": True,
        "bridge_efficient": True,
        "model_outputs_complete": False,
    }
    assert _classify_result(positive, primary_mean_positive=True) == "VALID_NO_STABLE_UPGRADE"
    positive["model_outputs_complete"] = True
    positive["rule_action_positive"] = False
    assert (
        _classify_result(positive, primary_mean_positive=False)
        == "PREDICTOR_POSITIVE_BRIDGE_NOT_FIXED"
    )
    positive["stable"] = False
    assert _classify_result(positive, primary_mean_positive=True) == "UNSTABLE_UPGRADE"
