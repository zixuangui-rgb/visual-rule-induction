from __future__ import annotations

from copy import deepcopy

import pytest
from switchdoor_ab.contracts import ContractError
from switchdoor_ab.experiment_b import ExactNextControl

import switchdoor_stage3.scoring as scoring_module
from switchdoor_stage3.binding import file_sha256
from switchdoor_stage3.capsule import build_decision_capsule, write_decision_capsule
from switchdoor_stage3.config import load_config, scientific_config_sha256
from switchdoor_stage3.scoring import Stage3ScoringError, score_stage3
from switchdoor_stage3.topology import ARMS, build_run_schedule

BINDING = "a" * 64
CHECKPOINTS = {0: "0" * 64, 1: "1" * 64, 2: "2" * 64}


def _synthetic_rows(delta_mode: str = "positive") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for block in build_run_schedule():
        wrong = block.initial_commit.value != block.mapping.value.upper()
        for order, arm in enumerate(block.arm_order, start=1):
            active_cost = 30
            if delta_mode == "positive":
                cost = active_cost if arm == ARMS[0] else active_cost + (4 if wrong else -1)
            elif delta_mode == "zero":
                cost = active_cost
            else:
                cost = active_cost if arm == ARMS[0] else active_cost - 1
            levels = [
                {
                    "level_id": name,
                    "completed": True,
                    "outcome": "WIN",
                    "actions": cost if index == 0 else 0,
                    "action_cap": 100,
                    "oracle_actions": 10,
                    "penalized_actions": cost if index == 0 else 0,
                    "normalized_cost": cost / 10 if index == 0 else 0.0,
                    "informative_probe_executed": arm == ARMS[0] and index == 0,
                    "probe_assessment": None,
                    "singleton_belief_at_end": True,
                    "predictor_requests": 0,
                    "invalid_predictor_outputs": 0,
                    "fallback_decisions": 0,
                    "traces": [],
                }
                for index, name in enumerate(("diagnostic", "execution_1", "execution_2"))
            ]
            rows.append(
                {
                    "root_id": block.root_id,
                    "mapping": block.mapping.value,
                    "model_seed": block.model_seed,
                    "arm": arm,
                    "initial_commit": block.initial_commit.value,
                    "primary_total_penalized_actions": cost,
                    "secondary_oracle_normalized_cost": cost / 30,
                    "completed_episode": True,
                    "wrong_initial_commitment": arm == ARMS[1] and wrong,
                    "recovered_after_wrong_commitment": arm == ARMS[1] and wrong,
                    "levels": levels,
                }
            )
    return rows


def _score(monkeypatch: pytest.MonkeyPatch, mode: str = "positive") -> dict[str, object]:
    rows = _synthetic_rows(mode)
    monkeypatch.setattr(
        scoring_module,
        "_validate_and_replay_rows",
        lambda *_args, **_kwargs: rows,
    )
    return score_stage3(
        rows,
        predictors={0: ExactNextControl(), 1: ExactNextControl(), 2: ExactNextControl()},
        checkpoint_sha256_by_seed=CHECKPOINTS,
        scientific_binding_id=BINDING,
        root_manifest_sha256="b" * 64,
        optimizer_updates=0,
    )


def test_root_first_score_and_decision_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    score = _score(monkeypatch)
    assert score["primary"]["mean_paired_difference"] == 1.5
    assert score["primary"]["ci95"] == [1.5, 1.5]
    assert score["decision"]["interpretation"] == "QUALIFIED_ACTIVE_RULE_DISAMBIGUATION"
    assert score["mechanism"]["reactive_wrong_commitment_rows"] == 96
    assert score["denominator"]["trajectory_rows"] == 384


@pytest.mark.parametrize(
    ("mode", "interpretation"),
    [("zero", "VALID_NEGATIVE"), ("negative", "VALID_NEGATIVE")],
)
def test_zero_and_negative_results_remain_valid(
    monkeypatch: pytest.MonkeyPatch, mode: str, interpretation: str
) -> None:
    score = _score(monkeypatch, mode)
    assert score["status"] == "STAGE3_SCORED"
    assert score["decision"]["interpretation"] == interpretation
    assert not score["decision"]["registered_support_rule_satisfied"]


def test_missing_denominator_fails_before_any_replay() -> None:
    with pytest.raises(Stage3ScoringError, match="denominator"):
        scoring_module._validate_and_replay_rows(
            [],
            predictors={0: ExactNextControl(), 1: ExactNextControl(), 2: ExactNextControl()},
            checkpoint_sha256_by_seed=CHECKPOINTS,
            scientific_binding_id=BINDING,
        )


def test_nonzero_optimizer_updates_fail_before_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _synthetic_rows()
    monkeypatch.setattr(
        scoring_module,
        "_validate_and_replay_rows",
        lambda *_args, **_kwargs: pytest.fail("replay must not start"),
    )
    with pytest.raises(Stage3ScoringError, match="zero optimizer updates"):
        score_stage3(
            rows,
            predictors={
                0: ExactNextControl(),
                1: ExactNextControl(),
                2: ExactNextControl(),
            },
            checkpoint_sha256_by_seed=CHECKPOINTS,
            scientific_binding_id=BINDING,
            root_manifest_sha256="b" * 64,
            optimizer_updates=1,
        )


def _freeze_for(score: dict[str, object]) -> dict[str, object]:
    payload = {
        "protocol_id": load_config()["protocol_id"],
        "run_nonce": "registered-nonce",
        "source_revision": "deadbeef",
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_implementation_sha256": "c" * 64,
        "root_manifest_sha256": score["root_manifest_sha256"],
        "run_schedule_sha256": score["run_schedule_sha256"],
        "b_manifest_sha256": "d" * 64,
        "b_raw_predictions_sha256": "e" * 64,
        "predictor_checkpoint_sha256_by_seed": score["predictor_checkpoint_sha256_by_seed"],
    }
    return {
        "scientific_binding_id": BINDING,
        "binding_payload": payload,
    }


def test_capsule_is_small_canonical_aggregate_and_idempotent(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    score = _score(monkeypatch)
    freeze = _freeze_for(score)
    capsule = build_decision_capsule(
        freeze,
        score,
        execution_receipt_sha256="f" * 64,
        essential_artifact_manifest_sha256="1" * 64,
    )
    assert capsule["evidence_scope"] == {
        "raw_artifacts_retained_on_server": True,
        "server_internal_deep_replay": True,
        "independent_local_replay": False,
    }
    serialized = str(capsule)
    for forbidden in ("rgb_frame", "traces", "prompt", "/server/"):
        assert forbidden not in serialized
    path = tmp_path / "stage3_decision_capsule.json"
    first = write_decision_capsule(path, capsule)
    assert first == file_sha256(path)
    assert write_decision_capsule(path, capsule) == first
    changed = deepcopy(capsule)
    changed["status"] = "FORGED"
    with pytest.raises(ContractError, match="overwrite"):
        write_decision_capsule(path, changed)


def test_capsule_rejects_identity_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    score = _score(monkeypatch)
    freeze = _freeze_for(score)
    score["run_schedule_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="identity"):
        build_decision_capsule(
            freeze,
            score,
            execution_receipt_sha256="f" * 64,
            essential_artifact_manifest_sha256="1" * 64,
        )
