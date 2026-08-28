from __future__ import annotations

from copy import deepcopy

import pytest
from switchdoor_ab.contracts import ContractError
from switchdoor_ab.experiment_b import ExactNextControl

from switchdoor_stage3.experiment import (
    InfrastructureError,
    run_arm,
    run_pair,
    validate_trajectory_replay,
    validate_trajectory_shape,
)
from switchdoor_stage3.topology import build_run_schedule

BINDING = "a" * 64
CHECKPOINT = "b" * 64


class InvalidPredictor:
    def predict(self, _inputs: object) -> object:
        return object()


class ExplodingPredictor:
    def predict(self, _inputs: object) -> object:
        raise RuntimeError("infrastructure")


def _wrong_commit_block():
    return next(
        block
        for block in build_run_schedule()
        if block.initial_commit.value != block.mapping.value.upper()
    )


def test_real_pair_exercises_probe_wrong_commit_recovery_and_carry() -> None:
    block = _wrong_commit_block()
    rows = run_pair(
        scientific_binding_id=BINDING,
        block=block,
        predictor=ExactNextControl(),
        predictor_checkpoint_sha256=CHECKPOINT,
    )
    by_arm = {row["arm"]: row for row in rows}
    active = by_arm["active_multi_belief"]
    reactive = by_arm["reactive_single_commit"]
    assert active["levels"][0]["actions"] == 5
    assert reactive["levels"][0]["actions"] == 4
    assert active["levels"][0]["informative_probe_executed"]
    assert active["levels"][0]["singleton_belief_at_end"]
    assert reactive["wrong_initial_commitment"]
    assert reactive["recovered_after_wrong_commitment"]
    assert reactive["levels"][2]["actions"] == active["levels"][2]["actions"]
    assert (
        reactive["primary_total_penalized_actions"] - active["primary_total_penalized_actions"] == 4
    )
    validate_trajectory_replay(
        active,
        predictor=ExactNextControl(),
        expected_binding_id=BINDING,
        expected_checkpoint_sha256=CHECKPOINT,
    )


def test_tampered_trace_fails_deterministic_replay() -> None:
    block = _wrong_commit_block()
    arm = block.arm_order[0]
    row = run_arm(
        scientific_binding_id=BINDING,
        root_id=block.root_id,
        mapping=block.mapping,
        model_seed=block.model_seed,
        arm=arm,
        execution_order_index=1,
        predictor=ExactNextControl(),
        predictor_checkpoint_sha256=CHECKPOINT,
    )
    tampered = deepcopy(row)
    tampered["levels"][0]["traces"][0]["after_rgb_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="replay"):
        validate_trajectory_replay(
            tampered,
            predictor=ExactNextControl(),
            expected_binding_id=BINDING,
            expected_checkpoint_sha256=CHECKPOINT,
        )


def test_invalid_predictor_stays_in_row_and_runtime_exception_does_not() -> None:
    block = _wrong_commit_block()
    arm = block.arm_order[0]
    row = run_arm(
        scientific_binding_id=BINDING,
        root_id=block.root_id,
        mapping=block.mapping,
        model_seed=block.model_seed,
        arm=arm,
        execution_order_index=1,
        predictor=InvalidPredictor(),  # type: ignore[arg-type]
        predictor_checkpoint_sha256=CHECKPOINT,
    )
    validate_trajectory_shape(row)
    assert sum(level["invalid_predictor_outputs"] for level in row["levels"]) > 0
    with pytest.raises(InfrastructureError):
        run_arm(
            scientific_binding_id=BINDING,
            root_id=block.root_id,
            mapping=block.mapping,
            model_seed=block.model_seed,
            arm=arm,
            execution_order_index=1,
            predictor=ExplodingPredictor(),  # type: ignore[arg-type]
            predictor_checkpoint_sha256=CHECKPOINT,
        )


def test_missing_or_extra_shape_fields_fail_closed() -> None:
    with pytest.raises(ContractError, match="missing or extra"):
        validate_trajectory_shape({"schema": "switchdoor-stage3-trajectory-v1"})
