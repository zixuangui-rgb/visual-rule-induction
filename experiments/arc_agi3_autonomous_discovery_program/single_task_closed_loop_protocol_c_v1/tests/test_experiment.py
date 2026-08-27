from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest
from switchdoor_ab.contracts import ContractError, TypedRule
from switchdoor_ab.experiment_b import Consequence, ExactNextControl
from switchdoor_ab.reader import FunctionReader, GroundTruthScriptedReader, ReaderTimeoutError
from switchdoor_three_level.model import SwitchMapping

import switchdoor_c.experiment as experiment_module
from switchdoor_c.artifacts import block_record, deep_validate_block_record
from switchdoor_c.config import load_config
from switchdoor_c.experiment import (
    AcquisitionReceipt,
    DecisionSource,
    InfrastructureError,
    ProtocolCArm,
    ReaderOutcome,
    TrajectoryResult,
    acquire_l1,
    acquisition_from_json,
    canonical_sha256,
    run_arm_from_acquisition,
    run_protocol_c_pair,
    trajectory_from_json,
    validate_acquisition_receipt,
    validate_trajectory_result,
)
from switchdoor_c.topology import (
    ProtocolCRunBlock,
    build_run_schedule,
    materialize_protocol_c_root,
    protocol_c_registry,
)

PROTOCOL_ID = str(load_config()["protocol_id"])
C_BINDING_ID = "b" * 64
READER_ADAPTER_SHA256 = "a" * 64
PREDICTOR_SHA256 = "c" * 64
BASE_MODEL_IDENTITY = "Qwen/Qwen3.5-9B@test-revision"
BASE_MODEL_SOURCE = "Qwen/Qwen3.5-9B"
CONFIRMATION_RUN_ID = "protocol-c-test-run"


class _ReaderTimeout:
    def generate(self, _events: Any) -> str:
        raise ReaderTimeoutError("registered test timeout")


class _InvalidPredictor:
    def predict(self, _inputs: Any) -> object:
        return object()


class _NoPlanPredictor:
    def predict(self, _inputs: Any) -> Consequence:
        return Consequence.NO_CHANGE


def _block(mapping: SwitchMapping) -> ProtocolCRunBlock:
    root_id = protocol_c_registry()[0].root_id
    return next(
        block
        for block in build_run_schedule()
        if block.root_id == root_id and block.mapping is mapping and block.model_seed == 0
    )


def _root() -> Any:
    return materialize_protocol_c_root(protocol_c_registry()[0])


@pytest.fixture(scope="module")
def exact_pairs() -> dict[
    SwitchMapping,
    tuple[ProtocolCRunBlock, AcquisitionReceipt, tuple[TrajectoryResult, TrajectoryResult]],
]:
    results = {}
    for mapping in SwitchMapping:
        block = _block(mapping)
        acquisition, trajectories = run_protocol_c_pair(
            protocol_id=PROTOCOL_ID,
            c_binding_id=C_BINDING_ID,
            root=_root(),
            mapping=mapping,
            model_seed=0,
            reader_adapter_tree_sha256=READER_ADAPTER_SHA256,
            reader=GroundTruthScriptedReader(),
            predictor=ExactNextControl(),
            predictor_checkpoint_sha256=PREDICTOR_SHA256,
        )
        results[mapping] = (block, acquisition, trajectories)
    return results


def _validate_result(
    mapping: SwitchMapping,
    acquisition: AcquisitionReceipt,
    result: TrajectoryResult,
    predictor: Any = None,
) -> None:
    validate_trajectory_result(
        protocol_id=PROTOCOL_ID,
        c_binding_id=C_BINDING_ID,
        root=_root(),
        mapping=mapping,
        model_seed=0,
        arm=ProtocolCArm(result.arm),
        acquisition=acquisition,
        result=result,
        predictor_checkpoint_sha256=PREDICTOR_SHA256,
        predictor=ExactNextControl() if predictor is None else predictor,
    )


def test_exact_predictor_and_grounded_reader_run_both_mappings_and_arms(
    exact_pairs: dict[
        SwitchMapping,
        tuple[ProtocolCRunBlock, AcquisitionReceipt, tuple[TrajectoryResult, TrajectoryResult]],
    ],
) -> None:
    for mapping, (block, acquisition, trajectories) in exact_pairs.items():
        expected_rule = (
            TypedRule.SAME_COLOR if mapping is SwitchMapping.SAME_COLOR else TypedRule.CROSS_COLOR
        )
        assert acquisition.completed_l1
        assert acquisition.reader_call.outcome == ReaderOutcome.ACCEPTED_KNOWN.value
        assert acquisition.verified_typed_rule == expected_rule.value
        assert tuple(row.arm for row in trajectories) == block.arm_order
        assert {row.arm for row in trajectories} == {
            ProtocolCArm.FULL_CARRY.value,
            ProtocolCArm.LEVEL_RESET.value,
        }

        by_arm = {row.arm: row for row in trajectories}
        full = by_arm[ProtocolCArm.FULL_CARRY.value]
        reset = by_arm[ProtocolCArm.LEVEL_RESET.value]
        assert full.completed_all_levels and reset.completed_all_levels
        assert full.primary_cost_l2_l3 == pytest.approx(1.0)
        assert full.primary_cost_l2_l3 <= reset.primary_cost_l2_l3
        assert (
            full.acquisition_sha256
            == reset.acquisition_sha256
            == canonical_sha256(acquisition.to_json())
        )
        assert any(decision.predictor_requests for decision in full.decisions)
        assert all(decision.belief == expected_rule.value for decision in full.decisions)
        assert all(not decision.predictor_requests for decision in reset.decisions)
        assert all(decision.belief == TypedRule.UNKNOWN.value for decision in reset.decisions)
        if mapping is SwitchMapping.CROSS_COLOR:
            assert reset.primary_cost_l2_l3 > full.primary_cost_l2_l3

        for row in trajectories:
            assert not row.prediction_written_to_fact
            assert not row.private_fields_seen_by_predictor
            _validate_result(mapping, acquisition, row)


@pytest.mark.parametrize(
    ("reader", "expected_outcome"),
    [
        (
            FunctionReader(
                lambda _events: json.dumps(
                    {
                        "mapping": TypedRule.UNKNOWN.value,
                        "supporting_event_ids": [],
                        "contradicting_event_ids": [],
                    }
                )
            ),
            ReaderOutcome.ACCEPTED_UNKNOWN,
        ),
        (FunctionReader(lambda _events: "not-json"), ReaderOutcome.FORMAT_ERROR),
        (_ReaderTimeout(), ReaderOutcome.TIMEOUT),
    ],
)
def test_reader_unknown_format_and_timeout_are_retained(
    reader: Any,
    expected_outcome: ReaderOutcome,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if expected_outcome is ReaderOutcome.TIMEOUT:
        timestamps = iter((0.0, 120.0))
        monkeypatch.setattr(experiment_module.time, "monotonic", lambda: next(timestamps))
    mapping = SwitchMapping.SAME_COLOR
    block = _block(mapping)
    acquisition, trajectories = run_protocol_c_pair(
        protocol_id=PROTOCOL_ID,
        c_binding_id=C_BINDING_ID,
        root=_root(),
        mapping=mapping,
        model_seed=0,
        reader_adapter_tree_sha256=READER_ADAPTER_SHA256,
        reader=reader,
        predictor=ExactNextControl(),
        predictor_checkpoint_sha256=PREDICTOR_SHA256,
    )
    assert acquisition.reader_call.outcome == expected_outcome.value
    assert acquisition.verified_typed_rule == TypedRule.UNKNOWN.value
    assert acquisition.reader_call.belief_after == TypedRule.UNKNOWN.value
    assert tuple(row.arm for row in trajectories) == block.arm_order
    assert all(len(row.levels) == 2 for row in trajectories)
    assert all(
        not decision.predictor_requests for row in trajectories for decision in row.decisions
    )
    assert trajectories[0].levels == trajectories[1].levels
    assert trajectories[0].decisions == trajectories[1].decisions
    validate_acquisition_receipt(
        protocol_id=PROTOCOL_ID,
        c_binding_id=C_BINDING_ID,
        root=_root(),
        mapping=mapping,
        model_seed=0,
        acquisition=acquisition,
    )
    for row in trajectories:
        _validate_result(mapping, acquisition, row)
    if expected_outcome is ReaderOutcome.TIMEOUT:
        early = replace(
            acquisition,
            reader_call=replace(acquisition.reader_call, elapsed_seconds=0.1),
        )
        with pytest.raises(ContractError, match="hard-deadline"):
            validate_acquisition_receipt(
                protocol_id=PROTOCOL_ID,
                c_binding_id=C_BINDING_ID,
                root=_root(),
                mapping=mapping,
                model_seed=0,
                acquisition=early,
            )


def test_reader_timeout_before_registered_deadline_is_infrastructure() -> None:
    mapping = SwitchMapping.SAME_COLOR
    with pytest.raises(InfrastructureError, match="before the registered hard deadline"):
        run_protocol_c_pair(
            protocol_id=PROTOCOL_ID,
            c_binding_id=C_BINDING_ID,
            root=_root(),
            mapping=mapping,
            model_seed=0,
            reader_adapter_tree_sha256=READER_ADAPTER_SHA256,
            reader=_ReaderTimeout(),
            predictor=ExactNextControl(),
            predictor_checkpoint_sha256=PREDICTOR_SHA256,
        )


@pytest.mark.parametrize(
    ("predictor", "request_outcome"),
    [
        (_InvalidPredictor(), "INVALID_OUTPUT"),
        (_NoPlanPredictor(), "OK"),
    ],
)
def test_predictor_invalid_and_no_plan_use_the_registered_fallback(
    exact_pairs: dict[
        SwitchMapping,
        tuple[ProtocolCRunBlock, AcquisitionReceipt, tuple[TrajectoryResult, TrajectoryResult]],
    ],
    predictor: Any,
    request_outcome: str,
) -> None:
    mapping = SwitchMapping.CROSS_COLOR
    _block_value, acquisition, _exact_rows = exact_pairs[mapping]
    result = run_arm_from_acquisition(
        protocol_id=PROTOCOL_ID,
        c_binding_id=C_BINDING_ID,
        root=_root(),
        mapping=mapping,
        model_seed=0,
        arm=ProtocolCArm.FULL_CARRY,
        acquisition=acquisition,
        predictor=predictor,
        predictor_checkpoint_sha256=PREDICTOR_SHA256,
    )
    requests = [request for decision in result.decisions for request in decision.predictor_requests]
    assert requests
    assert request_outcome in {request.outcome for request in requests}
    assert any(
        decision.route_source == DecisionSource.PREDICTOR_NO_PLAN_FALLBACK.value
        for decision in result.decisions
    )
    assert any(level.predictor_no_plan_fallback_decisions for level in result.levels)
    _validate_result(mapping, acquisition, result, predictor)


def test_raw_json_roundtrip_and_single_block_deep_replay(
    exact_pairs: dict[
        SwitchMapping,
        tuple[ProtocolCRunBlock, AcquisitionReceipt, tuple[TrajectoryResult, TrajectoryResult]],
    ],
) -> None:
    block, acquisition, trajectories = exact_pairs[SwitchMapping.CROSS_COLOR]
    acquisition_roundtrip = acquisition_from_json(
        json.loads(json.dumps(acquisition.to_json(), sort_keys=True))
    )
    trajectory_roundtrips = tuple(
        trajectory_from_json(json.loads(json.dumps(row.to_json(), sort_keys=True)))
        for row in trajectories
    )
    assert acquisition_roundtrip == acquisition
    assert trajectory_roundtrips == trajectories

    reader_runtime = {
        "device": "cpu",
        "base_model_source_record": BASE_MODEL_SOURCE,
        "base_model_identity": BASE_MODEL_IDENTITY,
        "base_model_verification_mode": "huggingface_commit",
        "base_model_verified_identity": BASE_MODEL_IDENTITY,
        "reader_adapter_tree_sha256": READER_ADAPTER_SHA256,
        "reader_prompt_sha256": "p" * 64,
        "training_mode": False,
        "requires_grad_parameter_count": 0,
        "optimizer_steps": 0,
    }
    predictor_runtime = {
        "device": "cpu",
        "training_mode": False,
        "requires_grad_parameter_count": 0,
        "optimizer_steps": 0,
    }
    record = block_record(
        block,
        acquisition_roundtrip,
        trajectory_roundtrips,
        confirmation_run_id=CONFIRMATION_RUN_ID,
        checkpoint_sha256_before=PREDICTOR_SHA256,
        checkpoint_sha256_after=PREDICTOR_SHA256,
        reader_runtime_receipt=reader_runtime,
        predictor_runtime_receipt=predictor_runtime,
    )
    serialized_record = json.loads(json.dumps(record, sort_keys=True))
    deep_validate_block_record(
        serialized_record,
        block=block,
        c_binding_id=C_BINDING_ID,
        confirmation_run_id=CONFIRMATION_RUN_ID,
        reader_adapter_tree_sha256=READER_ADAPTER_SHA256,
        reader_prompt_sha256="p" * 64,
        base_model_identity=BASE_MODEL_IDENTITY,
        base_model_source_record=BASE_MODEL_SOURCE,
        predictor_checkpoint_sha256=PREDICTOR_SHA256,
    )


def test_spoofed_root_and_receipt_tampering_fail_closed(
    exact_pairs: dict[
        SwitchMapping,
        tuple[ProtocolCRunBlock, AcquisitionReceipt, tuple[TrajectoryResult, TrajectoryResult]],
    ],
) -> None:
    mapping = SwitchMapping.CROSS_COLOR
    _block_value, acquisition, _trajectories = exact_pairs[mapping]
    spoofed_root = replace(_root(), split="forged")
    with pytest.raises(ContractError, match="frozen materialization"):
        acquire_l1(
            protocol_id=PROTOCOL_ID,
            c_binding_id=C_BINDING_ID,
            root=spoofed_root,
            mapping=mapping,
            model_seed=0,
            reader_adapter_tree_sha256=READER_ADAPTER_SHA256,
            reader=GroundTruthScriptedReader(),
        )

    wrong_rule = TypedRule.SAME_COLOR.value
    forged_belief = replace(
        acquisition,
        reader_call=replace(acquisition.reader_call, belief_after=wrong_rule),
        verified_typed_rule=wrong_rule,
    )
    with pytest.raises(ContractError, match="Reader outcome/belief"):
        validate_acquisition_receipt(
            protocol_id=PROTOCOL_ID,
            c_binding_id=C_BINDING_ID,
            root=_root(),
            mapping=mapping,
            model_seed=0,
            acquisition=forged_belief,
        )

    forged_completion = replace(acquisition, completed_l1=False)
    with pytest.raises(ContractError, match="cost/completion summary"):
        validate_acquisition_receipt(
            protocol_id=PROTOCOL_ID,
            c_binding_id=C_BINDING_ID,
            root=_root(),
            mapping=mapping,
            model_seed=0,
            acquisition=forged_completion,
        )


def test_trajectory_arm_order_tamper_fails_closed(
    exact_pairs: dict[
        SwitchMapping,
        tuple[ProtocolCRunBlock, AcquisitionReceipt, tuple[TrajectoryResult, TrajectoryResult]],
    ],
) -> None:
    mapping = SwitchMapping.CROSS_COLOR
    _block_value, acquisition, trajectories = exact_pairs[mapping]
    original = trajectories[0]
    forged = replace(original, execution_order_index=3 - original.execution_order_index)
    with pytest.raises(ContractError, match="identity differs"):
        _validate_result(mapping, acquisition, forged)


def test_frozen_predictor_must_reproduce_recorded_outputs(
    exact_pairs: dict[
        SwitchMapping,
        tuple[ProtocolCRunBlock, AcquisitionReceipt, tuple[TrajectoryResult, TrajectoryResult]],
    ],
) -> None:
    mapping = SwitchMapping.CROSS_COLOR
    _block_value, acquisition, trajectories = exact_pairs[mapping]
    full = next(row for row in trajectories if row.arm == ProtocolCArm.FULL_CARRY.value)
    with pytest.raises(ContractError, match="differs from the frozen checkpoint"):
        _validate_result(mapping, acquisition, full, _NoPlanPredictor())
