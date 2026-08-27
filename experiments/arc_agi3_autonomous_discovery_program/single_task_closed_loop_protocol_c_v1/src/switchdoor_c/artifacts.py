"""Mechanical conversion from detailed runner traces to scored Protocol C rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from switchdoor_ab.contracts import ContractError, TypedRule
from switchdoor_three_level.model import Action, SwitchMapping

from .config import load_config
from .experiment import (
    AcquisitionReceipt,
    DecisionSource,
    ProtocolCArm,
    ReaderOutcome,
    TrajectoryResult,
    acquisition_from_json,
    canonical_sha256,
    trajectory_from_json,
    validate_acquisition_receipt,
    validate_trajectory_result,
)
from .schemas import ACQUISITION_SCHEMA, BLOCK_SCHEMA, TRAJECTORY_SCHEMA
from .topology import ProtocolCRunBlock, materialize_protocol_c_root

_READER_OUTCOME = {
    ReaderOutcome.ACCEPTED_KNOWN.value: "accepted",
    ReaderOutcome.ACCEPTED_UNKNOWN.value: "unknown",
    ReaderOutcome.REJECTED.value: "rejected",
    ReaderOutcome.FORMAT_ERROR.value: "format_error",
    ReaderOutcome.TIMEOUT.value: "timeout",
}
_SCORING_BELIEF = {
    TypedRule.UNKNOWN.value: "unknown",
    TypedRule.SAME_COLOR.value: "same_color",
    TypedRule.CROSS_COLOR.value: "cross_color",
}


def _assert_block_identity(
    block: ProtocolCRunBlock,
    *,
    root_id: str,
    mapping: str,
    model_seed: int,
) -> None:
    if (root_id, mapping, model_seed) != (
        block.root_id,
        block.mapping.value,
        block.model_seed,
    ):
        raise ContractError("runner result identity differs from its frozen run block")


def acquisition_record(
    block: ProtocolCRunBlock,
    acquisition: AcquisitionReceipt,
) -> dict[str, Any]:
    """Bind one detailed shared L1 receipt to its frozen block identity."""

    _assert_block_identity(
        block,
        root_id=acquisition.root_id,
        mapping=acquisition.mapping,
        model_seed=acquisition.model_seed,
    )
    if acquisition.private_fields_seen_by_reader:
        raise ContractError("private fields entered the Reader input")
    if acquisition.reader_call.outcome not in _READER_OUTCOME:
        raise ContractError("Reader receipt has an unregistered outcome")
    if acquisition.reader_call.belief_after != acquisition.verified_typed_rule:
        raise ContractError("Reader receipt and verified belief differ")
    expected_known = (
        TypedRule.SAME_COLOR.value
        if block.mapping is SwitchMapping.SAME_COLOR
        else TypedRule.CROSS_COLOR.value
    )
    if acquisition.verified_typed_rule not in {TypedRule.UNKNOWN.value, expected_known}:
        raise ContractError("verified Reader belief contradicts the factual L1 event")

    return {
        "schema": ACQUISITION_SCHEMA,
        **block.to_dict(),
        "protocol_id": acquisition.protocol_id,
        "c_binding_id": acquisition.c_binding_id,
        "acquisition_id": acquisition.acquisition_id,
        "acquisition_sha256": canonical_sha256(acquisition.to_json()),
        "root_id": acquisition.root_id,
        "mapping": acquisition.mapping,
        "model_seed": acquisition.model_seed,
        "reader_adapter_tree_sha256": acquisition.reader_adapter_tree_sha256,
        "split": acquisition.split,
        "transforms": list(acquisition.transforms),
        "infrastructure_status": "COMPLETE",
        "contract_valid": True,
        "reader_outcome": _READER_OUTCOME[acquisition.reader_call.outcome],
        "verified_belief": _SCORING_BELIEF[acquisition.verified_typed_rule],
        "l1_completed": acquisition.completed_l1,
        "raw_acquisition": acquisition.to_json(),
    }


def _level_record(
    result: TrajectoryResult,
    *,
    level_index: int,
    belief_at_entry: str,
) -> dict[str, Any]:
    level = result.levels[level_index]
    decisions = tuple(
        decision for decision in result.decisions if decision.level_id == level.level_id
    )
    expected_trace_belief = {
        "unknown": TypedRule.UNKNOWN.value,
        "same_color": TypedRule.SAME_COLOR.value,
        "cross_color": TypedRule.CROSS_COLOR.value,
    }[belief_at_entry]
    if any(decision.belief != expected_trace_belief for decision in decisions):
        raise ContractError("decision trace belief differs from the registered arm intervention")
    requests = tuple(request for decision in decisions for request in decision.predictor_requests)
    if len(requests) != level.predictor_request_count:
        raise ContractError("level predictor-request summary differs from detailed decisions")
    if any(decision.prediction_written_to_fact for decision in decisions):
        raise ContractError("a predicted successor was written into the factual ledger")
    if any(decision.private_fields_seen_by_predictor for decision in decisions):
        raise ContractError("private fields entered a predictor input")

    encountered = 0
    exact = 0
    for decision in decisions:
        if (
            decision.decision_source != DecisionSource.PREDICTOR_BACKED.value
            or decision.selected_action != Action.INTERACT.value
        ):
            continue
        if not decision.predictor_requests:
            raise ContractError("predictor-backed INTERACT lacks its detailed request")
        current_request = decision.predictor_requests[0]
        event = decision.factual_event
        if event is None or current_request.outcome != "OK" or current_request.prediction is None:
            raise ContractError("executed predictor-backed INTERACT lacks a valid effect receipt")
        if current_request.serialized_input.get("switch_color") != event.get("agent_on_switch"):
            raise ContractError("executed predictor request does not match the factual switch")
        encountered += 1
        exact += int(current_request.prediction == event.get("observed_door_change"))

    expected_switch = "red" if result.mapping == SwitchMapping.SAME_COLOR.value else "blue"
    predictor_backed = sum(
        decision.decision_source == DecisionSource.PREDICTOR_BACKED.value for decision in decisions
    )
    unknown_fallback = sum(
        decision.route_source == DecisionSource.UNKNOWN_FALLBACK.value for decision in decisions
    )
    no_plan_fallback = sum(
        decision.route_source == DecisionSource.PREDICTOR_NO_PLAN_FALLBACK.value
        for decision in decisions
    )
    no_action = sum(
        decision.decision_source == DecisionSource.NO_ACTION.value for decision in decisions
    )
    if predictor_backed != level.predictor_backed_decisions:
        raise ContractError("predictor-backed decision summary differs from detailed trace")
    if unknown_fallback != level.unknown_fallback_decisions:
        raise ContractError("UNKNOWN fallback summary differs from detailed trace")
    if no_plan_fallback != level.predictor_no_plan_fallback_decisions:
        raise ContractError("predictor no-plan summary differs from detailed trace")

    return {
        "level_id": level.level_id,
        "belief_at_entry": belief_at_entry,
        "reader_call_count": 0,
        "completed": level.completed,
        "outcome": level.outcome,
        "actions": level.actions,
        "action_cap": level.action_cap,
        "oracle_actions": level.oracle_actions,
        "penalized_normalized_cost": level.penalized_normalized_cost,
        "first_effective_switch_alignment": level.first_effective_switch == expected_switch,
        "predictor_request_count": len(requests),
        "predictor_effect_encountered_count": encountered,
        "predictor_effect_exact_count": exact,
        "predictor_no_plan_fallback_count": no_plan_fallback,
        "unknown_fallback_count": unknown_fallback,
        "invalid_predictor_output_count": sum(
            request.outcome == "INVALID_OUTPUT" for request in requests
        ),
        "no_action_count": no_action,
    }


def trajectory_record(
    block: ProtocolCRunBlock,
    acquisition: Mapping[str, Any],
    result: TrajectoryResult,
    *,
    arm_order_index: int,
) -> dict[str, Any]:
    """Derive one score row from the immutable detailed trajectory trace."""

    _assert_block_identity(
        block,
        root_id=result.root_id,
        mapping=result.mapping,
        model_seed=result.model_seed,
    )
    if arm_order_index not in (1, 2) or block.arm_order[arm_order_index - 1] != result.arm:
        raise ContractError("trajectory arm differs from its frozen randomized order")
    if result.execution_order_index != arm_order_index:
        raise ContractError("detailed trajectory execution order differs from the block receipt")
    if result.c_binding_id != acquisition.get("c_binding_id"):
        raise ContractError("trajectory and shared L1 receipt use different C bindings")
    if result.acquisition_id != acquisition.get("acquisition_id"):
        raise ContractError("trajectory does not reference its shared L1 acquisition")
    if result.acquisition_sha256 != acquisition.get("acquisition_sha256"):
        raise ContractError("trajectory shared acquisition hash differs")
    if result.prediction_written_to_fact or result.private_fields_seen_by_predictor:
        raise ContractError("trajectory violates the prediction/fact or public/private firewall")
    if tuple(level.level_id for level in result.levels) != ("L2", "L3"):
        raise ContractError("trajectory must contain exactly L2 and L3 outcomes")

    belief = str(acquisition["verified_belief"]) if result.arm == "full_carry" else "unknown"
    levels = [
        _level_record(result, level_index=index, belief_at_entry=belief) for index in range(2)
    ]
    return {
        "schema": TRAJECTORY_SCHEMA,
        **block.to_dict(),
        "protocol_id": result.protocol_id,
        "c_binding_id": result.c_binding_id,
        "acquisition_id": result.acquisition_id,
        "acquisition_sha256": result.acquisition_sha256,
        "root_id": result.root_id,
        "mapping": result.mapping,
        "model_seed": result.model_seed,
        "split": result.split,
        "transforms": list(result.transforms),
        "arm": result.arm,
        "arm_order_index": arm_order_index,
        "predictor_checkpoint_sha256": result.predictor_checkpoint_sha256,
        "infrastructure_status": "COMPLETE",
        "contract_valid": True,
        "completed_all_levels": result.completed_all_levels,
        "primary_cost_l2_l3": result.primary_cost_l2_l3,
        "levels": levels,
        "raw_trajectory": result.to_json(),
    }


def block_record(
    block: ProtocolCRunBlock,
    acquisition: AcquisitionReceipt,
    trajectories: Sequence[TrajectoryResult],
    *,
    confirmation_run_id: str,
    checkpoint_sha256_before: str,
    checkpoint_sha256_after: str,
    reader_runtime_receipt: Mapping[str, Any],
    predictor_runtime_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Create the one-file atomic resume unit for a paired run block."""

    if checkpoint_sha256_before != checkpoint_sha256_after:
        raise ContractError("predictor checkpoint changed during a run block")
    if any(row.predictor_checkpoint_sha256 != checkpoint_sha256_before for row in trajectories):
        raise ContractError("trajectory predictor identity differs from the run-block checkpoint")
    frozen_runtime = {
        "training_mode": False,
        "requires_grad_parameter_count": 0,
        "optimizer_steps": 0,
    }
    for label, receipt in (
        ("Reader", reader_runtime_receipt),
        ("predictor", predictor_runtime_receipt),
    ):
        if any(receipt.get(field) != expected for field, expected in frozen_runtime.items()):
            raise ContractError(f"{label} runtime receipt is not frozen evaluation")
    if reader_runtime_receipt.get("reader_adapter_tree_sha256") != (
        acquisition.reader_adapter_tree_sha256
    ):
        raise ContractError("Reader load receipt and acquisition adapter identity differ")
    if not reader_runtime_receipt.get("base_model_identity") or not reader_runtime_receipt.get(
        "base_model_source_record"
    ):
        raise ContractError("Reader load receipt lacks base-model provenance")
    if reader_runtime_receipt.get("base_model_verified_identity") != reader_runtime_receipt.get(
        "base_model_identity"
    ) or reader_runtime_receipt.get("base_model_verification_mode") not in {
        "huggingface_commit",
        "local_tree_sha256",
    }:
        raise ContractError("Reader load receipt lacks mechanical base-model verification")
    by_arm = {row.arm: row for row in trajectories}
    if set(by_arm) != set(block.arm_order) or len(trajectories) != 2:
        raise ContractError("run block does not contain exactly the two registered arms")
    acquisition_row = acquisition_record(block, acquisition)
    trajectory_rows = [
        trajectory_record(
            block,
            acquisition_row,
            by_arm[arm],
            arm_order_index=index,
        )
        for index, arm in enumerate(block.arm_order, start=1)
    ]
    return {
        "schema": BLOCK_SCHEMA,
        "confirmation_run_id": confirmation_run_id,
        "c_binding_id": acquisition.c_binding_id,
        "block": block.to_dict(),
        "predictor_checkpoint_sha256_before": checkpoint_sha256_before,
        "predictor_checkpoint_sha256_after": checkpoint_sha256_after,
        "reader_runtime_receipt": dict(reader_runtime_receipt),
        "predictor_runtime_receipt": dict(predictor_runtime_receipt),
        "acquisition": acquisition_row,
        "trajectories": trajectory_rows,
    }


def validate_block_record(
    value: Mapping[str, Any],
    *,
    block: ProtocolCRunBlock,
    c_binding_id: str,
    confirmation_run_id: str,
    reader_adapter_tree_sha256: str,
    reader_prompt_sha256: str,
    base_model_identity: str,
    base_model_source_record: str,
    predictor_checkpoint_sha256: str,
) -> None:
    """Fail closed before accepting a pre-existing atomic block during resume."""

    if value.get("schema") != BLOCK_SCHEMA:
        raise ContractError("resume block has the wrong schema")
    if value.get("block") != block.to_dict():
        raise ContractError("resume block differs from the frozen schedule")
    checks = {
        "c_binding_id": c_binding_id,
        "confirmation_run_id": confirmation_run_id,
        "predictor_checkpoint_sha256_before": predictor_checkpoint_sha256,
        "predictor_checkpoint_sha256_after": predictor_checkpoint_sha256,
    }
    if any(value.get(field) != expected for field, expected in checks.items()):
        raise ContractError("resume block differs from its frozen run/checkpoint binding")
    acquisition = value.get("acquisition")
    trajectories = value.get("trajectories")
    if not isinstance(acquisition, Mapping) or not isinstance(trajectories, list):
        raise ContractError("resume block lacks acquisition or trajectory rows")
    for label in ("reader_runtime_receipt", "predictor_runtime_receipt"):
        receipt = value.get(label)
        if not isinstance(receipt, Mapping) or any(
            receipt.get(field) != expected
            for field, expected in {
                "training_mode": False,
                "requires_grad_parameter_count": 0,
                "optimizer_steps": 0,
            }.items()
        ):
            raise ContractError(f"resume block has an invalid {label}")
    reader_runtime = value["reader_runtime_receipt"]
    assert isinstance(reader_runtime, Mapping)
    if reader_runtime.get("reader_adapter_tree_sha256") != reader_adapter_tree_sha256:
        raise ContractError("resume block Reader load receipt differs from the frozen adapter")
    if reader_runtime.get("reader_prompt_sha256") != reader_prompt_sha256:
        raise ContractError("resume block Reader load receipt differs from the frozen prompt")
    expected_base_mode = (
        "local_tree_sha256" if base_model_identity.startswith("sha256:") else "huggingface_commit"
    )
    if (
        reader_runtime.get("base_model_identity") != base_model_identity
        or reader_runtime.get("base_model_source_record") != base_model_source_record
        or reader_runtime.get("base_model_verified_identity") != base_model_identity
        or reader_runtime.get("base_model_verification_mode") != expected_base_mode
    ):
        raise ContractError("resume block Reader load receipt differs from the frozen base model")
    if (
        acquisition.get("block_id") != block.block_id
        or acquisition.get("reader_adapter_tree_sha256") != reader_adapter_tree_sha256
        or len(trajectories) != 2
    ):
        raise ContractError("resume block denominator is incomplete")
    if [row.get("arm") for row in trajectories if isinstance(row, Mapping)] != list(
        block.arm_order
    ):
        raise ContractError("resume block arm order differs from the frozen schedule")
    if any(
        not isinstance(row, Mapping)
        or row.get("block_id") != block.block_id
        or row.get("c_binding_id") != c_binding_id
        or row.get("acquisition_sha256") != acquisition.get("acquisition_sha256")
        or row.get("predictor_checkpoint_sha256") != predictor_checkpoint_sha256
        for row in trajectories
    ):
        raise ContractError("resume trajectories are not bound to their shared acquisition")


def deep_validate_block_record(
    value: Mapping[str, Any],
    *,
    block: ProtocolCRunBlock,
    c_binding_id: str,
    confirmation_run_id: str,
    reader_adapter_tree_sha256: str,
    reader_prompt_sha256: str,
    base_model_identity: str,
    base_model_source_record: str,
    predictor_checkpoint_sha256: str,
) -> None:
    """Replay a resume block from raw JSON before it is skipped or aggregated."""

    validate_block_record(
        value,
        block=block,
        c_binding_id=c_binding_id,
        confirmation_run_id=confirmation_run_id,
        reader_adapter_tree_sha256=reader_adapter_tree_sha256,
        reader_prompt_sha256=reader_prompt_sha256,
        base_model_identity=base_model_identity,
        base_model_source_record=base_model_source_record,
        predictor_checkpoint_sha256=predictor_checkpoint_sha256,
    )
    acquisition_row = value["acquisition"]
    trajectory_rows = value["trajectories"]
    assert isinstance(acquisition_row, Mapping) and isinstance(trajectory_rows, list)
    acquisition = acquisition_from_json(acquisition_row["raw_acquisition"])
    protocol_id = load_config()["protocol_id"]
    root = materialize_protocol_c_root(block.root_id)
    validate_acquisition_receipt(
        protocol_id=protocol_id,
        c_binding_id=c_binding_id,
        root=root,
        mapping=block.mapping,
        model_seed=block.model_seed,
        acquisition=acquisition,
    )
    derived_acquisition = acquisition_record(block, acquisition)
    if canonical_sha256(derived_acquisition) != canonical_sha256(acquisition_row):
        raise ContractError("resume acquisition differs from its replay-derived record")
    for order_index, row in enumerate(trajectory_rows, start=1):
        if not isinstance(row, Mapping):
            raise ContractError("resume trajectory row is not an object")
        result = trajectory_from_json(row["raw_trajectory"])
        validate_trajectory_result(
            protocol_id=protocol_id,
            c_binding_id=c_binding_id,
            root=root,
            mapping=block.mapping,
            model_seed=block.model_seed,
            arm=ProtocolCArm(block.arm_order[order_index - 1]),
            acquisition=acquisition,
            result=result,
            predictor_checkpoint_sha256=predictor_checkpoint_sha256,
        )
        derived = trajectory_record(
            block,
            acquisition_row,
            result,
            arm_order_index=order_index,
        )
        if canonical_sha256(derived) != canonical_sha256(row):
            raise ContractError("resume trajectory differs from its replay-derived record")


__all__ = [
    "BLOCK_SCHEMA",
    "acquisition_record",
    "block_record",
    "deep_validate_block_record",
    "trajectory_record",
    "validate_block_record",
]
