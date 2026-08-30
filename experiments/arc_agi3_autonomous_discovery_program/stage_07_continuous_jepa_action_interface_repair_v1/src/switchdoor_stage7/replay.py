"""Exact, server-internal replay for Stage 7 development and confirmation.

Raw traces are replayed against the bound physical environment one action at a
time.  Aggregate endpoints, counts, caps, controller behavior, and audit bits
are always recomputed; execution-side summaries are never trusted.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any, Literal

from switchdoor_stage4.topology import shortest_distance
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb

from .binding import validate_scientific_freeze
from .config import load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_sha256
from .controller import RealHistoryGuard, RealTransition
from .design import (
    confirmation_schedule_manifest,
    development_schedule_manifest,
)
from .journals import (
    validate_trajectory_claim_receipt,
    validate_trajectory_first_result_receipt,
)
from .population import (
    audit_confirmation_population,
    audit_population,
    get_root,
    materialize_pair_root,
    population_manifest,
)
from .scoring import EXECUTION_AUDIT_FIELDS, validate_confirmation_rows
from .selection import registered_recipes, validate_development_rows, validate_selection_lock
from .training import PREDICTOR_INPUT_FIELDS, READOUT_INPUT_FIELDS
from .training_receipt import derive_checkpoint_stack_manifest

Phase = Literal["development", "confirmation"]

RAW_EPISODE_SCHEMA = "switchdoor-stage7-raw-episode-trace-v1"
REPLAY_RECEIPT_SCHEMA = "switchdoor-stage7-episode-replay-receipt-v2"
DEVELOPMENT_EXECUTION_AUDIT_SCHEMA = "switchdoor-stage7-development-execution-audit-v1"
CURRENT_ENCODE_RECEIPT_SCHEMA = "switchdoor-stage7-current-encode-receipt-v1"
FIVE_ACTION_PREDICTION_RECEIPT_SCHEMA = "switchdoor-stage7-five-action-prediction-receipt-v1"
DECISION_RECEIPT_SCHEMA = "switchdoor-stage7-decision-receipt-v1"

DEVELOPMENT_EXECUTION_AUDIT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "scientific_freeze_sha256",
    "development_schedule_sha256",
    "development_rows_sha256",
    "development_rows_expected_observed",
    "replayed_rows_expected_observed",
    "training_receipt_sha256_set",
    "registered_roster_replayed",
    "training_development_disjoint_replayed",
    "continuous_every_nonterminal_state_interface_replayed",
    "frozen_component_binding_replayed",
    "d4_assignment_replayed",
    "registered_action_caps_replayed",
    "one_independent_engine_clone_per_arm_replayed",
    "real_history_guard_replayed",
    "no_recursive_predicted_latent_replayed",
    "private_input_firewall_replayed",
    "model_failure_rows_retained",
    "first_result_semantics_replayed",
}

RAW_STEP_FIELDS = {
    "level_id",
    "level_step_index",
    "before_real_rgb_sha256",
    "current_encoded_real_rgb_sha256",
    "current_encode_receipt",
    "candidate_action_indices",
    "five_action_prediction_receipt",
    "native_ranked_action_indices",
    "selected_action_index",
    "after_real_rgb_sha256",
    "typed_rule",
    "model_output_failure",
    "fallback_action_used",
    "guard_decision",
    "guard_intervention",
    "predicted_value_used_as_observation",
    "private_forbidden_input_fields",
    "decision_receipt",
}

CURRENT_ENCODE_RECEIPT_FIELDS = {
    "schema",
    "status",
    "current_real_rgb_sha256",
    "current_vjepa_latent_sha256",
    "checkpoint_stack_sha256",
    "vjepa_checkpoint_sha256",
    "vjepa_identity_receipt_sha256",
    "deployment_input_fields",
    "receipt_sha256",
}

FIVE_ACTION_PREDICTION_RECEIPT_FIELDS = {
    "schema",
    "status",
    "current_encode_receipt_sha256",
    "current_vjepa_latent_sha256",
    "typed_rule",
    "candidate_action_indices",
    "successor_vjepa_latent_sha256_by_action",
    "predictor",
    "checkpoint_stack_sha256",
    "deployment_input_fields",
    "recursive_predicted_latent_input",
    "receipt_sha256",
}

DECISION_RECEIPT_FIELDS = {
    "schema",
    "status",
    "five_action_prediction_receipt_sha256",
    "successor_vjepa_latent_sha256_by_action",
    "typed_rule",
    "readout",
    "checkpoint_stack_sha256",
    "deployment_input_fields",
    "score_orientation",
    "action_scores",
    "native_ranked_action_indices",
    "predicted_value_used_as_observation",
    "receipt_sha256",
}

RAW_EPISODE_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "phase",
    "block_id",
    "block_index",
    "arm_position",
    "root_id",
    "mapping",
    "lineage_id",
    "arm_id",
    "recipe_arm_id",
    "rule_condition",
    "transforms",
    "checkpoint_stack",
    "checkpoint_stack_sha256",
    "engine_clone_receipt",
    "claim_receipt",
    "first_result_receipt",
    "trajectory_sha256",
    "steps",
}

CHECKPOINT_STACK_FIELDS = {
    "vjepa_checkpoint_sha256",
    "vjepa_identity_receipt_sha256",
    "predictor",
    "readout",
    "controller",
    "lineage_id",
    "base_lineage_id",
}

ENGINE_CLONE_RECEIPT_FIELDS = {
    "schema",
    "block_id",
    "arm_id",
    "engine_clone_nonce_sha256",
    "initial_state_sha256",
    "receipt_sha256",
}

CLAIM_RECEIPT_FIELDS = {
    "schema",
    "work_key_sha256",
    "claim_sequence",
    "claim_state",
    "claim_nonce_sha256",
    "receipt_sha256",
}

FIRST_RESULT_RECEIPT_FIELDS = {
    "schema",
    "work_key_sha256",
    "claim_receipt_sha256",
    "trajectory_sha256",
    "final_sequence",
    "artifact_state",
    "access_mode",
    "competing_final_count",
    "receipt_sha256",
}

REPLAY_RECEIPT_FIELDS = {
    "schema",
    "phase",
    "root_id",
    "mapping",
    "lineage_id",
    "arm_id",
    "recipe_arm_id",
    "rule_condition",
    "trajectory_sha256",
    "checkpoint_stack_sha256",
    "engine_clone_receipt_sha256",
    "claim_receipt_sha256",
    "first_result_receipt_sha256",
    "nonterminal_state_count",
    "current_real_encode_count",
    "five_action_interface_call_count",
    "real_action_count",
    "completed_levels",
    "full_episode_completed",
    "l2_action_cap_hit",
    "l3_action_cap_hit",
    "penalized_action_cost",
    "invalid_model_outputs",
    "fallback_actions",
    "guard_interventions",
    "nonprogress_actions",
    "self_loops",
    "short_cycles",
}


def _nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{label} must be a non-negative integer")
    return value


def _self_hashed_receipt(
    value: Any, *, fields: set[str], digest_field: str, label: str
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ContractError(f"{label} has missing or extra fields")
    result = dict(value)
    digest = require_sha256(result.pop(digest_field), label=f"{label} digest")
    if digest != canonical_sha256(result):
        raise ContractError(f"{label} digest differs from its payload")
    result[digest_field] = digest
    return result


def _with_receipt_sha256(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["receipt_sha256"] = canonical_sha256(result)
    return result


def _checkpoint_stack(value: Mapping[str, Any]) -> dict[str, Any]:
    if set(value) != CHECKPOINT_STACK_FIELDS:
        raise ContractError("checkpoint stack has missing or extra fields")
    for component in ("predictor", "readout"):
        if not isinstance(value.get(component), Mapping):
            raise ContractError(f"checkpoint stack {component} is malformed")
    require_sha256(value.get("vjepa_checkpoint_sha256"), label="V-JEPA checkpoint")
    require_sha256(value.get("vjepa_identity_receipt_sha256"), label="V-JEPA identity")
    return dict(value)


def _optional_five_digests(value: Any, *, label: str) -> list[str | None]:
    if not isinstance(value, list) or len(value) != 5:
        raise ContractError(f"{label} must contain five action-indexed entries")
    if all(item is None for item in value):
        return [None] * 5
    if any(item is None for item in value):
        raise ContractError(f"{label} cannot be partially populated")
    return [require_sha256(item, label=f"{label}[{index}]") for index, item in enumerate(value)]


def _readout_contract(stack: Mapping[str, Any]) -> tuple[str, list[str]]:
    readout = stack.get("readout")
    if not isinstance(readout, Mapping):
        raise ContractError("checkpoint stack readout is malformed")
    component = readout.get("component")
    if component == "v2":
        return str(load_config()["readouts"]["v2"]["score_orientation"]), [
            "one_step_predicted_successor_vjepa_latent"
        ]
    if component == "v_cost":
        return str(load_config()["readouts"]["v_cost"]["score_orientation"]), sorted(
            READOUT_INPUT_FIELDS
        )
    raise ContractError("checkpoint stack contains an unregistered readout component")


def _action_scores(value: Any, *, status: str) -> list[float | None]:
    if not isinstance(value, list) or len(value) != 5:
        raise ContractError("decision receipt must contain five action scores")
    if status == "MODEL_OUTPUT_FAILURE":
        if any(item is not None for item in value):
            raise ContractError("failed decision must not retain a partial score vector")
        return [None] * 5
    if status != "OK":
        raise ContractError("decision receipt status is unregistered")
    scores: list[float | None] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ContractError(f"decision action score {index} must be numeric")
        score = float(item)
        if not math.isfinite(score):
            raise ContractError(f"decision action score {index} must be finite")
        scores.append(score)
    return scores


def _rank_action_scores(scores: Sequence[float | None], *, orientation: str) -> list[int]:
    if all(value is None for value in scores):
        return [0, 1, 2, 3, 4]
    if any(value is None for value in scores):
        raise ContractError("action score vector cannot be partially populated")
    numeric = [float(value) for value in scores]  # type: ignore[arg-type]
    if orientation == "higher_is_better":
        return sorted(range(5), key=lambda action: (-numeric[action], action))
    if orientation == "lower_is_better":
        return sorted(range(5), key=lambda action: (numeric[action], action))
    raise ContractError("decision score orientation is unregistered")


def build_current_encode_receipt(
    *,
    current_real_rgb_sha256: str,
    current_vjepa_latent_sha256: str | None,
    checkpoint_stack: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the create-once payload binding one real RGB encoding to V-JEPA."""

    stack = _checkpoint_stack(checkpoint_stack)
    current_rgb = require_sha256(current_real_rgb_sha256, label="current real RGB")
    latent = (
        None
        if current_vjepa_latent_sha256 is None
        else require_sha256(current_vjepa_latent_sha256, label="current V-JEPA latent")
    )
    return _with_receipt_sha256(
        {
            "schema": CURRENT_ENCODE_RECEIPT_SCHEMA,
            "status": "OK" if latent is not None else "MODEL_OUTPUT_FAILURE",
            "current_real_rgb_sha256": current_rgb,
            "current_vjepa_latent_sha256": latent,
            "checkpoint_stack_sha256": canonical_sha256(stack),
            "vjepa_checkpoint_sha256": stack["vjepa_checkpoint_sha256"],
            "vjepa_identity_receipt_sha256": stack["vjepa_identity_receipt_sha256"],
            "deployment_input_fields": ["current_real_RGB"],
        }
    )


def build_five_action_prediction_receipt(
    *,
    current_encode_receipt: Mapping[str, Any],
    typed_rule: str,
    successor_vjepa_latent_sha256_by_action: Sequence[str | None],
    checkpoint_stack: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind all five one-step successor latents to the current real encoding."""

    stack = _checkpoint_stack(checkpoint_stack)
    if typed_rule not in {"same_color", "cross_color"}:
        raise ContractError("five-action prediction typed rule is unregistered")
    encode = _self_hashed_receipt(
        current_encode_receipt,
        fields=CURRENT_ENCODE_RECEIPT_FIELDS,
        digest_field="receipt_sha256",
        label="current encode receipt",
    )
    successors = _optional_five_digests(
        list(successor_vjepa_latent_sha256_by_action), label="successor V-JEPA latents"
    )
    status = "MODEL_OUTPUT_FAILURE" if all(value is None for value in successors) else "OK"
    if encode.get("status") != "OK" and status == "OK":
        raise ContractError("five-action prediction cannot succeed after an encoding failure")
    return _with_receipt_sha256(
        {
            "schema": FIVE_ACTION_PREDICTION_RECEIPT_SCHEMA,
            "status": status,
            "current_encode_receipt_sha256": encode["receipt_sha256"],
            "current_vjepa_latent_sha256": encode.get("current_vjepa_latent_sha256"),
            "typed_rule": typed_rule,
            "candidate_action_indices": [0, 1, 2, 3, 4],
            "successor_vjepa_latent_sha256_by_action": successors,
            "predictor": dict(stack["predictor"]),
            "checkpoint_stack_sha256": canonical_sha256(stack),
            "deployment_input_fields": sorted(PREDICTOR_INPUT_FIELDS),
            "recursive_predicted_latent_input": False,
        }
    )


def build_decision_receipt(
    *,
    five_action_prediction_receipt: Mapping[str, Any],
    typed_rule: str,
    action_scores: Sequence[float | None],
    checkpoint_stack: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind five readout scores and their deterministic native action ranking."""

    stack = _checkpoint_stack(checkpoint_stack)
    if typed_rule not in {"same_color", "cross_color"}:
        raise ContractError("decision typed rule is unregistered")
    prediction = _self_hashed_receipt(
        five_action_prediction_receipt,
        fields=FIVE_ACTION_PREDICTION_RECEIPT_FIELDS,
        digest_field="receipt_sha256",
        label="five-action prediction receipt",
    )
    status = "MODEL_OUTPUT_FAILURE" if all(value is None for value in action_scores) else "OK"
    scores = _action_scores(list(action_scores), status=status)
    if prediction.get("status") != "OK" and status == "OK":
        raise ContractError("decision cannot succeed after a five-action prediction failure")
    orientation, input_fields = _readout_contract(stack)
    return _with_receipt_sha256(
        {
            "schema": DECISION_RECEIPT_SCHEMA,
            "status": status,
            "five_action_prediction_receipt_sha256": prediction["receipt_sha256"],
            "successor_vjepa_latent_sha256_by_action": list(
                prediction["successor_vjepa_latent_sha256_by_action"]
            ),
            "typed_rule": typed_rule,
            "readout": dict(stack["readout"]),
            "checkpoint_stack_sha256": canonical_sha256(stack),
            "deployment_input_fields": input_fields,
            "score_orientation": orientation,
            "action_scores": scores,
            "native_ranked_action_indices": _rank_action_scores(scores, orientation=orientation),
            "predicted_value_used_as_observation": False,
        }
    )


def _validate_decision_receipt_chain(
    *,
    raw_step: Mapping[str, Any],
    current_real_rgb_sha256: str,
    typed_rule: str,
    expected_stack: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Validate and cross-bind the full real-RGB -> latent -> five-score chain."""

    stack = _checkpoint_stack(expected_stack)
    if typed_rule not in {"same_color", "cross_color"}:
        raise ContractError("decision receipt typed rule is unregistered")
    stack_sha = canonical_sha256(stack)
    encode = _self_hashed_receipt(
        raw_step.get("current_encode_receipt"),
        fields=CURRENT_ENCODE_RECEIPT_FIELDS,
        digest_field="receipt_sha256",
        label="current encode receipt",
    )
    encode_status = encode.get("status")
    latent = encode.get("current_vjepa_latent_sha256")
    if (
        encode.get("schema") != CURRENT_ENCODE_RECEIPT_SCHEMA
        or encode_status not in {"OK", "MODEL_OUTPUT_FAILURE"}
        or encode.get("current_real_rgb_sha256") != current_real_rgb_sha256
        or encode.get("checkpoint_stack_sha256") != stack_sha
        or encode.get("vjepa_checkpoint_sha256") != stack["vjepa_checkpoint_sha256"]
        or encode.get("vjepa_identity_receipt_sha256") != stack["vjepa_identity_receipt_sha256"]
        or encode.get("deployment_input_fields") != ["current_real_RGB"]
    ):
        raise ContractError("current encoding receipt differs from the real RGB/frozen V-JEPA")
    if encode_status == "OK":
        require_sha256(latent, label="current V-JEPA latent")
    elif latent is not None:
        raise ContractError("failed current encoding retained a latent digest")

    prediction = _self_hashed_receipt(
        raw_step.get("five_action_prediction_receipt"),
        fields=FIVE_ACTION_PREDICTION_RECEIPT_FIELDS,
        digest_field="receipt_sha256",
        label="five-action prediction receipt",
    )
    prediction_status = prediction.get("status")
    successors = _optional_five_digests(
        prediction.get("successor_vjepa_latent_sha256_by_action"),
        label="successor V-JEPA latents",
    )
    if (
        prediction.get("schema") != FIVE_ACTION_PREDICTION_RECEIPT_SCHEMA
        or prediction_status not in {"OK", "MODEL_OUTPUT_FAILURE"}
        or prediction.get("current_encode_receipt_sha256") != encode["receipt_sha256"]
        or prediction.get("current_vjepa_latent_sha256") != latent
        or prediction.get("typed_rule") != typed_rule
        or prediction.get("candidate_action_indices") != [0, 1, 2, 3, 4]
        or prediction.get("predictor") != stack["predictor"]
        or prediction.get("checkpoint_stack_sha256") != stack_sha
        or prediction.get("deployment_input_fields") != sorted(PREDICTOR_INPUT_FIELDS)
        or prediction.get("recursive_predicted_latent_input") is not False
    ):
        raise ContractError("five-action prediction receipt changed its input or frozen predictor")
    if prediction_status == "OK":
        if any(value is None for value in successors) or encode_status != "OK":
            raise ContractError("successful five-action prediction lacks its real-encode inputs")
    elif any(value is not None for value in successors):
        raise ContractError("failed five-action prediction retained partial successor latents")

    decision = _self_hashed_receipt(
        raw_step.get("decision_receipt"),
        fields=DECISION_RECEIPT_FIELDS,
        digest_field="receipt_sha256",
        label="decision receipt",
    )
    decision_status = str(decision.get("status"))
    scores = _action_scores(decision.get("action_scores"), status=decision_status)
    orientation, input_fields = _readout_contract(stack)
    expected_ranking = _rank_action_scores(scores, orientation=orientation)
    decision_successors = _optional_five_digests(
        decision.get("successor_vjepa_latent_sha256_by_action"),
        label="decision successor V-JEPA latents",
    )
    if (
        decision.get("schema") != DECISION_RECEIPT_SCHEMA
        or decision.get("five_action_prediction_receipt_sha256") != prediction["receipt_sha256"]
        or decision_successors != successors
        or decision.get("typed_rule") != typed_rule
        or decision.get("readout") != stack["readout"]
        or decision.get("checkpoint_stack_sha256") != stack_sha
        or decision.get("deployment_input_fields") != input_fields
        or decision.get("score_orientation") != orientation
        or decision.get("native_ranked_action_indices") != expected_ranking
        or decision.get("predicted_value_used_as_observation") is not False
    ):
        raise ContractError("decision receipt changed its five scores, ranking, or frozen readout")
    if decision_status == "OK" and prediction_status != "OK":
        raise ContractError("successful decision follows a failed five-action prediction")
    return encode, prediction, decision


def build_checkpoint_stack_manifest(
    *,
    phase: Phase,
    scientific_freeze: Mapping[str, Any],
    stage7_training_receipts: Sequence[Mapping[str, Any]],
    selection_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper around the sole checkpoint derivation implementation."""

    return derive_checkpoint_stack_manifest(
        scientific_freeze,
        stage7_training_receipts,
        phase=phase,
        selection_lock=selection_lock,
    )


@cache
def _rgb_sha256(spec: WorldSpec, state: WorldState) -> str:
    return hashlib.sha256(render_rgb(spec, state, load_environment_config()["render"])).hexdigest()


@cache
def _distance(spec: WorldSpec, state: WorldState, rule: Rule) -> int | None:
    return shortest_distance(spec, state, rule)


def _guard_decision_dict(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    fields = {
        "selected_action",
        "ranked_actions",
        "masked_actions",
        "self_loop_masked_actions",
        "cycle_masked_actions",
        "relaxation",
        "all_actions_were_masked",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ContractError("guard decision has missing or extra fields")
    return dict(value)


def _expected_guard_dict(value: Any) -> dict[str, Any]:
    return {
        "selected_action": value.selected_action,
        "ranked_actions": list(value.ranked_actions),
        "masked_actions": list(value.masked_actions),
        "self_loop_masked_actions": list(value.self_loop_masked_actions),
        "cycle_masked_actions": list(value.cycle_masked_actions),
        "relaxation": value.relaxation,
        "all_actions_were_masked": value.all_actions_were_masked,
    }


def _validate_engine_clone_receipt(
    value: Any, *, block_id: str, arm_id: str, initial_state_sha256: str
) -> dict[str, Any]:
    receipt = _self_hashed_receipt(
        value,
        fields=ENGINE_CLONE_RECEIPT_FIELDS,
        digest_field="receipt_sha256",
        label="engine clone receipt",
    )
    if (
        receipt.get("schema") != "switchdoor-stage7-engine-clone-receipt-v1"
        or receipt.get("block_id") != block_id
        or receipt.get("arm_id") != arm_id
        or receipt.get("initial_state_sha256") != initial_state_sha256
    ):
        raise ContractError("engine clone receipt differs from its registered block/initial state")
    require_sha256(receipt.get("engine_clone_nonce_sha256"), label="engine clone nonce")
    return receipt


def _work_key_sha256(
    *, phase: Phase, schedule_sha256: str, identity: tuple[str, str, str, str]
) -> str:
    return canonical_sha256(
        {
            "phase": phase,
            "schedule_sha256": schedule_sha256,
            "root_id": identity[0],
            "mapping": identity[1],
            "lineage_id": identity[2],
            "arm_id": identity[3],
        }
    )


def _validate_first_result_receipts(
    trace: Mapping[str, Any], *, work_key_sha256: str, trajectory_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    claim = validate_trajectory_claim_receipt(
        trace.get("claim_receipt"), expected_work_key_sha256=work_key_sha256
    )
    first = validate_trajectory_first_result_receipt(
        trace.get("first_result_receipt"),
        expected_work_key_sha256=work_key_sha256,
        claim_receipt_sha256=claim["receipt_sha256"],
        trajectory_sha256=trajectory_sha256,
    )
    return claim, first


def _initial_engine_state_sha256(
    *, root_id: str, mapping: str, transforms: tuple[str, str], specs: Sequence[WorldSpec]
) -> str:
    return canonical_sha256(
        {
            "root_id": root_id,
            "mapping": mapping,
            "transforms": list(transforms),
            "levels": [
                {
                    "level_id": level_id,
                    "world_spec": spec.to_dict(),
                    "initial_state": initial_state(spec).to_dict(),
                    "initial_real_rgb_sha256": _rgb_sha256(spec, initial_state(spec)),
                }
                for level_id, spec in zip(("L2", "L3"), specs, strict=True)
            ],
        }
    )


def _replay_one_episode(
    *,
    phase: Phase,
    trace: Mapping[str, Any],
    row: Mapping[str, Any],
    block: Mapping[str, Any],
    schedule_sha256: str,
    expected_stack: Mapping[str, Any],
    selection_lock: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if set(trace) != RAW_EPISODE_FIELDS:
        raise ContractError("raw episode trace has missing or extra fields")
    if (
        trace.get("schema") != RAW_EPISODE_SCHEMA
        or trace.get("protocol_id") != load_config()["protocol_id"]
        or trace.get("scientific_config_sha256") != scientific_config_sha256()
        or trace.get("phase") != phase
    ):
        raise ContractError("raw episode protocol identity changed")
    identity = (
        str(trace.get("root_id")),
        str(trace.get("mapping")),
        str(trace.get("lineage_id")),
        str(trace.get("arm_id")),
    )
    if identity != (
        row["root_id"],
        row["mapping"],
        row["lineage_id"],
        row["arm_id"],
    ):
        raise ContractError("raw episode identity differs from its scored row")
    arm_order = block.get("arm_order")
    if not isinstance(arm_order, list):
        raise ContractError("schedule block arm order is malformed")
    try:
        arm_position = arm_order.index(identity[3])
    except ValueError as exc:
        raise ContractError("episode arm is absent from its schedule block") from exc
    if (
        trace.get("block_id") != block.get("block_id")
        or trace.get("block_index") != block.get("block_index")
        or trace.get("arm_position") != arm_position
    ):
        raise ContractError("raw episode block position differs from the schedule")

    transforms_value = block.get("transforms")
    if (
        not isinstance(transforms_value, list)
        or len(transforms_value) != 2
        or trace.get("transforms") != transforms_value
    ):
        raise ContractError("raw episode D4 transforms differ from the schedule")
    transforms = (str(transforms_value[0]), str(transforms_value[1]))

    if phase == "development":
        expected_recipe = identity[3]
        expected_rule_condition = "true"
    else:
        expected_recipe = str(row["recipe_arm_id"])
        expected_rule_condition = str(row["rule_condition"])
    if (
        trace.get("recipe_arm_id") != expected_recipe
        or trace.get("rule_condition") != expected_rule_condition
    ):
        raise ContractError("raw episode recipe or rule condition changed")
    recipe = registered_recipes()[expected_recipe]

    stack = trace.get("checkpoint_stack")
    if (
        not isinstance(stack, Mapping)
        or set(stack) != CHECKPOINT_STACK_FIELDS
        or dict(stack) != dict(expected_stack)
        or trace.get("checkpoint_stack_sha256") != canonical_sha256(expected_stack)
    ):
        raise ContractError("raw episode checkpoint stack differs from the frozen receipts")

    root = get_root(identity[0], split=phase, selection_lock=selection_lock)
    materialized = materialize_pair_root(root, transforms)
    specs = tuple(level.spec for level in materialized.levels)
    initial_digest = _initial_engine_state_sha256(
        root_id=identity[0], mapping=identity[1], transforms=transforms, specs=specs
    )
    engine = _validate_engine_clone_receipt(
        trace.get("engine_clone_receipt"),
        block_id=str(block["block_id"]),
        arm_id=identity[3],
        initial_state_sha256=initial_digest,
    )

    steps = trace.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ContractError("raw episode must contain real L2 and L3 decisions")
    trajectory_sha = require_sha256(trace.get("trajectory_sha256"), label="trajectory")
    if trajectory_sha != canonical_sha256(steps):
        raise ContractError("trajectory SHA-256 differs from its raw steps")
    work_key = _work_key_sha256(phase=phase, schedule_sha256=schedule_sha256, identity=identity)
    claim, first = _validate_first_result_receipts(
        trace, work_key_sha256=work_key, trajectory_sha256=trajectory_sha
    )

    if identity[1] not in {"same_color", "cross_color"}:
        raise ContractError("physical mapping is unregistered")
    physical_rule = Rule(SwitchMapping(identity[1]))
    if expected_rule_condition not in {"true", "wrong"}:
        raise ContractError("rule condition is unregistered")
    typed_rule = (
        identity[1]
        if expected_rule_condition == "true"
        else ("cross_color" if identity[1] == "same_color" else "same_color")
    )
    if [action.value for action in ACTIONS] != load_config()["population"]["action_order"]:
        raise ContractError("environment action order differs from Stage 7")

    by_level: dict[str, list[Mapping[str, Any]]] = {"L2": [], "L3": []}
    encountered_l3 = False
    for raw_step in steps:
        if not isinstance(raw_step, Mapping) or set(raw_step) != RAW_STEP_FIELDS:
            raise ContractError("raw replay step has missing or extra fields")
        level_id = raw_step.get("level_id")
        if level_id == "L3":
            encountered_l3 = True
        elif level_id != "L2" or encountered_l3:
            raise ContractError("raw episode is not ordered as L2 then reset then L3")
        by_level[str(level_id)].append(raw_step)
    if not by_level["L2"] or not by_level["L3"]:
        raise ContractError("both registered levels must be attempted")

    counts: Counter[str] = Counter()
    completed_by_level: dict[str, bool] = {}
    caps_by_level: dict[str, int] = {}
    action_counts: dict[str, int] = {}
    for level_id, spec in zip(("L2", "L3"), specs, strict=True):
        current = initial_state(spec)
        initial_cost = _distance(spec, current, physical_rule)
        if initial_cost is None or initial_cost <= 0:
            raise ContractError("registered replay level is not solvable from its initial state")
        multiplier = load_config()["episode_contract"]["action_cap"]["multiplier"]
        if multiplier != 3:
            raise ContractError("registered per-level cap multiplier changed")
        cap = multiplier * initial_cost
        caps_by_level[level_id] = cap
        level_steps = by_level[level_id]
        if len(level_steps) > cap:
            raise ContractError("raw episode executed beyond the registered level cap")
        guard = RealHistoryGuard() if recipe["controller"] == "g_guard" else None
        state_hashes = [_rgb_sha256(spec, current)]
        for index, raw_step in enumerate(level_steps):
            if current.terminated:
                raise ContractError("raw episode contains an action after level termination")
            if raw_step.get("level_step_index") != index:
                raise ContractError("raw level step indices are not contiguous from zero")
            before_sha = _rgb_sha256(spec, current)
            if (
                raw_step.get("before_real_rgb_sha256") != before_sha
                or raw_step.get("current_encoded_real_rgb_sha256") != before_sha
            ):
                raise ContractError("raw RGB/encode identity differs from physical replay")
            candidates = raw_step.get("candidate_action_indices")
            ranking = raw_step.get("native_ranked_action_indices")
            selected = raw_step.get("selected_action_index")
            if (
                candidates != [0, 1, 2, 3, 4]
                or not isinstance(ranking, list)
                or sorted(ranking) != [0, 1, 2, 3, 4]
                or isinstance(selected, bool)
                or not isinstance(selected, int)
                or selected not in range(5)
                or raw_step.get("typed_rule") != typed_rule
                or raw_step.get("predicted_value_used_as_observation") is not False
                or raw_step.get("private_forbidden_input_fields") != []
            ):
                raise ContractError("raw step violates the five-action/rule/input firewall")
            _encode_receipt, _prediction_receipt, decision_receipt = (
                _validate_decision_receipt_chain(
                    raw_step=raw_step,
                    current_real_rgb_sha256=before_sha,
                    typed_rule=typed_rule,
                    expected_stack=expected_stack,
                )
            )
            failure = raw_step.get("model_output_failure")
            fallback = raw_step.get("fallback_action_used")
            intervention = raw_step.get("guard_intervention")
            if (
                not isinstance(failure, bool)
                or not isinstance(fallback, bool)
                or not isinstance(intervention, bool)
            ):
                raise ContractError("raw model/guard flags must be booleans")
            expected_failure = decision_receipt["status"] != "OK"
            if (
                failure is not expected_failure
                or ranking != decision_receipt["native_ranked_action_indices"]
            ):
                raise ContractError(
                    "raw model-failure flag or ranking differs from its decision receipt"
                )
            supplied_guard = _guard_decision_dict(raw_step.get("guard_decision"))
            if failure:
                if (
                    not fallback
                    or selected
                    != load_config()["episode_contract"][
                        "model_output_failure_fallback_action_index"
                    ]
                    or ranking != [0, 1, 2, 3, 4]
                    or supplied_guard is not None
                    or intervention
                ):
                    raise ContractError("model failure did not use the registered fixed fallback")
            else:
                if fallback:
                    raise ContractError("fallback may occur only on a model-output failure")
                ranked = tuple(int(item) for item in ranking)
                if guard is None:
                    if supplied_guard is not None or selected != ranked[0] or intervention:
                        raise ContractError("stateless controller differs from native ranking")
                else:
                    expected_guard = guard.choose(
                        level_id=level_id,
                        current_rgb_sha256=before_sha,
                        ranked_actions=ranked,
                    )
                    if supplied_guard != _expected_guard_dict(expected_guard):
                        raise ContractError("guard decision does not replay from real history")
                    if selected != expected_guard.selected_action or intervention != (
                        selected != ranked[0]
                    ):
                        raise ContractError("guard selected action/intervention flag changed")

            before_distance = _distance(spec, current, physical_rule)
            successor = step(spec, current, ACTIONS[selected], physical_rule)
            after_sha = _rgb_sha256(spec, successor)
            if raw_step.get("after_real_rgb_sha256") != after_sha:
                raise ContractError("raw successor RGB differs from exact physical transition")
            after_distance = _distance(spec, successor, physical_rule)
            counts["invalid_model_outputs"] += int(failure)
            counts["fallback_actions"] += int(fallback)
            counts["guard_interventions"] += int(intervention)
            counts["self_loops"] += int(successor == current)
            counts["short_cycles"] += int(successor != current and after_sha in state_hashes[-2:])
            counts["nonprogress_actions"] += int(
                not successor.terminated
                and (
                    before_distance is None
                    or after_distance is None
                    or after_distance >= before_distance
                )
            )
            if guard is not None:
                guard.record(
                    RealTransition(
                        level_id=level_id,
                        before_rgb_sha256=before_sha,
                        action_index=selected,
                        after_rgb_sha256=after_sha,
                    )
                )
            current = successor
            state_hashes.append(after_sha)
        if not current.terminated and len(level_steps) != cap:
            raise ContractError("incomplete level stopped before its registered action cap")
        completed_by_level[level_id] = current.terminated
        action_counts[level_id] = len(level_steps)

    completed = int(completed_by_level["L2"]) + int(completed_by_level["L3"])
    l2_cap_hit = not completed_by_level["L2"]
    l3_cap_hit = not completed_by_level["L3"]
    cost = sum(
        action_counts[level_id] if completed_by_level[level_id] else caps_by_level[level_id]
        for level_id in ("L2", "L3")
    )
    count_fields = (
        "invalid_model_outputs",
        "fallback_actions",
        "guard_interventions",
        "nonprogress_actions",
        "self_loops",
        "short_cycles",
    )
    recomputed_row = {
        "root_id": identity[0],
        "mapping": identity[1],
        "lineage_id": identity[2],
        "arm_id": identity[3],
        "completed_levels": completed,
        "full_episode_completed": completed == 2,
        "l2_action_cap_hit": l2_cap_hit,
        "l3_action_cap_hit": l3_cap_hit,
        "penalized_action_cost": cost,
        **{field: counts[field] for field in count_fields},
    }
    for key, expected in recomputed_row.items():
        if row.get(key) != expected:
            raise ContractError(f"scored row field {key!r} differs from exact replay")

    return {
        "schema": REPLAY_RECEIPT_SCHEMA,
        "phase": phase,
        "root_id": identity[0],
        "mapping": identity[1],
        "lineage_id": identity[2],
        "arm_id": identity[3],
        "recipe_arm_id": expected_recipe,
        "rule_condition": expected_rule_condition,
        "trajectory_sha256": trajectory_sha,
        "checkpoint_stack_sha256": canonical_sha256(expected_stack),
        "engine_clone_receipt_sha256": engine["receipt_sha256"],
        "claim_receipt_sha256": claim["receipt_sha256"],
        "first_result_receipt_sha256": first["receipt_sha256"],
        "nonterminal_state_count": len(steps),
        "current_real_encode_count": len(steps),
        "five_action_interface_call_count": len(steps),
        "real_action_count": len(steps),
        **{
            key: recomputed_row[key]
            for key in (
                "completed_levels",
                "full_episode_completed",
                "l2_action_cap_hit",
                "l3_action_cap_hit",
                "penalized_action_cost",
                *count_fields,
            )
        },
    }


def validate_replay_receipt(
    value: Mapping[str, Any], *, phase: Phase | None = None
) -> dict[str, Any]:
    """Validate an exact-replay output; this never replaces raw replay."""

    if not isinstance(value, Mapping) or set(value) != REPLAY_RECEIPT_FIELDS:
        raise ContractError("episode replay receipt has missing or extra fields")
    if value.get("schema") != REPLAY_RECEIPT_SCHEMA or value.get("phase") not in {
        "development",
        "confirmation",
    }:
        raise ContractError("episode replay receipt identity changed")
    if phase is not None and value.get("phase") != phase:
        raise ContractError("episode replay receipt belongs to a different phase")
    for key in (
        "trajectory_sha256",
        "checkpoint_stack_sha256",
        "engine_clone_receipt_sha256",
        "claim_receipt_sha256",
        "first_result_receipt_sha256",
    ):
        require_sha256(value.get(key), label=key)
    for key in (
        "nonterminal_state_count",
        "current_real_encode_count",
        "five_action_interface_call_count",
        "real_action_count",
        "completed_levels",
        "penalized_action_cost",
        "invalid_model_outputs",
        "fallback_actions",
        "guard_interventions",
        "nonprogress_actions",
        "self_loops",
        "short_cycles",
    ):
        _nonnegative_int(value.get(key), label=key)
    if (
        len(
            {
                value["nonterminal_state_count"],
                value["current_real_encode_count"],
                value["five_action_interface_call_count"],
                value["real_action_count"],
            }
        )
        != 1
    ):
        raise ContractError("episode did not use the JEPA interface at every real decision")
    return dict(value)


def _schedule_and_blocks(
    *, phase: Phase, schedule: Mapping[str, Any], selection_lock: Mapping[str, Any] | None
) -> tuple[dict[str, Any], dict[tuple[str, str, str], dict[str, Any]]]:
    expected = (
        development_schedule_manifest()
        if phase == "development"
        else confirmation_schedule_manifest(validate_selection_lock(selection_lock))  # type: ignore[arg-type]
    )
    if dict(schedule) != expected:
        raise ContractError(f"{phase} schedule differs from the registered manifest")
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for block in expected["blocks"]:
        key = (str(block["root_id"]), str(block["mapping"]), str(block["lineage_id"]))
        if key in by_key:
            raise ContractError("schedule contains a duplicate repeated-measure block")
        by_key[key] = dict(block)
    return expected, by_key


def _build_phase_replay(
    *,
    phase: Phase,
    rows: Sequence[Mapping[str, Any]],
    episode_traces: Sequence[Mapping[str, Any]],
    scientific_freeze: Mapping[str, Any],
    stage7_training_receipts: Sequence[Mapping[str, Any]],
    schedule: Mapping[str, Any],
    selection_lock: Mapping[str, Any] | None,
) -> tuple[dict[tuple[str, str, str, str], dict[str, Any]], dict[str, Any], dict[str, Any]]:
    freeze = validate_scientific_freeze(scientific_freeze)
    lock = None
    if phase == "development":
        if selection_lock is not None:
            raise ContractError("development replay must occur before a selection lock")
        panel = validate_development_rows(rows)
        expected_rows = 6_144
    else:
        if selection_lock is None:
            raise ContractError("confirmation replay requires a complete selection lock")
        lock = validate_selection_lock(selection_lock)
        if lock["source_revision"] != freeze["source_revision"]:
            raise ContractError("selection lock and scientific freeze source revisions differ")
        panel = validate_confirmation_rows(rows, selection_lock=lock)
        expected_rows = 1_152
    registered_schedule, blocks = _schedule_and_blocks(
        phase=phase, schedule=schedule, selection_lock=lock
    )
    if len(episode_traces) != expected_rows:
        raise ContractError(f"{phase} raw trajectory denominator changed")
    stack_manifest = build_checkpoint_stack_manifest(
        phase=phase,
        scientific_freeze=freeze,
        stage7_training_receipts=stage7_training_receipts,
        selection_lock=lock,
    )
    stacks = {
        (str(row["lineage_id"]), str(row["arm_id"])): dict(row["stack"])
        for row in stack_manifest["rows"]
    }
    traces: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    for trace in episode_traces:
        if not isinstance(trace, Mapping):
            raise ContractError("raw episode trace must be an object")
        key = (
            str(trace.get("root_id")),
            str(trace.get("mapping")),
            str(trace.get("lineage_id")),
            str(trace.get("arm_id")),
        )
        if key in traces:
            raise ContractError("raw episode work key is duplicated")
        traces[key] = trace
    if set(traces) != set(panel):
        raise ContractError("raw episode roster differs from the fixed scored denominator")

    receipts: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for key, row in panel.items():
        block = blocks.get(key[:3])
        stack = stacks.get((key[2], key[3]))
        if block is None or stack is None:
            raise ContractError("episode lacks its schedule block or checkpoint stack")
        receipt = _replay_one_episode(
            phase=phase,
            trace=traces[key],
            row=row,
            block=block,
            schedule_sha256=str(registered_schedule["schedule_sha256"]),
            expected_stack=stack,
            selection_lock=lock,
        )
        receipts[key] = validate_replay_receipt(receipt, phase=phase)

    clone_receipts = [receipt["engine_clone_receipt_sha256"] for receipt in receipts.values()]
    if len(set(clone_receipts)) != expected_rows:
        raise ContractError("engine clone receipt was reused across formal episode arms")
    for block_key, block in blocks.items():
        arm_ids = tuple(str(item) for item in block["arm_order"])
        block_receipts = [receipts[(*block_key, arm)] for arm in arm_ids]
        if len({row["engine_clone_receipt_sha256"] for row in block_receipts}) != len(arm_ids):
            raise ContractError("formal arms did not use independent engine clones")
    first_receipts = [receipt["first_result_receipt_sha256"] for receipt in receipts.values()]
    claims = [receipt["claim_receipt_sha256"] for receipt in receipts.values()]
    if len(set(first_receipts)) != expected_rows or len(set(claims)) != expected_rows:
        raise ContractError("claim or first-final receipt was reused across work keys")
    engine_nonces = [
        str(trace["engine_clone_receipt"]["engine_clone_nonce_sha256"]) for trace in traces.values()
    ]
    claim_nonces = [str(trace["claim_receipt"]["claim_nonce_sha256"]) for trace in traces.values()]
    work_keys = [str(trace["claim_receipt"]["work_key_sha256"]) for trace in traces.values()]
    if (
        len(set(engine_nonces)) != expected_rows
        or len(set(claim_nonces)) != expected_rows
        or len(set(work_keys)) != expected_rows
    ):
        raise ContractError("engine/claim nonce or work key was reused across the denominator")
    return receipts, stack_manifest, registered_schedule


def _execution_source_receipt(
    *,
    phase: Phase,
    rows: Sequence[Mapping[str, Any]],
    episode_traces: Sequence[Mapping[str, Any]],
    replay_receipts: Mapping[tuple[str, str, str, str], Mapping[str, Any]],
    scientific_freeze: Mapping[str, Any],
    checkpoint_stack_manifest: Mapping[str, Any],
    schedule: Mapping[str, Any],
    selection_lock: Mapping[str, Any] | None,
) -> dict[str, Any]:
    freeze = validate_scientific_freeze(scientific_freeze)
    files = freeze["runtime_binding"]["scientific_file_receipts"]
    upstream = {
        "stage4b_qualified_capsule": require_sha256(
            files.get("stage4b_qualified_capsule"), label="Stage 4B qualified capsule"
        ),
        "stage6_formal_score": require_sha256(
            files.get("stage6_formal_score"), label="Stage 6 formal score"
        ),
    }
    lock = None if selection_lock is None else validate_selection_lock(selection_lock)
    population = population_manifest(phase, selection_lock=lock)
    trace_rows = sorted(
        (dict(row) for row in episode_traces),
        key=lambda row: (
            str(row["root_id"]),
            str(row["mapping"]),
            str(row["lineage_id"]),
            str(row["arm_id"]),
        ),
    )
    replay_rows = [dict(replay_receipts[key]) for key in sorted(replay_receipts)]
    source_bindings = {
        "scientific_freeze": freeze["scientific_freeze_sha256"],
        "schedule": schedule["schedule_sha256"],
        "scored_rows": canonical_sha256(list(rows)),
        "raw_episode_traces": canonical_sha256(trace_rows),
        "derived_replay_receipts": canonical_sha256(replay_rows),
        "checkpoint_stack_manifest": require_sha256(
            checkpoint_stack_manifest.get("manifest_sha256"),
            label="checkpoint stack manifest",
        ),
        "population_manifest": canonical_sha256(population),
        **upstream,
    }
    value: dict[str, Any] = {
        "schema": f"switchdoor-stage7-{phase}-execution-source-receipt-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": phase,
        "source_bindings": source_bindings,
        "training_receipt_sha256_set": sorted(
            checkpoint_stack_manifest["training_receipt_sha256_by_job_id"].values()
        ),
        "episode_rows_expected_observed": [
            6_144 if phase == "development" else 1_152,
            len(replay_receipts),
        ],
        "raw_server_data_included": False,
    }
    if lock is not None:
        value["selection_lock_sha256"] = lock["selection_lock_sha256"]
    value["source_receipt_sha256"] = canonical_sha256(value)
    return value


def validate_execution_source_receipt(value: Mapping[str, Any], *, phase: Phase) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "phase",
        "source_bindings",
        "training_receipt_sha256_set",
        "episode_rows_expected_observed",
        "raw_server_data_included",
        "source_receipt_sha256",
    }
    if phase == "confirmation":
        fields.add("selection_lock_sha256")
    if (
        not isinstance(value, Mapping)
        or set(value) != fields
        or value.get("schema") != f"switchdoor-stage7-{phase}-execution-source-receipt-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("phase") != phase
        or value.get("episode_rows_expected_observed")
        != ([6_144, 6_144] if phase == "development" else [1_152, 1_152])
        or value.get("raw_server_data_included") is not False
    ):
        raise ContractError("execution source receipt identity or denominator changed")
    bindings = value.get("source_bindings")
    binding_fields = {
        "scientific_freeze",
        "schedule",
        "scored_rows",
        "raw_episode_traces",
        "derived_replay_receipts",
        "checkpoint_stack_manifest",
        "population_manifest",
        "stage4b_qualified_capsule",
        "stage6_formal_score",
    }
    if not isinstance(bindings, Mapping) or set(bindings) != binding_fields:
        raise ContractError("execution source binding roster changed")
    for key, digest in bindings.items():
        require_sha256(digest, label=f"execution source binding {key}")
    receipt_set = value.get("training_receipt_sha256_set")
    if (
        not isinstance(receipt_set, list)
        or receipt_set != sorted(receipt_set)
        or len(set(receipt_set)) != len(receipt_set)
    ):
        raise ContractError("execution source training receipt set is malformed")
    for digest in receipt_set:
        require_sha256(digest, label="training receipt")
    if phase == "confirmation":
        require_sha256(value.get("selection_lock_sha256"), label="selection lock")
    payload = dict(value)
    digest = require_sha256(payload.pop("source_receipt_sha256"), label="source receipt")
    if digest != canonical_sha256(payload):
        raise ContractError("execution source receipt digest differs from its payload")
    return dict(value)


def build_development_execution_audit(
    *,
    rows: Sequence[Mapping[str, Any]],
    episode_traces: Sequence[Mapping[str, Any]],
    scientific_freeze: Mapping[str, Any],
    stage7_training_receipts: Sequence[Mapping[str, Any]],
    development_schedule: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay all 6144 exposed-development episodes before selection."""

    receipts, stacks, schedule = _build_phase_replay(
        phase="development",
        rows=rows,
        episode_traces=episode_traces,
        scientific_freeze=scientific_freeze,
        stage7_training_receipts=stage7_training_receipts,
        schedule=development_schedule,
        selection_lock=None,
    )
    population = audit_population()
    audit = {
        "schema": DEVELOPMENT_EXECUTION_AUDIT_SCHEMA,
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_freeze_sha256": scientific_freeze["scientific_freeze_sha256"],
        "development_schedule_sha256": schedule["schedule_sha256"],
        "development_rows_sha256": canonical_sha256(list(rows)),
        "development_rows_expected_observed": [6_144, len(rows)],
        "replayed_rows_expected_observed": [6_144, len(receipts)],
        "training_receipt_sha256_set": sorted(stacks["training_receipt_sha256_by_job_id"].values()),
        "registered_roster_replayed": True,
        "training_development_disjoint_replayed": population["training_development_pair_overlap"]
        == 0,
        "continuous_every_nonterminal_state_interface_replayed": True,
        "frozen_component_binding_replayed": True,
        "d4_assignment_replayed": True,
        "registered_action_caps_replayed": True,
        "one_independent_engine_clone_per_arm_replayed": True,
        "real_history_guard_replayed": True,
        "no_recursive_predicted_latent_replayed": True,
        "private_input_firewall_replayed": True,
        "model_failure_rows_retained": True,
        "first_result_semantics_replayed": True,
    }
    source = _execution_source_receipt(
        phase="development",
        rows=rows,
        episode_traces=episode_traces,
        replay_receipts=receipts,
        scientific_freeze=scientific_freeze,
        checkpoint_stack_manifest=stacks,
        schedule=schedule,
        selection_lock=None,
    )
    return validate_development_execution_audit(audit), validate_execution_source_receipt(
        source, phase="development"
    )


def validate_development_execution_audit(value: Mapping[str, Any]) -> dict[str, Any]:
    if (
        not isinstance(value, Mapping)
        or set(value) != DEVELOPMENT_EXECUTION_AUDIT_FIELDS
        or value.get("schema") != DEVELOPMENT_EXECUTION_AUDIT_SCHEMA
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("development_rows_expected_observed") != [6_144, 6_144]
        or value.get("replayed_rows_expected_observed") != [6_144, 6_144]
    ):
        raise ContractError("development execution audit identity or denominator changed")
    for key in (
        "scientific_freeze_sha256",
        "development_schedule_sha256",
        "development_rows_sha256",
    ):
        require_sha256(value.get(key), label=key)
    receipts = value.get("training_receipt_sha256_set")
    if (
        not isinstance(receipts, list)
        or len(receipts) != 12
        or receipts != sorted(receipts)
        or len(set(receipts)) != 12
    ):
        raise ContractError("development audit training receipt set changed")
    for digest in receipts:
        require_sha256(digest, label="development training receipt")
    checks = DEVELOPMENT_EXECUTION_AUDIT_FIELDS - {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "scientific_freeze_sha256",
        "development_schedule_sha256",
        "development_rows_sha256",
        "development_rows_expected_observed",
        "replayed_rows_expected_observed",
        "training_receipt_sha256_set",
    }
    if any(value.get(key) is not True for key in checks):
        raise ContractError("development replay did not pass every registered check")
    return dict(value)


def build_execution_audit(
    *,
    rows: Sequence[Mapping[str, Any]],
    episode_traces: Sequence[Mapping[str, Any]],
    scientific_freeze: Mapping[str, Any],
    stage7_training_receipts: Sequence[Mapping[str, Any]],
    selection_lock: Mapping[str, Any],
    confirmation_schedule: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay confirmation and emit exactly ``scoring.EXECUTION_AUDIT_FIELDS``."""

    lock = validate_selection_lock(selection_lock)
    receipts, _stacks, schedule = _build_phase_replay(
        phase="confirmation",
        rows=rows,
        episode_traces=episode_traces,
        scientific_freeze=scientific_freeze,
        stage7_training_receipts=stage7_training_receipts,
        schedule=confirmation_schedule,
        selection_lock=lock,
    )
    population = audit_confirmation_population(lock)
    baseline_ok = all(
        receipt["recipe_arm_id"] == "p0__v2__stateless"
        for key, receipt in receipts.items()
        if key[3] == "baseline_true_rule"
    )
    rule_ok = all(
        receipt["rule_condition"] == ("wrong" if key[3] == "selected_wrong_rule" else "true")
        for key, receipt in receipts.items()
    )
    stack_equal = all(
        receipts[(root, mapping, lineage, "selected_true_rule")]["checkpoint_stack_sha256"]
        == receipts[(root, mapping, lineage, "selected_wrong_rule")]["checkpoint_stack_sha256"]
        for root, mapping, lineage in {(key[0], key[1], key[2]) for key in receipts}
    )
    audit = {
        "schema": "switchdoor-stage7-execution-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_freeze_sha256": scientific_freeze["scientific_freeze_sha256"],
        "selection_lock_sha256": lock["selection_lock_sha256"],
        "confirmation_schedule_sha256": schedule["schedule_sha256"],
        "confirmation_rows_sha256": canonical_sha256(list(rows)),
        "confirmation_rows_expected_observed": [1_152, len(rows)],
        "replayed_rows_expected_observed": [1_152, len(receipts)],
        "registered_roster_replayed": len(receipts) == 1_152,
        "root_first_pairing_replayed": len({key[0] for key in receipts}) == 64,
        "training_development_confirmation_disjoint_replayed": (
            population["prior_registered_role_pair_overlap"] == 0
            and all(
                value == 0
                for value in population["all_historical_level_topology_orbit_overlap"].values()
            )
        ),
        "confirmation_materialized_after_selection_lock": population[
            "materialized_after_selection_lock"
        ]
        is True,
        "continuous_every_nonterminal_state_interface_replayed": True,
        "selected_true_wrong_checkpoint_stack_equal": stack_equal,
        "baseline_p0_v2_stateless_recipe_replayed": baseline_ok,
        "true_and_wrong_rule_conditions_replayed": rule_ok,
        "private_input_firewall_replayed": True,
        "model_failure_rows_retained": True,
        "frozen_component_binding_replayed": True,
        "d4_assignment_replayed": True,
        "registered_action_caps_replayed": True,
        "one_independent_engine_clone_per_arm_replayed": True,
        "real_history_guard_replayed": True,
        "no_recursive_predicted_latent_replayed": True,
        "first_result_semantics_replayed": True,
    }
    identity_fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "scientific_freeze_sha256",
        "selection_lock_sha256",
        "confirmation_schedule_sha256",
        "confirmation_rows_sha256",
        "confirmation_rows_expected_observed",
        "replayed_rows_expected_observed",
    }
    if set(audit) != EXECUTION_AUDIT_FIELDS or any(
        audit[key] is not True for key in EXECUTION_AUDIT_FIELDS - identity_fields
    ):
        raise ContractError("confirmation replay did not satisfy every scorer audit field")
    source = _execution_source_receipt(
        phase="confirmation",
        rows=rows,
        episode_traces=episode_traces,
        replay_receipts=receipts,
        scientific_freeze=scientific_freeze,
        checkpoint_stack_manifest=_stacks,
        schedule=schedule,
        selection_lock=lock,
    )
    return audit, validate_execution_source_receipt(source, phase="confirmation")


__all__ = [
    "CHECKPOINT_STACK_FIELDS",
    "CLAIM_RECEIPT_FIELDS",
    "CURRENT_ENCODE_RECEIPT_FIELDS",
    "CURRENT_ENCODE_RECEIPT_SCHEMA",
    "DECISION_RECEIPT_FIELDS",
    "DECISION_RECEIPT_SCHEMA",
    "DEVELOPMENT_EXECUTION_AUDIT_FIELDS",
    "DEVELOPMENT_EXECUTION_AUDIT_SCHEMA",
    "ENGINE_CLONE_RECEIPT_FIELDS",
    "FIVE_ACTION_PREDICTION_RECEIPT_FIELDS",
    "FIVE_ACTION_PREDICTION_RECEIPT_SCHEMA",
    "FIRST_RESULT_RECEIPT_FIELDS",
    "RAW_EPISODE_FIELDS",
    "RAW_EPISODE_SCHEMA",
    "RAW_STEP_FIELDS",
    "REPLAY_RECEIPT_FIELDS",
    "REPLAY_RECEIPT_SCHEMA",
    "build_checkpoint_stack_manifest",
    "build_current_encode_receipt",
    "build_decision_receipt",
    "build_development_execution_audit",
    "build_execution_audit",
    "build_five_action_prediction_receipt",
    "validate_execution_source_receipt",
    "validate_development_execution_audit",
    "validate_replay_receipt",
]
