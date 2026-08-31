"""Scorer-private diagnostic producer over bound core physics and locked modules."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from switchdoor_three_level.model import ACTIONS, Rule, WorldSpec, WorldState, initial_state, step

from .config import DIAGNOSTIC_CORE_RUNNER_CONTRACT, PROTOCOL_ID, load_config
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    require_exact_fields,
    require_sha256,
)
from .design import ROOT_FIELDS, validate_confirmation_roster
from .diagnostic import (
    DIAGNOSTIC_ROW_SCHEMA,
    SOURCE_ARM_ID,
    _derive_expected_census,
    _summarize_core_produced_diagnostics,
    _validate_formal_bindings,
)
from .locking import validate_model_roster_lock
from .planner import ModelOutputError, _mean_by_node, _member_costs, _validate_latent, tensor_sha256
from .replay import (
    LEVEL_FIELDS,
    RAW_DECISION_FIELDS,
    EncoderOutputError,
    LoadedModelStack,
    Stage7BRuntimeAdapter,
    _core_rgb,
    _core_rule,
    _core_world_spec,
    _encode_loaded_vjepa,
    _expected_typed_rule,
    _LoadedModelPool,
    _preload_locked_model_pool,
    _stack_from_pool,
    _validate_action_order,
    _validate_loaded_model_pool,
    _validate_trace_identity,
    validate_planner_receipt,
)
from .scoring import validate_score

CORE_RUNNER_SCHEMA = "switchdoor-stage7b-core-diagnostic-runner-contract-v1"
CORE_RUNNER_RECEIPT_SCHEMA = "switchdoor-stage7b-core-diagnostic-runner-receipt-v1"
CORE_RUNNER_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "formal_score_sha256",
    "raw_trace_set_sha256",
    "model_roster_lock_sha256",
    "confirmation_root_manifest_sha256",
    "confirmation_roster_sha256",
    "core_runner_contract_sha256",
    "diagnostic_row_set_sha256",
    "diagnostic_row_count",
    "model_output_failure_count",
    "status",
    "core_runner_receipt_sha256",
}


@dataclass(frozen=True)
class CoreDiagnosticRun:
    rows: list[dict[str, Any]]
    receipt: dict[str, Any]
    summary: dict[str, Any]


def _fail(message: str) -> None:
    raise ContractError(message)


def core_runner_contract_sha256() -> str:
    diagnostics = load_config()["diagnostics"]
    if diagnostics.get("core_runner") != DIAGNOSTIC_CORE_RUNNER_CONTRACT:
        _fail("scientific config does not bind the registered diagnostic core runner")
    return canonical_sha256(
        {
            "schema": CORE_RUNNER_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "action_order": list(range(5)),
            "diagnostic_row_schema": DIAGNOSTIC_ROW_SCHEMA,
            "definition": diagnostics["core_runner"],
        }
    )


def _nonnegative_int(value: Any, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        _fail(f"{label} must be a non-negative integer")
    return value


def validate_core_runner_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, CORE_RUNNER_RECEIPT_FIELDS, label="diagnostic core runner receipt")
    require_sha256(value.get("core_runner_receipt_sha256"), label="diagnostic runner receipt")
    unsigned = dict(value)
    unsigned.pop("core_runner_receipt_sha256", None)
    if canonical_sha256(unsigned) != value["core_runner_receipt_sha256"]:
        _fail("diagnostic core runner receipt digest does not match its content")
    if (
        value.get("schema") != CORE_RUNNER_RECEIPT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("core_runner_contract_sha256") != core_runner_contract_sha256()
        or value.get("status") != "FINISHED"
    ):
        _fail("diagnostic core runner receipt metadata is invalid")
    for field in (
        "formal_score_sha256",
        "raw_trace_set_sha256",
        "model_roster_lock_sha256",
        "confirmation_root_manifest_sha256",
        "confirmation_roster_sha256",
        "diagnostic_row_set_sha256",
    ):
        require_sha256(value.get(field), label=f"diagnostic runner {field}")
    row_count = _nonnegative_int(value.get("diagnostic_row_count"), label="diagnostic row count")
    failure_count = _nonnegative_int(
        value.get("model_output_failure_count"), label="diagnostic model-output failures"
    )
    if row_count <= 0 or failure_count > row_count:
        _fail("diagnostic core runner counts are invalid")
    return dict(value)


@lru_cache(maxsize=65_536)
def _shortest_remaining(spec: WorldSpec, state: WorldState, rule: Rule) -> int:
    """Exact BFS remaining primitive actions from an arbitrary reachable state."""

    if state.terminated:
        return 0
    queue: deque[tuple[WorldState, int]] = deque([(state, 0)])
    seen = {state}
    while queue:
        current, distance = queue.popleft()
        for action in ACTIONS:
            successor = step(spec, current, action, rule)
            if successor.terminated:
                return distance + 1
            if successor not in seen:
                seen.add(successor)
                queue.append((successor, distance + 1))
    _fail("a core successor has no finite path to the terminal state")


def _exact_first_action_costs(
    spec: WorldSpec, state: WorldState, rule: Rule
) -> tuple[list[int], list[WorldState], list[WorldState]]:
    first_states = [step(spec, state, action, rule) for action in ACTIONS]
    costs = [1 + _shortest_remaining(spec, successor, rule) for successor in first_states]
    second_states = [
        step(spec, first_state, second_action, rule)
        for first_state in first_states
        for second_action in ACTIONS
    ]
    return costs, first_states, second_states


@torch.inference_mode()
def _compute_model_quantities(
    *,
    predictor: torch.nn.Module,
    readouts: Sequence[torch.nn.Module],
    current_latent: torch.Tensor,
    exact_first_latents: torch.Tensor,
    exact_second_latents: torch.Tensor,
    typed_rule: int,
    residual_scale: float,
) -> dict[str, Any]:
    """Compute the frozen H1/teacher-D2/recursive-D2 quantities without control access."""

    _validate_latent(current_latent, label="diagnostic current V-JEPA latent", expected_batch=1)
    tail = tuple(current_latent.shape[1:])
    _validate_latent(
        exact_first_latents,
        label="diagnostic exact first successors",
        expected_batch=5,
        expected_tail_shape=tail,
    )
    _validate_latent(
        exact_second_latents,
        label="diagnostic exact second successors",
        expected_batch=25,
        expected_tail_shape=tail,
    )
    if len(readouts) != 4 or isinstance(typed_rule, bool) or typed_rule not in {0, 1}:
        _fail("diagnostic model quantities require mean4 and one typed binary rule")
    if not math.isfinite(float(residual_scale)) or residual_scale <= 0:
        _fail("diagnostic predictor residual scale must be finite and positive")
    if not hasattr(predictor, "predict_next"):
        raise ModelOutputError("diagnostic predictor lacks predict_next")
    predictor.eval()
    for readout in readouts:
        readout.eval()
    device = current_latent.device
    actions5 = torch.arange(5, dtype=torch.long, device=device)
    rules5 = torch.full((5,), typed_rule, dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, enabled=False):
        predicted_first = predictor.predict_next(  # type: ignore[attr-defined]
            current_latent.expand(5, -1, -1), actions5, rules5, residual_scale
        )
        _validate_latent(
            predicted_first,
            label="diagnostic predicted first successors",
            expected_batch=5,
            expected_tail_shape=tail,
            model_output=True,
        )
        rules25 = torch.full((25,), typed_rule, dtype=torch.long, device=device)
        predicted_second = predictor.predict_next(  # type: ignore[attr-defined]
            predicted_first.repeat_interleave(5, dim=0), actions5.repeat(5), rules25, residual_scale
        )
        _validate_latent(
            predicted_second,
            label="diagnostic recursively predicted second successors",
            expected_batch=25,
            expected_tail_shape=tail,
            model_output=True,
        )
        if exact_first_latents.device != device or exact_second_latents.device != device:
            _fail("exact and predicted diagnostic latents must share one execution device")
        true_one = [
            1.0 + value
            for value in _mean_by_node(_member_costs(readouts, exact_first_latents, rules5))
        ]
        predicted_one = [
            1.0 + value for value in _mean_by_node(_member_costs(readouts, predicted_first, rules5))
        ]
        exact_second_costs = _mean_by_node(_member_costs(readouts, exact_second_latents, rules25))
        predicted_second_costs = _mean_by_node(_member_costs(readouts, predicted_second, rules25))
        teacher = [
            min(true_one[a1], min(2.0 + exact_second_costs[a1 * 5 + a2] for a2 in range(5)))
            for a1 in range(5)
        ]
        recursive = [
            min(
                predicted_one[a1],
                min(2.0 + predicted_second_costs[a1 * 5 + a2] for a2 in range(5)),
            )
            for a1 in range(5)
        ]
        delta = predicted_second.detach().double() - exact_second_latents.detach().double()
        per_node_rms = torch.sqrt(torch.mean(delta.square(), dim=(1, 2)))
        drift = float(per_node_rms.mean().cpu())
    vectors = (true_one, predicted_one, teacher, recursive)
    if any(not math.isfinite(value) for vector in vectors for value in vector) or not math.isfinite(
        drift
    ):
        raise ModelOutputError("diagnostic model quantities are non-finite")
    return {
        "true_successor_cost_scores": true_one,
        "predicted_successor_cost_scores": predicted_one,
        "teacher_forced_depth2_first_action_scores": teacher,
        "recursive_depth2_first_action_scores": recursive,
        "depth2_latent_drift_mean": drift,
    }


def _encoded_states(
    stack: LoadedModelStack, spec: WorldSpec, states: Sequence[WorldState]
) -> torch.Tensor:
    cache: dict[str, torch.Tensor] = {}
    rows: list[torch.Tensor] = []
    for state in states:
        rgb, digest = _core_rgb(spec, state)
        if digest not in cache:
            cache[digest] = _encode_loaded_vjepa(stack.encoder, rgb)
        rows.append(cache[digest])
    return torch.cat(rows, dim=0)


def _failure_row(base: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **base,
        "true_successor_cost_scores": None,
        "predicted_successor_cost_scores": None,
        "depth2_eligible": True,
        "teacher_forced_depth2_first_action_scores": None,
        "recursive_depth2_first_action_scores": None,
        "depth2_latent_drift_mean": None,
        "model_output_failure": True,
    }


def _require_replayed_latent_identity(current_latent: torch.Tensor, expected_sha256: Any) -> None:
    if tensor_sha256(current_latent) != expected_sha256:
        _fail("diagnostic current latent identity differs from formal replay")


def _source_receipt(
    decision: Mapping[str, Any], trace: Mapping[str, Any], *, current_rgb: str, typed_rule: int
) -> dict[str, Any]:
    receipt = validate_planner_receipt(decision["planner_receipt"])
    if (
        receipt["model_stack_sha256"] != trace["execution_stack_sha256"]
        or receipt["encoder_checkpoint_sha256"] != trace["encoder_checkpoint_sha256"]
        or receipt["base_family_id"] != trace["base_family_id"]
        or receipt["head_or_ensemble_id"] != "mean4"
        or receipt["readout_aggregation"] != "mean4"
        or receipt["planning_horizon"] != "depth_le_2"
        or receipt["predictor_residual_scale"] != trace["predictor_residual_scale"]
        or receipt["typed_rule"] != typed_rule
        or receipt["current_real_rgb_sha256"] != current_rgb
        or receipt["selected_action"] != decision["executed_action"]
    ):
        _fail("diagnostic source planner receipt differs from its formal trace identity")
    return receipt


def run_private_diagnostic_core(
    *,
    formal_score: Mapping[str, Any],
    raw_traces: Sequence[Mapping[str, Any]],
    roster: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    model_roster_lock: Mapping[str, Any],
    runtime: Stage7BRuntimeAdapter | None,
    _preloaded_pool: _LoadedModelPool | None = None,
) -> CoreDiagnosticRun:
    """Produce, bind, and aggregate every private diagnostic row inside core."""

    score = validate_score(formal_score)
    score_sha, raw_sha, ordered_traces = _validate_formal_bindings(score, raw_traces)
    expected_census = _derive_expected_census(ordered_traces, raw_trace_set_sha256=raw_sha)
    lock = validate_model_roster_lock(model_roster_lock)
    frozen_roster = validate_confirmation_roster(
        roster, root_manifest=root_manifest, model_roster_lock=lock
    )
    root_manifest_sha = canonical_sha256(root_manifest)
    if (
        score["model_roster_lock_sha256"] != lock["model_roster_lock_sha256"]
        or score["confirmation_root_manifest_sha256"] != root_manifest_sha
        or score["confirmation_roster_sha256"] != frozen_roster["confirmation_roster_sha256"]
    ):
        _fail("diagnostic inputs differ from the formal score provenance")
    roots_value = root_manifest.get("roots")
    if not isinstance(roots_value, list):
        _fail("diagnostic root manifest lacks root records")
    if any(not isinstance(root, Mapping) or set(root) != ROOT_FIELDS for root in roots_value):
        _fail("diagnostic root manifest is malformed")
    roots_by_id = {str(root["root_id"]): root for root in roots_value}
    if len(roots_by_id) != 128:
        _fail("diagnostic root manifest is malformed")
    roster_by_id = {str(row["row_id"]): row for row in frozen_roster["rows"]}
    _validate_action_order()
    if _preloaded_pool is None:
        if runtime is None:
            _fail("diagnostic requires a core-preloaded model pool")
        model_pool = _preload_locked_model_pool(runtime, lock)
    else:
        model_pool = _preloaded_pool
        _validate_loaded_model_pool(model_pool, lock)

    rows: list[dict[str, Any]] = []
    for trace in ordered_traces:
        if trace["arm_id"] != SOURCE_ARM_ID:
            continue
        expected_row = roster_by_id.get(str(trace["row_id"]))
        root = roots_by_id.get(str(trace["root_id"]))
        if expected_row is None or root is None:
            _fail("diagnostic source trace is absent from the bound roster or roots")
        _trace_lock, _family = _validate_trace_identity(
            trace, expected_row=expected_row, model_lock=lock
        )
        stack_key = (
            str(trace["base_family_id"]),
            str(trace["head_or_ensemble_id"]),
            str(trace["readout_aggregation"]),
        )
        stack = _stack_from_pool(
            model_pool,
            base_family_id=stack_key[0],
            head_or_ensemble_id=stack_key[1],
            readout_aggregation=stack_key[2],
        )
        typed_rule = _expected_typed_rule(str(trace["mapping"]), "true")
        physical_rule = _core_rule(str(trace["mapping"]))
        levels = trace["levels"]
        for level in levels:
            require_exact_fields(level, LEVEL_FIELDS, label="diagnostic source level")
            level_id = str(level["level_id"])
            spec = _core_world_spec(root, level_id)
            state = initial_state(spec)
            _initial_rgb_bytes, initial_rgb = _core_rgb(spec, state)
            if level["initial_rgb_sha256"] != initial_rgb:
                _fail("diagnostic source level does not start from its bound core state")
            terminal = False
            for decision_index, decision in enumerate(level["decisions"]):
                if not isinstance(decision, Mapping):
                    _fail("diagnostic source decision must be an object")
                require_exact_fields(decision, RAW_DECISION_FIELDS, label="diagnostic decision")
                if terminal:
                    _fail("diagnostic source trace contains an action after termination")
                current_rgb_bytes, current_rgb = _core_rgb(spec, state)
                if decision["before_rgb_sha256"] != current_rgb:
                    _fail("diagnostic action prefix does not reconstruct its before-RGB")
                receipt = _source_receipt(
                    decision, trace, current_rgb=current_rgb, typed_rule=typed_rule
                )
                exact_costs, first_states, second_states = _exact_first_action_costs(
                    spec, state, physical_rule
                )
                guard = receipt["guard"]
                masked = [] if guard is None else list(guard["masked_actions"])
                base_row = {
                    "schema": DIAGNOSTIC_ROW_SCHEMA,
                    "protocol_id": PROTOCOL_ID,
                    "formal_score_sha256": score_sha,
                    "raw_trace_set_sha256": raw_sha,
                    "row_id": trace["row_id"],
                    "root_id": trace["root_id"],
                    "mapping": trace["mapping"],
                    "base_family_id": trace["base_family_id"],
                    "level_id": level_id,
                    "decision_index": decision_index,
                    "before_rgb_sha256": current_rgb,
                    "source_arm_id": SOURCE_ARM_ID,
                    "exact_first_action_costs": exact_costs,
                    "guard_masked_actions": masked,
                }
                if receipt["model_output_failure"]:
                    rows.append(_failure_row(base_row))
                else:
                    try:
                        current_latent = _encode_loaded_vjepa(stack.encoder, current_rgb_bytes)
                        _require_replayed_latent_identity(
                            current_latent, receipt["current_real_latent_sha256"]
                        )
                        quantities = _compute_model_quantities(
                            predictor=stack.predictor,
                            readouts=stack.readouts,
                            current_latent=current_latent,
                            exact_first_latents=_encoded_states(stack, spec, first_states),
                            exact_second_latents=_encoded_states(stack, spec, second_states),
                            typed_rule=typed_rule,
                            residual_scale=float(trace["predictor_residual_scale"]),
                        )
                    except (EncoderOutputError, ModelOutputError):
                        rows.append(_failure_row(base_row))
                    except (ContractError, InfrastructureError):
                        raise
                    except torch.cuda.OutOfMemoryError as exc:
                        raise InfrastructureError(
                            "Stage 7B diagnostic exhausted accelerator memory"
                        ) from exc
                    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                        raise InfrastructureError(
                            "Stage 7B diagnostic model execution failed"
                        ) from exc
                    else:
                        rows.append(
                            {
                                **base_row,
                                **quantities,
                                "depth2_eligible": True,
                                "model_output_failure": False,
                            }
                        )
                action_index = decision["executed_action"]
                if (
                    not isinstance(action_index, int)
                    or isinstance(action_index, bool)
                    or not 0 <= action_index < 5
                ):
                    _fail("diagnostic source executed action is invalid")
                successor = step(spec, state, ACTIONS[action_index], physical_rule)
                _after_rgb_bytes, after_rgb = _core_rgb(spec, successor)
                if (
                    after_rgb != decision["after_rgb_sha256"]
                    or not isinstance(decision["terminated"], bool)
                    or successor.terminated != decision["terminated"]
                ):
                    _fail("diagnostic action prefix differs from the core successor")
                state = successor
                terminal = successor.terminated

    _validate_loaded_model_pool(model_pool, lock)
    rows.sort(
        key=lambda row: (
            str(row["row_id"]),
            str(row["level_id"]),
            int(row["decision_index"]),
            str(row["before_rgb_sha256"]),
        )
    )
    if len(rows) != len(expected_census):
        _fail("diagnostic core producer did not materialize the exact decision census")
    row_set_sha = canonical_sha256(rows)
    receipt = {
        "schema": CORE_RUNNER_RECEIPT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "formal_score_sha256": score_sha,
        "raw_trace_set_sha256": raw_sha,
        "model_roster_lock_sha256": lock["model_roster_lock_sha256"],
        "confirmation_root_manifest_sha256": root_manifest_sha,
        "confirmation_roster_sha256": frozen_roster["confirmation_roster_sha256"],
        "core_runner_contract_sha256": core_runner_contract_sha256(),
        "diagnostic_row_set_sha256": row_set_sha,
        "diagnostic_row_count": len(rows),
        "model_output_failure_count": sum(bool(row["model_output_failure"]) for row in rows),
        "status": "FINISHED",
    }
    receipt["core_runner_receipt_sha256"] = canonical_sha256(receipt)
    validated_receipt = validate_core_runner_receipt(receipt)
    summary = _summarize_core_produced_diagnostics(
        rows,
        formal_score=score,
        raw_traces=ordered_traces,
        core_runner_contract_sha256=validated_receipt["core_runner_contract_sha256"],
        diagnostic_row_set_sha256=row_set_sha,
        core_runner_receipt_sha256=validated_receipt["core_runner_receipt_sha256"],
    )
    return CoreDiagnosticRun(rows=rows, receipt=validated_receipt, summary=summary)


__all__ = [
    "CORE_RUNNER_RECEIPT_SCHEMA",
    "CORE_RUNNER_SCHEMA",
    "CoreDiagnosticRun",
    "core_runner_contract_sha256",
    "run_private_diagnostic_core",
    "validate_core_runner_receipt",
]
