"""Registered H1 and full-width depth-at-most-two planners over frozen Stage 7 modules."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from switchdoor_stage7.controller import GuardDecision, RealHistoryGuard

from .config import BASE_FAMILIES, HEAD_SLOTS, PROTOCOL_ID
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_json_bytes,
    require_sha256,
)

PlanningHorizon = Literal["h1", "depth_le_2"]
ReadoutAggregation = Literal["single", "mean4"]
REGISTERED_FALLBACK_ACTION = 0


class ModelOutputError(ValueError):
    """A finite, well-formed model output was not produced for this decision."""


@dataclass(frozen=True)
class PlanResult:
    selected_action: int
    receipt: dict[str, Any]
    model_output_failure: bool
    fallback_action_used: bool


def _fail(message: str) -> None:
    raise ContractError(message)


def _validate_latent(
    value: torch.Tensor,
    *,
    label: str,
    expected_batch: int | None = None,
    expected_tail_shape: tuple[int, int] | None = None,
    model_output: bool = False,
) -> None:
    error = ModelOutputError if model_output else ContractError
    if not isinstance(value, torch.Tensor):
        raise error(f"{label} must be a tensor")
    if (
        value.ndim != 3
        or (expected_batch is not None and value.shape[0] != expected_batch)
        or (expected_tail_shape is not None and tuple(value.shape[1:]) != expected_tail_shape)
    ):
        raise error(f"{label} must have shape [batch,T,D]")
    if not torch.is_floating_point(value) or not bool(torch.isfinite(value).all()):
        raise error(f"{label} must be finite floating point")


def tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    metadata = {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "layout": str(tensor.layout),
    }
    raw = tensor.view(torch.uint8).numpy().tobytes(order="C")
    digest = hashlib.sha256()
    digest.update(canonical_json_bytes(metadata))
    digest.update(raw)
    return digest.hexdigest()


def _member_costs(
    readouts: Sequence[torch.nn.Module], successors: torch.Tensor, rules: torch.Tensor
) -> tuple[tuple[float, ...], ...]:
    rows: list[tuple[float, ...]] = []
    for readout in readouts:
        raw = readout(successors, rules)
        if (
            not isinstance(raw, torch.Tensor)
            or raw.shape != (successors.shape[0],)
            or not torch.is_floating_point(raw)
            or not bool(torch.isfinite(raw).all())
        ):
            raise ModelOutputError("V-cost head produced malformed or non-finite node costs")
        rows.append(tuple(float(value) for value in raw.detach().cpu()))
    return tuple(rows)


def _mean_by_node(member_costs: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
    if not member_costs or len({len(row) for row in member_costs}) != 1:
        _fail("member cost matrix is malformed")
    means = tuple(
        sum(member_costs[head][node] for head in range(len(member_costs))) / len(member_costs)
        for node in range(len(member_costs[0]))
    )
    if any(not math.isfinite(value) for value in means):
        raise ModelOutputError("V-cost aggregation produced a non-finite node cost")
    return means


def _guard_payload(value: GuardDecision | None) -> dict[str, Any] | None:
    if value is None:
        return None
    return {
        "selected_action": value.selected_action,
        "ranked_actions": list(value.ranked_actions),
        "masked_actions": list(value.masked_actions),
        "self_loop_masked_actions": list(value.self_loop_masked_actions),
        "cycle_masked_actions": list(value.cycle_masked_actions),
        "relaxation": value.relaxation,
        "all_actions_were_masked": value.all_actions_were_masked,
    }


def _failure_result(
    *,
    horizon: PlanningHorizon,
    aggregation: ReadoutAggregation,
    head_count: int,
    typed_rule: int,
    current_latent_sha256: str | None,
    current_rgb_sha256: str,
    model_stack_sha256: str,
    encoder_checkpoint_sha256: str,
    base_family_id: str,
    head_or_ensemble_id: str,
    predictor_residual_scale: float,
    failure_stage: str,
    reason: str,
) -> PlanResult:
    return PlanResult(
        selected_action=REGISTERED_FALLBACK_ACTION,
        model_output_failure=True,
        fallback_action_used=True,
        receipt={
            "schema": "switchdoor-stage7b-planner-decision-receipt-v1",
            "protocol_id": PROTOCOL_ID,
            "model_stack_sha256": model_stack_sha256,
            "encoder_checkpoint_sha256": encoder_checkpoint_sha256,
            "base_family_id": base_family_id,
            "head_or_ensemble_id": head_or_ensemble_id,
            "predictor_residual_scale": predictor_residual_scale,
            "inference_eval_mode": True,
            "planning_horizon": horizon,
            "readout_aggregation": aggregation,
            "readout_head_count": head_count,
            "typed_rule": typed_rule,
            "current_real_rgb_sha256": current_rgb_sha256,
            "current_real_latent_sha256": current_latent_sha256,
            "node_latent_sha256": {},
            "node_member_costs": {},
            "node_aggregate_costs": {},
            "first_action_scores": [0.0] * 5,
            "best_sequence_by_first_action": [[action] for action in range(5)],
            "ranked_actions": [0, 1, 2, 3, 4],
            "native_selected_action": 0,
            "selected_action": 0,
            "selected_sequence": [0],
            "guard": None,
            "predictor_node_count": 0,
            "predictor_batch_call_count": 0,
            "readout_node_count": 0,
            "readout_call_count": 0,
            "model_output_failure": True,
            "fallback_action_used": True,
            "model_output_failure_stage": failure_stage,
            "failure_reason": reason,
        },
    )


def encoder_output_failure_result(
    *,
    planning_horizon: PlanningHorizon,
    readout_aggregation: ReadoutAggregation,
    readout_head_count: int,
    typed_rule: int,
    current_rgb_sha256: str,
    model_stack_sha256: str,
    encoder_checkpoint_sha256: str,
    base_family_id: str,
    head_or_ensemble_id: str,
    predictor_residual_scale: float,
) -> PlanResult:
    """Keep a reproducible malformed encoder output in the fixed denominator."""

    return _failure_result(
        horizon=planning_horizon,
        aggregation=readout_aggregation,
        head_count=readout_head_count,
        typed_rule=typed_rule,
        current_latent_sha256=None,
        current_rgb_sha256=current_rgb_sha256,
        model_stack_sha256=model_stack_sha256,
        encoder_checkpoint_sha256=encoder_checkpoint_sha256,
        base_family_id=base_family_id,
        head_or_ensemble_id=head_or_ensemble_id,
        predictor_residual_scale=predictor_residual_scale,
        failure_stage="encoder",
        reason="ENCODER_OUTPUT_MALFORMED_OR_NONFINITE",
    )


@torch.inference_mode()
def plan_action(
    *,
    predictor: torch.nn.Module,
    readouts: Sequence[torch.nn.Module],
    current_vjepa_latent: torch.Tensor,
    typed_rule: int,
    residual_scale: float,
    model_stack_sha256: str,
    encoder_checkpoint_sha256: str,
    base_family_id: str,
    head_or_ensemble_id: str,
    planning_horizon: PlanningHorizon,
    readout_aggregation: ReadoutAggregation,
    guard: RealHistoryGuard,
    level_id: str,
    current_rgb_sha256: str,
) -> PlanResult:
    """Choose one real action while keeping all predicted latents in planning scratch space."""

    _validate_latent(current_vjepa_latent, label="current V-JEPA latent", expected_batch=1)
    if isinstance(typed_rule, bool) or typed_rule not in {0, 1}:
        _fail("typed rule must encode same/cross as 0/1")
    if not math.isfinite(float(residual_scale)) or residual_scale <= 0:
        _fail("residual scale must be finite and positive")
    require_sha256(model_stack_sha256, label="model stack")
    require_sha256(encoder_checkpoint_sha256, label="V-JEPA encoder checkpoint")
    require_sha256(current_rgb_sha256, label="current real RGB")
    if base_family_id not in BASE_FAMILIES:
        _fail("planner base family is not registered")
    if planning_horizon not in {"h1", "depth_le_2"}:
        _fail("unknown planning horizon")
    expected_heads = 1 if readout_aggregation == "single" else 4
    if readout_aggregation not in {"single", "mean4"} or len(readouts) != expected_heads:
        _fail("single requires one V-cost head and mean4 requires exactly four")
    if (
        readout_aggregation == "single"
        and head_or_ensemble_id not in HEAD_SLOTS
        or readout_aggregation == "mean4"
        and head_or_ensemble_id != "mean4"
    ):
        _fail("planner head identity differs from the aggregation factor")
    if not hasattr(predictor, "predict_next"):
        _fail("predictor lacks the registered predict_next interface")
    predictor.eval()
    for readout in readouts:
        readout.eval()
    if predictor.training or any(readout.training for readout in readouts):
        _fail("frozen predictor and V-cost heads must be in eval mode")
    if not isinstance(guard, RealHistoryGuard) or level_id not in {"L2", "L3"}:
        _fail("formal planning requires the Stage 7 real-history guard and level identity")

    current_digest = tensor_sha256(current_vjepa_latent)
    device = current_vjepa_latent.device
    actions5 = torch.arange(5, dtype=torch.long, device=device)
    rules5 = torch.full((5,), typed_rule, dtype=torch.long, device=device)
    current5 = current_vjepa_latent.expand(5, -1, -1)
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            z1 = predictor.predict_next(  # type: ignore[attr-defined]
                current5, actions5, rules5, residual_scale
            )
            _validate_latent(
                z1,
                label="first-depth predicted latent",
                expected_batch=5,
                expected_tail_shape=tuple(current_vjepa_latent.shape[1:]),
                model_output=True,
            )
            member1 = _member_costs(readouts, z1, rules5)
            mean1 = _mean_by_node(member1)
            z2: torch.Tensor | None = None
            member2: tuple[tuple[float, ...], ...] = ()
            mean2: tuple[float, ...] = ()
            if planning_horizon == "depth_le_2":
                first_repeated = z1.repeat_interleave(5, dim=0)
                actions25 = actions5.repeat(5)
                rules25 = torch.full((25,), typed_rule, dtype=torch.long, device=device)
                z2 = predictor.predict_next(  # type: ignore[attr-defined]
                    first_repeated, actions25, rules25, residual_scale
                )
                _validate_latent(
                    z2,
                    label="second-depth predicted latent",
                    expected_batch=25,
                    expected_tail_shape=tuple(current_vjepa_latent.shape[1:]),
                    model_output=True,
                )
                member2 = _member_costs(readouts, z2, rules25)
                mean2 = _mean_by_node(member2)
    except torch.cuda.OutOfMemoryError as exc:
        raise InfrastructureError("Stage 7B planner exhausted accelerator memory") from exc
    except ModelOutputError:
        return _failure_result(
            horizon=planning_horizon,
            aggregation=readout_aggregation,
            head_count=len(readouts),
            typed_rule=typed_rule,
            current_latent_sha256=current_digest,
            current_rgb_sha256=current_rgb_sha256,
            model_stack_sha256=model_stack_sha256,
            encoder_checkpoint_sha256=encoder_checkpoint_sha256,
            base_family_id=base_family_id,
            head_or_ensemble_id=head_or_ensemble_id,
            predictor_residual_scale=float(residual_scale),
            failure_stage="predictor_or_readout",
            reason="MODEL_OUTPUT_MALFORMED_OR_NONFINITE",
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise InfrastructureError("Stage 7B planner execution failed") from exc

    node_latents: dict[str, str] = {}
    node_members: dict[str, list[float]] = {}
    node_means: dict[str, float] = {}
    first_scores: list[float] = []
    best_sequences: list[list[int]] = []
    for a1 in range(5):
        key1 = str(a1)
        node_latents[key1] = tensor_sha256(z1[a1 : a1 + 1])
        node_members[key1] = [member1[head][a1] for head in range(len(readouts))]
        node_means[key1] = mean1[a1]
        candidates: list[tuple[float, int, int, int, list[int]]] = [
            (1.0 + mean1[a1], a1, 1, -1, [a1])
        ]
        if planning_horizon == "depth_le_2":
            assert z2 is not None
            for a2 in range(5):
                index = a1 * 5 + a2
                key2 = f"{a1},{a2}"
                node_latents[key2] = tensor_sha256(z2[index : index + 1])
                node_members[key2] = [member2[head][index] for head in range(len(readouts))]
                node_means[key2] = mean2[index]
                candidates.append((2.0 + mean2[index], a1, 2, a2, [a1, a2]))
        best = min(candidates, key=lambda item: item[:4])
        first_scores.append(best[0])
        best_sequences.append(best[4])
    ranked = tuple(sorted(range(5), key=lambda action: (first_scores[action], action)))
    guard_decision: GuardDecision | None = None
    selected = ranked[0]
    guard_decision = guard.choose(
        level_id=level_id,
        current_rgb_sha256=current_rgb_sha256,
        ranked_actions=ranked,
    )
    selected = guard_decision.selected_action
    predictor_nodes = 5 if planning_horizon == "h1" else 30
    predictor_calls = 1 if planning_horizon == "h1" else 2
    receipt = {
        "schema": "switchdoor-stage7b-planner-decision-receipt-v1",
        "protocol_id": PROTOCOL_ID,
        "model_stack_sha256": model_stack_sha256,
        "encoder_checkpoint_sha256": encoder_checkpoint_sha256,
        "base_family_id": base_family_id,
        "head_or_ensemble_id": head_or_ensemble_id,
        "predictor_residual_scale": float(residual_scale),
        "inference_eval_mode": True,
        "planning_horizon": planning_horizon,
        "readout_aggregation": readout_aggregation,
        "readout_head_count": len(readouts),
        "typed_rule": typed_rule,
        "current_real_rgb_sha256": current_rgb_sha256,
        "current_real_latent_sha256": current_digest,
        "node_latent_sha256": node_latents,
        "node_member_costs": node_members,
        "node_aggregate_costs": node_means,
        "first_action_scores": first_scores,
        "best_sequence_by_first_action": best_sequences,
        "ranked_actions": list(ranked),
        "native_selected_action": ranked[0],
        "selected_action": selected,
        "selected_sequence": best_sequences[selected],
        "guard": _guard_payload(guard_decision),
        "predictor_node_count": predictor_nodes,
        "predictor_batch_call_count": predictor_calls,
        "readout_node_count": predictor_nodes * len(readouts),
        "readout_call_count": predictor_calls * len(readouts),
        "model_output_failure": False,
        "fallback_action_used": False,
        "model_output_failure_stage": None,
        "failure_reason": None,
    }
    return PlanResult(
        selected_action=selected,
        receipt=receipt,
        model_output_failure=False,
        fallback_action_used=False,
    )


__all__ = [
    "PlanResult",
    "PlanningHorizon",
    "REGISTERED_FALLBACK_ACTION",
    "ReadoutAggregation",
    "encoder_output_failure_result",
    "plan_action",
    "tensor_sha256",
]
