"""Shared one-step continuous JEPA action interface for every Stage 7 arm."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from .contracts import ContractError, InfrastructureError
from .controller import GuardDecision, RealHistoryGuard

ScoreSemantics = Literal["higher_is_better", "lower_is_better"]


@dataclass(frozen=True)
class ActionRanking:
    action_scores: tuple[float, float, float, float, float]
    ranked_actions: tuple[int, int, int, int, int]
    selected_action: int
    guard: GuardDecision | None
    model_output_failure: bool
    fallback_action_used: bool


REGISTERED_FALLBACK_ACTION = 0


def _model_failure_ranking() -> ActionRanking:
    """Preserve the fixed denominator with the registered MOVE_UP fallback."""

    return ActionRanking(
        action_scores=(0.0, 0.0, 0.0, 0.0, 0.0),
        ranked_actions=(0, 1, 2, 3, 4),
        selected_action=REGISTERED_FALLBACK_ACTION,
        guard=None,
        model_output_failure=True,
        fallback_action_used=True,
    )


def _validate_current_latent(value: torch.Tensor) -> None:
    if value.ndim != 3 or value.shape[0] != 1:
        raise ContractError("one-step planner requires one current latent [1,T,D]")
    if not torch.is_floating_point(value) or not torch.isfinite(value).all():
        raise ContractError("one-step planner latent must be finite floating point")


@torch.inference_mode()
def rank_one_step_actions(
    *,
    predictor: torch.nn.Module,
    readout: torch.nn.Module,
    current_vjepa_latent: torch.Tensor,
    typed_rule: int,
    residual_scale: float,
    score_semantics: ScoreSemantics,
    guard: RealHistoryGuard | None = None,
    level_id: str | None = None,
    current_rgb_sha256: str | None = None,
) -> ActionRanking:
    """Evaluate the same five-action interface at every non-terminal state.

    ``predictor`` must expose the qualified Stage 4B ``predict_next`` method.
    The old V2 readout is maximized, while calibrated V-cost is minimized.
    Stable action-index ordering resolves exact floating-point ties.
    """

    _validate_current_latent(current_vjepa_latent)
    if isinstance(typed_rule, bool) or typed_rule not in {0, 1}:
        raise ContractError("typed rule must encode same/cross as 0/1")
    if score_semantics not in {"higher_is_better", "lower_is_better"}:
        raise ContractError("unknown readout score semantics")
    if not math.isfinite(float(residual_scale)) or residual_scale <= 0:
        raise ContractError("one-step planner residual scale must be finite and positive")
    if not hasattr(predictor, "predict_next"):
        raise ContractError("predictor lacks the registered predict_next interface")
    if guard is not None:
        if level_id is None or current_rgb_sha256 is None:
            raise ContractError("guarded planning requires public level and RGB identities")
    elif level_id is not None or current_rgb_sha256 is not None:
        raise ContractError("stateless planning must not consume real-history identifiers")
    device = current_vjepa_latent.device
    current = current_vjepa_latent.expand(5, -1, -1)
    actions = torch.arange(5, dtype=torch.long, device=device)
    rules = torch.full((5,), typed_rule, dtype=torch.long, device=device)
    try:
        successors = predictor.predict_next(current, actions, rules, residual_scale)  # type: ignore[attr-defined]
        raw_scores = (
            readout(successors, rules)
            if score_semantics == "lower_is_better"
            else readout(successors)
        )
        scores = raw_scores.reshape(-1)
        if scores.shape != (5,) or not torch.isfinite(scores).all():
            return _model_failure_ranking()
    except torch.cuda.OutOfMemoryError as exc:
        raise InfrastructureError("one-step planner exhausted accelerator memory") from exc
    except (AttributeError, ContractError, RuntimeError, TypeError, ValueError):
        return _model_failure_ranking()
    values = tuple(float(value) for value in scores.detach().cpu())
    reverse = score_semantics == "higher_is_better"
    if reverse:
        ranked = tuple(sorted(range(5), key=lambda action: (-values[action], action)))
    else:
        ranked = tuple(sorted(range(5), key=lambda action: (values[action], action)))
    guard_decision: GuardDecision | None = None
    if guard is not None:
        guard_decision = guard.choose(
            level_id=str(level_id),
            current_rgb_sha256=str(current_rgb_sha256),
            ranked_actions=ranked,
        )
        selected = guard_decision.selected_action
    else:
        selected = ranked[0]
    return ActionRanking(
        action_scores=values,
        ranked_actions=ranked,
        selected_action=selected,
        guard=guard_decision,
        model_output_failure=False,
        fallback_action_used=False,
    )


__all__ = [
    "ActionRanking",
    "REGISTERED_FALLBACK_ACTION",
    "ScoreSemantics",
    "rank_one_step_actions",
]
