from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from .config import ContractError, stable_domain_seed
from .env import (
    Action,
    Layout,
    State,
    TargetColor,
    intent_cost,
    normalize_color,
    opposite_color,
    plan_to_intent,
    step,
    teacher_single_intent_cost,
)


@dataclass(frozen=True, slots=True)
class PolicyContext:
    root_id: str
    panel: str
    level_index: int
    layout: Layout
    state: State
    belief: tuple[float, float]
    visited_public_states: frozenset[tuple[int, int, bool]]
    step_index: int
    repetition: int
    random_seed: int
    scripted_order: str | None = None
    committed_intent: TargetColor | None = None


@dataclass(frozen=True, slots=True)
class Decision:
    arm: str
    intent: TargetColor
    action: Action
    candidate_evaluations: dict[str, dict[str, Any]]
    selected_by: str


def public_state_key(state: State) -> tuple[int, int, bool]:
    return state.agent.row, state.agent.col, bool(state.door_open)


def _validate_belief(belief: tuple[float, float]) -> None:
    if len(belief) != 2 or any(value < 0.0 for value in belief):
        raise ContractError("belief must be a non-negative pair")
    if abs(sum(belief) - 1.0) > 1e-9:
        raise ContractError("belief must sum to one")


def _generic_contingent_cost(context: PolicyContext, first: TargetColor) -> float:
    """One full feedback-tree cost without calling the teacher implementation."""

    _validate_belief(context.belief)
    expected = 0.0
    for true_target, probability in zip(TargetColor, context.belief, strict=True):
        if probability:
            expected += probability * intent_cost(
                context.layout,
                context.state,
                first,
                true_target,
            )
    return float(expected)


def _candidate_evaluations(
    context: PolicyContext,
    *,
    include_active_contingent: bool,
    include_independent_teacher: bool,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for index, color in enumerate(TargetColor):
        plan = plan_to_intent(context.layout, context.state, color)
        simulated = context.state
        newly_visited = 0
        for action in plan:
            simulated = step(context.layout, simulated, action, None)
            key = public_state_key(simulated)
            newly_visited += int(key not in context.visited_public_states)
        result[color.value] = {
            "plan": [action.name for action in plan],
            "first_probe_cost": len(plan),
            "executable_factual_entry": bool(plan),
            "new_public_states": newly_visited,
            "active_contingent_cost": (
                _generic_contingent_cost(context, color)
                if plan and include_active_contingent
                else None
            ),
            "teacher_contingent_cost": (
                teacher_single_intent_cost(
                    context.layout,
                    context.state,
                    context.belief,
                    color,
                )
                if plan and include_independent_teacher
                else None
            ),
            "posterior_probability": context.belief[index],
        }
    return result


def _available_colors(
    context: PolicyContext,
    candidates: dict[str, dict[str, Any]],
) -> tuple[TargetColor, ...]:
    available = tuple(
        color for color in TargetColor if int(candidates[color.value]["first_probe_cost"]) > 0
    )
    if available:
        return available
    # A nonterminal state on one goal must route to the other goal; trying to "enter" the
    # current cell again is not a factual action and is therefore not a candidate macro.
    for color in TargetColor:
        if context.state.agent != context.layout.green_goal and color is TargetColor.GREEN:
            return (color,)
        if context.state.agent != context.layout.blue_goal and color is TargetColor.BLUE:
            return (color,)
    raise ContractError("no executable target intent")


def _resolved_color(belief: tuple[float, float]) -> TargetColor | None:
    if belief[0] >= 1.0 - 1e-9:
        return TargetColor.GREEN
    if belief[1] >= 1.0 - 1e-9:
        return TargetColor.BLUE
    return None


def _argmin(
    colors: tuple[TargetColor, ...],
    values: dict[TargetColor, float],
) -> TargetColor:
    return min(colors, key=lambda color: (values[color], 0 if color is TargetColor.GREEN else 1))


def _argmax(
    colors: tuple[TargetColor, ...],
    values: dict[TargetColor, float],
) -> TargetColor:
    return max(colors, key=lambda color: (values[color], 1 if color is TargetColor.GREEN else 0))


def choose_intent(
    arm: str,
    context: PolicyContext,
    *,
    privileged_target: TargetColor | str | None = None,
) -> tuple[TargetColor, dict[str, dict[str, Any]], str]:
    """Choose a public intent. Only the explicit oracle arm may receive private target."""

    if arm != "oracle_target" and privileged_target is not None:
        raise ContractError(f"private target was passed to public arm {arm}")
    candidates = _candidate_evaluations(
        context,
        include_active_contingent=arm != "bayes_goal_teacher",
        include_independent_teacher=arm == "bayes_goal_teacher",
    )
    available = _available_colors(context, candidates)
    resolved = _resolved_color(context.belief)
    if resolved is not None and resolved in available:
        return resolved, candidates, "resolved_public_belief"
    if context.committed_intent is not None and context.committed_intent in available:
        return context.committed_intent, candidates, "commit_until_factual_goal_feedback"

    if arm == "oracle_target":
        if privileged_target is None:
            raise ContractError("oracle_target requires its explicit privileged adapter")
        color = normalize_color(privileged_target)
        return color, candidates, "privileged_oracle_upper_bound"

    if arm == "scripted_v33":
        orders = {
            "green_first": (TargetColor.GREEN, TargetColor.BLUE),
            "blue_first": (TargetColor.BLUE, TargetColor.GREEN),
        }
        if context.scripted_order not in orders:
            raise ContractError("scripted_v33 requires a registered probe order")
        color = next(color for color in orders[context.scripted_order] if color in available)
        return color, candidates, f"scripted_{context.scripted_order}"

    if arm == "random_legal_cycle_safe":
        rng = random.Random(
            stable_domain_seed(
                context.random_seed,
                "random-policy",
                context.root_id,
                context.panel,
                context.level_index,
                context.repetition,
                context.step_index,
            )
        )
        return rng.choice(available), candidates, "registered_public_random_choice"

    first_cost = {color: float(candidates[color.value]["first_probe_cost"]) for color in available}
    if arm in {"nearest_first", "progress_only"}:
        return _argmin(available, first_cost), candidates, "minimum_cost_to_first_feedback"

    if arm == "novelty_only":
        novelty = {
            color: float(candidates[color.value]["new_public_states"]) for color in available
        }
        best_novelty = max(novelty.values())
        finalists = tuple(color for color in available if novelty[color] == best_novelty)
        return _argmin(finalists, first_cost), candidates, "maximum_public_state_novelty"

    if arm in {
        "active_goal_main",
        "no_feedback_update",
        "level_reset",
        "prior_blind",
    }:
        values = {
            color: float(candidates[color.value]["active_contingent_cost"]) for color in available
        }
        return _argmin(available, values), candidates, "generic_full_contingent_cost"

    if arm == "bayes_goal_teacher":
        values = {
            color: float(candidates[color.value]["teacher_contingent_cost"]) for color in available
        }
        return _argmin(available, values), candidates, "closed_form_bayes_teacher"

    raise ContractError(f"unregistered arm: {arm}")


def decide(
    arm: str,
    context: PolicyContext,
    *,
    privileged_target: TargetColor | str | None = None,
) -> Decision:
    intent, evaluations, selected_by = choose_intent(
        arm,
        context,
        privileged_target=privileged_target,
    )
    plan = plan_to_intent(context.layout, context.state, intent)
    if not plan:
        other = opposite_color(intent)
        plan = plan_to_intent(context.layout, context.state, other)
        if not plan:
            raise ContractError("selected intent has no executable primitive action")
        intent = other
        selected_by += "__zero_length_intent_redirect"
    return Decision(
        arm=arm,
        intent=intent,
        action=plan[0],
        candidate_evaluations=evaluations,
        selected_by=selected_by,
    )
