"""Exact core replay of raw actions and planner/guard receipts."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from switchdoor_stage7.controller import RealHistoryGuard, RealTransition
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    Rule,
    SwitchMapping,
    WorldSpec,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb
from switchdoor_three_level.solver import shortest_plan

from .config import PROTOCOL_ID
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .design import method_config, validate_roster
from .model_manifest import mean4_stack_sha256, validate_model_manifest
from .online import AspirationHistoryState, OnlineErrorGateState, RealActionObservation
from .population import validate_root_manifest
from .runner import (
    DECISION_SCHEMA,
    TRACE_SCHEMA,
    method_state_receipt,
    reconstruct_failed_plan,
    reconstruct_successful_plan,
    validate_loaded_stack_identity,
)
from .selection import OUTCOME_FIELDS

TRACE_FIELDS = {
    "schema",
    "protocol_id",
    "row_id",
    "root_id",
    "mapping",
    "base_family_id",
    "method_id",
    "method_config_sha256",
    "execution_stack_sha256",
    "loaded_stack_identity",
    "model_manifest_sha256",
    "roster_sha256",
    "wall_time_seconds",
    "levels",
}
LEVEL_FIELDS = {"level_id", "initial_rgb_sha256", "decisions"}
DECISION_FIELDS = {
    "decision_index",
    "before_rgb_sha256",
    "executed_action",
    "after_rgb_sha256",
    "terminated",
    "planner_receipt",
}
RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "row_id",
    "method_id",
    "method_config_sha256",
    "execution_stack_sha256",
    "planner_seed",
    "level_id",
    "decision_index",
    "current_real_rgb_sha256",
    "current_real_latent_sha256",
    "native_selected_action",
    "selected_action",
    "ranked_actions",
    "first_action_scores",
    "selected_sequence",
    "logical_node_count",
    "query_trace_sha256",
    "node_values",
    "node_values_sha256",
    "model_output_failure",
    "fallback_action_used",
    "failure_reason",
    "guard",
    "method_state_before",
    "feedback",
    "feedback_readout_node_count",
    "real_next_rgb_sha256",
    "real_next_latent_sha256",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def _world_spec(root: Mapping[str, Any], level_id: str) -> WorldSpec:
    rows = root.get(f"{level_id.lower()}_materialized_rows")
    if not isinstance(rows, list) or any(not isinstance(row, str) for row in rows):
        _fail("bound root lacks an exact materialized board")
    try:
        return WorldSpec.from_grid(rows)
    except (TypeError, ValueError) as exc:
        raise ContractError("bound root cannot construct the exact environment") from exc


def _sha_or_none(value: Any, *, label: str) -> str | None:
    if value is None:
        return None
    return require_sha256(value, label=label)


def _guard_payload(value: Any) -> dict[str, Any]:
    return {
        "selected_action": value.selected_action,
        "ranked_actions": list(value.ranked_actions),
        "masked_actions": list(value.masked_actions),
        "self_loop_masked_actions": list(value.self_loop_masked_actions),
        "cycle_masked_actions": list(value.cycle_masked_actions),
        "relaxation": value.relaxation,
        "all_actions_were_masked": value.all_actions_were_masked,
    }


def _validate_receipt_static(
    value: Mapping[str, Any],
    *,
    row: Mapping[str, Any],
    level_id: str,
    decision_index: int,
    current_rgb_sha256: str,
    method_state: Mapping[str, Any],
) -> dict[str, Any]:
    require_exact_fields(value, RECEIPT_FIELDS, label="planner decision receipt")
    if (
        value.get("schema") != DECISION_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("row_id") != row["row_id"]
        or value.get("method_id") != row["method_id"]
        or value.get("method_config_sha256") != row["method_config_sha256"]
        or value.get("execution_stack_sha256") != row["execution_stack_sha256"]
        or value.get("planner_seed") != row["planner_seed"]
        or value.get("level_id") != level_id
        or value.get("decision_index") != decision_index
        or value.get("current_real_rgb_sha256") != current_rgb_sha256
        or value.get("method_state_before") != method_state
    ):
        _fail("planner decision receipt identity or method state is invalid")
    _sha_or_none(value.get("current_real_latent_sha256"), label="current real latent")
    _sha_or_none(value.get("real_next_latent_sha256"), label="real-next latent")
    require_sha256(value.get("real_next_rgb_sha256"), label="real-next RGB")
    require_sha256(value.get("query_trace_sha256"), label="planner query trace")
    nodes = value.get("node_values")
    if not isinstance(nodes, list):
        _fail("planner node receipt set is not an array")
    seen_sequences: set[tuple[int, ...]] = set()
    for node in nodes:
        if not isinstance(node, Mapping) or set(node) != {
            "sequence",
            "latent_sha256",
            "member_costs",
        }:
            _fail("planner node receipt is malformed")
        sequence = node.get("sequence")
        costs = node.get("member_costs")
        if (
            not isinstance(sequence, list)
            or not sequence
            or any(
                not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < 5
                for action in sequence
            )
            or tuple(sequence) in seen_sequences
            or not isinstance(costs, list)
            or len(costs) != 4
            or any(
                isinstance(cost, bool)
                or not isinstance(cost, (int, float))
                or not math.isfinite(float(cost))
                for cost in costs
            )
        ):
            _fail("planner node sequence or four-head costs are malformed")
        seen_sequences.add(tuple(sequence))
        require_sha256(node.get("latent_sha256"), label="planner node latent")
    node_digest = require_sha256(value.get("node_values_sha256"), label="planner node values")
    if canonical_sha256(nodes) != node_digest:
        _fail("planner node receipt set digest does not match its content")
    if value.get("query_trace_sha256") != canonical_sha256([node["sequence"] for node in nodes]):
        _fail("planner query trace does not bind the ordered node receipt set")
    node_count = value.get("logical_node_count")
    maximum = int(method_config(row["method_id"])["max_nodes"])
    if (
        not isinstance(node_count, int)
        or isinstance(node_count, bool)
        or not 0 <= node_count <= maximum
        or len(nodes) != node_count
    ):
        _fail("planner logical node budget or receipt denominator is invalid")
    failure = value.get("model_output_failure")
    fallback = value.get("fallback_action_used")
    if not isinstance(failure, bool) or not isinstance(fallback, bool):
        _fail("planner model-failure flags are malformed")
    native = value.get("native_selected_action")
    selected = value.get("selected_action")
    ranking = value.get("ranked_actions")
    sequence = value.get("selected_sequence")
    if (
        not isinstance(native, int)
        or isinstance(native, bool)
        or not 0 <= native < 5
        or not isinstance(selected, int)
        or isinstance(selected, bool)
        or not 0 <= selected < 5
        or not isinstance(ranking, list)
        or sorted(ranking) != list(range(5))
        or ranking[0] != native
        or not isinstance(sequence, list)
        or not sequence
        or sequence[0] != native
        or any(
            not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < 5
            for action in sequence
        )
    ):
        _fail("planner native action, final action, ranking, or sequence is malformed")
    scores = value.get("first_action_scores")
    if not isinstance(scores, list) or len(scores) != 5:
        _fail("planner first-action score vector is malformed")
    if failure:
        if (
            native != 0
            or selected != 0
            or ranking != [0, 1, 2, 3, 4]
            or sequence != [0]
            or scores != [None] * 5
            or not fallback
            or value.get("guard") is not None
            or not isinstance(value.get("failure_reason"), str)
            or not value.get("failure_reason")
            or len(value["failure_reason"]) > 240
            or (bool(nodes) and value.get("current_real_latent_sha256") is None)
        ):
            _fail("model failure did not use the complete registered action-zero fallback")
        reconstructed = reconstruct_failed_plan(
            method_id=row["method_id"],
            node_rows=nodes,
            planner_seed=row["planner_seed"],
            method_state=method_state,
        )
        expected_failure = {
            "native_selected_action": reconstructed.selected_action,
            "ranked_actions": list(reconstructed.ranked_actions),
            "first_action_scores": [
                value if math.isfinite(value) else None
                for value in reconstructed.first_action_scores
            ],
            "selected_sequence": list(reconstructed.selected_sequence),
            "logical_node_count": reconstructed.logical_node_count,
            "query_trace_sha256": reconstructed.query_trace_sha256,
        }
        for field, expected_value in expected_failure.items():
            if value.get(field) != expected_value:
                _fail(f"failed planner receipt {field} does not reconstruct")
    else:
        if (
            fallback
            or value.get("failure_reason") is not None
            or value.get("current_real_latent_sha256") is None
            or any(
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                for score in scores
            )
        ):
            _fail("successful planner receipt has malformed model outputs")
        reconstructed = reconstruct_successful_plan(
            method_id=row["method_id"],
            node_rows=nodes,
            planner_seed=row["planner_seed"],
            method_state=method_state,
        )
        expected = {
            "native_selected_action": reconstructed.selected_action,
            "ranked_actions": list(reconstructed.ranked_actions),
            "first_action_scores": list(reconstructed.first_action_scores),
            "selected_sequence": list(reconstructed.selected_sequence),
            "logical_node_count": reconstructed.logical_node_count,
            "query_trace_sha256": reconstructed.query_trace_sha256,
        }
        for field, expected_value in expected.items():
            if value.get(field) != expected_value:
                _fail(f"planner receipt {field} does not reconstruct from registered search")
    return dict(value)


def _apply_feedback(
    receipt: Mapping[str, Any],
    *,
    row: Mapping[str, Any],
    before_sha: str,
    after_sha: str,
    action: int,
    current_latent_sha256: str | None,
    real_next_latent_sha256: str | None,
    error_state: OnlineErrorGateState,
    aspiration_state: AspirationHistoryState,
) -> None:
    method_id = row["method_id"]
    feedback = receipt.get("feedback")
    count = receipt.get("feedback_readout_node_count")
    if not isinstance(count, int) or isinstance(count, bool) or count not in {0, 1}:
        _fail("feedback readout node count is invalid")
    if method_id == "online_error_gate_h1_h3":
        if not isinstance(feedback, Mapping) or set(feedback) != {
            "kind",
            "normalized_latent_rms_error",
            "state_updated",
        }:
            _fail("online error-gate feedback receipt is malformed")
        error = feedback.get("normalized_latent_rms_error")
        updated = feedback.get("state_updated")
        has_executed_one_step = any(
            node.get("sequence") == [action] for node in receipt["node_values"]
        )
        invalid_error = (
            isinstance(error, bool)
            or not isinstance(error, (int, float))
            or not math.isfinite(float(error))
            or float(error) < 0
        )
        if (
            feedback.get("kind") != method_id
            or not isinstance(updated, bool)
            or count != 0
            or (
                updated
                and (
                    invalid_error
                    or current_latent_sha256 is None
                    or real_next_latent_sha256 is None
                    or not has_executed_one_step
                )
            )
            or (not updated and error is not None)
        ):
            _fail("online error-gate feedback semantics are invalid")
        if updated:
            error_state.observe_real_transition(float(error))
    elif method_id == "aspiration_history_h3":
        if not isinstance(feedback, Mapping) or set(feedback) != {
            "kind",
            "observed_real_next_cost_proxy",
            "state_updated",
        }:
            _fail("aspiration feedback receipt is malformed")
        cost = feedback.get("observed_real_next_cost_proxy")
        updated = feedback.get("state_updated")
        invalid_cost = (
            isinstance(cost, bool)
            or not isinstance(cost, (int, float))
            or not math.isfinite(float(cost))
        )
        if (
            feedback.get("kind") != method_id
            or not isinstance(updated, bool)
            or (updated and (invalid_cost or count != 1 or real_next_latent_sha256 is None))
            or (not updated and (cost is not None or count != 0))
        ):
            _fail("aspiration feedback semantics are invalid")
        if updated:
            aspiration_state.observe_real_transition(
                RealActionObservation(before_sha, action, after_sha, float(cost))
            )
    elif feedback is not None or count != 0:
        _fail("stateless method unexpectedly carries online feedback")


@dataclass(frozen=True, slots=True)
class _ReplayContext:
    design: dict[str, Any]
    model: dict[str, Any]
    roots: dict[str, Any]
    rows_by_id: dict[str, Mapping[str, Any]]
    roots_by_id: dict[str, Mapping[str, Any]]


def _context(
    *,
    roster: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    phase: str,
    shortlist_lock: Mapping[str, Any] | None,
    selection_lock: Mapping[str, Any] | None,
    selection_exclusion_union: Mapping[str, Any] | None,
    selection_root_manifest: Mapping[str, Any] | None,
) -> _ReplayContext:
    design = validate_roster(
        roster,
        phase=phase,
        shortlist_lock=shortlist_lock,
        selection_lock=selection_lock if phase == "confirmation" else None,
    )
    model = validate_model_manifest(model_manifest)
    roots = validate_root_manifest(
        root_manifest,
        exclusion_union=exclusion_union,
        phase=phase,
        selection_lock=selection_lock,
        selection_exclusion_union=selection_exclusion_union,
        selection_root_manifest=selection_root_manifest,
        shortlist_lock=shortlist_lock,
    )
    if (
        design["model_manifest_sha256"] != model["model_manifest_sha256"]
        or design["root_manifest_sha256"] != roots["root_manifest_sha256"]
    ):
        _fail("raw replay artifacts do not cross-bind")
    return _ReplayContext(
        design=design,
        model=model,
        roots=roots,
        rows_by_id={row["row_id"]: row for row in design["rows"]},
        roots_by_id={row["root_id"]: row for row in roots["roots"]},
    )


def _replay_validated(trace: Mapping[str, Any], context: _ReplayContext) -> dict[str, Any]:
    require_exact_fields(trace, TRACE_FIELDS, label="raw episode trace")
    row_id = trace.get("row_id")
    if row_id not in context.rows_by_id:
        _fail("raw trace row is not registered")
    row = context.rows_by_id[str(row_id)]
    root = context.roots_by_id.get(row["root_id"])
    if root is None:
        _fail("raw trace root is absent from its bound manifest")
    if (
        trace.get("schema") != TRACE_SCHEMA
        or trace.get("protocol_id") != PROTOCOL_ID
        or trace.get("root_id") != row["root_id"]
        or trace.get("mapping") != row["mapping"]
        or trace.get("base_family_id") != row["base_family_id"]
        or trace.get("method_id") != row["method_id"]
        or trace.get("method_config_sha256") != row["method_config_sha256"]
        or trace.get("execution_stack_sha256") != row["execution_stack_sha256"]
        or trace.get("execution_stack_sha256")
        != mean4_stack_sha256(context.model, row["base_family_id"])
        or trace.get("model_manifest_sha256") != context.model["model_manifest_sha256"]
        or trace.get("roster_sha256") != context.design["roster_sha256"]
    ):
        _fail("raw trace provenance is invalid")
    identity = trace.get("loaded_stack_identity")
    if not isinstance(identity, Mapping):
        _fail("raw trace lacks the actually loaded stack identity")
    validate_loaded_stack_identity(
        identity,
        model_manifest=context.model,
        base_family_id=row["base_family_id"],
    )
    levels = trace.get("levels")
    if (
        not isinstance(levels, list)
        or len(levels) != 2
        or any(not isinstance(level, Mapping) for level in levels)
        or [level.get("level_id") for level in levels] != ["L2", "L3"]
    ):
        _fail("raw trace must attempt exactly L2 then L3")
    try:
        rule = Rule(SwitchMapping(row["mapping"]))
    except ValueError as exc:
        raise ContractError("raw trace physical mapping is invalid") from exc
    completed_levels = 0
    cap_hits = 0
    episode_cost = 0
    total_nodes = 0
    failures = 0
    render_config = load_environment_config()["render"]
    for level in levels:
        require_exact_fields(level, LEVEL_FIELDS, label="raw trace level")
        level_id = level["level_id"]
        spec = _world_spec(root, level_id)
        exact_plan = shortest_plan(spec, rule)
        if exact_plan is None or not exact_plan:
            _fail("bound formal root is not solvable")
        cap = 3 * len(exact_plan)
        decisions = level.get("decisions")
        if not isinstance(decisions, list) or len(decisions) > cap:
            _fail("raw trace decisions exceed the registered action cap")
        state = initial_state(spec)
        current_rgb = hashlib.sha256(render_rgb(spec, state, render_config)).hexdigest()
        if level.get("initial_rgb_sha256") != current_rgb:
            _fail("raw trace initial RGB differs from the exact manifest world")
        guard = RealHistoryGuard()
        error_state = OnlineErrorGateState()
        aspiration_state = AspirationHistoryState()
        previous_real_next_latent_sha256: str | None = None
        for index, decision in enumerate(decisions):
            if state.terminated:
                _fail("raw trace contains actions after exact termination")
            if not isinstance(decision, Mapping):
                _fail("raw trace decision is not an object")
            require_exact_fields(decision, DECISION_FIELDS, label="raw trace decision")
            if (
                decision.get("decision_index") != index
                or decision.get("before_rgb_sha256") != current_rgb
            ):
                _fail("raw trace decision order or before-RGB is invalid")
            action = decision.get("executed_action")
            if not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < 5:
                _fail("raw trace executed action is malformed")
            expected_state = method_state_receipt(
                row["method_id"],
                error_state=error_state,
                aspiration_state=aspiration_state,
                current_rgb_sha256=current_rgb,
            )
            receipt = decision.get("planner_receipt")
            if not isinstance(receipt, Mapping):
                _fail("raw trace lacks a planner decision receipt")
            validated = _validate_receipt_static(
                receipt,
                row=row,
                level_id=level_id,
                decision_index=index,
                current_rgb_sha256=current_rgb,
                method_state=expected_state,
            )
            if (
                index > 0
                and validated["current_real_latent_sha256"] != previous_real_next_latent_sha256
            ):
                _fail("current real latent does not chain from the previous real-next latent")
            if validated["model_output_failure"]:
                if action != 0:
                    _fail("model-output failure action is not zero")
            else:
                guard_decision = guard.choose(
                    level_id=level_id,
                    current_rgb_sha256=current_rgb,
                    ranked_actions=tuple(validated["ranked_actions"]),
                )
                if validated.get("guard") != _guard_payload(guard_decision):
                    _fail("common real-history guard receipt does not replay")
                if (
                    action != guard_decision.selected_action
                    or action != validated["selected_action"]
                ):
                    _fail("executed action differs from the common guarded planner action")
            next_state = step(spec, state, ACTIONS[action], rule)
            after_rgb = hashlib.sha256(render_rgb(spec, next_state, render_config)).hexdigest()
            if (
                decision.get("after_rgb_sha256") != after_rgb
                or validated.get("real_next_rgb_sha256") != after_rgb
                or decision.get("terminated") is not next_state.terminated
            ):
                _fail("raw action transition differs from exact environment replay")
            _apply_feedback(
                validated,
                row=row,
                before_sha=current_rgb,
                after_sha=after_rgb,
                action=action,
                current_latent_sha256=validated["current_real_latent_sha256"],
                real_next_latent_sha256=validated["real_next_latent_sha256"],
                error_state=error_state,
                aspiration_state=aspiration_state,
            )
            previous_real_next_latent_sha256 = validated["real_next_latent_sha256"]
            guard.record(RealTransition(level_id, current_rgb, action, after_rgb))
            state = next_state
            current_rgb = after_rgb
            total_nodes += validated["logical_node_count"]
            failures += int(validated["model_output_failure"])
            if state.terminated and index != len(decisions) - 1:
                _fail("raw trace failed to stop at exact termination")
        if state.terminated:
            completed_levels += 1
            episode_cost += len(decisions)
        else:
            if len(decisions) != cap:
                _fail("non-terminal raw trace ended before the registered cap")
            cap_hits += 1
            episode_cost += cap
    wall = trace.get("wall_time_seconds")
    if (
        isinstance(wall, bool)
        or not isinstance(wall, (int, float))
        or not math.isfinite(float(wall))
        or wall < 0
    ):
        _fail("raw trace wall time is malformed")
    result = {
        "row_id": row_id,
        "full_two_level_completion": completed_levels == 2,
        "completed_levels": completed_levels,
        "episode_penalized_primitive_action_cost": episode_cost,
        "cap_rate": cap_hits / 2,
        "predictor_node_count": total_nodes,
        "model_output_failure_count": failures,
    }
    require_exact_fields(result, OUTCOME_FIELDS, label="replayed outcome")
    return result


def replay_trace(
    trace: Mapping[str, Any],
    *,
    roster: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    phase: str,
    shortlist_lock: Mapping[str, Any] | None = None,
    selection_lock: Mapping[str, Any] | None = None,
    selection_exclusion_union: Mapping[str, Any] | None = None,
    selection_root_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate once and rebuild completion/cost/caps from raw actions."""

    context = _context(
        roster=roster,
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_manifest=model_manifest,
        phase=phase,
        shortlist_lock=shortlist_lock,
        selection_lock=selection_lock,
        selection_exclusion_union=selection_exclusion_union,
        selection_root_manifest=selection_root_manifest,
    )
    return _replay_validated(trace, context)


def replay_all(
    traces: Sequence[Mapping[str, Any]],
    *,
    roster: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    phase: str,
    shortlist_lock: Mapping[str, Any] | None = None,
    selection_lock: Mapping[str, Any] | None = None,
    selection_exclusion_union: Mapping[str, Any] | None = None,
    selection_root_manifest: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    context = _context(
        roster=roster,
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_manifest=model_manifest,
        phase=phase,
        shortlist_lock=shortlist_lock,
        selection_lock=selection_lock,
        selection_exclusion_union=selection_exclusion_union,
        selection_root_manifest=selection_root_manifest,
    )
    expected = set(context.rows_by_id)
    if len(traces) != len(expected):
        _fail("raw trace fixed denominator is incomplete")
    observed = set()
    outcomes = []
    for trace in traces:
        row_id = trace.get("row_id") if isinstance(trace, Mapping) else None
        if row_id not in expected or row_id in observed:
            _fail("raw trace row is missing, duplicate, or extra")
        observed.add(row_id)
        outcomes.append(_replay_validated(trace, context))
    return sorted(outcomes, key=lambda row: row["row_id"])


def trace_set_sha256(traces: Sequence[Mapping[str, Any]]) -> str:
    if any(
        not isinstance(row, Mapping) or not isinstance(row.get("row_id"), str) for row in traces
    ):
        _fail("raw trace set contains a malformed row")
    return canonical_sha256(sorted((dict(row) for row in traces), key=lambda row: row["row_id"]))


__all__ = [
    "DECISION_SCHEMA",
    "TRACE_SCHEMA",
    "replay_all",
    "replay_trace",
    "trace_set_sha256",
]
