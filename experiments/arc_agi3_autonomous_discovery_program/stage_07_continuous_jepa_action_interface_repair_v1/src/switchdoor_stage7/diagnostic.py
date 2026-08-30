"""Bounded, model-free diagnostics over the complete Stage 6 formal panel."""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from switchdoor_ab.contracts import TypedRule
from switchdoor_ab.planning import shortest_plan_from_state
from switchdoor_stage6.capsule import _validated_valid_score
from switchdoor_stage6.contracts import ContractError as Stage6ContractError
from switchdoor_stage6.design import ARMS as STAGE6_ARMS
from switchdoor_stage6.design import FormalBlock, build_formal_schedule
from switchdoor_stage6.population import materialize_stage6_root
from switchdoor_stage6.replay import validate_primary_pair, validate_trajectory_replay
from switchdoor_three_level.model import (
    Action,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    step,
)

from .config import load_config
from .contracts import (
    ContractError,
    canonical_sha256,
    file_sha256,
    finite_number,
    read_json,
    require_sha256,
)

_DIAGNOSTIC_CONFIG = load_config()["stage6_bounded_diagnostic"]
SOURCE_PROTOCOL_ID = str(_DIAGNOSTIC_CONFIG["source_protocol_id"])
SOURCE_RESULT_STATE = str(_DIAGNOSTIC_CONFIG["required_source_result_state"])
LEVEL_IDS = tuple(str(value) for value in _DIAGNOSTIC_CONFIG["levels"])
if tuple(str(value) for value in _DIAGNOSTIC_CONFIG["arms"]) != STAGE6_ARMS:
    raise ContractError("Stage 6 diagnostic arm roster differs from the upstream protocol")


@cache
def _exact_distance(spec: WorldSpec, state: WorldState, mapping: SwitchMapping) -> int | None:
    typed = TypedRule.SAME_COLOR if mapping is SwitchMapping.SAME_COLOR else TypedRule.CROSS_COLOR
    plan = shortest_plan_from_state(spec, state, typed)
    return None if plan is None else len(plan)


def _score_digest(
    score: Mapping[str, Any],
    *,
    supplied_sha256: str | None,
    source_path: str | Path | None,
) -> str:
    """Bind either exact score-file bytes or the canonical in-memory object."""

    if source_path is None:
        expected = canonical_sha256(score)
    else:
        on_disk = read_json(source_path)
        if on_disk != dict(score):
            raise ContractError("Stage 6 score object differs from the referenced score file")
        expected = file_sha256(source_path)
    if supplied_sha256 is not None:
        supplied = require_sha256(supplied_sha256, label="Stage 6 source score")
        if supplied != expected:
            raise ContractError("Stage 6 source score digest does not match its source")
    return expected


def _validate_source_score(score: Mapping[str, Any]) -> str:
    try:
        validated = _validated_valid_score(score)
    except Stage6ContractError as exc:
        raise ContractError(f"Stage 6 formal score is invalid: {exc}") from exc
    if score.get("result_state") != SOURCE_RESULT_STATE:
        raise ContractError("bounded diagnostic requires the registered Stage 6 failure state")
    identity = validated.get("identity")
    if not isinstance(identity, Mapping):  # defensive against upstream API drift
        raise ContractError("validated Stage 6 score omitted its scientific identity")
    return require_sha256(identity.get("scientific_binding_id"), label="Stage 6 binding")


def _validate_formal_rows(
    rows: Sequence[Mapping[str, Any]], *, expected_binding_id: str
) -> tuple[tuple[FormalBlock, Mapping[str, Any]], ...]:
    """Validate the exact 384-block x 4-arm roster and every physical replay."""

    blocks = build_formal_schedule()
    block_map = {(block.root_id, block.mapping, block.lineage_id): block for block in blocks}
    expected = {
        (block.root_id, block.mapping, block.lineage_id, arm)
        for block in blocks
        for arm in STAGE6_ARMS
    }
    expected_blocks = int(_DIAGNOSTIC_CONFIG["formal_blocks"])
    expected_rows = int(_DIAGNOSTIC_CONFIG["trajectory_rows"])
    if (
        len(blocks) != expected_blocks
        or len(rows) != expected_rows
        or len(expected) != expected_rows
    ):
        raise ContractError("Stage 6 diagnostic denominator differs from 384 blocks x 4 arms")

    observed: dict[tuple[str, str, str, str], tuple[FormalBlock, Mapping[str, Any]]] = {}
    trajectory_ids: set[str] = set()
    try:
        for source in rows:
            identity = (
                str(source.get("root_id")),
                str(source.get("mapping")),
                str(source.get("lineage_id")),
                str(source.get("arm")),
            )
            if identity not in expected or identity in observed:
                raise ContractError("Stage 6 diagnostic roster has an unexpected or duplicate row")
            block = block_map[identity[:3]]
            row = validate_trajectory_replay(source, block)
            if (
                row.get("block_id") != block.block_id
                or row.get("reader_seed") != block.reader_seed
                or row.get("prior_stratum") != block.prior_stratum
                or row.get("prior_top_rule") != block.prior_top_rule
                or row.get("execution_order_index") != block.arm_order.index(identity[3]) + 1
            ):
                raise ContractError("Stage 6 diagnostic row differs from its frozen block")
            trajectory_id = row.get("trajectory_id")
            if (
                not isinstance(trajectory_id, str)
                or not trajectory_id
                or trajectory_id in trajectory_ids
            ):
                raise ContractError("Stage 6 diagnostic trajectory id is missing or duplicated")
            trajectory_ids.add(trajectory_id)
            binding = require_sha256(
                row.get("scientific_binding_id"), label="Stage 6 trajectory binding"
            )
            if binding != expected_binding_id:
                raise ContractError("Stage 6 trajectories and formal score use different bindings")
            observed[identity] = (block, row)
    except Stage6ContractError as exc:
        raise ContractError(f"Stage 6 trajectory replay failed: {exc}") from exc

    if set(observed) != expected:
        raise ContractError("Stage 6 diagnostic roster is incomplete")
    try:
        for block_key in block_map:
            validate_primary_pair(
                observed[(*block_key, "online_multi_belief_jepa")][1],
                observed[(*block_key, "reader_update_blocked_multi_belief_jepa")][1],
            )
    except Stage6ContractError as exc:
        raise ContractError(f"Stage 6 primary-pair replay failed: {exc}") from exc
    return tuple(observed[key] for key in sorted(observed))


def _margin(receipt: Mapping[str, Any]) -> float | None:
    scores = receipt.get("aggregate_action_scores")
    if scores is None:
        return None
    if not isinstance(scores, list) or len(scores) != 5:
        raise ContractError("valid Stage 6 JEPA decision lacks five aggregate action scores")
    ordered = sorted(
        (finite_number(value, label="Stage 6 aggregate action score") for value in scores),
        reverse=True,
    )
    return ordered[0] - ordered[1]


def _trajectory_metrics(row: Mapping[str, Any], block: FormalBlock) -> dict[str, dict[str, Any]]:
    """Reconstruct exact real states; count only steps carrying a JEPA receipt."""

    materialized = materialize_stage6_root(block.root_id)
    specs = tuple(level.spec for level in materialized.levels)
    mapping = SwitchMapping(str(row["mapping"]))
    physical_rule = Rule(mapping)
    result: dict[str, dict[str, Any]] = {}
    for level, spec, expected_level_id in zip(row["levels"], specs, LEVEL_IDS, strict=True):
        if level.get("level_id") != expected_level_id:
            raise ContractError("Stage 6 diagnostic level order changed")
        state = initial_state(spec)
        state_hashes: list[str] = []
        seen_state_actions: set[tuple[str, str]] = set()
        counts: Counter[str] = Counter()
        margins: list[float] = []
        for trace in level["traces"]:
            before_sha = str(trace["before_rgb_sha256"])
            after_sha = str(trace["after_rgb_sha256"])
            action = Action(str(trace["action"]))
            successor = step(spec, state, action, physical_rule)
            if not state_hashes:
                state_hashes.append(before_sha)
            receipt = trace.get("decision_receipt")
            if receipt is not None:
                if not isinstance(receipt, Mapping):
                    raise ContractError("Stage 6 JEPA decision receipt is malformed")
                counts["decision_count"] += 1
                unchanged = before_sha == after_sha
                counts["no_op_action_count"] += int(action is Action.INTERACT and unchanged)
                counts["self_loop_action_count"] += int(unchanged)
                counts["repeated_state_action_count"] += int(
                    (before_sha, action.value) in seen_state_actions
                )
                counts["short_cycle_count"] += int(not unchanged and after_sha in state_hashes[-2:])
                before_distance = _exact_distance(spec, state, mapping)
                after_distance = _exact_distance(spec, successor, mapping)
                counts["nonprogress_action_count"] += int(
                    not successor.terminated
                    and (
                        before_distance is None
                        or after_distance is None
                        or after_distance >= before_distance
                    )
                )
                counts["actual_choice_divergence_count"] += int(
                    trace.get("conditioned_vs_blind_action_changed") is True
                )
                value = _margin(receipt)
                if value is not None:
                    margins.append(value)
            seen_state_actions.add((before_sha, action.value))
            state_hashes.append(after_sha)
            state = successor
        result[expected_level_id] = {"counts": counts, "margins": margins}
    return result


def _cell(
    arm: str,
    level_id: str,
    *,
    trajectory_rows: int,
    counts: Counter[str],
    margins: Sequence[float],
) -> dict[str, Any]:
    if trajectory_rows != int(_DIAGNOSTIC_CONFIG["trajectory_rows_per_arm_level"]):
        raise ContractError("Stage 6 diagnostic arm x level cell must contain 384 trajectories")
    if not margins:
        raise ContractError("Stage 6 diagnostic cell has no valid V2 margin")
    decisions = counts["decision_count"]
    count_keys = (
        "no_op_action_count",
        "nonprogress_action_count",
        "self_loop_action_count",
        "repeated_state_action_count",
        "short_cycle_count",
        "actual_choice_divergence_count",
    )
    if decisions <= 0 or any(counts[key] > decisions for key in count_keys):
        raise ContractError("Stage 6 diagnostic count exceeds its JEPA-decision denominator")
    ordered = sorted(margins)
    result: dict[str, Any] = {
        "arm_id": arm,
        "level_id": level_id,
        "trajectory_rows": trajectory_rows,
        "decision_count": decisions,
        **{key: counts[key] for key in count_keys},
        "v2_margin_mean": statistics.fmean(ordered),
        "v2_margin_minimum": ordered[0],
        "v2_margin_median": statistics.median(ordered),
        "v2_margin_maximum": ordered[-1],
    }
    rate_keys = {
        "no_op_action_count": "no_op_rate",
        "nonprogress_action_count": "nonprogress_rate",
        "self_loop_action_count": "self_loop_rate",
        "repeated_state_action_count": "repeated_state_action_rate",
        "short_cycle_count": "short_cycle_rate",
        "actual_choice_divergence_count": "actual_choice_divergence_rate",
    }
    for count_key, rate_key in rate_keys.items():
        result[rate_key] = counts[count_key] / decisions
    return result


def build_stage6_bounded_diagnostic(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_score: Mapping[str, Any],
    source_score_sha256: str | None = None,
    source_score_path: str | Path | None = None,
) -> dict[str, Any]:
    """Replay all 1,536 Stage 6 rows and emit only 12 bounded aggregate cells."""

    score_sha = _score_digest(
        source_score,
        supplied_sha256=source_score_sha256,
        source_path=source_score_path,
    )
    binding_id = _validate_source_score(source_score)
    validated = _validate_formal_rows(rows, expected_binding_id=binding_id)
    cells: dict[tuple[str, str], dict[str, Any]] = {
        (arm, level): {"trajectory_rows": 0, "counts": Counter(), "margins": []}
        for arm in STAGE6_ARMS
        for level in LEVEL_IDS
    }
    for block, row in validated:
        arm = str(row["arm"])
        metrics = _trajectory_metrics(row, block)
        for level_id in LEVEL_IDS:
            destination = cells[(arm, level_id)]
            destination["trajectory_rows"] += 1
            destination["counts"].update(metrics[level_id]["counts"])
            destination["margins"].extend(metrics[level_id]["margins"])
    result = {
        "schema": "switchdoor-stage7-stage6-bounded-diagnostic-v1",
        "source_protocol_id": SOURCE_PROTOCOL_ID,
        "source_result_state": SOURCE_RESULT_STATE,
        "source_score_sha256": score_sha,
        "cells": [
            _cell(
                arm,
                level_id,
                trajectory_rows=cells[(arm, level_id)]["trajectory_rows"],
                counts=cells[(arm, level_id)]["counts"],
                margins=cells[(arm, level_id)]["margins"],
            )
            for arm in STAGE6_ARMS
            for level_id in LEVEL_IDS
        ],
        "diagnostic_only": bool(_DIAGNOSTIC_CONFIG["output"]["diagnostic_only"]),
        "used_for_selection": bool(_DIAGNOSTIC_CONFIG["output"]["used_for_selection"]),
    }
    # Keep this producer exactly aligned with the bounded capsule consumer.
    from .capsule import _safe_stage6_diagnostic

    _safe_stage6_diagnostic(result)
    return result


__all__ = ["build_stage6_bounded_diagnostic"]
