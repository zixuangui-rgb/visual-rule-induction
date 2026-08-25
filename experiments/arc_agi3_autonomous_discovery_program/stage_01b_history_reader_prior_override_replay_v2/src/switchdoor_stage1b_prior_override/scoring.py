"""Fixed-denominator, root-first confirmation scoring and report composition.

The scorer deliberately keeps the three registered views separate.  In
particular, natural prior weights are never reused by the conflict qualification
metrics.  Every model-output failure remains a row, receives zero efficiency, and
is treated as an intent mismatch.
"""

from __future__ import annotations

import copy
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from numbers import Integral
from typing import Any

import numpy as np

from .config import (
    MODEL_SEEDS,
    PANEL,
    PRIORS,
    PROTOCOL_ID,
    TARGETS,
    ContractError,
    condition_id,
    condition_role,
    factor_cells,
    natural_condition_weight,
    probability_pair,
    replay_arms,
    scientific_config_sha256,
    scientific_implementation_sha256,
    split_root_count,
    value_sha256,
)
from .lineage import EXPECTED_V1_CONFIRMATION_ROWS, EXPECTED_V1_FINAL_STATE
from .report import render_report
from .stats import factor_cell_key

FAILURE_INTENT = "MODEL_OUTPUT_FAILURE"
FORMAL_SPLIT = "confirmation"

_SYMBOLIC_ARMS = frozenset(
    {
        "exact_belief_replay",
        "level_reset_prior_only",
        "structured_history_oracle",
        "reader_computed_but_blocked",
    }
)
_VIEW_NAMES = ("conflict_equal", "consistent_equal", "natural_prior_weighted")


def _finite(value: object, *, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ContractError(f"{name} must be numeric") from error
    if not math.isfinite(result):
        raise ContractError(f"{name} must be finite")
    return result


def _row_cap(row: Mapping[str, Any]) -> int:
    value = row.get("shared_l2_action_cap", row.get("action_cap"))
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError("replay action cap must be an integer")
    result = int(value)
    if result <= 0:
        raise ContractError("shared L2 action cap must be positive")
    return result


def _row_cost(row: Mapping[str, Any]) -> int:
    value = row.get("l2_capped_cost", row.get("capped_cost"))
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ContractError("replay capped cost must be an integer")
    return int(value)


def _row_efficiency(row: Mapping[str, Any]) -> float:
    return _finite(row.get("l2_efficiency", row.get("efficiency")), name="l2_efficiency")


def _row_success(row: Mapping[str, Any]) -> bool:
    value = row.get("l2_success", row.get("success"))
    if not isinstance(value, bool):
        raise ContractError("replay row success must be boolean")
    return value


def _is_model_failure(row: Mapping[str, Any]) -> bool:
    status = row.get("status")
    marker = row.get("model_output_failure")
    if status not in {"OK", "MODEL_FAILURE"} or not isinstance(marker, bool):
        raise ContractError("replay status/model_output_failure contract changed")
    expected = status == "MODEL_FAILURE"
    if marker is not expected:
        raise ContractError("replay status contradicts model_output_failure")
    return expected


def _row_intent(row: Mapping[str, Any]) -> str:
    if _is_model_failure(row):
        return FAILURE_INTENT
    intent = row.get("first_intent")
    if intent not in TARGETS:
        raise ContractError("successful replay row lacks a registered first intent")
    return str(intent)


def _row_belief(row: Mapping[str, Any]) -> tuple[float, float] | None:
    if _is_model_failure(row):
        return None
    value = row.get("initial_belief", row.get("belief"))
    return probability_pair(value, name="replay initial belief")


def _trace(row: Mapping[str, Any]) -> list[Any]:
    value = row.get("trace")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError("replay row trace must be a sequence")
    return list(value)


def _branch_signature(row: Mapping[str, Any]) -> dict[str, Any]:
    required = (
        "l2_actions",
        "final_belief",
        "initial_public_state",
        "failure_code",
        "reader_calls",
        "branch_events_written_to_reader_history",
    )
    if any(key not in row for key in required):
        raise ContractError("planner branch row is missing a registered result field")
    return {
        "success": _row_success(row),
        "l2_actions": row["l2_actions"],
        "capped_cost": _row_cost(row),
        "action_cap": _row_cap(row),
        "efficiency": _row_efficiency(row),
        "first_intent": _row_intent(row),
        "initial_belief": _row_belief(row),
        "final_belief": row["final_belief"],
        "initial_public_state": row["initial_public_state"],
        "failure_code": row["failure_code"],
        "reader_calls": row["reader_calls"],
        "branch_events_written_to_reader_history": row["branch_events_written_to_reader_history"],
        "trace": _trace(row),
    }


def _diagnostics(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("diagnostics")
    if not isinstance(value, Mapping):
        raise ContractError("replay row lacks a diagnostics object")
    return value


def _model_failure_prediction_name(row: Mapping[str, Any]) -> str | None:
    """Return bounded registered provenance for a history-level model failure."""

    if not _is_model_failure(row):
        return None
    failure = _diagnostics(row).get("model_failure")
    if not isinstance(failure, Mapping):
        return None
    value = failure.get("prediction_name")
    return str(value) if isinstance(value, str) and value else None


def _diagnostic_branch(
    row: Mapping[str, Any],
    *,
    mapping_keys: Sequence[str],
    scalar_keys: Sequence[str] = (),
) -> Mapping[str, Any] | str:
    diagnostics = _diagnostics(row)
    for key in mapping_keys:
        value = diagnostics.get(key)
        if isinstance(value, Mapping):
            return value
    for key in scalar_keys:
        value = diagnostics.get(key)
        if value is not None:
            return str(value)
    raise ContractError(f"missing registered diagnostic: {mapping_keys[0]}")


def _diagnostic_intent(
    row: Mapping[str, Any],
    *,
    mapping_keys: Sequence[str],
    scalar_keys: Sequence[str] = (),
) -> str:
    if _is_model_failure(row):
        return FAILURE_INTENT
    value = _diagnostic_branch(row, mapping_keys=mapping_keys, scalar_keys=scalar_keys)
    if isinstance(value, str):
        intent = value
    else:
        if value.get("status") == "MODEL_FAILURE" or value.get("model_output_failure") is True:
            return FAILURE_INTENT
        intent = value.get("first_intent")
    if intent not in TARGETS:
        raise ContractError(f"diagnostic first intent is invalid: {mapping_keys[0]}")
    return str(intent)


def _diagnostic_bool(row: Mapping[str, Any], *keys: str) -> bool:
    diagnostics = _diagnostics(row)
    for key in keys:
        value = diagnostics.get(key)
        if isinstance(value, bool):
            return value
    raise ContractError(f"missing boolean diagnostic: {keys[0]}")


def _loso_efficiencies(row: Mapping[str, Any]) -> dict[str, float]:
    seeds = {str(seed) for seed in MODEL_SEEDS}
    diagnostics = _diagnostics(row)
    value = diagnostics.get("loso", diagnostics.get("loso_branches"))
    if _is_model_failure(row) and value is None:
        return {seed: 0.0 for seed in sorted(seeds, key=int)}
    if not isinstance(value, Mapping) or set(value) != seeds:
        raise ContractError("main row LOSO branch grid differs from the five frozen seeds")
    result: dict[str, float] = {}
    for seed in sorted(seeds, key=int):
        branch = value[seed]
        if not isinstance(branch, Mapping):
            raise ContractError(f"LOSO branch is malformed for dropped seed {seed}")
        if branch.get("status") == "MODEL_FAILURE" or branch.get("model_output_failure") is True:
            result[seed] = 0.0
            continue
        efficiency = _finite(
            branch.get("l2_efficiency", branch.get("efficiency")),
            name=f"LOSO {seed} efficiency",
        )
        if not 0.0 <= efficiency <= 1.0:
            raise ContractError("LOSO efficiency lies outside [0,1]")
        result[seed] = efficiency
    return result


def _validate_history_grid(
    config: Mapping[str, Any], histories: Sequence[Mapping[str, Any]]
) -> tuple[
    dict[str, Mapping[str, Any]],
    dict[str, tuple[str, str, str]],
    dict[str, list[Mapping[str, Any]]],
]:
    expected_histories = split_root_count(config, FORMAL_SPLIT) * len(PRIORS) * len(TARGETS)
    if len(histories) != expected_histories:
        raise ContractError(
            f"confirmation history denominator changed: {len(histories)} != {expected_histories}"
        )
    by_id: dict[str, Mapping[str, Any]] = {}
    by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    cells: dict[str, tuple[str, str, str]] = {}
    for history in histories:
        if (
            history.get("protocol_id") != PROTOCOL_ID
            or history.get("panel") != PANEL
            or history.get("split") != FORMAL_SPLIT
        ):
            raise ContractError("confirmation history protocol/panel/split identity changed")
        history_id = str(history.get("history_id", ""))
        root_id = str(history.get("root_id", ""))
        if not history_id or history_id in by_id or not root_id:
            raise ContractError("history identity is missing or duplicated")
        if str(history.get("dyad_id", "")) != root_id:
            raise ContractError("history root_id and dyad_id must be identical")
        prior = float(history.get("p_green", float("nan")))
        target = str(history.get("target", ""))
        expected_condition = condition_id(prior, target)
        if history.get("condition_id") != expected_condition:
            raise ContractError("history condition_id changed")
        if history.get("condition_role") != condition_role(prior, target):
            raise ContractError("history condition role changed")
        factor = history.get("factor_cell")
        if not isinstance(factor, Mapping):
            raise ContractError("history lacks factor_cell")
        cell = factor_cell_key(factor)
        old = cells.setdefault(root_id, cell)
        if old != cell:
            raise ContractError("one root occupies multiple factor cells")
        by_id[history_id] = history
        by_root[root_id].append(history)
    expected_conditions = {condition_id(prior, target) for prior in PRIORS for target in TARGETS}
    for root_id, root_histories in by_root.items():
        observed = {str(history["condition_id"]) for history in root_histories}
        if len(root_histories) != 4 or observed != expected_conditions:
            raise ContractError(f"root {root_id} lacks the complete prior-by-target grid")
    expected_roots = split_root_count(config, FORMAL_SPLIT)
    if len(by_root) != expected_roots:
        raise ContractError("confirmation independent-root denominator changed")
    cell_counts = Counter(cells.values())
    expected_cells = set(factor_cells(config))
    expected_per_cell = int(
        config["design"]["splits"][FORMAL_SPLIT]["independent_root_dyads_per_factor_cell"]
    )
    if set(cell_counts) != expected_cells or set(cell_counts.values()) != {expected_per_cell}:
        raise ContractError("confirmation roots are not exactly balanced over the 36 cells")
    return by_id, cells, dict(by_root)


def validate_confirmation_grid(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[tuple[str, str], Mapping[str, Any]],
    dict[str, tuple[str, str, str]],
    dict[str, list[Mapping[str, Any]]],
    dict[str, Any],
]:
    """Validate the exact 1,152 x 4 x 9 formal replay grid."""

    history_by_id, cells, histories_by_root = _validate_history_grid(config, histories)
    arms = replay_arms(config)
    expected_keys = {(history_id, arm) for history_id in history_by_id for arm in arms}
    expected_rows = len(expected_keys)
    if expected_rows != 41_472 or len(rows) != expected_rows:
        raise ContractError(
            f"formal replay row denominator changed: {len(rows)} != {expected_rows}"
        )
    observed: dict[tuple[str, str], Mapping[str, Any]] = {}
    row_ids: set[str] = set()
    failure_by_arm: Counter[str] = Counter()
    rows_by_arm: Counter[str] = Counter()
    success_by_arm: Counter[str] = Counter()
    unsuccessful_by_arm: Counter[str] = Counter()
    timeout_by_arm: Counter[str] = Counter()
    failure_codes_by_arm: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if (
            row.get("protocol_id") != PROTOCOL_ID
            or row.get("panel") != PANEL
            or row.get("split") != FORMAL_SPLIT
        ):
            raise ContractError("replay row protocol/panel/split identity changed")
        row_id = str(row.get("row_id", ""))
        history_id = str(row.get("history_id", ""))
        arm = str(row.get("arm", ""))
        if not row_id or row_id in row_ids:
            raise ContractError("replay row_id is missing or duplicated")
        row_ids.add(row_id)
        key = history_id, arm
        if key in observed or key not in expected_keys:
            raise ContractError("replay row is duplicated or outside the registered grid")
        history = history_by_id[history_id]
        for field in ("root_id", "dyad_id", "target", "condition_id", "condition_role"):
            if row.get(field) != history.get(field):
                raise ContractError(f"row/history binding differs at {field}")
        if not math.isclose(
            float(row.get("p_green", float("nan"))),
            float(history["p_green"]),
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ContractError("row/history p_green binding changed")
        if row.get("factor_cell") != history.get("factor_cell"):
            raise ContractError("row/history factor-cell binding changed")
        cap = _row_cap(row)
        expected_cap = int(history["l2_snapshot"]["action_cap"])
        if cap != expected_cap:
            raise ContractError("replay row action cap differs from its frozen L2 snapshot")
        cost = _row_cost(row)
        efficiency = _row_efficiency(row)
        success = _row_success(row)
        failure = _is_model_failure(row)
        trace = _trace(row)
        if "final_belief" not in row or "failure_code" not in row:
            raise ContractError("planner branch lacks final_belief or failure_code")
        actions = row.get("l2_actions")
        reader_calls = row.get("reader_calls")
        history_writeback = row.get("branch_events_written_to_reader_history")
        if (
            isinstance(actions, bool)
            or not isinstance(actions, Integral)
            or int(actions) < 0
            or int(actions) > cap
            or isinstance(reader_calls, bool)
            or not isinstance(reader_calls, Integral)
            or int(reader_calls) != 0
            or isinstance(history_writeback, bool)
            or not isinstance(history_writeback, Integral)
            or int(history_writeback) != 0
        ):
            raise ContractError(
                "planner branch action count, reader-call count or history-writeback differs"
            )
        initial_public_state = row.get("initial_public_state")
        if not isinstance(initial_public_state, Mapping):
            raise ContractError("planner branch lacks its initial public state")
        if failure:
            if arm in _SYMBOLIC_ARMS:
                raise ContractError(f"symbolic arm cannot be MODEL_FAILURE: {arm}")
            if (
                cost != cap
                or efficiency != 0.0
                or success
                or trace
                or int(actions) != cap
                or row.get("final_belief") is not None
                or row.get("failure_code") != "MODEL_OUTPUT_FAILURE"
            ):
                raise ContractError("MODEL_FAILURE row did not receive the registered worst score")
            failure_by_arm[arm] += 1
        else:
            if not 0 <= cost <= cap:
                raise ContractError("replay capped cost lies outside the shared cap")
            expected_efficiency = 1.0 - cost / cap
            if not math.isclose(efficiency, expected_efficiency, rel_tol=0.0, abs_tol=1e-12):
                raise ContractError("replay efficiency was not recomputed from capped cost")
            if success and cost != len(trace):
                raise ContractError("successful replay cost differs from its real trace length")
            if not success and cost != cap:
                raise ContractError("unsuccessful replay did not receive shared-cap cost")
            if int(actions) != len(trace):
                raise ContractError("planner l2_actions differs from its real trace length")
            _row_intent(row)
            _row_belief(row)
            probability_pair(row.get("final_belief"), name="replay final belief")
        failure_code = row.get("failure_code")
        failure_code_key = (
            "NONE" if failure_code is None or failure_code == "" else str(failure_code)
        )
        failure_codes_by_arm[arm][failure_code_key] += 1
        success_by_arm[arm] += int(success)
        unsuccessful_by_arm[arm] += int(not success)
        timeout_by_arm[arm] += int("TIMEOUT" in failure_code_key.upper())
        rows_by_arm[arm] += 1
        observed[key] = row
    missing = expected_keys - set(observed)
    extras = set(observed) - expected_keys
    if missing or extras:
        raise ContractError(
            f"formal replay grid is not closed: missing={len(missing)}, extras={len(extras)}"
        )
    actual_planner_branches = 0
    histories_with_current_reader_branches = 0
    histories_with_opposite_reader_branch = 0
    for history_id in history_by_id:
        caps = {_row_cap(observed[(history_id, arm)]) for arm in arms}
        if len(caps) != 1:
            raise ContractError("arms within one history used different L2 caps")
        main_ok = observed[(history_id, "reader_adapted_main")].get("status") == "OK"
        opposite_ok = observed[(history_id, "opposite_twin_history")].get("status") == "OK"
        for arm in (
            "postfeedback_tail_masked",
            "last_factual_win_t7",
            "key_event_direction_masked",
        ):
            if (observed[(history_id, arm)].get("status") == "OK") != main_ok:
                raise ContractError(
                    "current-history reader arms disagree on their shared cache status"
                )
        if opposite_ok and not main_ok:
            raise ContractError("opposite-history branch ran while the current reader row failed")
        main_status = "OK" if main_ok else "MODEL_FAILURE"
        blocked_status = _diagnostics(observed[(history_id, "reader_computed_but_blocked")]).get(
            "computed_reader_status"
        )
        if blocked_status != main_status:
            raise ContractError(
                "blocked diagnostic computed_reader_status differs from the main reader row"
            )
        diagnostic_counts: set[int] = set()
        for arm in arms:
            raw_count = _diagnostics(observed[(history_id, arm)]).get(
                "actual_planner_branch_executions_for_history"
            )
            if isinstance(raw_count, bool) or not isinstance(raw_count, Integral):
                raise ContractError("replay row lacks an integer actual planner-branch count")
            diagnostic_counts.add(int(raw_count))
        if len(diagnostic_counts) != 1:
            raise ContractError("rows within one history disagree on actual planner branches")
        actual_count = diagnostic_counts.pop()
        expected_actual = 4 + (10 if main_ok else 0) + (1 if opposite_ok else 0)
        if actual_count != expected_actual:
            raise ContractError("actual planner-branch count contradicts reader branch statuses")
        actual_planner_branches += actual_count
        histories_with_current_reader_branches += int(main_ok)
        histories_with_opposite_reader_branch += int(opposite_ok)
    potential_planner_branches = len(history_by_id) * 15
    denominator = {
        "status": "PASS",
        "formal_split": FORMAL_SPLIT,
        "independent_roots": len(histories_by_root),
        "histories": len(history_by_id),
        "arms_per_history": len(arms),
        "expected_rows": expected_rows,
        "observed_rows": len(rows),
        "missing_rows": 0,
        "duplicate_rows": 0,
        "invalid_rows": 0,
        "rows_by_arm": dict(sorted(rows_by_arm.items())),
        "successful_rows_by_arm": dict(sorted(success_by_arm.items())),
        "unsuccessful_rows_by_arm": dict(sorted(unsuccessful_by_arm.items())),
        "timeout_rows_by_arm": dict(sorted(timeout_by_arm.items())),
        "failure_code_counts_by_arm": {
            arm: dict(sorted(failure_codes_by_arm[arm].items())) for arm in arms
        },
        "model_output_failure_rows": int(sum(failure_by_arm.values())),
        "model_output_failure_rows_by_arm": dict(sorted(failure_by_arm.items())),
        "model_failures_retained_with_zero_efficiency": True,
        "formal_rows_are_result_records_not_planner_execution_count": True,
        "actual_planner_branch_executions": actual_planner_branches,
        "registered_potential_planner_branch_executions_if_no_model_failures": (
            potential_planner_branches
        ),
        "planner_branches_not_executed_due_model_output_failures": (
            potential_planner_branches - actual_planner_branches
        ),
        "actual_base_symbolic_branches_including_exact_flipped": len(history_by_id) * 4,
        "actual_p2_derived_branches": histories_with_current_reader_branches,
        "actual_loso_derived_branches": (histories_with_current_reader_branches * len(MODEL_SEEDS)),
        "actual_opposite_history_branches": histories_with_opposite_reader_branch,
        "blocked_rows_copy_reset_without_new_planner_execution": True,
    }
    return observed, cells, histories_by_root, denominator


def _view_weights(config: Mapping[str, Any], view: str) -> dict[str, float]:
    if view == "conflict_equal":
        return {"p0.1_target_green": 0.5, "p0.9_target_blue": 0.5}
    if view == "consistent_equal":
        return {"p0.1_target_blue": 0.5, "p0.9_target_green": 0.5}
    if view == "natural_prior_weighted":
        return {
            condition_id(prior, target): natural_condition_weight(config, prior, target)
            for prior in PRIORS
            for target in TARGETS
        }
    if view == "full_grid_equal":
        return {condition_id(prior, target): 0.25 for prior in PRIORS for target in TARGETS}
    raise ContractError(f"unknown analysis view: {view}")


def _root_reduce(
    config: Mapping[str, Any],
    histories_by_root: Mapping[str, Sequence[Mapping[str, Any]]],
    view: str,
    value: Callable[[Mapping[str, Any]], float],
) -> dict[str, float]:
    weights = _view_weights(config, view)
    result: dict[str, float] = {}
    for root_id, histories in histories_by_root.items():
        selected = [history for history in histories if history["condition_id"] in weights]
        observed = {str(history["condition_id"]) for history in selected}
        if observed != set(weights):
            raise ContractError(f"root {root_id} lacks a complete {view} view")
        total = sum(weights[str(history["condition_id"])] for history in selected)
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ContractError(f"{view} condition weights do not sum to one")
        root_value = sum(
            weights[str(history["condition_id"])]
            * _finite(value(history), name=f"{view} root metric")
            for history in selected
        )
        result[root_id] = float(root_value)
    return result


def _bootstrap_many(
    config: Mapping[str, Any],
    metrics: Mapping[str, Mapping[str, float]],
    cells: Mapping[str, tuple[str, str, str]],
) -> dict[str, dict[str, float | int]]:
    if not metrics:
        raise ContractError("confirmation scoring received no root metrics")
    root_order = sorted(cells)
    root_set = set(root_order)
    names = tuple(metrics)
    for name, values in metrics.items():
        if set(values) != root_set:
            raise ContractError(f"root metric denominator differs: {name}")
    matrix = np.asarray(
        [[_finite(metrics[name][root], name=name) for name in names] for root in root_order],
        dtype=np.float64,
    )
    by_cell: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, root in enumerate(root_order):
        by_cell[cells[root]].append(index)
    expected_cells = set(factor_cells(config))
    expected_per_cell = int(
        config["design"]["splits"][FORMAL_SPLIT]["independent_root_dyads_per_factor_cell"]
    )
    if set(by_cell) != expected_cells or {len(value) for value in by_cell.values()} != {
        expected_per_cell
    }:
        raise ContractError("root bootstrap does not contain the registered 36 x 32 blocks")
    bootstrap = config["statistics"]["bootstrap"]
    replicates = int(bootstrap["replicates"])
    confidence = float(bootstrap["confidence_level"])
    rng = np.random.default_rng(int(bootstrap["seed"]))
    points = np.zeros(len(names), dtype=np.float64)
    sampled = np.zeros((replicates, len(names)), dtype=np.float64)
    for cell in sorted(by_cell):
        indices = np.asarray(by_cell[cell], dtype=np.int64)
        values = matrix[indices]
        points += values.mean(axis=0) / len(by_cell)
        counts = rng.multinomial(len(indices), [1.0 / len(indices)] * len(indices), size=replicates)
        sampled += (counts @ values / len(indices)) / len(by_cell)
    alpha = (1.0 - confidence) / 2.0
    lower = np.quantile(sampled, alpha, axis=0)
    upper = np.quantile(sampled, 1.0 - alpha, axis=0)
    return {
        name: {
            "estimate": float(points[index]),
            "ci_lower": float(lower[index]),
            "ci_upper": float(upper[index]),
            "root_sd": float(matrix[:, index].std(ddof=1)),
            "independent_roots": len(root_order),
            "factor_cells": len(by_cell),
            "roots_per_factor_cell": expected_per_cell,
            "bootstrap_replicates": replicates,
            "bootstrap_seed": int(bootstrap["seed"]),
            "confidence_level": confidence,
        }
        for index, name in enumerate(names)
    }


def _cell_heterogeneity(
    root_values: Mapping[str, float],
    cells: Mapping[str, tuple[str, str, str]],
) -> dict[str, Any]:
    """Summarise registered-cell variation descriptively, never as a gate."""

    if set(root_values) != set(cells):
        raise ContractError("heterogeneity metric root denominator differs")
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for root_id, value in root_values.items():
        grouped[cells[root_id]].append(_finite(value, name="cell heterogeneity value"))
    cell_means = {
        "/".join(cell): float(sum(values) / len(values)) for cell, values in sorted(grouped.items())
    }
    if len(cell_means) != 36 or {len(values) for values in grouped.values()} != {32}:
        raise ContractError("heterogeneity summary does not contain the formal 36 x 32 grid")
    ordered = sorted(cell_means.items())
    worst_id, worst_value = min(ordered, key=lambda item: (item[1], item[0]))
    best_id, best_value = max(ordered, key=lambda item: (item[1], item[0]))
    values = np.asarray([value for _, value in ordered], dtype=np.float64)
    return {
        "metric": "conflict reader_adapted_main minus exact_belief_replay L2 efficiency",
        "role": "DESCRIPTIVE_ONLY_NOT_A_GATE",
        "factor_cells": len(cell_means),
        "roots_per_factor_cell": 32,
        "equal_cell_mean": float(values.mean()),
        "cell_mean_sd": float(values.std(ddof=1)),
        "cell_mean_min": float(worst_value),
        "cell_mean_max": float(best_value),
        "worst_cell_id": worst_id,
        "best_cell_id": best_id,
        "cell_means": cell_means,
    }


def _belief_metrics(
    config: Mapping[str, Any],
    histories_by_root: Mapping[str, Sequence[Mapping[str, Any]]],
    rows: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    arm: str,
    view: str,
) -> dict[str, float | int]:
    weights = _view_weights(config, view)
    values: list[dict[str, float]] = []
    failures = 0
    for root_histories in histories_by_root.values():
        for history in root_histories:
            condition = str(history["condition_id"])
            if condition not in weights:
                continue
            row = rows[(str(history["history_id"]), arm)]
            weight = weights[condition]
            failure = _is_model_failure(row)
            if failure:
                failures += 1
                correct_probability = 1e-12
                brier = 2.0
                accuracy = 0.0
                confidence = 1.0
            else:
                belief = _row_belief(row)
                assert belief is not None
                target_green = history["target"] == "green"
                correct_probability = belief[0] if target_green else belief[1]
                brier = (belief[0] - float(target_green)) ** 2 + (
                    belief[1] - float(not target_green)
                ) ** 2
                prediction = "green" if belief[0] >= belief[1] else "blue"
                accuracy = float(prediction == history["target"])
                confidence = max(belief)
            values.append(
                {
                    "correct": max(float(correct_probability), 1e-12),
                    "brier": float(brier),
                    "accuracy": float(accuracy),
                    "confidence": float(confidence),
                    "weight": float(weight),
                    "failure": float(failure),
                }
            )
    if not values:
        raise ContractError(f"belief metric has no rows: {arm}/{view}")
    total = sum(value["weight"] for value in values)
    nll = sum(-math.log(value["correct"]) * value["weight"] for value in values) / total
    brier = sum(value["brier"] * value["weight"] for value in values) / total
    accuracy = sum(value["accuracy"] * value["weight"] for value in values) / total
    overconfident_wrong = (
        sum(
            float(value["accuracy"] == 0.0 and value["confidence"] >= 0.9) * value["weight"]
            for value in values
        )
        / total
    )
    ece = 0.0
    for lower in np.linspace(0.5, 0.95, 10):
        upper = float(lower + 0.05)
        selected = [
            value
            for value in values
            if value["confidence"] >= lower
            and (value["confidence"] < upper or math.isclose(upper, 1.0))
        ]
        selected_weight = sum(value["weight"] for value in selected)
        if selected_weight:
            bin_accuracy = (
                sum(value["accuracy"] * value["weight"] for value in selected) / selected_weight
            )
            bin_confidence = (
                sum(value["confidence"] * value["weight"] for value in selected) / selected_weight
            )
            ece += selected_weight / total * abs(bin_accuracy - bin_confidence)
    return {
        "NLL": float(nll),
        "Brier": float(brier),
        "accuracy": float(accuracy),
        "ECE": float(ece),
        "overconfident_wrong_fraction": float(overconfident_wrong),
        "model_output_failure_fraction": float(
            sum(value["failure"] * value["weight"] for value in values) / total
        ),
        "nll_probability_floor": 1e-12,
        "model_failure_brier_penalty": 2.0,
        "rows": len(values),
        "model_output_failure_rows": failures,
    }


def _directional_override(
    config: Mapping[str, Any],
    histories_by_root: Mapping[str, Sequence[Mapping[str, Any]]],
    rows: Mapping[tuple[str, str], Mapping[str, Any]],
    cells: Mapping[str, tuple[str, str, str]],
) -> dict[str, float | int | str]:
    by_cell: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    eligible_rows = 0
    roots_with_eligible = 0
    for root_id, histories in histories_by_root.items():
        numerator = 0
        denominator = 0
        for history in histories:
            if history["condition_role"] != "prior_conflict":
                continue
            history_id = str(history["history_id"])
            exact = rows[(history_id, "exact_belief_replay")]
            reset = rows[(history_id, "level_reset_prior_only")]
            if _row_intent(exact) == _row_intent(reset):
                continue
            denominator += 1
            reader = rows[(history_id, "reader_adapted_main")]
            numerator += int(_row_intent(reader) == _row_intent(exact))
        eligible_rows += denominator
        roots_with_eligible += int(denominator > 0)
        by_cell[cells[root_id]].append((numerator, denominator))
    expected_cells = set(factor_cells(config))
    if set(by_cell) != expected_cells:
        raise ContractError("directional-override subdenominator lost factor cells")
    cell_rates = []
    cells_without_eligible_rows: list[str] = []
    total_numerator = 0
    total_denominator = 0
    for cell in sorted(by_cell):
        numerator = sum(value[0] for value in by_cell[cell])
        denominator = sum(value[1] for value in by_cell[cell])
        if denominator <= 0:
            cells_without_eligible_rows.append("/".join(cell))
            continue
        total_numerator += numerator
        total_denominator += denominator
        cell_rates.append(numerator / denominator)
    if total_denominator <= 0:
        return {
            "estimate": None,
            "eligible_history_rows": 0,
            "roots_with_at_least_one_eligible_history": 0,
            "independent_roots_total": len(histories_by_root),
            "factor_cells_with_eligible_rows": 0,
            "factor_cells_without_eligible_rows": sorted(cells_without_eligible_rows),
            "denominator_definition": (
                "prior-conflict rows where exact and reset first intents differ"
            ),
            "qualification_gate": "NONE_REPORT_ONLY",
        }
    return {
        "estimate": float(total_numerator / total_denominator),
        "cell_equal_estimate_over_cells_with_eligible_rows": float(
            sum(cell_rates) / len(cell_rates)
        ),
        "eligible_history_rows": eligible_rows,
        "roots_with_at_least_one_eligible_history": roots_with_eligible,
        "independent_roots_total": len(histories_by_root),
        "factor_cells_with_eligible_rows": len(cell_rates),
        "factor_cells_without_eligible_rows": sorted(cells_without_eligible_rows),
        "denominator_definition": "prior-conflict rows where exact and reset first intents differ",
        "qualification_gate": "NONE_REPORT_ONLY",
    }


def _gate(
    gate_id: str,
    view: str,
    summary: Mapping[str, Any],
    *,
    metric_key: str,
    point_min: float,
    ci_lower_min: float | None = None,
    strict_ci: bool = False,
    gate_family: str,
) -> dict[str, Any]:
    point = float(summary["estimate"])
    passed = point >= float(point_min)
    if ci_lower_min is not None:
        lower = float(summary["ci_lower"])
        passed = passed and (lower > ci_lower_min if strict_ci else lower >= ci_lower_min)
    status = "PASS" if passed else "FAIL"
    family_implications = {
        "confirmation_assay": (
            "required model-free confirmation-assay component; a clean FAIL stops before "
            "learned inference"
        ),
        "upstream_t7": (
            "a FAIL routes to upstream-T7 indeterminate only when last-WIN evidence is "
            "independently attributable"
        ),
        "main": (
            "a failed main gate is adjudicated by its CI upper bound as inconclusive or "
            "clearly negative"
        ),
        "causal": "failure blocks a causal qualification claim when the main gates pass",
        "specificity": (
            "failure blocks a specificity qualification claim when the main gates pass"
        ),
        "validity": "failure makes the scientific contract invalid",
    }
    return {
        "gate_id": gate_id,
        "gate_family": gate_family,
        "view": view,
        "estimate": point,
        "ci_lower": summary.get("ci_lower"),
        "ci_upper": summary.get("ci_upper"),
        "threshold": {
            "point_min": float(point_min),
            "ci_lower_min": None if ci_lower_min is None else float(ci_lower_min),
            "strict_ci_lower": bool(strict_ci),
        },
        "status": status,
        "evidence": {
            "source": "root_first_confirmation_replay",
            "metric_key": metric_key,
            "independent_roots": summary.get("independent_roots"),
            "factor_cells": summary.get("factor_cells"),
            "roots_per_factor_cell": summary.get("roots_per_factor_cell"),
            "bootstrap_replicates": summary.get("bootstrap_replicates"),
            "bootstrap_seed": summary.get("bootstrap_seed"),
        },
        "implication": family_implications[gate_family],
    }


def _parent_core_verified(lineage: Mapping[str, Any]) -> bool:
    value = lineage.get("v1_core_evidence")
    if (
        lineage.get("parent_core_verified") is not True
        or lineage.get("parent_core_verification_source")
        != "FINAL_SCORE_REVERIFIED_V1_SERVER_RETURN"
        or not isinstance(value, Mapping)
        or value.get("available") is not True
    ):
        return False
    try:
        passed_count = int(value.get("core_uniform_gate_pass_count", -1))
        total_count = int(value.get("core_uniform_gate_total", -1))
        confirmation_rows = int(value.get("confirmation_rows", -1))
    except (TypeError, ValueError):
        return False
    hashes = (value.get("server_return_file_sha256"), value.get("canonical_json_sha256"))
    return all(
        (
            value.get("validity_status") == "PASS",
            value.get("core_uniform_status") == "PASS",
            value.get("final_run_state") == EXPECTED_V1_FINAL_STATE,
            passed_count == 11,
            total_count == 11,
            confirmation_rows == EXPECTED_V1_CONFIRMATION_ROWS,
            all(isinstance(item, str) and len(item) == 64 for item in hashes),
        )
    )


def _reader_lineage_verified(lineage: Mapping[str, Any]) -> bool:
    if (
        lineage.get("reader_adoption_verified") is not True
        or lineage.get("reader_adoption_verification_source")
        != "FINAL_SCORE_REVERIFIED_ADOPTION_RECEIPT"
    ):
        return False
    reader = lineage.get("reader")
    adoption = lineage.get("adoption")
    if not isinstance(reader, Mapping) or not isinstance(adoption, Mapping):
        return False
    receipt_hash = lineage.get("reader_adoption_receipt_sha256")
    receipt_file_hash = lineage.get("reader_adoption_receipt_file_sha256")
    reader_hash = lineage.get("reader_payload_sha256")
    if not all(
        isinstance(value, str) and len(value) == 64
        for value in (receipt_hash, receipt_file_hash, reader_hash)
    ):
        return False
    if (
        adoption.get("adoption_receipt_sha256") != receipt_hash
        or adoption.get("reader") != reader
        or value_sha256(reader) != reader_hash
    ):
        return False
    seeds = reader.get("seeds")
    try:
        observed_seeds = tuple(int(seed) for seed in seeds)
    except (TypeError, ValueError):
        return False
    return (
        reader.get("family") == "adapted"
        and reader.get("no_parameter_or_temperature_mutation") is True
        and isinstance(seeds, Sequence)
        and not isinstance(seeds, (str, bytes))
        and observed_seeds == MODEL_SEEDS
    )


def _select_valid_terminal_state(
    *,
    upstream_evaluable: bool,
    upstream_ok: bool,
    main_evaluable: bool,
    main_ok: bool,
    causal_ok: bool,
    specificity_ok: bool,
    clearly_negative_main_gate_ids: set[str],
    failed_main_gate_ids: set[str],
    parent_core_ok: bool,
    unattributable_upstream_state: str,
    non_main_failure_state: str,
) -> str:
    """Select a valid scientific state after all contract checks pass."""

    if upstream_evaluable and not upstream_ok:
        return "ASSAY_INDETERMINATE_UPSTREAM_T7"
    if not main_evaluable:
        return non_main_failure_state
    if not upstream_evaluable and clearly_negative_main_gate_ids:
        return "VALID_NEGATIVE_FROZEN_READER"
    if not upstream_evaluable:
        return unattributable_upstream_state
    if main_ok and (not causal_ok or not specificity_ok):
        return "VALID_CAUSAL_OR_SPECIFICITY_FAILURE"
    if clearly_negative_main_gate_ids:
        return "VALID_NEGATIVE_FROZEN_READER"
    if failed_main_gate_ids:
        return "VALID_INCONCLUSIVE"
    if not parent_core_ok:
        return "VALID_PRIOR_OVERRIDE_ONLY_PARENT_CORE_UNVERIFIED"
    return "QUALIFIED_STAGE1B_REPLAY_V2"


_ASSAY_GATE_IDS = {
    "preflight": frozenset(
        {
            "exact_minus_reset_conflict_efficiency",
            "exact_reset_conflict_disagreement",
            "exact_flipped_conflict_disagreement",
            "exact_reset_consistent_agreement",
            "conflict_first_feedback_continue",
            "consistent_first_feedback_win",
            "exact_replay_match",
        }
    ),
    "confirmation": frozenset(
        {
            "exact_minus_reset_conflict_efficiency",
            "exact_reset_conflict_disagreement",
            "exact_flipped_conflict_disagreement",
            "exact_reset_consistent_agreement",
            "exact_replay_match",
        }
    ),
}

_ASSAY_METRIC_ORDER = (
    "exact_minus_reset_conflict_efficiency",
    "exact_reset_conflict_disagreement",
    "exact_flipped_conflict_disagreement",
    "exact_reset_consistent_agreement",
    "conflict_first_feedback_continue",
    "consistent_first_feedback_win",
    "exact_replay_match",
)


def _assay_gate_specifications(
    config: Mapping[str, Any], split: str
) -> dict[str, tuple[float, float, bool]]:
    decision_name = "preflight_assay" if split == "preflight" else "confirmation_assay"
    decision = config["decision"][decision_name]
    specifications = {
        "exact_minus_reset_conflict_efficiency": (
            float(decision["exact_minus_reset_conflict_efficiency_point_min"]),
            float(decision["exact_minus_reset_conflict_efficiency_ci_lower_strictly_above"]),
            True,
        ),
        "exact_reset_conflict_disagreement": (
            float(decision["exact_reset_conflict_first_intent_disagreement_point_min"]),
            float(decision["exact_reset_conflict_first_intent_disagreement_ci_lower_min"]),
            False,
        ),
        "exact_flipped_conflict_disagreement": (
            float(decision["exact_flipped_first_intent_disagreement_point_min"]),
            float(decision["exact_flipped_first_intent_disagreement_ci_lower_min"]),
            False,
        ),
        "exact_reset_consistent_agreement": (
            float(decision["consistent_exact_reset_first_intent_agreement_point_min"]),
            float(decision["consistent_exact_reset_first_intent_agreement_ci_lower_min"]),
            False,
        ),
        "exact_replay_match": (1.0, 1.0, False),
    }
    if split == "preflight":
        specifications.update(
            {
                "conflict_first_feedback_continue": (
                    float(decision["conflict_first_factual_goal_entry_continue_point_min"]),
                    float(decision["conflict_first_factual_goal_entry_continue_ci_lower_min"]),
                    False,
                ),
                "consistent_first_feedback_win": (
                    float(decision["consistent_first_factual_goal_entry_win_point_min"]),
                    float(decision["consistent_first_factual_goal_entry_win_ci_lower_min"]),
                    False,
                ),
            }
        )
    return specifications


def _assay_certificate_errors(
    config: Mapping[str, Any],
    certificate: Mapping[str, Any],
    *,
    split: str,
) -> list[str]:
    """Return structural certificate errors without treating a clean FAIL as invalid."""

    if split not in _ASSAY_GATE_IDS:
        raise ContractError(f"unknown model-free assay split: {split}")
    errors: list[str] = []
    expected_schema = (
        "stage01b-prior-override-model-free-preflight-v2"
        if split == "preflight"
        else "stage01b-prior-override-confirmation-assay-v2"
    )
    expected_state = (
        "PREFLIGHT_ASSAY_NOT_FALSIFIABLE"
        if split == "preflight"
        else "ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM"
    )
    expected_roots = split_root_count(config, split)
    if certificate.get("receipt_schema") != expected_schema:
        errors.append(f"{split} assay receipt schema differs")
    if certificate.get("protocol_id") != PROTOCOL_ID:
        errors.append(f"{split} assay protocol identity differs")
    if certificate.get("config_sha256") != scientific_config_sha256(config):
        errors.append(f"{split} assay config identity differs")
    if certificate.get("scientific_implementation_sha256") != scientific_implementation_sha256():
        errors.append(f"{split} assay scientific implementation identity differs")
    if certificate.get("split") != split or certificate.get("formal") is not True:
        errors.append(f"{split} assay split/formal identity differs")
    try:
        independent_roots = int(certificate.get("independent_roots", -1))
        branch_rows = int(certificate.get("branch_rows", -1))
    except (TypeError, ValueError):
        independent_roots = branch_rows = -1
    if independent_roots != expected_roots or branch_rows != expected_roots * 4:
        errors.append(f"{split} assay denominator differs")
    if certificate.get("learned_model_calls") != 0:
        errors.append(f"{split} assay records learned-model calls")
    if certificate.get("model_artifacts_read") != []:
        errors.append(f"{split} assay records learned-model artifact access")
    if certificate.get("selection_uses_model_outputs") is not False:
        errors.append(f"{split} assay selection-used-model-output flag differs")
    if certificate.get("per_root_assay_filtering") is not False:
        errors.append(f"{split} assay used or failed to exclude per-root filtering")
    if certificate.get("redraw_or_replenishment") is not False:
        errors.append(f"{split} assay used or failed to exclude redraw/replenishment")

    gates = certificate.get("gates")
    gate_statuses: dict[str, str] = {}
    if isinstance(gates, Sequence) and not isinstance(gates, (str, bytes)):
        for raw in gates:
            if not isinstance(raw, Mapping):
                errors.append(f"{split} assay contains a malformed gate")
                continue
            gate_id = str(raw.get("gate_id", ""))
            status = str(raw.get("status", ""))
            if not gate_id or gate_id in gate_statuses or status not in {"PASS", "FAIL"}:
                errors.append(f"{split} assay gate identity/status differs")
                continue
            gate_statuses[gate_id] = status
    else:
        errors.append(f"{split} assay gate list is missing")
    if set(gate_statuses) != set(_ASSAY_GATE_IDS[split]):
        errors.append(f"{split} assay gate set differs")
    gate_specs = _assay_gate_specifications(config, split)
    bootstrap = config["statistics"]["bootstrap"]
    if isinstance(gates, Sequence) and not isinstance(gates, (str, bytes)):
        for raw in gates:
            if not isinstance(raw, Mapping):
                continue
            gate_id = str(raw.get("gate_id", ""))
            if gate_id not in gate_specs:
                continue
            point_min, lower_min, strict = gate_specs[gate_id]
            threshold = raw.get("threshold")
            if not isinstance(threshold, Mapping):
                errors.append(f"{split} assay gate threshold is missing: {gate_id}")
                continue
            try:
                observed_point_min = _finite(
                    threshold.get("point_min"), name=f"{split}/{gate_id} point threshold"
                )
                observed_lower_min = _finite(
                    threshold.get("ci_lower"), name=f"{split}/{gate_id} CI threshold"
                )
                estimate = _finite(raw.get("estimate"), name=f"{split}/{gate_id} estimate")
                ci_lower = _finite(raw.get("ci_lower"), name=f"{split}/{gate_id} CI lower")
            except ContractError as error:
                errors.append(str(error))
                continue
            if (
                not math.isclose(observed_point_min, point_min, rel_tol=0.0, abs_tol=0.0)
                or not math.isclose(observed_lower_min, lower_min, rel_tol=0.0, abs_tol=0.0)
                or threshold.get("ci_strict") is not strict
            ):
                errors.append(f"{split} assay registered threshold differs: {gate_id}")
            expected_pass = estimate >= point_min and (
                ci_lower > lower_min if strict else ci_lower >= lower_min
            )
            if raw.get("status") != ("PASS" if expected_pass else "FAIL"):
                errors.append(f"{split} assay gate status was not recomputed: {gate_id}")
            metric_index = _ASSAY_METRIC_ORDER.index(gate_id)
            expected_seed = int(bootstrap["seed"]) + metric_index
            expected_roots_per_cell = int(
                config["design"]["splits"][split]["independent_root_dyads_per_factor_cell"]
            )
            if (
                raw.get("independent_roots") != expected_roots
                or raw.get("factor_cells") != 36
                or raw.get("roots_per_factor_cell") != expected_roots_per_cell
                or raw.get("bootstrap_replicates") != int(bootstrap["replicates"])
                or raw.get("bootstrap_seed") != expected_seed
                or raw.get("confidence_level") != float(bootstrap["confidence_level"])
            ):
                errors.append(f"{split} assay gate bootstrap identity differs: {gate_id}")

    metrics = certificate.get("metrics")
    if not isinstance(metrics, Mapping) or set(metrics) != set(_ASSAY_METRIC_ORDER):
        errors.append(f"{split} assay metric set differs")

    status = certificate.get("status")
    terminal_state = certificate.get("terminal_state")
    if status == "PASS":
        if terminal_state is not None or any(value != "PASS" for value in gate_statuses.values()):
            errors.append(f"{split} PASS certificate contradicts its gates/state")
    elif status == "FAIL":
        if terminal_state != expected_state or not any(
            value == "FAIL" for value in gate_statuses.values()
        ):
            errors.append(f"{split} FAIL certificate contradicts its gates/state")
    else:
        errors.append(f"{split} assay status is not PASS/FAIL")

    hash_field = (
        "preflight_certificate_sha256"
        if split == "preflight"
        else "confirmation_assay_certificate_sha256"
    )
    claimed_hash = certificate.get(hash_field)
    hash_payload = {
        key: value
        for key, value in certificate.items()
        if key not in {hash_field, "certificate_path"}
    }
    if claimed_hash != value_sha256(hash_payload):
        errors.append(f"{split} assay self-hash differs")
    return errors


def score_confirmation(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    preflight: Mapping[str, Any],
    confirmation_assay: Mapping[str, Any],
    validity: Mapping[str, Any],
    lineage: Mapping[str, Any],
) -> dict[str, Any]:
    """Score a complete confirmation from CLI-prevalidated lineage and artifacts."""

    indexed, cells, histories_by_root, denominator = validate_confirmation_grid(
        config, histories, rows
    )
    metrics: dict[str, dict[str, float]] = {}

    def row_for(history: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
        return indexed[(str(history["history_id"]), arm)]

    for view in (*_VIEW_NAMES, "full_grid_equal"):
        for arm in replay_arms(config):
            metrics[f"{view}::arm_efficiency::{arm}"] = _root_reduce(
                config,
                histories_by_root,
                view,
                lambda history, candidate=arm: _row_efficiency(row_for(history, candidate)),
            )
            metrics[f"{view}::arm_success::{arm}"] = _root_reduce(
                config,
                histories_by_root,
                view,
                lambda history, candidate=arm: float(_row_success(row_for(history, candidate))),
            )
            metrics[f"{view}::arm_capped_cost::{arm}"] = _root_reduce(
                config,
                histories_by_root,
                view,
                lambda history, candidate=arm: float(_row_cost(row_for(history, candidate))),
            )
            metrics[f"{view}::arm_model_failure::{arm}"] = _root_reduce(
                config,
                histories_by_root,
                view,
                lambda history, candidate=arm: float(
                    _is_model_failure(row_for(history, candidate))
                ),
            )
            metrics[f"{view}::arm_exact_intent_agreement::{arm}"] = _root_reduce(
                config,
                histories_by_root,
                view,
                lambda history, candidate=arm: float(
                    _row_intent(row_for(history, candidate))
                    == _row_intent(row_for(history, "exact_belief_replay"))
                ),
            )
            for intent in TARGETS:
                metrics[f"{view}::arm_first_intent_{intent}::{arm}"] = _root_reduce(
                    config,
                    histories_by_root,
                    view,
                    lambda history, candidate=arm, expected=intent: float(
                        _row_intent(row_for(history, candidate)) == expected
                    ),
                )
        for name, left, right in (
            ("reader_minus_exact", "reader_adapted_main", "exact_belief_replay"),
            ("reader_minus_reset", "reader_adapted_main", "level_reset_prior_only"),
            ("exact_minus_reset", "exact_belief_replay", "level_reset_prior_only"),
        ):
            metrics[f"{view}::{name}"] = _root_reduce(
                config,
                histories_by_root,
                view,
                lambda history, left_arm=left, right_arm=right: (
                    _row_efficiency(row_for(history, left_arm))
                    - _row_efficiency(row_for(history, right_arm))
                ),
            )

    metrics["conflict_equal::exact_reset_intent_disagreement"] = _root_reduce(
        config,
        histories_by_root,
        "conflict_equal",
        lambda history: float(
            _row_intent(row_for(history, "exact_belief_replay"))
            != _row_intent(row_for(history, "level_reset_prior_only"))
        ),
    )
    metrics["consistent_equal::exact_reset_intent_agreement"] = _root_reduce(
        config,
        histories_by_root,
        "consistent_equal",
        lambda history: float(
            _row_intent(row_for(history, "exact_belief_replay"))
            == _row_intent(row_for(history, "level_reset_prior_only"))
        ),
    )
    metrics["conflict_equal::exact_flipped_intent_disagreement"] = _root_reduce(
        config,
        histories_by_root,
        "conflict_equal",
        lambda history: float(
            _row_intent(row_for(history, "exact_belief_replay"))
            != _diagnostic_intent(
                row_for(history, "exact_belief_replay"),
                mapping_keys=("flipped_branch", "exact_flipped_branch", "flipped"),
                scalar_keys=("flipped_first_intent", "exact_flipped_first_intent"),
            )
        ),
    )
    metrics["conflict_equal::p2_exact_intent_agreement"] = _root_reduce(
        config,
        histories_by_root,
        "conflict_equal",
        lambda history: float(
            _diagnostic_intent(
                row_for(history, "reader_adapted_main"),
                mapping_keys=("p2_branch", "p2_causal_cut", "p2"),
                scalar_keys=("p2_first_intent",),
            )
            == _row_intent(row_for(history, "exact_belief_replay"))
        ),
    )
    metrics["conflict_equal::opposite_history_route_flip"] = _root_reduce(
        config,
        histories_by_root,
        "conflict_equal",
        lambda history: float(
            not _is_model_failure(row_for(history, "reader_adapted_main"))
            and not _is_model_failure(row_for(history, "opposite_twin_history"))
            and _row_intent(row_for(history, "reader_adapted_main"))
            != _row_intent(row_for(history, "opposite_twin_history"))
        ),
    )
    metrics["conflict_equal::fresh_win_target_accuracy"] = _root_reduce(
        config,
        histories_by_root,
        "conflict_equal",
        lambda history: float(
            (
                FAILURE_INTENT
                if _row_belief(row_for(history, "last_factual_win_t7")) is None
                else (
                    "green"
                    if _row_belief(row_for(history, "last_factual_win_t7"))[0]
                    >= _row_belief(row_for(history, "last_factual_win_t7"))[1]
                    else "blue"
                )
            )
            == history["target"]
        ),
    )
    upstream_t7_provenance_counts: Counter[str] = Counter()
    for root_histories in histories_by_root.values():
        for history in root_histories:
            if history["condition_role"] != "prior_conflict":
                continue
            row = row_for(history, "last_factual_win_t7")
            if not _is_model_failure(row):
                upstream_t7_provenance_counts["last_win_control_observed"] += 1
                continue
            prediction_name = _model_failure_prediction_name(row)
            if prediction_name == "last_factual_win_t7":
                upstream_t7_provenance_counts["attributable_last_win_output_failure"] += 1
            elif prediction_name is None:
                upstream_t7_provenance_counts["unknown_failure_provenance"] += 1
            else:
                upstream_t7_provenance_counts[f"blocked_by_other_prediction:{prediction_name}"] += 1
    upstream_t7_other_failure_rows = sum(
        count
        for name, count in upstream_t7_provenance_counts.items()
        if name.startswith("blocked_by_other_prediction:") or name == "unknown_failure_provenance"
    )
    upstream_t7_evidence = {
        "registered_view": str(config["decision"]["upstream_t7"]["gate_view"]),
        "history_rows": sum(upstream_t7_provenance_counts.values()),
        "provenance_counts": dict(sorted(upstream_t7_provenance_counts.items())),
        "independently_attributable": upstream_t7_other_failure_rows == 0,
        "rows_blocked_by_other_or_unknown_reader_failure": upstream_t7_other_failure_rows,
        "other_reader_prediction_failure_counts_as_upstream_t7_failure": False,
    }
    metrics["full_grid_equal::exact_replay_parity"] = _root_reduce(
        config,
        histories_by_root,
        "full_grid_equal",
        lambda history: float(
            _diagnostic_bool(
                row_for(history, "exact_belief_replay"),
                "stage1a_exact_replay_match",
                "exact_replay_match",
            )
        ),
    )
    metrics["full_grid_equal::structured_oracle_exact_match"] = _root_reduce(
        config,
        histories_by_root,
        "full_grid_equal",
        lambda history: float(
            _branch_signature(row_for(history, "structured_history_oracle"))
            == _branch_signature(row_for(history, "exact_belief_replay"))
        ),
    )
    metrics["full_grid_equal::blocked_reset_rowwise_match"] = _root_reduce(
        config,
        histories_by_root,
        "full_grid_equal",
        lambda history: float(
            _branch_signature(row_for(history, "reader_computed_but_blocked"))
            == _branch_signature(row_for(history, "level_reset_prior_only"))
        ),
    )
    for seed in MODEL_SEEDS:
        seed_key = str(seed)
        metrics[f"conflict_equal::loso_drop_{seed_key}_minus_exact"] = _root_reduce(
            config,
            histories_by_root,
            "conflict_equal",
            lambda history, dropped=seed_key: (
                _loso_efficiencies(row_for(history, "reader_adapted_main"))[dropped]
                - _row_efficiency(row_for(history, "exact_belief_replay"))
            ),
        )

    summaries = _bootstrap_many(config, metrics, cells)
    reader_thresholds = config["decision"]["reader"]
    assay_thresholds = config["decision"]["confirmation_assay"]
    t7_thresholds = config["decision"]["upstream_t7"]
    gates: list[dict[str, Any]] = []

    def add_gate(
        gate_id: str,
        metric: str,
        view: str,
        *,
        point: float,
        lower: float | None,
        strict: bool = False,
        family: str,
    ) -> None:
        gates.append(
            _gate(
                gate_id,
                view,
                summaries[metric],
                metric_key=metric,
                point_min=point,
                ci_lower_min=lower,
                strict_ci=strict,
                gate_family=family,
            )
        )

    add_gate(
        "confirmation_exact_minus_reset_conflict_efficiency",
        "conflict_equal::exact_minus_reset",
        "conflict_equal",
        point=float(assay_thresholds["exact_minus_reset_conflict_efficiency_point_min"]),
        lower=float(
            assay_thresholds["exact_minus_reset_conflict_efficiency_ci_lower_strictly_above"]
        ),
        strict=True,
        family="confirmation_assay",
    )
    add_gate(
        "confirmation_exact_reset_conflict_intent_disagreement",
        "conflict_equal::exact_reset_intent_disagreement",
        "conflict_equal",
        point=float(assay_thresholds["exact_reset_conflict_first_intent_disagreement_point_min"]),
        lower=float(
            assay_thresholds["exact_reset_conflict_first_intent_disagreement_ci_lower_min"]
        ),
        family="confirmation_assay",
    )
    add_gate(
        "confirmation_exact_flipped_intent_disagreement",
        "conflict_equal::exact_flipped_intent_disagreement",
        "conflict_equal",
        point=float(assay_thresholds["exact_flipped_first_intent_disagreement_point_min"]),
        lower=float(assay_thresholds["exact_flipped_first_intent_disagreement_ci_lower_min"]),
        family="confirmation_assay",
    )
    add_gate(
        "confirmation_exact_reset_consistent_intent_agreement",
        "consistent_equal::exact_reset_intent_agreement",
        "consistent_equal",
        point=float(assay_thresholds["consistent_exact_reset_first_intent_agreement_point_min"]),
        lower=float(assay_thresholds["consistent_exact_reset_first_intent_agreement_ci_lower_min"]),
        family="confirmation_assay",
    )
    add_gate(
        "fresh_win_t7_target_accuracy",
        "conflict_equal::fresh_win_target_accuracy",
        "conflict_equal",
        point=float(t7_thresholds["fresh_win_target_accuracy_point_min"]),
        lower=float(t7_thresholds["fresh_win_target_accuracy_ci_lower_min"]),
        family="upstream_t7",
    )
    add_gate(
        "conflict_reader_minus_exact_noninferiority",
        "conflict_equal::reader_minus_exact",
        "conflict_equal",
        point=float(reader_thresholds["conflict_reader_minus_exact_point_min"]),
        lower=float(reader_thresholds["conflict_reader_minus_exact_ci_lower_min"]),
        family="main",
    )
    add_gate(
        "conflict_reader_minus_reset_benefit",
        "conflict_equal::reader_minus_reset",
        "conflict_equal",
        point=float(reader_thresholds["conflict_reader_minus_reset_point_min"]),
        lower=float(reader_thresholds["conflict_reader_minus_reset_ci_lower_strictly_above"]),
        strict=True,
        family="main",
    )
    add_gate(
        "conflict_reader_exact_first_intent_agreement",
        "conflict_equal::arm_exact_intent_agreement::reader_adapted_main",
        "conflict_equal",
        point=float(reader_thresholds["conflict_reader_exact_first_intent_agreement_point_min"]),
        lower=float(reader_thresholds["conflict_reader_exact_first_intent_agreement_ci_lower_min"]),
        family="main",
    )
    add_gate(
        "p2_causal_cut_exact_first_intent_agreement",
        "conflict_equal::p2_exact_intent_agreement",
        "conflict_equal",
        point=float(reader_thresholds["p2_exact_first_intent_agreement_point_min"]),
        lower=float(reader_thresholds["p2_exact_first_intent_agreement_ci_lower_min"]),
        family="causal",
    )
    add_gate(
        "postfeedback_tail_exact_first_intent_agreement",
        "conflict_equal::arm_exact_intent_agreement::postfeedback_tail_masked",
        "conflict_equal",
        point=float(reader_thresholds["tail_exact_first_intent_agreement_point_min"]),
        lower=float(reader_thresholds["tail_exact_first_intent_agreement_ci_lower_min"]),
        family="causal",
    )
    add_gate(
        "opposite_history_route_flip",
        "conflict_equal::opposite_history_route_flip",
        "conflict_equal",
        point=float(reader_thresholds["opposite_history_route_flip_point_min"]),
        lower=float(reader_thresholds["opposite_history_route_flip_ci_lower_min"]),
        family="causal",
    )
    add_gate(
        "consistent_reader_minus_exact_noninferiority",
        "consistent_equal::reader_minus_exact",
        "consistent_equal",
        point=float(reader_thresholds["consistent_reader_minus_exact_point_min"]),
        lower=float(reader_thresholds["consistent_reader_minus_exact_ci_lower_min"]),
        family="specificity",
    )
    add_gate(
        "consistent_reader_exact_first_intent_agreement",
        "consistent_equal::arm_exact_intent_agreement::reader_adapted_main",
        "consistent_equal",
        point=float(reader_thresholds["consistent_reader_exact_first_intent_agreement_point_min"]),
        lower=float(
            reader_thresholds["consistent_reader_exact_first_intent_agreement_ci_lower_min"]
        ),
        family="specificity",
    )
    add_gate(
        "exact_replay_parity",
        "full_grid_equal::exact_replay_parity",
        "full_grid_equal",
        point=float(reader_thresholds["exact_replay_match_min"]),
        lower=float(reader_thresholds["exact_replay_match_min"]),
        family="validity",
    )
    add_gate(
        "structured_history_oracle_exact_match",
        "full_grid_equal::structured_oracle_exact_match",
        "full_grid_equal",
        point=float(reader_thresholds["structured_oracle_exact_match_min"]),
        lower=float(reader_thresholds["structured_oracle_exact_match_min"]),
        family="validity",
    )
    add_gate(
        "blocked_reset_rowwise_match",
        "full_grid_equal::blocked_reset_rowwise_match",
        "full_grid_equal",
        point=float(reader_thresholds["blocked_reset_rowwise_match_min"]),
        lower=float(reader_thresholds["blocked_reset_rowwise_match_min"]),
        family="validity",
    )
    raw_confirmation_gates = confirmation_assay.get("gates")
    if not isinstance(raw_confirmation_gates, Sequence) or isinstance(
        raw_confirmation_gates, (str, bytes)
    ):
        raw_confirmation_gates = ()
    certificate_gate_by_id = {
        str(gate.get("gate_id")): gate
        for gate in raw_confirmation_gates
        if isinstance(gate, Mapping)
    }
    assay_gate_sources = {
        "confirmation_exact_minus_reset_conflict_efficiency": (
            "exact_minus_reset_conflict_efficiency",
            "conflict_equal::exact_minus_reset",
        ),
        "confirmation_exact_reset_conflict_intent_disagreement": (
            "exact_reset_conflict_disagreement",
            "conflict_equal::exact_reset_intent_disagreement",
        ),
        "confirmation_exact_flipped_intent_disagreement": (
            "exact_flipped_conflict_disagreement",
            "conflict_equal::exact_flipped_intent_disagreement",
        ),
        "confirmation_exact_reset_consistent_intent_agreement": (
            "exact_reset_consistent_agreement",
            "consistent_equal::exact_reset_intent_agreement",
        ),
    }
    for gate in gates:
        source = assay_gate_sources.get(str(gate.get("gate_id")))
        if source is None:
            continue
        certificate_gate_id, replay_metric = source
        certificate_gate = certificate_gate_by_id.get(certificate_gate_id)
        if certificate_gate is None:
            continue
        replay_summary = copy.deepcopy(summaries[replay_metric])
        gate.update(
            {
                "source": "pre_model_confirmation_assay_certificate",
                "source_gate_id": certificate_gate_id,
                "estimate": certificate_gate.get("estimate"),
                "ci_lower": certificate_gate.get("ci_lower"),
                "ci_upper": certificate_gate.get("ci_upper"),
                "status": certificate_gate.get("status"),
                "replay_recomputed_summary": replay_summary,
                "evidence": {
                    "source": "pre_model_confirmation_assay_certificate",
                    "source_gate_id": certificate_gate_id,
                    "certificate_sha256": confirmation_assay.get(
                        "confirmation_assay_certificate_sha256"
                    ),
                    "raw_branch_rows_sha256": confirmation_assay.get("branch_rows_sha256"),
                    "certificate_metrics_and_gates_recomputed_from_raw_branch_rows": True,
                    "replay_metric_key": replay_metric,
                    "replay_point_crosscheck_required": True,
                    "independent_roots": certificate_gate.get("independent_roots"),
                    "factor_cells": certificate_gate.get("factor_cells"),
                    "roots_per_factor_cell": certificate_gate.get("roots_per_factor_cell"),
                    "bootstrap_replicates": certificate_gate.get("bootstrap_replicates"),
                    "bootstrap_seed": certificate_gate.get("bootstrap_seed"),
                },
            }
        )

    gate_index = {gate["gate_id"]: gate for gate in gates}
    assay_gate_ids = {
        "confirmation_exact_minus_reset_conflict_efficiency",
        "confirmation_exact_reset_conflict_intent_disagreement",
        "confirmation_exact_flipped_intent_disagreement",
        "confirmation_exact_reset_consistent_intent_agreement",
    }
    main_gate_ids = {
        "conflict_reader_minus_exact_noninferiority",
        "conflict_reader_minus_reset_benefit",
        "conflict_reader_exact_first_intent_agreement",
    }
    causal_gate_ids = {
        "p2_causal_cut_exact_first_intent_agreement",
        "postfeedback_tail_exact_first_intent_agreement",
        "opposite_history_route_flip",
    }
    specificity_gate_ids = {
        "consistent_reader_minus_exact_noninferiority",
        "consistent_reader_exact_first_intent_agreement",
    }
    validity_gate_ids = {
        "exact_replay_parity",
        "structured_history_oracle_exact_match",
        "blocked_reset_rowwise_match",
    }
    upstream_gate = gate_index["fresh_win_t7_target_accuracy"]
    upstream_gate["evidence"] = {
        **dict(upstream_gate["evidence"]),
        "failure_provenance": copy.deepcopy(upstream_t7_evidence),
    }
    if not upstream_t7_evidence["independently_attributable"]:
        upstream_gate["status"] = "NOT_EVALUABLE_OTHER_READER_FAILURE"
        upstream_gate["implication"] = (
            "does not support ASSAY_INDETERMINATE_UPSTREAM_T7; another reader prediction "
            "failed before or alongside the independent last-WIN control"
        )

    main_provenance_counts: Counter[str] = Counter()
    for root_histories in histories_by_root.values():
        for history in root_histories:
            if history["condition_role"] != "prior_conflict":
                continue
            row = row_for(history, "reader_adapted_main")
            if not _is_model_failure(row):
                main_provenance_counts["main_prediction_observed"] += 1
                continue
            prediction_name = _model_failure_prediction_name(row)
            if prediction_name == "main_p3":
                main_provenance_counts["attributable_main_output_failure"] += 1
            elif prediction_name is None:
                main_provenance_counts["unknown_failure_provenance"] += 1
            else:
                main_provenance_counts[f"blocked_by_other_prediction:{prediction_name}"] += 1
    main_other_failure_rows = sum(
        count
        for name, count in main_provenance_counts.items()
        if name.startswith("blocked_by_other_prediction:") or name == "unknown_failure_provenance"
    )
    main_evidence = {
        "history_rows": sum(main_provenance_counts.values()),
        "provenance_counts": dict(sorted(main_provenance_counts.items())),
        "independently_evaluable": main_other_failure_rows == 0,
        "rows_blocked_by_other_or_unknown_reader_failure": main_other_failure_rows,
        "non_main_prediction_failure_counts_as_main_reader_failure": False,
    }
    if not main_evidence["independently_evaluable"]:
        for identifier in main_gate_ids:
            gate_index[identifier]["status"] = "NOT_EVALUABLE_OTHER_READER_FAILURE"
            gate_index[identifier]["implication"] = (
                "does not support a frozen-main-reader negative; a different registered "
                "prediction failed and the conservative history-level cache discarded main P3"
            )

    def gates_pass(identifiers: set[str]) -> bool:
        return all(gate_index[identifier]["status"] == "PASS" for identifier in identifiers)

    failed_main_gate_ids = {
        identifier for identifier in main_gate_ids if gate_index[identifier]["status"] != "PASS"
    }
    clearly_negative_main_gate_ids = {
        identifier
        for identifier in failed_main_gate_ids
        if gate_index[identifier]["status"] == "FAIL"
        and float(gate_index[identifier]["ci_upper"])
        < float(gate_index[identifier]["threshold"]["point_min"])
    }
    external_validity_ok = validity.get("status") == "PASS"
    lineage_ok = _reader_lineage_verified(lineage)
    internal_validity_ok = gates_pass(validity_gate_ids)
    preflight_certificate_errors = _assay_certificate_errors(config, preflight, split="preflight")
    preflight_ok = not preflight_certificate_errors and preflight.get("status") == "PASS"
    confirmation_assay_certificate_errors = _assay_certificate_errors(
        config, confirmation_assay, split="confirmation"
    )
    confirmation_assay_ok = (
        not confirmation_assay_certificate_errors and confirmation_assay.get("status") == "PASS"
    )
    assay_ok = confirmation_assay_ok and gates_pass(assay_gate_ids)
    upstream_evaluable = bool(upstream_t7_evidence["independently_attributable"])
    upstream_ok = upstream_evaluable and upstream_gate["status"] == "PASS"
    main_evaluable = bool(main_evidence["independently_evaluable"])
    main_ok = main_evaluable and gates_pass(main_gate_ids)
    causal_ok = gates_pass(causal_gate_ids)
    specificity_ok = gates_pass(specificity_gate_ids)
    parent_core_ok = _parent_core_verified(lineage)

    assay_replay_crosscheck_errors: list[str] = []
    assay_point_crosschecks = {
        "exact_minus_reset_conflict_efficiency": "conflict_equal::exact_minus_reset",
        "exact_reset_conflict_disagreement": ("conflict_equal::exact_reset_intent_disagreement"),
        "exact_flipped_conflict_disagreement": (
            "conflict_equal::exact_flipped_intent_disagreement"
        ),
        "exact_reset_consistent_agreement": ("consistent_equal::exact_reset_intent_agreement"),
        "exact_replay_match": "full_grid_equal::exact_replay_parity",
    }
    for certificate_gate_id, replay_metric in assay_point_crosschecks.items():
        certificate_gate = certificate_gate_by_id.get(certificate_gate_id)
        if not isinstance(certificate_gate, Mapping):
            continue
        try:
            certificate_estimate = _finite(
                certificate_gate.get("estimate"),
                name=f"confirmation assay {certificate_gate_id} estimate",
            )
        except ContractError:
            continue
        replay_estimate = float(summaries[replay_metric]["estimate"])
        if not math.isclose(certificate_estimate, replay_estimate, rel_tol=0.0, abs_tol=1e-12):
            assay_replay_crosscheck_errors.append(
                f"confirmation assay/replay point estimate differs: {certificate_gate_id}"
            )

    # Shortcut flags use paired root contrasts, never differences of marginal CIs.
    last_win_minus_exact = _root_reduce(
        config,
        histories_by_root,
        "conflict_equal",
        lambda history: (
            _row_efficiency(row_for(history, "last_factual_win_t7"))
            - _row_efficiency(row_for(history, "exact_belief_replay"))
        ),
    )
    masked_minus_exact = _root_reduce(
        config,
        histories_by_root,
        "conflict_equal",
        lambda history: (
            _row_efficiency(row_for(history, "key_event_direction_masked"))
            - _row_efficiency(row_for(history, "exact_belief_replay"))
        ),
    )
    extra_summaries = _bootstrap_many(
        config,
        {
            "last_win_minus_exact": last_win_minus_exact,
            "masked_minus_exact": masked_minus_exact,
        },
        cells,
    )

    def limitation_arm_sufficient(arm: str, contrast: str) -> bool:
        noninferiority = extra_summaries[contrast]
        agreement = summaries[f"conflict_equal::arm_exact_intent_agreement::{arm}"]
        return (
            float(noninferiority["estimate"])
            >= float(reader_thresholds["conflict_reader_minus_exact_point_min"])
            and float(noninferiority["ci_lower"])
            >= float(reader_thresholds["conflict_reader_minus_exact_ci_lower_min"])
            and float(agreement["estimate"])
            >= float(reader_thresholds["conflict_reader_exact_first_intent_agreement_point_min"])
            and float(agreement["ci_lower"])
            >= float(reader_thresholds["conflict_reader_exact_first_intent_agreement_ci_lower_min"])
        )

    loso_contract = config["decision"]["loso_diagnostic"]
    loso_reference = float(loso_contract["conflict_reader_minus_exact_reference_point"])
    loso_by_seed = {
        str(seed): {
            **copy.deepcopy(summaries[f"conflict_equal::loso_drop_{seed}_minus_exact"]),
            "reference_point": loso_reference,
            "diagnostic_status": (
                "AT_OR_ABOVE_REFERENCE"
                if float(summaries[f"conflict_equal::loso_drop_{seed}_minus_exact"]["estimate"])
                >= loso_reference
                else "BELOW_REFERENCE"
            ),
        }
        for seed in MODEL_SEEDS
    }
    loso_flagged_seeds = [
        seed
        for seed, value in loso_by_seed.items()
        if value["diagnostic_status"] == "BELOW_REFERENCE"
    ]
    loso_diagnostic = {
        "view": "conflict_equal",
        "qualification_gate": False,
        "orthogonal_to_final_run_state": True,
        "reference_point": loso_reference,
        "status": "FLAG" if loso_flagged_seeds else "PASS",
        "flag": str(loso_contract["flag_when_any_seed_is_below_reference"]),
        "flagged_dropped_seeds": loso_flagged_seeds,
        "by_dropped_seed": loso_by_seed,
        "consequence": str(loso_contract["consequence"]),
    }

    limitation_flags = []
    if limitation_arm_sufficient("last_factual_win_t7", "last_win_minus_exact"):
        limitation_flags.append("SINGLE_FRAME_SUFFICIENT_ON_V2")
    if limitation_arm_sufficient("key_event_direction_masked", "masked_minus_exact"):
        limitation_flags.append("DIRECTION_MASKED_SUFFICIENT_ON_V2")
    if loso_flagged_seeds:
        limitation_flags.append(str(loso_contract["flag_when_any_seed_is_below_reference"]))

    failed_reasons: list[str] = []
    if preflight_certificate_errors:
        failed_reasons.extend(preflight_certificate_errors)
    if confirmation_assay_certificate_errors:
        failed_reasons.extend(confirmation_assay_certificate_errors)
    if assay_replay_crosscheck_errors:
        failed_reasons.extend(assay_replay_crosscheck_errors)
    if not preflight_ok:
        failed_reasons.append(
            "formal neural/replay rows exist although preflight was not a clean PASS"
        )
    if not confirmation_assay_ok:
        failed_reasons.append(
            "formal neural/replay rows exist although confirmation assay was not a clean PASS"
        )
    if not external_validity_ok:
        failed_reasons.append("external validity ledger is not PASS")
    if not lineage_ok:
        failed_reasons.append("frozen adapted-reader lineage is not verified")
    if not internal_validity_ok:
        failed_reasons.extend(
            gate_id for gate_id in sorted(validity_gate_ids) if not gates_pass({gate_id})
        )
    if (
        preflight_certificate_errors
        or confirmation_assay_certificate_errors
        or assay_replay_crosscheck_errors
        or not preflight_ok
        or not confirmation_assay_ok
        or not external_validity_ok
        or not lineage_ok
        or not internal_validity_ok
    ):
        state = "CONTRACT_INVALID"
    else:
        state = _select_valid_terminal_state(
            upstream_evaluable=upstream_evaluable,
            upstream_ok=upstream_ok,
            main_evaluable=main_evaluable,
            main_ok=main_ok,
            causal_ok=causal_ok,
            specificity_ok=specificity_ok,
            clearly_negative_main_gate_ids=clearly_negative_main_gate_ids,
            failed_main_gate_ids=failed_main_gate_ids,
            parent_core_ok=parent_core_ok,
            unattributable_upstream_state=str(
                config["decision"]["upstream_t7"][
                    "unattributable_control_state_when_main_is_not_clearly_negative"
                ]
            ),
            non_main_failure_state=str(
                reader_thresholds["main_failure_adjudication"]["non_main_prediction_failure_state"]
            ),
        )
        if state == "ASSAY_INDETERMINATE_UPSTREAM_T7":
            failed_reasons.append("fresh_win_t7_target_accuracy")
        elif not main_evaluable:
            failed_reasons.append(
                "main P3 was not independently evaluable because another registered reader "
                "prediction failed under the conservative history-level failure policy"
            )
        elif not upstream_evaluable and clearly_negative_main_gate_ids:
            failed_reasons.append(
                "last-WIN T7 control was not independently attributable because another reader "
                "prediction failed; this is not classified as upstream T7 insufficiency"
            )
            failed_reasons.extend(sorted(clearly_negative_main_gate_ids))
        elif not upstream_evaluable:
            failed_reasons.append(
                "last-WIN T7 control was not independently attributable because another reader "
                "prediction failed; upstream T7 and live qualification remain unresolved"
            )
        elif state == "VALID_CAUSAL_OR_SPECIFICITY_FAILURE":
            failed_reasons.extend(
                gate_id
                for gate_id in sorted(causal_gate_ids | specificity_gate_ids)
                if not gates_pass({gate_id})
            )
        elif state in {"VALID_NEGATIVE_FROZEN_READER", "VALID_INCONCLUSIVE"}:
            failed_reasons.extend(sorted(clearly_negative_main_gate_ids or failed_main_gate_ids))
        elif state == "VALID_PRIOR_OVERRIDE_ONLY_PARENT_CORE_UNVERIFIED":
            failed_reasons.append("v1 core_uniform 11/11 evidence anchor is unavailable")
    if state == "CONTRACT_INVALID":
        limitation_flags = []

    view_payloads: dict[str, Any] = {}
    for view in _VIEW_NAMES:
        view_payload: dict[str, Any] = {
            "independent_roots": len(histories_by_root),
            "shared_root_bank": True,
            "condition_weights": _view_weights(config, view),
            "reader_minus_exact": summaries[f"{view}::reader_minus_exact"],
            "reader_minus_reset": summaries[f"{view}::reader_minus_reset"],
            "exact_minus_reset": summaries[f"{view}::exact_minus_reset"],
            "reader_exact_first_intent_agreement": summaries[
                f"{view}::arm_exact_intent_agreement::reader_adapted_main"
            ],
            "qualification_role": (
                "main_and_causal"
                if view == "conflict_equal"
                else "specificity"
                if view == "consistent_equal"
                else "secondary_descriptive_only"
            ),
        }
        if view == "conflict_equal":
            view_payload.update(
                {
                    "exact_reset_first_intent_disagreement": summaries[
                        "conflict_equal::exact_reset_intent_disagreement"
                    ],
                    "exact_flipped_first_intent_disagreement": summaries[
                        "conflict_equal::exact_flipped_intent_disagreement"
                    ],
                    "p2_exact_first_intent_agreement": summaries[
                        "conflict_equal::p2_exact_intent_agreement"
                    ],
                    "tail_exact_first_intent_agreement": summaries[
                        "conflict_equal::arm_exact_intent_agreement::postfeedback_tail_masked"
                    ],
                    "opposite_history_route_flip": summaries[
                        "conflict_equal::opposite_history_route_flip"
                    ],
                    "directional_override_report_only": _directional_override(
                        config, histories_by_root, indexed, cells
                    ),
                    "factor_cell_heterogeneity": _cell_heterogeneity(
                        metrics["conflict_equal::reader_minus_exact"], cells
                    ),
                }
            )
        elif view == "consistent_equal":
            view_payload["exact_reset_first_intent_agreement"] = summaries[
                "consistent_equal::exact_reset_intent_agreement"
            ]
        else:
            view_payload["qualification_gate"] = "NONE"
            view_payload["cannot_expand_independent_n"] = True
        view_payloads[view] = view_payload

    arm_payloads: dict[str, Any] = {}
    for arm in replay_arms(config):
        model_failure_rows = denominator["model_output_failure_rows_by_arm"].get(arm, 0)
        unsuccessful_rows = denominator["unsuccessful_rows_by_arm"][arm]
        arm_payloads[arm] = {
            "status": (
                "COMPLETE_WITH_REGISTERED_FAILURE_OUTCOMES" if unsuccessful_rows else "COMPLETE"
            ),
            "expected_rows": len(histories_by_root) * len(PRIORS) * len(TARGETS),
            "formal_rows": denominator["rows_by_arm"][arm],
            "successful_rows": denominator["successful_rows_by_arm"][arm],
            "unsuccessful_rows": unsuccessful_rows,
            "timeout_rows": denominator["timeout_rows_by_arm"][arm],
            "model_output_failure_rows": model_failure_rows,
            "failure_code_counts": denominator["failure_code_counts_by_arm"][arm],
            "missing_rows": 0,
            "duplicate_rows": 0,
            "numeric_or_infrastructure_invalid_rows": 0,
            "registered_failures_remain_in_denominator": True,
            "views": {
                view: {
                    "efficiency": summaries[f"{view}::arm_efficiency::{arm}"],
                    "success": summaries[f"{view}::arm_success::{arm}"],
                    "capped_cost": summaries[f"{view}::arm_capped_cost::{arm}"],
                    "model_output_failure_fraction": summaries[f"{view}::arm_model_failure::{arm}"],
                    "first_intent_fraction": {
                        intent: summaries[f"{view}::arm_first_intent_{intent}::{arm}"]
                        for intent in TARGETS
                    },
                    "exact_first_intent_agreement": summaries[
                        f"{view}::arm_exact_intent_agreement::{arm}"
                    ],
                }
                for view in _VIEW_NAMES
            },
        }

    belief_payloads = {
        arm: {
            view: _belief_metrics(config, histories_by_root, indexed, arm=arm, view=view)
            for view in _VIEW_NAMES
        }
        for arm in replay_arms(config)
    }
    belief_payloads["limitation_contrasts"] = {
        "last_factual_win_t7_minus_exact": extra_summaries["last_win_minus_exact"],
        "key_event_direction_masked_minus_exact": extra_summaries["masked_minus_exact"],
    }
    belief_payloads["upstream_t7_control"] = copy.deepcopy(upstream_t7_evidence)
    belief_payloads["main_reader_failure_provenance"] = copy.deepcopy(main_evidence)
    belief_payloads["loso_diagnostic"] = loso_diagnostic

    if state == "QUALIFIED_STAGE1B_REPLAY_V2":
        supported = [str(config["scope"]["highest_combined_claim"])]
        next_step = (
            "Authorize a separately frozen Stage 1B-live protocol that retains the registered "
            "last-WIN-only baseline."
        )
        headline = "v2 prior-conflict replay 与已验证 v1 core 共同满足完整 Stage 1B replay 资格。"
    elif state == "VALID_PRIOR_OVERRIDE_ONLY_PARENT_CORE_UNVERIFIED":
        supported = [str(config["scope"]["highest_v2_only_claim"])]
        next_step = "Verify the original v1 core report before any Stage 1B-live authorization."
        headline = "v2 prior-conflict replay 通过，但缺少机器可验证的 v1 core 证据锚点。"
    else:
        supported = []
        next_step = "Do not authorize Stage 1B-live; adjudicate the registered terminal state."
        headline = f"本轮按事前规则结束为 {state}。"

    unsupported = [
        "the reader explicitly receives or Bayesian-combines the strong prior",
        "live self-generated histories or online distribution shift are solved",
        "HistoryGRU, adaptation, long history, T7 direction or JEPA is necessary",
        "physical mechanisms, rules or open-world dynamics were discovered",
        "all SwitchDoor layouts, ARC-AGI-3 or general autonomy are established",
    ]
    if any(
        flag in limitation_flags
        for flag in ("SINGLE_FRAME_SUFFICIENT_ON_V2", "DIRECTION_MASKED_SUFFICIENT_ON_V2")
    ):
        unsupported.append("registered shortcut baselines were ruled out")
    if "LOSO_FRAGILITY_ON_V2" in limitation_flags:
        unsupported.append("leave-one-seed-out robustness of the ensemble was established")

    internal_checks = [
        {"check_id": "formal_41472_row_grid", "status": "PASS"},
        {"check_id": "root_first_36_cell_balance", "status": "PASS"},
        {"check_id": "model_failures_retained", "status": "PASS"},
        {
            "check_id": "exact_structured_blocked_parity",
            "status": "PASS" if internal_validity_ok else "FAIL",
        },
        {
            "check_id": "preflight_certificate_clean_pass_before_neural_rows",
            "status": "PASS" if preflight_ok else "FAIL",
        },
        {
            "check_id": "confirmation_assay_clean_pass_before_neural_rows",
            "status": "PASS" if confirmation_assay_ok else "FAIL",
        },
        {
            "check_id": "confirmation_assay_replay_point_crosscheck",
            "status": "PASS" if not assay_replay_crosscheck_errors else "FAIL",
        },
    ]
    all_validity_ok = (
        external_validity_ok
        and lineage_ok
        and internal_validity_ok
        and preflight_ok
        and confirmation_assay_ok
        and not assay_replay_crosscheck_errors
    )
    validity_payload = {
        "status": "PASS" if all_validity_ok else "FAIL",
        "external": copy.deepcopy(dict(validity)),
        "reader_lineage_verified": lineage_ok,
        "internal_checks": internal_checks,
    }
    return {
        "protocol_id": PROTOCOL_ID,
        "identity": {
            "protocol_id": PROTOCOL_ID,
            "panel": PANEL,
            "formal_split": FORMAL_SPLIT,
            "config_sha256": scientific_config_sha256(config),
            "scientific_implementation_sha256": scientific_implementation_sha256(),
        },
        "headline": headline,
        "lineage": {
            **copy.deepcopy(dict(lineage)),
            "reader_lineage_verified": lineage_ok,
            "parent_v1_core_verified": parent_core_ok,
        },
        "preflight": {
            "preflight_certificate": copy.deepcopy(dict(preflight)),
            "confirmation_assay_certificate": copy.deepcopy(dict(confirmation_assay)),
        },
        "validity": validity_payload,
        "denominator": denominator,
        "analysis_views": view_payloads,
        "arms": arm_payloads,
        "belief_metrics": belief_payloads,
        "gates": gates,
        "state": {
            "final_run_state": state,
            "reasons": failed_reasons,
            "v2_assay_passed": assay_ok,
            "v2_upstream_t7_status": upstream_gate["status"],
            "v2_upstream_t7_independently_attributable": upstream_evaluable,
            "v2_main_passed": main_ok,
            "v2_main_independently_evaluable": main_evaluable,
            "v2_causal_passed": causal_ok,
            "v2_specificity_passed": specificity_ok,
            "v2_loso_is_qualification_gate": False,
            "v2_loso_diagnostic_status": loso_diagnostic["status"],
            "main_failed_gate_ids": sorted(failed_main_gate_ids),
            "main_clearly_negative_gate_ids": sorted(clearly_negative_main_gate_ids),
            "parent_v1_core_verified": parent_core_ok,
            "states_in_priority_order": list(config["decision"]["states_in_priority_order"]),
        },
        "limitation_flags": limitation_flags,
        "claim_boundary": {
            "supported": supported,
            "unsupported": unsupported,
            "natural_prior_weighted_is_secondary_only": True,
            "v1_roots_enter_v2_bootstrap": False,
        },
        "next_step": next_step,
    }


def _certificate_gate_failed(certificate: Mapping[str, Any], gate_id: str) -> bool:
    gates = certificate.get("gates")
    if not isinstance(gates, Sequence) or isinstance(gates, (str, bytes)):
        return False
    return any(
        isinstance(gate, Mapping)
        and gate.get("gate_id") == gate_id
        and gate.get("status") == "FAIL"
        for gate in gates
    )


def _early_stop_gates(certificate: Mapping[str, Any], *, family: str) -> list[dict[str, Any]]:
    value = certificate.get("gates")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    result: list[dict[str, Any]] = []
    for raw in value:
        if not isinstance(raw, Mapping):
            continue
        gate = copy.deepcopy(dict(raw))
        source_id = str(gate.get("gate_id", ""))
        gate["source_gate_id"] = source_id
        gate["gate_id"] = f"{family}:{source_id}"
        gate["gate_family"] = family
        if source_id == "exact_replay_match":
            gate["view"] = "full_grid_equal"
        gate["evidence"] = {
            "source": "model_free_assay_certificate",
            "source_gate_id": source_id,
            "certificate_sha256": certificate.get(
                "preflight_certificate_sha256"
                if family == "preflight_assay"
                else "confirmation_assay_certificate_sha256"
            ),
            "raw_branch_rows_sha256": certificate.get("branch_rows_sha256"),
            "certificate_metrics_and_gates_recomputed_from_raw_branch_rows": True,
            "independent_roots": gate.get("independent_roots"),
            "factor_cells": gate.get("factor_cells"),
            "roots_per_factor_cell": gate.get("roots_per_factor_cell"),
            "bootstrap_replicates": gate.get("bootstrap_replicates"),
            "bootstrap_seed": gate.get("bootstrap_seed"),
        }
        gate["implication"] = (
            "model-free assay component; a clean registered failure authorizes only the "
            "corresponding pre-reader early-stop state"
        )
        result.append(gate)
    return result


def score_early_stop(
    config: Mapping[str, Any],
    *,
    preflight: Mapping[str, Any],
    confirmation_assay: Mapping[str, Any] | None = None,
    validity: Mapping[str, Any] | None = None,
    lineage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical score for a legitimate model-free assay early stop.

    No history-reader cache or replay row is accepted by this entry point.  Thus
    zero neural/replay rows is the registered denominator, rather than missing
    data or a collection of model failures.
    """

    validity_value = {} if validity is None else copy.deepcopy(dict(validity))
    lineage_value = {} if lineage is None else copy.deepcopy(dict(lineage))
    preflight_errors = _assay_certificate_errors(config, preflight, split="preflight")
    contract_errors = list(preflight_errors)
    if validity_value.get("status") == "FAIL":
        contract_errors.append("external validity ledger is FAIL")

    preflight_status = preflight.get("status")
    active_certificate: Mapping[str, Any] = preflight
    active_split = "preflight"
    if preflight_status == "FAIL":
        if confirmation_assay is not None:
            contract_errors.append(
                "confirmation assay was exposed after the registered preflight stop"
            )
        scientific_state = "PREFLIGHT_ASSAY_NOT_FALSIFIABLE"
    elif preflight_status == "PASS":
        if confirmation_assay is None:
            raise ContractError(
                "preflight PASS is not an early stop without a confirmation assay FAIL"
            )
        confirmation_errors = _assay_certificate_errors(
            config, confirmation_assay, split="confirmation"
        )
        contract_errors.extend(confirmation_errors)
        if confirmation_assay.get("status") != "FAIL":
            raise ContractError("model-free early-stop scorer requires a failed confirmation assay")
        active_certificate = confirmation_assay
        active_split = "confirmation"
        scientific_state = "ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM"
    else:
        scientific_state = "CONTRACT_INVALID"

    # Exact-replay mismatch is a validity failure, not evidence of low assay headroom.
    if _certificate_gate_failed(preflight, "exact_replay_match"):
        contract_errors.append("preflight exact replay parity failed")
    if confirmation_assay is not None and _certificate_gate_failed(
        confirmation_assay, "exact_replay_match"
    ):
        contract_errors.append("confirmation exact replay parity failed")

    state = "CONTRACT_INVALID" if contract_errors else scientific_state
    active_roots = int(active_certificate.get("independent_roots", 0) or 0)
    certificate_payload: dict[str, Any] = {
        "preflight_certificate": copy.deepcopy(dict(preflight)),
        "confirmation_assay_certificate": (
            "NOT_RUN_BECAUSE_PREFLIGHT_FAILED"
            if confirmation_assay is None
            else copy.deepcopy(dict(confirmation_assay))
        ),
    }
    gates = _early_stop_gates(preflight, family="preflight_assay")
    if confirmation_assay is not None:
        gates.extend(_early_stop_gates(confirmation_assay, family="confirmation_assay"))

    metrics = active_certificate.get("metrics")
    assay_metrics = copy.deepcopy(dict(metrics)) if isinstance(metrics, Mapping) else {}
    views: dict[str, Any] = {}
    for view in _VIEW_NAMES:
        if view == "conflict_equal":
            view_assay_metrics = {
                name: value for name, value in assay_metrics.items() if "conflict" in name
            }
        elif view == "consistent_equal":
            view_assay_metrics = {
                name: value for name, value in assay_metrics.items() if "consistent" in name
            }
        else:
            view_assay_metrics = {}
        views[view] = {
            "status": "NOT_RUN_MODEL_FREE_EARLY_STOP",
            "shared_root_bank": True,
            "model_free_assay_split": active_split,
            "model_free_assay_independent_roots": active_roots,
            "condition_weights": _view_weights(config, view),
            "qualification_role": (
                "assay_headroom"
                if view == "conflict_equal"
                else "assay_specificity"
                if view == "consistent_equal"
                else "secondary_descriptive_only_never_a_gate"
            ),
            "model_free_assay_metrics": view_assay_metrics,
            "neural_reader_or_replay_metrics": "NOT_APPLICABLE_EARLY_STOP",
        }

    arms = {
        arm: {
            "status": "NOT_RUN_MODEL_FREE_EARLY_STOP",
            "expected_rows": 0,
            "formal_rows": 0,
            "successful_rows": 0,
            "unsuccessful_rows": 0,
            "timeout_rows": 0,
            "model_output_failure_rows": 0,
            "failure_code_counts": {},
            "missing_rows": 0,
            "duplicate_rows": 0,
            "numeric_or_infrastructure_invalid_rows": 0,
            "registered_rows_if_confirmation_assay_had_passed": (
                split_root_count(config, FORMAL_SPLIT) * len(PRIORS) * len(TARGETS)
            ),
            "not_run_reason": "registered model-free early stop before neural replay",
        }
        for arm in replay_arms(config)
    }
    if state == "PREFLIGHT_ASSAY_NOT_FALSIFIABLE":
        headline = "固定 generator 的独立 preflight 未提供可证伪的 prior-conflict headroom。"
        supported = [
            "the registered model-free preflight assay failed before any learned-model call"
        ]
        next_step = (
            "Stop this protocol without loading the reader; redesign and preregister a "
            "separate assay rather than interpreting reader ability."
        )
    elif state == "ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM":
        headline = "fresh confirmation 的 model-free assay 未提供足够 belief headroom，已在模型调用前停止。"
        supported = ["the registered fresh-confirmation assay lacked the preregistered headroom"]
        next_step = (
            "Do not run neural replay or authorize Stage 1B-live; treat reader ability as "
            "unidentified on this exposed confirmation bank."
        )
    else:
        headline = "model-free early-stop 证据存在科学合同错误，不能解释为 assay 或 reader 结果。"
        supported = []
        next_step = "Do not run or resume neural replay; adjudicate the contract errors."

    registered_rows = split_root_count(config, FORMAL_SPLIT) * 4 * len(replay_arms(config))
    return {
        "protocol_id": PROTOCOL_ID,
        "identity": {
            "protocol_id": PROTOCOL_ID,
            "panel": PANEL,
            "formal_split": FORMAL_SPLIT,
            "run_mode": "model_free_early_stop",
            "stopped_after_model_free_split": active_split,
            "config_sha256": scientific_config_sha256(config),
            "scientific_implementation_sha256": scientific_implementation_sha256(),
        },
        "headline": headline,
        "lineage": {
            **lineage_value,
            "reader_loaded_or_called": False,
            "parent_v1_core_verified": _parent_core_verified(lineage_value),
        },
        "preflight": certificate_payload,
        "validity": {
            "status": "FAIL" if state == "CONTRACT_INVALID" else "PASS",
            "scope": "MODEL_FREE_EARLY_STOP_ONLY",
            "external": validity_value,
            "model_free_certificate_checks": ("FAIL" if contract_errors else "PASS"),
            "neural_replay_validity_checks": "NOT_APPLICABLE_EARLY_STOP",
        },
        "denominator": {
            "status": "MODEL_FREE_EARLY_STOP",
            "model_free_split": active_split,
            "independent_model_free_roots": active_roots,
            "expected_neural_replay_rows_at_this_terminal_state": 0,
            "observed_neural_replay_rows": 0,
            "missing_neural_replay_rows": 0,
            "model_output_failure_rows": 0,
            "registered_confirmation_rows_if_assay_had_passed": registered_rows,
            "zero_rows_are_not_missing_or_model_failures": True,
        },
        "analysis_views": views,
        "arms": arms,
        "belief_metrics": {
            "status": "NOT_RUN_MODEL_FREE_EARLY_STOP",
            "model_output_failure_rows": 0,
        },
        "gates": gates,
        "state": {
            "final_run_state": state,
            "reasons": contract_errors
            if contract_errors
            else [gate["gate_id"] for gate in gates if gate.get("status") == "FAIL"],
            "early_stop_before_reader_load_or_call": True,
            "early_stop_before_neural_replay": True,
            "v2_assay_passed": False,
            "v2_upstream_t7_status": None,
            "v2_upstream_t7_independently_attributable": None,
            "v2_main_passed": None,
            "v2_causal_passed": None,
            "v2_specificity_passed": None,
            "v2_loso_is_qualification_gate": False,
            "v2_loso_diagnostic_status": None,
            "parent_v1_core_verified": _parent_core_verified(lineage_value),
            "states_in_priority_order": list(config["decision"]["states_in_priority_order"]),
        },
        "limitation_flags": [],
        "claim_boundary": {
            "supported": supported,
            "unsupported": [
                "the frozen reader succeeded or failed",
                "any neural replay arm was evaluated",
                "Stage 1B-live is authorized",
                "physical mechanisms, rules or open-world dynamics were discovered",
            ],
            "natural_prior_weighted_is_secondary_only": True,
            "v1_roots_enter_v2_bootstrap": False,
        },
        "next_step": next_step,
    }


def render_confirmation_report(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    preflight: Mapping[str, Any],
    confirmation_assay: Mapping[str, Any],
    validity: Mapping[str, Any],
    lineage: Mapping[str, Any],
    runtime_metadata: Mapping[str, Any],
    artifact_receipts: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Score once and render the sole Markdown from that same canonical object."""

    score_payload = score_confirmation(
        config,
        histories,
        rows,
        preflight=preflight,
        confirmation_assay=confirmation_assay,
        validity=validity,
        lineage=lineage,
    )
    return render_report(
        score_payload,
        runtime_metadata=runtime_metadata,
        artifact_receipts=artifact_receipts,
    )


def render_early_stop_report(
    config: Mapping[str, Any],
    *,
    preflight: Mapping[str, Any],
    confirmation_assay: Mapping[str, Any] | None = None,
    validity: Mapping[str, Any] | None = None,
    lineage: Mapping[str, Any] | None = None,
    runtime_metadata: Mapping[str, Any],
    artifact_receipts: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Render the sole Markdown for a model-free assay early stop."""

    score_payload = score_early_stop(
        config,
        preflight=preflight,
        confirmation_assay=confirmation_assay,
        validity=validity,
        lineage=lineage,
    )
    return render_report(
        score_payload,
        runtime_metadata=runtime_metadata,
        artifact_receipts=artifact_receipts,
    )


__all__ = [
    "FAILURE_INTENT",
    "FORMAL_SPLIT",
    "render_confirmation_report",
    "render_early_stop_report",
    "score_confirmation",
    "score_early_stop",
    "validate_confirmation_grid",
]
