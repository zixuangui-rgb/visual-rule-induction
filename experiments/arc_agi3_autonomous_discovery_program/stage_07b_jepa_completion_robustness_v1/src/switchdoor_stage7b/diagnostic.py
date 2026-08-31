"""Scorer-private diagnostics derived from the frozen formal raw-trace census."""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .config import ARM_ROWS, BASE_FAMILIES, MAPPINGS, PROTOCOL_ID
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256

DIAGNOSTIC_ROW_SCHEMA = "switchdoor-stage7b-private-decision-diagnostic-v1"
DIAGNOSTIC_SUMMARY_SCHEMA = "switchdoor-stage7b-private-diagnostic-summary-v1"
SOURCE_ARM_ID = "mean4_d2_true"

ROW_FIELDS = {
    "schema",
    "protocol_id",
    "formal_score_sha256",
    "raw_trace_set_sha256",
    "row_id",
    "root_id",
    "mapping",
    "base_family_id",
    "level_id",
    "decision_index",
    "before_rgb_sha256",
    "source_arm_id",
    "exact_first_action_costs",
    "true_successor_cost_scores",
    "predicted_successor_cost_scores",
    "depth2_eligible",
    "teacher_forced_depth2_first_action_scores",
    "recursive_depth2_first_action_scores",
    "depth2_latent_drift_mean",
    "guard_masked_actions",
    "model_output_failure",
}
TRACE_REQUIRED_FIELDS = {
    "schema",
    "protocol_id",
    "row_id",
    "root_id",
    "mapping",
    "base_family_id",
    "arm_id",
    "head_or_ensemble_id",
    "readout_aggregation",
    "planning_horizon",
    "typed_rule_condition",
    "wall_time_seconds",
    "levels",
}
LEVEL_REQUIRED_FIELDS = {"level_id", "initial_rgb_sha256", "decisions"}
DECISION_REQUIRED_FIELDS = {
    "before_rgb_sha256",
    "executed_action",
    "after_rgb_sha256",
    "terminated",
    "planner_receipt",
}
NORMAL_SUMMARY_FIELDS = {
    "schema",
    "protocol_id",
    "formal_score_sha256",
    "raw_trace_set_sha256",
    "core_runner_contract_sha256",
    "diagnostic_row_set_sha256",
    "core_runner_receipt_sha256",
    "diagnostic_status",
    "eligible_decisions_expected_observed",
    "independent_roots_expected_observed",
    "model_output_failure_count",
    "root_first_true_successor_exact_regret",
    "root_first_predicted_successor_exact_regret",
    "predicted_minus_true_regret",
    "root_first_teacher_forced_depth2_exact_regret",
    "root_first_recursive_depth2_exact_regret",
    "recursive_minus_teacher_regret",
    "root_first_depth2_latent_drift",
    "root_first_guard_all_optimal_block_rate",
    "diagnostic_summary_sha256",
}
INCOMPLETE_SUMMARY_FIELDS = {
    "schema",
    "protocol_id",
    "formal_score_sha256",
    "raw_trace_set_sha256",
    "diagnostic_status",
    "reason_code",
    "diagnostic_summary_sha256",
}
INCOMPLETE_REASON_CODES = frozenset(
    {
        "CENSUS_MISMATCH",
        "MODEL_OUTPUT_FAILURE",
        "NO_DEPTH2_ELIGIBLE_DECISION",
        "DIAGNOSTIC_NOT_RUN",
        "DIAGNOSTIC_INFRASTRUCTURE_FAILURE",
        "CORE_DIAGNOSTIC_RUNNER_REQUIRED",
    }
)

DecisionIdentity = tuple[str, str, int, str]


def _fail(message: str) -> None:
    raise ContractError(message)


def _finite(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        _fail(f"{label} must be finite")
    return result


def _nonnegative_int(value: Any, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        _fail(f"{label} must be a non-negative integer")
    return value


def _five_scores(value: Any, *, label: str, nonnegative: bool = False) -> list[float]:
    if not isinstance(value, list) or len(value) != 5:
        _fail(f"{label} must contain five scores")
    result = [_finite(item, label=label) for item in value]
    if nonnegative and any(item < 0 for item in result):
        _fail(f"{label} must be non-negative")
    return result


def _chosen_action(scores: Sequence[float]) -> int:
    return min(range(5), key=lambda action: (scores[action], action))


def _regret(action: int, exact_costs: Sequence[float]) -> float:
    return exact_costs[action] - min(exact_costs)


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _paired_bootstrap(values: Sequence[float], *, seed: int) -> dict[str, Any]:
    if len(values) != 128:
        _fail("private diagnostic gap requires one root-first value for all 128 roots")
    rng = random.Random(seed)
    draws = [
        statistics.fmean(values[rng.randrange(128)] for _ in range(128)) for _ in range(10_000)
    ]
    return {
        "estimate": statistics.fmean(values),
        "ci95": [_quantile(draws, 0.025), _quantile(draws, 0.975)],
        "independent_roots_n": 128,
        "bootstrap_draws": 10_000,
        "bootstrap_seed": seed,
    }


def _validate_formal_bindings(
    formal_score: Mapping[str, Any], raw_traces: Sequence[Mapping[str, Any]]
) -> tuple[str, str, list[dict[str, Any]]]:
    # Delayed to keep the diagnostic module independent of scoring's replay imports at load time.
    from .scoring import validate_score

    validated_score = validate_score(formal_score)
    score_sha = str(validated_score["score_sha256"])
    raw_sha = str(validated_score["raw_trace_set_sha256"])
    if not isinstance(raw_traces, list):
        _fail("formal raw trace set must be a JSONL-derived list")
    observed: dict[str, dict[str, Any]] = {}
    for trace in raw_traces:
        if not isinstance(trace, Mapping):
            _fail("formal raw trace set contains a non-object row")
        row_id = trace.get("row_id")
        if not isinstance(row_id, str) or not row_id or row_id in observed:
            _fail("formal raw trace set contains a malformed or duplicate row_id")
        observed[row_id] = dict(trace)
    ordered_traces = [observed[row_id] for row_id in sorted(observed)]
    if canonical_sha256(ordered_traces) != raw_sha:
        _fail("formal raw trace set digest does not match its content")
    return score_sha, raw_sha, ordered_traces


def _derive_expected_census(
    raw_traces: Sequence[Mapping[str, Any]], *, raw_trace_set_sha256: str
) -> dict[DecisionIdentity, dict[str, str]]:
    if not isinstance(raw_traces, list) or canonical_sha256(raw_traces) != raw_trace_set_sha256:
        _fail("formal raw trace set changed while deriving the diagnostic census")
    arm_counts: Counter[str] = Counter()
    row_ids: set[str] = set()
    source_blocks: set[tuple[str, str, str]] = set()
    source_roots: set[str] = set()
    expected: dict[DecisionIdentity, dict[str, str]] = {}
    for trace in raw_traces:
        if not isinstance(trace, Mapping) or not TRACE_REQUIRED_FIELDS.issubset(trace):
            _fail("formal raw trace lacks fields required for diagnostic census derivation")
        if trace.get("protocol_id") != PROTOCOL_ID:
            _fail("formal raw trace belongs to another protocol")
        row_id = trace.get("row_id")
        root = trace.get("root_id")
        arm = trace.get("arm_id")
        if (
            not isinstance(row_id, str)
            or not row_id
            or row_id in row_ids
            or not isinstance(root, str)
            or not root
            or arm not in ARM_ROWS
        ):
            _fail("formal raw trace identity or arm is malformed")
        row_ids.add(row_id)
        arm_counts[str(arm)] += 1
        if arm != SOURCE_ARM_ID:
            continue
        mapping = trace.get("mapping")
        base = trace.get("base_family_id")
        if (
            mapping not in MAPPINGS
            or base not in BASE_FAMILIES
            or trace.get("readout_aggregation") != "mean4"
            or trace.get("planning_horizon") != "depth_le_2"
            or trace.get("typed_rule_condition") != "true"
            or trace.get("head_or_ensemble_id") != "mean4"
        ):
            _fail("mean4-d2 diagnostic source trace has the wrong formal identity")
        block = (root, str(mapping), str(base))
        if block in source_blocks:
            _fail("mean4-d2 diagnostic source block is duplicated")
        source_blocks.add(block)
        source_roots.add(root)
        levels = trace.get("levels")
        if (
            not isinstance(levels, list)
            or any(not isinstance(row, Mapping) for row in levels)
            or [row.get("level_id") for row in levels] != ["L2", "L3"]
        ):
            _fail("mean4-d2 source trace must contain L2 then L3")
        for level in levels:
            if not isinstance(level, Mapping) or not LEVEL_REQUIRED_FIELDS.issubset(level):
                _fail("mean4-d2 source level is malformed")
            decisions = level.get("decisions")
            if not isinstance(decisions, list):
                _fail("mean4-d2 source decisions must be a list")
            for decision_index, decision in enumerate(decisions):
                if not isinstance(decision, Mapping) or not DECISION_REQUIRED_FIELDS.issubset(
                    decision
                ):
                    _fail("mean4-d2 source decision is malformed")
                before_rgb = require_sha256(
                    decision.get("before_rgb_sha256"), label="source decision before RGB"
                )
                key = (row_id, str(level["level_id"]), decision_index, before_rgb)
                if key in expected:
                    _fail("formal source decision identity is duplicated")
                expected[key] = {
                    "root_id": root,
                    "mapping": str(mapping),
                    "base_family_id": str(base),
                }
    if dict(arm_counts) != ARM_ROWS:
        _fail("formal raw trace set does not contain the registered 8448-row arm roster")
    if len(source_roots) != 128 or len(source_blocks) != 128 * len(MAPPINGS) * len(BASE_FAMILIES):
        _fail("mean4-d2 source traces do not cover all 128 roots and six repeated cells")
    for root in source_roots:
        expected_blocks = {(root, mapping, base) for mapping in MAPPINGS for base in BASE_FAMILIES}
        if not expected_blocks.issubset(source_blocks):
            _fail("a formal root lacks a mean4-d2 mapping/base source trace")
    if not expected:
        _fail("formal mean4-d2 source traces contain no visited decisions")
    return expected


def _validate_masked_actions(value: Any) -> list[int]:
    if (
        not isinstance(value, list)
        or len(set(value)) != len(value)
        or any(
            not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < 5
            for action in value
        )
    ):
        _fail("guard masked-action set is invalid")
    return value


def _validate_diagnostic_row(
    row: Mapping[str, Any], *, formal_score_sha256: str, raw_trace_set_sha256: str
) -> tuple[DecisionIdentity, dict[str, str], dict[str, float] | None, bool]:
    require_exact_fields(row, ROW_FIELDS, label="private diagnostic row")
    if (
        row.get("schema") != DIAGNOSTIC_ROW_SCHEMA
        or row.get("protocol_id") != PROTOCOL_ID
        or row.get("formal_score_sha256") != formal_score_sha256
        or row.get("raw_trace_set_sha256") != raw_trace_set_sha256
        or row.get("source_arm_id") != SOURCE_ARM_ID
    ):
        _fail("private diagnostic row is not bound to the frozen formal source")
    row_id = row.get("row_id")
    root = row.get("root_id")
    mapping = row.get("mapping")
    base = row.get("base_family_id")
    level_id = row.get("level_id")
    decision_index = row.get("decision_index")
    if (
        not isinstance(row_id, str)
        or not row_id
        or not isinstance(root, str)
        or not root
        or mapping not in MAPPINGS
        or base not in BASE_FAMILIES
        or level_id not in {"L2", "L3"}
    ):
        _fail("private diagnostic decision identity is invalid")
    index = _nonnegative_int(decision_index, label="diagnostic decision index")
    before_rgb = require_sha256(row.get("before_rgb_sha256"), label="diagnostic before RGB")
    key = (row_id, str(level_id), index, before_rgb)
    exact = _five_scores(
        row.get("exact_first_action_costs"), label="exact action costs", nonnegative=True
    )
    masked = _validate_masked_actions(row.get("guard_masked_actions"))
    depth_eligible = row.get("depth2_eligible")
    failure = row.get("model_output_failure")
    if not isinstance(depth_eligible, bool) or not isinstance(failure, bool):
        _fail("diagnostic eligibility/failure flags must be booleans")
    private_fields = (
        "true_successor_cost_scores",
        "predicted_successor_cost_scores",
        "teacher_forced_depth2_first_action_scores",
        "recursive_depth2_first_action_scores",
        "depth2_latent_drift_mean",
    )
    if failure:
        if any(row.get(field) is not None for field in private_fields):
            _fail("failed diagnostic output must not carry partial model scores")
        identity = {"root_id": root, "mapping": str(mapping), "base_family_id": str(base)}
        return key, identity, None, True
    true_scores = _five_scores(row.get("true_successor_cost_scores"), label="true-successor scores")
    predicted_scores = _five_scores(
        row.get("predicted_successor_cost_scores"), label="predicted-successor scores"
    )
    true_action = _chosen_action(true_scores)
    predicted_action = _chosen_action(predicted_scores)
    teacher_regret = recursive_regret = drift = 0.0
    if depth_eligible:
        teacher_scores = _five_scores(
            row.get("teacher_forced_depth2_first_action_scores"),
            label="teacher-forced depth-2 scores",
        )
        recursive_scores = _five_scores(
            row.get("recursive_depth2_first_action_scores"),
            label="recursive depth-2 scores",
        )
        teacher_regret = _regret(_chosen_action(teacher_scores), exact)
        recursive_regret = _regret(_chosen_action(recursive_scores), exact)
        drift = _finite(row.get("depth2_latent_drift_mean"), label="latent drift")
        if drift < 0:
            _fail("latent drift must be non-negative")
    elif any(
        row.get(field) is not None
        for field in (
            "teacher_forced_depth2_first_action_scores",
            "recursive_depth2_first_action_scores",
            "depth2_latent_drift_mean",
        )
    ):
        _fail("ineligible depth-2 row must not carry depth-2 private outputs")
    optimal = {action for action, cost in enumerate(exact) if cost == min(exact)}
    metrics = {
        "true_regret": _regret(true_action, exact),
        "predicted_regret": _regret(predicted_action, exact),
        "teacher_regret": teacher_regret,
        "recursive_regret": recursive_regret,
        "depth_eligible": float(depth_eligible),
        "latent_drift": drift,
        "guard_all_optimal_blocked": float(optimal.issubset(set(masked))),
    }
    identity = {"root_id": root, "mapping": str(mapping), "base_family_id": str(base)}
    return key, identity, metrics, False


def incomplete_diagnostic_summary(
    *, formal_score_sha256: str, raw_trace_set_sha256: str, reason_code: str
) -> dict[str, Any]:
    score_sha = require_sha256(formal_score_sha256, label="formal score")
    raw_sha = require_sha256(raw_trace_set_sha256, label="formal raw trace set")
    if reason_code not in INCOMPLETE_REASON_CODES:
        _fail("incomplete diagnostic reason_code is not registered")
    result = {
        "schema": DIAGNOSTIC_SUMMARY_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "formal_score_sha256": score_sha,
        "raw_trace_set_sha256": raw_sha,
        "diagnostic_status": "INCOMPLETE",
        "reason_code": reason_code,
    }
    result["diagnostic_summary_sha256"] = canonical_sha256(result)
    return result


def _summarize_core_produced_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    *,
    formal_score: Mapping[str, Any],
    raw_traces: Sequence[Mapping[str, Any]],
    core_runner_contract_sha256: str,
    diagnostic_row_set_sha256: str,
    core_runner_receipt_sha256: str,
) -> dict[str, Any]:
    """Aggregate rows emitted inside the scorer-private core runner."""

    score_sha, raw_sha, ordered_traces = _validate_formal_bindings(formal_score, raw_traces)
    runner_contract_sha = require_sha256(
        core_runner_contract_sha256, label="diagnostic core runner contract"
    )
    row_set_sha = require_sha256(diagnostic_row_set_sha256, label="diagnostic row set")
    runner_receipt_sha = require_sha256(
        core_runner_receipt_sha256, label="diagnostic core runner receipt"
    )
    expected = _derive_expected_census(ordered_traces, raw_trace_set_sha256=raw_sha)
    if not isinstance(rows, list):
        _fail("private diagnostic rows must be a JSONL-derived list")
    canonical_rows = sorted(
        (dict(row) for row in rows),
        key=lambda row: (
            str(row.get("row_id", "")),
            str(row.get("level_id", "")),
            row.get("decision_index", -1),
            str(row.get("before_rgb_sha256", "")),
        ),
    )
    if list(rows) != canonical_rows or canonical_sha256(canonical_rows) != row_set_sha:
        _fail("diagnostic rows are not the canonical core-produced row set")
    seen: set[DecisionIdentity] = set()
    by_root: dict[str, list[dict[str, float]]] = defaultdict(list)
    identity_mismatch = False
    output_failure = False
    for row in rows:
        if not isinstance(row, Mapping):
            _fail("private diagnostic row must be an object")
        key, identity, metrics, failed = _validate_diagnostic_row(
            row, formal_score_sha256=score_sha, raw_trace_set_sha256=raw_sha
        )
        expected_identity = expected.get(key)
        if key in seen or expected_identity is None or identity != expected_identity:
            identity_mismatch = True
        seen.add(key)
        output_failure = output_failure or failed
        if metrics is not None:
            by_root[identity["root_id"]].append(metrics)
    if identity_mismatch or seen != set(expected):
        return incomplete_diagnostic_summary(
            formal_score_sha256=score_sha,
            raw_trace_set_sha256=raw_sha,
            reason_code="CENSUS_MISMATCH",
        )
    if output_failure:
        return incomplete_diagnostic_summary(
            formal_score_sha256=score_sha,
            raw_trace_set_sha256=raw_sha,
            reason_code="MODEL_OUTPUT_FAILURE",
        )
    if len(by_root) != 128:
        return incomplete_diagnostic_summary(
            formal_score_sha256=score_sha,
            raw_trace_set_sha256=raw_sha,
            reason_code="CENSUS_MISMATCH",
        )
    root_metrics: dict[str, dict[str, float]] = {}
    for root, root_rows in by_root.items():
        eligible = [row for row in root_rows if row["depth_eligible"]]
        if not eligible:
            return incomplete_diagnostic_summary(
                formal_score_sha256=score_sha,
                raw_trace_set_sha256=raw_sha,
                reason_code="NO_DEPTH2_ELIGIBLE_DECISION",
            )
        root_metrics[root] = {
            "true_regret": statistics.fmean(row["true_regret"] for row in root_rows),
            "predicted_regret": statistics.fmean(row["predicted_regret"] for row in root_rows),
            "teacher_regret": statistics.fmean(row["teacher_regret"] for row in eligible),
            "recursive_regret": statistics.fmean(row["recursive_regret"] for row in eligible),
            "latent_drift": statistics.fmean(row["latent_drift"] for row in eligible),
            "guard_all_optimal_blocked": statistics.fmean(
                row["guard_all_optimal_blocked"] for row in root_rows
            ),
        }
    ordered = sorted(root_metrics)
    predicted_minus_true = [
        root_metrics[root]["predicted_regret"] - root_metrics[root]["true_regret"]
        for root in ordered
    ]
    recursive_minus_teacher = [
        root_metrics[root]["recursive_regret"] - root_metrics[root]["teacher_regret"]
        for root in ordered
    ]
    result = {
        "schema": DIAGNOSTIC_SUMMARY_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "formal_score_sha256": score_sha,
        "raw_trace_set_sha256": raw_sha,
        "core_runner_contract_sha256": runner_contract_sha,
        "diagnostic_row_set_sha256": row_set_sha,
        "core_runner_receipt_sha256": runner_receipt_sha,
        "diagnostic_status": "COMPLETE",
        "eligible_decisions_expected_observed": [len(expected), len(rows)],
        "independent_roots_expected_observed": [128, 128],
        "model_output_failure_count": 0,
        "root_first_true_successor_exact_regret": statistics.fmean(
            root_metrics[root]["true_regret"] for root in ordered
        ),
        "root_first_predicted_successor_exact_regret": statistics.fmean(
            root_metrics[root]["predicted_regret"] for root in ordered
        ),
        "predicted_minus_true_regret": _paired_bootstrap(predicted_minus_true, seed=2026090304),
        "root_first_teacher_forced_depth2_exact_regret": statistics.fmean(
            root_metrics[root]["teacher_regret"] for root in ordered
        ),
        "root_first_recursive_depth2_exact_regret": statistics.fmean(
            root_metrics[root]["recursive_regret"] for root in ordered
        ),
        "recursive_minus_teacher_regret": _paired_bootstrap(
            recursive_minus_teacher, seed=2026090305
        ),
        "root_first_depth2_latent_drift": statistics.fmean(
            root_metrics[root]["latent_drift"] for root in ordered
        ),
        "root_first_guard_all_optimal_block_rate": statistics.fmean(
            root_metrics[root]["guard_all_optimal_blocked"] for root in ordered
        ),
    }
    result["diagnostic_summary_sha256"] = canonical_sha256(result)
    validate_diagnostic_summary(result)
    return result


def summarize_private_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    *,
    formal_score: Mapping[str, Any],
    raw_traces: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail closed for the legacy server-authored diagnostic-row interface.

    A COMPLETE summary can only be returned by the scorer-private core producer, which derives
    every row from bound roots, raw action prefixes, core physics, and the locked model stack.
    """

    del rows
    score_sha, raw_sha, _ordered_traces = _validate_formal_bindings(formal_score, raw_traces)
    return incomplete_diagnostic_summary(
        formal_score_sha256=score_sha,
        raw_trace_set_sha256=raw_sha,
        reason_code="CORE_DIAGNOSTIC_RUNNER_REQUIRED",
    )


def _validate_gap(value: Any, *, expected_seed: int) -> None:
    required = {
        "estimate",
        "ci95",
        "independent_roots_n",
        "bootstrap_draws",
        "bootstrap_seed",
    }
    if not isinstance(value, Mapping):
        _fail("diagnostic bootstrap result must be an object")
    require_exact_fields(value, required, label="diagnostic bootstrap result")
    _finite(value.get("estimate"), label="diagnostic bootstrap estimate")
    interval = value.get("ci95")
    if not isinstance(interval, list) or len(interval) != 2:
        _fail("diagnostic bootstrap interval must have two endpoints")
    lower = _finite(interval[0], label="diagnostic bootstrap lower bound")
    upper = _finite(interval[1], label="diagnostic bootstrap upper bound")
    if lower > upper:
        _fail("diagnostic bootstrap interval is reversed")
    if (
        value.get("independent_roots_n") != 128
        or value.get("bootstrap_draws") != 10_000
        or value.get("bootstrap_seed") != expected_seed
    ):
        _fail("diagnostic bootstrap contract changed")


def validate_diagnostic_summary(value: Mapping[str, Any]) -> dict[str, Any]:
    require_sha256(value.get("diagnostic_summary_sha256"), label="diagnostic summary")
    unsigned = dict(value)
    unsigned.pop("diagnostic_summary_sha256", None)
    if canonical_sha256(unsigned) != value["diagnostic_summary_sha256"]:
        _fail("diagnostic summary digest does not match its content")
    if value.get("schema") != DIAGNOSTIC_SUMMARY_SCHEMA or value.get("protocol_id") != PROTOCOL_ID:
        _fail("diagnostic summary metadata is invalid")
    require_sha256(value.get("formal_score_sha256"), label="diagnostic formal score")
    require_sha256(value.get("raw_trace_set_sha256"), label="diagnostic raw trace set")
    status = value.get("diagnostic_status")
    if status == "INCOMPLETE":
        require_exact_fields(
            value, INCOMPLETE_SUMMARY_FIELDS, label="incomplete diagnostic summary"
        )
        if value.get("reason_code") not in INCOMPLETE_REASON_CODES:
            _fail("incomplete diagnostic reason_code is not registered")
        return dict(value)
    if status != "COMPLETE":
        _fail("diagnostic status is invalid")
    require_exact_fields(value, NORMAL_SUMMARY_FIELDS, label="complete diagnostic summary")
    for field in (
        "core_runner_contract_sha256",
        "diagnostic_row_set_sha256",
        "core_runner_receipt_sha256",
    ):
        require_sha256(value.get(field), label=field)
    census = value.get("eligible_decisions_expected_observed")
    roots = value.get("independent_roots_expected_observed")
    if (
        not isinstance(census, list)
        or len(census) != 2
        or any(_nonnegative_int(item, label="diagnostic census count") <= 0 for item in census)
        or census[0] != census[1]
        or roots != [128, 128]
        or value.get("model_output_failure_count") != 0
    ):
        _fail("complete diagnostic summary has an incomplete denominator")
    for field in (
        "root_first_true_successor_exact_regret",
        "root_first_predicted_successor_exact_regret",
        "root_first_teacher_forced_depth2_exact_regret",
        "root_first_recursive_depth2_exact_regret",
        "root_first_depth2_latent_drift",
    ):
        if _finite(value.get(field), label=field) < 0:
            _fail(f"{field} must be non-negative")
    guard_rate = _finite(
        value.get("root_first_guard_all_optimal_block_rate"), label="guard over-block rate"
    )
    if not 0 <= guard_rate <= 1:
        _fail("guard over-block rate must be in [0,1]")
    _validate_gap(value.get("predicted_minus_true_regret"), expected_seed=2026090304)
    _validate_gap(value.get("recursive_minus_teacher_regret"), expected_seed=2026090305)
    return dict(value)


__all__ = [
    "DIAGNOSTIC_ROW_SCHEMA",
    "DIAGNOSTIC_SUMMARY_SCHEMA",
    "INCOMPLETE_REASON_CODES",
    "incomplete_diagnostic_summary",
    "summarize_private_diagnostics",
    "validate_diagnostic_summary",
]
