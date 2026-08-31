from __future__ import annotations

import copy
import hashlib
from collections.abc import Iterator
from typing import Any

import pytest

from switchdoor_stage7b.config import BASE_FAMILIES, MAPPINGS, PROTOCOL_ID
from switchdoor_stage7b.contracts import ContractError, canonical_sha256
from switchdoor_stage7b.diagnostic import (
    _summarize_core_produced_diagnostics,
    incomplete_diagnostic_summary,
    summarize_private_diagnostics,
    validate_diagnostic_summary,
)


def _core_summary(
    rows: list[dict[str, Any]],
    *,
    formal_score: dict[str, Any],
    raw_traces: list[dict[str, Any]],
) -> dict[str, Any]:
    return _summarize_core_produced_diagnostics(
        rows,
        formal_score=formal_score,
        raw_traces=raw_traces,
        core_runner_contract_sha256="c" * 64,
        diagnostic_row_set_sha256=canonical_sha256(rows),
        core_runner_receipt_sha256="d" * 64,
    )


def _arm_specs() -> Iterator[tuple[str, str, str, str, str]]:
    for slot in ("s0", "s1", "s2", "s3"):
        yield "single_h1_true", slot, "single", "h1", "true"
    yield "mean4_h1_true", "mean4", "mean4", "h1", "true"
    for slot in ("s0", "s1", "s2", "s3"):
        yield "single_d2_true", slot, "single", "depth_le_2", "true"
    yield "mean4_d2_true", "mean4", "mean4", "depth_le_2", "true"
    yield "mean4_d2_wrong", "mean4", "mean4", "depth_le_2", "deterministic_complement"


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _formal_inputs() -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    from test_diagnostic_capsule_cli import valid_score

    raw_traces: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    ordinal = 0
    for root_index in range(128):
        root_id = f"root_{root_index:03d}"
        for mapping in MAPPINGS:
            for base in BASE_FAMILIES:
                for arm, head, aggregation, horizon, rule in _arm_specs():
                    row_id = f"formal_row_{ordinal:05d}"
                    ordinal += 1
                    levels = []
                    for level_id in ("L2", "L3"):
                        decisions = []
                        if arm == "mean4_d2_true":
                            before = _sha(f"{row_id}:{level_id}:before")
                            decisions.append(
                                {
                                    "before_rgb_sha256": before,
                                    "executed_action": 0,
                                    "after_rgb_sha256": _sha(f"{row_id}:{level_id}:after"),
                                    "terminated": True,
                                    "planner_receipt": {},
                                }
                            )
                        levels.append(
                            {
                                "level_id": level_id,
                                "initial_rgb_sha256": _sha(f"{row_id}:{level_id}:initial"),
                                "decisions": decisions,
                            }
                        )
                    raw_traces.append(
                        {
                            "schema": "switchdoor-stage7b-raw-episode-trace-v1",
                            "protocol_id": PROTOCOL_ID,
                            "row_id": row_id,
                            "root_id": root_id,
                            "mapping": mapping,
                            "base_family_id": base,
                            "arm_id": arm,
                            "head_or_ensemble_id": head,
                            "readout_aggregation": aggregation,
                            "planning_horizon": horizon,
                            "typed_rule_condition": rule,
                            "wall_time_seconds": 0.1,
                            "levels": levels,
                        }
                    )
    assert len(raw_traces) == 8_448
    raw_sha = canonical_sha256(raw_traces)
    formal_score = valid_score()
    formal_score["raw_trace_set_sha256"] = raw_sha
    formal_score.pop("score_sha256")
    formal_score["score_sha256"] = canonical_sha256(formal_score)
    for trace in raw_traces:
        if trace["arm_id"] != "mean4_d2_true":
            continue
        for level in trace["levels"]:
            for decision_index, decision in enumerate(level["decisions"]):
                diagnostic_rows.append(
                    {
                        "schema": "switchdoor-stage7b-private-decision-diagnostic-v1",
                        "protocol_id": PROTOCOL_ID,
                        "formal_score_sha256": formal_score["score_sha256"],
                        "raw_trace_set_sha256": raw_sha,
                        "row_id": trace["row_id"],
                        "root_id": trace["root_id"],
                        "mapping": trace["mapping"],
                        "base_family_id": trace["base_family_id"],
                        "level_id": level["level_id"],
                        "decision_index": decision_index,
                        "before_rgb_sha256": decision["before_rgb_sha256"],
                        "source_arm_id": "mean4_d2_true",
                        "exact_first_action_costs": [0, 1, 2, 3, 4],
                        "true_successor_cost_scores": [0, 1, 2, 3, 4],
                        "predicted_successor_cost_scores": [1, 0, 2, 3, 4],
                        "depth2_eligible": True,
                        "teacher_forced_depth2_first_action_scores": [0, 1, 2, 3, 4],
                        "recursive_depth2_first_action_scores": [1, 0, 2, 3, 4],
                        "depth2_latent_drift_mean": 0.5,
                        "guard_masked_actions": [0],
                        "model_output_failure": False,
                    }
                )
    assert len(diagnostic_rows) == 1_536
    return raw_traces, formal_score, diagnostic_rows


@pytest.fixture(scope="module")
def diagnostic_inputs() -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    return _formal_inputs()


@pytest.fixture(scope="module")
def complete_summary(
    diagnostic_inputs: tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]],
) -> dict[str, Any]:
    raw_traces, formal_score, rows = diagnostic_inputs
    return _core_summary(rows, formal_score=formal_score, raw_traces=raw_traces)


def test_complete_census_is_derived_from_bound_raw_traces(
    complete_summary: dict[str, Any],
) -> None:
    validate_diagnostic_summary(complete_summary)
    assert complete_summary["diagnostic_status"] == "COMPLETE"
    assert complete_summary["eligible_decisions_expected_observed"] == [1_536, 1_536]
    assert complete_summary["predicted_minus_true_regret"]["estimate"] == 1
    assert complete_summary["recursive_minus_teacher_regret"]["estimate"] == 1
    assert complete_summary["root_first_guard_all_optimal_block_rate"] == 1


def test_missing_or_wrong_decision_identity_returns_incomplete(
    diagnostic_inputs: tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]],
) -> None:
    raw_traces, formal_score, rows = diagnostic_inputs
    missing = _core_summary(rows[:-1], formal_score=formal_score, raw_traces=raw_traces)
    assert missing["diagnostic_status"] == "INCOMPLETE"
    assert missing["reason_code"] == "CENSUS_MISMATCH"
    altered = copy.deepcopy(rows)
    altered[0]["before_rgb_sha256"] = "f" * 64
    mismatched = _core_summary(altered, formal_score=formal_score, raw_traces=raw_traces)
    assert mismatched["reason_code"] == "CENSUS_MISMATCH"


def test_model_output_failure_cannot_produce_biased_diagnostic_metrics(
    diagnostic_inputs: tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]],
) -> None:
    raw_traces, formal_score, rows = diagnostic_inputs
    altered = copy.deepcopy(rows)
    altered[0]["model_output_failure"] = True
    for field in (
        "true_successor_cost_scores",
        "predicted_successor_cost_scores",
        "teacher_forced_depth2_first_action_scores",
        "recursive_depth2_first_action_scores",
        "depth2_latent_drift_mean",
    ):
        altered[0][field] = None
    result = _core_summary(altered, formal_score=formal_score, raw_traces=raw_traces)
    validate_diagnostic_summary(result)
    assert result["diagnostic_status"] == "INCOMPLETE"
    assert result["reason_code"] == "MODEL_OUTPUT_FAILURE"
    assert "predicted_minus_true_regret" not in result


def test_formal_raw_trace_digest_is_not_self_reported(
    diagnostic_inputs: tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]],
) -> None:
    raw_traces, formal_score, rows = diagnostic_inputs
    altered_score = copy.deepcopy(formal_score)
    altered_score["raw_trace_set_sha256"] = "f" * 64
    altered_score.pop("score_sha256")
    altered_score["score_sha256"] = canonical_sha256(altered_score)
    with pytest.raises(ContractError, match="raw trace set digest"):
        _core_summary(rows, formal_score=altered_score, raw_traces=raw_traces)


def test_diagnostic_rejects_digest_valid_but_incomplete_formal_score(
    diagnostic_inputs: tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]],
) -> None:
    raw_traces, formal_score, rows = diagnostic_inputs
    incomplete_score = {
        "schema": formal_score["schema"],
        "protocol_id": formal_score["protocol_id"],
        "raw_trace_set_sha256": formal_score["raw_trace_set_sha256"],
        "fixed_denominator": {"complete": True},
    }
    incomplete_score["score_sha256"] = canonical_sha256(incomplete_score)
    with pytest.raises(ContractError, match="missing or extra"):
        _core_summary(
            rows,
            formal_score=incomplete_score,
            raw_traces=raw_traces,
        )


def test_formal_raw_trace_jsonl_order_is_canonicalized_by_row_id(
    diagnostic_inputs: tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]],
    complete_summary: dict[str, Any],
) -> None:
    raw_traces, formal_score, rows = diagnostic_inputs
    reversed_jsonl_order = list(reversed(raw_traces))
    result = _core_summary(rows, formal_score=formal_score, raw_traces=reversed_jsonl_order)
    assert result == complete_summary


def test_formal_raw_trace_duplicate_row_id_fails_closed(
    diagnostic_inputs: tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]],
) -> None:
    raw_traces, formal_score, rows = diagnostic_inputs
    duplicated = copy.deepcopy(raw_traces)
    duplicated.append(copy.deepcopy(duplicated[0]))
    with pytest.raises(ContractError, match="duplicate row_id"):
        _core_summary(
            rows,
            formal_score=formal_score,
            raw_traces=duplicated,
        )


def test_legacy_server_authored_rows_can_never_produce_complete(
    diagnostic_inputs: tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]],
) -> None:
    raw_traces, formal_score, rows = diagnostic_inputs
    result = summarize_private_diagnostics(
        rows,
        formal_score=formal_score,
        raw_traces=raw_traces,
    )
    assert result["diagnostic_status"] == "INCOMPLETE"
    assert result["reason_code"] == "CORE_DIAGNOSTIC_RUNNER_REQUIRED"


def test_summary_variants_are_exact_and_incomplete_reason_is_enumerated(
    complete_summary: dict[str, Any],
) -> None:
    incomplete = incomplete_diagnostic_summary(
        formal_score_sha256="a" * 64,
        raw_trace_set_sha256="b" * 64,
        reason_code="DIAGNOSTIC_NOT_RUN",
    )
    validate_diagnostic_summary(incomplete)
    with pytest.raises(ContractError, match="not registered"):
        incomplete_diagnostic_summary(
            formal_score_sha256="a" * 64,
            raw_trace_set_sha256="b" * 64,
            reason_code="server path /private/root_001",
        )
    altered = copy.deepcopy(incomplete)
    altered["reason"] = "free text is forbidden"
    altered.pop("diagnostic_summary_sha256")
    altered["diagnostic_summary_sha256"] = canonical_sha256(altered)
    with pytest.raises(ContractError, match="missing or extra"):
        validate_diagnostic_summary(altered)
    leaked = copy.deepcopy(complete_summary)
    leaked["root_ids"] = ["root_000"]
    leaked.pop("diagnostic_summary_sha256")
    leaked["diagnostic_summary_sha256"] = canonical_sha256(leaked)
    with pytest.raises(ContractError, match="missing or extra"):
        validate_diagnostic_summary(leaked)
