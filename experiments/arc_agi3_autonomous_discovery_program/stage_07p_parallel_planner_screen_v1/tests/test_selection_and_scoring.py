from __future__ import annotations

import copy
from typing import Any

import pytest
from conftest import digest, make_root_manifest

from switchdoor_stage7p.contracts import ContractError, canonical_sha256
from switchdoor_stage7p.design import (
    build_confirmation_roster,
    build_selection_roster,
    validate_roster,
)
from switchdoor_stage7p.scoring import (
    _score_exact_replay_outcomes,
    build_result_capsule,
    validate_result_capsule,
    validate_score,
)
from switchdoor_stage7p.selection import (
    _build_selection_lock_from_exact_replay,
    validate_selection_lock,
)


def rehash(value: dict[str, Any], field: str) -> None:
    unsigned = dict(value)
    unsigned.pop(field)
    value[field] = canonical_sha256(unsigned)


def outcome(row: dict[str, Any], *, completion: bool, cost: float) -> dict[str, Any]:
    return {
        "row_id": row["row_id"],
        "full_two_level_completion": completion,
        "completed_levels": 2 if completion else 0,
        "episode_penalized_primitive_action_cost": cost,
        "cap_rate": 0.0 if completion else 1.0,
        "predictor_node_count": 100,
        "model_output_failure_count": 0,
    }


def selection_artifacts(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    roots = make_root_manifest("selection", model_manifest["model_manifest_sha256"])
    roster = build_selection_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
    )
    outcomes = []
    for row in roster["rows"]:
        selected = row["method_id"] == "online_error_gate_h1_h3"
        cost = 10.0 if selected else 20.0 + len(row["method_id"]) / 100
        outcomes.append(outcome(row, completion=selected, cost=cost))
    lock = _build_selection_lock_from_exact_replay(
        outcomes=outcomes,
        roster=roster,
        shortlist_lock=shortlist_lock,
        raw_trace_set_sha256=digest("selection-traces"),
    )
    return roster, outcomes, lock


def test_selection_roster_is_complete_and_lock_selects_one_challenger(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    roster, outcomes, lock = selection_artifacts(model_manifest, shortlist_lock)
    assert validate_roster(roster, phase="selection") == roster
    assert len(roster["rows"]) == 896
    assert len({row["block_id"] for row in roster["rows"]}) == 128
    assert lock["selected_challenger_id"] == "online_error_gate_h1_h3"
    assert lock["selected_even_if_negative"]
    assert validate_selection_lock(lock) == lock
    with pytest.raises(ContractError):
        _build_selection_lock_from_exact_replay(
            outcomes=outcomes[:-1],
            roster=roster,
            shortlist_lock=shortlist_lock,
            raw_trace_set_sha256=digest("selection-traces"),
        )

    reranked = copy.deepcopy(lock)
    reranked["challenger_ranking"][0], reranked["challenger_ranking"][1] = (
        reranked["challenger_ranking"][1],
        reranked["challenger_ranking"][0],
    )
    reranked["selected_challenger_id"] = reranked["challenger_ranking"][0]
    rehash(reranked, "selection_lock_sha256")
    with pytest.raises(ContractError, match="not derivable"):
        validate_selection_lock(reranked)

    unregistered = copy.deepcopy(lock)
    replaced = unregistered["challenger_ranking"][-1]
    unregistered["candidate_summaries"]["invented_planner"] = unregistered[
        "candidate_summaries"
    ].pop(replaced)
    unregistered["challenger_ranking"][-1] = "invented_planner"
    rehash(unregistered, "selection_lock_sha256")
    with pytest.raises(ContractError, match="unregistered method"):
        validate_selection_lock(unregistered)

    invalid_root_count = copy.deepcopy(lock)
    invalid_root_count["candidate_summaries"][lock["selected_challenger_id"]]["root_count"] = 63
    rehash(invalid_root_count, "selection_lock_sha256")
    with pytest.raises(ContractError, match="exactly 64 roots"):
        validate_selection_lock(invalid_root_count)

    invalid_rate = copy.deepcopy(lock)
    invalid_rate["candidate_summaries"][lock["selected_challenger_id"]][
        "root_first_full_completion"
    ] = 1.1
    rehash(invalid_rate, "selection_lock_sha256")
    with pytest.raises(ContractError, match=r"\[0, 1\]"):
        validate_selection_lock(invalid_rate)

    wrong_roots = copy.deepcopy(shortlist_lock)
    wrong_roots["selection_root_manifest_sha256"] = digest("different-development-roots")
    rehash(wrong_roots, "shortlist_lock_sha256")
    roots = make_root_manifest("selection", model_manifest["model_manifest_sha256"])
    with pytest.raises(ContractError, match="cross-bind"):
        build_selection_roster(
            root_manifest=roots,
            model_manifest=model_manifest,
            shortlist_lock=wrong_roots,
        )


def test_selection_still_locks_a_challenger_when_all_are_negative(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    roots = make_root_manifest("selection", model_manifest["model_manifest_sha256"])
    roster = build_selection_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
    )
    costs = {
        "risk_h3": 11.0,
        "beam_h6_b160": 12.0,
        "uct_h12_b160": 13.0,
        "online_error_gate_h1_h3": 14.0,
        "aspiration_history_h3": 15.0,
    }
    outcomes = [
        outcome(row, completion=False, cost=costs.get(row["method_id"], 20.0))
        for row in roster["rows"]
    ]
    lock = _build_selection_lock_from_exact_replay(
        outcomes=outcomes,
        roster=roster,
        shortlist_lock=shortlist_lock,
        raw_trace_set_sha256=digest("negative-selection-traces"),
    )
    assert lock["selected_challenger_id"] == "risk_h3"


def test_confirmation_root_first_score_and_export_gate(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    _selection_roster, _selection_outcomes, lock = selection_artifacts(
        model_manifest, shortlist_lock
    )
    roots = make_root_manifest(
        "confirmation",
        model_manifest["model_manifest_sha256"],
        selection_lock_sha256=lock["selection_lock_sha256"],
    )
    roster = build_confirmation_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
        selection_lock=lock,
    )
    assert len(roster["rows"]) == 1_728
    outcomes = []
    for row in roster["rows"]:
        if row["role"] == "selected_challenger":
            outcomes.append(outcome(row, completion=True, cost=10.0))
        elif row["role"] == "same_ceiling_anchor":
            outcomes.append(outcome(row, completion=False, cost=12.0))
        else:
            outcomes.append(outcome(row, completion=False, cost=14.0))
    score = _score_exact_replay_outcomes(
        outcomes=outcomes,
        roster=roster,
        selection_lock=lock,
        raw_trace_set_sha256=digest("traces"),
        incident_counts={
            "scientific_deviation_count": 0,
            "unresolved_validity_threat_count": 0,
            "unresolved_infrastructure_interruption_count": 0,
        },
    )
    assert validate_score(score) == score
    assert score["fixed_denominator"]["independent_roots"] == 96
    assert score["fixed_denominator"]["episode_rows_expected_observed"] == [1728, 1728]
    assert score["result_state"] == "CONFIRMED_SELECTED_PLANNER_COMPLETION_GAIN"
    assert (
        score["contrasts"]["primary_selected_challenger_minus_h3_completion"][
            "independent_root_count"
        ]
        == 96
    )
    ledger = {
        "hardware_summary": "one test accelerator",
        "software_summary": "test runtime",
        "wall_time_seconds_by_phase": {
            "offline_screen": 1.0,
            "live_selection": 2.0,
            "confirmation": 3.0,
        },
        "gpu_hours_total": 4.0,
        "infrastructure_retry_count": 0,
        "runtime_adaptations": ["test-only batch size"],
    }
    capsule = build_result_capsule(score, compute_ledger=ledger)
    assert "server_private_paired_root_contrasts" not in capsule
    assert validate_result_capsule(capsule) == capsule
    assert validate_result_capsule(capsule, score=score) == capsule
    with pytest.raises(ContractError):
        build_result_capsule(score, compute_ledger={**ledger, "trajectories": []})

    wrong_state = copy.deepcopy(score)
    wrong_state["result_state"] = "VALID_NO_CONFIRMED_PLANNER_GAIN"
    rehash(wrong_state, "score_sha256")
    with pytest.raises(ContractError, match="not derivable"):
        validate_score(wrong_state)

    wrong_estimate = copy.deepcopy(score)
    wrong_estimate["contrasts"]["primary_selected_challenger_minus_h3_completion"]["estimate"] = 0.5
    rehash(wrong_estimate, "score_sha256")
    with pytest.raises(ContractError, match="not reproducible"):
        validate_score(wrong_estimate)

    wrong_ci = copy.deepcopy(score)
    wrong_ci["contrasts"]["primary_selected_challenger_minus_h3_completion"]["ci"] = [
        0.25,
        0.75,
    ]
    rehash(wrong_ci, "score_sha256")
    with pytest.raises(ContractError, match="not reproducible"):
        validate_score(wrong_ci)

    incomplete_cells = copy.deepcopy(score)
    incomplete_cells["method_cell_aggregates"].pop()
    wrong_bootstrap_n = copy.deepcopy(score)
    wrong_bootstrap_n["contrasts"]["primary_selected_challenger_minus_h3_completion"][
        "independent_root_count"
    ] = 95
    incomplete_incidents = copy.deepcopy(score)
    incomplete_incidents["incident_counts"].pop("unresolved_validity_threat_count")
    extra_incident_detail = copy.deepcopy(score)
    extra_incident_detail["incident_counts"]["private_row_id"] = 0
    wrong_denominator = copy.deepcopy(score)
    wrong_denominator["fixed_denominator"]["independent_roots"] = 96.0
    wrong_scope = copy.deepcopy(score)
    wrong_scope["inference_scope"] = "confirmation_roots_only"
    reversed_ci = copy.deepcopy(score)
    reversed_ci["contrasts"]["primary_selected_challenger_minus_h3_completion"]["ci"] = [
        0.5,
        -0.5,
    ]
    for rehashed_attack in (
        incomplete_cells,
        wrong_bootstrap_n,
        incomplete_incidents,
        extra_incident_detail,
        wrong_denominator,
        wrong_scope,
        reversed_ci,
    ):
        rehash(rehashed_attack, "score_sha256")
        with pytest.raises(ContractError):
            validate_score(rehashed_attack)

    rebound_capsule = copy.deepcopy(capsule)
    rebound_capsule["provenance"]["score_sha256"] = digest("different-score")
    rehash(rebound_capsule, "capsule_sha256")
    assert validate_result_capsule(rebound_capsule) == rebound_capsule
    with pytest.raises(ContractError, match="exact projection"):
        validate_result_capsule(rebound_capsule, score=score)


def test_confirmation_roots_must_bind_exact_selection_lock(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    _roster, _outcomes, lock = selection_artifacts(model_manifest, shortlist_lock)
    roots = make_root_manifest(
        "confirmation",
        model_manifest["model_manifest_sha256"],
        selection_lock_sha256=digest("wrong-selection-lock"),
    )
    with pytest.raises(ContractError):
        build_confirmation_roster(
            root_manifest=roots,
            model_manifest=model_manifest,
            shortlist_lock=shortlist_lock,
            selection_lock=lock,
        )
