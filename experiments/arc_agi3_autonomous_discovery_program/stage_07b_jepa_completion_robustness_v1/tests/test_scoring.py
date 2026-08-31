from __future__ import annotations

import copy
from typing import Any

import pytest

from switchdoor_stage7b.config import PROTOCOL_ID, scientific_config_sha256
from switchdoor_stage7b.contracts import ContractError, canonical_sha256
from switchdoor_stage7b.design import build_confirmation_roster
from switchdoor_stage7b.replay import AUDIT_SCHEMA, DERIVED_CHECKS
from switchdoor_stage7b.scoring import (
    METRICS,
    _aggregate_by_root_arm,
    _factor_attribution,
    _result_state,
    score_confirmation,
    validate_score,
)


def synthetic_episodes(roster: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    root_indices = {
        root_id: index
        for index, root_id in enumerate(sorted({row["root_id"] for row in roster["rows"]}))
    }
    for row in roster["rows"]:
        index = root_indices[row["root_id"]]
        arm = row["arm_id"]
        if arm == "single_h1_true":
            full = index % 32 == 0
            cost = 60.0
        elif arm == "mean4_h1_true":
            full = index % 16 == 0
            cost = 57.0
        elif arm == "single_d2_true":
            full = index % 8 == 0
            cost = 55.0
        elif arm == "mean4_d2_true":
            full = index % 4 == 0
            cost = 48.0
        else:
            full = index % 32 == 0
            cost = 63.0
        completed = 2 if full else 1
        decisions = 10
        predictor_per_decision = 5 if row["planning_horizon"] == "h1" else 30
        heads = 1 if row["readout_aggregation"] == "single" else 4
        calls_per_decision = 1 if row["planning_horizon"] == "h1" else 2
        result.append(
            {
                "schema": "switchdoor-stage7b-replayed-episode-v1",
                "protocol_id": PROTOCOL_ID,
                "row_id": row["row_id"],
                "root_id": row["root_id"],
                "mapping": row["mapping"],
                "base_family_id": row["base_family_id"],
                "arm_id": arm,
                "head_or_ensemble_id": row["head_or_ensemble_id"],
                "readout_aggregation": row["readout_aggregation"],
                "planning_horizon": row["planning_horizon"],
                "typed_rule_condition": row["typed_rule_condition"],
                "ensemble_head_slots": row["ensemble_head_slots"],
                "execution_stack_sha256": row["execution_stack_sha256"],
                "completed_levels": completed,
                "l2_action_cap_hit": False,
                "l3_action_cap_hit": not full,
                "episode_penalized_primitive_action_cost": cost,
                "full_two_level_completion": full,
                "decision_count": decisions,
                "model_output_failure_count": 0,
                "fallback_action_count": 0,
                "guard_intervention_count": 2,
                "self_loop_count": 1,
                "short_cycle_count": 1,
                "predictor_node_count": predictor_per_decision * decisions,
                "predictor_batch_call_count": calls_per_decision * decisions,
                "readout_node_count": predictor_per_decision * heads * decisions,
                "readout_call_count": calls_per_decision * heads * decisions,
                "wall_time_seconds": float(heads * predictor_per_decision) / 100,
            }
        )
    return sorted(result, key=lambda row: row["row_id"])


def execution_audit(roster: dict[str, Any], episodes: list[dict[str, Any]]) -> dict[str, Any]:
    result = {
        "schema": AUDIT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_freeze_sha256": "f" * 64,
        "source_revision": "deadbeef",
        "core_source_manifest_sha256": "0" * 64,
        "model_roster_lock_sha256": roster["model_roster_lock_sha256"],
        "exclusion_union_sha256": "b" * 64,
        "confirmation_root_manifest_sha256": roster["root_manifest_sha256"],
        "confirmation_roster_sha256": roster["confirmation_roster_sha256"],
        "first_final_claim_set_sha256": "c" * 64,
        "finalization_receipt_set_sha256": "d" * 64,
        "claim_ledger_snapshot_sha256": "e" * 64,
        "raw_trace_set_sha256": "a" * 64,
        "replayed_episode_set_sha256": canonical_sha256(episodes),
        "episode_rows_expected_observed": [8_448, 8_448],
        "derived_checks": {key: True for key in DERIVED_CHECKS},
        "incidents_and_deviations": {
            "scientific_deviation_count": 0,
            "resolved_infrastructure_incident_count": 1,
            "unresolved_validity_threat_count": 0,
            "unresolved_nonvalidity_incident_count": 0,
        },
    }
    result["execution_audit_sha256"] = canonical_sha256(result)
    return result


@pytest.fixture(scope="module")
def scored_result(request: pytest.FixtureRequest) -> tuple[dict, list[dict], dict]:
    root_manifest = request.getfixturevalue("root_manifest")
    exclusion_union = request.getfixturevalue("exclusion_union")
    model_lock = request.getfixturevalue("model_lock")
    roster = build_confirmation_roster(
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_roster_lock=model_lock,
    )
    episodes = synthetic_episodes(roster)
    score = score_confirmation(
        roster=roster,
        episodes=episodes,
        execution_audit=execution_audit(roster, episodes),
    )
    return score, episodes, roster


def test_root_first_factorial_score_is_qualified(
    scored_result: tuple[dict, list[dict], dict],
) -> None:
    score, _episodes, _roster = scored_result
    validate_score(score)
    assert score["fixed_denominator"]["episode_rows_expected_observed"] == [8_448, 8_448]
    assert score["contrasts"]["primary_completion"]["ci"][0] > 0
    assert score["contrasts"]["cost_saving"]["ci"][0] > 0
    assert score["contrasts"]["rule_completion"]["ci"][0] > 0
    assert score["contrasts"]["aggregation_main_effect"]["confidence_level"] == pytest.approx(
        0.9833333333333333
    )
    assert score["distributed_success"]["all_six_cells_meet_minimum"]
    assert score["result_state"] == "QUALIFIED_JEPA_COMPLETION_ROBUSTNESS"
    assert score["anonymous_single_head_dispersion"]["anonymous_single_head_cells_n"] == 12


def test_missing_or_duplicate_formal_key_fails_closed(
    scored_result: tuple[dict, list[dict], dict],
) -> None:
    _score, episodes, roster = scored_result
    altered = copy.deepcopy(episodes)
    altered[-1] = copy.deepcopy(altered[0])
    audit = execution_audit(roster, altered)
    with pytest.raises(ContractError, match="formal key"):
        score_confirmation(roster=roster, episodes=altered, execution_audit=audit)


def test_episode_cannot_be_counted_as_independent_root(
    scored_result: tuple[dict, list[dict], dict],
) -> None:
    score, _episodes, _roster = scored_result
    assert score["contrasts"]["primary_completion"]["independent_roots_n"] == 128
    assert score["cell_aggregates"]["single_h1_true"]["independent_roots_n"] == 128
    assert score["fixed_denominator"]["episode_rows_expected_observed"][0] == 8_448


def test_root_within_balanced_rows_are_equally_weighted(
    scored_result: tuple[dict, list[dict], dict],
) -> None:
    _score, _episodes, roster = scored_result
    mapping_index = {"same_color": 0, "cross_color": 1}
    base_index = {"c0": 0, "c1": 1, "c2": 2}
    head_index = {"s0": 0, "s1": 1, "s2": 2, "s3": 3}
    metrics: dict[str, dict[str, float]] = {}
    for row in roster["rows"]:
        value = 100.0 * mapping_index[row["mapping"]] + 10.0 * base_index[row["base_family_id"]]
        if row["readout_aggregation"] == "single":
            value += head_index[row["head_or_ensemble_id"]]
        metrics[row["row_id"]] = {metric: value for metric in METRICS}

    roots, root_arm = _aggregate_by_root_arm(roster["rows"], metrics)
    assert len(roots) == 128
    for root in roots:
        assert root_arm[root]["single_h1_true"]["completion"] == pytest.approx(61.5)
        assert root_arm[root]["single_d2_true"]["completion"] == pytest.approx(61.5)
        assert root_arm[root]["mean4_h1_true"]["completion"] == pytest.approx(60.0)
        assert root_arm[root]["mean4_d2_true"]["completion"] == pytest.approx(60.0)
        assert root_arm[root]["mean4_d2_wrong"]["completion"] == pytest.approx(60.0)


@pytest.mark.parametrize(
    ("aggregation", "horizon", "interaction"),
    [
        (False, False, False),
        (False, False, True),
        (False, True, False),
        (False, True, True),
        (True, False, False),
        (True, False, True),
        (True, True, False),
        (True, True, True),
    ],
)
def test_factor_attribution_reports_each_supported_contrast_independently(
    aggregation: bool,
    horizon: bool,
    interaction: bool,
) -> None:
    def contrast(supported: bool) -> dict[str, Any]:
        return {"estimate": 0.1, "ci": [0.01 if supported else -0.01, 0.2]}

    contrasts = {
        "primary_completion": {"estimate": 0.2, "ci": [0.1, 0.3]},
        "aggregation_main_effect": contrast(aggregation),
        "horizon_main_effect": contrast(horizon),
        "interaction": contrast(interaction),
    }
    assert _factor_attribution(contrasts) == {
        "aggregation_main_effect_positive_supported": aggregation,
        "horizon_main_effect_positive_supported": horizon,
        "interaction_positive_supported": interaction,
    }


def test_factor_attribution_is_null_when_primary_gain_is_unconfirmed() -> None:
    contrasts = {
        "primary_completion": {"estimate": 0.2, "ci": [-0.1, 0.3]},
        "aggregation_main_effect": {"estimate": 0.2, "ci": [0.1, 0.3]},
        "horizon_main_effect": {"estimate": 0.2, "ci": [0.1, 0.3]},
        "interaction": {"estimate": 0.2, "ci": [0.1, 0.3]},
    }
    assert _factor_attribution(contrasts) is None


@pytest.mark.parametrize(
    ("primary", "cost", "rule", "distributed", "expected"),
    [
        (
            {"estimate": -0.1, "ci": [-0.2, 0.1]},
            {"estimate": 1.0, "ci": [0.5, 1.5]},
            {"estimate": 0.1, "ci": [0.05, 0.2]},
            True,
            "VALID_COMBINED_COMPLETION_GAIN_UNCONFIRMED",
        ),
        (
            {"estimate": 0.1, "ci": [-0.01, 0.2]},
            {"estimate": 1.0, "ci": [0.5, 1.5]},
            {"estimate": 0.1, "ci": [0.05, 0.2]},
            True,
            "VALID_COMBINED_COMPLETION_GAIN_UNCONFIRMED",
        ),
        (
            {"estimate": 0.1, "ci": [0.01, 0.2]},
            {"estimate": 1.0, "ci": [0.5, 1.5]},
            {"estimate": 0.1, "ci": [0.05, 0.2]},
            False,
            "VALID_COMBINED_GAIN_UNDISTRIBUTED",
        ),
        (
            {"estimate": 0.1, "ci": [0.01, 0.2]},
            {"estimate": 1.0, "ci": [-0.5, 1.5]},
            {"estimate": 0.1, "ci": [0.05, 0.2]},
            True,
            "VALID_DISTRIBUTED_GAIN_COST_UNCONFIRMED",
        ),
        (
            {"estimate": 0.1, "ci": [0.01, 0.2]},
            {"estimate": 1.0, "ci": [0.5, 1.5]},
            {"estimate": 0.1, "ci": [-0.05, 0.2]},
            True,
            "VALID_DISTRIBUTED_COST_GAIN_RULE_SENSITIVITY_UNCONFIRMED",
        ),
        (
            {"estimate": 0.1, "ci": [0.01, 0.2]},
            {"estimate": 1.0, "ci": [0.5, 1.5]},
            {"estimate": 0.1, "ci": [0.05, 0.2]},
            True,
            "QUALIFIED_JEPA_COMPLETION_ROBUSTNESS",
        ),
    ],
)
def test_result_state_precedence_uses_evidence_bounded_names(
    primary: dict[str, Any],
    cost: dict[str, Any],
    rule: dict[str, Any],
    distributed: bool,
    expected: str,
) -> None:
    contrasts = {
        "primary_completion": primary,
        "cost_saving": cost,
        "rule_completion": rule,
    }
    assert _result_state(contrasts, {"all_six_cells_meet_minimum": distributed}) == expected


def test_execution_validity_not_performance_is_fail_closed(
    scored_result: tuple[dict, list[dict], dict],
) -> None:
    _score, episodes, roster = scored_result
    audit = execution_audit(roster, episodes)
    audit["derived_checks"]["fresh_root_and_post_lock_contract_replayed"] = False
    audit.pop("execution_audit_sha256")
    audit["execution_audit_sha256"] = canonical_sha256(audit)
    with pytest.raises(ContractError, match="exact-rerun validity failure"):
        score_confirmation(roster=roster, episodes=episodes, execution_audit=audit)


def test_rehashed_empty_score_and_wrong_result_state_are_rejected(
    scored_result: tuple[dict, list[dict], dict],
) -> None:
    score, _episodes, _roster = scored_result
    empty = copy.deepcopy(score)
    empty["contrasts"] = {}
    empty.pop("score_sha256")
    empty["score_sha256"] = canonical_sha256(empty)
    with pytest.raises(ContractError, match="contrast roster"):
        validate_score(empty)
    wrong_state = copy.deepcopy(score)
    wrong_state["result_state"] = "VALID_COMBINED_COMPLETION_GAIN_UNCONFIRMED"
    wrong_state.pop("score_sha256")
    wrong_state["score_sha256"] = canonical_sha256(wrong_state)
    with pytest.raises(ContractError, match="does not recompute"):
        validate_score(wrong_state)


def _rehash_score(score: dict[str, Any]) -> None:
    score.pop("score_sha256", None)
    score["score_sha256"] = canonical_sha256(score)


def test_rehashed_cell_aggregate_that_breaks_episode_identity_is_rejected(
    scored_result: tuple[dict, list[dict], dict],
) -> None:
    score, _episodes, _roster = scored_result
    altered = copy.deepcopy(score)
    altered["cell_aggregates"]["single_h1_true"]["completed_levels"] += 0.1
    _rehash_score(altered)
    with pytest.raises(ContractError, match="episode identities"):
        validate_score(altered)


def test_rehashed_completion_interval_outside_mathematical_bounds_is_rejected(
    scored_result: tuple[dict, list[dict], dict],
) -> None:
    score, _episodes, _roster = scored_result
    altered = copy.deepcopy(score)
    altered["contrasts"]["primary_completion"]["ci"][1] = 1.01
    _rehash_score(altered)
    with pytest.raises(ContractError, match="mathematical bounds"):
        validate_score(altered)


def test_rehashed_distributed_union_below_cell_count_is_rejected(
    scored_result: tuple[dict, list[dict], dict],
) -> None:
    score, _episodes, _roster = scored_result
    altered = copy.deepcopy(score)
    altered["distributed_success"]["distinct_success_roots_any_cell"] = (
        max(altered["distributed_success"]["distinct_success_roots_by_cell"]) - 1
    )
    _rehash_score(altered)
    with pytest.raises(ContractError, match="distributed success summary"):
        validate_score(altered)
