from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from switchdoor_stage6 import scoring
from switchdoor_stage6.capsule import (
    INVALID_SOURCE_RECEIPT_KEYS,
    SOURCE_RECEIPT_KEYS,
    build_capsule,
    write_capsule,
)
from switchdoor_stage6.config import load_config, scientific_config_sha256
from switchdoor_stage6.contracts import ContractError
from switchdoor_stage6.design import ARMS, build_formal_schedule, registered_primary_lineages
from switchdoor_stage6.population import build_stage6_registry


def _outcomes(selected: str | None) -> dict[str, int]:
    return {outcome: int(outcome == selected) for outcome in sorted(scoring.CALL_OUTCOMES)}


def _level(
    *, arm: str, index: int, penalized_actions: int, prompt_identity: str
) -> dict[str, object]:
    reader_outcome = None
    accepted_updates = 0
    grounded_updates = 0
    if index == 0 and arm == "online_multi_belief_jepa":
        reader_outcome = "accepted_known"
        accepted_updates = grounded_updates = 1
    elif index == 0 and arm == "reader_update_blocked_multi_belief_jepa":
        reader_outcome = "accepted_known_blocked"
    elif index == 0 and arm == "reactive_map_jepa":
        reader_outcome = "accepted_known"
        accepted_updates = grounded_updates = 1
    receipt = None
    if reader_outcome is not None:
        raw = "{}"
        prompt_group = "primary" if arm != "reactive_map_jepa" else "reactive"
        receipt = {
            "schema": "switchdoor-stage5-reader-call-v1",
            "query_point": "post_informative_interact",
            "prompt_sha256": hashlib.sha256(
                f"{prompt_identity}:{prompt_group}".encode()
            ).hexdigest(),
            "raw_output": raw,
            "raw_output_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "outcome": reader_outcome,
            "proposal": {},
            "verification": {},
            "belief_before": "UNKNOWN",
            "belief_after": "UNKNOWN",
            "update_blocked": arm == "reader_update_blocked_multi_belief_jepa",
            "semantic_retries": 0,
            "input_token_count": 10,
        }
    traces: list[dict[str, object]] = []
    if receipt is not None:
        traces.append(
            {
                "reader_receipt": receipt,
                "belief_before": {"verified_rule": None},
                "conditioned_vs_blind_action_changed": False,
            }
        )
    if arm == "online_multi_belief_jepa" and index == 1:
        traces.append(
            {
                "reader_receipt": None,
                "belief_before": {"verified_rule": "SAME_COLOR"},
                "conditioned_vs_blind_action_changed": True,
            }
        )
    return {
        "level_id": ("diagnostic", "execution_1", "execution_2")[index],
        "completed": True,
        "outcome": "WIN",
        "actions": penalized_actions,
        "action_cap": 99,
        "oracle_actions": 1,
        "penalized_actions": penalized_actions,
        "reader_call_count": int(reader_outcome is not None),
        "reader_outcome_counts": _outcomes(reader_outcome),
        "accepted_update_count": accepted_updates,
        "grounded_correct_update_count": grounded_updates,
        "informative_probe_executed": arm == "online_multi_belief_jepa" and index == 0,
        "jepa_decisions": 1,
        "jepa_invalid_outputs": 0,
        "fallback_decisions": 0,
        "conditioned_vs_blind_action_changed": arm == "online_multi_belief_jepa" and index == 1,
        "belief_at_start": {},
        "belief_at_end": {},
        "traces": traces,
    }


def _formal_inputs() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    total_cost = {
        "online_multi_belief_jepa": 9,
        "reader_update_blocked_multi_belief_jepa": 12,
        "reactive_map_jepa": 11,
        "oracle_singleton_jepa": 8,
    }
    rows: list[dict[str, object]] = []
    for block in build_formal_schedule():
        truth = "SAME_COLOR" if block.mapping == "same_color" else "CROSS_COLOR"
        wrong = block.prior_stratum == "skew" and block.prior_top_rule != truth
        for arm in ARMS:
            costs = [total_cost[arm] // 3] * 3
            costs[-1] += total_cost[arm] - sum(costs)
            rows.append(
                {
                    "schema": "switchdoor-stage6-trajectory-v1",
                    "protocol_id": load_config()["protocol_id"],
                    "scientific_binding_id": "a" * 64,
                    "trajectory_id": f"trajectory-{len(rows):04d}",
                    "block_id": block.block_id,
                    "root_id": block.root_id,
                    "mapping": block.mapping,
                    "lineage_id": block.lineage_id,
                    "reader_seed": block.reader_seed,
                    "prior_stratum": block.prior_stratum,
                    "prior_top_rule": block.prior_top_rule,
                    "arm": arm,
                    "execution_order_index": block.arm_order.index(arm) + 1,
                    "levels": [
                        _level(
                            arm=arm,
                            index=index,
                            penalized_actions=cost,
                            prompt_identity=block.block_id,
                        )
                        for index, cost in enumerate(costs)
                    ],
                    "completed_episode": True,
                    "primary_total_penalized_actions": total_cost[arm],
                    "wrong_skew_initial_commitment": wrong,
                    "recovered_after_wrong_commitment": bool(
                        wrong and arm == "online_multi_belief_jepa"
                    ),
                    "first_post_update_action_diverged_from_blocked": arm
                    == "online_multi_belief_jepa",
                    "final_belief": {},
                    "prediction_written_to_fact_or_belief": False,
                    "private_fields_seen_by_controller": ["environment_mapping_via_oracle_belief"]
                    if arm == "oracle_singleton_jepa"
                    else [],
                    "optimizer_updates": 0,
                }
            )
    exact = [
        {
            "schema": "switchdoor-stage6-exact-challenge-v1",
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "root_id": root.root_id,
            "prior_stratum": root.prior_stratum,
            "exact_reactive_cost": 12,
            "exact_online_cost": 10,
            "paired_difference": 2,
        }
        for root in build_stage6_registry()
    ]
    return rows, exact


def _score_inputs(
    rows: list[dict[str, object]], exact: list[dict[str, object]]
) -> dict[str, object]:
    incidents = {
        "scientific_deviation_count": 0,
        "resolved_infrastructure_incident_count": 1,
        "unresolved_infrastructure_incident_count": 0,
        "infrastructure_missing_key_count": 0,
    }
    sharing = {
        "eligible_identical_prompt_receipts": 384,
        "shared_first_output_receipts": 384,
        "all_eligible_receipts_shared": True,
    }
    with (
        patch.object(scoring, "_validate_trajectory_shape", side_effect=lambda row: dict(row)),
        patch.object(scoring, "_receipt_sharing_audit", return_value=sharing),
        patch(
            "switchdoor_stage6.replay.validate_trajectory_replay",
            side_effect=lambda row, _block: dict(row),
        ),
        patch("switchdoor_stage6.replay.validate_primary_pair", return_value=None),
        patch("switchdoor_stage6.exact_challenge.exact_headroom_rows", return_value=exact),
    ):
        return scoring.score_formal_panel(rows, exact, execution_incident_counts=incidents)


@pytest.fixture(scope="module")
def formal_score() -> dict[str, object]:
    rows, exact = _formal_inputs()
    return _score_inputs(rows, exact)


def _receipts(*, valid: bool = True) -> dict[str, str]:
    keys = SOURCE_RECEIPT_KEYS if valid else INVALID_SOURCE_RECEIPT_KEYS
    return {key: f"{index + 1:064x}" for index, key in enumerate(sorted(keys))}


def test_formal_score_closes_root_first_design(formal_score: dict[str, object]) -> None:
    assert formal_score["result_state"] == "QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION"
    assert formal_score["primary"]["estimate"] == pytest.approx(3.0)  # type: ignore[index]
    assert formal_score["model_free_exact_challenge_headroom"]["estimate"] == 2.0  # type: ignore[index]
    assert formal_score["execution"]["trajectory_rows_expected_observed"] == [  # type: ignore[index]
        1536,
        1536,
    ]
    assert formal_score["mechanism"]["wrong_skew_online_rows"] == 96  # type: ignore[index]
    assert formal_score["mechanism"]["recovered_wrong_skew_online_rows"] == 96  # type: ignore[index]
    assert formal_score["lineage_primary_summary"]["positive_direction_count"] == 3  # type: ignore[index]


def test_pre_update_action_influence_cannot_satisfy_post_update_coupling() -> None:
    rows, exact = _formal_inputs()
    for row in rows:
        if row["arm"] != "online_multi_belief_jepa":
            continue
        levels = row["levels"]
        levels[0]["traces"][0]["conditioned_vs_blind_action_changed"] = True
        levels[1]["traces"][0]["conditioned_vs_blind_action_changed"] = False
    score = _score_inputs(rows, exact)
    assert score["result_state"] == "JEPA_BELIEF_ACTION_COUPLING_FAILED"
    assert (
        score["qualification_checks"][  # type: ignore[index]
            "each_lineage_has_post_update_conditioned_vs_blind_action_influence"
        ]
        is False
    )


def test_stratified_bootstrap_rejects_pseudoreplication() -> None:
    values = {f"root-{index}": 1.0 for index in range(64)}
    bad_strata = {root_id: "uniform" for root_id in values}
    with pytest.raises(ContractError, match="32/32"):
        scoring.stratified_root_bootstrap(values, bad_strata, draws=10_000, seed=1)


def test_result_state_precedence_is_exact() -> None:
    lineages = {lineage.lineage_id: 1.0 for lineage in registered_primary_lineages()}
    exact = {"estimate": 2.0, "ci95": [1.0, 3.0]}
    primary = {"estimate": 1.0, "ci95": [0.5, 1.5]}

    def state(
        *,
        exact_value: dict[str, object] | None = None,
        primary_value: dict[str, object] | None = None,
        update: bool = True,
        coupling: bool = True,
        directions: dict[str, float] | None = None,
    ) -> str:
        return scoring.determine_result_state(
            exact_headroom=exact if exact_value is None else exact_value,
            primary=primary if primary_value is None else primary_value,
            online_update_mechanism_complete=update,
            jepa_action_coupling_complete=coupling,
            lineage_directions=lineages if directions is None else directions,
        )

    assert state(exact_value={"estimate": 0.0, "ci95": [-1.0, 1.0]}) == (
        "INDETERMINATE_NO_CONTINUOUS_HEADROOM"
    )
    assert state(update=False) == "ONLINE_BELIEF_UPDATE_FAILED"
    assert state(coupling=False) == "JEPA_BELIEF_ACTION_COUPLING_FAILED"
    assert state(primary_value={"estimate": 0.0, "ci95": [-1.0, 1.0]}) == (
        "VALID_NO_ONLINE_CORRECTION_GAIN"
    )
    assert state(primary_value={"estimate": 1.0, "ci95": [0.0, 2.0]}) == ("VALID_INCONCLUSIVE")
    unstable = dict(lineages)
    unstable[next(iter(unstable))] = 0.0
    assert state(directions=unstable) == "UNSTABLE_CONTINUOUS_BELIEF_LOOP"
    assert state() == "QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION"


def test_capsule_is_aggregate_only_and_strips_bootstrap_seeds(
    formal_score: dict[str, object],
) -> None:
    capsule = build_capsule(formal_score, source_receipts=_receipts())
    json.dumps(capsule, sort_keys=True)

    def all_keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value) | {key for item in value.values() for key in all_keys(item)}
        if isinstance(value, list):
            return {key for item in value for key in all_keys(item)}
        return set()

    keys = all_keys(capsule)
    for forbidden in (
        "root_id",
        "trajectory_id",
        "levels",
        "traces",
        "raw_output",
        "bootstrap_draws",
        "bootstrap_seed",
        "per_lineage_primary_direction",
    ):
        assert forbidden not in keys
    assert capsule["primary"]["estimate"] == pytest.approx(3.0)  # type: ignore[index]
    assert capsule["lineage_primary_summary"]["positive_direction_count"] == 3  # type: ignore[index]


def test_capsule_rejects_extra_score_or_receipt_fields(
    formal_score: dict[str, object],
) -> None:
    injected = copy.deepcopy(formal_score)
    injected["free_text"] = "do not return me"
    with pytest.raises(ContractError, match="missing or extra"):
        build_capsule(injected, source_receipts=_receipts())
    receipts = _receipts()
    receipts["extra"] = "f" * 64
    with pytest.raises(ContractError, match="missing or extra"):
        build_capsule(formal_score, source_receipts=receipts)


def test_capsule_recomputes_receipt_sharing_and_exact_scope(
    formal_score: dict[str, object],
) -> None:
    unshared = copy.deepcopy(formal_score)
    unshared["online_blocked_receipt_sharing"]["shared_first_output_receipts"] -= 1  # type: ignore[index,operator]
    with pytest.raises(ContractError, match="shared first-receipt"):
        build_capsule(unshared, source_receipts=_receipts())
    promoted_exact = copy.deepcopy(formal_score)
    promoted_exact["model_free_exact_challenge_scope"]["formal_arm"] = True  # type: ignore[index]
    with pytest.raises(ContractError, match="claim boundary"):
        build_capsule(promoted_exact, source_receipts=_receipts())


def test_capsule_writer_rejects_direct_and_nested_mutation(
    formal_score: dict[str, object], tmp_path: Path
) -> None:
    with pytest.raises(ContractError, match="validated builder"):
        write_capsule(tmp_path / "direct.json", {"schema": "fake"})
    capsule = build_capsule(formal_score, source_receipts=_receipts())
    capsule["execution"]["independent_n"] = 65  # type: ignore[index]
    with pytest.raises(ContractError, match="mutated"):
        write_capsule(tmp_path / "mutated.json", capsule)


def test_invalid_capsule_is_minimal() -> None:
    score = scoring.invalid_score(
        "formal_roster_contract_failed",
        execution_incident_counts={
            "scientific_deviation_count": 1,
            "resolved_infrastructure_incident_count": 0,
            "unresolved_infrastructure_incident_count": 0,
            "infrastructure_missing_key_count": 0,
        },
    )
    capsule = build_capsule(score, source_receipts=_receipts(valid=False))
    assert capsule["result_state"] == "INVALID_EXECUTION_CONTRACT"
    assert capsule["formal_metrics"] is None
    assert "primary" not in capsule
    assert set(capsule["source_receipts"]) == INVALID_SOURCE_RECEIPT_KEYS
