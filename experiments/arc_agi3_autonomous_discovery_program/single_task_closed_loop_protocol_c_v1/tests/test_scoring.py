from __future__ import annotations

import copy
from typing import Any

import pytest

import switchdoor_c.scoring as scoring_module
from switchdoor_c.config import load_config
from switchdoor_c.scoring import (
    ACQUISITION_SCHEMA,
    TRAJECTORY_SCHEMA,
    ProtocolCScoringError,
    score_protocol_c,
)
from switchdoor_c.topology import build_run_schedule

C_BINDING_ID = "c" * 64
READER_ADAPTER_BY_SEED = {
    "0": "a" * 64,
    "1": "b" * 64,
    "2": "d" * 64,
}
PREDICTOR_BY_SEED = {
    "0": "1" * 64,
    "1": "2" * 64,
    "2": "3" * 64,
}
PREDICTOR_PATH_BY_SEED = {seed: f"/frozen/predictor_seed_{seed}.pt" for seed in ("0", "1", "2")}


@pytest.fixture(autouse=True)
def _isolate_statistical_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise aggregation after a controlled raw-validation boundary.

    The production scorer still performs strict JSON reconstruction, deterministic
    replay, and replay-derived row comparison.  Those expensive integration
    boundaries are covered by the real single-block tests in ``test_experiment``;
    this module isolates fixed-denominator and root-first statistical behavior.
    """

    monkeypatch.setattr(scoring_module, "acquisition_from_json", lambda value: value)
    monkeypatch.setattr(scoring_module, "trajectory_from_json", lambda value: value)
    monkeypatch.setattr(
        scoring_module,
        "validate_acquisition_receipt",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        scoring_module,
        "validate_trajectory_result",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(scoring_module, "acquisition_record", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(scoring_module, "trajectory_record", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(scoring_module, "materialize_protocol_c_root", lambda root_id: root_id)
    monkeypatch.setattr(
        scoring_module,
        "_load_frozen_predictors",
        lambda _paths, _hashes: {0: object(), 1: object(), 2: object()},
    )


def _score(
    receipts: list[dict[str, object]],
    rows: list[dict[str, object]],
) -> dict[str, Any]:
    return score_protocol_c(
        receipts,
        rows,
        expected_c_binding_id=C_BINDING_ID,
        expected_reader_adapter_by_seed=READER_ADAPTER_BY_SEED,
        expected_predictor_by_seed=PREDICTOR_BY_SEED,
        expected_predictor_path_by_seed=PREDICTOR_PATH_BY_SEED,
    )


def _level(
    level_id: str,
    *,
    arm: str,
    belief: str,
    actions: int,
    completed: bool = True,
    outcome: str = "WIN",
) -> dict[str, object]:
    oracle = 2
    cap = 3 * oracle
    cost = actions / oracle if completed else cap / oracle
    predictor_requests = 1 if arm == "full_carry" and belief != "unknown" else 0
    return {
        "level_id": level_id,
        "belief_at_entry": belief,
        "reader_call_count": 0,
        "completed": completed,
        "outcome": outcome,
        "actions": actions,
        "action_cap": cap,
        "oracle_actions": oracle,
        "penalized_normalized_cost": cost,
        "first_effective_switch_alignment": completed,
        "predictor_request_count": predictor_requests,
        "predictor_effect_encountered_count": predictor_requests,
        "predictor_effect_exact_count": predictor_requests,
        "predictor_no_plan_fallback_count": 0,
        "unknown_fallback_count": int(arm == "level_reset" or belief == "unknown"),
        "invalid_predictor_output_count": 0,
        "no_action_count": int(outcome == "NO_ACTION"),
    }


def _complete_artifacts() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    receipts: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    for block in build_run_schedule():
        mapping = block.mapping.value
        seed = str(block.model_seed)
        acquisition_id = f"test_{block.block_id}"
        acquisition_sha256 = f"{block.block_index:064x}"
        receipt = {
            "schema": ACQUISITION_SCHEMA,
            "block_id": block.block_id,
            "block_index": block.block_index,
            "candidate_position": block.candidate_position,
            "root_id": block.root_id,
            "mapping": mapping,
            "model_seed": block.model_seed,
            "arm_order": list(block.arm_order),
            "protocol_id": load_config()["protocol_id"],
            "c_binding_id": C_BINDING_ID,
            "acquisition_id": acquisition_id,
            "acquisition_sha256": acquisition_sha256,
            "reader_adapter_tree_sha256": READER_ADAPTER_BY_SEED[seed],
            "raw_acquisition": {"test_boundary": acquisition_id},
            "infrastructure_status": "COMPLETE",
            "contract_valid": True,
            "reader_outcome": "accepted",
            "verified_belief": mapping,
            "l1_completed": True,
        }
        receipts.append(receipt)
        for order_index, arm in enumerate(block.arm_order, start=1):
            belief = mapping if arm == "full_carry" else "unknown"
            actions = 2 if arm == "full_carry" else 4
            levels = [
                _level("L2", arm=arm, belief=belief, actions=actions),
                _level("L3", arm=arm, belief=belief, actions=actions),
            ]
            rows.append(
                {
                    "schema": TRAJECTORY_SCHEMA,
                    "block_id": block.block_id,
                    "block_index": block.block_index,
                    "candidate_position": block.candidate_position,
                    "root_id": block.root_id,
                    "mapping": mapping,
                    "model_seed": block.model_seed,
                    "arm": arm,
                    "arm_order_index": order_index,
                    "protocol_id": load_config()["protocol_id"],
                    "c_binding_id": C_BINDING_ID,
                    "acquisition_id": acquisition_id,
                    "acquisition_sha256": acquisition_sha256,
                    "predictor_checkpoint_sha256": PREDICTOR_BY_SEED[seed],
                    "raw_trajectory": {
                        "test_boundary": f"{block.block_id}:{arm}",
                    },
                    "infrastructure_status": "COMPLETE",
                    "contract_valid": True,
                    "completed_all_levels": True,
                    "primary_cost_l2_l3": sum(
                        float(level["penalized_normalized_cost"]) for level in levels
                    )
                    / 2,
                    "levels": levels,
                }
            )
    return receipts, rows


def test_score_closes_all_denominators_and_bootstraps_roots_only() -> None:
    receipts, rows = _complete_artifacts()
    report = _score(receipts, rows)

    assert report["status"] == "PROTOCOL_C_SCORED"
    assert report["c_binding_id"] == C_BINDING_ID
    assert report["fixed_denominator"] == {
        "canonical_roots": 64,
        "acquisition_receipts": 384,
        "trajectory_rows": 768,
        "l2_l3_level_rows": 1536,
        "mapping_twins_per_root": 2,
        "paired_model_seeds_per_root": 3,
        "arms_per_acquisition": 2,
        "closed": True,
    }
    assert report["contrast"] == "level_reset_minus_full_carry"
    assert report["primary"]["independent_roots_n"] == 64
    assert report["primary"]["mean_paired_difference"] == pytest.approx(1.0)
    assert report["primary"]["ci95"] == pytest.approx([1.0, 1.0])
    assert report["primary"]["bootstrap_draws"] == 10_000
    assert report["decision"]["primary_support_rule_satisfied"] is True
    assert report["decision"]["performance_is_not_a_validity_or_run_stopping_gate"] is True
    assert all(
        result["independent_roots_n"] == 64
        for result in report["primary_by_model_seed_diagnostic_only"].values()
    )
    assert report["arms"]["full_carry"]["primary_cost"]["registered_cells"] == 384
    assert report["reader_acquisition"]["registered_receipts"] == 384
    assert report["reader_acquisition"]["outcome_counts"]["accepted"] == 384


@pytest.mark.parametrize("failure", ["missing_receipt", "missing_both_arms", "duplicate_row"])
def test_fixed_denominator_rejects_missing_or_duplicate_cells(failure: str) -> None:
    receipts, rows = _complete_artifacts()
    if failure == "missing_receipt":
        receipts.pop()
    elif failure == "missing_both_arms":
        block_id = receipts[-1]["block_id"]
        rows = [row for row in rows if row["block_id"] != block_id]
    else:
        rows.append(copy.deepcopy(rows[-1]))

    with pytest.raises(ProtocolCScoringError, match="denominator"):
        _score(receipts, rows)


def test_registered_reader_timeout_and_no_action_remain_in_denominator() -> None:
    receipts, rows = _complete_artifacts()
    receipt = receipts[0]
    receipt["reader_outcome"] = "timeout"
    receipt["verified_belief"] = "unknown"
    for row in rows:
        if row["block_id"] != receipt["block_id"]:
            continue
        for level in row["levels"]:  # type: ignore[union-attr]
            level.update(  # type: ignore[union-attr]
                _level(
                    str(level["level_id"]),  # type: ignore[index]
                    arm=str(row["arm"]),
                    belief="unknown",
                    actions=0,
                    completed=False,
                    outcome="NO_ACTION",
                )
            )
        row["completed_all_levels"] = False
        row["primary_cost_l2_l3"] = 3.0

    report = _score(receipts, rows)
    assert report["fixed_denominator"]["closed"] is True
    assert report["reader_acquisition"]["outcome_counts"]["timeout"] == 1
    for arm in ("full_carry", "level_reset"):
        assert (
            report["arms"][arm]["raw_technical_event_counts_descriptive_only"]["no_action_count"]
            == 2
        )
        assert report["arms"][arm]["episode_failure"]["root_mean"] > 0
        assert report["arms"][arm]["episode_failure"]["independent_roots_n"] == 64


@pytest.mark.parametrize("artifact", ["receipt", "trajectory"])
def test_infrastructure_or_contract_failure_is_not_a_placeholder_result(artifact: str) -> None:
    receipts, rows = _complete_artifacts()
    if artifact == "receipt":
        receipts[0]["infrastructure_status"] = "INCOMPLETE"
        match = "must be resumed"
    else:
        rows[0]["contract_valid"] = False
        match = "scientific contract"
    with pytest.raises(ProtocolCScoringError, match=match):
        _score(receipts, rows)


def test_level_cost_and_all_1536_rows_are_recomputed_not_trusted() -> None:
    receipts, rows = _complete_artifacts()
    rows[0]["levels"][0]["penalized_normalized_cost"] = 0.0  # type: ignore[index]
    with pytest.raises(ProtocolCScoringError, match="penalized_normalized_cost"):
        _score(receipts, rows)

    receipts, rows = _complete_artifacts()
    rows[0]["levels"].pop()  # type: ignore[union-attr]
    with pytest.raises(ProtocolCScoringError, match="exactly L2 and L3"):
        _score(receipts, rows)


def test_arm_randomization_and_unknown_routing_are_fail_closed() -> None:
    receipts, rows = _complete_artifacts()
    rows[0]["arm_order_index"] = 2 if rows[0]["arm_order_index"] == 1 else 1
    with pytest.raises(ProtocolCScoringError, match="arm order"):
        _score(receipts, rows)

    receipts, rows = _complete_artifacts()
    reset = next(row for row in rows if row["arm"] == "level_reset")
    reset["levels"][0]["predictor_request_count"] = 1  # type: ignore[index]
    with pytest.raises(ProtocolCScoringError, match="while UNKNOWN"):
        _score(receipts, rows)

    receipts, rows = _complete_artifacts()
    full = next(row for row in rows if row["arm"] == "full_carry")
    for level in full["levels"]:  # type: ignore[union-attr]
        level["predictor_request_count"] = 0  # type: ignore[index]
        level["predictor_effect_encountered_count"] = 0  # type: ignore[index]
        level["predictor_effect_exact_count"] = 0  # type: ignore[index]
    with pytest.raises(ProtocolCScoringError, match="bypassed the predictor"):
        _score(receipts, rows)


@pytest.mark.parametrize("artifact", ["binding", "reader", "predictor", "acquisition"])
def test_frozen_provenance_and_shared_acquisition_are_fail_closed(artifact: str) -> None:
    receipts, rows = _complete_artifacts()
    if artifact == "binding":
        receipts[0]["c_binding_id"] = "e" * 64
        match = "frozen C binding"
    elif artifact == "reader":
        receipts[0]["reader_adapter_tree_sha256"] = "e" * 64
        match = "wrong frozen Reader adapter"
    elif artifact == "predictor":
        rows[0]["predictor_checkpoint_sha256"] = "e" * 64
        match = "wrong frozen conditioned predictor"
    else:
        rows[0]["acquisition_sha256"] = "e" * 64
        match = "exact shared L1 acquisition"

    with pytest.raises(ProtocolCScoringError, match=match):
        _score(receipts, rows)


def test_within_root_averaging_precedes_contrast_and_technical_call_counts() -> None:
    receipts, rows = _complete_artifacts()
    first_root = build_run_schedule()[0].root_id
    first_root_full = [
        row for row in rows if row["root_id"] == first_root and row["arm"] == "full_carry"
    ]
    assert len(first_root_full) == 6
    # One of six repeated cells changes from cost 1 to cost 3.  The root's
    # contrast therefore changes from 1 to 2/3; it does not become an
    # additional independent observation.
    changed = first_root_full[0]
    for level in changed["levels"]:  # type: ignore[union-attr]
        level["completed"] = False  # type: ignore[index]
        level["outcome"] = "NO_ACTION"  # type: ignore[index]
        level["actions"] = 0  # type: ignore[index]
        level["penalized_normalized_cost"] = 3.0  # type: ignore[index]
        level["no_action_count"] = 1  # type: ignore[index]
        level["predictor_request_count"] = 100  # type: ignore[index]
        level["predictor_effect_encountered_count"] = 100  # type: ignore[index]
        level["predictor_effect_exact_count"] = 100  # type: ignore[index]
    changed["completed_all_levels"] = False
    changed["primary_cost_l2_l3"] = 3.0

    report = _score(receipts, rows)
    expected = (63 * 1.0 + (2.0 - ((5 * 1.0 + 3.0) / 6))) / 64
    assert report["primary"]["mean_paired_difference"] == pytest.approx(expected)
    assert report["primary"]["independent_roots_n"] == 64
    assert (
        report["arms"]["full_carry"]["raw_technical_event_counts_descriptive_only"][
            "predictor_request_count"
        ]
        > 384 * 2
    )
