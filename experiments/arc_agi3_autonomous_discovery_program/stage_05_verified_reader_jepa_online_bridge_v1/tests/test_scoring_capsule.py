from __future__ import annotations

import copy
import hashlib
from collections import defaultdict
from functools import lru_cache

import pytest
from switchdoor_ab.reader import GroundTruthScriptedReader

from switchdoor_stage5.capsule import SOURCE_RECEIPT_KEYS, build_capsule, write_capsule
from switchdoor_stage5.config import ARMS, load_config, scientific_config_sha256
from switchdoor_stage5.contracts import ContractError, canonical_sha256
from switchdoor_stage5.design import build_formal_schedule
from switchdoor_stage5.experiment import acquire_verified_rule
from switchdoor_stage5.history import build_diagnostic_history, semantic_signature
from switchdoor_stage5.population import evaluation_cell_records, formal_registry
from switchdoor_stage5.scoring import (
    invalid_score,
    score_formal_panel,
    stratified_root_bootstrap,
    stratified_root_ratio_bootstrap,
)

EXECUTION_COUNTS = {
    "scientific_deviation_count": 0,
    "resolved_infrastructure_incident_count": 0,
    "unresolved_infrastructure_incident_count": 0,
    "infrastructure_missing_key_count": 0,
}


def _token_counter(events: tuple) -> int:
    return 120 if any(event.informative for event in events) else 100


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _valid_bridge_census(bindings: dict[str, str]) -> dict:
    return {
        "schema": "switchdoor-stage5-bridge-census-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "status": "BRIDGE_INTERFACE_CENSUS_COMPLETE",
        "interface_census_only": True,
        "included_in_primary": False,
        "promotion_eligible": False,
        "sampling_interval": None,
        "execution": {
            "cells_expected_observed": [6, 6],
            "reader_calls_expected_observed": [6, 6],
            "decision_rows_expected_observed": [24, 24],
            "independent_jepa_replay_rows": 24,
            "scientific_decision_replay_match": True,
            "bitwise_exact_replay_rows": 24,
            "predicted_successor_hash_matches_comparable": [120, 120],
            "max_abs_action_score_delta": 0.0,
            "unique_registered_keys": True,
            "bound_stack_count": 3,
            "all_six_stack_binding_set_sha256": canonical_sha256(dict(sorted(bindings.items()))),
        },
        "reader": {
            "outcome_counts": {"accepted_known": 6},
            "verified_known_cells": 6,
            "unknown_or_failed_cells": 0,
            "verified_mapping_correct_cells": 6,
            "qwen_blocked_shared_receipt_cells": 6,
        },
        "routing": {
            "verified_to_conditioned_cells": 6,
            "unknown_to_paired_blind_cells": 0,
            "blocked_to_paired_blind_cells": 6,
            "route_contract_passed": True,
        },
        "decision": {
            "oracle_exact_identity_cells": 6,
            "five_action_schema_rows": 24,
            "model_output_status_counts": {"ok": 24},
        },
        "raw_artifacts_remain_server_internal": True,
    }


def _source_receipts(bindings: dict[str, str]) -> dict[str, str]:
    receipts = {name: _sha(name) for name in SOURCE_RECEIPT_KEYS}
    receipts["stage4b_checkpoint_binding_set"] = canonical_sha256(dict(sorted(bindings.items())))
    return receipts


@lru_cache(maxsize=1)
def _synthetic_complete_result() -> tuple[list[dict], list[dict]]:
    assignments = formal_registry()
    reader = GroundTruthScriptedReader()
    acquisitions: dict[tuple[str, str, int], dict] = {}
    for assignment in assignments:
        for mapping in ("same_color", "cross_color"):
            history = build_diagnostic_history(assignment.template_id, mapping)
            for seed in range(3):
                record = acquire_verified_rule(
                    root_id=assignment.root_id,
                    mapping=mapping,
                    reader_seed=seed,
                    template_id=assignment.template_id,
                    pre_events=history.pre_events,
                    post_events=history.post_events,
                    pre_semantic_signature=semantic_signature(history.pre_events),
                    post_semantic_signature=semantic_signature(history.post_events),
                    reader=reader,
                    input_token_counts=(100, 120),
                ).to_dict()
                acquisitions[(assignment.root_id, mapping, seed)] = record

    facts: dict[tuple[str, str], dict] = {}
    action_order = tuple(load_config()["jepa"]["action_order"])
    for assignment in assignments:
        records = evaluation_cell_records(assignment)
        for mapping in ("same_color", "cross_color"):
            rows = sorted(
                (row for row in records if row["mapping"] == mapping),
                key=lambda row: row["action_index"],
            )
            distances = [int(row["remaining_distance"]) for row in rows]
            gold = action_order.index(rows[0]["gold_action"])
            blocked = max(range(5), key=lambda index: distances[index])
            facts[(assignment.root_id, mapping)] = {
                "rows": rows,
                "distances": distances,
                "gold": gold,
                "blocked": blocked,
                "oracle_length": 1 + distances[gold],
            }

    decisions: list[dict] = []
    for block in build_formal_schedule(assignments):
        acquisition = acquisitions[(block.root_id, block.mapping, block.reader_seed)]
        fact = facts[(block.root_id, block.mapping)]
        true_rule = "SAME_COLOR" if block.mapping == "same_color" else "CROSS_COLOR"
        for execution_index, arm in enumerate(block.arm_order):
            known = arm != "reader_output_blocked_blind_jepa"
            chosen = fact["gold"] if known else fact["blocked"]
            typed_rule = true_rule if known else "UNKNOWN"
            source = {
                "oracle_rule_from_start_jepa": "oracle",
                "exact_online_event_jepa": "exact_event",
                "qwen_online_verified_jepa": "qwen_verified",
                "reader_output_blocked_blind_jepa": "unknown",
            }[arm]
            route = "oracle_rule_jepa" if known else "rule_blind_jepa"
            scores = [float(index == chosen) for index in range(5)]
            action_predictions = [
                {
                    "action_index": index,
                    "action": action_order[index],
                    "predicted_successor_sha256": _sha(
                        f"{block.stack_id}:{route}:{typed_rule}:{index}"
                    ),
                    "score": scores[index],
                }
                for index in range(5)
            ]
            decision_receipt = {
                "schema": "switchdoor-stage5-jepa-decision-v1",
                "stack_id": block.stack_id,
                "predictor_route": route,
                "rule_input": typed_rule,
                "rule_input_source": source,
                "chosen_action_index": chosen,
                "chosen_action": action_order[chosen],
                "action_predictions": action_predictions,
                "model_output_status": "ok",
                "optimizer_updates": 0,
                "prediction_written_to_fact_or_belief": False,
            }
            decision_identity = {
                "acquisition_id": acquisition["acquisition_id"],
                "stack_id": block.stack_id,
                "arm_id": arm,
            }
            remaining = fact["distances"][chosen]
            decisions.append(
                {
                    "schema": "switchdoor-stage5-decision-row-v1",
                    "protocol_id": load_config()["protocol_id"],
                    "scientific_config_sha256": acquisition["scientific_config_sha256"],
                    "decision_id": f"s5d_{canonical_sha256(decision_identity)[:24]}",
                    "acquisition_id": acquisition["acquisition_id"],
                    "root_id": block.root_id,
                    "mapping": block.mapping,
                    "reader_seed": block.reader_seed,
                    "stack_id": block.stack_id,
                    "template_id": block.template_id,
                    "transform": block.transform,
                    "context_id": block.context_id,
                    "arm_id": arm,
                    "execution_index": execution_index,
                    "typed_rule": typed_rule,
                    "rule_input_source": source,
                    "predictor_route": route,
                    "chosen_action_index": chosen,
                    "gold_action_index": fact["gold"],
                    "oracle_completion_length": fact["oracle_length"],
                    "selected_real_remaining_length": remaining,
                    "post_feedback_penalized_primitive_action_cost": float(1 + remaining),
                    "failure_penalty": 3 * fact["oracle_length"],
                    "model_output_status": "ok",
                    "jepa_decision": decision_receipt,
                    "checkpoint_binding_sha256": _sha(block.stack_id),
                    "current_frame_sha256": fact["rows"][0]["current_frame_id"],
                    "real_successor_frame_sha256": fact["rows"][chosen]["next_frame_id"],
                    "real_transition_replayed": True,
                    "private_fields_seen_by_model": [],
                    "prediction_entered_ledger_or_belief": False,
                    "optimizer_updates": 0,
                }
            )
    return list(acquisitions.values()), decisions


def test_formal_scorer_is_root_first_and_capsule_is_return_channel_safe() -> None:
    acquisitions, decisions = _synthetic_complete_result()
    bindings = {
        stack["stack_id"]: _sha(stack["stack_id"]) for stack in load_config()["jepa"]["stacks"]
    }
    score = score_formal_panel(
        acquisitions,
        decisions,
        copy.deepcopy(decisions),
        formal_registry(),
        checkpoint_binding_sha256=bindings,
        execution_incident_counts=EXECUTION_COUNTS,
        token_counter=_token_counter,
    )
    assert score["result_state"] == "QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE"
    assert score["execution"]["independent_n"] == 64
    assert score["execution"]["model_seeds_count_as_independent_n"] is False
    assert score["primary"]["independent_roots_n"] == 64
    assert score["primary"]["ci95"][0] > 0
    assert score["exact_headroom"]["ci95"][0] > 0
    assert len(score["per_stack_primary_direction"]) == 6
    assert score["reader_diagnostics"]["sampling_interval"] is None
    assert score["reader_diagnostics"]["unique_seed_query_signatures"] == 144
    assert sum(score["reader_diagnostics"]["unanimous_signature_outcome_counts"].values()) == 144
    assert score["reader_recovery_fraction"]["ci95"][0] > 0
    capsule = build_capsule(
        score,
        source_receipt_sha256=_source_receipts(bindings),
        bridge_census=_valid_bridge_census(bindings),
    )
    assert capsule["result_state"] == score["result_state"]
    assert "root_id" not in str(capsule)
    assert "raw_output" not in str(capsule)


def test_capsule_rejects_arbitrary_bridge_payloads() -> None:
    acquisitions, decisions = _synthetic_complete_result()
    bindings = {
        stack["stack_id"]: _sha(stack["stack_id"]) for stack in load_config()["jepa"]["stacks"]
    }
    score = score_formal_panel(
        acquisitions,
        decisions,
        copy.deepcopy(decisions),
        formal_registry(),
        checkpoint_binding_sha256=bindings,
        execution_incident_counts=EXECUTION_COUNTS,
        token_counter=_token_counter,
    )
    changed = _valid_bridge_census(bindings)
    changed["roots"] = ["private-root"]
    with pytest.raises(ContractError, match="fields differ"):
        build_capsule(
            score,
            source_receipt_sha256=_source_receipts(bindings),
            bridge_census=changed,
        )


def test_capsule_rejects_free_string_reason_and_invalid_incident_key() -> None:
    score = invalid_score("runtime_source_binding_contract_failed")
    changed = copy.deepcopy(score)
    changed["invalid_reason"] = "SECRET_SERVER_VALUE"
    with pytest.raises(ContractError, match="unregistered reason code"):
        build_capsule(changed)

    changed = invalid_score(
        "execution_audit_contract_failed",
        execution_incident_counts=EXECUTION_COUNTS,
    )
    changed["incident_counts"]["SECRET_SERVER_KEY"] = 0
    with pytest.raises(ContractError, match="fields differ"):
        build_capsule(changed)

    with pytest.raises(ContractError, match="source receipts fields differ"):
        build_capsule(
            score,
            source_receipt_sha256={"SECRET_SERVER_KEY": _sha("secret")},
        )


def test_capsule_writer_rejects_unvalidated_direct_payload(tmp_path) -> None:
    with pytest.raises(ContractError, match="only validated builder output"):
        write_capsule(tmp_path / "capsule.json", {"note": "SECRET_SERVER_VALUE"})


def test_capsule_closes_all_valid_result_nested_schemas_and_enums(tmp_path) -> None:
    acquisitions, decisions = _synthetic_complete_result()
    bindings = {
        stack["stack_id"]: _sha(stack["stack_id"]) for stack in load_config()["jepa"]["stacks"]
    }
    score = score_formal_panel(
        acquisitions,
        decisions,
        copy.deepcopy(decisions),
        formal_registry(),
        checkpoint_binding_sha256=bindings,
        execution_incident_counts=EXECUTION_COUNTS,
        token_counter=_token_counter,
    )
    receipts = _source_receipts(bindings)
    bridge = _valid_bridge_census(bindings)

    def impossible_pattern_multiplicity(formal: dict, _bridge: dict, _receipts: dict) -> None:
        diagnostics = formal["reader_diagnostics"]
        diagnostics["nonunanimous_repeated_signatures"] = 49
        unanimous = diagnostics["unanimous_signature_outcome_counts"]
        only_outcome = next(iter(unanimous))
        unanimous[only_outcome] -= 49
        diagnostics["nonunanimous_signature_pattern_counts"] = {"accepted_known:4|timeout:4": 49}

    mutations = (
        lambda formal, _bridge, _receipts: formal["primary"].__setitem__("estimate", 10**10000),
        lambda formal, _bridge, _receipts: formal["primary"].__setitem__(
            "bootstrap_seed", formal["primary"]["bootstrap_seed"] + 99
        ),
        lambda formal, _bridge, _receipts: formal["exact_headroom"].__setitem__(
            "bootstrap_seed", formal["exact_headroom"]["bootstrap_seed"] + 99
        ),
        lambda formal, _bridge, _receipts: formal["reader_recovery_fraction"].__setitem__(
            "bootstrap_seed", formal["reader_recovery_fraction"]["bootstrap_seed"] + 99
        ),
        lambda formal, _bridge, _receipts: formal["reader_recovery_fraction"].__setitem__(
            "reason", "SECRET_SERVER_VALUE"
        ),
        lambda formal, _bridge, _receipts: formal["validity_checks"].__setitem__(
            "SECRET_SERVER_KEY", True
        ),
        lambda formal, _bridge, _receipts: formal["reader_diagnostics"].__setitem__(
            "SECRET_SERVER_KEY", "SECRET_SERVER_VALUE"
        ),
        lambda formal, _bridge, _receipts: formal["reader_diagnostics"][
            "unanimous_signature_outcome_counts"
        ].__setitem__("SECRET_SERVER_VALUE", 0),
        lambda formal, _bridge, _receipts: formal["reader_diagnostics"][
            "nonunanimous_signature_pattern_counts"
        ].__setitem__("accepted_known:123456789012345|timeout:1", 1),
        lambda formal, _bridge, _receipts: formal["reader_diagnostics"][
            "signature_call_multiplicity_counts"
        ].__setitem__("123456789012345", 0),
        impossible_pattern_multiplicity,
        lambda formal, _bridge, _receipts: formal["execution"][
            "model_output_status_counts"
        ].__setitem__("SECRET_SERVER_VALUE", 0),
        lambda formal, _bridge, _receipts: formal["execution"]["reader_outcome_counts"].__setitem__(
            "SECRET_SERVER_VALUE", 0
        ),
        lambda formal, _bridge, _receipts: formal["incident_counts"].__setitem__(
            "SECRET_SERVER_KEY", 0
        ),
        lambda _formal, changed_bridge, _receipts: changed_bridge["reader"][
            "outcome_counts"
        ].__setitem__("SECRET_SERVER_VALUE", 0),
        lambda _formal, changed_bridge, _receipts: changed_bridge["decision"][
            "model_output_status_counts"
        ].__setitem__("SECRET_SERVER_VALUE", 0),
        lambda _formal, changed_bridge, _receipts: changed_bridge["execution"].__setitem__(
            "SECRET_SERVER_KEY", "SECRET_SERVER_VALUE"
        ),
        lambda _formal, _bridge, changed_receipts: changed_receipts.__setitem__(
            "SECRET_SERVER_KEY", _sha("secret")
        ),
    )
    for mutate in mutations:
        changed_score = copy.deepcopy(score)
        changed_bridge = copy.deepcopy(bridge)
        changed_receipts = copy.deepcopy(receipts)
        mutate(changed_score, changed_bridge, changed_receipts)
        with pytest.raises(ContractError):
            build_capsule(
                changed_score,
                source_receipt_sha256=changed_receipts,
                bridge_census=changed_bridge,
            )

    capsule = build_capsule(
        score,
        source_receipt_sha256=receipts,
        bridge_census=bridge,
    )
    write_capsule(tmp_path / "capsule.json", capsule)
    capsule["reader_diagnostics"]["scope"] = "SECRET_SERVER_VALUE"
    with pytest.raises(ContractError, match="mutated after construction"):
        write_capsule(tmp_path / "mutated.json", capsule)


def test_scorer_fails_closed_on_missing_row_and_fake_successor() -> None:
    acquisitions, decisions = _synthetic_complete_result()
    bindings = {
        stack["stack_id"]: _sha(stack["stack_id"]) for stack in load_config()["jepa"]["stacks"]
    }
    with pytest.raises(ContractError, match="denominator"):
        score_formal_panel(
            acquisitions,
            decisions[:-1],
            copy.deepcopy(decisions),
            formal_registry(),
            checkpoint_binding_sha256=bindings,
            execution_incident_counts=EXECUTION_COUNTS,
            token_counter=_token_counter,
        )
    changed = copy.deepcopy(decisions)
    changed[0]["real_successor_frame_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="successor identity"):
        score_formal_panel(
            acquisitions,
            changed,
            copy.deepcopy(decisions),
            formal_registry(),
            checkpoint_binding_sha256=bindings,
            execution_incident_counts=EXECUTION_COUNTS,
            token_counter=_token_counter,
        )


@pytest.mark.parametrize("mutation", ["non_array", "invalid_action"])
def test_scorer_normalizes_malformed_event_ledgers_to_contract_error(mutation: str) -> None:
    acquisitions, decisions = _synthetic_complete_result()
    changed = copy.deepcopy(acquisitions)
    if mutation == "non_array":
        changed[0]["post_events"] = None
    else:
        changed[0]["post_events"][0]["action"] = "PRIVATE_TELEPORT"
    bindings = {
        stack["stack_id"]: _sha(stack["stack_id"]) for stack in load_config()["jepa"]["stacks"]
    }
    with pytest.raises(ContractError):
        score_formal_panel(
            changed,
            decisions,
            copy.deepcopy(decisions),
            formal_registry(),
            checkpoint_binding_sha256=bindings,
            execution_incident_counts=EXECUTION_COUNTS,
            token_counter=_token_counter,
        )


def test_scorer_recomputes_actual_adapter_token_count() -> None:
    acquisitions, decisions = _synthetic_complete_result()
    bindings = {
        stack["stack_id"]: _sha(stack["stack_id"]) for stack in load_config()["jepa"]["stacks"]
    }
    with pytest.raises(ContractError, match="actual adapter tokenizers"):
        score_formal_panel(
            acquisitions,
            decisions,
            copy.deepcopy(decisions),
            formal_registry(),
            checkpoint_binding_sha256=bindings,
            execution_incident_counts=EXECUTION_COUNTS,
            token_counter=lambda _events: 99,
        )


def test_scorer_reports_finite_float_drift_without_changing_scientific_decision() -> None:
    acquisitions, decisions = _synthetic_complete_result()
    changed = copy.deepcopy(decisions)
    first = changed[0]
    block = (first["root_id"], first["mapping"], first["stack_id"])
    for row in changed:
        if (row["root_id"], row["mapping"], row["stack_id"]) == block and row[
            "arm_id"
        ] != "reader_output_blocked_blind_jepa":
            for prediction in row["jepa_decision"]["action_predictions"]:
                prediction["score"] += 0.125
    bindings = {
        stack["stack_id"]: _sha(stack["stack_id"]) for stack in load_config()["jepa"]["stacks"]
    }
    score = score_formal_panel(
        acquisitions,
        changed,
        copy.deepcopy(decisions),
        formal_registry(),
        checkpoint_binding_sha256=bindings,
        execution_incident_counts=EXECUTION_COUNTS,
        token_counter=_token_counter,
    )
    assert score["execution"]["scientific_decision_replay_match"] is True
    assert score["execution"]["bitwise_exact_replay_rows"] < 3072
    assert score["execution"]["max_abs_action_score_delta"] == pytest.approx(0.125)


def test_scorer_rejects_self_consistent_action_that_differs_from_model_replay() -> None:
    acquisitions, decisions = _synthetic_complete_result()
    changed = copy.deepcopy(decisions)
    first = changed[0]
    block = (first["root_id"], first["mapping"], first["stack_id"])
    block_rows = [
        row for row in changed if (row["root_id"], row["mapping"], row["stack_id"]) == block
    ]
    blind = next(row for row in block_rows if row["arm_id"] == "reader_output_blocked_blind_jepa")
    chosen = blind["chosen_action_index"]
    chosen_action = blind["jepa_decision"]["chosen_action"]
    for row in block_rows:
        if row["arm_id"] == "reader_output_blocked_blind_jepa":
            continue
        row["chosen_action_index"] = chosen
        row["selected_real_remaining_length"] = blind["selected_real_remaining_length"]
        row["post_feedback_penalized_primitive_action_cost"] = blind[
            "post_feedback_penalized_primitive_action_cost"
        ]
        row["real_successor_frame_sha256"] = blind["real_successor_frame_sha256"]
        receipt = row["jepa_decision"]
        receipt["chosen_action_index"] = chosen
        receipt["chosen_action"] = chosen_action
        for prediction in receipt["action_predictions"]:
            prediction["score"] = float(prediction["action_index"] == chosen)
    bindings = {
        stack["stack_id"]: _sha(stack["stack_id"]) for stack in load_config()["jepa"]["stacks"]
    }
    with pytest.raises(ContractError, match="frozen-model replay"):
        score_formal_panel(
            acquisitions,
            changed,
            copy.deepcopy(decisions),
            formal_registry(),
            checkpoint_binding_sha256=bindings,
            execution_incident_counts=EXECUTION_COUNTS,
            token_counter=_token_counter,
        )


def test_stratified_bootstrap_does_not_treat_repeats_as_n() -> None:
    values = {f"r{index:02d}": float(index % 4) for index in range(64)}
    strata = {f"r{index:02d}": f"t{index // 4:02d}" for index in range(64)}
    result = stratified_root_bootstrap(values, strata, draws=1000, seed=7)
    assert result["independent_roots_n"] == 64
    assert result["history_template_strata"] == 16
    assert result["estimate"] == 1.5

    ratio = stratified_root_ratio_bootstrap(
        values,
        {root: value + 1.0 for root, value in values.items()},
        strata,
        draws=1000,
        seed=8,
    )
    assert ratio["independent_roots_n"] == 64
    assert ratio["estimate"] == pytest.approx(0.6)
    assert ratio["ci95"] is not None

    not_defined = stratified_root_ratio_bootstrap(
        values,
        {root: 0.0 for root in values},
        strata,
        draws=1000,
        seed=8,
    )
    assert not_defined["estimate"] is None
    assert not_defined["ci95"] is None


def test_every_arm_has_exactly_twelve_repeats_inside_each_root() -> None:
    _acquisitions, decisions = _synthetic_complete_result()
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in decisions:
        counts[(row["root_id"], row["arm_id"])] += 1
    assert set(counts.values()) == {12}
    assert len(counts) == 64 * len(ARMS)
