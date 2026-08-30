from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from switchdoor_stage7.capsule import (
    CONFIRMATION_SOURCE_RECEIPT_KEYS,
    build_confirmation_capsule,
)
from switchdoor_stage7.config import load_config, scientific_config_sha256
from switchdoor_stage7.contracts import ContractError, canonical_sha256
from switchdoor_stage7.design import confirmation_schedule_manifest, expected_confirmation_keys
from switchdoor_stage7.population import population_manifest
from switchdoor_stage7.scoring import (
    EXECUTION_AUDIT_FIELDS,
    INCIDENT_COUNT_KEYS,
    score_confirmation,
)
from switchdoor_stage7.selection import create_selection_lock


def _digest(label: str) -> str:
    return canonical_sha256({"label": label})


def _incidents() -> dict[str, int]:
    return {key: 0 for key in INCIDENT_COUNT_KEYS}


def _confirmation_rows(lock: dict[str, Any]) -> list[dict[str, Any]]:
    config = load_config()
    rows: list[dict[str, Any]] = []
    for root_id, mapping, lineage_id, arm_id in sorted(expected_confirmation_keys(lock)):
        if arm_id == "baseline_true_rule":
            completed, l2_cap, l3_cap, cost = 1, True, False, 30
            recipe, rule = "p0__v2__stateless", "true"
        elif arm_id == "selected_true_rule":
            completed, l2_cap, l3_cap, cost = 2, False, False, 10
            recipe, rule = lock["selected_arm_id"], "true"
        else:
            completed, l2_cap, l3_cap, cost = 0, True, True, 25
            recipe, rule = lock["selected_arm_id"], "wrong"
        rows.append(
            {
                "schema": "switchdoor-stage7-confirmation-episode-v1",
                "protocol_id": config["protocol_id"],
                "scientific_config_sha256": scientific_config_sha256(),
                "selection_lock_sha256": lock["selection_lock_sha256"],
                "root_id": root_id,
                "mapping": mapping,
                "lineage_id": lineage_id,
                "arm_id": arm_id,
                "recipe_arm_id": recipe,
                "rule_condition": rule,
                "completed_levels": completed,
                "full_episode_completed": completed == 2,
                "l2_action_cap_hit": l2_cap,
                "l3_action_cap_hit": l3_cap,
                "penalized_action_cost": cost,
                "invalid_model_outputs": 0,
                "fallback_actions": 0,
                "guard_interventions": 0,
                "nonprogress_actions": 0,
                "self_loops": 0,
                "short_cycles": 0,
            }
        )
    return rows


@pytest.fixture(scope="module")
def confirmation_bundle(
    vcost_selection_lock: dict[str, Any], scientific_freeze: dict[str, Any]
) -> dict[str, Any]:
    rows = _confirmation_rows(vcost_selection_lock)
    schedule_sha = confirmation_schedule_manifest(vcost_selection_lock)["schedule_sha256"]
    identity_fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "scientific_freeze_sha256",
        "selection_lock_sha256",
        "confirmation_schedule_sha256",
        "confirmation_rows_sha256",
        "confirmation_rows_expected_observed",
        "replayed_rows_expected_observed",
    }
    audit = {key: True for key in EXECUTION_AUDIT_FIELDS - identity_fields}
    audit.update(
        {
            "schema": "switchdoor-stage7-execution-audit-v1",
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "scientific_freeze_sha256": scientific_freeze["scientific_freeze_sha256"],
            "selection_lock_sha256": vcost_selection_lock["selection_lock_sha256"],
            "confirmation_schedule_sha256": schedule_sha,
            "confirmation_rows_sha256": canonical_sha256(rows),
            "confirmation_rows_expected_observed": [1_152, 1_152],
            "replayed_rows_expected_observed": [1_152, 1_152],
        }
    )
    files = scientific_freeze["runtime_binding"]["scientific_file_receipts"]
    source = {
        "schema": "switchdoor-stage7-confirmation-execution-source-receipt-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": "confirmation",
        "source_bindings": {
            "scientific_freeze": scientific_freeze["scientific_freeze_sha256"],
            "schedule": schedule_sha,
            "scored_rows": canonical_sha256(rows),
            "raw_episode_traces": _digest("confirmation-raw-traces"),
            "derived_replay_receipts": _digest("confirmation-replay-receipts"),
            "checkpoint_stack_manifest": _digest("confirmation-checkpoint-manifest"),
            "population_manifest": canonical_sha256(
                population_manifest("confirmation", selection_lock=vcost_selection_lock)
            ),
            "stage4b_qualified_capsule": files["stage4b_qualified_capsule"],
            "stage6_formal_score": files["stage6_formal_score"],
        },
        "training_receipt_sha256_set": sorted(
            _digest(f"confirmation-training-{index}") for index in range(6)
        ),
        "episode_rows_expected_observed": [1_152, 1_152],
        "raw_server_data_included": False,
        "selection_lock_sha256": vcost_selection_lock["selection_lock_sha256"],
    }
    source["source_receipt_sha256"] = canonical_sha256(source)
    return {
        "rows": rows,
        "selection_lock": vcost_selection_lock,
        "scientific_freeze": scientific_freeze,
        "schedule_sha256": schedule_sha,
        "execution_audit": audit,
        "execution_source_receipt": source,
    }


def _score(bundle: dict[str, Any]) -> dict[str, Any]:
    return score_confirmation(
        bundle["rows"],
        selection_lock=bundle["selection_lock"],
        scientific_freeze=bundle["scientific_freeze"],
        confirmation_schedule_sha256=bundle["schedule_sha256"],
        execution_audit=bundle["execution_audit"],
        execution_source_receipt=bundle["execution_source_receipt"],
        execution_incident_counts=_incidents(),
    )


@pytest.fixture(scope="module")
def formal_score(confirmation_bundle: dict[str, Any]) -> dict[str, Any]:
    return _score(confirmation_bundle)


def test_selection_requires_matching_freeze_audit_and_source_receipt(
    development_selection_inputs: dict[str, Any],
) -> None:
    inputs = development_selection_inputs
    lock = create_selection_lock(
        inputs["rows"],
        scientific_freeze=inputs["scientific_freeze"],
        development_execution_audit=inputs["development_execution_audit"],
        development_execution_source_receipt=inputs["development_execution_source_receipt"],
    )
    assert (
        lock["scientific_freeze_sha256"] == inputs["scientific_freeze"]["scientific_freeze_sha256"]
    )
    assert lock["development_execution_audit_sha256"] == canonical_sha256(
        inputs["development_execution_audit"]
    )

    bad_audit = copy.deepcopy(inputs["development_execution_audit"])
    bad_audit["first_result_semantics_replayed"] = False
    with pytest.raises(ContractError):
        create_selection_lock(
            inputs["rows"],
            scientific_freeze=inputs["scientific_freeze"],
            development_execution_audit=bad_audit,
            development_execution_source_receipt=inputs["development_execution_source_receipt"],
        )

    bad_source = copy.deepcopy(inputs["development_execution_source_receipt"])
    bad_source["source_bindings"]["scored_rows"] = _digest("different-rows")
    payload = dict(bad_source)
    payload.pop("source_receipt_sha256")
    bad_source["source_receipt_sha256"] = canonical_sha256(payload)
    with pytest.raises(ContractError):
        create_selection_lock(
            inputs["rows"],
            scientific_freeze=inputs["scientific_freeze"],
            development_execution_audit=inputs["development_execution_audit"],
            development_execution_source_receipt=bad_source,
        )


def test_scoring_recomputes_registered_result_and_rejects_source_tampering(
    confirmation_bundle: dict[str, Any],
    formal_score: dict[str, Any],
) -> None:
    score = formal_score
    assert score["result_state"] == "QUALIFIED_CONTINUOUS_JEPA_CONTROLLER"
    assert score["primary_baseline_true_minus_selected_true"]["estimate"] == 20
    assert score["mechanism_selected_wrong_minus_selected_true"]["estimate"] == 15
    assert score["l2_cap_reduction_baseline_true_minus_selected_true"]["estimate"] == 1

    with pytest.raises(ContractError, match="explicit execution incident counts"):
        score_confirmation(
            confirmation_bundle["rows"],
            selection_lock=confirmation_bundle["selection_lock"],
            scientific_freeze=confirmation_bundle["scientific_freeze"],
            confirmation_schedule_sha256=confirmation_bundle["schedule_sha256"],
            execution_audit=confirmation_bundle["execution_audit"],
            execution_source_receipt=confirmation_bundle["execution_source_receipt"],
        )

    tampered = copy.deepcopy(confirmation_bundle["execution_source_receipt"])
    tampered["source_bindings"]["scored_rows"] = _digest("tampered-score-rows")
    payload = dict(tampered)
    payload.pop("source_receipt_sha256")
    tampered["source_receipt_sha256"] = canonical_sha256(payload)
    with pytest.raises(ContractError, match="does not bind the locked sources"):
        score_confirmation(
            confirmation_bundle["rows"],
            selection_lock=confirmation_bundle["selection_lock"],
            scientific_freeze=confirmation_bundle["scientific_freeze"],
            confirmation_schedule_sha256=confirmation_bundle["schedule_sha256"],
            execution_audit=confirmation_bundle["execution_audit"],
            execution_source_receipt=tampered,
            execution_incident_counts=_incidents(),
        )


def test_valid_capsule_is_bounded_and_binds_execution_source(
    confirmation_bundle: dict[str, Any],
    formal_score: dict[str, Any],
) -> None:
    score = formal_score
    source = confirmation_bundle["execution_source_receipt"]
    bindings = source["source_bindings"]
    receipts = {key: _digest(f"unused-{key}") for key in CONFIRMATION_SOURCE_RECEIPT_KEYS}
    receipts.update(
        {
            "scientific_freeze": score["scientific_freeze_sha256"],
            "stage4b_qualified": bindings["stage4b_qualified_capsule"],
            "stage6_score": bindings["stage6_formal_score"],
            "selection_lock": score["selection_lock_sha256"],
            "fresh_root_manifest": bindings["population_manifest"],
            "selected_training_receipts": canonical_sha256(source["training_receipt_sha256_set"]),
            "confirmation_schedule": score["confirmation_schedule_sha256"],
            "execution_receipt": score["execution_source_receipt_sha256"],
            "confirmation_rows": score["confirmation_rows_sha256"],
            "execution_audit": score["execution_audit_sha256"],
            "confirmation_score": canonical_sha256(score),
        }
    )
    capsule = build_confirmation_capsule(
        score,
        source_receipts=receipts,
        execution_source_receipt=source,
    )
    encoded = json.dumps(capsule, sort_keys=True)
    assert len(encoded.encode()) < 65_536
    assert "root_id" not in encoded
    assert "per_lineage_primary_direction" not in encoded

    bad_receipts = dict(receipts)
    bad_receipts["execution_receipt"] = _digest("wrong-execution-receipt")
    with pytest.raises(ContractError):
        build_confirmation_capsule(
            score,
            source_receipts=bad_receipts,
            execution_source_receipt=source,
        )
    with pytest.raises(ContractError, match="requires the bounded execution source"):
        build_confirmation_capsule(score, source_receipts=receipts)
