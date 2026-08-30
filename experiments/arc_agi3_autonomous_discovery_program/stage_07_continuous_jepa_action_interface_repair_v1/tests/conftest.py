from __future__ import annotations

import hashlib
from typing import Any

import pytest
from switchdoor_stage4.config import load_config as load_stage4_config

from switchdoor_stage7.config import load_config, scientific_config_sha256
from switchdoor_stage7.contracts import canonical_sha256
from switchdoor_stage7.design import (
    audit_design,
    development_schedule_manifest,
    expected_development_keys,
    training_job_manifest,
)
from switchdoor_stage7.population import (
    audit_population,
    historical_exclusion_union,
    population_manifest,
)
from switchdoor_stage7.replay import DEVELOPMENT_EXECUTION_AUDIT_FIELDS
from switchdoor_stage7.selection import create_selection_lock
from switchdoor_stage7.training import PREDICTOR_INPUT_FIELDS, READOUT_INPUT_FIELDS


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def development_rows(*, winning_arm: str) -> list[dict[str, Any]]:
    config = load_config()
    rows: list[dict[str, Any]] = []
    for root_id, mapping, lineage_id, arm_id in sorted(expected_development_keys()):
        winner = arm_id == winning_arm
        rows.append(
            {
                "schema": "switchdoor-stage7-development-episode-v1",
                "protocol_id": config["protocol_id"],
                "scientific_config_sha256": scientific_config_sha256(),
                "root_id": root_id,
                "mapping": mapping,
                "lineage_id": lineage_id,
                "arm_id": arm_id,
                "completed_levels": 2 if winner else 0,
                "full_episode_completed": winner,
                "l2_action_cap_hit": not winner,
                "l3_action_cap_hit": not winner,
                "penalized_action_cost": 2 if winner else 100,
                "invalid_model_outputs": 0,
                "fallback_actions": 0,
                "guard_interventions": 0,
                "nonprogress_actions": 0,
                "self_loops": 0,
                "short_cycles": 0,
            }
        )
    return rows


@pytest.fixture(scope="session")
def scientific_freeze() -> dict[str, Any]:
    config = load_config()
    lineages = config["population"]["development"]["lineages"]
    file_receipt_keys = (
        "stage4b_qualified_capsule",
        "stage6_result_capsule",
        "stage4b_scientific_freeze",
        "stage4b_selection_lock",
        "stage4b_vjepa_identity_receipt",
        "stage6_formal_score",
        "stage6_scientific_freeze",
        "stage6_root_manifest",
        "stage6_formal_schedule",
        "stage6_execution_receipt",
        "stage6_trajectory_rows_receipt",
        "environment_canonical_registry",
        "environment_exact_solver_receipt",
        "environment_historical_exclusion_union",
    )
    files = {key: _digest(f"file-{key}") for key in file_receipt_keys}
    bases: dict[str, Any] = {}
    for lineage in lineages:
        bases[lineage] = {
            component: {
                "checkpoint_sha256": _digest(f"{lineage}-{component}-checkpoint"),
                "model_state_sha256": _digest(f"{lineage}-{component}-state"),
                "training_receipt_sha256": _digest(f"{lineage}-{component}-receipt"),
                "optimizer_updates": 2,
                "predictor_residual_scale": 1.0 if component == "p_old" else None,
            }
            for component in ("p_old", "v2")
        }
    vjepa = load_stage4_config()["encoder"]["checkpoint_sha256"]
    diagnostics = {
        "execution_receipt": files["stage6_execution_receipt"],
        "trajectory_rows": files["stage6_trajectory_rows_receipt"],
    }
    runtime_payload = {
        "scientific_file_receipts": files,
        "base_checkpoint_receipts": bases,
        "vjepa_checkpoint_sha256": vjepa,
        "stage6_diagnostic_source_receipts": diagnostics,
        "historical_exclusion_union_semantic_sha256": historical_exclusion_union()[
            "historical_exclusion_union_sha256"
        ],
        "run_nonce": "stage7-test-run-nonce",
    }
    binding = {
        **runtime_payload,
        "stage6_diagnostic_is_read_only_non_scoring_input": True,
        "runtime_binding_sha256": canonical_sha256(runtime_payload),
    }
    freeze = {
        "schema": "switchdoor-stage7-scientific-freeze-v1",
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "source_revision": "test-stage7-revision",
        "runtime_binding": binding,
        "population_audit_sha256": canonical_sha256(audit_population()),
        "development_design_audit_sha256": canonical_sha256(audit_design()),
        "development_training_job_manifest_sha256": canonical_sha256(training_job_manifest()),
        "deployment_input_allowlists": {
            "p_cont": sorted(PREDICTOR_INPUT_FIELDS),
            "v_cost": sorted(READOUT_INPUT_FIELDS),
        },
        "vjepa_encoder_updates": 0,
        "confirmation_population_materialized": False,
        "reader_or_llm_loaded": False,
    }
    freeze["scientific_freeze_sha256"] = canonical_sha256(freeze)
    return freeze


@pytest.fixture(scope="session")
def development_selection_inputs(scientific_freeze: dict[str, Any]) -> dict[str, Any]:
    rows = development_rows(winning_arm="p0__vcost__stateless")
    receipts = sorted(_digest(f"receipt-{index}") for index in range(12))
    schedule_sha = development_schedule_manifest()["schedule_sha256"]
    audit = {
        key: True
        for key in DEVELOPMENT_EXECUTION_AUDIT_FIELDS
        if key
        not in {
            "schema",
            "protocol_id",
            "scientific_config_sha256",
            "scientific_freeze_sha256",
            "development_schedule_sha256",
            "development_rows_sha256",
            "development_rows_expected_observed",
            "replayed_rows_expected_observed",
            "training_receipt_sha256_set",
        }
    }
    audit.update(
        {
            "schema": "switchdoor-stage7-development-execution-audit-v1",
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "scientific_freeze_sha256": scientific_freeze["scientific_freeze_sha256"],
            "development_schedule_sha256": schedule_sha,
            "development_rows_sha256": canonical_sha256(rows),
            "development_rows_expected_observed": [6_144, 6_144],
            "replayed_rows_expected_observed": [6_144, 6_144],
            "training_receipt_sha256_set": receipts,
        }
    )
    bindings = {
        "scientific_freeze": scientific_freeze["scientific_freeze_sha256"],
        "schedule": schedule_sha,
        "scored_rows": canonical_sha256(rows),
        "raw_episode_traces": _digest("development-raw-traces"),
        "derived_replay_receipts": _digest("development-replay-receipts"),
        "checkpoint_stack_manifest": _digest("development-checkpoint-manifest"),
        "population_manifest": canonical_sha256(population_manifest("development")),
        "stage4b_qualified_capsule": scientific_freeze["runtime_binding"][
            "scientific_file_receipts"
        ]["stage4b_qualified_capsule"],
        "stage6_formal_score": scientific_freeze["runtime_binding"]["scientific_file_receipts"][
            "stage6_formal_score"
        ],
    }
    source = {
        "schema": "switchdoor-stage7-development-execution-source-receipt-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": "development",
        "source_bindings": bindings,
        "training_receipt_sha256_set": receipts,
        "episode_rows_expected_observed": [6_144, 6_144],
        "raw_server_data_included": False,
    }
    source["source_receipt_sha256"] = canonical_sha256(source)
    return {
        "rows": rows,
        "scientific_freeze": scientific_freeze,
        "development_execution_audit": audit,
        "development_execution_source_receipt": source,
    }


@pytest.fixture(scope="session")
def vcost_selection_lock(development_selection_inputs: dict[str, Any]) -> dict[str, Any]:
    return create_selection_lock(
        development_selection_inputs["rows"],
        scientific_freeze=development_selection_inputs["scientific_freeze"],
        development_execution_audit=development_selection_inputs["development_execution_audit"],
        development_execution_source_receipt=development_selection_inputs[
            "development_execution_source_receipt"
        ],
    )
