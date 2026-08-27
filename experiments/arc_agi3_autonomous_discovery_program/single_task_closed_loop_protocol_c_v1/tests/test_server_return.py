from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from switchdoor_c.binding import tree_sha256
from switchdoor_c.cli import _render_server_return
from switchdoor_c.topology import build_run_schedule


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _root_summary(mean: float = 0.5) -> dict[str, Any]:
    return {
        "registered_cells": 384,
        "independent_roots_n": 64,
        "root_mean": mean,
        "root_bootstrap_ci95": [mean, mean],
        "bootstrap_draws": 10_000,
        "bootstrap_seed": 20260827,
        "analysis_unit": "canonical_base_root",
    }


def _arm() -> dict[str, Any]:
    counts = {
        "unknown_fallback_count": 0,
        "predictor_no_plan_fallback_count": 0,
        "no_action_count": 0,
        "invalid_predictor_output_count": 0,
        "predictor_request_count": 384,
        "predictor_effect_encountered_count": 384,
        "predictor_effect_exact_count": 384,
    }
    return {
        "primary_cost": _root_summary(),
        "three_level_completion": _root_summary(1.0),
        "episode_failure": _root_summary(0.0),
        "l2_l3_completion": _root_summary(1.0),
        "first_effective_switch_alignment": _root_summary(1.0),
        "action_cap_level_rate": _root_summary(0.0),
        "trajectory_any_event_root_first": {},
        "raw_technical_event_counts_descriptive_only": counts,
        "encountered_predictor_effect_exact": {
            "exact_events": 384,
            "encountered_events": 384,
            "exact_rate": 1.0,
            "sampling_interval": None,
            "unit_note": "descriptive",
        },
    }


def test_generated_server_return_covers_the_registered_evidence_contract(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    binding_id = "b" * 64
    run_id = "r" * 64
    score = {
        "status": "PROTOCOL_C_SCORED",
        "contrast": "level_reset_minus_full_carry",
        "fixed_denominator": {
            "canonical_roots": 64,
            "acquisition_receipts": 384,
            "trajectory_rows": 768,
            "l2_l3_level_rows": 1536,
            "closed": True,
        },
        "independent_unit": "canonical_base_root",
        "primary": {
            "independent_roots_n": 64,
            "mean_paired_difference": 0.1,
            "ci95": [0.01, 0.2],
            "bootstrap_draws": 10_000,
            "bootstrap_seed": 20260827,
        },
        "decision": {
            "ci_lower_bound_greater_than_zero": True,
            "each_mapping_seed_has_full_carry_predictor_request": True,
            "primary_support_rule_satisfied": True,
            "interpretation": "supports_registered_composition_claim",
            "performance_is_not_a_validity_or_run_stopping_gate": True,
        },
        "arms": {"full_carry": _arm(), "level_reset": _arm()},
        "reader_acquisition": {"outcome_counts": {"accepted": 384}},
        "predictor_request_coverage": {"same_color": {"0": {"covered": True}}},
        "primary_by_model_seed_diagnostic_only": {},
        "primary_by_mapping_diagnostic_only": {},
        "claim_boundary": "registered fresh-root population only",
    }
    lease = tmp_path / "lease.json"
    phase_journal = tmp_path / "lease.phases"
    _write(lease, {"c_binding_id": binding_id, "confirmation_run_id": run_id})
    receipt = {
        "status": "PROTOCOL_C_CONFIRMATION_COMPLETE",
        "c_binding_id": binding_id,
        "confirmation_run_id": run_id,
    }
    incident_block = build_run_schedule()[0].block_id
    _write(
        output / "incidents" / "incident_0001.json",
        {
            "schema": "switchdoor-c-incident-v1",
            "c_binding_id": binding_id,
            "block_id": incident_block,
            "classification": "INFRASTRUCTURE_INCOMPLETE",
            "error_type": "InfrastructureError",
            "error": "worker stopped before a model row was created",
            "recorded_at_utc": "2026-08-27T00:00:00+00:00",
            "placeholder_model_row_created": False,
        },
    )
    execution = {
        "status": "PROTOCOL_C_EXECUTION_COMPLETE",
        "block_receipts": 384,
        "stage_and_intent_files": 2304,
        "external_phase_claims": 1152,
        "blocks_tree_sha256": "1" * 64,
        "staging_tree_sha256": "2" * 64,
        "phase_journal_tree_sha256": "3" * 64,
        "incidents_recorded": 1,
        "incidents_tree_sha256": tree_sha256(output / "incidents"),
    }
    freeze = {
        "bindings": {
            "scientific_config_sha256": "4" * 64,
            "scientific_implementation_sha256": "5" * 64,
            "run_schedule_sha256": "6" * 64,
            "root_manifest_sha256": "7" * 64,
            "base_model_identity": f"repo/model@{'8' * 40}",
            "reader_prompt_sha256": "9" * 64,
            "reader_adapter_tree_sha256_by_seed": {str(seed): "a" * 64 for seed in range(3)},
            "conditioned_predictor_sha256_by_seed": {str(seed): "c" * 64 for seed in range(3)},
            "upstream_artifact_sha256_by_role": {},
            "upstream": {
                "a_freeze_id": "d" * 64,
                "b_semantic_space_sha256": "e" * 64,
                "c0_binding_id": "f" * 64,
            },
        },
        "runtime": {
            "confirmation_lease_path": str(lease),
            "phase_journal_dir": str(phase_journal),
            "artifact_paths": {},
            "reader_adapters": {},
            "conditioned_predictors": {},
            "environment": {
                "device": "cuda:0",
                "runtime_notes": "query semantics unchanged",
                "log_paths": [str(tmp_path / "scheduler.log")],
            },
        },
    }
    consumption = {"status": "PROTOCOL_C_CONFIRMATION_STARTED"}
    files = {
        "protocol_c_freeze.json": freeze,
        "protocol_c_consumption.json": consumption,
        "protocol_c_execution_receipt.json": execution,
        "protocol_c_root_manifest.jsonl": {"root_id": "root"},
        "protocol_c_acquisitions.jsonl": {"row": "acquisition"},
        "protocol_c_trajectories.jsonl": {"row": "trajectory"},
        "protocol_c_score.json": score,
        "protocol_c_confirmation_receipt.json": receipt,
    }
    for name, value in files.items():
        _write(output / name, value)
    reader_runtime = {
        "device": "cuda:0",
        "parameter_dtypes": ["torch.bfloat16"],
        "training_mode": False,
        "requires_grad_parameter_count": 0,
        "optimizer_steps": 0,
    }
    predictor_runtime = {
        "device": "cpu",
        "parameter_dtypes": ["torch.float32"],
        "training_mode": False,
        "requires_grad_parameter_count": 0,
        "optimizer_steps": 0,
    }
    for index in range(384):
        _write(
            output / "blocks" / f"{index:03d}.json",
            {
                "reader_runtime_receipt": reader_runtime,
                "predictor_runtime_receipt": predictor_runtime,
            },
        )

    rendered = _render_server_return(score, receipt, freeze, execution, output)

    for required in (
        "PASS_BY_SCORE_C_DEEP_REPLAY",
        '"bootstrap_seed": 20260827',
        '"episode_failure"',
        '"overlap_with_source_roots": 0',
        '"reader_unique_load_receipts"',
        '"unresolved_invocation_intents": []',
        '"blocks_tree_sha256"',
        f'"completed_blocks_with_prior_incident": [\n    "{incident_block}"',
        '"classification": "INFRASTRUCTURE_INCOMPLETE"',
        '"scheduler_logs_nonbinding"',
        "runner/scorer 源码与身份",
    ):
        assert required in rendered
