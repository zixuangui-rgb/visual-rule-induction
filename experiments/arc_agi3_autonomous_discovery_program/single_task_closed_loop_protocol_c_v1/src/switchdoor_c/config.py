"""Load and strictly validate the sole Protocol C scientific configuration."""

from __future__ import annotations

import hashlib
import json
import sysconfig
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from switchdoor_ab.contracts import ContractError

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_CONFIG = PACKAGE_ROOT / "config" / "experiment.json"
_INSTALLED_CONFIG = (
    Path(sysconfig.get_path("data"))
    / "share"
    / "switchdoor-single-task-protocol-c"
    / "config"
    / "experiment.json"
)
DEFAULT_CONFIG_PATH = _SOURCE_CONFIG if _SOURCE_CONFIG.is_file() else _INSTALLED_CONFIG


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError(f"{label} must be an array")
    return value


def _plain_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{label} must be an integer")
    return value


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    if _plain_int(value.get("schema_version"), "schema_version") != 1:
        raise ContractError("schema_version must equal 1")
    if value.get("protocol_id") != "switchdoor-single-task-protocol-c-v1":
        raise ContractError("protocol_id changed")
    if value.get("protocol_status") != "FROZEN_DESIGN_NO_CONFIRMATION_RESULT":
        raise ContractError("Protocol C must remain frozen and unconsumed in source")
    if value.get("machine_fact_source") != "config/experiment.json":
        raise ContractError("experiment.json must remain the machine fact source")
    prior = _mapping(value.get("prior_evidence"), "prior_evidence")
    expected_c0 = {
        "c0_protocol_id": "switchdoor-c0-composition-acceptance-v1",
        "c0_contract_sha256": ("6822e18c00a8178db64c0a6bd5f6af68618188ca80d63bbe7a05aaa776258d82"),
    }
    if {field: prior.get(field) for field in expected_c0} != expected_c0:
        raise ContractError("C0 bridge contract identity changed")
    if prior.get("no_prior_result_is_rescored_as_protocol_c") is not True:
        raise ContractError("prior A/B/C0 evidence may not be rescored as Protocol C")

    population = _mapping(value.get("population"), "population")
    if population.get("environment_protocol_id") != (
        "switchdoor-three-level-canonical-topology-v2"
    ):
        raise ContractError("environment protocol changed")
    if {
        "source_registry_roots": population.get("source_registry_roots"),
        "candidate_stream_start_position_inclusive": population.get(
            "candidate_stream_start_position_inclusive"
        ),
        "candidate_stream_stop_position_exclusive": population.get(
            "candidate_stream_stop_position_exclusive"
        ),
        "confirmation_canonical_roots": population.get("confirmation_canonical_roots"),
    } != {
        "source_registry_roots": 288,
        "candidate_stream_start_position_inclusive": 288,
        "candidate_stream_stop_position_exclusive": 352,
        "confirmation_canonical_roots": 64,
    }:
        raise ContractError("fresh-root denominator or selector changed")
    if population.get("independent_unit") != "canonical_base_root":
        raise ContractError("canonical root must remain the independent unit")
    if population.get("mapping_twins") != ["same_color", "cross_color"]:
        raise ContractError("mapping twins changed")
    if population.get("model_seeds") != [0, 1, 2]:
        raise ContractError("model seeds changed")
    if population.get("d4_policy") != (
        "one_preassigned_exactly_balanced_transform_triple_per_root"
    ):
        raise ContractError("D4 assignment policy changed")

    design = _mapping(value.get("design"), "design")
    if design.get("trained_modules") != []:
        raise ContractError("Protocol C may not train any module")
    arms = _sequence(design.get("arms"), "arms")
    arm_ids = [row.get("arm_id") for row in arms if isinstance(row, Mapping)]
    if arm_ids != ["full_carry", "level_reset"]:
        raise ContractError("Protocol C must contain exactly Full Carry and Level Reset")
    if design.get("shared_l1_acquisition_across_arms") is not True:
        raise ContractError("paired arms must share one L1 acquisition")
    if design.get("l1_reader_calls_per_root_mapping_seed") != 1:
        raise ContractError("each acquisition must contain one registered Reader call")
    if design.get("l2_l3_reader_calls") != 0:
        raise ContractError("L2/L3 Reader calls are forbidden")
    if design.get("prediction_can_update_factual_ledger_or_belief") is not False:
        raise ContractError("predictions may never update facts or belief")
    if design.get("only_registered_arm_difference") != (
        "retain_or_reset_the_verified_cross_level_belief"
    ):
        raise ContractError("the paired intervention must remain belief carry versus reset")
    if design.get("block_order") != (
        "fixed_model_seed_batches_0_1_2_with_seeded_random_order_inside_each_seed_batch"
    ):
        raise ContractError("model-seed batching or within-seed block randomization changed")
    if design.get("arm_order") != (
        "seeded_exactly_balanced_first_arm_within_each_model_seed_batch"
    ):
        raise ContractError("within-seed arm-order randomization changed")
    cap = _mapping(design.get("action_cap"), "action_cap")
    if cap != {
        "policy": "per_root_level_three_times_private_oracle_shortest_length",
        "multiplier": 3,
        "private_oracle_used_only_for_action_budget_and_scoring": True,
    }:
        raise ContractError("action-cap or private-oracle boundary changed")

    denominator = _mapping(value.get("fixed_denominator"), "fixed_denominator")
    if {
        key: denominator.get(key)
        for key in (
            "registered_acquisition_receipts",
            "registered_trajectory_rows",
            "registered_l2_l3_level_rows",
            "semantic_retries",
        )
    } != {
        "registered_acquisition_receipts": 384,
        "registered_trajectory_rows": 768,
        "registered_l2_l3_level_rows": 1536,
        "semantic_retries": 0,
    }:
        raise ContractError("fixed denominator changed")
    required_failure_fields = (
        "include_reader_unknown_rejected_format_error_timeout",
        "include_predictor_invalid_or_no_plan",
        "include_no_action_action_cap_and_episode_failure",
        "missing_infrastructure_block_is_not_a_placeholder_model_result",
    )
    if any(denominator.get(field) is not True for field in required_failure_fields):
        raise ContractError("registered failures must remain in the fixed denominator")
    if denominator.get("infrastructure_retry_policy") != (
        "resume_only_the_identical_missing_acquisition_or_arm_phase_under_the_same_c_binding_id_"
        "and_record_the_incident"
    ):
        raise ContractError("infrastructure phase-resume policy changed")

    randomization = _mapping(value.get("randomization"), "randomization")
    for field in (
        "source_topology_generation_seed",
        "source_split_assignment_seed",
        "protocol_c_d4_seed",
        "protocol_c_arm_order_seed",
        "protocol_c_block_order_seed",
        "bootstrap_seed",
    ):
        _plain_int(randomization.get(field), field)

    reader = _mapping(value.get("reader_decoding"), "reader_decoding")
    if reader != {
        "temperature": 0,
        "max_new_tokens": 128,
        "wall_clock_timeout_seconds": 120,
        "semantic_retries": 0,
        "server_requires_independent_hard_timeout_wrapper": True,
    }:
        raise ContractError("Reader decoding contract changed")

    analysis = _mapping(value.get("analysis"), "analysis")
    if analysis.get("primary_metric_id") != ("l2_l3_oracle_normalized_penalized_action_cost"):
        raise ContractError("primary metric changed")
    if analysis.get("primary_contrast") != "level_reset_cost_minus_full_carry_cost":
        raise ContractError("primary contrast changed")
    if analysis.get("beneficial_direction") != "greater_than_zero":
        raise ContractError("beneficial contrast direction changed")
    if analysis.get("aggregation_order") != [
        "score_each_registered_L2_L3_level",
        "average_L2_and_L3_within_trajectory",
        "average_two_mapping_twins_and_three_seed_pairs_within_root_and_arm",
        "compute_level_reset_minus_full_carry_within_root",
        "resample_canonical_roots_only",
    ]:
        raise ContractError("root-first aggregation order changed")
    bootstrap = _mapping(analysis.get("bootstrap"), "bootstrap")
    if bootstrap != {
        "method": "two_sided_root_first_paired_percentile_bootstrap",
        "draws": 10000,
        "confidence_level": 0.95,
    }:
        raise ContractError("primary bootstrap changed")
    if analysis.get("performance_rule_is_not_a_run_stopping_gate") is not True:
        raise ContractError("performance may not become a run-stopping gate")
    if analysis.get("primary_support_rule") != (
        "After every registered condition is complete, the primary contrast CI lower bound must "
        "exceed zero and each mapping and model seed must contain at least one full-carry "
        "trajectory that actually issued a predictor-backed planner request."
    ):
        raise ContractError("primary support rule changed")

    confirmation = _mapping(value.get("confirmation_policy"), "confirmation_policy")
    if confirmation != {
        "freeze_before_first_model_call": True,
        "confirmation_runs": 1,
        "retune_after_exposure": False,
        "selective_rerun": False,
        "performance_based_early_stop": False,
    }:
        raise ContractError("confirmation policy changed")
    if not _sequence(value.get("validity_fail_closed"), "validity_fail_closed"):
        raise ContractError("validity checks cannot be empty")
    if not _sequence(value.get("not_validity_failures"), "not_validity_failures"):
        raise ContractError("negative-result policy cannot be empty")
    if not isinstance(value.get("claim_boundary"), str) or not value["claim_boundary"]:
        raise ContractError("claim boundary is missing")
    return dict(value)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = DEFAULT_CONFIG_PATH if path is None else Path(path)
    try:
        value = json.loads(
            source.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot load Protocol C config: {source}") from error
    if not isinstance(value, Mapping):
        raise ContractError("Protocol C config must contain one JSON object")
    return validate_config(value)


def scientific_config_sha256(path: str | Path | None = None) -> str:
    value = load_config(path)
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


__all__ = ["DEFAULT_CONFIG_PATH", "load_config", "scientific_config_sha256", "validate_config"]
