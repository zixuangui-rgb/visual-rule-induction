"""Strict loader for the single Stage 3 scientific fact source."""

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
    Path(sysconfig.get_path("data")) / "share" / "switchdoor-stage3" / "config" / "experiment.json"
)
DEFAULT_CONFIG_PATH = _SOURCE_CONFIG if _SOURCE_CONFIG.is_file() else _INSTALLED_CONFIG


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _array(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError(f"{label} must be an array")
    return value


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{label} must be an integer")
    return value


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    if _integer(value.get("schema_version"), "schema_version") != 1:
        raise ContractError("schema_version must equal 1")
    if value.get("protocol_id") != "switchdoor-stage3-active-rule-disambiguation-v1":
        raise ContractError("Stage 3 protocol_id changed")
    if value.get("protocol_status") != "FROZEN_DESIGN_NO_FORMAL_RESULT":
        raise ContractError("source config must not claim a formal result")
    if value.get("machine_fact_source") != "config/experiment.json":
        raise ContractError("experiment.json must remain the sole machine fact source")

    population = _object(value.get("population"), "population")
    positions = list(
        _array(population.get("selected_source_candidate_positions"), "selected positions")
    )
    if (
        population.get("source_registry_roots") != 288
        or population.get("prior_consumed_stream_stop_position_exclusive") != 352
        or population.get("confirmation_canonical_roots") != 32
        or len(positions) != 32
        or any(_integer(item, "candidate position") < 352 for item in positions)
        or positions != sorted(set(positions))
    ):
        raise ContractError("Stage 3 root selector or denominator changed")
    if population.get("mapping_twins") != ["same_color", "cross_color"]:
        raise ContractError("mapping twins changed")
    if population.get("model_seeds") != [0, 1, 2]:
        raise ContractError("predictor seeds changed")
    if population.get("levels") != ["diagnostic", "execution_1", "execution_2"]:
        raise ContractError("three-level challenge changed")
    rows = list(_array(population.get("diagnostic_canonical_rows"), "diagnostic rows"))
    if rows != [
        "#######",
        "#A.r.G#",
        "#.....#",
        "#.....#",
        "#b....#",
        "#B...R#",
        "#######",
    ]:
        raise ContractError("diagnostic challenge changed")

    design = _object(value.get("design"), "design")
    if design.get("trained_modules") != [] or design.get("reader_present") is not False:
        raise ContractError("Stage 3 trains no module and contains no Reader")
    arms = list(_array(design.get("arms"), "arms"))
    if [row.get("arm_id") for row in arms if isinstance(row, Mapping)] != [
        "active_multi_belief",
        "reactive_single_commit",
    ]:
        raise ContractError("Stage 3 must contain exactly the two registered arms")
    if design.get("prediction_can_update_factual_ledger_or_belief") is not False:
        raise ContractError("predictions may not update facts or belief")
    if design.get("belief_carries_across_all_three_levels") is not True:
        raise ContractError("corrected belief must carry into execution_2")
    cap = _object(design.get("action_cap"), "action cap")
    if (
        cap.get("multiplier") != 3
        or cap.get("private_oracle_used_only_for_qualification_caps_and_scoring") is not True
    ):
        raise ContractError("action cap or oracle firewall changed")

    denominator = _object(value.get("fixed_denominator"), "fixed denominator")
    if {
        key: denominator.get(key)
        for key in (
            "registered_run_blocks",
            "registered_trajectory_rows",
            "registered_level_rows",
            "semantic_retries",
        )
    } != {
        "registered_run_blocks": 192,
        "registered_trajectory_rows": 384,
        "registered_level_rows": 1152,
        "semantic_retries": 0,
    }:
        raise ContractError("fixed denominator changed")
    if any(
        denominator.get(field) is not True
        for field in (
            "include_predictor_invalid_or_no_plan",
            "include_fallback_action_cap_and_episode_failure",
            "infrastructure_failure_is_not_a_model_result",
        )
    ):
        raise ContractError("registered failure semantics changed")

    randomization = _object(value.get("randomization"), "randomization")
    for field in (
        "source_topology_generation_seed",
        "source_split_assignment_seed",
        "stage3_d4_seed",
        "stage3_commit_seed",
        "stage3_arm_order_seed",
        "stage3_block_order_seed",
        "bootstrap_seed",
    ):
        _integer(randomization.get(field), field)

    analysis = _object(value.get("analysis"), "analysis")
    if analysis.get("primary_metric_id") != "episode_penalized_total_primitive_actions":
        raise ContractError("primary metric changed")
    if analysis.get("primary_contrast") != (
        "reactive_single_commit_cost_minus_active_multi_belief_cost"
    ):
        raise ContractError("primary contrast changed")
    bootstrap = _object(analysis.get("bootstrap"), "bootstrap")
    if bootstrap != {
        "method": "two_sided_root_first_paired_percentile_bootstrap",
        "draws": 10000,
        "confidence_level": 0.95,
    }:
        raise ContractError("root-first bootstrap changed")
    if analysis.get("performance_rule_is_not_a_run_or_validity_gate") is not True:
        raise ContractError("performance must not become a validity gate")

    confirmation = _object(value.get("confirmation_policy"), "confirmation policy")
    if (
        confirmation.get("confirmation_runs") != 1
        or confirmation.get("retune_after_exposure") is not False
        or confirmation.get("selective_rerun") is not False
        or confirmation.get("performance_based_early_stop") is not False
    ):
        raise ContractError("confirmation policy changed")
    capsule = _object(value.get("capsule"), "capsule")
    if (
        capsule.get("schema") != "switchdoor-stage3-decision-capsule-v1"
        or capsule.get("server_internal_deep_replay_required") is not True
        or capsule.get("independent_local_replay") is not False
    ):
        raise ContractError("limited-egress capsule contract changed")
    if not _array(value.get("validity_fail_closed"), "validity checks"):
        raise ContractError("validity check set cannot be empty")
    if not _array(value.get("not_validity_failures"), "negative-result policy"):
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
        raise ContractError(f"cannot load Stage 3 config: {source}") from error
    if not isinstance(value, Mapping):
        raise ContractError("Stage 3 config must contain one JSON object")
    return validate_config(value)


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def scientific_config_sha256(path: str | Path | None = None) -> str:
    return canonical_sha256(load_config(path))


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "canonical_json_bytes",
    "canonical_sha256",
    "load_config",
    "scientific_config_sha256",
    "validate_config",
]
