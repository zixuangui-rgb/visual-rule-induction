"""Strict loader for the sole Stage 4B machine-readable scientific fact source."""

from __future__ import annotations

import json
import sysconfig
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from switchdoor_stage4.config import scientific_config_sha256 as upstream_config_sha256

from .contracts import ContractError, canonical_sha256

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_CONFIG = PACKAGE_ROOT / "config" / "experiment.json"
_INSTALLED_CONFIG = (
    Path(sysconfig.get_path("data")) / "share" / "switchdoor-stage4b" / "config" / "experiment.json"
)
DEFAULT_CONFIG_PATH = _SOURCE_CONFIG if _SOURCE_CONFIG.is_file() else _INSTALLED_CONFIG
LEARNED_ARMS = ("oracle_rule_jepa", "rule_blind_jepa")
PREDICTOR_IDS = (
    "P0_stage4_broadcast_weighted_mse",
    "P1_broadcast_paired_mse",
    "P2_broadcast_paired_delta",
    "P3_condition_tokens_paired_delta",
    "P4_per_block_film_paired_delta",
)
READOUT_IDS = (
    "V0_gamma_distance_mse",
    "V1_standardized_raw_distance_mse",
    "V2_five_action_listwise_ce",
)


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


def _positive_unique_ints(value: Any, label: str, count: int) -> tuple[int, ...]:
    values = tuple(_array(value, label))
    if (
        len(values) != count
        or len(set(values)) != count
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in values)
    ):
        raise ContractError(f"{label} must contain {count} unique non-negative integers")
    return values


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    if value.get("schema_version") != 1:
        raise ContractError("schema_version must equal 1")
    if value.get("protocol_id") != "switchdoor-stage4b-stable-rule-action-jepa-selection-v1":
        raise ContractError("Stage 4B protocol_id changed")
    if value.get("protocol_status") != "FROZEN_DESIGN_NO_FORMAL_RESULT":
        raise ContractError("source config must not claim a formal result")
    if value.get("machine_fact_source") != "config/experiment.json":
        raise ContractError("experiment.json must remain the sole machine fact source")

    upstream = _object(value.get("upstream"), "upstream")
    if upstream.get("protocol_id") != "switchdoor-stage4-oracle-rule-action-jepa-planner-v1":
        raise ContractError("upstream Stage 4 protocol changed")
    expected_upstream = str(upstream.get("scientific_config_sha256"))
    if expected_upstream != upstream_config_sha256():
        raise ContractError("installed Stage 4 scientific config differs from the registered input")
    if upstream.get("old_confirmation_is_exposed_development_data") is not True:
        raise ContractError("old Stage 4 confirmation must remain development-only")

    population = _object(value.get("population"), "population")
    if population.get("independent_unit") != "canonical_single_level_topology_orbit":
        raise ContractError("independent unit changed")
    development = _object(population.get("development_roots"), "development_roots")
    if dict(development) != {
        "validation": 64,
        "exposed_confirmation": 128,
        "total": 192,
        "decision_eligible": 168,
    }:
        raise ContractError("development population changed")
    confirmation = _object(population.get("fresh_confirmation"), "fresh_confirmation")
    if (
        confirmation.get("root_count") != 256
        or confirmation.get("level_counts") != {"L1": 0, "L2": 0, "L3": 256}
        or confirmation.get("visual_twins_per_root") != 2
        or confirmation.get("exclude_all_legacy_and_stage4_orbits") is not True
        or confirmation.get("learned_score_based_root_selection") is not False
    ):
        raise ContractError("fresh confirmation population changed")

    candidates = tuple(_array(value.get("predictor_candidates"), "predictor_candidates"))
    if (
        tuple(row.get("candidate_id") for row in candidates if isinstance(row, Mapping))
        != PREDICTOR_IDS
    ):
        raise ContractError("predictor candidate roster or order changed")
    readouts = tuple(_array(value.get("readout_candidates"), "readout_candidates"))
    if tuple(row.get("readout_id") for row in readouts if isinstance(row, Mapping)) != READOUT_IDS:
        raise ContractError("readout candidate roster or order changed")
    arms = tuple(_array(value.get("arms"), "arms"))
    if tuple(row.get("arm_id") for row in arms if isinstance(row, Mapping)) != LEARNED_ARMS:
        raise ContractError("learned arm roster changed")

    encoder = _object(value.get("encoder"), "encoder")
    if encoder.get("output_shape") != [49, 768] or encoder.get("frozen") is not True:
        raise ContractError("frozen encoder contract changed")
    readout_model = _object(value.get("readout_model"), "readout_model")
    if (
        readout_model.get("deployment_interface")
        != "independent_scalar_score_per_successor_higher_is_better"
        or readout_model.get("may_receive_rule_action_current_or_private_state") is not False
    ):
        raise ContractError("readout input firewall changed")

    training = _object(value.get("training"), "training")
    dev_init = _positive_unique_ints(
        training.get("development_initialization_seeds"),
        "development_initialization_seeds",
        6,
    )
    dev_order = _positive_unique_ints(
        training.get("development_order_seeds"), "development_order_seeds", 2
    )
    conf_init = _positive_unique_ints(
        training.get("confirmation_initialization_seeds"),
        "confirmation_initialization_seeds",
        8,
    )
    conf_order = _positive_unique_ints(
        training.get("confirmation_order_seeds"), "confirmation_order_seeds", 2
    )
    dev_readout = _positive_unique_ints(
        training.get("development_readout_seeds"), "development_readout_seeds", 6
    )
    conf_readout = _positive_unique_ints(
        training.get("confirmation_readout_seeds"), "confirmation_readout_seeds", 6
    )
    dev_policy = _positive_unique_ints(
        training.get("development_policy_seeds"), "development_policy_seeds", 6
    )
    all_seed_groups = (
        dev_init,
        dev_order,
        conf_init,
        conf_order,
        dev_readout,
        conf_readout,
        dev_policy,
    )
    if sum(len(group) for group in all_seed_groups) != len(set().union(*map(set, all_seed_groups))):
        raise ContractError("registered seed roles must not overlap")
    if (
        training.get("epochs") != 40
        or training.get("registered_checkpoint_epochs") != [20, 40]
        or training.get("batch_rows") != 128
        or training.get("paired_batch_pairs") != 64
        or training.get("informative_rule_pairs") != 1024
        or training.get("best_seed_selection") is not False
        or training.get("performance_early_stop") is not False
    ):
        raise ContractError("fixed training budget or checkpoint policy changed")

    jobs = _object(value.get("job_budget"), "job_budget")
    expected_jobs = {
        "development_predictor_jobs": 120,
        "development_readout_jobs": 18,
        "development_direct_policy_jobs": 12,
        "adaptive_stabilization_jobs": 24,
        "confirmation_predictor_jobs": 64,
        "confirmation_readout_jobs": 12,
        "maximum_train_jobs": 250,
        "encoder_training_jobs": 0,
    }
    if dict(jobs) != expected_jobs:
        raise ContractError("registered job budget changed")

    selection = _object(value.get("development_selection"), "development_selection")
    if selection.get("predictor_metrics") != [
        "informative_absolute_nrmse",
        "informative_rule_delta_nrmse",
        "decoder_free_rule_assignment",
        "neutral_absolute_nrmse",
        "five_action_successor_assignment",
        "state_donor_assignment",
    ]:
        raise ContractError("development predictor metric roster changed")
    if (
        selection.get("readout_uses_true_successors_only") is not True
        or selection.get("no_eligible_candidate_policy")
        != "select_top_ranked_continue_confirmation_and_mark_ineligible"
        or selection.get("confirmation_data_may_be_materialized_before_selection_lock") is not False
    ):
        raise ContractError("selection or information-isolation policy changed")
    if selection.get("predictor_rank_order") != [
        "maximize_positive_initialization_seed_count",
        "minimize_worst_initialization_seed_rule_delta_nrmse",
        "maximize_worst_initialization_seed_rule_assignment_delta",
        "minimize_mean_informative_absolute_nrmse",
        "minimize_simplicity_rank",
        "prefer_registered_optimizer_on_exact_tie",
        "prefer_earlier_checkpoint_on_exact_tie",
        "prefer_raw_weights_on_exact_tie",
        "lexicographic_candidate_id",
    ]:
        raise ContractError("predictor rank order changed")
    if selection.get("readout_rank_order") != [
        "maximize_worst_readout_seed_real_next_first_action_accuracy",
        "maximize_mean_gold_move_accuracy",
        "minimize_simplicity_rank",
        "prefer_earlier_checkpoint_on_exact_tie",
        "lexicographic_readout_id",
    ]:
        raise ContractError("readout rank order changed")

    confirmation_plan = _object(value.get("confirmation"), "confirmation")
    bootstrap = _object(confirmation_plan.get("bootstrap"), "confirmation.bootstrap")
    if bootstrap.get("units") != ["canonical_topology_root", "initialization_seed"]:
        raise ContractError("confirmation bootstrap units changed")
    if confirmation_plan.get("primary_estimand") != (
        "difference_in_differences_of_oracle_minus_blind_for_selected_pipeline_vs_P0_V0"
    ):
        raise ContractError("primary estimand changed")
    if confirmation_plan.get("model_output_failures_allowed_for_qualification") is not False:
        raise ContractError("model-output failure qualification policy changed")

    return dict(value)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = DEFAULT_CONFIG_PATH if path is None else Path(path)
    try:
        value = json.loads(
            source.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read Stage 4B config: {source}") from exc
    if not isinstance(value, Mapping):
        raise ContractError("Stage 4B config must be an object")
    return validate_config(value)


def scientific_config_sha256(path: str | Path | None = None) -> str:
    return canonical_sha256(load_config(path))


def predictor_candidate(candidate_id: str) -> dict[str, Any]:
    for row in load_config()["predictor_candidates"]:
        if row["candidate_id"] == candidate_id:
            return dict(row)
    raise ContractError(f"unknown predictor candidate: {candidate_id}")


def readout_candidate(readout_id: str) -> dict[str, Any]:
    for row in load_config()["readout_candidates"]:
        if row["readout_id"] == readout_id:
            return dict(row)
    raise ContractError(f"unknown readout candidate: {readout_id}")


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "LEARNED_ARMS",
    "PREDICTOR_IDS",
    "READOUT_IDS",
    "load_config",
    "predictor_candidate",
    "readout_candidate",
    "scientific_config_sha256",
    "validate_config",
]
