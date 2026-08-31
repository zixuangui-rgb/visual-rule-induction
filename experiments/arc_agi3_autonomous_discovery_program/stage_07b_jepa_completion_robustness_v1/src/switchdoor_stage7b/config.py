"""Load and validate the single machine-readable Stage 7B scientific contract."""

from __future__ import annotations

import copy
import sysconfig
from pathlib import Path
from typing import Any

from .contracts import ContractError, canonical_sha256, read_json

PROTOCOL_ID = "switchdoor-stage7b-jepa-completion-robustness-v1"
CONFIG_SCHEMA = "switchdoor-stage7b-scientific-config-v1"
ARM_ROWS = {
    "single_h1_true": 3_072,
    "mean4_h1_true": 768,
    "single_d2_true": 3_072,
    "mean4_d2_true": 768,
    "mean4_d2_wrong": 768,
}
BASE_FAMILIES = ("c0", "c1", "c2")
HEAD_SLOTS = ("s0", "s1", "s2", "s3")
MAPPINGS = ("same_color", "cross_color")
DIAGNOSTIC_CORE_RUNNER_CONTRACT = {
    "state_reconstruction": "bound_root_plus_exact_raw_action_prefix",
    "typed_rule": "evaluator_true_mapping",
    "exact_action_cost": (
        "one_plus_bfs_shortest_remaining_after_core_step_with_terminal_remaining_zero"
    ),
    "true_one_step": "one_plus_mean4_vcost_of_encoded_core_successor",
    "predicted_one_step": "one_plus_mean4_vcost_of_p0_successor",
    "teacher_forced_depth2": (
        "min_true_one_step_or_two_plus_mean4_vcost_of_encoded_exact_second_successor"
    ),
    "recursive_depth2": (
        "min_predicted_one_step_or_two_plus_mean4_vcost_of_recursive_p0_second_successor"
    ),
    "depth2_latent_drift": (
        "mean_over_25_nodes_of_per_node_rms_predicted_minus_exact_encoded_latent"
    ),
    "terminal_successor": (
        "core_step_remains_terminal_and_depth2_candidate_keeps_cost_two_while_h1_may_win"
    ),
    "failure_policy": (
        "any_nonfinite_or_model_interface_failure_marks_row_failed_and_summary_incomplete"
    ),
    "controller_access": False,
}
TOP_LEVEL_FIELDS = {
    "schema",
    "protocol_id",
    "formal_model_result",
    "research_question",
    "upstream",
    "fixed_components",
    "factors",
    "training",
    "population",
    "episode_contract",
    "diagnostics",
    "statistics",
    "qualification",
    "result_states",
    "execution_integrity",
    "server_capsule",
}
EXECUTION_INTEGRITY_FIELDS = {
    "model_roster_locked_before_root_materialization",
    "stage7_confirmation_in_exclusion_union",
    "all_8448_rows_required",
    "true_and_wrong_mean4_d2_stack_identical",
    "single_and_mean4_share_the_same_four_heads",
    "planner_may_not_read_exact_state_or_true_candidate_transition",
    "diagnostic_private_values_may_not_enter_planner",
    "predicted_latent_may_not_enter_real_observation_history",
    "scorer_recomputes_outcomes_from_raw_actions",
    "runtime_model_behavior_replaced_by_registered_core_factories",
    "canonical_model_state_and_architecture_rechecked_after_execution",
    "core_source_manifest_bound_before_root_materialization",
    "adapter_code_runs_only_in_data_materialization_subprocess",
    "formal_score_only_from_same_process_core_replay",
    "performance_failure_is_not_execution_invalidity",
}


def default_config_path() -> Path:
    source = Path(__file__).resolve().parents[2] / "config" / "experiment.json"
    if source.is_file():
        return source
    return (
        Path(sysconfig.get_path("data"))
        / "share"
        / "switchdoor-stage7b"
        / "config"
        / "experiment.json"
    )


def _fail(message: str) -> None:
    raise ContractError(message)


def _mapping(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(f"{label} must be an object")
    return value


def _strict_equal(observed: Any, expected: Any) -> bool:
    """Compare JSON values without allowing bool/int equality or container coercion."""

    if type(observed) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(observed) == set(expected) and all(
            _strict_equal(observed[key], expected[key]) for key in expected
        )
    if isinstance(expected, list):
        return len(observed) == len(expected) and all(
            _strict_equal(left, right) for left, right in zip(observed, expected, strict=True)
        )
    return bool(observed == expected)


def _require_exact(value: Any, expected: Any, *, label: str) -> None:
    if not _strict_equal(value, expected):
        _fail(f"{label} differs from the frozen scientific contract")


def _validate_upstream_and_fixed(config: dict[str, Any]) -> None:
    _require_exact(
        config.get("research_question"),
        (
            "With frozen V-JEPA, P0, typed oracle rule and the Stage 7 real-history guard, "
            "does fixed four-head scalar-cost aggregation, depth-at-most-two receding-horizon "
            "planning, or their interaction turn the Stage 7 cost repair into lineage-distributed "
            "full L2-to-L3 completion on fresh roots?"
        ),
        label="research question",
    )
    _require_exact(
        config.get("upstream"),
        {
            "stage7_protocol_id": "switchdoor-stage7-continuous-jepa-action-interface-repair-v1",
            "required_stage7_result_state": "PARTIAL_CONTROLLER_REPAIR_NO_COMPLETION",
            "required_stage7_recipe": "p0__vcost__guarded",
            "stage7_confirmation_is_exposed": True,
            "runtime_bound_artifacts": [
                "stage7_scientific_config",
                "stage7_scientific_freeze",
                "stage7_formal_score",
                "stage7_result_capsule",
                "stage7_execution_source_receipt",
                "stage7_confirmation_root_manifest",
                "stage7_checkpoint_registry",
                "stage7_historical_exclusion_union",
                "stage7_selection_lock",
            ],
        },
        label="upstream contract",
    )
    _require_exact(
        config.get("fixed_components"),
        {
            "vjepa_encoder_updates": 0,
            "p0_predictor_updates": 0,
            "base_family_count": 3,
            "typed_rule_source": "evaluator_supplied_same_color_or_cross_color",
            "controller": "stage7_real_history_guard",
            "candidate_actions": 5,
            "action_order": [0, 1, 2, 3, 4],
            "execute_one_real_action_then_reencode": True,
            "predicted_latent_may_enter_real_history": False,
            "llm_reader_and_rule_belief_loaded": False,
        },
        label="fixed components",
    )


def _validate_training(config: dict[str, Any]) -> None:
    training = _mapping(config.get("training"), label="training")
    expected_families = [
        {
            "base_family_id": "c0",
            "stage7_lineage_id": "c0_from_r0_i2026082961_o2026082991_v2026082971",
            "head_slots": [
                {"head_slot": "s0", "source": "stage7_existing_vcost", "order_seed": 2026090141},
                {
                    "head_slot": "s1",
                    "source": "new_stage7_contract_vcost",
                    "order_seed": 2026090211,
                },
                {
                    "head_slot": "s2",
                    "source": "new_stage7_contract_vcost",
                    "order_seed": 2026090221,
                },
                {
                    "head_slot": "s3",
                    "source": "new_stage7_contract_vcost",
                    "order_seed": 2026090231,
                },
            ],
        },
        {
            "base_family_id": "c1",
            "stage7_lineage_id": "c1_from_r1_i2026082962_o2026082991_v2026082972",
            "head_slots": [
                {"head_slot": "s0", "source": "stage7_existing_vcost", "order_seed": 2026090142},
                {
                    "head_slot": "s1",
                    "source": "new_stage7_contract_vcost",
                    "order_seed": 2026090212,
                },
                {
                    "head_slot": "s2",
                    "source": "new_stage7_contract_vcost",
                    "order_seed": 2026090222,
                },
                {
                    "head_slot": "s3",
                    "source": "new_stage7_contract_vcost",
                    "order_seed": 2026090232,
                },
            ],
        },
        {
            "base_family_id": "c2",
            "stage7_lineage_id": "c2_from_r2_i2026082963_o2026082991_v2026082973",
            "head_slots": [
                {"head_slot": "s0", "source": "stage7_existing_vcost", "order_seed": 2026090143},
                {
                    "head_slot": "s1",
                    "source": "new_stage7_contract_vcost",
                    "order_seed": 2026090213,
                },
                {
                    "head_slot": "s2",
                    "source": "new_stage7_contract_vcost",
                    "order_seed": 2026090223,
                },
                {
                    "head_slot": "s3",
                    "source": "new_stage7_contract_vcost",
                    "order_seed": 2026090233,
                },
            ],
        },
    ]
    expected_training = {
        "base_families": expected_families,
        "new_vcost_jobs": 9,
        "vcost_contract": (
            "inherit_exact_stage7_architecture_data_loss_optimizer_effective_batch_"
            "update_budget_and_final_update_rule"
        ),
        "new_jobs_change_only": "registered_vcost_order_seed",
        "auxiliary_pcont_producer": (
            "reuse_the_single_stage7_frozen_auxiliary_pcont_producer_bound_to_each_base_family"
        ),
        "new_pcont_jobs": 0,
        "new_vjepa_or_p0_jobs": 0,
        "all_registered_heads_required": True,
        "failed_head_may_be_dropped_or_reseeded": False,
        "performance_based_early_stop": False,
    }
    _require_exact(training, expected_training, label="training")
    families = training.get("base_families")
    if not isinstance(families, list) or len(families) != 3:
        _fail("training must register exactly three base families")
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()
    new_jobs = 0
    for family in families:
        family = _mapping(family, label="base family")
        family_id = family.get("base_family_id")
        if family_id not in BASE_FAMILIES or family_id in seen_ids:
            _fail("base family IDs must be c0/c1/c2 exactly once")
        seen_ids.add(family_id)
        if not isinstance(family.get("stage7_lineage_id"), str):
            _fail("base family must bind one Stage 7 lineage")
        slots = family.get("head_slots")
        if not isinstance(slots, list) or len(slots) != 4:
            _fail("each base family must register four V-cost heads")
        if tuple(slot.get("head_slot") for slot in slots if isinstance(slot, dict)) != HEAD_SLOTS:
            _fail("head slots must be ordered s0,s1,s2,s3")
        for index, slot in enumerate(slots):
            slot = _mapping(slot, label="head slot")
            source = slot.get("source")
            expected_source = "stage7_existing_vcost" if index == 0 else "new_stage7_contract_vcost"
            if source != expected_source:
                _fail("s0 must be inherited and s1-s3 must be new fixed-contract heads")
            seed = slot.get("order_seed")
            if not isinstance(seed, int) or isinstance(seed, bool) or seed in seen_seeds:
                _fail("all V-cost order seeds must be unique integers")
            seen_seeds.add(seed)
            new_jobs += int(index > 0)
    if seen_ids != set(BASE_FAMILIES) or new_jobs != 9 or training.get("new_vcost_jobs") != 9:
        _fail("training roster must contain exactly nine new V-cost jobs")
    fixed = {
        "new_pcont_jobs": 0,
        "new_vjepa_or_p0_jobs": 0,
        "all_registered_heads_required": True,
        "failed_head_may_be_dropped_or_reseeded": False,
        "performance_based_early_stop": False,
    }
    if any(training.get(key) != expected for key, expected in fixed.items()):
        _fail("training mutation or seed-selection contract changed")
    if training.get("auxiliary_pcont_producer") != (
        "reuse_the_single_stage7_frozen_auxiliary_pcont_producer_bound_to_each_base_family"
    ):
        _fail("new heads must share the Stage 7 auxiliary P-cont producer within base")


def _validate_design(config: dict[str, Any]) -> None:
    population = _mapping(config.get("population"), label="population")
    if set(population) != {"historical_training", "exclusion_union", "confirmation", "arms"}:
        _fail("population fields differ from the frozen scientific contract")
    _require_exact(
        population.get("historical_training"),
        "reuse_stage7_historical_training_population_only",
        label="historical training population",
    )
    _require_exact(
        population.get("exclusion_union"),
        {
            "named_sources": [
                "stage7_historical_exclusion_union",
                "stage7_fresh_confirmation_roots",
            ],
            "expected_l2_canonical_orbits": 89,
            "expected_l3_canonical_orbits": 740,
            "new_confirmation_overlap_allowed": False,
        },
        label="historical exclusion union",
    )
    confirmation = _mapping(population.get("confirmation"), label="population.confirmation")
    expected = {
        "roots": 128,
        "mapping_twins": list(MAPPINGS),
        "base_families": list(BASE_FAMILIES),
        "head_slots": list(HEAD_SLOTS),
        "rows_per_root_mapping_base": 11,
        "rows_per_root": 66,
        "episode_rows": 8_448,
        "root_generation_seed": 2026090301,
        "run_order_seed": 2026090302,
        "d4_assignment": "exactly_16_roots_per_transform_for_each_level",
        "different_composite_roots_share_l2_or_l3_orbit": False,
        "materialize_only_after_model_roster_lock": True,
        "no_development_or_selection_stage": True,
    }
    if not _strict_equal(confirmation, expected):
        _fail("confirmation design differs from the frozen 128x2x3x11 contract")
    arms = population.get("arms")
    expected_arms = [
        {
            "arm_id": "single_h1_true",
            "readout_aggregation": "single",
            "planning_horizon": "h1",
            "typed_rule": "true",
            "rows": 3_072,
        },
        {
            "arm_id": "mean4_h1_true",
            "readout_aggregation": "mean4",
            "planning_horizon": "h1",
            "typed_rule": "true",
            "rows": 768,
        },
        {
            "arm_id": "single_d2_true",
            "readout_aggregation": "single",
            "planning_horizon": "depth_le_2",
            "typed_rule": "true",
            "rows": 3_072,
        },
        {
            "arm_id": "mean4_d2_true",
            "readout_aggregation": "mean4",
            "planning_horizon": "depth_le_2",
            "typed_rule": "true",
            "rows": 768,
        },
        {
            "arm_id": "mean4_d2_wrong",
            "readout_aggregation": "mean4",
            "planning_horizon": "depth_le_2",
            "typed_rule": "deterministic_complement",
            "rows": 768,
        },
    ]
    if not _strict_equal(arms, expected_arms):
        _fail("population must contain the exact five registered conditions")
    assert isinstance(arms, list)
    observed_rows: dict[str, int] = {}
    for arm in arms:
        arm = _mapping(arm, label="arm")
        arm_id = arm.get("arm_id")
        rows = arm.get("rows")
        if arm_id in observed_rows or not isinstance(rows, int):
            _fail("arm IDs or row counts are malformed")
        observed_rows[str(arm_id)] = rows
    if observed_rows != ARM_ROWS or sum(observed_rows.values()) != 8_448:
        _fail("arm denominators do not total 8448")
    exclusion = _mapping(population.get("exclusion_union"), label="exclusion_union")
    if exclusion.get("expected_l2_canonical_orbits") != 89:
        _fail("Stage 7B exclusion union must contain 89 L2 orbits")
    if exclusion.get("expected_l3_canonical_orbits") != 740:
        _fail("Stage 7B exclusion union must contain 740 L3 orbits")


def _validate_factors_and_statistics(config: dict[str, Any]) -> None:
    factors = _mapping(config.get("factors"), label="factors")
    if set(factors) != {"readout_aggregation", "planning_horizon"}:
        _fail("factor fields differ from the frozen scientific contract")
    aggregation = _mapping(factors.get("readout_aggregation"), label="aggregation")
    planning = _mapping(factors.get("planning_horizon"), label="planning")
    _require_exact(
        aggregation,
        {
            "levels": ["single", "mean4"],
            "heads_per_base_family": 4,
            "single_estimand": "mean_of_four_independently_deployed_heads_within_root",
            "mean4_operator": (
                "arithmetic_mean_of_four_finite_scalar_costs_at_each_node_before_any_"
                "depth_minimization"
            ),
            "latent_averaging": False,
            "best_seed_selection": False,
            "learned_ensemble_weights": False,
            "claim_boundary": (
                "tests_registered_four_head_cost_aggregation_not_a_general_stable_training_"
                "algorithm"
            ),
        },
        label="readout aggregation factor",
    )
    _require_exact(
        planning,
        {
            "levels": ["h1", "depth_le_2"],
            "h1_predictor_nodes_per_decision": 5,
            "depth_le_2_predictor_nodes_per_decision": 30,
            "depth_le_2_first_action_score": (
                "min(1+Vbar(P0(z,a1,r)),min_a2(2+Vbar(P0(P0(z,a1,r),a2,r))))"
            ),
            "full_width": True,
            "beam_pruning": False,
            "guard_scope": "real_history_first_action_only",
            "imagined_depth_uses_guard": False,
            "tie_break": (
                "lowest_total_cost_then_first_action_index_then_depth_then_second_action_index"
            ),
            "compute_matched_to_h1": False,
        },
        label="planning-horizon factor",
    )
    statistics = _mapping(config.get("statistics"), label="statistics")
    _require_exact(
        statistics,
        {
            "independent_unit": "canonical_l2_l3_composite_root",
            "root_within_average_single": (
                "mean_over_two_mappings_three_base_families_and_four_individually_deployed_heads"
            ),
            "root_within_average_mean4": ("mean_over_two_mappings_and_three_base_family_ensembles"),
            "primary_endpoint": "full_two_level_episode_completion_fraction",
            "primary_contrast": "mean4_d2_true_minus_single_h1_true",
            "cost_contrast": "single_h1_true_minus_mean4_d2_true",
            "rule_completion_contrast": "mean4_d2_true_minus_mean4_d2_wrong",
            "rule_cost_contrast": "mean4_d2_wrong_minus_mean4_d2_true",
            "aggregation_main_effect": (
                "half_of_mean4_h1_minus_single_h1_plus_mean4_d2_minus_single_d2"
            ),
            "horizon_main_effect": (
                "half_of_single_d2_minus_single_h1_plus_mean4_d2_minus_mean4_h1"
            ),
            "interaction": "mean4_d2_minus_mean4_h1_minus_single_d2_plus_single_h1",
            "bootstrap": {
                "method": "root_first_paired_percentile",
                "draws": 10_000,
                "seed": 2026090303,
                "primary_confidence_level": 0.95,
                "mechanism_bonferroni_confidence_level": 0.9833333333333333,
            },
            "lineages_mappings_heads_and_episodes_are_not_independent_samples": True,
        },
        label="statistics",
    )


def _validate_episode_diagnostics_and_results(config: dict[str, Any]) -> None:
    _require_exact(
        config.get("episode_contract"),
        {
            "levels": ["L2", "L3"],
            "all_levels_attempted": True,
            "history_reset_between_levels": True,
            "action_cap": "three_times_evaluator_private_oracle_shortest_length_per_level",
            "capped_level_cost": "registered_action_cap",
            "completed_level_cost": "executed_primitive_action_count",
            "episode_cost": "sum_of_l2_and_l3_level_costs",
            "model_output_failure_action": 0,
            "model_output_failures_remain_in_denominator": True,
            "independent_engine_clone_per_episode_row": True,
            "exact_replay_from_raw_actions_required": True,
        },
        label="episode contract",
    )
    _require_exact(
        config.get("diagnostics"),
        {
            "scope": "states_actually_visited_by_mean4_d2_true_only",
            "begins_only_after_all_8448_first_final_trajectories_complete": True,
            "used_for_control": False,
            "used_for_selection": False,
            "adds_formal_episode_rows": False,
            "private_quantities": [
                "true_one_step_successor_vjepa_cost_ranking",
                "teacher_forced_true_depth2_cost_ranking",
                "recursive_p0_depth2_cost_ranking",
                "exact_action_regret",
                "depth2_latent_drift",
                "guard_all_optimal_actions_blocked",
            ],
            "core_runner": DIAGNOSTIC_CORE_RUNNER_CONTRACT,
            "aggregation": "average_decisions_within_root_then_infer_over_128_roots",
        },
        label="private diagnostic contract",
    )
    _require_exact(
        config.get("qualification"),
        {
            "fixed_denominator_complete": True,
            "primary_estimate_gt": 0.0,
            "primary_ci_lower_gt": 0.0,
            "cost_saving_estimate_gt": 0.0,
            "cost_saving_ci_lower_gt": 0.0,
            "rule_completion_estimate_gt": 0.0,
            "rule_completion_ci_lower_gt": 0.0,
            "distributed_success_min_distinct_roots_per_base_mapping": 2,
            "required_base_families": 3,
            "required_mappings": 2,
            "percentage_success_threshold": None,
            "rules_classify_results_and_never_stop_registered_arms": True,
        },
        label="qualification",
    )
    _require_exact(
        config.get("result_states"),
        {
            "precedence": [
                "INVALID_EXECUTION_CONTRACT",
                "VALID_COMBINED_COMPLETION_GAIN_UNCONFIRMED",
                "VALID_COMBINED_GAIN_UNDISTRIBUTED",
                "VALID_DISTRIBUTED_GAIN_COST_UNCONFIRMED",
                "VALID_DISTRIBUTED_COST_GAIN_RULE_SENSITIVITY_UNCONFIRMED",
                "QUALIFIED_JEPA_COMPLETION_ROBUSTNESS",
            ],
            "factor_attribution_fields": [
                "aggregation_main_effect_positive_supported",
                "horizon_main_effect_positive_supported",
                "interaction_positive_supported",
            ],
            "factor_attribution_null_when_primary_not_confirmed": True,
        },
        label="result states",
    )
    integrity = _mapping(config.get("execution_integrity"), label="execution_integrity")
    if set(integrity) != EXECUTION_INTEGRITY_FIELDS or any(
        integrity[key] is not True for key in EXECUTION_INTEGRITY_FIELDS
    ):
        _fail("execution integrity must contain the exact enabled validity checks")
    _require_exact(
        config.get("server_capsule"),
        {
            "raw_roots_rgb_actions_latents_checkpoints_or_trajectories_allowed": False,
            "required_sections": [
                "provenance",
                "fixed_denominator",
                "cell_aggregates",
                "primary_and_cost_contrasts",
                "factorial_mechanism_contrasts",
                "anonymous_single_head_dispersion",
                "distributed_success_counts",
                "wrong_rule_mechanism",
                "private_diagnostic_aggregates",
                "execution_counts",
                "incidents_and_deviations",
                "result_state",
            ],
        },
        label="server capsule",
    )


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if set(config) != TOP_LEVEL_FIELDS:
        _fail("top-level config fields differ from the frozen scientific contract")
    if config.get("schema") != CONFIG_SCHEMA or config.get("protocol_id") != PROTOCOL_ID:
        _fail("wrong Stage 7B config schema or protocol")
    if config.get("formal_model_result") is not False:
        _fail("source package must not claim a formal model result")
    _validate_upstream_and_fixed(config)
    upstream = _mapping(config.get("upstream"), label="upstream")
    if upstream.get("required_stage7_result_state") != "PARTIAL_CONTROLLER_REPAIR_NO_COMPLETION":
        _fail("Stage 7B must bind the registered partial Stage 7 result")
    if upstream.get("required_stage7_recipe") != "p0__vcost__guarded":
        _fail("Stage 7B must inherit the selected Stage 7 controller")
    _validate_training(config)
    _validate_design(config)
    _validate_factors_and_statistics(config)
    _validate_episode_diagnostics_and_results(config)
    return config


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    value = read_json(path or default_config_path())
    validate_config(value)
    return copy.deepcopy(value)


def scientific_config_sha256(path: str | Path | None = None) -> str:
    return canonical_sha256(load_config(path))


__all__ = [
    "ARM_ROWS",
    "BASE_FAMILIES",
    "CONFIG_SCHEMA",
    "DIAGNOSTIC_CORE_RUNNER_CONTRACT",
    "HEAD_SLOTS",
    "MAPPINGS",
    "PROTOCOL_ID",
    "default_config_path",
    "load_config",
    "scientific_config_sha256",
    "validate_config",
]
