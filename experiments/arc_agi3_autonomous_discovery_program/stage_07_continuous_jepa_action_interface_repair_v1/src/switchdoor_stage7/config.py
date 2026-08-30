"""Load and validate the sole Stage 7 machine-readable scientific fact source."""

from __future__ import annotations

import json
import sysconfig
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from switchdoor_stage4b.config import scientific_config_sha256 as stage4b_config_sha256
from switchdoor_stage6.config import scientific_config_sha256 as stage6_config_sha256

from .contracts import ContractError, canonical_sha256, reject_duplicate_json_keys

PROTOCOL_ID = "switchdoor-stage7-continuous-jepa-action-interface-repair-v1"
DEVELOPMENT_ARM_IDS = (
    "p0__v2__stateless",
    "p0__v2__guarded",
    "p0__vcost__stateless",
    "p0__vcost__guarded",
    "pcont__v2__stateless",
    "pcont__v2__guarded",
    "pcont__vcost__stateless",
    "pcont__vcost__guarded",
)
CONFIRMATION_ARM_IDS = (
    "baseline_true_rule",
    "selected_true_rule",
    "selected_wrong_rule",
)
SELECTION_CRITERION = (
    "maximize_worst_lineage_mean_completed_levels",
    "maximize_worst_lineage_full_episode_completion_rate",
    "minimize_worst_lineage_l2_action_cap_rate",
    "minimize_root_first_mean_penalized_action_cost",
    "minimize_recipe_complexity",
    "lexicographic_arm_id",
)


def _config_path() -> Path:
    source = Path(__file__).resolve().parents[2] / "config" / "experiment.json"
    if source.is_file():
        return source
    return (
        Path(sysconfig.get_path("data"))
        / "share"
        / "switchdoor-stage7"
        / "config"
        / "experiment.json"
    )


def _object(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _array(value: Any, *, label: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError(f"{label} must be an array")
    return value


def _lineages(value: Any, *, count: int, label: str) -> tuple[str, ...]:
    values = tuple(_array(value, label=label))
    if (
        len(values) != count
        or len(set(values)) != count
        or any(not isinstance(item, str) or not item for item in values)
    ):
        raise ContractError(f"{label} must contain {count} unique lineage ids")
    return values  # type: ignore[return-value]


def _positions(value: Any, *, count: int, label: str) -> tuple[int, ...]:
    values = tuple(_array(value, label=label))
    if (
        len(values) != count
        or len(set(values)) != count
        or tuple(sorted(values)) != values
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in values)
    ):
        raise ContractError(f"{label} must contain {count} increasing unique positions")
    return values  # type: ignore[return-value]


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    if (
        value.get("schema") != "switchdoor-stage7-experiment-config-v1"
        or value.get("schema_version") != 1
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("protocol_status") != "FROZEN_DESIGN_NO_FORMAL_RESULT"
        or value.get("machine_fact_source") != "config/experiment.json"
    ):
        raise ContractError("Stage 7 config identity changed")

    upstream = _object(value.get("upstream"), label="upstream")
    stage4b = _object(upstream.get("stage4b"), label="upstream.stage4b")
    stage6 = _object(upstream.get("stage6"), label="upstream.stage6")
    if (
        stage4b.get("protocol_id") != "switchdoor-stage4b-stable-rule-action-jepa-selection-v1"
        or stage4b.get("canonical_config_sha256") != stage4b_config_sha256()
        or stage6.get("protocol_id") != "switchdoor-stage6-continuous-belief-jepa-correction-v1"
        or stage6.get("canonical_config_sha256") != stage6_config_sha256()
        or stage6.get("required_result_state") != "ONLINE_BELIEF_UPDATE_FAILED"
    ):
        raise ContractError("Stage 7 upstream scientific identities changed")

    diagnostic = _object(value.get("stage6_bounded_diagnostic"), label="stage6_bounded_diagnostic")
    diagnostic_counts = _object(
        diagnostic.get("count_definitions"),
        label="stage6_bounded_diagnostic.count_definitions",
    )
    diagnostic_output = _object(diagnostic.get("output"), label="stage6_bounded_diagnostic.output")
    if (
        diagnostic.get("source_protocol_id")
        != "switchdoor-stage6-continuous-belief-jepa-correction-v1"
        or diagnostic.get("required_source_result_state") != "ONLINE_BELIEF_UPDATE_FAILED"
        or diagnostic.get("formal_blocks") != 384
        or diagnostic.get("trajectory_rows") != 1536
        or diagnostic.get("arms")
        != [
            "online_multi_belief_jepa",
            "reader_update_blocked_multi_belief_jepa",
            "reactive_map_jepa",
            "oracle_singleton_jepa",
        ]
        or diagnostic.get("levels") != ["diagnostic", "execution_1", "execution_2"]
        or diagnostic.get("trajectory_rows_per_arm_level") != 384
        or diagnostic.get("decision_denominator")
        != "only_real_steps_with_non_null_decision_receipt"
        or dict(diagnostic_counts)
        != {
            "no_op_action_count": "INTERACT_and_before_RGB_equals_after_RGB",
            "self_loop_action_count": "any_action_and_before_RGB_equals_after_RGB",
            "repeated_state_action_count": (
                "same_before_RGB_and_action_seen_earlier_in_the_same_level"
            ),
            "short_cycle_count": ("non_self_loop_after_RGB_is_in_the_two_most_recent_real_states"),
            "nonprogress_action_count": (
                "nonterminal_exact_remaining_distance_does_not_decrease_or_either_side_"
                "is_unreachable"
            ),
            "actual_choice_divergence_count": (
                "replayed_conditioned_vs_blind_action_changed_is_true"
            ),
        }
        or diagnostic.get("v2_margin")
        != "maximum_minus_second_maximum_of_five_finite_aggregate_action_scores"
        or diagnostic.get("empty_margin_cell_policy") != "fail_closed"
        or dict(diagnostic_output)
        != {"cells": 12, "diagnostic_only": True, "used_for_selection": False}
    ):
        raise ContractError("Stage 6 bounded diagnostic contract changed")

    scope = _object(value.get("scope"), label="scope")
    excluded = set(_array(scope.get("excluded"), label="scope.excluded"))
    if (
        not {
            "qwen_or_any_other_llm",
            "reader_parser_verifier_or_rule_belief",
            "diagnostic_probe_level",
            "public_geometry_router",
            "vjepa_encoder_finetuning",
            "recursive_latent_rollout",
        }
        <= excluded
    ):
        raise ContractError("Stage 7 scope no longer isolates the JEPA action interface")

    population = _object(value.get("population"), label="population")
    d4_policy = (
        "training_uses_all_eight_transforms_development_reuses_bound_stage6_"
        "execution_transforms_confirmation_uses_one_preassigned_exactly_balanced_"
        "transform_pair_per_root"
    )
    training_selector = (
        "scan_positions_0_through_417_and_take_the_first_128_candidates_whose_canonical_"
        "L2_L3_pair_has_not_appeared_at_any_earlier_stream_position"
    )
    training_enumeration = (
        "all_publicly_reachable_nonterminal_states_for_both_levels_and_both_typed_rules_"
        "then_all_five_actions"
    )
    if (
        population.get("independent_unit") != "canonical_L2_L3_composite_root"
        or population.get("source_registry_roots") != 288
        or population.get("levels") != ["L2", "L3"]
        or population.get("mapping_twins") != ["same_color", "cross_color"]
        or population.get("typed_rules") != ["SAME_COLOR", "CROSS_COLOR"]
        or population.get("action_order")
        != ["MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT"]
        or population.get("d4_assignment_seed") != 2026090101
        or population.get("d4_transforms_per_level") != 8
        or population.get("d4_policy") != d4_policy
    ):
        raise ContractError("Stage 7 population common contract changed")

    training_population = _object(population.get("training"), label="population.training")
    training_positions = _positions(
        training_population.get("selected_source_candidate_positions"),
        count=128,
        label="population.training.selected_source_candidate_positions",
    )
    if (
        training_population.get("role") != "historical_training_only"
        or training_population.get("source_stream_positions") != "zero_based"
        or training_population.get("source_stream_stop_position_exclusive") != 418
        or training_population.get("selector") != training_selector
        or training_population.get("roots") != 128
        or training_population.get("levels") != ["L2", "L3"]
        or training_positions[-1] >= 418
        or training_population.get("enumeration") != training_enumeration
        or training_population.get("visual_transforms")
        != "all_eight_D4_transforms_with_action_remapping"
        or training_population.get("labels_may_use_private_exact_solver_offline") is not True
        or training_population.get("learned_inference_may_use_private_labels") is not False
    ):
        raise ContractError("Stage 7 training population changed")

    development = _object(population.get("development"), label="population.development")
    development_lineages = _lineages(
        development.get("lineages"), count=6, label="population.development.lineages"
    )
    development_specs = tuple(
        _object(row, label="population.development.lineage_specs[]")
        for row in _array(
            development.get("lineage_specs"), label="population.development.lineage_specs"
        )
    )
    development_positions = _positions(
        development.get("source_candidate_positions"),
        count=64,
        label="population.development.source_candidate_positions",
    )
    development_pcont_seeds = tuple(row.get("p_cont_order_seed") for row in development_specs)
    development_vcost_seeds = tuple(row.get("v_cost_order_seed") for row in development_specs)
    if (
        development.get("role") != "exposed_selection_only"
        or development.get("roots") != 64
        or development.get("levels") != ["L2", "L3"]
        or development.get("mapping_twins") != ["same_color", "cross_color"]
        or development.get("factorial_cells") != 8
        or development.get("episode_rows") != 6144
        or development.get("may_support_formal_claim") is not False
        or tuple(str(row.get("lineage_id")) for row in development_specs) != development_lineages
        or development_positions[-1] != 562
        or any(
            set(row) != {"lineage_id", "p_cont_order_seed", "v_cost_order_seed"}
            for row in development_specs
        )
        or len(set(development_pcont_seeds)) != 6
        or any(
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
            for seed in development_pcont_seeds
        )
        or len(development_vcost_seeds) != 6
        or len(set(development_vcost_seeds)) != 6
        or any(
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
            for seed in development_vcost_seeds
        )
    ):
        raise ContractError("Stage 7 exposed development panel changed")

    confirmation = _object(population.get("confirmation"), label="population.confirmation")
    confirmation_specs = tuple(
        _object(row, label="population.confirmation.lineages[]")
        for row in _array(
            confirmation.get("lineages"),
            label="population.confirmation.lineages",
        )
    )
    confirmation_lineages = tuple(str(row.get("lineage_id")) for row in confirmation_specs)
    confirmation_base_lineages = tuple(
        str(row.get("base_lineage_id")) for row in confirmation_specs
    )
    confirmation_pcont_seeds = tuple(
        row.get("reserved_p_cont_order_seed") for row in confirmation_specs
    )
    confirmation_vcost_seeds = tuple(
        row.get("reserved_v_cost_order_seed") for row in confirmation_specs
    )
    confirmation_selector = (
        "after_selection_lock_generate_64_new_L2_and_64_new_L3_canonical_D4_orbits_then_"
        "pair_by_registered_index"
    )
    if (
        confirmation.get("role") != "fresh_unseen_topology_locked_confirmation"
        or confirmation.get("source")
        != "post_lock_audited_wall_mutation_generator_excluding_every_historical_L2_and_L3_D4_orbit"
        or confirmation.get("selector") != confirmation_selector
        or confirmation.get("topology_generation_seed") != 2026090151
        or confirmation.get("post_lock_derivation")
        != (
            "domain_separate_the_registered_seed_with_selection_lock_sha256_before_"
            "generating_or_ordering_any_confirmation_topology"
        )
        or confirmation.get("candidate_topologies_filtered_or_ranked_by_model_score") is not False
        or confirmation.get("selection_lock_digest_used_only_as_preregistered_rng_domain")
        is not True
        or confirmation.get("generated_L2_canonical_orbits") != 64
        or confirmation.get("generated_L3_canonical_orbits") != 64
        or confirmation.get("historical_L2_L3_orbit_union_excluded") is not True
        or confirmation.get("pairing") != "pair_L2_and_L3_canonical_orbits_by_index_zero_through_63"
        or confirmation.get("roots") != 64
        or confirmation.get("levels") != ["L2", "L3"]
        or confirmation.get("root_generation_must_begin_after_selection_lock") is not True
        or confirmation.get("mapping_twins") != ["same_color", "cross_color"]
        or confirmation.get("arms") != list(CONFIRMATION_ARM_IDS)
        or confirmation.get("episode_rows") != 1152
        or confirmation.get("may_select_recipe") is not False
        or len(confirmation_lineages) != 3
        or len(set(confirmation_lineages)) != 3
        or any(not lineage for lineage in confirmation_lineages)
        or len(set(confirmation_base_lineages)) != 3
        or not set(confirmation_base_lineages) <= set(development_lineages)
        or any(
            set(row)
            != {
                "lineage_id",
                "base_lineage_id",
                "reserved_p_cont_order_seed",
                "reserved_v_cost_order_seed",
            }
            for row in confirmation_specs
        )
        or len(set(confirmation_pcont_seeds)) != 3
        or len(set(confirmation_vcost_seeds)) != 3
        or any(
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
            for seed in (*confirmation_pcont_seeds, *confirmation_vcost_seeds)
        )
        or len(
            set(
                (
                    *development_pcont_seeds,
                    *development_vcost_seeds,
                    *confirmation_pcont_seeds,
                    *confirmation_vcost_seeds,
                )
            )
        )
        != 18
    ):
        raise ContractError("Stage 7 confirmation panel changed")

    factors = _object(value.get("factors"), label="factors")
    if dict(factors) != {
        "predictor": ["p_old", "p_cont"],
        "readout": ["v2", "v_cost"],
        "controller": ["stateless", "g_guard"],
    }:
        raise ContractError("Stage 7 2x2x2 factor roster changed")
    recipes = tuple(_array(value.get("recipes"), label="recipes"))
    if (
        len(recipes) != 8
        or tuple(str(row.get("arm_id")) for row in recipes if isinstance(row, Mapping))
        != DEVELOPMENT_ARM_IDS
    ):
        raise ContractError("Stage 7 development recipe roster changed")

    predictors = _object(value.get("predictors"), label="predictors")
    p_old = _object(predictors.get("p_old"), label="predictors.p_old")
    p_cont = _object(predictors.get("p_cont"), label="predictors.p_cont")
    if (
        dict(p_old)
        != {
            "source": "bound_stage4b_P0_stage4_broadcast_weighted_mse_checkpoint",
            "frozen": True,
            "optimizer_updates": 0,
        }
        or p_cont.get("architecture") != "inherit_p_old_exactly"
        or p_cont.get("initialization") != "warm_start_from_the_matching_bound_p_old_checkpoint"
        or p_cont.get("input_allowlist")
        != [
            "current_real_RGB_vjepa_latent",
            "candidate_action",
            "typed_rule_condition",
        ]
        or p_cont.get("output") != "one_step_predicted_successor_vjepa_latent"
        or p_cont.get("training_population") != "population.training"
        or p_cont.get("sampler")
        != {
            "cell_factors": ["level", "typed_rule", "candidate_action", "transition_type"],
            "cell_factor_values": {
                "level": ["L2", "L3"],
                "typed_rule": [0, 1],
                "candidate_action": [0, 1, 2, 3, 4],
                "transition_type": [
                    "terminal",
                    "self_loop",
                    "progress",
                    "neutral",
                    "regress",
                    "dead_end",
                ],
            },
            "nonempty_cell_selection": "equal_probability_with_replacement",
            "within_cell_selection": (
                "uniform_over_registered_root_transform_state_rows_with_replacement"
            ),
            "empty_cells": "omit_and_record_without_fabricating_rows",
        }
        or p_cont.get("transition_types_in_precedence_order")
        != ["terminal", "self_loop", "progress", "neutral", "regress", "dead_end"]
        or p_cont.get("empty_sampler_cells") != "omit_and_record_without_fabricating_rows"
        or p_cont.get("loss") != "inherit_p_old_absolute_residual_mse"
        or p_cont.get("optimizer_recipe") != "inherit_matching_p_old_recipe"
        or p_cont.get("optimizer_update_budget")
        != "exactly_match_the_original_optimizer_update_count_in_the_bound_p_old_training_receipt"
        or p_cont.get("checkpoint_choice") != "registered_final_update_only"
        or p_cont.get("best_seed_or_checkpoint_selection") is not False
    ):
        raise ContractError("Stage 7 predictor architecture or training contract changed")

    episode = _object(value.get("episode_contract"), label="episode_contract")
    action_cap = _object(episode.get("action_cap"), label="episode_contract.action_cap")
    if (
        episode.get("sequential_levels") != "L2_then_registered_inter_level_reset_then_L3"
        or episode.get("decision_scope") != "every_nonterminal_real_state"
        or episode.get("candidate_actions_per_decision") != 5
        or episode.get("public_geometry_router") is not False
        or episode.get("recursive_predicted_latent_rollout") is not False
        or episode.get("prediction_can_become_observation_or_history") is not False
        or episode.get("model_output_failure_policy")
        != "use_action_index_zero_MOVE_UP_and_keep_in_fixed_denominator"
        or episode.get("model_output_failure_fallback_action_index") != 0
        or episode.get("performance_based_early_stop") is not False
        or action_cap.get("multiplier") != 3
        or action_cap.get("all_levels_attempted_even_if_an_earlier_level_hits_cap") is not True
        or action_cap.get("inter_level_transition_after_cap")
        != "registered_reset_to_next_level_without_carrying_guard_history"
        or action_cap.get("completed_level_penalty") != "actual_executed_primitive_action_count"
        or action_cap.get("capped_level_penalty") != "registered_action_cap"
        or action_cap.get("episode_penalty") != "sum_of_L2_and_L3_level_penalties"
        or action_cap.get("private_oracle_used_only_for_offline_labels_caps_and_scoring")
        is not True
    ):
        raise ContractError("Stage 7 continuous episode contract changed")

    training = _object(value.get("training"), label="training")
    optimizer_contract = _object(
        training.get("optimizer_contract"), label="training.optimizer_contract"
    )
    if (
        training.get("vjepa_encoder_updates") != 0
        or training.get("effective_examples_per_optimizer_update") != 128
        or dict(optimizer_contract)
        != {
            "optimizer": "AdamW",
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "amsgrad": False,
            "maximize": False,
            "gradient_clip": 1.0,
            "scheduler": "constant",
        }
        or training.get("server_may_adapt_microbatch_and_accumulation_but_not_effective_batch")
        is not True
        or training.get("job_rng_contract")
        != (
            "registered_order_seed_controls_model_initialization_sampling_"
            "and_all_training_randomness"
        )
        or training.get("job_execution_isolation")
        != "one_registered_training_job_per_worker_process_seeded_before_model_construction"
        or training.get("development_p_cont_jobs") != 6
        or training.get("development_v_cost_jobs") != 6
        or training.get(
            "development_v_cost_jobs_consume_matching_lineage_real_p_old_and_p_cont_latents"
        )
        is not True
        or training.get("confirmation_training_begins_after_selection_lock") is not True
        or training.get(
            "confirmation_v_cost_requires_reserved_p_cont_latents_even_when_selected_predictor_is_p_old"
        )
        is not True
        or training.get("auxiliary_p_cont_is_not_deployed_unless_selected_predictor_is_p_cont")
        is not True
        or training.get("no_model_or_checkpoint_selected_by_confirmation_performance") is not True
        or training.get("performance_based_early_stop") is not False
    ):
        raise ContractError("Stage 7 training budget or isolation changed")

    readouts = _object(value.get("readouts"), label="readouts")
    v2 = _object(readouts.get("v2"), label="readouts.v2")
    v_cost = _object(readouts.get("v_cost"), label="readouts.v_cost")
    v_cost_target = (
        "zero_for_terminal_else_exact_shortest_remaining_cost_else_registered_level_cap_"
        "for_dead_end"
    )
    v_cost_identifiability = (
        "the_same_successor_visual_latent_can_have_different_remaining_cost_under_same_"
        "color_and_cross_color"
    )
    if (
        dict(v2)
        != {
            "source": "bound_stage4b_V2_five_action_listwise_ce_checkpoint",
            "score_orientation": "higher_is_better",
            "frozen": True,
            "optimizer_updates": 0,
        }
        or v_cost.get("architecture")
        != "v2_state_adapter_and_scalar_head_plus_zero_effect_initialized_typed_rule_condition"
        or v_cost.get("initialization")
        != "warm_start_matching_v2_state_adapter_and_scalar_head_then_add_a_zero_effect_rule_branch"
        or v_cost.get("input_allowlist")
        != [
            "one_real_or_one_step_predicted_successor_vjepa_latent",
            "typed_rule_condition",
        ]
        or v_cost.get("output") != "predicted_remaining_penalized_primitive_action_cost"
        or v_cost.get("score_orientation") != "lower_is_better"
        or v_cost.get("successor_latent_sources") != ["real", "p0_predicted", "pcont_predicted"]
        or v_cost.get("sampler")
        != {
            "cell_factors": ["level", "typed_rule", "successor_latent_source"],
            "cell_factor_values": {
                "level": ["L2", "L3"],
                "typed_rule": [0, 1],
                "successor_latent_source": ["real", "p0_predicted", "pcont_predicted"],
            },
            "nonempty_cell_selection": "equal_probability_with_replacement",
            "within_cell_selection": (
                "uniform_over_registered_root_transform_state_rows_with_replacement"
            ),
            "action_handling": (
                "all_five_actions_from_one_state_and_latent_source_remain_one_listwise_cell"
            ),
            "empty_cells": "omit_and_record_without_fabricating_rows",
        }
        or v_cost.get("target") != v_cost_target
        or v_cost.get("optimizer_update_budget")
        != "exactly_match_the_original_optimizer_update_count_in_the_bound_v2_training_receipt"
        or v_cost.get("checkpoint_choice") != "registered_final_update_only"
        or v_cost.get("identifiability_reason") != v_cost_identifiability
        or v_cost.get("may_receive_action_current_or_private_state_at_inference") is not False
        or v_cost.get("best_seed_or_checkpoint_selection") is not False
    ):
        raise ContractError("Stage 7 readout architecture or typed-rule interface changed")
    pointwise = _object(v_cost.get("pointwise_loss"), label="readouts.v_cost.pointwise_loss")
    listwise = _object(v_cost.get("listwise_loss"), label="readouts.v_cost.listwise_loss")
    if dict(pointwise) != {"name": "SmoothL1Loss", "beta": 1.0, "weight": 1.0} or dict(
        listwise
    ) != {
        "name": "soft_cross_entropy_over_negative_predicted_costs",
        "target": "uniform_probability_over_all_minimum_target_cost_actions",
        "temperature": 1.0,
        "weight": 1.0,
    }:
        raise ContractError("Stage 7 V-cost training loss changed")

    selection = _object(value.get("development"), label="development")
    if (
        selection.get("all_factorial_cells_must_complete") is not True
        or selection.get("selection_criterion") != list(SELECTION_CRITERION)
        or selection.get("selection_lock_binds")
        != [
            "selected_arm_id",
            "complete_development_score_sha256",
            "development_roster_sha256",
            "training_receipt_sha256_set",
            "development_checkpoint_stack_manifest_sha256",
            "development_execution_audit_sha256",
            "development_execution_source_receipt_sha256",
            "development_population_manifest_sha256",
            "stage4b_qualified_capsule_sha256",
            "stage6_formal_score_sha256",
            "scientific_freeze_sha256",
            "scientific_config_sha256",
            "source_revision",
        ]
        or selection.get("confirmation_data_may_be_materialized_before_selection_lock") is not False
    ):
        raise ContractError("Stage 7 development selection contract changed")

    confirm_design = _object(value.get("confirmation"), label="confirmation")
    confirm_arms = _object(confirm_design.get("arms"), label="confirmation.arms")
    if (
        dict(confirm_arms)
        != {
            "baseline_true_rule": {
                "recipe": "p0__v2__stateless",
                "typed_rule": "evaluator_supplied_true_rule",
            },
            "selected_true_rule": {
                "recipe": "selection_lock.selected_arm_id",
                "typed_rule": "evaluator_supplied_true_rule",
            },
            "selected_wrong_rule": {
                "recipe": "selection_lock.selected_arm_id",
                "typed_rule": "deterministic_complement_of_evaluator_true_rule",
            },
        }
        or confirm_design.get("selected_true_and_wrong_checkpoint_stack_identical") is not True
        or confirm_design.get("all_arms_must_complete") is not True
        or confirm_design.get("wrong_rule_is_a_control_not_a_reader_error") is not True
    ):
        raise ContractError("Stage 7 confirmation arm contract changed")

    statistics = _object(value.get("statistics"), label="statistics")
    bootstrap = _object(statistics.get("bootstrap"), label="statistics.bootstrap")
    if (
        statistics.get("independent_unit") != "canonical_L2_L3_composite_root"
        or statistics.get("primary_contrast")
        != "baseline_true_rule_cost_minus_selected_true_rule_cost"
        or statistics.get("mechanism_contrast")
        != "selected_wrong_rule_cost_minus_selected_true_rule_cost"
        or statistics.get("no_pseudoreplication") is not True
        or bootstrap.get("method") != "root_first_paired_percentile"
        or bootstrap.get("draws") != 10000
        or bootstrap.get("seed") != 2026090104
        or bootstrap.get("confidence_level") != 0.95
    ):
        raise ContractError("Stage 7 statistical contract changed")

    qualification = _object(value.get("qualification"), label="qualification")
    if dict(qualification) != {
        "fixed_denominator_complete": True,
        "primary_estimate_gt": 0.0,
        "primary_ci_lower_gt": 0.0,
        "positive_primary_lineage_count": 3,
        "distributed_success_min_distinct_roots": 2,
        "distributed_success_min_distinct_lineages": 2,
        "l2_cap_reduction_estimate_gt": 0.0,
        "l2_cap_reduction_ci_lower_gt": 0.0,
        "mechanism_estimate_gt": 0.0,
        "mechanism_ci_lower_gt": 0.0,
        "percentage_success_threshold": None,
        "performance_rules_are_result_classification_not_execution_gates": True,
    }:
        raise ContractError("Stage 7 result qualification contract changed")

    result_states = _object(value.get("result_states"), label="result_states")
    if result_states.get("precedence") != [
        "INVALID_EXECUTION_CONTRACT",
        "VALID_NO_CONTROLLER_REPAIR",
        "VALID_INCONCLUSIVE_CONTROLLER_REPAIR",
        "UNSTABLE_CONTROLLER_REPAIR",
        "PARTIAL_CONTROLLER_REPAIR_NO_COMPLETION",
        "RULE_INSENSITIVE_CONTROLLER_REPAIR",
        "QUALIFIED_CONTINUOUS_JEPA_CONTROLLER",
    ]:
        raise ContractError("Stage 7 result-state precedence changed")
    execution = _object(value.get("execution_integrity"), label="execution_integrity")
    if dict(execution) != {
        "claim_before_first_model_call": True,
        "only_unique_first_final_artifact_is_scoreable": True,
        "resume_must_reuse_existing_first_final_artifact": True,
        "one_independent_engine_clone_per_arm": True,
        "raw_steps_replayed_against_exact_environment": True,
        "aggregate_episode_rows_recomputed_not_trusted": True,
    }:
        raise ContractError("Stage 7 first-result or exact-replay integrity contract changed")

    return_boundary = _object(value.get("return_boundary"), label="return_boundary")
    if dict(return_boundary) != {
        "server_keeps_raw": [
            "root_ids_and_source_positions",
            "RGB_frames_and_latents",
            "state_graphs_and_exact_paths",
            "per_action_trajectories_and_logits",
            "checkpoints_and_training_logs",
            "bootstrap_draws",
            "absolute_paths_and_machine_identity",
        ],
        "may_return": [
            "scorer_generated_development_capsule",
            "scorer_generated_confirmation_capsule",
            "capsule_sha256_values",
            "one_sentence_runtime_summary",
            "scientific_deviation_and_infrastructure_incident_counts",
        ],
    }:
        raise ContractError("Stage 7 restricted return boundary changed")
    claim_boundary = _object(value.get("claim_boundary"), label="claim_boundary")
    expected_support = (
        "the_locked_repaired_one_step_jepa_action_interface_reduces_two_level_cost_relative_"
        "to_the_concurrent_p0_v2_stateless_interface_on_the_registered_fresh_closed_two_rule_"
        "switchdoor_population_and_is_sensitive_to_the_supplied_rule"
    )
    if claim_boundary.get("supports_if_qualified") != expected_support or claim_boundary.get(
        "does_not_support"
    ) != [
        "reader_or_llm_capability",
        "belief_correction_or_active_rule_discovery",
        "causal_attribution_to_one_factor_after_recipe_selection",
        "recursive_latent_planning",
        "vjepa_representation_learning",
        "open_rule_generalization",
        "other_environments_or_general_arc_agi3_capability",
    ]:
        raise ContractError("Stage 7 claim boundary changed")
    return dict(value)


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    try:
        value = json.loads(
            _config_path().read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError("cannot load Stage 7 scientific config") from exc
    if not isinstance(value, Mapping):
        raise ContractError("Stage 7 config must be one object")
    return validate_config(value)


def scientific_config_sha256() -> str:
    return canonical_sha256(load_config())


__all__ = [
    "CONFIRMATION_ARM_IDS",
    "DEVELOPMENT_ARM_IDS",
    "PROTOCOL_ID",
    "SELECTION_CRITERION",
    "load_config",
    "scientific_config_sha256",
    "validate_config",
]
