"""Load and validate the single machine-readable A/B scientific contract."""

from __future__ import annotations

import hashlib
import json
import sysconfig
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .contracts import ContractError

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_CONFIG_PATH = PACKAGE_ROOT / "config" / "experiment.json"
_INSTALLED_CONFIG_PATH = (
    Path(sysconfig.get_path("data"))
    / "share"
    / "switchdoor-single-task-ab"
    / "config"
    / "experiment.json"
)
DEFAULT_CONFIG_PATH = (
    _SOURCE_CONFIG_PATH if _SOURCE_CONFIG_PATH.is_file() else _INSTALLED_CONFIG_PATH
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _sequence(value: Any, *, label: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError(f"{label} must be an array")
    return value


def _plain_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{label} must be an integer")
    return value


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    if _plain_int(value.get("schema_version"), label="schema_version") != 1:
        raise ContractError("schema_version must equal 1")
    if value.get("protocol_family_id") != "switchdoor-single-task-closed-loop-v1":
        raise ContractError("protocol_family_id changed")
    if value.get("machine_fact_source") != "config/experiment.json":
        raise ContractError("experiment.json must remain the machine fact source")

    separation = _mapping(value.get("protocol_separation"), label="protocol_separation")
    if separation.get("joint_training") is not False:
        raise ContractError("experiments A and B must not be jointly trained")
    if separation.get("protocol_c_in_this_package") is not False:
        raise ContractError("learned integration protocol C is outside this package")
    if separation.get("cross_protocol_checkpoint_dependency") is not False:
        raise ContractError("A and B may not depend on each other's checkpoints")

    shared = _mapping(value.get("shared_scientific_contract"), label="shared contract")
    if shared.get("environment_protocol_id") != "switchdoor-three-level-canonical-topology-v2":
        raise ContractError("environment protocol ID changed")
    if shared.get("level_grid_sizes") != [7, 7, 11]:
        raise ContractError("level sizes must remain 7, 7, 11")
    if shared.get("levels_per_episode") != 3:
        raise ContractError("Experiment A must retain exactly three levels")
    if shared.get("door_response") != "open_only":
        raise ContractError("door response must remain open_only")
    if shared.get("hidden_rule_values") != ["SAME_COLOR", "CROSS_COLOR"]:
        raise ContractError("hidden rule values changed")
    if shared.get("actions") != [
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    ]:
        raise ContractError("registered action order changed")
    if shared.get("model_visible_observation_fields") != [
        "rgb_frame",
        "available_actions",
        "status",
        "previous_action",
    ]:
        raise ContractError("public observation firewall changed")
    if shared.get("independent_unit") != "canonical_base_root":
        raise ContractError("canonical base root must remain the independent unit")
    split_roots = _mapping(shared.get("split_roots"), label="split_roots")
    if split_roots != {"train": 128, "development": 32, "confirmation": 128}:
        raise ContractError("registered root split sizes changed")
    if shared.get("split_grouping") != [
        "canonical_base_root",
        "all_same_cross_twins",
        "all_D4_orbit_members",
        "all_history_instances_derived_from_each_canonical_base_root",
        "all_transition_query_instances_derived_from_each_canonical_base_root",
    ]:
        raise ContractError("registered root-derived split grouping changed")
    if shared.get("split_grouping_scope_note") != (
        "Root-derived instances never cross splits, but identical model-visible Reader prompt "
        "values intentionally recur across splits and are not held-out statistical units."
    ):
        raise ContractError("Reader prompt overlap claim boundary changed")
    seeds = tuple(
        _plain_int(seed, label="model_seed")
        for seed in _sequence(shared.get("model_seeds"), label="model_seeds")
    )
    if seeds != (0, 1, 2):
        raise ContractError("registered model seeds changed")
    if shared.get("statistical_n") != "number_of_confirmation_canonical_base_roots":
        raise ContractError("Experiment A statistical n changed")
    if shared.get("confirmation_runs") != 1:
        raise ContractError("confirmation must be exposed exactly once")
    randomization = _mapping(shared.get("randomization"), label="randomization")
    for key in (
        "topology_generation_seed",
        "split_assignment_seed",
        "confirmation_d4_seed",
        "arm_run_order_seed",
        "bootstrap_seed",
    ):
        _plain_int(randomization.get(key), label=key)
    if randomization.get("run_order_block") != "canonical_base_root_by_model_seed":
        raise ContractError("Experiment A run-order block changed")
    cap = _mapping(shared.get("action_cap"), label="action_cap")
    if cap.get("policy") != "per_root_level_three_times_private_oracle_shortest_length":
        raise ContractError("action-cap policy changed")
    if cap.get("multiplier") != 3 or cap.get("private_oracle_used_for_scoring_only") is not True:
        raise ContractError("action-cap multiplier or information boundary changed")
    denominator = _mapping(shared.get("fixed_denominator"), label="fixed_denominator")
    if denominator.get("semantic_retries") != 0:
        raise ContractError("semantic retries must remain zero")
    if denominator.get("infrastructure_retry_policy") != (
        "repeat_only_the_identical_registered_request_and_record_the_incident"
    ):
        raise ContractError("infrastructure retry policy changed")
    if not all(
        denominator.get(field) is True
        for field in (
            "include_model_format_errors",
            "include_illegal_or_missing_actions",
            "include_timeouts",
            "include_episode_failures",
        )
    ):
        raise ContractError("registered failures must remain in the denominator")
    confirmation = _mapping(shared.get("confirmation_policy"), label="confirmation policy")
    if confirmation != {
        "expose_after_all_bindings_frozen": True,
        "retune_after_exposure": False,
        "selective_rerun": False,
        "performance_based_early_stop": False,
    }:
        raise ContractError("confirmation exposure policy changed")

    typed_schema = _mapping(value.get("typed_rule_schema"), label="typed rule schema")
    if typed_schema != {
        "mapping_values": ["SAME_COLOR", "CROSS_COLOR", "UNKNOWN"],
        "required_fields": [
            "mapping",
            "supporting_event_ids",
            "contradicting_event_ids",
        ],
        "belief_evidence_source": "real_observation_events_verified_from_the_fact_ledger_only",
        "predicted_successor_can_update_belief": False,
    }:
        raise ContractError("typed rule or factual-belief contract changed")

    protocols = _mapping(value.get("protocols"), label="protocols")
    protocol_a = _mapping(protocols.get("A"), label="protocol A")
    if protocol_a.get("trained_module") != "typed_rule_reader_lora":
        raise ContractError("only the Reader LoRA may train in experiment A")
    if protocol_a.get("nontrained_modules") != [
        "public_RGB_event_extractor",
        "fact_ledger",
        "event_verifier",
        "belief_updater",
        "typed_rule_compiler",
        "exact_rule_branch_dynamics",
        "fixed_receding_horizon_planner",
    ]:
        raise ContractError("Experiment A fixed-module boundary changed")
    if protocol_a.get("reader_input") != (
        "registered_fact_ledger_derived_only_from_the_public_RGB_action_status_history_prefix"
    ):
        raise ContractError("experiment A Reader input boundary changed")
    if protocol_a.get("reader_output") != "typed_rule_schema":
        raise ContractError("experiment A Reader output schema changed")
    if protocol_a.get("l1_discovery_policy") != (
        "all_arms_must_reach_and_interact_with_the_red_switch_before_any_direct_goal_plan"
    ):
        raise ContractError("experiment A L1 discovery policy changed")
    if protocol_a.get("reader_query_schedule") != {
        "levels": ["L1"],
        "points": ["L1_initial", "after_each_L1_INTERACT"],
        "downstream_reader_calls": False,
        "formal_episode_unique_prompt_signatures_per_split": 9,
        "formal_episode_calls_per_learned_arm_cell": 2,
        "formal_episode_signatures_must_be_subset_of_registered_train_signatures": True,
    }:
        raise ContractError("experiment A Reader query schedule changed")
    if protocol_a.get("reader_evaluation_scope") != (
        "finite_registered_public_event_prompt_functional_fit_not_held_out_history_or_root_generalization"
    ):
        raise ContractError("experiment A Reader evaluation scope changed")
    if protocol_a.get("reader_prompt_signature_census") != {
        "unique_prompt_signatures_per_split": 10,
        "unique_prompt_signatures_by_view": {
            "pre_evidence_unknown": 1,
            "noop_unknown": 1,
            "same_color_informative": 4,
            "cross_color_informative": 4,
        },
        "unique_history_swap_pairs": 4,
        "train_development_overlap": 10,
        "train_confirmation_overlap": 10,
        "development_confirmation_overlap": 10,
        "analysis_unit": "unique_model_visible_prompt_signature_nested_within_model_seed",
        "sampling_interval": "none_finite_functional_census",
    }:
        raise ContractError("experiment A Reader prompt-signature census changed")
    if protocol_a.get("reader_training_examples_per_train_root") != {
        "pre_evidence_unknown": 1,
        "noop_unknown": 1,
        "same_color_informative": 1,
        "cross_color_informative": 1,
    }:
        raise ContractError("experiment A Reader training views changed")
    if protocol_a.get("reader_decoding") != {
        "temperature": 0,
        "max_new_tokens": 128,
        "wall_clock_timeout_seconds": 120,
        "semantic_retries": 0,
    }:
        raise ContractError("experiment A Reader decoding contract changed")
    arms_a = [
        row.get("arm_id")
        for row in _sequence(protocol_a.get("full_episode_arms"), label="A arms")
        if isinstance(row, Mapping)
    ]
    if arms_a != ["full_carry", "level_reset", "oracle_rule"]:
        raise ContractError("experiment A arms changed")
    assays_a = [
        row.get("assay_id")
        for row in _sequence(protocol_a.get("paired_assays"), label="A assays")
        if isinstance(row, Mapping)
    ]
    if assays_a != ["history_swap", "typed_rule_flip"]:
        raise ContractError("experiment A assays changed")
    recipe_a = _mapping(protocol_a.get("training_recipe"), label="A training recipe")
    expected_a = {
        "base_model_id": "Qwen/Qwen3.5-9B",
        "epochs": 3,
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "learning_rate": 0.0002,
        "optimizer": "AdamW",
        "weight_decay": 0.0,
        "lr_scheduler": "constant",
        "gradient_clip": 1.0,
        "max_sequence_length": 1024,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "checkpoint": "fixed_final_epoch",
    }
    if recipe_a != expected_a:
        raise ContractError("experiment A training recipe changed")
    primary_a = _mapping(protocol_a.get("primary_metric"), label="A primary metric")
    if primary_a != {
        "metric_id": "l2_l3_oracle_normalized_penalized_action_cost",
        "per_level": "actual_actions_divided_by_oracle_actions_if_completed_else_action_cap_divided_by_oracle_actions",
        "per_episode": "mean_of_L2_and_L3_per_level_costs",
        "primary_contrast": "level_reset_minus_full_carry",
        "beneficial_direction": "greater_than_zero",
    }:
        raise ContractError("experiment A primary metric changed")
    if protocol_a.get("mechanism_metrics") != [
        "informative_prefix_rule_exact",
        "pre_evidence_unknown_exact",
        "noop_unknown_exact",
        "history_swap_aligned_belief_flip",
        "typed_rule_flip_aligned_door_effect_flip",
        "typed_rule_flip_aligned_first_functional_switch_flip",
        "three_level_completion",
        "invalid_output_rate",
        "timeout_rate",
        "recovery_after_rejected_reader_proposal",
    ]:
        raise ContractError("experiment A mechanism metrics changed")

    protocol_b = _mapping(protocols.get("B"), label="protocol B")
    if (
        protocol_b.get("trained_module") != "tiny_effect_predictor"
        or protocol_b.get("reader_present") is not False
    ):
        raise ContractError("experiment B must train only the tiny predictor with no Reader")
    if protocol_b.get("rule_source") != "oracle_typed_rule":
        raise ContractError("experiment B rule source must remain oracle typed rule")
    if protocol_b.get("joint_training_with_protocol_a") is not False:
        raise ContractError("experiment B cannot be jointly trained with A")
    if protocol_b.get("predictor_input") != [
        "agent_on_switch_color_from_frozen_public_RGB_parser",
        "red_and_blue_door_open_bits_from_frozen_public_RGB_parser",
        "candidate_action",
        "oracle_typed_rule_channel",
    ]:
        raise ContractError("experiment B input boundary changed")
    if protocol_b.get("rule_blind_input") != (
        "identical_width_input_with_the_typed_rule_channel_replaced_by_the_registered_all_zero_mask"
    ):
        raise ContractError("experiment B rule-blind intervention changed")
    if protocol_b.get("effect_output_schema") != ["NO_CHANGE", "OPEN_RED", "OPEN_BLUE"]:
        raise ContractError("experiment B effect output schema changed")
    arms_b = [
        row.get("arm_id")
        for row in _sequence(protocol_b.get("arms"), label="B arms")
        if isinstance(row, Mapping)
    ]
    if arms_b != ["rule_conditioned", "rule_blind", "exact_next"]:
        raise ContractError("experiment B arms changed")
    if protocol_b.get("finite_semantic_cells") != 120:
        raise ContractError("experiment B must retain the complete 120-cell semantic table")
    if protocol_b.get("finite_semantic_factors") != {
        "switch_color": 3,
        "door_open_state": 4,
        "candidate_action": 5,
        "typed_rule": 2,
    }:
        raise ContractError("experiment B semantic factors changed")
    if protocol_b.get("rule_sensitive_paired_cells") != 6:
        raise ContractError("experiment B informative-pair denominator changed")
    if protocol_b.get("capacity_matching") != (
        "rule_conditioned_and_rule_blind_use_the_same_architecture_parameter_count_training_rows_optimizer_budget_and_seeded_initialization"
    ):
        raise ContractError("experiment B capacity-matching contract changed")
    if protocol_b.get("evaluation_scope") != (
        "complete_registered_finite_semantic_table_functional_fit_not_held_out_visual_or_topology_generalization"
    ):
        raise ContractError("experiment B evaluation scope changed")
    recipe_b = _mapping(protocol_b.get("training_recipe"), label="B training recipe")
    expected_b = {
        "architecture": "two_hidden_layer_relu_mlp",
        "hidden_width": 32,
        "epochs": 600,
        "batching": "full_120_cell_table",
        "optimizer": "Adam",
        "learning_rate": 0.03,
        "weight_decay": 0.0,
        "class_balanced_cross_entropy": True,
        "checkpoint": "fixed_final_epoch",
    }
    if recipe_b != expected_b:
        raise ContractError("experiment B training recipe changed")
    if protocol_b.get("primary_metric") != {
        "metric_id": "complete_finite_table_door_effect_exact",
        "primary_contrast": "rule_conditioned_minus_rule_blind",
        "beneficial_direction": "greater_than_zero",
    }:
        raise ContractError("experiment B primary metric changed")
    if protocol_b.get("mechanism_metrics") != [
        "typed_rule_flip_aligned_effect_flip",
        "rule_insensitive_cell_consistency",
        "same_parameter_count",
        "exact_next_full_table_exact",
    ]:
        raise ContractError("experiment B mechanism metrics changed")

    selection = _mapping(value.get("training_and_selection"), label="training_and_selection")
    if selection.get("one_registered_recipe_per_trained_module") is not True:
        raise ContractError("one registered recipe per trained module is required")
    if selection.get("large_hyperparameter_sweep") is not False:
        raise ContractError("large hyperparameter sweeps are outside this package")
    if selection.get("development_use") != "interface_and_recipe_qualification_only":
        raise ContractError("development may only qualify the registered interface/recipe")
    if selection.get("checkpoint_policy") != (
        "fixed_final_registered_epoch_for_every_seed_no_best_epoch_or_seed_selection"
    ):
        raise ContractError("fixed final checkpoint policy changed")
    if selection.get("protocol_a_same_seed_reader_checkpoint_shared_by_full_and_reset") is not True:
        raise ContractError("A Full/Reset must share the same seeded Reader checkpoint")
    if (
        selection.get(
            "protocol_b_arm_specific_checkpoints_use_the_same_seed_and_initialization_recipe"
        )
        is not True
    ):
        raise ContractError("B capacity-matched checkpoint policy changed")
    expected_freeze = [
        "data_and_split",
        "model_and_checkpoint_bindings",
        "prompt_and_output_schema",
        "planner_and_action_cap",
        "arm_schedule",
        "scorer_and_analysis_code",
    ]
    if (
        list(_sequence(selection.get("freeze_before_confirmation"), label="freeze list"))
        != expected_freeze
    ):
        raise ContractError("confirmation freeze contract changed")

    analysis = _mapping(value.get("analysis"), label="analysis")
    if _plain_int(analysis.get("bootstrap_resamples"), label="bootstrap_resamples") != 10_000:
        raise ContractError("experiment A bootstrap count changed")
    if analysis.get("protocol_b_analysis") != (
        "exact_census_of_the_complete_120_cell_finite_semantic_table_reported_per_seed_without_a_sampling_interval"
    ):
        raise ContractError("experiment B census analysis changed")
    if analysis.get("protocol_a_episode_binary_interval") != (
        "root_first_two_sided_95_percent_percentile_bootstrap_on_within_root_rates_after_equal_weight_episode_aggregation"
    ):
        raise ContractError("experiment A episode-binary interval changed")
    if analysis.get("protocol_a_reader_assay_analysis") != (
        "exact_census_over_unique_model_visible_prompt_signatures_per_seed_without_a_sampling_interval"
    ):
        raise ContractError("experiment A Reader assay analysis changed")
    if analysis.get("protocol_a_deterministic_assay_analysis") != (
        "exact_census_over_unique_registered_queries_without_a_sampling_interval"
    ):
        raise ContractError("experiment A deterministic assay analysis changed")
    claim_a = str(analysis.get("protocol_a_primary_claim_rule"))
    if (
        "every registered unique History Swap prompt pair must pass for every model seed"
        not in claim_a
        or "finite train-seen prompt functional fit" not in claim_a
    ):
        raise ContractError("experiment A claim rule changed")
    if "rule-conditioned complete-table exact must exceed matched rule-blind exact" not in str(
        analysis.get("protocol_b_primary_claim_rule")
    ):
        raise ContractError("experiment B claim rule changed")
    validity = value.get("validity_fail_closed")
    if (
        not isinstance(validity, list)
        or "identical_reader_prompt_signatures_are_counted_as_independent_or_claimed_as_held_out_generalization"
        not in validity
        or value.get("not_validity_failures") is None
    ):
        raise ContractError("validity and negative-result boundaries must be explicit")
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = DEFAULT_CONFIG_PATH if path is None else Path(path)
    try:
        value = json.loads(
            source.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ContractError(f"non-finite JSON constant: {token}")
            ),
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot load scientific config: {source}") from error
    return validate_config(_mapping(value, label="config"))


def scientific_config_sha256(path: str | Path | None = None) -> str:
    config = load_config(path)
    payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
