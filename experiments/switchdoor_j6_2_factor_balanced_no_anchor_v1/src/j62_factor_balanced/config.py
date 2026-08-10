"""Validation for the frozen J6.2 scientific configuration.

Only choices that change the experiment are validated here.  Server paths,
device placement, dependency versions, and distributed launch details belong
to the runtime configuration and remain adaptable.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config" / "experiment.json"
SPLITS = ("train", "dev", "confirmation")
RULE_IDS = ("C0", "C1", "C2", "C3")
STATE_TARGET_FIELDS = ("agent_on_switch", "red_door", "blue_door")
STATE_TARGET_VALUES = {
    "agent_on_switch": ("none", "red", "blue"),
    "red_door": ("closed", "open"),
    "blue_door": ("closed", "open"),
}
EXPECTED_ROOT_COUNTS = {"train": 2048, "dev": 256, "confirmation": 512}
EXPECTED_EPISODE_COUNTS = {
    split: roots * len(RULE_IDS) for split, roots in EXPECTED_ROOT_COUNTS.items()
}
EXPECTED_ARMS = {
    "direct_projector_only": (False, "projector_only"),
    "direct_projector_plus_lora": (False, "projector_plus_lora"),
    "state_prealigned_projector_only": (True, "projector_only"),
    "state_prealigned_projector_plus_lora": (True, "projector_plus_lora"),
}
EXPECTED_CANDIDATE_EPOCHS = [1, 3, 5]


class ConfigError(ValueError):
    """The machine-readable scientific contract is missing or inconsistent."""


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ConfigError(f"non-finite JSON constant is forbidden: {value}")


def load_json(path: str | Path) -> Any:
    source = Path(path)
    try:
        return json.loads(
            source.read_text(encoding="utf-8"),
            object_pairs_hook=_object_pairs,
            parse_constant=_reject_constant,
        )
    except OSError as exc:
        raise ConfigError(f"could not read JSON: {source}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"invalid JSON: {source}:{exc.lineno}:{exc.colno}"
        ) from exc


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _plain_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be a plain integer")
    return value


def _mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{label} must be an object")
    return value


def _root_counts(data: Mapping[str, Any]) -> dict[str, int]:
    value = _mapping(data.get("root_counts"), label="data.root_counts")
    if set(value) != set(SPLITS):
        raise ConfigError("data.root_counts must contain train/dev/confirmation exactly")
    return {
        split: _plain_int(value[split], label=f"data.root_counts.{split}")
        for split in SPLITS
    }


def confirmation_strata(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the four registered confirmation strata in stable key order."""

    value = _mapping(
        _mapping(config.get("data"), label="data").get("confirmation_strata"),
        label="data.confirmation_strata",
    )
    expected_names = {"iid", "layout_ood", "action_ood", "combined_ood"}
    if set(value) != expected_names:
        raise ConfigError("confirmation strata must be iid/layout/action/combined")
    parsed: dict[str, dict[str, Any]] = {}
    source_splits: set[str] = set()
    total = 0
    for name in sorted(value):
        item = _mapping(value[name], label=f"confirmation_strata.{name}")
        roots = _plain_int(item.get("roots"), label=f"confirmation_strata.{name}.roots")
        source_split = item.get("source_split")
        if roots != 128 or not isinstance(source_split, str) or not source_split:
            raise ConfigError(f"confirmation stratum {name!r} has an invalid denominator")
        if source_split in source_splits:
            raise ConfigError("confirmation strata must use distinct source splits")
        source_splits.add(source_split)
        total += roots
        parsed[name] = dict(item)
    if total != EXPECTED_ROOT_COUNTS["confirmation"]:
        raise ConfigError("confirmation strata must total exactly 512 roots")
    return parsed


def _validate_no_performance_gate(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "performance_gate" and item is not None:
                raise ConfigError("J6.2 must not contain a performance gate")
            _validate_no_performance_gate(item)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _validate_no_performance_gate(item)


def _validate_data(config: Mapping[str, Any]) -> None:
    data = _mapping(config.get("data"), label="data")
    if _root_counts(data) != EXPECTED_ROOT_COUNTS:
        raise ConfigError("formal root counts must be train/dev/confirmation=2048/256/512")
    if data.get("rule_episode_counts") != EXPECTED_EPISODE_COUNTS:
        raise ConfigError("formal episode counts must equal four rules per root")
    if (
        data.get("rules_per_root") != 4
        or data.get("split_unit") != "root_family_id"
        or data.get("independent_unit") != "root_family_id"
    ):
        raise ConfigError("root_family_id must be the split and inference unit")

    prior_ids = data.get("required_prior_protocol_ids")
    if (
        not isinstance(prior_ids, list)
        or not prior_ids
        or len(set(prior_ids)) != len(prior_ids)
        or any(not isinstance(item, str) or not item for item in prior_ids)
    ):
        raise ConfigError("at least one unique required prior protocol ID is required")
    freshness = _mapping(data.get("freshness_contract"), label="data.freshness_contract")
    if not freshness or any(value is not True for value in freshness.values()):
        raise ConfigError("all registered cross-experiment freshness checks must be enabled")

    history = _mapping(data.get("history_contract"), label="data.history_contract")
    expected_history = {
        "minimum_actions": 7,
        "maximum_actions": 10,
        "minimum_frames": 8,
        "maximum_frames": 11,
        "same_rule_independent_actions_across_C0_C3": True,
        "one_blocked_move_noop_at_each_switch": True,
        "mapping_and_response_witness_required": True,
        "unique_symbolic_rule_required": True,
        "unique_rendered_rule_required": True,
        "terminal_state_and_png_equal_across_rules": True,
        "all_declared_frames_must_reach_encoder": True,
        "all_cached_frame_latents_must_reach_projector": True,
    }
    if dict(history) != expected_history:
        raise ConfigError("the 8-11 frame long-history contract changed")

    prealignment = _mapping(
        data.get("state_prealignment"), label="data.state_prealignment"
    )
    if (
        prealignment.get("target_fields") != list(STATE_TARGET_FIELDS)
        or prealignment.get("allowed_values")
        != {key: list(value) for key, value in STATE_TARGET_VALUES.items()}
        or prealignment.get("sampling_unit") != "unique_root_frame_observation"
        or prealignment.get("dataset")
        != "all_available_train_unique_root_frame_observations"
        or prealignment.get("stage_a_only_neutral_observations_per_train_dev_root")
        != 1
        or prealignment.get("neutral_observation_door_assignment")
        != "four_door_state_combinations_exactly_balanced_within_each_train_dev_split"
        or prealignment.get("neutral_observation_position_assignment")
        != "root_seeded_selection_over_all_legal_neutral_floor_cells"
        or prealignment.get("neutral_observations_forbidden_from_rule_histories")
        is not True
        or prealignment.get("sampling")
        != "each_epoch_uses_every_unique_observation_then_balances_agent_on_switch_classes_within_root_and_balances_total_occurrences_across_roots_by_deterministic_cycling"
        or prealignment.get("report_unique_frame_count_and_reuse_multiplicity") is not True
        or prealignment.get("private_targets_never_enter_rule_prompt_or_rule_evaluation_input")
        is not True
    ):
        raise ConfigError("three-field state-prealignment data contract changed")

    mapping = _mapping(
        data.get("generator_source_split_mapping"),
        label="data.generator_source_split_mapping",
    )
    conditions = _mapping(
        data.get("train_dev_conditions"), label="data.train_dev_conditions"
    )
    if set(mapping) != {"train", "dev"} or set(conditions) != {
        "layout_family",
        "action_family",
    }:
        raise ConfigError("train/dev generator mapping changed")
    layouts = _mapping(data.get("layout_families"), label="data.layout_families")
    actions = _mapping(data.get("action_families"), label="data.action_families")
    if (
        conditions["layout_family"] not in layouts
        or conditions["action_family"] not in actions
    ):
        raise ConfigError("train/dev references an unknown generator family")
    strata = confirmation_strata(config)
    for name, item in strata.items():
        if (
            item.get("layout_family") not in layouts
            or item.get("action_family") not in actions
        ):
            raise ConfigError(f"confirmation stratum {name!r} references an unknown family")
    seeds = _mapping(data.get("seeds"), label="data.seeds")
    source_splits = set(mapping.values()) | {
        item["source_split"] for item in strata.values()
    }
    required_seed_keys = source_splits | {"opaque_ids", "state_prealignment_sampling"}
    if set(seeds) != required_seed_keys or any(
        isinstance(seeds[key], bool) or not isinstance(seeds[key], int)
        for key in seeds
    ):
        raise ConfigError("data seeds do not cover the registered source splits")
    if len(set(seeds.values())) != len(seeds):
        raise ConfigError("registered data seeds must be distinct")

    if data.get("renderer") != "salient" or data.get("render_resolution") != 896:
        raise ConfigError("J6.2 uses the frozen r896 salient renderer")
    isolation_flags = (
        "exact_rule_balance_within_every_root",
        "root_quartets_kept_together_for_stage_b_sampling",
        "source_roots_disjoint_across_splits",
        "source_visual_orbits_disjoint_across_splits",
        "source_layout_hashes_disjoint_across_splits",
        "source_pngs_disjoint_across_splits",
        "confirmation_never_enters_training_or_selection",
    )
    if any(data.get(key) is not True for key in isolation_flags):
        raise ConfigError("root/split isolation contract is disabled")
    if data.get("model_visible_identifiers") is not False:
        raise ConfigError("model-visible identifiers must remain disabled")


def _validate_model(config: Mapping[str, Any]) -> None:
    encoder = _mapping(config.get("encoder"), label="encoder")
    if (
        encoder.get("model_input_size") != 384
        or encoder.get("native_patch_grid") != [24, 24]
        or encoder.get("pool_grid") != [7, 7]
        or encoder.get("latent_shape") != [49, 768]
        or encoder.get("cache_dtype") != "float16"
        or encoder.get("frozen") is not True
    ):
        raise ConfigError("encoder output must remain frozen float16 [49,768]")

    language_model = _mapping(config.get("language_model"), label="language_model")
    if (
        language_model.get("model_id") != "Qwen/Qwen3.5-9B"
        or not isinstance(language_model.get("revision"), str)
        or not language_model["revision"]
        or language_model.get("start_from_original_pretrained_checkpoint") is not True
        or language_model.get("base_weights_frozen") is not True
        or language_model.get("token_embeddings_frozen") is not True
        or language_model.get("lm_head_frozen") is not True
        or language_model.get("thinking") is not False
    ):
        raise ConfigError("registered frozen language-model contract changed")

    projector = _mapping(config.get("projector"), label="projector")
    if (
        projector.get("input_tokens_per_frame") != 49
        or projector.get("input_dim") != 768
        or projector.get("soft_tokens_per_frame") != 16
        or projector.get("resampler_heads") != 8
        or projector.get("mlp_width") != 2048
        or projector.get("dropout") != 0.0
        or projector.get("learned_patch_position") is not True
        or projector.get("shared_across_frames") is not True
        or projector.get("temporal_transformer") is not False
        or projector.get("state_head") is not None
    ):
        raise ConfigError("49-to-16 shared projector contract changed")
    time_encoding = _mapping(
        projector.get("time_encoding"), label="projector.time_encoding"
    )
    action_encoding = _mapping(
        projector.get("action_encoding"), label="projector.action_encoding"
    )
    expected_actions = [
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    ]
    if (
        time_encoding.get("enabled") is not True
        or time_encoding.get("type") != "fixed_sinusoidal_frame_index"
        or time_encoding.get("added_to_each_visual_soft_token") is not True
        or action_encoding.get("enabled") is not True
        or action_encoding.get("vocabulary") != ["START", *expected_actions]
        or action_encoding.get("frame_zero_incoming_action") != "START"
        or action_encoding.get("action_text_also_visible_to_llm") is not True
    ):
        raise ConfigError("time/incoming-action projector contract changed")

    input_contract = _mapping(config.get("input_contract"), label="input_contract")
    if (
        input_contract.get("rgb_reaches_llm") is not False
        or input_contract.get("structured_state_reaches_llm_during_rule_training_or_evaluation")
        is not False
        or input_contract.get("predictor_output_reaches_llm") is not False
        or input_contract.get("all_latents_are_observed_not_predicted") is not True
    ):
        raise ConfigError("observed-latent-only rule-input contract changed")


def _validate_training(config: Mapping[str, Any]) -> None:
    training = _mapping(config.get("training"), label="training")
    if (
        training.get("optimizer") != "adamw"
        or training.get("scheduler") != "cosine"
        or training.get("warmup_ratio") != 0.03
        or training.get("weight_decay") != 0.01
        or training.get("max_grad_norm") != 1.0
        or training.get("shared_raw_projector_initialization_across_all_dev_arms")
        is not True
    ):
        raise ConfigError("shared optimization or initialization contract changed")

    stage_a = _mapping(
        training.get("stage_a_state_prealignment"),
        label="training.stage_a_state_prealignment",
    )
    stage_a_loss = _mapping(stage_a.get("loss"), label="Stage A loss")
    if (
        stage_a.get("applies_only_to_state_prealigned_arms") is not True
        or stage_a.get("trainable_scope") != ["projector"]
        or stage_a.get("classifier_state_head") is not None
        or stage_a.get("epochs") != 3
        or stage_a.get("projector_learning_rate") != 0.0001
        or stage_a.get("global_effective_batch") != 64
        or stage_a.get("checkpoint_shared_by_both_state_prealigned_stage_b_arms")
        is not True
        or stage_a.get("used_for_selection") is not False
        or stage_a_loss.get("type") != "semantic_value_tokens_only"
        or stage_a_loss.get("field_weights")
        != {field: 1.0 / 3.0 for field in STATE_TARGET_FIELDS}
        or stage_a_loss.get("ignore_prompt_keys_and_json_syntax") is not True
        or stage_a_loss.get("mean_within_each_field_before_weighting") is not True
    ):
        raise ConfigError("Stage A three-field projector prealignment changed")

    stage_b = _mapping(
        training.get("stage_b_rule_sft"), label="training.stage_b_rule_sft"
    )
    stage_b_loss = _mapping(stage_b.get("loss"), label="Stage B loss")
    if (
        stage_b.get("state_head") is not None
        or stage_b.get("state_loss") is not None
        or stage_b.get("state_anchor") is not None
        or stage_b.get("candidate_epochs") != EXPECTED_CANDIDATE_EPOCHS
        or stage_b.get("trajectory_horizon_epochs") != 5
        or stage_b.get("scheduler_horizon_epochs") != 5
        or stage_b.get("final_selected_epoch_stops_without_rescaling_scheduler")
        is not True
        or stage_b.get("projector_learning_rate") != 0.00005
        or stage_b.get("lora_learning_rate") != 0.00002
        or stage_b.get("global_effective_batch") != 32
        or stage_b_loss.get("type") != "factor_balanced_semantic_value_tokens_only"
        or stage_b_loss.get("factor_weights")
        != {"switch_mapping": 0.5, "door_response": 0.5}
        or stage_b_loss.get("ignore_prompt_keys_and_json_syntax") is not True
        or stage_b_loss.get("mean_within_each_factor_before_weighting") is not True
    ):
        raise ConfigError("Stage B factor-balanced, no-anchor rule SFT changed")
    lora = _mapping(stage_b.get("lora"), label="Stage B LoRA")
    if (
        lora.get("rank") != 16
        or lora.get("alpha") != 32
        or lora.get("dropout") != 0.05
        or lora.get("target_scope") != "language_backbone_linear_modules_only"
    ):
        raise ConfigError("registered Stage B LoRA recipe changed")

    arms = _mapping(training.get("development_arms"), label="development_arms")
    if set(arms) != set(EXPECTED_ARMS):
        raise ConfigError("development arms must be the registered 2x2 factorial")
    observed_cells: set[tuple[bool, str]] = set()
    for name, (prealigned, recipe) in EXPECTED_ARMS.items():
        arm = _mapping(arms[name], label=f"development_arms.{name}")
        cell = (arm.get("state_prealignment"), arm.get("recipe"))
        if (
            arm.get("selection_eligible") is not True
            or cell != (prealigned, recipe)
            or set(arm) != {"selection_eligible", "state_prealignment", "recipe"}
        ):
            raise ConfigError(f"development arm {name!r} changed")
        observed_cells.add((prealigned, recipe))
    if len(observed_cells) != 4:
        raise ConfigError("development arms do not cover all four factorial cells")

    seed = _plain_int(training.get("selection_seed"), label="training.selection_seed")
    selection_rule = training.get("selection_rule")
    expected_rule = [
        "dev_root_macro_single_factor_edge_exact_desc",
        "dev_root_macro_full_rule_exact_desc",
        "fewer_trainable_parameters",
        "earlier_epoch",
        "registered_arm_order",
    ]
    if selection_rule != expected_rule:
        raise ConfigError("development selection rule changed")
    final = _mapping(training.get("final_training"), label="training.final_training")
    final_seeds = final.get("training_seeds")
    if (
        not isinstance(final_seeds, list)
        or len(final_seeds) != 3
        or len(set(final_seeds)) != 3
        or any(isinstance(item, bool) or not isinstance(item, int) for item in final_seeds)
        or seed in final_seeds
        or final.get("selected_arm_only") is not True
        or final.get("restart_from_original_language_model_and_seed_specific_raw_projector_initialization")
        is not True
        or final.get("rerun_stage_a_if_selected_arm_uses_state_prealignment") is not True
        or final.get("confirmation_opened_once_after_all_three_runs_complete")
        is not True
        or final.get("keep_all_registered_seed_results") is not True
    ):
        raise ConfigError("selection/final confirmation protocol changed")


def _validate_evaluation(config: Mapping[str, Any]) -> None:
    evaluation = _mapping(config.get("evaluation"), label="evaluation")
    expected_contrasts = [
        "state_prealignment_process_main_effect_averaged_over_recipe",
        "lora_main_effect_averaged_over_prealignment",
        "state_prealignment_by_lora_interaction",
        "state_prealigned_projector_only_minus_direct_projector_only",
        "state_prealigned_projector_plus_lora_minus_direct_projector_plus_lora",
    ]
    if (
        evaluation.get("primary_metric")
        != "root_macro_single_factor_edge_exact"
        or evaluation.get("candidate_scoring")
        != "factor_balanced_semantic_value_log_likelihood_over_four_canonical_rule_strings"
        or evaluation.get("state_candidate_scoring")
        != "field_balanced_semantic_value_log_likelihood_over_all_12_canonical_three_field_state_strings"
        or evaluation.get("state_diagnostic_unit")
        != "unique_root_frame_observation_on_dev"
        or evaluation.get("state_diagnostics_do_not_enter_arm_or_epoch_selection")
        is not True
        or evaluation.get("independent_unit") != "root_family_id"
        or evaluation.get("dev_conditions") != list(EXPECTED_ARMS)
        or evaluation.get("registered_factorial_contrasts") != expected_contrasts
        or evaluation.get("dev_inference_diagnostics")
        != ["history_masked", "cross_root_history_swap"]
        or evaluation.get("diagnostics_do_not_enter_selection") is not True
        or evaluation.get("confirmation_strata")
        != ["iid", "layout_ood", "action_ood", "combined_ood"]
        or evaluation.get("paired_root_bootstrap_resamples") != 5000
        or isinstance(evaluation.get("paired_root_bootstrap_seed"), bool)
        or not isinstance(evaluation.get("paired_root_bootstrap_seed"), int)
    ):
        raise ConfigError("evaluation/scoring contract changed")


def validate_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ConfigError("unsupported config schema_version")
    protocol_id = config.get("protocol_id")
    if (
        not isinstance(protocol_id, str)
        or "j6-2" not in protocol_id.lower()
        or "factor-balanced" not in protocol_id.lower()
    ):
        raise ConfigError("protocol_id must identify J6.2 factor-balanced")
    task = _mapping(config.get("task"), label="task")
    expected_actions = [
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    ]
    expected_rules = {
        "C0": {"switch_mapping": "same_color", "door_response": "open_only"},
        "C1": {"switch_mapping": "same_color", "door_response": "toggle"},
        "C2": {"switch_mapping": "cross_color", "door_response": "open_only"},
        "C3": {"switch_mapping": "cross_color", "door_response": "toggle"},
    }
    if (
        task.get("environment") != "Switch-Door"
        or task.get("grid_size") != 7
        or task.get("actions") != expected_actions
        or task.get("rule_order") != list(RULE_IDS)
        or task.get("rule_configs") != expected_rules
    ):
        raise ConfigError("fixed Switch-Door task contract changed")

    output = _mapping(config.get("output_contract"), label="output_contract")
    expected_candidates = [
        '{"switch_mapping":"same_color","door_response":"open_only"}',
        '{"switch_mapping":"same_color","door_response":"toggle"}',
        '{"switch_mapping":"cross_color","door_response":"open_only"}',
        '{"switch_mapping":"cross_color","door_response":"toggle"}',
    ]
    if (
        output.get("exact_keys") != ["switch_mapping", "door_response"]
        or output.get("canonical_candidates") != expected_candidates
        or output.get("synthetic_chain_of_thought") is not False
    ):
        raise ConfigError("rule output contract changed")

    _validate_data(config)
    _validate_model(config)
    _validate_training(config)
    _validate_evaluation(config)
    _validate_no_performance_gate(config)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict):
        raise ConfigError("experiment config must be one JSON object")
    validate_config(value)
    return value


def split_root_counts(config: Mapping[str, Any]) -> dict[str, int]:
    return _root_counts(_mapping(config.get("data"), label="data"))
