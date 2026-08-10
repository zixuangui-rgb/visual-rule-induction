from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .domain import RULE_FIELDS, RULE_ORDER, RULE_VALUE_WEIGHTS
from .errors import ContractError
from .io import read_json, sha256_json

EXPECTED_RECIPE_IDS = (
    "common.global16_reference",
    "j64.multitask_qformer",
    "j65.semantic_embedding",
    "j66.latent_reconstruction",
    "j67.direct49_teacher",
    "j67.global16_distilled_student",
    "j68.local16_soft_grid",
)
EXPECTED_CONFIRMATION_STRATA = ("iid", "layout_ood", "action_ood", "combined_ood")


def _mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be a mapping")
    return value


def _plain_positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(f"{label} must be a positive integer")
    return value


def validate_suite_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ContractError("unsupported suite config schema")
    if config.get("protocol_id") != "switchdoor-j6-method-suite-v1":
        raise ContractError("suite protocol id differs")
    if config.get("performance_gate") is not None:
        raise ContractError("the suite must not contain a performance gate")

    data = _mapping(config.get("data"), label="data")
    roots = _mapping(data.get("root_counts"), label="data.root_counts")
    episodes = _mapping(
        data.get("rule_episode_counts"), label="data.rule_episode_counts"
    )
    expected_roots = {"train": 2048, "dev": 256, "confirmation": 512}
    if dict(roots) != expected_roots:
        raise ContractError("suite root counts differ from 2048/256/512")
    if dict(episodes) != {name: count * 4 for name, count in expected_roots.items()}:
        raise ContractError("every root must contain exactly four rule episodes")
    if data.get("independent_unit") != "root_family_id":
        raise ContractError("root_family_id must remain the independent unit")
    if (
        data.get("source_protocol_ids")
        != ["switchdoor-j6-2-factor-balanced-no-anchor-v1"]
        or data.get("source_data_contract_sha256")
        != "bf6aacfcb4a60fb0586fbb3ad8f6d9170380d0ef3a46b82fb30e621726d2cac7"
    ):
        raise ContractError("registered J6.2 source data identity differs")
    if data.get("confirmation_never_enters_training_or_selection") is not True:
        raise ContractError("confirmation isolation was disabled")

    history = _mapping(data.get("history_contract"), label="history contract")
    if (
        history.get("minimum_actions") != 7
        or history.get("maximum_actions") != 10
        or history.get("minimum_frames") != 8
        or history.get("maximum_frames") != 11
        or history.get("mapping_and_response_witness_required") is not True
        or history.get("unique_rule_required") is not True
    ):
        raise ContractError("long-history evidence contract differs")
    alignment = _mapping(data.get("broad_alignment"), label="broad alignment")
    if (
        alignment.get("records_per_root_rule") != 9
        or alignment.get("records_per_root") != 36
        or alignment.get("family_quotas_per_root_rule")
        != {"scene": 1, "atomic": 3, "spatial": 2, "transition": 2, "history": 1}
        or alignment.get("family_loss_weights")
        != {
            "scene": 0.2,
            "atomic": 0.2,
            "spatial": 0.2,
            "transition": 0.2,
            "history": 0.2,
        }
        or alignment.get("loss_reduction")
        != "mean_within_root_and_family_then_equal_weight_families"
        or alignment.get("transition_witnesses")
        != ["mapping_witness", "response_witness"]
        or alignment.get("derived_from_observable_state_and_registered_history")
        is not True
        or alignment.get("hidden_rule_names_forbidden_from_targets") is not True
    ):
        raise ContractError("broad observable alignment contract differs")

    schemas = _mapping(data.get("artifact_schemas"), label="artifact schemas")
    expected_schemas = {
        "public": "switchdoor-j62-public-latent-history-v1",
        "private_label": "switchdoor-j62-private-rule-label-v1",
        "feature_contract_file": "FEATURE_CONTRACT.json",
        "feature_index_file": "FEATURE_INDEX.json",
    }
    if dict(schemas) != expected_schemas:
        raise ContractError("J6.2-compatible artifact schema changed")

    strata = _mapping(data.get("confirmation_strata"), label="confirmation strata")
    if tuple(strata) != EXPECTED_CONFIRMATION_STRATA:
        raise ContractError("confirmation strata or their stable order changed")
    if any(_plain_positive_int(strata[name], label=name) != 128 for name in strata):
        raise ContractError("each confirmation stratum must contain 128 roots")
    if sum(int(value) for value in strata.values()) != roots["confirmation"]:
        raise ContractError("confirmation strata do not sum to 512 roots")

    encoder = _mapping(config.get("encoder"), label="encoder")
    if (
        encoder.get("frozen") is not True
        or encoder.get("latent_shape") != [49, 768]
        or encoder.get("cache_dtype") != "float16"
        or encoder.get("pool_grid") != [7, 7]
    ):
        raise ContractError("frozen observed-latent encoder contract differs")
    if (
        encoder.get("feature_contract_semantic_sha256")
        != "790bd14602da5d76a2a7e3aa4f888cb32e154981fe53ffcec002264191407523"
        or not isinstance(encoder.get("feature_contract"), Mapping)
        or sha256_json(encoder["feature_contract"])
        != encoder["feature_contract_semantic_sha256"]
    ):
        raise ContractError("complete V-JEPA feature contract identity differs")
    llm = _mapping(config.get("language_model"), label="language_model")
    if (
        llm.get("model_id") != "Qwen/Qwen3.5-9B"
        or llm.get("revision") != "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
        or llm.get("tokenizer_id") != "Qwen/Qwen3.5-9B"
        or llm.get("tokenizer_revision") != "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
        or llm.get("start_from_original_pretrained_checkpoint") is not True
        or llm.get("base_weights_frozen") is not True
        or llm.get("token_embeddings_frozen") is not True
        or llm.get("lm_head_frozen") is not True
        or llm.get("thinking") is not False
    ):
        raise ContractError("registered language-model contract differs")
    visible = _mapping(config.get("model_visible_input"), label="model visible input")
    if (
        visible.get("observed_latents") is not True
        or visible.get("ordinary_text_actions") is not True
        or any(
            visible.get(name) is not False
            for name in (
                "rgb_pixels",
                "structured_state",
                "rule_labels",
                "root_split_or_hash_identifiers",
                "predicted_latents",
            )
        )
    ):
        raise ContractError("model-visible input contract differs")

    output = _mapping(config.get("output_contract"), label="output contract")
    if (
        output.get("exact_keys") != ["switch_mapping", "door_response"]
        or output.get("rule_order") != list(RULE_ORDER)
        or output.get("rule_configs") != RULE_FIELDS
    ):
        raise ContractError("two-factor rule output contract differs")

    projector = _mapping(config.get("global16_reference"), label="global16 reference")
    if (
        projector.get("input_tokens_per_frame") != 49
        or projector.get("input_dim") != 768
        or projector.get("soft_tokens_per_frame") != 16
        or projector.get("attention_heads") != 8
        or projector.get("mlp_width") != 2048
        or projector.get("dropout") != 0.0
        or projector.get("time_encoding") != "fixed_sinusoidal_frame_index"
        or projector.get("incoming_action_encoding") != "learned_embedding"
    ):
        raise ContractError("common global16 reference changed")

    training = _mapping(config.get("training"), label="training")
    if (
        training.get("alignment_epochs") != 2
        or training.get("rule_sft_epochs") != 5
        or training.get("training_seeds") != [2026081601, 2026081602, 2026081603]
        or training.get("paired_initialization_and_data_order") is not True
        or training.get("rule_value_weights") != RULE_VALUE_WEIGHTS
        or training.get("lora_rank") != 16
        or training.get("performance_gate") is not None
    ):
        raise ContractError("common training or no-gate contract differs")
    if (
        training.get("optimizer") != "adamw"
        or training.get("scheduler") != "cosine"
        or training.get("warmup_ratio") != 0.03
        or training.get("weight_decay") != 0.01
        or training.get("max_grad_norm") != 1.0
        or training.get("alignment_learning_rate") != 0.0001
        or training.get("rule_lora_learning_rate") != 0.00002
        or training.get("alignment_global_effective_batch") != 72
        or training.get("rule_global_effective_batch") != 32
        or training.get("lora_alpha") != 32
        or training.get("lora_dropout") != 0.05
    ):
        raise ContractError("common optimizer budget differs")
    recipes = training.get("checkpoint_recipes")
    if not isinstance(recipes, list) or tuple(recipes) != EXPECTED_RECIPE_IDS:
        raise ContractError("seven frozen checkpoint recipes differ")
    if len(recipes) * len(training["training_seeds"]) != 21:
        raise ContractError("suite must freeze exactly 21 checkpoints")
    recipe_contracts = _mapping(
        config.get("recipe_contracts"), label="recipe contracts"
    )
    if tuple(recipe_contracts) != EXPECTED_RECIPE_IDS:
        raise ContractError("recipe contract order differs from the checkpoint grid")
    for recipe, contract in recipe_contracts.items():
        item = _mapping(contract, label=f"recipe {recipe}")
        if (
            not isinstance(item.get("bridge"), str)
            or not item["bridge"]
            or not isinstance(item.get("alignment_objectives"), list)
            or not item["alignment_objectives"]
            or item.get("rule_trainable_scope") != ["rank16_lora"]
            or item.get("projector_frozen_during_rule_sft") is not True
        ):
            raise ContractError(f"recipe contract is incomplete for {recipe}")

    evaluation = _mapping(config.get("evaluation"), label="evaluation")
    expected_comparisons = [
        {"treatment": recipe, "control": "common.global16_reference"}
        for recipe in (
            "j64.multitask_qformer",
            "j65.semantic_embedding",
            "j66.latent_reconstruction",
            "j67.global16_distilled_student",
            "j68.local16_soft_grid",
        )
    ]
    if (
        evaluation.get("primary_metric") != "root_macro_single_factor_edge_exact"
        or evaluation.get("main_comparisons") != expected_comparisons
        or evaluation.get("familywise_multiple_comparison_correction") is not None
        or evaluation.get("suite_wide_winner_claim_allowed") is not False
        or evaluation.get("secondary_metrics")
        != [
            "root_macro_full_rule_exact",
            "mapping_exact",
            "door_response_exact",
        ]
        or evaluation.get("candidate_value_weights") != RULE_VALUE_WEIGHTS
        or evaluation.get("root_bootstrap_resamples") != 5000
        or evaluation.get("average_registered_seeds_inside_each_root_before_macro")
        is not True
        or evaluation.get("open_confirmation_once_after_all_21_frozen") is not True
        or evaluation.get("missing_or_invalid_predictions_remain_in_denominator")
        is not True
    ):
        raise ContractError("common scoring or confirmation policy differs")
    seed = evaluation.get("root_bootstrap_seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ContractError("bootstrap seed must be an integer")
    for value in (*training["training_seeds"], seed):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ContractError("registered seeds must be plain integers")
    for value in RULE_VALUE_WEIGHTS.values():
        if not math.isfinite(value) or value <= 0:
            raise AssertionError("internal rule weights are invalid")


def load_suite_config(path: str | Path) -> dict[str, Any]:
    value = read_json(path)
    validate_suite_config(value)
    return value


def suite_config_identity(config: Mapping[str, Any]) -> str:
    validate_suite_config(config)
    return sha256_json(dict(config))
