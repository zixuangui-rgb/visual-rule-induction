from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "experiment.json"
EXPECTED_ARMS = {
    "global16_baseline": ("shared_global16", False),
    "direct49_teacher": ("direct49_per_patch_lift", False),
    "global16_distilled_student": ("shared_global16", True),
}


class ConfigError(ValueError):
    pass


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    try:
        value = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ConfigError(f"non-finite JSON value: {token}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON at {exc.lineno}:{exc.colno}") from exc
    if not isinstance(value, dict):
        raise ConfigError("config must be an object")
    validate_config(value)
    return value


def _forbid_performance_gates(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "performance_gate" and item is not None:
                raise ConfigError("performance gates are forbidden")
            _forbid_performance_gates(item)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _forbid_performance_gates(item)


def validate_config(config: Mapping[str, Any]) -> None:
    if config.get("protocol_id") != "switchdoor-j6-7-teacher-student-distillation-v1":
        raise ConfigError("wrong protocol_id")
    suite = config.get("shared_suite_contract")
    if (
        not isinstance(suite, Mapping)
        or suite.get("protocol_id") != "switchdoor-j6-method-suite-v1"
        or suite.get("core_protocol_id") != "switchdoor-j6-method-core-v1"
        or suite.get("config_relative_path")
        != "../_shared/switchdoor_j6_method_core_v1/config/suite.json"
    ):
        raise ConfigError("shared suite binding is invalid")
    arms = config.get("arms")
    if not isinstance(arms, Mapping) or set(arms) != set(EXPECTED_ARMS):
        raise ConfigError("J6.7 requires exactly three registered arms")
    for name, (projector, distilled) in EXPECTED_ARMS.items():
        value = arms[name]
        if (
            not isinstance(value, Mapping)
            or value.get("projector") != projector
            or value.get("distillation") is not distilled
        ):
            raise ConfigError(f"arm {name!r} changed")
    if (
        arms["global16_baseline"].get("checkpoint_source")
        != "suite_registry_recipe:common.global16_reference"
        or arms["global16_baseline"].get("trained_by_this_package") is not False
        or arms["direct49_teacher"].get("trained_by_this_package") is not True
        or arms["global16_distilled_student"].get("trained_by_this_package") is not True
    ):
        raise ConfigError("shared control binding changed")
    teacher = config.get("teacher")
    distill = config.get("distillation")
    paired = config.get("paired_design")
    evaluation = config.get("evaluation")
    if not all(
        isinstance(item, Mapping) for item in (teacher, distill, paired, evaluation)
    ):
        raise ConfigError(
            "teacher/distillation/training/evaluation contracts are required"
        )
    if (
        teacher.get("soft_tokens_per_frame") != 49
        or teacher.get("structure")
        != "layernorm_then_shared_two_layer_mlp_per_ordered_patch_to_llm_width"
        or teacher.get("ordered_patch_position_embedding") is not True
        or teacher.get("query_resampling") is not False
        or teacher.get("time_and_incoming_action_context") is not True
        or teacher.get("frozen_before_student_training") is not True
        or teacher.get("qualification_metric_is_diagnostic_not_a_gate") is not True
    ):
        raise ConfigError("teacher contract changed")
    candidate = distill.get("observable_candidate_kl")
    hidden = distill.get("observable_value_hidden")
    binding = distill.get("teacher_binding")
    if (
        not isinstance(candidate, Mapping)
        or candidate.get("temperature") != 2.0
        or candidate.get("weight") != 1.0
        or candidate.get("candidate_source")
        != "gold_plus_all_registered_single_atom_alternatives"
        or candidate.get("candidate_scoring") != "semantic_value_tokens_only"
        or candidate.get("loss_reduction") != "per_record_then_core_root_family_weights"
        or candidate.get("variable_candidate_counts")
        != "pad_only_for_tensor_shape_and_mask_padding_out_of_softmax_and_kl"
        or candidate.get("hidden_rule_values_or_rule_candidates_forbidden") is not True
        or candidate.get("teacher_stop_gradient") is not True
        or not isinstance(hidden, Mapping)
        or hidden.get("source") != "last_hidden_state_before_lm_head"
        or hidden.get("weight") != 0.1
        or hidden.get("mask") != "registered_gold_observable_value_spans_only"
        or hidden.get("pool_within_value_span") != "mean"
        or hidden.get("loss") != "cosine_distance"
        or hidden.get("aggregate_spans")
        != "mean_within_record_then_core_root_family_weights"
        or hidden.get("teacher_stop_gradient") is not True
        or distill.get("observable_alignment_loss_weight") != 1.0
        or distill.get("latent_or_rgb_reconstruction") is not False
        or distill.get("active_only_during_student_alignment") is not True
        or distill.get("active_during_rule_sft") is not False
        or not isinstance(binding, Mapping)
        or binding.get("live_rehash_alignment_checkpoint") is not True
        or binding.get(
            "match_suite_data_latent_alignment_records_prompt_tokenizer_and_model"
        )
        is not True
        or binding.get("record_teacher_identity_in_student_final_receipt") is not True
    ):
        raise ConfigError("distillation objective changed")
    if (
        paired.get(
            "same_raw_global16_initialization_for_baseline_and_student_within_seed"
        )
        is not True
        or paired.get("control_reused_not_retrained") != "common.global16_reference"
        or paired.get("same_root_order_across_all_arms_within_seed") is not True
        or paired.get("teacher_alignment_checkpoint_frozen_before_same_seed_student")
        is not True
        or paired.get("distillation_never_uses_hidden_rule_labels_or_candidates")
        is not True
        or paired.get("all_three_arms_run_regardless_of_teacher_score") is not True
    ):
        raise ConfigError("paired method comparison changed")
    if (
        evaluation.get("primary_contrast")
        != "global16_distilled_student_minus_global16_baseline"
        or evaluation.get("diagnostic_contrasts")
        != [
            "direct49_teacher_minus_global16_baseline",
            "global16_distilled_student_minus_direct49_teacher",
        ]
        or evaluation.get("method_diagnostics")
        != ["observable_candidate_kl", "observable_value_hidden_cosine"]
    ):
        raise ConfigError("primary method contrast changed")
    _forbid_performance_gates(config)
