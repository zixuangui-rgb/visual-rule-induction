"""Machine-readable protocol validation."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any, Mapping

from .common import experiment_root, read_json, require_keys, sha256_file
from .contracts import AGENT_STATES, FIELDS, all_conditions


PROTOCOL_ID = "qwen35-9b-switchdoor-state-perception-factorial-v1"
MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
BASELINE_CONDITION_ID = "r448__legacy__legacy"


def protocol_path() -> Path:
    return experiment_root() / "config" / "protocol.json"


def renderer_path() -> Path:
    return experiment_root() / "config" / "renderers.json"


def load_protocol(path: Path | None = None) -> dict[str, Any]:
    frozen = protocol_path().resolve(strict=True)
    if path is not None and path.resolve(strict=True) != frozen:
        raise ValueError("this delivery forbids alternate protocol files")
    value = read_json(frozen)
    if not isinstance(value, dict):
        raise ValueError("protocol must be a JSON object")
    validate_protocol(value)
    return value


def validate_protocol(value: Mapping[str, Any]) -> None:
    require_keys(
        value,
        {
            "schema_version",
            "protocol_id",
            "purpose",
            "scope",
            "model",
            "generation",
            "task",
            "factors",
            "data",
            "randomization",
            "ranking",
            "execution",
            "reporting",
        },
        label="protocol",
    )
    if value["schema_version"] != 1 or value["protocol_id"] != PROTOCOL_ID:
        raise ValueError("protocol identity differs")
    require_keys(
        value["scope"],
        {"included", "excluded"},
        label="protocol.scope",
    )
    if any(
        not isinstance(items, list)
        or not items
        or any(not isinstance(item, str) or not item for item in items)
        or len(items) != len(set(items))
        for items in (value["scope"]["included"], value["scope"]["excluded"])
    ):
        raise ValueError("protocol scope entries differ")
    model = value["model"]
    require_keys(
        model,
        {
            "model_id",
            "revision",
            "processor_loader",
            "model_loader",
            "precision",
            "quantization",
            "trust_remote_code",
            "fallback_model_allowed",
            "adapter_allowed",
            "all_parameters_frozen",
        },
        label="protocol.model",
    )
    if (
        model["model_id"] != MODEL_ID
        or model["revision"] != MODEL_REVISION
        or model["processor_loader"] != "AutoProcessor"
        or model["model_loader"] != "Qwen3_5ForConditionalGeneration"
        or model["precision"] != "bfloat16"
        or model["quantization"] != "none"
        or model["trust_remote_code"] is not False
        or model["fallback_model_allowed"] is not False
        or model["adapter_allowed"] is not False
        or model["all_parameters_frozen"] is not True
    ):
        raise ValueError("frozen model contract differs")
    generation = value["generation"]
    require_keys(
        generation,
        {
            "thinking",
            "do_sample",
            "num_beams",
            "max_new_tokens",
            "temperature",
            "top_p",
            "top_k",
            "semantic_retry_count",
            "fresh_context_per_request",
            "output_mode",
        },
        label="protocol.generation",
    )
    if (
        generation["thinking"] is not False
        or generation["do_sample"] is not False
        or generation["num_beams"] != 1
        or generation["max_new_tokens"] != 96
        or generation["semantic_retry_count"] != 0
        or generation["fresh_context_per_request"] is not True
        or generation["output_mode"] != "free_text_strict_json_scoring"
    ):
        raise ValueError("generation contract differs")
    if any(
        generation[field] is not None for field in ("temperature", "top_p", "top_k")
    ):
        raise ValueError("sampling-only parameters must be null for greedy decoding")
    task = value["task"]
    require_keys(
        task,
        {"grid_size", "fields", "allowed_values", "joint_label_count"},
        label="protocol.task",
    )
    require_keys(
        task["allowed_values"],
        {"agent_on_switch", "red_door", "blue_door"},
        label="protocol.task.allowed_values",
    )
    if (
        task["grid_size"] != 7
        or task["fields"] != list(FIELDS)
        or task["allowed_values"]["agent_on_switch"] != list(AGENT_STATES)
        or task["allowed_values"]["red_door"] != ["open", "closed"]
        or task["allowed_values"]["blue_door"] != ["open", "closed"]
        or task["joint_label_count"] != 12
    ):
        raise ValueError("state task contract differs")
    factors = value["factors"]
    require_keys(
        factors,
        {
            "resolution",
            "renderer",
            "prompt",
            "condition_count",
            "baseline_condition_id",
        },
        label="protocol.factors",
    )
    expected_matrix = {
        (resolution, renderer, prompt)
        for resolution, renderer, prompt in product(
            (448, 896),
            ("legacy", "salient"),
            ("legacy", "operational"),
        )
    }
    actual_matrix = {
        (condition.resolution, condition.renderer, condition.prompt)
        for condition in all_conditions()
    }
    if (
        factors["resolution"] != [448, 896]
        or factors["renderer"] != ["legacy", "salient"]
        or factors["prompt"] != ["legacy", "operational"]
        or factors["condition_count"] != 8
        or factors["baseline_condition_id"] != BASELINE_CONDITION_ID
        or actual_matrix != expected_matrix
    ):
        raise ValueError("factorial matrix differs")
    data = value["data"]
    require_keys(
        data,
        {
            "selection",
            "confirmation",
            "layout_candidate_seed",
            "opaque_id_seed",
            "selection_schedule_seed",
            "confirmation_schedule_seed",
            "agent_states",
            "door_states",
            "generate_confirmation_before_selection",
            "labels_derived_only_from_symbolic_state",
        },
        label="protocol.data",
    )
    selection = data["selection"]
    confirmation = data["confirmation"]
    require_keys(
        selection,
        {
            "layout_count",
            "states_per_layout",
            "scene_count",
            "expected_scored_requests",
        },
        label="protocol.data.selection",
    )
    require_keys(
        confirmation,
        {
            "layout_count",
            "states_per_layout",
            "scene_count",
            "selected_top_k",
            "always_include_baseline",
            "expected_min_scored_requests",
            "expected_max_scored_requests",
        },
        label="protocol.data.confirmation",
    )
    if (
        selection["layout_count"] != 3
        or selection["states_per_layout"] != 12
        or selection["scene_count"] != 36
        or selection["expected_scored_requests"] != 288
        or confirmation["layout_count"] != 3
        or confirmation["states_per_layout"] != 12
        or confirmation["scene_count"] != 36
        or confirmation["selected_top_k"] != 2
        or confirmation["always_include_baseline"] is not True
        or confirmation["expected_min_scored_requests"] != 72
        or confirmation["expected_max_scored_requests"] != 108
        or data["generate_confirmation_before_selection"] is not True
        or data["labels_derived_only_from_symbolic_state"] is not True
        or data["agent_states"] != ["red", "blue", "none"]
        or data["door_states"]
        != [
            ["closed", "closed"],
            ["closed", "open"],
            ["open", "closed"],
            ["open", "open"],
        ]
    ):
        raise ValueError("data design differs")
    if (
        data["layout_candidate_seed"] != 351900
        or data["opaque_id_seed"] != 351901
        or data["selection_schedule_seed"] != 351902
        or data["confirmation_schedule_seed"] != 351903
    ):
        raise ValueError("data seeds differ")
    require_keys(
        value["randomization"],
        {
            "unit",
            "block",
            "selection",
            "confirmation",
            "condition_position_max_imbalance",
        },
        label="protocol.randomization",
    )
    if value["randomization"] != {
        "unit": "semantic_scene",
        "block": "layout_id_plus_state_id",
        "selection": (
            "shuffle scene blocks, then use balanced cyclic rotations of all "
            "eight conditions within each block"
        ),
        "confirmation": (
            "shuffle scene blocks, then use balanced cyclic rotations of "
            "selected unique conditions within each block"
        ),
        "condition_position_max_imbalance": 1,
    }:
        raise ValueError("randomization balance contract differs")
    require_keys(
        value["ranking"],
        {
            "selection_order",
            "small_margin_cases",
            "layout_reversal_means_unresolved",
            "confirmation_does_not_trigger_replacement",
        },
        label="protocol.ranking",
    )
    if (
        value["ranking"]["selection_order"]
        != [
            "full_state_exact_count_desc",
            "door_joint_exact_count_desc",
            "worst_field_correct_count_desc",
            "door_counterfactual_strict_count_desc",
            "mean_visual_token_count_asc",
            "prompt_utf8_bytes_asc",
            "condition_id_asc",
        ]
        or value["ranking"]["small_margin_cases"] != 2
        or value["ranking"]["layout_reversal_means_unresolved"] is not True
        or value["ranking"]["confirmation_does_not_trigger_replacement"] is not True
    ):
        raise ValueError("ranking interpretation contract differs")
    execution = value["execution"]
    require_keys(
        execution,
        {
            "accuracy_or_parse_thresholds",
            "stop_on_low_model_score",
            "unscored_warmup_generation_count",
            "missing_model_output_is_infrastructure_failure",
            "invalid_model_output_is_scored_incorrect",
            "resume_only_missing_request_ids",
            "overwrite_completed_request_forbidden",
        },
        label="protocol.execution",
    )
    if (
        execution["accuracy_or_parse_thresholds"] != []
        or execution["stop_on_low_model_score"] is not False
        or execution["unscored_warmup_generation_count"] != 2
        or execution["missing_model_output_is_infrastructure_failure"] is not True
        or execution["invalid_model_output_is_scored_incorrect"] is not True
        or execution["resume_only_missing_request_ids"] is not True
        or execution["overwrite_completed_request_forbidden"] is not True
    ):
        raise ValueError("accuracy gates or unsafe execution behavior detected")
    reporting = value["reporting"]
    require_keys(
        reporting,
        {
            "primary_metric",
            "required_metrics",
            "p_values_planned",
            "independent_unit",
            "generalization_claim",
        },
        label="protocol.reporting",
    )
    if (
        reporting["primary_metric"] != "full_state_exact"
        or reporting["required_metrics"]
        != [
            "parse_rate",
            "per_field_accuracy",
            "door_joint_exact",
            "full_state_exact",
            "per_layout_results",
            "per_door_joint_state_results",
            "prediction_distributions",
            "confusion_matrices",
            "red_door_counterfactual_consistency",
            "blue_door_counterfactual_consistency",
            "processor_image_grid_thw",
            "visual_token_count",
            "latency",
            "peak_gpu_memory",
        ]
        or reporting["p_values_planned"] is not False
        or reporting["independent_unit"] != "layout_family"
        or reporting["generalization_claim"]
        != "descriptive engineering validation only"
    ):
        raise ValueError("reporting contract differs")


def scientific_input_hashes() -> dict[str, str]:
    root = experiment_root()
    paths = (
        root / "config" / "protocol.json",
        root / "config" / "renderers.json",
        root / "config" / "prediction.schema.json",
        root / "prompts" / "legacy.txt",
        root / "prompts" / "operational.txt",
    )
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in paths
    }
