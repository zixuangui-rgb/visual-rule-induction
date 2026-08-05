from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .common import ContractError, canonical_json, package_root, read_json


EXPECTED_PATHS = [
    "direct_rgb_public_input",
    "structured_observed_support",
    "structured_predicted_query",
    "privileged_oracle_query_reference",
]
EXPECTED_SECONDARY_METRICS = [
    "mapping_exact",
    "door_response_exact",
    "parse_rate",
    "truncation_rate",
    "exact_given_parsed",
    "confusion_by_gold_rule",
    "prediction_distribution",
    "paired_root_differences",
    "input_size_and_inference_cost",
]
EXPECTED_MODEL_BINDING = {
    "model_id": "Qwen/Qwen3.5-9B",
    "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "adapter": None,
    "new_training": False,
    "precision": "bfloat16",
    "quantization": "none",
}
EXPECTED_GENERATION_PROFILE = {
    "enable_thinking": True,
    "do_sample": True,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 1.5,
    "max_new_tokens": 8192,
    "budget_semantics": "single_combined_generation_cap",
    "truncation_rule": "output_tokens_greater_than_or_equal_to_max_new_tokens",
    "base_seed": 2026080422,
    "request_seed_method": "uint32_from_sha256_of_base_seed_nul_sample_id",
    "request_order_salt": "switchdoor-j4c-request-order-v1",
    "answer_extraction": (
        "suffix_after_last_think_end_marker_else_complete_decoded_suffix"
    ),
    "fresh_context_per_request": True,
    "single_completion": True,
    "content_based_retry": False,
}
FORMAL_FIELDS = [
    "activation_status",
    "model_binding",
    "formal_data_role",
    "formal_root_count",
    "active_paths",
    "primary_contrast",
    "generation_profile",
    "reuse_valid_j4a_structured_responses",
    "request_count",
]


def load_config(base: str | Path | None = None) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    value = read_json(root / "config/experiment.json")
    if not isinstance(value, dict):
        raise ContractError("experiment config must be one JSON object")
    validate_config(value)
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(f"{label} must be a positive integer")
    return value


def validate_config(config: Mapping[str, Any]) -> None:
    if (
        config.get("schema_version") != 1
        or config.get("protocol_id")
        != "switchdoor-j4c-evidence-path-comparison-v1"
        or config.get("stage") != "J4C"
        or config.get("status") != "post_result_frozen_diagnostic"
    ):
        raise ContractError("config identity differs from frozen J4C diagnostic v1")

    candidate = config.get("candidate_data")
    if not isinstance(candidate, Mapping):
        raise ContractError("candidate_data config is missing")
    roots = _positive_int(candidate.get("root_count"), "candidate_data.root_count")
    per_root = _positive_int(
        candidate.get("tasks_per_root"), "candidate_data.tasks_per_root"
    )
    tasks = _positive_int(candidate.get("task_count"), "candidate_data.task_count")
    if roots * per_root != tasks or candidate.get("independent_unit") != "root_id":
        raise ContractError("candidate count arithmetic or independent unit differs")
    if candidate.get("renderer") != "salient" or candidate.get("render_resolution") != 896:
        raise ContractError("candidate visual interface differs from 896-salient")

    if config.get("candidate_paths") != EXPECTED_PATHS:
        raise ContractError("candidate path list differs from J4C v1")
    path_contracts = config.get("path_contracts")
    if not isinstance(path_contracts, Mapping) or set(path_contracts) != set(EXPECTED_PATHS):
        raise ContractError("path contracts do not cover exactly the candidate paths")
    if (
        path_contracts["direct_rgb_public_input"].get("visual_preprocessing")
        != "bound_model_revision_default_without_resize_or_pixel_budget_override"
    ):
        raise ContractError("direct RGB visual preprocessing contract differs")
    if path_contracts["structured_observed_support"].get("observer_count") != 3:
        raise ContractError("observed-support observer count differs")
    if path_contracts["structured_predicted_query"].get("observer_count") != 9:
        raise ContractError("predicted-query observer count differs")
    if path_contracts["privileged_oracle_query_reference"].get("observer_count") != 3:
        raise ContractError("oracle-query observer count differs")

    fairness = config.get("fairness_contract")
    if not isinstance(fairness, Mapping):
        raise ContractError("fairness contract is missing")
    for field in (
        "same_root_and_sample_across_paths",
        "same_downstream_model_state_across_paths",
        "same_generation_profile_across_paths",
        "same_bound_revision_default_chat_template_across_paths",
        "same_output_contract_across_paths",
        "same_request_seed_within_sample_across_paths",
        "fresh_context_per_request",
        "one_path_payload_per_request",
        "native_information_budgets_are_not_equal",
        "report_input_size_and_inference_cost_by_path",
    ):
        if fairness.get(field) is not True:
            raise ContractError(f"fairness contract field must be true: {field}")

    output = config.get("output_contract")
    if not isinstance(output, Mapping):
        raise ContractError("output contract is missing")
    if output.get("exact_keys") != ["switch_mapping", "door_response"]:
        raise ContractError("output keys differ")
    if set(output.get("switch_mapping_values", [])) != {"same_color", "cross_color"}:
        raise ContractError("switch_mapping vocabulary differs")
    if set(output.get("door_response_values", [])) != {"open_only", "toggle"}:
        raise ContractError("door_response vocabulary differs")
    if output.get("semantic_repair") is not False or output.get("extra_text_allowed") is not False:
        raise ContractError("strict output contract differs")

    evaluation = config.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ContractError("evaluation config is missing")
    if (
        evaluation.get("primary_metric_family") != "root_macro_full_rule_exact"
        or evaluation.get("primary_contrast")
        != "structured_predicted_query_minus_direct_rgb_public_input"
        or evaluation.get("cluster_bootstrap_unit") != "root_id"
        or evaluation.get("secondary_metrics") != EXPECTED_SECONDARY_METRICS
        or evaluation.get("performance_gate") is not None
    ):
        raise ContractError("evaluation identity or no-gate contract differs")
    _positive_int(
        evaluation.get("cluster_bootstrap_resamples"),
        "evaluation.cluster_bootstrap_resamples",
    )
    _positive_int(
        evaluation.get("cluster_bootstrap_seed"),
        "evaluation.cluster_bootstrap_seed",
    )

    formal = config.get("formal_run")
    if not isinstance(formal, Mapping) or set(formal) != set(FORMAL_FIELDS):
        raise ContractError("formal_run fields differ")
    if (
        formal.get("activation_status") != "frozen_diagnostic"
        or formal.get("formal_data_role")
        != "paired_post_result_diagnostic_reused_from_j4a"
        or formal.get("formal_root_count") != roots
        or formal.get("active_paths") != EXPECTED_PATHS
        or formal.get("primary_contrast") != evaluation.get("primary_contrast")
        or formal.get("reuse_valid_j4a_structured_responses") is not False
        or formal.get("request_count") != tasks * len(EXPECTED_PATHS)
    ):
        raise ContractError("frozen diagnostic identity or denominator differs")

    model = formal.get("model_binding")
    if not isinstance(model, Mapping) or canonical_json(model) != canonical_json(
        EXPECTED_MODEL_BINDING
    ):
        raise ContractError("model binding differs from frozen J4C v1")

    generation = formal.get("generation_profile")
    if not isinstance(generation, Mapping) or canonical_json(
        generation
    ) != canonical_json(EXPECTED_GENERATION_PROFILE):
        raise ContractError("generation profile differs from frozen J4C v1")
