from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import ContractError, package_root, read_json


CONDITIONS = ("predicted_query", "oracle_query", "observed_support", "h2_only")
PROFILES = ("thinking_on", "thinking_off")


def load_config(base: str | Path | None = None) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    value = read_json(root / "config/experiment.json")
    validate_config(value)
    return value


def validate_config(config: dict[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ContractError("unsupported config schema")
    model = config.get("model", {})
    if (
        model.get("model_id") != "Qwen/Qwen3.5-9B"
        or not isinstance(model.get("revision"), str)
        or len(model["revision"]) != 40
        or model.get("adapter") is not None
        or model.get("new_training") is not False
        or model.get("precision") != "bfloat16"
        or model.get("quantization") != "none"
    ):
        raise ContractError("J4A must use the bound bare Qwen3.5-9B")
    data = config.get("data", {})
    roots = int(data.get("root_count", -1))
    tasks_per_root = int(data.get("tasks_per_root", -1))
    task_count = int(data.get("task_count", -1))
    h2_roots = int(data.get("h2_root_count", -1))
    off_roots = int(data.get("thinking_off_root_count", -1))
    if (
        roots <= 0
        or tasks_per_root != 4
        or task_count != roots * tasks_per_root
        or not 0 < h2_roots <= roots
        or not 0 < off_roots <= roots
        or set(data.get("conditions", {})) != set(CONDITIONS)
    ):
        raise ContractError("data denominators are internally inconsistent")
    expected_observers = {
        "predicted_query": 9,
        "oracle_query": 3,
        "observed_support": 3,
        "h2_only": 9,
    }
    if any(
        data["conditions"][condition].get("observer_count") != count
        for condition, count in expected_observers.items()
    ):
        raise ContractError("observer-member count contract differs")
    profiles = config.get("generation_profiles", {})
    if set(profiles) != set(PROFILES):
        raise ContractError("generation profile registry differs")
    if (
        profiles["thinking_on"].get("enable_thinking") is not True
        or profiles["thinking_off"].get("enable_thinking") is not False
        or profiles["thinking_on"].get("do_sample") is not True
        or profiles["thinking_on"].get("temperature") != 1.0
        or profiles["thinking_on"].get("top_p") != 0.95
        or profiles["thinking_on"].get("top_k") != 20
        or profiles["thinking_on"].get("presence_penalty") != 1.5
        or profiles["thinking_on"].get("reasoning_token_budget") != 2048
        or profiles["thinking_on"].get("answer_token_budget") != 64
        or profiles["thinking_on"].get("max_new_tokens") != 2112
        or profiles["thinking_on"].get("budget_enforcement")
        != "single_combined_max_new_tokens_only_no_hard_partition"
        or profiles["thinking_off"].get("do_sample") is not False
        or profiles["thinking_off"].get("max_new_tokens") != 64
        or any(
            profiles[name].get("request_seed_method")
            != "uint32_from_sha256_of_base_seed_nul_sample_id"
            for name in PROFILES
        )
    ):
        raise ContractError("thinking profile identity differs")
    on_count = task_count * 3 + h2_roots * tasks_per_root
    off_count = off_roots * tasks_per_root * 2
    expected = config.get("request_counts", {})
    if expected != {
        "thinking_on": on_count,
        "thinking_off": off_count,
        "total": on_count + off_count,
    }:
        raise ContractError("request count contract is inconsistent")
    output = config.get("output_dsl", {})
    if (
        output.get("exact_keys") != ["switch_mapping", "door_response"]
        or output.get("semantic_repair") is not False
        or output.get("extra_text_allowed") is not False
    ):
        raise ContractError("output DSL contract differs")
    if config.get("inference_contract") != {
        "answer_extraction": (
            "suffix_after_last_think_end_marker_else_complete_decoded_suffix"
        ),
        "semantic_postprocessing": "none",
        "request_context_management": (
            "fresh_chat_template_and_no_cross_request_kv_state"
        ),
    }:
        raise ContractError("inference contract differs")
    evaluation = config.get("evaluation", {})
    if (
        evaluation.get("primary_profile") != "thinking_on"
        or evaluation.get("primary_condition") != "predicted_query"
        or evaluation.get("independent_unit") != "root_id"
        or evaluation.get("missing_responses_require_completion") is not True
        or evaluation.get("infrastructure_runtime_errors_require_completion")
        is not True
        or evaluation.get(
            "model_returned_invalid_empty_or_truncated_answer_counts_as_wrong"
        )
        is not True
        or evaluation.get("performance_gate") is not None
    ):
        raise ContractError("evaluation contract differs")
