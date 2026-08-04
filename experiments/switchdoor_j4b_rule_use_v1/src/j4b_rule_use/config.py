from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .common import ContractError, package_root, read_json


EXPECTED_CONDITIONS = [
    "oracle_rule",
    "predicted_rule",
    "flip_mapping_rule",
    "flip_response_rule",
    "no_rule",
]
EXPECTED_PROBES = ["mapping_both_closed", "response_both_open"]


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
        or config.get("protocol_id") != "switchdoor-j4b-bare-rule-use-v1"
        or config.get("stage") != "J4B"
    ):
        raise ContractError("config identity differs from J4B v1")
    model = config.get("model")
    if not isinstance(model, Mapping):
        raise ContractError("model config is missing")
    if (
        not isinstance(model.get("model_id"), str)
        or not model.get("model_id")
        or not isinstance(model.get("revision"), str)
        or not model.get("revision")
        or model.get("adapter") is not None
        or model.get("new_training") is not False
        or model.get("precision") != "bfloat16"
        or model.get("quantization") != "none"
    ):
        raise ContractError("J4B must use the registered bare J4A model state")
    source = config.get("source")
    design = config.get("design")
    if not isinstance(source, Mapping) or not isinstance(design, Mapping):
        raise ContractError("source/design config is missing")
    if source.get("probe_roles") != EXPECTED_PROBES:
        raise ContractError("probe roles differ from the registered interventions")
    if config.get("conditions") != EXPECTED_CONDITIONS:
        raise ContractError("condition list differs from J4B v1")
    roots = _positive_int(source.get("root_count"), "source.root_count")
    rules = _positive_int(source.get("rules_per_root"), "source.rules_per_root")
    probes = _positive_int(
        source.get("probes_per_sample"), "source.probes_per_sample"
    )
    request_count = _positive_int(
        design.get("request_count"), "design.request_count"
    )
    expected = roots * rules * probes * len(EXPECTED_CONDITIONS)
    if request_count != expected or design.get("requests_per_sample") != (
        probes * len(EXPECTED_CONDITIONS)
    ):
        raise ContractError("request count arithmetic differs from the factorial panel")
    if (
        design.get("independent_unit") != "root_id"
        or design.get("fresh_context_per_request") is not True
        or design.get("single_completion") is not True
        or design.get("content_based_retry") is not False
    ):
        raise ContractError("request independence/retry contract differs")
    generation = config.get("generation_profile")
    if not isinstance(generation, Mapping):
        raise ContractError("generation profile is missing")
    if generation.get("enable_thinking") is not True:
        raise ContractError("J4B primary profile must use thinking")
    _positive_int(generation.get("max_new_tokens"), "max_new_tokens")
    _positive_int(generation.get("base_seed"), "base_seed")
    output = config.get("output_contract")
    if not isinstance(output, Mapping) or output.get("exact_keys") != ["red", "blue"]:
        raise ContractError("output contract differs")
    if set(output.get("door_values", [])) != {"open", "closed"}:
        raise ContractError("output door values differ")
    evaluation = config.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ContractError("evaluation config is missing")
    if (
        evaluation.get("primary_metric")
        != "root_macro_causal_rule_use_exact"
        or evaluation.get("performance_gate") is not None
    ):
        raise ContractError("primary metric or no-gate contract differs")
    _positive_int(
        evaluation.get("cluster_bootstrap_resamples"),
        "cluster_bootstrap_resamples",
    )
    confidence = evaluation.get("confidence_level")
    if not isinstance(confidence, (int, float)) or not 0 < float(confidence) < 1:
        raise ContractError("confidence level must lie in (0, 1)")
