"""Load the compact, machine-readable scientific contract."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from .common import ContractError, canonical_json, load_json, sha256_file


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "experiment.json"


def package_path(relative: str) -> Path:
    path = (PACKAGE_ROOT / relative).resolve()
    try:
        path.relative_to(PACKAGE_ROOT.resolve())
    except ValueError as exc:
        raise ContractError(f"package path escapes package root: {relative}") from exc
    return path


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict):
        raise ContractError("experiment config must be an object")
    validate_config(value)
    return value


def validate_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ContractError("unsupported config schema_version")
    if config.get("protocol_id") != "switchdoor-rgb-model-confirmation-v1":
        raise ContractError("unexpected protocol_id")

    # The scientific config defines roles and measurements, never a concrete
    # model choice.  Concrete identities belong only in the pre-data runtime
    # binding, so future edits cannot silently reintroduce a family/scale lock.
    forbidden_model_selection_keys = {
        "model_id",
        "model_name",
        "model_family",
        "checkpoint_id",
        "checkpoint_path",
        "parameter_count",
        "training_method",
    }

    def nested_keys(value: Any) -> set[str]:
        if isinstance(value, Mapping):
            return {
                str(key)
                for key in value
            } | {
                child_key
                for child in value.values()
                for child_key in nested_keys(child)
            }
        if isinstance(value, list):
            return {
                child_key
                for child in value
                for child_key in nested_keys(child)
            }
        return set()

    if nested_keys(config) & forbidden_model_selection_keys:
        raise ContractError("scientific config contains a concrete model selector")
    training = config["training"]
    if (
        training.get("performed_in_this_protocol") is not False
        or training.get("required_selection_before_data") is not True
        or training.get("confirmation_may_not_select_model_or_checkpoint") is not True
    ):
        raise ContractError("training/selection boundary changed")
    inference = config["inference_contract"]
    if (
        inference.get("condition_roles")
        != ["candidate_model", "reference_model"]
        or inference.get("max_output_tokens_rule") != 64
        or inference.get("max_output_tokens_rule_use") != 128
        or inference.get("single_completion") is not True
        or inference.get("no_response_repair") is not True
        or inference.get("generation_profile_shared_between_conditions") is not True
        or inference.get("input_contract_shared_between_conditions") is not True
        or inference.get("model_specific_settings_source") != "runtime_binding"
    ):
        raise ContractError("inference contract changed")
    visual = config["visual_interface"]
    if (
        visual.get("condition_id") != "r896__salient__operational"
        or visual.get("resolution") != 896
        or visual.get("renderer") != "salient"
        or visual.get("prompt") != "operational"
        or visual.get("reselection_in_this_protocol") is not False
    ):
        raise ContractError("frozen visual interface changed")
    data = config["data"]
    required_counts = {
        "fresh_main_roots": 128,
        "visual_ood_roots": 64,
        "history_diagnostic_roots": 32,
        "rule_use_roots": 16,
        "rule_use_probes_per_episode": 2,
    }
    if any(data.get(key) != value for key, value in required_counts.items()):
        raise ContractError("registered panel size changed")
    if data.get("rules_per_root") != 4:
        raise ContractError("every root must be crossed with C0-C3")
    if (
        not isinstance(data.get("shard_assignment_seed"), int)
        or isinstance(data.get("shard_assignment_seed"), bool)
    ):
        raise ContractError("shard_assignment_seed must be a fixed integer")
    generation_family = data.get("generation_family", {})
    if (
        generation_family.get("source") != "parent_training_nuisance_family"
        or generation_family.get("layout_family") != "near"
        or generation_family.get("action_family") != "core"
    ):
        raise ContractError("fresh-main generation family changed")
    if data.get("generator_contract") != {
        "layout_families": {"near": {"switch_manhattan_distance": 1}},
        "action_families": {"core": [[1, 3], [3, 1], [3, 3]]},
        "history_length": {"minimum_actions": 7, "maximum_actions": 10},
    }:
        raise ContractError("model-neutral generator contract changed")
    if config["analysis"].get("performance_gate") is not None:
        raise ContractError("capability performance gates are forbidden here")
    analysis = config["analysis"]
    if analysis.get("missing_response_row") != (
        "infrastructure_incomplete_resume_the_same_fixed_request_before_scoring"
    ) or analysis.get("invalid_completion") != (
        "incorrect_and_retained_in_denominator_without_retry_or_repair"
    ):
        raise ContractError("fixed-denominator scoring/retry policy changed")
    contexts = config["rule_use"].get("contexts")
    if contexts != [
        "oracle_rule",
        "predicted_rule",
        "flip_mapping_rule",
        "flip_response_rule",
        "no_rule",
    ]:
        raise ContractError("rule-use contexts changed")
    panels = config["panels"]
    expected_panel_counts = {
        "fresh_main": (
            data["fresh_main_roots"],
            data["fresh_main_roots"] * data["rules_per_root"],
        ),
        "visual_ood": (
            data["visual_ood_roots"],
            data["visual_ood_roots"] * data["rules_per_root"],
        ),
        "final_frame_only": (
            data["history_diagnostic_roots"],
            data["history_diagnostic_roots"] * data["rules_per_root"],
        ),
        "empty_visual_evidence": (
            data["history_diagnostic_roots"],
            data["history_diagnostic_roots"] * data["rules_per_root"],
        ),
    }
    for panel, (roots, episodes) in expected_panel_counts.items():
        if (
            panels[panel].get("roots") != roots
            or panels[panel].get("episodes") != episodes
            or panels[panel].get("conditions")
            != ["candidate_model", "reference_model"]
        ):
            raise ContractError(f"panel/count/condition contract differs for {panel}")
    expected_rule_requests = (
        data["rule_use_roots"]
        * data["rules_per_root"]
        * data["rule_use_probes_per_episode"]
        * len(contexts)
    )
    if (
        panels["rule_use"].get("roots") != data["rule_use_roots"]
        or panels["rule_use"].get("episodes")
        != data["rule_use_roots"] * data["rules_per_root"]
        or panels["rule_use"].get("probes_per_episode")
        != data["rule_use_probes_per_episode"]
        or panels["rule_use"].get("contexts") != len(contexts)
        or panels["rule_use"].get("requests") != expected_rule_requests
        or panels["rule_use"].get("conditions") != ["candidate_model"]
    ):
        raise ContractError("rule-use panel contract differs")
    for logical_name, relative in config["prompts"].items():
        if logical_name == "sha256":
            continue
        if not isinstance(relative, str) or not package_path(relative).is_file():
            raise ContractError(f"missing prompt {logical_name}")
    registered = config["prompts"]["sha256"]
    for logical_name in ("visual", "rule_inference", "rule_use"):
        observed = sha256_file(package_path(config["prompts"][logical_name]))
        if registered.get(logical_name) != observed:
            raise ContractError(
                f"prompt hash differs for {logical_name}: {observed}"
            )


def config_sha256(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def composed_rule_prompt(config: Mapping[str, Any]) -> str:
    visual = package_path(config["prompts"]["visual"]).read_text(
        encoding="utf-8"
    ).strip()
    task = package_path(config["prompts"]["rule_inference"]).read_text(
        encoding="utf-8"
    ).strip()
    return visual + "\n\n" + task


def rule_use_prompt(config: Mapping[str, Any]) -> str:
    return package_path(config["prompts"]["rule_use"]).read_text(
        encoding="utf-8"
    ).strip()
