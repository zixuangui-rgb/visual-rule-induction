"""Load and validate the experiment's single machine-readable source of truth."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config" / "experiment.json"


class ConfigError(ValueError):
    """The scientific configuration is internally inconsistent."""


def load_json(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ConfigError(f"{path} contains non-finite JSON constant {value!r}")

    def object_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ConfigError(f"{path} contains duplicate JSON key {key!r}")
            value[key] = item
        return value

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=object_hook,
        parse_constant=reject_constant,
    )


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def prompt_bundle_sha256() -> str:
    """Fingerprint the complete preregistered model-visible prompt bundle."""

    prompt_root = PACKAGE_ROOT / "prompts"
    files = sorted(prompt_root.glob("*.txt"))
    if not files:
        raise ConfigError("prompt bundle is empty")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(PACKAGE_ROOT).as_posix().encode("utf-8")
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _protocol_sha256(config: Mapping[str, Any]) -> str:
    """Fingerprint the complete frozen scientific configuration."""

    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def load_config(
    path: str | Path = DEFAULT_CONFIG_PATH,
    *,
    require_resolved_profile: bool = False,
) -> dict[str, Any]:
    value = load_json(Path(path))
    if not isinstance(value, dict):
        raise ConfigError("experiment config must be a JSON object")
    validate_config(value, require_resolved_profile=require_resolved_profile)
    return value


def parse_condition_id(condition_id: str) -> dict[str, Any]:
    parts = condition_id.split("__")
    if len(parts) != 3 or not parts[0].startswith("r"):
        raise ConfigError(f"invalid visual condition id: {condition_id!r}")
    try:
        resolution = int(parts[0][1:])
    except ValueError as exc:
        raise ConfigError(f"invalid visual resolution in {condition_id!r}") from exc
    renderer, prompt = parts[1], parts[2]
    if resolution not in {448, 896}:
        raise ConfigError("visual resolution must be 448 or 896")
    if renderer not in {"legacy", "salient"}:
        raise ConfigError("renderer must be legacy or salient")
    if prompt not in {"legacy", "operational"}:
        raise ConfigError("prompt must be legacy or operational")
    return {
        "condition_id": condition_id,
        "resolution": resolution,
        "renderer": renderer,
        "prompt": prompt,
    }


def selected_visual_profile(config: Mapping[str, Any]) -> dict[str, Any]:
    section = config["visual_profile_selection"]
    selected = section["selected_condition_id"]
    if selected is None:
        raise ConfigError("visual profile must be frozen in the package config")
    if selected not in section["allowed_condition_ids"]:
        raise ConfigError("selected visual profile is not an allowed condition")
    return parse_condition_id(selected)



def validate_config(
    config: Mapping[str, Any],
    *,
    require_resolved_profile: bool = False,
) -> None:
    if config.get("schema_version") != 1:
        raise ConfigError("unsupported config schema version")
    if config.get("protocol_id") != (
        "qwen35-9b-switchdoor-dynamic-rule-lora-baseline-v1"
    ):
        raise ConfigError("unexpected protocol id")
    model = config["model"]
    if model["model_id"] != "Qwen/Qwen3.5-9B":
        raise ConfigError("formal protocol pins Qwen/Qwen3.5-9B")
    if model["revision"] != (
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    ):
        raise ConfigError("formal protocol pins one model revision")
    if model["precision"] != "bfloat16":
        raise ConfigError("formal protocol pins bfloat16")
    if model["quantization"] != "none":
        raise ConfigError("formal baseline is unquantized; QLoRA is a new protocol")
    if (
        model.get("trust_remote_code") is not False
        or model.get("fallback_model_allowed") is not False
    ):
        raise ConfigError("formal model loading policy changed")

    task = config["task"]
    if (
        task.get("environment") != "Switch-Door"
        or task.get("grid_size") != 7
        or task.get("actions")
        != [
            "MOVE_UP",
            "MOVE_DOWN",
            "MOVE_LEFT",
            "MOVE_RIGHT",
            "INTERACT",
        ]
        or task.get("movement_semantics")
        != (
            "Moving into a wall, closed door, or boundary is a "
            "deterministic no-op."
        )
        or task.get("interaction_semantics")
        != (
            "INTERACT affects only the switch under the agent; elsewhere "
            "it is a deterministic no-op."
        )
        or task.get("initial_doors")
        != {"red": "closed", "blue": "closed"}
        or task.get("rule_fields")
        != {
            "switch_mapping": ["same_color", "cross_color"],
            "door_response": ["open_only", "toggle"],
        }
    ):
        raise ConfigError("Switch-Door environment contract changed")

    rule_configs = task["rule_configs"]
    expected_rules = {
        "C0": {
            "switch_mapping": "same_color",
            "door_response": "open_only",
        },
        "C1": {
            "switch_mapping": "same_color",
            "door_response": "toggle",
        },
        "C2": {
            "switch_mapping": "cross_color",
            "door_response": "open_only",
        },
        "C3": {
            "switch_mapping": "cross_color",
            "door_response": "toggle",
        },
    }
    if rule_configs != expected_rules:
        raise ConfigError("C0-C3 rule semantics changed")

    data = config["data"]
    if (
        data.get("scenario_group_is_independent_unit") is not True
        or data.get("independence_cluster_key") != "root_family_id"
        or data.get("episodes_per_group") != 4
        or data.get("split_unit") != "scenario_group"
        or data.get("reject_whole_group_on_any_failure") is not True
        or data.get("exact_rule_balance_per_split") is not True
    ):
        raise ConfigError("scenario-group identity or balance contract changed")
    expected_splits = {
        "calibration",
        "train",
        "dev",
        "final_iid",
        "final_layout_ood",
        "final_action_ood",
        "final_combined_ood",
    }
    if set(data["splits"]) != expected_splits:
        raise ConfigError("formal split set changed")
    expected_split_contract = {
        "calibration": (64, "near", "core"),
        "train": (4096, "near", "core"),
        "dev": (256, "near", "core"),
        "final_iid": (256, "near", "core"),
        "final_layout_ood": (256, "far", "core"),
        "final_action_ood": (256, "near", "five"),
        "final_combined_ood": (512, "far", "five"),
    }
    for name, split in data["splits"].items():
        groups, layout_family, action_family = expected_split_contract[name]
        if (
            split["groups"] != groups
            or split["layout_family"] != layout_family
            or split["action_family"] != action_family
        ):
            raise ConfigError(f"{name} formal split contract changed")
        if split["episodes"] != split["groups"] * data["episodes_per_group"]:
            raise ConfigError(f"{name} episode count must equal groups times four")
        if split["layout_family"] not in data["layout_families"]:
            raise ConfigError(f"{name} uses an unknown layout family")
        if split["action_family"] not in data["action_families"]:
            raise ConfigError(f"{name} uses an unknown action family")
    if data["layout_families"] != {
        "near": {"switch_manhattan_distance": 1},
        "far": {"switch_manhattan_distance": 2},
    }:
        raise ConfigError("layout family definitions changed")
    if data["action_families"] != {
        "core": [[1, 3], [3, 1], [3, 3]],
        "five": [[1, 5], [5, 1]],
    }:
        raise ConfigError("action family definitions changed")
    required_history_contract = {
        "one_blocked_move_noop_at_each_switch",
        "unique_symbolic_rule_required",
        "unique_rendered_rule_required",
        "mapping_and_response_witness_required",
        "terminal_state_and_png_equal_across_rules",
        "all_declared_frames_must_reach_processor",
    }
    if any(
        data["history_contract"].get(key) is not True
        for key in required_history_contract
    ):
        raise ConfigError("a required history audit was disabled")
    if (
        data["history_contract"].get("minimum_actions") != 7
        or data["history_contract"].get("maximum_actions") != 10
    ):
        raise ConfigError("history length contract changed")
    if any(
        value is not True for value in data["cross_split_contract"].values()
    ):
        raise ConfigError("a required cross-split isolation check was disabled")
    if data["static_retention"] != {
        "layouts": 3,
        "states_per_layout": 12,
        "scenes": 36,
    }:
        raise ConfigError("static-retention panel changed")
    if data["seeds"] != {
        "calibration": 2026072811,
        "train": 2026072812,
        "dev": 2026072813,
        "final_iid": 2026072814,
        "final_layout_ood": 2026072815,
        "final_action_ood": 2026072816,
        "final_combined_ood": 2026072817,
        "opaque_ids": 2026072818,
        "controls": 2026072819,
        "bootstrap": 2026072820,
    }:
        raise ConfigError("registered data or analysis seeds changed")

    prompt = config["prompt_and_output"]
    expected_prompt_bundle_sha256 = (
        "5db5e6e667f770332e36d3c8dd7c3e3897622e6104f69c725b75fd606353fb4e"
    )
    if (
        prompt["model_visible_identifiers"] is not False
        or prompt["strict_json"] is not True
        or prompt["semantic_retry_count"] != 0
        or prompt.get("prompt_bundle_sha256")
        != expected_prompt_bundle_sha256
        or prompt_bundle_sha256() != expected_prompt_bundle_sha256
        or prompt["target_schema"]
        != {
            "switch_mapping": ["same_color", "cross_color"],
            "door_response": ["open_only", "toggle"],
        }
    ):
        raise ConfigError("prompt/output scoring contract changed")

    bare = config["bare_evaluation"]
    if bare["matched_primary"] != {
        "thinking": False,
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": 64,
        "seed": 2026072840,
    }:
        raise ConfigError("matched bare decoding contract changed")
    if bare["native_thinking_reference"] != {
        "thinking": True,
        "do_sample": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
        "reasoning_token_budget": 2048,
        "answer_token_budget": 64,
        "budget_enforcement": "single_combined_max_new_tokens_2112",
        "seeds": [2026072841, 2026072842, 2026072843],
        "interpretation": (
            "A separately reported native operating-point reference, not a "
            "one-variable causal ablation against greedy thinking-off."
        ),
    }:
        raise ConfigError("thinking-reference decoding contract changed")
    if (
        bare["fresh_context_per_episode"] is not True
        or bare["tools_allowed"] is not False
        or bare["test_time_retry"] is not False
    ):
        raise ConfigError("bare evaluation isolation contract changed")

    lora = config["lora"]
    if lora["tuning_train_groups"] != 1024:
        raise ConfigError("LoRA tuning subset changed")
    if lora["tuning_seed"] != 2026072850:
        raise ConfigError("LoRA tuning seed changed")
    if lora["final_training_groups"] != data["splits"]["train"]["groups"]:
        raise ConfigError("final LoRA training must use the complete train split")
    if lora["final_training_seeds"] != [
        2026072861,
        2026072862,
        2026072863,
    ]:
        raise ConfigError("final LoRA seeds changed")
    if lora["candidate_grid"] != {
        "rank": [16, 32],
        "learning_rate": [0.00005, 0.0001],
        "alpha_multiplier": 2,
        "dropout": 0.05,
        "candidate_epochs": [1, 2, 3],
    }:
        raise ConfigError("LoRA candidate grid changed")
    expected_lora_values = {
        "loss_scope": "assistant_completion_tokens_only",
        "thinking_during_training_and_evaluation": False,
        "base_model_precision": "bfloat16",
        "quantization": "none",
        "effective_batch_episodes": 64,
        "optimizer": "adamw_torch",
        "weight_decay": 0.01,
        "betas": [0.9, 0.999],
        "epsilon": 1e-08,
        "scheduler": "cosine",
        "warmup_ratio": 0.03,
        "max_grad_norm": 1.0,
        "packing": False,
        "input_truncation_allowed": False,
        "qlora_substitution_allowed": False,
        "schedule_horizon_epochs": 3,
    }
    if any(lora.get(key) != value for key, value in expected_lora_values.items()):
        raise ConfigError("fixed LoRA training contract changed")

    diagnostics = config["diagnostics"]
    if diagnostics["control_groups"] != 64:
        raise ConfigError("formal control panel must contain 64 groups")
    if diagnostics["control_conditions"] != [
        "normal_rgb",
        "oracle_symbolic",
        "blank_image",
        "final_frame_only",
        "action_shuffle",
        "cross_episode",
    ]:
        raise ConfigError("control condition set or order changed")
    if diagnostics["rule_use"] != {
        "groups": 16,
        "probes_per_episode": 2,
        "contexts": [
            "oracle_rule",
            "predicted_rule",
            "wrong_rule",
            "no_rule",
        ],
        "trained_as_auxiliary_task": False,
    }:
        raise ConfigError("rule-use diagnostic changed")
    if (
        diagnostics["control_source_split"] != "final_combined_ood"
        or diagnostics["control_models"]
        != ["bare_thinking_off", "each_final_lora_seed"]
        or diagnostics["cross_episode_scoring"]
        != [
            "recipient_ground_truth_accuracy",
            "donor_ground_truth_agreement",
        ]
        or any(
            value is not True
            for value in diagnostics["control_contract"].values()
        )
        or diagnostics["static_retention_models"]
        != ["bare_thinking_off", "each_final_lora_seed"]
    ):
        raise ConfigError("diagnostic comparison contract changed")

    analysis = config["analysis"]
    if (
        analysis["primary_endpoint"]
        != "rule_exact on final_combined_ood"
        or analysis["primary_contrast"]
        != (
            "mean of three matched thinking-off LoRA seeds minus frozen "
            "thinking-off"
        )
        or analysis["bootstrap_unit"] != "root_family_id"
        or analysis["confidence_level"] != 0.95
        or analysis["invalid_or_missing_semantic_output"]
        != "incorrect_in_fixed_denominator"
    ):
        raise ConfigError("primary analysis contract changed")
    if config["analysis"]["bootstrap_iterations"] != 10_000:
        raise ConfigError("formal bootstrap iteration count changed")
    if config["analysis"]["performance_thresholds_stop_execution"] is not False:
        raise ConfigError("model performance must never be an execution gate")
    interpretation = analysis["interpretation_rule_not_execution_gate"]
    if interpretation != {
        "minimum_mean_primary_gain": 0.05,
        "paired_interval_lower_bound_must_exceed": 0.0,
        "minimum_positive_lora_seeds": 2,
        "automatic_claim": (
            "clear paired rule-exact improvement in this frozen synthetic panel"
        ),
        "diagnostics_are_descriptive_not_binary_gates": True,
        "automatic_causal_rule_use_claim_allowed": False,
    }:
        raise ConfigError("interpretation rule changed")
    if any(value is not True for value in config["final_isolation"].values()):
        raise ConfigError("a required final-isolation rule was disabled")

    visual = config["visual_profile_selection"]
    expected_source_hashes = {
        "config/protocol.json": (
            "59e443a7c14226c72e09cd6a0ff0d693c14a0305b8254ade7f6898d297e7b2b6"
        ),
        "config/renderers.json": (
            "c66127c5d2ff0d3a6b46166e2403a49d7f5937ad60cbab7f3b6ec38868391f3d"
        ),
        "prompts/legacy.txt": (
            "ef44ed938c96a4dfb5c51f43546eb36a76dce38e1226d198064801cba7d28c47"
        ),
        "prompts/operational.txt": (
            "7ed208bd20510e11a3dd2d4d34002ee58d4108754c5d6e9e8c7dc7ed22856cd7"
        ),
    }
    expected_migrated_hashes = {
        "legacy": (
            "923d613ad27256e94e74febcb2fba2c0f3b56c80a716028de78d2b08201e05d5"
        ),
        "operational": (
            "0964a6d8387a5fcd5f7941b1d6617a4f048c027fc6d807392548f18676db45ad"
        ),
    }
    expected_source_prompt_bytes = {
        "legacy": 875,
        "operational": 1069,
    }
    if (
        visual["source_protocol_id"]
        != "qwen35-9b-switchdoor-state-perception-factorial-v1"
        or visual["policy"]
        != (
            "Freeze the upstream experiment owner's reported winner before any "
            "dynamic data generation, training, or evaluation; do not reselect "
            "the visual interface within this protocol."
        )
        or visual["baseline_condition_id"] != "r448__legacy__legacy"
        or visual["source_protocol_lock_sha256"]
        != "2e5da9a46c7433da05de41f3e95c250ac8ec01b604abf9113ba0cc31c5460a0c"
        or visual["source_scientific_input_hashes"] != expected_source_hashes
        or visual.get("source_prompt_utf8_bytes")
        != expected_source_prompt_bytes
        or visual["migrated_visual_prompt_sha256"] != expected_migrated_hashes
        or visual["freeze_before_formal_data_generation"] is not True
        or visual["reselection_within_protocol_allowed"] is not False
    ):
        raise ConfigError("visual-profile provenance contract changed")
    for prompt_name, expected_hash in expected_migrated_hashes.items():
        actual_hash = hashlib.sha256(
            (PACKAGE_ROOT / "prompts" / f"visual_{prompt_name}.txt").read_bytes()
        ).hexdigest()
        if actual_hash != expected_hash:
            raise ConfigError(
                f"migrated {prompt_name} visual prompt differs from its lock"
            )

    allowed = visual["allowed_condition_ids"]
    if len(allowed) != 8 or len(set(allowed)) != 8:
        raise ConfigError("visual profile candidate set must contain eight conditions")
    for condition_id in allowed:
        parse_condition_id(condition_id)
    selected = visual["selected_condition_id"]
    if selected != "r896__salient__operational" or selected not in allowed:
        raise ConfigError("the frozen visual profile changed")
    if visual["selection_basis"] != (
        "completed_upstream_result_reported_by_experiment_owner"
    ):
        raise ConfigError("visual selection basis changed")
    if visual["reported_upstream_result"] != {
        "condition_id": "r896__salient__operational",
        "task": "static_single_frame_state_readout",
        "metric": "full_exact",
        "percent": 88.9,
        "precision": "one_decimal_percentage_point",
        "reported_as_best_among_compared_conditions": True,
        "statistical_significance_claim": False,
        "source_artifact_in_package": False,
        "local_reverification_status": (
            "not_recomputed_without_the_upstream_result_artifact"
        ),
    }:
        raise ConfigError("reported upstream visual result changed")
    if require_resolved_profile:
        selected_visual_profile(config)
    if _protocol_sha256(config) != (
        "b7eae0422288f8efb0313959cecf89ea417538a02d3d28cc58b7e97843680e68"
    ):
        raise ConfigError(
            "an unregistered scientific config field differs from the "
            "protocol lock"
        )
