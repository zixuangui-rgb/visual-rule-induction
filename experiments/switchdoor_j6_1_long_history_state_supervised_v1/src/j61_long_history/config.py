"""Strict loading for the J6.1 scientific configuration.

Runtime paths, devices, and framework choices deliberately do not live here.
They belong to the server-side runtime file; this module validates only the
parts that change the scientific question or the identity of cached features.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config" / "experiment.json"
SPLITS = ("train", "dev", "confirmation")
RULE_IDS = ("C0", "C1", "C2", "C3")
STATE_TARGET_FIELDS = (
    "agent_position",
    "red_switch_position",
    "blue_switch_position",
    "red_door_position",
    "red_door_state",
    "blue_door_position",
    "blue_door_state",
)
EXPECTED_ROOT_COUNTS = {"train": 1024, "dev": 128, "confirmation": 256}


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
        raise ConfigError(f"invalid JSON: {source}:{exc.lineno}:{exc.colno}") from exc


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


def _root_counts(data: Mapping[str, Any]) -> dict[str, int]:
    value = data.get("root_counts")
    if not isinstance(value, Mapping) or set(value) != set(SPLITS):
        raise ConfigError("data.root_counts must contain train/dev/confirmation exactly")
    return {
        split: _plain_int(value[split], label=f"data.root_counts.{split}")
        for split in SPLITS
    }


def confirmation_strata(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the four frozen confirmation strata in stable key order."""

    value = config["data"].get("confirmation_strata")
    if not isinstance(value, Mapping) or len(value) != 4:
        raise ConfigError("data.confirmation_strata must contain four strata")
    parsed: dict[str, dict[str, Any]] = {}
    total = 0
    source_splits: set[str] = set()
    for name in sorted(value):
        item = value[name]
        if not isinstance(name, str) or not name or not isinstance(item, Mapping):
            raise ConfigError("confirmation stratum names and values are invalid")
        roots = _plain_int(item.get("roots"), label=f"confirmation_strata.{name}.roots")
        source_split = item.get("source_split")
        if roots <= 0 or not isinstance(source_split, str) or not source_split:
            raise ConfigError(f"confirmation stratum {name!r} is invalid")
        if source_split in source_splits:
            raise ConfigError("confirmation strata must use distinct source splits")
        source_splits.add(source_split)
        total += roots
        parsed[name] = dict(item)
    if total != EXPECTED_ROOT_COUNTS["confirmation"]:
        raise ConfigError("confirmation strata must total exactly 256 roots")
    return parsed


def validate_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ConfigError("unsupported config schema_version")
    protocol_id = config.get("protocol_id")
    if not isinstance(protocol_id, str) or "j6" not in protocol_id.lower():
        raise ConfigError("protocol_id must identify the J6.1 experiment")

    task = config.get("task")
    if not isinstance(task, Mapping):
        raise ConfigError("task section is required")
    if task.get("environment") != "Switch-Door" or task.get("grid_size") != 7:
        raise ConfigError("J6.1 requires the fixed 7x7 Switch-Door environment")
    expected_actions = [
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    ]
    if task.get("actions") != expected_actions:
        raise ConfigError("Switch-Door action vocabulary changed")
    expected_rules = {
        "C0": {"switch_mapping": "same_color", "door_response": "open_only"},
        "C1": {"switch_mapping": "same_color", "door_response": "toggle"},
        "C2": {"switch_mapping": "cross_color", "door_response": "open_only"},
        "C3": {"switch_mapping": "cross_color", "door_response": "toggle"},
    }
    if task.get("rule_configs") != expected_rules:
        raise ConfigError("C0-C3 rule semantics changed")

    data = config.get("data")
    if not isinstance(data, Mapping):
        raise ConfigError("data section is required")
    if _root_counts(data) != EXPECTED_ROOT_COUNTS:
        raise ConfigError("formal root counts must be train/dev/confirmation=1024/128/256")
    if data.get("rule_episode_counts") != {
        "train": 4096,
        "dev": 512,
        "confirmation": 1024,
    }:
        raise ConfigError("formal episode counts must equal four rules per root")
    if (
        data.get("rules_per_root") != 4
        or data.get("split_unit") != "root_family_id"
        or data.get("independent_unit") != "root_family_id"
    ):
        raise ConfigError("each root must contain four rules and be the split unit")
    fields = data.get("state_target_fields")
    if not isinstance(fields, list) or tuple(fields) != STATE_TARGET_FIELDS:
        raise ConfigError("the complete seven-field state target contract changed")

    history = data.get("history_contract")
    if not isinstance(history, Mapping):
        raise ConfigError("data.history_contract is required")
    if (
        history.get("minimum_actions") != 7
        or history.get("maximum_actions") != 10
    ):
        raise ConfigError("formal histories must contain 7-10 actions (8-11 frames)")
    required_history_flags = (
        "same_rule_independent_actions_across_C0_C3",
        "unique_symbolic_rule_required",
        "unique_rendered_rule_required",
        "terminal_state_and_png_equal_across_rules",
        "all_declared_frames_must_reach_encoder",
    )
    if any(history.get(key) is not True for key in required_history_flags):
        raise ConfigError("one or more long-history scientific invariants are disabled")
    if (
        history.get("minimum_frames") != 8
        or history.get("maximum_frames") != 11
        or history.get("one_blocked_move_noop_at_each_switch") is not True
        or history.get("mapping_and_response_witness_required") is not True
        or history.get("all_cached_frame_latents_must_reach_bridge") is not True
        or history.get("short_history_actions") != ["INTERACT", "INTERACT"]
    ):
        raise ConfigError("frame range, witnesses, or bridge coverage contract changed")

    mapping = data.get("generator_source_split_mapping")
    conditions = data.get("train_dev_conditions")
    if (
        not isinstance(mapping, Mapping)
        or set(mapping) != {"train", "dev"}
        or not isinstance(conditions, Mapping)
        or set(conditions) != {"layout_family", "action_family"}
    ):
        raise ConfigError(
            "generator_source_split_mapping and train_dev_conditions differ"
        )
    for split in ("train", "dev"):
        if not isinstance(mapping[split], str) or not mapping[split]:
            raise ConfigError(f"generator source split for {split} is invalid")
    if any(
        not isinstance(conditions[key], str) or not conditions[key]
        for key in ("layout_family", "action_family")
    ):
        raise ConfigError("train/dev generator conditions are invalid")
    confirmation_strata(config)

    layout_families = data.get("layout_families")
    action_families = data.get("action_families")
    seeds = data.get("seeds")
    if not isinstance(layout_families, Mapping) or not layout_families:
        raise ConfigError("layout family definitions are required")
    if not isinstance(action_families, Mapping) or not action_families:
        raise ConfigError("action family definitions are required")
    if (
        conditions["layout_family"] not in layout_families
        or conditions["action_family"] not in action_families
    ):
        raise ConfigError("train/dev references an unknown generator family")
    for name, item in confirmation_strata(config).items():
        if (
            item.get("layout_family") not in layout_families
            or item.get("action_family") not in action_families
        ):
            raise ConfigError(
                f"confirmation stratum {name!r} references an unknown family"
            )
    if not isinstance(seeds, Mapping):
        raise ConfigError("data.seeds are required")
    source_splits = {str(mapping[split]) for split in ("train", "dev")} | {
        str(item["source_split"]) for item in confirmation_strata(config).values()
    }
    for source_split in source_splits:
        if source_split not in seeds:
            raise ConfigError(f"data.seeds lacks source split {source_split!r}")
    if not isinstance(seeds.get("opaque_ids"), int):
        raise ConfigError("data.seeds.opaque_ids must be an integer")

    if data.get("renderer") != "salient" or data.get("render_resolution") != 896:
        raise ConfigError("J6.1 uses the frozen r896 salient renderer")
    if (
        data.get("source_visual_orbits_disjoint_across_splits") is not True
        or data.get("source_pngs_disjoint_across_splits") is not True
        or data.get("exact_rule_balance_within_every_root") is not True
        or data.get("confirmation_never_enters_training_or_selection") is not True
        or data.get("model_visible_identifiers") is not False
    ):
        raise ConfigError("root/orbit/PNG isolation contract is disabled")

    encoder = config.get("encoder")
    if not isinstance(encoder, Mapping):
        raise ConfigError("encoder section is required")
    if (
        encoder.get("model_input_size") != 384
        or encoder.get("native_patch_grid") != [24, 24]
        or encoder.get("pool_grid") != [7, 7]
        or encoder.get("latent_shape") != [49, 768]
        or encoder.get("cache_dtype") != "float16"
        or encoder.get("frozen") is not True
    ):
        raise ConfigError("encoder output must remain frozen float16 [49,768]")

    language_model = config.get("language_model")
    if (
        not isinstance(language_model, Mapping)
        or language_model.get("model_id") != "Qwen/Qwen3.5-9B"
        or language_model.get("start_from_original_pretrained_checkpoint") is not True
        or language_model.get("base_weights_frozen") is not True
        or language_model.get("token_embeddings_frozen") is not True
        or language_model.get("lm_head_frozen") is not True
        or language_model.get("thinking") is not False
    ):
        raise ConfigError("registered frozen language-model contract changed")

    bridge = config.get("bridge")
    if not isinstance(bridge, Mapping):
        raise ConfigError("bridge section is required")
    if (
        bridge.get("input_tokens_per_frame") != 49
        or bridge.get("input_dim") != 768
        or bridge.get("soft_tokens_per_frame") != 16
        or bridge.get("four_token_ablation_soft_tokens_per_frame") != 4
        or bridge.get("shared_across_frames") is not True
        or bridge.get("temporal_transformer") is not False
        or bridge.get("learned_patch_position") is not True
    ):
        raise ConfigError("bridge compression or per-frame architecture changed")
    time_encoding = bridge.get("time_encoding")
    action_encoding = bridge.get("action_encoding")
    if (
        not isinstance(time_encoding, Mapping)
        or time_encoding.get("enabled") is not True
        or time_encoding.get("type") != "fixed_sinusoidal_frame_index"
        or time_encoding.get("added_to_each_visual_soft_token") is not True
        or not isinstance(action_encoding, Mapping)
        or action_encoding.get("enabled") is not True
        or action_encoding.get("type")
        != "learned_incoming_action_embedding_added_to_each_frame_visual_soft_token"
        or action_encoding.get("vocabulary")
        != ["START", *task["actions"]]
        or action_encoding.get("frame_zero_incoming_action") != "START"
        or action_encoding.get("action_text_also_visible_to_llm") is not True
    ):
        raise ConfigError("registered time/incoming-action bridge contract changed")
    state_head = bridge.get("state_head")
    if (
        not isinstance(state_head, Mapping)
        or state_head.get("input")
        != "each frame's projected visual soft tokens before time and incoming-action context"
        or state_head.get("pooling") != "mean_over_visual_soft_tokens"
        or state_head.get("targets")
        != [
            "agent_position",
            "red_switch_position",
            "blue_switch_position",
            "red_door_joint",
            "blue_door_joint",
        ]
        or state_head.get("represents_all_seven_state_fields") is not True
        or state_head.get("frozen_after_stage_a1") is not True
        or state_head.get("used_at_inference") is not False
    ):
        raise ConfigError("direct seven-field state-supervision contract changed")

    output = config.get("output_contract")
    expected_candidates = [
        '{"switch_mapping":"same_color","door_response":"open_only"}',
        '{"switch_mapping":"same_color","door_response":"toggle"}',
        '{"switch_mapping":"cross_color","door_response":"open_only"}',
        '{"switch_mapping":"cross_color","door_response":"toggle"}',
    ]
    if (
        not isinstance(output, Mapping)
        or output.get("exact_keys") != ["switch_mapping", "door_response"]
        or output.get("canonical_candidates") != expected_candidates
        or output.get("target_only_loss") is not True
        or output.get("synthetic_chain_of_thought") is not False
    ):
        raise ConfigError("rule output or target-only loss contract changed")

    training = config.get("training")
    if not isinstance(training, Mapping):
        raise ConfigError("training section is required")
    if (
        training.get("optimizer") != "adamw"
        or training.get("scheduler") != "cosine"
        or training.get("warmup_ratio") != 0.03
        or training.get("weight_decay") != 0.01
        or training.get("max_grad_norm") != 1.0
        or training.get("performance_gate") is not None
    ):
        raise ConfigError("shared optimizer or no-performance-gate contract changed")
    a1 = training.get("stage_a1_direct_state")
    a2 = training.get("stage_a2_language_alignment")
    stage_b = training.get("stage_b_rule_sft")
    if (
        not isinstance(a1, Mapping)
        or a1.get("epochs") != 2
        or a1.get("bridge_learning_rate") != 0.0002
        or a1.get("state_head_learning_rate") != 0.0003
        or a1.get("global_effective_batch") != 256
        or a1.get("loss")
        != "equal_mean_cross_entropy_over_agent_red_switch_blue_switch_red_door_joint_blue_door_joint"
        or a1.get("trainable_scope") != ["bridge", "state_head"]
    ):
        raise ConfigError("Stage A1 direct-state recipe changed")
    if (
        not isinstance(a2, Mapping)
        or a2.get("epochs") != 1
        or a2.get("balanced_frame_occurrences") != 8192
        or a2.get("bridge_learning_rate") != 0.0001
        or a2.get("global_effective_batch") != 64
        or a2.get("loss_weights")
        != {"state_json_target_tokens": 1.0, "frozen_state_head_anchor": 0.5}
        or a2.get("trainable_scope") != ["bridge"]
    ):
        raise ConfigError("Stage A2 language-alignment recipe changed")
    if (
        not isinstance(stage_b, Mapping)
        or stage_b.get("candidate_epochs") != [1, 2, 3, 4]
        or stage_b.get("trajectory_horizon_epochs") != 4
        or stage_b.get("bridge_learning_rate") != 0.00005
        or stage_b.get("lora_learning_rate") != 0.00002
        or stage_b.get("global_effective_batch") != 32
        or stage_b.get("loss_weights")
        != {"rule_target_tokens": 1.0, "frozen_state_head_anchor": 0.25}
    ):
        raise ConfigError("Stage B long-history rule-SFT recipe changed")

    arms = training.get("development_arms")
    expected_arms = {
        "full_projector_only",
        "full_projector_plus_lora",
        "four_token_projector_only",
        "short_history_projector_only",
        "no_state_anchor_projector_only",
        "matched_j6_reference",
    }
    if not isinstance(arms, Mapping) or set(arms) != expected_arms:
        raise ConfigError("development arm set changed")
    eligible = {
        name
        for name, arm in arms.items()
        if isinstance(arm, Mapping) and arm.get("selection_eligible") is True
    }
    if eligible != {"full_projector_only", "full_projector_plus_lora"}:
        raise ConfigError("only the two full recipes may enter model selection")
    if (
        arms["full_projector_only"].get("soft_tokens_per_frame") != 16
        or arms["full_projector_plus_lora"].get("soft_tokens_per_frame") != 16
        or arms["four_token_projector_only"].get("soft_tokens_per_frame") != 4
        or arms["short_history_projector_only"].get("history")
        != "registered_three_frame_witness"
        or arms["matched_j6_reference"].get("history")
        != "registered_three_frame_witness"
        or arms["matched_j6_reference"].get("soft_tokens_per_frame") != 4
        or arms["matched_j6_reference"].get("training_contract")
        != "j6_interface_matched_target_only_under_j61_budget"
    ):
        raise ConfigError("development ablation identity changed")
    final = training.get("final_training")
    if (
        training.get("selection_seed") != 2026081021
        or not isinstance(final, Mapping)
        or final.get("data")
        != "train_plus_dev_after_arm_recipe_and_epoch_are_frozen"
        or final.get("selected_full_arm_only") is not True
        or final.get("training_seeds")
        != [2026081031, 2026081032, 2026081033]
        or final.get("confirmation_opened_once_after_all_three_runs_complete")
        is not True
    ):
        raise ConfigError("selection/final confirmation protocol changed")

    evaluation = config.get("evaluation")
    if (
        not isinstance(evaluation, Mapping)
        or evaluation.get("primary_metric")
        != "root_macro_single_factor_edge_exact"
        or evaluation.get("candidate_scoring")
        != "mean_conditional_log_likelihood_over_four_canonical_rule_strings"
        or evaluation.get("state_metric_contract")
        != "decode the frozen A1 state head on unique frame-root associations; A2 state-language target loss is an optimization method, not a separately claimed generation result"
        or evaluation.get("independent_unit") != "root_family_id"
        or evaluation.get("diagnostics_do_not_enter_selection") is not True
        or evaluation.get("confirmation_strata")
        != ["iid", "layout_ood", "action_ood", "combined_ood"]
        or evaluation.get("paired_root_bootstrap_resamples") != 5000
        or evaluation.get("paired_root_bootstrap_seed") != 2026081099
        or evaluation.get("dev_inference_diagnostics")
        != [
            "history_masked",
            "cross_root_history_swap",
            "action_order_shuffled",
            "frame_order_shuffled",
        ]
        or evaluation.get("performance_gate") is not None
    ):
        raise ConfigError("evaluation/scoring contract changed")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict):
        raise ConfigError("experiment config must be one JSON object")
    validate_config(value)
    return value


def split_root_counts(config: Mapping[str, Any]) -> dict[str, int]:
    return _root_counts(config["data"])
