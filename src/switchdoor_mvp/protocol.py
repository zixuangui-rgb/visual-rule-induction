"""Strict protocol and environment-configuration loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping


PROTOCOL_ID = "qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3"
PROTOCOL_VERSION = 3
MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
PRIMARY_QUESTION = (
    "Can Qwen3.5-9B infer two executable hidden Switch-Door parameters from "
    "a visibly solvable chronological RGB history; does native thinking "
    "improve the frozen held-out result relative to non-thinking; and does "
    "off-mode language-side LoRA improve held-out end-to-end and semantic "
    "performance?"
)
ALLOWED_CLAIM = (
    "Interface-feasibility, paired thinking-ablation, and non-thinking "
    "language-side LoRA pilot evidence inside this fixed four-configuration "
    "synthetic environment."
)
LOCK_FILENAME = "protocol.lock.json"
PROVENANCE_RECORD = "docs/PROVENANCE_AND_DECISIONS.zh.md"
IMPLEMENTATION_SCOPE = (
    "Native RGB history to a fixed two-field hidden rule, paired frozen "
    "thinking ablation followed by off-mode language-side LoRA."
)


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generation_budget(
    protocol: Mapping[str, Any],
    task: str,
) -> int:
    """Return the one protocol-locked completion budget for a task."""

    decoding = _require_mapping(protocol.get("decoding"), "decoding")
    budgets = _require_mapping(
        decoding.get("max_new_tokens_by_task"),
        "decoding.max_new_tokens_by_task",
    )
    if set(budgets) != {
        "rule_inference",
        "perception",
        "temporal",
        "next_state",
    }:
        raise ValueError("task-specific generation budget keys differ")
    value = budgets.get(task)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"generation budget is invalid for task {task!r}")
    return value


def reasoning_generation_budget(
    protocol: Mapping[str, Any],
    task: str,
) -> int:
    """Return the protocol-locked free-reasoning budget for a supported task."""

    decoding = _require_mapping(protocol.get("decoding"), "decoding")
    budgets = _require_mapping(
        decoding.get("reasoning_max_new_tokens_by_task"),
        "decoding.reasoning_max_new_tokens_by_task",
    )
    if set(budgets) != {"rule_inference"}:
        raise ValueError("reasoning generation budget keys differ")
    value = budgets.get(task)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"reasoning generation budget is invalid for task {task!r}")
    return value


def scientific_contract_sha256(protocol: Mapping[str, Any]) -> str:
    """Hash scientific fields while excluding status and provenance packaging."""

    projection = {
        key: value
        for key, value in protocol.items()
        if key not in {"status", "provenance"}
    }
    return sha256_bytes(canonical_json_bytes(projection))


def validate_provenance(
    protocol: Mapping[str, Any],
    *,
    project_root: Path | None = None,
) -> dict[str, str]:
    """Validate the one self-contained decision record bound by the protocol."""

    provenance = _require_mapping(protocol.get("provenance"), "provenance")
    expected_keys = {
        "decision_record",
        "decision_record_sha256",
        "raw_sources_required_at_runtime",
        "implementation_scope",
    }
    if set(provenance) != expected_keys:
        raise ValueError(
            "provenance keys differ: "
            f"missing={sorted(expected_keys - set(provenance))}, "
            f"extra={sorted(set(provenance) - expected_keys)}"
        )
    if provenance.get("raw_sources_required_at_runtime") is not False:
        raise ValueError("raw meeting/plan sources must not be runtime dependencies")
    if provenance.get("implementation_scope") != IMPLEMENTATION_SCOPE:
        raise ValueError("provenance implementation_scope changed")

    relative = Path(str(provenance.get("decision_record", "")))
    if (
        relative.as_posix() != PROVENANCE_RECORD
        or relative.is_absolute()
        or ".." in relative.parts
    ):
        raise ValueError("provenance decision_record must be the in-repository record")
    expected_hash = provenance.get("decision_record_sha256")
    if not isinstance(expected_hash, str) or not re.fullmatch(
        r"[0-9a-f]{64}",
        expected_hash,
    ):
        raise ValueError("provenance decision_record_sha256 must be SHA-256")

    root = (project_root or experiment_root()).resolve(strict=True)
    unresolved_source = root / relative
    cursor = root
    for component in relative.parts:
        cursor = cursor / component
        if cursor.is_symlink():
            raise ValueError("provenance decision_record must not use symlinks")
    try:
        source = unresolved_source.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError("provenance decision_record is missing") from exc
    try:
        source.relative_to(root)
    except ValueError as exc:
        raise ValueError("provenance decision_record escapes project root") from exc
    if not source.is_file():
        raise ValueError("provenance decision_record must be a regular file")
    actual_hash = sha256_file(source)
    if actual_hash != expected_hash:
        raise ValueError(
            "provenance decision record hash mismatch: "
            f"expected {expected_hash}, got {actual_hash}"
        )
    return {relative.as_posix(): actual_hash}


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object")
    return value


def _load_protocol_lock() -> Mapping[str, Any]:
    path = experiment_root() / "config" / LOCK_FILENAME
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "protocol_id",
        "canonical_json_sha256",
        "source_file_sha256",
        "scientific_contract_sha256",
        "state",
        "note",
    }:
        raise ValueError("protocol release lock schema changed")
    if value["schema_version"] != 1 or value["protocol_id"] != PROTOCOL_ID:
        raise ValueError("protocol release lock identity changed")
    for key in (
        "canonical_json_sha256",
        "source_file_sha256",
        "scientific_contract_sha256",
    ):
        digest = value[key]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid digest in protocol release lock: {key}")
    return value


def validate_protocol(
    protocol: Mapping[str, Any],
    *,
    enforce_release_lock: bool = True,
) -> None:
    required_top_level = {
        "protocol_id",
        "protocol_version",
        "status",
        "provenance",
        "claim_boundary",
        "model",
        "task",
        "data",
        "renderer",
        "prompts",
        "decoding",
        "gates",
        "lora",
        "controls",
        "probes",
        "metrics",
        "statistics",
        "execution",
    }
    if set(protocol) != required_top_level:
        raise ValueError(
            "protocol top-level keys differ: "
            f"missing={sorted(required_top_level - set(protocol))}, "
            f"extra={sorted(set(protocol) - required_top_level)}"
        )
    if protocol["protocol_id"] != PROTOCOL_ID:
        raise ValueError("unexpected protocol_id")
    if protocol["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("unexpected protocol_version")

    provenance = _require_mapping(protocol["provenance"], "provenance")
    expected_provenance_keys = {
        "decision_record",
        "decision_record_sha256",
        "raw_sources_required_at_runtime",
        "implementation_scope",
    }
    if set(provenance) != expected_provenance_keys:
        raise ValueError("protocol provenance schema changed")
    if (
        provenance.get("decision_record")
        != PROVENANCE_RECORD
        or not isinstance(provenance.get("decision_record_sha256"), str)
        or not re.fullmatch(
            r"[0-9a-f]{64}",
            str(provenance["decision_record_sha256"]),
        )
        or provenance.get("raw_sources_required_at_runtime") is not False
        or provenance.get("implementation_scope") != IMPLEMENTATION_SCOPE
    ):
        raise ValueError("self-contained provenance contract changed")

    claim_boundary = _require_mapping(
        protocol["claim_boundary"],
        "claim_boundary",
    )
    if set(claim_boundary) != {
        "primary_question",
        "allowed_claim",
        "forbidden_claims",
    }:
        raise ValueError("claim boundary schema changed")
    if (
        claim_boundary.get("primary_question") != PRIMARY_QUESTION
        or claim_boundary.get("allowed_claim") != ALLOWED_CLAIM
    ):
        raise ValueError("primary thinking-ablation claim changed")
    forbidden_claims = claim_boundary.get("forbidden_claims")
    if (
        not isinstance(forbidden_claims, list)
        or any(not isinstance(value, str) or not value for value in forbidden_claims)
    ):
        raise ValueError("forbidden claim boundary changed")
    if (
        len(forbidden_claims) != len(set(forbidden_claims))
        or "JEPA is useful or unnecessary" not in forbidden_claims
    ):
        raise ValueError("forbidden claim boundary changed")

    model = _require_mapping(protocol["model"], "model")
    if model.get("model_id") != MODEL_ID:
        raise ValueError("formal model ID changed")
    if model.get("revision") != MODEL_REVISION:
        raise ValueError("formal model revision changed")
    if (
        model.get("official_task") != "image-text-to-text"
        or model.get("processor_loader") != "transformers.AutoProcessor"
        or model.get("model_loader")
        != "transformers.AutoModelForMultimodalLM"
        or model.get("trust_remote_code") is not False
    ):
        raise ValueError("formal model or processor loading contract changed")
    if model.get("fallback_model_allowed") is not False:
        raise ValueError("fallback model must remain disabled")
    if model.get("precision") != "bfloat16":
        raise ValueError("formal precision must remain bfloat16")
    if any(
        model.get(key) is not False
        for key in (
            "vision_encoder_trainable",
            "vision_connector_trainable",
            "embedding_trainable",
            "output_head_trainable",
        )
    ):
        raise ValueError("only a locked language-side LoRA may be trainable")
    processor = _require_mapping(
        model.get("processor_contract"),
        "model.processor_contract",
    )
    if (
        processor.get("fail_on_input_or_target_truncation") is not True
        or processor.get("packing") is not False
        or processor.get("preprocessor_config_and_chat_template_must_be_hashed")
        is not True
    ):
        raise ValueError("processor lock, no-truncation, and no-packing are required")

    task = _require_mapping(protocol["task"], "task")
    if (
        isinstance(task.get("grid_size"), bool)
        or not isinstance(task.get("grid_size"), int)
        or task["grid_size"] != 7
    ):
        raise ValueError("formal Switch-Door grid_size must remain seven")
    configs = _require_mapping(task.get("rule_configs"), "task.rule_configs")
    actual_configs = {
        (
            _require_mapping(value, f"rule_configs.{key}").get("switch_mapping"),
            _require_mapping(value, f"rule_configs.{key}").get("door_response"),
        )
        for key, value in configs.items()
    }
    expected_cross_product = {
        (mapping, response)
        for mapping in task["rule_fields"]["switch_mapping"]
        for response in task["rule_fields"]["door_response"]
    }
    if set(configs) != {"C0", "C1", "C2", "C3"}:
        raise ValueError("rule IDs must be C0-C3")
    if actual_configs != expected_cross_product or len(configs) != 4:
        raise ValueError("rule configs must be the full two-by-two cross product")
    history = _require_mapping(
        task.get("history_constraints"),
        "task.history_constraints",
    )
    for required_true in (
        "require_unique_compatible_rule",
        "require_unique_rendered_history",
        "require_rule_field_visual_witnesses",
        "require_minimum_switch_visibility",
        "require_terminal_public_state_equal_across_rules",
        "require_terminal_png_equal_across_rules",
        "diagnostic_path_must_avoid_doors_and_goal",
    ):
        if history.get(required_true) is not True:
            raise ValueError(f"history constraint must stay enabled: {required_true}")

    data = _require_mapping(protocol["data"], "data")
    if data.get("scenario_group_is_independent_unit") is not True:
        raise ValueError("scenario_group must remain the independent unit")
    if data.get("episodes_per_group") != len(configs):
        raise ValueError("every group must contain all four rule configurations")
    if (
        data.get("split_unit") != "scenario_group"
        or data.get("reject_whole_group_on_any_episode_failure") is not True
        or data.get("each_scenario_group_contains_all_rule_configs") is not True
    ):
        raise ValueError("group-level split and whole-group rejection are required")
    if (
        data.get("perception_fixture_count") != 32
        or data.get("temporal_fixture_count") != 16
        or data.get("perception_candidate_start") != 1_000_000
        or data.get("temporal_candidate_start") != 2_000_000
        or set(data.get("repeated_nuisance_balance_keys", []))
        != {
            "template_name",
            "movement_delta",
            "first_switch_color",
            "action_trace_sha256",
        }
    ):
        raise ValueError("independent visual calibration panel contract changed")
    split_balance = _require_mapping(
        data.get("split_marginal_balance"),
        "data.split_marginal_balance",
    )
    if split_balance != {
        "template_name_max_range": 1,
        "movement_delta_max_range": 1,
        "first_switch_color_max_range": 1,
        "candidate_pool_extra": 48,
    }:
        raise ValueError("split marginal-balance contract changed")
    splits = _require_mapping(data.get("splits"), "data.splits")
    if set(splits) != {"calibration", "train", "dev", "final"}:
        raise ValueError("formal split names changed")
    for name, raw_split in splits.items():
        split = _require_mapping(raw_split, f"data.splits.{name}")
        groups = split.get("groups")
        episodes = split.get("episodes")
        if (
            isinstance(groups, bool)
            or not isinstance(groups, int)
            or groups < 0
            or episodes != groups * data["episodes_per_group"]
        ):
            raise ValueError(f"split episodes must equal groups*4: {name}")

    renderer = _require_mapping(protocol["renderer"], "renderer")
    if (
        renderer.get("renderer_id") != "switchdoor-rgb-448-v2-visible-halo"
        or renderer.get("minimum_occupied_switch_visible_color_pixels") != 1000
        or renderer.get("minimum_occupied_switch_visible_color_fraction") != 0.6
        or
        renderer.get("metadata_allowed") is not False
        or renderer.get("text_overlay_allowed") is not False
        or renderer.get("width") != renderer.get("height")
    ):
        raise ValueError("renderer must be square, metadata-free, and text-free")

    prompts = _require_mapping(protocol["prompts"], "prompts")
    if set(prompts) != {
        "rule_rgb",
        "rule_oracle",
        "perception",
        "temporal",
        "rule_use",
        "rule_schema",
        "perception_schema",
        "temporal_schema",
        "next_state_schema",
    }:
        raise ValueError("prompt/schema path set changed")

    decoding = _require_mapping(protocol["decoding"], "decoding")
    expected_decoding_keys = {
        "thinking_strategy",
        "frozen_rule_inference_modes",
        "visual_calibration_mode",
        "oracle_gate_mode",
        "lora_training_mode",
        "lora_checkpoint_eval_mode",
        "lora_final_eval_mode",
        "do_sample",
        "num_beams",
        "max_new_tokens_by_task",
        "reasoning_max_new_tokens_by_task",
        "retry_count",
        "batch_size",
        "fresh_context_per_episode",
    }
    if set(decoding) != expected_decoding_keys:
        raise ValueError("decoding contract keys changed")
    if (
        decoding.get("thinking_strategy")
        != "free_reasoning_then_finite_answer"
        or decoding.get("frozen_rule_inference_modes") != ["off", "on"]
        or decoding.get("visual_calibration_mode") != "off"
        or decoding.get("oracle_gate_mode") != "on"
        or decoding.get("lora_training_mode") != "off"
        or decoding.get("lora_checkpoint_eval_mode") != "off"
        or decoding.get("lora_final_eval_mode") != "off"
    ):
        raise ValueError("thinking-mode assignment contract changed")
    if (
        decoding.get("retry_count") != 0
        or decoding.get("do_sample") is not False
        or decoding.get("num_beams") != 1
        or decoding.get("batch_size") != 1
    ):
        raise ValueError("formal generation must be deterministic with zero retry")
    if decoding.get("fresh_context_per_episode") is not True:
        raise ValueError("each episode must use a fresh context")
    for task in ("rule_inference", "perception", "temporal", "next_state"):
        generation_budget(protocol, task)
    if decoding.get("max_new_tokens_by_task") != {
        "rule_inference": 64,
        "perception": 160,
        "temporal": 192,
        "next_state": 96,
    }:
        raise ValueError("finite answer generation budgets changed")
    if reasoning_generation_budget(protocol, "rule_inference") != 2048:
        raise ValueError("free rule-reasoning generation budget changed")

    gates = _require_mapping(protocol["gates"], "gates")
    if set(gates) != {"G0", "G1", "G2", "G3", "G3T", "G4", "G5"}:
        raise ValueError("gate set changed")
    g1 = _require_mapping(gates["G1"], "gates.G1")
    if (
        g1.get("required_fraction") != 1.0
        or g1.get("require_zero_cross_label_collisions") is not True
        or g1.get("require_mapping_witness_fraction") != 1.0
        or g1.get("require_response_witness_fraction") != 1.0
    ):
        raise ValueError("visible history identifiability gate changed")
    g3 = _require_mapping(gates["G3"], "gates.G3")
    if (
        g3.get("fixtures") != data["perception_fixture_count"]
        or g3.get("minimum_parse") != 31
        or g3.get("minimum_correct_per_field") != 30
        or g3.get("minimum_joint_exact") != 29
    ):
        raise ValueError("single-frame visual gate changed")
    g3t = _require_mapping(gates["G3T"], "gates.G3T")
    if (
        g3t.get("fixtures") != data["temporal_fixture_count"]
        or g3t.get("transition_slots") != 2 * data["temporal_fixture_count"]
        or g3t.get("minimum_parse") != 15
        or g3t.get("minimum_correct_per_field") != 30
        or g3t.get("minimum_joint_exact") != 14
    ):
        raise ValueError("ordered temporal visual gate changed")
    g4 = _require_mapping(gates["G4"], "gates.G4")
    if g4 != {
        "name": "oracle_symbolic_rule_inference",
        "calibration_min_exact": 15,
        "calibration_total": 16,
        "dev_min_exact": 58,
        "dev_total": 64,
    }:
        raise ValueError("thinking-on oracle gate changed")

    lora = _require_mapping(protocol["lora"], "lora")
    if (
        lora.get("precision") != model.get("precision")
        or lora.get("rank") != 16
        or lora.get("effective_batch_size") != 16
        or lora.get("world_size_per_seed") != 1
        or lora.get("loss_scope") != "assistant_target_json_tokens_only"
    ):
        raise ValueError("formal LoRA scale, batch, precision, or loss changed")
    if (
        lora.get("optimizer") != "adamw_torch"
        or lora.get("optimizer_betas") != [0.9, 0.999]
        or lora.get("optimizer_epsilon") != 1e-08
        or lora.get("lr_scheduler") != "linear"
    ):
        raise ValueError("formal optimizer contract changed")
    target_policy = _require_mapping(
        lora.get("target_policy"),
        "lora.target_policy",
    )
    if target_policy.get("actual_module_names_must_be_locked") is not True:
        raise ValueError("exact LoRA target names must be locked before Stage A")

    controls = _require_mapping(protocol["controls"], "controls")
    strong_controls = controls.get("causal_negative_controls_for_signal_gate")
    if (
        controls.get("conditions")
        != [
            "normal_rgb",
            "oracle_symbolic",
            "blank_image",
            "final_frame_only",
            "action_shuffle",
            "cross_episode",
        ]
        or controls.get("derive_from_same_final_episodes") is not True
        or strong_controls != ["blank_image", "final_frame_only", "cross_episode"]
        or controls.get("diagnostic_only_controls") != ["action_shuffle"]
        or controls.get("action_shuffle_must_be_non_identity") is not True
        or controls.get("cross_episode_group_derangement") is not True
        or controls.get("cross_episode_donor_rule_must_differ") is not True
    ):
        raise ValueError("formal negative-control contract changed")

    probes = _require_mapping(protocol["probes"], "probes")
    expected_probe_keys = {
        "private_probes_per_episode",
        "private_probes_are_not_independent_samples",
        "require_pairwise_rule_distinguishability",
        "require_reachable_before_state",
        "require_rule_sensitive_transition",
        "minimum_pairwise_rule_separation",
        "maximum_wrong_rule_correct",
        "history_disjoint_transition_input_signature",
        "rule_use_subset_episodes",
        "rule_use_subset_distinct_groups",
        "rule_use_conditions",
        "private_probe_scope",
        "qwen_rule_use_scope",
    }
    if set(probes) != expected_probe_keys:
        raise ValueError("probe contract keys changed")
    novelty = _require_mapping(
        probes.get("history_disjoint_transition_input_signature"),
        "probes.history_disjoint_transition_input_signature",
    )
    if (
        probes.get("private_probes_per_episode") != 4
        or probes.get("private_probes_are_not_independent_samples") is not True
        or probes.get("require_pairwise_rule_distinguishability") is not True
        or probes.get("require_reachable_before_state") is not True
        or probes.get("require_rule_sensitive_transition") is not True
        or probes.get("minimum_pairwise_rule_separation") != 2
        or probes.get("maximum_wrong_rule_correct") != 2
        or novelty
        != {
            "version": "switchdoor-transition-input-v2",
            "require_private_probes": True,
            "require_rule_use": True,
        }
    ):
        raise ValueError("private probe contract changed")
    private_probe_scope = _require_mapping(
        probes.get("private_probe_scope"),
        "probes.private_probe_scope",
    )
    if private_probe_scope != {
        "frozen_thinking_modes": ["off", "on"],
        "include_all_registered_lora_seeds": True,
        "lora_thinking_mode": "off",
    }:
        raise ValueError("fixed-executor private-probe scope changed")
    qwen_rule_use_scope = _require_mapping(
        probes.get("qwen_rule_use_scope"),
        "probes.qwen_rule_use_scope",
    )
    if qwen_rule_use_scope != {
        "frozen_thinking_modes": ["off"],
        "include_all_registered_lora_seeds": True,
        "lora_thinking_mode": "off",
    }:
        raise ValueError("Qwen rule-use panel scope changed")

    metrics = _require_mapping(protocol["metrics"], "metrics")
    if set(metrics) != {
        "primary",
        "fixed_final_denominator",
        "thinking_ablation",
        "frozen_signal",
        "lora_gain",
        "ceiling_effect_threshold",
    }:
        raise ValueError("metric contract keys changed")
    if metrics.get("primary") != (
        "final_frozen_normal_rgb_thinking_on_minus_off_rule_exact_match"
    ):
        raise ValueError("primary paired thinking-ablation metric changed")
    if metrics.get("fixed_final_denominator") != splits["final"]["episodes"]:
        raise ValueError("final metric denominator must match final episode count")
    thinking_ablation = _require_mapping(
        metrics.get("thinking_ablation"),
        "metrics.thinking_ablation",
    )
    if thinking_ablation != {
        "primary_contrast": (
            "frozen_normal_rgb_thinking_on_minus_off_rule_exact_match"
        ),
        "paired_on_same_episode": True,
        "report_both_arms_without_selection": True,
        "minimum_mean_exact_gain": 0.1,
        "paired_bootstrap_lower_bound_must_exceed": 0.0,
    }:
        raise ValueError("paired thinking-ablation metric contract changed")
    lora_gain = _require_mapping(
        metrics.get("lora_gain"),
        "metrics.lora_gain",
    )
    if lora_gain != {
        "baseline_thinking_mode": "off",
        "minimum_seeds_improving": 2,
        "minimum_mean_exact_gain": 0.15,
        "paired_bootstrap_lower_bound_must_exceed": 0.0,
        "minimum_margin_over_strongest_causal_negative_control": 0.15,
        "minimum_private_probe_episode_gain": 0.1,
    }:
        raise ValueError("LoRA gain decision contract changed")
    if metrics.get("frozen_signal") != {
        "minimum_exact_match": 0.5,
        "minimum_margin_over_strongest_causal_negative_control": 0.15,
    }:
        raise ValueError("frozen signal decision contract changed")
    if metrics.get("ceiling_effect_threshold") != 0.85:
        raise ValueError("ceiling-effect threshold changed")
    statistics = _require_mapping(protocol["statistics"], "statistics")
    if statistics != {
        "independent_unit": "scenario_group",
        "bootstrap_resampling_unit": "scenario_group",
        "bootstrap_replicates": 10_000,
        "bootstrap_seed": 2026072420,
        "confidence_level": 0.95,
        "require_frozen_exact_interval": True,
        "require_paired_control_margin_interval": True,
        "training_seed_inference_scope": (
            "three_registered_pilot_runs_only"
        ),
    }:
        raise ValueError("frozen statistical contract changed")

    execution = _require_mapping(protocol["execution"], "execution")
    expected_execution_keys = {
        "formal_order",
        "stage_a_must_precede_any_optimizer_step",
        "continue_to_g5_regardless_of_stage_a_accuracy",
        "stage_a_paired_mode_run_order",
        "core_prediction_budget",
        "formal_prediction_retry_allowed",
        "overwrite_completed_stage_allowed",
        "resume_requires_matching_release_signature",
    }
    if set(execution) != expected_execution_keys:
        raise ValueError("execution contract keys changed")
    if execution.get("formal_order") != [
        "STATIC_CHECKS",
        "SERVER_PREFLIGHT",
        "MODEL_COMPATIBILITY",
        "PREPARE_DATA",
        "G0_G2",
        "G3_G4",
        "FREEZE_RELEASE",
        "STAGE_A_FROZEN",
        "G5",
        "STAGE_B_LORA",
        "FINAL_EVALUATION",
        "REPORT",
    ]:
        raise ValueError("formal stage order changed")
    if execution.get("stage_a_must_precede_any_optimizer_step") is not True:
        raise ValueError("Stage A must precede any optimizer step")
    if execution.get("overwrite_completed_stage_allowed") is not False:
        raise ValueError("completed formal stages cannot be overwritten")
    if execution.get("resume_requires_matching_release_signature") is not True:
        raise ValueError("formal resume must require the same release signature")
    if (
        execution.get("formal_prediction_retry_allowed") is not False
        or execution.get("continue_to_g5_regardless_of_stage_a_accuracy") is not True
    ):
        raise ValueError("formal order or retry contract changed")

    paired_order = _require_mapping(
        execution.get("stage_a_paired_mode_run_order"),
        "execution.stage_a_paired_mode_run_order",
    )
    seeds = _require_mapping(data.get("seeds"), "data.seeds")
    expected_paired_order = {
        "unit": "scenario_group_block",
        "group_size": data["episodes_per_group"],
        "paired_arms_adjacent": True,
        "final_scenario_groups": splits["final"]["groups"],
        "balance": "exact_half_off_first_exact_half_on_first",
        "order_seed_source": "data.seeds.run_order",
        "order_seed": seeds.get("run_order"),
    }
    if paired_order != expected_paired_order:
        raise ValueError("Stage A paired thinking-mode run order changed")
    if (
        paired_order["group_size"] != 4
        or paired_order["final_scenario_groups"] != 32
        or paired_order["final_scenario_groups"] % 2 != 0
        or paired_order["order_seed"] != 2026072407
    ):
        raise ValueError("Stage A paired run-order balance or seed changed")

    core_budget = _require_mapping(
        execution.get("core_prediction_budget"),
        "execution.core_prediction_budget",
    )
    expected_core_prediction_upper_bound = (
        gates["G3"]["fixtures"]
        + gates["G3T"]["fixtures"]
        + gates["G4"]["calibration_total"]
        + gates["G4"]["dev_total"]
        + len(decoding["frozen_rule_inference_modes"])
        * len(controls["conditions"])
        * splits["final"]["episodes"]
        + len(lora["seeds"])
        * len(controls["conditions"])
        * splits["final"]["episodes"]
        + (
            len(qwen_rule_use_scope["frozen_thinking_modes"])
            + (
                len(lora["seeds"])
                if qwen_rule_use_scope[
                    "include_all_registered_lora_seeds"
                ]
                else 0
            )
        )
        * len(probes["rule_use_conditions"])
        * probes["rule_use_subset_episodes"]
        + len(lora["seeds"])
        * (lora["max_training_steps"] // lora["eval_interval_steps"])
        * splits["dev"]["episodes"]
        + (gates["G5"]["max_optimizer_steps"] // gates["G5"]["eval_interval_steps"])
        * gates["G5"]["examples"]
        + gates["G5"]["examples"]
    )
    if core_budget != {
        "unit": "top_level_prediction",
        "upper_bound": expected_core_prediction_upper_bound,
        "excludes": ["MODEL_COMPATIBILITY", "T20"],
        "thinking_on_two_stage_counts_as_one_prediction": True,
        "not_low_level_generate_call_count": True,
    }:
        raise ValueError("formal core prediction-budget contract changed")
    if expected_core_prediction_upper_bound != 6480:
        raise ValueError("formal core prediction upper bound must remain 6480")

    if enforce_release_lock:
        release_lock = _load_protocol_lock()
        expected_scientific = release_lock["scientific_contract_sha256"]
        actual_scientific = scientific_contract_sha256(protocol)
        if actual_scientific != expected_scientific:
            raise ValueError(
                "scientific protocol contract differs from "
                "config/protocol.lock.json"
            )
        expected = release_lock["canonical_json_sha256"]
        actual = sha256_bytes(canonical_json_bytes(dict(protocol)))
        if actual != expected:
            raise ValueError(
                "protocol differs from config/protocol.lock.json; "
                "update the plan, protocol, docs, tests, and lock together"
            )


def load_protocol(path: Path | None = None) -> dict[str, Any]:
    protocol_path = path or experiment_root() / "config" / "protocol.json"
    release_lock = _load_protocol_lock()
    actual_source_hash = sha256_file(protocol_path)
    if actual_source_hash != release_lock["source_file_sha256"]:
        raise ValueError(
            "protocol source bytes differ from config/protocol.lock.json; "
            f"expected {release_lock['source_file_sha256']}, got {actual_source_hash}"
        )
    value = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("protocol must be a JSON object")
    validate_protocol(value)
    validate_provenance(value, project_root=experiment_root())
    return value


ALLOWED_SERVER_TOP_LEVEL = {
    "schema_version",
    "python_executable",
    "repository_root",
    "model_cache_dir",
    "prepared_root",
    "runs_root",
    "network",
    "runtime",
    "scheduler",
    "change_control",
}

ALLOWED_SERVER_NESTED = {
    "network": {
        "allow_download_during_preparation",
        "offline_during_formal_run",
    },
    "runtime": {
        "visible_gpu_ids",
        "evaluation_gpu_id",
        "max_parallel_lora_jobs",
        "dataloader_workers",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "world_size_per_lora_job",
        "attention_implementation",
        "device_map_strategy",
        "gradient_checkpointing",
        "require_bfloat16",
        "expected_gpu_name_contains",
    },
    "scheduler": {"kind", "wall_clock_hours"},
    "change_control": {"approved_environment_deviations"},
}


def validate_server_config(value: Mapping[str, Any], protocol: Mapping[str, Any]) -> None:
    if set(value) != ALLOWED_SERVER_TOP_LEVEL:
        raise ValueError(
            "server config keys differ: "
            f"missing={sorted(ALLOWED_SERVER_TOP_LEVEL - set(value))}, "
            f"extra={sorted(set(value) - ALLOWED_SERVER_TOP_LEVEL)}"
        )
    if value.get("schema_version") != 1:
        raise ValueError("unsupported server config version")
    for section, allowed in ALLOWED_SERVER_NESTED.items():
        actual = _require_mapping(value[section], f"server.{section}")
        if set(actual) != allowed:
            raise ValueError(
                f"server.{section} keys differ: "
                f"missing={sorted(allowed - set(actual))}, "
                f"extra={sorted(set(actual) - allowed)}"
            )
    banned_scientific_keys = {
        "model",
        "model_id",
        "revision",
        "prompt",
        "learning_rate",
        "rank",
        "alpha",
        "seed",
        "splits",
        "threshold",
    }

    def walk(node: object, path: tuple[str, ...] = ()) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if key in banned_scientific_keys:
                    raise ValueError(
                        "server config cannot override scientific field: "
                        + ".".join((*path, key))
                    )
                walk(child, (*path, key))
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, (*path, str(index)))

    walk(value)
    network = _require_mapping(value["network"], "server.network")
    if network.get("offline_during_formal_run") is not True:
        raise ValueError("formal execution must remain offline")
    runtime = _require_mapping(value["runtime"], "server.runtime")
    micro = runtime.get("micro_batch_size")
    accumulation = runtime.get("gradient_accumulation_steps")
    if not isinstance(micro, int) or isinstance(micro, bool) or micro <= 0:
        raise ValueError("micro_batch_size must be a positive integer")
    if (
        not isinstance(accumulation, int)
        or isinstance(accumulation, bool)
        or accumulation <= 0
    ):
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    world_size = runtime.get("world_size_per_lora_job")
    if world_size != protocol["lora"]["world_size_per_seed"]:
        raise ValueError("each LoRA seed must use the frozen single-GPU world size")
    effective = _require_mapping(protocol["lora"], "lora")["effective_batch_size"]
    if micro * accumulation * world_size != effective:
        raise ValueError(
            "server micro batch, accumulation, and world size must preserve "
            "effective batch size"
        )
    if runtime.get("max_parallel_lora_jobs") not in (1, 2, 3):
        raise ValueError("max_parallel_lora_jobs must be 1, 2, or 3")
    visible = runtime.get("visible_gpu_ids")
    evaluation_gpu = runtime.get("evaluation_gpu_id")
    if (
        not isinstance(visible, list)
        or not visible
        or len(set(visible)) != len(visible)
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in visible)
        or evaluation_gpu not in visible
    ):
        raise ValueError("visible_gpu_ids must be unique and contain evaluation_gpu_id")
    if runtime.get("attention_implementation") not in {
        "auto",
        "eager",
        "sdpa",
        "flash_attention_2",
    }:
        raise ValueError("unsupported attention implementation")
    if runtime.get("device_map_strategy") not in {"single_gpu", "explicit"}:
        raise ValueError("unsupported device map strategy")
    if runtime.get("require_bfloat16") is not True:
        raise ValueError("formal server must require bfloat16 capability")
    change_control = _require_mapping(
        value["change_control"],
        "server.change_control",
    )
    deviations = change_control.get("approved_environment_deviations")
    if (
        not isinstance(deviations, list)
        or len(deviations) != len(set(deviations))
        or any(
            not isinstance(item, str) or not item.strip()
            for item in deviations
        )
    ):
        raise ValueError(
            "approved_environment_deviations must be unique non-empty IDs"
        )


def load_server_config(
    path: Path,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("server config must be a JSON object")
    active_protocol = protocol or load_protocol()
    validate_server_config(value, active_protocol)
    return value
