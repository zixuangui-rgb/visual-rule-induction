"""Load and validate the machine-readable J8 scientific contract."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import CANONICAL_ACTIONS, PROTOCOL_ID, TRAINING_EPOCHS, ContractError


def package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return package_root() / "config" / "experiment.json"


def _mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def validate_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != 1 or config.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("J8 protocol identity differs")
    if config.get("stage") != "J8":
        raise ContractError("J8 stage differs")

    predictor = _mapping(config.get("predictor"), label="predictor")
    if (
        predictor.get("protocol_id") != "switchdoor-j2f-replay-balanced-retention-v1"
        or predictor.get("seed") != 2026073101
        or predictor.get("checkpoint_sha256")
        != "b0ca88f8e1f735291c59c22c6864e6d231f31ed164321a5a4c738c4a80177081"
        or predictor.get("parameter_count") != 1014584
        or predictor.get("candidate_actions") != list(CANONICAL_ACTIONS)
        or predictor.get("branch_horizon_steps") != 1
        or predictor.get("frozen") is not True
        or predictor.get("no_clipping_normalization_or_reencoding") is not True
    ):
        raise ContractError("predictor action/branch contract differs")
    if _mapping(predictor.get("architecture"), label="predictor.architecture") != {
        "d_model": 128,
        "history_patch_dim": 24,
        "transformer_layers": 2,
        "attention_heads": 4,
        "feedforward_dim": 256,
        "dropout": 0.0,
        "action_embedding_dim": 32,
        "action_vocabulary_size": 5,
    }:
        raise ContractError("predictor architecture differs")
    encoder = _mapping(config.get("encoder"), label="encoder")
    if (
        encoder.get("latent_shape") != [49, 768]
        or encoder.get("pool_grid") != [7, 7]
        or encoder.get("frozen") is not True
        or encoder.get("preprocessing")
        != {
            "input_format": "PNG",
            "input_color_mode": "RGB",
            "input_resolution": [896, 896],
            "resize_short_edge": 384,
            "resize_interpolation": "bilinear",
            "center_crop": [384, 384],
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "encoder_input_frames": 1,
            "native_patch_grid": [24, 24],
            "pooling_device": "cpu",
            "pooling_operation": "adaptive_avg_pool2d",
            "cache_dtype": "float16",
        }
    ):
        raise ContractError("encoder latent contract differs")
    if (
        encoder.get("model_id") != "facebookresearch/vjepa2_1_vit_base_384"
        or encoder.get("source_commit") != "204698b45b3712590f06245fbfba32d3be539812"
        or encoder.get("checkpoint_sha256")
        != "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
    ):
        raise ContractError("encoder identity differs")

    j6 = _mapping(config.get("j6_start"), label="j6_start")
    if (
        j6.get("protocol_id") != "switchdoor-j6-direct-observed-jepa-latent-sft-v1"
        or j6.get("recipe") != "projector_only"
        or j6.get("epoch") != 3
        or j6.get("seed") != 2026080811
        or j6.get("projector_artifact_binding")
        != "runtime_must_record_full_sha256_before_preflight"
    ):
        raise ContractError("J6 starting point differs")
    language = _mapping(config.get("language_model"), label="language_model")
    if language != {
        "model_id": "Qwen/Qwen3.5-9B",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "base_weights_frozen": True,
        "token_embeddings_frozen": True,
        "lm_head_frozen": True,
    }:
        raise ContractError("language-model identity or frozen scope differs")
    if _mapping(config.get("system_prompt"), label="system_prompt") != {
        "file": "prompts/policy_action.txt",
        "sha256": "06934c75547946cf39f00db0017fe26f230873abc4d06a2eb205d99cedddf12b",
    }:
        raise ContractError("system prompt identity differs")
    projector = _mapping(config.get("projector"), label="projector")
    if projector != {
        "initialization": "registered_J6_projector_checkpoint",
        "input_dim": 768,
        "patch_count": 49,
        "soft_tokens_per_frame": 4,
        "resampler_heads": 8,
        "mlp_width": 2048,
        "dropout": 0.0,
        "parameter_dtype": "float32",
        "shared_across_all_support_query_and_branch_frames": True,
    }:
        raise ContractError("projector contract differs")

    data = _mapping(config.get("data"), label="data")
    counts = _mapping(data.get("root_counts"), label="data.root_counts")
    if counts != {
        "preflight": 16,
        "train": 1024,
        "dev": 128,
        "confirmation": 256,
    }:
        raise ContractError("root counts differ")
    if _mapping(data.get("split_seeds"), label="data.split_seeds") != {
        "preflight": 2026081101,
        "train": 2026081102,
        "dev": 2026081103,
        "confirmation": 2026081104,
    }:
        raise ContractError("split seeds differ")
    if _mapping(
        data.get("prior_semantic_orbit_registry"),
        label="data.prior_semantic_orbit_registry",
    ) != {
        "file": "upstream/prior_semantic_orbits.json",
        "sha256": "cedab7115e3199bc7e1be461c6cb2c9ddd06270e6dcd6d2201d1b89f9c06d9f1",
        "unique_orbit_count": 6620,
        "semantic_unit": "complete_world_layout_including_agent_start",
    }:
        raise ContractError("prior semantic-orbit registry differs")
    if (
        data.get("split_unit") != "root_id"
        or data.get("rule_ids_per_root") != ["C0", "C1", "C2", "C3"]
        or data.get("task_roles_per_rule") != ["mapping_critical", "response_critical"]
        or data.get("registered_training_decisions_per_task") != 2
        or data.get("training_decisions_per_root") != 16
        or data.get("training_decisions_total") != 16384
        or data.get("move_direction_target_distribution") != "reported_not_forced"
        or data.get("layout_orientation")
        != "seeded_independent_uniform_D4_transform_per_role_reported_not_forced"
    ):
        raise ContractError("data denominator or grouping differs")

    arms = _mapping(config.get("arms"), label="arms")
    if set(arms) != {"predicted_branches", "current_repeat"}:
        raise ContractError("formal arm names differ")
    output = _mapping(config.get("action_output"), label="action_output")
    if (
        output.get("canonical_candidate_order") != list(CANONICAL_ACTIONS)
        or output.get("method")
        != "mean_conditional_log_likelihood_over_five_canonical_action_strings"
        or output.get("score_tie_break") != "earliest_canonical_candidate_order"
        or output.get("free_generation_is_not_the_formal_scorer") is not True
    ):
        raise ContractError("formal action candidate order differs")

    training = _mapping(config.get("training"), label="training")
    if (
        training.get("arms") != ["predicted_branches", "current_repeat"]
        or training.get("epochs") != TRAINING_EPOCHS
        or training.get("checkpoint_selection")
        != "none_use_fixed_epoch_3_for_every_arm_and_seed"
        or training.get("paired_training_seeds") != [2026081001, 2026081002, 2026081003]
        or training.get("paired_training_rng_reset_after_all_arm_specific_loading") is not True
        or training.get("global_batch_size") != 32
        or training.get("optimizer") != "adamw"
        or training.get("scheduler") != "cosine"
        or training.get("warmup_ratio") != 0.03
        or training.get("projector_learning_rate") != 0.0001
        or training.get("lora_learning_rate") != 0.00002
        or training.get("weight_decay") != 0.01
        or training.get("max_grad_norm") != 1.0
        or training.get("loss_scope") != "gold_action_candidate_target_tokens_only"
        or training.get("no_early_stopping") is not True
        or training.get("no_result_dependent_retry_or_seed_selection") is not True
        or training.get("performance_gate") is not None
    ):
        raise ContractError("training contract differs")
    lora = _mapping(training.get("lora"), label="training.lora")
    if lora != {
        "rank": 16,
        "alpha": 32,
        "dropout": 0.05,
        "target_scope": "resolved_language_backbone_q_k_v_o_gate_up_down_projections_only",
    }:
        raise ContractError("LoRA rank differs")

    evaluation = _mapping(config.get("evaluation"), label="evaluation")
    if (
        evaluation.get("primary_split") != "confirmation"
        or evaluation.get("primary_metric") != "root_macro_closed_loop_task_success"
        or evaluation.get("primary_contrast") != "predicted_branches_minus_current_repeat"
        or evaluation.get("independent_unit") != "root_id"
        or evaluation.get("paired_bootstrap_resamples") != 5000
        or evaluation.get("paired_bootstrap_seed") != 2026081091
        or evaluation.get("performance_gate") is not None
    ):
        raise ContractError("evaluation contract differs")
    controls = _mapping(config.get("mechanism_controls"), label="mechanism_controls")
    if (
        controls.get("cross_rule_donor_map")
        != {
            "C0": "C3",
            "C1": "C2",
            "C2": "C1",
            "C3": "C0",
        }
        or controls.get("controls_do_not_enter_training_or_checkpoint_selection") is not True
    ):
        raise ContractError("mechanism-control contract differs")
    visible = _mapping(config.get("model_visible_input"), label="model_visible_input")
    forbidden = visible.get("forbidden")
    if not isinstance(forbidden, list) or set(forbidden) != {
        "RGB_or_pixel_values",
        "symbolic_state_or_probe_or_observer_records",
        "gold_rule_or_C0_C3_identity",
        "agent_or_object_coordinates",
        "explicit_switch_interaction_counters",
        "gold_next_action_or_oracle_plan",
        "root_sample_split_condition_checkpoint_or_file_identity",
        "scorer_metadata",
    }:
        raise ContractError("model-visible forbidden-input contract differs")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = default_config_path() if path is None else Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read J8 config: {source}") from exc
    if not isinstance(value, dict):
        raise ContractError("J8 config must be one JSON object")
    validate_config(value)
    return value


def load_system_prompt(config: Mapping[str, Any], path: str | Path) -> str:
    """Load the one registered policy prompt by content, not runtime path."""

    source = Path(path)
    payload = source.read_bytes()
    expected = _mapping(config.get("system_prompt"), label="system_prompt").get("sha256")
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ContractError("system prompt content differs from the registered prompt")
    text = payload.decode("utf-8").strip()
    if not text:
        raise ContractError("system prompt is empty")
    return text


__all__ = [
    "default_config_path",
    "load_config",
    "load_system_prompt",
    "package_root",
    "validate_config",
]
