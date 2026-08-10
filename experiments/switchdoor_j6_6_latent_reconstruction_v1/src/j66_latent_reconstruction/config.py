from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "experiment.json"
EXPECTED_ARMS = {"alignment_only": False, "alignment_plus_latent_reconstruction": True}


class ConfigError(ValueError):
    """The machine-readable method contract is invalid."""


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
        raise ConfigError("experiment config must be a JSON object")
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
    if config.get("protocol_id") != "switchdoor-j6-6-latent-reconstruction-v1":
        raise ConfigError("wrong protocol_id")
    suite = config.get("shared_suite_contract")
    if (
        not isinstance(suite, Mapping)
        or suite.get("protocol_id") != "switchdoor-j6-method-suite-v1"
        or suite.get("core_protocol_id") != "switchdoor-j6-method-core-v1"
        or suite.get("config_relative_path")
        != "../_shared/switchdoor_j6_method_core_v1/config/suite.json"
    ):
        raise ConfigError("J6.6 must bind the frozen shared suite contract")
    arms = config.get("arms")
    if not isinstance(arms, Mapping) or set(arms) != set(EXPECTED_ARMS):
        raise ConfigError("J6.6 must contain exactly the two registered arms")
    for name, expected in EXPECTED_ARMS.items():
        if (
            not isinstance(arms[name], Mapping)
            or arms[name].get("latent_reconstruction") is not expected
        ):
            raise ConfigError(f"arm {name!r} changed")
    if (
        arms["alignment_only"].get("checkpoint_source")
        != "suite_registry_recipe:common.global16_reference"
        or arms["alignment_only"].get("trained_by_this_package") is not False
        or arms["alignment_plus_latent_reconstruction"].get("trained_by_this_package")
        is not True
    ):
        raise ConfigError("shared control binding changed")
    recon = config.get("reconstruction")
    paired = config.get("paired_design")
    evaluation = config.get("evaluation")
    if not all(isinstance(item, Mapping) for item in (recon, paired, evaluation)):
        raise ConfigError("reconstruction/paired/evaluation contracts are required")
    loss = recon.get("loss")
    if (
        not isinstance(loss, Mapping)
        or recon.get("decoder_input") != "pre_time_action_base_tokens_only"
        or recon.get("decoder_target")
        != "same_frame_raw_observed_jepa_latent_stop_gradient"
        or recon.get("decoder")
        != "49_fixed_output_queries_cross_attend_16_projected_memory_tokens"
        or recon.get("decoder_attention_heads") != 8
        or recon.get("decoder_mlp_width") != 2048
        or recon.get("target_normalization")
        != "parameter_free_layer_norm_over_latent_dimension"
        or recon.get("prediction_normalization")
        != "parameter_free_layer_norm_over_latent_dimension"
        or loss.get("normalized_mse_weight") != 0.5
        or loss.get("cosine_distance_weight") != 0.5
        or loss.get("weight_in_alignment_objective") != 0.1
        or loss.get("reduction")
        != "mean_frames_within_record_then_core_root_family_weights"
        or recon.get("target_or_latent_skip_connection") is not False
        or recon.get("rgb_reconstruction") is not False
        or recon.get("time_or_action_visible_to_decoder") is not False
        or recon.get("active_during_rule_sft") is not False
        or recon.get("discard_before_rule_sft_and_inference") is not True
    ):
        raise ConfigError("latent reconstruction contract changed")
    if (
        paired.get("same_raw_projector_initialization_within_seed") is not True
        or paired.get("control_reused_not_retrained") != "common.global16_reference"
        or paired.get("same_root_order_within_seed") is not True
        or evaluation.get("primary_contrast")
        != "alignment_plus_latent_reconstruction_minus_alignment_only"
        or evaluation.get("reconstruction_diagnostics")
        != [
            "normalized_mse",
            "mean_patch_cosine",
            "dataset_aggregated_variance_normalized_r2",
        ]
    ):
        raise ConfigError("paired method comparison changed")
    _forbid_performance_gates(config)
