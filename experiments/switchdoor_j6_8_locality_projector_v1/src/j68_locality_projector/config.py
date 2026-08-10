from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "experiment.json"


class ConfigError(ValueError):
    pass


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
        raise ConfigError("config must be an object")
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
    if config.get("protocol_id") != "switchdoor-j6-8-locality-projector-v1":
        raise ConfigError("wrong protocol_id")
    suite = config.get("shared_suite_contract")
    if (
        not isinstance(suite, Mapping)
        or suite.get("protocol_id") != "switchdoor-j6-method-suite-v1"
        or suite.get("core_protocol_id") != "switchdoor-j6-method-core-v1"
        or suite.get("config_relative_path")
        != "../_shared/switchdoor_j6_method_core_v1/config/suite.json"
    ):
        raise ConfigError("shared suite binding is invalid")
    arms = config.get("arms")
    if not isinstance(arms, Mapping) or list(arms) != [
        "global16_reference",
        "local16_soft_grid",
    ]:
        raise ConfigError("J6.8 requires the registered ordered arm pair")
    if (
        arms["global16_reference"].get("projector") != "shared_global16"
        or arms["global16_reference"].get("checkpoint_source")
        != "suite_registry_recipe:common.global16_reference"
        or arms["local16_soft_grid"].get("projector")
        != "ordered_4x4_learned_queries_with_soft_2d_bias"
        or arms["global16_reference"].get("trained_by_this_package") is not False
        or arms["local16_soft_grid"].get("trained_by_this_package") is not True
    ):
        raise ConfigError("shared control binding changed")
    locality = config.get("locality_projector")
    paired = config.get("paired_design")
    evaluation = config.get("evaluation")
    if not all(isinstance(item, Mapping) for item in (locality, paired, evaluation)):
        raise ConfigError("locality/paired/evaluation contracts are required")
    bias = locality.get("fixed_bias")
    if (
        locality.get("query_grid") != [4, 4]
        or locality.get("query_order") != "row_major"
        or locality.get("query_content") != "same_paired_learned_queries_as_global16"
        or locality.get("attention_source") != "all_49_patches"
        or locality.get("hard_attention_window") is not False
        or locality.get("additional_global_mixer") is not False
        or locality.get("additional_trainable_head") is not False
        or locality.get("trainable_parameter_names_shapes_and_count_equal_to_global16")
        is not True
        or locality.get(
            "raw_trainable_parameters_copied_from_paired_global16_initialization"
        )
        is not True
        or not isinstance(bias, Mapping)
        or bias.get("type")
        != "negative_squared_normalized_2d_distance_over_two_sigma_squared"
        or bias.get("sigma") != 0.3333333333333333
        or bias.get("trainable") is not False
    ):
        raise ConfigError("locality projector contract changed")
    if (
        paired.get("same_root_order_within_seed") is not True
        or paired.get("control_reused_not_retrained") != "common.global16_reference"
        or evaluation.get("primary_contrast")
        != "local16_soft_grid_minus_global16_reference"
        or evaluation.get("mechanism_diagnostics")
        != ["attention_locality_mass", "soft_token_pairwise_cosine"]
        or evaluation.get("diagnostics_never_enter_model_input_loss_or_selection")
        is not True
    ):
        raise ConfigError("paired method comparison changed")
    _forbid_performance_gates(config)
