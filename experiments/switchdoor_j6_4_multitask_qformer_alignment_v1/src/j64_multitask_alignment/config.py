"""Validate only the method-specific J6.4 contract.

All common data, model, schedule, seed and scoring facts live in the shared suite.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-j6-4-multitask-qformer-alignment-v1"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "experiment.json"


class ConfigError(ValueError):
    pass


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ConfigError(f"non-finite JSON value is forbidden: {value}")


def _reject_performance_gates(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "performance_gate":
                raise ConfigError("J6.4 has no method-local performance gate")
            _reject_performance_gates(item)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _reject_performance_gates(item)


def validate_config(config: Mapping[str, Any]) -> None:
    expected_keys = {
        "schema_version",
        "protocol_id",
        "stage",
        "status",
        "shared_suite_contract",
        "research_question",
        "claim_boundary",
        "arms",
        "hard_negatives",
        "multi_positive_itc",
        "itm",
        "paired_design",
        "evaluation",
        "excluded_objectives",
        "validity_failures",
    }
    if set(config) != expected_keys:
        raise ConfigError("J6.4 method config fields differ")
    if (
        config.get("schema_version") != 1
        or config.get("protocol_id") != PROTOCOL_ID
        or config.get("stage") != "J6.4"
        or not isinstance(config.get("research_question"), str)
        or not isinstance(config.get("claim_boundary"), str)
    ):
        raise ConfigError("J6.4 method identity differs")
    shared = config.get("shared_suite_contract")
    if shared != {
        "protocol_id": "switchdoor-j6-method-suite-v1",
        "core_protocol_id": "switchdoor-j6-method-core-v1",
        "config_relative_path": "../_shared/switchdoor_j6_method_core_v1/config/suite.json",
        "control_recipe_id": "common.global16_reference",
        "treatment_recipe_id": "j64.multitask_qformer",
        "control_reused_not_retrained": True,
    }:
        raise ConfigError("shared suite reference differs")
    arms = config.get("arms")
    if arms != {
        "generation_only": {
            "generation_loss_weight": 1.0,
            "itc_loss_weight": 0.0,
            "itm_loss_weight": 0.0,
            "checkpoint_source": "suite_registry_recipe:common.global16_reference",
            "trained_by_this_package": False,
        },
        "generation_plus_itc_itm": {
            "generation_loss_weight": 1.0,
            "itc_loss_weight": 0.25,
            "itm_loss_weight": 0.25,
            "checkpoint_source": "trained_by_this_package",
            "trained_by_this_package": True,
        },
    }:
        raise ConfigError("J6.4 arm contract differs")
    if config.get("hard_negatives") != {
        "negative_count_per_positive": 1,
        "construction": "deterministic_same_root_single_observable_fact_mutation",
        "requires_declared_witness_in_visible_evidence": True,
        "mutation_count_must_equal": 1,
        "rule_factor_names_forbidden": True,
        "private_rule_id_forbidden": True,
        "ambiguous_or_counterfactual_without_visible_witness_forbidden": True,
    }:
        raise ConfigError("hard-negative contract differs")
    if config.get("multi_positive_itc") != {
        "projection_dim": 512,
        "temperature": 0.07,
        "text_encoder": "shared_suite_registered_frozen_language_model",
        "text_hidden_state_layer_index": -2,
        "text_pooling": "mean_over_canonical_observable_target_tokens",
        "text_stop_gradient": True,
        "similarity": "l2_normalized_dot_product",
        "positive_relation": "same_canonical_observable_semantic_key",
        "image_to_text_and_text_to_image": True,
        "semantically_equivalent_batch_texts_are_positives_not_negatives": True,
    }:
        raise ConfigError("multi-positive ITC contract differs")
    if config.get("itm") != {
        "scorer": "two_layer_mlp_over_visual_text_absdiff_and_product",
        "positive_negative_weight": 0.5,
        "heads_train_only_and_discarded_before_rule_sft": True,
    }:
        raise ConfigError("ITM contract differs")
    if config.get("paired_design") != {
        "same_raw_projector_initialization_within_seed": True,
        "same_data_order_within_seed": True,
        "control_reused_not_retrained": "common.global16_reference",
    }:
        raise ConfigError("paired method design differs")
    if config.get("evaluation") != {
        "primary_contrast": "j64.multitask_qformer_minus_common.global16_reference",
        "method_diagnostics": [
            "itc_retrieval_recall_at_1",
            "itm_balanced_accuracy",
            "hard_negative_accuracy",
        ],
    }:
        raise ConfigError("J6.4 primary contrast differs")
    if config.get("excluded_objectives") != [
        "latent_reconstruction",
        "semantic_embedding",
        "distillation",
    ]:
        raise ConfigError("J6.4 excluded objectives differ")
    _reject_performance_gates(config)


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(
            source.read_text(encoding="utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=_nonfinite,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"could not load method config: {source}") from exc
    if not isinstance(value, dict):
        raise ConfigError("method config must be one object")
    validate_config(value)
    return value


def config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
