"""Validate only the method-specific J6.5 contract.

All common data, model, schedule, seed and scoring facts live in the shared suite.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-j6-5-semantic-embedding-alignment-v1"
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
                raise ConfigError("J6.5 has no method-local performance gate")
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
        "semantic_annotations",
        "semantic_target",
        "semantic_head",
        "paired_design",
        "evaluation",
        "excluded_objectives",
        "validity_failures",
    }
    if set(config) != expected_keys:
        raise ConfigError("J6.5 method config fields differ")
    if (
        config.get("schema_version") != 1
        or config.get("protocol_id") != PROTOCOL_ID
        or config.get("stage") != "J6.5"
        or not isinstance(config.get("research_question"), str)
        or not isinstance(config.get("claim_boundary"), str)
    ):
        raise ConfigError("J6.5 method identity differs")
    if config.get("shared_suite_contract") != {
        "protocol_id": "switchdoor-j6-method-suite-v1",
        "core_protocol_id": "switchdoor-j6-method-core-v1",
        "config_relative_path": "../_shared/switchdoor_j6_method_core_v1/config/suite.json",
        "control_recipe_id": "common.global16_reference",
        "treatment_recipe_id": "j65.semantic_embedding",
        "control_reused_not_retrained": True,
    }:
        raise ConfigError("shared suite reference differs")
    if config.get("arms") != {
        "generation_only": {
            "generation_loss_weight": 1.0,
            "semantic_embedding_loss_weight": 0.0,
            "checkpoint_source": "suite_registry_recipe:common.global16_reference",
            "trained_by_this_package": False,
        },
        "generation_plus_semantic_embedding": {
            "generation_loss_weight": 1.0,
            "semantic_embedding_loss_weight": 0.25,
            "checkpoint_source": "trained_by_this_package",
            "trained_by_this_package": True,
        },
    }:
        raise ConfigError("J6.5 arm contract differs")
    if config.get("semantic_annotations") != {
        "field_schema_source": "switchdoor_j6_method_core.OBSERVABLE_ATOM_FIELDS",
        "value_schema_source": "switchdoor_j6_method_core.OBSERVABLE_ATOM_VALUE_SCHEMA",
        "every_atom_requires_explicit_evidence_frame_indices": True,
        "hidden_rule_atoms_forbidden": True,
    }:
        raise ConfigError("semantic annotation source differs")
    if config.get("semantic_target") != {
        "encoder": "shared_suite_registered_frozen_language_model",
        "hidden_state_layer_index": -2,
        "prompt_file": "prompts/semantic_atom_target.txt",
        "pooling": "mean_over_tokens_overlapping_the_registered_value_character_span",
        "normalization": "l2",
        "stop_gradient": True,
        "whole_sentence_pooling": False,
    }:
        raise ConfigError("frozen semantic-target contract differs")
    if config.get("semantic_head") != {
        "type": "field_query_cross_attention_over_atom_evidence_visual_tokens",
        "attention_heads": 8,
        "output_dim": "language_model_hidden_size",
        "loss": "one_minus_cosine_similarity",
        "aggregation": "shared_core_root_and_alignment_family_balancing",
        "train_only_and_discarded_before_rule_sft": True,
    }:
        raise ConfigError("semantic-head contract differs")
    if config.get("paired_design") != {
        "same_raw_projector_initialization_within_seed": True,
        "same_data_order_within_seed": True,
        "control_reused_not_retrained": "common.global16_reference",
    }:
        raise ConfigError("paired method design differs")
    evaluation = config.get("evaluation")
    if evaluation != {
        "primary_contrast": "j65.semantic_embedding_minus_common.global16_reference",
        "method_diagnostics": [
            "semantic_atom_cosine_macro",
            "semantic_atom_cosine_by_field",
            "semantic_prediction_variance_by_field",
        ],
    }:
        raise ConfigError("J6.5 evaluation contract differs")
    if config.get("excluded_objectives") != [
        "itc",
        "itm",
        "latent_reconstruction",
        "distillation",
    ]:
        raise ConfigError("J6.5 excluded objectives differ")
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
