from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .common import ContractError, package_root, read_json, sha256_json

PROTOCOL_ID = "switchdoor-j6-3-broad-projector-alignment-v1"
ARMS = ("narrow_continue", "broad_alignment")
SPLITS = ("train", "dev", "confirmation")
FAMILIES = (
    "scene_description",
    "atomic_state",
    "spatial_relation",
    "transition",
    "history_summary",
)
RULE_IDS = ("C0", "C1", "C2", "C3")
ACTIONS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
CONFIRMATION_STRATA = ("iid", "layout_ood", "action_ood", "combined_ood")


def default_config_path() -> Path:
    return package_root() / "config" / "experiment.json"


def _plain_int(value: Any, *, label: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(f"{label} must be an integer >= {minimum}")
    return value


def _exact_keys(value: Any, expected: set[str], *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ContractError(f"{label} keys differ from the registered contract")
    return value


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    cfg = dict(config)
    if cfg.get("schema_version") != "switchdoor-j63-config-v1":
        raise ContractError("unsupported config schema_version")
    if cfg.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("protocol_id differs from J6.3")

    data = cfg.get("data")
    if not isinstance(data, Mapping):
        raise ContractError("data config is missing")
    counts = _exact_keys(data.get("root_counts"), set(SPLITS), label="data.root_counts")
    for split, expected in zip(SPLITS, (2048, 256, 512), strict=True):
        if _plain_int(counts[split], label=f"root_counts.{split}") != expected:
            raise ContractError(f"root_counts.{split} differs from the protocol")
    strata = _exact_keys(
        data.get("confirmation_strata"),
        set(CONFIRMATION_STRATA),
        label="data.confirmation_strata",
    )
    if any(strata[name] != 128 for name in CONFIRMATION_STRATA):
        raise ContractError("confirmation strata must contain 128 roots each")
    if data.get("rules_per_root") != 4:
        raise ContractError("rules_per_root must equal four")
    examples = _exact_keys(
        data.get("alignment_examples_per_episode"),
        set(FAMILIES),
        label="alignment_examples_per_episode",
    )
    expected_examples = dict(zip(FAMILIES, (1, 3, 2, 2, 1), strict=True))
    if dict(examples) != expected_examples:
        raise ContractError("alignment example family counts differ")
    if data.get("paired_arms_use_identical_visible_inputs") is not True:
        raise ContractError("paired visible inputs must be identical")

    upstream = cfg.get("upstream")
    if not isinstance(upstream, Mapping):
        raise ContractError("upstream config is missing")
    initial = upstream.get("initial_projector")
    if not isinstance(initial, Mapping) or (
        initial.get("must_be_shared_within_paired_seed") is not True
        or initial.get("soft_tokens_per_frame") != 16
        or initial.get("latent_shape") != [49, 768]
    ):
        raise ContractError("initial projector contract differs")

    encoder = cfg.get("encoder")
    projector = cfg.get("projector")
    language = cfg.get("language_model")
    if not all(isinstance(item, Mapping) for item in (encoder, projector, language)):
        raise ContractError("encoder/projector/language_model config is missing")
    if (
        encoder.get("latent_shape") != [49, 768]
        or encoder.get("cache_dtype") != "float16"
        or encoder.get("frozen") is not True
    ):
        raise ContractError("encoder feature contract differs")
    if (
        projector.get("patch_count") != 49
        or projector.get("latent_dim") != 768
        or projector.get("soft_tokens_per_frame") != 16
        or projector.get("max_history_frames") != 11
    ):
        raise ContractError("projector architecture contract differs")
    if (
        language.get("base_frozen_during_alignment") is not True
        or language.get("base_frozen_during_rule_sft") is not True
    ):
        raise ContractError("language-model freeze contract differs")

    arms = _exact_keys(cfg.get("arms"), set(ARMS), label="arms")
    if not all(isinstance(arms[arm], Mapping) for arm in ARMS):
        raise ContractError("arm definition must be an object")

    align = cfg.get("alignment_training")
    rule = cfg.get("rule_sft")
    evaluation = cfg.get("evaluation")
    if not all(isinstance(item, Mapping) for item in (align, rule, evaluation)):
        raise ContractError("training/evaluation config is missing")
    seeds = align.get("paired_training_seeds")
    if (
        not isinstance(seeds, list)
        or len(seeds) != 3
        or len(set(seeds)) != 3
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
    ):
        raise ContractError("exactly three unique paired seeds are required")
    if align.get("trainable") != ["projector"]:
        raise ContractError("alignment may train only the projector")
    if (
        align.get("budget_matching")
        != "same_roots_examples_batch_order_and_optimizer_updates_target_token_exposure_reported_not_equalized"
    ):
        raise ContractError("alignment budget-matching contract differs")
    if rule.get("projector_frozen") is not True:
        raise ContractError("rule SFT must freeze the projector")
    if rule.get("trainable") != ["language_backbone_lora"]:
        raise ContractError("rule SFT may train only language LoRA")
    if evaluation.get("performance_gate") is not None:
        raise ContractError("J6.3 must not contain a performance gate")
    if evaluation.get("bootstrap_unit") != "root":
        raise ContractError("bootstrap unit must be root")
    if evaluation.get("report_confirmation_strata") is not True:
        raise ContractError("confirmation strata must be reported")

    diagnostic = cfg.get("recoverability_diagnostic")
    if not isinstance(diagnostic, Mapping):
        raise ContractError("recoverability_diagnostic config is missing")
    if (
        diagnostic.get("decoder") != "matched_four_query_attention_readout"
        or diagnostic.get("readout_queries") != 4
        or diagnostic.get("attention_heads") != 4
        or diagnostic.get("targets")
        != [
            "agent_position",
            "agent_on_switch",
            "red_door_state",
            "blue_door_state",
        ]
        or diagnostic.get("representations")
        != ["raw_jepa_latent", "projected_soft_tokens"]
        or diagnostic.get("interpretation")
        != "supervised_recoverability_not_mutual_information"
    ):
        raise ContractError("recoverability diagnostic contract differs")
    hidden_width = _plain_int(
        diagnostic.get("hidden_width"), label="recoverability.hidden_width"
    )
    heads = _plain_int(
        diagnostic.get("attention_heads"), label="recoverability.attention_heads"
    )
    if hidden_width % heads != 0:
        raise ContractError(
            "recoverability hidden width must divide by attention heads"
        )
    return cfg


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = default_config_path() if path is None else Path(path)
    return validate_config(read_json(source))


def scientific_config_sha256(config: Mapping[str, Any]) -> str:
    return sha256_json(validate_config(config))
