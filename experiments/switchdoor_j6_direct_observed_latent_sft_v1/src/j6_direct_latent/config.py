from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .common import ContractError, package_root, read_json


DEFAULT_CONFIG = package_root() / "config" / "experiment.json"
SPLITS = ("train", "dev", "confirmation")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config = read_json(DEFAULT_CONFIG if path is None else path)
    validate_config(config)
    return config


def _expect(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ContractError(f"{label} differs: {actual!r} != {expected!r}")


def validate_config(config: Mapping[str, Any]) -> None:
    _expect(config.get("schema_version"), 1, "schema_version")
    _expect(
        config.get("protocol_id"),
        "switchdoor-j6-direct-observed-jepa-latent-sft-v1",
        "protocol_id",
    )
    data = config.get("data")
    encoder = config.get("encoder")
    language_model = config.get("language_model")
    projector = config.get("projector")
    training = config.get("training")
    evaluation = config.get("evaluation")
    output_contract = config.get("output_contract")
    if not all(
        isinstance(item, Mapping)
        for item in (
            data,
            encoder,
            language_model,
            projector,
            training,
            evaluation,
            output_contract,
        )
    ):
        raise ContractError("major experiment config sections must be objects")
    assert isinstance(data, Mapping)
    assert isinstance(encoder, Mapping)
    assert isinstance(language_model, Mapping)
    assert isinstance(projector, Mapping)
    assert isinstance(training, Mapping)
    assert isinstance(evaluation, Mapping)
    assert isinstance(output_contract, Mapping)
    _expect(data.get("rules_per_root"), 4, "data.rules_per_root")
    _expect(data.get("support_frames_per_episode"), 3, "support frame count")
    _expect(data.get("support_actions"), ["INTERACT", "INTERACT"], "support actions")
    _expect(
        data.get("source_split_mapping"),
        {
            "train": "train",
            "dev": "dev",
            "confirmation": "final",
        },
        "source split mapping",
    )
    _expect(
        data.get("source_root_counts"),
        {"train": 1024, "dev": 64, "confirmation": 128},
        "source root counts",
    )
    _expect(
        data.get("rule_sft_root_counts"),
        {"train": 512, "dev": 64, "confirmation": 128},
        "rule SFT root counts",
    )
    _expect(
        data.get("rule_sft_episode_counts"),
        {"train": 2048, "dev": 256, "confirmation": 512},
        "rule SFT episode counts",
    )
    _expect(tuple(encoder.get("latent_shape", ())), (49, 768), "latent shape")
    _expect(encoder.get("frozen"), True, "encoder frozen flag")
    _expect(
        language_model.get("model_id"), "Qwen/Qwen3.5-9B", "language-model identity"
    )
    _expect(
        language_model.get("revision"),
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "language-model revision",
    )
    _expect(language_model.get("starting_adapter"), None, "starting adapter")
    _expect(
        language_model.get("start_from_original_pretrained_checkpoint"),
        True,
        "language-model starting state",
    )
    for field in ("base_weights_frozen", "token_embeddings_frozen", "lm_head_frozen"):
        _expect(language_model.get(field), True, f"language_model.{field}")
    _expect(projector.get("input_dim"), 768, "projector input dimension")
    _expect(projector.get("soft_tokens_per_frame"), 4, "soft tokens per frame")
    _expect(projector.get("parameter_dtype"), "float32", "projector parameter dtype")
    stage_a = training.get("stage_a_alignment")
    stage_b = training.get("stage_b_rule_sft")
    final_training = training.get("final_training")
    if not all(
        isinstance(item, Mapping) for item in (stage_a, stage_b, final_training)
    ):
        raise ContractError("both training stages must be configured")
    assert isinstance(stage_a, Mapping)
    assert isinstance(stage_b, Mapping)
    assert isinstance(final_training, Mapping)
    _expect(stage_a.get("trainable_scope"), "projector_only", "stage A scope")
    _expect(stage_a.get("uses_rule_labels"), False, "stage A rule-label flag")
    _expect(
        stage_a.get("uses_future_or_transition_targets"),
        False,
        "stage A future-label flag",
    )
    _expect(
        stage_b.get("recipes"),
        ["projector_only", "projector_plus_lora"],
        "stage B recipes",
    )
    _expect(stage_b.get("candidate_epochs"), [1, 3, 5], "candidate epochs")
    _expect(stage_b.get("trajectory_horizon_epochs"), 5, "trajectory horizon")
    _expect(
        training.get("selection_rule"),
        [
            "dev_root_macro_single_factor_edge_exact_desc",
            "dev_root_macro_full_rule_exact_desc",
            "fewer_trainable_parameters",
            "earlier_epoch",
        ],
        "selection rule",
    )
    _expect(
        final_training.get("training_seeds"),
        [2026080811, 2026080812, 2026080813],
        "final training seeds",
    )
    if training.get("performance_gate") is not None or evaluation.get("performance_gate") is not None:
        raise ContractError("this experiment must not contain a performance gate")
    _expect(evaluation.get("independent_unit"), "root_id", "independent unit")
    _expect(
        evaluation.get("primary_metric"),
        "root_macro_single_factor_edge_exact",
        "primary metric",
    )
    _expect(
        evaluation.get("stage_a_primary_metric"),
        "root_macro_all_required_state_fields_exact",
        "Stage A metric",
    )
    _expect(
        evaluation.get("controls"),
        [
            "history_masked",
            "middle_frame_only",
            "final_frame_only",
            "cross_episode_swap",
        ],
        "evaluation controls",
    )
    _expect(
        evaluation.get("static_full_rule_information_ceilings"),
        {
            "history_masked": 0.25,
            "middle_frame_only": 0.5,
            "final_frame_only": 0.75,
            "cross_episode_swap": 0.25,
        },
        "static full-rule information ceilings",
    )
    _expect(
        evaluation.get("static_edge_information_ceilings"),
        {
            "history_masked": 0.0,
            "middle_frame_only": 0.25,
            "final_frame_only": 0.5,
            "cross_episode_swap": 0.0,
        },
        "static edge information ceilings",
    )
    _expect(
        evaluation.get("confirmation_aggregation"),
        "average_the_three_registered_training_seeds_within_each_root_then_bootstrap_128_roots",
        "confirmation aggregation",
    )
    _expect(
        evaluation.get("registered_history_contrasts"),
        [
            "full_history_minus_history_masked_edge_exact",
            "full_history_minus_cross_episode_swap_edge_exact",
        ],
        "registered history contrasts",
    )
    candidates = output_contract.get("canonical_candidates")
    _expect(
        candidates,
        [
            '{"switch_mapping":"same_color","door_response":"open_only"}',
            '{"switch_mapping":"same_color","door_response":"toggle"}',
            '{"switch_mapping":"cross_color","door_response":"open_only"}',
            '{"switch_mapping":"cross_color","door_response":"toggle"}',
        ],
        "canonical rule candidates",
    )


def prompt_text(name: str) -> str:
    path = package_root() / "prompts" / name
    if not path.is_file():
        raise ContractError(f"prompt is missing: {path}")
    return path.read_text(encoding="utf-8").strip()
