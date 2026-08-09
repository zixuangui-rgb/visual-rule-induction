from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .common import ContractError, package_root, read_json

DEFAULT_CONFIG = package_root() / "config" / "experiment.json"
RULE_ORDER = ("C0", "C1", "C2", "C3")
CONDITIONS = (
    "observed_support",
    "observed_query",
    "teacher_forced_query",
    "open_loop_predicted_query",
)


def _expect(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ContractError(f"{label} differs: {actual!r} != {expected!r}")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    value = read_json(DEFAULT_CONFIG if path is None else path)
    validate_config(value)
    return value


def validate_config(config: Mapping[str, Any]) -> None:
    _expect(config.get("schema_version"), 1, "schema_version")
    _expect(
        config.get("protocol_id"),
        "switchdoor-j7-matched-predicted-jepa-latent-insertion-v1",
        "protocol_id",
    )
    data = config.get("data")
    upstream = config.get("upstream")
    frozen = config.get("frozen_models")
    conditions = config.get("conditions")
    interface = config.get("language_interface")
    evaluation = config.get("evaluation")
    if not all(
        isinstance(item, Mapping)
        for item in (data, upstream, frozen, conditions, interface, evaluation)
    ):
        raise ContractError("major config sections must be JSON objects")
    assert isinstance(data, Mapping)
    assert isinstance(upstream, Mapping)
    assert isinstance(frozen, Mapping)
    assert isinstance(conditions, Mapping)
    assert isinstance(interface, Mapping)
    assert isinstance(evaluation, Mapping)
    _expect(data.get("split"), "confirmation", "data split")
    _expect(
        data.get("panel_status"),
        "matched_follow_up_after_J6_unblinding_not_new_untouched_confirmation",
        "panel status",
    )
    _expect(data.get("roots"), 128, "root count")
    _expect(data.get("rules_per_root"), 4, "rules per root")
    _expect(data.get("samples"), 512, "sample count")
    _expect(data.get("rule_ids"), list(RULE_ORDER), "rule order")
    _expect(data.get("actions"), ["INTERACT", "INTERACT"], "actions")
    _expect(data.get("support_frames"), ["H0", "H1", "H2"], "support frames")
    _expect(data.get("query_frames"), ["Q0", "Q1", "Q2"], "query frames")
    _expect(data.get("independent_unit"), "root_id", "independent unit")
    for field in (
        "support_and_query_use_opposite_switch_colors",
        "support_and_query_are_reset_episodes",
        "same_root_C0_C3_share_identical_Q0",
    ):
        _expect(data.get(field), True, f"data.{field}")
    _expect(
        conditions,
        {
            "observed_support": {
                "predictor_visible": [],
                "llm_visible": ["zH0", "zH1", "zH2"],
            },
            "observed_query": {
                "predictor_visible": [],
                "llm_visible": ["zQ0", "zQ1", "zQ2"],
            },
            "teacher_forced_query": {
                "predictor_visible": [
                    "support_context_from_zH0_zH1_zH2",
                    "observed_zQ1",
                    "INTERACT",
                ],
                "llm_visible": [
                    "zQ0",
                    "zQ1",
                    "predict(context,zQ1,INTERACT)",
                ],
            },
            "open_loop_predicted_query": {
                "predictor_visible": [
                    "support_context_from_zH0_zH1_zH2",
                    "observed_zQ0",
                    "predicted_zQ1",
                    "INTERACT",
                ],
                "llm_visible": [
                    "zQ0",
                    "predict(context,zQ0,INTERACT)",
                    "predict(context,predict(context,zQ0,INTERACT),INTERACT)",
                ],
            },
        },
        "condition definitions",
    )
    _expect(
        frozen,
        {
            "jepa_encoder": True,
            "j2f_predictors": True,
            "j6_projectors": True,
            "language_model": True,
            "prompt_and_candidate_scorer": True,
            "new_training_or_selection": False,
        },
        "frozen model contract",
    )
    _expect(
        upstream.get("j6_protocol_id"),
        "switchdoor-j6-direct-observed-jepa-latent-sft-v1",
        "J6 protocol",
    )
    _expect(upstream.get("j6_recipe"), "projector_only", "J6 recipe")
    _expect(upstream.get("j6_training_epoch"), 3, "J6 epoch")
    _expect(
        upstream.get("j6_training_seeds"),
        [2026080811, 2026080812, 2026080813],
        "J6 seeds",
    )
    _expect(
        upstream.get("j2f_protocol_id"),
        "switchdoor-j2f-replay-balanced-retention-v1",
        "J2f protocol",
    )
    predictor_rows = upstream.get("j2f_predictors")
    if not isinstance(predictor_rows, list) or [
        row.get("seed") for row in predictor_rows if isinstance(row, Mapping)
    ] != [2026073101, 2026073102, 2026073103]:
        raise ContractError("J2f predictor registry differs")
    if any(
        not isinstance(row, Mapping)
        or not isinstance(row.get("checkpoint_sha256"), str)
        or len(str(row.get("checkpoint_sha256"))) != 64
        for row in predictor_rows
    ):
        raise ContractError("J2f predictor hashes are invalid")
    encoder = upstream.get("encoder_contract")
    if not isinstance(encoder, Mapping):
        raise ContractError("encoder contract is missing")
    _expect(
        encoder,
        {
            "model_id": "facebookresearch/vjepa2_1_vit_base_384",
            "source_commit": "204698b45b3712590f06245fbfba32d3be539812",
            "checkpoint_sha256": "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d",
            "pool_grid": [7, 7],
            "latent_shape": [49, 768],
            "cache_dtype": "float16",
        },
        "encoder contract",
    )
    predictor_contract = config.get("predictor_contract")
    if not isinstance(predictor_contract, Mapping):
        raise ContractError("predictor contract is missing")
    _expect(
        predictor_contract.get("parameter_count"), 1014584, "predictor parameter count"
    )
    _expect(
        predictor_contract.get("architecture"),
        {
            "d_model": 128,
            "history_patch_dim": 24,
            "transformer_layers": 2,
            "attention_heads": 4,
            "feedforward_dim": 256,
            "dropout": 0.0,
            "action_embedding_dim": 32,
            "action_vocabulary_size": 5,
            "support_transition_count": 2,
            "residual_output": True,
        },
        "predictor architecture",
    )
    _expect(predictor_contract.get("interact_action_index"), 4, "INTERACT index")
    _expect(
        predictor_contract.get("history_context"),
        "encode_once_from_H0_INTERACT_H1_and_H1_INTERACT_H2_then_reuse_for_both_query_steps",
        "predictor history context",
    )
    _expect(
        predictor_contract.get("residual_scale_source"),
        "each_frozen_J2f_checkpoint",
        "predictor residual scale",
    )
    _expect(predictor_contract.get("prediction_dtype"), "float32", "prediction dtype")
    _expect(
        predictor_contract.get("no_clipping_normalization_or_reencoding"),
        True,
        "prediction post-processing",
    )
    _expect(
        predictor_contract.get("teacher_forced_definition"),
        "Q0_and_observed_Q1_then_Q2_hat_conditioned_on_observed_Q1",
        "teacher-forced definition",
    )
    _expect(
        interface.get("prompt_sha256"),
        "8b3a11288cf3c074c4fd28ba3cda581824ba05636d2870dfbd424527a2e5470a",
        "J6 prompt hash",
    )
    _expect(
        interface.get("visible_input"),
        "exactly_three_latent_frames_plus_two_fixed_INTERACT_action_texts_and_the_frozen_J6_prompt",
        "LLM-visible input",
    )
    _expect(
        interface.get("forbidden_input"),
        [
            "RGB",
            "support_latents_outside_the_observed_support_diagnostic",
            "symbolic_state_or_probe_output",
            "gold_rule_or_C0_C3_id",
            "root_sample_split_condition_or_checkpoint_identity",
            "file_paths_or_scorer_metadata",
        ],
        "LLM-forbidden input",
    )
    _expect(
        interface.get("output"),
        "one_of_four_canonical_two_field_rule_JSON_candidates_selected_by_mean_conditional_log_likelihood",
        "rule output contract",
    )
    candidates = interface.get("canonical_candidates")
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
    _expect(
        evaluation.get("primary_condition"),
        "open_loop_predicted_query",
        "primary condition",
    )
    _expect(
        evaluation.get("primary_reference"),
        "observed_query",
        "primary reference",
    )
    _expect(
        evaluation.get("projector_predictor_crossing"),
        "all_3_J6_projectors_x_all_3_J2f_predictors",
        "technical crossing",
    )
    _expect(
        evaluation.get("primary_contrast"),
        "open_loop_predicted_query_minus_observed_query",
        "primary contrast",
    )
    _expect(
        evaluation.get("primary_metric"),
        "root_macro_single_factor_edge_exact",
        "primary metric",
    )
    _expect(
        evaluation.get("key_secondary_metric"),
        "root_macro_full_rule_exact",
        "secondary metric",
    )
    _expect(
        evaluation.get("diagnostic_contrasts"),
        [
            "observed_query_minus_observed_support",
            "teacher_forced_query_minus_observed_query",
            "open_loop_predicted_query_minus_teacher_forced_query",
        ],
        "diagnostic contrasts",
    )
    _expect(evaluation.get("bootstrap_unit"), "root_id", "bootstrap unit")
    _expect(evaluation.get("bootstrap_resamples"), 5000, "bootstrap resamples")
    _expect(evaluation.get("bootstrap_seed"), 2026080991, "bootstrap seed")
    _expect(
        evaluation.get("technical_seed_aggregation"),
        "for_each_root_average_open_loop_over_9_predictor_projector_cells_and_observed_over_3_projectors_then_form_the_paired_difference",
        "technical seed aggregation",
    )
    _expect(
        evaluation.get("latent_diagnostics"),
        [
            "Q1_and_Q2_mean_squared_error",
            "trajectory_copy_normalized_R2",
            "within_root_four_rule_nearest_trajectory_retrieval",
        ],
        "latent diagnostics",
    )
    _expect(
        evaluation.get("missing_or_nonfinite"),
        "repair_infrastructure_and_complete_the_same_frozen_registered_rows_never_drop_them_from_the_denominator",
        "missing/non-finite policy",
    )
    if evaluation.get("performance_gate") is not None:
        raise ContractError("J7 must not contain a performance gate")
