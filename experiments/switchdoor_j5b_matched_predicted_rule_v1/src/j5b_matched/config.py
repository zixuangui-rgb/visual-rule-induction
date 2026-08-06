from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .common import ContractError, package_root, read_json, sha256_file


PROTOCOL_ID = "switchdoor-j5b-matched-predicted-rule-v1"
CONDITIONS = ("predicted_query_matched", "observed_query_matched")
PREDICTOR_SEEDS = (2026073101, 2026073102, 2026073103)
PROBE_SEEDS = (2026072901, 2026072902, 2026072903)
EXPECTED_MODEL_ID = "Qwen/Qwen3.5-9B"
EXPECTED_MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def _plain_positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(f"{label} must be a positive integer")
    return value


def _sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{label} must be a lower-case SHA-256")
    return value


def load_config(base: str | Path | None = None) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    value = read_json(root / "config/experiment.json")
    if not isinstance(value, dict):
        raise ContractError("experiment config must be one JSON object")
    validate_config(value, base=root)
    return value


def validate_config(config: Mapping[str, Any], *, base: str | Path | None = None) -> None:
    expected_top_level = {
        "schema_version",
        "protocol_id",
        "stage",
        "status",
        "research_question",
        "claim_boundary",
        "data",
        "conditions",
        "matching_contract",
        "front_end",
        "tasks",
        "artifact_contract",
        "model_run",
        "evaluation",
        "no_qwen_controls",
        "validity_failures",
        "environment_adaptable",
        "excluded_claims",
    }
    if (
        set(config) != expected_top_level
        or config.get("schema_version") != 1
        or config.get("protocol_id") != PROTOCOL_ID
        or config.get("stage") != "J5B"
        or config.get("status") != "frozen_reference_implementation"
    ):
        raise ContractError("J5B protocol identity differs")
    if (
        config.get("research_question")
        != "On fresh paired SwitchDoor roots, how much root-macro two-field rule accuracy is lost when a frozen action-conditioned predicted-query latent interface replaces an otherwise matched actual-query observation reference before the same frozen probes and frozen Qwen3.5-9B?"
        or config.get("claim_boundary")
        != "This estimates insertion loss for one frozen three-member predictor interface under a fixed two-INTERACT query. It is not an encoder-only JEPA causal test, proof that the predictor uses arbitrary action tokens, learned planning, end-to-end visual control, open-ended program induction, or ARC-AGI-3 performance."
    ):
        raise ContractError("J5B research question or claim boundary differs")
    if config.get("conditions") != list(CONDITIONS):
        raise ContractError("J5B must contain exactly the two matched conditions")

    data = config.get("data")
    matching = config.get("matching_contract")
    front_end = config.get("front_end")
    artifact = config.get("artifact_contract")
    model_run = config.get("model_run")
    evaluation = config.get("evaluation")
    controls = config.get("no_qwen_controls")
    tasks = config.get("tasks")
    if not all(
        isinstance(item, Mapping)
        for item in (
            data,
            matching,
            front_end,
            tasks,
            artifact,
            model_run,
            evaluation,
            controls,
        )
    ):
        raise ContractError("J5B scientific sections must be objects")

    splits = data.get("splits")
    if not isinstance(splits, Mapping) or set(splits) != {"development", "confirmation"}:
        raise ContractError("J5B split set differs")
    expected_split = {
        "development": (8, 2026080601, "engineering_integration_only"),
        "confirmation": (64, 2026080602, "untouched_formal_evaluation"),
    }
    for split, (count, seed, role) in expected_split.items():
        row = splits[split]
        if (
            not isinstance(row, Mapping)
            or row.get("root_count") != count
            or row.get("seed") != seed
            or row.get("role") != role
        ):
            raise ContractError(f"J5B {split} split differs")
    if (
        data.get("grid_size") != 7
        or data.get("renderer") != "salient"
        or data.get("render_resolution") != 896
        or data.get("rules_per_root") != 4
        or data.get("support_actions") != ["INTERACT", "INTERACT"]
        or data.get("query_actions") != ["INTERACT", "INTERACT"]
        or data.get("exclude_d4_and_global_color_exchange_orbits") is not True
        or data.get("exact_png_overlap_forbidden") is not True
        or data.get("root_bundle_layouts")
        != ["support_evidence", "mapping_rollout", "response_rollout"]
        or data.get("support_switch_schedule")
        != "root_index_parity_red_blue_balanced"
        or data.get("data_generation_may_not_use_predictor_probe_or_llm_performance")
        is not True
        or data.get("prior_orbit_registry")
        != "upstream/prior_root_fingerprints.json"
    ):
        raise ContractError("J5B data semantics differ")

    pairs = matching.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 3:
        raise ContractError("J5B matched interface needs three frozen pairs")
    parsed_pairs: list[tuple[int, int, int]] = []
    for row in pairs:
        if not isinstance(row, Mapping) or set(row) != {
            "pair_index", "predictor_seed", "probe_seed"
        }:
            raise ContractError("J5B pair fields differ")
        parsed_pairs.append(
            (int(row["pair_index"]), int(row["predictor_seed"]), int(row["probe_seed"]))
        )
    expected_pairs = list(zip(range(3), PREDICTOR_SEEDS, PROBE_SEEDS))
    if parsed_pairs != expected_pairs:
        raise ContractError("J5B diagonal pairing differs from the freeze")
    required_matching_true = (
        "same_sample_root_query_q0_and_two_interact_actions",
        "same_payload_schema_and_trajectory_length",
        "same_prompt_model_generation_profile_and_request_seed_within_sample",
    )
    if matching.get("same_record_count") != 3 or any(
        matching.get(key) is not True for key in required_matching_true
    ):
        raise ContractError("J5B matching contract differs")
    if (
        matching.get("pairing_rule")
        != "sort predictor seeds and probe seeds ascending, pair by index"
        or matching.get("anonymous_order")
        != "one deterministic Q0-hash permutation shared by both conditions"
        or matching.get("interpretation")
        != "Record count, schema and trajectory length are matched; independent information content is not assumed equal."
    ):
        raise ContractError("J5B matching interpretation differs")

    encoder = front_end.get("encoder")
    predictor_model = front_end.get("predictor_model")
    predictors = front_end.get("predictors")
    probes = front_end.get("probes")
    if not isinstance(encoder, Mapping) or not isinstance(predictor_model, Mapping):
        raise ContractError("J5B front-end specs are missing")
    expected_encoder = {
        "model_id": "facebookresearch/vjepa2_1_vit_base_384",
        "source_commit": "204698b45b3712590f06245fbfba32d3be539812",
        "checkpoint_sha256": "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d",
        "checkpoint_key": "ema_encoder",
        "model_input_size": 384,
        "native_patch_grid": [24, 24],
        "pool_grid": [7, 7],
        "feature_dim": 768,
        "cache_dtype": "float16",
        "frozen": True,
    }
    if dict(encoder) != expected_encoder:
        raise ContractError("J5B frozen encoder identity differs")
    expected_model = {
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
        "zero_initialized_output": True,
    }
    if dict(predictor_model) != expected_model:
        raise ContractError("J5B predictor architecture differs")
    expected_predictors = {
        2026073101: "b0ca88f8e1f735291c59c22c6864e6d231f31ed164321a5a4c738c4a80177081",
        2026073102: "5d5f737c1d1d5295691821590860642c026ebfcb190fe276e3e95f63f8aa2cc5",
        2026073103: "2a5e2df9dad876c37f33fc77884b0b83984c6543ef66ab7950e988d2d5b66244",
    }
    expected_probes = {
        2026072901: "e89f36f97c726838909ec093d8ccd26e6826058a99d8115a497d4579e9f860df",
        2026072902: "dba8a3776ff262d3d321096033474034357dfe8bc96a332a5d835d5ecc05afad",
        2026072903: "27bee18d81050672b4bbc939d771c4c9ab004e200123aca30176abbc6bd788b2",
    }
    for rows, expected, label in (
        (predictors, expected_predictors, "predictor"),
        (probes, expected_probes, "probe"),
    ):
        if not isinstance(rows, list):
            raise ContractError(f"J5B {label} list is missing")
        parsed: dict[int, str] = {}
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != {"seed", "sha256"}:
                raise ContractError(f"J5B {label} fields differ")
            seed = int(row["seed"])
            if seed in parsed:
                raise ContractError(f"duplicate J5B {label} seed")
            parsed[seed] = _sha256(row["sha256"], label=f"{label}.{seed}")
        if parsed != expected:
            raise ContractError(f"J5B {label} identities differ")

    if (
        set(tasks) != {
            "mapping_critical",
            "response_critical",
            "execution_mode",
            "projection_success_definition",
            "planner_action_order",
            "safety_action_cap",
        }
        or tasks.get("planner_action_order")
        != ["MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT"]
        or tasks.get("safety_action_cap") != 64
        or tasks.get("execution_mode")
        != "commit inferred rule once then run fixed BFS in the true environment"
        or tasks.get("projection_success_definition")
        != "objective reached without execution failure and action count equals the gold-rule shortest action count"
    ):
        raise ContractError("J5B fixed task/planner contract differs")
    if tasks.get("mapping_critical") != {
        "field_isolated": "switch_mapping",
        "objective": "reach a spatial goal whose only path crosses the registered target door",
        "other_field_neutral": True,
    } or tasks.get("response_critical") != {
        "field_isolated": "door_response",
        "objective": "operate both switches symmetrically, finish with both doors open, then reach the goal",
        "other_field_neutral": True,
    }:
        raise ContractError("J5B task descriptions differ")

    if (
        artifact.get("exact_keys") != ["switch_mapping", "door_response"]
        or set(artifact.get("switch_mapping_values", []))
        != {"same_color", "cross_color"}
        or set(artifact.get("door_response_values", [])) != {"open_only", "toggle"}
        or artifact.get("semantic_repair") is not False
        or artifact.get("extra_text_allowed") is not False
        or artifact.get("invalid_output_fallback") is not None
    ):
        raise ContractError("J5B output artifact contract differs")

    binding = model_run.get("model_binding")
    profile = model_run.get("generation_profile")
    if not isinstance(binding, Mapping) or not isinstance(profile, Mapping):
        raise ContractError("J5B model run contract is missing")
    if (
        binding.get("model_id") != EXPECTED_MODEL_ID
        or binding.get("revision") != EXPECTED_MODEL_REVISION
        or binding.get("adapter") is not None
        or binding.get("frozen") is not True
        or binding.get("new_training") is not False
        or model_run.get("formal_request_count") != 512
        or model_run.get("development_request_count") != 64
        or model_run.get("performance_gate") is not None
    ):
        raise ContractError("J5B frozen model/run identity differs")
    expected_profile = {
        "enable_thinking": True,
        "do_sample": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
        "max_new_tokens": 8192,
        "truncation_rule": "output_tokens_greater_than_or_equal_to_max_new_tokens",
        "base_seed": 2026080622,
        "request_seed_method": "uint32_from_sha256_of_base_seed_nul_sample_id",
        "request_order_salt": "switchdoor-j5b-request-order-v1",
        "answer_extraction": "suffix_after_last_think_end_marker_else_complete_decoded_suffix",
        "fresh_context_per_request": True,
        "single_completion": True,
        "content_based_retry": False,
    }
    if dict(profile) != expected_profile:
        raise ContractError("J5B generation profile differs")

    if (
        evaluation.get("independent_unit") != "root_id"
        or evaluation.get("primary_metric") != "root_macro_full_rule_exact"
        or evaluation.get("primary_contrast")
        != "predicted_query_matched_minus_observed_query_matched"
        or evaluation.get("error_classes")
        != [
            "truncated_output",
            "strict_json_invalid",
            "strict_json_valid_semantic_wrong",
            "strict_json_valid_semantic_exact",
        ]
        or evaluation.get("invalid_or_truncated_answers_count_as_wrong") is not True
        or evaluation.get("infrastructure_failures_must_be_repaired_and_same_request_completed")
        is not True
        or evaluation.get("performance_gate") is not None
        or evaluation.get("paired_root_bootstrap_resamples") != 5000
        or evaluation.get("paired_root_bootstrap_seed") != 2026080699
        or evaluation.get("secondary_metrics")
        != [
            "mapping_exact",
            "door_response_exact",
            "strict_parse_rate",
            "truncation_rate",
            "exact_given_valid",
            "prediction_distribution",
            "confusion_by_gold_rule",
            "fixed_decoder_exact",
            "fixed_decoder_x_llm_error_table",
            "low_level_warning_distribution",
            "input_character_count",
            "input_token_count_if_backend_available",
            "paired_root_discordance",
            "fixed_bfs_projection_success",
        ]
    ):
        raise ContractError("J5B evaluation contract differs")

    expected_true_controls = {
        "gold_rule_to_fixed_bfs_all_success",
        "single_field_flips_break_the_registered_deterministic_projection",
        "fixed_decoder_runs_on_both_formal_evidence_conditions",
        "full_3x3_fixed_decoder_sensitivity_is_diagnostic_only",
        "history_mask_same_root_c0_c3_visible_evidence_byte_identical",
        "query_action_substitution_is_diagnostic_only",
        "fixed_bfs_projection_must_equal_full_rule_exact_per_sample",
    }
    if (
        set(controls) != {*expected_true_controls, "constant_c0_full_rule_exact"}
        or any(controls.get(key) is not True for key in expected_true_controls)
        or controls.get("constant_c0_full_rule_exact") != 0.25
    ):
        raise ContractError("J5B no-Qwen control contract differs")
    if config.get("validity_failures") != [
        "development_confirmation_or_prior_root_or_png_overlap",
        "a_root_does_not_contain_exactly_one_C0_C1_C2_C3",
        "support_or_query_transition_chain_is_misaligned_or_unsolvable",
        "encoder_predictor_probe_prompt_or_model_identity_mismatch",
        "predicted_and_observed_conditions_are_not_sample_paired_or_schema_matched",
        "model_visible_payload_contains_identity_label_path_or_scorer_metadata",
        "history_mask_control_is_not_byte_identical_within_root",
        "gold_or_single_field_projection_control_is_broken",
        "request_or_response_identity_set_is_incomplete",
        "nonfinite_model_computation",
        "fixed_denominator_or_root_cluster_scoring_is_changed",
    ]:
        raise ContractError("J5B validity failure list differs")
    if config.get("environment_adaptable") != [
        "cuda_and_compatible_dependency_versions",
        "gpu_count_topology_sharding_batching_and_launch_method",
        "absolute_paths_caches_containers_and_scheduler",
        "model_serving_backend_and_compatible_api",
        "runtime_precision_when_the_frozen_model_state_and_outputs_are_preserved",
    ]:
        raise ContractError("J5B environment adaptation list differs")
    if config.get("excluded_claims") != [
        "jepa_superiority_over_rgb",
        "encoder_only_causal_effect",
        "equal_independent_information_budget",
        "general_action_token_use",
        "learned_planning",
        "end_to_end_visual_closed_loop",
        "unknown_dsl_discovery",
        "open_ended_program_synthesis",
        "arc_agi_3_solution",
        "em_training",
    ]:
        raise ContractError("J5B excluded claim list differs")

    root = package_root() if base is None else Path(base)
    prompt_hashes = model_run.get("prompt_sha256")
    if not isinstance(prompt_hashes, Mapping) or set(prompt_hashes) != {
        "structured_rule_task.txt", "rule_contract.txt"
    }:
        raise ContractError("J5B prompt hash set differs")
    for name, expected in prompt_hashes.items():
        _sha256(expected, label=f"prompt.{name}")
        path = root / "prompts" / str(name)
        if not path.is_file() or sha256_file(path) != expected:
            raise ContractError(f"J5B prompt identity differs: {name}")


def contract_summary(base: str | Path | None = None) -> dict[str, Any]:
    config = load_config(base)
    return {
        "protocol_id": config["protocol_id"],
        "status": config["status"],
        "conditions": config["conditions"],
        "development_roots": config["data"]["splits"]["development"]["root_count"],
        "confirmation_roots": config["data"]["splits"]["confirmation"]["root_count"],
        "formal_requests": config["model_run"]["formal_request_count"],
        "primary_metric": config["evaluation"]["primary_metric"],
        "primary_contrast": config["evaluation"]["primary_contrast"],
        "performance_gate": None,
    }
