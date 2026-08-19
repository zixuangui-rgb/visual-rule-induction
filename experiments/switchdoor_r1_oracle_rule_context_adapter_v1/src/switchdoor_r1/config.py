from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .contracts import (
    ContractError,
    canonical_json_bytes,
    read_json,
    require,
    require_unique,
    sha256_bytes,
)

PROTOCOL_ID = "switchdoor-r1-oracle-rule-context-adapter-v1"
SPLITS = ("train", "validation", "confirmation")
RULE_IDS = ("C0", "C1", "C2", "C3")
CONTEXT_IDS = (
    "mapping_slot0",
    "mapping_slot1",
    "response_slot0",
    "response_slot1",
    "neutral_free_move",
    "neutral_blocked_move",
    "neutral_off_switch_interact0",
    "neutral_off_switch_interact1",
)
FACTORS = ("mapping", "response", "neutral")
ARMS = ("correct", "rule_blind_capacity", "shuffled_rule_train")
CONDITIONS = (
    "correct_rule",
    "mapping_flip",
    "response_flip",
    "both_flip",
    "null_rule",
    "rule_blind_capacity",
    "shuffled_rule_train",
    "actual_history_context",
    "real_next_ceiling",
)
PREDICTOR_LINEAGES = (2026073101, 2026073102, 2026073103)
ADAPTER_SEEDS = (2026082031, 2026082032, 2026082033, 2026082034, 2026082035)
SHUFFLED_CODEBOOK_SEED = 2026082091
DEVELOPMENT_SMOKE_NAMESPACE = "switchdoor-r1-development-smoke-v1"
DEVELOPMENT_SMOKE_BASE_SEED = 2026082991
DEVELOPMENT_ROOT_LIMIT = 32
REGISTERED_ALGORITHMIC_FAILURE_REASONS = (
    "adapter_conditioned_prediction_non_finite",
    "r1_loss_non_finite",
    "adapter_gradients_missing_or_non_finite",
    "adapter_gradient_norm_non_finite",
    "adapter_parameters_non_finite_after_optimizer_step",
)


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def default_runtime_path() -> Path:
    return experiment_root() / "config" / "runtime.json"


def scientific_config_sha256(config: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(config))


def root_count(config: Mapping[str, Any], split: str) -> int:
    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    return int(config["data"]["splits"][split]["root_count"])


def registered_stratum_count(config: Mapping[str, Any]) -> int:
    strata = config["data"]["strata"]
    return (
        len(strata["topology_family"])
        * len(strata["d4_orientation"])
        * len(strata["palette_slot_permutation"])
    )


def _validate_rule_api(config: Mapping[str, Any]) -> None:
    rule_api = config.get("rule_api", {})
    require(rule_api.get("schema") == "switchdoor.transition-rule.v1", "Rule API changed")
    require(tuple(rule_api.get("rule_order", ())) == RULE_IDS, "rule order changed")
    require(
        rule_api.get("rules")
        == {
            "C0": {
                "switch_to_door": "identity",
                "repeat_interaction": "idempotent_open",
            },
            "C1": {"switch_to_door": "identity", "repeat_interaction": "toggle"},
            "C2": {
                "switch_to_door": "swap",
                "repeat_interaction": "idempotent_open",
            },
            "C3": {"switch_to_door": "swap", "repeat_interaction": "toggle"},
        },
        "registered four-rule Cartesian product changed",
    )
    require(
        rule_api.get("deterministic_code")
        == "concat(one_hot(switch_to_door,2), one_hot(repeat_interaction,2))",
        "rule code changed",
    )
    require(
        rule_api.get("code_by_rule")
        == {
            "C0": [1.0, 0.0, 1.0, 0.0],
            "C1": [1.0, 0.0, 0.0, 1.0],
            "C2": [0.0, 1.0, 1.0, 0.0],
            "C3": [0.0, 1.0, 0.0, 1.0],
        },
        "factorized deterministic rule codes changed",
    )
    require(rule_api.get("goal_spec_enters_adapter") is False, "GoalSpec entered adapter")
    require(rule_api.get("null_is_legal_rule") is False, "null became a legal rule")


def _validate_data(config: Mapping[str, Any]) -> None:
    data = config.get("data", {})
    expected_splits = {
        "train": (4096, 2026082011),
        "validation": (512, 2026082012),
        "confirmation": (1280, 2026082013),
    }
    splits = data.get("splits", {})
    require(tuple(splits) == SPLITS, "split order or identity changed")
    for split, (count, seed) in expected_splits.items():
        row = splits.get(split, {})
        require(
            row.get("root_count") == count and row.get("generation_seed") == seed,
            f"registered {split} split changed",
        )
    require(
        data.get("development_smoke")
        == {
            "namespace": DEVELOPMENT_SMOKE_NAMESPACE,
            "base_seed": DEVELOPMENT_SMOKE_BASE_SEED,
            "reserved_root_count_per_split": DEVELOPMENT_ROOT_LIMIT,
            "formal_generation_always_excludes_reserved_orbits": True,
            "persisted_as_formal_data": False,
        },
        "development smoke reservation changed",
    )
    require(
        data.get("confirmation_unlock")
        == {
            "dedicated_generation_call": True,
            "required_frozen_identities": [
                "checkpoint_registry_sha256",
                "analysis_freeze_sha256",
                "neutral_tau_receipt_sha256",
                "validation_report_sha256",
            ],
            "overwrite_after_exposure": False,
        },
        "confirmation post-freeze lifecycle changed",
    )
    require(
        data.get("split_unit") == "complete_base_root"
        and data.get("independent_unit") == "complete_base_root",
        "complete root must remain the split and analysis unit",
    )
    require(
        data.get("rows_per_root") == 32
        and data.get("contexts_per_root") == 8
        and data.get("rules_per_context") == 4,
        "8 contexts x 4 rules panel changed",
    )
    require(tuple(data.get("context_order", ())) == CONTEXT_IDS, "context order changed")
    contexts = data.get("contexts", {})
    require(tuple(contexts) == CONTEXT_IDS, "context definitions are missing or reordered")
    require(
        contexts
        == {
            "mapping_slot0": {
                "factor": "mapping",
                "agent_location": "switch_slot_0",
                "initial_doors": [False, False],
                "action": "INTERACT",
            },
            "mapping_slot1": {
                "factor": "mapping",
                "agent_location": "switch_slot_1",
                "initial_doors": [False, False],
                "action": "INTERACT",
            },
            "response_slot0": {
                "factor": "response",
                "agent_location": "switch_slot_0",
                "initial_doors": [True, True],
                "action": "INTERACT",
            },
            "response_slot1": {
                "factor": "response",
                "agent_location": "switch_slot_1",
                "initial_doors": [True, True],
                "action": "INTERACT",
            },
            "neutral_free_move": {
                "factor": "neutral",
                "agent_location": "registered_free_move_origin",
                "initial_doors": [False, False],
                "action": "registered_legal_move",
            },
            "neutral_blocked_move": {
                "factor": "neutral",
                "agent_location": "registered_boundary_origin",
                "initial_doors": [False, False],
                "action": "registered_blocked_move",
            },
            "neutral_off_switch_interact0": {
                "factor": "neutral",
                "agent_location": "registered_non_switch_0",
                "initial_doors": [False, False],
                "action": "INTERACT",
            },
            "neutral_off_switch_interact1": {
                "factor": "neutral",
                "agent_location": "registered_non_switch_1",
                "initial_doors": [True, True],
                "action": "INTERACT",
            },
        },
        "registered context definitions changed",
    )
    require(
        data.get("root_estimand")
        == "factor-equal; then context-, pair-, and direction-equal within factor",
        "root aggregation estimand changed",
    )
    strata = data.get("strata", {})
    require(
        strata.get("factor_order")
        == ["topology_family", "d4_orientation", "palette_slot_permutation"],
        "stratum factors changed",
    )
    require(strata.get("topology_family") == ["parallel", "crossed"], "topologies changed")
    require(
        strata.get("d4_orientation")
        == ["r0", "r90", "r180", "r270", "mx", "mx_r90", "mx_r180", "mx_r270"],
        "D4 orientation order changed",
    )
    require(
        strata.get("palette_slot_permutation") == ["identity", "swap"],
        "palette permutation changed",
    )
    require(
        strata.get("palette_slot_values") == ["red", "blue"]
        and strata.get("palette_by_permutation")
        == {"identity": ["red", "blue"], "swap": ["blue", "red"]},
        "registered red/blue source palette changed",
    )
    stratum_count = registered_stratum_count(config)
    require(stratum_count == 32, "R1 must register exactly 32 public strata")
    for split in SPLITS:
        require(root_count(config, split) % stratum_count == 0, f"{split} is not stratum-balanced")
    freshness = data.get("freshness", {})
    require(
        freshness.get("split_orbit_disjoint") is True
        and freshness.get("generation_uses_model_scores") is False
        and freshness.get("identity") == "semantic D4 orbit excluding rule and palette labels",
        "freshness or score-independent generation contract changed",
    )
    require(
        freshness.get("allowed_runtime_declarations")
        == ["manifests_complete", "fresh_generator_namespace_verified"],
        "prior-overlap declaration contract changed",
    )
    require(
        data.get("stored_identity_fields") == ["root_id", "orbit_id", "stratum_id"],
        "required root identity fields changed",
    )
    require(
        data.get("model_visible_fields") == ["current_latent", "action", "deterministic_rule_code"]
        and data.get("trainer_or_scorer_only_fields")
        == [
            "root_id",
            "orbit_id",
            "stratum_id",
            "gold_rule_id",
            "current_state",
            "target_state",
            "true_effect",
            "flip_targets",
            "factor_labels",
        ],
        "model-visible or private field boundary changed",
    )


def _validate_sources(config: Mapping[str, Any]) -> None:
    sources = config.get("source_bindings", {})
    encoder = sources.get("encoder", {})
    require(
        encoder.get("model_id") == "facebookresearch/vjepa2_1_vit_base_384"
        and encoder.get("architecture") == "ViT-B/16"
        and encoder.get("source_commit") == "204698b45b3712590f06245fbfba32d3be539812"
        and encoder.get("checkpoint_sha256")
        == "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
        and encoder.get("checkpoint_key") == "ema_encoder"
        and encoder.get("pooled_feature_shape") == [49, 768]
        and encoder.get("visual_condition_id") == "r896__salient__operational"
        and encoder.get("renderer_profile") == "salient"
        and encoder.get("render_resolution") == 896
        and encoder.get("cache_dtype") == "float16"
        and encoder.get("latent_cache_round_trip")
        == "saved and reloaded tensor must equal the registered float16 tensor exactly"
        and encoder.get("history_context_cache_dtype") == "float32"
        and encoder.get("scoring_dtype") == "float32"
        and encoder.get("feature_cache_contract")
        == (
            "exact J1/J2f source-distribution parity: salient 896 render, registered "
            "float16 latent cache, and float32 loss/scoring; this is source semantics "
            "rather than a runtime optimization"
        )
        and encoder.get("frozen") is True,
        "frozen encoder binding changed",
    )
    lineages = sources.get("predictor_lineages", [])
    require(
        tuple(int(row["seed"]) for row in lineages) == PREDICTOR_LINEAGES,
        "predictor lineage grid changed",
    )
    expected_predictors = (
        "b0ca88f8e1f735291c59c22c6864e6d231f31ed164321a5a4c738c4a80177081",
        "5d5f737c1d1d5295691821590860642c026ebfcb190fe276e3e95f63f8aa2cc5",
        "2a5e2df9dad876c37f33fc77884b0b83984c6543ef66ab7950e988d2d5b66244",
    )
    require(
        tuple(row["checkpoint_sha256"] for row in lineages) == expected_predictors,
        "predictor checkpoint identities changed",
    )
    decoder_heads = sources.get("decoder_heads", [])
    require(
        tuple(int(row["seed"]) for row in decoder_heads) == (2026072901, 2026072902, 2026072903),
        "decoder head grid changed",
    )
    require(
        tuple(row["checkpoint_sha256"] for row in decoder_heads)
        == (
            "e89f36f97c726838909ec093d8ccd26e6826058a99d8115a497d4579e9f860df",
            "dba8a3776ff262d3d321096033474034357dfe8bc96a332a5d835d5ecc05afad",
            "27bee18d81050672b4bbc939d771c4c9ab004e200123aca30176abbc6bd788b2",
        ),
        "decoder checkpoint identities changed",
    )
    require(
        sources.get("compatible_predictor_decoder_pairs")
        == [
            {"predictor_seed": 2026073101, "decoder_seed": 2026072901},
            {"predictor_seed": 2026073102, "decoder_seed": 2026072902},
            {"predictor_seed": 2026073103, "decoder_seed": 2026072903},
        ],
        "one-to-one predictor/decoder pairing changed",
    )
    require(
        sources.get("pairing_semantics")
        == (
            "three registered one-to-one technical repeats in listed order; never a "
            "3x3 cross-product and never selected by R1 performance"
        ),
        "predictor/decoder pairing semantics changed",
    )
    require(
        sources.get("predictor_context_dim") == 128
        and sources.get("all_source_parameters_frozen") is True,
        "native context dimension or freeze boundary changed",
    )
    require(
        sources.get("source_identity_failure_status") == "invalid"
        and sources.get("real_next_decoder_failure_status") == "effect_readout_indeterminate"
        and sources.get("real_next_planner_headroom_failure_status")
        == "functional_projection_indeterminate",
        "source/functional indeterminate boundary changed",
    )


def _validate_adapter_loss_training(config: Mapping[str, Any]) -> None:
    adapter = config.get("adapter", {})
    require(
        adapter.get("rule_code_dim") == 4
        and adapter.get("hidden_dim") == 32
        and adapter.get("context_dim") == 128
        and adapter.get("parameter_count") == 4384,
        "context-native adapter recipe changed",
    )
    require(
        adapter.get("injection")
        == (
            "deterministic rule code -> additive delta on frozen P0 native "
            "history_context before predict_next"
        )
        and adapter.get("layers") == ["Linear(4,32)", "GELU", "Linear(32,128)"]
        and adapter.get("null_gate") == "bypass adapter exactly and call the identical P0 path",
        "adapter injection or bypass semantics changed",
    )
    computed = 4 * 32 + 32 + 32 * 128 + 128
    require(computed == adapter["parameter_count"], "adapter parameter arithmetic failed")
    require(
        adapter.get("last_projection_zero_initialized") is True
        and adapter.get("only_trainable_module_type") == "RuleContextAdapter",
        "adapter initialization or trainable boundary changed",
    )
    require(
        adapter.get("blind_constant_code") == [0.5, -0.5, 0.5, -0.5]
        and adapter.get("blind_constant_is_null") is False,
        "blind capacity control changed",
    )
    loss = config.get("loss", {})
    require(
        loss.get("formula") == "L_absolute + L_counterfactual + 0.25 * L_neutral"
        and loss.get("distance") == "mean squared Euclidean over frozen encoder elements"
        and loss.get("absolute_weight") == 1.0
        and loss.get("counterfactual_weight") == 1.0
        and loss.get("neutral_weight") == 0.25,
        "registered loss weights changed",
    )
    require(
        loss.get("neutral_composition")
        == {"pair_invariance_weight": 0.5, "base_anchor_weight": 0.5},
        "neutral pair/base composition changed",
    )
    require(
        loss.get("absolute_term")
        == "relative_mse(predicted_normalized_delta,target_normalized_delta)"
        and loss.get("counterfactual_term")
        == (
            "relative_mse(predicted_delta_rule-predicted_delta_flip,"
            "target_delta_rule-target_delta_flip)"
        )
        and loss.get("neutral_pair_term")
        == (
            "raw mean squared error(predicted_delta_rule,predicted_delta_flip) "
            "on registered neutral pairs"
        )
        and loss.get("neutral_base_term")
        == (
            "raw mean squared error(predicted_delta_rule,detached_null_delta) "
            "on explicit neutral contexts"
        ),
        "registered loss term semantics changed",
    )
    require(
        loss.get("relative_mse_denominator_epsilon") == 1e-8
        and loss.get("zero_true_energy_behavior")
        == "when true target energy <= epsilon, use raw MSE",
        "relative MSE zero-energy rule changed",
    )
    require(
        loss.get("root_reduction")
        == ("factor-equal then context/pair/direction-equal; finally mean across complete roots"),
        "root-first loss reduction changed",
    )
    training = config.get("training", {})
    require(tuple(training.get("arms", ())) == ARMS, "training arms changed")
    require(tuple(training.get("adapter_seeds", ())) == ADAPTER_SEEDS, "adapter seeds changed")
    require(
        tuple(training.get("predictor_lineages", ())) == PREDICTOR_LINEAGES,
        "training lineage order changed",
    )
    require(training.get("instances") == 45, "3 lineage x 5 seed x 3 arm grid changed")
    require(
        training.get("optimizer") == "AdamW"
        and training.get("learning_rate") == 1e-3
        and training.get("weight_decay") == 0.0
        and training.get("gradient_clip_norm") == 1.0
        and training.get("scheduler") == "none"
        and training.get("dropout") == 0.0,
        "registered optimizer recipe changed",
    )
    require(
        training.get("optimizer_updates") == 2048
        and training.get("complete_roots_per_update") == 32
        and training.get("without_replacement_passes") == 16
        and training.get("updates_per_pass") == 128,
        "fixed-final training budget changed",
    )
    expected_updates = root_count(config, "train") // 32 * 16
    require(expected_updates == 2048, "training budget is not 16 complete passes")
    require(
        training.get("successful_run_fixed_final_checkpoint") is True
        and training.get("early_stopping") is False
        and training.get("validation_selects_anything") is False,
        "fixed-final or no-selection contract changed",
    )
    require(
        training.get("algorithmic_failure")
        == {
            "registered_reasons": list(REGISTERED_ALGORITHMIC_FAILURE_REASONS),
            "terminal_checkpoint_uses_last_finite_adapter_state": True,
            "evaluation_status": "model_failure",
            "fixed_denominator_score": 0.0,
            "rerun_or_replacement_allowed": False,
        },
        "algorithmic training failure contract changed",
    )
    require(
        training.get("identical_root_order_across_paired_arms") is True,
        "paired-arm root schedule changed",
    )
    shuffled = training.get("shuffled_control", {})
    require(
        shuffled.get("seed") == SHUFFLED_CODEBOOK_SEED
        and shuffled.get("conditional_independence")
        == "I(input_rule_code; gold_rule | stratum, context) = 0 exactly"
        and shuffled.get("four_by_four_counts_equal") is True,
        "canonical conditional zero-MI control changed",
    )
    require(
        shuffled.get("schedule") == "canonical Latin cycle within every public stratum and context"
        and shuffled.get("saved_before_training") is True
        and shuffled.get("evaluation_input") == "normal canonical correct/flip codes",
        "shuffled-control lifecycle changed",
    )


def _validate_evaluation_statistics(config: Mapping[str, Any]) -> None:
    evaluation = config.get("evaluation", {})
    require(tuple(evaluation.get("conditions", ())) == CONDITIONS, "evaluation panel changed")
    require(
        evaluation.get("primary_factors") == ["mapping", "response"],
        "primary factors changed",
    )
    require(
        evaluation.get("controls_equivalence_interval") == [0.45, 0.55],
        "negative-control equivalence interval changed",
    )
    require(
        evaluation.get("null_exactness") == "bitwise_equal_on_identical_frozen_p0_inference_path"
        and evaluation.get("rank_tie_epsilon") == 1e-12,
        "null exactness or rank machine threshold changed",
    )
    neutral_tau = evaluation.get("neutral_tau", {})
    require(
        neutral_tau.get("fraction") == 0.05
        and neutral_tau.get("train_row_energy")
        == "mean(target_normalized_delta^2) for every mapping/response strict row"
        and neutral_tau.get("train_root_reduction")
        == (
            "within each train root average strict-row energies within mapping and "
            "response separately, then average the two factor means with weight 0.5 each"
        )
        and neutral_tau.get("freeze_rule")
        == (
            "tau=0.05*median(train root strict target normalized delta energy); save "
            "numeric tau and contributing root values before validation"
        )
        and neutral_tau.get("neutral_pair_gate")
        == (
            "for every registered undirected neutral pair, compute raw float32 "
            "mean((predicted_delta_rule-predicted_delta_flip)^2) and threshold <=tau "
            "before averaging pair indicators within root"
        )
        and neutral_tau.get("neutral_base_gate")
        == (
            "mean((predicted_delta_rule-target_delta)^2)<=mean((null_delta-target_delta)^2)"
            "+tau on explicit neutral contexts"
        )
        and neutral_tau.get("receipt") == "artifacts/thresholds/neutral_tau.json",
        "neutral tau computation or receipt changed",
    )
    functional = evaluation.get("functional", {})
    require(
        evaluation.get("neutral_effect_gate")
        == (
            "within each root, context, lineage, and adapter seed all four registered "
            "rules must decode to the true neutral effect; average the joint indicators "
            "within root"
        ),
        "neutral effect joint gate changed",
    )
    require(
        evaluation.get("effect_readout_real_next_scope")
        == "mapping and response strict-pair joint accuracy plus neutral four-rule joint accuracy",
        "effect readout capability scope changed",
    )
    require(
        evaluation.get("effect_readout_real_next_ci_lower") == 0.9
        and evaluation.get("qualified_primary_ci_lower") == 0.8
        and evaluation.get("neutral_ci_lower") == 0.9,
        "registered evaluation thresholds changed",
    )
    require(
        functional
        == {
            "qualification_enabled": False,
            "status": "indeterminate_no_registered_narrow_planner",
            "reason": (
                "a generic external row factory can see scorer metadata and cannot support "
                "a causal planner qualification"
            ),
            "next_protocol_requirement": (
                "register a narrow planner request and output schema that withholds gold "
                "actions, targets, effects, and scorer metadata"
            ),
        },
        "functional projection safety boundary changed",
    )
    require(
        evaluation.get("tie_nan_timeout_or_missing")
        == "explicit model-failure row scored zero in the applicable fixed denominator"
        and evaluation.get("missing_unrecoverable_raw_registered_row") == "invalid",
        "model-failure versus experiment-invalid boundary changed",
    )
    statistics = config.get("statistics", {})
    require(
        statistics.get("independent_unit") == "complete_base_root"
        and statistics.get("bootstrap") == "stratified paired percentile root bootstrap"
        and statistics.get("draws") == 10000
        and statistics.get("seed") == 2026082099
        and statistics.get("quantiles") == [0.025, 0.975],
        "root-bootstrap contract changed",
    )
    require(
        statistics.get("stratum_weights") == "fixed equal 1/32"
        and statistics.get("technical_repeats")
        == (
            "three predictor lineages, five adapter seeds, and three decoder heads "
            "are reduced within root and reported separately; none increases n"
        )
        and statistics.get("stability")
        == [
            "per-lineage",
            "per-adapter-seed",
            "leave-one-lineage-out",
            "leave-one-seed-out",
        ],
        "technical-repeat or stability reporting contract changed",
    )
    states = config.get("result_states_in_priority_order", [])
    require(
        states
        == [
            "invalid",
            "algorithmic_training_failure",
            "negative_control_non_equivalence",
            "no_reliable_rule_signal",
            "rule_signal_present_but_not_qualified",
            "dynamics_adapter_qualified",
        ],
        "result state priority changed",
    )
    require_unique(states, label="result states")


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    require(config.get("schema_version") == 1, "schema version changed")
    require(config.get("protocol_id") == PROTOCOL_ID, "protocol ID changed")
    require(config.get("protocol_revision") == 1, "protocol revision changed")
    require(
        config.get("research_question")
        == (
            "With the JEPA encoder and three registered J2f predictor lineages frozen, "
            "can a 4384-parameter deterministic-rule adapter acting only on the native "
            "128-dimensional history context make predicted successors follow both "
            "fields of an oracle four-rule SwitchDoor DSL on fresh paired roots?"
        ),
        "registered research question changed",
    )
    require(
        config.get("claim_boundary")
        == (
            "A pass qualifies only an oracle rule-to-predictor interface in the "
            "registered four-rule SwitchDoor DSL; it does not establish JEPA necessity "
            "and does not qualify a rule reader, open-rule discovery, long-horizon "
            "planning, or ARC-AGI-3 capability."
        ),
        "claim boundary changed",
    )
    _validate_rule_api(config)
    _validate_data(config)
    _validate_sources(config)
    _validate_adapter_loss_training(config)
    _validate_evaluation_statistics(config)
    next_steps = config.get("next_step_mapping", {})
    require(
        next_steps
        == {
            "invalid": (
                "repair the contract or implementation and register fresh validation and "
                "confirmation splits"
            ),
            "algorithmic_training_failure": (
                "inspect the frozen numerical-failure receipts, retain every failed run as "
                "zero, and register a new protocol before retraining"
            ),
            "negative_control_non_equivalence": (
                "diagnose control-arm capacity or optimization, schedule or pairing, input "
                "shortcuts, and data leakage without presuming which cause occurred"
            ),
            "no_reliable_rule_signal": (
                "run a separately registered small-train overfit and public-input collision "
                "diagnostic before changing the adapter"
            ),
            "rule_signal_present_but_not_qualified": (
                "inspect the failed neutral, gain, and technical-repeat gates; do not connect "
                "a reader"
            ),
            "dynamics_qualified_effect_indeterminate": (
                "qualify the decoder/readout; retain only the latent conclusion"
            ),
            "dynamics_qualified_effect_fail": (
                "repair the effect readout path; retain the qualified latent adapter and do "
                "not connect a reader"
            ),
            "dynamics_and_effect_qualified": (
                "freeze the R1 adapter recipe; qualify the downstream planner in a new "
                "narrow-interface protocol before any Reader integration"
            ),
        },
        "decision handoff boundary changed",
    )
    return dict(config)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = default_config_path() if path is None else Path(path)
    value = read_json(source)
    if not isinstance(value, dict):
        raise ContractError("experiment config must be a JSON object")
    return validate_config(value)


def load_runtime_config(path: str | Path | None = None) -> dict[str, Any]:
    source = default_runtime_path() if path is None else Path(path)
    value = read_json(source)
    if not isinstance(value, dict):
        raise ContractError("runtime config must be a JSON object")
    require(value.get("schema_version") == 1, "runtime schema version changed")
    declaration = value.get("prior_overlap_declaration")
    allowed = {"manifests_complete", "fresh_generator_namespace_verified"}
    require(declaration in allowed, "runtime must make an auditable prior-overlap declaration")
    manifests = value.get("prior_orbit_manifests")
    require(isinstance(manifests, list), "prior_orbit_manifests must be a list")
    if declaration == "manifests_complete":
        require(bool(manifests), "manifests_complete requires at least one manifest")
    renderer = value.get("renderer_factory", {})
    require(
        isinstance(renderer, dict)
        and renderer.get("visual_condition_id") == "r896__salient__operational"
        and isinstance(renderer.get("module"), str)
        and bool(renderer.get("module"))
        and isinstance(renderer.get("callable"), str)
        and bool(renderer.get("callable"))
        and isinstance(renderer.get("source_identity"), str)
        and bool(renderer.get("source_identity"))
        and not str(renderer.get("source_identity")).startswith("replace_with"),
        "runtime renderer factory is not bound to the registered visual condition",
    )
    encoder_factory = value.get("encoder_factory", {})
    require(
        isinstance(encoder_factory, dict)
        and isinstance(encoder_factory.get("module"), str)
        and bool(encoder_factory.get("module"))
        and isinstance(encoder_factory.get("callable"), str)
        and bool(encoder_factory.get("callable"))
        and isinstance(encoder_factory.get("source_identity"), str)
        and bool(encoder_factory.get("source_identity"))
        and not str(encoder_factory.get("source_identity")).startswith("replace_with"),
        "runtime encoder factory is not auditable",
    )
    predictor_paths = value.get("predictor_checkpoints", {})
    decoder_paths = value.get("decoder_checkpoints", {})
    require(
        set(predictor_paths) == {str(seed) for seed in PREDICTOR_LINEAGES}
        and set(decoder_paths) == {"2026072901", "2026072902", "2026072903"},
        "runtime source checkpoint grid changed",
    )
    require(
        all(isinstance(item, str) and item for item in predictor_paths.values())
        and all(isinstance(item, str) and item for item in decoder_paths.values()),
        "runtime source checkpoint paths must be nonempty strings",
    )
    try:
        micro_roots = int(value["micro_roots"])
        accumulation = int(value["gradient_accumulation"])
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError("runtime batch adaptation is invalid") from error
    require(
        micro_roots > 0 and accumulation > 0 and micro_roots * accumulation == 32,
        "runtime micro-batch must preserve 32 complete roots per optimizer update",
    )
    return dict(value)
