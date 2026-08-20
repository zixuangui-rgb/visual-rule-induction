"""Machine-checked scientific and runtime configuration for R1D."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .contracts import (
    DiagnosticContractError,
    canonical_json_bytes,
    read_json,
    require_sha256,
    sha256_bytes,
)

PROTOCOL_ID = "switchdoor-r1-smalltrain-collision-diagnostic-v1"
REGISTERED_SCIENTIFIC_CONFIG_SHA256 = (
    "3cc6ac94ee8fc147d1740768fcd7ad0486cc5293d6eb2576b1718bdd149383a0"
)
PARENT_PROTOCOL_ID = "switchdoor-r1-oracle-rule-context-adapter-v1"
PARENT_GIT_COMMIT = "460a135e688dc05fed1cdd11bab1d1c7aab084e6"
PARENT_CONFIG_SHA256 = "06e0321398da9c33bf0802d54fff3533bfffe0df7afaf594b15e20d655620558"
PANEL_SIZES = (16, 32)
LINEAGE_SEEDS = (2026073101, 2026073102, 2026073103)
ADAPTER_SEEDS = (2026082031, 2026082032, 2026082033, 2026082034, 2026082035)
SELECTION_SEED = 2026082101
OPTIMIZER_UPDATES = 2048
MILESTONES = (0, 128, 512, 1024, 2048)
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 0.0
GRADIENT_CLIP_NORM = 1.0
MINIMUM_ROBUST_SEEDS_PER_LINEAGE = 4
RANK_TIE_EPSILON = 1.0e-12
RESULT_STATES = (
    "invalid",
    "exact_public_input_target_collision",
    "diagnostic_algorithmic_training_failure",
    "robust_32_root_memorization",
    "capacity_or_optimization_scaling_limit",
    "nonmonotonic_training_instability",
    "partial_seed_lineage_or_factor_fit",
    "no_16_root_task_fit",
)


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    checkout = experiment_root() / "config" / "experiment.json"
    if checkout.is_file():
        return checkout
    installed = (
        Path(sys.prefix)
        / "share"
        / "switchdoor-r1-smalltrain-collision-diagnostic-v1"
        / "config"
        / "experiment.json"
    )
    return installed


def default_runtime_path() -> Path:
    return experiment_root() / "config" / "runtime.json"


def scientific_config_sha256(config: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(dict(config)))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DiagnosticContractError(message)


def validate_config(config: Mapping[str, Any]) -> None:
    expected_top = (
        "schema_version",
        "protocol_id",
        "protocol_revision",
        "status",
        "research_question",
        "claim_boundary",
        "parent_r1",
        "data",
        "training",
        "evaluation",
        "collision_audit",
        "aggregation",
        "result_states_in_priority_order",
        "result_state_rules",
        "next_step_mapping",
        "required_artifacts",
        "server_adaptation",
    )
    _require(tuple(config) == expected_top, "scientific config top-level fields differ")
    _require(config.get("schema_version") == 1, "scientific config schema differs")
    _require(config.get("protocol_id") == PROTOCOL_ID, "diagnostic protocol ID differs")
    _require(config.get("protocol_revision") == 1, "diagnostic protocol revision differs")
    _require(
        config.get("status") == "preregistered_diagnostic_reference_implementation",
        "diagnostic package status differs",
    )
    _require(
        isinstance(config.get("research_question"), str)
        and "16/32-root" in config["research_question"]
        and "training FeatureStore" in config["research_question"],
        "diagnostic research question differs",
    )
    _require(
        isinstance(config.get("claim_boundary"), str)
        and "cannot re-qualify R1" in config["claim_boundary"]
        and "authorize Reader integration" in config["claim_boundary"],
        "diagnostic claim boundary differs",
    )

    parent = config.get("parent_r1", {})
    _require(parent.get("protocol_id") == PARENT_PROTOCOL_ID, "parent protocol differs")
    _require(parent.get("git_commit") == PARENT_GIT_COMMIT, "parent commit differs")
    _require(
        parent.get("scientific_config_sha256") == PARENT_CONFIG_SHA256,
        "parent scientific config differs",
    )
    trigger = parent.get("required_trigger", {})
    _require(
        trigger
        == {
            "dynamics_status": "no_reliable_rule_signal",
            "core_validity": True,
            "formal_result_report_sha256_required": True,
        },
        "parent result trigger differs",
    )
    _require(
        parent.get("train_split")
        == {
            "root_count": 4096,
            "rows_per_root": 32,
            "feature_cache_dtype": "float16",
            "history_context_cache_dtype": "float32",
            "loss_and_scoring_dtype": "float32",
        },
        "parent train tensor contract differs",
    )

    data = config.get("data", {})
    _require(data.get("source_split") == "parent_train_only", "diagnostic split differs")
    _require(data.get("new_data_generation") is False, "diagnostic began generating new data")
    selector = data.get("selector", {})
    _require(selector.get("selection_seed") == SELECTION_SEED, "selector seed differs")
    _require(
        selector.get("digest")
        == "SHA256(canonical_json({protocol_id,selection_seed,stratum_id,root_id,orbit_id}))"
        and selector.get("tie_break") == "lexicographic_root_id"
        and selector.get("manifest_order_invariant") is True,
        "selector identity formula differs",
    )
    _require(
        selector.get("may_read_targets_features_or_model_scores") is False,
        "selector may read scientific outcomes",
    )
    _require(
        selector.get("panel_16")
        == (
            "Take a nested subset of panel_32. For every topology_family x d4_orientation "
            "cell, retain the palette whose registered index equals (topology_index + "
            "d4_orientation_index) mod 2."
        ),
        "nested 16-root selector differs",
    )
    invariants = selector.get("required_invariants", {})
    _require(
        invariants.get("panel_32_root_count") == 32
        and invariants.get("panel_16_root_count") == 16
        and invariants.get("panel_16_is_subset_of_panel_32") is True
        and invariants.get("panel_16_palette_counts") == {"identity": 8, "swap": 8},
        "nested panel invariants differ",
    )
    tiers = data.get("tiers")
    _require(
        tiers
        == [
            {"tier_id": "train16", "root_count": 16, "rows_per_update": 512},
            {"tier_id": "train32", "root_count": 32, "rows_per_update": 1024},
        ],
        "diagnostic tier definitions differ",
    )

    training = config.get("training", {})
    _require(training.get("arms") == ["correct"], "diagnostic training arm differs")
    _require(
        tuple(training.get("predictor_lineages", ())) == LINEAGE_SEEDS,
        "diagnostic Predictor grid differs",
    )
    _require(
        tuple(training.get("adapter_seeds", ())) == ADAPTER_SEEDS,
        "diagnostic Adapter seed grid differs",
    )
    _require(
        training.get("tiers") == ["train16", "train32"]
        and training.get("registered_job_count") == 30,
        "diagnostic job grid differs",
    )
    initialization = training.get("initialization", {})
    _require(
        initialization.get("paired_across_tiers") is True
        and initialization.get("train32_warm_started_from_train16") is False
        and initialization.get("parent_r1_checkpoint_warm_start") is False,
        "diagnostic initialization differs",
    )
    recipe = training.get("adapter_recipe", {})
    _require(
        recipe.get("parameter_count") == 4384
        and recipe.get("only_trainable_module_type") == "RuleContextAdapter"
        and recipe.get("all_parent_source_parameters_frozen") is True,
        "diagnostic Adapter recipe differs",
    )
    optimizer = training.get("optimizer", {})
    expected_optimizer = {
        "name": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "scheduler": "none",
        "dropout": 0.0,
        "optimizer_updates": OPTIMIZER_UPDATES,
        "full_panel_per_update": True,
        "root_reduction": (
            "compute the parent complete-root estimand for every selected root, then take "
            "an equal mean across all roots in the tier"
        ),
        "root_exposures_per_job": OPTIMIZER_UPDATES,
        "parent_r1_root_exposures": 16,
        "exposure_multiplier_over_parent_r1": 128,
        "early_stopping": False,
        "best_checkpoint_selection": False,
        "budget_extension": False,
        "seed_restart_or_replacement": False,
    }
    _require(optimizer == expected_optimizer, "diagnostic optimizer recipe differs")
    _require(
        tuple(training.get("fixed_milestones", ())) == MILESTONES
        and training.get("decision_checkpoint_update") == OPTIMIZER_UPDATES,
        "diagnostic fixed-final milestones differ",
    )
    _require(
        training.get("both_tiers_run_unconditionally") is True
        and training.get("all_jobs_run_unconditionally") is True,
        "diagnostic performance became a stopping rule",
    )
    failure = training.get("algorithmic_failure", {})
    _require(
        failure
        == {
            "registered_reasons": [
                "adapter_conditioned_prediction_non_finite",
                "r1_loss_non_finite",
                "adapter_gradients_missing_or_non_finite",
                "adapter_gradient_norm_non_finite",
                "adapter_parameters_non_finite_after_optimizer_step",
            ],
            "fixed_denominator_run_pass": False,
            "rerun_or_replacement_allowed": False,
            "remaining_registered_jobs_still_run": True,
        },
        "diagnostic algorithmic-failure contract differs",
    )

    evaluation = config.get("evaluation", {})
    _require(
        tuple(evaluation.get("conditions", ()))
        == ("correct_rule", "mapping_flip", "response_flip", "null_rule"),
        "diagnostic evaluation conditions differ",
    )
    _require(
        evaluation.get("rank_tie_epsilon") == RANK_TIE_EPSILON,
        "diagnostic rank tie rule differs",
    )
    _require(
        tuple(evaluation.get("strict_factors", ())) == ("mapping", "response"),
        "diagnostic factor registry differs",
    )
    _require(
        evaluation.get("decoder_effect_readout_enters_latent_pass") is False
        and "decoder or observable-effect accuracy" in evaluation.get("not_in_run_pass", []),
        "decoder effect entered the latent diagnostic gate",
    )
    _require(
        evaluation.get("neutral_tau", {}).get("runtime_override") is False,
        "parent neutral tau became mutable",
    )
    _require(
        "total-loss cutoff" in evaluation.get("not_in_run_pass", [])
        and "mean S or mean J threshold" in evaluation.get("not_in_run_pass", []),
        "diagnostic run-pass definition was weakened",
    )
    _require(
        evaluation.get("factor_fit")
        == (
            "The minimum J over every registered strict pair in that factor is one. "
            "No averaging may hide a failed root, context, pair, or direction."
        ),
        "diagnostic strict factor gate differs",
    )

    collision = config.get("collision_audit", {})
    exact = collision.get("exact", {})
    _require(
        exact.get("execution_required") is True
        and exact.get("scope")
        == "all 4096 roots and all registered rows in the parent train FeatureStore",
        "exact collision denominator differs",
    )
    key = exact.get("effective_input_key", [])
    _require(
        any("BYPASS" in str(value) for value in key)
        and "target identity" in exact.get("forbidden_key_fields", []),
        "exact collision key semantics differ",
    )
    _require(
        str(exact.get("target_identity", "")).startswith(
            "float32 target-normalized-delta canonical tensor identity"
        )
        and "complete member identities" in " ".join(exact.get("required_reports", [])),
        "exact collision target/evidence contract differs",
    )
    near = collision.get("near", {})
    _require(
        near.get("execution_required") is False
        and near.get("enters_primary_state") is False
        and near.get("epsilon_runtime_override") is False,
        "near collision became an adaptive hard branch",
    )

    aggregation = config.get("aggregation", {})
    _require(
        aggregation.get("robust_fit_by_tier")
        == (
            "for each of all three Predictor lineages, at least four of five Adapter seeds "
            "have final run_pass=true"
        ),
        "diagnostic technical-repeat aggregation differs",
    )
    _require(
        aggregation.get("bootstrap_or_confidence_interval")
        == "none; this diagnostic makes exact fixed-panel statements rather than population estimates",
        "diagnostic introduced an unregistered population inference",
    )
    _require(
        tuple(config.get("result_states_in_priority_order", ())) == RESULT_STATES,
        "diagnostic result-state priority differs",
    )
    _require(
        set(config.get("result_state_rules", {})) == set(RESULT_STATES)
        and set(config.get("next_step_mapping", {})) == set(RESULT_STATES),
        "diagnostic state interpretation is incomplete",
    )
    canonical_json_bytes(dict(config))
    _require(
        scientific_config_sha256(config) == REGISTERED_SCIENTIFIC_CONFIG_SHA256,
        "scientific config differs from the registered revision",
    )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    value = read_json(default_config_path() if path is None else path)
    validate_config(value)
    return value


def load_runtime_config(path: str | Path | None = None) -> dict[str, Any]:
    source = default_runtime_path() if path is None else Path(path).expanduser().resolve()
    value = read_json(source)
    required = {
        "schema_version",
        "device",
        "parent_experiment_root",
        "parent_formal_result_report",
        "parent_checkpoint_registry",
        "parent_train_feature_receipt",
        "parent_neutral_tau_receipt",
        "predictor_checkpoints",
        "decoder_checkpoints_optional",
        "output_root",
        "microbatch_roots",
        "runtime_notes",
    }
    _require(set(value) == required, "runtime config fields differ")
    _require(value.get("schema_version") == 1, "runtime config schema differs")
    _require(
        isinstance(value.get("device"), str) and value["device"],
        "runtime device is invalid",
    )
    for field in (
        "parent_experiment_root",
        "parent_formal_result_report",
        "parent_checkpoint_registry",
        "parent_train_feature_receipt",
        "parent_neutral_tau_receipt",
        "output_root",
    ):
        item = value.get(field)
        _require(isinstance(item, str) and item, f"runtime {field} is invalid")
    predictor = value.get("predictor_checkpoints")
    _require(
        isinstance(predictor, Mapping)
        and set(predictor) == {str(seed) for seed in LINEAGE_SEEDS}
        and all(isinstance(item, str) and item for item in predictor.values()),
        "runtime Predictor checkpoint grid differs",
    )
    decoders = value.get("decoder_checkpoints_optional")
    _require(isinstance(decoders, Mapping), "runtime decoder checkpoint mapping is invalid")
    if decoders:
        _require(
            set(decoders) == {"2026072901", "2026072902", "2026072903"}
            and all(isinstance(item, str) and item for item in decoders.values()),
            "runtime optional decoder grid differs",
        )
    micro = value.get("microbatch_roots")
    _require(
        isinstance(micro, int)
        and not isinstance(micro, bool)
        and micro > 0
        and all(size % micro == 0 for size in PANEL_SIZES),
        "runtime microbatch_roots must divide 16 and 32",
    )
    return value


def validate_parent_result_report(value: Mapping[str, Any]) -> None:
    _require(value.get("protocol_id") == PARENT_PROTOCOL_ID, "parent result protocol differs")
    _require(
        value.get("scientific_config_sha256") == PARENT_CONFIG_SHA256,
        "parent result scientific config differs",
    )
    _require(value.get("split") == "confirmation", "parent result is not confirmation")
    core = value.get("core_validity")
    _require(
        isinstance(core, Mapping) and core and all(item is True for item in core.values()),
        "parent R1 core validity did not pass",
    )
    dynamics = value.get("dynamics")
    _require(
        isinstance(dynamics, Mapping)
        and dynamics.get("status") == "no_reliable_rule_signal"
        and dynamics.get("qualified") is False,
        "parent R1 trigger status differs",
    )
    require_sha256(value.get("checkpoint_registry_sha256"), label="parent checkpoint registry")
